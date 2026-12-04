"""Turn retrieved chunks into a cited answer with Gemini, or refuse."""

import re
from dataclasses import dataclass

from google import genai
from google.genai import types

from app.config import get_settings
from app.search import SearchResult

NOT_FOUND = "NOT_FOUND"
REFUSAL_MESSAGE = (
    "I couldn't find that in the NJIT documents I have, so I don't want to guess. "
    "Please check with your academic advisor or the official NJIT catalog."
)

SYSTEM_INSTRUCTION = f"""You are an assistant that answers NJIT students' questions about \
course prerequisites, degree requirements, and student resources.

Rules:
- Use ONLY the numbered sources provided. Never use outside knowledge.
- After every claim, cite the source number in square brackets, like [1] or [2][3].
- If the sources do not contain the answer, reply with exactly {NOT_FOUND} and nothing else.
- Be concise and direct."""


@dataclass
class Citation:
    number: int
    title: str
    source_url: str | None
    snippet: str


@dataclass
class Answer:
    answer: str
    citations: list[Citation]
    refused: bool


def build_prompt(question: str, results: list[SearchResult]) -> str:
    sources = "\n\n".join(f"[{i}] {r.title}\n{r.content}" for i, r in enumerate(results, start=1))
    return f"Sources:\n{sources}\n\nQuestion: {question}"


def extract_citations(text: str, results: list[SearchResult]) -> list[Citation]:
    """Return only the sources the answer actually cites, in numeric order."""
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    citations = []
    for n in cited:
        if 1 <= n <= len(results):
            r = results[n - 1]
            snippet = r.content if len(r.content) <= 300 else r.content[:297] + "..."
            citations.append(Citation(n, r.title, r.source_url, snippet))
    return citations


def refusal() -> Answer:
    return Answer(answer=REFUSAL_MESSAGE, citations=[], refused=True)


def generate_answer(
    question: str, results: list[SearchResult], client: genai.Client | None = None
) -> Answer:
    # Nothing retrieved: refuse without spending an API call.
    if not results:
        return refusal()

    settings = get_settings()
    client = client or genai.Client(api_key=settings.gemini_api_key)
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents=build_prompt(question, results),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0,
        ),
    )
    text = (response.text or "").strip()
    if not text or text.startswith(NOT_FOUND):
        return refusal()

    citations = extract_citations(text, results)
    # An answer with no valid citation is unverifiable, so treat it as a refusal.
    if not citations:
        return refusal()
    return Answer(answer=text, citations=citations, refused=False)
