from collections.abc import Iterator

import psycopg
from fastapi import Depends, FastAPI
from pgvector.psycopg import register_vector
from pydantic import BaseModel, Field

from app.answer import generate_answer
from app.config import get_settings
from app.search import hybrid_search

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    description=(
        "Answers questions about NJIT course prerequisites, degree "
        "requirements, and student resources, citing the source behind "
        "every answer."
    ),
    version="0.2.0",
)


def get_conn() -> Iterator[psycopg.Connection]:
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        yield conn


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class CitationOut(BaseModel):
    number: int
    title: str
    source_url: str | None
    snippet: str


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    refused: bool


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest, conn: psycopg.Connection = Depends(get_conn)) -> AskResponse:
    results = hybrid_search(conn, request.question)
    result = generate_answer(request.question, results)
    return AskResponse(
        answer=result.answer,
        citations=[CitationOut(**vars(c)) for c in result.citations],
        refused=result.refused,
    )
