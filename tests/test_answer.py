from types import SimpleNamespace

from app import answer
from app.search import SearchResult


def make_results():
    return [
        SearchResult(1, 1, "CS Catalog", "https://catalog.njit.edu/cs",
                     "CS 114 requires CS 100 and Math 111.", 0.03),
        SearchResult(2, 2, "Dining", None, "The cafeteria opens at 8am.", 0.02),
    ]


def fake_client(text):
    models = SimpleNamespace(generate_content=lambda **kw: SimpleNamespace(text=text))
    return SimpleNamespace(models=models)


def test_prompt_numbers_sources_and_includes_question():
    prompt = answer.build_prompt("What is the prereq?", make_results())
    assert "[1] CS Catalog" in prompt and "[2] Dining" in prompt
    assert prompt.endswith("Question: What is the prereq?")


def test_cited_answer_returns_only_cited_sources():
    result = answer.generate_answer(
        "Prereqs for CS 114?", make_results(),
        client=fake_client("CS 114 requires CS 100 and Math 111 [1]."),
    )
    assert not result.refused
    assert [c.number for c in result.citations] == [1]
    assert result.citations[0].source_url == "https://catalog.njit.edu/cs"


def test_not_found_is_a_refusal():
    result = answer.generate_answer("Who is the mayor?", make_results(), client=fake_client("NOT_FOUND"))
    assert result.refused and result.citations == []
    assert result.answer == answer.REFUSAL_MESSAGE


def test_no_results_refuses_without_calling_gemini():
    def boom(**kw):
        raise AssertionError("Gemini should not be called")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=boom))
    assert answer.generate_answer("anything", [], client=client).refused


def test_answer_without_valid_citation_is_refused():
    result = answer.generate_answer("q", make_results(), client=fake_client("It requires CS 100."))
    assert result.refused


def test_out_of_range_citation_is_ignored():
    result = answer.generate_answer("q", make_results(), client=fake_client("Yes [7]."))
    assert result.refused
