from fastapi.testclient import TestClient

from app import main
from app.answer import Answer, Citation
from app.main import app, get_conn
from app.search import SearchResult

client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ask_returns_answer_and_citations(monkeypatch):
    app.dependency_overrides[get_conn] = lambda: None
    monkeypatch.setattr(
        main, "hybrid_search",
        lambda conn, q: [SearchResult(1, 1, "Catalog", "https://x.edu", "CS 114 needs CS 100.", 0.1)],
    )
    monkeypatch.setattr(
        main, "generate_answer",
        lambda q, r: Answer("CS 114 needs CS 100 [1].", [Citation(1, "Catalog", "https://x.edu", "CS 114 needs CS 100.")], False),
    )
    try:
        response = client.post("/ask", json={"question": "Prereqs for CS 114?"})
    finally:
        app.dependency_overrides.clear()
    body = response.json()
    assert response.status_code == 200
    assert body["refused"] is False
    assert body["citations"][0]["source_url"] == "https://x.edu"


def test_ask_rejects_too_short_question():
    app.dependency_overrides[get_conn] = lambda: None
    try:
        assert client.post("/ask", json={"question": "hi"}).status_code == 422
    finally:
        app.dependency_overrides.clear()
