# NJIT Academic Assistant

RAG assistant that answers questions about NJIT course prerequisites, degree requirements, and student resources, citing the source behind every answer.

**Stack:** Python, FastAPI, PostgreSQL, pgvector, Gemini API

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your GEMINI_API_KEY
uvicorn app.main:app --reload
```

Then open http://localhost:8000/docs.

## Tests

```bash
pytest
```
