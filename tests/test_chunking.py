import pytest

from app.chunking import chunk_text


def test_short_text_is_one_chunk():
    assert chunk_text("CS 114 requires CS 100.") == ["CS 114 requires CS 100."]


def test_empty_text_gives_no_chunks():
    assert chunk_text("  \n\n  ") == []


def test_chunks_respect_max_size():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 40 for i in range(20))
    chunks = chunk_text(text, max_chars=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)


def test_overlap_carries_context_between_chunks():
    text = "\n\n".join(f"Paragraph number {i} " + "x" * 200 for i in range(6))
    chunks = chunk_text(text, max_chars=500, overlap=60)
    assert chunks[0][-60:] in chunks[1]


def test_no_text_is_lost():
    text = "\n\n".join(f"Fact {i}: course {100 + i} has a prerequisite." for i in range(30))
    joined = "\n".join(chunk_text(text, max_chars=300, overlap=40))
    for i in range(30):
        assert f"Fact {i}:" in joined


def test_long_paragraph_is_split():
    text = "This is a sentence. " * 100
    chunks = chunk_text(text, max_chars=300, overlap=30)
    assert all(len(c) <= 300 for c in chunks)


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        chunk_text("x", max_chars=100, overlap=100)
