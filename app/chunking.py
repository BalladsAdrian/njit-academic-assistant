"""Split documents into overlapping, paragraph-aware chunks for embedding."""


def chunk_text(text: str, max_chars: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into chunks of at most ``max_chars`` characters.

    Paragraphs are kept together when possible so a prerequisite list or a
    requirement stays in one piece. Paragraphs longer than ``max_chars`` are
    split on sentence-ish boundaries, and consecutive chunks share ``overlap``
    characters of context so facts at a boundary are not lost.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be >= 0 and < max_chars")

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    pieces: list[str] = []
    for para in paragraphs:
        pieces.extend(_split_long(para, max_chars))

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            candidate = f"{tail}\n\n{piece}" if tail else piece
            # If carrying the overlap would overflow, drop the overlap.
            current = candidate if len(candidate) <= max_chars else piece
        else:
            current = piece
    if current:
        chunks.append(current)
    return chunks


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Split one oversized paragraph at sentence boundaries, then hard-wrap."""
    if len(paragraph) <= max_chars:
        return [paragraph]

    sentences = paragraph.replace(". ", ".\n").split("\n")
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            parts.append(current)
        # A single sentence longer than max_chars gets hard-wrapped.
        while len(sentence) > max_chars:
            parts.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        current = sentence
    if current:
        parts.append(current)
    return parts
