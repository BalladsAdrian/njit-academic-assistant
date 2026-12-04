"""Hybrid retrieval: keyword search + vector search, merged with
Reciprocal Rank Fusion (RRF)."""

from dataclasses import dataclass

import psycopg

from app.embeddings import embed_query

RRF_K = 60  # standard RRF damping constant
CANDIDATES = 20  # how many results each search contributes before fusing


@dataclass
class SearchResult:
    chunk_id: int
    document_id: int
    title: str
    source_url: str | None
    content: str
    score: float


_SELECT = """
    SELECT c.id, c.document_id, d.title, d.source_url, c.content
    FROM chunks c JOIN documents d ON d.id = c.document_id
"""


def keyword_search(conn: psycopg.Connection, query: str, limit: int = CANDIDATES) -> list[int]:
    """Return chunk ids ranked by full-text relevance.

    Terms are OR'd together (not AND'd) so a natural-language question still
    matches chunks that contain only some of its words.
    """
    sql = """
        WITH q AS (
            SELECT replace(plainto_tsquery('english', %(q)s)::text, '&', '|')::tsquery AS tsq
        )
        SELECT c.id
        FROM chunks c, q
        WHERE c.content_tsv @@ q.tsq
        ORDER BY ts_rank_cd(c.content_tsv, q.tsq) DESC, c.id
        LIMIT %(limit)s
    """
    with conn.cursor() as cur:
        cur.execute(sql, {"q": query, "limit": limit})
        return [row[0] for row in cur.fetchall()]


def vector_search(
    conn: psycopg.Connection, query_embedding: list[float], limit: int = CANDIDATES
) -> list[int]:
    """Return chunk ids ranked by cosine similarity to the query embedding."""
    sql = """
        SELECT id FROM chunks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %(emb)s::vector, id
        LIMIT %(limit)s
    """
    with conn.cursor() as cur:
        cur.execute(sql, {"emb": str(list(query_embedding)), "limit": limit})
        return [row[0] for row in cur.fetchall()]


def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Merge several ranked id lists. Each id scores sum(1 / (k + rank)).

    Chunks found by both searches rise to the top; rank positions matter,
    raw scores (which aren't comparable across searches) do not.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def fetch_chunks(
    conn: psycopg.Connection, scored: list[tuple[int, float]]
) -> list[SearchResult]:
    if not scored:
        return []
    ids = [chunk_id for chunk_id, _ in scored]
    with conn.cursor() as cur:
        cur.execute(_SELECT + " WHERE c.id = ANY(%s)", (ids,))
        rows = {row[0]: row for row in cur.fetchall()}
    return [
        SearchResult(cid, rows[cid][1], rows[cid][2], rows[cid][3], rows[cid][4], score)
        for cid, score in scored
        if cid in rows
    ]


def hybrid_search(conn: psycopg.Connection, query: str, limit: int = 5) -> list[SearchResult]:
    """Search by keywords and by meaning, then fuse the two rankings."""
    keyword_ids = keyword_search(conn, query)
    vector_ids = vector_search(conn, embed_query(query))
    fused = rrf_fuse([keyword_ids, vector_ids])[:limit]
    return fetch_chunks(conn, fused)
