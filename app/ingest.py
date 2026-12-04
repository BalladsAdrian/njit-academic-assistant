"""Chunk, embed, and store a document in PostgreSQL.

Usage:
    python -m app.ingest path/to/file.txt --title "CS Degree Requirements" --url https://...
"""

import argparse
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from app.chunking import chunk_text
from app.config import get_settings
from app.embeddings import embed_documents


def store_document(
    conn: psycopg.Connection,
    title: str,
    source_url: str | None,
    chunks: list[str],
    embeddings: list[list[float]],
) -> int:
    """Insert a document and its embedded chunks. Returns the document id."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must be the same length")
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO documents (title, source_url) VALUES (%s, %s) RETURNING id",
            (title, source_url),
        )
        document_id = cur.fetchone()[0]
        cur.executemany(
            "INSERT INTO chunks (document_id, chunk_index, content, embedding) "
            "VALUES (%s, %s, %s, %s)",
            [(document_id, i, c, e) for i, (c, e) in enumerate(zip(chunks, embeddings))],
        )
    conn.commit()
    return document_id


def ingest_file(path: Path, title: str, source_url: str | None) -> int:
    chunks = chunk_text(path.read_text(encoding="utf-8"))
    embeddings = embed_documents(chunks)
    with psycopg.connect(get_settings().database_url) as conn:
        register_vector(conn)
        return store_document(conn, title, source_url, chunks, embeddings)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest a text document.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--url", default=None, help="Source URL, used for citations")
    args = parser.parse_args()
    document_id = ingest_file(args.path, args.title, args.url)
    print(f"Ingested document {document_id}")


if __name__ == "__main__":
    main()
