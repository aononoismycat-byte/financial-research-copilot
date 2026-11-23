"""SQLite persistence for documents, chunks and the FTS5 lexical index.

A single SQLite file holds:

* ``documents``  – uploaded file metadata and indexing status
* ``chunks``     – page-anchored text chunks (+ optional float32 embeddings)
* ``chunks_fts`` – FTS5 virtual table (BM25 ranking) over chunk text

Connections are short-lived (one per operation) so the module is safe to use
from FastAPI's thread pool and LangGraph's executor threads.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id            TEXT PRIMARY KEY,
    original_name TEXT NOT NULL,
    stored_path   TEXT NOT NULL,
    sha256        TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL,
    company       TEXT,
    fiscal_year   INTEGER,
    title         TEXT,
    page_count    INTEGER,
    chunk_count   INTEGER DEFAULT 0,
    status        TEXT NOT NULL,           -- pending | processing | ready | failed
    error         TEXT,
    embedding_model TEXT,
    warnings      TEXT,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id           TEXT PRIMARY KEY,
    document_id  TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page         INTEGER NOT NULL,          -- 1-based page number
    chunk_index  INTEGER NOT NULL,
    text         TEXT NOT NULL,
    embedding    BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    chunk_id UNINDEXED,
    document_id UNINDEXED,
    tokenize = 'porter unicode61'
);
"""

_init_lock = threading.Lock()
_initialised: set[str] = set()


def utcnow() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _init_lock:
            if str(self.path) not in _initialised:
                with self.connect() as conn:
                    conn.executescript(_SCHEMA)
                _initialised.add(str(self.path))

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ---- documents ---------------------------------------------------------
    def insert_document(self, doc: dict[str, Any]) -> None:
        now = utcnow()
        doc = {"created_at": now, "updated_at": now, "chunk_count": 0, **doc}
        cols = ", ".join(doc)
        qs = ", ".join("?" for _ in doc)
        with self.connect() as conn:
            conn.execute(f"INSERT INTO documents ({cols}) VALUES ({qs})", list(doc.values()))

    def update_document(self, doc_id: str, **fields: Any) -> None:
        fields["updated_at"] = utcnow()
        sets = ", ".join(f"{k} = ?" for k in fields)
        with self.connect() as conn:
            conn.execute(f"UPDATE documents SET {sets} WHERE id = ?", [*fields.values(), doc_id])

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(row) if row else None

    def find_by_sha(self, sha256: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? AND status != 'failed'", (sha256,)
            ).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, doc_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks_fts WHERE document_id = ?", (doc_id,))
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    # ---- chunks ------------------------------------------------------------
    def replace_chunks(self, doc_id: str, rows: list[dict[str, Any]]) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM chunks_fts WHERE document_id = ?", (doc_id,))
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            conn.executemany(
                "INSERT INTO chunks (id, document_id, page, chunk_index, text, embedding) "
                "VALUES (:id, :document_id, :page, :chunk_index, :text, :embedding)",
                rows,
            )
            conn.executemany(
                "INSERT INTO chunks_fts (text, chunk_id, document_id) VALUES (:index_text, :id, :document_id)",
                rows,
            )

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not chunk_ids:
            return {}
        qs = ",".join("?" for _ in chunk_ids)
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT id, document_id, page, chunk_index, text FROM chunks WHERE id IN ({qs})", chunk_ids
            ).fetchall()
        return {r["id"]: dict(r) for r in rows}

    def get_embeddings(self, doc_id: str) -> list[tuple[str, bytes | None]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT id, embedding FROM chunks WHERE document_id = ? ORDER BY chunk_index", (doc_id,)
            ).fetchall()
        return [(r["id"], r["embedding"]) for r in rows]

    def fts_search(self, match_expr: str, doc_ids: list[str], limit: int) -> list[tuple[str, float]]:
        """Return ``(chunk_id, bm25)`` pairs; lower bm25 = better in SQLite."""
        if not doc_ids or not match_expr:
            return []
        qs = ",".join("?" for _ in doc_ids)
        sql = (
            f"SELECT chunk_id, bm25(chunks_fts) AS score FROM chunks_fts "
            f"WHERE chunks_fts MATCH ? AND document_id IN ({qs}) ORDER BY score LIMIT ?"
        )
        with self.connect() as conn:
            rows = conn.execute(sql, [match_expr, *doc_ids, limit]).fetchall()
        return [(r["chunk_id"], float(r["score"])) for r in rows]
