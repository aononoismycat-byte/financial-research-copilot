"""Hybrid retrieval: SQLite FTS5 (BM25) + dense cosine similarity, fused with
Reciprocal Rank Fusion (RRF).

Why hybrid? Financial questions mix exact tokens (metric names, years,
"CET1", "RoTE") where lexical search excels with paraphrases ("net profit"
vs "profit attributable to shareholders") where embeddings help.
"""

from __future__ import annotations

import logging
import re
import threading
from dataclasses import dataclass

import numpy as np

from app.config import Settings
from app.retrieval.embeddings import Embedder, get_embedder
from app.storage.db import Database

log = logging.getLogger(__name__)

RRF_K = 60

_STOPWORDS = set(
    """a an and are as at be by did do does for from had has have how i in is it its of on or
    over our than that the their them there these this those to was were what when where which
    who why will with within year years company companies report reports annual mentioned
    tell me please compare comparison change changed describe main major""".split()
)


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    page: int
    text: str
    score: float
    lexical_rank: int | None
    dense_rank: int | None


def build_fts_query(query: str) -> str:
    """Turn free text into a safe FTS5 MATCH expression (terms + bigram phrases)."""
    tokens = [t for t in re.findall(r"[A-Za-z0-9]+", query.lower()) if t not in _STOPWORDS and len(t) > 1]
    if not tokens:
        return ""
    terms = [f'"{t}"' for t in dict.fromkeys(tokens)]
    phrases = [f'"{a} {b}"' for a, b in zip(tokens, tokens[1:], strict=False)]
    return " OR ".join(dict.fromkeys(terms + phrases))


class _DenseCache:
    """In-memory matrix of chunk embeddings per document (lazy, invalidatable)."""

    def __init__(self) -> None:
        self._data: dict[str, tuple[list[str], np.ndarray]] = {}
        self._lock = threading.Lock()

    def get(self, db: Database, doc_id: str) -> tuple[list[str], np.ndarray] | None:
        with self._lock:
            if doc_id in self._data:
                return self._data[doc_id]
        rows = db.get_embeddings(doc_id)
        ids = [cid for cid, blob in rows if blob]
        if not ids:
            return None
        mat = np.stack([np.frombuffer(blob, dtype=np.float32) for _, blob in rows if blob])
        with self._lock:
            self._data[doc_id] = (ids, mat)
        return ids, mat

    def invalidate(self, doc_id: str) -> None:
        with self._lock:
            self._data.pop(doc_id, None)


dense_cache = _DenseCache()


class HybridRetriever:
    def __init__(self, db: Database, settings: Settings, embedder: Embedder | None = None):
        self.db = db
        self.settings = settings
        self.embedder = embedder if embedder is not None else get_embedder(settings)

    def _dense(self, query: str, doc_ids: list[str], limit: int) -> list[tuple[str, float]]:
        if self.embedder is None:
            return []
        expected = self.embedder.name
        qv: np.ndarray | None = None
        scored: list[tuple[str, float]] = []
        for doc_id in doc_ids:
            doc = self.db.get_document(doc_id)
            if not doc or doc.get("embedding_model") != expected:
                continue  # indexed with a different / no embedding model
            cached = dense_cache.get(self.db, doc_id)
            if cached is None:
                continue
            ids, mat = cached
            if qv is None:
                qv = self.embedder.embed_query(query)
            if mat.shape[1] != qv.shape[0]:
                continue
            sims = mat @ qv
            top = np.argsort(-sims)[:limit]
            scored.extend((ids[i], float(sims[i])) for i in top)
        scored.sort(key=lambda x: -x[1])
        return scored[:limit]

    def search(self, query: str, doc_ids: list[str], top_k: int | None = None) -> list[RetrievedChunk]:
        top_k = top_k or self.settings.retrieval_top_k
        pool = max(top_k * 4, 20)
        lexical = []
        expr = build_fts_query(query)
        if expr:
            try:
                lexical = self.db.fts_search(expr, doc_ids, pool)
            except Exception as exc:  # malformed expression should never crash the agent
                log.warning("FTS query failed (%s): %s", expr, exc)
        dense = self._dense(query, doc_ids, pool)

        fused: dict[str, float] = {}
        lex_rank = {cid: r for r, (cid, _) in enumerate(lexical, start=1)}
        den_rank = {cid: r for r, (cid, _) in enumerate(dense, start=1)}
        for cid, r in lex_rank.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r)
        for cid, r in den_rank.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + r)
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
        chunks = self.db.get_chunks([cid for cid, _ in ranked])
        out: list[RetrievedChunk] = []
        for cid, score in ranked:
            c = chunks.get(cid)
            if not c:
                continue
            out.append(RetrievedChunk(
                chunk_id=cid, document_id=c["document_id"], page=c["page"], text=c["text"],
                score=round(score, 6), lexical_rank=lex_rank.get(cid), dense_rank=den_rank.get(cid),
            ))
        return out
