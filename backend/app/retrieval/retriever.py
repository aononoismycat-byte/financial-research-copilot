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
from app.retrieval.reranker import Reranker, get_reranker, sigmoid
from app.storage.db import Database

log = logging.getLogger(__name__)

RRF_K = 60
_UNSET = object()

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
    rerank_score: float | None = None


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
    def __init__(
        self,
        db: Database,
        settings: Settings,
        embedder: Embedder | None = None,
        reranker: Reranker | None | object = _UNSET,
    ):
        self.db = db
        self.settings = settings
        self.embedder = embedder if embedder is not None else get_embedder(settings)
        self.reranker: Reranker | None = get_reranker(settings) if reranker is _UNSET else reranker  # type: ignore[assignment]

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
        cand_k = max(top_k, self.settings.reranker_candidates) if self.reranker is not None else top_k
        pool = max(top_k * 4, cand_k, 20)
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
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:cand_k]
        chunks = self.db.get_chunks([cid for cid, _ in ranked])
        candidates = [(cid, rrf, chunks[cid]) for cid, rrf in ranked if cid in chunks]

        if self.reranker is not None and len(candidates) > 1:
            rerank_texts = [c["text"] for _, _, c in candidates]
            w_ce = float(self.settings.reranker_fusion_weight)
            try:
                raw_scores = self.reranker.score(query, rerank_texts)
                if len(raw_scores) == len(candidates):
                    ce_order = sorted(range(len(candidates)), key=lambda idx: (-float(raw_scores[idx]), idx))
                    ce_rank = {idx: rk for rk, idx in enumerate(ce_order, start=1)}
                    rescored: list[tuple[float, float, str, dict, float]] = []
                    for idx, (cid, _rrf, c) in enumerate(candidates):
                        rs = float(raw_scores[idx])
                        if w_ce >= 1.0:
                            final_score = sigmoid(rs)
                            sort_key = rs
                        else:
                            # 3-signal rank fusion: preserve Stage-1 BM25+Dense table precision while
                            # promoting high-confidence Cross-Encoder semantic hits.
                            r_rrf = idx + 1
                            r_ce = ce_rank[idx]
                            final_score = (1.0 - w_ce) / (20.0 + r_rrf) + w_ce / (20.0 + r_ce)
                            sort_key = final_score
                        rescored.append((sort_key, final_score, cid, c, rs))
                    rescored.sort(key=lambda x: (-x[0], -x[4]))
                    return [
                        RetrievedChunk(
                            chunk_id=cid,
                            document_id=c["document_id"],
                            page=c["page"],
                            text=c["text"],
                            score=round(final_score, 6),
                            lexical_rank=lex_rank.get(cid),
                            dense_rank=den_rank.get(cid),
                            rerank_score=round(rs, 4),
                        )
                        for _, final_score, cid, c, rs in rescored[:top_k]
                    ]
                log.warning("Reranker returned %d scores for %d candidates; keeping Stage-1 RRF", len(raw_scores), len(candidates))
            except Exception as exc:
                log.warning("Reranker scoring failed (%s); falling back to Stage-1 RRF order", exc)

        return [
            RetrievedChunk(
                chunk_id=cid,
                document_id=c["document_id"],
                page=c["page"],
                text=c["text"],
                score=round(rrf, 6),
                lexical_rank=lex_rank.get(cid),
                dense_rank=den_rank.get(cid),
            )
            for cid, rrf, c in candidates[:top_k]
        ]
