"""Stage-2 Cross-Encoder rerankers (local ONNX via ``fastembed``).

* ``none``      – disabled (Stage-1 Hybrid BM25 + Dense RRF only).
* ``fastembed`` – local ONNX cross-encoder (default ``jinaai/jina-reranker-v1-turbo-en``,
  ~150 MB downloaded once from Hugging Face; 1024-token context, zero PyTorch, zero API keys).
"""

from __future__ import annotations

import logging
import math
import os
import threading
from typing import Protocol

from app.config import Settings
from app.retrieval.embeddings import _prepare_onnxruntime

log = logging.getLogger(__name__)


class Reranker(Protocol):
    name: str

    def score(self, query: str, documents: list[str]) -> list[float]: ...


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid mapping raw cross-encoder logits into (0, 1)."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


class FastEmbedReranker:
    """Local ONNX Cross-Encoder reranker backed by ``fastembed.rerank.cross_encoder``."""

    def __init__(self, model_name: str, cache_dir: str | None = None):
        _prepare_onnxruntime()
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from fastembed.rerank.cross_encoder import TextCrossEncoder  # imported lazily: heavy

        self.name = f"fastembed:{model_name}"
        self._model = TextCrossEncoder(model_name=model_name, cache_dir=cache_dir)
        self._lock = threading.Lock()

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        with self._lock:
            return [float(s) for s in self._model.rerank(query, documents)]


_cache: dict[str, Reranker | None] = {}
_cache_lock = threading.Lock()


def get_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker_provider == "none":
        return None
    key = f"{settings.reranker_provider}:{settings.reranker_model}"
    with _cache_lock:
        if key in _cache:
            return _cache[key]
        reranker: Reranker | None
        try:
            reranker = FastEmbedReranker(
                settings.reranker_model,
                cache_dir=str(settings.data_dir / "models"),
            )
        except Exception as exc:  # network / model download / onnxruntime failure
            log.error(
                "Reranker provider %s (%s) unavailable (%s); falling back to Stage-1 RRF order",
                settings.reranker_provider,
                settings.reranker_model,
                exc,
            )
            reranker = None
        _cache[key] = reranker
        return reranker
