"""Embedding providers.

* ``fastembed`` – local ONNX model (default ``BAAI/bge-small-en-v1.5``, 384-d).
  No API key; the model (~130 MB) is downloaded once from Hugging Face.
* ``openai``    – any OpenAI-compatible ``/embeddings`` endpoint.
* ``hash``      – deterministic feature hashing. Not semantic; used in tests
  and as an offline fallback so the system remains reproducible.
* ``none``      – disable dense retrieval (BM25 only).
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import re
import subprocess
import sys
import threading
from typing import Protocol

import numpy as np

from app.config import Settings

log = logging.getLogger(__name__)


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class HashEmbedder:
    """Signed feature hashing of word uni/bi-grams (deterministic)."""

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = re.findall(r"[a-z0-9]+", text.lower())
        grams = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        for g in grams:
            h = int.from_bytes(hashlib.md5(g.encode()).digest()[:8], "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._vec(text)[None, :])[0]


def _prepare_onnxruntime() -> None:
    """Make sure importing onnxruntime cannot crash the server process.

    On Windows, interpreters that ship an old ``msvcp140.dll`` next to
    ``python.exe`` (e.g. Anaconda) make recent onnxruntime builds die with an
    access violation on import. Pre-loading the system runtime fixes this.
    The import is additionally probed in a subprocess, because a native crash
    cannot be caught with ``try/except``.
    """
    if sys.platform == "win32":
        sys_dll = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "msvcp140.dll")
        if os.path.exists(sys_dll):
            try:
                ctypes.WinDLL(sys_dll)
            except OSError:  # pragma: no cover
                pass
        probe = (
            "import ctypes, os; p=os.path.join(os.environ.get('SystemRoot','C:/Windows'),'System32','msvcp140.dll');"
            "os.path.exists(p) and ctypes.WinDLL(p); import onnxruntime"
        )
    else:
        probe = "import onnxruntime"
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"onnxruntime cannot be imported in this environment (exit {result.returncode})")


class FastEmbedder:
    def __init__(self, model_name: str, cache_dir: str | None = None):
        _prepare_onnxruntime()
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        from fastembed import TextEmbedding  # imported lazily: heavy

        self.name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)
        self._lock = threading.Lock()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            vecs = list(self._model.embed(texts, batch_size=32))
        return _normalise(np.stack(vecs)) if vecs else np.zeros((0, 384), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        with self._lock:
            vec = next(iter(self._model.query_embed(text)))
        return _normalise(np.asarray(vec)[None, :])[0]


class OpenAIEmbedder:
    def __init__(self, settings: Settings):
        from langchain_openai import OpenAIEmbeddings

        self.name = f"openai:{settings.embedding_model}"
        self._client = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.embedding_api_key or settings.llm_api_key,
            base_url=settings.embedding_base_url or settings.llm_base_url,
            check_embedding_ctx_length=False,
        )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalise(np.asarray(self._client.embed_documents(texts)))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(np.asarray(self._client.embed_query(text))[None, :])[0]


_cache: dict[str, Embedder | None] = {}
_cache_lock = threading.Lock()


def get_embedder(settings: Settings) -> Embedder | None:
    key = f"{settings.embedding_provider}:{settings.embedding_model}"
    with _cache_lock:
        if key in _cache:
            return _cache[key]
        embedder: Embedder | None
        provider = settings.embedding_provider
        try:
            if provider == "none":
                embedder = None
            elif provider == "hash":
                embedder = HashEmbedder()
            elif provider == "openai":
                embedder = OpenAIEmbedder(settings)
            else:
                embedder = FastEmbedder(settings.embedding_model, cache_dir=str(settings.data_dir / "models"))
        except Exception as exc:  # network / model download failure
            log.error("Embedding provider %s unavailable (%s); falling back to BM25-only retrieval", provider, exc)
            embedder = None
        _cache[key] = embedder
        return embedder
