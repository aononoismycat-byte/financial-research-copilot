"""Centralised, environment-driven configuration.

All settings can be overridden with environment variables (prefix-free) or a
``backend/.env`` file. See ``.env.example`` at the repository root.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(BACKEND_DIR / ".env", BACKEND_DIR.parent / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- Server -----------------------------------------------------------
    app_name: str = "Financial Research Copilot"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # ---- Storage ----------------------------------------------------------
    data_dir: Path = Field(default=BACKEND_DIR / "data")
    max_upload_mb: int = 60

    # ---- Chunking ---------------------------------------------------------
    chunk_size: int = 1200  # characters
    chunk_overlap: int = 200

    # ---- Embeddings -------------------------------------------------------
    # fastembed: local ONNX model (no API key, downloads ~130MB once)
    # openai:    OpenAI-compatible /embeddings endpoint
    # hash:      deterministic feature-hashing vectors (tests / no network)
    # none:      lexical (BM25) retrieval only
    embedding_provider: Literal["fastembed", "openai", "hash", "none"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_api_key: str | None = None
    embedding_base_url: str | None = None

    # ---- Stage-2 Cross-Encoder Reranker -----------------------------------
    # none:      disabled (Stage-1 Hybrid BM25 + Dense RRF only)
    # fastembed: local ONNX cross-encoder (~150 MB downloaded once; no API key)
    reranker_provider: Literal["none", "fastembed"] = "none"
    reranker_model: str = "jinaai/jina-reranker-v1-turbo-en"
    reranker_candidates: int = 24  # Stage-1 RRF candidate pool passed to cross-encoder
    # Rank-fusion weight for Stage-2 cross-encoder vs Stage-1 RRF (0.4 = balanced fusion, 1.0 = pure CE)
    reranker_fusion_weight: float = Field(default=0.4, ge=0.0, le=1.0)

    # ---- LLM ----------------------------------------------------------------
    # openai:     any OpenAI-compatible Chat Completions API with tool calling
    #             (OpenAI, DeepSeek, Gemini OpenAI-compat endpoint, Ollama, vLLM ...)
    # extractive: NO LLM. Rule-based analysis + extractive answers. Clearly
    #             labelled in the UI; never performs numeric extraction.
    llm_provider: Literal["openai", "extractive"] = "extractive"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str | None = None
    llm_base_url: str | None = None
    llm_temperature: float = 0.0
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 1
    # Optional reasoning control forwarded to the API (e.g. "none" disables
    # Qwen3 thinking on Ollama; "low" for OpenAI o-series). Leave empty otherwise.
    llm_reasoning_effort: str | None = None

    # ---- Agent budgets ------------------------------------------------------
    agent_adaptive_routing: bool = False  # fast-path simple single-doc queries, escalate to deep reflection on gaps
    agent_max_retry_rounds: int = 2  # extra retrieval rounds after the first
    agent_max_llm_calls: int = 12
    agent_timeout_s: float = 600.0
    retrieval_top_k: int = 6
    max_evidence_items: int = 24
    prompt_evidence_limit: int = 8  # evidence items shown to the LLM per call
    prompt_evidence_chars: int = 1200
    max_question_chars: int = 1000

    @field_validator(
        "embedding_api_key",
        "embedding_base_url",
        "llm_api_key",
        "llm_base_url",
        "llm_reasoning_effort",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "copilot.sqlite3"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    return settings
