"""API request/response models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.agent.schemas import FinalAnswer, TraceEvent


class DocumentOut(BaseModel):
    id: str
    original_name: str
    size_bytes: int
    company: str | None = None
    fiscal_year: int | None = None
    title: str | None = None
    page_count: int | None = None
    chunk_count: int = 0
    status: Literal["pending", "processing", "ready", "failed"]
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    embedding_model: str | None = None
    created_at: str
    updated_at: str

    @classmethod
    def from_row(cls, row: dict) -> DocumentOut:
        data = dict(row)
        data["warnings"] = [w for w in (data.get("warnings") or "").split("\n") if w]
        data["chunk_count"] = data.get("chunk_count") or 0
        return cls.model_validate(data)


class UploadResponse(BaseModel):
    document: DocumentOut
    duplicate: bool = False


class DocumentUpdate(BaseModel):
    company: str | None = Field(default=None, max_length=120)
    fiscal_year: int | None = Field(default=None, ge=1900, le=2100)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    document_ids: list[str] = Field(default_factory=list)
    top_k: int = Field(default=6, ge=1, le=30)


class SearchHit(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page: int
    score: float
    text: str


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    document_ids: list[str] = Field(min_length=1, max_length=10)


class AskResponse(BaseModel):
    answer: FinalAnswer
    trace: list[TraceEvent]
    llm_calls: int
    retrieval_rounds: int
    duration_s: float


class HealthResponse(BaseModel):
    status: Literal["ok"]
    version: str
    llm_provider: str
    llm_model: str
    embedding_provider: str
    reranker_provider: str = "none"
    documents_ready: int
