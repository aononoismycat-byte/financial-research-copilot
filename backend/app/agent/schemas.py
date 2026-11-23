"""Pydantic schemas shared by the agent nodes, the LLM structured outputs and the API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.tools.financial import CalculationResult

Intent = Literal["metric_lookup", "calculation", "qualitative", "comparison", "other"]
CalcType = Literal["none", "yoy_growth", "percent_change", "ratio"]


# ---- LLM structured outputs ---------------------------------------------------


class QuestionAnalysis(BaseModel):
    """Node A output: what the user is asking for."""

    intent: Intent = Field(description="Primary intent of the question.")
    companies: list[str] = Field(default_factory=list, description="Companies named or implied.")
    years: list[int] = Field(default_factory=list, description="Fiscal years referenced (4-digit).")
    metrics: list[str] = Field(default_factory=list, description="Financial metrics or topics to look up.")
    needs_calculation: bool = Field(default=False, description="True if a numeric calculation is required.")
    calculation_type: CalcType = Field(default="none")
    information_needs: list[str] = Field(
        default_factory=list, description="Short list of facts that must be found to answer."
    )


class SearchTask(BaseModel):
    query: str = Field(description="Keyword-rich search query for the document index.")
    rationale: str = Field(default="", description="Why this query is needed.")
    document_id: str | None = Field(default=None, description="Restrict to one document id, or null for all.")


class ResearchPlan(BaseModel):
    """Node B output."""

    tasks: list[SearchTask] = Field(description="1-5 search tasks.")


class ReflectionResult(BaseModel):
    """Node E output (LLM part)."""

    is_sufficient: bool = Field(description="True if the evidence reliably answers the question.")
    found_relevant_data: bool = Field(default=False)
    correct_company_and_period: bool = Field(default=False)
    conflicts: list[str] = Field(default_factory=list, description="Contradictions between evidence items.")
    knowledge_gap: str = Field(default="", description="What is still missing. Empty if sufficient.")
    follow_up_queries: list[str] = Field(default_factory=list, description="New search queries (max 3).")


class DraftAnswer(BaseModel):
    """Node G output (LLM part). Citations are evidence ids like [E3]."""

    status: Literal["answered", "partial", "insufficient_evidence"]
    direct_answer: str = Field(description="1-3 sentence direct answer with [E#] citations.")
    analysis: str = Field(default="", description="Short analysis (markdown bullets ok) with [E#] citations.")
    uncertainty: str = Field(default="", description="Caveats, missing data or conflicts.")


# ---- Agent data ---------------------------------------------------------------


class Evidence(BaseModel):
    id: str  # E1, E2 ...
    chunk_id: str
    document_id: str
    document_name: str
    company: str | None = None
    fiscal_year: int | None = None
    page: int
    text: str
    score: float
    query: str
    round: int


class Citation(BaseModel):
    evidence_id: str
    document_id: str
    document_name: str
    page: int
    snippet: str  # most relevant sentence(s) of the passage
    passage: str = ""  # full retrieved chunk text (verbatim from the PDF page)


class TraceEvent(BaseModel):
    node: str
    title: str
    detail: str = ""
    data: dict = Field(default_factory=dict)


class FinalAnswer(BaseModel):
    status: Literal["answered", "partial", "insufficient_evidence", "error"]
    answer_markdown: str
    direct_answer: str = ""
    analysis: str = ""
    citations: list[Citation] = Field(default_factory=list)
    calculations: list[CalculationResult] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    mode: Literal["llm", "extractive"] = "llm"
    model: str = ""
