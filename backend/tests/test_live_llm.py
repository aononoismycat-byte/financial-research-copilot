"""Live-LLM test (REAL model, not a mock). Opt-in: RUN_LIVE_LLM=1.

Example (local Ollama):
    $env:RUN_LIVE_LLM="1"; $env:LLM_PROVIDER="openai"; $env:LLM_BASE_URL="http://localhost:11434/v1"
    $env:LLM_MODEL="qwen3-8b-8k"; $env:LLM_REASONING_EFFORT="none"
    pytest -m live_llm -s
"""

from __future__ import annotations

import os

import pytest

from app.agent.graph import ResearchAgent
from app.agent.models import build_research_model
from app.config import Settings
from app.retrieval.retriever import HybridRetriever
from tests.conftest import SAMPLES, catalog

STRATEGIC = SAMPLES / "hsbc-strategic-report-2025.pdf"
pytestmark = [
    pytest.mark.live_llm,
    pytest.mark.skipif(os.environ.get("RUN_LIVE_LLM") != "1", reason="set RUN_LIVE_LLM=1 to call a real LLM"),
    pytest.mark.skipif(not STRATEGIC.exists(), reason="run scripts/download_samples.py first"),
]


@pytest.fixture
def live_agent(tmp_path):
    from app.ingestion.pipeline import process_document, register_upload
    from app.storage.db import Database

    # Use production chunking defaults (1200/200) rather than conftest's tiny synthetic settings.
    s = Settings(data_dir=tmp_path / "data", embedding_provider="none")  # LLM_* read from env
    s.upload_dir.mkdir(parents=True, exist_ok=True)
    assert s.llm_provider == "openai", "configure LLM_PROVIDER=openai and LLM_* variables"
    db = Database(s.db_path)
    doc, _ = register_upload(db, s, STRATEGIC.name, "application/pdf", STRATEGIC.read_bytes())
    process_document(db, s, doc["id"])
    ready = db.get_document(doc["id"])
    assert ready and ready["status"] == "ready"
    retriever = HybridRetriever(db, s, embedder=None)
    retriever.embedder = None
    return ResearchAgent(build_research_model(s), retriever, s), catalog(ready)


def test_live_profit_after_tax_yoy(live_agent):
    agent, doc = live_agent
    state = agent.run("How did HSBC's profit after tax change year over year from 2024 to 2025?", [doc])
    final = state["final"]
    print(final.answer_markdown)
    calcs = [c for c in final.calculations if c.ok and c.grounded]
    assert calcs, f"no grounded calculation: {final.calculations}"
    assert any(abs(c.value - (-7.4723)) < 0.01 for c in calcs)  # 23,131 vs 24,999 ($m)
    assert final.citations and any(c.page == 16 for c in final.citations)


def test_live_refuses_out_of_scope_year(live_agent):
    agent, doc = live_agent
    final = agent.run("What was HSBC's net profit in 2012?", [doc])["final"]
    print(final.answer_markdown)
    assert final.status in {"insufficient_evidence", "partial"}
