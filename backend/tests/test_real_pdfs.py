"""Tests on the REAL public PDFs in ../samples (skipped when not downloaded).

These use real documents but no LLM: they check parsing, table reconstruction,
retrieval and citation page accuracy against values verified manually in the PDFs.
"""

from __future__ import annotations

import pytest

from app.agent.graph import ResearchAgent
from app.agent.models import ExtractiveResearchModel
from app.ingestion.pdf_parser import parse_pdf_bytes
from app.retrieval.retriever import HybridRetriever
from tests.conftest import SAMPLES, catalog

pytestmark = pytest.mark.real_pdf
STRATEGIC = SAMPLES / "hsbc-strategic-report-2025.pdf"
SC = SAMPLES / "standard-chartered-full-year-2025-press-release.pdf"
need_hsbc = pytest.mark.skipif(not STRATEGIC.exists(), reason="run scripts/download_samples.py first")
need_sc = pytest.mark.skipif(not SC.exists(), reason="run scripts/download_samples.py first")


@pytest.fixture(scope="module")
def hsbc_parsed():
    return parse_pdf_bytes(STRATEGIC.read_bytes())


@need_hsbc
def test_hsbc_parse_and_metadata(hsbc_parsed):
    from app.ingestion.pdf_parser import detect_company, detect_fiscal_year

    assert hsbc_parsed.page_count == 38
    assert detect_company(hsbc_parsed, STRATEGIC.name) == "HSBC Holdings plc"
    assert detect_fiscal_year(hsbc_parsed, STRATEGIC.name) == 2025


@need_hsbc
def test_hsbc_income_statement_rows_reconstructed(hsbc_parsed):
    # Ground truth (Strategic Report 2025, printed page 14 / PDF page 16), $m: 2025 | 2024 | 2023
    p16 = hsbc_parsed.pages[15].text
    assert "Profit before tax | 29,907 | 32,309 | 30,348" in p16
    assert "Profit after tax | 23,131 | 24,999 | 24,559" in p16
    assert "Revenue | 68,274 | 65,854 | 66,058" in p16


@need_hsbc
def test_hsbc_retrieval_and_citation_pages(db, settings, ingest):
    settings.embedding_provider = "none"  # lexical only: fast and deterministic
    doc = ingest(STRATEGIC.read_bytes(), name=STRATEGIC.name)
    assert doc["status"] == "ready" and doc["page_count"] == 38
    retriever = HybridRetriever(db, settings, embedder=None)
    retriever.embedder = None
    hits = retriever.search("reported profit before tax 2025", [doc["id"]], top_k=6)
    pages = {h.page for h in hits}
    assert pages & {4, 16}, pages  # KPI summary (p.4) / income statement (p.16)
    hit16 = next(h for h in hits if h.page == 16) if 16 in pages else None
    if hit16:
        assert "29,907" in hit16.text or "29.9bn" in hit16.text

    agent = ResearchAgent(ExtractiveResearchModel(), retriever, settings)
    final = agent.run("What was HSBC's reported profit before tax in 2025?", [catalog(doc)])["final"]
    assert final.citations
    for c in final.citations:  # every citation's snippet is verbatim text from the cited page
        page_text = " ".join(parse_pdf_bytes(STRATEGIC.read_bytes()).pages[c.page - 1].text.split())
        assert " ".join(c.snippet.replace(" ...", "").split())[:80] in page_text


@need_sc
def test_standard_chartered_parses():
    parsed = parse_pdf_bytes(SC.read_bytes())
    assert parsed.page_count == 68
    assert any("liquidity" in p.text.lower() for p in parsed.pages)
