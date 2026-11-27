"""Hybrid retrieval and citation accuracy."""

from app.agent.citations import best_snippet, build_citations, unverified_numbers, validate_citations
from app.agent.schemas import Evidence
from app.retrieval.embeddings import HashEmbedder
from app.retrieval.reranker import get_reranker, sigmoid
from app.retrieval.retriever import HybridRetriever, build_fts_query
from app.tools.financial import CalculationResult, MetricInput


def test_build_fts_query_is_safe():
    q = build_fts_query('What was "profit" before-tax in 2025? DROP TABLE; OR NEAR(')
    assert '"profit"' in q and '"2025"' in q and '"profit before"' in q
    assert ";" not in q and "(" not in q
    assert build_fts_query("the of and") == ""


def test_retrieval_finds_correct_page(db, settings, ingest, acme_pdf):
    doc = ingest(acme_pdf)
    r = HybridRetriever(db, settings)
    hits = r.search("liquidity coverage ratio", [doc["id"]], top_k=3)
    assert hits and hits[0].page == 4
    assert "138%" in hits[0].text
    hits = r.search("profit before tax 2025", [doc["id"]], top_k=3)
    assert {h.page for h in hits} & {2, 3}
    assert all(h.lexical_rank or h.dense_rank for h in hits)


def test_retrieval_respects_document_scope(db, settings, ingest, acme_pdf):
    from tests.conftest import INJECTION_PAGES, make_pdf

    a = ingest(acme_pdf)
    b = ingest(make_pdf(INJECTION_PAGES), name="malicious-2025.pdf")
    r = HybridRetriever(db, settings)
    assert all(h.document_id == b["id"] for h in r.search("revenue 2025", [b["id"]]))
    assert all(h.document_id == a["id"] for h in r.search("revenue 2025", [a["id"]]))


def test_lexical_only_when_embeddings_disabled(db, settings, ingest, acme_pdf):
    doc = ingest(acme_pdf)
    settings.embedding_provider = "none"
    r = HybridRetriever(db, settings, embedder=None)
    r.embedder = None
    hits = r.search("liquidity", [doc["id"]])
    assert hits and all(h.dense_rank is None for h in hits)


def test_dense_skipped_for_mismatched_embedding_model(db, settings, ingest, acme_pdf):
    doc = ingest(acme_pdf)
    other = HashEmbedder(dim=128)  # different name than the one used to index
    r = HybridRetriever(db, settings, embedder=other)
    assert all(h.dense_rank is None for h in r.search("liquidity", [doc["id"]]))


def _ev(i, text, page=1):
    return Evidence(id=f"E{i}", chunk_id=f"c{i}", document_id="d1", document_name="doc.pdf", page=page,
                    text=text, score=1.0, query="q", round=1)


def test_validate_citations_drops_unknown_ids():
    ev = [_ev(1, "a"), _ev(2, "b")]
    text, valid, invalid = validate_citations("PBT was $1bn [E1][E7] and costs rose [E2].", ev)
    assert valid == ["E1", "E2"] and invalid == ["E7"]
    assert "[E7]" not in text and "[E1]" in text


def test_citation_snippet_points_at_the_matching_row():
    passage = (
        "Movement in reported profit before tax compared with 2024 | 2025 | 2024\n"
        "Revenue | 68,274 | 65,854\nProfit before tax | 29,907 | 32,309\nTax expense | (6,776) | (7,310)"
    )
    ev = [_ev(1, passage, page=16)]
    cits = build_citations("Profit before tax was $29,907m in 2025 [E1].", ["E1"], ev)
    assert cits[0].page == 16 and cits[0].document_name == "doc.pdf"
    assert "29,907" in cits[0].snippet
    assert cits[0].passage == passage


def test_best_snippet_truncates():
    s = best_snippet("word " * 500, "word", max_len=100)
    assert len(s) <= 104


def test_unverified_numbers_flags_hallucinated_figures():
    ev = [_ev(1, "Profit before tax | 29,907 | 32,309")]
    calc = CalculationResult(tool="yoy_growth", ok=True, value=-7.434461, display="-7.43% YoY",
                             inputs=[MetricInput(value=29907, unit="$m", period="2025")])
    assert unverified_numbers("PBT was 29,907 in 2025, down 7.43% [E1]", ev, [calc]) == []
    assert unverified_numbers("PBT was 31,000 [E1], down 7.4%", ev, [calc]) == ["31,000"]


def test_unverified_numbers_ignores_percentage_formula_100_and_strips_commas():
    ev = [_ev(1, "Revenue | 68,274 | 65,854")]
    calc = CalculationResult(tool="yoy_growth", ok=True, value=3.674796, display="+3.67% YoY",
                             inputs=[MetricInput(value=68274, unit="$m", period="2025"),
                                     MetricInput(value=65854, unit="$m", period="2024")])
    assert unverified_numbers("((68,274 - 65,854) / 65,854) * 100 = +3.67% [E1]", ev, [calc]) == []
    assert unverified_numbers("Revenue grew by 3.67% (100% grounded, × 100) [E1]", ev, [calc]) == []
    assert unverified_numbers("Costs rose by $100m or 31,000, [E1]", ev, [calc]) == ["100", "31,000"]


def test_reranker_sigmoid_and_disabled_default(settings):
    assert sigmoid(0.0) == 0.5
    assert 0.99 < sigmoid(10.0) <= 1.0
    assert 0.0 <= sigmoid(-10.0) < 0.01
    assert sigmoid(500.0) == 1.0
    assert sigmoid(-500.0) >= 0.0
    assert get_reranker(settings.model_copy(update={"reranker_provider": "none"})) is None


def test_cross_encoder_reranker_pure_and_fused_modes(db, settings, ingest, acme_pdf):
    doc = ingest(acme_pdf)
    seen_docs: list[str] = []

    class _KeywordBoostReranker:
        name = "mock:keyword-boost"

        def score(self, query: str, documents: list[str]) -> list[float]:
            seen_docs.extend(documents)
            return [6.0 if "138%" in d else -4.0 for d in documents]

    # Pure Cross-Encoder mode (w_ce=1.0): cross-encoder score dictates rank #1 directly
    pure_s = settings.model_copy(update={"reranker_fusion_weight": 1.0})
    r_pure = HybridRetriever(db, pure_s, reranker=_KeywordBoostReranker())
    hits_pure = r_pure.search("profit before tax 2025", [doc["id"]], top_k=3)
    assert hits_pure and hits_pure[0].page == 4
    assert hits_pure[0].rerank_score == 6.0
    assert hits_pure[0].score > 0.99
    assert all(0.0 < h.score < 1.0 for h in hits_pure)
    assert "138%" in hits_pure[0].text and not seen_docs[0].startswith("[")  # verbatim text fed to CE

    # Balanced RRF+CE Rank Fusion mode (w_ce=0.4): retains Stage-1 precision while recording CE logits
    fused_s = settings.model_copy(update={"reranker_fusion_weight": 0.4})
    r_fused = HybridRetriever(db, fused_s, reranker=_KeywordBoostReranker())
    hits_fused = r_fused.search("profit before tax 2025", [doc["id"]], top_k=3)
    assert hits_fused and any(h.page == 4 and h.rerank_score == 6.0 for h in hits_fused)
    assert all(h.rerank_score is not None and h.score > 0 for h in hits_fused)


def test_reranker_failure_gracefully_falls_back_to_stage1_rrf(db, settings, ingest, acme_pdf):
    doc = ingest(acme_pdf)

    class _BrokenReranker:
        name = "mock:broken"

        def score(self, query: str, documents: list[str]) -> list[float]:
            raise RuntimeError("onnx crash")

    baseline = HybridRetriever(db, settings, reranker=None).search("liquidity coverage ratio", [doc["id"]], top_k=3)
    fallback = HybridRetriever(db, settings, reranker=_BrokenReranker()).search("liquidity coverage ratio", [doc["id"]], top_k=3)
    assert [h.chunk_id for h in fallback] == [h.chunk_id for h in baseline]
    assert all(h.rerank_score is None for h in fallback)
