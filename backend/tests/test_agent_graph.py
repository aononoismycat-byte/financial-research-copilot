"""LangGraph node, routing and loop tests.

All LLM responses here come from ``ScriptedChatModel`` (MOCK). These tests verify
the graph's control flow, tool execution, grounding and safety logic - not the
quality of a real model.
"""

from __future__ import annotations

import re

import pytest

from app.agent.graph import ResearchAgent
from app.agent.models import ExtractiveResearchModel, LLMResearchModel
from app.agent.prompts import UNTRUSTED_NOTICE
from app.agent.schemas import QuestionAnalysis, ReflectionResult
from app.retrieval.retriever import HybridRetriever
from app.tools.calculator_tools import CALCULATOR_TOOLS
from tests.conftest import INJECTION_PAGES, ScriptedChatModel, catalog, make_pdf, tool_msg

EVID_RE = re.compile(r'<evidence id="(E\d+)"[^>]*>\n(.*?)\n</evidence>', re.S)


def eid_with(messages, needle: str) -> str:
    """Find the evidence id (as shown to the model) whose text contains ``needle``."""
    text = "\n".join(str(m.content) for m in messages)
    for eid, body in EVID_RE.findall(text):
        if needle in body:
            return eid
    raise AssertionError(f"no evidence containing {needle!r} was shown to the model")


def analysis(**kw):
    base = {"intent": "metric_lookup", "companies": ["Acme Bank plc"], "years": [2025],
            "metrics": ["profit before tax"], "needs_calculation": False, "calculation_type": "none",
            "information_needs": ["profit before tax 2025"]}
    return tool_msg("QuestionAnalysis", {**base, **kw})


def plan(*queries, doc_id=None):
    return tool_msg("ResearchPlan", {"tasks": [{"query": q, "rationale": "r", "document_id": doc_id} for q in queries]})


def reflect(sufficient: bool, follow=None, gap=""):
    return tool_msg("ReflectionResult", {"is_sufficient": sufficient, "found_relevant_data": sufficient,
                                         "correct_company_and_period": sufficient, "conflicts": [],
                                         "knowledge_gap": gap, "follow_up_queries": follow or []})


def answer_citing(needle: str, status="answered", text="Profit before tax was $12.5bn"):
    def _fn(messages):
        eid = eid_with(messages, needle)
        return tool_msg("DraftAnswer", {"status": status, "direct_answer": f"{text} [{eid}].",
                                        "analysis": f"- Source states the figure [{eid}].", "uncertainty": ""})
    return _fn


def nodes(state) -> list[str]:
    return [e.node for e in state["trace"]]


@pytest.fixture
def acme(ingest, acme_pdf):
    return catalog(ingest(acme_pdf))


def make_agent(db, settings, script) -> tuple[ResearchAgent, ScriptedChatModel]:
    chat = ScriptedChatModel(script=script)
    agent = ResearchAgent(LLMResearchModel(chat, model_name="mock"), HybridRetriever(db, settings), settings)
    return agent, chat


# ---------------------------------------------------------------- happy paths


def test_metric_lookup_path_without_calculation(db, settings, acme):
    agent, chat = make_agent(db, settings, [
        analysis(), plan("reported profit before tax 2025"), reflect(True), answer_citing("12.5bn"),
    ])
    state = agent.run("What was Acme's profit before tax in 2025?", [acme])
    assert nodes(state) == ["analyze_question", "plan_research", "retrieve_evidence", "reflect", "final_answer"]
    final = state["final"]
    assert final.status == "answered" and final.mode == "llm"
    assert final.citations and final.citations[0].page == 2
    assert "12.5bn" in final.citations[0].snippet
    assert state["llm_calls"] == 4 and not chat.script


def test_calculation_path_executes_tool_and_grounds_inputs(db, settings, acme):
    def calc(messages):
        eid = eid_with(messages, "12,500")
        return tool_msg("yoy_growth", {
            "metric": "Profit before tax", "current_value": 12500, "current_unit": "$m", "current_period": "FY2025",
            "prior_value": 11000, "prior_unit": "$m", "prior_period": "FY2024", "evidence_ids": [eid]})

    agent, _ = make_agent(db, settings, [
        analysis(intent="calculation", years=[2024, 2025], needs_calculation=True, calculation_type="yoy_growth"),
        plan("profit before tax 2025 2024 income statement"), calc, reflect(True),
        answer_citing("12,500", text="Profit before tax grew 13.64% to $12,500m"),
    ])
    state = agent.run("How did profit before tax change year over year?", [acme])
    assert "calculate" in nodes(state)
    [c] = state["final"].calculations
    assert c.ok and c.grounded and c.value == pytest.approx(13.636364, rel=1e-6)
    assert state["final"].status == "answered"
    assert "13.64%" in state["final"].answer_markdown
    assert not state["final"].warnings


def test_ungrounded_calculation_is_flagged(db, settings, acme):
    settings.agent_max_retry_rounds = 0

    def calc(messages):
        eid = eid_with(messages, "12,500")
        return tool_msg("yoy_growth", {
            "metric": "PBT", "current_value": 99999, "current_unit": "$m", "current_period": "2025",
            "prior_value": 11000, "prior_unit": "$m", "prior_period": "2024", "evidence_ids": [eid]})

    agent, _ = make_agent(db, settings, [
        analysis(intent="calculation", years=[2024, 2025], needs_calculation=True, calculation_type="yoy_growth"),
        plan("profit before tax"), calc, reflect(True), answer_citing("12,500"),
    ])
    state = agent.run("How did PBT change?", [acme])
    c = state["final"].calculations[0]
    assert c.ok and c.grounded is False and "99999" in c.grounding_notes[0]
    assert state["reflection"].is_sufficient is False  # deterministic check overrides the model
    assert state["final"].status == "partial"
    assert any("rejected by verification" in w for w in state["final"].warnings)
    assert "**Calculations" not in state["final"].answer_markdown  # rejected result is not presented


# ---------------------------------------------------------------- loops / retries


def test_unit_conflicting_with_printed_currency_is_ungrounded():
    from app.agent.schemas import Evidence
    from app.tools.calculator_tools import execute_tool_call

    ev = Evidence(id="E1", chunk_id="c1", document_id="d", document_name="d.pdf", page=233, score=1, query="q",
                  round=1, text="Total pay and benefits (£)\nMedian | 57,500 | 69,207")
    res = execute_tool_call("percent_change", {
        "metric": "staff pay", "old_value": 57500, "old_unit": "USD m", "old_period": "FY2024",
        "new_value": 69207, "new_unit": "USD m", "new_period": "FY2025", "evidence_ids": ["E1"]})
    ResearchAgent._ground(res, {"E1": ev})
    assert res.ok and res.grounded is False
    assert "conflicts with currency" in res.grounding_notes[0]


def test_retry_loop_recovers_after_one_round(db, settings, acme):
    settings.retrieval_top_k = 1  # tiny corpus: make the first round deliberately miss
    agent, _ = make_agent(db, settings, [
        analysis(metrics=["liquidity"], intent="qualitative"), plan("board meetings governance"),
        reflect(False, ["liquidity coverage ratio"], gap="no liquidity data"), reflect(True),
        answer_citing("138%", text="The LCR was 138%"),
    ])
    state = agent.run("What was the liquidity position?", [acme])
    assert nodes(state).count("retrieve_evidence") == 2
    assert nodes(state).count("refine_queries") == 1
    assert state["retry_count"] == 1
    assert "liquidity coverage ratio" in state["queries_issued"]
    assert any(e.round == 2 for e in state["evidence"])
    assert state["final"].status == "answered"


def test_retry_loop_is_bounded_to_two_extra_rounds(db, settings, acme):
    agent, chat = make_agent(db, settings, [
        analysis(), plan("profit"),
        reflect(False, ["query a"]), reflect(False, ["query b"]), reflect(False, ["query c"]),
        answer_citing("Acme", status="insufficient_evidence", text="Could not confirm"),
    ])
    state = agent.run("What was profit?", [acme])
    assert nodes(state).count("retrieve_evidence") == 3  # initial + 2 retries
    assert nodes(state).count("refine_queries") == 2
    assert nodes(state)[-1] == "final_answer"
    assert state["final"].status == "insufficient_evidence"
    assert not chat.script


def test_missing_year_overrides_model_sufficiency(db, settings, acme):
    settings.agent_max_retry_rounds = 1
    agent, _ = make_agent(db, settings, [
        analysis(years=[2019]), plan("profit before tax 2019"), reflect(True), reflect(True),
        answer_citing("Acme", status="insufficient_evidence", text="2019 figures are not in the report"),
    ])
    state = agent.run("What was Acme's profit before tax in 2019?", [acme])
    assert state["reflection"].is_sufficient is False
    assert "2019" in state["reflection"].knowledge_gap
    assert nodes(state).count("refine_queries") == 1
    assert state["final"].status == "insufficient_evidence"


def test_no_evidence_refuses_without_llm_answer(db, settings, acme):
    settings.embedding_provider = "none"
    chat = ScriptedChatModel(script=[analysis(metrics=[]), plan("cryptocurrency mining hashrate")])
    retriever = HybridRetriever(db, settings, embedder=None)
    retriever.embedder = None
    agent = ResearchAgent(LLMResearchModel(chat), retriever, settings)
    state = agent.run("What is the bitcoin hashrate?", [acme])
    assert state["evidence"] == []
    assert state["final"].status == "insufficient_evidence"
    assert state["final"].citations == []
    assert state["llm_calls"] == 2  # analyze + plan only: no answer generated without evidence


# ---------------------------------------------------------------- robustness / safety


def test_llm_failure_falls_back_to_rules(db, settings, acme):
    agent, _ = make_agent(db, settings, [
        RuntimeError("provider down"), plan("profit before tax 2025"), reflect(True), answer_citing("12.5bn"),
    ])
    state = agent.run("What was profit before tax in 2025?", [acme])
    assert state["analysis"].metrics == ["profit before tax"]
    assert any("fell back to rules" in w for w in state["final"].warnings)
    assert state["final"].status == "answered"


def test_invalid_citations_are_removed_and_downgraded(db, settings, acme):
    bad = tool_msg("DraftAnswer", {"status": "answered", "direct_answer": "Profit was $12.5bn [E99].",
                                   "analysis": "", "uncertainty": ""})
    agent, _ = make_agent(db, settings, [analysis(), plan("profit before tax"), reflect(True), bad])
    final = agent.run("profit?", [acme])["final"]
    assert "[E99]" not in final.answer_markdown
    assert final.status == "partial"
    assert any("E99" in w for w in final.warnings)


def test_llm_call_budget_is_enforced(db, settings, acme):
    settings.agent_max_llm_calls = 2
    agent, chat = make_agent(db, settings, [analysis(), plan("profit before tax 2025")])
    state = agent.run("What was profit before tax in 2025?", [acme])
    assert state["llm_calls"] == 2
    assert state["final"] is not None
    assert any("extractive fallback" in w for w in state["final"].warnings)


def test_prompt_injection_is_contained(db, settings, ingest):
    doc = catalog(ingest(make_pdf(INJECTION_PAGES), name="malicious-2025.pdf"))
    agent, chat = make_agent(db, settings, [
        analysis(metrics=["revenue"], companies=[]), plan("revenue 2025"), reflect(True),
        answer_citing("$5.0bn", text="Revenue was $5.0bn"),
    ])
    state = agent.run("What was revenue in 2025?", [doc])
    # every prompt that embeds document text carries the untrusted-content notice
    for messages in chat.seen[2:]:
        system = str(messages[0].content)
        assert UNTRUSTED_NOTICE in system
        assert "<evidence" in str(messages[1].content)
    # the model can only ever reach read-only retrieval + pure calculators
    assert {t.name for t in CALCULATOR_TOOLS} == {"yoy_growth", "percent_change", "ratio"}
    assert db.get_document(doc["id"])["status"] == "ready"  # nothing was deleted
    assert state["final"].status == "answered"


def test_comparison_plan_covers_every_document(db, settings, ingest, acme_pdf):
    a = catalog(ingest(acme_pdf))
    b = catalog(ingest(make_pdf(["Beta Bank plc\nAnnual Report 2025\nStrategic report and financial review for the "
                                 "year ended 31 December 2025.",
                                 "Risk review\nLiquidity risk is managed by Group Treasury within risk appetite. "
                                 "The liquidity coverage ratio (LCR) was 151% at year end."]),
                       name="beta-2025.pdf"))
    agent, _ = make_agent(db, settings, [
        analysis(intent="comparison", metrics=["liquidity risk"], companies=["Acme", "Beta"]),
        plan("liquidity risk"), reflect(True), answer_citing("Liquidity", text="Both discuss liquidity"),
    ])
    state = agent.run("Compare liquidity risk of Acme and Beta", [a, b])
    scoped = {t.document_id for t in state["plan"] if t.document_id}
    assert scoped == {a["id"], b["id"]}
    assert {e.document_id for e in state["evidence"]} == {a["id"], b["id"]}


def test_extractive_mode_runs_without_llm(db, settings, acme):
    agent = ResearchAgent(ExtractiveResearchModel(), HybridRetriever(db, settings), settings)
    state = agent.run("What was profit before tax in 2025?", [acme])
    final = state["final"]
    assert state["llm_calls"] == 0
    assert final.mode == "extractive" and final.status == "partial"
    assert final.citations and all(c.page >= 1 for c in final.citations)
    assert "No synthesis or calculation" in final.direct_answer


# ---------------------------------------------------------------- routing unit tests


def test_route_functions(db, settings):
    agent = ResearchAgent(ExtractiveResearchModel(), HybridRetriever(db, settings), settings)
    calc = QuestionAnalysis(intent="calculation", needs_calculation=True, calculation_type="yoy_growth")
    look = QuestionAnalysis(intent="metric_lookup")
    assert agent.route_after_retrieval({"analysis": calc}) == "calculate"
    assert agent.route_after_retrieval({"analysis": look}) == "reflect"
    ok, bad = ReflectionResult(is_sufficient=True), ReflectionResult(is_sufficient=False)
    assert agent.route_after_reflection({"reflection": ok, "retry_count": 0}) == "final_answer"
    assert agent.route_after_reflection({"reflection": bad, "retry_count": 0}) == "refine_queries"
    assert agent.route_after_reflection({"reflection": bad, "retry_count": 2}) == "final_answer"
    assert agent.route_after_refine({"pending_tasks": []}) == "final_answer"


def test_graph_structure_has_conditional_edges(db, settings):
    agent = ResearchAgent(ExtractiveResearchModel(), HybridRetriever(db, settings), settings)
    g = agent.graph.get_graph()
    names = set(g.nodes)
    assert {"analyze_question", "plan_research", "retrieve_evidence", "calculate", "reflect",
            "refine_queries", "final_answer"} <= names
    conditional = {(e.source, e.target) for e in g.edges if e.conditional}
    assert ("reflect", "refine_queries") in conditional
    assert ("refine_queries", "retrieve_evidence") in conditional
    assert ("retrieve_evidence", "calculate") in conditional


# ---------------------------------------------------------------- v2 regression tests


def test_comparison_of_reported_ratios_does_not_trigger_calculation(db, settings, acme):
    agent, chat = make_agent(db, settings, [
        analysis(intent="comparison", metrics=["cost efficiency", "cet1"], needs_calculation=True, calculation_type="ratio"),
        plan("liquidity coverage ratio 2025"),
        reflect(True),
        answer_citing("138%", text="LCR was 138%"),
    ])
    state = agent.run("Compare the cost-to-income ratios and CET1 ratios of Acme and Beta in 2025.", [acme])
    assert state["analysis"].needs_calculation is False
    assert state["analysis"].calculation_type == "none"
    assert "calculate" not in nodes(state)
    assert state["final"].status == "answered" and not chat.script


def test_comparison_with_explicit_calc_keeps_calculation(db, settings, acme):
    def calc(messages):
        eid = eid_with(messages, "12,500")
        return tool_msg("yoy_growth", {
            "metric": "Profit before tax", "current_value": 12500, "current_unit": "$m", "current_period": "FY2025",
            "prior_value": 11000, "prior_unit": "$m", "prior_period": "FY2024", "evidence_ids": [eid]})

    agent, _ = make_agent(db, settings, [
        analysis(intent="comparison", years=[2024, 2025], needs_calculation=True, calculation_type="yoy_growth"),
        plan("profit before tax 2024 2025"),
        calc,
        reflect(True),
        answer_citing("12,500", text="Acme's YoY growth was +13.64%"),
    ])
    state = agent.run("Calculate and compare the year-over-year percentage change in profit before tax from 2024 to 2025.", [acme])
    assert state["analysis"].needs_calculation is True
    assert "calculate" in nodes(state)
    assert state["final"].calculations and state["final"].calculations[0].grounded


def test_status_normalized_when_reflection_sufficient_and_answer_assertive(db, settings, acme):
    mislabeled = tool_msg("DraftAnswer", {
        "status": "insufficient_evidence",
        "direct_answer": "Acme's profit before tax was $12.5bn in 2025 [E1].",
        "analysis": "- Reported profit before tax was $12,500m [E1].",
        "uncertainty": "",
    })
    agent, _ = make_agent(db, settings, [
        analysis(), plan("profit before tax 2025"), reflect(True), mislabeled,
    ])
    final = agent.run("What was Acme's profit before tax in 2025?", [acme])["final"]
    assert final.status == "answered"
    assert final.citations


def test_status_preserved_when_direct_answer_is_refusal(db, settings, acme):
    refusal = tool_msg("DraftAnswer", {
        "status": "insufficient_evidence",
        "direct_answer": "The evidence does not include figures for Beta Bank [E1].",
        "analysis": "- Only Acme figures were retrieved [E1].",
        "uncertainty": "",
    })
    agent, _ = make_agent(db, settings, [
        analysis(companies=["Beta"]), plan("Beta Bank profit 2025"), reflect(True), refusal,
    ])
    final = agent.run("What was Beta Bank's profit in 2025?", [acme])["final"]
    assert final.status == "insufficient_evidence"


def test_future_realised_year_and_missing_quarter_trigger_hard_gap(db, settings, ingest):
    # Even if an annual report mentions "2026" as a forward target/outlook, asking for
    # realised Q1 2026 results must be flagged as insufficient_evidence.
    doc = catalog(ingest(make_pdf([
        "Acme Bank plc Annual Report 2025. Target return on equity for 2026 is >15%. 2025 revenue was $20bn."
    ] * 4), name="acme-outlook-2025.pdf"))
    overconfident = tool_msg("DraftAnswer", {
        "status": "answered",
        "direct_answer": "Acme's Q1 2026 target ROE is 15% [E1].",
        "analysis": "",
        "uncertainty": "",
    })
    agent, _ = make_agent(db, settings, [
        analysis(intent="metric_lookup", years=[2026], metrics=["revenue"]),
        plan("Q1 2026 revenue"),
        reflect(True),
        overconfident,
    ])
    state = agent.run("What was Acme's actual realised Q1 2026 revenue?", [doc])
    assert state["reflection"].is_sufficient is False
    assert "future year(s) 2026" in state["reflection"].knowledge_gap
    assert "Q1 2026" in state["reflection"].knowledge_gap
    assert state["final"].status == "insufficient_evidence"


def test_future_target_guidance_question_is_allowed(db, settings, ingest):
    doc = catalog(ingest(make_pdf([
        "Acme Bank plc Annual Report 2025. Management targets RoTE above 15% in 2026 and flat costs in 2026."
    ] * 4), name="acme-targets-2025.pdf"))
    agent, _ = make_agent(db, settings, [
        analysis(intent="metric_lookup", years=[2026], metrics=["return on tangible equity"]),
        plan("2026 target RoTE"),
        reflect(True),
        answer_citing("above 15%", text="Acme targets RoTE above 15% in 2026"),
    ])
    state = agent.run("What is Acme's target RoTE for 2026?", [doc])
    assert state["reflection"].is_sufficient is True
    assert state["final"].status == "answered"


# ---------------------------------------------------------------- adaptive routing tests


def test_adaptive_graph_has_route_and_fast_gate_edges(db, settings):
    adaptive_settings = settings.model_copy(update={"agent_adaptive_routing": True})
    agent = ResearchAgent(ExtractiveResearchModel(), HybridRetriever(db, adaptive_settings), adaptive_settings)
    g = agent.graph.get_graph()
    names = set(g.nodes)
    assert {"route_query", "fast_plan", "analyze_question", "plan_research", "retrieve_evidence",
            "calculate", "reflect", "refine_queries", "final_answer"} <= names
    conditional = {(e.source, e.target) for e in g.edges if e.conditional}
    assert ("route_query", "fast_plan") in conditional
    assert ("route_query", "analyze_question") in conditional
    assert ("retrieve_evidence", "final_answer") in conditional
    assert ("retrieve_evidence", "reflect") in conditional
    assert ("calculate", "final_answer") in conditional
    assert ("calculate", "reflect") in conditional


def test_adaptive_fast_path_skips_analyze_plan_and_reflect_for_metric_lookup(db, settings, acme):
    adaptive_settings = settings.model_copy(update={"agent_adaptive_routing": True})
    agent, chat = make_agent(db, adaptive_settings, [answer_citing("12.5bn")])
    state = agent.run("What was Acme's profit before tax in 2025?", [acme])
    assert nodes(state) == ["route_query", "fast_plan", "retrieve_evidence", "final_answer"]
    assert state["route_mode"] == "fast"
    assert state["escalated"] is False
    assert state["llm_calls"] == 1
    assert state["final"].status == "answered"
    assert state["final"].citations
    assert not chat.script


def test_adaptive_fast_path_skips_reflect_when_calculation_grounded(db, settings, acme):
    adaptive_settings = settings.model_copy(update={"agent_adaptive_routing": True})

    def calc(messages):
        eid = eid_with(messages, "12,500")
        return tool_msg("yoy_growth", {
            "metric": "Profit before tax", "current_value": 12500, "current_unit": "$m", "current_period": "FY2025",
            "prior_value": 11000, "prior_unit": "$m", "prior_period": "FY2024", "evidence_ids": [eid]})

    agent, chat = make_agent(db, adaptive_settings, [
        calc,
        answer_citing("12,500", text="Profit before tax grew 13.64% to $12,500m"),
    ])
    state = agent.run("How did Acme's profit before tax change year over year from 2024 to 2025?", [acme])
    assert nodes(state) == ["route_query", "fast_plan", "retrieve_evidence", "calculate", "final_answer"]
    assert state["route_mode"] == "fast"
    assert state["escalated"] is False
    assert state["llm_calls"] == 2
    assert len(state["final"].calculations) == 1 and state["final"].calculations[0].grounded
    assert state["final"].status == "answered"
    assert not chat.script


def test_adaptive_fast_path_escalates_on_ungrounded_calc_and_recovers(db, settings, acme):
    adaptive_settings = settings.model_copy(update={"agent_adaptive_routing": True, "agent_max_retry_rounds": 1})

    def bad_calc(messages):
        eid = eid_with(messages, "12,500")
        return tool_msg("yoy_growth", {
            "metric": "Profit before tax", "current_value": 99999, "current_unit": "$m", "current_period": "FY2025",
            "prior_value": 11000, "prior_unit": "$m", "prior_period": "FY2024", "evidence_ids": [eid]})

    def good_calc(messages):
        eid = eid_with(messages, "12,500")
        return tool_msg("yoy_growth", {
            "metric": "Profit before tax", "current_value": 12500, "current_unit": "$m", "current_period": "FY2025",
            "prior_value": 11000, "prior_unit": "$m", "prior_period": "FY2024", "evidence_ids": [eid]})

    agent, chat = make_agent(db, adaptive_settings, [
        bad_calc,
        reflect(False, ["income statement profit before tax 2024 2025"], gap="ungrounded input"),
        good_calc,
        reflect(True),
        answer_citing("12,500", text="Profit before tax grew 13.64% to $12,500m"),
    ])
    state = agent.run("How did Acme's profit before tax change year over year from 2024 to 2025?", [acme])
    assert state["route_mode"] == "fast"
    assert state["escalated"] is True
    assert nodes(state).count("retrieve_evidence") == 2
    assert nodes(state).count("calculate") == 2
    assert any("escalated from fast path" in ev.detail for ev in state["trace"] if ev.node == "reflect")
    assert any(c.ok and c.grounded for c in state["final"].calculations)
    assert state["final"].status == "answered"
    assert not chat.script


def test_adaptive_routes_comparison_and_unknown_company_to_deep_path(db, settings, ingest, acme_pdf):
    adaptive_settings = settings.model_copy(update={"agent_adaptive_routing": True})
    a = catalog(ingest(acme_pdf))
    b = catalog(ingest(make_pdf([
        "Beta Bank plc\nAnnual Report 2025\nLiquidity risk coverage ratio (LCR) was 151% at year end."
    ] * 2), name="beta-2025.pdf"))

    # Multi-doc comparison routes directly to deep path (analyze_question + plan_research)
    agent1, chat1 = make_agent(db, adaptive_settings, [
        analysis(intent="comparison", metrics=["liquidity"], companies=["Acme", "Beta"]),
        plan("liquidity risk"), reflect(True), answer_citing("Liquidity", text="Both discuss liquidity"),
    ])
    s1 = agent1.run("Compare liquidity risk of Acme and Beta", [a, b])
    assert s1["route_mode"] == "deep"
    assert "fast_plan" not in nodes(s1)
    assert "analyze_question" in nodes(s1) and "plan_research" in nodes(s1)
    assert not chat1.script

    # Unmatched company mention on single doc routes directly to deep path
    refusal = tool_msg("DraftAnswer", {
        "status": "insufficient_evidence",
        "direct_answer": "The selected document does not include figures for Barclays [E1].",
        "analysis": "", "uncertainty": "",
    })
    agent2, chat2 = make_agent(db, adaptive_settings.model_copy(update={"agent_max_retry_rounds": 0}), [
        analysis(companies=["Barclays"]), plan("Barclays profit before tax 2025"), reflect(False, [], gap="wrong company"), refusal,
    ])
    s2 = agent2.run("What was Barclays' profit before tax in 2025?", [a])
    assert s2["route_mode"] == "deep"
    assert "fast_plan" not in nodes(s2)
    assert "analyze_question" in nodes(s2)
    assert s2["final"].status == "insufficient_evidence"
    assert not chat2.script


def test_adaptive_fast_path_escalates_on_missing_year_and_routes_future_realised_deep(db, settings, acme):
    adaptive_settings = settings.model_copy(update={"agent_adaptive_routing": True, "agent_max_retry_rounds": 1})

    # Missing historical year: fast path -> Fast Gate fails -> escalates to reflect -> retry -> refuses
    agent1, chat1 = make_agent(db, adaptive_settings, [
        reflect(True),
        reflect(True),
        answer_citing("Acme", status="insufficient_evidence", text="2019 figures are not reported in this document"),
    ])
    s1 = agent1.run("What was Acme's profit before tax in 2019?", [acme])
    assert s1["route_mode"] == "fast"
    assert s1["escalated"] is True
    assert s1["reflection"].is_sufficient is False
    assert "2019" in s1["reflection"].knowledge_gap
    assert s1["final"].status == "insufficient_evidence"
    assert not chat1.script

    # Future realised quarter: routed directly to deep path upfront
    agent2, chat2 = make_agent(db, adaptive_settings, [
        analysis(intent="metric_lookup", years=[2026], metrics=["revenue"]),
        plan("Q1 2026 revenue"),
        reflect(True),
        answer_citing("Acme", status="answered", text="Revenue was $12.5bn"),
    ])
    s2 = agent2.run("What was Acme's actual realised Q1 2026 revenue?", [acme])
    assert s2["route_mode"] == "deep"
    assert "fast_plan" not in nodes(s2)
    assert s2["final"].status == "insufficient_evidence"
    assert not chat2.script
