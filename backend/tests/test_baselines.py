"""Tests for evaluation configurations A (naive_rag), B (rag_tools) and C (full_agent).

Uses ``ScriptedChatModel`` (MOCK) and ``ExtractiveResearchModel`` to verify that:
- A executes strictly 1 retrieval, 0 tools, 0 planning/reflection/retries, 1 LLM call.
- B executes strictly 1 retrieval, calls shared deterministic calculators & grounding,
  and never performs reflection or retries.
- C runs the full LangGraph agent and exposes the same ``EvalRunResult`` schema.
- Token usage metadata is captured accurately across calls.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage

from app.agent.baselines import run_eval_system
from app.agent.models import ExtractiveResearchModel, LLMResearchModel
from app.retrieval.retriever import HybridRetriever
from tests.conftest import ScriptedChatModel, catalog, tool_msg
from tests.test_agent_graph import analysis, answer_citing, eid_with, plan, reflect


def _with_usage(msg: AIMessage, inp: int, out: int) -> AIMessage:
    msg.usage_metadata = {"input_tokens": inp, "output_tokens": out, "total_tokens": inp + out}
    return msg


@pytest.fixture
def acme(ingest, acme_pdf):
    return catalog(ingest(acme_pdf))


def test_naive_rag_single_retrieval_no_tools_no_retry(db, settings, acme):
    def ans(messages):
        eid = eid_with(messages, "12.5bn")
        return _with_usage(
            tool_msg("DraftAnswer", {"status": "answered", "direct_answer": f"Profit before tax was $12.5bn [{eid}].",
                                     "analysis": "", "uncertainty": ""}),
            120,
            35,
        )

    chat = ScriptedChatModel(script=[ans])
    model = LLMResearchModel(chat, model_name="mock")
    res = run_eval_system("naive_rag", "How did profit before tax change YoY in 2025?", [acme],
                          model, HybridRetriever(db, settings), settings)
    assert res.system == "naive_rag"
    assert res.retrieval_rounds == 1
    assert res.llm_calls == 1
    assert res.answer.calculations == []  # A never runs calculation tools
    assert res.answer.status == "answered" and res.answer.citations
    assert res.prompt_tokens == 120 and res.completion_tokens == 35 and res.total_tokens == 155
    assert res.retrieval_latency_s >= 0 and res.total_latency_s >= res.retrieval_latency_s
    assert not chat.script


def test_rag_tools_runs_calculator_and_grounding_without_retry(db, settings, acme):
    def calc(messages):
        eid = eid_with(messages, "12,500")
        return _with_usage(
            tool_msg("yoy_growth", {
                "metric": "Profit before tax", "current_value": 12500, "current_unit": "$m", "current_period": "FY2025",
                "prior_value": 11000, "prior_unit": "$m", "prior_period": "FY2024", "evidence_ids": [eid]}),
            200,
            40,
        )

    def ans(messages):
        eid = eid_with(messages, "12,500")
        return _with_usage(
            tool_msg("DraftAnswer", {"status": "answered", "direct_answer": f"PBT rose 13.64% [{eid}].",
                                     "analysis": "", "uncertainty": ""}),
            250,
            30,
        )

    chat = ScriptedChatModel(script=[calc, ans])
    model = LLMResearchModel(chat, model_name="mock")
    res = run_eval_system("rag_tools", "How did profit before tax change year over year?", [acme],
                          model, HybridRetriever(db, settings), settings)
    assert res.system == "rag_tools"
    assert res.retrieval_rounds == 1  # strictly no retries
    assert res.llm_calls == 2  # calc + answer only (no analyze/plan/reflect)
    assert len(res.answer.calculations) == 1
    assert res.answer.calculations[0].ok and res.answer.calculations[0].grounded
    assert res.answer.calculations[0].value == pytest.approx(13.636364, rel=1e-6)
    assert res.prompt_tokens == 450 and res.completion_tokens == 70 and res.total_tokens == 520
    assert not chat.script


def test_rag_tools_skips_calc_on_qualitative_question(db, settings, acme):
    def ans(messages):
        eid = eid_with(messages, "Liquidity")
        return tool_msg("DraftAnswer", {"status": "answered", "direct_answer": f"Liquidity risk is key [{eid}].",
                                        "analysis": "", "uncertainty": ""})

    chat = ScriptedChatModel(script=[ans])
    res = run_eval_system("rag_tools", "What are the principal risks mentioned?", [acme],
                          LLMResearchModel(chat, model_name="mock"), HybridRetriever(db, settings), settings)
    assert res.llm_calls == 1 and res.answer.calculations == []


def test_full_agent_wrapper_matches_eval_schema(db, settings, acme):
    chat = ScriptedChatModel(script=[
        _with_usage(analysis(), 80, 20),
        _with_usage(plan("profit before tax 2025"), 90, 25),
        _with_usage(reflect(True), 150, 30),
        _with_usage(answer_citing("12.5bn")(
            # delay evaluation via callable below
            []
        ) if False else AIMessage(content=""), 0, 0),
    ])
    # Replace last entry with actual callable that inspects messages
    chat.script[-1] = lambda msgs: _with_usage(answer_citing("12.5bn")(msgs), 180, 40)
    res = run_eval_system("full_agent", "What was Acme's profit before tax in 2025?", [acme],
                          LLMResearchModel(chat, model_name="mock"), HybridRetriever(db, settings), settings)
    assert res.system == "full_agent"
    assert res.retrieval_rounds == 1 and res.llm_calls == 4
    assert res.prompt_tokens == 500 and res.completion_tokens == 115 and res.total_tokens == 615
    assert res.evidence and res.answer.citations


@pytest.mark.parametrize("sys_id", ["naive_rag", "rag_tools", "full_agent", "adaptive_agent"])
def test_all_three_systems_run_in_extractive_mode(db, settings, acme, sys_id):
    res = run_eval_system(sys_id, "What is the liquidity coverage ratio?", [acme],
                          ExtractiveResearchModel(), HybridRetriever(db, settings), settings)
    assert res.system == sys_id
    assert res.llm_calls == 0
    assert res.prompt_tokens is None
    assert res.evidence and res.answer.citations


def test_adaptive_agent_eval_wrapper_fast_and_escalated(db, settings, acme):
    # Clean single-doc factual lookup takes Fast-Path (1 LLM call, route_mode='fast')
    chat_fast = ScriptedChatModel(script=[lambda msgs: _with_usage(answer_citing("12.5bn")(msgs), 140, 30)])
    res_fast = run_eval_system("adaptive_agent", "What was Acme's profit before tax in 2025?", [acme],
                               LLMResearchModel(chat_fast, model_name="mock"), HybridRetriever(db, settings), settings)
    assert res_fast.system == "adaptive_agent"
    assert res_fast.route_mode == "fast"
    assert res_fast.retrieval_rounds == 1
    assert res_fast.llm_calls == 1
    assert res_fast.prompt_tokens == 140 and res_fast.completion_tokens == 30 and res_fast.total_tokens == 170
    assert res_fast.answer.status == "answered" and res_fast.answer.citations
    assert not chat_fast.script

    # Missing year escalates from fast path into reflection (route_mode='fast_escalated')
    esc_settings = settings.model_copy(update={"agent_max_retry_rounds": 1})
    chat_esc = ScriptedChatModel(script=[
        _with_usage(reflect(True), 120, 25),
        _with_usage(reflect(True), 130, 25),
        lambda msgs: _with_usage(
            answer_citing("Acme", status="insufficient_evidence", text="2019 is not reported")(msgs), 150, 30
        ),
    ])
    res_esc = run_eval_system("adaptive_agent", "What was Acme's profit before tax in 2019?", [acme],
                              LLMResearchModel(chat_esc, model_name="mock"), HybridRetriever(db, esc_settings), esc_settings)
    assert res_esc.system == "adaptive_agent"
    assert res_esc.route_mode == "fast_escalated"
    assert res_esc.answer.status == "insufficient_evidence"
    assert not chat_esc.script


def test_heuristic_comparison_of_reported_kpis_vs_explicit_calculation():
    from app.agent import heuristics

    docs = [{"id": "d1", "company": "Bank A"}, {"id": "d2", "company": "Bank B"}]
    a1 = heuristics.heuristic_analysis(
        "Compare the cost-to-income ratios and Wealth growth reported by Bank A and Bank B in 2025.", docs
    )
    assert a1.intent == "comparison" and a1.needs_calculation is False and a1.calculation_type == "none"

    a2 = heuristics.heuristic_analysis("Calculate the YoY growth in profit before tax from 2024 to 2025.", docs[:1])
    assert a2.needs_calculation is True and a2.calculation_type == "yoy_growth"
