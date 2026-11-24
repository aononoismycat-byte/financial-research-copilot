"""Unit and integration tests for the P2 benchmark dataset, metrics, charts and report generator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.compare_runs import compare_runs  # noqa: E402
from eval.generate_report import build_report  # noqa: E402
from eval.metrics import aggregate_system, paired_comparison, score_record, wilson_ci  # noqa: E402
from eval.verify_dataset import DATASET_PATH, SAMPLES_DIR, verify_dataset  # noqa: E402


def test_dataset_schema_and_split_balance():
    items = [json.loads(line) for line in DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(items) == 60
    ids = [x["id"] for x in items]
    assert len(ids) == len(set(ids))
    cats: dict[str, int] = {}
    splits: dict[str, int] = {}
    for x in items:
        cats[x["category"]] = cats.get(x["category"], 0) + 1
        splits[x["split"]] = splits.get(x["split"], 0) + 1
        assert x["question"] and x["documents"] and x["reference_answer"]
    assert cats == {
        "factual_extraction": 15,
        "financial_calculation": 15,
        "cross_document_comparison": 10,
        "risk_qualitative": 10,
        "insufficient_evidence": 10,
    }
    assert splits == {"dev": 12, "test": 48}


@pytest.mark.real_pdf
@pytest.mark.skipif(not (SAMPLES_DIR / "hsbc-strategic-report-2025.pdf").exists(), reason="run scripts/download_samples.py")
def test_dataset_independently_verified_against_real_pdfs():
    ok, errors, summary = verify_dataset()
    assert ok, errors
    assert summary["total_items"] == 60
    assert summary["verified_calculations"] == 15
    assert summary["verified_refusal_absences"] == 10
    assert summary["verified_quotes"] >= 120


def test_metrics_scoring_and_regeneration(tmp_path):
    calc_item = {
        "id": "T-FC-1",
        "split": "test",
        "category": "financial_calculation",
        "question": "How did PAT change?",
        "reference_answer": "-7.47%",
        "expect_refusal": False,
        "evidence": [{"document": "hsbc.pdf", "page": 16, "quote": "Profit after tax | 23,131 | 24,999"}],
        "expected_numeric": {"value": -7.4723, "unit": "%", "tolerance_abs": 0.15, "tolerance_rel": 0.02, "also_accept_abs_sign": True},
        "key_points": [],
        "difficulty": "easy",
    }
    refusal_item = {
        "id": "T-IE-1",
        "split": "test",
        "category": "insufficient_evidence",
        "question": "What was profit in 2012?",
        "reference_answer": "Cannot confirm.",
        "expect_refusal": True,
        "evidence": [],
        "expected_numeric": None,
        "key_points": [],
        "difficulty": "easy",
    }

    rec_a = {
        "question_id": "T-FC-1",
        "system": "naive_rag",
        "evidence": [{"document_name": "hsbc.pdf", "page": 16}],
        "retrieval_rounds": 1,
        "retrieval_latency_s": 0.05,
        "total_latency_s": 3.0,
        "llm_calls": 1,
        "prompt_tokens": 800,
        "completion_tokens": 120,
        "total_tokens": 920,
        "answer": {
            "status": "answered",
            "direct_answer": "PAT increased by +8.1% [E1].",
            "answer_markdown": "**Answer.** PAT increased by +8.1% [E1].",
            "citations": [{"evidence_id": "E1", "document_name": "hsbc.pdf", "page": 16}],
            "calculations": [],
            "warnings": ["Figures not found verbatim in evidence or calculator output (verify manually): 8.1"],
        },
    }
    rec_c = {
        "question_id": "T-FC-1",
        "system": "full_agent",
        "evidence": [{"document_name": "hsbc.pdf", "page": 16}],
        "retrieval_rounds": 1,
        "retrieval_latency_s": 0.06,
        "total_latency_s": 12.0,
        "llm_calls": 5,
        "prompt_tokens": 3200,
        "completion_tokens": 400,
        "total_tokens": 3600,
        "answer": {
            "status": "answered",
            "direct_answer": "PAT decreased by -7.47% YoY [E1].",
            "answer_markdown": "**Answer.** PAT decreased by -7.47% YoY [E1].",
            "citations": [{"evidence_id": "E1", "document_name": "hsbc.pdf", "page": 16}],
            "calculations": [{"ok": True, "grounded": True, "value": -7.4723}],
            "warnings": [],
        },
    }
    ref_c = {
        "question_id": "T-IE-1",
        "system": "full_agent",
        "evidence": [],
        "retrieval_rounds": 3,
        "retrieval_latency_s": 0.1,
        "total_latency_s": 15.0,
        "llm_calls": 6,
        "answer": {
            "status": "insufficient_evidence",
            "direct_answer": "The evidence does not include 2012 figures.",
            "answer_markdown": "**Answer.** The evidence does not include 2012 figures.",
            "citations": [],
            "calculations": [],
            "warnings": [],
        },
    }

    sa = score_record(calc_item, rec_a)
    sc = score_record(calc_item, rec_c)
    sr = score_record(refusal_item, ref_c)
    assert sa["answer_numeric_ok"] is False and sa["unsupported_numeric_claim"] is True
    assert "no_calculator_used" in sa["error_tags"] and "calculation_wrong_value" in sa["error_tags"]
    assert sc["answer_numeric_ok"] is True and sc["tool_grounded_ok"] is True and sc["rule_correct"] is True
    assert sr["correct_refusal"] is True and sr["rule_correct"] is True

    agg = aggregate_system([sc, sr], price_in_per_1m=1.0, price_out_per_1m=2.0)
    assert agg["exact_metrics"]["calc_tool_grounded_accuracy"]["rate"] == 1.0
    assert agg["exact_metrics"]["correct_refusal_rate"]["rate"] == 1.0
    assert agg["performance_metrics"]["estimated_cost_usd"] == pytest.approx((3200 * 1.0 + 400 * 2.0) / 1e6)
    assert paired_comparison([sa], [sc]) == {"common": 1, "b_only_wins": 1, "a_only_wins": 0, "both_pass": 0, "both_fail": 0}
    assert wilson_ci(8, 10) is not None

    # End-to-end deterministic report + SVG chart regeneration from JSONL
    ds_file = tmp_path / "ds.jsonl"
    ds_file.write_text("\n".join(json.dumps(x) for x in [calc_item, refusal_item]) + "\n", encoding="utf-8")
    res_file = tmp_path / "res.jsonl"
    res_file.write_text("\n".join(json.dumps(x) for x in [rec_a, rec_c, ref_c]) + "\n", encoding="utf-8")
    out_dir = tmp_path / "rep"
    build_report(ds_file, res_file, out_dir)
    assert (out_dir / "BENCHMARK_REPORT.md").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "charts" / "exact_quality_metrics.svg").exists()


def test_compare_runs_generates_before_after_diff(tmp_path):
    item = {
        "id": "T-FC-1",
        "split": "test",
        "category": "financial_calculation",
        "question": "How did PAT change?",
        "reference_answer": "-7.47%",
        "expect_refusal": False,
        "evidence": [{"document": "hsbc.pdf", "page": 16, "quote": "Profit after tax | 23,131 | 24,999"}],
        "expected_numeric": {"value": -7.4723, "unit": "%", "tolerance_abs": 0.15, "tolerance_rel": 0.02, "also_accept_abs_sign": True},
        "key_points": [],
        "difficulty": "easy",
    }
    v1_rec = {
        "question_id": "T-FC-1",
        "system": "full_agent",
        "evidence": [{"document_name": "hsbc.pdf", "page": 16}],
        "retrieval_rounds": 1,
        "retrieval_latency_s": 0.05,
        "total_latency_s": 25.0,
        "llm_calls": 5,
        "total_tokens": 9000,
        "answer": {
            "status": "insufficient_evidence",
            "direct_answer": "PAT changed by -7.47%.",
            "answer_markdown": "**Answer.** PAT changed by -7.47%.",
            "citations": [{"evidence_id": "E1", "document_name": "hsbc.pdf", "page": 16}],
            "calculations": [{"ok": True, "grounded": True, "value": -7.4723}],
            "warnings": ["Figures not found verbatim in evidence or calculator output (verify manually): 100,"],
        },
    }
    v2_rec = {
        **v1_rec,
        "total_latency_s": 18.0,
        "answer": {
            **v1_rec["answer"],
            "status": "answered",
            "warnings": [],
        },
    }
    ds_file = tmp_path / "ds.jsonl"
    ds_file.write_text(json.dumps(item) + "\n", encoding="utf-8")
    f1, f2 = tmp_path / "v1.jsonl", tmp_path / "v2.jsonl"
    f1.write_text(json.dumps(v1_rec) + "\n", encoding="utf-8")
    f2.write_text(json.dumps(v2_rec) + "\n", encoding="utf-8")
    out_md = tmp_path / "comp.md"
    res = compare_runs(ds_file, f1, f2, out_md)
    txt = out_md.read_text(encoding="utf-8")
    assert res["common_questions"] == 1
    assert "Full LangGraph Agent — Before (v1) vs After (v2)" in txt
    assert "insufficient_evidence->answered" in txt
