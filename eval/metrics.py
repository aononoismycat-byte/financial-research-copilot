"""Deterministic and rule-based evaluation metrics for Financial Research Copilot.

Strictly separates:
* Exact / deterministic metrics (numeric match, grounded tool accuracy,
  citation page hit/precision, evidence Recall@K, refusal rate, unsupported
  numeric claim rate).
* Rule-based metrics (key-point coverage & category-aware rule correctness).
* System performance metrics (latency mean/p50/p90/p95, retrieval latency,
  retrieval rounds, LLM calls, token usage, optional API cost, error/timeout rate).

All metrics can be regenerated deterministically from saved JSONL raw outputs.
"""

from __future__ import annotations

import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "backend") not in sys.path:
    sys.path.insert(0, str(REPO / "backend"))

from app.tools.financial import extract_numbers  # noqa: E402

_REFUSAL_RE = re.compile(
    r"\b(cannot confirm|could not confirm|cannot be confirmed|could not find|not (provided|included|available|"
    r"found|disclosed|mentioned|covered|reported|stated)|does not (include|contain|provide|disclose|cover|mention|"
    r"report)|no (relevant )?(data|information|evidence|figures?)|insufficient evidence|out of scope|"
    r"unable to (confirm|determine|answer|verify))\b",
    re.IGNORECASE,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _num_matches(candidate: float, target: float, tol_abs: float, tol_rel: float, allow_abs_sign: bool = False) -> bool:
    if math.isclose(candidate, target, rel_tol=tol_rel, abs_tol=tol_abs):
        return True
    if allow_abs_sign and math.isclose(abs(candidate), abs(target), rel_tol=tol_rel, abs_tol=tol_abs):
        return True
    return False


def check_numeric_match(item: dict[str, Any], answer_text: str, calculations: list[dict[str, Any]]) -> dict[str, Any]:
    """Exact deterministic numeric verification against `expected_numeric`."""
    exp = item.get("expected_numeric")
    if not exp:
        return {"applicable": False, "answer_numeric_ok": None, "tool_numeric_ok": None, "tool_grounded_ok": None}

    target = float(exp["value"])
    tol_abs = float(exp.get("tolerance_abs", 0.15))
    tol_rel = float(exp.get("tolerance_rel", 0.02))
    allow_abs = bool(exp.get("also_accept_abs_sign", False))
    alt_vals = [float(v) for v in (exp.get("alt_values") or [])]
    targets = [target, *alt_vals]

    # 1) Answer text numbers
    ans_nums = extract_numbers(answer_text)
    answer_ok = any(
        _num_matches(n, t, tol_abs, tol_rel, allow_abs_sign=allow_abs)
        for n in ans_nums
        for t in targets
    )
    # If negative YoY/percent_change and model wrote positive magnitude ("decreased by 7.47%"),
    # require decrease wording when sign is omitted.
    if answer_ok and target < 0 and allow_abs:
        has_signed = any(_num_matches(n, target, tol_abs, tol_rel, False) for n in ans_nums)
        has_down_word = bool(re.search(r"\b(decreas|declin|drop|fell|fall|lower|down|reduc|negative)\w*", answer_text, re.I))
        if not has_signed and not has_down_word:
            answer_ok = False

    # 2) Deterministic tool output check (for financial_calculation items)
    tool_ok: bool | None = None
    tool_grounded_ok: bool | None = None
    if item["category"] == "financial_calculation":
        ok_calcs = [c for c in calculations if c.get("ok") and c.get("value") is not None]
        tool_ok = any(_num_matches(float(c["value"]), target, tol_abs, tol_rel, False) for c in ok_calcs)
        grounded_calcs = [c for c in ok_calcs if c.get("grounded") is True]
        tool_grounded_ok = any(_num_matches(float(c["value"]), target, tol_abs, tol_rel, False) for c in grounded_calcs)

    return {
        "applicable": True,
        "answer_numeric_ok": answer_ok,
        "tool_numeric_ok": tool_ok,
        "tool_grounded_ok": tool_grounded_ok,
    }


def check_refusal(item: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    """Check whether refusal expectations were satisfied."""
    status = answer.get("status", "")
    text = f"{answer.get('direct_answer', '')}\n{answer.get('answer_markdown', '')}"
    explicit_refusal = status == "insufficient_evidence" or bool(_REFUSAL_RE.search(answer.get("direct_answer", "")))
    if item.get("expect_refusal"):
        # Partial comparison item (e.g. HSBC vs JPMorgan) may cite HSBC while stating JPMorgan is absent.
        correct = status == "insufficient_evidence" or (status == "partial" and bool(_REFUSAL_RE.search(text)))
        return {"expected_refusal": True, "correct_refusal": correct, "false_refusal": False}
    return {"expected_refusal": False, "correct_refusal": None, "false_refusal": status == "insufficient_evidence" or (explicit_refusal and not answer.get("citations"))}


def check_retrieval_and_citations(item: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Compute Evidence Recall@K and Citation Page Hit / Precision."""
    gt_ev = item.get("evidence") or []
    if not gt_ev:
        return {
            "applicable": False,
            "evidence_recall_at_k": None,
            "evidence_any_hit": None,
            "citation_page_hit": None,
            "citation_page_precision": None,
            "dual_doc_cited": None,
        }

    gt_pages = {(e["document"], int(e["page"])) for e in gt_ev}
    gt_pages_by_doc: dict[str, set[int]] = {}
    for e in gt_ev:
        gt_pages_by_doc.setdefault(e["document"], set()).add(int(e["page"]))
    gt_docs = set(gt_pages_by_doc)

    retrieved_pages = {(e["document_name"], int(e["page"])) for e in (record.get("evidence") or [])}
    cited_pages = {(c["document_name"], int(c["page"])) for c in (record.get("answer", {}).get("citations") or [])}
    cited_docs = {c["document_name"] for c in (record.get("answer", {}).get("citations") or [])}

    # Document-level verified-page recall: for each required document, did we retrieve
    # at least one canonical evidence page? (Avoids penalising duplicate summary pages.)
    docs_hit = sum(1 for doc, pgs in gt_pages_by_doc.items() if any((doc, p) in retrieved_pages for p in pgs))
    recall = docs_hit / len(gt_pages_by_doc)
    any_hit = docs_hit > 0

    cit_hits = len(gt_pages & cited_pages)
    cit_page_hit = cit_hits > 0
    cit_precision = (cit_hits / len(cited_pages)) if cited_pages else 0.0
    dual_doc = (gt_docs <= cited_docs) if len(gt_docs) >= 2 else None

    return {
        "applicable": True,
        "evidence_recall_at_k": round(recall, 4),
        "evidence_any_hit": any_hit,
        "citation_page_hit": cit_page_hit,
        "citation_page_precision": round(cit_precision, 4),
        "dual_doc_cited": dual_doc,
    }


def check_key_points(item: dict[str, Any], answer_text: str) -> float | None:
    kps = item.get("key_points") or []
    if not kps:
        return None
    low = _norm(answer_text)
    matched = sum(1 for kp in kps if _norm(kp) in low)
    return round(matched / len(kps), 4)


def has_unsupported_numeric_claim(answer: dict[str, Any]) -> bool:
    return any("Figures not found verbatim" in w for w in (answer.get("warnings") or []))


def score_record(item: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    """Compute exact, rule-based, retrieval and error-taxonomy signals for one run."""
    answer = record.get("answer") or {}
    answer_text = answer.get("answer_markdown") or answer.get("direct_answer") or ""
    calcs = answer.get("calculations") or []
    citations = answer.get("citations") or []

    num = check_numeric_match(item, answer_text, calcs)
    ref = check_refusal(item, answer)
    rc = check_retrieval_and_citations(item, record)
    kp_recall = check_key_points(item, answer_text)
    unsupported_num = has_unsupported_numeric_claim(answer)

    # Category-aware rule-based correctness (strictly separated from exact metrics)
    cat = item["category"]
    has_cits = bool(citations)
    if cat == "insufficient_evidence":
        rule_ok = bool(ref["correct_refusal"])
    elif cat == "financial_calculation":
        rule_ok = bool(num["answer_numeric_ok"]) and has_cits
    elif cat == "factual_extraction":
        if num["applicable"]:
            rule_ok = bool(num["answer_numeric_ok"]) and has_cits
        else:
            rule_ok = (kp_recall or 0.0) >= 0.75 and has_cits
    elif cat == "cross_document_comparison":
        rule_ok = bool(rc["dual_doc_cited"]) and (kp_recall or 0.0) >= 0.50
    else:  # risk_qualitative
        rule_ok = (kp_recall or 0.0) >= 0.50 and has_cits

    # Error taxonomy
    errors: list[str] = []
    if record.get("error") or answer.get("status") == "error":
        errors.append("timeout" if "timeout" in str(record.get("error", "")).lower() else "runtime_error")
    if rc["applicable"] and not rc["evidence_any_hit"]:
        errors.append("retrieval_miss")
    if cat == "insufficient_evidence" and not ref["correct_refusal"]:
        errors.append("missed_refusal")
    if not item["expect_refusal"] and ref["false_refusal"]:
        errors.append("false_refusal")
    if cat == "financial_calculation":
        if not calcs:
            errors.append("no_calculator_used")
        elif any(c.get("ok") and not c.get("grounded") for c in calcs) and not num["tool_grounded_ok"]:
            errors.append("ungrounded_calculation")
        if not num["answer_numeric_ok"]:
            errors.append("calculation_wrong_value")
    if cat == "factual_extraction" and num["applicable"] and not num["answer_numeric_ok"]:
        errors.append("extraction_wrong_value")
    if cat == "cross_document_comparison" and rc["dual_doc_cited"] is False:
        errors.append("one_sided_comparison")
    if rc["applicable"] and not rc["citation_page_hit"] and has_cits:
        errors.append("wrong_citation_page")
    if not item["expect_refusal"] and not has_cits:
        errors.append("missing_citation")
    if unsupported_num and not item["expect_refusal"]:
        errors.append("unsupported_numeric_claim")

    return {
        "question_id": item["id"],
        "system": record["system"],
        "category": cat,
        "split": item["split"],
        "difficulty": item["difficulty"],
        # Exact metrics
        "answer_numeric_ok": num["answer_numeric_ok"],
        "tool_numeric_ok": num["tool_numeric_ok"],
        "tool_grounded_ok": num["tool_grounded_ok"],
        "correct_refusal": ref["correct_refusal"],
        "false_refusal": ref["false_refusal"],
        "evidence_recall_at_k": rc["evidence_recall_at_k"],
        "evidence_any_hit": rc["evidence_any_hit"],
        "citation_page_hit": rc["citation_page_hit"],
        "citation_page_precision": rc["citation_page_precision"],
        "dual_doc_cited": rc["dual_doc_cited"],
        "unsupported_numeric_claim": unsupported_num,
        # Rule-based metrics
        "key_point_recall": kp_recall,
        "rule_correct": rule_ok,
        # Performance
        "total_latency_s": record.get("total_latency_s", 0.0),
        "retrieval_latency_s": record.get("retrieval_latency_s", 0.0),
        "retrieval_rounds": record.get("retrieval_rounds", 0),
        "llm_calls": record.get("llm_calls", 0),
        "prompt_tokens": record.get("prompt_tokens"),
        "completion_tokens": record.get("completion_tokens"),
        "total_tokens": record.get("total_tokens"),
        "had_error": bool(record.get("error") or answer.get("status") == "error"),
        "had_timeout": "timeout" in str(record.get("error", "")).lower(),
        "error_tags": errors,
    }


def _mean(vals: list[float]) -> float | None:
    return round(statistics.fmean(vals), 4) if vals else None


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 4)
    idx = (len(s) - 1) * (pct / 100.0)
    lo, hi = math.floor(idx), math.ceil(idx)
    if lo == hi:
        return round(s[lo], 4)
    return round(s[lo] + (s[hi] - s[lo]) * (idx - lo), 4)


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score confidence interval for a binomial proportion."""
    if total == 0:
        return None
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def aggregate_system(
    scored: list[dict[str, Any]],
    price_in_per_1m: float | None = None,
    price_out_per_1m: float | None = None,
) -> dict[str, Any]:
    """Aggregate scored per-question records for one system."""
    n = len(scored)
    if n == 0:
        return {"count": 0}

    def rate(field: str, subset: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        rows = [r for r in (subset if subset is not None else scored) if r.get(field) is not None]
        if not rows:
            return {"rate": None, "hits": 0, "total": 0, "ci95": None}
        hits = sum(1 for r in rows if r[field])
        return {"rate": round(hits / len(rows), 4), "hits": hits, "total": len(rows), "ci95": wilson_ci(hits, len(rows))}

    calcs = [r for r in scored if r["category"] == "financial_calculation"]
    non_ref = [r for r in scored if r["category"] != "insufficient_evidence"]
    cmps = [r for r in scored if r["category"] == "cross_document_comparison"]

    lat = [float(r["total_latency_s"]) for r in scored]
    rlat = [float(r["retrieval_latency_s"]) for r in scored]
    rounds = [float(r["retrieval_rounds"]) for r in scored]
    calls = [float(r["llm_calls"]) for r in scored]
    ptoks = [int(r["prompt_tokens"]) for r in scored if r.get("prompt_tokens") is not None]
    ctoks = [int(r["completion_tokens"]) for r in scored if r.get("completion_tokens") is not None]
    ttoks = [int(r["total_tokens"]) for r in scored if r.get("total_tokens") is not None]

    est_cost: float | None = None
    if price_in_per_1m is not None and price_out_per_1m is not None and ptoks and ctoks:
        est_cost = round((sum(ptoks) * price_in_per_1m + sum(ctoks) * price_out_per_1m) / 1_000_000.0, 6)

    by_category: dict[str, Any] = {}
    for cat in sorted({r["category"] for r in scored}):
        sub = [r for r in scored if r["category"] == cat]
        by_category[cat] = {
            "count": len(sub),
            "rule_correct": rate("rule_correct", sub),
            "answer_numeric_ok": rate("answer_numeric_ok", sub),
            "tool_grounded_ok": rate("tool_grounded_ok", sub),
            "citation_page_hit": rate("citation_page_hit", sub),
            "evidence_recall_at_k": _mean([r["evidence_recall_at_k"] for r in sub if r["evidence_recall_at_k"] is not None]),
        }

    tag_counts: dict[str, int] = {}
    for r in scored:
        for tag in r["error_tags"]:
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

    return {
        "count": n,
        "exact_metrics": {
            "calc_answer_numeric_accuracy": rate("answer_numeric_ok", calcs),
            "calc_tool_grounded_accuracy": rate("tool_grounded_ok", calcs),
            "all_numeric_accuracy": rate("answer_numeric_ok"),
            "correct_refusal_rate": rate("correct_refusal"),
            "false_refusal_rate": rate("false_refusal", non_ref),
            "citation_page_hit_rate": rate("citation_page_hit", non_ref),
            "citation_page_precision_mean": _mean([r["citation_page_precision"] for r in non_ref if r["citation_page_precision"] is not None]),
            "dual_doc_citation_rate": rate("dual_doc_cited", cmps),
            "unsupported_numeric_claim_rate": rate("unsupported_numeric_claim", non_ref),
        },
        "retrieval_metrics": {
            "evidence_recall_at_k_mean": _mean([r["evidence_recall_at_k"] for r in non_ref if r["evidence_recall_at_k"] is not None]),
            "evidence_any_hit_rate": rate("evidence_any_hit", non_ref),
            "retrieval_latency_mean_s": _mean(rlat),
            "retrieval_latency_p50_s": _percentile(rlat, 50),
            "retrieval_rounds_mean": _mean(rounds),
            "retrieval_rounds_max": int(max(rounds)) if rounds else 0,
        },
        "rule_based_metrics": {
            "overall_rule_correct": rate("rule_correct"),
            "key_point_recall_mean": _mean([r["key_point_recall"] for r in scored if r["key_point_recall"] is not None]),
        },
        "performance_metrics": {
            "latency_mean_s": _mean(lat),
            "latency_p50_s": _percentile(lat, 50),
            "latency_p90_s": _percentile(lat, 90),
            "latency_p95_s": _percentile(lat, 95),
            "latency_max_s": round(max(lat), 4) if lat else None,
            "llm_calls_mean": _mean(calls),
            "llm_calls_total": int(sum(calls)),
            "prompt_tokens_total": sum(ptoks) if ptoks else None,
            "completion_tokens_total": sum(ctoks) if ctoks else None,
            "total_tokens_total": sum(ttoks) if ttoks else None,
            "total_tokens_mean": _mean([float(x) for x in ttoks]) if ttoks else None,
            "estimated_cost_usd": est_cost,
            "error_rate": rate("had_error"),
            "timeout_rate": rate("had_timeout"),
        },
        "by_category": by_category,
        "error_taxonomy": dict(sorted(tag_counts.items(), key=lambda x: -x[1])),
    }


def paired_comparison(scored_a: list[dict[str, Any]], scored_b: list[dict[str, Any]], field: str = "rule_correct") -> dict[str, int]:
    """Paired win/loss/tie counts on identical question IDs (`b` vs `a`)."""
    ma = {r["question_id"]: r.get(field) for r in scored_a}
    mb = {r["question_id"]: r.get(field) for r in scored_b}
    common = sorted(set(ma) & set(mb))
    b_wins = a_wins = both_ok = both_fail = 0
    for qid in common:
        va, vb = ma[qid], mb[qid]
        if va is None or vb is None:
            continue
        if vb and not va:
            b_wins += 1
        elif va and not vb:
            a_wins += 1
        elif va and vb:
            both_ok += 1
        else:
            both_fail += 1
    return {"common": b_wins + a_wins + both_ok + both_fail, "b_only_wins": b_wins, "a_only_wins": a_wins,
            "both_pass": both_ok, "both_fail": both_fail}
