"""Regenerate aggregate metrics, SVG charts, and Markdown report from saved JSONL outputs.

Usage:
    python eval/generate_report.py --results eval/results/live_test_run.jsonl \
        --manifest eval/results/live_test_run_manifest.json \
        --out-dir eval/reports
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.baselines.systems import ALL_SYSTEMS, SYSTEM_LABELS  # noqa: E402
from eval.metrics import aggregate_system, paired_comparison, score_record  # noqa: E402
from eval.plot_results import generate_charts  # noqa: E402


def _fmt_pct(metric: dict[str, Any] | None) -> str:
    if not metric or metric.get("rate") is None:
        return "N/A"
    return f"{metric['rate'] * 100:.1f}% ({metric['hits']}/{metric['total']})"


def _fmt_pct_ci(metric: dict[str, Any] | None) -> str:
    if not metric or metric.get("rate") is None:
        return "N/A"
    lo, hi = metric["ci95"]
    return f"{metric['rate'] * 100:.1f}% ({metric['hits']}/{metric['total']}, 95% CI {lo*100:.0f}–{hi*100:.0f}%)"


def _fmt_float(val: float | None, suffix: str = "") -> str:
    return "N/A" if val is None else f"{val:.2f}{suffix}"


def build_report(
    dataset_path: Path,
    results_jsonl: Path,
    out_dir: Path,
    manifest_path: Path | None = None,
    judge_jsonl: Path | None = None,
    price_in: float | None = None,
    price_out: float | None = None,
) -> dict[str, Any]:
    ds = {
        json.loads(line)["id"]: json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    raw_rows = [json.loads(line) for line in results_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if (manifest_path and manifest_path.exists()) else {}

    scored_by_sys: dict[str, list[dict[str, Any]]] = {s: [] for s in ALL_SYSTEMS}
    raw_by_sys_qid: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in raw_rows:
        item = ds.get(rec["question_id"])
        if not item:
            continue
        scored_by_sys.setdefault(rec["system"], []).append(score_record(item, rec))
        raw_by_sys_qid[(rec["system"], rec["question_id"])] = rec

    active_systems = [s for s in ALL_SYSTEMS if scored_by_sys.get(s)]
    agg = {s: aggregate_system(scored_by_sys[s], price_in, price_out) for s in active_systems}

    pairs: dict[str, Any] = {}
    if "naive_rag" in active_systems and "rag_tools" in active_systems:
        pairs["B_vs_A_rule_correct"] = paired_comparison(scored_by_sys["naive_rag"], scored_by_sys["rag_tools"], "rule_correct")
        pairs["B_vs_A_calc_accuracy"] = paired_comparison(scored_by_sys["naive_rag"], scored_by_sys["rag_tools"], "answer_numeric_ok")
    if "rag_tools" in active_systems and "full_agent" in active_systems:
        pairs["C_vs_B_rule_correct"] = paired_comparison(scored_by_sys["rag_tools"], scored_by_sys["full_agent"], "rule_correct")
    if "naive_rag" in active_systems and "full_agent" in active_systems:
        pairs["C_vs_A_rule_correct"] = paired_comparison(scored_by_sys["naive_rag"], scored_by_sys["full_agent"], "rule_correct")

    # Optional LLM judge summary (strictly kept separate)
    judge_summary: dict[str, Any] | None = None
    if judge_jsonl and judge_jsonl.exists():
        jrows = [json.loads(line) for line in judge_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        judge_summary = {}
        for s in active_systems:
            sub = [r for r in jrows if r["system"] == s and r.get("result")]
            if sub:
                judge_summary[s] = {
                    "count": len(sub),
                    "judge_model": sub[0].get("judge_model"),
                    "pass_rate": round(sum(1 for r in sub if r["result"]["verdict"] == "pass") / len(sub), 4),
                    "faithfulness_mean": round(sum(r["result"]["faithfulness"] for r in sub) / len(sub), 2),
                    "completeness_mean": round(sum(r["result"]["completeness"] for r in sub) / len(sub), 2),
                    "groundedness_mean": round(sum(r["result"]["groundedness"] for r in sub) / len(sub), 2),
                }

    summary = {
        "manifest": manifest,
        "dataset": str(dataset_path.name),
        "results_file": str(results_jsonl.name),
        "systems": agg,
        "paired_comparisons": pairs,
        "llm_judge": judge_summary,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    run_type = manifest.get("run_type", "unknown")
    model_str = manifest.get("llm_model", "unknown")
    split_str = manifest.get("split", "unknown")
    q_count = max((agg[s]["count"] for s in active_systems), default=0)
    run_label = f"Run type: {run_type} · Model: {model_str} · Split: {split_str} (n={q_count})"
    chart_paths = generate_charts(summary, out_dir / "charts", run_label)

    # Build Markdown report
    lines = [
        "# Benchmark Evaluation Report — A (Naive RAG) vs B (RAG + Tools) vs C (Full LangGraph Agent)",
        "",
        f"> **Run type:** `{run_type}`  ",
        f"> **Model:** `{model_str}` (provider `{manifest.get('llm_provider', '?')}`, temperature `{manifest.get('llm_temperature', 0)}`, reasoning_effort `{manifest.get('llm_reasoning_effort')}`)  ",
        f"> **Embeddings & Retrieval:** `{manifest.get('embedding_provider', '?')}` / `{manifest.get('embedding_model', '?')}`, `top_k={manifest.get('retrieval_top_k', 6)}`, chunk `{manifest.get('chunk_size', 1200)}/{manifest.get('chunk_overlap', 200)}`  ",
        f"> **Dataset:** `{dataset_path.name}` · Split `{split_str}` · Evaluated questions per system: **{q_count}**  ",
        f"> **Git commit:** `{manifest.get('git_commit', 'unknown')}` · Hardware: {manifest.get('hardware', 'unknown')}  ",
        f"> **Raw outputs:** `eval/results/{results_jsonl.name}` (reproducible via `python eval/generate_report.py`)",
        "",
        "## 1. Executive Comparison Table",
        "",
        "Exact deterministic metrics, rule-based metrics, retrieval metrics, and system performance are reported **separately** (never collapsed into a single score).",
        "",
        "| Metric Group | Metric | " + " | ".join(SYSTEM_LABELS[s] for s in active_systems) + " |",
        "|---|---|" + "|".join("---" for _ in active_systems) + "|",
    ]

    def row(group: str, label: str, fn) -> str:
        return f"| {group} | {label} | " + " | ".join(fn(agg[s]) for s in active_systems) + " |"

    lines += [
        row("Exact", "Calculation Answer Numeric Accuracy", lambda a: _fmt_pct_ci(a["exact_metrics"]["calc_answer_numeric_accuracy"])),
        row("Exact", "Grounded Python Tool Calculation Accuracy", lambda a: _fmt_pct(a["exact_metrics"]["calc_tool_grounded_accuracy"])),
        row("Exact", "All Numeric Items Accuracy (FE + FC)", lambda a: _fmt_pct(a["exact_metrics"]["all_numeric_accuracy"])),
        row("Exact", "Correct Refusal Rate (Insufficient Evidence)", lambda a: _fmt_pct(a["exact_metrics"]["correct_refusal_rate"])),
        row("Exact", "False Refusal Rate (lower is better)", lambda a: _fmt_pct(a["exact_metrics"]["false_refusal_rate"])),
        row("Exact", "Citation Page Hit Rate", lambda a: _fmt_pct(a["exact_metrics"]["citation_page_hit_rate"])),
        row("Exact", "Citation Page Precision (mean)", lambda a: _fmt_float((a["exact_metrics"]["citation_page_precision_mean"] or 0) * 100, "%") if a["exact_metrics"]["citation_page_precision_mean"] is not None else "N/A"),
        row("Exact", "Dual-Document Comparison Citation Rate", lambda a: _fmt_pct(a["exact_metrics"]["dual_doc_citation_rate"])),
        row("Exact", "Unsupported Numeric Claim Rate (lower is better)", lambda a: _fmt_pct(a["exact_metrics"]["unsupported_numeric_claim_rate"])),
        row("Retrieval", "Evidence Recall@K (mean)", lambda a: _fmt_float((a["retrieval_metrics"]["evidence_recall_at_k_mean"] or 0) * 100, "%") if a["retrieval_metrics"]["evidence_recall_at_k_mean"] is not None else "N/A"),
        row("Retrieval", "Evidence Any-Page Hit Rate", lambda a: _fmt_pct(a["retrieval_metrics"]["evidence_any_hit_rate"])),
        row("Retrieval", "Retrieval Rounds (mean / max)", lambda a: f"{a['retrieval_metrics']['retrieval_rounds_mean']:.2f} / {a['retrieval_metrics']['retrieval_rounds_max']}"),
        row("Retrieval", "Retrieval Latency (mean / p50)", lambda a: f"{_fmt_float(a['retrieval_metrics']['retrieval_latency_mean_s'], 's')} / {_fmt_float(a['retrieval_metrics']['retrieval_latency_p50_s'], 's')}"),
        row("Rule-based", "Overall Category-Aware Rule Correctness", lambda a: _fmt_pct_ci(a["rule_based_metrics"]["overall_rule_correct"])),
        row("Rule-based", "Key-Point Rubric Recall (mean)", lambda a: _fmt_float((a["rule_based_metrics"]["key_point_recall_mean"] or 0) * 100, "%") if a["rule_based_metrics"]["key_point_recall_mean"] is not None else "N/A"),
        row("System", "Total Latency Mean / Median (p50)", lambda a: f"{_fmt_float(a['performance_metrics']['latency_mean_s'], 's')} / {_fmt_float(a['performance_metrics']['latency_p50_s'], 's')}"),
        row("System", "Total Latency Tail (p90 / p95)", lambda a: f"{_fmt_float(a['performance_metrics']['latency_p90_s'], 's')} / {_fmt_float(a['performance_metrics']['latency_p95_s'], 's')}"),
        row("System", "LLM Calls (mean / total)", lambda a: f"{_fmt_float(a['performance_metrics']['llm_calls_mean'])} / {a['performance_metrics']['llm_calls_total']}"),
        row("System", "Tokens per Question (mean / total)", lambda a: f"{a['performance_metrics']['total_tokens_mean']:.0f} / {a['performance_metrics']['total_tokens_total']:,}" if a["performance_metrics"]["total_tokens_total"] is not None else "Not reported"),
        row("System", "Estimated API Cost (USD)", lambda a: f"${a['performance_metrics']['estimated_cost_usd']:.4f}" if a["performance_metrics"]["estimated_cost_usd"] is not None else "$0.00 (local / unpriced)"),
        row("System", "Error / Timeout Rate", lambda a: f"{_fmt_pct(a['performance_metrics']['error_rate'])} / {_fmt_pct(a['performance_metrics']['timeout_rate'])}"),
        "",
    ]

    # Category breakdown table
    lines += [
        "## 2. Category Breakdown (Rule-Based Correctness & Citation Page Hit)",
        "",
        "| Category | " + " | ".join(f"{SYSTEM_LABELS[s]} (Rule / Cite)" for s in active_systems) + " |",
        "|---|" + "|".join("---" for _ in active_systems) + "|",
    ]
    for cat in ("factual_extraction", "financial_calculation", "cross_document_comparison", "risk_qualitative", "insufficient_evidence"):
        if not any(cat in agg[s]["by_category"] for s in active_systems):
            continue
        cells = []
        for s in active_systems:
            cb = agg[s]["by_category"].get(cat, {})
            r_str = _fmt_pct(cb.get("rule_correct"))
            c_str = _fmt_pct(cb.get("citation_page_hit")) if cat != "insufficient_evidence" else "—"
            cells.append(f"{r_str} · {c_str}")
        lines.append(f"| `{cat}` | " + " | ".join(cells) + " |")
    lines.append("")

    # Paired comparisons
    if pairs:
        lines += [
            "## 3. Paired Question-Level Comparisons (Uncertainty-Aware)",
            "",
            "| Comparison | Common N | Upgraded (Only B/C Pass) | Regressed (Only Baseline Pass) | Both Pass | Both Fail |",
            "|---|---|---|---|---|---|",
        ]
        for name, pc in pairs.items():
            lines.append(
                f"| `{name}` | {pc['common']} | **+{pc['b_only_wins']}** | -{pc['a_only_wins']} | {pc['both_pass']} | {pc['both_fail']} |"
            )
        lines.append("")

    sec = 4
    # Optional LLM judge
    if judge_summary:
        lines += [
            f"## {sec}. Optional LLM-as-a-Judge Results (Open-Ended Categories Only)",
            "",
            "> **Caveat:** Judge scores are produced by an LLM judge and kept strictly separate from exact/rule metrics; they are subject to model bias and are not treated as ground truth.",
            "",
            "| System | Judge Model | N | Pass Rate | Faithfulness (1–5) | Completeness (1–5) | Groundedness (1–5) |",
            "|---|---|---|---|---|---|---|",
        ]
        for s, js in judge_summary.items():
            lines.append(
                f"| {SYSTEM_LABELS[s]} | `{js['judge_model']}` | {js['count']} | {js['pass_rate']*100:.1f}% | "
                f"{js['faithfulness_mean']} | {js['completeness_mean']} | {js['groundedness_mean']} |"
            )
        lines.append("")
        sec += 1

    # Charts
    lines += [f"## {sec}. Comparison Charts", ""]
    for cp in chart_paths:
        lines.append(f"![{cp.stem}](charts/{cp.name})")
        lines.append("")
    sec += 1

    # Error taxonomy
    lines += [
        f"## {sec}. Error Taxonomy Across Systems",
        "",
        "| Failure Mode | " + " | ".join(SYSTEM_LABELS[s] for s in active_systems) + " |",
        "|---|" + "|".join("---" for _ in active_systems) + "|",
    ]
    all_tags = sorted({t for s in active_systems for t in agg[s]["error_taxonomy"]})
    for tag in all_tags:
        lines.append(f"| `{tag}` | " + " | ".join(str(agg[s]["error_taxonomy"].get(tag, 0)) for s in active_systems) + " |")
    if not all_tags:
        lines.append("| *(no error tags recorded)* | " + " | ".join("0" for _ in active_systems) + " |")
    lines.append("")
    sec += 1

    # Notable per-question divergence examples (where C differs from A or B, or failures)
    lines += [f"## {sec}. Representative Case-Level Differences & Failures", ""]
    shown = 0
    if "naive_rag" in active_systems and "full_agent" in active_systems:
        sa_map = {r["question_id"]: r for r in scored_by_sys["naive_rag"]}
        sb_map = {r["question_id"]: r for r in scored_by_sys.get("rag_tools", [])}
        sc_map = {r["question_id"]: r for r in scored_by_sys["full_agent"]}
        for qid in sorted(sc_map):
            ra, rb, rc = sa_map.get(qid), sb_map.get(qid), sc_map[qid]
            if not ra:
                continue
            interesting = (ra["rule_correct"] != rc["rule_correct"]) or (rb and rb["rule_correct"] != rc["rule_correct"]) or (not rc["rule_correct"])
            if interesting and shown < 10:
                item = ds[qid]
                lines.append(f"### `{qid}` ({item['category']}, {item['difficulty']})")
                lines.append(f"**Question:** {item['question']}  ")
                lines.append(f"**Reference:** {item['reference_answer']}")
                for s in active_systems:
                    sc_row = (sa_map if s == "naive_rag" else sb_map if s == "rag_tools" else sc_map).get(qid)
                    raw = raw_by_sys_qid.get((s, qid), {})
                    direct = ((raw.get("answer") or {}).get("direct_answer") or "").replace("\n", " ")[:220]
                    tags = ", ".join(sc_row["error_tags"]) if sc_row and sc_row["error_tags"] else "none"
                    lines.append(
                        f"- **{SYSTEM_LABELS[s]}**: rule_ok=`{sc_row['rule_correct'] if sc_row else '?'}` · "
                        f"rounds={raw.get('retrieval_rounds')} · calls={raw.get('llm_calls')} · "
                        f"{raw.get('total_latency_s', 0):.1f}s · tags=`{tags}` — _{direct}_"
                    )
                lines.append("")
                shown += 1
    sec += 1

    cat_counts = [agg[active_systems[0]]["by_category"][c]["count"] for c in agg[active_systems[0]]["by_category"]] if active_systems else []
    cat_span = f"{min(cat_counts)}–{max(cat_counts)}" if cat_counts and min(cat_counts) != max(cat_counts) else (str(cat_counts[0]) if cat_counts else "0")

    lines += [
        f"## {sec}. Experimental Controls & Limitations",
        "",
        "- **Controlled variables:** Identical frozen SQLite corpus & chunks (`1200/200`), identical `fastembed:BAAI/bge-small-en-v1.5` + FTS5 hybrid retriever, identical `retrieval_top_k=6`, identical LLM (`temperature=0`), sequential execution with no concurrent indexing, and explicit model warm-up prior to timing.",
        "- **Shared post-processing:** `validate_citations`, `build_citations`, and `unverified_numbers` warning generation are shared across A, B, and C so citation formatting and unsupported-number telemetry are measured on identical footing. Note that `unverified_numbers` flags literal formula constants such as `100` (from `* 100` in percentage explanations) when `100` does not appear verbatim in the cited passage.",
        f"- **Sample size & uncertainty:** 95% Wilson confidence intervals are reported above; small per-category sample sizes ({cat_span} items per category in this run) mean modest percentage differences should not be over-interpreted as universal statistical proof.",
        f"- **Model evaluated in this run:** `{model_str}` (`provider={manifest.get('llm_provider', '?')}`, `temperature={manifest.get('llm_temperature', 0)}`); cross-model trade-offs between local quantized 8B (`qwen3-8b-8k`) and cloud API (`deepseek-v4.1-flash`) are summarized in `eval/reports/LOCAL_VS_CLOUD_COMPARISON.md`.",
    ]

    report_path = out_dir / "BENCHMARK_REPORT.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report_path}, {out_dir / 'summary.json'}, and {len(chart_paths)} charts.")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(REPO / "eval" / "dataset" / "financial_qa_v1.jsonl"))
    ap.add_argument("--results", required=True)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--judge", default=None)
    ap.add_argument("--out-dir", default=str(REPO / "eval" / "reports"))
    ap.add_argument("--price-input-per-1m", type=float, default=None)
    ap.add_argument("--price-output-per-1m", type=float, default=None)
    args = ap.parse_args()
    build_report(
        Path(args.dataset),
        Path(args.results),
        Path(args.out_dir),
        Path(args.manifest) if args.manifest else None,
        Path(args.judge) if args.judge else None,
        args.price_input_per_1m,
        args.price_output_per_1m,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
