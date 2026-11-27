"""Generate crisp, dependency-free SVG comparison charts from evaluation summaries."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

COLORS = {
    "naive_rag": "#94a3b8",       # slate-400
    "rag_tools": "#3b82f6",       # blue-500
    "full_agent": "#10b981",      # emerald-500
    "adaptive_agent": "#8b5cf6",  # violet-500
}
LABELS = {
    "naive_rag": "A: Naive RAG",
    "rag_tools": "B: RAG + Tools",
    "full_agent": "C: Full LangGraph Agent",
    "adaptive_agent": "D: Adaptive Agent",
}
SYSTEM_ORDER = ("naive_rag", "rag_tools", "full_agent", "adaptive_agent")


def _grouped_bar_svg(
    title: str,
    subtitle: str,
    groups: list[str],
    series: dict[str, list[float]],
    y_max: float = 100.0,
    y_suffix: str = "%",
    width: int = 860,
    height: int = 420,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 64, 24, 94, 72
    chart_w = width - pad_l - pad_r
    chart_h = height - pad_t - pad_b
    sys_keys = [k for k in SYSTEM_ORDER if k in series]
    n_groups = max(len(groups), 1)
    n_series = max(len(sys_keys), 1)
    group_w = chart_w / n_groups
    bar_w = min(34.0, (group_w * 0.72) / n_series)
    gap = 4.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff" rx="8"/>',
        '<style>text{font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;}</style>',
        f'<text x="{pad_l}" y="28" font-size="16" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="{pad_l}" y="46" font-size="11.5" fill="#64748b">{escape(subtitle)}</text>',
    ]

    # Legend
    lx = pad_l
    for k in sys_keys:
        parts.append(f'<rect x="{lx}" y="55" width="11" height="11" rx="2" fill="{COLORS[k]}"/>')
        parts.append(f'<text x="{lx + 16}" y="64" font-size="11" fill="#334155">{escape(LABELS[k])}</text>')
        lx += max(135, int(len(LABELS[k]) * 6.5) + 38)

    # Y gridlines
    ticks = 5
    for i in range(ticks + 1):
        val = (y_max / ticks) * i
        y = pad_t + chart_h - (chart_h * i / ticks)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lbl = f"{val:.0f}{y_suffix}" if y_max >= 10 else f"{val:.1f}{y_suffix}"
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="10.5" fill="#64748b" text-anchor="end">{lbl}</text>')

    # Bars
    for gi, gname in enumerate(groups):
        gx = pad_l + gi * group_w + group_w / 2.0
        total_bw = n_series * bar_w + (n_series - 1) * gap
        start_x = gx - total_bw / 2.0
        for si, k in enumerate(sys_keys):
            v = series[k][gi]
            clamped = max(0.0, min(v, y_max))
            bh = (clamped / y_max) * chart_h if y_max > 0 else 0.0
            bx = start_x + si * (bar_w + gap)
            by = pad_t + chart_h - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{COLORS[k]}"/>')
            val_txt = f"{v:.0f}{y_suffix}" if y_suffix == "%" else f"{v:.1f}"
            val_font = "9" if n_series >= 4 else "10"
            parts.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 5:.1f}" font-size="{val_font}" font-weight="600" '
                f'fill="#1e293b" text-anchor="middle">{val_txt}</text>'
            )
        # X label (split on \n for two-line wrap)
        lines = gname.split("\n")
        for li, line in enumerate(lines):
            parts.append(
                f'<text x="{gx:.1f}" y="{pad_t + chart_h + 18 + li * 14:.1f}" font-size="11" '
                f'fill="#334155" text-anchor="middle">{escape(line)}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def generate_charts(summary: dict[str, Any], charts_dir: Path, run_label: str) -> list[Path]:
    """Write SVG comparison charts from an aggregated summary dictionary."""
    charts_dir.mkdir(parents=True, exist_ok=True)
    systems = summary["systems"]
    sys_keys = [k for k in SYSTEM_ORDER if k in systems]
    versus_tag = " vs ".join(LABELS[k].split(":")[0] for k in sys_keys) if sys_keys else "A vs B vs C"
    written: list[Path] = []

    # 1) Category-level rule-based correctness
    cat_order = [
        ("factual_extraction", "Factual\nExtraction"),
        ("financial_calculation", "Financial\nCalculation"),
        ("cross_document_comparison", "Cross-Doc\nComparison"),
        ("risk_qualitative", "Risk &\nQualitative"),
        ("insufficient_evidence", "Insufficient\nEvidence"),
    ]
    present_cats = [(c, lbl) for c, lbl in cat_order if any(c in systems[k].get("by_category", {}) for k in sys_keys)]
    if present_cats:
        series = {
            k: [round((systems[k]["by_category"].get(c, {}).get("rule_correct", {}).get("rate") or 0.0) * 100.0, 1)
                for c, _ in present_cats]
            for k in sys_keys
        }
        p1 = charts_dir / "category_correctness.svg"
        p1.write_text(
            _grouped_bar_svg(
                f"Rule-Based Answer Correctness by Category ({versus_tag})",
                run_label,
                [lbl for _, lbl in present_cats],
                series,
                y_max=100.0,
                y_suffix="%",
            ),
            encoding="utf-8",
        )
        written.append(p1)

    # 2) Exact quality & grounding metrics
    exact_groups = [
        "Calc Numeric\nAccuracy",
        "Grounded Calc\nTool Accuracy",
        "Citation\nPage Hit",
        "Evidence\nRecall@K",
        "Correct\nRefusal",
        "Unsupported\nNum Claims ↓",
    ]
    series_q = {}
    for k in sys_keys:
        em = systems[k]["exact_metrics"]
        rm = systems[k]["retrieval_metrics"]
        series_q[k] = [
            round((em["calc_answer_numeric_accuracy"]["rate"] or 0.0) * 100.0, 1),
            round((em["calc_tool_grounded_accuracy"]["rate"] or 0.0) * 100.0, 1),
            round((em["citation_page_hit_rate"]["rate"] or 0.0) * 100.0, 1),
            round((rm["evidence_recall_at_k_mean"] or 0.0) * 100.0, 1),
            round((em["correct_refusal_rate"]["rate"] or 0.0) * 100.0, 1),
            round((em["unsupported_numeric_claim_rate"]["rate"] or 0.0) * 100.0, 1),
        ]
    p2 = charts_dir / "exact_quality_metrics.svg"
    p2.write_text(
        _grouped_bar_svg(
            f"Exact Quality, Grounding & Safety Metrics ({versus_tag})",
            run_label + " · Lower is better for Unsupported Num Claims",
            exact_groups,
            series_q,
            y_max=100.0,
            y_suffix="%",
        ),
        encoding="utf-8",
    )
    written.append(p2)

    # 3) Latency & LLM call overhead
    lat_groups = ["Median Latency\n(s)", "Mean Latency\n(s)", "P90 Latency\n(s)", "Mean LLM\nCalls"]
    vals_all: list[float] = []
    series_p = {}
    for k in sys_keys:
        pm = systems[k]["performance_metrics"]
        row = [
            float(pm["latency_p50_s"] or 0.0),
            float(pm["latency_mean_s"] or 0.0),
            float(pm["latency_p90_s"] or 0.0),
            float(pm["llm_calls_mean"] or 0.0),
        ]
        series_p[k] = row
        vals_all.extend(row)
    y_top = max(10.0, ((int(max(vals_all or [10])) // 10) + 1) * 10.0)
    p3 = charts_dir / "latency_and_calls.svg"
    p3.write_text(
        _grouped_bar_svg(
            f"Latency Distribution & Model Call Overhead ({versus_tag})",
            run_label + " · Seconds (latency) and count (LLM calls)",
            lat_groups,
            series_p,
            y_max=y_top,
            y_suffix="",
        ),
        encoding="utf-8",
    )
    written.append(p3)
    return written
