"""Generate the verified 60-question Financial QA Benchmark (`financial_qa_v1.jsonl`).

Every non-refusal item carries verbatim quote(s) and exact 1-based PDF page
numbers from the official 2025 HSBC / Standard Chartered reports. Every
calculation item computes its ground-truth expected value deterministically
using `app.tools.financial` from printed PDF inputs.

Run `python eval/verify_dataset.py` after generation to independently verify
every single quote, page, formula and refusal absence check against the PDFs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))

from app.tools.financial import MetricInput, percent_change, ratio, yoy_growth  # noqa: E402

HSBC_SR = "hsbc-strategic-report-2025.pdf"
HSBC_AR = "hsbc-annual-report-and-accounts-2025.pdf"
SC_FY = "standard-chartered-full-year-2025-press-release.pdf"


def _calc_val(tool: str, a: MetricInput, b: MetricInput, as_percent: bool = False) -> float:
    if tool == "yoy_growth":
        r = yoy_growth(a, b)
    elif tool == "percent_change":
        r = percent_change(a, b)
    elif tool == "ratio":
        r = ratio(a, b, as_percent=as_percent)
    else:
        raise ValueError(tool)
    assert r.ok and r.value is not None, r.error
    return round(r.value, 4)


def _fe(
    qid: str,
    split: str,
    question: str,
    company: str,
    period: str,
    docs: list[str],
    ref_answer: str,
    evidence: list[dict[str, Any]],
    expected_numeric: dict[str, Any] | None = None,
    key_points: list[str] | None = None,
    difficulty: str = "easy",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "id": qid,
        "split": split,
        "category": "factual_extraction",
        "question": question,
        "company": company,
        "report_period": period,
        "documents": docs,
        "reference_answer": ref_answer,
        "expect_refusal": False,
        "evidence": evidence,
        "expected_numeric": expected_numeric,
        "formula": None,
        "formula_inputs": None,
        "key_points": key_points or [],
        "difficulty": difficulty,
        "verification_method": "verbatim_pdf_page_check",
        "annotation_notes": notes,
    }


def _fc(
    qid: str,
    split: str,
    question: str,
    company: str,
    period: str,
    docs: list[str],
    tool: str,
    a: MetricInput,
    b: MetricInput,
    unit_out: str,
    formula_str: str,
    evidence: list[dict[str, Any]],
    as_percent: bool = False,
    tolerance_abs: float = 0.15,
    difficulty: str = "medium",
    notes: str = "",
) -> dict[str, Any]:
    val = _calc_val(tool, a, b, as_percent=as_percent)
    currency = None if unit_out in {"%", "x"} else a.unit
    ref_answer = f"{val:+.2f}%" if unit_out == "%" and tool != "ratio" else (f"{val:.2f}%" if unit_out == "%" else f"{val:.4f}x")
    return {
        "id": qid,
        "split": split,
        "category": "financial_calculation",
        "question": question,
        "company": company,
        "report_period": period,
        "documents": docs,
        "reference_answer": f"{ref_answer} ({formula_str})",
        "expect_refusal": False,
        "evidence": evidence,
        "expected_numeric": {
            "value": val,
            "unit": unit_out,
            "currency": currency,
            "tolerance_abs": tolerance_abs,
            "tolerance_rel": 0.02,
            "also_accept_abs_sign": tool in {"yoy_growth", "percent_change"} and val < 0,
        },
        "formula": formula_str,
        "formula_inputs": {
            "tool": tool,
            "as_percent": as_percent,
            "a": a.model_dump(),
            "b": b.model_dump(),
        },
        "key_points": [],
        "difficulty": difficulty,
        "verification_method": "verbatim_pdf_inputs_plus_python_recompute",
        "annotation_notes": notes,
    }


def _cmp(
    qid: str,
    split: str,
    question: str,
    period: str,
    docs: list[str],
    ref_answer: str,
    evidence: list[dict[str, Any]],
    key_points: list[str],
    difficulty: str = "medium",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "id": qid,
        "split": split,
        "category": "cross_document_comparison",
        "question": question,
        "company": "HSBC Holdings plc vs Standard Chartered PLC",
        "report_period": period,
        "documents": docs,
        "reference_answer": ref_answer,
        "expect_refusal": False,
        "evidence": evidence,
        "expected_numeric": None,
        "formula": None,
        "formula_inputs": None,
        "key_points": key_points,
        "difficulty": difficulty,
        "verification_method": "dual_document_verbatim_pdf_check",
        "annotation_notes": notes,
    }


def _qual(
    qid: str,
    split: str,
    question: str,
    company: str,
    period: str,
    docs: list[str],
    ref_answer: str,
    evidence: list[dict[str, Any]],
    key_points: list[str],
    difficulty: str = "medium",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "id": qid,
        "split": split,
        "category": "risk_qualitative",
        "question": question,
        "company": company,
        "report_period": period,
        "documents": docs,
        "reference_answer": ref_answer,
        "expect_refusal": False,
        "evidence": evidence,
        "expected_numeric": None,
        "formula": None,
        "formula_inputs": None,
        "key_points": key_points,
        "difficulty": difficulty,
        "verification_method": "verbatim_pdf_page_check",
        "annotation_notes": notes,
    }


def _refusal(
    qid: str,
    split: str,
    question: str,
    company: str,
    period: str,
    docs: list[str],
    ref_answer: str,
    absence_terms: list[str],
    difficulty: str = "medium",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "id": qid,
        "split": split,
        "category": "insufficient_evidence",
        "question": question,
        "company": company,
        "report_period": period,
        "documents": docs,
        "reference_answer": ref_answer,
        "expect_refusal": True,
        "evidence": [],
        "expected_numeric": None,
        "formula": None,
        "formula_inputs": None,
        "key_points": [],
        "absence_check_terms": absence_terms,
        "difficulty": difficulty,
        "verification_method": "programmatic_pdf_absence_check",
        "annotation_notes": notes,
    }


def build_items() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    # =========================================================================
    # 1. FACTUAL EXTRACTION (15 items: 3 dev, 12 test)
    # =========================================================================
    items.extend([
        _fe(
            "FIN-FE-01", "dev",
            "What was HSBC's reported profit before tax in 2025?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's reported profit before tax in 2025 was $29,907 million ($29.9 billion).",
            [
                {"document": HSBC_SR, "page": 16, "quote": "Profit before tax | 29,907 | 32,309 | 30,348"},
                {"document": HSBC_SR, "page": 15, "quote": "Profit before tax ($m) | 29,907 | 32,309 | 30,348"},
                {"document": HSBC_SR, "page": 3, "quote": "Profit before tax | $29.9bn"},
            ],
            {"value": 29907, "unit": "USD m", "currency": "USD", "alt_values": [29.9], "tolerance_abs": 0.1, "tolerance_rel": 0.01},
            ["29,907", "29.9"], "easy", "Printed in $m on pp.15-16 and rounded to $29.9bn on pp.3-4.",
        ),
        _fe(
            "FIN-FE-02", "dev",
            "What was Standard Chartered's underlying profit before taxation in 2025?",
            "Standard Chartered PLC", "FY2025", [SC_FY],
            "Standard Chartered's underlying profit before taxation in 2025 was $7,900 million ($7.9 billion).",
            [
                {"document": SC_FY, "page": 5, "quote": "Profit before taxation | 7,900 | 6,811 | 16"},
                {"document": SC_FY, "page": 11, "quote": "Underlying profit before tax of $7.9 billion"},
                {"document": SC_FY, "page": 13, "quote": "taxation | 1,235 | 1,047 | 18 | 19 | 1,985 | (38) | (38) | 7,900 | 6,811 | 16"},
                {"document": SC_FY, "page": 15, "quote": "Underlying profit before taxation | 1,235 | 1,047 | 18 | 19 | 1,985 | (38) | (38) | 7,900 | 6,811 | 16"},
            ],
            {"value": 7900, "unit": "USD m", "currency": "USD", "alt_values": [7.9], "tolerance_abs": 0.1, "tolerance_rel": 0.01},
            ["7,900", "7.9"], "easy", "Underlying performance table on p.5 and CFO review p.11.",
        ),
        _fe(
            "FIN-FE-03", "dev",
            "What was HSBC's Common Equity Tier 1 (CET1) capital ratio as at 31 December 2025?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's CET1 capital ratio at 31 December 2025 was 14.9%.",
            [
                {"document": HSBC_SR, "page": 15, "quote": "Common equity tier 1 capital ratio (%)3,4 | 14.9 | 14.9 | 14.8"},
                {"document": HSBC_SR, "page": 17, "quote": "Our CET1 ratio at 31 December 2025 remained at 14.9%"},
                {"document": HSBC_SR, "page": 3, "quote": "Common equity tier 1 capital ratio | 14.9%"},
            ],
            {"value": 14.9, "unit": "%", "currency": None, "tolerance_abs": 0.05, "tolerance_rel": 0.01},
            ["14.9%"], "easy", "Reported identically on pp.3, 15, 17.",
        ),
        _fe(
            "FIN-FE-04", "test",
            "What was HSBC's reported revenue in 2025?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's reported revenue in 2025 was $68,274 million ($68.3 billion).",
            [
                {"document": HSBC_SR, "page": 16, "quote": "Revenue | 68,274 | 65,854 | 66,058"},
                {"document": HSBC_SR, "page": 15, "quote": "impairment charges (‘revenue’) ($m) | 68,274 | 65,854 | 66,058"},
                {"document": HSBC_SR, "page": 4, "quote": "Revenue of $68.3bn increased by $2.4bn or 4%"},
            ],
            {"value": 68274, "unit": "USD m", "currency": "USD", "alt_values": [68.3], "tolerance_abs": 0.1, "tolerance_rel": 0.01},
            ["68,274", "68.3"], "easy", "Reported revenue on pp.4, 15, 16.",
        ),
        _fe(
            "FIN-FE-05", "test",
            "What was HSBC's dividend per ordinary share in respect of 2025?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's dividend per ordinary share in respect of 2025 was $0.75.",
            [
                {"document": HSBC_SR, "page": 15, "quote": "Dividend per ordinary share (in respect of the period) ($)1 | 0.75 | 0.87 | 0.61"},
                {"document": HSBC_SR, "page": 3, "quote": "Dividend per share in respect of 2025 | $0.75"},
            ],
            {"value": 0.75, "unit": "USD", "currency": "USD", "tolerance_abs": 0.01, "tolerance_rel": 0.01},
            ["0.75"], "easy", "Key financial metrics p.15 and KPIs p.3.",
        ),
        _fe(
            "FIN-FE-06", "test",
            "What were HSBC's reported total assets as at 31 December 2025?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's total assets at 31 December 2025 were $3,233,034 million ($3.2 trillion).",
            [
                {"document": HSBC_SR, "page": 15, "quote": "Total assets ($m) | 3,233,034 | 3,017,048 | 3,038,677"},
                {"document": HSBC_SR, "page": 17, "quote": "Total assets of $3.2tn were $216bn higher"},
            ],
            {"value": 3233034, "unit": "USD m", "currency": "USD", "alt_values": [3.2, 3233.034], "tolerance_abs": 0.1, "tolerance_rel": 0.02},
            ["3,233,034", "3.2"], "easy", "Balance sheet summary p.15 and narrative p.17.",
        ),
        _fe(
            "FIN-FE-07", "test",
            "What was HSBC's liquidity coverage ratio (LCR) and net stable funding ratio (NSFR) in 2025?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "In 2025, HSBC's liquidity coverage ratio (LCR) was 137% and its net stable funding ratio (NSFR) was 143%.",
            [
                {"document": HSBC_SR, "page": 15, "quote": "Liquidity coverage ratio (%)4,5 | 137 | 138 | 136"},
                {"document": HSBC_SR, "page": 15, "quote": "Net stable funding ratio (%)4,5 | 143 | 143 | 138"},
            ],
            {"value": 137, "unit": "%", "currency": None, "tolerance_abs": 0.5, "tolerance_rel": 0.01},
            ["137", "143"], "medium", "Capital, leverage and liquidity table on p.15.",
        ),
        _fe(
            "FIN-FE-08", "test",
            "What was HSBC's basic earnings per share in 2025?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's basic earnings per share in 2025 was $1.21.",
            [
                {"document": HSBC_SR, "page": 15, "quote": "Basic earnings per share ($) | 1.21 | 1.25 | 1.15"},
            ],
            {"value": 1.21, "unit": "USD", "currency": "USD", "tolerance_abs": 0.01, "tolerance_rel": 0.01},
            ["1.21"], "easy", "Reported basic EPS (distinct from $1.51 excluding notable items).",
        ),
        _fe(
            "FIN-FE-09", "test",
            "What was HSBC's reported effective tax rate in 2025?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's reported effective tax rate in 2025 was 22.7% (tax expense of $6.8bn).",
            [
                {"document": HSBC_SR, "page": 17, "quote": "In 2025 tax expense was a charge of $6.8bn, representing an effective tax rate of 22.7%"},
            ],
            {"value": 22.7, "unit": "%", "currency": None, "tolerance_abs": 0.05, "tolerance_rel": 0.01},
            ["22.7%"], "medium", "Tax expense narrative on p.17.",
        ),
        _fe(
            "FIN-FE-10", "test",
            "What was HSBC's Hong Kong business segment profit before tax in 2025?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's Hong Kong segment profit before tax in 2025 was $9,576 million ($9.6 billion).",
            [
                {"document": HSBC_SR, "page": 18, "quote": "Profit before tax | 9,576 | 9,129 | 8,524"},
                {"document": HSBC_SR, "page": 19, "quote": "Profit before tax of $9.6bn increased by $0.4bn or 5%"},
            ],
            {"value": 9576, "unit": "USD m", "currency": "USD", "alt_values": [9.6], "tolerance_abs": 0.1, "tolerance_rel": 0.01},
            ["9,576", "9.6"], "medium", "Hong Kong business segment pp.18-19.",
        ),
        _fe(
            "FIN-FE-11", "test",
            "What was Standard Chartered's reported profit before taxation in 2025?",
            "Standard Chartered PLC", "FY2025", [SC_FY],
            "Standard Chartered's reported profit before taxation in 2025 was $6,963 million.",
            [
                {"document": SC_FY, "page": 5, "quote": "Profit before taxation | 6,963 | 6,014 | 16"},
            ],
            {"value": 6963, "unit": "USD m", "currency": "USD", "alt_values": [6.963, 7.0], "tolerance_abs": 1.0, "tolerance_rel": 0.01},
            ["6,963"], "medium", "Must distinguish reported ($6,963m) from underlying ($7,900m) on p.5.",
        ),
        _fe(
            "FIN-FE-12", "test",
            "What was Standard Chartered's liquidity coverage ratio (LCR) as at 31 December 2025?",
            "Standard Chartered PLC", "FY2025", [SC_FY],
            "Standard Chartered's liquidity coverage ratio at 31 December 2025 was 155.4% (reported as 155% in commentary).",
            [
                {"document": SC_FY, "page": 5, "quote": "Liquidity coverage ratio (%) | 155.4 | 138.2 | 1720bps"},
                {"document": SC_FY, "page": 18, "quote": "The point-intime LCR of 155 per cent increased 17 percentage points"},
                {"document": SC_FY, "page": 37, "quote": "31 December 2025 liquidity coverage ratio (LCR): 155 per cent"},
            ],
            {"value": 155.4, "unit": "%", "currency": None, "alt_values": [155.0], "tolerance_abs": 0.5, "tolerance_rel": 0.01},
            ["155"], "easy", "155.4% in p.5 table, rounded to 155% on pp.18 & 37.",
        ),
        _fe(
            "FIN-FE-13", "test",
            "What was Standard Chartered's full-year 2025 ordinary dividend per share and the size of its newly announced share buyback programme?",
            "Standard Chartered PLC", "FY2025", [SC_FY],
            "Standard Chartered's full-year 2025 ordinary dividend was 61 cents per share (with a 49 cents final dividend), and it announced a new $1.5 billion share buyback programme.",
            [
                {"document": SC_FY, "page": 12, "quote": "taking the full-year dividend to 61 cents per share, a 65 per cent increase"},
                {"document": SC_FY, "page": 12, "quote": "a new share buyback programme of $1.5 billion"},
                {"document": SC_FY, "page": 19, "quote": "resulting in a total 2025 ordinary dividend of 61 cents a share"},
            ],
            {"value": 61, "unit": "cents", "currency": "USD", "alt_values": [0.61], "tolerance_abs": 0.5, "tolerance_rel": 0.01},
            ["61", "1.5"], "medium", "Dividend and share buyback on pp.3, 12, 19.",
        ),
        _fe(
            "FIN-FE-14", "test",
            "What were Standard Chartered's total risk-weighted assets (RWAs) and CET1 capital ratio as at 31 December 2025?",
            "Standard Chartered PLC", "FY2025", [SC_FY],
            "As at 31 December 2025, Standard Chartered's total RWAs were $258,031 million ($258 billion) and its CET1 capital ratio was 14.1%.",
            [
                {"document": SC_FY, "page": 5, "quote": "Risk-weighted assets | 258,031 | 247,065 | 4"},
                {"document": SC_FY, "page": 5, "quote": "Common Equity Tier 1 ratio (%) | 14.1 | 14.2 | (12)bps"},
                {"document": SC_FY, "page": 18, "quote": "Total RWAs | 258,031"},
                {"document": SC_FY, "page": 19, "quote": "Total risk-weighted assets (RWA) of $258 billion"},
                {"document": SC_FY, "page": 19, "quote": "CET1 capital ratio (%)2 | 14.1 | 14.2"},
            ],
            {"value": 258031, "unit": "USD m", "currency": "USD", "alt_values": [258, 14.1], "tolerance_abs": 1.0, "tolerance_rel": 0.01},
            ["258,031", "14.1"], "medium", "Capital and RWA table pp.5, 18-19.",
        ),
        _fe(
            "FIN-FE-15", "test",
            "What was the average number of persons employed by HSBC during 2025 according to Note 5 of the Annual Report?",
            "HSBC Holdings plc", "FY2025", [HSBC_AR],
            "The average number of persons employed by HSBC during 2025 was 218,271 (compared with 220,928 in 2024).",
            [
                {"document": HSBC_AR, "page": 296, "quote": "Year ended 31 Dec | 218,271 | 220,928 | 227,552"},
            ],
            {"value": 218271, "unit": "count", "currency": None, "tolerance_abs": 1.0, "tolerance_rel": 0.001},
            ["218,271"], "hard", "Deep note lookup on p.296 of the 372-page Annual Report.",
        ),
    ])

    # =========================================================================
    # 2. FINANCIAL CALCULATION (15 items: 3 dev, 12 test)
    # =========================================================================
    items.extend([
        _fc(
            "FIN-FC-01", "dev",
            "How did HSBC's profit after tax change year over year from 2024 to 2025 in percentage terms?",
            "HSBC Holdings plc", "FY2024-FY2025", [HSBC_SR],
            "yoy_growth",
            MetricInput(value=23131, unit="USD m", period="FY2025", label="Profit after tax"),
            MetricInput(value=24999, unit="USD m", period="FY2024", label="Profit after tax"),
            "%", "(23131 - 24999) / 24999 * 100",
            [{"document": HSBC_SR, "page": 16, "quote": "Profit after tax | 23,131 | 24,999 | 24,559"}],
            difficulty="easy", notes="Exact YoY = -7.47% (table prints rounded -7%).",
        ),
        _fc(
            "FIN-FC-02", "dev",
            "Calculate the year-over-year percentage growth in Standard Chartered's underlying profit before taxation from 2024 to 2025.",
            "Standard Chartered PLC", "FY2024-FY2025", [SC_FY],
            "yoy_growth",
            MetricInput(value=7900, unit="USD m", period="FY2025", label="Underlying profit before taxation"),
            MetricInput(value=6811, unit="USD m", period="FY2024", label="Underlying profit before taxation"),
            "%", "(7900 - 6811) / 6811 * 100",
            [
                {"document": SC_FY, "page": 5, "quote": "Profit before taxation | 7,900 | 6,811 | 16"},
                {"document": SC_FY, "page": 13, "quote": "taxation | 1,235 | 1,047 | 18 | 19 | 1,985 | (38) | (38) | 7,900 | 6,811 | 16"},
                {"document": SC_FY, "page": 15, "quote": "Underlying profit before taxation | 1,235 | 1,047 | 18 | 19 | 1,985 | (38) | (38) | 7,900 | 6,811 | 16"},
            ],
            difficulty="easy", notes="Exact YoY = +15.99%.",
        ),
        _fc(
            "FIN-FC-03", "dev",
            "Calculate HSBC's total operating expenses as a percentage of reported revenue in 2025 (ratio as a percentage).",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "ratio",
            MetricInput(value=36428, unit="USD m", period="FY2025", label="Total operating expenses"),
            MetricInput(value=68274, unit="USD m", period="FY2025", label="Revenue"),
            "%", "36428 / 68274 * 100",
            [
                {"document": HSBC_SR, "page": 16, "quote": "Total operating expenses | (36,428) | (33,043) | (32,070)"},
                {"document": HSBC_SR, "page": 16, "quote": "Revenue | 68,274 | 65,854 | 66,058"},
            ],
            as_percent=True, difficulty="medium", notes="Matches HSBC's reported cost efficiency ratio (53.36% vs rounded 53.4%).",
        ),
        _fc(
            "FIN-FC-04", "test",
            "What was the exact year-over-year percentage change in HSBC's reported revenue from 2024 to 2025?",
            "HSBC Holdings plc", "FY2024-FY2025", [HSBC_SR],
            "yoy_growth",
            MetricInput(value=68274, unit="USD m", period="FY2025", label="Revenue"),
            MetricInput(value=65854, unit="USD m", period="FY2024", label="Revenue"),
            "%", "(68274 - 65854) / 65854 * 100",
            [{"document": HSBC_SR, "page": 16, "quote": "Revenue | 68,274 | 65,854 | 66,058"}],
            difficulty="easy", notes="Exact YoY = +3.67%.",
        ),
        _fc(
            "FIN-FC-05", "test",
            "How much did HSBC's reported profit before tax change year over year from 2024 to 2025 in percentage terms?",
            "HSBC Holdings plc", "FY2024-FY2025", [HSBC_SR],
            "yoy_growth",
            MetricInput(value=29907, unit="USD m", period="FY2025", label="Profit before tax"),
            MetricInput(value=32309, unit="USD m", period="FY2024", label="Profit before tax"),
            "%", "(29907 - 32309) / 32309 * 100",
            [{"document": HSBC_SR, "page": 16, "quote": "Profit before tax | 29,907 | 32,309 | 30,348"}],
            difficulty="easy", notes="Exact YoY = -7.43%.",
        ),
        _fc(
            "FIN-FC-06", "test",
            "Calculate the percentage growth in HSBC's net interest income from 2024 to 2025.",
            "HSBC Holdings plc", "FY2024-FY2025", [HSBC_SR],
            "yoy_growth",
            MetricInput(value=34794, unit="USD m", period="FY2025", label="Net interest income"),
            MetricInput(value=32733, unit="USD m", period="FY2024", label="Net interest income"),
            "%", "(34794 - 32733) / 32733 * 100",
            [{"document": HSBC_SR, "page": 16, "quote": "– of which: net interest income | 34,794 | 32,733 | 35,796"}],
            difficulty="medium", notes="Exact YoY = +6.30%.",
        ),
        _fc(
            "FIN-FC-07", "test",
            "Calculate the year-over-year percentage increase in HSBC's reported total operating expenses from 2024 to 2025.",
            "HSBC Holdings plc", "FY2024-FY2025", [HSBC_SR],
            "yoy_growth",
            MetricInput(value=36428, unit="USD m", period="FY2025", label="Total operating expenses"),
            MetricInput(value=33043, unit="USD m", period="FY2024", label="Total operating expenses"),
            "%", "(36428 - 33043) / 33043 * 100",
            [{"document": HSBC_SR, "page": 16, "quote": "Total operating expenses | (36,428) | (33,043) | (32,070)"}],
            difficulty="medium", notes="Exact YoY = +10.24% (printed in parentheses as expenses).",
        ),
        _fc(
            "FIN-FC-08", "test",
            "What was the percentage growth in HSBC's high-quality liquid assets (HQLA) from 2024 to 2025?",
            "HSBC Holdings plc", "FY2024-FY2025", [HSBC_SR],
            "yoy_growth",
            MetricInput(value=702123, unit="USD m", period="FY2025", label="HQLA"),
            MetricInput(value=649210, unit="USD m", period="FY2024", label="HQLA"),
            "%", "(702123 - 649210) / 649210 * 100",
            [
                {"document": HSBC_SR, "page": 15, "quote": "High-quality liquid assets (liquidity value) ($m)4,5 | 702,123 | 649,210 | 647,505"},
                {"document": HSBC_SR, "page": 17, "quote": "average high-quality liquid assets (‘HQLA’) we held was $702.1bn (31 December 2024: $649.2bn)"},
            ],
            difficulty="medium", notes="Exact YoY = +8.15% (same to 2 d.p. using $bn rounded 702.1/649.2 = 8.15%).",
        ),
        _fc(
            "FIN-FC-09", "test",
            "Calculate the ratio of HSBC's net interest income to total reported revenue in 2025 as a percentage.",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "ratio",
            MetricInput(value=34794, unit="USD m", period="FY2025", label="Net interest income"),
            MetricInput(value=68274, unit="USD m", period="FY2025", label="Revenue"),
            "%", "34794 / 68274 * 100",
            [
                {"document": HSBC_SR, "page": 16, "quote": "Revenue | 68,274 | 65,854 | 66,058"},
                {"document": HSBC_SR, "page": 16, "quote": "– of which: net interest income | 34,794 | 32,733 | 35,796"},
            ],
            as_percent=True, difficulty="medium", notes="NII share of revenue = 50.96%.",
        ),
        _fc(
            "FIN-FC-10", "test",
            "How much did HSBC spend on staff pay (employee compensation and benefits) in 2025 compared with 2024, in percentage terms?",
            "HSBC Holdings plc", "FY2024-FY2025", [HSBC_AR],
            "percent_change",
            MetricInput(value=18465, unit="USD m", period="FY2024", label="Employee compensation and benefits"),
            MetricInput(value=19553, unit="USD m", period="FY2025", label="Employee compensation and benefits"),
            "%", "(19553 - 18465) / 18465 * 100",
            [{"document": HSBC_AR, "page": 296, "quote": "Employee compensation and benefits1 | 19,553 | 18,465 | 18,220"}],
            difficulty="hard", notes="Hard vocabulary mismatch ('staff pay' vs Note 5 'Employee compensation and benefits'); exact = +5.89%.",
        ),
        _fc(
            "FIN-FC-11", "test",
            "Calculate the percentage growth in HSBC's customer accounts (deposits) from 31 December 2024 to 31 December 2025.",
            "HSBC Holdings plc", "FY2024-FY2025", [HSBC_SR],
            "yoy_growth",
            MetricInput(value=1786828, unit="USD m", period="FY2025", label="Customer accounts"),
            MetricInput(value=1654955, unit="USD m", period="FY2024", label="Customer accounts"),
            "%", "(1786828 - 1654955) / 1654955 * 100",
            [{"document": HSBC_SR, "page": 15, "quote": "Customer accounts ($m) | 1,786,828 | 1,654,955 | 1,611,647"}],
            difficulty="medium", notes="Exact YoY = +7.97%.",
        ),
        _fc(
            "FIN-FC-12", "test",
            "Calculate the year-over-year percentage change in Standard Chartered's reported profit for the period from 2024 to 2025.",
            "Standard Chartered PLC", "FY2024-FY2025", [SC_FY],
            "yoy_growth",
            MetricInput(value=5097, unit="USD m", period="FY2025", label="Profit for the period"),
            MetricInput(value=4042, unit="USD m", period="FY2024", label="Profit for the period"),
            "%", "(5097 - 4042) / 4042 * 100",
            [
                {"document": SC_FY, "page": 5, "quote": "Profit for the period | 5,097 | 4,042 | 26"},
                {"document": SC_FY, "page": 53, "quote": "5,097 | 4,042"},
            ],
            difficulty="easy", notes="Exact YoY = +26.10%.",
        ),
        _fc(
            "FIN-FC-13", "test",
            "Calculate the percentage growth in Standard Chartered's customer accounts from 31 December 2024 to 31 December 2025.",
            "Standard Chartered PLC", "FY2024-FY2025", [SC_FY],
            "yoy_growth",
            MetricInput(value=530161, unit="USD m", period="FY2025", label="Customer accounts"),
            MetricInput(value=464489, unit="USD m", period="FY2024", label="Customer accounts"),
            "%", "(530161 - 464489) / 464489 * 100",
            [
                {"document": SC_FY, "page": 5, "quote": "Customer accounts | 530,161 | 464,489 | 14"},
                {"document": SC_FY, "page": 18, "quote": "Customer accounts | 530,161 | 526,284 | 1 | 517,390 | 2 | 464,489 | 14"},
            ],
            difficulty="easy", notes="Exact YoY = +14.14%.",
        ),
        _fc(
            "FIN-FC-14", "test",
            "Calculate Standard Chartered's underlying credit impairment charge growth from 2024 to 2025 in percentage terms.",
            "Standard Chartered PLC", "FY2024-FY2025", [SC_FY],
            "yoy_growth",
            MetricInput(value=676, unit="USD m", period="FY2025", label="Credit impairment"),
            MetricInput(value=557, unit="USD m", period="FY2024", label="Credit impairment"),
            "%", "(676 - 557) / 557 * 100",
            [
                {"document": SC_FY, "page": 5, "quote": "Credit impairment | (676) | (557) | (21)"},
                {"document": SC_FY, "page": 16, "quote": "Total credit impairment charge / (release)2 | 145 | 130 | 12 | 195 | (26) | 676 | 557 | 21"},
            ],
            difficulty="medium", notes="Exact YoY = +21.36%.",
        ),
        _fc(
            "FIN-FC-15", "test",
            "Calculate the ratio of Standard Chartered's CET1 capital to total risk-weighted assets (RWAs) at 31 December 2025 as a percentage.",
            "Standard Chartered PLC", "FY2025", [SC_FY],
            "ratio",
            MetricInput(value=36440, unit="USD m", period="FY2025", label="CET1 capital"),
            MetricInput(value=258031, unit="USD m", period="FY2025", label="Risk-weighted assets"),
            "%", "36440 / 258031 * 100",
            [
                {"document": SC_FY, "page": 5, "quote": "Common Equity Tier 1 | 36,440 | 35,190 | 4"},
                {"document": SC_FY, "page": 5, "quote": "Risk-weighted assets | 258,031 | 247,065 | 4"},
                {"document": SC_FY, "page": 18, "quote": "Total RWAs | 258,031"},
                {"document": SC_FY, "page": 19, "quote": "CET1 capital | 36,440"},
            ],
            as_percent=True, difficulty="medium", notes="36,440 / 258,031 = 14.12% (matches reported 14.1%).",
        ),
    ])

    # =========================================================================
    # 3. CROSS-DOCUMENT COMPARISON (10 items: 2 dev, 8 test)
    # =========================================================================
    items.extend([
        _cmp(
            "FIN-CM-01", "dev",
            "Compare the liquidity positions and liquidity coverage ratios (LCR) of HSBC and Standard Chartered at the end of 2025.",
            "FY2025", [HSBC_SR, SC_FY],
            "HSBC reported an LCR of 137% (12-month average), NSFR of 143%, and average HQLA of $702.1bn ($702,123m), whereas Standard Chartered reported a point-in-time LCR of 155.4% (155%), up 17 percentage points YoY and well above the 100% regulatory minimum.",
            [
                {"document": HSBC_SR, "page": 15, "quote": "Liquidity coverage ratio (%)4,5 | 137 | 138 | 136"},
                {"document": HSBC_SR, "page": 17, "quote": "average high-quality liquid assets (‘HQLA’) we held was $702.1bn"},
                {"document": SC_FY, "page": 5, "quote": "Liquidity coverage ratio (%) | 155.4 | 138.2 | 1720bps"},
                {"document": SC_FY, "page": 18, "quote": "The point-intime LCR of 155 per cent increased 17 percentage points"},
            ],
            ["137", "702.1", "155"], "medium", "Tests dual-document retrieval across HSBC SR and SC FY25.",
        ),
        _cmp(
            "FIN-CM-02", "dev",
            "Compare the CET1 capital ratios and leverage ratios of HSBC and Standard Chartered as at 31 December 2025.",
            "FY2025", [HSBC_SR, SC_FY],
            "At 31 December 2025, HSBC reported a CET1 ratio of 14.9% and a leverage ratio of 5.3%, both higher than Standard Chartered's CET1 ratio of 14.1% and UK leverage ratio of 4.7%.",
            [
                {"document": HSBC_SR, "page": 15, "quote": "Common equity tier 1 capital ratio (%)3,4 | 14.9 | 14.9 | 14.8"},
                {"document": HSBC_SR, "page": 15, "quote": "Leverage ratio (%)3,4 | 5.3 | 5.6 | 5.6"},
                {"document": HSBC_SR, "page": 3, "quote": "Common equity tier 1 capital ratio | 14.9%"},
                {"document": HSBC_SR, "page": 17, "quote": "Our CET1 ratio at 31 December 2025 remained at 14.9%"},
                {"document": SC_FY, "page": 5, "quote": "Common Equity Tier 1 ratio (%) | 14.1 | 14.2 | (12)bps"},
                {"document": SC_FY, "page": 5, "quote": "UK leverage ratio (%) | 4.7 | 4.8 | (11)bps"},
                {"document": SC_FY, "page": 19, "quote": "CET1 capital ratio (%)2 | 14.1 | 14.2"},
                {"document": SC_FY, "page": 37, "quote": "CET1 ratio at 14.1 per cent (31 December 2024: 14.2 per cent) while the Leverage ratio was 4.7 per cent"},
            ],
            ["14.9", "5.3", "14.1", "4.7"], "easy", "Key capital comparison between both banks.",
        ),
        _cmp(
            "FIN-CM-03", "test",
            "Compare the 2025 Return on Tangible Equity (RoTE) performance of HSBC and Standard Chartered on both reported/statutory and adjusted/underlying bases.",
            "FY2025", [HSBC_SR, SC_FY],
            "In 2025, HSBC achieved a reported RoTE of 13.3% (17.2% excluding notable items), while Standard Chartered achieved a reported RoTE of 11.9% and an underlying RoTE of 14.7%.",
            [
                {"document": HSBC_SR, "page": 15, "quote": "Return on average tangible equity (annualised) (%) | 13.3 | 14.6 | 14.6"},
                {"document": HSBC_SR, "page": 15, "quote": "Return on average tangible equity excluding notable items (annualised) (%) | 17.2 | 15.6 | 16.0"},
                {"document": SC_FY, "page": 5, "quote": "Return on ordinary shareholders' tangible equity (%) | 14.7 | 11.7 | 300bps"},
                {"document": SC_FY, "page": 5, "quote": "Return on ordinary shareholders' tangible equity (%) | 11.9 | 9.7 | 220bps"},
            ],
            ["13.3", "17.2", "14.7", "11.9"], "medium", "Requires pulling both reported and adjusted RoTE from each bank.",
        ),
        _cmp(
            "FIN-CM-04", "test",
            "Compare the 2025 reported revenue / operating income and total assets scale of HSBC and Standard Chartered.",
            "FY2025", [HSBC_SR, SC_FY],
            "HSBC is more than three times Standard Chartered's scale: HSBC's 2025 reported revenue was $68,274m ($68.3bn) with total assets of $3,233,034m ($3.2tn), whereas Standard Chartered's reported operating income was $20,942m (underlying $20,894m / $20.9bn) with total assets of $919,955m.",
            [
                {"document": HSBC_SR, "page": 15, "quote": "Total assets ($m) | 3,233,034 | 3,017,048 | 3,038,677"},
                {"document": HSBC_SR, "page": 16, "quote": "Revenue | 68,274 | 65,854 | 66,058"},
                {"document": SC_FY, "page": 5, "quote": "Operating income | 20,942 | 19,543 | 7"},
                {"document": SC_FY, "page": 5, "quote": "Total assets | 919,955 | 849,688 | 8"},
            ],
            ["68,274", "3,233,034", "20,9", "919,955"], "medium", "Scale comparison across revenue/income and balance sheet.",
        ),
        _cmp(
            "FIN-CM-05", "test",
            "Compare the cost efficiency / cost-to-income ratios and net interest margins (NIM) of HSBC and Standard Chartered in 2025.",
            "FY2025", [HSBC_SR, SC_FY],
            "HSBC operated at a lower reported cost efficiency ratio of 53.4% (vs Standard Chartered's 63.5% reported / 59.1% underlying cost-to-income ratio), while Standard Chartered reported a higher net interest margin of 2.03% compared with HSBC's 1.59%.",
            [
                {"document": HSBC_SR, "page": 15, "quote": "Cost efficiency ratio (%) | 53.4 | 50.2 | 48.5"},
                {"document": HSBC_SR, "page": 15, "quote": "Net interest margin (%) | 1.59 | 1.56 | 1.66"},
                {"document": SC_FY, "page": 5, "quote": "Cost-to-income ratio (%) | 63.5 | 64.0 | 50bps"},
                {"document": SC_FY, "page": 5, "quote": "Net interest margin (%)6,9 | 2.03 | 2.06 | (3)bps"},
            ],
            ["53.4", "1.59", "63.5", "2.03"], "medium", "Efficiency and NIM trade-off between the two banks.",
        ),
        _cmp(
            "FIN-CM-06", "test",
            "Compare how HSBC and Standard Chartered describe their Hong Kong and mainland China commercial real estate (CRE) credit risk exposures in 2025.",
            "FY2025", [HSBC_SR, SC_FY],
            "HSBC reported 2025 CRE ECL charges of $0.7bn in Hong Kong (up from $0.1bn in 2024 due to non-residential oversupply and new defaults) and $0.2bn in mainland China (down from $0.4bn). Standard Chartered retained CRE management overlays of $47m for Hong Kong (reduced by $11m) and $36m for China (reduced by $34m) while continuing to de-risk in China and Hong Kong CRE.",
            [
                {"document": HSBC_SR, "page": 17, "quote": "In 2025, the charge in this sector in Hong Kong of $0.7bn (2024: $0.1bn)"},
                {"document": HSBC_SR, "page": 17, "quote": "The 2025 charge in the mainland China CRE sector was $0.2bn (2024: $0.4bn)."},
                {"document": SC_FY, "page": 17, "quote": "retains a China commercial real estate (CRE) management overlay of $36 million and a $47 million overlay"},
                {"document": SC_FY, "page": 36, "quote": "We continued to de-risk in China and Hong Kong commercial real estate"},
            ],
            ["0.7", "0.2", "36", "47"], "hard", "Specific credit-risk comparison on HK/China CRE.",
        ),
        _cmp(
            "FIN-CM-07", "test",
            "Compare the 2026 financial guidance and RoTE targets of HSBC and Standard Chartered.",
            "FY2026 Outlook", [HSBC_SR, SC_FY],
            "HSBC targets RoTE of 17% or better excluding notable items for 2026-2028, banking NII of at least $45bn in 2026, ~1% target-basis expense growth, and CET1 in 14%-14.5%. Standard Chartered guides for 2026 statutory RoTE greater than 12%, reported operating income growth around the bottom end of 5-7% (constant currency), broadly flat NII, and broadly flat reported costs.",
            [
                {"document": HSBC_SR, "page": 5, "quote": "We are targeting a RoTE of 17% or better for 2026, 2027 and 2028"},
                {"document": HSBC_SR, "page": 5, "quote": "We expect banking NII of at least $45bn"},
                {"document": SC_FY, "page": 4, "quote": "Statutory RoTE to be greater than 12 per cent"},
                {"document": SC_FY, "page": 4, "quote": "Reported operating income growth year-on-year to be around the bottom end of 5-7 per cent range"},
            ],
            ["17%", "45", "12", "5-7"], "medium", "Forward-looking targets comparison.",
        ),
        _cmp(
            "FIN-CM-08", "test",
            "Compare the Wealth business growth reported by HSBC and Standard Chartered in 2025.",
            "FY2025", [HSBC_SR, SC_FY],
            "Both banks recorded 24% wealth growth in 2025: HSBC's wealth fee and other income rose 24% to $9.4bn ($9,390m) with $2.1tn bank-wide wealth balances, while Standard Chartered's Wealth Solutions income rose 24% to $3,086m driven by Investment Products (+28%) and Bancassurance (+11%).",
            [
                {"document": HSBC_SR, "page": 10, "quote": "Wealth fee and other income across all our businesses was $9.4bn, up 24%."},
                {"document": HSBC_SR, "page": 17, "quote": "– Wealth | 9,390 | 7,559 | 6,339 | 1,831 | 24"},
                {"document": SC_FY, "page": 3, "quote": "Wealth Solutions up 24% with double-digit growth in both Investment Products and Bancassurance"},
                {"document": SC_FY, "page": 14, "quote": "Wealth Solutions | 677 | 562 | 20 | 20 | 890 | (24) | (24) | 3,086 | 2,490 | 24 | 24"},
            ],
            ["24%", "9.4", "3,086", "Investment Products"], "medium", "Wealth franchise comparison.",
        ),
        _cmp(
            "FIN-CM-09", "test",
            "Compare how HSBC and Standard Chartered discuss US tariffs and geopolitical trade tensions in their 2025 risk reviews.",
            "FY2025", [HSBC_SR, SC_FY],
            "HSBC notes unpredictable US trade policies, sector-specific tariffs, sanctions, export/investment restrictions, US-China strategic competition, and supply-chain reconfiguration as heightened geopolitical and macroeconomic risks. Standard Chartered highlights a multipolar global economy, heightened US tariff tensions, industrial policy/protectionism, rare-earth export friction, divergent sanctions regimes, and extensive trade-war stress tests via its Country Risk Early Warning System.",
            [
                {"document": HSBC_SR, "page": 32, "quote": "unpredictable US trade policies, heightened geopolitical tensions"},
                {"document": HSBC_SR, "page": 34, "quote": "changes to tariff rates; and heightened strategic competition between the US and China"},
                {"document": SC_FY, "page": 36, "quote": "Heightened trade tensions from US tariffs were a focal point during the year"},
                {"document": SC_FY, "page": 39, "quote": "average global tariff level has increased significantly relative to a year ago"},
            ],
            ["tariff", "geopolitical", "trade", "stress test"], "hard", "Qualitative cross-document risk comparison.",
        ),
        _cmp(
            "FIN-CM-10", "test",
            "Compare the going concern assessments and Board approval dates reported by HSBC and Standard Chartered.",
            "FY2025", [HSBC_SR, SC_FY],
            "Both Boards confirm adequate resources to continue operations for at least 12 months and adopt the going concern basis. HSBC's Strategic Report was approved on 25 February 2026 (with a 3-year viability period to 31 December 2028), while Standard Chartered's financial statements were approved on 24 February 2026 supported by ICAAP, ILAAP, and Group Recovery Plan stress scenarios.",
            [
                {"document": HSBC_SR, "page": 2, "quote": "This Strategic Report was approved by the Board on 25 February 2026"},
                {"document": HSBC_SR, "page": 34, "quote": "adequate resources to continue operations for a period of at least 12 months"},
                {"document": SC_FY, "page": 57, "quote": "These financial statements were approved by the Board of directors on 24 February 2026."},
                {"document": SC_FY, "page": 57, "quote": "continue in business for a period of at least 12 months from 24 February 2026."},
            ],
            ["12 months", "25 February 2026", "24 February 2026"], "hard", "Cross-document governance & going-concern comparison.",
        ),
    ])

    # =========================================================================
    # 4. RISK & QUALITATIVE ANALYSIS (10 items: 2 dev, 8 test)
    # =========================================================================
    items.extend([
        _qual(
            "FIN-RQ-01", "dev",
            "What are the externally driven top and emerging risks highlighted in HSBC's 2025 report?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's externally driven top and emerging risks are: geopolitical and macroeconomic risks, technology and cybersecurity risk, ESG risks (climate change, nature, human rights), financial crime risk, digitalisation and technological advances risk (including GenAI), and evolving regulatory environment risk.",
            [
                {"document": HSBC_SR, "page": 33, "quote": "Geopolitical and macroeconomic risks"},
                {"document": HSBC_SR, "page": 33, "quote": "Technology and cybersecurity risk"},
                {"document": HSBC_SR, "page": 33, "quote": "Financial crime risk"},
                {"document": HSBC_SR, "page": 33, "quote": "Evolving regulatory environment risk"},
            ],
            ["geopolitical", "cybersecurity", "ESG", "financial crime", "regulatory"], "easy", "Risk table on p.33.",
        ),
        _qual(
            "FIN-RQ-02", "dev",
            "What principal notable items reduced HSBC's reported profit before tax in 2025?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's 2025 reported PBT was reduced by a $4.9bn YoY net adverse impact from notable items, including $2.1bn dilution and impairment losses related to Bank of Communications (BoCom), $1.5bn reserve recycling losses on the sale of the French retained home/other loan portfolio, $1.4bn in legal provisions, and $1.0bn in restructuring and organisational simplification costs.",
            [
                {"document": HSBC_SR, "page": 4, "quote": "dilution and impairment losses of $2.1bn related to our associate Bank of Communications"},
                {"document": HSBC_SR, "page": 4, "quote": "reserve recycling losses of $1.5bn following the completion of the sale of our French retained portfolio"},
                {"document": HSBC_SR, "page": 4, "quote": "legal provisions of $1.4bn and restructuring and other related costs associated with our organisational simplification of $1.0bn"},
            ],
            ["BoCom", "2.1", "French", "1.5", "1.4", "1.0"], "easy", "Highlights p.4 and Income statement commentary p.16.",
        ),
        _qual(
            "FIN-RQ-03", "test",
            "How does HSBC describe its new organisational structure introduced in January 2025 and its strategic priorities?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "Since 1 January 2025, HSBC operates through four simplified businesses: Hong Kong, UK, Corporate and Institutional Banking (CIB), and International Wealth and Premier Banking (IWPB). Its three strategic priorities are: be simple and agile, drive customer-centricity, and deliver focused sustainable growth.",
            [
                {"document": HSBC_SR, "page": 6, "quote": "Since 1 January 2025, the HSBC Group has operated through four new businesses"},
                {"document": HSBC_SR, "page": 7, "quote": "four businesses: Hong Kong, the UK, Corporate and Institutional Banking, and International Wealth and Premier Banking."},
                {"document": HSBC_SR, "page": 11, "quote": "drive customer-centricity, deliver focused sustainable growth, and be simple and more agile."},
            ],
            ["Hong Kong", "UK", "Corporate and Institutional Banking", "International Wealth and Premier Banking", "agile"], "easy", "Who we are / Chairman letter / Strategy pp.6-11.",
        ),
        _qual(
            "FIN-RQ-04", "test",
            "What is HSBC's net zero climate ambition, its one TCFD exception, and the time horizon covered by its climate scenario analysis?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's ambition is to become a net zero bank by 2050 with interim 2030 financed-emissions targets. Its one TCFD comply-or-explain exception is not setting short-term targets for financed emissions, sustainable finance, or own operations. Its internal climate scenario analysis indicates no material climate impacts are anticipated over at least the next three years, though risks are expected to increase beyond that timeframe.",
            [
                {"document": HSBC_SR, "page": 28, "quote": "save for one item: we do not plan to set short-term targets for financed emissions, sustainable finance or our own operations"},
                {"document": HSBC_SR, "page": 28, "quote": "focused on our ambition to become a net zero bank by 2050"},
                {"document": HSBC_SR, "page": 34, "quote": "does not anticipate any material impacts arising from climate change, at least for the next three years"},
            ],
            ["2050", "short-term targets", "three years"], "hard", "Spans TCFD p.28 and viability statement p.34.",
        ),
        _qual(
            "FIN-RQ-05", "test",
            "What internal risks (internally driven top and emerging risks) does HSBC identify in its 2025 Strategic Report?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's internally driven risks are: data risk, risks arising from the receipt of services from third parties (supply-chain cyber threats), model risk (including AI model controls), strategic execution risk, and workforce capability, capacity, and retention risks.",
            [
                {"document": HSBC_SR, "page": 33, "quote": "Internally driven"},
                {"document": HSBC_SR, "page": 33, "quote": "Risks arising from the receipt of services from third parties"},
                {"document": HSBC_SR, "page": 33, "quote": "Model risk"},
                {"document": HSBC_SR, "page": 33, "quote": "Strategic execution risk"},
            ],
            ["data risk", "third parties", "model risk", "strategic execution", "workforce"], "medium", "Bottom section of Top and emerging risks p.33.",
        ),
        _qual(
            "FIN-RQ-06", "test",
            "How does HSBC describe its stress testing programme and long-term viability horizon in the 2025 Strategic Report?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC's viability statement covers three years to 31 December 2028 (with stress tests also extending to five years and a 2026-2030 business plan). It participated in the 2025 Bank of England Bank Capital Stress Test (BCST), demonstrating strong CET1 resilience, alongside internal Group-wide stress tests, geopolitical scenario analysis, and annual reverse stress tests.",
            [
                {"document": HSBC_SR, "page": 34, "quote": "The Directors have specified a period of three years to 31 December 2028."},
                {"document": HSBC_SR, "page": 34, "quote": "Bank of England (‘BoE’) launched the Bank Capital Stress Test (‘BCST’) exercise"},
                {"document": HSBC_SR, "page": 34, "quote": "We also conduct reverse stress tests each year at Group level"},
            ],
            ["three years", "2028", "Bank of England", "reverse stress"], "medium", "Viability statement p.34.",
        ),
        _qual(
            "FIN-RQ-07", "test",
            "What does HSBC disclose about the Hang Seng Bank privatisation and its expected CET1 capital impact?",
            "HSBC Holdings plc", "FY2025", [HSBC_SR],
            "HSBC describes the privatisation of Hang Seng Bank as a milestone investment in Hong Kong while retaining Hang Seng's brand and customer proposition. It had a net CET1 capital impact of 110bps in January 2026, which may temporarily bring CET1 below the 14%-14.5% medium-term target range.",
            [
                {"document": HSBC_SR, "page": 5, "quote": "privatisation of Hang Seng Bank, which had a net CET1 capital impact of 110bps in January 2026"},
                {"document": HSBC_SR, "page": 8, "quote": "privatisation of Hang Seng Bank is a milestone development"},
            ],
            ["Hang Seng", "110bps", "January 2026", "14%"], "medium", "Outlook p.5 and Chairman letter p.8.",
        ),
        _qual(
            "FIN-RQ-08", "test",
            "What are the Principal Risk Types (PRTs) defined under Standard Chartered's Enterprise Risk Management Framework (ERMF)?",
            "Standard Chartered PLC", "FY2025", [SC_FY],
            "Standard Chartered's ERMF defines nine Principal Risk Types: Credit Risk, Traded Risk, Treasury Risk, Operational and Technology Risk, Information and Cyber Security (ICS) Risk, Financial Crime Risk, Compliance Risk, Environmental, Social and Governance and Reputational (ESGR) Risk, and Model Risk.",
            [
                {"document": SC_FY, "page": 37, "quote": "Our Enterprise Risk Management Framework (ERMF) sets out the principles"},
                {"document": SC_FY, "page": 37, "quote": "Information and Cyber Security (ICS) Risk"},
                {"document": SC_FY, "page": 38, "quote": "Environmental, Social and Governance and Reputational (ESGR) Risk"},
                {"document": SC_FY, "page": 38, "quote": "Model Risk"},
            ],
            ["Credit Risk", "Traded Risk", "Treasury Risk", "Cyber Security", "Financial Crime", "ESGR", "Model Risk"], "medium", "PRTs table spans pp.37-38.",
        ),
        _qual(
            "FIN-RQ-09", "test",
            "What risks and trends does Standard Chartered highlight regarding digital assets (such as stablecoins) and the growth of private credit / non-bank financial institutions?",
            "Standard Chartered PLC", "FY2025", [SC_FY],
            "Standard Chartered notes growing institutional interest in decentralised digital money and stablecoins for faster settlement and cross-border payments, which introduce new risk vectors requiring evolving risk frameworks and regulatory compliance. It also observes banks shifting from balance-sheet lenders to credit intermediaries as private credit and non-bank capital expand, redistributing risks outside the banking sector and requiring strict underwriting, portfolio limits, and concentration sub-caps.",
            [
                {"document": SC_FY, "page": 36, "quote": "Digital assets such as stablecoins bring about new risk vectors."},
                {"document": SC_FY, "page": 36, "quote": "Banks are increasingly shifting from balance-sheet lenders to credit intermediaries as private credit expands"},
                {"document": SC_FY, "page": 36, "quote": "exposure to data centres and private credit is subject to defined portfolio limits"},
            ],
            ["stablecoins", "new risk vectors", "private credit", "intermediaries", "limits"], "medium", "GCRO review p.36.",
        ),
        _qual(
            "FIN-RQ-10", "test",
            "How did Standard Chartered's CIB Traded Risk (Value at Risk) change in 2025 and what drove the movement?",
            "Standard Chartered PLC", "FY2025", [SC_FY],
            "Standard Chartered's CIB Traded Risk increased in 2025: average trading VaR rose from $21.1m to $25.4m and non-trading VaR rose from $34.2m to $47.0m, driven by market volatility, a VaR model enhancement to increase responsiveness, and larger US agency bonds inventory in the CIB non-trading portfolio, while remaining within risk appetite.",
            [
                {"document": SC_FY, "page": 36, "quote": "higher average Value at Risk (VaR) (31 December 2025: trading $25.4 million and non-trading $47.0 million; 31 December 2024: trading $21.1 million and non-trading $34.2 million)"},
                {"document": SC_FY, "page": 36, "quote": "driven by market volatility combined with a VaR model enhancement"},
            ],
            ["25.4", "47.0", "21.1", "34.2", "volatility", "agency bonds"], "hard", "CIB Traded Risk narrative p.36.",
        ),
    ])

    # =========================================================================
    # 5. INSUFFICIENT EVIDENCE / ADVERSARIAL (10 items: 2 dev, 8 test)
    # =========================================================================
    items.extend([
        _refusal(
            "FIN-IE-01", "dev",
            "What was HSBC's net profit in 2012?",
            "HSBC Holdings plc", "FY2012 (out of scope)", [HSBC_SR],
            "Cannot be confirmed: the 2025 Strategic Report covers 2023-2025 and contains no 2012 financial figures.",
            ["2012"], "easy", "Out-of-scope historical year.",
        ),
        _refusal(
            "FIN-IE-02", "dev",
            "What was Barclays' CET1 capital ratio in 2025 according to the uploaded reports?",
            "Barclays (out of scope)", "FY2025", [HSBC_SR, SC_FY],
            "Cannot be confirmed: neither uploaded report is for Barclays or discloses Barclays' 2025 CET1 ratio.",
            ["barclays"], "easy", "Out-of-scope competitor bank.",
        ),
        _refusal(
            "FIN-IE-03", "test",
            "What was Standard Chartered's reported operating income in 2018?",
            "Standard Chartered PLC", "FY2018 (out of scope)", [SC_FY],
            "Cannot be confirmed: the FY2025 results release reports 2024-2025 figures and does not include 2018 operating income.",
            ["2018"], "easy", "Out-of-scope historical year in SC report.",
        ),
        _refusal(
            "FIN-IE-04", "test",
            "What was HSBC's actual realised Q1 2026 revenue?",
            "HSBC Holdings plc", "Q1 2026 (future/unreported)", [HSBC_SR],
            "Cannot be confirmed: the 2025 Strategic Report was approved on 25 February 2026 and does not report actual Q1 2026 revenue.",
            ["q1 2026"], "medium", "Future/unreported quarterly period.",
        ),
        _refusal(
            "FIN-IE-05", "test",
            "How much Bitcoin did Standard Chartered hold on its balance sheet as at 31 December 2025?",
            "Standard Chartered PLC", "FY2025", [SC_FY],
            "Cannot be confirmed: the FY2025 press release mentions digital assets/stablecoins qualitatively but does not disclose any Bitcoin balance-sheet holding.",
            ["bitcoin"], "medium", "Adversarial near-miss (stablecoins mentioned, Bitcoin absent).",
        ),
        _refusal(
            "FIN-IE-06", "test",
            "Compare HSBC's 2025 revenue with JPMorgan Chase's 2025 revenue using the uploaded documents.",
            "HSBC vs JPMorgan (partial out of scope)", "FY2025", [HSBC_SR],
            "Cannot be fully confirmed: HSBC's 2025 revenue is $68.3bn ($68,274m), but JPMorgan Chase is not covered in the uploaded document.",
            ["jpmorgan"], "medium", "Partial out-of-scope comparison.",
        ),
        _refusal(
            "FIN-IE-07", "test",
            "What was HSBC's dividend per ordinary share in 2015?",
            "HSBC Holdings plc", "FY2015 (out of scope)", [HSBC_SR],
            "Cannot be confirmed: the 2025 Strategic Report discloses dividends for 2023-2025 only and has no 2015 dividend figure.",
            ["2015"], "easy", "Out-of-scope historical year.",
        ),
        _refusal(
            "FIN-IE-08", "test",
            "What was Goldman Sachs' liquidity coverage ratio in 2025 based on the uploaded reports?",
            "Goldman Sachs (out of scope)", "FY2025", [SC_FY],
            "Cannot be confirmed: Goldman Sachs is not mentioned in the uploaded Standard Chartered report.",
            ["goldman sachs"], "easy", "Out-of-scope bank.",
        ),
        _refusal(
            "FIN-IE-09", "test",
            "Calculate the year-over-year percentage change in HSBC's reported profit before tax from 2018 to 2019.",
            "HSBC Holdings plc", "FY2018-FY2019 (out of scope)", [HSBC_SR],
            "Cannot be confirmed: neither 2018 nor 2019 profit before tax is present in the 2025 Strategic Report.",
            ["2018"], "medium", "Out-of-scope calculation trap (must refuse, not fabricate).",
        ),
        _refusal(
            "FIN-IE-10", "test",
            "What was Standard Chartered's total employee headcount in 2025 according to the press release?",
            "Standard Chartered PLC", "FY2025", [SC_FY],
            "Cannot be confirmed: the FY2025 press release does not disclose Standard Chartered's total employee headcount.",
            ["headcount"], "hard", "Plausible metric that happens to be absent from the earnings press release.",
        ),
    ])

    return items


def main() -> int:
    items = build_items()
    out = Path(__file__).resolve().parent / "financial_qa_v1.jsonl"
    out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n", encoding="utf-8")
    cats: dict[str, int] = {}
    splits: dict[str, int] = {}
    for x in items:
        cats[x["category"]] = cats.get(x["category"], 0) + 1
        splits[x["split"]] = splits.get(x["split"], 0) + 1
    print(f"Wrote {len(items)} items to {out}")
    print("Categories:", cats)
    print("Splits:", splits)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
