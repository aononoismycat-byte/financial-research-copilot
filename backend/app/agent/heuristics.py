"""Deterministic, rule-based helpers.

Used (a) to post-validate LLM outputs (e.g. years literally in the question),
(b) to generate fallback follow-up queries, and (c) by the no-LLM
"extractive" mode. Nothing here produces financial numbers.
"""

from __future__ import annotations

import re

from app.agent.schemas import QuestionAnalysis, SearchTask

_YEAR_RE = re.compile(r"\b(?:FY\s?)?((?:19|20)\d{2})\b", re.IGNORECASE)

# metric phrase -> alternative annual-report wordings (used for retry queries)
METRIC_SYNONYMS: dict[str, list[str]] = {
    "revenue": ["revenue", "net operating income", "total operating income", "total income"],
    "net profit": ["profit after tax", "profit attributable to ordinary shareholders", "net income"],
    "profit after tax": ["profit after tax", "profit for the year", "net income"],
    "profit before tax": ["profit before tax", "reported profit before tax", "pre-tax profit"],
    "net interest income": ["net interest income", "NII", "net interest margin"],
    "operating expenses": ["operating expenses", "total operating expenses", "costs"],
    "cost efficiency": ["cost efficiency ratio", "cost to income ratio"],
    "return on tangible equity": ["return on average tangible equity", "RoTE"],
    "cet1": ["common equity tier 1 ratio", "CET1 ratio", "capital ratio"],
    "earnings per share": ["basic earnings per share", "EPS", "diluted earnings per share"],
    "dividend": ["dividend per share", "dividends", "total dividend"],
    "total assets": ["total assets", "balance sheet"],
    "expected credit losses": ["expected credit losses", "ECL", "credit impairment charges"],
    "liquidity": ["liquidity risk", "liquidity coverage ratio", "net stable funding ratio", "funding"],
    "risk": ["principal risks", "top and emerging risks", "risk factors", "key risks"],
    "customer deposits": ["customer accounts", "customer deposits"],
    "staff costs": ["employee compensation and benefits", "staff costs", "employee pay", "total pay and benefits"],
    "loans": ["loans and advances to customers", "customer loans"],
}

_METRIC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("profit before tax", re.compile(r"profit before tax|pre-?tax profit|pbt\b", re.I)),
    ("profit after tax", re.compile(r"profit after tax|profit for the year", re.I)),
    ("net profit", re.compile(r"net (profit|income|earnings)\b|bottom line", re.I)),
    ("revenue", re.compile(r"revenue|total (operating )?income|turnover|net operating income", re.I)),
    ("net interest income", re.compile(r"net interest (income|margin)|\bnii\b|\bnim\b", re.I)),
    ("staff costs", re.compile(r"staff (pay|costs?)|employee (pay|costs?|compensation)|wages|salaries|personnel", re.I)),
    ("operating expenses", re.compile(r"operating expenses|opex|costs?\b", re.I)),
    ("cost efficiency", re.compile(r"cost[- ](efficiency|to[- ]income)", re.I)),
    ("return on tangible equity", re.compile(r"return on (average )?tangible equity|\brote\b", re.I)),
    ("cet1", re.compile(r"\bcet ?1\b|common equity tier", re.I)),
    ("earnings per share", re.compile(r"earnings per share|\beps\b", re.I)),
    ("dividend", re.compile(r"dividend", re.I)),
    ("total assets", re.compile(r"total assets", re.I)),
    ("expected credit losses", re.compile(r"expected credit loss|\becl\b|impairment", re.I)),
    ("customer deposits", re.compile(r"deposits|customer accounts", re.I)),
    ("loans", re.compile(r"loans and advances|customer loans|lending", re.I)),
    ("liquidity", re.compile(r"liquidity|funding|lcr\b|nsfr\b", re.I)),
    ("risk", re.compile(r"\brisks?\b", re.I)),
]

_CALC_RE = re.compile(
    r"\b(change|changed|growth|grow|grew|increase|increased|decrease|decreased|decline|declined|"
    r"year[- ]over[- ]year|yoy|y-o-y|compared (to|with) (the )?(prior|previous|last) year|"
    r"percentage|percent|ratio|margin of|as a (%|percent)|calculate|compute|proportion|share of)\b",
    re.I,
)
_YOY_RE = re.compile(r"year[- ]over[- ]year|\byoy\b|y-o-y|prior year|previous year|last year|grow|change", re.I)
_RATIO_RE = re.compile(r"\bratio\b|\bas a (%|percent(age)?) of\b|\bdivided by\b", re.I)
_COMPARE_RE = re.compile(r"\b(compare|comparison|versus|vs\.?|between|both|differences?)\b", re.I)
_QUAL_RE = re.compile(r"\b(risk|risks|strategy|outlook|why|explain|describe|discussion|factors|governance|esg|climate)\b", re.I)


def extract_years(text: str) -> list[int]:
    return sorted({int(y) for y in _YEAR_RE.findall(text or "")})


def detect_metrics(text: str) -> list[str]:
    found = [name for name, pat in _METRIC_PATTERNS if pat.search(text or "")]
    # "risk" is generic; keep it only if nothing more specific was found or it is a qualitative ask
    if len(found) > 1 and "risk" in found and "liquidity" in found:
        found.remove("risk")
    return found


def match_companies(text: str, documents: list[dict]) -> list[str]:
    low = (text or "").lower()
    out = []
    for d in documents:
        comp = (d.get("company") or "").strip()
        if not comp:
            continue
        first = re.split(r"\s+", comp)[0].lower()
        if comp.lower() in low or (len(first) >= 3 and re.search(rf"\b{re.escape(first)}\b", low)):
            out.append(comp)
    return list(dict.fromkeys(out))


def heuristic_analysis(question: str, documents: list[dict]) -> QuestionAnalysis:
    metrics = detect_metrics(question)
    years = extract_years(question)
    companies = match_companies(question, documents)
    needs_calc = bool(_CALC_RE.search(question)) and not _QUAL_RE.search(question)
    calc_type = "none"
    if needs_calc:
        calc_type = "ratio" if _RATIO_RE.search(question) else ("yoy_growth" if _YOY_RE.search(question) else "percent_change")
    if _COMPARE_RE.search(question) and (len(companies) > 1 or len(documents) > 1):
        intent = "comparison"
    elif needs_calc:
        intent = "calculation"
    elif _QUAL_RE.search(question):
        intent = "qualitative"
    elif metrics:
        intent = "metric_lookup"
    else:
        intent = "other"
    return QuestionAnalysis(
        intent=intent, companies=companies, years=years, metrics=metrics,
        needs_calculation=needs_calc, calculation_type=calc_type,
        information_needs=[f"{m} {' '.join(map(str, years))}".strip() for m in metrics] or [question[:120]],
    )


def heuristic_plan(question: str, analysis: QuestionAnalysis, documents: list[dict], max_tasks: int = 5) -> list[SearchTask]:
    tasks: list[SearchTask] = [SearchTask(query=question, rationale="original question")]
    year_str = " ".join(str(y) for y in analysis.years)
    for m in analysis.metrics:
        tasks.append(SearchTask(query=f"{m} {year_str}".strip(), rationale=f"locate {m}"))
    return tasks[:max_tasks]


def fallback_followups(analysis: QuestionAnalysis, issued: list[str], limit: int = 3) -> list[str]:
    """Alternative wordings for each metric that have not been searched yet."""
    issued_low = {q.lower().strip() for q in issued}
    year_str = " ".join(str(y) for y in analysis.years)
    out: list[str] = []
    for metric in analysis.metrics or []:
        key = metric.lower()
        alts = METRIC_SYNONYMS.get(key)
        if not alts:  # map free-text metric names ("staff pay") onto a canonical metric
            canonical = [c for c in detect_metrics(metric) if c in METRIC_SYNONYMS]
            alts = METRIC_SYNONYMS[canonical[0]] if canonical else None
        alts = alts or next((v for k, v in METRIC_SYNONYMS.items() if k in key or key in k), [])
        for alt in alts:
            q = f"{alt} {year_str}".strip()
            if q.lower() not in issued_low and q not in out:
                out.append(q)
                break
    return out[:limit]


def coverage(analysis: QuestionAnalysis, texts: list[str]) -> tuple[list[str], list[int]]:
    """Return (metrics_missing, years_missing) w.r.t. the evidence texts."""
    blob = "\n".join(texts).lower()
    missing_metrics = []
    for m in analysis.metrics:
        alts = [m] + METRIC_SYNONYMS.get(m.lower(), [])
        if not any(a.lower() in blob for a in alts):
            missing_metrics.append(m)
    missing_years = [y for y in analysis.years if str(y) not in blob]
    return missing_metrics, missing_years
