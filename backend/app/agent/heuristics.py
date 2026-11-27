"""Deterministic, rule-based helpers.

Used (a) to post-validate LLM outputs (e.g. years literally in the question),
(b) to generate fallback follow-up queries, and (c) by the no-LLM
"extractive" mode. Nothing here produces financial numbers.
"""

from __future__ import annotations

import re
from typing import Literal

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
    "effective tax rate": ["effective tax rate", "effective rate", "tax expense"],
    "total equity": ["total equity", "total shareholders' equity", "shareholders' equity"],
    "share buybacks": ["share buy-backs", "share buybacks", "buy-back", "buyback"],
    "employees": ["full-time equivalent", "employees", "headcount", "workforce"],
    "tax expense": ["tax expense", "income tax", "taxation"],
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
    ("effective tax rate", re.compile(r"effective tax rate|tax rate", re.I)),
    ("total equity", re.compile(r"total (?:shareholders'? )?equity|shareholders'? equity", re.I)),
    ("share buybacks", re.compile(r"share buy-?backs?|buy-?backs?", re.I)),
    ("employees", re.compile(r"\bemployees?\b|headcount|full-time equivalent|\bfte\b", re.I)),
    ("tax expense", re.compile(r"tax expense|income tax|taxation", re.I)),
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
_REPORTED_RATIO_NAMES_RE = re.compile(
    r"\b(?:cost[- ]to[- ]income|cost[- ]efficiency|cet ?1|common equity tier ?1|tier ?1|capital|"
    r"liquidity coverage|net stable funding|leverage|payout|dividend payout|pay|"
    r"loan[- ]to[- ]deposit|coverage|efficiency)\s+ratios?\b",
    re.I,
)
_EXPLICIT_CALC_RE = re.compile(
    r"\b(calculate|compute|percentage (?:change|growth|increase|decrease|decline)|"
    r"percent (?:change|growth|increase|decrease|decline)|in percentage terms|"
    r"year[- ]over[- ]year|\byoy\b|y-o-y|ratio of\b|as a (?:percentage|percent|%) of\b|"
    r"divided by\b|proportion of\b|share of\b|"
    r"compared (?:to|with) (?:the )?(?:prior|previous|last) year)\b",
    re.I,
)
_REFUSAL_PHRASE_RE = re.compile(
    r"\b(cannot confirm|could not confirm|cannot be confirmed|could not find|"
    r"not (?:provided|included|available|found|disclosed|mentioned|covered|reported|stated)|"
    r"does not (?:include|contain|provide|disclose|cover|mention|report)|"
    r"no (?:relevant )?(?:data|information|evidence|figures?)|insufficient evidence|"
    r"out of scope|unable to (?:confirm|determine|answer|verify))\b",
    re.I,
)
_FORWARD_ASK_RE = re.compile(
    r"\b(target|targets|guidance|outlook|forecast|forecasts|expect|expected|expectations|"
    r"plan|planned|plans|ambition|ambitions|goal|goals|projection|projections|medium[- ]term)\b",
    re.I,
)
_ORDINAL_Q = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_Q_BEFORE_Y_RE = re.compile(r"\bQ([1-4])[-\s]*((?:19|20)\d{2})\b", re.I)
_Q_AFTER_NUM_RE = re.compile(r"\b([1-4])Q[-\s]*((?:19|20)\d{2}|\d{2})\b", re.I)
_Q_ORDINAL_RE = re.compile(r"\b(first|second|third|fourth)\s+quarter(?:\s+of)?\s+((?:19|20)\d{2})\b", re.I)


def extract_years(text: str) -> list[int]:
    return sorted({int(y) for y in _YEAR_RE.findall(text or "")})


def is_explicit_calculation(question: str) -> bool:
    """True when the question explicitly asks to compute a derived change, growth or ratio."""
    stripped = _REPORTED_RATIO_NAMES_RE.sub("", question or "")
    if _EXPLICIT_CALC_RE.search(stripped):
        return True
    if re.search(r"\bhow much did\b.*\b(change|grow|increase|decrease|rise|fall|spend)\b", stripped, re.I):
        if len(extract_years(stripped)) >= 2 or re.search(r"\b(percentage|percent|%)\b", stripped, re.I):
            return True
    return False


def has_refusal_phrase(text: str) -> bool:
    """Detect explicit insufficient-evidence / refusal phrasing in an answer."""
    return bool(_REFUSAL_PHRASE_RE.search(text or ""))


def detect_future_realised_years(question: str, years: list[int], documents: list[dict]) -> list[int]:
    """Return years requested as realised results that lie strictly after all document fiscal years."""
    doc_years = [int(d["fiscal_year"]) for d in documents if d.get("fiscal_year")]
    if not doc_years or _FORWARD_ASK_RE.search(question or ""):
        return []
    max_doc_year = max(doc_years)
    return sorted(y for y in years if y > max_doc_year)


def extract_quarters(text: str) -> list[tuple[int, int]]:
    """Extract (quarter, year) pairs mentioned in text (e.g. Q1 2026, 1Q26, first quarter 2026)."""
    found: set[tuple[int, int]] = set()
    for q, y in _Q_BEFORE_Y_RE.findall(text or ""):
        found.add((int(q), int(y)))
    for q, y in _Q_AFTER_NUM_RE.findall(text or ""):
        yr = int(y) if len(y) == 4 else 2000 + int(y)
        found.add((int(q), yr))
    for ord_word, y in _Q_ORDINAL_RE.findall(text or ""):
        found.add((_ORDINAL_Q[ord_word.lower()], int(y)))
    return sorted(found)


def missing_quarters(question: str, texts: list[str]) -> list[str]:
    """Return formatted quarter labels (e.g. 'Q1 2026') asked for but absent from all evidence."""
    quarters = extract_quarters(question)
    if not quarters:
        return []
    blob = "\n".join(texts)
    missing: list[str] = []
    ord_names = {1: "first", 2: "second", 3: "third", 4: "fourth"}
    for q, y in quarters:
        yy = f"{y % 100:02d}"
        pat = re.compile(
            rf"\b(?:Q{q}[-\s]*{y}|{q}Q[-\s]*(?:{y}|{yy})|{ord_names[q]}\s+quarter(?:\s+of)?\s+{y})\b",
            re.I,
        )
        if not pat.search(blob):
            missing.append(f"Q{q} {y}")
    return missing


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


_POSSESSIVE_ENTITY_RE = re.compile(
    r"\b([A-Z][A-Za-z&.-]+(?:\s+[A-Z][A-Za-z&.-]+){0,2})(?:['’]s|['’])(?=\s|$|[.,;?])"
)
_NON_COMPANY_TOKENS = {
    "company", "bank", "group", "firm", "report", "board", "management", "year",
    "hong", "kong", "china", "mainland", "asia", "europe", "london", "england",
    "uk", "us", "usa", "wealth", "strategic", "annual", "financial", "ordinary",
    "share", "shareholders", "tier", "equity", "common", "tangible", "return",
    "net", "interest", "income", "profit", "tax", "revenue", "assets", "capital",
    "liquidity", "credit", "risk", "risks", "ratio", "margin", "total", "reported",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "full", "quarter", "note",
}


def has_unmatched_company_mention(question: str, documents: list[dict]) -> bool:
    """True when the question appears to name a company absent from the selected documents."""
    if not documents:
        return False
    doc_tokens: set[str] = set()
    has_named_doc = False
    for d in documents:
        comp = (d.get("company") or "").strip()
        if comp:
            has_named_doc = True
        blob = f"{comp} {d.get('original_name') or ''}".lower()
        doc_tokens.update(tok for tok in re.findall(r"[a-z0-9]+", blob) if len(tok) >= 3)

    for phrase in _POSSESSIVE_ENTITY_RE.findall(question or ""):
        tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", phrase) if len(t) >= 3]
        meaningful = [t for t in tokens if t not in _NON_COMPANY_TOKENS]
        if meaningful and not any(t in doc_tokens for t in meaningful):
            return True

    if has_named_doc and not match_companies(question, documents):
        # Look for non-sentence-initial capitalized proper nouns not matching the selected document.
        tail = re.sub(r"^\s*[A-Z][a-z]+", "", question or "")
        for tok in re.findall(r"\b([A-Z][a-z]{2,})\b", tail):
            low = tok.lower()
            if low not in _NON_COMPANY_TOKENS and low not in doc_tokens:
                return True
    return False


def classify_route(question: str, documents: list[dict]) -> tuple[Literal["fast", "deep"], str, QuestionAnalysis]:
    """Zero-LLM adaptive routing triage: decide Fast-Path vs Deep-Research Path."""
    analysis = heuristic_analysis(question, documents)
    q_years = extract_years(question)
    years = sorted(set(analysis.years) | set(q_years))
    if analysis.calculation_type == "yoy_growth" and len(years) == 1:
        years = [years[0] - 1, years[0]]
    analysis.years = years

    if len(documents) > 1 or analysis.intent == "comparison":
        return "deep", "multi-document or comparison query", analysis
    if has_unmatched_company_mention(question, documents):
        return "deep", "unmatched company mention requires reflection", analysis
    if detect_future_realised_years(question, analysis.years, documents):
        return "deep", "future realised period requires reflection", analysis
    if extract_quarters(question):
        return "deep", "quarter-specific period requires reflection", analysis
    return "fast", f"single-doc {analysis.intent}", analysis


def heuristic_analysis(question: str, documents: list[dict]) -> QuestionAnalysis:
    metrics = detect_metrics(question)
    years = extract_years(question)
    companies = match_companies(question, documents)
    stripped = _REPORTED_RATIO_NAMES_RE.sub("", question or "")
    is_compare = bool(_COMPARE_RE.search(question)) and (len(companies) > 1 or len(documents) > 1)
    if is_compare:
        needs_calc = is_explicit_calculation(question)
    else:
        needs_calc = bool(_CALC_RE.search(stripped)) and not _QUAL_RE.search(question)
    calc_type = "none"
    if needs_calc:
        calc_type = "ratio" if _RATIO_RE.search(stripped) else ("yoy_growth" if _YOY_RE.search(stripped) else "percent_change")
    if is_compare:
        intent = "comparison"
    elif needs_calc:
        intent = "calculation"
    elif _QUAL_RE.search(question):
        intent = "qualitative"
    elif metrics or re.match(r"^\s*(what|how much|how many)\b", question or "", re.I):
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
