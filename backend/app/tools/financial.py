"""Deterministic financial calculation tools.

The LLM never produces calculation results itself. It may only *request* a
calculation (via tool calling) by passing input values that it read from the
evidence; the arithmetic, unit handling and validation happen here, in plain
Python, and are fully unit tested.

Supported operations
--------------------
* ``yoy_growth``      – year-over-year growth between two fiscal periods
* ``percent_change``  – relative change between any two values
* ``ratio``           – ratio of two metrics (e.g. cost / income)

Validation rules
----------------
* missing / non-finite values  -> error
* zero denominator             -> error
* currency mismatch            -> error (no FX conversion is attempted)
* percentage vs. amount mix    -> error
* scale mismatch (bn vs m)     -> converted explicitly, noted in warnings
* negative base                -> computed on |base|, warning emitted
* periods (yoy)                -> must be different and ordered; gap != 1y warns
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------

_SCALE_WORDS: dict[str, float] = {
    "trillion": 1e12, "tn": 1e12, "trn": 1e12, "t": 1e12,
    "billion": 1e9, "bn": 1e9, "b": 1e9, "bln": 1e9,
    "million": 1e6, "mn": 1e6, "m": 1e6, "mm": 1e6, "mln": 1e6,
    "thousand": 1e3, "k": 1e3, "000": 1e3, "000s": 1e3, "'000": 1e3,
}

_CURRENCY_ALIASES: dict[str, str] = {
    "us$": "USD", "usd": "USD", "$": "USD", "dollar": "USD", "dollars": "USD",
    "hk$": "HKD", "hkd": "HKD",
    "£": "GBP", "gbp": "GBP", "pound": "GBP", "pounds": "GBP",
    "€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR",
    "rmb": "CNY", "cny": "CNY", "¥": "CNY", "yuan": "CNY",
    "sgd": "SGD", "s$": "SGD", "jpy": "JPY", "inr": "INR", "chf": "CHF",
}

_PERCENT_TOKENS = {"%", "percent", "pct", "percentage"}
_BPS_TOKENS = {"bps", "bp", "basis points"}


@dataclass(frozen=True)
class ParsedUnit:
    kind: Literal["currency", "percent", "bps", "count", "unknown"]
    currency: str | None
    scale: float
    raw: str

    def describe(self) -> str:
        if self.kind == "percent":
            return "%"
        if self.kind == "bps":
            return "bps"
        scale_name = {1e12: "tn", 1e9: "bn", 1e6: "m", 1e3: "k", 1.0: ""}.get(self.scale, f"x{self.scale:g}")
        cur = self.currency or ""
        return f"{cur} {scale_name}".strip() or "units"


def parse_unit(unit: str | None) -> ParsedUnit:
    """Parse free-text units such as ``"USD bn"``, ``"$m"``, ``"%"``, ``"HK$ million"``."""
    raw = (unit or "").strip()
    text = raw.lower()
    if not text:
        return ParsedUnit("unknown", None, 1.0, raw)
    if text in _PERCENT_TOKENS or text.endswith("%"):
        return ParsedUnit("percent", None, 1.0, raw)
    if text in _BPS_TOKENS:
        return ParsedUnit("bps", None, 1.0, raw)

    currency: str | None = None
    # Symbols first (longest first so "us$" wins over "$")
    for alias in sorted(_CURRENCY_ALIASES, key=len, reverse=True):
        if not alias.isalpha() and alias in text:
            currency = _CURRENCY_ALIASES[alias]
            text = text.replace(alias, " ")
            break
    tokens = [t for t in re.split(r"[\s/,()]+", text) if t]
    scale = 1.0
    for tok in tokens:
        if currency is None and tok in _CURRENCY_ALIASES:
            currency = _CURRENCY_ALIASES[tok]
            continue
        if tok in _SCALE_WORDS:
            scale = _SCALE_WORDS[tok]
            continue
        # glued forms like "usdm", "usdbn"
        m = re.fullmatch(r"([a-z]{3})(bn|m|mn|k|tn)", tok)
        if m and m.group(1) in _CURRENCY_ALIASES:
            currency = currency or _CURRENCY_ALIASES[m.group(1)]
            scale = _SCALE_WORDS[m.group(2)]
    if currency:
        return ParsedUnit("currency", currency, scale, raw)
    if scale != 1.0 or any(t in {"shares", "employees", "units", "count"} for t in tokens):
        return ParsedUnit("count", None, scale, raw)
    return ParsedUnit("unknown", None, scale, raw)


# --------------------------------------------------------------------------
# Inputs / outputs
# --------------------------------------------------------------------------


class MetricInput(BaseModel):
    """A single figure read from a document."""

    value: float | None = Field(description="Numeric value exactly as printed (negative for losses).")
    unit: str = Field(description='Unit as printed, e.g. "USD bn", "$m", "%", "HK$ million".')
    period: str = Field(default="", description='Reporting period, e.g. "FY2025" or "2024".')
    label: str = Field(default="", description="Metric name, e.g. 'Profit before tax'.")


class CalculationResult(BaseModel):
    tool: Literal["yoy_growth", "percent_change", "ratio"]
    ok: bool
    value: float | None = None
    display: str | None = None
    formula: str = ""
    inputs: list[MetricInput] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None
    # Filled in by the agent (grounding verification against cited evidence)
    metric: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    grounded: bool | None = None
    grounding_notes: list[str] = Field(default_factory=list)


class CalculationError(ValueError):
    pass


def _year_of(period: str) -> int | None:
    m = re.search(r"(19|20)\d{2}", period or "")
    return int(m.group(0)) if m else None


def _require_value(x: MetricInput, name: str) -> float:
    if x.value is None:
        raise CalculationError(f"{name} value is missing")
    if isinstance(x.value, bool) or not isinstance(x.value, (int, float)):
        raise CalculationError(f"{name} value is not numeric")
    if not math.isfinite(float(x.value)):
        raise CalculationError(f"{name} value is not a finite number")
    return float(x.value)


def _align_units(a: MetricInput, b: MetricInput, warnings: list[str]) -> tuple[float, float, ParsedUnit]:
    """Return both values expressed in a common unit, or raise."""
    va, vb = _require_value(a, "first"), _require_value(b, "second")
    ua, ub = parse_unit(a.unit), parse_unit(b.unit)
    if (ua.kind == "percent") != (ub.kind == "percent"):
        raise CalculationError(f"cannot combine a percentage with a non-percentage ({a.unit!r} vs {b.unit!r})")
    if (ua.kind == "bps") != (ub.kind == "bps"):
        raise CalculationError(f"cannot combine basis points with other units ({a.unit!r} vs {b.unit!r})")
    if ua.kind == "currency" and ub.kind == "currency" and ua.currency != ub.currency:
        raise CalculationError(
            f"currency mismatch ({ua.currency} vs {ub.currency}); FX conversion is not supported"
        )
    if (ua.kind == "currency") != (ub.kind == "currency") and "unknown" not in (ua.kind, ub.kind):
        raise CalculationError(f"incompatible units ({a.unit!r} vs {b.unit!r})")
    if "unknown" in (ua.kind, ub.kind) and ua.kind != ub.kind:
        warnings.append(f"unit could not be fully verified ({a.unit!r} vs {b.unit!r})")
    if ua.scale != ub.scale:
        warnings.append(
            f"scale converted: {a.unit!r} and {b.unit!r} normalised to a common base before calculating"
        )
    return va * ua.scale, vb * ub.scale, ua


def _change(old: float, new: float, warnings: list[str]) -> float:
    if old == 0:
        raise CalculationError("base (denominator) value is zero; change is undefined")
    if old < 0:
        warnings.append("base value is negative; change computed relative to |base| and may be misleading")
    return (new - old) / abs(old) * 100.0


def percent_change(old: MetricInput, new: MetricInput) -> CalculationResult:
    warnings: list[str] = []
    try:
        o, n, unit = _align_units(old, new, warnings)
        pct = _change(o, n, warnings)
        display = f"{pct:+.2f}%"
        if unit.kind == "percent":
            pp = n - o
            display += f" (relative); {pp:+.2f} percentage points (absolute)"
        return CalculationResult(
            tool="percent_change", ok=True, value=round(pct, 6), display=display,
            formula="(new - old) / |old| x 100", inputs=[old, new], warnings=warnings,
        )
    except CalculationError as exc:
        return CalculationResult(tool="percent_change", ok=False, error=str(exc), inputs=[old, new],
                                 formula="(new - old) / |old| x 100", warnings=warnings)


def yoy_growth(current: MetricInput, prior: MetricInput) -> CalculationResult:
    warnings: list[str] = []
    formula = "(current - prior) / |prior| x 100"
    try:
        cy, py = _year_of(current.period), _year_of(prior.period)
        if cy is None or py is None:
            raise CalculationError("both periods must contain a fiscal year (e.g. 'FY2025')")
        if cy == py:
            raise CalculationError(f"current and prior periods are the same year ({cy})")
        if cy < py:
            raise CalculationError(f"current period ({cy}) precedes prior period ({py}); arguments swapped?")
        if cy - py != 1:
            warnings.append(f"periods are {cy - py} years apart; this is not a single-year YoY change")
        p, c, unit = _align_units(prior, current, warnings)
        pct = _change(p, c, warnings)
        display = f"{pct:+.2f}% YoY ({py} -> {cy})"
        if unit.kind == "percent":
            display += f"; {c - p:+.2f} percentage points"
        return CalculationResult(tool="yoy_growth", ok=True, value=round(pct, 6), display=display,
                                 formula=formula, inputs=[current, prior], warnings=warnings)
    except CalculationError as exc:
        return CalculationResult(tool="yoy_growth", ok=False, error=str(exc), inputs=[current, prior],
                                 formula=formula, warnings=warnings)


def ratio(numerator: MetricInput, denominator: MetricInput, as_percent: bool = False) -> CalculationResult:
    warnings: list[str] = []
    formula = "numerator / denominator" + (" x 100" if as_percent else "")
    try:
        if numerator.period and denominator.period and _year_of(numerator.period) != _year_of(denominator.period):
            warnings.append("numerator and denominator refer to different periods")
        n, d, _ = _align_units(numerator, denominator, warnings)
        if d == 0:
            raise CalculationError("denominator is zero; ratio is undefined")
        r = n / d
        value = r * 100.0 if as_percent else r
        display = f"{value:.2f}%" if as_percent else f"{value:.4f}x"
        return CalculationResult(tool="ratio", ok=True, value=round(value, 6), display=display,
                                 formula=formula, inputs=[numerator, denominator], warnings=warnings)
    except CalculationError as exc:
        return CalculationResult(tool="ratio", ok=False, error=str(exc), inputs=[numerator, denominator],
                                 formula=formula, warnings=warnings)


# --------------------------------------------------------------------------
# Grounding: verify a figure is literally present in the cited text
# --------------------------------------------------------------------------

_NUM_RE = re.compile(r"\(?-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?|\(?-?\d+(?:\.\d+)?\)?")


def extract_numbers(text: str) -> list[float]:
    """Extract numbers from text. Accounting negatives ``(1,234)`` become -1234."""
    out: list[float] = []
    for tok in _NUM_RE.findall(text or ""):
        neg = tok.startswith("(") and tok.endswith(")")
        clean = tok.strip("()").replace(",", "")
        try:
            v = float(clean)
        except ValueError:
            continue
        out.append(-abs(v) if neg else v)
    return out


def value_in_text(value: float, text: str) -> bool:
    """True if ``value`` (as printed, sign-insensitive) appears in ``text``."""
    if value is None or not math.isfinite(value):
        return False
    target = abs(value)
    for n in extract_numbers(text):
        if math.isclose(abs(n), target, rel_tol=1e-9, abs_tol=1e-9):
            return True
    return False


_CURRENCY_MARKERS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"HK\$|\bHKD\b"), "HKD"),
    (re.compile(r"(?<![A-Za-z])S\$|\bSGD\b"), "SGD"),
    (re.compile(r"(?<![A-Za-z])(?:US)?\$(?!\w*HK)|\bUSD\b"), "USD"),
    (re.compile(r"£|\bGBP\b"), "GBP"),
    (re.compile(r"€|\bEUR\b"), "EUR"),
    (re.compile(r"\bRMB\b|\bCNY\b"), "CNY"),
]


def currencies_in_text(text: str) -> set[str]:
    """Currencies explicitly printed in a passage (``$``, ``£``, ``HK$``, ``USD`` ...)."""
    found: set[str] = set()
    rest = text or ""
    for pat, code in _CURRENCY_MARKERS:
        if pat.search(rest):
            found.add(code)
            rest = pat.sub(" ", rest)  # so "HK$" is not also counted as "$"
    return found
