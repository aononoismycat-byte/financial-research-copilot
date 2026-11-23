"""Consistency check: does the evidence itself state a different % change?

Annual reports frequently print the change right next to a figure
("... was 69,207, a 3.8% increase compared with 2024"). If the model feeds the
calculator figures that produce a materially different change, it almost
certainly picked the wrong pair of numbers (wrong column / wrong metric).
"""

from __future__ import annotations

import math
import re

_NUM_TOKEN = re.compile(r"\(?-?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?|\(?-?\d+(?:\.\d+)?\)?")
_UP = r"increase|increased|higher|up|growth|grew|rise|rose|improvement"
_DOWN = r"decrease|decreased|lower|down|decline|declined|fall|fell|reduction"
_PCT_AFTER = re.compile(
    rf"(\d+(?:\.\d+)?)\s?(?:%|per\s?cent)\s+({_UP}|{_DOWN})\b", re.IGNORECASE
)
_PCT_BEFORE = re.compile(
    rf"\b({_UP}|{_DOWN})\s+(?:of\s+|by\s+)?(\d+(?:\.\d+)?)\s?(?:%|per\s?cent)", re.IGNORECASE
)
WINDOW = 90


def _signed(word: str, value: str) -> float:
    v = float(value)
    return -v if re.fullmatch(_DOWN, word, re.IGNORECASE) else v


def stated_changes_near(value: float, text: str) -> list[float]:
    """Percentage changes printed within ``WINDOW`` chars after an occurrence of ``value``."""
    out: list[float] = []
    for m in _NUM_TOKEN.finditer(text or ""):
        tok = m.group(0).strip("()").replace(",", "")
        try:
            n = float(tok)
        except ValueError:
            continue
        if not math.isclose(abs(n), abs(value), rel_tol=1e-9, abs_tol=1e-9):
            continue
        window = text[m.end(): m.end() + WINDOW]
        for pm in _PCT_AFTER.finditer(window):
            out.append(_signed(pm.group(2), pm.group(1)))
        for pm in _PCT_BEFORE.finditer(window):
            out.append(_signed(pm.group(1), pm.group(2)))
    return out


def change_conflict(new_value: float, computed_pct: float, text: str, tolerance_pp: float = 1.0) -> str | None:
    """Return a conflict description, or None if consistent / nothing stated."""
    stated = stated_changes_near(new_value, text)
    if not stated:
        return None
    if any(abs(s - computed_pct) <= tolerance_pp for s in stated):
        return None
    shown = ", ".join(f"{s:+g}%" for s in stated)
    return (f"evidence states a change of {shown} next to {new_value:g}, but the calculation gives "
            f"{computed_pct:+.2f}%; the input figures are probably mismatched")
