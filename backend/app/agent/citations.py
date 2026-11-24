"""Citation validation, snippet selection and numeric grounding checks."""

from __future__ import annotations

import math
import re

from app.agent.schemas import Citation, Evidence
from app.tools.financial import CalculationResult, extract_numbers

CITE_RE = re.compile(r"\[(E\d+)\]")
_SENT_SPLIT_RE = re.compile(r"(?<=[.;:!?])\s+|\n+")
_WORD_RE = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 2}


def best_snippet(text: str, focus: str, max_len: int = 320) -> str:
    """Pick the passage segment that best overlaps ``focus`` (numbers weigh more)."""
    segments = [s.strip() for s in _SENT_SPLIT_RE.split(text) if len(s.strip()) > 3]
    if not segments:
        return text[:max_len]
    focus_words = _words(focus)
    focus_nums = {abs(n) for n in extract_numbers(focus) if not (1900 <= n <= 2100)}
    best_i, best_score = 0, -1.0
    for i, seg in enumerate(segments):
        seg_words = _words(seg)
        seg_nums = {abs(n) for n in extract_numbers(seg)}
        raw = len(seg_words & focus_words) + 3 * len(seg_nums & focus_nums)
        # density normalisation: prefer a short matching line (e.g. one table
        # row) over a long header that merely repeats the same words
        score = raw / (1.0 + len(seg_words) / 12.0)
        if score > best_score:
            best_i, best_score = i, score
    # grow the window with neighbouring segments up to max_len
    lo = hi = best_i
    snippet = segments[best_i]
    while len(snippet) < max_len * 0.6 and (lo > 0 or hi < len(segments) - 1):
        if hi < len(segments) - 1:
            hi += 1
        elif lo > 0:
            lo -= 1
        snippet = " ".join(segments[lo:hi + 1])
    if len(snippet) > max_len:
        snippet = snippet[:max_len].rsplit(" ", 1)[0] + " ..."
    return snippet


def validate_citations(text: str, evidence: list[Evidence]) -> tuple[str, list[str], list[str]]:
    """Return (text_with_invalid_markers_removed, valid_ids_in_order, invalid_ids)."""
    known = {e.id for e in evidence}
    valid: list[str] = []
    invalid: list[str] = []
    for eid in CITE_RE.findall(text):
        if eid in known:
            if eid not in valid:
                valid.append(eid)
        elif eid not in invalid:
            invalid.append(eid)
    cleaned = CITE_RE.sub(lambda m: m.group(0) if m.group(1) in known else "", text)
    return cleaned, valid, invalid


def build_citations(answer_text: str, cited_ids: list[str], evidence: list[Evidence]) -> list[Citation]:
    by_id = {e.id: e for e in evidence}
    out: list[Citation] = []
    for eid in cited_ids:
        e = by_id[eid]
        # focus on the answer sentences that cite this evidence
        focus = " ".join(s for s in _SENT_SPLIT_RE.split(answer_text) if f"[{eid}]" in s) or answer_text
        out.append(Citation(evidence_id=eid, document_id=e.document_id, document_name=e.document_name,
                            page=e.page, snippet=best_snippet(e.text, focus), passage=e.text))
    return out


def unverified_numbers(answer_text: str, evidence: list[Evidence], calcs: list[CalculationResult],
                       question: str = "") -> list[str]:
    """Numbers stated in the answer that appear neither in evidence, tool results nor the question."""
    text = CITE_RE.sub(" ", answer_text)
    known: list[float] = []
    for e in evidence:
        known.extend(abs(n) for n in extract_numbers(e.text))
    known.extend(abs(n) for n in extract_numbers(question))
    for c in calcs:
        if c.value is not None:
            known.extend({abs(round(c.value, d)) for d in (0, 1, 2, 3)})
        if c.display:
            known.extend(abs(n) for n in extract_numbers(c.display))
        for i in c.inputs:
            if i.value is not None:
                known.append(abs(i.value))
    known_set = known
    out: list[str] = []
    for m in re.finditer(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text):
        tok = m.group(0)
        try:
            v = abs(float(tok.replace(",", "")))
        except ValueError:
            continue
        if v.is_integer() and (1900 <= v <= 2100 or v < 10):
            continue  # years and small counts ("3 risks")
        # Ignore literal percentage scaling factor 100 in formulas ("* 100", "× 100", "100%"),
        # while still flagging monetary or basis-point figures like "$100m" or "100 bps".
        left = text[max(0, m.start() - 12):m.start()]
        right = text[m.end():m.end() + 4]
        if v == 100.0 and (re.search(r"(?:[*×]|(?:\b[xX]|\btimes|\bby))\s*$", left) or right.startswith("%")):
            continue
        if not any(math.isclose(v, k, rel_tol=1e-9, abs_tol=1e-9) for k in known_set):
            out.append(tok)
    return list(dict.fromkeys(out))
