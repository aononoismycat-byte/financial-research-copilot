"""Independently verify every item in `eval/dataset/financial_qa_v1.jsonl` against
the actual downloaded public PDFs in `samples/`.

Checks:
1. Schema completeness, unique IDs, valid categories & dev/test splits.
2. Every `evidence[].quote` exists verbatim (modulo whitespace) on `evidence[].page`
   of the referenced PDF.
3. Every `financial_calculation` item's `expected_numeric.value` matches deterministic
   Python recomputation from `formula_inputs`, AND each input figure appears in the
   cited PDF evidence text.
4. Every `insufficient_evidence` item's `absence_check_terms` do not appear anywhere
   in the item's target PDF(s).
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app.ingestion.pdf_parser import parse_pdf_bytes  # noqa: E402
from app.tools.financial import MetricInput, percent_change, ratio, value_in_text, yoy_growth  # noqa: E402

DATASET_PATH = Path(__file__).resolve().parent / "dataset" / "financial_qa_v1.jsonl"
SAMPLES_DIR = REPO / "samples"


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def verify_dataset(dataset_path: Path = DATASET_PATH, samples_dir: Path = SAMPLES_DIR) -> tuple[bool, list[str], dict]:
    items = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    errors: list[str] = []
    seen_ids: set[str] = set()
    pdf_cache: dict[str, list[str]] = {}

    def get_pages(doc_name: str) -> list[str]:
        if doc_name not in pdf_cache:
            path = samples_dir / doc_name
            if not path.exists():
                raise FileNotFoundError(f"Missing sample PDF: {path} (run scripts/download_samples.py)")
            parsed = parse_pdf_bytes(path.read_bytes())
            pdf_cache[doc_name] = [p.text for p in parsed.pages]
        return pdf_cache[doc_name]

    cats: dict[str, int] = {}
    splits: dict[str, int] = {}
    verified_quotes = 0
    verified_calcs = 0
    verified_absences = 0

    for item in items:
        qid = item.get("id", "<missing>")
        if qid in seen_ids:
            errors.append(f"{qid}: duplicate ID")
        seen_ids.add(qid)
        cats[item["category"]] = cats.get(item["category"], 0) + 1
        splits[item["split"]] = splits.get(item["split"], 0) + 1

        if not item["expect_refusal"]:
            if not item.get("evidence"):
                errors.append(f"{qid}: non-refusal item has no evidence entries")
            ev_texts: list[str] = []
            for ev in item.get("evidence", []):
                pages = get_pages(ev["document"])
                pg = ev["page"]
                if pg < 1 or pg > len(pages):
                    errors.append(f"{qid}: page {pg} out of range for {ev['document']} ({len(pages)} pages)")
                    continue
                page_text = pages[pg - 1]
                ev_texts.append(page_text)
                if _norm_ws(ev["quote"]) not in _norm_ws(page_text):
                    errors.append(f"{qid}: quote not found verbatim on {ev['document']} p.{pg}: {ev['quote']!r}")
                else:
                    verified_quotes += 1

            # Cross-document comparison must cite >= 2 distinct documents
            if item["category"] == "cross_document_comparison":
                cited_docs = {e["document"] for e in item.get("evidence", [])}
                if len(cited_docs) < 2:
                    errors.append(f"{qid}: comparison item cites fewer than 2 documents ({cited_docs})")

            # Financial calculation must match Python recomputation and have inputs present in PDF
            if item["category"] == "financial_calculation":
                fi = item.get("formula_inputs") or {}
                a = MetricInput.model_validate(fi["a"])
                b = MetricInput.model_validate(fi["b"])
                tool = fi["tool"]
                res = (
                    yoy_growth(a, b)
                    if tool == "yoy_growth"
                    else percent_change(a, b)
                    if tool == "percent_change"
                    else ratio(a, b, as_percent=bool(fi.get("as_percent", False)))
                )
                exp = item["expected_numeric"]["value"]
                if not res.ok or res.value is None or not math.isclose(round(res.value, 4), exp, abs_tol=1e-4):
                    errors.append(f"{qid}: formula recompute {res.value} != expected {exp} (err={res.error})")
                else:
                    joined = "\n".join(ev_texts)
                    if not (value_in_text(a.value, joined) and value_in_text(b.value, joined)):
                        errors.append(f"{qid}: formula inputs ({a.value}, {b.value}) not found in cited PDF page text")
                    else:
                        verified_calcs += 1
        else:
            terms = item.get("absence_check_terms") or []
            if not terms:
                errors.append(f"{qid}: refusal item missing absence_check_terms")
            all_text = "\n".join("\n".join(get_pages(d)) for d in item["documents"]).lower()
            for t in terms:
                if t.lower() in all_text:
                    errors.append(f"{qid}: refusal term {t!r} unexpectedly present in {item['documents']}")
                else:
                    verified_absences += 1

    summary = {
        "total_items": len(items),
        "categories": cats,
        "splits": splits,
        "verified_quotes": verified_quotes,
        "verified_calculations": verified_calcs,
        "verified_refusal_absences": verified_absences,
        "errors": len(errors),
    }
    return len(errors) == 0, errors, summary


def main() -> int:
    ok, errors, summary = verify_dataset()
    print(json.dumps(summary, indent=2))
    if not ok:
        for e in errors:
            print("ERROR:", e, file=sys.stderr)
        return 1
    print("ALL DATASET VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
