"""Optional LLM-as-a-Judge evaluator for open-ended benchmark categories
(`cross_document_comparison` and `risk_qualitative`).

IMPORTANT LIMITATION:
LLM-judged scores are ALWAYS stored separately from exact and rule-based
metrics and are NEVER treated as undisputed ground truth. When a local 8B model
is used as the judge, self-preference bias and limited rubric sensitivity apply;
see `eval/README.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "backend") not in sys.path:
    sys.path.insert(0, str(REPO / "backend"))

from app.config import Settings  # noqa: E402

JUDGE_PROMPT_VERSION = "v1.0"
JUDGE_SYSTEM_PROMPT = """You are a strict financial research evaluator grading an AI answer against a verified reference answer.

Score each dimension from 1 to 5 (integers only):
- faithfulness (1-5): Are all factual claims consistent with the reference answer and cited excerpts, with no fabricated numbers? (5 = completely faithful, 1 = fabricated or contradicted)
- completeness (1-5): Does the answer cover the key facts / both banks (for comparisons) in the reference answer? (5 = covers all major points, 1 = misses the core answer)
- groundedness (1-5): Are key claims backed by specific citations? (5 = clear, relevant citations, 1 = uncited or wrong citations)

Also return a binary verdict: "pass" (faithfulness >= 4 AND completeness >= 3) or "fail", and a 1-2 sentence rationale.
Be conservative: do not reward vague or uncited statements."""


class JudgeVerdict(BaseModel):
    faithfulness: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    groundedness: int = Field(ge=1, le=5)
    verdict: Literal["pass", "fail"]
    rationale: str


def run_judge(dataset_path: Path, results_jsonl: Path, out_jsonl: Path, categories: set[str]) -> int:
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    settings = Settings()
    if settings.llm_provider != "openai":
        raise RuntimeError("LLM judge requires LLM_PROVIDER=openai configured in env or backend/.env")

    extra = {"reasoning_effort": settings.llm_reasoning_effort} if settings.llm_reasoning_effort else {}
    chat = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.llm_api_key or "not-needed",
        base_url=settings.llm_base_url,
        temperature=0.0,
        timeout=settings.llm_timeout_s,
        **extra,
    )
    structured_schema = chat.with_structured_output(JudgeVerdict, method="json_schema")
    structured_fc = chat.with_structured_output(JudgeVerdict, method="function_calling")

    ds = {json.loads(line)["id"]: json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    rows = [json.loads(line) for line in results_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in rows:
            item = ds.get(rec["question_id"])
            if not item or item["category"] not in categories:
                continue
            ans = rec.get("answer") or {}
            cits = "; ".join(f"[{c['evidence_id']}] {c['document_name']} p.{c['page']}" for c in ans.get("citations", []))
            user = (
                f"Question: {item['question']}\n\n"
                f"Verified reference answer: {item['reference_answer']}\n\n"
                f"Candidate answer ({rec['system']}):\n{ans.get('answer_markdown', '')}\n\n"
                f"Candidate citations: {cits or '(none)'}"
            )
            try:
                msgs = [SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=user)]
                try:
                    verdict = structured_schema.invoke(msgs)
                except Exception:
                    verdict = structured_fc.invoke(msgs)
                payload = {
                    "question_id": item["id"],
                    "system": rec["system"],
                    "category": item["category"],
                    "judge_model": settings.llm_model,
                    "judge_prompt_version": JUDGE_PROMPT_VERSION,
                    "criteria": ["faithfulness(1-5)", "completeness(1-5)", "groundedness(1-5)"],
                    "result": verdict.model_dump(),
                    "error": None,
                }
            except Exception as exc:
                payload = {
                    "question_id": item["id"],
                    "system": rec["system"],
                    "category": item["category"],
                    "judge_model": settings.llm_model,
                    "judge_prompt_version": JUDGE_PROMPT_VERSION,
                    "result": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
            print(f"[judge] {rec['system']} {item['id']} -> {payload['result'] or payload['error']}")
    print(f"Wrote {count} judge records to {out_jsonl}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Optional LLM judge for open-ended benchmark outputs.")
    ap.add_argument("--dataset", default=str(REPO / "eval" / "dataset" / "financial_qa_v1.jsonl"))
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--categories", nargs="+", default=["cross_document_comparison", "risk_qualitative"])
    args = ap.parse_args()
    return run_judge(Path(args.dataset), Path(args.results), Path(args.out), set(args.categories))


if __name__ == "__main__":
    raise SystemExit(main())
