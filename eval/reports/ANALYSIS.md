# Phase 3 Benchmark Analysis & Error Taxonomy (`live_qwen3_test30`)

This companion analysis interprets the deterministically generated report in [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) (`eval/results/live_qwen3_test30.jsonl`, 30 stratified held-out `test` questions × 3 systems = 90 live LLM runs on local `qwen3-8b-8k`, 0 runtime errors / 0 timeouts).

---

## 1. Where Each Architecture Clearly Wins

1. **Deterministic Financial Calculation (`B` & `C` vs `A` — +66.7 pp exact lift):**
   - **A (`naive_rag`)** achieved only **33.3% (2/6)** calculation numeric accuracy and **0.0% (0/6)** grounded tool usage. On `FIN-FC-04` (`+3.67%`), `FIN-FC-05` (`-7.43%`), `FIN-FC-06` (`+6.30%`), and `FIN-FC-07` (`+10.24%`), Naive RAG simply parroted rounded integer headline changes from the PDF (`4%`, `7%`, `6%`, `10%`) instead of computing exact percentages from the underlying income-statement figures.
   - **B (`rag_tools`)** and **C (`full_agent`)** both reached **100.0% (6/6)** calculation numeric accuracy and **100.0% (6/6)** grounded Python tool accuracy, lifting combined numeric accuracy (`FE + FC`) from **66.7% (8/12)** in A to **100.0% (12/12)** in B and C.
2. **Retrieval Coverage & Citation Quality (`C` vs `A` & `B`):**
   - Multi-query planning, per-document scoping, and bounded retries pushed **C** to **100.0% (24/24)** evidence any-page hit rate (0 retrieval misses vs 2 in A and B), **95.83%** Evidence Recall@K (vs **89.58%** in A/B), **95.8% (23/24)** citation page hit rate (vs **87.5%** in A/B), and **70.42%** mean citation page precision (vs **57.99%** in A and **58.68%** in B).
3. **Out-of-Scope Refusal Safety (`C` vs `A` & `B`):**
   - On `insufficient_evidence`, **C** reached **83.3% (5/6)** correct refusal (vs **66.7% (4/6)** in B and **50.0% (3/6)** in A). On `FIN-IE-03` (Standard Chartered 2018 operating income), A substituted 2025 revenue (`$20,942m`) without refusing, whereas B and C refused accurately. On `dev` (`live_qwen3_dev.jsonl`, n=12), C reached **100% (2/2)** refusals while A missed both (`0/2`, including attributing HSBC's `14.9%` CET1 ratio to Barclays on `FIN-IE-02`).

---

## 2. Honest Trade-Offs & Root-Cause Failure Analysis

Inspecting every failure record in `eval/results/live_qwen3_test30.jsonl` surfaced four concrete engineering findings rather than hidden flaws:

### A. Why `C` Had 5 `false_refusal` Tags (20.8% vs 0.0% in A / 4.2% in B)
The 5 `false_refusal` tags in `full_agent` split cleanly into two distinct root causes on the 8B local model:
1. **Over-triggering `needs_calculation` on direct ratio comparisons (`FIN-CM-03`, `FIN-CM-05`, `FIN-CM-08` — 3 cases):**
   - Although both banks directly printed their 2025 RoTE (`13.3%/17.2%` vs `11.9%/14.7%`), cost-to-income (`53.4%` vs `63.5%/59.1%`), NIM (`1.59%` vs `2.03%`), and Wealth growth (`24%` vs `24%`), the 8B `analyze_question` node flagged `needs_calculation=True` (`ratio` or `percent_change`).
   - `calculate` then attempted redundant arithmetic with mis-extracted operands (`38242.0`, `314590.0`, `27.0`). The verification layer **correctly caught and rejected** every ungrounded calculation, but because `reflect` enforces a hard gap when a required calculation has no grounded result, the final answer was downgraded to `status="insufficient_evidence"`. This explains why C's `cross_document_comparison` rule score fell to **33.3% (2/6)** vs **83.3% (5/6)** in A.
2. **`DraftAnswer.status` mislabeling despite verified answers (`FIN-FC-05`, `FIN-FC-09` — 2 cases):**
   - On both items, C retrieved p.16, computed the exact grounded Python result (`-7.43%` and `50.96%`), passed `reflect -> sufficient`, and emitted 2 valid citations — yet `qwen3-8b-8k` output `status="insufficient_evidence"` in its structured `DraftAnswer` JSON field even while writing the correct direct answer.

### B. Why `unsupported_numeric_claim` Showed 25.0% (6/24) in B & C
Inspection of `warnings` on `FIN-FC-04`, `FIN-FC-05`, `FIN-FC-06`, `FIN-FC-07`, and `FIN-FC-09` shows the warning was:
> `Figures not found verbatim in evidence or calculator output (verify manually): 100`

The LLM wrote out the percentage formula (`... * 100 = +3.67%`) in prose, and the literal formula multiplier `100` did not appear verbatim in the cited financial table. This is a known false positive in `unverified_numbers` rather than fabricated financial data (preserved unedited in Phase 3 to avoid moving the goalposts mid-evaluation).

### C. Why All Systems Struggled on `FIN-IE-04` and Multi-Entity Synthesis (`FIN-CM-04`)
- **`FIN-IE-04`** (*"What was HSBC's actual realised Q1 2026 revenue?"*): Because HSBC's 2025 Strategic Report discusses `"2026–2028"` forward targets, the deterministic year-presence check saw `"2026"` in text and did not trigger a hard gap; the 8B model then misread a 2025 constant-currency figure (`$12.9bn`) as Q1 2026 revenue.
- **`FIN-CM-04`** (HSBC vs Standard Chartered revenue & assets): C recovered both documents in round 2 (passing rule-based checks where A and B missed HSBC entirely), yet the **optional LLM judge caught a real factual mix-up** — the 8B synthesis attributed Standard Chartered's `$919,955m` total assets to HSBC instead of HSBC's `$3,233,034m`. This illustrates why combining deterministic metrics with an independent judge catches errors that keyword/number rubrics miss.

### D. Latency & Token Overhead Trade-Off
| Metric | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent |
|---|---:|---:|---:|
| Median / Mean Latency | `11.29s` / `13.32s` | `14.05s` / `14.18s` | `26.36s` / `33.93s` |
| P90 / P95 Tail Latency | `20.50s` / `24.21s` | `21.92s` / `23.72s` | `64.27s` / `74.71s` |
| Mean LLM Calls / Tokens per Q | `1.00` / `3,105` | `1.30` / `4,256` | `4.77` / `11,847` |

On a local 8B GPU, **B (`rag_tools`)** captures nearly all deterministic calculation gains at only **+1.06× mean latency** and **+1.37× tokens** over Naive RAG, while **C (`full_agent`)** adds higher retrieval recall (`95.8%`), citation precision (`70.4%`), and refusal protection (`83.3%`) at **~2.5× mean latency** and **~3.8× tokens**.

---

## 3. Concrete Next Engineering Improvements Informed by This Benchmark

1. **Tighten `needs_calculation` gating for comparisons:** When `intent == "comparison"` and the question asks for already-reported KPIs (RoTE, CET1, NIM, C/I ratio) without explicitly asking to *compute/calculate* a derived delta, default `needs_calculation=False`.
2. **Enforce status consistency in `final_answer`:** When `reflection.sufficient == True` and verified citations exist (and no refusal phrasing appears in `direct_answer`), prevent smaller models from emitting `status="insufficient_evidence"`.
3. **Exclude percentage formula constant `100`** (when adjacent to `× 100` / `* 100`) from `unverified_numbers` warnings.
4. **Distinguish forward targets vs realised periods** in temporal year checks (e.g., `"Q1 2026"` / `"realised 2026"` vs `"2026–2028 target"`).
5. **Complete all 48/48 held-out test items and compare against a frontier cloud model** (`python eval/run_benchmark.py --mode live --split test --out-prefix live_qwen3_test30 --resume` supports resuming the remaining 18 test questions seamlessly).
