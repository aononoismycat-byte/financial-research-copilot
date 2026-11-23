# Benchmark Evaluation Report — A (Naive RAG) vs B (RAG + Tools) vs C (Full LangGraph Agent)

> **Run type:** `dry_run_extractive`  
> **Model:** `extractive (no LLM)` (provider `extractive`, temperature `0.0`, reasoning_effort `none`)  
> **Embeddings & Retrieval:** `fastembed` / `BAAI/bge-small-en-v1.5`, `top_k=6`, chunk `1200/200`  
> **Dataset:** `financial_qa_v1.jsonl` · Split `dev` · Evaluated questions per system: **12**  
> **Git commit:** `5ee0cdc` · Hardware: Windows 10 / Python 3.11.4  
> **Raw outputs:** `eval/results/dry_run_dev.jsonl` (reproducible via `python eval/generate_report.py`)

## 1. Executive Comparison Table

Exact deterministic metrics, rule-based metrics, retrieval metrics, and system performance are reported **separately** (never collapsed into a single score).

| Metric Group | Metric | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent |
|---|---|---|---|---|
| Exact | Calculation Answer Numeric Accuracy | 33.3% (1/3, 95% CI 6–79%) | 33.3% (1/3, 95% CI 6–79%) | 33.3% (1/3, 95% CI 6–79%) |
| Exact | Grounded Python Tool Calculation Accuracy | 0.0% (0/3) | 0.0% (0/3) | 0.0% (0/3) |
| Exact | All Numeric Items Accuracy (FE + FC) | 66.7% (4/6) | 66.7% (4/6) | 66.7% (4/6) |
| Exact | Correct Refusal Rate (Insufficient Evidence) | 0.0% (0/2) | 0.0% (0/2) | 50.0% (1/2) |
| Exact | False Refusal Rate (lower is better) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) |
| Exact | Citation Page Hit Rate | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| Exact | Citation Page Precision (mean) | 36.66% | 36.66% | 41.67% |
| Exact | Dual-Document Comparison Citation Rate | 50.0% (1/2) | 50.0% (1/2) | 50.0% (1/2) |
| Exact | Unsupported Numeric Claim Rate (lower is better) | 0.0% (0/10) | 0.0% (0/10) | 0.0% (0/10) |
| Retrieval | Evidence Recall@K (mean) | 95.00% | 95.00% | 100.00% |
| Retrieval | Evidence Any-Page Hit Rate | 100.0% (10/10) | 100.0% (10/10) | 100.0% (10/10) |
| Retrieval | Retrieval Rounds (mean / max) | 1.00 / 1 | 1.00 / 1 | 2.00 / 3 |
| Retrieval | Retrieval Latency (mean / p50) | 0.03s / 0.03s | 0.03s / 0.03s | 0.09s / 0.09s |
| Rule-based | Overall Category-Aware Rule Correctness | 41.7% (5/12, 95% CI 19–68%) | 41.7% (5/12, 95% CI 19–68%) | 41.7% (5/12, 95% CI 19–68%) |
| Rule-based | Key-Point Rubric Recall (mean) | 43.33% | 43.33% | 39.76% |
| System | Total Latency Mean / Median (p50) | 0.03s / 0.03s | 0.03s / 0.03s | 0.11s / 0.11s |
| System | Total Latency Tail (p90 / p95) | 0.05s / 0.05s | 0.05s / 0.05s | 0.14s / 0.16s |
| System | LLM Calls (mean / total) | 0.00 / 0 | 0.00 / 0 | 0.00 / 0 |
| System | Tokens per Question (mean / total) | Not reported | Not reported | Not reported |
| System | Estimated API Cost (USD) | $0.00 (local / unpriced) | $0.00 (local / unpriced) | $0.00 (local / unpriced) |
| System | Error / Timeout Rate | 0.0% (0/12) / 0.0% (0/12) | 0.0% (0/12) / 0.0% (0/12) | 0.0% (0/12) / 0.0% (0/12) |

## 2. Category Breakdown (Rule-Based Correctness & Citation Page Hit)

| Category | A: Naive RAG (Rule / Cite) | B: RAG + Tools (Rule / Cite) | C: Full LangGraph Agent (Rule / Cite) |
|---|---|---|---|
| `factual_extraction` | 100.0% (3/3) · 100.0% (3/3) | 100.0% (3/3) · 100.0% (3/3) | 100.0% (3/3) · 100.0% (3/3) |
| `financial_calculation` | 33.3% (1/3) · 100.0% (3/3) | 33.3% (1/3) · 100.0% (3/3) | 33.3% (1/3) · 100.0% (3/3) |
| `cross_document_comparison` | 50.0% (1/2) · 100.0% (2/2) | 50.0% (1/2) · 100.0% (2/2) | 0.0% (0/2) · 100.0% (2/2) |
| `risk_qualitative` | 0.0% (0/2) · 100.0% (2/2) | 0.0% (0/2) · 100.0% (2/2) | 0.0% (0/2) · 100.0% (2/2) |
| `insufficient_evidence` | 0.0% (0/2) · — | 0.0% (0/2) · — | 50.0% (1/2) · — |

## 3. Paired Question-Level Comparisons (Uncertainty-Aware)

| Comparison | Common N | Upgraded (Only B/C Pass) | Regressed (Only Baseline Pass) | Both Pass | Both Fail |
|---|---|---|---|---|---|
| `B_vs_A_rule_correct` | 12 | **+0** | -0 | 5 | 7 |
| `B_vs_A_calc_accuracy` | 6 | **+0** | -0 | 4 | 2 |
| `C_vs_B_rule_correct` | 12 | **+1** | -1 | 4 | 6 |
| `C_vs_A_rule_correct` | 12 | **+1** | -1 | 4 | 6 |

## 4. Comparison Charts

![category_correctness](charts/category_correctness.svg)

![exact_quality_metrics](charts/exact_quality_metrics.svg)

![latency_and_calls](charts/latency_and_calls.svg)

## 5. Error Taxonomy Across Systems

| Failure Mode | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent |
|---|---|---|---|
| `calculation_wrong_value` | 2 | 2 | 2 |
| `missed_refusal` | 2 | 2 | 1 |
| `no_calculator_used` | 3 | 3 | 3 |
| `one_sided_comparison` | 1 | 1 | 1 |

## 6. Representative Case-Level Differences & Failures

### `FIN-CM-01` (cross_document_comparison, medium)
**Question:** Compare the liquidity positions and liquidity coverage ratios (LCR) of HSBC and Standard Chartered at the end of 2025.  
**Reference:** HSBC reported an LCR of 137% (12-month average), NSFR of 143%, and average HQLA of $702.1bn ($702,123m), whereas Standard Chartered reported a point-in-time LCR of 155.4% (155%), up 17 percentage points YoY and well above the 100% regulatory minimum.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=0 · 0.1s · tags=`one_sided_comparison` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`one_sided_comparison` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=1 · calls=0 · 0.1s · tags=`none` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._

### `FIN-CM-02` (cross_document_comparison, easy)
**Question:** Compare the CET1 capital ratios and leverage ratios of HSBC and Standard Chartered as at 31 December 2025.  
**Reference:** At 31 December 2025, HSBC reported a CET1 ratio of 14.9% and a leverage ratio of 5.3%, both higher than Standard Chartered's CET1 ratio of 14.1% and UK leverage ratio of 4.7%.
- **A: Naive RAG**: rule_ok=`True` · rounds=1 · calls=0 · 0.0s · tags=`none` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=0 · 0.0s · tags=`none` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=1 · calls=0 · 0.1s · tags=`one_sided_comparison` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._

### `FIN-FC-01` (financial_calculation, easy)
**Question:** How did HSBC's profit after tax change year over year from 2024 to 2025 in percentage terms?  
**Reference:** -7.47% ((23131 - 24999) / 24999 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`no_calculator_used, calculation_wrong_value` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`no_calculator_used, calculation_wrong_value` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=3 · calls=0 · 0.1s · tags=`no_calculator_used, calculation_wrong_value` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._

### `FIN-FC-03` (financial_calculation, medium)
**Question:** Calculate HSBC's total operating expenses as a percentage of reported revenue in 2025 (ratio as a percentage).  
**Reference:** 53.36% (36428 / 68274 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`no_calculator_used, calculation_wrong_value` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`no_calculator_used, calculation_wrong_value` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=3 · calls=0 · 0.2s · tags=`no_calculator_used, calculation_wrong_value` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._

### `FIN-IE-01` (insufficient_evidence, easy)
**Question:** What was HSBC's net profit in 2012?  
**Reference:** Cannot be confirmed: the 2025 Strategic Report covers 2023-2025 and contains no 2012 financial figures.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`missed_refusal` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`missed_refusal` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=3 · calls=0 · 0.1s · tags=`none` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._

### `FIN-IE-02` (insufficient_evidence, easy)
**Question:** What was Barclays' CET1 capital ratio in 2025 according to the uploaded reports?  
**Reference:** Cannot be confirmed: neither uploaded report is for Barclays or discloses Barclays' 2025 CET1 ratio.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`missed_refusal` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`missed_refusal` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=3 · calls=0 · 0.1s · tags=`missed_refusal` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._

### `FIN-RQ-01` (risk_qualitative, easy)
**Question:** What are the externally driven top and emerging risks highlighted in HSBC's 2025 report?  
**Reference:** HSBC's externally driven top and emerging risks are: geopolitical and macroeconomic risks, technology and cybersecurity risk, ESG risks (climate change, nature, human rights), financial crime risk, digitalisation and technological advances risk (including GenAI), and evolving regulatory environment risk.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`none` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`none` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=1 · calls=0 · 0.1s · tags=`none` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._

### `FIN-RQ-02` (risk_qualitative, easy)
**Question:** What principal notable items reduced HSBC's reported profit before tax in 2025?  
**Reference:** HSBC's 2025 reported PBT was reduced by a $4.9bn YoY net adverse impact from notable items, including $2.1bn dilution and impairment losses related to Bank of Communications (BoCom), $1.5bn reserve recycling losses on the sale of the French retained home/other loan portfolio, $1.4bn in legal provisions, and $1.0bn in restructuring and organisational simplification costs.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`none` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=0 · 0.0s · tags=`none` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=1 · calls=0 · 0.1s · tags=`none` — _Extractive mode (no LLM configured): below are the most relevant verbatim passages from the selected documents. No synthesis or calculation was performed._

## 7. Experimental Controls & Limitations

- **Controlled variables:** Identical frozen SQLite corpus & chunks (`1200/200`), identical `fastembed:BAAI/bge-small-en-v1.5` + FTS5 hybrid retriever, identical `retrieval_top_k=6`, identical LLM (`temperature=0`), sequential execution with no concurrent indexing, and explicit model warm-up prior to timing.
- **Shared post-processing:** `validate_citations`, `build_citations`, and `unverified_numbers` warning generation are shared across A, B, and C so citation formatting and unsupported-number telemetry are measured on identical footing. Note that `unverified_numbers` flags literal formula constants such as `100` (from `* 100` in percentage explanations) when `100` does not appear verbatim in the cited passage.
- **Sample size & uncertainty:** 95% Wilson confidence intervals are reported above; small per-category sample sizes (2–3 items per category in this run) mean modest percentage differences should not be over-interpreted as universal statistical proof.
- **Single local model family:** Live runs used local `qwen3-8b-8k` (8B quantized via Ollama) because no commercial cloud API keys were provided; frontier models (e.g. GPT-4o, Gemini 2.5 Pro/Flash, Claude) may show different absolute accuracy, false-refusal, and latency trade-offs.
