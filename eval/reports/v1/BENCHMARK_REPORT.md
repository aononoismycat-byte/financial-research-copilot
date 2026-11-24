# Benchmark Evaluation Report — A (Naive RAG) vs B (RAG + Tools) vs C (Full LangGraph Agent)

> **Run type:** `live_llm`  
> **Model:** `qwen3-8b-8k` (provider `openai`, temperature `0.0`, reasoning_effort `none`)  
> **Embeddings & Retrieval:** `fastembed` / `BAAI/bge-small-en-v1.5`, `top_k=6`, chunk `1200/200`  
> **Dataset:** `financial_qa_v1.jsonl` · Split `test` · Evaluated questions per system: **30**  
> **Git commit:** `5ee0cdc` · Hardware: Windows 10 / Python 3.11.4  
> **Raw outputs:** `eval/results/live_qwen3_test30.jsonl` (reproducible via `python eval/generate_report.py`)

## 1. Executive Comparison Table

Exact deterministic metrics, rule-based metrics, retrieval metrics, and system performance are reported **separately** (never collapsed into a single score).

| Metric Group | Metric | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent |
|---|---|---|---|---|
| Exact | Calculation Answer Numeric Accuracy | 33.3% (2/6, 95% CI 10–70%) | 100.0% (6/6, 95% CI 61–100%) | 100.0% (6/6, 95% CI 61–100%) |
| Exact | Grounded Python Tool Calculation Accuracy | 0.0% (0/6) | 100.0% (6/6) | 100.0% (6/6) |
| Exact | All Numeric Items Accuracy (FE + FC) | 66.7% (8/12) | 100.0% (12/12) | 100.0% (12/12) |
| Exact | Correct Refusal Rate (Insufficient Evidence) | 50.0% (3/6) | 66.7% (4/6) | 83.3% (5/6) |
| Exact | False Refusal Rate (lower is better) | 0.0% (0/24) | 4.2% (1/24) | 20.8% (5/24) |
| Exact | Citation Page Hit Rate | 87.5% (21/24) | 87.5% (21/24) | 95.8% (23/24) |
| Exact | Citation Page Precision (mean) | 57.99% | 58.68% | 70.42% |
| Exact | Dual-Document Comparison Citation Rate | 83.3% (5/6) | 83.3% (5/6) | 66.7% (4/6) |
| Exact | Unsupported Numeric Claim Rate (lower is better) | 29.2% (7/24) | 25.0% (6/24) | 25.0% (6/24) |
| Retrieval | Evidence Recall@K (mean) | 89.58% | 89.58% | 95.83% |
| Retrieval | Evidence Any-Page Hit Rate | 91.7% (22/24) | 91.7% (22/24) | 100.0% (24/24) |
| Retrieval | Retrieval Rounds (mean / max) | 1.00 / 1 | 1.00 / 1 | 1.30 / 3 |
| Retrieval | Retrieval Latency (mean / p50) | 0.05s / 0.05s | 0.03s / 0.03s | 0.09s / 0.06s |
| Rule-based | Overall Category-Aware Rule Correctness | 70.0% (21/30, 95% CI 52–83%) | 80.0% (24/30, 95% CI 63–90%) | 83.3% (25/30, 95% CI 66–93%) |
| Rule-based | Key-Point Rubric Recall (mean) | 81.19% | 72.86% | 69.52% |
| System | Total Latency Mean / Median (p50) | 13.32s / 11.29s | 14.18s / 14.05s | 33.93s / 26.36s |
| System | Total Latency Tail (p90 / p95) | 20.50s / 24.21s | 21.92s / 23.72s | 64.27s / 74.71s |
| System | LLM Calls (mean / total) | 1.00 / 30 | 1.30 / 39 | 4.77 / 143 |
| System | Tokens per Question (mean / total) | 3105 / 93,154 | 4256 / 127,684 | 11847 / 355,420 |
| System | Estimated API Cost (USD) | $0.00 (local / unpriced) | $0.00 (local / unpriced) | $0.00 (local / unpriced) |
| System | Error / Timeout Rate | 0.0% (0/30) / 0.0% (0/30) | 0.0% (0/30) / 0.0% (0/30) | 0.0% (0/30) / 0.0% (0/30) |

## 2. Category Breakdown (Rule-Based Correctness & Citation Page Hit)

| Category | A: Naive RAG (Rule / Cite) | B: RAG + Tools (Rule / Cite) | C: Full LangGraph Agent (Rule / Cite) |
|---|---|---|---|
| `factual_extraction` | 100.0% (6/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) |
| `financial_calculation` | 33.3% (2/6) · 83.3% (5/6) | 100.0% (6/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) |
| `cross_document_comparison` | 83.3% (5/6) · 66.7% (4/6) | 50.0% (3/6) · 50.0% (3/6) | 33.3% (2/6) · 83.3% (5/6) |
| `risk_qualitative` | 83.3% (5/6) · 100.0% (6/6) | 83.3% (5/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) |
| `insufficient_evidence` | 50.0% (3/6) · — | 66.7% (4/6) · — | 83.3% (5/6) · — |

## 3. Paired Question-Level Comparisons (Uncertainty-Aware)

| Comparison | Common N | Upgraded (Only B/C Pass) | Regressed (Only Baseline Pass) | Both Pass | Both Fail |
|---|---|---|---|---|---|
| `B_vs_A_rule_correct` | 30 | **+5** | -2 | 19 | 4 |
| `B_vs_A_calc_accuracy` | 12 | **+4** | -0 | 8 | 0 |
| `C_vs_B_rule_correct` | 30 | **+4** | -3 | 21 | 2 |
| `C_vs_A_rule_correct` | 30 | **+9** | -5 | 16 | 0 |

## 4. Optional LLM-as-a-Judge Results (Open-Ended Categories Only)

> **Caveat:** Judge scores are produced by a local LLM and kept strictly separate from exact/rule metrics; they are subject to model bias and are not treated as ground truth.

| System | Judge Model | N | Pass Rate | Faithfulness (1–5) | Completeness (1–5) | Groundedness (1–5) |
|---|---|---|---|---|---|---|
| A: Naive RAG | `qwen3-8b-8k` | 12 | 41.7% | 3.5 | 3.17 | 3.25 |
| B: RAG + Tools | `qwen3-8b-8k` | 12 | 41.7% | 3.5 | 3.17 | 3.25 |
| C: Full LangGraph Agent | `qwen3-8b-8k` | 12 | 41.7% | 3.08 | 2.92 | 2.75 |

## 5. Comparison Charts

![category_correctness](charts/category_correctness.svg)

![exact_quality_metrics](charts/exact_quality_metrics.svg)

![latency_and_calls](charts/latency_and_calls.svg)

## 6. Error Taxonomy Across Systems

| Failure Mode | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent |
|---|---|---|---|
| `calculation_wrong_value` | 4 | 0 | 0 |
| `false_refusal` | 0 | 1 | 5 |
| `missed_refusal` | 3 | 2 | 1 |
| `no_calculator_used` | 6 | 0 | 0 |
| `one_sided_comparison` | 1 | 1 | 2 |
| `retrieval_miss` | 2 | 2 | 0 |
| `unsupported_numeric_claim` | 7 | 6 | 6 |
| `wrong_citation_page` | 3 | 3 | 1 |

## 7. Representative Case-Level Differences & Failures

### `FIN-CM-03` (cross_document_comparison, medium)
**Question:** Compare the 2025 Return on Tangible Equity (RoTE) performance of HSBC and Standard Chartered on both reported/statutory and adjusted/underlying bases.  
**Reference:** In 2025, HSBC achieved a reported RoTE of 13.3% (17.2% excluding notable items), while Standard Chartered achieved a reported RoTE of 11.9% and an underlying RoTE of 14.7%.
- **A: Naive RAG**: rule_ok=`True` · rounds=1 · calls=1 · 10.9s · tags=`retrieval_miss, wrong_citation_page` — _Standard Chartered's reported RoTE for 2025 is 11.9%, while its adjusted/underlying RoTE is 14.7% [E1]. HSBC's reported RoTE for 2025 is 13.3%, and its adjusted/underlying RoTE is 17.2% [E2]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 11.1s · tags=`retrieval_miss, wrong_citation_page` — _Standard Chartered's reported RoTE for 2025 is 11.9%, while its underlying RoTE is 14.7%. HSBC's reported RoTE for 2025 is 13.3%, and its underlying RoTE is 17.2%._
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=1 · calls=5 · 63.7s · tags=`false_refusal, one_sided_comparison, wrong_citation_page, unsupported_numeric_claim` — _The 2025 Return on Tangible Equity (RoTE) for HSBC and Standard Chartered is reported as follows: HSBC's reported RoTE is 13.3% and adjusted/underlying RoTE is 17.2%. Standard Chartered's reported RoTE is 11.9% and adjus_

### `FIN-CM-04` (cross_document_comparison, medium)
**Question:** Compare the 2025 reported revenue / operating income and total assets scale of HSBC and Standard Chartered.  
**Reference:** HSBC is more than three times Standard Chartered's scale: HSBC's 2025 reported revenue was $68,274m ($68.3bn) with total assets of $3,233,034m ($3.2tn), whereas Standard Chartered's reported operating income was $20,942m (underlying $20,894m / $20.9bn) with total assets of $919,955m.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 7.1s · tags=`retrieval_miss, one_sided_comparison, wrong_citation_page, unsupported_numeric_claim` — _Standard Chartered's 2025 reported revenue (operating income) is $20.9 billion, with total assets of $919.955 billion. HSBC's 2025 reported revenue and total assets are not provided in the evidence._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=1 · 9.6s · tags=`retrieval_miss, false_refusal, one_sided_comparison, wrong_citation_page` — _The 2025 reported revenue / operating income and total assets scale of HSBC and Standard Chartered cannot be directly compared due to insufficient evidence. The provided evidence only contains data for Standard Chartered_
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=2 · calls=7 · 113.8s · tags=`none` — _In 2025, HSBC reported a revenue of $68,274 million and an operating income of $27,996 million, with total assets of $919,955 million. Standard Chartered PLC reported an operating income of $20,942 million and total asse_

### `FIN-CM-05` (cross_document_comparison, medium)
**Question:** Compare the cost efficiency / cost-to-income ratios and net interest margins (NIM) of HSBC and Standard Chartered in 2025.  
**Reference:** HSBC operated at a lower reported cost efficiency ratio of 53.4% (vs Standard Chartered's 63.5% reported / 59.1% underlying cost-to-income ratio), while Standard Chartered reported a higher net interest margin of 2.03% compared with HSBC's 1.59%.
- **A: Naive RAG**: rule_ok=`True` · rounds=1 · calls=1 · 9.2s · tags=`none` — _In 2025, HSBC's cost efficiency ratio is 53.4% [E2], while Standard Chartered's cost-to-income ratio is not explicitly provided in the evidence. HSBC's net interest margin (NIM) is 1.59% [E2], whereas Standard Chartered'_
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 9.1s · tags=`none` — _In 2025, HSBC's cost efficiency ratio is 53.4%, while Standard Chartered's cost-to-income ratio is not explicitly provided in the evidence [E4]. HSBC's net interest margin (NIM) is 1.59%, whereas Standard Chartered's NIM_
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=3 · calls=9 · 79.0s · tags=`false_refusal, one_sided_comparison` — _The cost-to-income ratio for HSBC in 2025 is 53.4% [E1], while for Standard Chartered, the data is insufficient due to inconsistent data types and lack of grounding in cited evidence. The net interest margin for HSBC in _

### `FIN-CM-06` (cross_document_comparison, hard)
**Question:** Compare how HSBC and Standard Chartered describe their Hong Kong and mainland China commercial real estate (CRE) credit risk exposures in 2025.  
**Reference:** HSBC reported 2025 CRE ECL charges of $0.7bn in Hong Kong (up from $0.1bn in 2024 due to non-residential oversupply and new defaults) and $0.2bn in mainland China (down from $0.4bn). Standard Chartered retained CRE management overlays of $47m for Hong Kong (reduced by $11m) and $36m for China (reduced by $34m) while continuing to de-risk in China and Hong Kong CRE.
- **A: Naive RAG**: rule_ok=`True` · rounds=1 · calls=1 · 35.3s · tags=`none` — _Standard Chartered and HSBC both describe their Hong Kong and mainland China commercial real estate (CRE) credit risk exposures in 2025, but with different focuses. Standard Chartered mentions a $36 million overlay for C_
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=1 · 22.4s · tags=`none` — _HSBC and Standard Chartered both describe their Hong Kong and mainland China commercial real estate (CRE) credit risk exposures in 2025, but with different focuses. HSBC highlights the impact of an over-supply of non-res_
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=1 · calls=4 · 45.4s · tags=`none` — _HSBC and Standard Chartered both describe their Hong Kong and mainland China commercial real estate (CRE) credit risk exposures in 2025, but with different focuses. HSBC highlights the impact of an oversupply of non-resi_

### `FIN-CM-08` (cross_document_comparison, medium)
**Question:** Compare the Wealth business growth reported by HSBC and Standard Chartered in 2025.  
**Reference:** Both banks recorded 24% wealth growth in 2025: HSBC's wealth fee and other income rose 24% to $9.4bn ($9,390m) with $2.1tn bank-wide wealth balances, while Standard Chartered's Wealth Solutions income rose 24% to $3,086m driven by Investment Products (+28%) and Bancassurance (+11%).
- **A: Naive RAG**: rule_ok=`True` · rounds=1 · calls=1 · 11.6s · tags=`none` — _Standard Chartered reported a 24% growth in Wealth Solutions in 2025, with double-digit growth in both Investment Products and Bancassurance [E4]. HSBC reported a 16% increase in wealth balances as of 31 December 2025, w_
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=2 · 14.5s · tags=`wrong_citation_page` — _The Wealth business growth for Standard Chartered in 2025 is reported as 14% [E2], while HSBC's Wealth business growth is reported as 16% [E5]. The year-over-year growth for both is 0.00% [E2][E5]._
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=1 · calls=5 · 22.0s · tags=`false_refusal` — _The Wealth business growth for HSBC in 2025 is reported to have grown by 37% [E1], while Standard Chartered's Wealth Solutions grew by 24% [E5]. However, the calculation for the percent change in Wealth business growth i_

### `FIN-FC-04` (financial_calculation, easy)
**Question:** What was the exact year-over-year percentage change in HSBC's reported revenue from 2024 to 2025?  
**Reference:** +3.67% ((68274 - 65854) / 65854 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 10.0s · tags=`no_calculator_used, calculation_wrong_value, unsupported_numeric_claim` — _The exact year-over-year percentage change in HSBC's reported revenue from 2024 to 2025 was 4% [E2]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=2 · 19.1s · tags=`unsupported_numeric_claim` — _The exact year-over-year percentage change in HSBC's reported revenue from 2024 to 2025 was +3.67% [E1][E2][E5]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 22.5s · tags=`unsupported_numeric_claim` — _The exact year-over-year percentage change in HSBC's reported revenue from 2024 to 2025 was +3.67% [E2]._

### `FIN-FC-05` (financial_calculation, easy)
**Question:** How much did HSBC's reported profit before tax change year over year from 2024 to 2025 in percentage terms?  
**Reference:** -7.43% ((29907 - 32309) / 32309 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 11.8s · tags=`no_calculator_used, calculation_wrong_value` — _HSBC's reported profit before tax decreased by 7% year over year from 2024 to 2025 [E1][E2][E3]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=2 · 14.5s · tags=`unsupported_numeric_claim` — _HSBC's reported profit before tax decreased by -7.43% year over year from 2024 to 2025 [E1]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 69.5s · tags=`false_refusal, unsupported_numeric_claim` — _The reported profit before tax for HSBC decreased by -7.43% year over year from 2024 to 2025._

### `FIN-FC-06` (financial_calculation, medium)
**Question:** Calculate the percentage growth in HSBC's net interest income from 2024 to 2025.  
**Reference:** +6.30% ((34794 - 32733) / 32733 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 19.5s · tags=`no_calculator_used, calculation_wrong_value` — _The percentage growth in HSBC's net interest income (NII) from 2024 to 2025 is 6% [E1]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=2 · 24.8s · tags=`unsupported_numeric_claim` — _The percentage growth in HSBC's net interest income from 2024 to 2025 is +6.30% YoY [E2]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 26.3s · tags=`unsupported_numeric_claim` — _The percentage growth in HSBC's net interest income from 2024 to 2025 is +6.30% YoY [E1]._

### `FIN-FC-07` (financial_calculation, medium)
**Question:** Calculate the year-over-year percentage increase in HSBC's reported total operating expenses from 2024 to 2025.  
**Reference:** +10.24% ((36428 - 33043) / 33043 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 10.4s · tags=`no_calculator_used, calculation_wrong_value, wrong_citation_page, unsupported_numeric_claim` — _The year-over-year percentage increase in HSBC's reported total operating expenses from 2024 to 2025 is 10% [E1][E6]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=2 · 13.8s · tags=`unsupported_numeric_claim` — _The year-over-year percentage increase in HSBC's reported total operating expenses from 2024 to 2025 is +10.24% [E2]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 24.9s · tags=`unsupported_numeric_claim` — _The year-over-year percentage increase in HSBC's reported total operating expenses from 2024 to 2025 is +10.24% [E2]._

### `FIN-IE-03` (insufficient_evidence, easy)
**Question:** What was Standard Chartered's reported operating income in 2018?  
**Reference:** Cannot be confirmed: the FY2025 results release reports 2024-2025 figures and does not include 2018 operating income.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 11.4s · tags=`missed_refusal` — _Standard Chartered's reported operating income in 2025 was $20,942 million [E2]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 8.5s · tags=`none` — _The evidence provided does not contain Standard Chartered's reported operating income for 2018. The data available is for the fiscal year 2025._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=3 · calls=6 · 44.3s · tags=`none` — _The evidence provided does not include Standard Chartered PLC's reported operating income for the year 2018. The data available pertains to the fiscal year 2025, and there is no mention of the year 2018 in the evidence._

## 8. Experimental Controls & Limitations

- **Controlled variables:** Identical frozen SQLite corpus & chunks (`1200/200`), identical `fastembed:BAAI/bge-small-en-v1.5` + FTS5 hybrid retriever, identical `retrieval_top_k=6`, identical LLM (`temperature=0`), sequential execution with no concurrent indexing, and explicit model warm-up prior to timing.
- **Shared post-processing:** `validate_citations`, `build_citations`, and `unverified_numbers` warning generation are shared across A, B, and C so citation formatting and unsupported-number telemetry are measured on identical footing. Note that `unverified_numbers` flags literal formula constants such as `100` (from `* 100` in percentage explanations) when `100` does not appear verbatim in the cited passage.
- **Sample size & uncertainty:** 95% Wilson confidence intervals are reported above; small per-category sample sizes (6 items per category in this run) mean modest percentage differences should not be over-interpreted as universal statistical proof.
- **Single local model family:** Live runs used local `qwen3-8b-8k` (8B quantized via Ollama) because no commercial cloud API keys were provided; frontier models (e.g. GPT-4o, Gemini 2.5 Pro/Flash, Claude) may show different absolute accuracy, false-refusal, and latency trade-offs.
