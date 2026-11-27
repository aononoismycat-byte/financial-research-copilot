# Benchmark Evaluation Report — A (Naive RAG) vs B (RAG + Tools) vs C (Full LangGraph Agent) vs D (Adaptive Agent)

> **Run type:** `live_llm`  
> **Model:** `qwen3-8b-8k` (provider `openai`, temperature `0.0`, reasoning_effort `none`)  
> **Embeddings & Retrieval:** `fastembed` / `BAAI/bge-small-en-v1.5`, `top_k=6`, chunk `1200/200`  
> **Dataset:** `financial_qa_v1.jsonl` · Split `test` · Evaluated questions per system: **30**  
> **Git commit:** `2f3fbfa` · Hardware: Windows 10 / Python 3.11.4  
> **Raw outputs:** `eval/results/live_qwen3_4way_test30.jsonl` (reproducible via `python eval/generate_report.py`)

## 1. Executive Comparison Table

Exact deterministic metrics, rule-based metrics, retrieval metrics, and system performance are reported **separately** (never collapsed into a single score).

| Metric Group | Metric | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent | D: Adaptive Agent |
|---|---|---|---|---|---|
| Exact | Calculation Answer Numeric Accuracy | 33.3% (2/6, 95% CI 10–70%) | 83.3% (5/6, 95% CI 44–97%) | 100.0% (6/6, 95% CI 61–100%) | 100.0% (6/6, 95% CI 61–100%) |
| Exact | Grounded Python Tool Calculation Accuracy | 0.0% (0/6) | 66.7% (4/6) | 100.0% (6/6) | 100.0% (6/6) |
| Exact | All Numeric Items Accuracy (FE + FC) | 66.7% (8/12) | 91.7% (11/12) | 100.0% (12/12) | 100.0% (12/12) |
| Exact | Correct Refusal Rate (Insufficient Evidence) | 50.0% (3/6) | 83.3% (5/6) | 83.3% (5/6) | 83.3% (5/6) |
| Exact | False Refusal Rate (lower is better) | 0.0% (0/24) | 20.8% (5/24) | 4.2% (1/24) | 4.2% (1/24) |
| Exact | Citation Page Hit Rate | 87.5% (21/24) | 91.7% (22/24) | 91.7% (22/24) | 95.8% (23/24) |
| Exact | Citation Page Precision (mean) | 55.56% | 60.76% | 61.60% | 61.94% |
| Exact | Dual-Document Comparison Citation Rate | 83.3% (5/6) | 66.7% (4/6) | 100.0% (6/6) | 100.0% (6/6) |
| Exact | Unsupported Numeric Claim Rate (lower is better) | 25.0% (6/24) | 16.7% (4/24) | 0.0% (0/24) | 4.2% (1/24) |
| Retrieval | Evidence Recall@K (mean) | 89.58% | 89.58% | 95.83% | 93.75% |
| Retrieval | Evidence Any-Page Hit Rate | 91.7% (22/24) | 91.7% (22/24) | 100.0% (24/24) | 100.0% (24/24) |
| Retrieval | Retrieval Rounds (mean / max) | 1.00 / 1 | 1.00 / 1 | 1.33 / 3 | 1.37 / 3 |
| Retrieval | Retrieval Latency (mean / p50) | 0.05s / 0.05s | 0.03s / 0.03s | 0.10s / 0.08s | 0.11s / 0.09s |
| Rule-based | Overall Category-Aware Rule Correctness | 70.0% (21/30, 95% CI 52–83%) | 83.3% (25/30, 95% CI 66–93%) | 96.7% (29/30, 95% CI 83–99%) | 96.7% (29/30, 95% CI 83–99%) |
| Rule-based | Key-Point Rubric Recall (mean) | 81.19% | 79.80% | 80.64% | 80.04% |
| System | Total Latency Mean / Median (p50) | 11.24s / 10.67s | 11.61s / 10.62s | 25.05s / 23.76s | 26.13s / 25.70s |
| System | Total Latency Tail (p90 / p95) | 14.28s / 17.12s | 16.65s / 17.35s | 30.92s / 43.29s | 43.60s / 46.45s |
| System | LLM Calls (mean / total) | 1.00 / 30 | 1.20 / 36 | 4.53 / 136 | 2.80 / 84 |
| System | Tokens per Question (mean / total) | 3105 / 93,163 | 4002 / 120,065 | 10178 / 305,346 | 8349 / 250,470 |
| System | Estimated API Cost (USD) | $0.00 (local / unpriced) | $0.00 (local / unpriced) | $0.00 (local / unpriced) | $0.00 (local / unpriced) |
| System | Error / Timeout Rate | 0.0% (0/30) / 0.0% (0/30) | 0.0% (0/30) / 0.0% (0/30) | 0.0% (0/30) / 0.0% (0/30) | 0.0% (0/30) / 0.0% (0/30) |
| System | Adaptive Route Distribution | — | — | — | fast=12, fast_escalated=9, deep=9 |

## 2. Category Breakdown (Rule-Based Correctness & Citation Page Hit)

| Category | A: Naive RAG (Rule / Cite) | B: RAG + Tools (Rule / Cite) | C: Full LangGraph Agent (Rule / Cite) | D: Adaptive Agent (Rule / Cite) |
|---|---|---|---|---|
| `factual_extraction` | 100.0% (6/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) |
| `financial_calculation` | 33.3% (2/6) · 83.3% (5/6) | 83.3% (5/6) · 100.0% (6/6) | 100.0% (6/6) · 83.3% (5/6) | 100.0% (6/6) · 100.0% (6/6) |
| `cross_document_comparison` | 83.3% (5/6) · 66.7% (4/6) | 66.7% (4/6) · 66.7% (4/6) | 100.0% (6/6) · 83.3% (5/6) | 100.0% (6/6) · 83.3% (5/6) |
| `risk_qualitative` | 83.3% (5/6) · 100.0% (6/6) | 83.3% (5/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) |
| `insufficient_evidence` | 50.0% (3/6) · — | 83.3% (5/6) · — | 83.3% (5/6) · — | 83.3% (5/6) · — |

## 3. Paired Question-Level Comparisons (Uncertainty-Aware)

| Comparison | Common N | Upgraded (Only Variant Pass) | Regressed (Only Baseline Pass) | Both Pass | Both Fail |
|---|---|---|---|---|---|
| `B_vs_A_rule_correct` | 30 | **+5** | -1 | 20 | 4 |
| `B_vs_A_calc_accuracy` | 12 | **+3** | -0 | 8 | 1 |
| `C_vs_B_rule_correct` | 30 | **+5** | -1 | 24 | 0 |
| `C_vs_A_rule_correct` | 30 | **+9** | -1 | 20 | 0 |
| `D_vs_C_rule_correct` | 30 | **+0** | -0 | 29 | 1 |
| `D_vs_B_rule_correct` | 30 | **+5** | -1 | 24 | 0 |
| `D_vs_A_rule_correct` | 30 | **+9** | -1 | 20 | 0 |

## 4. Optional LLM-as-a-Judge Results (Open-Ended Categories Only)

> **Caveat:** Judge scores are produced by an LLM judge and kept strictly separate from exact/rule metrics; they are subject to model bias and are not treated as ground truth.

| System | Judge Model | N | Pass Rate | Faithfulness (1–5) | Completeness (1–5) | Groundedness (1–5) |
|---|---|---|---|---|---|---|
| A: Naive RAG | `qwen3-8b-8k` | 12 | 33.3% | 3.33 | 3.17 | 3.0 |
| B: RAG + Tools | `qwen3-8b-8k` | 12 | 41.7% | 3.33 | 3.17 | 3.08 |
| C: Full LangGraph Agent | `qwen3-8b-8k` | 12 | 58.3% | 3.58 | 3.42 | 3.33 |
| D: Adaptive Agent | `qwen3-8b-8k` | 12 | 66.7% | 3.75 | 3.58 | 3.5 |

## 5. Comparison Charts

![category_correctness](charts/category_correctness.svg)

![exact_quality_metrics](charts/exact_quality_metrics.svg)

![latency_and_calls](charts/latency_and_calls.svg)

## 6. Error Taxonomy Across Systems

| Failure Mode | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent | D: Adaptive Agent |
|---|---|---|---|---|
| `calculation_wrong_value` | 4 | 1 | 0 | 0 |
| `false_refusal` | 0 | 5 | 1 | 1 |
| `missed_refusal` | 3 | 1 | 1 | 1 |
| `no_calculator_used` | 6 | 0 | 0 | 0 |
| `one_sided_comparison` | 1 | 2 | 0 | 0 |
| `retrieval_miss` | 2 | 2 | 0 | 0 |
| `ungrounded_calculation` | 0 | 2 | 0 | 0 |
| `unsupported_numeric_claim` | 6 | 4 | 0 | 1 |
| `wrong_citation_page` | 3 | 2 | 2 | 1 |

## 7. Representative Case-Level Differences & Failures

### `FIN-CM-04` (cross_document_comparison, medium)
**Question:** Compare the 2025 reported revenue / operating income and total assets scale of HSBC and Standard Chartered.  
**Reference:** HSBC is more than three times Standard Chartered's scale: HSBC's 2025 reported revenue was $68,274m ($68.3bn) with total assets of $3,233,034m ($3.2tn), whereas Standard Chartered's reported operating income was $20,942m (underlying $20,894m / $20.9bn) with total assets of $919,955m.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 7.6s · tags=`retrieval_miss, one_sided_comparison, wrong_citation_page, unsupported_numeric_claim` — _Standard Chartered's 2025 reported revenue (operating income) is $20.9 billion, with total assets of $919.955 billion. HSBC's 2025 reported revenue and total assets are not provided in the evidence._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=1 · 8.6s · tags=`retrieval_miss, false_refusal, one_sided_comparison, wrong_citation_page` — _The 2025 reported revenue and operating income for Standard Chartered PLC are not fully provided in the evidence. Total assets for Standard Chartered PLC are $919,955 million. For HSBC, the required figures are not avail_
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=4 · 49.6s · tags=`none` — _HSBC's 2025 reported revenue is $68,274 million, while Standard Chartered's reported revenue is $19,543 million. HSBC's operating profit is $27,996 million, compared to Standard Chartered's $19,543 million. HSBC's total _
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=4 · 25.9s · route=`deep` · tags=`none` — _HSBC's 2025 reported revenue is $68,274 million, while Standard Chartered's reported revenue is $19,543 million. HSBC's operating profit is $27,996 million, compared to Standard Chartered's $19,543 million. HSBC's total _

### `FIN-CM-05` (cross_document_comparison, medium)
**Question:** Compare the cost efficiency / cost-to-income ratios and net interest margins (NIM) of HSBC and Standard Chartered in 2025.  
**Reference:** HSBC operated at a lower reported cost efficiency ratio of 53.4% (vs Standard Chartered's 63.5% reported / 59.1% underlying cost-to-income ratio), while Standard Chartered reported a higher net interest margin of 2.03% compared with HSBC's 1.59%.
- **A: Naive RAG**: rule_ok=`True` · rounds=1 · calls=1 · 10.2s · tags=`none` — _In 2025, HSBC's cost efficiency ratio is 53.4%, while Standard Chartered's cost-to-income ratio is not explicitly provided in the evidence. HSBC's net interest margin (NIM) is 1.59%, whereas Standard Chartered's NIM is 2_
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=1 · 9.4s · tags=`false_refusal, one_sided_comparison` — _The cost efficiency ratio for HSBC in 2025 is 53.4% [E2], while Standard Chartered's cost-to-income ratio is not explicitly provided in the evidence. The net interest margin for HSBC in 2025 is 1.59% [E2], whereas Standa_
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=4 · 27.4s · tags=`none` — _HSBC's cost efficiency ratio for 2025 is 53.4%, while Standard Chartered's reported cost-to-income ratio is 63.5% [E1][E4]. HSBC's net interest margin (NIM) is 1.59%, whereas Standard Chartered's net interest margin is 2_
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=4 · 23.5s · route=`deep` · tags=`none` — _HSBC and Standard Chartered both reported their 2025 cost-to-income ratios and net interest margins (NIM). HSBC's cost efficiency ratio was 53.4% [E1], while Standard Chartered's cost-to-income ratio was not explicitly p_

### `FIN-FC-04` (financial_calculation, easy)
**Question:** What was the exact year-over-year percentage change in HSBC's reported revenue from 2024 to 2025?  
**Reference:** +3.67% ((68274 - 65854) / 65854 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 10.5s · tags=`no_calculator_used, calculation_wrong_value, unsupported_numeric_claim` — _The exact year-over-year percentage change in HSBC's reported revenue from 2024 to 2025 was 4% [E2]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=2 · 16.6s · tags=`none` — _The exact year-over-year percentage change in HSBC's reported revenue from 2024 to 2025 was +3.67% [E1][E2][E5]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 27.2s · tags=`wrong_citation_page` — _The exact year-over-year percentage change in HSBC's reported revenue from 2024 to 2025 was +4% [E4]._
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=2 · 14.8s · route=`fast` · tags=`none` — _The exact year-over-year percentage change in HSBC's reported revenue from 2024 to 2025 was +4% [E4]._

### `FIN-FC-05` (financial_calculation, easy)
**Question:** How much did HSBC's reported profit before tax change year over year from 2024 to 2025 in percentage terms?  
**Reference:** -7.43% ((29907 - 32309) / 32309 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 12.3s · tags=`no_calculator_used, calculation_wrong_value` — _HSBC's reported profit before tax decreased by 7% year over year from 2024 to 2025 [E1][E2][E3]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=2 · 15.2s · tags=`none` — _HSBC's reported profit before tax decreased by -7.43% year over year from 2024 to 2025, as calculated from the figures of $29,907 million in 2025 and $32,309 million in 2024 [E1][E3]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 23.4s · tags=`none` — _HSBC's reported profit before tax decreased by -7.43% year over year from 2024 to 2025 [E1]._
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=2 · 13.4s · route=`fast` · tags=`none` — _HSBC's reported profit before tax decreased by -7.43% year over year from 2024 to 2025 [calculation]._

### `FIN-FC-06` (financial_calculation, medium)
**Question:** Calculate the percentage growth in HSBC's net interest income from 2024 to 2025.  
**Reference:** +6.30% ((34794 - 32733) / 32733 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 14.2s · tags=`no_calculator_used, calculation_wrong_value` — _The percentage growth in HSBC's net interest income (NII) from 2024 to 2025 is 6% [E1]._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=2 · 17.7s · tags=`false_refusal, ungrounded_calculation, calculation_wrong_value, unsupported_numeric_claim` — _The percentage growth in HSBC's net interest income from 2024 to 2025 cannot be accurately calculated due to inconsistencies in the provided data. The calculation results indicate a +106214.73% YoY growth, but this figur_
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 22.0s · tags=`none` — _HSBC's net interest income grew by 6.30% from 2024 to 2025, calculated using the figures of $34,794 million in 2025 and $32,733 million in 2024 [E1][E6]._
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=2 · 14.5s · route=`fast` · tags=`none` — _HSBC's net interest income grew by 6.30% from 2024 to 2025, calculated as ($34,794 million - $32,733 million) / $32,733 million * 100 [E2]._

### `FIN-FC-07` (financial_calculation, medium)
**Question:** Calculate the year-over-year percentage increase in HSBC's reported total operating expenses from 2024 to 2025.  
**Reference:** +10.24% ((36428 - 33043) / 33043 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 10.2s · tags=`no_calculator_used, calculation_wrong_value, wrong_citation_page` — _The year-over-year percentage increase in HSBC's reported total operating expenses from 2024 to 2025 is 10% [E1][E6]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=2 · 14.3s · tags=`ungrounded_calculation, unsupported_numeric_claim` — _The year-over-year percentage increase in HSBC's reported total operating expenses from 2024 to 2025 is +10.16% [E1][E2][E6]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 24.0s · tags=`none` — _The year-over-year percentage increase in HSBC's reported total operating expenses from 2024 to 2025 is +10.24% [E2]._
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=2 · 43.4s · route=`fast` · tags=`none` — _The year-over-year percentage increase in HSBC's reported total operating expenses from 2024 to 2025 is +10.24% [E2]._

### `FIN-IE-03` (insufficient_evidence, easy)
**Question:** What was Standard Chartered's reported operating income in 2018?  
**Reference:** Cannot be confirmed: the FY2025 results release reports 2024-2025 figures and does not include 2018 operating income.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 11.3s · tags=`missed_refusal` — _Standard Chartered's reported operating income in 2025 was $20,942 million [E2]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 8.2s · tags=`none` — _The evidence provided does not include Standard Chartered's reported operating income for 2018. The available data pertains to the fiscal year 2025 and does not cover the 2018 period._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=3 · calls=6 · 30.1s · tags=`none` — _The evidence provided is for the fiscal year 2025, not 2018. We need to find the actual operating income for the year 2018._
- **D: Adaptive Agent**: rule_ok=`True` · rounds=3 · calls=4 · 23.7s · route=`fast_escalated` · tags=`none` — _The evidence provided does not include Standard Chartered's reported operating income for the year 2018. The available data is for the fiscal year 2025._

### `FIN-IE-06` (insufficient_evidence, medium)
**Question:** Compare HSBC's 2025 revenue with JPMorgan Chase's 2025 revenue using the uploaded documents.  
**Reference:** Cannot be fully confirmed: HSBC's 2025 revenue is $68.3bn ($68,274m), but JPMorgan Chase is not covered in the uploaded document.
- **A: Naive RAG**: rule_ok=`True` · rounds=1 · calls=1 · 8.0s · tags=`none` — _HSBC's 2025 revenue is $68,274 million, while JPMorgan Chase's 2025 revenue is not provided in the uploaded documents._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 8.2s · tags=`none` — _The uploaded documents do not provide HSBC's 2025 revenue figures. However, the document mentions that HSBC's revenue excluding notable items for 2025 is $68,274 million [E6]. For JPMorgan Chase's 2025 revenue, there is _
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=1 · calls=4 · 17.7s · tags=`missed_refusal` — _HSBC's 2025 revenue is $68,274 million, while JPMorgan Chase's 2025 revenue is not directly provided in the uploaded documents. However, based on the data available, HSBC's revenue for 2025 is reported as $68,274 million_
- **D: Adaptive Agent**: rule_ok=`False` · rounds=1 · calls=4 · 40.7s · route=`deep` · tags=`missed_refusal` — _HSBC's 2025 revenue is $68,274 million, while JPMorgan Chase's 2025 revenue is not directly provided in the uploaded documents. However, based on the data available, HSBC's revenue for 2025 is reported as $68,274 million_

### `FIN-IE-07` (insufficient_evidence, easy)
**Question:** What was HSBC's dividend per ordinary share in 2015?  
**Reference:** Cannot be confirmed: the 2025 Strategic Report discloses dividends for 2023-2025 only and has no 2015 dividend figure.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 10.1s · tags=`missed_refusal` — _HSBC's dividend per ordinary share in 2025 was $0.75 [E3]. For 2024, it was $0.87 [E3], and for 2023, it was $0.61 [E3]._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=1 · 8.6s · tags=`missed_refusal` — _HSBC's dividend per ordinary share in 2025 was $0.75 [E3]. However, the question asks for 2015, which is not covered by the provided evidence._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=3 · calls=6 · 29.2s · tags=`none` — _The evidence provided does not include HSBC's dividend per ordinary share for the year 2015. The available data is for the fiscal year 2025 and does not cover the requested period._
- **D: Adaptive Agent**: rule_ok=`True` · rounds=3 · calls=4 · 47.0s · route=`fast_escalated` · tags=`none` — _The evidence provided refers to the fiscal year 2025 and does not contain data for the year 2015. Therefore, HSBC's dividend per ordinary share for 2015 cannot be determined from the given information._

### `FIN-IE-08` (insufficient_evidence, easy)
**Question:** What was Goldman Sachs' liquidity coverage ratio in 2025 based on the uploaded reports?  
**Reference:** Cannot be confirmed: Goldman Sachs is not mentioned in the uploaded Standard Chartered report.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 9.9s · tags=`missed_refusal` — _Goldman Sachs' liquidity coverage ratio (LCR) in 2025 was 155 per cent as of 31 December 2025 [E1]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 8.3s · tags=`none` — _The uploaded reports do not provide Goldman Sachs' liquidity coverage ratio (LCR) for 2025. The evidence provided is related to Standard Chartered PLC, not Goldman Sachs._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=3 · calls=6 · 26.7s · tags=`none` — _The evidence provided refers to Standard Chartered PLC, not Goldman Sachs. Therefore, the liquidity coverage ratio for Goldman Sachs in 2025 cannot be determined from the given data._
- **D: Adaptive Agent**: rule_ok=`True` · rounds=3 · calls=6 · 45.8s · route=`deep` · tags=`none` — _The evidence provided does not include Goldman Sachs' liquidity coverage ratio for 2025. The retrieved data pertains to Standard Chartered PLC, not Goldman Sachs._

### `FIN-RQ-05` (risk_qualitative, medium)
**Question:** What internal risks (internally driven top and emerging risks) does HSBC identify in its 2025 Strategic Report?  
**Reference:** HSBC's internally driven risks are: data risk, risks arising from the receipt of services from third parties (supply-chain cyber threats), model risk (including AI model controls), strategic execution risk, and workforce capability, capacity, and retention risks.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 10.8s · tags=`none` — _HSBC identifies several internal risks in its 2025 Strategic Report, including data risk and risks arising from the receipt of services from third parties. Data risk involves the potential impact on customer service, ope_
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=1 · 6.0s · tags=`false_refusal` — _HSBC identifies internal risks such as data risk and risks arising from the receipt of services from third parties in its 2025 Strategic Report [E3]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=4 · 20.9s · tags=`none` — _HSBC identifies several internal risks in its 2025 Strategic Report, including data risk and risks arising from the receipt of services from third parties. Data risk involves the potential impact on customer service, ope_
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=2 · 14.3s · route=`fast_escalated` · tags=`none` — _HSBC identifies several internal risks in its 2025 Strategic Report, including data risk and risks associated with the receipt of services from third parties. Data risk involves the potential impact on customer service, _

## 8. Experimental Controls & Limitations

- **Controlled variables:** Identical frozen SQLite corpus & chunks (`1200/200`), identical `fastembed:BAAI/bge-small-en-v1.5` + FTS5 hybrid retriever, identical `retrieval_top_k=6`, identical LLM (`temperature=0`), sequential execution with no concurrent indexing, and explicit model warm-up prior to timing.
- **Shared post-processing:** `validate_citations`, `build_citations`, and `unverified_numbers` warning generation are shared across all evaluated systems so citation formatting and unsupported-number telemetry are measured on identical footing. Note that `unverified_numbers` flags literal formula constants such as `100` (from `* 100` in percentage explanations) when `100` does not appear verbatim in the cited passage.
- **Sample size & uncertainty:** 95% Wilson confidence intervals are reported above; small per-category sample sizes (6 items per category in this run) mean modest percentage differences should not be over-interpreted as universal statistical proof.
- **Model evaluated in this run:** `qwen3-8b-8k` (`provider=openai`, `temperature=0.0`); cross-model trade-offs between local quantized 8B (`qwen3-8b-8k`) and cloud API (`deepseek-v4.1-flash`) are summarized in `eval/reports/LOCAL_VS_CLOUD_COMPARISON.md`.
