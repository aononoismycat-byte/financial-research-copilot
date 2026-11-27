# Benchmark Evaluation Report — A (Naive RAG) vs B (RAG + Tools) vs C (Full LangGraph Agent) vs D (Adaptive Agent)

> **Run type:** `live_llm`  
> **Model:** `deepseek-v4.1-flash` (provider `openai`, temperature `0.0`, reasoning_effort `none`)  
> **Embeddings & Retrieval:** `fastembed` / `BAAI/bge-small-en-v1.5`, `top_k=6`, chunk `1200/200`  
> **Dataset:** `financial_qa_v1.jsonl` · Split `test` · Evaluated questions per system: **30**  
> **Git commit:** `c63c546` · Hardware: Windows 10 / Python 3.11.4  
> **Raw outputs:** `eval/results/live_deepseek_v41_flash_4way_test30.jsonl` (reproducible via `python eval/generate_report.py`)

## 1. Executive Comparison Table

Exact deterministic metrics, rule-based metrics, retrieval metrics, and system performance are reported **separately** (never collapsed into a single score).

| Metric Group | Metric | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent | D: Adaptive Agent |
|---|---|---|---|---|---|
| Exact | Calculation Answer Numeric Accuracy | 33.3% (2/6, 95% CI 10–70%) | 83.3% (5/6, 95% CI 44–97%) | 100.0% (6/6, 95% CI 61–100%) | 83.3% (5/6, 95% CI 44–97%) |
| Exact | Grounded Python Tool Calculation Accuracy | 0.0% (0/6) | 83.3% (5/6) | 83.3% (5/6) | 83.3% (5/6) |
| Exact | All Numeric Items Accuracy (FE + FC) | 66.7% (8/12) | 91.7% (11/12) | 100.0% (12/12) | 91.7% (11/12) |
| Exact | Correct Refusal Rate (Insufficient Evidence) | 83.3% (5/6) | 83.3% (5/6) | 100.0% (6/6) | 100.0% (6/6) |
| Exact | False Refusal Rate (lower is better) | 0.0% (0/24) | 0.0% (0/24) | 8.3% (2/24) | 0.0% (0/24) |
| Exact | Citation Page Hit Rate | 91.7% (22/24) | 91.7% (22/24) | 95.8% (23/24) | 95.8% (23/24) |
| Exact | Citation Page Precision (mean) | 70.83% | 70.49% | 76.04% | 75.00% |
| Exact | Dual-Document Comparison Citation Rate | 83.3% (5/6) | 83.3% (5/6) | 83.3% (5/6) | 83.3% (5/6) |
| Exact | Unsupported Numeric Claim Rate (lower is better) | 12.5% (3/24) | 0.0% (0/24) | 0.0% (0/24) | 0.0% (0/24) |
| Retrieval | Evidence Recall@K (mean) | 89.58% | 89.58% | 93.75% | 95.83% |
| Retrieval | Evidence Any-Page Hit Rate | 91.7% (22/24) | 91.7% (22/24) | 100.0% (24/24) | 100.0% (24/24) |
| Retrieval | Retrieval Rounds (mean / max) | 1.00 / 1 | 1.00 / 1 | 1.43 / 3 | 1.47 / 3 |
| Retrieval | Retrieval Latency (mean / p50) | 0.04s / 0.03s | 0.02s / 0.02s | 0.09s / 0.08s | 0.08s / 0.07s |
| Rule-based | Overall Category-Aware Rule Correctness | 70.0% (21/30, 95% CI 52–83%) | 86.7% (26/30, 95% CI 70–95%) | 93.3% (28/30, 95% CI 79–98%) | 86.7% (26/30, 95% CI 70–95%) |
| Rule-based | Key-Point Rubric Recall (mean) | 79.21% | 85.56% | 77.54% | 78.61% |
| System | Total Latency Mean / Median (p50) | 4.90s / 4.65s | 5.81s / 5.10s | 19.56s / 18.59s | 14.37s / 10.75s |
| System | Total Latency Tail (p90 / p95) | 5.79s / 6.03s | 8.27s / 9.04s | 25.80s / 27.31s | 26.33s / 29.52s |
| System | LLM Calls (mean / total) | 1.00 / 30 | 1.20 / 36 | 4.63 / 139 | 2.83 / 85 |
| System | Tokens per Question (mean / total) | 2847 / 85,404 | 3778 / 113,348 | 10631 / 318,916 | 8085 / 242,550 |
| System | Estimated API Cost (USD) | $0.0309 | $0.0409 | $0.1136 | $0.0854 |
| System | Error / Timeout Rate | 0.0% (0/30) / 0.0% (0/30) | 0.0% (0/30) / 0.0% (0/30) | 0.0% (0/30) / 0.0% (0/30) | 0.0% (0/30) / 0.0% (0/30) |
| System | Adaptive Route Distribution | — | — | — | fast=13, fast_escalated=8, deep=9 |

## 2. Category Breakdown (Rule-Based Correctness & Citation Page Hit)

| Category | A: Naive RAG (Rule / Cite) | B: RAG + Tools (Rule / Cite) | C: Full LangGraph Agent (Rule / Cite) | D: Adaptive Agent (Rule / Cite) |
|---|---|---|---|---|
| `factual_extraction` | 100.0% (6/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) |
| `financial_calculation` | 33.3% (2/6) · 100.0% (6/6) | 83.3% (5/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) | 83.3% (5/6) · 100.0% (6/6) |
| `cross_document_comparison` | 66.7% (4/6) · 66.7% (4/6) | 83.3% (5/6) · 66.7% (4/6) | 66.7% (4/6) · 83.3% (5/6) | 66.7% (4/6) · 83.3% (5/6) |
| `risk_qualitative` | 66.7% (4/6) · 100.0% (6/6) | 83.3% (5/6) · 100.0% (6/6) | 100.0% (6/6) · 100.0% (6/6) | 83.3% (5/6) · 100.0% (6/6) |
| `insufficient_evidence` | 83.3% (5/6) · — | 83.3% (5/6) · — | 100.0% (6/6) · — | 100.0% (6/6) · — |

## 3. Paired Question-Level Comparisons (Uncertainty-Aware)

| Comparison | Common N | Upgraded (Only Variant Pass) | Regressed (Only Baseline Pass) | Both Pass | Both Fail |
|---|---|---|---|---|---|
| `B_vs_A_rule_correct` | 30 | **+5** | -0 | 21 | 4 |
| `B_vs_A_calc_accuracy` | 12 | **+3** | -0 | 8 | 1 |
| `C_vs_B_rule_correct` | 30 | **+4** | -2 | 24 | 0 |
| `C_vs_A_rule_correct` | 30 | **+9** | -2 | 19 | 0 |
| `D_vs_C_rule_correct` | 30 | **+1** | -3 | 25 | 1 |
| `D_vs_B_rule_correct` | 30 | **+1** | -1 | 25 | 3 |
| `D_vs_A_rule_correct` | 30 | **+6** | -1 | 20 | 3 |

## 4. Optional LLM-as-a-Judge Results (Open-Ended Categories Only)

> **Caveat:** Judge scores are produced by an LLM judge and kept strictly separate from exact/rule metrics; they are subject to model bias and are not treated as ground truth.

| System | Judge Model | N | Pass Rate | Faithfulness (1–5) | Completeness (1–5) | Groundedness (1–5) |
|---|---|---|---|---|---|---|
| A: Naive RAG | `deepseek-v4.1-flash` | 12 | 58.3% | 4.08 | 3.42 | 3.92 |
| B: RAG + Tools | `deepseek-v4.1-flash` | 12 | 66.7% | 4.5 | 3.5 | 4.17 |
| C: Full LangGraph Agent | `deepseek-v4.1-flash` | 12 | 50.0% | 4.5 | 3.08 | 3.75 |
| D: Adaptive Agent | `deepseek-v4.1-flash` | 12 | 66.7% | 4.5 | 3.5 | 4.25 |

## 5. Comparison Charts

![category_correctness](charts/category_correctness.svg)

![exact_quality_metrics](charts/exact_quality_metrics.svg)

![latency_and_calls](charts/latency_and_calls.svg)

## 6. Error Taxonomy Across Systems

| Failure Mode | A: Naive RAG | B: RAG + Tools | C: Full LangGraph Agent | D: Adaptive Agent |
|---|---|---|---|---|
| `calculation_wrong_value` | 4 | 1 | 0 | 1 |
| `false_refusal` | 0 | 0 | 2 | 0 |
| `missed_refusal` | 1 | 1 | 0 | 0 |
| `no_calculator_used` | 6 | 0 | 0 | 0 |
| `one_sided_comparison` | 1 | 1 | 1 | 1 |
| `retrieval_miss` | 2 | 2 | 0 | 0 |
| `unsupported_numeric_claim` | 3 | 0 | 0 | 0 |
| `wrong_citation_page` | 2 | 2 | 1 | 1 |

## 7. Representative Case-Level Differences & Failures

### `FIN-CM-04` (cross_document_comparison, medium)
**Question:** Compare the 2025 reported revenue / operating income and total assets scale of HSBC and Standard Chartered.  
**Reference:** HSBC is more than three times Standard Chartered's scale: HSBC's 2025 reported revenue was $68,274m ($68.3bn) with total assets of $3,233,034m ($3.2tn), whereas Standard Chartered's reported operating income was $20,942m (underlying $20,894m / $20.9bn) with total assets of $919,955m.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 5.3s · tags=`retrieval_miss, one_sided_comparison, wrong_citation_page` — _For Standard Chartered, 2025 reported operating income was $20,942 million [E1], and total assets employed were $919,955 million [E6]. The evidence provided does not include any HSBC figures, so a direct comparison of HS_
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=1 · 6.3s · tags=`retrieval_miss, one_sided_comparison, wrong_citation_page` — _Based on the available evidence, I can only provide the 2025 figures for Standard Chartered; no HSBC data is present in the evidence. Standard Chartered reported 2025 operating income of $20,942 million and total assets _
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=2 · calls=5 · 19.6s · tags=`none` — _For 2025, HSBC reported revenue of $68,274m and operating profit of $27,996m, with total assets of $3,233,034m [E5][E2]. Standard Chartered's comparable 2025 figures are not available in the evidence: its segment tables _
- **D: Adaptive Agent**: rule_ok=`False` · rounds=3 · calls=6 · 28.6s · route=`deep` · tags=`one_sided_comparison` — _For fiscal 2025, HSBC reported revenue of $68,274m, operating profit of $27,996m, and total assets of $3,233,034m [E2][E1]. Standard Chartered's equivalent reported revenue/operating income and total assets line items fo_

### `FIN-CM-06` (cross_document_comparison, hard)
**Question:** Compare how HSBC and Standard Chartered describe their Hong Kong and mainland China commercial real estate (CRE) credit risk exposures in 2025.  
**Reference:** HSBC reported 2025 CRE ECL charges of $0.7bn in Hong Kong (up from $0.1bn in 2024 due to non-residential oversupply and new defaults) and $0.2bn in mainland China (down from $0.4bn). Standard Chartered retained CRE management overlays of $47m for Hong Kong (reduced by $11m) and $36m for China (reduced by $34m) while continuing to de-risk in China and Hong Kong CRE.
- **A: Naive RAG**: rule_ok=`True` · rounds=1 · calls=1 · 6.1s · tags=`none` — _HSBC describes its Hong Kong and mainland China CRE exposures in terms of expected credit loss (ECL) charges, reporting a $0.7bn Hong Kong charge in 2025 (up from $0.1bn in 2024) driven by new defaulted exposures, oversu_
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 6.1s · tags=`none` — _HSBC quantifies its CRE exposure via reported ECL charges, disclosing a $0.7bn charge in the Hong Kong CRE sector in 2025 (2024: $0.1bn) and a $0.2bn charge in the mainland China CRE sector (2024: $0.4bn), driven by new _
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=3 · calls=6 · 35.3s · tags=`none` — _HSBC describes its Hong Kong and mainland China commercial real estate risk qualitatively, noting that while Hong Kong's residential CRE segment showed recovery signs in the second half of 2025, the office segment "is st_
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=4 · 22.4s · route=`deep` · tags=`none` — _HSBC and Standard Chartered describe their Hong Kong and mainland China CRE credit risk in notably different terms. Standard Chartered provides quantified overlays: it "retains a China commercial real estate (CRE) manage_

### `FIN-CM-07` (cross_document_comparison, medium)
**Question:** Compare the 2026 financial guidance and RoTE targets of HSBC and Standard Chartered.  
**Reference:** HSBC targets RoTE of 17% or better excluding notable items for 2026-2028, banking NII of at least $45bn in 2026, ~1% target-basis expense growth, and CET1 in 14%-14.5%. Standard Chartered guides for 2026 statutory RoTE greater than 12%, reported operating income growth around the bottom end of 5-7% (constant currency), broadly flat NII, and broadly flat reported costs.
- **A: Naive RAG**: rule_ok=`True` · rounds=1 · calls=1 · 5.6s · tags=`none` — _For 2026, Standard Chartered guides to reported operating income growth of around the bottom end of the 5-7% range at constant currency (with net interest income broadly flat), reported cost broadly flat, and a statutory_
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 7.1s · tags=`none` — _For 2026, Standard Chartered guides to reported operating income growth "around the bottom end of 5-7 per cent range" at constant currency, with net interest income broadly flat, reported cost broadly flat (including the_
- **C: Full LangGraph Agent**: rule_ok=`False` · rounds=3 · calls=6 · 26.4s · tags=`false_refusal, one_sided_comparison, wrong_citation_page` — _A comparison of 2026 guidance and RoTE targets between HSBC and Standard Chartered cannot be completed because the evidence contains only HSBC's 2026-2028 targets and no information on Standard Chartered's 2026 financial_
- **D: Adaptive Agent**: rule_ok=`False` · rounds=3 · calls=6 · 32.2s · route=`deep` · tags=`wrong_citation_page` — _HSBC has set explicit 2026 guidance, targeting 17% RoTE or better, year-on-year revenue growth, and a 50% dividend payout ratio in each of 2026, 2027 and 2028 [E1]. Standard Chartered's 2026 financial guidance and RoTE t_

### `FIN-CM-08` (cross_document_comparison, medium)
**Question:** Compare the Wealth business growth reported by HSBC and Standard Chartered in 2025.  
**Reference:** Both banks recorded 24% wealth growth in 2025: HSBC's wealth fee and other income rose 24% to $9.4bn ($9,390m) with $2.1tn bank-wide wealth balances, while Standard Chartered's Wealth Solutions income rose 24% to $3,086m driven by Investment Products (+28%) and Bancassurance (+11%).
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 5.8s · tags=`none` — _In 2025, HSBC's Wealth business grew to $2.1tn in wealth balances, up 16% year-on-year, with $80bn in net new invested assets (of which $39bn booked in Asia) [E5]. Standard Chartered's Wealth Solutions grew 24%, driving _
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 6.1s · tags=`none` — _In 2025, HSBC reported Wealth balances of $2.1tn, up 16% year-on-year, with net new invested assets of $80bn (of which $39bn in Asia) [E5]. Standard Chartered reported Wealth Solutions income up 24% with double-digit gro_
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=4 · 16.6s · tags=`none` — _Both HSBC and Standard Chartered reported strong Wealth business growth in 2025, but they measure and report it differently. HSBC's bank-wide Wealth fee and other income was $9.4bn, up 24% on a constant currency basis, w_
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=4 · 18.7s · route=`deep` · tags=`none` — _In 2025, HSBC reported bank-wide Wealth fee and other income of $9.4bn, up 24% on a constant currency basis, with wealth balances of $2.1tn (up 16% vs 2024) and $80bn of net new invested assets [E1]. Standard Chartered r_

### `FIN-FC-04` (financial_calculation, easy)
**Question:** What was the exact year-over-year percentage change in HSBC's reported revenue from 2024 to 2025?  
**Reference:** +3.67% ((68274 - 65854) / 65854 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 4.7s · tags=`no_calculator_used, calculation_wrong_value` — _HSBC's reported revenue increased by 4% year over year from 2024 to 2025, rising by $2,420m from $65,854m to $68,274m [E1][E2]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=2 · 8.2s · tags=`none` — _HSBC's reported revenue increased by +3.67% year-over-year from 2024 to 2025, rising from $65,854m in FY2024 to $68,274m in FY2025 [E1][E6]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 20.5s · tags=`none` — _HSBC's reported revenue increased by +3.67% year-over-year from 2024 to 2025, rising from $65,854m to $68,274m [E5]. The company's own disclosure rounds this to an approximate 4% increase ($2.4bn) [E2][E5][E6]._
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=2 · 10.8s · route=`fast` · tags=`none` — _HSBC's reported revenue increased by +3.67% year-over-year from 2024 to 2025, rising from $65,854m in FY2024 to $68,274m in FY2025 [E1][E5]._

### `FIN-FC-05` (financial_calculation, easy)
**Question:** How much did HSBC's reported profit before tax change year over year from 2024 to 2025 in percentage terms?  
**Reference:** -7.43% ((29907 - 32309) / 32309 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 4.1s · tags=`no_calculator_used, calculation_wrong_value` — _HSBC's reported profit before tax decreased by $2.4bn, or 7%, year over year from 2024 to 2025, falling from $32,309m in 2024 to $29,907m in 2025 [E1][E2][E3]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=2 · 8.2s · tags=`none` — _HSBC's reported profit before tax declined 7.43% year over year from $32,309m in 2024 to $29,907m in 2025 [E1]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 19.2s · tags=`none` — _HSBC's reported profit before tax decreased by 7% (or -7.43% on a precise calculation) year over year from 2024 to 2025, falling from $32,309m in 2024 to $29,907m in 2025 [E1][E2]._
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=2 · 11.6s · route=`fast` · tags=`none` — _HSBC's reported profit before tax declined by 7.43% year over year from 2024 to 2025, falling from $32,309m in 2024 to $29,907m in 2025 [E1]._

### `FIN-FC-06` (financial_calculation, medium)
**Question:** Calculate the percentage growth in HSBC's net interest income from 2024 to 2025.  
**Reference:** +6.30% ((34794 - 32733) / 32733 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 4.5s · tags=`no_calculator_used, calculation_wrong_value` — _HSBC's net interest income grew by 6% from 2024 to 2025, rising from $32,733m to $34,794m (an increase of $2,061m) [E2]._
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=2 · 8.2s · tags=`none` — _HSBC's net interest income grew by 6.30% from 2024 to 2025, rising from $32,733m in FY2024 to $34,794m in FY2025 [E2]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 19.2s · tags=`none` — _HSBC's net interest income grew by 6% (or 6.30% when calculated precisely) from 2024 to 2025, rising from $32,733m to $34,794m, an increase of $2,061m [E2]._
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=2 · 10.3s · route=`fast` · tags=`none` — _HSBC's net interest income grew by +6.30% (approximately 6%) from 2024 to 2025, rising from $32,733m in 2024 to $34,794m in 2025 [E2]._

### `FIN-FC-07` (financial_calculation, medium)
**Question:** Calculate the year-over-year percentage increase in HSBC's reported total operating expenses from 2024 to 2025.  
**Reference:** +10.24% ((36428 - 33043) / 33043 * 100)
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 4.6s · tags=`no_calculator_used, calculation_wrong_value, unsupported_numeric_claim` — _HSBC's reported total operating expenses increased by $3.4bn or 10% from 2024 to 2025, rising from $33.0bn (2024) to $36.4bn (2025) [E1][E2][E6]._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=2 · 10.0s · tags=`calculation_wrong_value` — _Based on the calculation results, HSBC's reported total operating expenses increased by -10.24% year-over-year from 2024 to 2025. Note that this figure reflects an increase in expense magnitude (expenses rose from $33,04_
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=5 · 24.6s · tags=`none` — _HSBC's reported total operating expenses increased by $3.4bn, or 10%, from 2024 to 2025 [E1][E4]. On a precise percentage basis using the reported figures of $(33,043)m in 2024 and $(36,428)m in 2025, the year-over-year _
- **D: Adaptive Agent**: rule_ok=`False` · rounds=1 · calls=2 · 12.1s · route=`fast` · tags=`calculation_wrong_value` — _HSBC's reported total operating expenses increased by 10% year-over-year from 2024 to 2025, rising from $33.0bn in 2024 to $36.4bn in 2025 [E1][E3][E5]. On a precise dollar basis, the increase was $3.4bn, reflecting a ~1_

### `FIN-IE-06` (insufficient_evidence, medium)
**Question:** Compare HSBC's 2025 revenue with JPMorgan Chase's 2025 revenue using the uploaded documents.  
**Reference:** Cannot be fully confirmed: HSBC's 2025 revenue is $68.3bn ($68,274m), but JPMorgan Chase is not covered in the uploaded document.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 5.1s · tags=`missed_refusal` — _HSBC's 2025 revenue was $68,274m (net operating income before change in expected credit losses and other credit impairment charges) [E6]. However, the uploaded documents contain no financial data for JPMorgan Chase, so a_
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=1 · 4.9s · tags=`missed_refusal` — _HSBC's 2025 revenue (net operating income before change in expected credit losses) was $68,274m, up from $65,854m in 2024 [E6]. However, the uploaded documents contain no JPMorgan Chase 2025 revenue data — the evidence s_
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=3 · calls=6 · 25.7s · tags=`none` — _The comparison cannot be completed. HSBC's 2025 reported revenue was $68,274m [E2], but the uploaded documents contain no revenue figures for JPMorgan Chase, as all evidence relates to HSBC Holdings plc only._
- **D: Adaptive Agent**: rule_ok=`True` · rounds=3 · calls=6 · 30.3s · route=`deep` · tags=`none` — _HSBC's 2025 revenue was $68,274m [E1][E2], but the uploaded documents contain no revenue figures for JPMorgan Chase, so a comparison of the two banks' 2025 revenue cannot be completed._

### `FIN-RQ-05` (risk_qualitative, medium)
**Question:** What internal risks (internally driven top and emerging risks) does HSBC identify in its 2025 Strategic Report?  
**Reference:** HSBC's internally driven risks are: data risk, risks arising from the receipt of services from third parties (supply-chain cyber threats), model risk (including AI model controls), strategic execution risk, and workforce capability, capacity, and retention risks.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 4.0s · tags=`none` — _In its 2025 Strategic Report, HSBC identifies two internally driven top and emerging risks: data risk and risks arising from the receipt of services from third parties [E3]._
- **B: RAG + Tools**: rule_ok=`False` · rounds=1 · calls=1 · 4.0s · tags=`none` — _In its 2025 Strategic Report, HSBC identifies two internally driven top and emerging risks: (1) Data risk, and (2) Risks arising from the receipt of services from third parties [E3]._
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=3 · calls=6 · 28.0s · tags=`none` — _HSBC's 2025 Strategic Report categorises its top and emerging risks into "Externally driven" and "Internally driven" buckets. Within the "Internally driven" category, the report identifies "Data risk" and "Risks arising _
- **D: Adaptive Agent**: rule_ok=`False` · rounds=3 · calls=4 · 21.0s · route=`fast_escalated` · tags=`none` — _Based on the evidence available, HSBC's 2025 Strategic Report identifies the following internally driven top and emerging risks: "Data risk" and "Risks arising from the receipt of services from third parties" [E4]._

### `FIN-RQ-06` (risk_qualitative, medium)
**Question:** How does HSBC describe its stress testing programme and long-term viability horizon in the 2025 Strategic Report?  
**Reference:** HSBC's viability statement covers three years to 31 December 2028 (with stress tests also extending to five years and a 2026-2030 business plan). It participated in the 2025 Bank of England Bank Capital Stress Test (BCST), demonstrating strong CET1 resilience, alongside internal Group-wide stress tests, geopolitical scenario analysis, and annual reverse stress tests.
- **A: Naive RAG**: rule_ok=`False` · rounds=1 · calls=1 · 4.5s · tags=`none` — _HSBC's stress testing programmes cover scenarios out to five years, while its Directors have specified a three-year viability period to 31 December 2028 for the long-term viability and going concern statement [E1]. The D_
- **B: RAG + Tools**: rule_ok=`True` · rounds=1 · calls=1 · 5.3s · tags=`none` — _HSBC's stress testing programme includes regulatory exercises such as the Bank of England's 2025 Bank Capital Stress Test (BCST) and internal Group-wide stress tests (including the 2026 Group-wide internal stress test pe_
- **C: Full LangGraph Agent**: rule_ok=`True` · rounds=1 · calls=4 · 18.7s · tags=`none` — _HSBC's 2025 Strategic Report states that the Directors specified a three-year viability period to 31 December 2028, which is covered by the Group's stress testing programmes and its internal projections for profitability_
- **D: Adaptive Agent**: rule_ok=`True` · rounds=1 · calls=2 · 10.3s · route=`fast_escalated` · tags=`none` — _HSBC's stress testing programme covers its three-year viability period (to 31 December 2028) and also includes scenarios out to five years, alongside internal projections for profitability, key capital ratios and leverag_

## 8. Experimental Controls & Limitations

- **Controlled variables:** Identical frozen SQLite corpus & chunks (`1200/200`), identical `fastembed:BAAI/bge-small-en-v1.5` + FTS5 hybrid retriever, identical `retrieval_top_k=6`, identical LLM (`temperature=0`), sequential execution with no concurrent indexing, and explicit model warm-up prior to timing.
- **Shared post-processing:** `validate_citations`, `build_citations`, and `unverified_numbers` warning generation are shared across all evaluated systems so citation formatting and unsupported-number telemetry are measured on identical footing. Note that `unverified_numbers` flags literal formula constants such as `100` (from `* 100` in percentage explanations) when `100` does not appear verbatim in the cited passage.
- **Sample size & uncertainty:** 95% Wilson confidence intervals are reported above; small per-category sample sizes (6 items per category in this run) mean modest percentage differences should not be over-interpreted as universal statistical proof.
- **Model evaluated in this run:** `deepseek-v4.1-flash` (`provider=openai`, `temperature=0.0`); cross-model trade-offs between local quantized 8B (`qwen3-8b-8k`) and cloud API (`deepseek-v4.1-flash`) are summarized in `eval/reports/LOCAL_VS_CLOUD_COMPARISON.md`.
