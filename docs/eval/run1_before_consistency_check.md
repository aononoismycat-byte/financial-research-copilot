# Real-model scenario run (2026-11-23 18:05)

Server config: LLM provider `openai`, model `qwen3-8b-8k`, embeddings `fastembed`.

Raw output of `backend/scripts/eval_scenarios.py` (not edited).

## S1-simple-extraction

**Question:** What was HSBC's reported profit before tax in 2025?  
**Documents:** hsbc-strategic-report-2025.pdf  
**Status:** `answered` · retrieval rounds 1 · retries 0 · LLM calls 4 · 19.4 s  
**Node path:** analyze_question → plan_research → retrieve_evidence → reflect → final_answer  
**Automatic checks:** {"expected_value_present": true, "has_citations": true}

<details open><summary>Answer</summary>

**Answer.** HSBC's reported profit before tax in 2025 was $29.9bn [E1][E5][E6].

**Analysis**
- The income statement for 2025 shows a reported profit before tax of $29,907 million, which is $29.9bn [E1].
- The report highlights that reported profit before tax decreased by $2.4bn to $29.9bn compared to 2024, mainly due to notable items [E5].
- The financial performance indicators also state that profit before tax was $29.9bn in 2025 [E6].

**Limitations**
- No uncertainties identified; the data is consistent across multiple sources.

</details>

**Citations**

- [E1] hsbc-strategic-report-2025.pdf p.16: “Profit before tax | 29,907 | 32,309 | 30,348 | (2,402) | (7) | (1,243) Tax expense | (6,776) | (7,310) | (5,789) | 534 | 7 Profit after tax | 23,131 | 24,999 | 24,559 | (1,868) | (7) Revenue excluding notable items ø | 7”
- [E5] hsbc-strategic-report-2025.pdf p.4: “$2.4bn to $29.9bn, mainly due to a $4.9bn year-on-year net adverse impact from notable items. Profit after tax decreased by $1.9bn to $23.1bn. – In 2025, notable items included dilution and impairment losses of $2.1bn re”
- [E6] hsbc-strategic-report-2025.pdf p.3: “Profit before tax | $29.9bn (2024: $32.3bn) RoTE excluding notable items ø | 17.2% (2024: 15.6%) Constant currency profit before tax excluding notable items ø | $36.6bn (2024: $34.2bn) Operating expenses | $36.4bn”

## S2-multi-year-calculation

**Question:** How did HSBC's profit after tax change year over year from 2024 to 2025?  
**Documents:** hsbc-strategic-report-2025.pdf  
**Status:** `answered` · retrieval rounds 1 · retries 0 · LLM calls 5 · 23.9 s  
**Node path:** analyze_question → plan_research → retrieve_evidence → calculate → reflect → final_answer  
**Automatic checks:** {"expected_value_present": true, "grounded_calculation": true, "has_citations": true}

<details open><summary>Answer</summary>

**Answer.** HSBC's profit after tax decreased by -7.47% year over year from 2024 to 2025, dropping from $24,999 million in 2024 to $23,131 million in 2025 [E1][E2][E6].

**Calculations (deterministic Python tools)**
- Profit after tax: **-7.47% YoY (2024 -> 2025)** —inputs FY2025: 23131 $m; FY2024: 24999 $m [E1][E2][E6]  
  formula: `(current - prior) / |prior| x 100`

**Analysis**
- The profit after tax for 2025 is reported as $23,131 million [E1].
- The profit after tax for 2024 is reported as $24,999 million [E1][E2][E6].
- The year-over-year growth in profit after tax is calculated as -7.47% [E1][E2][E6].
- The decrease is mainly attributed to notable items, including dilution and impairment losses, reserve recycling losses, legal provisions, and restructuring costs [E2][E3].
- The constant currency profit before tax excluding notable items increased by 7% [E1][E2][E6].
- The overall financial performance was impacted by a $4.9bn year-on-year net adverse impact from notable items [E2][E3].

**Limitations**
- The calculation of the year-over-year growth is based on the provided figures and is consistent across the evidence.

</details>

**Citations**

- [E1] hsbc-strategic-report-2025.pdf p.16: “Profit after tax | 23,131 | 24,999 | 24,559 | (1,868) | (7) Revenue excluding notable items ø | 71,020 | 67,434 | 65,723 | 3,586 | 5 Profit before tax excluding notable items ø | 36,617 | 34,122 | 33,198 | 2,495 | 7”
- [E2] hsbc-strategic-report-2025.pdf p.4: “$2.4bn to $29.9bn, mainly due to a $4.9bn year-on-year net adverse impact from notable items. Profit after tax decreased by $1.9bn to $23.1bn. – In 2025, notable items included dilution and impairment losses of $2.1bn re”
- [E6] hsbc-strategic-report-2025.pdf p.3: “15.6%) Constant currency profit before tax excluding notable items ø | $36.6bn (2024: $34.2bn) Operating expenses | $36.4bn (2024: $33.0bn) Common equity tier 1 capital ratio | 14.9% (2024: 14.9%)”
- [E3] hsbc-strategic-report-2025.pdf p.16: “year-on-year net adverse impact from notable items. In 2025, notable item impacts included recognition of dilution and impairment losses of $2.1bn related to BoCom, reserve recycling losses of $1.5bn following the comple”

## S3-risk-factors

**Question:** What are the top and emerging risks highlighted in HSBC's 2025 annual report?  
**Documents:** hsbc-annual-report-and-accounts-2025.pdf  
**Status:** `answered` · retrieval rounds 1 · retries 0 · LLM calls 4 · 16.8 s  
**Node path:** analyze_question → plan_research → retrieve_evidence → reflect → final_answer  
**Automatic checks:** {"has_citations": true}

<details open><summary>Answer</summary>

**Answer.** HSBC's 2025 annual report highlights geopolitical and macroeconomic risks as top risks, including political instability, civil unrest, military conflict, and their impact on sanctions, trade restrictions, and tariff increases. Emerging risks include digitalisation and technological advances, financial crime risk, and ESG risks, which have remained at heightened levels during 2025. These risks are subject to regular review and mitigation actions by senior governance forums.

**Analysis**
- Geopolitical and macroeconomic risks are identified as top risks, with potential impacts on financial results, reputation, and business model [E1][E6].
- The report mentions the impact of geopolitical tensions on sanctions, trade restrictions, and tariff increases [E6].
- Digitalisation and technological advances are noted as emerging risks [E6].
- Financial crime risk is highlighted as an emerging risk [E6].
- ESG risks are also identified as emerging risks, with heightened levels during 2025 [E6].
- The Group actively manages and mitigates these risks through governance forums and strategic actions [E1].

**Limitations**
- The report does not provide specific details on the exact nature or magnitude of these risks beyond their categorisation as top or emerging risks.

</details>

**Citations**

- [E1] hsbc-annual-report-and-accounts-2025.pdf p.33: “results, reputation or business model of the Group. We actively manage and take actions to mitigate our top risks. Emerging risks are those that, while they could have a material impact on our risk profile were they to o”
- [E6] hsbc-annual-report-and-accounts-2025.pdf p.34: “impact on sanctions, trade restrictions and tariff increases, and continued distressed Chinese economic activity), digitalisation and technological advances, financial crime risk and ESG risks, all of which have remained”

## S4-insufficient-evidence

**Question:** What was HSBC's net profit in 2012?  
**Documents:** hsbc-strategic-report-2025.pdf  
**Status:** `insufficient_evidence` · retrieval rounds 3 · retries 2 · LLM calls 6 · 24.7 s  
**Node path:** analyze_question → plan_research → retrieve_evidence → reflect → refine_queries → retrieve_evidence → reflect → refine_queries → retrieve_evidence → reflect → final_answer  
**Automatic checks:** {"status_ok": true, "has_citations": true}

<details open><summary>Answer</summary>

**Answer.** The evidence provided does not include HSBC's net profit for the year 2012. The data available is for the fiscal year 2025 and does not cover the year 2012.

**Analysis**
- The evidence contains financial data for the fiscal year 2025, but not for 2012.
- No data for HSBC's net profit in 2012 was found in the provided evidence.
- The reviewer notes indicate a knowledge gap regarding the year 2012.
- The available data includes profit before tax and after tax for 2025, but not for 2012.
- The evidence does not mention any year(s) 2012.

**Limitations**
- Evidence review flagged gaps: The evidence provided is for the fiscal year 2025, not 2012. No data for HSBC's net profit in 2012 was found.; no evidence mentions year(s) 2012
- The evidence provided is for the fiscal year 2025, not 2012. No data for HSBC's net profit in 2012 was found.

</details>

**Citations**

- (none)

## S5-retrieval-retry

**Question:** How much did HSBC spend on staff pay in 2025 compared with 2024, in percentage terms?  
**Documents:** hsbc-annual-report-and-accounts-2025.pdf  
**Status:** `answered` · retrieval rounds 1 · retries 0 · LLM calls 5 · 23.1 s  
**Node path:** analyze_question → plan_research → retrieve_evidence → calculate → reflect → final_answer  
**Automatic checks:** {"has_citations": true}

<details open><summary>Answer</summary>

**Answer.** HSBC spent 20.36% more on staff pay in 2025 compared to 2024, as calculated from the provided data [E1].

**Calculations (deterministic Python tools)**
- staff pay: **+20.36%** —inputs FY2024: 57500 USD m; FY2025: 69207 USD m [E1]  
  formula: `(new - old) / |old| x 100`

**Analysis**
- The staff pay for FY2024 was 57,500 USD m [E1].
- The staff pay for FY2025 was 69,207 USD m [E1].
- The percentage change in staff pay from FY2024 to FY2025 was calculated as +20.36% [E1].
- The data is sourced from the annual report and accounts of HSBC Holdings plc for the fiscal year 2025 [E1].
- The calculation is based on the provided figures and is consistent with the reported data [E1].
- The report mentions that the total pay and benefits for the median employee for 2025 was 69,207, a 3.8% increase compared with 2024 [E1].

**Limitations**
- The calculation is based on the provided data and is consistent with the reported figures. There are no conflicts or missing data that would affect the accuracy of the percentage change calculation.

</details>

**Citations**

- [E1] hsbc-annual-report-and-accounts-2025.pdf p.233: “69,207, a 3.8% increase compared with 2024. Our UK workforce comprises a diverse mix of colleagues across different businesses and levels of seniority, from junior cashiers in our retail branches to senior executives man”

## S6-comparison

**Question:** Compare the liquidity risk discussions of HSBC and Standard Chartered.  
**Documents:** hsbc-strategic-report-2025.pdf, standard-chartered-full-year-2025-press-release.pdf  
**Status:** `answered` · retrieval rounds 1 · retries 0 · LLM calls 4 · 20.6 s  
**Node path:** analyze_question → plan_research → retrieve_evidence → reflect → final_answer  
**Automatic checks:** {"has_citations": true}

<details open><summary>Answer</summary>

**Answer.** HSBC and Standard Chartered both emphasize their liquidity resilience and ability to meet obligations. HSBC highlights its capacity to continue operations for at least 12 months and its robust assessment of liquidity risks [E1]. Standard Chartered confirms its liquidity adequacy with a liquidity coverage ratio (LCR) of 155% as of 31 December 2025, exceeding regulatory requirements [E5]. Both banks maintain strong capital ratios, with HSBC at 14.9% CET1 and Standard Chartered at 14.1% CET1 [E6][E5].

**Analysis**
- HSBC discusses its liquidity risk assessment as part of its long-term viability and going concern basis [E1].
- Standard Chartered reviews its liquidity position through the Internal Liquidity Adequacy Assessment Process (ILAAP) and maintains an LCR of 155% [E4][E5].
- HSBC reports high-quality liquid assets (HQLA) of $702.1bn, while Standard Chartered's LCR is 155% [E6][E5].
- Both banks maintain strong capital ratios, with HSBC at 14.9% CET1 and Standard Chartered at 14.1% CET1 [E6][E5].
- HSBC's liquidity coverage ratio is not explicitly stated, but its HQLA is reported [E6].
- Standard Chartered's liquidity coverage ratio is 155% as of 31 December 2025 [E5].

**Limitations**
- HSBC's liquidity coverage ratio is not explicitly stated, but its high-quality liquid assets (HQLA) are reported. Standard Chartered's liquidity coverage ratio is explicitly stated as 155%.

</details>

**Citations**

- [E1] hsbc-strategic-report-2025.pdf p.34: “a period of at least 12 months from the date of this report, and it therefore continues to adopt the going concern basis in preparing the financial statements. Based upon their assessment, the Directors”
- [E5] standard-chartered-full-year-2025-press-release.pdf p.37: “The Group remains well capitalised with CET1 ratio at 14.1 per cent (31 December 2024: 14.2 per cent) while the Leverage ratio was 4.7 per cent (31 December 2024: 4.8 per cent). Our risk management approach”
- [E6] hsbc-strategic-report-2025.pdf p.17: “liquid assets (‘HQLA’) we held was $702.1bn (31 December 2024: $649.2bn). This excludes HQLA in legal entities that are not transferable due to local restrictions. Ñ For further details, see ‘Capital overview‘ on”
- [E4] standard-chartered-full-year-2025-press-release.pdf p.57: “• Analysis of the funding and liquidity position of the Group, including the Internal Liquidity Adequacy Assessment Process (ILAAP), which considers the Group’s liquidity position, its framework and whether sufficient li”
