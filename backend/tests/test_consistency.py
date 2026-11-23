"""Stated-change consistency check (catches mismatched calculator inputs)."""

from app.agent.graph import ResearchAgent
from app.agent.schemas import Evidence
from app.tools.calculator_tools import execute_tool_call
from app.tools.consistency import change_conflict, stated_changes_near

# Verbatim excerpt from HSBC Annual Report and Accounts 2025, p.233 (pay-ratio table + narrative).
HSBC_P233 = (
    "Total pay and benefits amounts used to calculate the ratio\n(£)\nMethod\nLower quartile\nMedian\n"
    "Upper quartile | 2025\nA\n39,601 30,750\n69,207 57,500 130,262 95,078 | 2024\nA\n38,995 31,962\n"
    "66,672 53,945 127,050 91,664\nThe total pay and benefits for the median employee for 2025 was\n"
    "69,207, a 3.8% increase compared with 2024."
)


def test_stated_changes_parsing():
    assert stated_changes_near(69207, HSBC_P233) == [3.8]
    assert stated_changes_near(29.9, "Reported profit before tax of $29.9bn was $2.4bn or 7% lower") == [-7.0]
    assert stated_changes_near(12.5, "revenue of $12.5bn, up 4 per cent") == [4.0]
    assert stated_changes_near(12.5, "no change stated for 12.5 here") == []


def test_conflict_detected_for_real_s5_failure():
    # The real model computed +20.36% from 57,500 -> 69,207 (two different 2025 columns).
    msg = change_conflict(69207, 20.36, HSBC_P233)
    assert msg and "+3.8%" in msg
    assert change_conflict(69207, 3.80, HSBC_P233) is None  # 66,672 -> 69,207 = +3.80%


def test_ground_marks_mismatched_inputs_ungrounded():
    ev = Evidence(id="E1", chunk_id="c", document_id="d", document_name="hsbc.pdf", page=233, text=HSBC_P233,
                  score=1, query="q", round=1)
    bad = execute_tool_call("percent_change", {
        "metric": "staff pay", "old_value": 57500, "old_unit": "GBP", "old_period": "FY2024",
        "new_value": 69207, "new_unit": "GBP", "new_period": "FY2025", "evidence_ids": ["E1"]})
    ResearchAgent._ground(bad, {"E1": ev})
    assert bad.ok and bad.grounded is False and "probably mismatched" in bad.grounding_notes[-1]

    good = execute_tool_call("yoy_growth", {
        "metric": "median pay", "current_value": 69207, "current_unit": "GBP", "current_period": "FY2025",
        "prior_value": 66672, "prior_unit": "GBP", "prior_period": "FY2024", "evidence_ids": ["E1"]})
    ResearchAgent._ground(good, {"E1": ev})
    assert good.ok and good.grounded is True, good.grounding_notes
