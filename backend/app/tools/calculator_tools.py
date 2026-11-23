"""Calculator tools exposed to the LLM via tool calling.

The schemas below are sent to the model; when the model emits a tool call we
validate the arguments with Pydantic and execute the *deterministic* Python
implementation from ``app.tools.financial``. The model never sees a chance to
"fill in" a result.
"""

from __future__ import annotations

from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, ValidationError

from app.tools.financial import CalculationResult, MetricInput, percent_change, ratio, yoy_growth


class YoYGrowthArgs(BaseModel):
    metric: str = Field(description="Metric name, e.g. 'Reported profit before tax'.")
    current_value: float = Field(description="Value for the later fiscal year, exactly as printed.")
    current_unit: str = Field(description="Unit as printed, e.g. 'USD bn', '$m', '%'.")
    current_period: str = Field(description="Later fiscal year, e.g. 'FY2025'.")
    prior_value: float = Field(description="Value for the earlier fiscal year, exactly as printed.")
    prior_unit: str = Field(description="Unit as printed.")
    prior_period: str = Field(description="Earlier fiscal year, e.g. 'FY2024'.")
    evidence_ids: list[str] = Field(description="Evidence ids containing these figures, e.g. ['E2'].")


class PercentChangeArgs(BaseModel):
    metric: str = Field(description="Metric name.")
    old_value: float
    old_unit: str
    old_period: str = ""
    new_value: float
    new_unit: str
    new_period: str = ""
    evidence_ids: list[str]


class RatioArgs(BaseModel):
    metric: str = Field(description="Name of the resulting ratio, e.g. 'Cost to income ratio'.")
    numerator_label: str
    numerator_value: float
    numerator_unit: str
    numerator_period: str = ""
    denominator_label: str
    denominator_value: float
    denominator_unit: str
    denominator_period: str = ""
    as_percent: bool = Field(default=False, description="Express the ratio as a percentage.")
    evidence_ids: list[str]


def _noop(**_: Any) -> str:  # executed by the agent, not by LangChain
    return "executed by agent"


CALCULATOR_TOOLS = [
    StructuredTool.from_function(
        func=_noop, name="yoy_growth", args_schema=YoYGrowthArgs,
        description="Year-over-year growth (%) of one metric between two fiscal years.",
    ),
    StructuredTool.from_function(
        func=_noop, name="percent_change", args_schema=PercentChangeArgs,
        description="Relative change (%) between an old and a new value of the same metric.",
    ),
    StructuredTool.from_function(
        func=_noop, name="ratio", args_schema=RatioArgs,
        description="Ratio of two figures (numerator / denominator), optionally as a percentage.",
    ),
]


def execute_tool_call(name: str, args: dict[str, Any]) -> CalculationResult:
    """Validate tool-call arguments and run the deterministic calculator."""
    try:
        if name == "yoy_growth":
            a = YoYGrowthArgs.model_validate(args)
            res = yoy_growth(
                MetricInput(value=a.current_value, unit=a.current_unit, period=a.current_period, label=a.metric),
                MetricInput(value=a.prior_value, unit=a.prior_unit, period=a.prior_period, label=a.metric),
            )
        elif name == "percent_change":
            p = PercentChangeArgs.model_validate(args)
            res = percent_change(
                MetricInput(value=p.old_value, unit=p.old_unit, period=p.old_period, label=p.metric),
                MetricInput(value=p.new_value, unit=p.new_unit, period=p.new_period, label=p.metric),
            )
        elif name == "ratio":
            r = RatioArgs.model_validate(args)
            res = ratio(
                MetricInput(value=r.numerator_value, unit=r.numerator_unit, period=r.numerator_period,
                            label=r.numerator_label),
                MetricInput(value=r.denominator_value, unit=r.denominator_unit, period=r.denominator_period,
                            label=r.denominator_label),
                as_percent=r.as_percent,
            )
        else:
            return CalculationResult(tool="ratio", ok=False, error=f"unknown tool {name!r}")
        res.metric = args.get("metric", "")
        res.evidence_ids = [str(e).strip() for e in (args.get("evidence_ids") or [])]
        return res
    except ValidationError as exc:
        tool = name if name in {"yoy_growth", "percent_change", "ratio"} else "ratio"
        first = exc.errors()[0]
        return CalculationResult(
            tool=tool, ok=False, metric=str(args.get("metric", "")),
            error=f"invalid tool arguments: {'.'.join(map(str, first['loc']))}: {first['msg']}",
        )
