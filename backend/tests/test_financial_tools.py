"""Unit tests for the deterministic financial calculators."""

import math

import pytest

from app.tools.calculator_tools import execute_tool_call
from app.tools.financial import (
    MetricInput,
    extract_numbers,
    parse_unit,
    percent_change,
    ratio,
    value_in_text,
    yoy_growth,
)


def m(value, unit="USD m", period="FY2025", label="x"):
    return MetricInput(value=value, unit=unit, period=period, label=label)


class TestUnits:
    @pytest.mark.parametrize(
        "raw,kind,currency,scale",
        [
            ("USD bn", "currency", "USD", 1e9),
            ("$m", "currency", "USD", 1e6),
            ("US$ million", "currency", "USD", 1e6),
            ("HK$ million", "currency", "HKD", 1e6),
            ("£bn", "currency", "GBP", 1e9),
            ("usdm", "currency", "USD", 1e6),
            ("%", "percent", None, 1.0),
            ("bps", "bps", None, 1.0),
            ("", "unknown", None, 1.0),
        ],
    )
    def test_parse_unit(self, raw, kind, currency, scale):
        u = parse_unit(raw)
        assert (u.kind, u.currency, u.scale) == (kind, currency, scale)


class TestYoY:
    def test_basic_growth(self):
        r = yoy_growth(m(29907, period="FY2025"), m(32309, period="FY2024"))
        assert r.ok
        assert math.isclose(r.value, (29907 - 32309) / 32309 * 100, rel_tol=1e-6)
        assert r.display.startswith("-7.43%")

    def test_scale_conversion(self):
        r = yoy_growth(m(12.5, "USD bn", "2025"), m(11000, "USD m", "2024"))
        assert r.ok and math.isclose(r.value, 13.636364, rel_tol=1e-6)
        assert any("scale converted" in w for w in r.warnings)

    def test_zero_prior_is_error(self):
        r = yoy_growth(m(10, period="2025"), m(0, period="2024"))
        assert not r.ok and "zero" in r.error

    def test_missing_value(self):
        r = yoy_growth(m(None, period="2025"), m(5, period="2024"))
        assert not r.ok and "missing" in r.error

    def test_nan_value(self):
        r = yoy_growth(m(float("nan"), period="2025"), m(5, period="2024"))
        assert not r.ok and "finite" in r.error

    def test_same_period_rejected(self):
        r = yoy_growth(m(10, period="FY2025"), m(5, period="2025"))
        assert not r.ok and "same year" in r.error

    def test_swapped_periods_rejected(self):
        r = yoy_growth(m(10, period="2024"), m(5, period="2025"))
        assert not r.ok and "precedes" in r.error

    def test_missing_period_rejected(self):
        r = yoy_growth(m(10, period=""), m(5, period="2024"))
        assert not r.ok and "fiscal year" in r.error

    def test_multi_year_gap_warns(self):
        r = yoy_growth(m(10, period="2025"), m(5, period="2023"))
        assert r.ok and any("2 years apart" in w for w in r.warnings)

    def test_currency_mismatch(self):
        r = yoy_growth(m(10, "USD m", "2025"), m(5, "GBP m", "2024"))
        assert not r.ok and "currency mismatch" in r.error

    def test_percent_vs_amount(self):
        r = yoy_growth(m(10, "%", "2025"), m(5, "USD m", "2024"))
        assert not r.ok and "percentage" in r.error

    def test_negative_base_warns(self):
        r = yoy_growth(m(50, period="2025"), m(-100, period="2024"))
        assert r.ok and math.isclose(r.value, 150.0)
        assert any("negative" in w for w in r.warnings)

    def test_percentage_metric_reports_pp(self):
        r = yoy_growth(m(13.3, "%", "2025"), m(14.6, "%", "2024"))
        assert r.ok and "percentage points" in r.display and "-1.30" in r.display


class TestPercentChangeAndRatio:
    def test_percent_change(self):
        r = percent_change(m(200), m(250))
        assert r.ok and r.value == 25.0

    def test_ratio_plain_and_percent(self):
        assert ratio(m(36428), m(68274)).value == pytest.approx(0.533556, rel=1e-5)
        r = ratio(m(36428), m(68274), as_percent=True)
        assert r.ok and r.display == "53.36%"

    def test_ratio_zero_denominator(self):
        r = ratio(m(1), m(0))
        assert not r.ok and "denominator is zero" in r.error

    def test_ratio_period_mismatch_warns(self):
        r = ratio(m(1, period="2025"), m(2, period="2024"))
        assert r.ok and any("different periods" in w for w in r.warnings)


class TestGrounding:
    def test_currencies_in_text(self):
        from app.tools.financial import currencies_in_text

        assert currencies_in_text("Revenue $68.3bn and US$2bn") == {"USD"}
        assert currencies_in_text("Total pay and benefits (£) 69,207") == {"GBP"}
        assert currencies_in_text("HK$12bn") == {"HKD"}
        assert currencies_in_text("no currency here 12.5") == set()

    def test_extract_numbers_accounting_negative(self):
        assert extract_numbers("Tax expense | (6,776) | (7,310) | 1.5%") == [-6776.0, -7310.0, 1.5]

    def test_value_in_text(self):
        text = "Profit before tax | 29,907 | 32,309"
        assert value_in_text(29907, text)
        assert value_in_text(32309.0, text)
        assert not value_in_text(29900, text)


class TestToolDispatch:
    def test_valid_tool_call(self):
        r = execute_tool_call("yoy_growth", {
            "metric": "PBT", "current_value": 12500, "current_unit": "USD m", "current_period": "FY2025",
            "prior_value": 11000, "prior_unit": "USD m", "prior_period": "FY2024", "evidence_ids": ["E1"],
        })
        assert r.ok and r.metric == "PBT" and r.evidence_ids == ["E1"]

    def test_invalid_arguments_do_not_raise(self):
        r = execute_tool_call("yoy_growth", {"metric": "PBT", "current_value": "abc"})
        assert not r.ok and "invalid tool arguments" in r.error

    def test_unknown_tool(self):
        r = execute_tool_call("rm_rf", {})
        assert not r.ok and "unknown tool" in r.error
