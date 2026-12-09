"""Hypothesis parity: pandas and Polars give the same plan and the same cleaned frame.

The strategy stays out of the documented differences (README, "Known differences
between pandas and Polars"): no currency strings, no blank strings, no row drops,
no drop_duplicates, no IQR clip on an integer column. Inside that space the two
backends must agree.
"""

from __future__ import annotations

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import freshdata as fd

pl = pytest.importorskip("polars")

_floats = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)


@st.composite
def frame_data(draw: st.DrawFn) -> dict[str, list[object]]:
    n = draw(st.integers(min_value=4, max_value=30))

    def column(values: st.SearchStrategy[object]) -> list[object]:
        # An all-None list has no dtype: pandas reads it as object, Polars as Null.
        cells = st.lists(st.one_of(values, st.none()), min_size=n, max_size=n)
        return draw(cells.filter(lambda xs: any(x is not None for x in xs)))

    return {
        "Order ID": list(range(n)),
        "Amount": column(_floats),
        "Score": column(_floats),
        "Count": draw(st.lists(st.integers(-100, 100), min_size=n, max_size=n)),
        "Label": column(st.sampled_from([" a", "b ", "c", " d d "])),
    }


configs = st.builds(
    fd.CleanConfig,
    default_impute=st.sampled_from(["auto", "median", "mean", "mode", "ffill", "preserve"]),
    # No "flag": the two backends' fences can differ in the last bit, so a value
    # exactly on a fence is flagged on one backend only. Clip hides that (same value).
    default_outliers=st.sampled_from(["preserve", "clip"]),
    iqr_factor=st.sampled_from([0.5, 1.5, 3.0]),
    # Polars clips an integer column to truncated fences (a documented difference).
    rules=st.just({"count": fd.ColumnRule(outliers="preserve")}),
)


def _plan_shape(plan: fd.CleanPlan) -> list[tuple[str, str, str]]:
    return sorted((a.stage, a.column, a.action) for a in plan.actions)


def _bounds(plan: fd.CleanPlan) -> dict[str, tuple[float, float]]:
    return {a.column: (a.parameters["lower"], a.parameters["upper"]) for a in plan.actions if a.stage == "outliers"}


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=frame_data(), cfg=configs)
def test_pandas_and_polars_agree(data: dict[str, list[object]], cfg: fd.CleanConfig) -> None:
    pdf, lf = pd.DataFrame(data), pl.LazyFrame(data)
    pd_plan, pl_plan = fd.suggest_plan(pdf, cfg), fd.suggest_plan(lf, cfg)

    assert _plan_shape(pl_plan) == _plan_shape(pd_plan)
    pd_bounds, pl_bounds = _bounds(pd_plan), _bounds(pl_plan)
    for col, bounds in pd_bounds.items():
        assert pl_bounds[col] == pytest.approx(bounds, rel=1e-9, abs=1e-9)

    pd_out = fd.apply_plan(pdf, pd_plan, cfg)
    pl_out = fd.apply_plan(lf, pl_plan, cfg).collect().to_pandas()
    pd.testing.assert_frame_equal(pl_out, pd_out, check_dtype=False, rtol=1e-9, atol=1e-9)

    # A plan made on one backend gives the same frame when the other backend applies it.
    crossed = fd.apply_plan(lf, pd_plan, cfg).collect().to_pandas()
    pd.testing.assert_frame_equal(crossed, pd_out, check_dtype=False, rtol=1e-9, atol=1e-9)
