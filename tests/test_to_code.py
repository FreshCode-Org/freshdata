"""CleanPlan.to_code() writes Polars code that gives the same frame as fd.apply_plan."""

import pandas as pd
import pytest

import freshdata as fd

pl = pytest.importorskip("polars")

DATA = {
    "Order ID": [1, 2, 3, 4, 5, 6, 7, 7],
    "Amount": [10.0, None, 12.0, 11.0, 500.0, 9.0, 13.0, 13.0],
    "Qty": [1, 2, None, 2, 3, 1, 2, 2],
    "City": [" Paris", "Lyon ", None, "Lyon", "Nice", "Paris", "Lyon", "Lyon"],
    "Price": ["$1,200", "$15.50", None, "$3", "$4", "$5", "$6", "$6"],
}
CASES = {
    "auto-clip": fd.CleanConfig(default_impute="auto", default_outliers="clip", drop_duplicates=True),
    "flag": fd.CleanConfig(default_impute="auto", default_outliers="flag"),
    "drop": fd.CleanConfig(rules={"amount": fd.ColumnRule(impute="drop", outliers="drop")}),
    "mode-ffill-mean": fd.CleanConfig(
        rules={"city": fd.ColumnRule(impute="mode"), "qty": fd.ColumnRule(impute="ffill"),
               "amount": fd.ColumnRule(impute="mean")},
    ),
    "defaults": fd.CleanConfig(),
}


def _run(code: str, lf):
    scope: dict = {}
    exec(code, scope)
    return scope["clean"](lf)


def _same(a, b):
    a, b = a.collect(), b.collect()
    assert a.columns == b.columns
    assert a.sort(a.columns).equals(b.sort(b.columns))


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("planner", ["polars", "pandas"])
def test_generated_code_matches_apply_plan(name, planner):
    cfg = CASES[name]
    lf = pl.LazyFrame(DATA)
    plan = fd.suggest_plan(lf if planner == "polars" else pd.DataFrame(DATA), cfg)
    code = plan.to_code()
    assert "import freshdata" not in code and "fd." not in code
    _same(_run(code, lf), fd.apply_plan(lf, plan, cfg))


def test_pandas_plan_with_currency_writes_the_cast_and_a_warning_comment():
    plan = fd.suggest_plan(pd.DataFrame(DATA))
    code = plan.to_code()
    assert "parse_currency" in code and ".cast(pl.Float64, strict=False)" in code
    assert _run(code, pl.LazyFrame(DATA)).collect()["price"].to_list()[:2] == [1200.0, 15.5]


def test_unknown_action_is_refused():
    plan = fd.CleanPlan((fd.ActionRecord("missing", "a", "impute_magic", {}),))
    with pytest.raises(ValueError, match="no Polars code"):
        plan.to_code()
