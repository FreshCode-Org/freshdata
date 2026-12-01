"""A replayed parse_currency step that is skipped must not show in the report."""

import pandas as pd
import pytest

import freshdata as fd

pl = pytest.importorskip("polars")

PLAN = fd.suggest_plan(pd.DataFrame({"amount": ["$10", "$20", "$30"]}))
NEW = {"amount": ["$50", "REF-9921", "N/A"]}


@pytest.mark.parametrize("make", [pd.DataFrame, pl.DataFrame, pl.LazyFrame])
def test_skipped_parse_currency_warns_and_is_not_reported(make):
    assert "parse_currency" in [a.action for a in PLAN.actions]
    with pytest.warns(UserWarning, match="parse_currency.*'amount'"):
        _, report = fd.apply_plan(make(NEW), PLAN, return_report=True)
    assert "parse_currency" not in [a.action for a in report.actions]


@pytest.mark.parametrize("make", [pd.DataFrame, pl.DataFrame, pl.LazyFrame])
def test_applied_parse_currency_is_still_reported(make):
    _, report = fd.apply_plan(make({"amount": ["$50", "$60"]}), PLAN, return_report=True)
    assert "parse_currency" in [a.action for a in report.actions]
