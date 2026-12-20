"""The README lists where pandas and Polars give different results.

Each test checks that the README still names a difference and that the
difference still exists. If you remove a difference, this test fails:
then remove its README row too.
"""

import pathlib

import pandas as pd
import pytest

import freshdata as fd

pl = pytest.importorskip("polars")

README = (pathlib.Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
AUTO = fd.CleanConfig(default_impute="auto")  # median-fill numeric nulls, the planner behavior these rows compare
SECTION = README.split("## Known differences between pandas and Polars", 1)[-1].split("\n## ", 1)[0]


def _both(data, cfg=None):
    cfg = cfg or fd.CleanConfig()
    pdf, pldf = pd.DataFrame(data), pl.DataFrame(data)
    return (fd.apply_plan(pdf, fd.suggest_plan(pdf, cfg), cfg),
            fd.apply_plan(pldf, fd.suggest_plan(pldf, cfg), cfg))


def test_readme_has_the_section_once():
    assert README.count("## Known differences between pandas and Polars") == 1


def test_currency_strings():
    assert "Currency strings" in SECTION
    pd_out, pl_out = _both({"price": ["$1,200", "$30"]})
    assert pd_out["price"].tolist() == [1200.0, 30.0]
    assert pl_out["price"].to_list() == ["$1,200", "$30"]


def test_blank_strings():
    assert "Blank strings" in SECTION
    pd_out, pl_out = _both({"name": [" a ", "", "  "]})
    assert pd_out["name"].isna().tolist() == [False, True, True]
    assert pl_out["name"].to_list() == ["a", "", ""]


def test_fill_values_and_fences_see_the_input_frame_on_polars():
    assert "Fill values and IQR fences" in SECTION
    data = {"a": [1.0, None, None, 4.0], "b": [None, 100.0, 100.0, 2.0]}
    pd_out, pl_out = _both(data, fd.CleanConfig(default_impute="auto", rules={"a": fd.ColumnRule(impute="drop")}))
    assert pd_out["b"].tolist() == [2.0, 2.0]  # median of b after the drop
    assert pl_out["b"].to_list() == [100.0, 2.0]  # median of b in the input


def test_clip_on_an_integer_column():
    assert "`clip_iqr` on an integer column" in SECTION
    pd_out, pl_out = _both({"n": [1, 2, 3, 4, 50]}, fd.CleanConfig(default_outliers="clip", iqr_factor=0.25))
    assert pd_out["n"].tolist() == [1.5, 2.0, 3.0, 4.0, 4.5]  # the plan fences are 1.5 and 4.5
    assert pl_out["n"].to_list() == [1, 2, 3, 4, 4]


def test_replaying_a_plan_on_new_data():
    assert "Replaying a plan" in SECTION
    old, new = {"x": [1.0, 2.0, None]}, {"x": [100.0, 200.0, None]}
    assert fd.apply_plan(pd.DataFrame(new), fd.suggest_plan(pd.DataFrame(old), AUTO))["x"].tolist()[-1] == 1.5
    assert fd.apply_plan(pl.DataFrame(new), fd.suggest_plan(pl.DataFrame(old), AUTO))["x"].to_list()[-1] == 150.0


def test_lazyframe_report_row_counts():
    assert "`original_rows`" in SECTION
    lf = pl.LazyFrame({"x": [1.0, None]})
    _, report = fd.apply_plan(lf, fd.suggest_plan(lf), return_report=True)
    assert (report.original_rows, report.cleaned_rows) == (0, 0)


def test_row_order_after_drop_duplicates():
    assert "Row order after `drop_duplicates`" in SECTION
    data, cfg = {"k": [3, 1, 3, 2, 1]}, fd.CleanConfig(drop_duplicates=True)
    assert fd.apply_plan(pd.DataFrame(data), fd.suggest_plan(pd.DataFrame(data), cfg), cfg)["k"].tolist() == [3, 1, 2]
    lf = pl.LazyFrame(data)
    assert "UNIQUE[maintain_order: false" in fd.apply_plan(lf, fd.suggest_plan(lf, cfg), cfg).explain()


def _count_collects(monkeypatch, lf, plan):
    calls = []
    real = pl.LazyFrame.collect
    monkeypatch.setattr(pl.LazyFrame, "collect", lambda self, *a, **k: calls.append(1) or real(self, *a, **k))
    out = fd.apply_plan(lf, plan)
    assert isinstance(out, pl.LazyFrame)
    return len(calls)


def test_pandas_plan_with_currency_runs_one_query_on_a_lazyframe(monkeypatch):
    assert "pandas-made plan" in SECTION
    assert "Polars-made plan" in README.split("---", 1)[0]
    data = {"price": ["$10.00", "$20.00", "$30.00"]}
    pandas_plan = fd.suggest_plan(pd.DataFrame(data))
    polars_plan = fd.suggest_plan(pl.DataFrame(data))
    assert "parse_currency" in [a.action for a in pandas_plan.actions]
    assert _count_collects(monkeypatch, pl.LazyFrame(data), pandas_plan) == 1
    assert _count_collects(monkeypatch, pl.LazyFrame(data), polars_plan) == 0
