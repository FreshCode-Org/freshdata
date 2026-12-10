import subprocess
import sys
import warnings
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

import freshdata as fd
from freshdata._core.namespaces import register

DATA = {
    "Signup Age": [34.0, None, 29.0, 120.0, 41.0, 38.0],
    "Segment": [" retail", "b2b ", "retail", None, "b2b", "retail"],
    "Invoice Total": [12.5, 9.0, 11.0, 10.5, 14.0, 13.0],
}
CFG = fd.CleanConfig(default_outliers="clip")
MAKERS = [pl.LazyFrame, pl.DataFrame, pd.DataFrame]


def _as_pandas(frame):
    if isinstance(frame, pl.LazyFrame):
        frame = frame.collect()
    return frame.to_pandas() if isinstance(frame, pl.DataFrame) else frame


@pytest.mark.parametrize("make", MAKERS)
def test_suggest_plan_equals_function(make):
    assert make(DATA).fresh.suggest_plan(CFG) == fd.suggest_plan(make(DATA), CFG)


@pytest.mark.parametrize("make", MAKERS)
def test_profile_equals_function(make):
    assert make(DATA).fresh.profile() == fd.profile(make(DATA))


@pytest.mark.parametrize("make", MAKERS)
def test_apply_plan_equals_function(make):
    plan = fd.suggest_plan(make(DATA), CFG)
    got = make(DATA).fresh.apply_plan(plan, CFG)
    assert type(got) is type(fd.apply_plan(make(DATA), plan, CFG))
    pd.testing.assert_frame_equal(_as_pandas(got), _as_pandas(fd.apply_plan(make(DATA), plan, CFG)))


@pytest.mark.parametrize("make", MAKERS)
def test_apply_plan_returns_the_report_pair(make):
    plan = fd.suggest_plan(make(DATA), CFG)
    _, report = make(DATA).fresh.apply_plan(plan, CFG, return_report=True)
    assert report == fd.apply_plan(make(DATA), plan, CFG, return_report=True)[1]


@pytest.mark.parametrize("make", MAKERS)
def test_clean_passes_overrides(make):
    got = make(DATA).fresh.clean(strip_strings=False)
    pd.testing.assert_frame_equal(_as_pandas(got), _as_pandas(fd.clean(make(DATA), strip_strings=False)))


def test_lazyframe_apply_runs_no_collect(monkeypatch):
    lf = pl.LazyFrame(DATA)
    plan = fd.suggest_plan(lf, CFG)
    calls = []
    original = pl.LazyFrame.collect
    monkeypatch.setattr(pl.LazyFrame, "collect", lambda self, *a, **k: calls.append(1) or original(self, *a, **k))
    assert isinstance(lf.fresh.apply_plan(plan, CFG), pl.LazyFrame)
    assert calls == []


def test_register_twice_gives_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        register()
        register()


def test_column_named_fresh_is_still_reachable():
    df = pd.DataFrame({"fresh": [1.0, None, 3.0]})
    assert df["fresh"].tolist()[0] == 1.0
    assert df.fresh.profile().column_count == 1


def test_pandas_accessor_works_without_polars():
    code = (
        "import sys; sys.modules['polars'] = None\n"
        "import pandas as pd, freshdata\n"
        "out = pd.DataFrame({'A b': [1.0, None, 3.0]}).fresh.clean()\n"
        "assert out['a_b'].tolist() == [1.0, 2.0, 3.0]\n"
    )
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(src)})
