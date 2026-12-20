import os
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
    assert make(DATA).freshdata.suggest_plan(CFG) == fd.suggest_plan(make(DATA), CFG)


@pytest.mark.parametrize("make", MAKERS)
def test_profile_equals_function(make):
    assert make(DATA).freshdata.profile() == fd.profile(make(DATA))


@pytest.mark.parametrize("make", MAKERS)
def test_apply_plan_equals_function(make):
    plan = fd.suggest_plan(make(DATA), CFG)
    got = make(DATA).freshdata.apply_plan(plan, CFG)
    assert type(got) is type(fd.apply_plan(make(DATA), plan, CFG))
    pd.testing.assert_frame_equal(_as_pandas(got), _as_pandas(fd.apply_plan(make(DATA), plan, CFG)))


@pytest.mark.parametrize("make", MAKERS)
def test_apply_plan_returns_the_report_pair(make):
    plan = fd.suggest_plan(make(DATA), CFG)
    _, report = make(DATA).freshdata.apply_plan(plan, CFG, return_report=True)
    assert report == fd.apply_plan(make(DATA), plan, CFG, return_report=True)[1]


@pytest.mark.parametrize("make", MAKERS)
def test_clean_passes_overrides(make):
    got = make(DATA).freshdata.clean(strip_strings=False)
    pd.testing.assert_frame_equal(_as_pandas(got), _as_pandas(fd.clean(make(DATA), strip_strings=False)))


def test_lazyframe_apply_runs_no_collect(monkeypatch):
    lf = pl.LazyFrame(DATA)
    plan = fd.suggest_plan(lf, CFG)
    calls = []
    original = pl.LazyFrame.collect
    monkeypatch.setattr(pl.LazyFrame, "collect", lambda self, *a, **k: calls.append(1) or original(self, *a, **k))
    assert isinstance(lf.freshdata.apply_plan(plan, CFG), pl.LazyFrame)
    assert calls == []


def test_register_twice_gives_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        register()
        register()


def test_column_named_freshdata_is_still_reachable():
    df = pd.DataFrame({"freshdata": [1.0, None, 3.0]})
    assert df["freshdata"].tolist()[0] == 1.0
    assert df.freshdata.profile().column_count == 1
    # Documented in docs/api-reference.md: attribute access gives the namespace, not the column.
    assert type(df.freshdata).__name__ == "FreshNamespace"


def test_pandas_accessor_works_without_polars():
    code = (
        "import sys; sys.modules['polars'] = None\n"
        "import pandas as pd, freshdata\n"
        "out = pd.DataFrame({'A b': [1.0, None, 3.0]}).freshdata.clean(default_impute='auto')\n"
        "assert out['a_b'].tolist() == [1.0, 2.0, 3.0]\n"
    )
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run([sys.executable, "-c", code], check=True, env={"PYTHONPATH": str(src)})


def test_reload_then_register_gives_no_warning():
    import importlib

    import freshdata._core.namespaces as namespaces

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        importlib.reload(namespaces).register()
        importlib.reload(fd)


def test_import_after_a_module_purge_gives_no_warning():
    code = (
        "import sys, warnings\n"
        "import freshdata\n"
        "for name in [n for n in sys.modules if n.startswith('freshdata')]:\n"
        "    del sys.modules[name]\n"
        "warnings.simplefilter('error')\n"
        "import freshdata\n"
        "import pandas as pd\n"
        "assert pd.DataFrame({'a': [1.0]}).freshdata.profile().column_count == 1\n"
    )
    src = Path(__file__).resolve().parents[1] / "src"
    # Keep the parent environment: on Windows, Polars fails its CPU check in an empty one.
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "PYTHONPATH": str(src)})


@pytest.mark.parametrize("make", MAKERS)
def test_apply_plan_report_pair_has_the_cleaned_frame(make):
    plan = fd.suggest_plan(make(DATA), CFG)
    got, _ = make(DATA).freshdata.apply_plan(plan, CFG, return_report=True)
    want = fd.apply_plan(make(DATA), plan, CFG)
    assert type(got) is type(want)
    pd.testing.assert_frame_equal(_as_pandas(got), _as_pandas(want))


@pytest.mark.parametrize("make", MAKERS)
def test_apply_plan_passes_the_config(make):
    plan = fd.CleanPlan((fd.ActionRecord("bogus", "Signup Age", "no_such_action"),))
    with pytest.warns(UserWarning, match="Skipped"):
        make(DATA).freshdata.apply_plan(plan, fd.CleanConfig(strict_backend=False))


@pytest.mark.parametrize("make", MAKERS)
def test_clean_passes_the_config(make):
    pd.testing.assert_frame_equal(_as_pandas(make(DATA).freshdata.clean(CFG)), _as_pandas(fd.clean(make(DATA), CFG)))


@pytest.mark.parametrize("make", MAKERS)
def test_clean_returns_the_report_pair(make):
    _, report = make(DATA).freshdata.clean(CFG, return_report=True)
    assert report == fd.clean(make(DATA), CFG, return_report=True)[1]
