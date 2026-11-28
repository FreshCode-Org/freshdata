"""The launch posts link examples/lazy_check.py. It must run on the current package."""

import pathlib
import subprocess
import sys

import pytest

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "examples" / "lazy_check.py"


def test_lazy_check_example_runs(tmp_path):
    pytest.importorskip("polars")
    run = subprocess.run([sys.executable, str(SCRIPT), "1000"], cwd=tmp_path,
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert "1,000 rows" in run.stdout
    assert "-> returns LazyFrame" in run.stdout
