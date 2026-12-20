"""Every script in examples/ must run on the current package."""

import pathlib
import subprocess
import sys

import pytest

EXAMPLES = pathlib.Path(__file__).resolve().parents[1] / "examples"
# Third-party import that a script needs. The test skips when it is missing.
NEEDS = {
    "03_normalization.py": "sklearn",
    "05_ml_pipeline.py": "sklearn",
    "09_pandera_recipe.py": "pandera",
    "10_pyjanitor_interop.py": "janitor",
    "11_great_expectations_recipe.py": "great_expectations",
    "lazy_check.py": "polars",
    "messy_real_world_csv.py": "polars",
}
# lazy_check.py writes a 5,000,000-row file by default. Give it a small row count.
ARGS = {"lazy_check.py": ["1000"]}


@pytest.mark.parametrize("script", sorted(p.name for p in EXAMPLES.glob("*.py")))
def test_example_runs(script, tmp_path):
    if script in NEEDS:
        pytest.importorskip(NEEDS[script])
    run = subprocess.run([sys.executable, str(EXAMPLES / script), *ARGS.get(script, [])], cwd=tmp_path,
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
