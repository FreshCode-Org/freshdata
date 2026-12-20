"""The README shows real output of examples/messy_real_world_csv.py, not a hand-made picture."""

import pathlib
import re
import subprocess
import sys

import pytest

pytest.importorskip("polars")

ROOT = pathlib.Path(__file__).resolve().parents[1]
NULLS = {"None", "NaN", "<NA>", "nan"}


def _norm(line: str) -> tuple[str, ...]:
    # pandas versions print nulls in string columns differently (None in 2.x, NaN in 3.x),
    # and that changes column widths. Compare the cells, not the spacing.
    return tuple("null" if cell in NULLS else cell for cell in line.split())


def test_readme_text_blocks_are_example_output():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```text\n(.*?)^```", readme, re.DOTALL | re.MULTILINE)
    out = subprocess.run([sys.executable, str(ROOT / "examples" / "messy_real_world_csv.py")],
                         capture_output=True, text=True, check=True).stdout
    lines = {_norm(line) for line in out.splitlines()}
    assert len(blocks) == 4
    for block in blocks:
        for line in block.splitlines():
            assert _norm(line) in lines, f"README line is not in the example output: {line!r}"
