"""Each page that the docs site publishes must match the 3.x package."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import pytest

import freshdata as fd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SNIPPET = re.compile(r'^--8<-- "([^"]+)"$', re.MULTILINE)
FD_NAME = re.compile(r"\b(?:fd|freshdata)\.([A-Za-z_]\w*)")


def _published_pages() -> list[pathlib.Path]:
    pytest.importorskip("material")
    from mkdocs.config import load_config
    from mkdocs.structure.files import get_files

    cfg = load_config(str(ROOT / "mkdocs.yml"))
    return [pathlib.Path(f.abs_src_path) for f in get_files(cfg) if f.is_documentation_page() and not f.inclusion.is_excluded()]


def _text(page: pathlib.Path) -> str:
    # pymdownx.snippets resolves paths from the repository root.
    return SNIPPET.sub(lambda m: (ROOT / m.group(1)).read_text(encoding="utf-8"), page.read_text(encoding="utf-8"))


def test_published_pages_use_only_the_3x_api() -> None:
    allowed = set(fd.__all__) | {"__version__"}
    stale = {
        str(page.relative_to(ROOT)): sorted(set(FD_NAME.findall(_text(page))) - allowed)
        for page in _published_pages()
    }
    assert {page: names for page, names in stale.items() if names} == {}


def test_published_python_blocks_run(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("polars")
    failed = {}
    for page in _published_pages():
        text = _text(page)
        if "```python" not in text:
            continue
        expanded = tmp_path / page.name
        expanded.write_text(text, encoding="utf-8")
        run = subprocess.run([sys.executable, str(ROOT / "scripts/check_readme_blocks.py"), str(expanded)],
                             cwd=tmp_path, capture_output=True, text=True, check=False)
        if run.returncode:
            failed[str(page.relative_to(ROOT))] = run.stderr.strip().splitlines()[-1]
    assert failed == {}
