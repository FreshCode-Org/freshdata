"""The tree on main must be releasable by .github/workflows/release.yml.

These checks run the workflow's own scripts offline, so a release breaks here
first and not in the middle of the tag-triggered pipeline.
"""

import os
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
RELEASE = ROOT / ".github" / "workflows" / "release.yml"


def _version() -> str:
    # A regex, not tomllib, because Python 3.10 has no tomllib.
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "([^"]+)"', pyproject, re.MULTILINE).group(1)


def _run_block(step_name: str) -> str:
    """Return the dedented ``run: |`` script of the release.yml step with this name."""
    lines = RELEASE.read_text(encoding="utf-8").splitlines()
    start = lines.index(next(line for line in lines if line.strip() == f"- name: {step_name}"))
    run = next(i for i in range(start, len(lines)) if lines[i].strip() == "run: |")
    body: list[str] = []
    indent = len(lines[run + 1]) - len(lines[run + 1].lstrip())
    for line in lines[run + 1 :]:
        if line.strip() and len(line) - len(line.lstrip()) < indent:
            break
        body.append(line[indent:])
    return "\n".join(body)


def _as_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def test_version_is_newer_than_every_released_version() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    released = re.findall(r"^## \[(\d+\.\d+\.\d+)\] - \d{4}-\d{2}-\d{2}", changelog, re.MULTILINE)
    # The section for the version under release gets its date before the tag. Compare only with older entries.
    released = [v for v in released if v != _version()]
    assert released, "CHANGELOG.md lists no released versions"
    assert _as_tuple(_version()) > max(map(_as_tuple, released))


def test_changelog_has_a_section_for_the_version() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{_version()}]" in changelog


@pytest.mark.skipif(sys.platform == "win32", reason="the release job runs bash")
@pytest.mark.skipif(sys.version_info < (3, 11), reason="the release job uses tomllib (3.11+)")
def test_resolve_step_reads_the_version() -> None:
    script = _run_block("Resolve and cross-validate version, tag, and PyPI state")
    # Keep the version-reading part; the rest needs git tags, PyPI, and GitHub context.
    head = script.split('VERSION="$PKG"')[0] + 'VERSION="$PKG"\necho "resolved=$VERSION"\n'
    head = re.sub(r"\$\{\{[^}]*\}\}", "ci-expression", head)
    # The job calls `python`. Point it at this interpreter.
    env = {
        **os.environ,
        "PATH": f"{pathlib.Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
    }
    result = subprocess.run(["bash", "-c", head], cwd=ROOT, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert f"resolved={_version()}" in result.stdout


def test_smoke_script_runs_against_the_installed_package() -> None:
    script = _run_block("Install the built wheel and import it")
    smoke = script.split("<<'PY'\n", 1)[1].split("\nPY", 1)[0]
    env = {**os.environ, "EXPECTED_VERSION": _version()}
    result = subprocess.run([sys.executable, "-c", smoke], capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert "smoke ok" in result.stdout


def test_release_pytest_markers_are_registered(pytestconfig: pytest.Config) -> None:
    # pytest runs with --strict-markers, so `-m` with an unknown marker stops the run.
    expr = re.search(r'pytest -m "([^"]+)"', RELEASE.read_text(encoding="utf-8")).group(1)
    used = set(re.findall(r"\w+", expr)) - {"not", "and", "or"}
    registered = {line.split(":")[0].strip() for line in pytestconfig.getini("markers")}
    assert used <= registered, f"release.yml selects unregistered markers: {used - registered}"
