"""A new user must find where to ask a question, and the help text must name real APIs."""

import pathlib
import re

import freshdata as fd

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = "https://github.com/FreshCode-Org/freshdata"


def test_readme_links_to_question_and_bug_channels() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"]({REPO}/discussions/categories/q-a)" in readme
    assert f"]({REPO}/issues/new/choose)" in readme


def test_help_text_names_only_public_api() -> None:
    files = [ROOT / "SUPPORT.md", *(ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.yml")]
    for path in files:
        text = path.read_text(encoding="utf-8")
        for name in re.findall(r"\bfd\.(\w+)", text):
            assert name in fd.__all__, (
                f"{path.name} names fd.{name}, which freshdata does not export"
            )
        assert "report.summary()" not in text, (
            f"{path.name} names CleanReport.summary(), which does not exist"
        )
