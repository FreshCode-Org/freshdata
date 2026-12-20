# Contributing to freshdata

The most useful contribution is an ugly dataset that freshdata gets wrong, turned into a test.
You need no knowledge of the internals. It takes three steps.

## 1. Reproduce it in a few rows

Cut your data down to the smallest frame that still shows the problem. Remove anything private.

```python
import pandas as pd
import freshdata as fd

df = pd.DataFrame({"Price": ["$1,200", "N/A", "$15.50"]})
print(fd.suggest_plan(df).to_dict())
```

If you cannot write code for it, open a
[dirty dataset challenge](https://github.com/FreshCode-Org/freshdata/issues/new?template=dirty_dataset_challenge.yml)
with the rows and what you expected. Someone else can do steps 2 and 3.

## 2. Write a test that says what should happen

Add a function to `tests/test_stages.py` (one cleaning step) or `tests/test_core_api.py`
(the whole `fd.clean` result). Name it after the data, not the fix:

```python
def test_currency_column_with_one_na_string_is_still_parsed():
    df = pd.DataFrame({"price": ["$1,200", "N/A", "$15.50"]})
    out = fd.clean(df)
    assert out["price"].tolist()[0] == 1200.0
```

Also test the case where the step must not fire. A cleaner that changes too much is worse
than one that changes too little.

If the test fails today and you do not know how to fix it, open the PR anyway. Mark the test
`@pytest.mark.xfail(reason="#<issue>", strict=True)`. A failing test with a clear name is a
complete contribution.

## 3. Run the checks and open a PR

```bash
git clone https://github.com/FreshCode-Org/freshdata && cd freshdata
uv sync --extra dev          # or: python -m venv .venv && pip install -e ".[dev]"
uv run pytest -m "not online and not large"
uv run ruff check src tests
uv run mypy src
```

A single-file run fails the 90% coverage gate on its own. Add `--no-cov` while you iterate.
If you change behavior a user can see, add a line under `Unreleased` in `CHANGELOG.md`.

## Rules for changes to the cleaning code

- **Do not invent values by default.** A step that fills, clips or drops data is opt-in.
- **Every change is an action in the plan.** If `fd.apply_plan` does it, `fd.suggest_plan` shows it first.
- **Both backends.** A new step needs a Polars expression and a pandas path. If they differ, add a row to
  "Known differences" in the README. `tests/test_known_differences.py` checks each row.
- **No Python per row.** No `apply`, `map_elements` or loops over rows in the Polars path.

[ARCHITECTURE.md](ARCHITECTURE.md) maps `src/freshdata`. Questions go to
[Discussions](https://github.com/FreshCode-Org/freshdata/discussions).
By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).
