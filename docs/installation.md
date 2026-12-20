---
title: Installation
description: How to install freshdata 3.x for pandas or Polars.
keywords: install freshdata, pip install freshdata-cleaner, polars data cleaning
---

# Installation

freshdata needs Python 3.10 or later. It installs pandas (2.0 or later), Polars
(1.0 or later) and NumPy.

```bash
pip install freshdata-cleaner
```

The older line `pip install "freshdata-cleaner[polars]"` still works and installs
the same packages. It does not install PyArrow. freshdata does not use PyArrow.
If your code calls `to_pandas()` on a Polars frame, install `pyarrow` yourself.

## Check the install

```python
import freshdata as fd
import pandas as pd

print(fd.__version__)
plan = fd.suggest_plan(pd.DataFrame({"Age": [30.0, None, 41.0]}))
print([a.action for a in plan.actions])
# ['normalize_name']  (nulls stay: pass default_impute="auto" to plan a median fill)
```

## Upgrade from 2.x

3.x removes most of the 2.x API. The `migrate` extra installs `freshdata-migrate`,
which rewrites 2.x calls in your code. Read the
[CHANGELOG](https://github.com/FreshCode-Org/freshdata/blob/main/CHANGELOG.md)
for the full list of changes.

```bash
pip install "freshdata-cleaner[migrate]"
freshdata-migrate src/ tests/ --check --diff  # show the diff, change no file
freshdata-migrate src/ tests/                 # change the files
```
