---
title: Installation
description: How to install freshdata 3.x for pandas or Polars.
keywords: install freshdata, pip install freshdata-cleaner, polars data cleaning
---

# Installation

freshdata needs Python 3.10 or later. It installs pandas (2.0 or later) and NumPy.

## pandas only

```bash
pip install freshdata-cleaner
```

## pandas and Polars

The Polars backend needs the `polars` extra. It installs Polars and PyArrow.

```bash
pip install "freshdata-cleaner[polars]"
```

## Check the install

```python
import freshdata as fd
import pandas as pd

print(fd.__version__)
plan = fd.suggest_plan(pd.DataFrame({"Age": [30.0, None, 41.0]}))
print([a.action for a in plan.actions])
# ['normalize_name', 'impute_median']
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
