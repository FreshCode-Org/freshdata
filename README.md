# freshdata

**Review each cleaning step before it runs. Export the plan as plain Polars code.**

[![PyPI version](https://img.shields.io/pypi/v/freshdata-cleaner.svg)](https://pypi.org/project/freshdata-cleaner/) [![Python versions](https://img.shields.io/pypi/pyversions/freshdata-cleaner.svg)](https://pypi.org/project/freshdata-cleaner/) [![CI](https://github.com/FreshCode-Org/freshdata/actions/workflows/ci-verification-gates.yml/badge.svg?branch=main)](https://github.com/FreshCode-Org/freshdata/actions/workflows/ci-verification-gates.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/FreshCode-Org/freshdata/blob/main/LICENSE)

```bash
pip install freshdata-cleaner   # install name freshdata-cleaner, import name freshdata
```

```python
import pandas as pd
import freshdata as fd

df = pd.DataFrame({"Order ID": ["A-1", "A-2", "A-2"], "Total (USD)": [" $1,200.00", "$15.50", "$15.50"]})
plan = fd.suggest_plan(df, fd.CleanConfig(drop_duplicates=True))  # dry run: df is unchanged
print(plan.to_code())  # the same steps as a plain Polars function
```

On a messy CRM export, [`examples/messy_real_world_csv.py`](https://github.com/FreshCode-Org/freshdata/blob/main/examples/messy_real_world_csv.py) prints the plan before it changes anything:

```text
   column_names Total (USD)     normalize_name  total_usd
   strings      customer_email  strip_strings   
   dtypes       total_usd       parse_currency  target_dtype=float64
   duplicates   *               drop_duplicates 
   missing      total_usd       impute_median   30.975
   missing      qty             impute_median   2.0
   outliers     qty             flag_iqr        lower=0.0, upper=4.0
   order_id        protected id: no fill, no clip, no strip
   churned         protected target: never imputed
   order_date      stripped only: freshdata never guesses date formats
```

You read the plan, change the config if you disagree, and then apply it. Or you copy the generated Polars code into your pipeline and uninstall freshdata.

## The four calls

| Call | What it does |
| :--- | :--- |
| `fd.suggest_plan(df, config)` | Looks at a pandas `DataFrame` or Polars `LazyFrame` and returns a `CleanPlan`. It changes nothing. On a `LazyFrame` it runs one summary query. |
| `plan.diff(other_plan)` | Shows what a config change adds, removes or modifies, before you run it. |
| `plan.to_code()` | Returns the plan as Polars source with no freshdata import. Your exit door. |
| `fd.apply_plan(df, plan)` | Runs the plan. A `LazyFrame` in gives a `LazyFrame` out, built from Polars expressions. |

`fd.clean(df, config)` is `apply_plan(df, suggest_plan(df, config))` in one call.

## Before and after

The input of [`examples/messy_real_world_csv.py`](https://github.com/FreshCode-Org/freshdata/blob/main/examples/messy_real_world_csv.py): currency strings, three date formats, `N/A`, padded strings, an empty region, a mistyped quantity, a duplicate row, and a reused order ID.

```text
Order ID  Order Date Customer Email  Total (USD)   Qty  Region  churned
  A-1001  2024-01-05     ana@shop.io   $1,200.00   1.0  north         0
  A-1002  05/01/2024   BEN@SHOP.IO        $15.50   2.0   south        1
  A-1003 Jan 5, 2024    cara@shop.io         NaN   NaN    east        0
  A-1003 Jan 5, 2024    cara@shop.io         NaN   NaN    east        0
  A-1004  2024-01-07             NaN      $89.99   3.0                0
  A-1005  2024-01-08     dev@shop.io      $42.00 400.0    west        1
  A-1006  2024-01-09     eli@shop.io      $19.95   2.0   north        0
  A-1003  2024-01-11    cara@shop.io       $7.25   1.0    east        0
```

After `fd.apply_plan`:

```text
order_id  order_date customer_email  total_usd   qty region  churned  qty_outlier
  A-1001  2024-01-05    ana@shop.io   1200.000   1.0  north        0        False
  A-1002  05/01/2024    BEN@SHOP.IO     15.500   2.0  south        1        False
  A-1003 Jan 5, 2024   cara@shop.io     30.975   2.0   east        0        False
  A-1004  2024-01-07           None     89.990   3.0   None        0        False
  A-1005  2024-01-08    dev@shop.io     42.000 400.0   west        1         True
  A-1006  2024-01-09    eli@shop.io     19.950   2.0  north        0        False
  A-1003  2024-01-11   cara@shop.io      7.250   1.0   east        0        False
```

What it did not do, on purpose:

- The dates are still three formats. freshdata does not guess `05/01/2024`. Parse dates with a format you choose.
- `BEN@SHOP.IO` keeps its case. freshdata strips whitespace and does not rewrite values.
- `400` is flagged in `qty_outlier`, not overwritten. Clipping is opt-in.
- The second `A-1003` stays. It differs from the first, so it is not an exact duplicate.
- `N/A` became null in `pd.read_csv(..., na_values=["N/A"])`. Sentinel strings are the reader's job.

Nulls are filled only because the example sets `default_impute="auto"`. The default is `"preserve"`: freshdata does not invent values unless you ask.

## The plan as Polars code

`plan.to_code()` for the example above:

```text
import polars as pl


def clean(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Generated by freshdata 3.2.0 from a CleanPlan. No freshdata import needed."""
    return (
        lf
        # parse_currency: freshdata.apply_plan first checks that each value is a currency string
        # and skips the column if one is not. This code does not check. Non-numbers become null.
        .rename({'Order ID': 'order_id', 'Order Date': 'order_date', 'Customer Email ': 'customer_email', 'Total (USD)': 'total_usd', 'Qty': 'qty', 'Region': 'region'})
        .with_columns(
            pl.col('order_date').str.strip_chars().alias('order_date'),
            pl.col('customer_email').str.strip_chars().alias('customer_email'),
            pl.col('total_usd').str.strip_chars().cast(pl.String).str.replace_all(r"[^\d.-]", "").cast(pl.Float64, strict=False).fill_null(30.975).alias('total_usd'),
            pl.col('region').str.strip_chars().alias('region'),
            pl.col('qty').fill_null(2.0).alias('qty'),
            ((pl.col('qty').fill_null(2.0) < 0.0) | (pl.col('qty').fill_null(2.0) > 4.0)).fill_null(False).alias('qty_outlier'),
        )
        .unique(maintain_order=False)
    )
```

`tests/test_to_code.py` runs the generated code and checks that it gives the same frame as `fd.apply_plan` on a Polars frame, for plans made by both backends.

## Diff a config change before you run it

```python
import dataclasses

import polars as pl

lf = pl.LazyFrame({"Signup Age": [34, None, 29, 120, 41], "churned": [0, 1, 0, 0, 1]})
config = fd.CleanConfig(target_column="churned", default_impute="auto")
plan = fd.suggest_plan(lf, config)
clipped = fd.suggest_plan(lf, dataclasses.replace(config, default_outliers="clip"))

for action in plan.diff(clipped)["added"]:
    print(f"+ [{action.stage}] {action.column}: {action.action} {action.parameters}")
# + [outliers] signup_age: clip_iqr {'lower': 23.5, 'upper': 51.5}

cleaned = fd.apply_plan(lf, clipped)
assert isinstance(cleaned, pl.LazyFrame)  # still lazy
assert "PYTHON_UDF" not in cleaned.explain()  # no Python callbacks in the query
```

## Benchmark

[`benchmarks/bench_messy_csv.py`](https://github.com/FreshCode-Org/freshdata/blob/main/benchmarks/bench_messy_csv.py): 1,000,000 messy order rows (seed 7), the same job four ways. Each runner runs in its own process. The time is the median of 3 runs and covers cleaning only. `--check` asserts that each hand-written runner gives the same frame as freshdata on the same backend.

| Runner | Seconds | Peak RSS (MB) | Lines of cleaning code |
| :--- | ---: | ---: | ---: |
| Hand-written pandas | 1.48 | 857 | 10 |
| freshdata, pandas | 5.14 | 1004 | 1 + 4-line config |
| Hand-written Polars | 0.20 | 521 | 11 |
| freshdata, Polars `LazyFrame` | 0.20 | 523 | 1 + 4-line config |

Apple M2, 16 GB, Python 3.13.17, pandas 2.3.3, Polars 1.42.1, freshdata 3.2.0. Run it yourself: `python benchmarks/bench_messy_csv.py`.

Read it honestly: on Polars, freshdata costs nothing over hand-written code. On pandas it is about 3.5x slower than hand-written code, because the planner runs each step to compute the plan and `apply_plan` runs it again. If you clean large pandas frames in a hot loop, write the pandas yourself, or plan once and use `to_code()` with Polars.

## How it compares

| Tool | Best at | Where it beats freshdata | Where freshdata differs |
| :--- | :--- | :--- | :--- |
| Hand-written pandas / Polars | Anything | Full control. No new concept. Faster than freshdata on pandas. | A reviewable, diffable plan from a config. `to_code()` gives you the hand-written Polars back. |
| [Pandera](https://pandera.readthedocs.io) | Schema checks in code | Typed schemas, rich checks, fails bad batches. freshdata validates nothing. | Repairs data instead of rejecting it. Use both: Pandera after freshdata. |
| [Great Expectations](https://greatexpectations.io) | Data contracts, team reporting | Expectation suites, data docs, many data sources, alerting. | A library call, not a platform. No context, no stores. |
| [ydata-profiling](https://github.com/ydataai/ydata-profiling) | Exploratory HTML reports | Rich charts and correlations. freshdata's `fd.profile` is a small summary. | Produces a repair plan, not a report. |

## When not to use freshdata

- **You need validation or alerting.** freshdata repairs. It does not reject bad batches. Use Pandera or Great Expectations.
- **Your cleaning is domain logic.** Date formats, unit conversions, address or name rules: write them yourself. freshdata does the generic steps only (names, whitespace, currency, nulls, IQR outliers, exact duplicates).
- **You clean big pandas frames on a hot path.** See the benchmark: hand-written pandas is about 3.5x faster.
- **You need the same result on pandas and Polars.** The backends differ in the cases below.

## Known differences between pandas and Polars

The two backends give different results in these cases. `tests/test_known_differences.py` checks each row.

| Case | pandas | Polars |
| :--- | :--- | :--- |
| Currency strings such as `"$1,200"` | Plans `parse_currency` and gives `1200.0` | Keeps the string |
| Blank strings (`""`, `"  "`) | `strip_strings` turns them into nulls | `strip_strings` keeps `""` |
| Fill values and IQR fences | Computed after earlier steps such as `drop_nulls` and `drop_duplicates` | Computed on the input frame |
| Row order after `drop_duplicates` | Keeps the first row of each group, in order | No fixed order (`unique(maintain_order=False)`) |
| `clip_iqr` on an integer column | Clips to the fences in the plan and gives a float column | Clips to the fences rounded toward zero and keeps the integer type. A plan fence of `1.5` leaves the value `1` unchanged |
| Replaying a plan on new data | Uses the fill value stored in the plan | Computes the fill value again on the new data |
| `CleanReport` for a LazyFrame | Not applicable | `original_rows` and `cleaned_rows` are `0`, because freshdata does not run a query to count rows |
| A pandas-made plan with `parse_currency`, applied to a LazyFrame | Not applicable | `apply_plan` runs one query (`collect()`) to check that each value is a currency string. If one is not, it skips the column. A Polars-made plan has no `parse_currency` step, so it stays fully lazy |

If you need the same result on both backends, use the same backend for planning and applying, and check the plan before you apply it.

## More

<details>
<summary>Config, frame methods, the rest of the API, upgrading from 2.x</summary>

**Config.** `fd.CleanConfig` has 12 fields. The ones you will use: `id_columns` and `target_column` (never changed), `default_impute` (`"preserve"` by default), `default_outliers` (`"preserve"` by default), `drop_duplicates`, and `rules={"col": fd.ColumnRule(...)}` for one column. `strict_backend=True` (the default) makes `apply_plan` raise on a step the backend cannot run. With `False`, it warns and skips the step.

**Frame methods.** `import freshdata` adds a `freshdata` namespace to Polars and pandas frames: `lf.freshdata.suggest_plan(config)`, `df.freshdata.clean()`.

**The rest of the API.** `fd.profile` (read-only column summary), `fd.Cleaner` (one config, many frames), and the data classes `CleanPlan`, `ActionRecord`, `CleanReport`, `ProfileReport`, `ColumnProfile`. freshdata exports 12 names in total. Full reference: [freshcode-org.github.io/freshdata](https://freshcode-org.github.io/freshdata/api-reference/).

**Upgrading from 2.x.** 3.0 removed the 2.x modules (streaming, domain packs, semantic cleaning, and others). `pip install "freshdata-cleaner[migrate]"`, then `freshdata-migrate src/ --check --diff` previews a rewrite of 2.x calls (`clean_csv`, `fill_missing`, `compare_plans`) to the 3.x API. See [CHANGELOG.md](https://github.com/FreshCode-Org/freshdata/blob/main/CHANGELOG.md).

</details>

## Get help

- **Questions:** ask in [GitHub Discussions Q&A](https://github.com/FreshCode-Org/freshdata/discussions/categories/q-a).
- **Bugs:** [open an issue](https://github.com/FreshCode-Org/freshdata/issues/new/choose) with a minimal snippet and the `plan.to_dict()` output.
- **An ugly CSV that freshdata gets wrong:** send it as a [dirty dataset challenge](https://github.com/FreshCode-Org/freshdata/issues/new?template=dirty_dataset_challenge.yml). It becomes a test case.
- **Security reports:** use a [private advisory](https://github.com/FreshCode-Org/freshdata/security/advisories/new), not a public issue.

Contributing: see [CONTRIBUTING.md](https://github.com/FreshCode-Org/freshdata/blob/main/CONTRIBUTING.md). License: MIT.
