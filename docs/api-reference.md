---
title: API reference
description: >-
  freshdata 3.x API reference: suggest_plan, apply_plan, clean, profile,
  Cleaner, CleanConfig, ColumnRule, CleanPlan, and reports.
keywords: freshdata api, fd.suggest_plan, fd.apply_plan, CleanConfig, ColumnRule
---

# API reference

Auto-generated from the source docstrings. freshdata 3.x exports exactly these
12 names (`import freshdata as fd`). Each function takes a pandas DataFrame, a
Polars DataFrame, or a Polars LazyFrame.

## Plan and apply

::: freshdata.suggest_plan

::: freshdata.apply_plan

::: freshdata.clean

::: freshdata.profile

::: freshdata.Cleaner

## Frame methods

After `import freshdata`, a `polars.LazyFrame`, a `polars.DataFrame`, and a
`pandas.DataFrame` each have a `freshdata` namespace. Each method calls the function
of the same name with the frame as the first argument.

| Method | Calls |
| :--- | :--- |
| `frame.freshdata.profile()` | `fd.profile(frame)` |
| `frame.freshdata.suggest_plan(config=None)` | `fd.suggest_plan(frame, config)` |
| `frame.freshdata.apply_plan(plan, config=None, return_report=False)` | `fd.apply_plan(frame, plan, config, return_report=...)` |
| `frame.freshdata.clean(config=None, return_report=False, **overrides)` | `fd.clean(frame, config, return_report=..., **overrides)` |

A type checker does not see `frame.freshdata`, because pandas and Polars add the
attribute at run time.

If a pandas frame has a column named `freshdata`, then after `import freshdata` the
attribute `df.freshdata` is the namespace, not the column. Read and write that column
with `df["freshdata"]`. The assignment `df.freshdata = values` does not change the column,
and pandas gives no warning.

## Configuration

::: freshdata.CleanConfig

::: freshdata.ColumnRule

## Plans and reports

::: freshdata.CleanPlan

::: freshdata.ActionRecord

::: freshdata.CleanReport

::: freshdata.ProfileReport

::: freshdata.ColumnProfile
