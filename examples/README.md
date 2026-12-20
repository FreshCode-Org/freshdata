# freshdata examples

Each script makes its own data and runs on freshdata 3.x.

```bash
pip install freshdata-cleaner
python examples/01_missing_values.py
```

`tests/test_examples_run.py` runs every script in this directory.

## Scripts that need only freshdata

| Script | What it shows |
|---|---|
| [`messy_real_world_csv.py`](messy_real_world_csv.py) | Start here. A messy CRM export: the dry-run plan, what is left alone, before/after, and the plan as plain Polars code. Needs `polars`. |
| [`01_missing_values.py`](01_missing_values.py) | Median imputation for numeric columns. Identifier and protected columns stay unchanged. |
| [`02_outliers.py`](02_outliers.py) | The three outlier modes of `default_outliers`: `flag`, `drop` and `clip`. |
| [`06_large_dataset.py`](06_large_dataset.py) | The time to clean a 100,000-row frame and drop its duplicate rows. |
| [`07_pandas_integration.py`](07_pandas_integration.py) | `fd.clean` as one step in a pandas workflow. The input frame stays unchanged. |
| [`08_csv_automation.py`](08_csv_automation.py) | A `Cleaner` that cleans a folder of CSV files and writes one JSON report for each file. |
| [`12_frame_methods.py`](12_frame_methods.py) | The `freshdata` namespace: `lf.freshdata.suggest_plan()` and `df.freshdata.clean()` on Polars and pandas frames. |
| [`lazy_check.py`](lazy_check.py) | `suggest_plan` and `apply_plan` on a Polars `LazyFrame`. The result stays lazy. |

## Scripts that need one more package

Install the package in the second column before you run the script.

| Script | Install | What it shows |
|---|---|---|
| [`03_normalization.py`](03_normalization.py) | `pip install scikit-learn` | Clean a frame, then scale the numeric columns with `StandardScaler`. |
| [`05_ml_pipeline.py`](05_ml_pipeline.py) | `pip install scikit-learn` | Clean, encode, split and train. The target column stays unchanged. |
| [`09_pandera_recipe.py`](09_pandera_recipe.py) | `pip install pandera` | Validate with pandera, clean with freshdata, repair the remaining columns, validate again. |
| [`10_pyjanitor_interop.py`](10_pyjanitor_interop.py) | `pip install pyjanitor` | pyjanitor and freshdata in one pandas workflow, in each order. |
| [`11_great_expectations_recipe.py`](11_great_expectations_recipe.py) | `pip install great-expectations` | Clean with freshdata, then validate with a Great Expectations checkpoint. |

## Data

[`data/messy_customers.csv`](data/messy_customers.csv) is a small messy CSV file for your own tests.
