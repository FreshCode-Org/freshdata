"""Golden CleanPlan snapshots on three fixed datasets: small, messy, multi-GB Parquet.

These freeze planner and executor behavior. A refactor must not change them.
To accept an intended change, run with FRESHDATA_UPDATE_GOLDEN=1 and review the diff.

The multi-GB case is marked ``large``. It writes a deterministic ~2.4 GB Parquet file
(45 million rows, no random numbers) to FRESHDATA_LARGE_DIR or the pytest temp dir.
"""

from __future__ import annotations

import json
import os
import pathlib

import pandas as pd
import pytest

import freshdata as fd

pl = pytest.importorskip("polars")

GOLDEN = pathlib.Path(__file__).parent / "golden"
LARGE_ROWS = 45_000_000

SMALL = {  # the README quickstart frame
    "Customer ID": [1, 2, 3, 4, 5, 5],
    "Signup Age": [34, None, 29, 120, 41, 41],
    "Segment": [" retail", "b2b ", "retail", None, "b2b", "b2b"],
    "Invoice Total": [12.5, 9.0, 11.0, 10.5, 14.0, 14.0],
    "churned": [0, 1, 0, 0, 1, 1],
}
SMALL_CFG = fd.CleanConfig(
    id_columns=("customer_id",), target_column="churned", default_impute="auto",
    default_outliers="preserve", drop_duplicates=True,
    rules={"signup_age": fd.ColumnRule(impute="median", outliers="clip")},
)

MESSY = {
    "Order-ID": [101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 110, 111],
    " Unit Price ($)": ["$1,200.50", "$15", " $7.25 ", None, "$40", "$3", "$18", "$22", "$9", "$11", "$11", "$30"],
    "Qty": [1, 2, None, 4, 500, 3, 2, None, 1, 2, 2, 3],
    "Discount %": [0.0, 0.1, None, 0.05, 0.9, 0.0, None, 0.1, 0.0, 0.05, 0.05, 0.1],
    "Region": [" North", "south ", "", None, "  ", "East", "east", "North", "N/A", "West", "West", " West "],
    "Notes": [None, None, None, None, None, None, None, None, None, None, None, None],
    "Weight (kg)": [1.5, 2.5, 2.0, 1.0, 3.0, 2.5, 2.0, 1.5, 2.0, 2.5, 2.5, 99.0],
    "target": [1, 0, 1, None, 0, 1, 0, 1, 0, 1, 1, 0],
}
MESSY_CFG = fd.CleanConfig(
    target_column="target", default_impute="auto", default_outliers="clip", drop_duplicates=True,
    rules={"discount": fd.ColumnRule(impute="mean", outliers="flag"), "qty": fd.ColumnRule(impute="mode")},
)
LARGE_CFG = fd.CleanConfig(
    id_columns=("order_id",), target_column="churned", default_impute="auto", default_outliers="clip",
)


def _records(frame: pd.DataFrame) -> dict[str, list[object]]:
    """Frame as plain JSON values, rows sorted so a backend's row order does not matter."""
    frame = frame.sort_values(list(frame.columns), na_position="last", ignore_index=True)
    return {str(c): [None if pd.isna(v) else v for v in frame[c].astype(object)] for c in frame.columns}


def _check(name: str, actual: dict[str, object]) -> None:
    path = GOLDEN / f"{name}.json"
    # 12 significant digits: Polars versions differ in the last bit of a float mean.
    actual = json.loads(json.dumps(actual), parse_float=lambda s: float(f"{float(s):.12g}"))
    if os.environ.get("FRESHDATA_UPDATE_GOLDEN"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(actual, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    assert actual == json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name, data, cfg", [("small", SMALL, SMALL_CFG), ("messy", MESSY, MESSY_CFG)])
def test_golden_plan_and_frame(name: str, data: dict[str, list[object]], cfg: fd.CleanConfig) -> None:
    pdf, lf = pd.DataFrame(data), pl.LazyFrame(data)
    pd_plan, pl_plan = fd.suggest_plan(pdf, cfg), fd.suggest_plan(lf, cfg)
    _check(name, {
        "pandas": {"plan": pd_plan.to_dict(), "frame": _records(fd.apply_plan(pdf, pd_plan, cfg))},
        "polars": {"plan": pl_plan.to_dict(), "frame": _records(fd.apply_plan(lf, pl_plan, cfg).collect().to_pandas())},
    })


def make_large_parquet(path: pathlib.Path, rows: int = LARGE_ROWS) -> None:
    """Write the fixed multi-GB dataset. Every value is arithmetic on the row number."""
    i = pl.col("i")
    (
        pl.select(i=pl.int_range(rows)).lazy()
        .select(
            i.alias("Order ID"),
            pl.when(i % 99991 == 1).then(1e12).when(i % 97 != 0).then((i * 2654435761 % 4294967296) / 1000.0).alias("Amount"),
            pl.when(i % 1013 != 0).then((i * 40503 % 1000003) / 7.0).alias("Score"),
            (i * 31 % 50).alias("Qty"),
            pl.when(i % 211 != 0).then(pl.format("  ref-{}-{}  ", i, i * 7 % 1000003)).alias("Note"),
            (i % 2).alias("churned"),
        )
        .sink_parquet(path, compression="uncompressed")
    )


@pytest.mark.large
def test_golden_plan_multi_gb_parquet(tmp_path: pathlib.Path) -> None:
    path = pathlib.Path(os.environ.get("FRESHDATA_LARGE_DIR", tmp_path)) / f"freshdata_large_{LARGE_ROWS}.parquet"
    if not path.exists():
        make_large_parquet(path)
    assert path.stat().st_size > 2 * 1024**3

    lf = pl.scan_parquet(path)
    plan = fd.suggest_plan(lf, LARGE_CFG)
    cleaned = fd.apply_plan(lf, plan, LARGE_CFG)
    assert isinstance(cleaned, pl.LazyFrame)
    assert "PYTHON" not in cleaned.explain()

    numeric = ("order_id", "amount", "score", "qty", "churned")
    digest = cleaned.select(
        pl.len().alias("rows"),
        *(f(pl.col(c)).alias(f"{c}.{n}") for c in numeric
          for n, f in (("nulls", pl.Expr.null_count), ("min", pl.Expr.min), ("max", pl.Expr.max))),
        pl.col("note").null_count().alias("note.nulls"),
        pl.col("note").str.len_bytes().max().alias("note.max_len"),
    ).collect(engine="streaming").row(0, named=True)
    _check("large", {"polars": {"plan": plan.to_dict(), "digest": digest}})
