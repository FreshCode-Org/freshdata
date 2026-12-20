"""Hand-written cleaning vs freshdata on one messy orders table, pandas and Polars.

    python benchmarks/bench_messy_csv.py --rows 1000000

Each runner runs in its own subprocess, so peak RSS (ru_maxrss) is per runner.
The time covers the cleaning only, not the Parquet read. Lines of code count
the non-blank, non-comment lines of each runner's cleaning function.

All four runners do the same job: snake_case the names, strip strings, fill
numeric nulls with the median, clip numeric IQR outliers (1.5x), drop exact
duplicate rows, and leave order_id and churned alone. The pandas runners also
parse the "$1,234.50" amount strings. The Polars planner does not plan
parse_currency (README: Known differences), so the Polars runners keep amount
as a string. `--check` asserts that each hand-written runner gives the same
frame as its freshdata twin.
"""

from __future__ import annotations

import argparse
import inspect
import json
import pathlib
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import polars as pl

import freshdata as fd

CFG = fd.CleanConfig(
    id_columns=("order_id",), target_column="churned",
    default_impute="auto", default_outliers="clip", drop_duplicates=True,
)
NAMES = {"Order ID": "order_id", "Customer Email ": "customer_email", "Region": "region",
         "Amount": "amount", "Qty": "qty", "Discount %": "discount", "churned": "churned"}


def make_data(rows: int, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = rows - rows // 50  # 2% of rows are exact duplicates, appended below
    qty = rng.integers(1, 20, n).astype(float)
    qty[rng.random(n) < 0.05] = np.nan
    qty[rng.random(n) < 0.005] = 10_000  # keyed-in-wrong outliers
    amount = rng.gamma(2.0, 60.0, n).round(2)
    discount = rng.normal(10, 3, n).round(1)
    discount[rng.random(n) < 0.03] = np.nan
    pad = np.array(["", " ", "  "])
    region = np.array(["north", "south", "east", "west"])[rng.integers(0, 4, n)]
    df = pd.DataFrame({
        "Order ID": np.arange(n),
        "Customer Email ": [f"{p}user{i}@example.com{q}" for i, p, q in
                            zip(range(n), pad[rng.integers(0, 3, n)], pad[rng.integers(0, 3, n)], strict=True)],
        "Region": np.where(rng.random(n) < 0.04, None, np.char.add(region, pad[rng.integers(0, 3, n)])),
        "Amount": [f"${a:,.2f}" for a in amount],
        "Qty": qty,
        "Discount %": discount,
        "churned": rng.integers(0, 2, n),
    })
    return pd.concat([df, df.sample(rows - n, random_state=seed)], ignore_index=True)


# --- the four runners -------------------------------------------------------

def hand_pandas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=NAMES)
    for c in ["customer_email", "region", "amount"]:
        df[c] = df[c].map(lambda x: (x.strip() or None) if isinstance(x, str) else None)
    df["amount"] = df["amount"].str.replace(r"[^\d.-]", "", regex=True).astype("float64")
    df = df.drop_duplicates().reset_index(drop=True)
    for c in ["amount", "qty", "discount"]:
        df[c] = df[c].fillna(df[c].median())
        q1, q3 = np.percentile(df[c], [25, 75])
        df[c] = df[c].clip(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    return df


def freshdata_pandas(df: pd.DataFrame) -> pd.DataFrame:
    return fd.clean(df, CFG)


def hand_polars(lf: pl.LazyFrame) -> pl.DataFrame:
    lf = lf.rename(NAMES)
    num = ["qty", "discount"]
    fences = lf.select(
        [pl.col(c).fill_null(pl.col(c).median()).quantile(q, "linear").alias(f"{c}{q}")
         for c in num for q in (0.25, 0.75)]
    ).collect().row(0, named=True)
    exprs = [pl.col(c).str.strip_chars() for c in ["customer_email", "region", "amount"]]
    for c in num:
        q1, q3 = fences[f"{c}0.25"], fences[f"{c}0.75"]
        exprs.append(pl.col(c).fill_null(pl.col(c).median()).clip(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)))
    return lf.with_columns(exprs).unique(maintain_order=False).collect()


def freshdata_polars(lf: pl.LazyFrame) -> pl.DataFrame:
    return fd.apply_plan(lf, fd.suggest_plan(lf, CFG), CFG).collect()


RUNNERS = {"hand pandas": hand_pandas, "freshdata pandas": freshdata_pandas,
           "hand Polars": hand_polars, "freshdata Polars": freshdata_polars}


def loc(fn) -> int:
    body = inspect.getsource(fn).splitlines()[1:]
    return sum(1 for line in body if line.strip() and not line.strip().startswith("#"))


def run_one(name: str, path: str) -> dict:
    fn = RUNNERS[name]
    data = pd.read_parquet(path) if "pandas" in name else pl.scan_parquet(path)
    t = time.perf_counter()
    out = fn(data)
    secs = time.perf_counter() - t
    import resource  # Unix only: --check works on Windows, a timed run does not

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 1024**2 if sys.platform == "darwin" else rss / 1024
    return {"runner": name, "seconds": round(secs, 3), "peak_rss_mb": round(rss_mb, 1),
            "rows_out": len(out), "loc": loc(fn)}


def check(rows: int) -> None:
    df = make_data(rows)
    pd.testing.assert_frame_equal(hand_pandas(df), freshdata_pandas(df), check_dtype=False)
    lf = pl.from_pandas(df).lazy()
    a, b = hand_polars(lf), freshdata_polars(lf)
    assert a.sort(a.columns).equals(b.sort(b.columns))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=1_000_000)
    ap.add_argument("--repeat", type=int, default=3, help="runs per runner, the median is reported")
    ap.add_argument("--check", action="store_true", help="assert hand-written == freshdata, then exit")
    ap.add_argument("--one", nargs=2, metavar=("RUNNER", "PARQUET"), help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        print(json.dumps(run_one(*args.one)))
        return
    if args.check:
        check(args.rows)
        print(f"ok: hand-written and freshdata runners agree on {args.rows:,} rows")
        return
    with tempfile.TemporaryDirectory() as tmp:
        path = str(pathlib.Path(tmp) / "orders.parquet")
        make_data(args.rows).to_parquet(path)
        print(f"{args.rows:,} rows, seed 7, Python {sys.version.split()[0]}, "
              f"pandas {pd.__version__}, Polars {pl.__version__}, freshdata {fd.__version__}")
        print(f"{'runner':<18}{'seconds':>9}{'peak RSS MB':>13}{'rows out':>11}{'LOC':>5}")
        for name in RUNNERS:
            runs = [json.loads(subprocess.run(
                [sys.executable, __file__, "--one", name, path], capture_output=True, text=True, check=True,
            ).stdout) for _ in range(args.repeat)]
            r = sorted(runs, key=lambda r: r["seconds"])[len(runs) // 2]
            print(f"{name:<18}{r['seconds']:>9.2f}{r['peak_rss_mb']:>13.0f}{r['rows_out']:>11,}{r['loc']:>5}")
        print("LOC: freshdata runners also share the 4-line CleanConfig CFG at the top of this file.")


if __name__ == "__main__":
    main()
