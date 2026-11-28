"""5-minute check: does freshdata keep a Polars LazyFrame lazy?

    pip install "freshdata-cleaner[polars]"   # 3.0.0 or later
    python lazy_check.py            # 5,000,000 rows
    python lazy_check.py 50000000   # needs about 3 GB of RAM. apply_plan stays under 1 ms

It writes a 5M-row Parquet file, plans and applies a cleaning pass on a
scan of it, and times each step. If apply_plan reads the data, its time
grows with the file. If it stays lazy, it takes milliseconds and the work
happens in your own .collect().
"""

import pathlib
import sys
import tempfile
import time

import polars as pl

import freshdata as fd

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5_000_000
N -= N % 5  # the sample columns repeat a 5-row pattern
path = pathlib.Path(tempfile.mkdtemp()) / "events.parquet"
pl.DataFrame(
    {
        "Customer ID": pl.int_range(N, eager=True),
        "Signup Age": [34.0, None, 29.0, 120.0, 41.0] * (N // 5),
        "Segment": [" retail", "b2b ", "retail", None, "b2b"] * (N // 5),
    }
).write_parquet(path)

lf = pl.scan_parquet(path)

t0 = time.perf_counter()
plan = fd.suggest_plan(lf)  # one 1-row aggregate query for medians and IQR fences
t1 = time.perf_counter()
cleaned = fd.apply_plan(lf, plan)  # builds expressions only
t2 = time.perf_counter()
df = cleaned.collect()  # the only full read of the data
t3 = time.perf_counter()

print(f"freshdata {fd.__version__}, polars {pl.__version__}, {N:,} rows")
for action in plan.actions:
    print(f"  plan: [{action.stage}] {action.column}: {action.action} {action.parameters}")
print(f"suggest_plan: {(t1 - t0) * 1000:8.1f} ms")
print(f"apply_plan:   {(t2 - t1) * 1000:8.1f} ms  -> returns {type(cleaned).__name__}")
print(f"collect:      {(t3 - t2) * 1000:8.1f} ms  -> {df.shape}")
print("\nThe query that apply_plan built (one Polars plan, still unexecuted at apply time):")
print(cleaned.explain())
assert isinstance(cleaned, pl.LazyFrame)
