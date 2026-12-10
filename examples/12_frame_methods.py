"""Call freshdata as a method on a frame.

`import freshdata` adds a `fresh` namespace to Polars and pandas frames.
Each method calls the function of the same name. Run:

    python examples/12_frame_methods.py
"""

import pandas as pd
import polars as pl

import freshdata as fd

DATA = {
    "Signup Age": [34.0, None, 29.0, 120.0, 41.0, 38.0],
    "Segment": [" retail", "b2b ", "retail", None, "b2b", "retail"],
}


def main() -> None:
    config = fd.CleanConfig(default_outliers="clip")

    lf = pl.LazyFrame(DATA)
    plan = lf.fresh.suggest_plan(config)
    for action in plan.actions:
        print(f"[{action.stage}] {action.column}: {action.action} {action.parameters}")
    cleaned = lf.fresh.apply_plan(plan, config)
    assert isinstance(cleaned, pl.LazyFrame)  # still lazy
    print(cleaned.collect())

    df = pd.DataFrame(DATA)
    print(df.fresh.clean(config))


if __name__ == "__main__":
    main()
