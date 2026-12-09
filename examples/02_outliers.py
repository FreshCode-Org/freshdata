"""Outlier detection and handling with freshdata.

By default freshdata leaves outliers unchanged. Set `default_outliers` to flag
them (adds a `<col>_outlier` column), drop the rows, or clip the values. Run:

    python examples/02_outliers.py
"""

import numpy as np
import pandas as pd

import freshdata as fd


def make_data(seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    amount = rng.normal(100, 20, 300)
    amount[:10] = rng.normal(1_000, 50, 10)  # 10 obvious outliers
    return pd.DataFrame({"amount": amount, "qty": rng.integers(1, 5, 300)})


def main() -> None:
    df = make_data()

    # Flag outliers, keep the rows
    flagged, report = fd.clean(df, default_outliers="flag", return_report=True)
    for action in report.actions:
        print(f"  {action.column}: {action.action} ({action.rows_affected} rows)")
    if "amount_outlier" in flagged.columns:
        print(f"\nFlagged {int(flagged['amount_outlier'].sum())} outliers in 'amount'")

    # Explicit removal instead of flagging
    removed = fd.clean(df, default_outliers="drop")
    print(f"Rows after default_outliers='drop': {len(removed)} (from {len(df)})")

    # Explicit clipping to the IQR fences
    capped = fd.clean(df, default_outliers="clip")
    print(f"amount max after default_outliers='clip': {capped['amount'].max():.1f} "
          f"(was {df['amount'].max():.1f})")


if __name__ == "__main__":
    main()
