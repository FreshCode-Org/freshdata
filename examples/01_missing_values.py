"""Smart, role-aware missing-value handling with freshdata.

With default_impute="auto", freshdata fills numeric columns with the median. It does not change identifier,
target, protected, or text columns. Run:

    python examples/01_missing_values.py
"""

import numpy as np
import pandas as pd

import freshdata as fd


def make_data(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = 200
    df = pd.DataFrame(
        {
            "customer_id": range(1, n + 1),          # id — never imputed
            "age": rng.normal(40, 12, n),            # low-missing numeric
            "income": rng.normal(60_000, 15_000, n), # medium-missing numeric
            "segment": rng.choice(["A", "B", "C"], n),
            "notes": rng.choice(["", "vip", "late payer"], n),  # free text
        }
    )
    # Inject missingness
    df.loc[rng.choice(n, 8, replace=False), "age"] = np.nan        # ~4%
    df.loc[rng.choice(n, 40, replace=False), "income"] = np.nan    # ~20%
    df.loc[rng.choice(n, 30, replace=False), "segment"] = np.nan   # ~15%
    return df


def main() -> None:
    df = make_data()
    print(f"Before: {df.isna().sum().sum()} missing cells\n")

    cleaned, report = fd.clean(
        df,
        id_columns=("customer_id",),
        default_impute="auto",  # opt in: the default leaves nulls in place
        rules={"notes": fd.ColumnRule(protected=True)},
        return_report=True,
    )

    for action in report.actions:
        print(f"  {action.column}: {action.action} ({action.rows_affected} rows)")
    print(f"\nAfter: {cleaned.isna().sum().sum()} missing cells (text column 'segment' only)")


if __name__ == "__main__":
    main()
