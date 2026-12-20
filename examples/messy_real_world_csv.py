"""A messy CRM export, cleaned with a plan you read first.

    python examples/messy_real_world_csv.py

No downloads, no API keys. It prints the dry-run plan, the columns freshdata
left alone, the before/after table, and the plan as plain Polars code.
"""

import io

import pandas as pd
import polars as pl

import freshdata as fd

RAW = """\
Order ID,Order Date,Customer Email ,Total (USD),Qty,Region,churned
A-1001,2024-01-05,  ana@shop.io,"$1,200.00",1, north ,0
A-1002,05/01/2024,BEN@SHOP.IO  , $15.50,2,south,1
A-1003,"Jan 5, 2024",cara@shop.io,N/A,,east,0
A-1003,"Jan 5, 2024",cara@shop.io,N/A,,east,0
A-1004,2024-01-07,,$89.99,3,  ,0
A-1005,2024-01-08,dev@shop.io,$42.00,400,west,1
A-1006,2024-01-09,eli@shop.io,$19.95,2,north,0
A-1003,2024-01-11,cara@shop.io,$7.25,1,east,0
"""

# Sentinels belong to the reader, not the cleaner: na_values turns "N/A" into a real null.
df = pd.read_csv(io.StringIO(RAW), na_values=["N/A"])

config = fd.CleanConfig(
    id_columns=("order_id",),
    target_column="churned",
    default_impute="auto",  # opt in: median-fill numeric nulls
    drop_duplicates=True,
    rules={"qty": fd.ColumnRule(outliers="flag")},  # flag, never overwrite
)

plan = fd.suggest_plan(df, config)
print("1. Dry-run plan (nothing has changed yet)\n")
for a in plan.actions:
    detail = a.parameters.get("to") or a.parameters.get("value") or ", ".join(f"{k}={v}" for k, v in a.parameters.items())
    print(f"   {a.stage:<13}{a.column:<16}{a.action:<16}{detail}")

print("\n2. Left alone on purpose\n")
print("   order_id        protected id: no fill, no clip, no strip")
print("   churned         protected target: never imputed")
print("   order_date      stripped only: freshdata never guesses date formats")
print("   A-1003 (row 8)  same key, different values: not an exact duplicate, so it stays.")

cleaned = fd.apply_plan(df, plan, config)
print("\n3. Before\n")
print(df.to_string(index=False))
print("\n   After\n")
print(cleaned.to_string(index=False))

print("\n4. The same plan as plain Polars code (no freshdata import)\n")
code = plan.to_code()
print(code)

scope: dict = {}
exec(code, scope)
ejected = scope["clean"](pl.read_csv(io.StringIO(RAW), null_values=["N/A"]).lazy()).collect()
assert ejected.height == len(cleaned)
