from pathlib import Path
import pandas as pd

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)
outputs = project / "outputs"

monthly = pd.read_csv(outputs / "merchant_month_counts.csv")

monthly["purchase_month"] = pd.PeriodIndex(
    monthly["purchase_month"], freq="M"
)

monthly = monthly.sort_values(
    ["seller_id", "purchase_month"]
).reset_index(drop=True)

# Confirm there is only one row per merchant-month.
if monthly.duplicated(["seller_id", "purchase_month"]).any():
    raise ValueError("Duplicate merchant-month rows found.")

# Confirm each merchant's months are consecutive before using shift.
month_numbers = monthly["purchase_month"].astype("int64")
month_steps = month_numbers.groupby(monthly["seller_id"]).diff()

if month_steps.dropna().ne(1).any():
    raise ValueError("Missing months found within a merchant's history.")

# Features use only the current month and earlier months.
seller_counts = monthly.groupby("seller_id")["order_count"]

monthly["orders_previous_month"] = seller_counts.shift(1)

monthly["orders_trailing_3month_avg"] = seller_counts.transform(
    lambda counts: counts.rolling(window=3, min_periods=3).mean()
)

monthly["orders_change_from_previous_month"] = (
    monthly["order_count"] - monthly["orders_previous_month"]
)

# The following month's count is the outcome, never a predictor.
monthly["next_month_orders"] = seller_counts.shift(-1)
monthly["target_month"] = monthly["purchase_month"] + 1

# Retain rows with enough history and a known next-month outcome.
ready = monthly.dropna(
    subset=["orders_trailing_3month_avg", "next_month_orders"]
).copy()

ready["next_month_orders"] = ready["next_month_orders"].astype(int)

output_file = outputs / "merchant_month_volume_features.csv"
ready.to_csv(output_file, index=False)

print("\nVOLUME FEATURES AND FORECAST TARGET")
print("Eligible rows:", len(ready))
print("Unique merchants:", ready["seller_id"].nunique())
print("First predictor month:", ready["purchase_month"].min())
print("Last predictor month:", ready["purchase_month"].max())
print("First target month:", ready["target_month"].min())
print("Last target month:", ready["target_month"].max())

print("\nFIRST 10 ROWS")
print(ready.head(10).to_string(index=False))

print("\nSaved to:", output_file)