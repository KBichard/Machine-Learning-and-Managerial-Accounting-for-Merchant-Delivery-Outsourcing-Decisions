from pathlib import Path
import pandas as pd

# Project folders
project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)
data = project / "data"
outputs = project / "outputs"
outputs.mkdir(exist_ok=True)

# Load orders and items
orders = pd.read_csv(data / "olist_orders_dataset.csv")
items = pd.read_csv(data / "olist_order_items_dataset.csv")

orders["purchase_month"] = pd.to_datetime(
    orders["order_purchase_timestamp"],
    errors="raise"
).dt.to_period("M")

# Check the identifiers needed for matching.
if orders[["order_id", "purchase_month"]].isna().any().any():
    raise ValueError("An order ID or purchase month is missing.")

if items[["order_id", "seller_id"]].isna().any().any():
    raise ValueError("An item is missing its order or seller ID.")

# Count each order once per seller, regardless of item quantity.
seller_orders = items[["order_id", "seller_id"]].drop_duplicates()

seller_orders = seller_orders.merge(
    orders[["order_id", "purchase_month"]],
    on="order_id",
    how="left",
    validate="many_to_one"
)

if seller_orders["purchase_month"].isna().any():
    raise ValueError("Some seller-order records did not match an order.")

# Working analysis period; retain all order statuses.
start = pd.Period("2017-02", freq="M")
end = pd.Period("2018-07", freq="M")

history = seller_orders[
    seller_orders["purchase_month"] <= end
].copy()

first_seen = (
    history.groupby("seller_id")["purchase_month"]
    .min()
    .rename("first_observed_month")
    .reset_index()
)

# Observed monthly order counts
selected = history[
    history["purchase_month"].between(start, end)
]

counts = (
    selected.groupby(["seller_id", "purchase_month"])["order_id"]
    .nunique()
    .rename("order_count")
    .reset_index()
)

# Include months with zero recorded orders after first appearance.
grid = pd.MultiIndex.from_product(
    [
        first_seen["seller_id"],
        pd.period_range(start, end, freq="M")
    ],
    names=["seller_id", "purchase_month"]
).to_frame(index=False)

grid = grid.merge(
    first_seen,
    on="seller_id",
    validate="many_to_one"
)

grid = grid[
    grid["purchase_month"] >= grid["first_observed_month"]
].copy()

monthly = grid.merge(
    counts,
    on=["seller_id", "purchase_month"],
    how="left",
    validate="one_to_one"
)

monthly["order_count"] = monthly["order_count"].fillna(0).astype(int)
monthly = monthly.sort_values(
    ["seller_id", "purchase_month"]
).reset_index(drop=True)

# Save and display results
output_file = outputs / "merchant_month_counts.csv"
monthly.to_csv(output_file, index=False)

print("\nMERCHANT-MONTH TABLE")
print("Seller-month rows:", len(monthly))
print("Unique sellers:", monthly["seller_id"].nunique())
print("First month:", monthly["purchase_month"].min())
print("Last month:", monthly["purchase_month"].max())
print("Zero-order months:", monthly["order_count"].eq(0).sum())

print("\nFIRST 12 ROWS")
print(monthly.head(12).to_string(index=False))
print("\nSaved to:", output_file)