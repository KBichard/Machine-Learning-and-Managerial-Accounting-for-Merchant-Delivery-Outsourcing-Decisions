from pathlib import Path
import pandas as pd

# Your data folder
data_folder = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone\data"
)

# Read the orders CSV
orders_file = data_folder / "olist_orders_dataset.csv"

if not orders_file.is_file():
    raise FileNotFoundError(f"Cannot find the CSV file: {orders_file}")

orders = pd.read_csv(orders_file)

# Convert purchase dates
purchase_dates = pd.to_datetime(
    orders["order_purchase_timestamp"],
    errors="coerce"
)

orders["order_purchase_timestamp"] = purchase_dates

# Basic dataset information
print("\nDATASET SIZE")
print("Total rows:", len(orders))
print("Unique orders:", orders["order_id"].nunique())
print("Duplicate order IDs:", orders["order_id"].duplicated().sum())

# Date range
print("\nPURCHASE DATE RANGE")
print("Earliest purchase:", purchase_dates.min())
print("Latest purchase:", purchase_dates.max())
print("Missing or invalid purchase dates:", purchase_dates.isna().sum())

# Missing values
print("\nMISSING VALUES BY COLUMN")
print(orders.isna().sum().to_string())

# Order statuses
print("\nORDER STATUSES")
print(orders["order_status"].value_counts(dropna=False).to_string())

# Monthly order counts across all statuses
orders["purchase_month"] = purchase_dates.dt.to_period("M")

monthly_orders = orders.groupby("purchase_month")["order_id"].nunique()

print("\nORDERS BY MONTH - ALL STATUSES")
print(monthly_orders.sort_index().to_string())