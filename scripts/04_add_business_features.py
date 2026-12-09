from pathlib import Path
import pandas as pd

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)
data = project / "data"
outputs = project / "outputs"

features = pd.read_csv(
    outputs / "merchant_month_volume_features.csv"
)

orders = pd.read_csv(
    data / "olist_orders_dataset.csv",
    usecols=["order_id", "customer_id", "order_purchase_timestamp"]
)

items = pd.read_csv(
    data / "olist_order_items_dataset.csv",
    usecols=["order_id", "seller_id", "product_id",
             "price", "freight_value"]
)

customers = pd.read_csv(
    data / "olist_customers_dataset.csv",
    usecols=["customer_id", "customer_unique_id"]
)

# Link each order to a customer identifier that can span purchases.
orders = orders.merge(
    customers,
    on="customer_id",
    how="left",
    validate="many_to_one"
)

purchased = pd.to_datetime(
    orders["order_purchase_timestamp"], errors="raise"
)
orders["purchase_month"] = purchased.dt.to_period("M").astype(str)
orders["purchase_day"] = purchased.dt.normalize()

# Each row remains an order item.
details = items.merge(
    orders,
    on="order_id",
    how="left",
    validate="many_to_one"
)

required = [
    "order_id", "seller_id", "product_id", "purchase_month",
    "purchase_day", "customer_unique_id", "price", "freight_value"
]

if details[required].isna().any().any():
    raise ValueError("Missing values found in required business fields.")

# Count distinct orders, customers, days, and products.
# Sum merchandise and freight at the item level.
business = (
    details.groupby(["seller_id", "purchase_month"])
    .agg(
        checked_order_count=("order_id", "nunique"),
        merchandise_value_brl=("price", "sum"),
        freight_value_brl=("freight_value", "sum"),
        unique_customers=("customer_unique_id", "nunique"),
        selling_days=("purchase_day", "nunique"),
        unique_products=("product_id", "nunique")
    )
    .reset_index()
)

features = features.merge(
    business,
    on=["seller_id", "purchase_month"],
    how="left",
    validate="one_to_one"
)

count_columns = [
    "checked_order_count", "unique_customers",
    "selling_days", "unique_products"
]
value_columns = ["merchandise_value_brl", "freight_value_brl"]

# Months without recorded orders have zero activity.
features[count_columns] = (
    features[count_columns].fillna(0).astype(int)
)
features[value_columns] = features[value_columns].fillna(0)

if features["checked_order_count"].ne(features["order_count"]).any():
    raise ValueError("Order counts do not match the merchant-month table.")

# Average merchandise value per merchant-order.
# Encode as zero when there are no orders in the month.
denominator = features["order_count"].where(
    features["order_count"] > 0
)
features["avg_merchandise_per_order_brl"] = (
    features["merchandise_value_brl"] / denominator
).fillna(0)

features = features.drop(columns="checked_order_count")

# Calendar features describe the month being forecast.
target_dates = pd.to_datetime(
    features["target_month"], format="%Y-%m"
)
features["target_calendar_month"] = target_dates.dt.month
features["target_calendar_year"] = target_dates.dt.year

output_file = outputs / "merchant_month_business_features.csv"
features.to_csv(output_file, index=False)

print("\nBUSINESS FEATURES ADDED")
print("Rows:", len(features))
print("Unique merchants:", features["seller_id"].nunique())
print("Order-count cross-check: PASSED")

print("\nSAMPLE MONTHS WITH ORDERS")
preview_columns = [
    "purchase_month", "order_count",
    "merchandise_value_brl", "avg_merchandise_per_order_brl",
    "freight_value_brl", "unique_customers",
    "selling_days", "unique_products"
]
print(
    features.loc[features["order_count"] > 0, preview_columns]
    .head(5)
    .to_string(index=False)
)

print("\nSaved to:", output_file)