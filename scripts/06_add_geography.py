from pathlib import Path
import numpy as np
import pandas as pd

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)
data = project / "data"
outputs = project / "outputs"

features = pd.read_csv(
    outputs / "merchant_month_business_features.csv"
)
keys = ["seller_id", "purchase_month"]

geo = pd.read_csv(
    data / "olist_geolocation_dataset.csv",
    dtype={"geolocation_zip_code_prefix": "string"}
)
sellers = pd.read_csv(
    data / "olist_sellers_dataset.csv",
    dtype={"seller_zip_code_prefix": "string"}
)
customers = pd.read_csv(
    data / "olist_customers_dataset.csv",
    dtype={"customer_zip_code_prefix": "string"}
)
orders = pd.read_csv(
    data / "olist_orders_dataset.csv",
    usecols=["order_id", "customer_id", "order_purchase_timestamp"]
)
items = pd.read_csv(
    data / "olist_order_items_dataset.csv",
    usecols=["order_id", "seller_id"]
)

for frame, column in [
    (geo, "geolocation_zip_code_prefix"),
    (sellers, "seller_zip_code_prefix"),
    (customers, "customer_zip_code_prefix"),
]:
    frame[column] = frame[column].str.strip().str.zfill(5)

# Broad plausibility screen, not an exact national boundary.
plausible = (
    geo["geolocation_lat"].between(-35, 6)
    & geo["geolocation_lng"].between(-75, -30)
)
print("\nCoordinate rows excluded by screening:", (~plausible).sum())

# Remove repeated coordinate pairs before finding ZIP-level medians.
lookup = (
    geo.loc[
        plausible,
        ["geolocation_zip_code_prefix",
         "geolocation_lat", "geolocation_lng"]
    ]
    .drop_duplicates()
    .groupby("geolocation_zip_code_prefix", as_index=False)
    .agg(
        lat=("geolocation_lat", "median"),
        lon=("geolocation_lng", "median")
    )
)

seller_locations = sellers[
    ["seller_id", "seller_zip_code_prefix"]
].merge(
    lookup.rename(columns={
        "geolocation_zip_code_prefix": "seller_zip_code_prefix",
        "lat": "seller_lat",
        "lon": "seller_lon"
    }),
    on="seller_zip_code_prefix",
    how="left",
    validate="many_to_one"
)

customer_locations = customers[
    ["customer_id", "customer_zip_code_prefix"]
].merge(
    lookup.rename(columns={
        "geolocation_zip_code_prefix": "customer_zip_code_prefix",
        "lat": "customer_lat",
        "lon": "customer_lon"
    }),
    on="customer_zip_code_prefix",
    how="left",
    validate="many_to_one"
)

# One row per merchant-order, regardless of the number of items.
pairs = items.drop_duplicates().merge(
    orders, on="order_id", how="left", validate="many_to_one"
)

pairs["purchase_month"] = pd.to_datetime(
    pairs["order_purchase_timestamp"], errors="raise"
).dt.to_period("M").astype(str)

if pairs["purchase_month"].eq("NaT").any():
    raise ValueError("Some merchant-orders have no purchase date.")

# Only calculate features for the months in our modeling table.
pairs = pairs.merge(
    features[keys], on=keys, how="inner", validate="many_to_one"
)

pairs = pairs.merge(
    seller_locations, on="seller_id",
    how="left", validate="many_to_one"
).merge(
    customer_locations, on="customer_id",
    how="left", validate="many_to_one"
)

# Haversine distance in kilometers.
seller_lat = np.radians(pairs["seller_lat"])
customer_lat = np.radians(pairs["customer_lat"])
delta_lat = customer_lat - seller_lat
delta_lon = np.radians(pairs["customer_lon"] - pairs["seller_lon"])

a = (
    np.sin(delta_lat / 2) ** 2
    + np.cos(seller_lat) * np.cos(customer_lat)
    * np.sin(delta_lon / 2) ** 2
)

pairs["distance_km"] = (
    2 * 6371.0088 * np.arcsin(np.sqrt(a.clip(0, 1)))
)

geographic = (
    pairs.groupby(keys)
    .agg(
        geographic_order_count=("order_id", "nunique"),
        orders_with_distance=("distance_km", "count"),
        avg_distance_km=("distance_km", "mean")
    )
    .reset_index()
)

# ZIP concentration: sum of squared order shares across customer ZIPs.
# 1 means every order went to the same ZIP prefix.
zip_counts = (
    pairs.dropna(subset=["customer_zip_code_prefix"])
    .groupby(keys + ["customer_zip_code_prefix"])
    .size()
    .rename("zip_orders")
    .reset_index()
)
zip_totals = zip_counts.groupby(keys)["zip_orders"].transform("sum")
zip_counts["squared_share"] = (zip_counts["zip_orders"] / zip_totals) ** 2

concentration = (
    zip_counts.groupby(keys)["squared_share"]
    .sum()
    .rename("customer_zip_hhi")
    .reset_index()
)

result = features.merge(
    geographic, on=keys, how="left", validate="one_to_one"
).merge(
    concentration, on=keys, how="left", validate="one_to_one"
)

for column in ["geographic_order_count", "orders_with_distance"]:
    result[column] = result[column].fillna(0).astype(int)

if result["geographic_order_count"].ne(result["order_count"]).any():
    raise ValueError("Geographic order counts do not match the base table.")

# Coverage is undefined when there were no orders.
result["distance_coverage"] = (
    result["orders_with_distance"]
    / result["order_count"].where(result["order_count"] > 0)
)
result = result.drop(columns="geographic_order_count")

output_file = outputs / "merchant_month_model_data.csv"
result.to_csv(output_file, index=False)

active = result["order_count"] > 0

print("\nGEOGRAPHIC FEATURES ADDED")
print("Rows:", len(result))
print("Unique merchants:", result["seller_id"].nunique())
print("Order-count cross-check: PASSED")
print(
    "Merchant-orders missing distance:",
    pairs["distance_km"].isna().sum(),
    "of", len(pairs)
)
print(
    "Months with orders but no usable distances:",
    (active & result["avg_distance_km"].isna()).sum()
)
print(
    "Months with orders but missing ZIP concentration:",
    (active & result["customer_zip_hhi"].isna()).sum()
)

print("\nGEOGRAPHIC SUMMARY — MONTHS WITH ORDERS")
print(
    result.loc[
        active,
        ["avg_distance_km", "customer_zip_hhi", "distance_coverage"]
    ].describe().round(3).to_string()
)

print("\nSaved to:", output_file)