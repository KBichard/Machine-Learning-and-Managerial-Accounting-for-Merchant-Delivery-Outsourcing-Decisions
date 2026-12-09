
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)

data = project / "data"
outputs = project / "outputs"
outputs.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD ORIGINAL OLIST DATA
# --------------------------------------------------

print("\nLoading original Olist files...", flush=True)

orders = pd.read_csv(
    data / "olist_orders_dataset.csv"
)

items = pd.read_csv(
    data / "olist_order_items_dataset.csv"
)

products = pd.read_csv(
    data / "olist_products_dataset.csv"
)

sellers = pd.read_csv(
    data / "olist_sellers_dataset.csv"
)

customers = pd.read_csv(
    data / "olist_customers_dataset.csv"
)

geo = pd.read_csv(
    data / "olist_geolocation_dataset.csv"
)

print("Orders:", len(orders))
print("Item records:", len(items))
print("Products:", len(products))

# --------------------------------------------------
# 3. VALIDATE IDENTIFIERS
# --------------------------------------------------

if orders["order_id"].duplicated().any():
    raise ValueError("Duplicate order IDs.")

if products["product_id"].duplicated().any():
    raise ValueError("Duplicate product IDs.")

if sellers["seller_id"].duplicated().any():
    raise ValueError("Duplicate seller IDs.")

if customers["customer_id"].duplicated().any():
    raise ValueError("Duplicate customer IDs.")

if items[["order_id", "seller_id"]].isna().any().any():
    raise ValueError("Missing order or seller identifiers.")

# --------------------------------------------------
# 4. FILTER ANALYSIS PERIOD
# --------------------------------------------------

orders["purchase_month"] = (
    pd.to_datetime(
        orders["order_purchase_timestamp"],
        errors="raise"
    ).dt.to_period("M")
)

start = pd.Period("2017-02", freq="M")
end = pd.Period("2018-07", freq="M")

orders = orders[
    orders["purchase_month"].between(start, end)
].copy()

# Keep all statuses, consistent with previous scripts.
# This measures orders placed, not verified shipments.

# --------------------------------------------------
# 5. ADD PRODUCT CHARACTERISTICS
# --------------------------------------------------

product_fields = [
    "product_id",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]

items = items.merge(
    products[product_fields],
    on="product_id",
    how="left",
    validate="many_to_one"
)

numeric_fields = [
    "price",
    "freight_value",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]

for column in numeric_fields:
    items[column] = pd.to_numeric(
        items[column], errors="coerce"
    )

    items.loc[
        ~np.isfinite(items[column]),
        column
    ] = np.nan

# Invalid negative amounts cannot represent
# usable product weights or dimensions.
for column in [
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]:
    items.loc[
        items[column] <= 0, column
    ] = np.nan

# One item record represents one purchased item
# in the original Olist order-items table.
items["item_quantity"] = 1

items["product_volume_cm3"] = (
    items["product_length_cm"]
    * items["product_height_cm"]
    * items["product_width_cm"]
)

# --------------------------------------------------
# 6. AGGREGATE BY ORDER AND SELLER
# --------------------------------------------------

# min_count=1 preserves missing totals rather
# than incorrectly returning zero.

group_cols = ["order_id", "seller_id"]

parcel = (
    items.groupby(group_cols)
    .agg(
        item_count=(
            "item_quantity", "sum"
        ),
        unique_products=(
            "product_id", "nunique"
        ),
        merchandise_value_brl=(
            "price",
            lambda x: x.sum(min_count=1)
        ),
        freight_value_brl=(
            "freight_value",
            lambda x: x.sum(min_count=1)
        ),
        total_product_weight_g=(
            "product_weight_g",
            lambda x: x.sum(min_count=len(x))
        ),
        total_product_volume_cm3=(
            "product_volume_cm3",
            lambda x: x.sum(min_count=len(x))
        ),
        max_product_length_cm=(
            "product_length_cm", "max"
        ),
        max_product_height_cm=(
            "product_height_cm", "max"
        ),
        max_product_width_cm=(
            "product_width_cm", "max"
        ),
        items_with_weight=(
            "product_weight_g", "count"
        ),
        items_with_dimensions=(
            "product_volume_cm3", "count"
        ),
    )
    .reset_index()
)

parcel["complete_weight"] = (
    parcel["items_with_weight"]
    == parcel["item_count"]
)

parcel["complete_dimensions"] = (
    parcel["items_with_dimensions"]
    == parcel["item_count"]
)

# --------------------------------------------------
# 7. JOIN ORDER AND CUSTOMER INFORMATION
# --------------------------------------------------

order_fields = [
    "order_id",
    "customer_id",
    "purchase_month",
    "order_status",
]

parcel = parcel.merge(
    orders[order_fields],
    on="order_id",
    how="inner",
    validate="many_to_one"
)

customer_fields = [
    "customer_id",
    "customer_zip_code_prefix",
    "customer_city",
    "customer_state",
]

parcel = parcel.merge(
    customers[customer_fields],
    on="customer_id",
    how="left",
    validate="many_to_one"
)

seller_fields = [
    "seller_id",
    "seller_zip_code_prefix",
    "seller_city",
    "seller_state",
]

parcel = parcel.merge(
    sellers[seller_fields],
    on="seller_id",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# 8. PREPARE GEOGRAPHICAL COORDINATES
# --------------------------------------------------

# ZIP prefixes are not full postal addresses.
# Use median geographical coordinates per prefix
# as an approximate lookup.

geo["geolocation_lat"] = pd.to_numeric(
    geo["geolocation_lat"], errors="coerce"
)

geo["geolocation_lng"] = pd.to_numeric(
    geo["geolocation_lng"], errors="coerce"
)

geo = geo[
    geo["geolocation_lat"].between(-90, 90)
    & geo["geolocation_lng"].between(-180, 180)
].copy()

geo_lookup = (
    geo.groupby("geolocation_zip_code_prefix")
    .agg(
        latitude=("geolocation_lat", "median"),
        longitude=("geolocation_lng", "median")
    )
    .reset_index()
)

seller_geo = geo_lookup.rename(columns={
    "geolocation_zip_code_prefix":
        "seller_zip_code_prefix",
    "latitude": "seller_lat",
    "longitude": "seller_lng",
})

customer_geo = geo_lookup.rename(columns={
    "geolocation_zip_code_prefix":
        "customer_zip_code_prefix",
    "latitude": "customer_lat",
    "longitude": "customer_lng",
})

parcel = parcel.merge(
    seller_geo,
    on="seller_zip_code_prefix",
    how="left",
    validate="many_to_one"
)

parcel = parcel.merge(
    customer_geo,
    on="customer_zip_code_prefix",
    how="left",
    validate="many_to_one"
)

# --------------------------------------------------
# 9. HAVERSINE DISTANCE
# --------------------------------------------------

earth_radius_km = 6371.0088

lat1 = np.radians(parcel["seller_lat"])
lon1 = np.radians(parcel["seller_lng"])

lat2 = np.radians(parcel["customer_lat"])
lon2 = np.radians(parcel["customer_lng"])

dlat = lat2 - lat1
dlon = lon2 - lon1

a = (
    np.sin(dlat / 2) ** 2
    + np.cos(lat1)
    * np.cos(lat2)
    * np.sin(dlon / 2) ** 2
)

a = np.clip(a, 0, 1)

parcel["straight_line_distance_km"] = (
    2 * earth_radius_km * np.arcsin(np.sqrt(a))
)

parcel["straight_line_distance_miles"] = (
    parcel["straight_line_distance_km"] * 0.621371
)

# These distances are descriptive geography,
# not actual courier routes or carrier zones.

# --------------------------------------------------
# 10. PREPARE SHIPPING CHARACTERISTICS
# --------------------------------------------------

parcel["total_product_weight_kg"] = (
    parcel["total_product_weight_g"] / 1000
)

parcel["total_product_weight_lb"] = (
    parcel["total_product_weight_g"]
    / 453.59237
)

# Important: product dimensions and combined
# product volume are not package dimensions.
#
# Multiple items could share one box or ship
# separately. Packaging adds physical weight.

parcel["parcel_count_known"] = False

parcel["shipping_weight_known"] = False

parcel["carrier_zone_known"] = False

parcel["ready_for_actual_carrier_quote"] = False

# This means a product-weight scenario can be
# explored later, not that billable weight is known.
parcel["usable_product_weight_proxy"] = (
    parcel["complete_weight"]
    & (parcel["total_product_weight_g"] > 0)
)

# --------------------------------------------------
# 11. SHIPPING DISTANCE CATEGORIES
# --------------------------------------------------

parcel["distance_band"] = pd.cut(
    parcel["straight_line_distance_miles"],
    bins=[-0.001, 5, 15, 50, 250, np.inf],
    labels=[
        "0-5 miles",
        "5-15 miles",
        "15-50 miles",
        "50-250 miles",
        "Over 250 miles",
    ]
)

parcel["distance_band"] = (
    parcel["distance_band"]
    .cat.add_categories(["Unknown"])
    .fillna("Unknown")
)

# --------------------------------------------------
# 12. DATA QUALITY SUMMARY
# --------------------------------------------------

total = len(parcel)

quality = pd.DataFrame([
    {
        "measure": "Order-seller records",
        "count": total,
    },
    {
        "measure": "Complete product weights",
        "count": int(
            parcel["complete_weight"].sum()
        ),
    },
    {
        "measure": "Complete product dimensions",
        "count": int(
            parcel["complete_dimensions"].sum()
        ),
    },
    {
        "measure": "Usable product weight proxy",
        "count": int(
            parcel["usable_product_weight_proxy"].sum()
        ),
    },
    {
        "measure": "Distance available",
        "count": int(
            parcel[
                "straight_line_distance_km"
            ].notna().sum()
        ),
    },
    {
        "measure": "Weight and distance available",
        "count": int((
            parcel["usable_product_weight_proxy"]
            & parcel[
                "straight_line_distance_km"
            ].notna()
        ).sum()),
    },
])

quality["percent_of_records"] = (
    100 * quality["count"] / total
)

# --------------------------------------------------
# 13. DESCRIPTIVE SUMMARIES
# --------------------------------------------------

distance_summary = (
    parcel.groupby("distance_band", observed=True)
    .agg(
        order_seller_records=("order_id", "size"),
        merchandise_value_brl=(
            "merchandise_value_brl", "sum"
        ),
        freight_value_brl=(
            "freight_value_brl", "sum"
        ),
    )
    .reset_index()
)

weight_summary = (
    parcel["total_product_weight_kg"]
    .describe(
        percentiles=[.25, .50, .75, .90, .95, .99]
    )
    .rename("total_product_weight_kg")
    .reset_index()
)

# --------------------------------------------------
# 14. MERCHANT-MONTH NATIONAL SUMMARY
# --------------------------------------------------

merchant_month = (
    parcel.groupby(["seller_id", "purchase_month"])
    .agg(
        order_count=("order_id", "nunique"),
        item_count=("item_count", "sum"),
        total_product_weight_kg=(
            "total_product_weight_kg", "sum"
        ),
        total_freight_brl=(
            "freight_value_brl", "sum"
        ),
        avg_distance_miles=(
            "straight_line_distance_miles", "mean"
        ),
        complete_weight_orders=(
            "complete_weight", "sum"
        ),
    )
    .reset_index()
)

# --------------------------------------------------
# 15. SAVE OUTPUT FILES
# --------------------------------------------------

parcel_file = (
    outputs / "national_order_seller_data.csv"
)

quality_file = (
    outputs / "national_parcel_data_quality.csv"
)

distance_file = (
    outputs / "national_parcel_distance_summary.csv"
)

weight_file = (
    outputs / "national_parcel_weight_summary.csv"
)

monthly_file = (
    outputs / "national_merchant_month_summary.csv"
)

parcel["purchase_month"] = (
    parcel["purchase_month"].astype(str)
)

merchant_month["purchase_month"] = (
    merchant_month["purchase_month"].astype(str)
)

parcel.to_csv(parcel_file, index=False)
quality.to_csv(quality_file, index=False)
distance_summary.to_csv(distance_file, index=False)
weight_summary.to_csv(weight_file, index=False)
merchant_month.to_csv(monthly_file, index=False)

# --------------------------------------------------
# 16. DISPLAY RESULTS
# --------------------------------------------------

print("\nNATIONAL PARCEL DATA PREPARATION")
print("Order-seller records:", total)
print("Unique orders:", parcel["order_id"].nunique())
print("Unique sellers:", parcel["seller_id"].nunique())

print("\nDATA QUALITY")
print(quality.round(2).to_string(index=False))

print("\nSHIPPING DISTANCE DISTRIBUTION")
print(distance_summary.to_string(index=False))

print("\nPRODUCT WEIGHT DISTRIBUTION (KG)")
print(weight_summary.round(3).to_string(index=False))

print("\nMONTHLY MERCHANT OBSERVATIONS")
print(len(merchant_month))

print("\nSAVED OUTPUT FILES")
for path in [
    parcel_file,
    quality_file,
    distance_file,
    weight_file,
    monthly_file,
]:
    print(path)

print("\nSCRIPT 12 COMPLETE")
