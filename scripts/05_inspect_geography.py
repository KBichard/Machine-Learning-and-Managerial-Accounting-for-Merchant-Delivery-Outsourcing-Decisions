from pathlib import Path
import pandas as pd

data = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone\data"
)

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

# Keep ZIP prefixes consistently formatted, including leading zeros.
for frame, column in [
    (geo, "geolocation_zip_code_prefix"),
    (sellers, "seller_zip_code_prefix"),
    (customers, "customer_zip_code_prefix"),
]:
    frame[column] = frame[column].str.strip().str.zfill(5)

print("\nGEOLOCATION OVERVIEW")
print("Rows:", len(geo))
print("Unique ZIP prefixes:", geo["geolocation_zip_code_prefix"].nunique())
print(
    "Rows with missing ZIP prefix:",
    geo["geolocation_zip_code_prefix"].isna().sum()
)

coordinates = ["geolocation_lat", "geolocation_lng"]

print("\nMISSING COORDINATES")
print(geo[coordinates].isna().sum().to_string())

print("\nCOORDINATE DISTRIBUTION")
print(
    geo[coordinates]
    .describe(percentiles=[0.01, 0.50, 0.99])
    .to_string()
)

valid = (
    geo["geolocation_lat"].between(-90, 90)
    & geo["geolocation_lng"].between(-180, 180)
)

print("\nRows with missing or out-of-range coordinates:", (~valid).sum())

valid_prefixes = geo.loc[
    valid, "geolocation_zip_code_prefix"
].dropna().unique()

print("\nLOCATION MATCH CHECK")
for label, frame, column in [
    ("Sellers", sellers, "seller_zip_code_prefix"),
    ("Customers", customers, "customer_zip_code_prefix"),
]:
    unmatched = ~frame[column].isin(valid_prefixes)
    print(
        f"{label} without a valid coordinate match: "
        f"{unmatched.sum():,} of {len(frame):,}"
    )