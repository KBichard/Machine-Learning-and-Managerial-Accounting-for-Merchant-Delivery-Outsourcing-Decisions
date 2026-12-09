
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)

outputs = project / "outputs"
outputs.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    outputs / "national_order_seller_data.csv"
)

# --------------------------------------------------
# 2. AMAZON SIZE-TIER ASSUMPTIONS
# --------------------------------------------------

# Source: Amazon 2026 US size-tier specifications.
# Product dimensions are used as proxies for
# packaged dimensions. All tiers are provisional.

CM_TO_INCHES = 1 / 2.54
GRAMS_TO_LB = 1 / 453.59237

# Illustrative dimensional-weight divisor.
# Actual carrier rules and packaging may differ.
DIM_WEIGHT_DIVISOR = 139.0

# This classification does not include Amazon
# fulfillment rates or inventory storage fees.

# --------------------------------------------------
# 3. FILTER TO SINGLE-ITEM DELIVERED RECORDS
# --------------------------------------------------

required = [
    "order_id",
    "seller_id",
    "purchase_month",
    "order_status",
    "item_count",
    "complete_weight",
    "complete_dimensions",
    "total_product_weight_g",
    "max_product_length_cm",
    "max_product_height_cm",
    "max_product_width_cm",
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df.duplicated(["order_id", "seller_id"]).any():
    raise ValueError("Duplicate order-seller records.")

for col in [
    "total_product_weight_g",
    "max_product_length_cm",
    "max_product_height_cm",
    "max_product_width_cm",
]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

eligible = df[
    (df["order_status"] == "delivered")
    & (df["item_count"] == 1)
    & (df["complete_weight"] == True)
    & (df["complete_dimensions"] == True)
].copy()

# --------------------------------------------------
# 4. CONVERT PRODUCT MEASUREMENTS
# --------------------------------------------------

eligible["product_weight_lb"] = (
    eligible["total_product_weight_g"]
    * GRAMS_TO_LB
)

dimension_cols = [
    "max_product_length_cm",
    "max_product_height_cm",
    "max_product_width_cm",
]

dimensions = (
    eligible[dimension_cols].to_numpy(dtype=float)
    * CM_TO_INCHES
)

# Sort dimensions largest to smallest.
sorted_dimensions = np.sort(dimensions, axis=1)[:, ::-1]

eligible["longest_side_in"] = sorted_dimensions[:, 0]
eligible["median_side_in"] = sorted_dimensions[:, 1]
eligible["shortest_side_in"] = sorted_dimensions[:, 2]

eligible["product_volume_in3"] = (
    eligible["longest_side_in"]
    * eligible["median_side_in"]
    * eligible["shortest_side_in"]
)

eligible["length_plus_girth_in"] = (
    eligible["longest_side_in"]
    + 2 * (
        eligible["median_side_in"]
        + eligible["shortest_side_in"]
    )
)

# A product-based dimensional-weight proxy.
# Not a confirmed Amazon billable weight.

eligible["dimensional_weight_proxy_lb"] = (
    eligible["product_volume_in3"]
    / DIM_WEIGHT_DIVISOR
)

eligible["weight_proxy_lb"] = np.maximum(
    eligible["product_weight_lb"],
    eligible["dimensional_weight_proxy_lb"]
)

# --------------------------------------------------
# 5. ESTIMATE AMAZON SIZE TIERS
# --------------------------------------------------

valid = (
    (eligible["product_weight_lb"] > 0)
    & (eligible["longest_side_in"] > 0)
    & (eligible["median_side_in"] > 0)
    & (eligible["shortest_side_in"] > 0)
    & np.isfinite(eligible["weight_proxy_lb"])
)

small_standard = (
    valid
    & (eligible["weight_proxy_lb"] <= 1)
    & (eligible["longest_side_in"] <= 15)
    & (eligible["median_side_in"] <= 12)
    & (eligible["shortest_side_in"] <= 0.75)
)

large_standard = (
    valid
    & (eligible["weight_proxy_lb"] <= 20)
    & (eligible["longest_side_in"] <= 18)
    & (eligible["median_side_in"] <= 14)
    & (eligible["shortest_side_in"] <= 8)
)

small_bulky = (
    valid
    & (eligible["weight_proxy_lb"] <= 50)
    & (eligible["longest_side_in"] <= 37)
    & (eligible["median_side_in"] <= 28)
    & (eligible["shortest_side_in"] <= 20)
    & (eligible["length_plus_girth_in"] <= 130)
)

large_bulky = (
    valid
    & (eligible["weight_proxy_lb"] <= 50)
    & (eligible["longest_side_in"] <= 59)
    & (eligible["median_side_in"] <= 33)
    & (eligible["shortest_side_in"] <= 33)
    & (eligible["length_plus_girth_in"] <= 130)
)

eligible["estimated_amazon_size_tier"] = np.select(
    [
        small_standard,
        large_standard,
        small_bulky,
        large_bulky,
        valid,
    ],
    [
        "Small standard",
        "Large standard",
        "Small bulky",
        "Large bulky",
        "Extra large",
    ],
    default="Unclassified",
)

eligible["size_tier_status"] = (
    "Provisional - product dimensions only"
)

# --------------------------------------------------
# 6. CREATE WEIGHT GROUPS
# --------------------------------------------------

eligible["weight_group"] = pd.cut(
    eligible["weight_proxy_lb"],
    bins=[0, 1, 2, 3, 5, 10, 20, 50, np.inf],
    labels=[
        "0-1 lb",
        "1-2 lb",
        "2-3 lb",
        "3-5 lb",
        "5-10 lb",
        "10-20 lb",
        "20-50 lb",
        "Over 50 lb",
    ],
)

# --------------------------------------------------
# 7. SUMMARIZE CLASSIFICATIONS
# --------------------------------------------------

tier_summary = (
    eligible.groupby(
        "estimated_amazon_size_tier"
    )
    .agg(
        records=("order_id", "size"),
        average_product_weight_lb=(
            "product_weight_lb", "mean"
        ),
        average_weight_proxy_lb=(
            "weight_proxy_lb", "mean"
        ),
    )
    .reset_index()
)

tier_summary["percent_of_classified_records"] = (
    100 * tier_summary["records"] / len(eligible)
)

weight_summary = (
    eligible.groupby(
        ["estimated_amazon_size_tier", "weight_group"],
        observed=True
    )
    .agg(
        records=("order_id", "size")
    )
    .reset_index()
)

# --------------------------------------------------
# 8. MERCHANT-MONTH SUMMARY
# --------------------------------------------------

merchant_month = (
    eligible.groupby(
        ["seller_id", "purchase_month"]
    )
    .agg(
        classified_records=("order_id", "size"),
        avg_weight_proxy_lb=(
            "weight_proxy_lb", "mean"
        ),
        small_standard_records=(
            "estimated_amazon_size_tier",
            lambda x: (x == "Small standard").sum()
        ),
        large_standard_records=(
            "estimated_amazon_size_tier",
            lambda x: (x == "Large standard").sum()
        ),
        bulky_or_larger_records=(
            "estimated_amazon_size_tier",
            lambda x: x.isin([
                "Small bulky",
                "Large bulky",
                "Extra large",
            ]).sum()
        ),
    )
    .reset_index()
)

# --------------------------------------------------
# 9. DATA COVERAGE
# --------------------------------------------------

coverage = pd.DataFrame([
    {
        "measure": "All order-seller records",
        "count": len(df),
    },
    {
        "measure": "Delivered single-item with complete data",
        "count": len(eligible),
    },
    {
        "measure": "Successfully classified",
        "count": int(
            (eligible["estimated_amazon_size_tier"]
             != "Unclassified").sum()
        ),
    },
    {
        "measure": "Unclassified",
        "count": int(
            (eligible["estimated_amazon_size_tier"]
             == "Unclassified").sum()
        ),
    },
])

# --------------------------------------------------
# 10. SAVE OUTPUTS
# --------------------------------------------------

files = {
    "mcf_product_classifications.csv": eligible,
    "mcf_size_tier_summary.csv": tier_summary,
    "mcf_weight_tier_summary.csv": weight_summary,
    "mcf_merchant_month_summary.csv": merchant_month,
    "mcf_classification_coverage.csv": coverage,
}

for filename, frame in files.items():
    frame.to_csv(
        outputs / filename,
        index=False
    )

# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\nSCRIPT 14: AMAZON MCF CLASSIFICATION")

print("\nDATA COVERAGE")
print(coverage.to_string(index=False))

print("\nESTIMATED AMAZON SIZE TIERS")
print(tier_summary.round(2).to_string(index=False))

print("\nWEIGHT GROUPS BY SIZE TIER")
print(weight_summary.to_string(index=False))

print("\nMERCHANT-MONTH OBSERVATIONS")
print(len(merchant_month))

print("\nCLASSIFICATION LIMITATIONS")
print("- Product measurements are not packaged measurements.")
print("- Dimensional weight is an illustrative proxy.")
print("- Multi-item orders are excluded.")
print("- Actual Amazon size tiers are not verified.")
print("- Fulfillment and storage costs not yet estimated.")

print("\nSAVED FILES")
for filename in files:
    print(outputs / filename)

print("\nSCRIPT 14 COMPLETE")
