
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
# 2. OFFICIAL AMAZON BASE-RATE SCENARIOS
# --------------------------------------------------

# Source:
# https://shipping.amazon.com/shipping-rates
#
# Published base rates updated January 6, 2026.
# Four representative US zones, weights 1-10 lb.
# Prices are USD per package.
#
# These are not actual historical Olist costs.

rate_table = pd.DataFrame({
    "weight_lb": list(range(1, 11)),
    "zone_2": [
        11.99, 12.78, 13.30, 13.69, 14.06,
        14.17, 14.97, 15.40, 15.64, 15.85
    ],
    "zone_4": [
        13.26, 15.33, 15.99, 16.65, 17.06,
        17.23, 17.68, 18.29, 18.38, 18.56
    ],
    "zone_6": [
        14.47, 16.34, 17.49, 18.22, 19.26,
        19.29, 19.63, 20.42, 20.86, 21.10
    ],
    "zone_8": [
        15.01, 17.37, 19.11, 20.48, 21.69,
        21.70, 22.51, 23.50, 24.75, 26.38
    ],
})

zone_labels = {
    "zone_2": "Zone 2: 0-150 US miles",
    "zone_4": "Zone 4: 301-600 US miles",
    "zone_6": "Zone 6: 1001-1400 US miles",
    "zone_8": "Zone 8: 1801+ US miles",
}

# --------------------------------------------------
# 3. PACKAGE ASSUMPTIONS
# --------------------------------------------------

# Illustrative packaging weight allowance.
# This is not observed parcel weight.

PACKAGING_MULTIPLIER = 1.10

# Do not assume the absence of dimensional-weight
# charges. Flag this limitation in the outputs.

MAX_RATE_WEIGHT_LB = 10

# --------------------------------------------------
# 4. FILTER ELIGIBLE RECORDS
# --------------------------------------------------

required = [
    "order_id",
    "seller_id",
    "order_status",
    "item_count",
    "complete_weight",
    "total_product_weight_lb",
    "freight_value_brl",
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

original_count = len(df)

df["total_product_weight_lb"] = pd.to_numeric(
    df["total_product_weight_lb"],
    errors="coerce"
)

# Primary analysis: delivered, single-item records.
eligible = df[
    (df["order_status"] == "delivered")
    & (df["item_count"] == 1)
    & (df["complete_weight"] == True)
    & (df["total_product_weight_lb"] > 0)
].copy()

eligible["assumed_package_weight_lb"] = (
    eligible["total_product_weight_lb"]
    * PACKAGING_MULTIPLIER
)

eligible["rate_weight_lb"] = np.ceil(
    eligible["assumed_package_weight_lb"]
).astype(int)

# Retain only rates covered by the implemented table.
within_table = eligible[
    eligible["rate_weight_lb"].between(
        1, MAX_RATE_WEIGHT_LB
    )
].copy()

excluded_above_10 = int(
    (eligible["rate_weight_lb"] > 10).sum()
)

# --------------------------------------------------
# 5. APPLY AMAZON RATE SCENARIOS
# --------------------------------------------------

# Every eligible historical record receives a
# hypothetical rate for each representative US zone.
#
# Actual US carrier zones are NOT inferred from
# Brazilian straight-line distances.

scenarios = []

for zone, label in zone_labels.items():

    rate_lookup = rate_table[
        ["weight_lb", zone]
    ].rename(columns={
        "weight_lb": "rate_weight_lb",
        zone: "amazon_base_rate_usd",
    })

    scenario = within_table.merge(
        rate_lookup,
        on="rate_weight_lb",
        how="left",
        validate="many_to_one"
    )

    if scenario["amazon_base_rate_usd"].isna().any():
        raise ValueError(
            f"Missing rate for {zone}"
        )

    scenario["amazon_zone_scenario"] = zone
    scenario["zone_description"] = label

    scenario["package_weight_assumption"] = (
        "Product weight plus 10 percent"
    )

    scenario["price_scope"] = (
        "Published base rate; discounts and "
        "surcharges excluded"
    )

    scenarios.append(scenario)

results = pd.concat(
    scenarios, ignore_index=True
)

# --------------------------------------------------
# 6. SUMMARIZE EACH ZONE INDEPENDENTLY
# --------------------------------------------------

# Each zone represents an alternative scenario
# applied to the same orders.
#
# Do not add together totals across zones.

summary = (
    results.groupby(
        "amazon_zone_scenario"
    )
    .agg(
        shipments=("order_id", "size"),
        avg_base_rate_usd=(
            "amazon_base_rate_usd", "mean"
        ),
        median_base_rate_usd=(
            "amazon_base_rate_usd", "median"
        ),
        total_scenario_cost_usd=(
            "amazon_base_rate_usd", "sum"
        ),
        avg_assumed_weight_lb=(
            "assumed_package_weight_lb", "mean"
        ),
    )
    .reset_index()
)

# --------------------------------------------------
# 7. SHIPPING WEIGHT ANALYSIS
# --------------------------------------------------

weight_summary = (
    results.groupby([
        "amazon_zone_scenario",
        "rate_weight_lb",
    ])
    .agg(
        shipments=("order_id", "size"),
        avg_base_rate_usd=(
            "amazon_base_rate_usd", "mean"
        ),
        total_scenario_cost_usd=(
            "amazon_base_rate_usd", "sum"
        ),
    )
    .reset_index()
)

# --------------------------------------------------
# 8. MERCHANT-MONTH RATE ESTIMATES
# --------------------------------------------------

# These are shipment-level historical cost
# scenarios aggregated to merchant-month.
# They are NOT next-month forecasts.

merchant_month = (
    results.groupby([
        "seller_id",
        "purchase_month",
        "amazon_zone_scenario",
    ])
    .agg(
        historical_shipments=("order_id", "size"),
        estimated_base_shipping_usd=(
            "amazon_base_rate_usd", "sum"
        ),
        avg_base_rate_usd=(
            "amazon_base_rate_usd", "mean"
        ),
    )
    .reset_index()
)

# --------------------------------------------------
# 9. DATA COVERAGE DIAGNOSTICS
# --------------------------------------------------

coverage = pd.DataFrame([
    {
        "measure": "Original order-seller records",
        "count": original_count,
    },
    {
        "measure": "Delivered single-item, valid weight",
        "count": len(eligible),
    },
    {
        "measure": "Eligible at or below 10 lb",
        "count": len(within_table),
    },
    {
        "measure": "Eligible above 10 lb",
        "count": excluded_above_10,
    },
    {
        "measure": "Multi-item records",
        "count": int(
            (df["item_count"] > 1).sum()
        ),
    },
])

# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

files = {
    "amazon_shipping_rate_table.csv":
        rate_table,
    "amazon_shipping_scenarios.csv":
        results,
    "amazon_shipping_summary.csv":
        summary,
    "amazon_shipping_weight_summary.csv":
        weight_summary,
    "amazon_shipping_merchant_month.csv":
        merchant_month,
    "amazon_shipping_coverage.csv":
        coverage,
}

for filename, frame in files.items():
    frame.to_csv(
        outputs / filename,
        index=False
    )

# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\nSCRIPT 13: AMAZON SHIPPING SCENARIOS")

print("\nDATA COVERAGE")
print(coverage.to_string(index=False))

print("\nAMAZON BASE-RATE SCENARIOS")
print(summary.round(2).to_string(index=False))

print("\nWEIGHT TIER DISTRIBUTION")
print(
    within_table["rate_weight_lb"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nIMPORTANT MODEL LIMITATIONS")
print("- US zone scenarios are hypothetical.")
print("- Brazilian distances do not assign US zones.")
print("- Product weight plus 10% is illustrative.")
print("- Dimensional weight is not calculated.")
print("- Packaging and parcel counts are unverified.")
print("- Discounts and surcharges are excluded.")
print("- BRL freight is not compared directly to USD.")
print("- Zone scenarios are alternatives, not additive.")

print("\nSAVED FILES")
for filename in files:
    print(outputs / filename)

print("\nSCRIPT 13 COMPLETE")
