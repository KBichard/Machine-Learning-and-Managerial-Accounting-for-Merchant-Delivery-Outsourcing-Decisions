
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
    outputs / "final_forecast_predictions.csv"
)

# --------------------------------------------------
# 2. EXPECTED-CASE ASSUMPTIONS
# --------------------------------------------------

DRIVER_WAGE = 21.57
PAYROLL_BURDEN = 0.429
DELIVERIES_PER_HOUR = 3.0

VEHICLE_COST_PER_MILE = 0.2404
FIXED_MONTHLY_COST = 664.33

OUTSOURCE_BASE_PRICE = 9.75
OUTSOURCE_EXTRA_PER_MILE = 0.75
INCLUDED_MILES = 5.0
MAX_LOCAL_MILES = 15.0

# Local delivery is a hypothetical scenario.
LOCAL_DISTANCE_MILES = 5.0

KM_TO_MILES = 0.621371
COST_TOLERANCE = 0.01

models = {
    "baseline": "baseline_prediction",
    "random_forest": "random_forest_prediction",
    "gradient_boosting": "gradient_boosting_prediction",
}

# --------------------------------------------------
# 3. VALIDATE DATA
# --------------------------------------------------

required = [
    "seller_id",
    "purchase_month",
    "target_month",
    "order_count",
    "next_month_orders",
    "avg_distance_km",
    *models.values(),
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["purchase_month"] = pd.PeriodIndex(
    df["purchase_month"], freq="M"
)
df["target_month"] = pd.PeriodIndex(
    df["target_month"], freq="M"
)

if df.duplicated(["seller_id", "target_month"]).any():
    raise ValueError("Duplicate seller-target months.")

if (
    df["target_month"] != df["purchase_month"] + 1
).any():
    raise ValueError("Target month is not one month ahead.")

if not (0 < LOCAL_DISTANCE_MILES <= MAX_LOCAL_MILES):
    raise ValueError("Invalid local delivery distance.")

for col in models.values():
    values = pd.to_numeric(df[col], errors="coerce")
    if not np.isfinite(values).all():
        raise ValueError(f"Invalid forecasts: {col}")
    if (values < 0).any():
        raise ValueError(f"Negative forecasts: {col}")

# --------------------------------------------------
# 4. PRESERVE NATIONAL GEOGRAPHY
# --------------------------------------------------

# Observed Olist distance estimates are descriptive.
# They are NOT used to price local courier deliveries.

df["avg_distance_km"] = pd.to_numeric(
    df["avg_distance_km"], errors="coerce"
)

df.loc[
    ~np.isfinite(df["avg_distance_km"])
    | (df["avg_distance_km"] < 0),
    "avg_distance_km"
] = np.nan

df["olist_distance_miles"] = (
    df["avg_distance_km"] * KM_TO_MILES
)

df["geographic_distance_band"] = pd.cut(
    df["olist_distance_miles"],
    bins=[-0.001, 5, 15, 50, 250, np.inf],
    labels=[
        "0-5 miles",
        "5-15 miles",
        "15-50 miles",
        "50-250 miles",
        "Over 250 miles",
    ],
)

df["geographic_distance_band"] = (
    df["geographic_distance_band"]
    .cat.add_categories(["Unknown"])
    .fillna("Unknown")
)

# --------------------------------------------------
# 5. LOCAL VARIABLE COSTS
# --------------------------------------------------

labor_per_delivery = (
    DRIVER_WAGE * (1 + PAYROLL_BURDEN)
    / DELIVERIES_PER_HOUR
)

vehicle_per_delivery = (
    VEHICLE_COST_PER_MILE * LOCAL_DISTANCE_MILES
)

local_internal_variable = (
    labor_per_delivery + vehicle_per_delivery
)

local_outsource_variable = (
    OUTSOURCE_BASE_PRICE
    + OUTSOURCE_EXTRA_PER_MILE
    * max(0, LOCAL_DISTANCE_MILES - INCLUDED_MILES)
)

df["local_assumed_distance_miles"] = (
    LOCAL_DISTANCE_MILES
)
df["local_internal_variable_per_order_usd"] = (
    local_internal_variable
)
df["local_outsource_variable_per_order_usd"] = (
    local_outsource_variable
)

# --------------------------------------------------
# 6. LOCAL BREAK-EVEN ANALYSIS
# --------------------------------------------------

difference = (
    local_outsource_variable
    - local_internal_variable
)

if difference > 0:
    break_even = FIXED_MONTHLY_COST / difference
else:
    break_even = np.nan

df["local_break_even_orders"] = break_even
df["local_positive_break_even_exists"] = (
    difference > 0
)

# --------------------------------------------------
# 7. LOCAL COST ANALYSIS BY FORECAST
# --------------------------------------------------

for name, forecast_col in models.items():

    q = df[forecast_col].to_numpy(dtype=float)

    # Fixed cost is avoidable when forecast volume
    # is zero. No vehicle operation is needed.
    fixed = np.where(
        q > 0,
        FIXED_MONTHLY_COST,
        0.0
    )

    internal = (
        fixed + q * local_internal_variable
    )

    outsource = (
        q * local_outsource_variable
    )

    cost_difference = internal - outsource

    recommendation = np.select(
        [
            cost_difference > COST_TOLERANCE,
            cost_difference < -COST_TOLERANCE,
        ],
        [
            "Outsource",
            "Internal delivery",
        ],
        default="No cost preference",
    )

    df[f"{name}_local_internal_cost_usd"] = internal
    df[f"{name}_local_outsource_cost_usd"] = outsource

    df[f"{name}_local_recommendation"] = (
        recommendation
    )

    df[f"{name}_local_savings_usd"] = np.where(
        abs(cost_difference) <= COST_TOLERANCE,
        0,
        abs(cost_difference),
    )

# --------------------------------------------------
# 8. NATIONAL SHIPPING RESEARCH DATASET
# --------------------------------------------------

# National parcel prices cannot be determined
# using mileage alone.
#
# Preserve geographic and product characteristics
# for a future weight/zone-based rate comparison.

national_columns = [
    "seller_id",
    "purchase_month",
    "target_month",
    "order_count",
    "next_month_orders",
    *models.values(),
    "avg_distance_km",
    "olist_distance_miles",
    "geographic_distance_band",
]

optional_columns = [
    "unique_products",
    "merchandise_value_brl",
    "freight_value_brl",
    "distance_coverage",
]

national_columns += [
    c for c in optional_columns if c in df.columns
]

national = df[national_columns].copy()

national["shipping_cost_status"] = (
    "Not estimated - requires parcel rate inputs"
)

national["national_carrier_cost_usd"] = np.nan
national["national_internal_cost_usd"] = np.nan

# A national recommendation is deliberately
# withheld until comparable costs are established.
national["national_recommendation"] = (
    "Not evaluated"
)

# --------------------------------------------------
# 9. SUMMARIZE LOCAL RESULTS
# --------------------------------------------------

summary_rows = []

for name in models:

    recommendation_col = (
        f"{name}_local_recommendation"
    )

    savings_col = f"{name}_local_savings_usd"

    summary = (
        df.groupby(recommendation_col)
        .agg(
            merchant_months=("seller_id", "size"),
            predicted_orders=(models[name], "sum"),
            estimated_savings_usd=(savings_col, "sum"),
        )
        .reset_index()
        .rename(
            columns={
                recommendation_col: "recommendation"
            }
        )
    )

    summary.insert(0, "forecast_model", name)
    summary_rows.append(summary)

local_summary = pd.concat(
    summary_rows, ignore_index=True
)

geography_summary = (
    national.groupby(
        "geographic_distance_band",
        observed=True
    )
    .agg(
        merchant_months=("seller_id", "size"),
        actual_next_month_orders=(
            "next_month_orders", "sum"
        ),
    )
    .reset_index()
)

# --------------------------------------------------
# 10. SAVE OUTPUTS
# --------------------------------------------------

local_file = (
    outputs / "local_delivery_cost_results.csv"
)
local_summary_file = (
    outputs / "local_delivery_summary.csv"
)
national_file = (
    outputs / "national_shipping_analysis.csv"
)
geography_file = (
    outputs / "national_geography_summary.csv"
)

for frame in [df, national]:
    for col in ["purchase_month", "target_month"]:
        frame[col] = frame[col].astype(str)

df.to_csv(local_file, index=False)
local_summary.to_csv(
    local_summary_file, index=False
)
national.to_csv(national_file, index=False)
geography_summary.to_csv(
    geography_file, index=False
)

# --------------------------------------------------
# 11. DISPLAY RESULTS
# --------------------------------------------------

print("\nREVISED DELIVERY ANALYSIS")
print("Local delivery and national parcel shipping")

print("\nLOCAL COST ASSUMPTIONS")
print("Assumed distance:", LOCAL_DISTANCE_MILES)
print("Deliveries per hour:", DELIVERIES_PER_HOUR)
print("Labor per delivery: $", round(
    labor_per_delivery, 2
))
print("Internal variable cost: $", round(
    local_internal_variable, 2
))
print("Outsource variable cost: $", round(
    local_outsource_variable, 2
))
print("Fixed monthly cost: $", FIXED_MONTHLY_COST)

print("\nBREAK-EVEN")
if np.isfinite(break_even):
    print("Break-even orders:", round(break_even, 2))
else:
    print("No positive break-even under expected costs.")

print("\nLOCAL COST RECOMMENDATIONS")
print(local_summary.round(2).to_string(index=False))

print("\nOLIST GEOGRAPHIC DISTRIBUTION")
print(geography_summary.to_string(index=False))

print("\nNATIONAL SHIPPING")
print(
    "Geographical dataset prepared."
    " National carrier costs are not yet estimated."
)

print("\nSAVED FILES")
for path in [
    local_file,
    local_summary_file,
    national_file,
    geography_file,
]:
    print(path)

print("\nREVISED SCRIPT 10 COMPLETE")
