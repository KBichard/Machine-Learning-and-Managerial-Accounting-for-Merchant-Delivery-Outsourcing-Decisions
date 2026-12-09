
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. LOAD CLASSIFIED PRODUCTS
# --------------------------------------------------

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)
outputs = project / "outputs"

df = pd.read_csv(
    outputs / "mcf_product_classifications.csv"
)

# --------------------------------------------------
# 2. AMAZON MCF PRICING ASSUMPTIONS
# --------------------------------------------------

# Amazon MCF 2026 US non-peak, standard delivery.
# Published one-unit order rates.
#
# https://supplychain.amazon.com/docs/2026-rate-card
#
# Fees include pick, pack, and outbound shipping.
# Storage, inbound transport, and other possible
# charges are not included.

FUEL_SURCHARGE = 0.035

# Because product rather than packaged measurements
# are used, these are illustrative fee estimates.

# --------------------------------------------------
# 3. VALIDATE INPUT DATA
# --------------------------------------------------

required = [
    "order_id",
    "seller_id",
    "purchase_month",
    "estimated_amazon_size_tier",
    "weight_proxy_lb",
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df.duplicated(["order_id", "seller_id"]).any():
    raise ValueError("Duplicate order-seller records.")

df["weight_proxy_lb"] = pd.to_numeric(
    df["weight_proxy_lb"], errors="coerce"
)

if (
    ~np.isfinite(df["weight_proxy_lb"])
    | (df["weight_proxy_lb"] <= 0)
).any():
    raise ValueError("Invalid shipping-weight proxy.")

# Whole-pound approximation for heavier tiers.
# Small weights use whole-ounce increments.
df["rounded_weight_lb"] = np.ceil(
    df["weight_proxy_lb"] - 1e-10
).astype(int)

df["rounded_weight_oz"] = np.ceil(
    df["weight_proxy_lb"] * 16 - 1e-10
).astype(int)

# --------------------------------------------------
# 4. DEFINE SINGLE-UNIT MCF RATE FUNCTION
# --------------------------------------------------

def mcf_base_fee(tier, pounds, ounces):

    if tier == "Small standard":
        if ounces <= 4:
            return 7.34
        if ounces <= 8:
            return 7.51
        if ounces <= 12:
            return 8.17
        if ounces <= 16:
            return 8.66

    if tier == "Large standard":
        if ounces <= 4:
            return 7.56
        if ounces <= 8:
            return 7.72
        if ounces <= 12:
            return 8.61
        if ounces <= 16:
            return 8.93
        if pounds <= 2:
            return 10.64
        if pounds <= 3:
            return 11.75
        if pounds <= 20:
            return 11.75 + 0.70 * (pounds - 3)

    if tier == "Small bulky":
        if pounds <= 30:
            return 18.08 + 0.75 * max(0, pounds - 2)
        if pounds <= 50:
            return 39.13 + 0.75 * (pounds - 30)

    if tier == "Large bulky":
        if pounds <= 30:
            return 18.43 + 0.77 * max(0, pounds - 2)
        if pounds <= 50:
            return 39.89 + 0.77 * (pounds - 30)

    if tier == "Extra large":
        if pounds <= 50:
            return 32.17 + 0.62 * max(0, pounds - 1)
        if pounds <= 70:
            return 62.64 + 1.01 * max(0, pounds - 51)
        if pounds <= 150:
            return 84.66 + 1.41 * max(0, pounds - 71)
        return 253.97 + 1.69 * max(0, pounds - 151)

    return np.nan


# --------------------------------------------------
# 5. APPLY FULFILLMENT FEES
# --------------------------------------------------

df["mcf_base_fee_usd"] = [
    mcf_base_fee(tier, pounds, ounces)
    for tier, pounds, ounces in zip(
        df["estimated_amazon_size_tier"],
        df["rounded_weight_lb"],
        df["rounded_weight_oz"],
    )
]

df["mcf_fuel_surcharge_usd"] = (
    df["mcf_base_fee_usd"] * FUEL_SURCHARGE
)

df["mcf_fulfillment_fee_usd"] = (
    df["mcf_base_fee_usd"]
    + df["mcf_fuel_surcharge_usd"]
)

df["mcf_pricing_status"] = np.where(
    df["mcf_fulfillment_fee_usd"].notna(),
    "Estimated - non-peak standard",
    "Not priced",
)

# --------------------------------------------------
# 6. SUMMARIZE BY SIZE TIER
# --------------------------------------------------

summary = (
    df.groupby("estimated_amazon_size_tier")
    .agg(
        shipments=("order_id", "size"),
        average_base_fee_usd=(
            "mcf_base_fee_usd", "mean"
        ),
        average_total_fee_usd=(
            "mcf_fulfillment_fee_usd", "mean"
        ),
        median_total_fee_usd=(
            "mcf_fulfillment_fee_usd", "median"
        ),
        total_fulfillment_usd=(
            "mcf_fulfillment_fee_usd", "sum"
        ),
    )
    .reset_index()
)

summary["percent_of_shipments"] = (
    100 * summary["shipments"] / len(df)
)

# --------------------------------------------------
# 7. MONTHLY MERCHANT FULFILLMENT COSTS
# --------------------------------------------------

merchant_month = (
    df.groupby(["seller_id", "purchase_month"])
    .agg(
        shipments=("order_id", "size"),
        estimated_mcf_fees_usd=(
            "mcf_fulfillment_fee_usd", "sum"
        ),
        average_mcf_fee_usd=(
            "mcf_fulfillment_fee_usd", "mean"
        ),
    )
    .reset_index()
)

# --------------------------------------------------
# 8. SAVE OUTPUT FILES
# --------------------------------------------------

files = {
    "mcf_fulfillment_costs.csv": df,
    "mcf_fulfillment_cost_summary.csv": summary,
    "mcf_monthly_merchant_costs.csv": merchant_month,
}

for name, frame in files.items():
    frame.to_csv(outputs / name, index=False)

# --------------------------------------------------
# 9. DISPLAY RESULTS
# --------------------------------------------------

print("\nSCRIPT 15: AMAZON MCF COST ESTIMATES")

print("\nRECORDS:", len(df))
print(
    "Records successfully priced:",
    df["mcf_fulfillment_fee_usd"].notna().sum()
)

print("\nMCF FEES BY ESTIMATED SIZE TIER")
print(summary.round(2).to_string(index=False))

print("\nOVERALL ESTIMATED FEES")
print(
    "Average fee: $",
    round(df["mcf_fulfillment_fee_usd"].mean(), 2)
)

print(
    "Median fee: $",
    round(df["mcf_fulfillment_fee_usd"].median(), 2)
)

print(
    "Total scenario fees: $",
    round(df["mcf_fulfillment_fee_usd"].sum(), 2)
)

print("\nMONTHLY MERCHANT RECORDS")
print(len(merchant_month))

print("\nIMPORTANT LIMITATIONS")
print("- Product measurements proxy packaged size.")
print("- Weight rounding is an approximation.")
print("- Fees represent non-peak standard delivery.")
print("- A 3.5% surcharge is included.")
print("- Inventory storage is excluded.")
print("- Inbound inventory transport is excluded.")
print("- Other applicable charges are excluded.")
print("- No historical Olist cost is reconstructed.")
print("- US dollar scenarios are not BRL expenses.")

print("\nSAVED FILES")
for name in files:
    print(outputs / name)

print("\nSCRIPT 15 COMPLETE")
