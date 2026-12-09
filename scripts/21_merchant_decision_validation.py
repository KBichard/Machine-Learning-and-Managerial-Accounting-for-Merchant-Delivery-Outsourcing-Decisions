"""Capstone Version 2: merchant-level delivery decision validation.

Uses the EXISTING February-April 2018 rolling-validation forecasts.
It does not train or tune a forecasting model, and does not touch final-test data.

Purpose:
  * Distinguish recently active merchants from merchants with no orders
    in the past three months (without asserting that the latter have closed).
  * Convert one-month-ahead demand predictions to illustrative local-delivery
    make-or-buy recommendations under two documented cost scenarios.
  * Compare the recommended decision with an ideal hindsight decision using
    the actual next-month order count, and calculate modeled decision regret.

Important: These are hypothetical USD cost scenarios applied to historical
Brazilian e-commerce DEMAND. Real courier distances, contracts, capacity,
start-up investments, and actual merchant operating costs are not observed.
This is NOT a validated capital-investment recommendation.

Run from project root:
    python scripts/21_merchant_decision_validation.py
Optional seller example:
    python scripts/21_merchant_decision_validation.py --seller SELLER_ID
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
OUTPUTS = PROJECT / "outputs"
PREDICTIONS = OUTPUTS / "rolling_validation_predictions.csv"
FEATURES = OUTPUTS / "merchant_month_model_data.csv"

MODELS = {
    "Baseline": "Baseline",
    "3-month average": "3-month average",
    "Random forest": "Random forest",
    "Gradient boosting": "Gradient boosting",
}

# Illustrative, pre-existing scenarios from scripts 10 and 11.
# All merchants receive the SAME hypothetical cost assumptions here;
# do NOT interpret this as their actual quotes or costs.
SCENARIOS = {
    "Expected case": dict(
        wage=21.57, payroll_burden=0.429, deliveries_per_hour=3.0,
        miles_per_delivery=5.0, vehicle_cost_per_mile=0.2404,
        fixed_monthly_cost=664.33, outsource_base_price=9.75,
        outsource_extra_per_mile=0.75,
    ),
    "Combined internal-favorable": dict(
        wage=18.0, payroll_burden=0.30, deliveries_per_hour=4.0,
        miles_per_delivery=5.0, vehicle_cost_per_mile=0.18,
        fixed_monthly_cost=400.0, outsource_base_price=13.0,
        outsource_extra_per_mile=1.00,
    ),
}


def unit_costs(s):
    if (s["deliveries_per_hour"] <= 0 or s["miles_per_delivery"] <= 0
            or s["miles_per_delivery"] > 15 or s["fixed_monthly_cost"] < 0):
        raise ValueError("Invalid illustrative cost assumptions.")
    internal = (s["wage"] * (1 + s["payroll_burden"])
                / s["deliveries_per_hour"]
                + s["vehicle_cost_per_mile"] * s["miles_per_delivery"])
    outsource = (s["outsource_base_price"]
                 + s["outsource_extra_per_mile"]
                 * max(0, s["miles_per_delivery"] - 5))
    return internal, outsource


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seller", help="Optional seller ID to show as a specific example")
    args = parser.parse_args()

    for p in (PREDICTIONS, FEATURES):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input: {p}")

    preds = pd.read_csv(PREDICTIONS, dtype={"seller_id": "string"})
    features = pd.read_csv(FEATURES, dtype={"seller_id": "string"})
    keys = ["seller_id", "purchase_month", "target_month"]
    required_pred = keys + ["next_month_orders", *MODELS]
    required_feat = keys + ["orders_trailing_3month_avg"]
    for name, frame, required in [
        ("predictions", preds, required_pred), ("features", features, required_feat)
    ]:
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} missing columns: {sorted(missing)}")
        if frame.duplicated(keys).any():
            raise ValueError(f"Duplicate merchant-month keys in {name}")

    # Require validation period only. This prevents accidental use of final-test months.
    expected_months = {"2018-02", "2018-03", "2018-04"}
    if set(preds["target_month"].unique()) != expected_months:
        raise ValueError("Expected ONLY February-April 2018 validation predictions")

    cols = keys + ["orders_trailing_3month_avg"]
    df = preds.merge(features[cols], on=keys, how="left", validate="one_to_one",
                     indicator=True)
    if (df["_merge"] != "both").any():
        raise ValueError("Some validation forecasts did not match the feature table")
    df = df.drop(columns="_merge")

    numeric_columns = ["next_month_orders", "orders_trailing_3month_avg", *MODELS]
    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if not np.isfinite(df[col]).all() or (df[col] < 0).any():
            raise ValueError(f"Invalid negative, missing, or infinite numbers in {col}")

    # Three-month mean includes prediction month's PRECEDING three months,
    # including the latest known purchase_month. Threshold > 0 means at least
    # one observed order in that known window.
    df["eligible_recent_activity"] = df["orders_trailing_3month_avg"] > 0
    df["activity_status"] = np.where(df["eligible_recent_activity"],
                                     "Recent orders (past 3 months)",
                                     "No orders in past 3 months")

    activity = (df.groupby("activity_status", as_index=False)
                .agg(merchant_months=("seller_id", "size"),
                     unique_merchants=("seller_id", "nunique"),
                     observed_next_month_orders=("next_month_orders", "sum")))
    activity.to_csv(OUTPUTS / "merchant_activity_validation.csv", index=False)

    active = df.loc[df["eligible_recent_activity"]].copy()
    all_details = []
    summaries = []

    for scenario_name, s in SCENARIOS.items():
        vi, vo = unit_costs(s)
        F = s["fixed_monthly_cost"]
        break_even = F / (vo - vi) if vo > vi else np.nan
        for model_name, pred_col in MODELS.items():
            q = active[pred_col].to_numpy(dtype=float)
            y = active["next_month_orders"].to_numpy(dtype=float)

            # Ex-ante decision: do we commit to internal delivery capacity
            # for the coming month, based on predicted order count?
            forecast_internal_cost = F + q * vi
            forecast_outsource_cost = q * vo
            choose_internal = (q > 0) & (forecast_internal_cost < forecast_outsource_cost)

            # Realized cost of the precommitted decision: fixed monthly cost
            # is incurred if internal operation was chosen, EVEN if actual
            # orders turn out to be zero.
            realized_chosen = np.where(choose_internal, F + y * vi, y * vo)

            # Hindsight oracle may select the less costly option *after*
            # observing actual demand. This is only a retrospective benchmark.
            oracle_internal = np.where(y > 0, F + y * vi, 0.0)
            oracle_outsource = y * vo
            realized_oracle = np.minimum(oracle_internal, oracle_outsource)
            regret = np.maximum(0.0, realized_chosen - realized_oracle)
            oracle_choose_internal = (y > 0) & (oracle_internal < oracle_outsource)

            temp = active[keys + ["next_month_orders", "activity_status"]].copy()
            temp["scenario"] = scenario_name
            temp["forecast_model"] = model_name
            temp["predicted_orders"] = q
            temp["break_even_orders"] = break_even
            temp["internal_cost_forecast_usd"] = forecast_internal_cost
            temp["outsource_cost_forecast_usd"] = forecast_outsource_cost
            temp["decision"] = np.where(choose_internal, "Internal delivery",
                                        "Outsource (no internal commitment)")
            temp["oracle_decision"] = np.where(oracle_choose_internal,
                                               "Internal delivery", "Outsource")
            temp["actual_cost_of_decision_usd"] = realized_chosen
            temp["actual_cost_of_oracle_usd"] = realized_oracle
            temp["modeled_decision_regret_usd"] = regret
            temp["decision_differs_from_oracle"] = (choose_internal != oracle_choose_internal)
            all_details.append(temp)

            summaries.append({
                "scenario": scenario_name, "forecast_model": model_name,
                "eligible_merchant_months": len(active),
                "distinct_merchants": active["seller_id"].nunique(),
                "internal_recommendations": int(choose_internal.sum()),
                "outsource_recommendations": int((~choose_internal).sum()),
                "wrong_hindsight_choice_count": int((choose_internal != oracle_choose_internal).sum()),
                "total_modeled_regret_usd": round(float(regret.sum()), 2),
                "mean_modeled_regret_usd_per_merchant_month": round(float(regret.mean()), 4),
                "MAE_eligible": round(float(np.abs(q - y).mean()), 4),
                "internal_variable_usd_per_order": round(vi, 4),
                "outsource_variable_usd_per_order": round(vo, 4),
                "fixed_internal_cost_usd_per_month": F,
                "break_even_orders": round(break_even, 4) if np.isfinite(break_even) else np.nan,
            })

    details = pd.concat(all_details, ignore_index=True)
    summary = pd.DataFrame(summaries)
    details.to_csv(OUTPUTS / "merchant_decision_validation_details.csv", index=False)
    summary.to_csv(OUTPUTS / "merchant_decision_validation_summary.csv", index=False)

    print("\nMERCHANT ACTIVITY — FEB-APR 2018 VALIDATION ONLY")
    print(activity.to_string(index=False))
    print("\nILLUSTRATIVE FINANCIAL DECISIONS — RECENTLY ACTIVE MERCHANT-MONTHS")
    print(summary[["scenario", "forecast_model", "eligible_merchant_months",
                   "internal_recommendations", "outsource_recommendations",
                   "wrong_hindsight_choice_count", "total_modeled_regret_usd",
                   "MAE_eligible", "break_even_orders"]].round(2).to_string(index=False))

    # Show an illustrative individual merchant, deterministic without asking
    # the user to find an ID. Can replace with --seller SELLER_ID.
    if args.seller:
        example = details[details["seller_id"] == args.seller]
        if example.empty:
            print(f"\nSeller '{args.seller}' has no eligible validation observation.")
        else:
            print(f"\nSELECTED MERCHANT {args.seller}")
    else:
        largest = active.sort_values(["Baseline", "seller_id"],
                                     ascending=[False, True]).iloc[0]
        example = details[(details["seller_id"] == largest["seller_id"])
                          & (details["target_month"] == largest["target_month"])]
        print("\nSAMPLE HIGH-DEMAND MERCHANT (selected by past-month demand)")
    if not example.empty:
        print(example[["seller_id", "target_month", "scenario", "forecast_model",
                       "predicted_orders", "next_month_orders", "decision",
                       "modeled_decision_regret_usd"]].round(2).to_string(index=False))

    print("\nSaved:")
    for filename in ["merchant_activity_validation.csv",
                     "merchant_decision_validation_summary.csv",
                     "merchant_decision_validation_details.csv"]:
        print(" ", OUTPUTS / filename)
    print("\nFinal May–July 2018 TEST months were NOT analyzed.")
    print("These are conditional, illustrative USD cost scenarios, not observed merchant costs.")


if __name__ == "__main__":
    main()
