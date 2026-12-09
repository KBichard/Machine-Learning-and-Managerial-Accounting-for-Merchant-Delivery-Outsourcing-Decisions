
from pathlib import Path
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. PROJECT PATHS AND FORECASTS
# --------------------------------------------------

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)
outputs = project / "outputs"
outputs.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    outputs / "local_delivery_cost_results.csv"
)

required = [
    "seller_id",
    "target_month",
    "baseline_prediction",
    "random_forest_prediction",
    "gradient_boosting_prediction",
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

if df.duplicated(["seller_id", "target_month"]).any():
    raise ValueError("Duplicate merchant-target months.")

forecast_models = {
    "baseline": "baseline_prediction",
    "random_forest": "random_forest_prediction",
    "gradient_boosting": "gradient_boosting_prediction",
}

for col in forecast_models.values():
    df[col] = pd.to_numeric(df[col], errors="coerce")
    if not np.isfinite(df[col]).all():
        raise ValueError(f"Nonfinite predictions: {col}")
    if (df[col] < 0).any():
        raise ValueError(f"Negative predictions: {col}")

# --------------------------------------------------
# 2. EXPECTED-CASE ASSUMPTIONS
# --------------------------------------------------

base = {
    "wage": 21.57,
    "burden": 0.429,
    "productivity": 3.0,
    "distance": 5.0,
    "vehicle_per_mile": 0.2404,
    "fixed_cost": 664.33,
    "outsource_base": 9.75,
    "outsource_extra": 0.75,
    "demand_multiplier": 1.0,
}

INCLUDED_MILES = 5.0
MAX_LOCAL_MILES = 15.0
COST_TOLERANCE = 0.01

# All low/high values are illustrative assumptions.
ranges = {
    "productivity": (2.0, 4.0),
    "distance": (3.0, 10.0),
    "wage": (18.0, 26.0),
    "burden": (0.30, 0.50),
    "vehicle_per_mile": (0.18, 0.35),
    "fixed_cost": (400.0, 1000.0),
    "outsource_base": (8.0, 13.0),
    "outsource_extra": (0.50, 1.00),
    "demand_multiplier": (0.75, 1.25),
}

# --------------------------------------------------
# 3. DEFINE SENSITIVITY SCENARIOS
# --------------------------------------------------

scenarios = [{
    "scenario": "Expected case",
    "scenario_type": "Expected",
    **base,
}]

# One variable changes at a time.
for variable, (low, high) in ranges.items():
    for label, value in [("Low", low), ("High", high)]:
        settings = base.copy()
        settings[variable] = value

        scenarios.append({
            "scenario": f"{variable} - {label}",
            "scenario_type": "One-at-a-time",
            **settings,
        })

# Combined scenarios: coherent illustrative
# settings that favor one alternative.
#
# Low-cost internal: lower labor/fixed costs,
# faster drivers, higher outsourcing charges.
#
# High-cost internal: opposite assumptions.
# These are stress tests, not probability estimates.

low_internal = base.copy()
low_internal.update({
    "wage": 18.0,
    "burden": 0.30,
    "productivity": 4.0,
    "distance": 5.0,
    "vehicle_per_mile": 0.18,
    "fixed_cost": 400.0,
    "outsource_base": 13.0,
    "outsource_extra": 1.00,
})

high_internal = base.copy()
high_internal.update({
    "wage": 26.0,
    "burden": 0.50,
    "productivity": 2.0,
    "distance": 5.0,
    "vehicle_per_mile": 0.35,
    "fixed_cost": 1000.0,
    "outsource_base": 8.0,
    "outsource_extra": 0.50,
})

scenarios.extend([
    {
        "scenario": "Combined - internal favorable",
        "scenario_type": "Combined",
        **low_internal,
    },
    {
        "scenario": "Combined - outsource favorable",
        "scenario_type": "Combined",
        **high_internal,
    },
])

scenario_table = pd.DataFrame(scenarios)

# --------------------------------------------------
# 4. CALCULATE COST COMPONENTS
# --------------------------------------------------

def get_unit_costs(settings):
    wage = settings["wage"]
    burden = settings["burden"]
    productivity = settings["productivity"]
    distance = settings["distance"]
    vehicle = settings["vehicle_per_mile"]
    outsource_base = settings["outsource_base"]
    extra_rate = settings["outsource_extra"]

    if productivity <= 0:
        raise ValueError("Productivity must be positive.")

    if not 0 < distance <= MAX_LOCAL_MILES:
        raise ValueError("Distance outside local scope.")

    if settings["fixed_cost"] < 0:
        raise ValueError("Fixed cost cannot be negative.")

    if settings["demand_multiplier"] < 0:
        raise ValueError("Invalid demand multiplier.")

    labor = wage * (1 + burden) / productivity
    vehicle_cost = vehicle * distance

    v_internal = labor + vehicle_cost

    extra_miles = max(0, distance - INCLUDED_MILES)

    v_outsource = (
        outsource_base + extra_rate * extra_miles
    )

    return labor, vehicle_cost, v_internal, v_outsource


def get_recommendations(q, settings):
    _, _, v_internal, v_outsource = get_unit_costs(
        settings
    )

    # Preserve the Script 10 assumption:
    # the fixed cost is avoidable at zero demand.
    fixed = np.where(
        q > 0, settings["fixed_cost"], 0.0
    )

    internal = fixed + q * v_internal
    outsource = q * v_outsource

    difference = internal - outsource

    recommendations = np.select(
        [
            difference > COST_TOLERANCE,
            difference < -COST_TOLERANCE,
        ],
        ["Outsource", "Internal delivery"],
        default="No cost preference",
    )

    savings = np.where(
        abs(difference) <= COST_TOLERANCE,
        0.0,
        abs(difference),
    )

    return internal, outsource, recommendations, savings


# --------------------------------------------------
# 5. BREAK-EVEN ANALYSIS BY SCENARIO
# --------------------------------------------------

break_even_rows = []

for settings in scenarios:
    labor, vehicle, vi, vo = get_unit_costs(settings)

    variable_difference = vo - vi

    if variable_difference > 0:
        break_even = (
            settings["fixed_cost"] / variable_difference
        )
        status = "Positive break-even"
    else:
        break_even = np.nan
        status = "No positive break-even"

    break_even_rows.append({
        "scenario": settings["scenario"],
        "scenario_type": settings["scenario_type"],
        "labor_per_order_usd": labor,
        "vehicle_per_order_usd": vehicle,
        "internal_variable_usd": vi,
        "outsource_variable_usd": vo,
        "variable_difference_usd": variable_difference,
        "fixed_cost_usd": settings["fixed_cost"],
        "break_even_orders": break_even,
        "break_even_status": status,
    })

break_even_df = pd.DataFrame(break_even_rows)

# --------------------------------------------------
# 6. RUN SCENARIOS ON MERCHANT FORECASTS
# --------------------------------------------------

summary_rows = []
detail_rows = []

for settings in scenarios:
    scenario_name = settings["scenario"]
    scenario_type = settings["scenario_type"]

    for model_name, forecast_col in forecast_models.items():
        q = (
            df[forecast_col].to_numpy(dtype=float)
            * settings["demand_multiplier"]
        )

        internal, outsource, rec, savings = (
            get_recommendations(q, settings)
        )

        summary_rows.append({
            "scenario": scenario_name,
            "scenario_type": scenario_type,
            "forecast_model": model_name,
            "merchant_months": len(df),
            "predicted_orders": q.sum(),
            "internal_recommendations": int(
                (rec == "Internal delivery").sum()
            ),
            "outsource_recommendations": int(
                (rec == "Outsource").sum()
            ),
            "no_preference": int(
                (rec == "No cost preference").sum()
            ),
            "total_internal_cost_usd": internal.sum(),
            "total_outsource_cost_usd": outsource.sum(),
            "cost_of_recommended_choices_usd": np.minimum(
                internal, outsource
            ).sum(),
            "estimated_avoidable_cost_usd": savings.sum(),
        })

        # Save merchant-level records only for the
        # primary baseline forecast, to keep the
        # detail output manageable.
        if model_name == "baseline":
            detail_rows.append(pd.DataFrame({
                "seller_id": df["seller_id"],
                "target_month": df["target_month"],
                "scenario": scenario_name,
                "scenario_type": scenario_type,
                "predicted_orders": q,
                "internal_cost_usd": internal,
                "outsource_cost_usd": outsource,
                "recommendation": rec,
                "potential_savings_usd": savings,
            }))

summary_df = pd.DataFrame(summary_rows)
detail_df = pd.concat(detail_rows, ignore_index=True)

# --------------------------------------------------
# 7. RECOMMENDATION STABILITY
# --------------------------------------------------

# Compare each scenario with the expected-case
# recommendation under the SAME forecast model.

stability_rows = []

expected = next(
    s for s in scenarios
    if s["scenario"] == "Expected case"
)

for model_name, forecast_col in forecast_models.items():
    base_q = df[forecast_col].to_numpy(dtype=float)

    _, _, expected_rec, _ = get_recommendations(
        base_q, expected
    )

    for settings in scenarios:
        scenario_q = (
            base_q * settings["demand_multiplier"]
        )

        _, _, scenario_rec, _ = get_recommendations(
            scenario_q, settings
        )

        changes = scenario_rec != expected_rec

        stability_rows.append({
            "forecast_model": model_name,
            "scenario": settings["scenario"],
            "scenario_type": settings["scenario_type"],
            "changed_recommendations": int(changes.sum()),
            "agreement_percent": (
                100 * (~changes).mean()
            ),
        })

stability_df = pd.DataFrame(stability_rows)

# --------------------------------------------------
# 8. MINIMUM ORDER-VOLUME DIAGNOSTIC
# --------------------------------------------------

# Random forest and gradient boosting can predict
# small positive fractions for inactive merchants.
#
# This additional diagnostic treats predictions
# below 1 order as zero, to test whether those
# small values artificially trigger fixed costs.
#
# This does not replace the original forecasts
# or their MAE/RMSE evaluation.

threshold_rows = []

for model_name, forecast_col in forecast_models.items():
    q_original = df[forecast_col].to_numpy(dtype=float)

    for threshold in [0.0, 1.0]:
        q = q_original.copy()

        if threshold > 0:
            q[q < threshold] = 0.0

        internal, outsource, rec, savings = (
            get_recommendations(q, base)
        )

        threshold_rows.append({
            "forecast_model": model_name,
            "minimum_order_threshold": threshold,
            "internal_recommendations": int(
                (rec == "Internal delivery").sum()
            ),
            "outsource_recommendations": int(
                (rec == "Outsource").sum()
            ),
            "no_preference": int(
                (rec == "No cost preference").sum()
            ),
            "estimated_avoidable_cost_usd": savings.sum(),
        })

threshold_df = pd.DataFrame(threshold_rows)

# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

files = {
    "local_sensitivity_scenarios.csv": scenario_table,
    "local_sensitivity_break_even.csv": break_even_df,
    "local_sensitivity_summary.csv": summary_df,
    "local_sensitivity_details.csv": detail_df,
    "local_sensitivity_stability.csv": stability_df,
    "local_sensitivity_thresholds.csv": threshold_df,
}

for filename, frame in files.items():
    frame.to_csv(outputs / filename, index=False)

# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\nSCRIPT 11: LOCAL DELIVERY SENSITIVITY")
print("Scenarios:", len(scenarios))
print("Merchant-month observations:", len(df))

print("\nBREAK-EVEN RESULTS")
print(
    break_even_df[
        [
            "scenario",
            "internal_variable_usd",
            "outsource_variable_usd",
            "break_even_orders",
        ]
    ].round(2).to_string(index=False)
)

print("\nBASELINE FORECAST: SCENARIO SUMMARY")
baseline_summary = summary_df[
    summary_df["forecast_model"] == "baseline"
]

print(
    baseline_summary[
        [
            "scenario",
            "internal_recommendations",
            "outsource_recommendations",
            "no_preference",
        ]
    ].to_string(index=False)
)

print("\nFORECAST MODEL THRESHOLD DIAGNOSTIC")
print(
    threshold_df.round(2).to_string(index=False)
)

print("\nRECOMMENDATION STABILITY: BASELINE")
print(
    stability_df[
        stability_df["forecast_model"] == "baseline"
    ][
        [
            "scenario",
            "changed_recommendations",
            "agreement_percent",
        ]
    ].round(2).to_string(index=False)
)

print("\nSAVED OUTPUT FILES")
for filename in files:
    print(outputs / filename)

print("\nSCRIPT 11 COMPLETE")
