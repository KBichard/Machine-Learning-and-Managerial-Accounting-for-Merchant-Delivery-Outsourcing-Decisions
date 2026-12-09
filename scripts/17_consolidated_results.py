
from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)

outputs = project / "outputs"
reports = project / "reports"
reports.mkdir(parents=True, exist_ok=True)


def load_csv(filename):
    path = outputs / filename

    if not path.exists():
        raise FileNotFoundError(
            f"Missing required file: {path}"
        )

    return pd.read_csv(path)


# --------------------------------------------------
# 2. LOAD COMPLETED RESEARCH RESULTS
# --------------------------------------------------

validation = load_csv("validation_metrics.csv")
forecast = load_csv("final_forecast_metrics.csv")

importance = load_csv("rf_feature_importance.csv")
active_importance = load_csv(
    "rf_feature_importance_active.csv"
)

local_summary = load_csv(
    "local_delivery_summary.csv"
)

sensitivity = load_csv(
    "local_sensitivity_summary.csv"
)

break_even = load_csv(
    "local_sensitivity_break_even.csv"
)

stability = load_csv(
    "local_sensitivity_stability.csv"
)

thresholds = load_csv(
    "local_sensitivity_thresholds.csv"
)

print("\nLOADED RESEARCH OUTPUTS")


# --------------------------------------------------
# 3. RQ1: FORECASTING ACCURACY
# --------------------------------------------------

rq1 = forecast[
    forecast["evaluation"] == "All test rows"
].copy()

rq1 = rq1[
    ["model", "rows", "MAE", "RMSE", "WAPE_percent"]
]

rq1 = rq1.sort_values("MAE").reset_index(drop=True)

# Monthly accuracy, separately from overall results.
monthly = forecast[
    forecast["evaluation"].astype(str).str.match(
        r"^\d{4}-\d{2}$"
    )
].copy()

monthly = monthly[
    ["evaluation", "model", "rows",
     "MAE", "RMSE", "WAPE_percent"]
]


# --------------------------------------------------
# 4. RQ2: MODEL COMPARISON
# --------------------------------------------------

validation_overall = validation[
    ["model", "rows", "MAE", "RMSE",
     "WAPE_percent"]
].copy()

validation_overall["period"] = (
    "Validation: 2018-02 to 2018-04"
)

test_overall = rq1.copy()
test_overall["period"] = (
    "Final test: 2018-05 to 2018-07"
)

rq2 = pd.concat(
    [validation_overall, test_overall],
    ignore_index=True
)

rq2 = rq2[
    ["period", "model", "rows",
     "MAE", "RMSE", "WAPE_percent"]
]

# Preserve the distinction between validation
# selection and final test evaluation.


# --------------------------------------------------
# 5. RQ3: RANDOM FOREST FEATURE IMPORTANCE
# --------------------------------------------------

rq3 = importance.copy()
rq3_active = active_importance.copy()

rq3["evaluation_group"] = "All test rows"
rq3_active["evaluation_group"] = (
    "Current-month active merchants"
)

combined_importance = pd.concat(
    [rq3, rq3_active],
    ignore_index=True
)

combined_importance = combined_importance[
    [
        "evaluation_group",
        "rank",
        "predictor",
        "mae_increase_mean",
        "mae_increase_std",
    ]
]


# --------------------------------------------------
# 6. RQ4: DELIVERY COST ANALYSIS
# --------------------------------------------------

rq4_local = local_summary.copy()

rq4_sensitivity = sensitivity[
    sensitivity["forecast_model"] == "baseline"
].copy()

rq4_break_even = break_even.copy()

rq4_stability = stability[
    stability["forecast_model"] == "baseline"
].copy()

rq4_thresholds = thresholds.copy()

# Identify scenarios that have a positive
# break-even point.
positive_break_even = rq4_break_even[
    rq4_break_even["break_even_orders"].notna()
    & (
        rq4_break_even["break_even_orders"]
        >= 0
    )
].copy()

# Report observed recommendation stability,
# rather than assigning statistical significance.
changed_scenarios = rq4_stability[
    rq4_stability["changed_recommendations"] > 0
].copy()


# --------------------------------------------------
# 7. OPTIONAL NATIONAL SHIPPING EXTENSION
# --------------------------------------------------

national_tables = {}

optional_files = {
    "Amazon_Shipping":
        "amazon_shipping_summary.csv",
    "MCF_Size_Tiers":
        "mcf_size_tier_summary.csv",
    "MCF_Costs":
        "mcf_fulfillment_cost_summary.csv",
}

for sheet_name, filename in optional_files.items():
    path = outputs / filename

    if path.exists():
        national_tables[sheet_name] = (
            pd.read_csv(path)
        )

# These national tables are descriptive or
# illustrative US rate scenarios, not verified
# historical Olist fulfillment expenses.


# --------------------------------------------------
# 8. CREATE RESEARCH NOTES
# --------------------------------------------------

notes = pd.DataFrame([
    {
        "topic": "Dataset",
        "interpretation":
            "Historical Olist merchant activity, "
            "with forecasts evaluated chronologically.",
    },
    {
        "topic": "Model selection",
        "interpretation":
            "The baseline was selected using "
            "chronological validation MAE.",
    },
    {
        "topic": "Test-set transparency",
        "interpretation":
            "Random Forest test performance was "
            "examined during exploratory development.",
    },
    {
        "topic": "Permutation importance",
        "interpretation":
            "Importance represents a change in "
            "forecast MAE, not a causal effect.",
    },
    {
        "topic": "Local distance",
        "interpretation":
            "Five-mile expected-case delivery "
            "distance is an illustrative assumption.",
    },
    {
        "topic": "Local fixed costs",
        "interpretation":
            "Fixed internal costs are assumed "
            "avoidable when predicted demand is zero.",
    },
    {
        "topic": "Forecast thresholds",
        "interpretation":
            "Minimum-order thresholding is a "
            "decision sensitivity diagnostic.",
    },
    {
        "topic": "Cost savings",
        "interpretation":
            "Estimated savings represent "
            "hypothetical cost differences, "
            "not realized merchant savings.",
    },
    {
        "topic": "National shipping",
        "interpretation":
            "US carrier and fulfillment rates "
            "are illustrative scenarios applied "
            "to historical Brazilian product data.",
    },
    {
        "topic": "Currencies",
        "interpretation":
            "BRL transaction values are not "
            "directly compared against USD costs.",
    },
])


# --------------------------------------------------
# 9. EXPORT CONSOLIDATED WORKBOOK
# --------------------------------------------------

excel_file = reports / "capstone_research_results.xlsx"

tables = {
    "RQ1_Forecast_Accuracy": rq1,
    "RQ1_Monthly_Accuracy": monthly,
    "RQ2_Model_Comparison": rq2,
    "RQ3_Feature_Importance": combined_importance,
    "RQ4_Local_Costs": rq4_local,
    "RQ4_Sensitivity": rq4_sensitivity,
    "RQ4_Break_Even": rq4_break_even,
    "RQ4_Stability": rq4_stability,
    "RQ4_Thresholds": rq4_thresholds,
    "Research_Notes": notes,
}

tables.update(national_tables)

with pd.ExcelWriter(
    excel_file,
    engine="openpyxl"
) as writer:

    for sheet_name, table in tables.items():
        table.to_excel(
            writer,
            sheet_name=sheet_name,
            index=False
        )

        worksheet = writer.sheets[sheet_name]
        worksheet.freeze_panes = "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        for column_cells in worksheet.columns:
            column_letter = column_cells[0].column_letter

            max_length = max(
                len(str(cell.value))
                if cell.value is not None else 0
                for cell in column_cells
            )

            worksheet.column_dimensions[
                column_letter
            ].width = min(max_length + 3, 65)


# --------------------------------------------------
# 10. EXPORT INDIVIDUAL TABLES
# --------------------------------------------------

csv_tables = {
    "results_rq1_forecasting.csv": rq1,
    "results_rq2_model_comparison.csv": rq2,
    "results_rq3_importance.csv": combined_importance,
    "results_rq4_break_even.csv": rq4_break_even,
    "results_rq4_stability.csv": rq4_stability,
}

for filename, table in csv_tables.items():
    table.to_csv(
        reports / filename,
        index=False
    )


# --------------------------------------------------
# 11. PRINT RESEARCH SUMMARY
# --------------------------------------------------

print("\nRQ1: FINAL FORECAST ACCURACY")
print(rq1.round(3).to_string(index=False))

print("\nRQ2: VALIDATION AND TEST COMPARISON")
print(rq2.round(3).to_string(index=False))

print("\nRQ3: TOP FIVE PREDICTORS")
print(
    rq3.head(5)
    .round(4)
    .to_string(index=False)
)

print("\nRQ4: POSITIVE BREAK-EVEN SCENARIOS")

if positive_break_even.empty:
    print("No positive break-even scenarios.")
else:
    print(
        positive_break_even[
            ["scenario", "break_even_orders"]
        ].round(2).to_string(index=False)
    )

print("\nRQ4: RECOMMENDATION CHANGES")

if changed_scenarios.empty:
    print("No recommendations changed.")
else:
    print(
        changed_scenarios[
            [
                "scenario",
                "changed_recommendations",
                "agreement_percent",
            ]
        ].round(2).to_string(index=False)
    )

print("\nEXPORTED WORKBOOK")
print(excel_file)

print("\nEXPORTED CSV TABLES")

for filename in csv_tables:
    print(reports / filename)

print("\nSCRIPT 17 COMPLETE")
