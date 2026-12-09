
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)

outputs = project / "outputs"
outputs.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    outputs / "merchant_month_model_data.csv"
)

df["purchase_month"] = pd.PeriodIndex(
    df["purchase_month"], freq="M"
)

df["target_month"] = pd.PeriodIndex(
    df["target_month"], freq="M"
)

# --------------------------------------------------
# 2. ORIGINAL MODEL PREDICTORS
# --------------------------------------------------

predictors = [
    "order_count",
    "orders_previous_month",
    "orders_trailing_3month_avg",
    "orders_change_from_previous_month",
    "merchandise_value_brl",
    "avg_merchandise_per_order_brl",
    "freight_value_brl",
    "unique_customers",
    "selling_days",
    "unique_products",
    "avg_distance_km",
    "customer_zip_hhi",
    "distance_coverage",
    "target_calendar_month",
    "target_calendar_year",
]

# --------------------------------------------------
# 3. VALIDATE DATA
# --------------------------------------------------

required = [
    "seller_id",
    "purchase_month",
    "target_month",
    "next_month_orders",
    *predictors,
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df.duplicated(
    ["seller_id", "purchase_month"]
).any():
    raise ValueError("Duplicate merchant-month records.")

if (
    df["target_month"]
    != df["purchase_month"] + 1
).any():
    raise ValueError("Target month mismatch.")

if df["next_month_orders"].isna().any():
    raise ValueError("Missing target values.")

# --------------------------------------------------
# 4. CHRONOLOGICAL SPLIT
# --------------------------------------------------

test_start = pd.Period("2018-05", freq="M")
test_end = pd.Period("2018-07", freq="M")

train = df[
    df["target_month"] < test_start
].copy()

test = df[
    df["target_month"].between(
        test_start, test_end
    )
].copy()

if train.empty or test.empty:
    raise ValueError("Empty training or testing data.")

if train[predictors].isna().all().any():
    raise ValueError(
        "At least one predictor lacks training data."
    )

X_train = train[predictors]
y_train = train["next_month_orders"]

X_test = test[predictors]
y_test = test["next_month_orders"]

print("\nFEATURE IMPORTANCE DATA")
print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Predictors:", len(predictors))

# --------------------------------------------------
# 5. TRAIN ORIGINAL RANDOM FOREST
# --------------------------------------------------

# Match the final Random Forest configuration
# used in Script 09.

model = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),
    (
        "forest",
        RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
    )
])

print("\nTraining Random Forest...", flush=True)

model.fit(X_train, y_train)

# --------------------------------------------------
# 6. CHECK ORIGINAL PREDICTION ACCURACY
# --------------------------------------------------

predictions = model.predict(X_test)

original_mae = mean_absolute_error(
    y_test, predictions
)

print("\nORIGINAL RANDOM FOREST MAE")
print(round(original_mae, 4))

# Confirm the model reproduces the final
# Random Forest result from Script 09.

if "final_forecast_predictions.csv" in [
    p.name for p in outputs.iterdir()
]:
    earlier = pd.read_csv(
        outputs / "final_forecast_predictions.csv"
    )

    if "rf_prediction" in earlier.columns:
        print(
            "Note: Older prediction naming detected."
        )

# --------------------------------------------------
# 7. PERMUTATION FEATURE IMPORTANCE
# --------------------------------------------------

# A predictor is shuffled to measure the increase
# in prediction error.
#
# Positive importance:
# Shuffling makes the model worse.
#
# Near-zero importance:
# Shuffling has little effect on MAE.
#
# Negative importance:
# Shuffling improves MAE in this evaluation.
#
# Five repetitions estimate variability.
# Importance is descriptive, not causal.

print(
    "\nCalculating permutation importance...",
    flush=True
)

importance = permutation_importance(
    model,
    X_test,
    y_test,
    scoring="neg_mean_absolute_error",
    n_repeats=5,
    random_state=42,
    n_jobs=1
)

importance_df = pd.DataFrame({
    "predictor": predictors,
    "mae_increase_mean": (
        importance.importances_mean
    ),
    "mae_increase_std": (
        importance.importances_std
    ),
})

importance_df = importance_df.sort_values(
    "mae_increase_mean",
    ascending=False
).reset_index(drop=True)

importance_df["rank"] = (
    np.arange(1, len(importance_df) + 1)
)

importance_df = importance_df[
    [
        "rank",
        "predictor",
        "mae_increase_mean",
        "mae_increase_std",
    ]
]

# --------------------------------------------------
# 8. ACTIVE MERCHANT DIAGNOSTIC
# --------------------------------------------------

# Current-month activity is known at forecast time.
# This checks whether feature importance differs
# among merchants with current orders.
#
# Use the same trained model. Do not refit.

active = test["order_count"] > 0

active_rows = int(active.sum())

active_importance_df = pd.DataFrame()

if active_rows > 0:
    print(
        "\nCalculating active-merchant importance...",
        flush=True
    )

    active_result = permutation_importance(
        model,
        X_test.loc[active],
        y_test.loc[active],
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=42,
        n_jobs=1
    )

    active_importance_df = pd.DataFrame({
        "predictor": predictors,
        "mae_increase_mean": (
            active_result.importances_mean
        ),
        "mae_increase_std": (
            active_result.importances_std
        ),
    })

    active_importance_df = (
        active_importance_df.sort_values(
            "mae_increase_mean",
            ascending=False
        ).reset_index(drop=True)
    )

    active_importance_df["rank"] = (
        np.arange(1, len(active_importance_df) + 1)
    )

    active_importance_df = active_importance_df[
        [
            "rank",
            "predictor",
            "mae_increase_mean",
            "mae_increase_std",
        ]
    ]

# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

importance_file = (
    outputs / "rf_feature_importance.csv"
)

active_file = (
    outputs / "rf_feature_importance_active.csv"
)

importance_df.to_csv(
    importance_file, index=False
)

if not active_importance_df.empty:
    active_importance_df.to_csv(
        active_file, index=False
    )

# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

print("\nRANDOM FOREST FEATURE IMPORTANCE")
print("Increase in MAE when shuffled.")
print("Higher positive values indicate greater")
print("reliance on the predictor.\n")

print(
    importance_df.round(4).to_string(
        index=False
    )
)

if not active_importance_df.empty:
    print("\nACTIVE MERCHANT FEATURE IMPORTANCE")
    print("Current-month order count > 0")
    print("Rows:", active_rows)

    print(
        active_importance_df.round(4).to_string(
            index=False
        )
    )

print("\nSAVED OUTPUTS")
print(importance_file)

if not active_importance_df.empty:
    print(active_file)

print("\nIMPORTANT INTERPRETATION NOTES")
print("- Importance measures changes in model MAE.")
print("- Results do not imply causation.")
print("- Correlated predictors can share importance.")
print("- Test data were previously examined.")
print("- Feature selection is not being repeated.")

print("\nSCRIPT 16 COMPLETE")
