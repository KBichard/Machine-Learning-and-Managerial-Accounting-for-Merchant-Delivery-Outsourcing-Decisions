
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. PROJECT PATHS AND DATA
# --------------------------------------------------

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)
outputs = project / "outputs"
outputs.mkdir(exist_ok=True)

df = pd.read_csv(outputs / "merchant_month_model_data.csv")

df["purchase_month"] = pd.PeriodIndex(
    df["purchase_month"], freq="M"
)
df["target_month"] = pd.PeriodIndex(
    df["target_month"], freq="M"
)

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
# 2. DATA VALIDATION
# --------------------------------------------------

if df.duplicated(["seller_id", "purchase_month"]).any():
    raise ValueError("Duplicate merchant-month records found.")

if (df["target_month"] != df["purchase_month"] + 1).any():
    raise ValueError("Target month must be one month ahead.")

if df["next_month_orders"].isna().any():
    raise ValueError("Missing forecasting outcomes.")

if (df["next_month_orders"] < 0).any():
    raise ValueError("Negative order counts found.")

missing_columns = [
    col for col in predictors if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing predictor columns: {missing_columns}"
    )


# --------------------------------------------------
# 3. FINAL CHRONOLOGICAL SPLIT
# --------------------------------------------------

test_start = pd.Period("2018-05", freq="M")
test_end = pd.Period("2018-07", freq="M")

train = df[df["target_month"] < test_start].copy()

test = df[
    df["target_month"].between(test_start, test_end)
].copy()

if train.empty or test.empty:
    raise ValueError("Training or test dataset is empty.")

if train[predictors].isna().all().any():
    raise ValueError("A predictor has no training values.")

print("\nFINAL CHRONOLOGICAL SPLIT")
print(
    "Training:",
    train["target_month"].min(),
    "to",
    train["target_month"].max(),
)
print(
    "Testing:",
    test["target_month"].min(),
    "to",
    test["target_month"].max(),
)
print("Training rows:", len(train))
print("Testing rows:", len(test))


# --------------------------------------------------
# 4. DEFINE FORECASTING MODELS
# --------------------------------------------------

models = {
    "Random forest": Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "model",
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]),
    "Gradient boosting": Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
        (
            "model",
            HistGradientBoostingRegressor(
                max_iter=200,
                max_leaf_nodes=15,
                l2_regularization=1.0,
                random_state=42,
            ),
        ),
    ]),
}

X_train = train[predictors]
y_train = train["next_month_orders"]

X_test = test[predictors]
y_test = test["next_month_orders"]


# --------------------------------------------------
# 5. GENERATE FINAL FORECASTS
# --------------------------------------------------

# Baseline: assume next month's demand equals
# the current month's observed orders.
test["baseline_prediction"] = (
    test["order_count"].astype(float)
)

for name, model in models.items():
    print(f"\nTraining {name}...", flush=True)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Negative demand is not meaningful.
    predictions = np.maximum(predictions, 0)

    column = (
        name.lower().replace(" ", "_")
        + "_prediction"
    )

    test[column] = predictions


# --------------------------------------------------
# 6. EVALUATION METRICS
# --------------------------------------------------

model_columns = {
    "Baseline": "baseline_prediction",
    "Random forest": "random_forest_prediction",
    "Gradient boosting": "gradient_boosting_prediction",
}

metric_rows = []


def evaluate(label, subset):
    if subset.empty:
        return

    actual = subset["next_month_orders"].to_numpy()

    for name, column in model_columns.items():
        predicted = subset[column].to_numpy()

        mae = mean_absolute_error(
            actual, predicted
        )

        rmse = root_mean_squared_error(
            actual, predicted
        )

        total_orders = actual.sum()

        wape = (
            100 * np.abs(actual - predicted).sum()
            / total_orders
            if total_orders > 0
            else np.nan
        )

        metric_rows.append({
            "evaluation": label,
            "model": name,
            "rows": len(subset),
            "MAE": mae,
            "RMSE": rmse,
            "WAPE_percent": wape,
        })


evaluate("All test rows", test)

# Evaluate each test month separately.
for month, subset in test.groupby("target_month"):
    evaluate(str(month), subset)

# Additional merchant activity diagnostics.
evaluate(
    "Current month has orders",
    test[test["order_count"] > 0],
)

evaluate(
    "Current month has zero orders",
    test[test["order_count"] == 0],
)

# Evaluate merchants with meaningful upcoming demand.
# This is a diagnostic grouping based on realized outcomes,
# not a grouping available at prediction time.
evaluate(
    "Actual next month has orders",
    test[test["next_month_orders"] > 0],
)


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

metrics = pd.DataFrame(metric_rows)

metrics_file = (
    outputs / "final_forecast_metrics.csv"
)

predictions_file = (
    outputs / "final_forecast_predictions.csv"
)

metrics.to_csv(metrics_file, index=False)

test.to_csv(predictions_file, index=False)


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\nFINAL FORECAST RESULTS")
print("LOWER ERRORS ARE BETTER\n")

print(
    metrics.round(3).to_string(index=False)
)

print("\nSaved metrics to:")
print(metrics_file)

print("\nSaved predictions to:")
print(predictions_file)

print("\nSCRIPT 09 COMPLETE")
