from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)
outputs = project / "outputs"

df = pd.read_csv(outputs / "merchant_month_model_data.csv")

df["purchase_month"] = pd.PeriodIndex(df["purchase_month"], freq="M")
df["target_month"] = pd.PeriodIndex(df["target_month"], freq="M")

if df.duplicated(["seller_id", "purchase_month"]).any():
    raise ValueError("Duplicate merchant-month records found.")

if (df["target_month"] != df["purchase_month"] + 1).any():
    raise ValueError("The target must be exactly one month ahead.")

if df["next_month_orders"].isna().any():
    raise ValueError("Missing forecast outcomes found.")

# Explicit predictor list prevents accidental use of future outcomes.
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

# Split by the month being predicted, never randomly.
test_start = pd.Period("2018-05", freq="M")
test_end = pd.Period("2018-07", freq="M")

train = df[df["target_month"] < test_start].copy()
test = df[df["target_month"].between(test_start, test_end)].copy()

if train.empty or test.empty:
    raise ValueError("Training or test data is empty.")

if train[predictors].isna().all().any():
    raise ValueError("A predictor has no observed training values.")

print("\nCHRONOLOGICAL SPLIT")
print(
    "Training target months:",
    train["target_month"].min(), "to", train["target_month"].max()
)
print(
    "Testing target months:",
    test["target_month"].min(), "to", test["target_month"].max()
)
print("Training rows:", len(train))
print("Testing rows:", len(test))

# Settings chosen before examining test performance.
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ("forest", RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

print("\nTraining random forest...", flush=True)
model.fit(train[predictors], train["next_month_orders"])

# Baseline: next month's forecast equals the current month's count.
test["baseline_prediction"] = test["order_count"].astype(float)
test["rf_prediction"] = model.predict(test[predictors])

# Keep fractional predictions when calculating forecast errors.
metric_rows = []

def score_subset(label, subset):
    if subset.empty:
        return

    for model_name, prediction_column in [
        ("Baseline", "baseline_prediction"),
        ("Random forest", "rf_prediction"),
    ]:
        metric_rows.append({
            "evaluation": label,
            "model": model_name,
            "rows": len(subset),
            "MAE": mean_absolute_error(
                subset["next_month_orders"], subset[prediction_column]
            ),
            "RMSE": root_mean_squared_error(
                subset["next_month_orders"], subset[prediction_column]
            ),
        })

score_subset("All test rows", test)

for month, subset in test.groupby("target_month"):
    score_subset(str(month), subset)

# Show whether results differ for months with and without current orders.
score_subset("Current month has orders", test[test["order_count"] > 0])
score_subset("Current month has zero orders", test[test["order_count"] == 0])

metrics = pd.DataFrame(metric_rows)

metrics_file = outputs / "forecast_metrics.csv"
predictions_file = outputs / "test_predictions.csv"

metrics.to_csv(metrics_file, index=False)
test.to_csv(predictions_file, index=False)

print("\nFORECAST RESULTS — LOWER ERRORS ARE BETTER")
print(metrics.round(3).to_string(index=False))

print("\nSaved metrics to:", metrics_file)
print("Saved predictions to:", predictions_file)