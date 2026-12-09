"""Capstone Version 2: expanding-window, one-month-ahead validation.

Place this file in delivery_capstone/scripts/ and run it there.
Only 2018-02 through 2018-04 are evaluated; final test months
(2018-05 through 2018-07) are deliberately excluded.

This script compares the original three forecasting methods and adds a
simple three-month rolling-average baseline. No final-test data are used.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline

# The script belongs in the project's "scripts" folder.
project = Path(__file__).resolve().parent.parent
outputs = project / "outputs"
data_file = outputs / "merchant_month_model_data.csv"
if not data_file.exists():
    raise FileNotFoundError(f"Missing input file: {data_file}")

df = pd.read_csv(data_file)
df["purchase_month"] = pd.PeriodIndex(df["purchase_month"], freq="M")
df["target_month"] = pd.PeriodIndex(df["target_month"], freq="M")

predictors = [
    "order_count", "orders_previous_month", "orders_trailing_3month_avg",
    "orders_change_from_previous_month", "merchandise_value_brl",
    "avg_merchandise_per_order_brl", "freight_value_brl",
    "unique_customers", "selling_days", "unique_products",
    "avg_distance_km", "customer_zip_hhi", "distance_coverage",
    "target_calendar_month", "target_calendar_year",
]

if df.duplicated(["seller_id", "purchase_month"]).any():
    raise ValueError("Duplicate merchant-month rows found.")
if (df["target_month"] != df["purchase_month"] + 1).any():
    raise ValueError("Target month is not one month after predictor month.")
if df["next_month_orders"].isna().any() or (df["next_month_orders"] < 0).any():
    raise ValueError("Forecast outcomes contain missing or negative counts.")
missing = sorted(set(predictors).difference(df.columns))
if missing:
    raise ValueError(f"Predictor columns missing: {missing}")

folds = [pd.Period(m, freq="M") for m in ["2018-02", "2018-03", "2018-04"]]


def new_models():
    # A fresh pipeline for every fold: preprocessing is fitted on that
    # fold's training observations only, not the validation month.
    return {
        "Random forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=300, min_samples_leaf=2, random_state=42,
                n_jobs=-1,
            )),
        ]),
        "Gradient boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", HistGradientBoostingRegressor(
                max_iter=200, max_leaf_nodes=15,
                l2_regularization=1.0, random_state=42,
            )),
        ]),
    }


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    total = actual.sum()
    return {
        "rows": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "WAPE_percent": (100 * np.abs(actual - predicted).sum() / total
                         if total > 0 else np.nan),
        "bias_pred_minus_actual": (predicted - actual).mean(),
    }

prediction_parts = []
model_names = ["Baseline", "3-month average", "Random forest", "Gradient boosting"]

for month in folds:
    train = df.loc[df["target_month"] < month].copy()
    val = df.loc[df["target_month"] == month].copy()
    if train.empty or val.empty:
        raise ValueError(f"Fold {month}: empty training or validation dataset.")
    if train["target_month"].max() >= month:
        raise ValueError("Training data include the validation month or later.")
    if train[predictors].isna().all().any():
        raise ValueError(f"Fold {month}: a training predictor is entirely missing.")

    print(f"\n{month}: train on {len(train):,} earlier rows; "
          f"validate on {len(val):,} rows", flush=True)

    part = val[["seller_id", "purchase_month", "target_month",
                "order_count", "next_month_orders"]].copy()
    part["training_rows"] = len(train)
    part["Baseline"] = val["order_count"].to_numpy(dtype=float)
    part["3-month average"] = val["orders_trailing_3month_avg"].to_numpy(dtype=float)

    for name, pipeline in new_models().items():
        print(f"  Training {name}...", flush=True)
        pipeline.fit(train[predictors], train["next_month_orders"])
        part[name] = np.maximum(pipeline.predict(val[predictors]), 0.0)

    prediction_parts.append(part)

predictions = pd.concat(prediction_parts, ignore_index=True)

rows = []
for label, subset in [("All validation folds", predictions)] + [
    (str(month), predictions.loc[predictions["target_month"] == month])
    for month in folds
]:
    for name in model_names:
        rows.append({
            "evaluation": label,
            "model": name,
            **metrics(subset["next_month_orders"], subset[name]),
        })

scores = pd.DataFrame(rows)
scores.to_csv(outputs / "rolling_validation_metrics.csv", index=False)
predictions.to_csv(outputs / "rolling_validation_predictions.csv", index=False)

print("\nPOOLED FEB–APR 2018 VALIDATION (lower MAE/RMSE/WAPE is better)")
print(scores.loc[scores["evaluation"] == "All validation folds"]
      .round(3).to_string(index=False))
print("\nSaved: rolling_validation_metrics.csv")
print("Saved: rolling_validation_predictions.csv")
print("The May–July 2018 final test period was NOT evaluated.")
