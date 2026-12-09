"""Capstone Version 2: add Poisson count regression to rolling validation.

Place this file next to 18_rolling_validation.py in delivery_capstone/scripts/.
Run script 18 first, then run this script.

This script trains ONLY a new Poisson regression model. It reuses the
existing February-April 2018 predictions for the other four methods,
so Random Forest and Gradient Boosting need not be trained again.
It does not inspect the final May-July 2018 test period or overwrite
any of the original analysis files.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

project = Path(__file__).resolve().parent.parent
outputs = project / "outputs"

model_data_path = outputs / "merchant_month_model_data.csv"
previous_predictions_path = outputs / "rolling_validation_predictions.csv"
for file_path in [model_data_path, previous_predictions_path]:
    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}. Run script 18 first.")

data = pd.read_csv(model_data_path)
existing = pd.read_csv(previous_predictions_path)

# Use exactly the original 15 predictors for a comparable experiment.
predictors = [
    "order_count", "orders_previous_month", "orders_trailing_3month_avg",
    "orders_change_from_previous_month", "merchandise_value_brl",
    "avg_merchandise_per_order_brl", "freight_value_brl",
    "unique_customers", "selling_days", "unique_products",
    "avg_distance_km", "customer_zip_hhi", "distance_coverage",
    "target_calendar_month", "target_calendar_year",
]

original_models = ["Baseline", "3-month average", "Random forest", "Gradient boosting"]
needed = ["seller_id", "target_month", "next_month_orders", *predictors]
missing = sorted(set(needed) - set(data.columns))
if missing:
    raise ValueError(f"Missing columns in model dataset: {missing}")
missing = sorted(set(["seller_id", "target_month", "next_month_orders", *original_models]) - set(existing.columns))
if missing:
    raise ValueError(f"Missing columns in script 18 predictions: {missing}")

if data.duplicated(["seller_id", "target_month"]).any():
    raise ValueError("Duplicate seller/target-month pairs in model data.")
if existing.duplicated(["seller_id", "target_month"]).any():
    raise ValueError("Duplicate seller/target-month pairs in previous predictions.")
if data["next_month_orders"].isna().any() or (data["next_month_orders"] < 0).any():
    raise ValueError("Invalid target order counts.")

folds = ["2018-02", "2018-03", "2018-04"]
if set(existing["target_month"].unique()) != set(folds):
    raise ValueError("Script 18 predictions should contain only Feb-Apr 2018.")

prediction_parts = []

for month in folds:
    # Growing window: only earlier target months may enter training.
    train = data.loc[data["target_month"] < month].copy()
    val = data.loc[data["target_month"] == month].copy()
    if train.empty or val.empty:
        raise ValueError(f"Empty training or validation rows for {month}.")
    if train[predictors].isna().all().any():
        raise ValueError(f"A training predictor is entirely missing for {month}.")

    # Poisson regression models the expected COUNT using an exponential link.
    # Imputation and scaling are learned from this fold's training rows only.
    poisson = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", PoissonRegressor(alpha=1.0, max_iter=1000)),
    ])

    print(f"\n{month}: training Poisson regression on {len(train):,} rows; "
          f"validating on {len(val):,} rows", flush=True)
    poisson.fit(train[predictors], train["next_month_orders"])

    part = val[["seller_id", "target_month"]].copy()
    part["Poisson regression"] = poisson.predict(val[predictors])
    prediction_parts.append(part)

poisson_preds = pd.concat(prediction_parts, ignore_index=True)

# Reuse earlier predictions and verify that rows and targets still align.
combined = existing.merge(
    poisson_preds, on=["seller_id", "target_month"],
    how="left", validate="one_to_one", indicator=True,
)
if len(combined) != len(poisson_preds) or (combined["_merge"] != "both").any():
    raise ValueError("Mismatch between script 18 and Poisson validation rows.")
combined = combined.drop(columns="_merge")
if combined["Poisson regression"].isna().any():
    raise ValueError("Missing Poisson predictions after merging.")

model_names = [*original_models, "Poisson regression"]

def score(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "rows": len(actual),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "WAPE_percent": (
            100.0 * np.abs(actual - predicted).sum() / actual.sum()
            if actual.sum() > 0 else np.nan
        ),
        "bias_pred_minus_actual": float(np.mean(predicted - actual)),
    }

results = []
subsets = [("All validation folds", combined)]
subsets += [(m, combined.loc[combined["target_month"] == m]) for m in folds]
for label, subset in subsets:
    for model_name in model_names:
        results.append({
            "evaluation": label,
            "model": model_name,
            **score(subset["next_month_orders"], subset[model_name]),
        })

metrics = pd.DataFrame(results)
metrics_path = outputs / "rolling_validation_with_poisson_metrics.csv"
predictions_path = outputs / "rolling_validation_with_poisson_predictions.csv"
metrics.to_csv(metrics_path, index=False)
combined.to_csv(predictions_path, index=False)

print("\nPOOLED FEB-APR 2018 VALIDATION (lower MAE/RMSE/WAPE is better)")
print(metrics.loc[metrics["evaluation"] == "All validation folds"]
      .round(3).to_string(index=False))
print("\nSaved:", metrics_path.name)
print("Saved:", predictions_path.name)
print("May-July 2018 FINAL TEST was NOT evaluated.")
