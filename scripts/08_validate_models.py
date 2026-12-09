
from pathlib import Path
import pandas as pd

from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
)

project = Path(
    r"C:\Users\kurti\OneDrive\Documents\delivery_capstone"
)
outputs = project / "outputs"

df = pd.read_csv(outputs / "merchant_month_model_data.csv")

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

# Chronological validation: final test months are excluded.
validation_start = pd.Period("2018-02", freq="M")
validation_end = pd.Period("2018-04", freq="M")

train = df[df["target_month"] < validation_start].copy()

validation = df[
    df["target_month"].between(
        validation_start, validation_end
    )
].copy()

if train.empty or validation.empty:
    raise ValueError("Training or validation data is empty.")

if train[predictors].isna().all().any():
    raise ValueError("A predictor has no training values.")

X_train = train[predictors]
y_train = train["next_month_orders"]

X_val = validation[predictors]
y_val = validation["next_month_orders"]

models = {
    "Random forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        )),
    ]),
    "Gradient boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", HistGradientBoostingRegressor(
            max_iter=200,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        )),
    ]),
}

predictions = {
    "Baseline": validation["order_count"].to_numpy(
        dtype=float
    )
}

print("\nCHRONOLOGICAL VALIDATION")
print("Training:", train["target_month"].min(),
      "to", train["target_month"].max())
print("Validation:", validation["target_month"].min(),
      "to", validation["target_month"].max())
print("Training rows:", len(train))
print("Validation rows:", len(validation))

for name, model in models.items():
    print(f"\nTraining {name}...", flush=True)
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_val).clip(min=0)

rows = []

for name, predicted in predictions.items():
    mae = mean_absolute_error(y_val, predicted)
    rmse = root_mean_squared_error(y_val, predicted)

    absolute_error = abs(y_val.to_numpy() - predicted).sum()
    total_orders = y_val.sum()

    wape = (
        100 * absolute_error / total_orders
        if total_orders > 0 else float("nan")
    )

    rows.append({
        "model": name,
        "rows": len(validation),
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_percent": wape,
    })

metrics = pd.DataFrame(rows).sort_values("MAE")

metrics.to_csv(
    outputs / "validation_metrics.csv",
    index=False
)

validation_output = validation[
    ["seller_id", "target_month", "next_month_orders"]
].copy()

for name, predicted in predictions.items():
    column_name = (
        name.lower().replace(" ", "_") + "_prediction"
    )
    validation_output[column_name] = predicted

validation_output.to_csv(
    outputs / "validation_predictions.csv",
    index=False
)

print("\nVALIDATION RESULTS - LOWER IS BETTER")
print(metrics.round(3).to_string(index=False))
print("\nSaved validation metrics and predictions.")
