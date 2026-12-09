r"""Capstone Version 2, step 20: Check whether Poisson fits sparse order counts.

Run AFTER scripts 18 and 19:
    .\.venv\Scripts\python.exe scripts\20_count_model_diagnostics.py

Uses only historical training data and Feb-Apr 2018 validation predictions.
Does NOT use May-Jul 2018 final test months, refit models, or overwrite old outputs.
"""
from pathlib import Path
import numpy as np
import pandas as pd

project = Path(__file__).resolve().parent.parent
outputs = project / "outputs"
raw_path = outputs / "merchant_month_model_data.csv"
pred_path = outputs / "rolling_validation_with_poisson_predictions.csv"

for path in (raw_path, pred_path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")

data = pd.read_csv(raw_path)
pred = pd.read_csv(pred_path)
required = {"target_month", "next_month_orders"}
if not required.issubset(data.columns):
    raise ValueError(f"Missing dataset columns: {required - set(data.columns)}")
required_pred = {"target_month", "next_month_orders", "Poisson regression"}
if not required_pred.issubset(pred.columns):
    raise ValueError(f"Missing predictions columns: {required_pred - set(pred.columns)}")
if pred[["next_month_orders", "Poisson regression"]].isna().any().any():
    raise ValueError("Missing observed counts or Poisson predictions")
if (pred["Poisson regression"] < 0).any():
    raise ValueError("Negative Poisson-predicted mean")

folds = ["2018-02", "2018-03", "2018-04"]
if set(pred["target_month"].unique()) != set(folds):
    raise ValueError("Predictions must include February-April 2018 only")

train_rows = []
validation_rows = []
for month in folds:
    ytrain = data.loc[data["target_month"] < month, "next_month_orders"].to_numpy(dtype=float)
    if len(ytrain) < 2 or (ytrain < 0).any():
        raise ValueError(f"Invalid training counts for {month}")
    mean = float(ytrain.mean())
    variance = float(ytrain.var(ddof=1))
    train_rows.append({
        "fold": month,
        "training_rows": len(ytrain),
        "mean_orders": mean,
        "variance_orders": variance,
        "variance_to_mean": variance / mean if mean > 0 else np.nan,
        "observed_zero_percent": 100 * float(np.mean(ytrain == 0)),
    })

    val = pred.loc[pred["target_month"] == month]
    if val.empty:
        raise ValueError(f"Missing validation predictions for {month}")
    y = val["next_month_orders"].to_numpy(dtype=float)
    mu = val["Poisson regression"].to_numpy(dtype=float)
    # For a Poisson variable of expected count mu, P(Y=0) = exp(-mu).
    # Averaging these probabilities gives the model's expected zero share.
    validation_rows.append({
        "fold": month,
        "validation_rows": len(y),
        "actual_mean_orders": float(y.mean()),
        "poisson_pred_mean_orders": float(mu.mean()),
        "observed_zero_percent": 100 * float(np.mean(y == 0)),
        "poisson_expected_zero_percent": 100 * float(np.exp(-mu).mean()),
        "zero_share_gap_pp": 100 * float(np.mean(y == 0) - np.exp(-mu).mean()),
    })

summary = pred
observed = summary["next_month_orders"].to_numpy(dtype=float)
means = summary["Poisson regression"].to_numpy(dtype=float)
validation_rows.append({
    "fold": "All validation folds",
    "validation_rows": len(summary),
    "actual_mean_orders": float(observed.mean()),
    "poisson_pred_mean_orders": float(means.mean()),
    "observed_zero_percent": 100 * float(np.mean(observed == 0)),
    "poisson_expected_zero_percent": 100 * float(np.exp(-means).mean()),
    "zero_share_gap_pp": 100 * float(np.mean(observed == 0) - np.exp(-means).mean()),
})

training_diagnostics = pd.DataFrame(train_rows)
validation_diagnostics = pd.DataFrame(validation_rows)
training_diagnostics.to_csv(outputs / "count_training_dispersion.csv", index=False)
validation_diagnostics.to_csv(outputs / "poisson_zero_calibration.csv", index=False)

print("\nTRAINING-SET COUNT DISPERSION")
print(training_diagnostics.round(3).to_string(index=False))
print("\nOUT-OF-SAMPLE POISSON ZERO-ORDER CALIBRATION")
print(validation_diagnostics.round(3).to_string(index=False))
print("\nInterpretation:")
print("- Ratios far above 1 show large pooled count variation; seller differences")
print("  also contribute, so this alone does not prove conditional overdispersion.")
print("- Large positive zero-share gaps mean this fitted Poisson model")
print("  underestimates the chance of zero orders in validation months.")
print("- These checks motivate testing negative binomial or a two-stage model;")
print("  they do not guarantee either will improve forecast accuracy.")
print("\nSaved: count_training_dispersion.csv, poisson_zero_calibration.csv")
print("The May-July 2018 FINAL TEST was NOT evaluated.")
