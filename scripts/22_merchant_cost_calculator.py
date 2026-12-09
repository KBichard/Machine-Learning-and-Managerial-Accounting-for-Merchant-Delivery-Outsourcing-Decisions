"""Capstone Version 2: interactive merchant delivery COST calculator.

Demonstrates a *per-merchant* operating decision using either:
  (1) one previously generated FEB-APR 2018 validation forecast, or
  (2) a manually entered next-month demand forecast.

The Olist example is historical Brazilian demand. All cost rates are illustrative
U.S. dollar scenarios unless replaced with a merchant's own inputs.

This is a monthly operating-cost illustration, NOT a completed fleet-investment,
route-feasibility, or production forecasting system. The proposed capacity limit
is optional; omitting it means capacity has NOT been checked.

Run from your project root:
    .\\.venv\\Scripts\\python.exe scripts\\22_merchant_cost_calculator.py
"""

from pathlib import Path
import math
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
OUTPUTS = PROJECT / "outputs"
FORECASTS = OUTPUTS / "rolling_validation_predictions.csv"
FEATURES = OUTPUTS / "merchant_month_model_data.csv"

MODELS = {
    "1": ("Last-month baseline", "Baseline"),
    "2": ("Three-month average", "3-month average"),
    "3": ("Random Forest", "Random forest"),
    "4": ("Gradient Boosting", "Gradient boosting"),
}

SCENARIOS = {
    "1": ("Expected case", {
        "wage": 21.57, "burden_pct": 42.9, "productivity": 3.0,
        "distance": 5.0, "vehicle_mile": 0.2404, "fixed": 664.33,
        "outsource_base": 9.75, "extra_mile": 0.75,
    }),
    "2": ("Internal-favorable stress test", {
        "wage": 18.0, "burden_pct": 30.0, "productivity": 4.0,
        "distance": 5.0, "vehicle_mile": 0.18, "fixed": 400.0,
        "outsource_base": 13.0, "extra_mile": 1.00,
    }),
}


def menu(prompt, valid, default):
    while True:
        response = input(f"{prompt} [{default}]: ").strip() or default
        if response in valid:
            return response
        print("Please enter one of:", ", ".join(valid))


def number(prompt, default=None, minimum=0, allow_blank=False):
    while True:
        suffix = " [blank = not verified]" if allow_blank else f" [{default}]"
        raw = input(f"{prompt}{suffix}: ").strip()
        if not raw and allow_blank:
            return None
        if not raw and default is not None:
            return float(default)
        try:
            value = float(raw)
            if math.isfinite(value) and value >= minimum:
                return value
        except ValueError:
            pass
        print(f"Enter a finite number >= {minimum}.")


def load_example():
    for path in (FORECASTS, FEATURES):
        if not path.is_file():
            raise FileNotFoundError(f"Missing input: {path}")
    p = pd.read_csv(FORECASTS, dtype={"seller_id": "string"})
    f = pd.read_csv(FEATURES, dtype={"seller_id": "string"})
    keys = ["seller_id", "purchase_month", "target_month"]
    for name, x, required in [
        ("forecast", p, keys + list(m for _, m in MODELS.values())),
        ("feature", f, keys + ["orders_trailing_3month_avg"]),
    ]:
        missing = set(required).difference(x.columns)
        if missing or x.duplicated(keys).any():
            raise ValueError(f"Invalid {name} table. Missing columns: {sorted(missing)}")
    if set(p["target_month"].unique()) != {"2018-02", "2018-03", "2018-04"}:
        raise ValueError("Expected only Feb-Apr 2018 validation predictions.")
    merged = p.merge(f[keys + ["orders_trailing_3month_avg"]],
                     on=keys, how="left", validate="one_to_one", indicator=True)
    if (merged["_merge"] != "both").any():
        raise ValueError("Unmatched merchant records")
    eligible = merged[merged["orders_trailing_3month_avg"] > 0].copy()
    if eligible.empty:
        raise ValueError("No recently active merchants found")
    # Choose a *historically observed* high-demand example, without using
    # the target month's actual order count to choose the example.
    sample = eligible.sort_values(["Baseline", "seller_id"],
                                  ascending=[False, True]).iloc[0]
    return sample


def costs(q, s, capacity):
    if s["productivity"] <= 0 or not (0 < s["distance"] <= 15):
        raise ValueError("Productivity must be positive and local distance 0-15 miles.")
    if not 0 <= s["burden_pct"] <= 300:
        raise ValueError("Payroll burden should be between 0% and 300%.")
    vi = s["wage"] * (1 + s["burden_pct"] / 100) / s["productivity"]
    vi += s["vehicle_mile"] * s["distance"]
    vo = s["outsource_base"] + s["extra_mile"] * max(0, s["distance"] - 5)
    internal = (s["fixed"] if q > 0 else 0) + q * vi
    outsource = q * vo
    breakeven = s["fixed"] / (vo - vi) if vo > vi else None
    capacity_ok = capacity is None or q <= capacity
    if q == 0:
        recommendation = "No deliveries forecast; do not commit to internal capacity"
        avoided_cost = 0.0
    elif not capacity_ok:
        recommendation = "Outsource (planned internal capacity insufficient)"
        avoided_cost = None  # Infeasible internal option is not a savings comparator.
    elif internal < outsource - 0.01:
        recommendation = "Internal delivery: lower modeled monthly operating cost"
        avoided_cost = outsource - internal
    elif outsource < internal - 0.01:
        recommendation = "Outsource: lower modeled monthly operating cost"
        avoided_cost = internal - outsource
    else:
        recommendation = "Approximately equal modeled monthly operating costs"
        avoided_cost = 0.0
    return vi, vo, internal, outsource, breakeven, recommendation, avoided_cost


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    print("\nMERCHANT DELIVERY DECISION CALCULATOR (PROTOTYPE)")
    print("Forecast + avoidable monthly operating costs -> conditional recommendation")
    print("This is NOT a capital-investment or validated real-world shipping quote.\n")
    source = menu("Demand: 1=historical validation example, 2=enter your own forecast",
                  ["1", "2"], "1")
    merchant_id = "MANUAL-DEMO"
    target_month = "User-specified"
    model = "Manual forecast input"
    if source == "1":
        ex = load_example()
        merchant_id = str(ex["seller_id"])
        target_month = str(ex["target_month"])
        print(f"\nExample seller: {merchant_id}")
        print(f"Predicting: {target_month}; last known month: {ex['purchase_month']}")
        print("Recently active in prior 3 months: Yes")
        for k, (label, column) in MODELS.items():
            print(f"  {k}: {label} -> {float(ex[column]):.2f} predicted orders")
        model_key = menu("Choose forecasting method", list(MODELS), "1")
        model, column = MODELS[model_key]
        q = float(ex[column])
    else:
        q = number("Forecast deliveries for next month", minimum=0)
    print(f"\nPredicted next-month deliveries: {q:.2f}")
    print("\nCost assumptions: 1=expected case, 2=internal-favorable, 3=custom")
    choice = menu("Choose scenario", ["1", "2", "3"], "1")
    if choice == "3":
        name = "Custom merchant inputs"
        # Start with defaults, but ask user to explicitly confirm or change each.
        s = dict(SCENARIOS["1"][1])
        names = [
            ("wage", "Driver hourly wage (USD)", 0),
            ("burden_pct", "Payroll tax/benefit burden (%)", 0),
            ("productivity", "Deliveries per paid driver hour", 0.001),
            ("distance", "Average local miles per delivery (maximum 15)", 0.001),
            ("vehicle_mile", "Vehicle variable cost per mile (USD)", 0),
            ("fixed", "Avoidable fixed internal cost per month (USD)", 0),
            ("outsource_base", "Outsourcing base charge per delivery (USD)", 0),
            ("extra_mile", "Outsource surcharge per mile beyond 5 miles", 0),
        ]
        for key, label, lower in names:
            s[key] = number(label, s[key], minimum=lower)
    else:
        name, template = SCENARIOS[choice]
        s = dict(template)
    capacity = number("Internal capacity limit, deliveries/month", allow_blank=True,
                      minimum=0)
    vi, vo, internal, outsource, breakeven, recommendation, savings = costs(q, s, capacity)
    print("\n" + "=" * 70)
    print(f"MERCHANT: {merchant_id} | FORECAST MONTH: {target_month}")
    print(f"FORECAST: {q:.2f} deliveries | MODEL: {model}")
    print(f"SCENARIO: {name}")
    print(f"Internal variable cost/delivery: ${vi:,.2f}")
    print(f"Outsource variable cost/delivery: ${vo:,.2f}")
    print(f"Internal TOTAL/month: ${internal:,.2f} (includes avoidable fixed cost)")
    print(f"Outsource TOTAL/month: ${outsource:,.2f}")
    print("Break-even forecast volume: " +
          (f"{breakeven:,.2f} deliveries/month" if breakeven is not None
           else "None: internal variable cost is not lower"))
    print("Internal capacity: " +
          ("NOT VERIFIED" if capacity is None else f"{capacity:,.2f} deliveries/month"))
    print(f"RECOMMENDATION: {recommendation}")
    if savings is not None:
        print(f"Modeled monthly cost difference: ${savings:,.2f}")
    else:
        print("Modeled savings not reported: one option is capacity-infeasible")
    print("=" * 70)
    print("Illustrative USD scenario; historical Olist orders are Brazilian marketplace")
    print("demand, not confirmed completed local deliveries. Real costs, route")
    print("feasibility, peak-day staffing, service quality, capital investment, and")
    print("uncertainty must be evaluated before an actual investment decision.")
    output = OUTPUTS / "merchant_calculator_last_result.csv"
    pd.DataFrame([{
        "merchant_id": merchant_id, "target_month": target_month, "model": model,
        "scenario": name, "forecast_orders": q,
        "internal_unit_variable_cost_usd": vi,
        "outsource_unit_cost_usd": vo,
        "internal_monthly_cost_usd": internal,
        "outsource_monthly_cost_usd": outsource,
        "break_even_orders": breakeven,
        "capacity_limit_orders": capacity,
        "recommendation": recommendation,
        "modeled_cost_difference_usd": savings,
    }]).to_csv(output, index=False)
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
