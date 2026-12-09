
"""Interactive merchant delivery break-even calculator.

Compare internal delivery against a flat outsourced delivery price.
Run with:
python -m streamlit run scripts/23_flat_rate_breakeven_app.py
"""

from math import ceil, isfinite
import pandas as pd


def evaluate_costs(
    orders, distance_miles, deliveries_per_hour, hourly_wage,
    payroll_burden_pct, vehicle_cost_per_mile, fixed_monthly_cost,
    flat_outsource_price,
):
    """Calculate operating costs and break-even delivery volume."""

    values = [
        orders, distance_miles, deliveries_per_hour,
        hourly_wage, payroll_burden_pct, vehicle_cost_per_mile,
        fixed_monthly_cost, flat_outsource_price
    ]

    if not all(isfinite(float(v)) for v in values):
        raise ValueError("All inputs must be finite numbers.")

    if deliveries_per_hour <= 0 or any(v < 0 for v in values):
        raise ValueError(
            "Inputs must be nonnegative, with positive deliveries/hour."
        )

    # Internal labor expense per delivery
    labor_per_order = (
        hourly_wage * (1 + payroll_burden_pct / 100)
        / deliveries_per_hour
    )

    # Internal vehicle expense per delivery
    vehicle_per_order = vehicle_cost_per_mile * distance_miles

    # Total internal variable expense per delivery
    internal_variable = labor_per_order + vehicle_per_order

    # Outsourcing fee does not change with distance or volume
    outsourced_variable = flat_outsource_price

    # Internal fixed expenses are incurred only at positive demand
    internal_total = (
        (fixed_monthly_cost if orders > 0 else 0)
        + orders * internal_variable
    )

    outsourced_total = orders * outsourced_variable

    # Calculate break-even demand
    gap = outsourced_variable - internal_variable

    if gap > 0:
        break_even = fixed_monthly_cost / gap
    else:
        break_even = None

    # Determine the lower-cost alternative
    if orders == 0:
        decision = "No deliveries forecast"
    elif abs(internal_total - outsourced_total) <= 0.01:
        decision = "Approximately equal cost"
    elif internal_total < outsourced_total:
        decision = "Internal delivery has lower modeled cost"
    else:
        decision = "Outsourcing has lower modeled cost"

    return {
        "labor_per_order": labor_per_order,
        "vehicle_per_order": vehicle_per_order,
        "internal_variable": internal_variable,
        "outsourced_variable": outsourced_variable,
        "internal_total": internal_total,
        "outsourced_total": outsourced_total,
        "break_even": break_even,
        "decision": decision,
        "difference": abs(internal_total - outsourced_total),
    }


def main():
    import streamlit as st

    st.set_page_config(
        page_title="Merchant Delivery Break-Even",
        page_icon="🚚",
        layout="wide"
    )

    st.title("Merchant Delivery Break-Even Calculator")

    st.caption(
        "Illustrative monthly operating costs | "
        "Flat outsourced price per delivery | USD"
    )

    st.info(
        "Adjust distance, driver productivity, and monthly deliveries. "
        "The outsourced delivery price remains constant."
    )

    # --------------------------------------------------
    # 1. MERCHANT OPERATING COST ASSUMPTIONS
    # --------------------------------------------------

    with st.sidebar:
        st.header("Merchant Cost Assumptions")

        flat_price = st.number_input(
            "Fixed outsourced price ($/delivery)",
            min_value=0.0,
            max_value=200.0,
            value=9.75,
            step=0.25
        )

        wage = st.number_input(
            "Driver hourly wage ($/hour)",
            min_value=0.0,
            max_value=150.0,
            value=21.57,
            step=0.25
        )

        burden = st.number_input(
            "Payroll and benefits burden (%)",
            min_value=0.0,
            max_value=200.0,
            value=42.9,
            step=1.0
        )

        vehicle_mile = st.number_input(
            "Vehicle variable cost ($/mile)",
            min_value=0.0,
            max_value=10.0,
            value=0.2404,
            step=0.01,
            format="%.4f"
        )

        fixed = st.number_input(
            "Internal fixed cost ($/month)",
            min_value=0.0,
            max_value=100000.0,
            value=664.33,
            step=25.0
        )

        st.caption(
            "These values are illustrative assumptions, "
            "not observed Olist merchant expenses."
        )

    # --------------------------------------------------
    # 2. INTERACTIVE MERCHANT INPUTS
    # --------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        distance = st.slider(
            "Average miles per delivery",
            min_value=1.0,
            max_value=15.0,
            value=5.0,
            step=0.5
        )

    with col2:
        productivity = st.slider(
            "Deliveries per paid driver hour",
            min_value=1.0,
            max_value=8.0,
            value=4.0,
            step=0.25
        )

    with col3:
        orders = st.slider(
            "Forecast deliveries next month",
            min_value=0,
            max_value=2500,
            value=800,
            step=10
        )

    # --------------------------------------------------
    # 3. EVALUATE MERCHANT COSTS
    # --------------------------------------------------

    result = evaluate_costs(
        orders,
        distance,
        productivity,
        wage,
        burden,
        vehicle_mile,
        fixed,
        flat_price
    )

    st.subheader("Current Merchant Scenario")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Internal Monthly Cost",
        f"${result['internal_total']:,.2f}"
    )

    col2.metric(
        "Outsourced Monthly Cost",
        f"${result['outsourced_total']:,.2f}"
    )

    col3.metric(
        "Monthly Cost Difference",
        f"${result['difference']:,.2f}"
    )

    st.markdown(
        f"**Modeled Recommendation:** {result['decision']}"
    )

    # --------------------------------------------------
    # 4. BREAK-EVEN ANALYSIS
    # --------------------------------------------------

    st.subheader("Break-Even Analysis")

    if result["break_even"] is None:
        st.warning(
            "No positive break-even point exists. "
            "Internal variable costs are at least as high "
            "as the outsourced delivery price. "
            "Increasing demand alone will not make "
            "internal delivery cheaper."
        )

    else:
        threshold = result["break_even"]

        st.success(
            f"Break-even volume: "
            f"{threshold:,.1f} deliveries per month."
        )

        st.write(
            "Above this threshold, internal delivery has "
            "lower modeled monthly operating costs."
        )

        st.write(
            "Below this threshold, outsourcing is cheaper."
        )

    st.write(
        f"Internal labor per delivery: "
        f"${result['labor_per_order']:,.2f}"
    )

    st.write(
        f"Vehicle expense per delivery: "
        f"${result['vehicle_per_order']:,.2f}"
    )

    st.write(
        f"Total internal variable cost: "
        f"${result['internal_variable']:,.2f}"
    )

    st.write(
        f"Flat outsourced cost: ${flat_price:,.2f}"
    )

    # --------------------------------------------------
    # 5. COST CURVES
    # --------------------------------------------------

    st.subheader("Monthly Delivery Cost Comparison")

    maximum = max(
        1000,
        int(orders * 1.25),
        min(5000, ceil(result["break_even"] * 1.25))
        if result["break_even"] is not None else 0
    )

    quantities = sorted(set(
        [1, orders if orders > 0 else 1]
        + [
            max(1, round(1 + i * (maximum - 1) / 70))
            for i in range(71)
        ]
    ))

    chart_rows = []

    for q in quantities:
        chart_rows.append({
            "Monthly deliveries": q,
            "Internal delivery":
                fixed + q * result["internal_variable"],
            "Outsourced delivery":
                q * flat_price
        })

    chart = pd.DataFrame(chart_rows)
    chart = chart.set_index("Monthly deliveries")

    st.line_chart(chart)

    st.caption(
        "The lines show monthly costs at positive demand. "
        "Their intersection indicates the break-even volume."
    )

    # --------------------------------------------------
    # 6. DISTANCE AND PRODUCTIVITY SENSITIVITY
    # --------------------------------------------------

    st.subheader("Break-Even Sensitivity Table")

    st.write(
        "Compare different delivery distances and driver "
        "productivity levels while keeping the outsourcing "
        "fee constant."
    )

    matrix = []

    for p in [2, 3, 4, 5, 6]:
        row = {"Deliveries/hour": p}

        for d in [3, 5, 8, 10, 15]:
            scenario = evaluate_costs(
                1,
                d,
                p,
                wage,
                burden,
                vehicle_mile,
                fixed,
                flat_price
            )

            if scenario["break_even"] is None:
                row[f"{d} miles"] = "None"
            else:
                row[f"{d} miles"] = (
                    f"{scenario['break_even']:,.0f}"
                )

        matrix.append(row)

    sensitivity_table = pd.DataFrame(matrix)

    st.dataframe(
        sensitivity_table,
        hide_index=True,
        use_container_width=True
    )

    # --------------------------------------------------
    # 7. LIMITATIONS
    # --------------------------------------------------

    st.divider()

    st.caption(
        "This calculator estimates monthly operating-cost "
        "break-even points. It does not calculate the full "
        "return on investment from purchasing vehicles, "
        "building a delivery fleet, or hiring permanent staff. "
        "Actual driver productivity, routing, capacity, "
        "and courier contract terms may differ."
    )


if __name__ == "__main__":
    main()
