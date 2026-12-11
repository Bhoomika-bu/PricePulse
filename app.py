import streamlit as st
import pandas as pd
import joblib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="PricePulse",
    page_icon="💰",
    layout="wide"
)

model = joblib.load(BASE_DIR / "price_model.pkl")

st.title("💰 PricePulse")
st.subheader("AI-Based Dynamic Pricing and Revenue Optimization")

st.write(
    "Enter product details to get an AI-based price recommendation."
)

col1, col2 = st.columns(2)

with col1:
    base_price = st.number_input(
        "Base Price (₹)", min_value=1.0, value=500.0
    )
    demand = st.number_input(
        "Product Demand", min_value=1, value=100
    )
    inventory = st.number_input(
        "Available Inventory", min_value=1, value=50
    )

with col2:
    competitor_price = st.number_input(
        "Competitor Price (₹)", min_value=1.0, value=550.0
    )
    season_factor = st.slider(
        "Season Factor", 0.8, 1.5, 1.0
    )

if st.button("Predict Optimal Price"):
    input_data = pd.DataFrame([{
        "base_price": base_price,
        "demand": demand,
        "inventory": inventory,
        "competitor_price": competitor_price,
        "season_factor": season_factor
    }])

    predicted_price = model.predict(input_data)[0]
    predicted_price = max(1, predicted_price)

    st.success("Price recommendation generated!")

    st.metric(
        "Recommended Product Price",
        f"₹{predicted_price:.2f}"
    )

    difference = predicted_price - base_price

    if difference > 0:
        st.info(f"Suggested increase: ₹{difference:.2f}")
    elif difference < 0:
        st.info(f"Suggested decrease: ₹{abs(difference):.2f}")
    else:
        st.info("Keep the current price.")

st.divider()

st.subheader("Model Performance")

metrics_path = BASE_DIR / "model_metrics.json"

if metrics_path.exists():
    with open(metrics_path) as file:
        metrics = json.load(file)

    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{metrics['MAE']:.2f}")
    c2.metric("RMSE", f"{metrics['RMSE']:.2f}")
    c3.metric("R2 Score", f"{metrics['R2 Score']:.3f}")

st.caption("PricePulse - Dynamic Pricing System")