import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("bitcoin_model.pkl")

st.set_page_config(
    page_title="Bitcoin Price Forecasting",
    page_icon="₿",
    layout="wide"
)

st.title("₿ Bitcoin Price Forecasting Using Machine Learning")

st.write(
    "Enter Bitcoin market details to predict the Closing Price."
)

col1, col2 = st.columns(2)

with col1:
    open_price = st.number_input(
        "Open Price",
        min_value=0.0,
        value=50000.0
    )

    high_price = st.number_input(
        "High Price",
        min_value=0.0,
        value=51000.0
    )

with col2:
    low_price = st.number_input(
        "Low Price",
        min_value=0.0,
        value=49000.0
    )

    volume = st.number_input(
        "Volume",
        min_value=0.0,
        value=1000.0
    )

if st.button("Predict Bitcoin Close Price"):

    input_data = pd.DataFrame({
        "Open": [open_price],
        "High": [high_price],
        "Low": [low_price],
        "Volume": [volume],
        "Year": [2026],
        "Month": [6],
        "Day": [19]
    })

    prediction = model.predict(input_data)[0]

    st.success(
        f"Predicted Bitcoin Closing Price: ${prediction:,.2f}"
    )