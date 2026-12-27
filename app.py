"""Streamlit UI for single and batch Car Price Prediction."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from model.predict import predict_dataframe, predict_price
from model.preprocess import CURRENT_YEAR

BRAND_OPTIONS: list[str] = [
    "Toyota",
    "Honda",
    "Ford",
    "Hyundai",
    "Kia",
    "Volkswagen",
    "BMW",
    "Mercedes",
    "Audi",
    "Tesla",
]
TRANSMISSION_OPTIONS: list[str] = ["Automatic", "Manual", "CVT"]

st.set_page_config(
    page_title="Car Price Predictor",
    page_icon="🚗",
    layout="centered",
)

st.title("🚗 Car Price Prediction")
st.caption(
    "Predict used car prices using a scikit-learn Pipeline with shared schema "
    "validation and feature engineering."
)

single_tab, batch_tab = st.tabs(["Single Prediction", "Batch CSV Upload"])

with single_tab:
    st.subheader("Vehicle Details")

    col1, col2 = st.columns(2)
    with col1:
        brand = st.selectbox("Brand", options=BRAND_OPTIONS, index=0)
        model_year = st.slider(
            "Model Year",
            min_value=2000,
            max_value=CURRENT_YEAR,
            value=2021,
            step=1,
        )
    with col2:
        transmission = st.selectbox("Transmission", options=TRANSMISSION_OPTIONS, index=0)
        mileage = st.slider(
            "Mileage (km)",
            min_value=0,
            max_value=300_000,
            value=45_000,
            step=1_000,
        )

    raw_payload = {
        "Brand": brand,
        "Model_Year": model_year,
        "Mileage": mileage,
        "Transmission": transmission,
    }

    if st.button("Predict Price", type="primary", use_container_width=True):
        try:
            estimated_price = predict_price(raw_payload)
            car_age = max(0, CURRENT_YEAR - model_year)
            km_per_year = mileage / max(1, car_age)

            st.success(f"Estimated Price: **${estimated_price:,.2f}**")
            m1, m2 = st.columns(2)
            m1.metric("Car Age (years)", f"{car_age}")
            m2.metric("Usage (km / year)", f"{km_per_year:,.0f}")
        except (FileNotFoundError, ValueError) as exc:
            st.error(str(exc))

with batch_tab:
    st.subheader("Batch Prediction via CSV")
    st.markdown(
        "Upload a CSV containing `Brand`, `Model_Year` (or `year`), "
        "`Mileage` (or `km`), and `Transmission`."
    )

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            st.write("Uploaded Data Preview:")
            st.dataframe(input_df.head(10), use_container_width=True)

            predictions = predict_dataframe(input_df)
            results_df = input_df.copy()
            results_df["Predicted_Price"] = predictions.round(2)

            st.write("Predictions:")
            st.dataframe(results_df, use_container_width=True)

            csv_bytes = results_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Predictions CSV",
                data=csv_bytes,
                file_name="car_price_predictions.csv",
                mime="text/csv",
            )
        except (FileNotFoundError, ValueError, pd.errors.EmptyDataError) as exc:
            st.error(f"Validation or prediction error: {exc}")
        except Exception as exc:
            st.error(f"Failed to process CSV: {exc}")
