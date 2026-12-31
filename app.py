
import streamlit as st
import joblib
import pandas as pd
import os

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 House Price Prediction")
st.subheader("Machine Learning Based House Price Prediction System")

# Load trained model
MODEL_PATH = "models/house_price_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("Model not found! Please run train.py first.")
    st.stop()

model = joblib.load(MODEL_PATH)

st.success("Machine Learning Model Loaded Successfully!")

st.write("Enter the house details below:")

# Input fields
rm = st.number_input(
    "Average Number of Rooms (RM)",
    min_value=3.0,
    max_value=9.0,
    value=6.0,
    step=0.1
)

lstat = st.number_input(
    "Lower Status Population Percentage (LSTAT)",
    min_value=1.0,
    max_value=40.0,
    value=12.0,
    step=0.1
)

ptratio = st.number_input(
    "Pupil Teacher Ratio (PTRATIO)",
    min_value=10.0,
    max_value=25.0,
    value=18.0,
    step=0.1
)

# Prediction button
if st.button("Predict House Price"):

    input_data = pd.DataFrame({
        "RM": [rm],
        "LSTAT": [lstat],
        "PTRATIO": [ptratio]
    })

    prediction = model.predict(input_data)

    st.subheader("Predicted House Price")

    st.success(f"Predicted MEDV: {prediction[0]:,.2f}")

    st.info(
        "This prediction uses the numerical scale of your dataset. "
        "It is a learning project, not a real-world property valuation."
    )
