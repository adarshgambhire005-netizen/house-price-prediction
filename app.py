
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Bosting_Housing.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "house_price_model.pkl"

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

@st.cache_resource
def load_or_train_model():

    # Load existing trained model
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    # Check dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Bosting_Housing.csv is missing from the GitHub repository."
        )

    # Read dataset
    df = pd.read_csv(DATA_PATH)

    # Select features and target
    X = df[["RM", "LSTAT", "PTRATIO"]]
    y = df["MEDV"]

    # Train model
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X, y)

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return model


st.title("🏠 House Price Prediction")
st.subheader("Machine Learning Based House Price Prediction System")

try:
    with st.spinner("Loading or training ML model..."):
        model = load_or_train_model()

    st.success("Model is ready!")

    st.write("Enter house details below:")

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

    if st.button("Predict House Price"):

        input_data = pd.DataFrame({
            "RM": [rm],
            "LSTAT": [lstat],
            "PTRATIO": [ptratio]
        })

        prediction = model.predict(input_data)[0]

        st.subheader("Predicted House Price")
        st.success(f"MEDV: {prediction:.2f}")

        st.caption(
            "Prediction is on the original MEDV scale of the dataset."
        )

except Exception as e:
    st.error(f"Error: {e}")
