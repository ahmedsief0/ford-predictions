import streamlit as st
import numpy as np
import pandas as pd
import joblib

# تحميل النموذج وملفات المعالجة
model = joblib.load("price_predictor_model.pkl")
scaler = joblib.load("scaler.pkl")
model_encoder = joblib.load("model_encoder.pkl")
model_features = joblib.load("model_features.pkl")

# موديلات السيارات
models = list(model_encoder.classes_)

st.set_page_config(page_title="Ford Price Prediction", layout="centered")
st.title("🚗 Ford Car Price Prediction")

# --------- Inputs ----------
col1, col2 = st.columns(2)

with col1:
    year = st.number_input("Model Year", min_value=2000, max_value=2025, value=2018)
    mileage = st.number_input("Mileage", min_value=0.0, value=30000.0)
    tax = st.number_input("Tax", min_value=0.0, value=150.0)
    mpg = st.number_input("MPG", min_value=0.0, value=50.0)

with col2:
    engineSize = st.number_input("Engine Size", min_value=0.5, value=1.5)
    model_name = st.selectbox("Car Model", models)
    transmission = st.selectbox("Transmission", ["Manual", "Automatic", "Semi-Auto"])
    fuelType = st.selectbox("Fuel Type", ["Petrol", "Diesel", "Hybrid", "Electric"])

# --------- Prediction ----------
if st.button("Predict Price"):
    try:
        data = {
            "year": year,
            "mileage": mileage,
            "tax": tax,
            "mpg": mpg,
            "engineSize": engineSize,
            "model": model_name,
            "transmission": transmission,
            "fuelType": fuelType
        }

        # Encode model
        data["model"] = model_encoder.transform([data["model"]])[0]

        df = pd.DataFrame([data])

        numeric_cols = ["mpg", "mileage", "engineSize", "tax", "year"]
        df[numeric_cols] = scaler.transform(df[numeric_cols])

        df = pd.get_dummies(df)
        df = df.reindex(columns=model_features, fill_value=0)

        price = model.predict(df)[0]

        st.success(f"💰 Estimated Price: £{price:,.2f}")

    except Exception as e:
        st.error(f"Error: {e}")
