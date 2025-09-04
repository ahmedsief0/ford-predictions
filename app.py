from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib

app = Flask(__name__)

# تحميل النموذج وملفات المعالجة
model = joblib.load("price_predictor_model.pkl")
scaler = joblib.load("scaler.pkl")
model_encoder = joblib.load("model_encoder.pkl")
model_features = joblib.load("model_features.pkl")  # ترتيب الأعمدة في التدريب

# موديلات السيارات المستخدمة في الـ select box
models = list(model_encoder.classes_)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            # استلام البيانات من اليوزر
            data = {
                "year": float(request.form["year"]),
                "mileage": float(request.form["mileage"]),
                "tax": float(request.form["tax"]),
                "mpg": float(request.form["mpg"]),
                "engineSize": float(request.form["engineSize"]),
                "model": request.form["model"],
                "transmission": request.form["transmission"],
                "fuelType": request.form["fuelType"]
            }

            # ترميز الموديل
            data["model"] = model_encoder.transform([data["model"]])[0]

            # تحويل إلى DataFrame
            df = pd.DataFrame([data])

            # تحجيم الأعمدة الرقمية
            numeric_cols = ["mpg", "mileage", "engineSize", "tax", "year"]
            df[numeric_cols] = scaler.transform(df[numeric_cols])

            # One-hot encoding لباقي الأعمدة
            df = pd.get_dummies(df)

            # إعادة ترتيب الأعمدة مثل التدريب
            df = df.reindex(columns=model_features, fill_value=0)

            # التنبؤ
            price = model.predict(df)[0]
            prediction = round(price, 2)

        except Exception as e:
            error = f"Error: {str(e)}"

    return render_template("index.html", prediction=prediction, models=models, error=error)


if __name__ == "__main__":
    app.run(debug=True)