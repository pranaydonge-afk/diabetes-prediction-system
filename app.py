import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

MODEL_PATH = os.path.join("saved_models", "diabetes_rf_pipeline.pkl")
model_pipeline = joblib.load(MODEL_PATH)


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        input_df = pd.DataFrame(
            [
                {
                    "gender": str(data["gender"]),
                    "age": float(data["age"]),
                    "hypertension": int(data["hypertension"]),
                    "heart_disease": int(data["heart_disease"]),
                    "smoking_history": str(data["smoking_history"]),
                    "bmi": float(data["bmi"]),
                    "HbA1c_level": float(data["HbA1c_level"]),
                    "blood_glucose_level": float(data["blood_glucose_level"]),
                }
            ]
        )

        prediction = int(model_pipeline.predict(input_df)[0])
        probability = float(model_pipeline.predict_proba(input_df)[0][1])

        return jsonify(
            {
                "status": "success",
                "prediction": prediction,
                "probability": round(probability * 100, 2),
                "message": (
                    "High Risk of Diabetes Detected"
                    if prediction == 1
                    else "Low Risk of Diabetes"
                ),
            }
        )

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
