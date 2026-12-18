# api.py - Flask prediction API (separate from the Streamlit app).
# Run with:  python api.py        (server starts at http://127.0.0.1:5000)
# Endpoint:  POST /predict  with JSON body containing the 10 student features.

import json
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify
from tensorflow import keras

app = Flask(__name__)

# Load saved files once when the server starts (no retraining)
model = keras.models.load_model("models/student_performance.keras")
scaler = joblib.load("models/scaler.pkl")
with open("models/label_mapping.json") as f:
    label_mapping = json.load(f)
with open("models/feature_columns.json") as f:
    feature_columns = json.load(f)

# Allowed (min, max) for each feature, taken from the training dataset
valid_ranges = {
    "age": (17, 24),
    "attendance_pct": (45, 100),
    "study_hours_per_week": (2, 40),
    "previous_score": (25, 100),
    "assignment_completion_pct": (20, 100),
    "internal_assessment_score": (20, 100),
    "participation_score": (1, 10),
    "sleep_hours_per_day": (4, 10),
    "extracurricular_hours_per_week": (0, 18),
    "failed_subjects": (0, 5),
}
# These two features are whole numbers in the dataset
whole_number_features = ["age", "failed_subjects"]


@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Student Performance API is running. Send a POST request to /predict."})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)    # None if the body is not valid JSON

    # 1. The body must be a JSON object
    if not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    # 2. All required fields must be present
    missing = [name for name in feature_columns if name not in data]
    if missing:
        return jsonify({"error": "Missing required fields.", "missing_fields": missing}), 400

    # 3. Each value must be a number inside the allowed range
    problems = []
    for name in feature_columns:
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"{name} must be a number.")
            continue
        low, high = valid_ranges[name]
        if value < low or value > high:
            problems.append(f"{name} must be between {low} and {high}.")
        elif name in whole_number_features and value != int(value):
            problems.append(f"{name} must be a whole number.")
    if problems:
        return jsonify({"error": "Invalid input.", "details": problems}), 400

    # 4. Build the row in the training column order, scale it, predict
    row = pd.DataFrame([data])[feature_columns]
    row_scaled = scaler.transform(row)
    probabilities = model.predict(row_scaled, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))

    return jsonify({
        "predicted_category": label_mapping[str(predicted_index)],
        "predicted_probability": round(float(probabilities[predicted_index]), 4),
        "probabilities": {
            label_mapping[str(i)]: round(float(probabilities[i]), 4) for i in range(3)
        },
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
