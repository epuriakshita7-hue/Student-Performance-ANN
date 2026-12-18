# app.py - Streamlit prediction app.
# Run with:  streamlit run app.py
# It LOADS the saved model, scaler, label mapping and feature order. It never retrains.

import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from tensorflow import keras

st.set_page_config(page_title="Student Performance Predictor")


# Load the saved files only once (st.cache_resource keeps them in memory)
@st.cache_resource
def load_files():
    model = keras.models.load_model("models/student_performance.keras")
    scaler = joblib.load("models/scaler.pkl")
    with open("models/label_mapping.json") as f:
        label_mapping = json.load(f)               # {"0": "Low", "1": "Medium", "2": "High"}
    with open("models/feature_columns.json") as f:
        feature_columns = json.load(f)             # exact column order used in training
    return model, scaler, label_mapping, feature_columns


model, scaler, label_mapping, feature_columns = load_files()

st.title("AI-Based Student Performance Risk Predictor")
st.write("Enter the student's details. The ANN predicts whether performance is **Low**, **Medium** or **High**.")

# Input boxes. min/max values come from the range of the training dataset.
age = st.number_input("Age (years)", min_value=17, max_value=24, value=20, step=1)
attendance_pct = st.number_input("Attendance (%)", min_value=45.0, max_value=100.0, value=78.0, step=0.5)
study_hours_per_week = st.number_input("Study hours per week", min_value=2.0, max_value=40.0, value=15.0, step=0.5)
previous_score = st.number_input("Previous score (0-100)", min_value=25.0, max_value=100.0, value=67.0, step=0.5)
assignment_completion_pct = st.number_input("Assignment completion (%)", min_value=20.0, max_value=100.0, value=75.0, step=0.5)
internal_assessment_score = st.number_input("Internal assessment score (0-100)", min_value=20.0, max_value=100.0, value=65.0, step=0.5)
participation_score = st.number_input("Participation score (1-10)", min_value=1.0, max_value=10.0, value=6.0, step=0.1)
sleep_hours_per_day = st.number_input("Sleep hours per day", min_value=4.0, max_value=10.0, value=7.0, step=0.1)
extracurricular_hours_per_week = st.number_input("Extracurricular hours per week", min_value=0.0, max_value=18.0, value=5.0, step=0.5)
failed_subjects = st.number_input("Number of failed subjects", min_value=0, max_value=5, value=0, step=1)

if st.button("Predict"):
    # Put values in a dictionary, then build the row in the SAME order as training
    values = {
        "age": age,
        "attendance_pct": attendance_pct,
        "study_hours_per_week": study_hours_per_week,
        "previous_score": previous_score,
        "assignment_completion_pct": assignment_completion_pct,
        "internal_assessment_score": internal_assessment_score,
        "participation_score": participation_score,
        "sleep_hours_per_day": sleep_hours_per_day,
        "extracurricular_hours_per_week": extracurricular_hours_per_week,
        "failed_subjects": failed_subjects,
    }
    row = pd.DataFrame([values])[feature_columns]      # enforce the training column order
    row_scaled = scaler.transform(row)                 # same scaler as training
    probabilities = model.predict(row_scaled, verbose=0)[0]   # forward pass -> 3 probabilities
    predicted_index = int(np.argmax(probabilities))
    predicted_label = label_mapping[str(predicted_index)]

    st.subheader(f"Predicted performance: {predicted_label}")
    st.write(f"Probability of the predicted category: **{probabilities[predicted_index] * 100:.1f}%**")

    st.write("Probability for each category:")
    for index in range(3):
        name = label_mapping[str(index)]
        st.write(f"{name}: {probabilities[index] * 100:.1f}%")
        st.progress(float(probabilities[index]))

    st.info(
        "These are model probabilities learned from past data, not guaranteed outcomes. "
        "This is a learning project and should not be used to make real decisions about students."
    )
