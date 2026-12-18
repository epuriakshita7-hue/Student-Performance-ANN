# AI-Based Student Performance Risk Predictor (ANN)

A beginner-level machine learning project. A feed-forward Artificial Neural Network (Keras/TensorFlow) predicts a student's performance category - **Low, Medium or High** - from 10 academic and behavioural features. A Logistic Regression model is the baseline. The trained ANN is served through a **Streamlit app** and a **Flask API**.

> Learning project only. Predictions are probabilities learned from a dataset, not guaranteed real-world outcomes.

## Files

| File | What it does |
|---|---|
| `data/month_3_ann_student_performance_dataset_15000.csv` | Original dataset (unchanged) |
| `notebooks/ann_training.ipynb` | Full workflow: inspect data, graphs, preprocessing, Logistic Regression baseline, ANN, evaluation, concept explanations, saving files |
| `models/student_performance.keras` | Trained ANN |
| `models/scaler.pkl` | Fitted `StandardScaler` (fitted on training data only) |
| `models/label_mapping.json` | `0 = Low, 1 = Medium, 2 = High` |
| `models/feature_columns.json` | Exact feature order used in training |
| `models/results.json` | Measured test metrics (used for the report) |
| `images/` | Graphs saved by the notebook |
| `app.py` | Streamlit prediction app |
| `api.py` | Flask API with `POST /predict` |
| `requirements.txt` | Python packages |
| `evaluation_report.md` | Metrics, confusion matrices, comparison, observations |
| `DEMO_GUIDE.md` | Demo steps and explanation script |

How they fit together: the notebook trains and **saves** the model, scaler, label mapping and feature order. `app.py` and `api.py` only **load** those files, so nothing is retrained when you predict.

## Dataset

15,000 students, 12 columns, no missing values, no duplicates. Target classes: Low 4,950, Medium 5,100, High 4,950 (balanced).

- **Target:** `performance_category`
- **Inputs (10):** `age`, `attendance_pct`, `study_hours_per_week`, `previous_score`, `assignment_completion_pct`, `internal_assessment_score`, `participation_score`, `sleep_hours_per_day`, `extracurricular_hours_per_week`, `failed_subjects`
- **Excluded:** `student_id` (just an identifier)

## Preprocessing

1. Separate `X` (10 features) and `y` (label).
2. Encode labels: Low=0, Medium=1, High=2.
3. 80:20 stratified train/test split, `random_state=42` (12,000 / 3,000).
4. `StandardScaler` fitted on the training set only, then applied to the test set (no data leakage).

## ANN architecture

`10 inputs -> Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(3, Softmax)`

Adam optimizer, `sparse_categorical_crossentropy` loss, batch size 32, up to 50 epochs with EarlyStopping (stopped at epoch 21), 20% validation split. The small size suits 10 input features and avoids memorising the data.

## Results (measured on 3,000 unseen test students)

| Model | Accuracy | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|---|---|---|---|---|
| Logistic Regression | 0.6987 | 0.6983 | 0.6987 | 0.6983 |
| ANN | 0.6943 | 0.6896 | 0.6943 | 0.6915 |

The two models perform about the same; the ANN did not beat the baseline in this run. See `evaluation_report.md` for confusion matrices and discussion.

## Installation

Requires Python 3.10+ (built and tested with 3.12). Run these commands from inside the `student-performance-ann` folder.

```bash
python -m venv venv
# Windows:        venv\Scripts\activate
# macOS / Linux:  source venv/bin/activate
pip install -r requirements.txt
```

## Usage

**1. (Optional) Re-train.** The trained model is already included. To retrain and regenerate everything:
```bash
cd notebooks
jupyter notebook ann_training.ipynb      # then Run All
cd ..
```
Retraining may change the numbers slightly, because TensorFlow results can vary between machines/versions. If you retrain, update the numbers you quote.

**2. Streamlit app**
```bash
streamlit run app.py
```
Opens at http://localhost:8501. Enter the student details, click **Predict**.

**3. Flask API** (use a second terminal; keep it separate from Streamlit)
```bash
python api.py
```
Runs at http://127.0.0.1:5000.

## API example

Request - `POST http://127.0.0.1:5000/predict` with header `Content-Type: application/json`:
```json
{
  "age": 18,
  "attendance_pct": 77.5,
  "study_hours_per_week": 24.5,
  "previous_score": 86.2,
  "assignment_completion_pct": 66.9,
  "internal_assessment_score": 69.3,
  "participation_score": 8.3,
  "sleep_hours_per_day": 6.6,
  "extracurricular_hours_per_week": 7.1,
  "failed_subjects": 0
}
```
This is dataset record `STU23168` (actual label: High). Response (copied from an actual run of `api.py` while building this project):
```json
{
  "predicted_category": "High",
  "predicted_probability": 0.9713,
  "probabilities": {"High": 0.9713, "Low": 0.0003, "Medium": 0.0284}
}
```
Test from a terminal (macOS / Linux / Git Bash):
```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" -d '{"age":18,"attendance_pct":77.5,"study_hours_per_week":24.5,"previous_score":86.2,"assignment_completion_pct":66.9,"internal_assessment_score":69.3,"participation_score":8.3,"sleep_hours_per_day":6.6,"extracurricular_hours_per_week":7.1,"failed_subjects":0}'
```
Or with Python (works on any system, including Windows):
```python
import requests
student = {"age": 18, "attendance_pct": 77.5, "study_hours_per_week": 24.5, "previous_score": 86.2,
           "assignment_completion_pct": 66.9, "internal_assessment_score": 69.3, "participation_score": 8.3,
           "sleep_hours_per_day": 6.6, "extracurricular_hours_per_week": 7.1, "failed_subjects": 0}
print(requests.post("http://127.0.0.1:5000/predict", json=student).json())
```

**Errors:** invalid input returns HTTP 400 with a JSON message, e.g. `{"error": "Missing required fields.", "missing_fields": [...]}` or `{"error": "Invalid input.", "details": ["age must be between 17 and 24."]}`.

**Valid input ranges** (from the dataset): age 17-24 (whole number), attendance 45-100, study hours 2-40, previous score 25-100, assignment completion 20-100, internal assessment 20-100, participation 1-10, sleep 4-10, extracurricular 0-18, failed subjects 0-5 (whole number).

## What was tested

Tested in the build environment: the notebook ran end to end; the saved model reloaded and gave identical predictions; the API was run as a real server and tested with valid and invalid requests; the Streamlit app was tested with Streamlit's test tool and launched headless (health check OK). **Not tested:** viewing the app in a real web browser, and running on Windows/macOS (built on Linux).
