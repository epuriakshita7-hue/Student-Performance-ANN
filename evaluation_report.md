# Evaluation Report

All numbers below were measured by executing `notebooks/ann_training.ipynb` (TensorFlow 2.21.0, Python 3.12). Raw values are saved in `models/results.json`. Nothing here is estimated or example data.

## 1. Setup

| Item | Value |
|---|---|
| Dataset | 15,000 rows, 12 columns (no missing values, no duplicate rows, no duplicate `student_id`) |
| Target | `performance_category` (Low 4,950 / Medium 5,100 / High 4,950) |
| Input features (10) | age, attendance_pct, study_hours_per_week, previous_score, assignment_completion_pct, internal_assessment_score, participation_score, sleep_hours_per_day, extracurricular_hours_per_week, failed_subjects |
| Excluded | `student_id` (identifier) |
| Split | 80:20, `random_state=42`, stratified: 12,000 train / 3,000 test |
| Scaling | `StandardScaler`, fitted on training data only |
| Metric averaging | **weighted** (per-class metric averaged by class size) |

**ANN:** 10 inputs -> Dense(32, ReLU) -> Dense(16, ReLU) -> Dense(3, Softmax); Adam; sparse categorical cross-entropy; batch size 32; up to 50 epochs with EarlyStopping on validation loss (patience 5, best weights restored); 20% of training data used for validation. Training stopped after **21 epochs**.

## 2. Test-set results (3,000 unseen students)

| Model | Accuracy | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.6987 | 0.6983 | 0.6987 | 0.6983 |
| ANN | 0.6943 | 0.6896 | 0.6943 | 0.6915 |

Logistic Regression correctly classified 2,096 of 3,000 test students; the ANN correctly classified 2,083.

## 3. Confusion matrices (rows = actual, columns = predicted)

**Logistic Regression**

| Actual \ Predicted | Low | Medium | High |
|---|---|---|---|
| Low | 773 | 205 | 12 |
| Medium | 242 | 576 | 202 |
| High | 15 | 228 | 747 |

**ANN**

| Actual \ Predicted | Low | Medium | High |
|---|---|---|---|
| Low | 775 | 201 | 14 |
| Medium | 244 | 538 | 238 |
| High | 19 | 201 | 770 |

Images: `images/confusion_logistic.png`, `images/confusion_ann.png`.

## 4. Per-class results (computed from the confusion matrices above)

| Class | Model | Precision | Recall | F1 |
|---|---|---|---|---|
| Low | Logistic Regression | 0.7505 | 0.7808 | 0.7653 |
| Low | ANN | 0.7466 | 0.7828 | 0.7643 |
| Medium | Logistic Regression | 0.5709 | 0.5647 | 0.5678 |
| Medium | ANN | 0.5723 | 0.5275 | 0.5490 |
| High | Logistic Regression | 0.7773 | 0.7545 | 0.7658 |
| High | ANN | 0.7534 | 0.7778 | 0.7654 |

## 5. Training behaviour (`images/training_curves.png`)

- Last epoch run: training accuracy 0.6977, validation accuracy 0.6787; training loss 0.6471, validation loss 0.6757. Highest validation accuracy seen: 0.6804.
- In a first run with a fixed 50 epochs and no early stopping, validation loss reached its minimum at roughly epoch 15 and then rose slightly while training loss kept falling, a sign of mild overfitting. EarlyStopping was added for that reason. That first run gave ANN test accuracy 0.6893 (it was replaced by the final run reported above).

## 6. Observations

1. **The two models performed about the same.** The ANN scored 0.43 percentage points *lower* than Logistic Regression in accuracy (13 students out of 3,000). That is a very small gap, and it comes from a single training run with one random seed, so these results do not show that either model is better. The ANN did **not** outperform the baseline here.
2. **The Medium class is the hardest for both models** (F1 about 0.55-0.57 versus about 0.76 for Low and High).
3. **Errors are mostly between neighbouring classes.** For the ANN, 445 Low/Medium and 439 Medium/High confusions occurred, but only 33 Low/High confusions (Logistic Regression: 447, 430, and 27). Models rarely mistake a Low student for a High one.
4. **Study hours is the strongest single signal in the data** (correlation about 0.59 with the class number 0/1/2, versus about 0.23 or less for the others). The input features are almost uncorrelated with each other (largest absolute correlation about 0.02).
5. **Possible explanation (not tested):** both a linear model and a small neural network stop at about 69-70%, which suggests the relationship between these features and the label is mostly simple and that the classes overlap. I did not run experiments (other architectures, more seeds) to confirm this.

## 7. Limitations

- One train/test split and one training run; no cross-validation or repeated seeds.
- No hyperparameter tuning was done (the goal is understanding, not maximum accuracy).
- The labels come from the supplied dataset; how they were defined is not documented, so the model should not be used to make real decisions about students.
- Predicted probabilities are the model's confidence from past data, not guaranteed outcomes.
