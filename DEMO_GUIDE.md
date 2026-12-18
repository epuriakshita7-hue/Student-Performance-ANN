# Demo Guide (about 5-7 minutes)

## Before the demo
1. Activate your virtual environment, `cd` into the project folder.
2. Open two terminals: run `streamlit run app.py` in one and `python api.py` in the other.
3. Have `notebooks/ann_training.ipynb` open (outputs are already saved in it) and `evaluation_report.md` ready.

## Demo flow
1. **Problem (30 s).** "Given a student's academic and behavioural data, predict Low, Medium or High performance."
2. **Data (1 min).** Notebook Step 1: 15,000 rows, 10 numeric features, no missing values or duplicates, three balanced classes. `student_id` is dropped because it is only an ID. Show the study-hours graph: High students study more.
3. **Preprocessing (30 s).** 80:20 stratified split, then `StandardScaler` fitted on training data only so test data doesn't leak in.
4. **Baseline and ANN (1.5 min).** Logistic Regression first as a reference, then the ANN: 10 -> 32 (ReLU) -> 16 (ReLU) -> 3 (Softmax). Show the training curves and mention EarlyStopping.
5. **Results (1 min).** Logistic Regression 69.9% vs ANN 69.4% accuracy on 3,000 unseen students. Say it plainly: they perform about the same, the ANN did not beat the baseline. Medium is the hardest class; mistakes are mostly between neighbouring classes.
6. **Streamlit app (1 min).** Enter the sample values below and click Predict. Show the predicted category, the probability of each class, and the note that these are probabilities, not guarantees.
7. **API (1 min).** Send the example request from the README (curl or Python). Then send `{}` to show the 400 error message.

## Sample values for the live demo (real record STU23168, actual label High)
Age 18, Attendance 77.5, Study hours 24.5, Previous score 86.2, Assignment completion 66.9, Internal assessment 69.3, Participation 8.3, Sleep 6.6, Extracurricular 7.1, Failed subjects 0. Result when tested while building the project: **High, 97.1%**.

## Simple explanations to say out loud
- **Neuron:** multiplies inputs by weights, adds a bias, applies an activation function.
- **Perceptron vs ANN:** one neuron (straight-line decisions) vs stacked layers (can learn more complex patterns).
- **ReLU:** keeps positive numbers, turns negatives into 0; adds the non-linearity hidden layers need.
- **Softmax:** converts 3 scores into 3 probabilities that sum to 100%; the highest is the prediction.
- **Forward propagation:** inputs flow through the layers to produce the 3 probabilities.
- **Loss and optimizer:** loss measures how wrong the probabilities are; Adam changes the weights to reduce it.
- **Backpropagation:** works backwards from the error to find how much each weight caused it, so the optimizer knows how to update it.
- **Epoch / batch / validation:** one pass over the data / weights updated every 32 samples / held-out data to detect overfitting.
- **Why scale:** features have very different ranges; scaling puts them on the same footing so training is stable.
- **Saved model at inference:** `app.py` and `api.py` load the `.keras` file and `scaler.pkl`, scale the new student the same way, and run only the forward pass. No retraining.

## Likely questions
- *Why isn't the ANN better than Logistic Regression?* In this dataset a simple model already captures most of the pattern; both stop near 70%. I did not test other causes, so I won't claim a reason beyond that.
- *Is it reproducible?* Seeds and `random_state=42` are fixed, so a re-run on this setup gave identical metrics, but TensorFlow can vary slightly across machines.
- *Why does the API reject some inputs?* Values outside the training data's range would make the prediction unreliable.
