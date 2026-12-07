# Physical Activity Recognition

Recognizes six physical activities from waist-worn smartphone features in the UCI Human Activity Recognition Using Smartphones dataset:

- Walking
- Walking Upstairs
- Walking Downstairs
- Sitting
- Standing
- Laying

The app compares K-Nearest Neighbors and Random Forest, saves the model with the better validation score, and reports that model on the official test split.

## Dataset

The original UCI files stay in `data/UCI HAR Dataset`. This project does not replace them and does not recompute the 561 features.

From the dataset README (Anguita et al., ESANN 2013):

- 30 volunteers, ages 19–48, each performing the six activities.
- A Samsung Galaxy S II was fixed on the waist.
- Accelerometer and gyroscope signals were recorded at 50 Hz in a controlled, video-labeled experiment.
- Windows are 2.56 seconds with 50% overlap. Each window is one row of 561 features scaled to [-1, 1].
- The published split keeps volunteers apart: about 70% of the people are in training and the rest are in test.

Limits to keep in mind:

- Collection was a controlled protocol, not free daily living.
- The phone position is the waist. A pocket, bag, or hand is outside this training setup.
- Participants were adults aged 19–48. The dataset does not specifically represent elderly people, and this system has not been tested on elderly participants.
- The classifier reads engineered feature rows, not a raw live sensor stream.

## Machine learning protocol

`train_model.py` keeps the official test volunteers out of model selection.

1. Fit candidates on a subset of the **training** volunteers.
2. Hold out about 25% of the **training** volunteers as validation. All windows from one person stay on one side, because consecutive windows overlap.
3. Compare KNN (`n_neighbors=5`) and Random Forest (100 trees) with validation accuracy, precision, recall, and weighted F1-score.
4. Select the higher validation F1-score. Accuracy breaks a tie.
5. Train a new copy of that algorithm on the **full** published training set.
6. Score that retrained model **once** on the official test set.
7. Write accuracy, precision, recall, F1-score, per-activity scores, and confusion matrices.

Validation matrices are saved for both models. The test confusion matrix is saved only for the selected model. Scores in `model_results.csv` are produced by running the script. They are not typed in by hand.

`test_all.py` repeats the final test evaluation of `model.joblib`. It does not choose the model.

## Sensors

Direct phone accelerometer and gyroscope access is not available in this Streamlit app. Upload and demo screens are **uploaded-record prediction**: they classify saved 561-feature rows. They are not live monitoring. A real sensor path would need the same 50 Hz capture, filtering, and windowing as the UCI pipeline before a row could be sent to this model. That path is not implemented.

## Setup

1. Install Python 3.10 to 3.12.
2. Keep the extracted UCI folder at `data/UCI HAR Dataset/train/X_train.txt`.
3. Install packages: `pip install -r requirements.txt`

## Run

1. Train, select, and evaluate: `python train_model.py`  
   This writes `model.joblib`, `model_results.csv`, `per_class_metrics.csv`, `selection_summary.json`, confusion-matrix images and tables, `demo_samples.csv`, and `sample_upload.csv`.
2. Optional final check: `python test_all.py`
3. Start the app: `streamlit run app.py`

## App

The sidebar opens six areas:

- **Dashboard** — purpose, the six activities, saved test scores, and dataset limits
- **Predict activity** — saved demo records, guess, confidence chart, feature preview
- **Upload records** — CSV upload, labeled as uploaded-record prediction
- **Model performance** — validation comparison, final test metrics, confusion matrices
- **Prediction history** — session table with download and clear
- **Dataset and sensors** — source, limits, and why live phone sensors are not connected

Demo records come from the validation volunteers. Session agreement on those rows is not the official test accuracy, because the saved model is retrained on all training volunteers afterward.

## Files

- `train_model.py` — validation selection, full-training refit, one test evaluation
- `app.py` — Streamlit interface
- `test_all.py` — final test check of the saved model
- `requirements.txt` — Python packages
- `data/UCI HAR Dataset/` — original dataset, unchanged by training

## Significant code changes

- Model choice moved from the official test set onto a subject-wise validation split of the training data. The selected algorithm is then refit on every training row.
- The app no longer loads `X_test.txt` or rebuilds a test confusion matrix at click time. It shows the files written by `train_model.py`.
- `demo_samples.csv` and `sample_upload.csv` are taken from the training partition so the official test rows are not reused as toy uploads.
- The interface uses sidebar pages, activity descriptions, validation and test dashboards, confidence charts, and an explicit notice that CSV rows are not live sensor readings.
