"""Final check of the saved model on the official UCI test split.

This does not choose between KNN and Random Forest. Model selection is done
in train_model.py on validation volunteers drawn from the training split.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "UCI HAR Dataset"
LABELS = [
    "Walking",
    "Walking Upstairs",
    "Walking Downstairs",
    "Sitting",
    "Standing",
    "Laying",
]
CLASS_IDS = [1, 2, 3, 4, 5, 6]

X_test = pd.read_csv(DATA / "test" / "X_test.txt", sep=r"\s+", header=None)
y_test = pd.read_csv(DATA / "test" / "y_test.txt", header=None)[0]

model = joblib.load(BASE / "model.joblib")
pred = model.predict(X_test.values)

print("Final evaluation of the saved model on the official UCI test split.")
print("Samples tested:", len(X_test))
print("Correct predictions:", int((pred == y_test.values).sum()))
print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Precision (weighted):", round(precision_score(
    y_test, pred, average="weighted", zero_division=0), 4))
print("Recall (weighted):", round(recall_score(
    y_test, pred, average="weighted", zero_division=0), 4))
print("F1-score (weighted):", round(f1_score(
    y_test, pred, average="weighted", zero_division=0), 4))
print(classification_report(
    y_test, pred, labels=CLASS_IDS, target_names=LABELS, zero_division=0))
