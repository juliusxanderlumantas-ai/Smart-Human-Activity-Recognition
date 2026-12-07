"""Train KNN and Random Forest on the UCI HAR smartphone dataset.

Protocol (the official test set is not used to choose the model):

1. Load the published training split and the published test split.
2. Hold out 25% of the *training volunteers* as a validation set.
   Every window from a volunteer stays on one side of that split.
   Random windows would leak, because neighboring windows overlap by 50%
   and the same person would appear in both sets.
3. Fit KNN and Random Forest on the remaining training volunteers.
4. Compare them with validation accuracy, precision, recall, and F1-score.
5. Choose the model with the higher validation F1-score (weighted).
6. Retrain that algorithm on the full published training split.
7. Score the retrained model once on the official test volunteers.

Outputs are written next to this script. Raw files under data/ are not modified.
"""

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    ConfusionMatrixDisplay,
)
from sklearn.neighbors import KNeighborsClassifier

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
RANDOM_STATE = 42
# Share of training volunteers held out for model selection.
VAL_SUBJECT_FRACTION = 0.25

METRIC_COLUMNS = ["Accuracy", "Precision", "Recall", "F1-score",
                  "Train time (s)", "Predict time (s)"]


def load_split(split):
    """Load one published UCI split. `split` is 'train' or 'test'."""
    folder = DATA / split
    X = pd.read_csv(folder / f"X_{split}.txt", sep=r"\s+", header=None)
    y = pd.read_csv(folder / f"y_{split}.txt", header=None)[0]
    subjects = pd.read_csv(folder / f"subject_{split}.txt", header=None)[0]
    if not (len(X) == len(y) == len(subjects)):
        raise SystemExit(f"{split} files do not have the same number of rows.")
    return X, y, subjects


def make_estimator(name):
    """Fresh, unfitted classifier. Hyperparameters match the original project."""
    if name == "KNN (baseline)":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    raise KeyError(name)


def file_stem(name):
    """confusion_matrix_knn / confusion_matrix_random, same stems as before."""
    return name.split(" ")[0].lower()


def assert_all_classes(y, split_name):
    missing = [i for i in CLASS_IDS if int((y == i).sum()) == 0]
    if missing:
        names = [LABELS[i - 1] for i in missing]
        raise SystemExit(
            f"{split_name} has no samples for {names}. "
            "The validation split cannot be used for a fair comparison.")


def class_counts(y):
    return {LABELS[i - 1]: int((y == i).sum()) for i in CLASS_IDS}


def score_predictions(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted",
                                     zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted",
                               zero_division=0),
        "F1-score": f1_score(y_true, y_pred, average="weighted",
                             zero_division=0),
    }


def per_class_rows(model_name, split_name, y_true, y_pred):
    report = classification_report(
        y_true, y_pred, labels=CLASS_IDS, target_names=LABELS,
        output_dict=True, zero_division=0)
    rows = []
    for activity in LABELS:
        cell = report[activity]
        rows.append({
            "Model": model_name,
            "Split": split_name,
            "Activity": activity,
            "Precision": cell["precision"],
            "Recall": cell["recall"],
            "F1-score": cell["f1-score"],
            "Support": int(cell["support"]),
        })
    return rows


def save_confusion(y_true, y_pred, title, png_path, csv_path):
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)
    frame = pd.DataFrame(cm, index=LABELS, columns=LABELS)
    frame.to_csv(csv_path)

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=LABELS).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=45)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(png_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return frame


def hold_out_validation_subjects(subjects):
    """Pick validation volunteers from the training split only."""
    unique = np.sort(subjects.unique())
    n_val = int(round(len(unique) * VAL_SUBJECT_FRACTION))
    n_val = min(max(n_val, 1), len(unique) - 2)
    rng = np.random.RandomState(RANDOM_STATE)
    chosen = rng.choice(unique, size=n_val, replace=False)
    val_ids = {int(s) for s in chosen}
    fit_ids = {int(s) for s in unique if int(s) not in val_ids}
    return fit_ids, val_ids


def main():
    if not (DATA / "train" / "X_train.txt").exists():
        raise SystemExit(
            "Could not find data/UCI HAR Dataset/train/X_train.txt. "
            "Keep the original UCI HAR folder inside data/.")

    X_train, y_train, train_subjects = load_split("train")
    X_test, y_test, test_subjects = load_split("test")

    train_ids = {int(s) for s in train_subjects.unique()}
    test_ids = {int(s) for s in test_subjects.unique()}
    if train_ids & test_ids:
        raise SystemExit("A volunteer appears in both the UCI train and test files.")

    fit_ids, val_ids = hold_out_validation_subjects(train_subjects)
    if fit_ids & val_ids:
        raise SystemExit("Validation subjects overlap the fit subjects.")
    if not val_ids.issubset(train_ids):
        raise SystemExit("Validation subjects must come from the training split.")
    if val_ids & test_ids:
        raise SystemExit("Validation subjects overlap the official test split.")

    is_val = train_subjects.map(lambda s: int(s) in val_ids)
    X_fit, y_fit = X_train.loc[~is_val], y_train.loc[~is_val]
    X_val, y_val = X_train.loc[is_val], y_train.loc[is_val]

    assert_all_classes(y_fit, "Fit split")
    assert_all_classes(y_val, "Validation split")
    assert_all_classes(y_train, "Full training split")
    assert_all_classes(y_test, "Official test split")

    print("Features:", X_train.shape[1])
    print("Fit samples:", len(X_fit), "| volunteers:", sorted(fit_ids))
    print("Validation samples:", len(X_val), "| volunteers:", sorted(val_ids))
    print("Full training samples:", len(X_train), "| volunteers:", sorted(train_ids))
    print("Official test samples:", len(X_test), "| volunteers:", sorted(test_ids))
    missing = int(X_train.isnull().sum().sum() + X_test.isnull().sum().sum())
    print("Missing values:", missing)
    print("Model selection uses the validation volunteers only.")
    print("The official test volunteers are not scored until a model is chosen.\n")

    model_names = ["KNN (baseline)", "Random Forest"]
    selection_rows = []
    per_class = []
    # Keep validation predictions in memory so files are written only after
    # the test evaluation exists. Nothing is chosen from test scores.
    validation_predictions = {}

    for name in model_names:
        model = make_estimator(name)
        start = time.perf_counter()
        model.fit(X_fit.values, y_fit.values)
        train_time = time.perf_counter() - start

        start = time.perf_counter()
        pred = model.predict(X_val.values)
        predict_time = time.perf_counter() - start
        validation_predictions[name] = pred

        metrics = score_predictions(y_val, pred)
        selection_rows.append({
            "Model": name,
            "Split": "validation",
            "Role": "selection",
            "Samples": int(len(y_val)),
            "Train time (s)": train_time,
            "Predict time (s)": predict_time,
            **metrics,
        })
        per_class.extend(per_class_rows(name, "validation", y_val, pred))

        print(f"===== {name} on validation =====")
        print(classification_report(
            y_val, pred, labels=CLASS_IDS, target_names=LABELS, zero_division=0))

    best_name = max(selection_rows,
                    key=lambda row: (row["F1-score"], row["Accuracy"]))["Model"]
    print("Selected from validation F1-score:", best_name)
    print("Retraining that model on the full training split...")

    # New estimator. The validation fit is discarded so the saved model
    # has seen every training volunteer, and still has not seen the test set.
    final_model = make_estimator(best_name)
    start = time.perf_counter()
    final_model.fit(X_train.values, y_train.values)
    final_train_time = time.perf_counter() - start

    start = time.perf_counter()
    test_pred = final_model.predict(X_test.values)
    test_predict_time = time.perf_counter() - start
    test_metrics = score_predictions(y_test, test_pred)

    print(f"===== {best_name} on the official test set (final evaluation) =====")
    print(classification_report(
        y_test, test_pred, labels=CLASS_IDS, target_names=LABELS, zero_division=0))

    test_row = {
        "Model": best_name,
        "Split": "test",
        "Role": "final_test",
        "Samples": int(len(y_test)),
        "Train time (s)": final_train_time,
        "Predict time (s)": test_predict_time,
        **test_metrics,
    }
    results = pd.DataFrame(selection_rows + [test_row])
    for column in METRIC_COLUMNS:
        results[column] = results[column].astype(float).round(4)
    results = results[[
        "Model", "Split", "Role", "Samples",
        "Accuracy", "Precision", "Recall", "F1-score",
        "Train time (s)", "Predict time (s)",
    ]]
    results.to_csv(BASE / "model_results.csv", index=False)

    per_class_frame = pd.DataFrame(per_class + per_class_rows(
        best_name, "test", y_test, test_pred))
    for column in ["Precision", "Recall", "F1-score"]:
        per_class_frame[column] = per_class_frame[column].astype(float).round(4)
    per_class_frame.to_csv(BASE / "per_class_metrics.csv", index=False)

    for name in model_names:
        stem = file_stem(name)
        save_confusion(
            y_val, validation_predictions[name],
            f"{name} — validation (model selection)",
            BASE / f"confusion_matrix_{stem}.png",
            BASE / f"confusion_matrix_{stem}.csv",
        )
    save_confusion(
        y_test, test_pred,
        f"{best_name} — official test (after full training refit)",
        BASE / "confusion_matrix_test.png",
        BASE / "confusion_matrix_test.csv",
    )

    summary = {
        "selected_model": best_name,
        "selection_metric": "F1-score",
        "selection_average": "weighted",
        "selection_rule": (
            "Highest weighted F1-score on the validation volunteers. "
            "Accuracy breaks a tie. The official test set is not used "
            "for this choice."
        ),
        "validation": {
            "method": (
                "Hold out a share of training volunteers. All windows from "
                "a volunteer stay in fit or in validation."
            ),
            "subject_fraction": VAL_SUBJECT_FRACTION,
            "random_state": RANDOM_STATE,
            "fit_subjects": sorted(fit_ids),
            "validation_subjects": sorted(val_ids),
            "n_fit_samples": int(len(X_fit)),
            "n_validation_samples": int(len(X_val)),
        },
        "retrain": {
            "n_train_samples": int(len(X_train)),
            "train_subjects": sorted(train_ids),
            "note": (
                "After selection, a new copy of the winning algorithm is "
                "trained on every published training sample."
            ),
        },
        "final_test": {
            "n_test_samples": int(len(X_test)),
            "test_subjects": sorted(test_ids),
            "metrics": {key: round(float(test_metrics[key]), 4)
                        for key in ("Accuracy", "Precision", "Recall", "F1-score")},
            "note": (
                "Official UCI subject-wise test split. Scored once, after "
                "retraining. These figures are not used to choose the model."
            ),
        },
        "class_counts": {
            "fit": class_counts(y_fit),
            "validation": class_counts(y_val),
            "train_full": class_counts(y_train),
            "test": class_counts(y_test),
        },
        "dataset": {
            "name": "UCI Human Activity Recognition Using Smartphones",
            "n_features": int(X_train.shape[1]),
            "activities": LABELS,
            "age_range": "19-48",
            "n_volunteers_published": 30,
            "device": "Samsung Galaxy S II worn on the waist",
            "represents_elderly_participants": False,
        },
        "demo_note": (
            "demo_samples.csv is drawn from the validation volunteers. "
            "The saved model is later trained on all training volunteers, "
            "so agreement on those rows is not the official test score."
        ),
        "upload_note": (
            "sample_upload.csv contains training-split feature rows without "
            "labels. Uploaded rows are saved records, not live sensor readings."
        ),
    }
    (BASE / "selection_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    joblib.dump(final_model, BASE / "model.joblib")

    # Demo rows are validation records, not official test records.
    demo = X_val.sample(n=min(200, len(X_val)), random_state=RANDOM_STATE).copy()
    demo.columns = [str(c) for c in demo.columns]
    demo["true_label"] = y_val.loc[demo.index].values
    demo.to_csv(BASE / "demo_samples.csv", index=False)

    # Upload example: training features only, no labels, same 561-column layout.
    X_train.sample(5, random_state=1).to_csv(
        BASE / "sample_upload.csv", header=False, index=False)

    print("\n", results.to_string(index=False))
    print("\nSaved model:", best_name)
    print("Wrote model.joblib, model_results.csv, per_class_metrics.csv,")
    print("selection_summary.json, confusion matrices, demo_samples.csv,")
    print("and sample_upload.csv")


if __name__ == "__main__":
    main()
