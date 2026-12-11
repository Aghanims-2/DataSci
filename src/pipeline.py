"""
Shared pipeline code for training (src/train.py) and the app (app.py).
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE = os.path.join(ROOT, "data", "raw", "all_tickets_processed_improved_v3.csv")
MODEL_DIR = os.path.join(ROOT, "models")
TEXT_COL, LABEL_COL = "Document", "Topic_group"
RANDOM_STATE = 42


def load_data(source=DATA_FILE):
    df = pd.read_csv(source)
    df = df[[TEXT_COL, LABEL_COL]].dropna()
    df[TEXT_COL] = df[TEXT_COL].astype(str)
    df["length"] = df[TEXT_COL].str.split().str.len()
    return df


def make_tfidf():
    return TfidfVectorizer(lowercase=True, stop_words="english",
                           ngram_range=(1, 2), min_df=2,
                           max_features=50000, sublinear_tf=True)


# Every model outputs probabilities so the app can show confidence.
# LinearSVC has none of its own, so it is wrapped in a calibrator.
MODELS = {
    "Naive Bayes (baseline)": lambda: MultinomialNB(alpha=0.1),
    "Logistic Regression": lambda: LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    "Linear SVM": lambda: CalibratedClassifierCV(
        LinearSVC(class_weight="balanced", random_state=RANDOM_STATE), cv=3),
}


def slug(name):
    return name.lower().replace(" ", "_").replace("(", "").replace(")", "")


def build(name):
    return Pipeline([("tfidf", make_tfidf()), ("clf", MODELS[name]())])


def train_and_evaluate(df, cv_folds=5, log=print, extra=None):
    """extra: optional reviewed tickets (Document, Topic_group) added to the
    training set only, so the test set stays comparable across runs."""
    X_train, X_test, y_train, y_test = train_test_split(
        df[TEXT_COL], df[LABEL_COL], test_size=0.2,
        stratify=df[LABEL_COL], random_state=RANDOM_STATE)
    n_extra = 0
    if extra is not None and len(extra):
        X_train = pd.concat([X_train, extra[TEXT_COL].astype(str)], ignore_index=True)
        y_train = pd.concat([y_train, extra[LABEL_COL]], ignore_index=True)
        n_extra = len(extra)
        log(f"Added {n_extra} staff-reviewed tickets to the training set")

    os.makedirs(MODEL_DIR, exist_ok=True)
    metrics, eval_data = {}, {"y_test": y_test.to_numpy(), "models": {}}

    for name in MODELS:
        log(f"Training {name}...")
        pipe = build(name)

        cv_scores = []
        if cv_folds:
            skf = StratifiedKFold(cv_folds, shuffle=True, random_state=RANDOM_STATE)
            cv_scores = cross_val_score(build(name), X_train, y_train, cv=skf,
                                        scoring="f1_macro", n_jobs=-1)

        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)
        classes = pipe.classes_
        pred = classes[proba.argmax(axis=1)]

        metrics[name] = {
            "accuracy": accuracy_score(y_test, pred),
            "macro_f1": f1_score(y_test, pred, average="macro"),
            "weighted_f1": f1_score(y_test, pred, average="weighted"),
            "cv_macro_f1_mean": float(np.mean(cv_scores)) if len(cv_scores) else None,
            "cv_macro_f1_std": float(np.std(cv_scores)) if len(cv_scores) else None,
        }
        eval_data["models"][name] = {"pred": pred, "proba": proba, "classes": classes}
        joblib.dump(pipe, os.path.join(MODEL_DIR, slug(name) + ".joblib"))
        log(f" macro F1 = {metrics[name]['macro_f1']:.3f}")

    best = max(metrics, key=lambda k: metrics[k]["macro_f1"])
    joblib.dump(eval_data, os.path.join(MODEL_DIR, "eval_data.joblib"))
    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump({"best_model": best, "n_rows": len(df),
                   "train_size": len(y_train), "test_size": len(y_test),
                   "reviewed_added": n_extra, "models": metrics}, f, indent=2)
    return best


def artifacts_exist():
    return os.path.exists(os.path.join(MODEL_DIR, "metrics.json"))


def load_artifacts():
    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        info = json.load(f)
    pipes = {name: joblib.load(os.path.join(MODEL_DIR, slug(name) + ".joblib"))
             for name in info["models"]}
    eval_data = joblib.load(os.path.join(MODEL_DIR, "eval_data.joblib"))
    return info, pipes, eval_data


def coverage_curve(proba, y_true, classes):
    """For each confidence threshold: share of tickets auto-routed and their accuracy."""
    conf = proba.max(axis=1)
    pred = classes[proba.argmax(axis=1)]
    correct = pred == y_true
    rows = []
    for t in np.round(np.arange(0.0, 1.0, 0.05), 2):
        mask = conf >= t
        rows.append({"threshold": t,
                     "auto_routed": mask.mean(),
                     "accuracy_of_routed": correct[mask].mean() if mask.any() else np.nan})
    return pd.DataFrame(rows)
