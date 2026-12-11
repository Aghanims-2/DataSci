"""
IT Service Desk Ticket Classifier
COPE0683X - Introduction to Data Science

1. Train once:   python src/train.py
2. Run the app:  streamlit run app.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.stats import chi2_contingency, kruskal
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from pipeline import (DATA_FILE, LABEL_COL, TEXT_COL, artifacts_exist,  # noqa: E402
                      coverage_curve, load_artifacts, load_data,
                      train_and_evaluate)

st.set_page_config(page_title="Ticket Classifier", layout="wide")


# ---------- Load models ----------
@st.cache_resource(show_spinner="Loading models...")
def get_models(_stamp):
    return load_artifacts()


@st.cache_data(show_spinner="Loading dataset...")
def get_data(path):
    return load_data(path)


def model_stamp():
    p = os.path.join(os.path.dirname(DATA_FILE), "..", "..", "models", "metrics.json")
    return os.path.getmtime(p) if os.path.exists(p) else 0


st.sidebar.title("Ticket Classifier")

if not artifacts_exist():
    st.warning("No trained models found. Run `python src/train.py`, "
               "or train here (takes a few minutes).")
    if os.path.exists(DATA_FILE) and st.button("Train now (no cross-validation)"):
        with st.status("Training...", expanded=True) as s:
            train_and_evaluate(get_data(DATA_FILE), cv_folds=0, log=st.write)
            s.update(label="Done", state="complete")
        st.rerun()
    st.stop()

info, pipes, eval_data = get_models(model_stamp())
best_name = info["best_model"]
names = list(pipes)

st.sidebar.metric("Trained on", f"{info['n_rows']:,} tickets")
st.sidebar.metric("Best model", best_name)
threshold = st.sidebar.slider(
    "Auto-route confidence threshold", 0.0, 0.95, 0.60, 0.05,
    help="Tickets below this confidence are flagged for a person to review.")


def route(conf):
    return "Auto-route" if conf >= threshold else "Needs review"


tab_one, tab_batch, tab_models, tab_eda = st.tabs(
    ["Classify a ticket", "Batch classify", "Model performance", "Explore data"])


# ---------- Tab 1: single ticket ----------
with tab_one:
    st.header("Classify a ticket")
    model_name = st.selectbox("Model", names, index=names.index(best_name))
    text = st.text_area("Ticket description", height=150,
                        placeholder="e.g. cannot log in to my account after password reset")

    if st.button("Classify", type="primary") and text.strip():
        pipe = pipes[model_name]
        proba = pipe.predict_proba([text])[0]
        classes = pipe.classes_
        order = proba.argsort()[::-1]
        label, conf = classes[order[0]], proba[order[0]]

        c1, c2, c3 = st.columns(3)
        c1.metric("Category", label)
        c2.metric("Confidence", f"{conf:.0%}")
        c3.metric("Action", route(conf))
        if conf < threshold:
            st.warning(f"Low confidence. Second guess: **{classes[order[1]]}** "
                       f"({proba[order[1]]:.0%}). Send to a person for triage.")

        st.bar_chart(pd.DataFrame({"Probability": proba}, index=classes)
                     .sort_values("Probability", ascending=False))

        # Terms that pushed the prediction (Naive Bayes and Logistic Regression)
        clf = pipe.named_steps["clf"]
        weights = None
        if hasattr(clf, "coef_"):
            weights = clf.coef_[list(clf.classes_).index(label)]
        elif hasattr(clf, "feature_log_prob_"):
            weights = clf.feature_log_prob_[list(clf.classes_).index(label)]
        if weights is not None:
            tfidf = pipe.named_steps["tfidf"]
            vec = tfidf.transform([text])
            nz = vec.nonzero()[1]
            if len(nz):
                vocab = np.array(tfidf.get_feature_names_out())
                top = pd.DataFrame({"Term": vocab[nz],
                                    "Contribution": vec.toarray()[0][nz] * weights[nz]})
                st.caption("Terms in your text with the most weight toward this category")
                st.dataframe(top.sort_values("Contribution", ascending=False).head(10),
                             hide_index=True)
        else:
            st.caption("Switch to Logistic Regression to see which terms drove the prediction.")


# ---------- Tab 2: batch ----------
with tab_batch:
    st.header("Batch classify")
    st.write("Upload a CSV of tickets. Each one gets a category, a confidence, "
             "and a routing decision.")
    up = st.file_uploader("Tickets CSV", type="csv", key="batch")
    if up is not None:
        batch = pd.read_csv(up)
        text_cols = [c for c in batch.columns
                     if pd.api.types.is_string_dtype(batch[c]) or batch[c].dtype == object]
        if not text_cols:
            st.error("No text column found in this CSV.")
        else:
            default = text_cols.index(TEXT_COL) if TEXT_COL in text_cols else 0
            col = st.selectbox("Column with ticket text", text_cols, index=default)
            bmodel = st.selectbox("Model", names, index=names.index(best_name), key="bm")
            texts = batch[col].fillna("").astype(str)
            proba = pipes[bmodel].predict_proba(texts)
            classes = pipes[bmodel].classes_
            batch["predicted_category"] = classes[proba.argmax(axis=1)]
            batch["confidence"] = proba.max(axis=1).round(3)
            batch["action"] = batch["confidence"].map(route)

            auto = (batch["action"] == "Auto-route").mean()
            c1, c2, c3 = st.columns(3)
            c1.metric("Tickets", f"{len(batch):,}")
            c2.metric("Auto-routed", f"{auto:.0%}")
            c3.metric("Needs review", f"{1 - auto:.0%}")

            if LABEL_COL in batch.columns:
                acc = (batch["predicted_category"] == batch[LABEL_COL]).mean()
                st.info(f"This file has true labels. Accuracy: {acc:.1%}")

            st.bar_chart(batch["predicted_category"].value_counts())
            st.dataframe(batch, use_container_width=True)
            st.download_button("Download results", batch.to_csv(index=False),
                               "classified_tickets.csv", "text/csv")


# ---------- Tab 3: model performance ----------
with tab_models:
    st.header("Model performance")
    st.caption(f"Hold-out test set: {info['test_size']:,} tickets (20%, stratified). "
               "Macro F1 is the main metric because the classes are imbalanced.")
    summary = pd.DataFrame(info["models"]).T.rename(columns={
        "accuracy": "Accuracy", "macro_f1": "Macro F1", "weighted_f1": "Weighted F1",
        "cv_macro_f1_mean": "CV Macro F1 (mean)", "cv_macro_f1_std": "CV Macro F1 (std)"})
    summary = summary.dropna(axis=1, how="all").astype(float)
    st.dataframe(summary.style.format("{:.3f}").highlight_max(
        subset=[c for c in summary.columns if "std" not in c], color="#2e7d32"))

    pick = st.selectbox("Details for", names, index=names.index(best_name), key="perf")
    m = eval_data["models"][pick]
    y_test = eval_data["y_test"]

    st.subheader("Feasibility: how much can be automated?")
    curve = coverage_curve(m["proba"], y_test, m["classes"])
    row = curve.iloc[(curve["threshold"] - threshold).abs().argmin()]
    st.write(f"At the current threshold ({threshold:.2f}), **{row['auto_routed']:.0%}** "
             f"of tickets are routed automatically with **{row['accuracy_of_routed']:.1%}** "
             f"accuracy. The other {1 - row['auto_routed']:.0%} go to a person.")
    st.line_chart(curve.set_index("threshold")[["auto_routed", "accuracy_of_routed"]])

    labels = sorted(set(y_test))
    c1, c2 = st.columns(2)
    with c1:
        cm = confusion_matrix(y_test, m["pred"], labels=labels, normalize="true")
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        ax.set_title("Normalized confusion matrix")
        plt.xticks(rotation=45, ha="right")
        st.pyplot(fig)
    with c2:
        report = classification_report(y_test, m["pred"], output_dict=True)
        st.dataframe(pd.DataFrame(report).T.round(3))


# ---------- Tab 4: EDA ----------
with tab_eda:
    st.header("Exploratory data analysis")
    if not os.path.exists(DATA_FILE):
        st.info("Dataset not found in data/raw.")
    else:
        df = get_data(DATA_FILE)
        order = df[LABEL_COL].value_counts().index
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.countplot(y=df[LABEL_COL], order=order, ax=ax)
            ax.set_title("Tickets per category")
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.boxplot(x="length", y=LABEL_COL, data=df, order=order,
                        showfliers=False, ax=ax)
            ax.set_title("Ticket length (words) by category")
            st.pyplot(fig)

        st.subheader("Kruskal-Wallis: does ticket length differ by category?")
        h, p = kruskal(*[g["length"].values for _, g in df.groupby(LABEL_COL)])
        st.write(f"H = {h:.2f}, p = {p:.3g} "
                 f"({'significant' if p < 0.05 else 'not significant'} at 0.05)")

        st.subheader("Chi-square: is a word tied to a category?")
        word = st.text_input("Word", value="purchase").strip().lower()
        if word:
            has_word = df[TEXT_COL].str.lower().str.contains(rf"\b{word}\b", regex=True)
            table = pd.crosstab(df[LABEL_COL], has_word)
            if table.shape[1] == 2:
                chi2, p, dof, _ = chi2_contingency(table)
                st.write(f"chi2 = {chi2:.2f}, dof = {dof}, p = {p:.3g}")
                st.caption(f"Where tickets containing '{word}' fall")
                st.bar_chart((table[True] / table[True].sum()).sort_values(ascending=False))
            else:
                st.info(f"'{word}' never appears (or appears in every ticket).")
