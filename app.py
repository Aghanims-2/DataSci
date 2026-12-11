"""
IT Service Desk Ticket Classification System
COPE0683X - Introduction to Data Science

1. Train once:   python src/train.py
2. Run the app:  streamlit run app.py
"""

import os
import sys

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.stats import chi2_contingency, kruskal
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import history  # noqa: E402
from pipeline import (DATA_FILE, LABEL_COL, MODEL_DIR, TEXT_COL,  # noqa: E402
                      artifacts_exist, coverage_curve, load_artifacts,
                      load_data, train_and_evaluate)

st.set_page_config(page_title="Ticket Classifier", page_icon=":material/support_agent:",
                   layout="wide")

# ---------- Look and feel ----------
ACCENT = "#38BDF8"
CARD = "#131C2E"
BORDER = "#22304A"
MUTED = "#94A3B8"
CATEGORY_COLORS = {
    "Access": "#60A5FA", "Administrative rights": "#A78BFA", "HR Support": "#F472B6",
    "Hardware": "#FBBF24", "Internal Project": "#34D399", "Miscellaneous": "#94A3B8",
    "Purchase": "#FB923C", "Storage": "#22D3EE",
}

st.markdown(f"""
<style>
.block-container {{ padding-top: 2.2rem; max-width: 1200px; }}
[data-testid="stSidebar"] {{ border-right: 1px solid {BORDER}; }}
[data-testid="stMetric"] {{
    background: {CARD}; border: 1px solid {BORDER}; border-radius: 12px;
    padding: 14px 18px;
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.85rem; }}
.page-sub {{ color: {MUTED}; margin-top: -0.6rem; margin-bottom: 1.4rem; }}
.brand {{ display:flex; align-items:center; gap:10px; margin-bottom: 4px; }}
.brand-icon {{
    width:38px; height:38px; border-radius:10px; display:flex; align-items:center;
    justify-content:center; background: linear-gradient(135deg, #38BDF8, #6366F1);
    font-size: 20px;
}}
.brand-name {{ font-weight:700; font-size:1.05rem; line-height:1.1; }}
.brand-tag {{ color:{MUTED}; font-size:0.75rem; }}
.result {{
    background:{CARD}; border:1px solid {BORDER}; border-radius:14px; padding:20px 24px;
}}
.result .lbl {{ color:{MUTED}; font-size:0.8rem; text-transform:uppercase;
                letter-spacing:0.06em; }}
.result .cat {{ font-size:2rem; font-weight:700; margin:2px 0 12px; }}
.bar {{ height:10px; background:#1E293B; border-radius:6px; overflow:hidden; }}
.bar > div {{ height:100%; border-radius:6px; }}
.badge {{ display:inline-block; padding:4px 12px; border-radius:999px;
          font-size:0.8rem; font-weight:600; }}
.badge.auto {{ background:rgba(52,211,153,0.15); color:#34D399; }}
.badge.review {{ background:rgba(251,191,36,0.15); color:#FBBF24; }}
.chip {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.8rem;
         margin:2px 4px 2px 0; border:1px solid {BORDER}; }}
.nav-head {{ color:{MUTED}; font-size:0.72rem; text-transform:uppercase;
             letter-spacing:0.08em; margin:18px 0 4px 4px; }}
[data-testid="stSidebar"] [data-testid="stPageLink"] a {{ border-radius:8px; padding:6px 10px; }}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover {{ background:#1A2540; }}
.model-card {{ background:{CARD}; border:1px solid {BORDER}; border-radius:10px;
               padding:10px 12px; margin-top:8px; }}
.model-card .lbl {{ color:{MUTED}; font-size:0.75rem; }}
.brand {{ margin: -8px 0 6px 0; }}
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stPageLink"]) {{
    margin-bottom: -14px; }}
</style>
""", unsafe_allow_html=True)

# Matplotlib charts styled to match the app
plt.rcParams.update({
    "figure.facecolor": CARD, "axes.facecolor": CARD, "savefig.facecolor": CARD,
    "axes.edgecolor": BORDER, "axes.labelcolor": "#E2E8F0", "text.color": "#E2E8F0",
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": BORDER,
    "axes.spines.top": False, "axes.spines.right": False,
})

SHORT_TICKET_WORDS = 6
DETAIL_TIPS = [
    "Which device, system, or application is affected",
    "The exact error message, if any",
    "When it started and whether it happens every time",
    "What you were trying to do, and what you already tried",
]
EXAMPLES = {
    "Wi-Fi issue": "My laptop cannot connect to the office Wi-Fi since this morning",
    "Storage full": "My unit has been running very slow and my storage capacity is almost full",
    "New license": "Need to purchase a new license for Adobe Acrobat for the finance team",
    "Admin": "Requesting admin rights to install Python on my workstation",
    "Vague": "cannot access",
}


def header(title, subtitle):
    st.title(title)
    st.markdown(f"<div class='page-sub'>{subtitle}</div>", unsafe_allow_html=True)


def color_of(cat):
    return CATEGORY_COLORS.get(cat, ACCENT)


def category_bars(series, value_title, fmt=None, height=None):
    """Horizontal bar chart with one color per category."""
    df = series.rename_axis("Category").reset_index(name="Value")
    domain = list(CATEGORY_COLORS)
    extra = [c for c in df["Category"] if c not in domain]
    axis = alt.Axis(format=fmt) if fmt else alt.Axis(format="d", tickMinStep=1)
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Value:Q", title=value_title, axis=axis),
        y=alt.Y("Category:N", sort="-x", title=None),
        color=alt.Color("Category:N", legend=None, scale=alt.Scale(
            domain=domain + extra,
            range=list(CATEGORY_COLORS.values()) + [ACCENT] * len(extra))),
        tooltip=["Category", alt.Tooltip("Value:Q", format=fmt or ",")],
    ).properties(height=height or 30 * len(df) + 50)
    st.altair_chart(chart, width="stretch")


# ---------- Loading ----------
@st.cache_resource(show_spinner="Loading models...")
def get_models(_stamp):
    return load_artifacts()


@st.cache_data(show_spinner="Loading dataset...")
def get_data(path):
    return load_data(path)


if not artifacts_exist():
    header("Ticket Classifier", "No trained models found yet.")
    st.warning("Run `python src/train.py`, or train here (takes a few minutes).")
    if os.path.exists(DATA_FILE) and st.button("Train now (no cross-validation)",
                                               type="primary"):
        with st.status("Training...", expanded=True) as s:
            train_and_evaluate(get_data(DATA_FILE), cv_folds=0, log=st.write)
            s.update(label="Done", state="complete")
        st.rerun()
    st.stop()

stamp = os.path.getmtime(os.path.join(MODEL_DIR, "metrics.json"))
info, pipes, eval_data = get_models(stamp)
best_name = info["best_model"]
names = list(pipes)
categories = sorted(eval_data["models"][best_name]["classes"])


def predict_all(texts):
    return {name: (pipe.classes_, pipe.predict_proba(texts)) for name, pipe in pipes.items()}


# ======================================================================
# Pages
# ======================================================================
STATUS_COLORS = {
    history.STATUS_AUTO: "#34D399", history.STATUS_PENDING: "#FBBF24",
    history.STATUS_CONFIRMED: "#38BDF8", history.STATUS_CORRECTED: "#F472B6",
}


def ring(value, color, center_text, sub_text, size=165):
    """Progress ring for a 0-1 score, with text in the middle."""
    df = pd.DataFrame({"part": ["value", "rest"], "v": [value, 1 - value]})
    arc = alt.Chart(df).mark_arc(innerRadius=size * 0.36, outerRadius=size * 0.48,
                                 cornerRadius=6).encode(
        theta=alt.Theta("v:Q", stack=True),
        order=alt.Order("part:N", sort="descending"),
        color=alt.Color("part:N", legend=None,
                        scale=alt.Scale(domain=["value", "rest"], range=[color, "#1E293B"])),
        tooltip=alt.value(None))
    big = alt.Chart(pd.DataFrame({"t": [center_text]})).mark_text(
        fontSize=size * 0.17, fontWeight="bold", color="#E2E8F0", dy=-6).encode(text="t:N")
    small = alt.Chart(pd.DataFrame({"t": [sub_text]})).mark_text(
        fontSize=12, color=MUTED, dy=size * 0.12).encode(text="t:N")
    return (arc + big + small).properties(height=size).configure_view(strokeWidth=0)


def donut(counts, colors, center_text, sub_text, size=165):
    df = counts.rename_axis("Status").reset_index(name="Tickets")
    df = df[df["Tickets"] > 0]
    arc = alt.Chart(df).mark_arc(innerRadius=size * 0.33, outerRadius=size * 0.48,
                                 padAngle=0.02, cornerRadius=4).encode(
        theta="Tickets:Q",
        color=alt.Color("Status:N", legend=None, scale=alt.Scale(
            domain=list(colors), range=list(colors.values()))),
        tooltip=["Status", "Tickets"])
    big = alt.Chart(pd.DataFrame({"t": [center_text]})).mark_text(
        fontSize=size * 0.16, fontWeight="bold", color="#E2E8F0", dy=-6).encode(text="t:N")
    small = alt.Chart(pd.DataFrame({"t": [sub_text]})).mark_text(
        fontSize=12, color=MUTED, dy=size * 0.1).encode(text="t:N")
    return (arc + big + small).properties(height=size).configure_view(strokeWidth=0)


def legend_rows(items):
    """items: list of (color, label, value)."""
    return "".join(
        f"<div style='display:flex;align-items:center;justify-content:space-between;"
        f"padding:5px 0;border-bottom:1px solid {BORDER}'>"
        f"<span><span style='display:inline-block;width:10px;height:10px;border-radius:3px;"
        f"background:{c};margin-right:8px'></span>{lbl}</span><b>{val}</b></div>"
        for c, lbl, val in items)


def page_dashboard():
    header("Dashboard", "Overview of the models and the service desk activity.")

    test_n = info["test_size"]
    train_n = info.get("train_size", info["n_rows"] - test_n)
    best = info["models"][best_name]
    y_test = pd.Series(eval_data["y_test"])

    # ----- Model -----
    st.subheader("Model")
    c1, c2, c3 = st.columns([1, 1.3, 1.5])
    with c1, st.container(border=True, height=360):
        st.markdown("**Best model score**")
        st.altair_chart(ring(best["macro_f1"], ACCENT, f"{best['macro_f1']:.1%}", "Macro F1"),
                        width="stretch")
        st.markdown(f"<div style='text-align:center'><b>{best_name}</b><br>"
                    f"<span style='color:{MUTED};font-size:0.85rem'>Accuracy "
                    f"{best['accuracy']:.1%}</span></div>", unsafe_allow_html=True)

    with c2, st.container(border=True, height=360):
        st.markdown("**Model comparison**")
        comp = pd.DataFrame([{"Model": n.replace(" (baseline)", ""),
                              "Macro F1": info["models"][n]["macro_f1"],
                              "Best": n == best_name} for n in names])
        bars = alt.Chart(comp).mark_bar(cornerRadiusEnd=5, height=26).encode(
            x=alt.X("Macro F1:Q", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%", tickCount=5, title=None)),
            y=alt.Y("Model:N", sort=None, title=None),
            color=alt.condition("datum.Best", alt.value(ACCENT), alt.value("#334155")),
            tooltip=["Model", alt.Tooltip("Macro F1:Q", format=".1%")])
        labels = bars.mark_text(align="left", dx=6, color="#E2E8F0").encode(
            text=alt.Text("Macro F1:Q", format=".1%"), color=alt.value("#E2E8F0"))
        st.altair_chart((bars + labels).properties(height=170), width="stretch")
        base = info["models"][names[0]]["macro_f1"]
        st.caption(f"The best model improves macro F1 by **{best['macro_f1'] - base:+.1%}** "
                   "over the Naive Bayes baseline.")

    with c3, st.container(border=True, height=360):
        st.markdown("**Dataset**")
        split = pd.DataFrame({"Set": ["Training", "Testing"], "Tickets": [train_n, test_n]})
        split_bar = alt.Chart(split).mark_bar(height=22).encode(
            x=alt.X("Tickets:Q", stack="normalize", axis=None),
            color=alt.Color("Set:N", legend=None,
                            scale=alt.Scale(domain=["Training", "Testing"],
                                            range=[ACCENT, "#6366F1"])),
            order=alt.Order("Set:N", sort="descending"),
            tooltip=["Set", alt.Tooltip("Tickets:Q", format=",")]).properties(height=26)
        st.altair_chart(split_bar, width="stretch")
        st.markdown(legend_rows([(ACCENT, "Training", f"{train_n:,}"),
                                 ("#6366F1", "Testing", f"{test_n:,}")]),
                    unsafe_allow_html=True)

        mix = (y_test.value_counts(normalize=True).rename_axis("Category")
               .reset_index(name="Share"))
        mix_bar = alt.Chart(mix).mark_bar(height=22).encode(
            x=alt.X("Share:Q", stack="normalize", axis=None),
            color=alt.Color("Category:N", legend=None, scale=alt.Scale(
                domain=list(CATEGORY_COLORS), range=list(CATEGORY_COLORS.values()))),
            order=alt.Order("Share:Q", sort="descending"),
            tooltip=["Category", alt.Tooltip("Share:Q", format=".1%")]).properties(height=26)
        st.markdown(f"<div style='margin-top:14px'><b>{len(categories)} categories</b> "
                    f"<span style='color:{MUTED};font-size:0.85rem'>· share of tickets"
                    "</span></div>", unsafe_allow_html=True)
        st.altair_chart(mix_bar, width="stretch")
        chips = "".join(f"<span class='chip' style='color:{color_of(c)}'>{c}</span>"
                        for c in mix["Category"])
        st.markdown(f"<div style='line-height:1.9'>{chips}</div>", unsafe_allow_html=True)

    # ----- Activity -----
    st.subheader("Service desk activity")
    h = history.load()
    if h.empty:
        with st.container(border=True):
            st.markdown("**No tickets classified yet.**")
            st.caption("Classify a ticket to start building the history.")
            st.page_link(PAGES["classify"], label="Classify a ticket",
                         icon=":material/arrow_forward:")
        return

    counts = h["status"].value_counts().reindex(list(STATUS_COLORS), fill_value=0)
    auto_share = counts[history.STATUS_AUTO] / len(h)

    c1, c2, c3 = st.columns([1.15, 1, 1.5])
    with c1, st.container(border=True, height=440):
        st.markdown("**Ticket status**")
        st.altair_chart(donut(counts, STATUS_COLORS, f"{len(h):,}", "tickets"),
                        width="stretch")
        st.markdown(legend_rows([(STATUS_COLORS[s], s, int(counts[s])) for s in counts.index]),
                    unsafe_allow_html=True)

    with c2, st.container(border=True, height=440):
        st.markdown("**Automation**")
        st.altair_chart(ring(auto_share, "#34D399", f"{auto_share:.0%}", "auto-routed"),
                        width="stretch")
        pending = int(counts[history.STATUS_PENDING])
        reviewed = int(counts[history.STATUS_CONFIRMED] + counts[history.STATUS_CORRECTED])
        fixed = int(counts[history.STATUS_CORRECTED])
        st.markdown(
            f"<div style='text-align:center;color:{MUTED};font-size:0.9rem'>"
            f"{reviewed} reviewed by staff · {fixed} corrected</div>",
            unsafe_allow_html=True)
        if pending:
            st.page_link(PAGES["history"], label=f"Review {pending} pending tickets",
                         icon=":material/arrow_forward:")

    with c3, st.container(border=True, height=440):
        st.markdown("**Tickets by category**")
        category_bars(h["predicted"].value_counts(), "Tickets")

    with st.container(border=True):
        st.markdown("**Most recent tickets**")
        rows = []
        for _, r in h.head(6).iterrows():
            ticket = str(r["ticket"])
            ticket = (ticket[:90] + "…") if len(ticket) > 90 else ticket
            ticket = ticket.replace("<", "&lt;").replace(">", "&gt;")
            sc = STATUS_COLORS.get(r["status"], MUTED)
            when = pd.to_datetime(r["created_at"]).strftime("%b %d, %I:%M %p")
            rows.append(
                f"<div style='display:grid;grid-template-columns:1fr 170px 130px 130px;"
                f"gap:12px;align-items:center;padding:9px 0;border-bottom:1px solid {BORDER}'>"
                f"<span>{ticket}</span>"
                f"<span><span class='chip' style='color:{color_of(r['predicted'])}'>"
                f"{r['predicted']}</span></span>"
                f"<span><div class='bar' style='height:6px'><div style='width:"
                f"{r['confidence'] * 100:.0f}%;background:{color_of(r['predicted'])}'></div>"
                f"</div><span style='color:{MUTED};font-size:0.75rem'>"
                f"{r['confidence']:.0%} confidence</span></span>"
                f"<span style='color:{sc};font-size:0.85rem'>● {r['status']}"
                f"<br><span style='color:{MUTED};font-size:0.75rem'>{when}</span></span></div>")
        st.markdown("".join(rows), unsafe_allow_html=True)


def set_example(text):
    st.session_state["ticket_text"] = text


def page_classify():
    header("Classify a ticket",
           "Describe the issue in your own words. The system predicts the support "
           "category and decides whether it can be routed automatically.")

    left, right = st.columns([3, 2], gap="large")
    with left:
        text = st.text_area("Ticket description", key="ticket_text", height=150,
                            placeholder="e.g. My laptop cannot connect to the office Wi-Fi")
        st.caption("Try an example")
        ex_cols = st.columns(len(EXAMPLES))
        for col, (label, ex) in zip(ex_cols, EXAMPLES.items()):
            col.button(label, on_click=set_example, args=(ex,), width="stretch")
    with right, st.container(border=True):
        model_name = st.selectbox("Main model", names, index=names.index(best_name))
        st.caption(f"Tickets below **{st.session_state.threshold:.0%}** confidence "
                   "go to the review queue. Change this in the sidebar.")
        go = st.button("Classify ticket", type="primary", width="stretch",
                       icon=":material/auto_awesome:")

    if not go:
        return
    if not text.strip():
        st.error("Please describe the issue before classifying.")
        return

    threshold = st.session_state.threshold
    results = predict_all([text])
    classes, proba = results[model_name]
    proba = proba[0]
    order = proba.argsort()[::-1]
    label, conf = classes[order[0]], proba[order[0]]
    all_preds = {n: c[p[0].argmax()] for n, (c, p) in results.items()}
    agree = len(set(all_preds.values())) == 1
    short = len(text.split()) < SHORT_TICKET_WORDS
    needs_review = conf < threshold
    color = color_of(label)

    st.divider()
    left, right = st.columns([3, 2], gap="large")
    with left:
        badge = ("<span class='badge review'>Needs review</span>" if needs_review
                 else "<span class='badge auto'>Auto-route</span>")
        second = (f"<div style='color:{MUTED};margin-top:10px'>Second guess: "
                  f"<b>{classes[order[1]]}</b> ({proba[order[1]]:.0%})</div>")
        st.markdown(f"""
        <div class='result'>
          <div class='lbl'>Predicted category</div>
          <div class='cat' style='color:{color}'>{label}</div>
          <div style='display:flex;justify-content:space-between;margin-bottom:6px'>
            <span class='lbl'>Confidence</span><b>{conf:.0%}</b></div>
          <div class='bar'><div style='width:{conf * 100:.0f}%;background:{color}'></div></div>
          <div style='margin-top:14px'>{badge}</div>
          {second}
        </div>""", unsafe_allow_html=True)

        if needs_review or short:
            with st.container(border=True):
                st.markdown(":material/lightbulb: **Help the service desk route this faster**")
                st.markdown("\n".join(f"- {t}" for t in DETAIL_TIPS))

    with right:
        st.markdown("**All models**")
        rows = "".join(
            f"<div style='display:flex;justify-content:space-between;padding:8px 0;"
            f"border-bottom:1px solid {BORDER}'><span>{n}</span>"
            f"<span><span class='chip' style='color:{color_of(c[p[0].argmax()])}'>"
            f"{c[p[0].argmax()]}</span> {p[0].max():.0%}</span></div>"
            for n, (c, p) in results.items())
        st.markdown(f"<div class='result' style='padding:10px 18px'>{rows}</div>",
                    unsafe_allow_html=True)
        st.caption(":material/check_circle: All three models agree." if agree else
                   ":material/warning: The models disagree, so the ticket may be ambiguous.")

    st.markdown("**Probability by category**")
    category_bars(pd.Series(proba, index=classes), "Probability", fmt=".0%")

    pipe = pipes[model_name]
    clf = pipe.named_steps["clf"]
    weights = None
    if hasattr(clf, "coef_"):
        weights = clf.coef_[list(clf.classes_).index(label)]
    elif hasattr(clf, "feature_log_prob_"):
        weights = clf.feature_log_prob_[list(clf.classes_).index(label)]
    with st.expander("Relevant terms", icon=":material/search:"):
        if weights is None:
            st.caption("Term weights are shown for Logistic Regression and Naive Bayes. "
                       "Pick one as the main model to see them.")
        else:
            tfidf = pipe.named_steps["tfidf"]
            vec = tfidf.transform([text])
            nz = vec.nonzero()[1]
            if len(nz):
                vocab = np.array(tfidf.get_feature_names_out())
                top = (pd.DataFrame({"Term": vocab[nz],
                                     "Weight": vec.toarray()[0][nz] * weights[nz]})
                       .sort_values("Weight", ascending=False).head(10))
                st.dataframe(top, hide_index=True, width="stretch",
                             column_config={"Weight": st.column_config.NumberColumn(
                                 "Weight toward category", format="%.3f")})
            st.caption("TF-IDF value times the model's weight for the predicted category. "
                       "These are signals the model used, not proof of cause.")

    history.save(text, model_name, label, conf, all_preds, needs_review)
    st.toast("Saved to classification history", icon=":material/history:")


def page_batch():
    header("Batch classify",
           "Upload a CSV of tickets. Each one gets a category, a confidence and a "
           "routing decision.")
    threshold = st.session_state.threshold
    up = st.file_uploader("Tickets CSV", type="csv")
    if up is None:
        st.caption("The file needs one column with the ticket text. If it also has a "
                   "Topic_group column, accuracy is reported.")
        return
    batch = pd.read_csv(up)
    text_cols = [c for c in batch.columns
                 if pd.api.types.is_string_dtype(batch[c]) or batch[c].dtype == object]
    if not text_cols:
        st.error("No text column found in this CSV.")
        return
    c1, c2 = st.columns(2)
    default = text_cols.index(TEXT_COL) if TEXT_COL in text_cols else 0
    col = c1.selectbox("Column with ticket text", text_cols, index=default)
    bmodel = c2.selectbox("Model", names, index=names.index(best_name))
    texts = batch[col].fillna("").astype(str)
    results = predict_all(texts)
    classes, proba = results[bmodel]
    batch["predicted_category"] = classes[proba.argmax(axis=1)]
    batch["confidence"] = proba.max(axis=1).round(3)
    batch["action"] = np.where(batch["confidence"] >= threshold, "Auto-route", "Needs review")

    auto = (batch["action"] == "Auto-route").mean()
    c = st.columns(4)
    c[0].metric("Tickets", f"{len(batch):,}")
    c[1].metric("Auto-routed", f"{auto:.0%}")
    c[2].metric("Needs review", f"{1 - auto:.0%}")
    if LABEL_COL in batch.columns:
        c[3].metric("Accuracy (vs. true labels)",
                    f"{(batch['predicted_category'] == batch[LABEL_COL]).mean():.1%}")

    left, right = st.columns([2, 3])
    with left, st.container(border=True):
        st.markdown("**Predicted categories**")
        category_bars(batch["predicted_category"].value_counts(), "Tickets")
    with right:
        st.dataframe(batch, width="stretch", height=380, column_config={
            "confidence": st.column_config.ProgressColumn(
                "confidence", min_value=0, max_value=1, format="percent")})
    c1, c2 = st.columns(2)
    c1.download_button("Download results", batch.to_csv(index=False),
                       "classified_tickets.csv", "text/csv", width="stretch",
                       icon=":material/download:")
    if c2.button(f"Save {len(batch):,} tickets to history", width="stretch",
                 icon=":material/save:"):
        preds = {n: c[p.argmax(axis=1)] for n, (c, p) in results.items()}
        history.save_many([{
            "ticket": t, "model": bmodel, "predicted": batch["predicted_category"].iat[i],
            "confidence": batch["confidence"].iat[i],
            "all_preds": {n: v[i] for n, v in preds.items()},
            "needs_review": batch["action"].iat[i] == "Needs review"}
            for i, t in enumerate(texts)])
        st.success("Saved. Low-confidence tickets are in the review queue.")


def page_history():
    header("History & review",
           "Confirm or correct uncertain predictions. Reviewed tickets can be used "
           "to retrain the models.")
    h = history.load()
    if h.empty:
        st.info("No tickets classified yet.")
        return

    pending = h[h["status"] == history.STATUS_PENDING]
    tab_queue, tab_all = st.tabs([f"Review queue ({len(pending)})", "All tickets"])

    with tab_queue:
        if pending.empty:
            st.success("All caught up. No tickets are waiting for review.",
                       icon=":material/task_alt:")
        else:
            st.caption("Change **Correct category** where the prediction is wrong, "
                       "then save.")
            edit = pending[["id", "ticket", "predicted", "confidence"]].copy()
            edit["correct_category"] = edit["predicted"]
            edited = st.data_editor(
                edit, hide_index=True, width="stretch",
                disabled=["id", "ticket", "predicted", "confidence"],
                column_config={
                    "id": st.column_config.NumberColumn("ID", width="small"),
                    "ticket": st.column_config.TextColumn("Ticket", width="large"),
                    "predicted": "Predicted",
                    "confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0, max_value=1, format="percent"),
                    "correct_category": st.column_config.SelectboxColumn(
                        "Correct category", options=categories, required=True)})
            if st.button("Save reviews", type="primary", icon=":material/done_all:"):
                for _, r in edited.iterrows():
                    history.review(int(r["id"]), r["correct_category"])
                st.toast(f"Reviewed {len(edited)} tickets", icon=":material/done_all:")
                st.rerun()

    with tab_all:
        status = st.pills("Status", sorted(h["status"].unique()),
                          selection_mode="multi", default=sorted(h["status"].unique()))
        view = h[h["status"].isin(status or [])]
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "confidence": st.column_config.ProgressColumn(
                "confidence", min_value=0, max_value=1, format="percent")})
        c1, c2 = st.columns(2)
        c1.download_button("Download history", view.to_csv(index=False),
                           "classification_history.csv", "text/csv", width="stretch",
                           icon=":material/download:")
        reviewed = history.reviewed_examples()
        c2.download_button(f"Download {len(reviewed)} reviewed tickets (training format)",
                           reviewed.to_csv(index=False), "reviewed_tickets.csv",
                           "text/csv", width="stretch", icon=":material/download:")
        st.caption("To learn from reviewed tickets, run `python src/train.py --with-reviews`.")


def page_performance():
    header("Model performance",
           f"Hold-out test set of {info['test_size']:,} tickets (20%, stratified). "
           "Macro F1 is the main metric because the classes are imbalanced.")
    threshold = st.session_state.threshold

    cols = st.columns(len(names))
    for col, name in zip(cols, names):
        m = info["models"][name]
        with col, st.container(border=True):
            tag = " · best" if name == best_name else ""
            st.markdown(f"**{name}**<span style='color:{ACCENT}'>{tag}</span>",
                        unsafe_allow_html=True)
            st.metric("Macro F1", f"{m['macro_f1']:.1%}",
                      delta=(f"{m['macro_f1'] - info['models'][names[0]]['macro_f1']:+.1%} "
                             "vs baseline") if name != names[0] else None)
            cv = (f"CV {m['cv_macro_f1_mean']:.1%} ± {m['cv_macro_f1_std']:.1%} · "
                  if m.get("cv_macro_f1_mean") else "")
            st.caption(f"{cv}Accuracy {m['accuracy']:.1%}")

    pick = st.segmented_control("Details for", names, default=best_name)
    pick = pick or best_name
    m = eval_data["models"][pick]
    y_test = eval_data["y_test"]

    with st.container(border=True):
        st.markdown("**How much can be automated?**")
        curve = coverage_curve(m["proba"], y_test, m["classes"])
        row = curve.iloc[(curve["threshold"] - threshold).abs().argmin()]
        c = st.columns(3)
        c[0].metric("Threshold", f"{threshold:.2f}")
        c[1].metric("Auto-routed", f"{row['auto_routed']:.0%}")
        c[2].metric("Accuracy of auto-routed", f"{row['accuracy_of_routed']:.1%}")
        long = curve.melt("threshold", ["auto_routed", "accuracy_of_routed"],
                          var_name="Measure", value_name="Share").replace(
            {"auto_routed": "Share auto-routed", "accuracy_of_routed": "Accuracy of routed"})
        line = alt.Chart(long).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X("threshold:Q", title="Confidence threshold"),
            y=alt.Y("Share:Q", axis=alt.Axis(format="%"), title=None,
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Measure:N", scale=alt.Scale(range=[ACCENT, "#34D399"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["threshold", "Measure", alt.Tooltip("Share:Q", format=".1%")])
        rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
            color="#FBBF24", strokeDash=[4, 4]).encode(x="t:Q")
        st.altair_chart(line + rule, width="stretch")
        st.caption(f"At {threshold:.2f}, {row['auto_routed']:.0%} of tickets are routed "
                   f"automatically and the other {1 - row['auto_routed']:.0%} go to staff.")

    labels = sorted(set(y_test))
    left, right = st.columns([5, 4])
    with left, st.container(border=True):
        st.markdown("**Normalized confusion matrix**")
        cm = confusion_matrix(y_test, m["pred"], labels=labels, normalize="true")
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="mako", cbar=False,
                    xticklabels=labels, yticklabels=labels, ax=ax,
                    linewidths=0.5, linecolor=CARD)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        plt.xticks(rotation=40, ha="right")
        st.pyplot(fig)
    with right:
        with st.container(border=True):
            st.markdown("**Per-class results**")
            report = pd.DataFrame(classification_report(
                y_test, m["pred"], output_dict=True)).T.loc[labels]
            st.dataframe(report[["precision", "recall", "f1-score"]], width="stretch",
                         column_config={k: st.column_config.ProgressColumn(
                             k.capitalize(), min_value=0, max_value=1, format="%.2f")
                             for k in ["precision", "recall", "f1-score"]})
        with st.container(border=True):
            st.markdown("**Most confused pairs**")
            cm_raw = confusion_matrix(y_test, m["pred"], labels=labels)
            np.fill_diagonal(cm_raw, 0)
            pairs = (pd.DataFrame(cm_raw, index=labels, columns=labels).stack()
                     .rename("Tickets").reset_index()
                     .set_axis(["Actual", "Predicted as", "Tickets"], axis=1)
                     .sort_values("Tickets", ascending=False).head(5))
            st.dataframe(pairs, hide_index=True, width="stretch")


def page_eda():
    header("Explore data", "The dataset behind the models and the statistical tests "
                           "from the EDA.")
    if not os.path.exists(DATA_FILE):
        st.info("Dataset not found in data/raw.")
        return
    df = get_data(DATA_FILE)

    c = st.columns(3)
    c[0].metric("Tickets", f"{len(df):,}")
    c[1].metric("Categories", df[LABEL_COL].nunique())
    c[2].metric("Median length", f"{int(df['length'].median())} words")

    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown("**Tickets per category**")
        category_bars(df[LABEL_COL].value_counts(), "Tickets", height=320)
    with right, st.container(border=True):
        st.markdown("**Ticket length by category**")
        order = df[LABEL_COL].value_counts().index
        fig, ax = plt.subplots(figsize=(6, 4.1))
        sns.boxplot(x="length", y=LABEL_COL, data=df, order=order, showfliers=False,
                    palette={c: color_of(c) for c in order}, hue=LABEL_COL, legend=False,
                    ax=ax, linewidth=1, linecolor="#E2E8F0")
        ax.set_xlabel("Words"); ax.set_ylabel("")
        st.pyplot(fig)

    with st.container(border=True):
        st.markdown("**Kruskal-Wallis: does ticket length differ by category?**")
        h_stat, p = kruskal(*[g["length"].values for _, g in df.groupby(LABEL_COL)])
        c = st.columns(3)
        c[0].metric("H statistic", f"{h_stat:,.1f}")
        c[1].metric("p-value", f"{p:.2g}")
        c[2].metric("Result at 0.05", "Significant" if p < 0.05 else "Not significant")

    with st.container(border=True):
        st.markdown("**Chi-square: is a word tied to a category?**")
        word = st.text_input("Word", value="purchase").strip().lower()
        if word:
            has_word = df[TEXT_COL].str.lower().str.contains(rf"\b{word}\b", regex=True)
            table = pd.crosstab(df[LABEL_COL], has_word)
            if table.shape[1] == 2:
                chi2, p, dof, _ = chi2_contingency(table)
                c = st.columns(3)
                c[0].metric("Chi-square", f"{chi2:,.1f}")
                c[1].metric("Degrees of freedom", dof)
                c[2].metric("p-value", f"{p:.2g}")
                st.caption(f"Where tickets containing '{word}' fall")
                category_bars(table[True] / table[True].sum(), "Share of tickets", fmt=".0%")
            else:
                st.info(f"'{word}' never appears (or appears in every ticket).")


# ---------- Navigation ----------
PAGES = {
    "dashboard": st.Page(page_dashboard, title="Dashboard", icon=":material/space_dashboard:",
                         url_path="dashboard", default=True),
    "classify": st.Page(page_classify, title="Classify ticket", icon=":material/edit_note:",
                        url_path="classify"),
    "batch": st.Page(page_batch, title="Batch classify", icon=":material/upload_file:",
                     url_path="batch"),
    "history": st.Page(page_history, title="History & review", icon=":material/fact_check:",
                       url_path="history"),
    "performance": st.Page(page_performance, title="Model performance",
                           icon=":material/insights:", url_path="performance"),
    "eda": st.Page(page_eda, title="Explore data", icon=":material/bar_chart:",
                   url_path="explore"),
}
nav = st.navigation(list(PAGES.values()), position="hidden")

with st.sidebar:
    st.markdown(
        "<div class='brand'><div class='brand-icon'>🎫</div><div>"
        "<div class='brand-name'>Ticket Classifier</div>"
        "<div class='brand-tag'>IT Service Desk · COPE0683X</div></div></div>",
        unsafe_allow_html=True)
    st.markdown("<div class='nav-head'>Service desk</div>", unsafe_allow_html=True)
    pending_n = int((history.load()["status"] == history.STATUS_PENDING).sum())
    for key in ["dashboard", "classify", "batch"]:
        st.page_link(PAGES[key])
    st.page_link(PAGES["history"], label="History & review" +
                 (f"  ·  {pending_n} pending" if pending_n else ""))
    st.markdown("<div class='nav-head'>Research</div>", unsafe_allow_html=True)
    for key in ["performance", "eda"]:
        st.page_link(PAGES[key])

    st.markdown("<div class='nav-head'>Settings</div>", unsafe_allow_html=True)
    st.slider("Auto-route threshold", 0.0, 0.95, 0.60, 0.05, key="threshold",
              help="Tickets below this confidence are sent to the review queue.")
    best_f1 = info["models"][best_name]["macro_f1"]
    st.markdown(
        f"<div class='model-card'><div class='lbl'>Active model</div>"
        f"<div style='font-weight:600'>{best_name}</div>"
        f"<div class='lbl' style='margin-top:4px'>Macro F1 {best_f1:.1%} · "
        f"{info['n_rows']:,} tickets</div></div>", unsafe_allow_html=True)

nav.run()
