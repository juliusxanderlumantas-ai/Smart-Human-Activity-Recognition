import io
import json
import time
from html import escape
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Dark healthcare theme for Altair charts
alt.themes.register("healthcare_dark", lambda: {
    "config": {
        "background": None,
        "axis": {
            "gridColor": "#334155",
            "labelColor": "#94A3B8",
            "titleColor": "#E2E8F0",
            "domainColor": "#64748B",
            "tickColor": "#64748B"
        },
        "view": {"strokeWidth": 0, "fill": None},
        "legend": {
            "labelColor": "#94A3B8",
            "titleColor": "#E2E8F0",
            "symbolStrokeWidth": 2
        },
        "title": {
            "color": "#F8FAFC",
            "fontSize": 14,
            "fontWeight": 700
        }
    }
})
alt.themes.enable("healthcare_dark")

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model.joblib"
DEMO_PATH = BASE / "demo_samples.csv"
RESULTS_PATH = BASE / "model_results.csv"
PER_CLASS_PATH = BASE / "per_class_metrics.csv"
SUMMARY_PATH = BASE / "selection_summary.json"
CM_KNN = BASE / "confusion_matrix_knn.png"
CM_RF = BASE / "confusion_matrix_random.png"
CM_KNN_CSV = BASE / "confusion_matrix_knn.csv"
CM_RF_CSV = BASE / "confusion_matrix_random.csv"
CM_TEST = BASE / "confusion_matrix_test.png"
CM_TEST_CSV = BASE / "confusion_matrix_test.csv"

N_FEATURES = 561
MAX_ROWS = 500

LABELS = ["Walking", "Walking Upstairs", "Walking Downstairs",
          "Sitting", "Standing", "Laying"]
ICONS = {"Walking": "🚶", "Walking Upstairs": "🪜", "Walking Downstairs": "⬇️",
         "Sitting": "🪑", "Standing": "🧍", "Laying": "🛏️"}
COLORS = {"Walking": "#20C6B7", "Walking Upstairs": "#8B5CFD",
          "Walking Downstairs": "#F97316", "Sitting": "#10B981",
          "Standing": "#F59E0B", "Laying": "#64748B"}

# Plain descriptions of the six UCI activities. The phone in that study was
# worn on the waist during a scripted protocol.
ACTIVITIES = {
    "Walking": "Level walking. The waist-worn phone records a repeating gait cycle.",
    "Walking Upstairs": "Climbing stairs. The motion is still cyclic, with a lift on each step.",
    "Walking Downstairs": "Going down stairs. Steps stay cyclic, often with a sharper impact than level walking.",
    "Sitting": "Seated and not walking. Motion is small and the phone keeps a sitting orientation.",
    "Standing": "Upright and still. The phone stays vertical, with only small balance movements.",
    "Laying": "Lying down and still. UCI names this activity LAYING. The phone's orientation differs from sitting or standing.",
}

PAGES = [
    "Dashboard",
    "Predict activity",
    "Upload records",
    "Model performance",
    "Prediction history",
    "Dataset and sensors",
]

st.set_page_config(page_title="Physical Activity Recognition",
                   page_icon="🏃", layout="wide")

# ---------------------------------------------------------------- loading screen
# Custom full-screen animated loading interface shown during initialization.
LOADING_CSS = """
<style>
.loading-overlay {
    position: fixed !important;
    inset: 0 !important;
    background: #101827 !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    z-index: 2147483647 !important;
    overflow: hidden !important;
    pointer-events: auto !important;
    color: #F8FAFC !important;
    font-family: "Segoe UI", system-ui, sans-serif !important;
}
.loading-content {
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    width: auto !important;
    max-width: 100% !important;
    margin: 0 auto !important;
    gap: 16px !important;
}
.loading-icon {
    width: 64px !important;
    height: 64px !important;
    border: 4px solid #334155 !important;
    border-top: 4px solid #20C6B7 !important;
    border-radius: 50% !important;
    animation: spin 1s linear infinite !important;
    margin: 0 !important;
}
@keyframes spin {
    to { transform: rotate(360deg); }
}
@keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.7; transform: scale(1.1); }
}
.loading-bar-container {
    width: 300px !important;
    height: 6px !important;
    background: #334155 !important;
    border-radius: 3px !important;
    margin-top: 32px !important;
    overflow: hidden !important;
    margin-left: auto !important;
    margin-right: auto !important;
    position: relative !important;
}
.loading-bar {
    height: 100% !important;
    background: #20C6B7 !important;
    border-radius: 3px !important;
    width: 40% !important;
    position: absolute !important;
    left: 0 !important;
    animation: loadingBar 2s ease-in-out infinite !important;
}
@keyframes loadingBar {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(300%); }
}
.loading-title {
    font-size: 1.75rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.5px !important;
    margin: 0 0 8px 0 !important;
}
.loading-subtitle {
    color: #94A3B8 !important;
    font-size: 1rem !important;
    margin: 0 0 16px 0 !important;
}
.loading-message {
    color: #20C6B7 !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    animation: messageFade 3s ease-in-out infinite !important;
}
@keyframes messageFade {
    0%, 100% { opacity: 0.7; }
    50% { opacity: 1; }
}
/* Respect reduced-motion accessibility preference */
@media (prefers-reduced-motion: reduce) {
    .loading-icon {
        animation: none !important;
        border-top-color: #20C6B7 !important;
    }
    .loading-bar {
        animation: none !important;
        width: 50% !important;
    }
    .loading-message {
        animation: none !important;
        opacity: 1 !important;
    }
}
</style>
"""

LOADING_HTML = """
<div class="loading-overlay">
    <div class="loading-content">
        <div class="loading-icon"></div>
        <div class="loading-title">Smart Human Activity Recognition System</div>
        <div class="loading-subtitle">Initializing the application...</div>
        <div class="loading-bar-container">
            <div class="loading-bar"></div>
        </div>
        <div class="loading-message">Loading model and results...</div>
    </div>
</div>
"""

# ---------------------------------------------------------------- styling
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1180px;}
html, body, [class*="css"] {font-family: "Segoe UI", system-ui, sans-serif; color: #F8FAFC;}
.stApp {background: #101827;}
.hero {background: linear-gradient(135deg, #0f172a 0%, #101827 100%); border: 1px solid #334155; border-radius: 16px; padding: 28px 32px;
       margin-bottom: 20px; position: relative; overflow: hidden;}
.hero h1 {color: #FFFFFF; font-size: 2rem; margin: 0 0 8px 0;
          font-weight: 800; letter-spacing: -0.5px;}
.hero p {color: #CBD5E1; margin: 0; font-size: 1.02rem; max-width: 640px;
         line-height: 1.45;}
.hero svg {position: absolute; right: 0; bottom: 0; opacity: 0.6;}
.card {background: #1E293B; border: 1px solid #334155; border-radius: 12px;
       padding: 20px 24px; margin-bottom: 16px; box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);}
.act {background: #1E293B; border: 1px solid #334155; border-radius: 12px;
      padding: 20px 20px 18px 20px; min-height: 200px; display: flex;
      flex-direction: column; align-items: center; text-align: center;}
.act .icon {font-size: 3rem; margin-bottom: 10px; line-height: 1;}
.act .kicker {color: #20C6B7; font-size: 0.78rem; font-weight: 700;
              letter-spacing: 0.05em; text-transform: uppercase;}
.act .name {font-size: 1.12rem; font-weight: 700; margin: 6px 0 6px 0; color: #FFFFFF;}
.act .desc {color: #94A3B8; font-size: 0.88rem; line-height: 1.45; margin: 0;}
.result-card-centered {background: #1E293B; border: 1px solid #334155; border-radius: 16px;
                       padding: 28px 32px; margin-bottom: 20px; text-align: center;
                       box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);}
.result-icon-large {font-size: 4.5rem; line-height: 1; margin-bottom: 12px; display: block;}
.result-name-large {font-size: 2.75rem; font-weight: 800; color: #FFFFFF; margin: 0 0 8px 0;}
.confidence-badge {display: inline-flex; align-items: center; gap: 8px;
                   background: #20C6B7; color: #101827; font-weight: 800;
                   font-size: 1.25rem; padding: 10px 24px; border-radius: 12px;
                   margin: 14px 0; display: inline-block;}
.confidence-badge .conf-label {font-size: 0.85rem; font-weight: 600; opacity: 0.9;}
.badge-row {display: flex; gap: 16px; justify-content: center; align-items: center; margin: 16px 0; flex-wrap: wrap;}
.result-top {display: flex; align-items: center; gap: 16px; margin-bottom: 8px;}
.result-icon {font-size: 2.6rem; line-height: 1;}
.result-name {font-size: 2rem; font-weight: 800; color: #FFFFFF; margin: 0;}
.result-sub {color: #94A3B8; font-size: 0.95rem; margin: 2px 0 0 0;}
.badge {display: inline-block; padding: 5px 14px; border-radius: 999px;
        font-size: 0.85rem; font-weight: 700; margin-bottom: 14px;}
.badge-ok {background: #20C6B7; color: #101827;}
.badge-bad {background: #F59E0B; color: #101827;}
.hint {color: #94A3B8; font-size: 0.95rem; line-height: 1.45;}
.notice {background: #1E293B; border: 1px solid #334155; border-radius: 12px;
         padding: 16px 20px; color: #E2E8F0; margin-bottom: 16px; line-height: 1.45;}
.limit {background: #1E293B; border: 1px solid #334155; border-radius: 12px;
        padding: 18px 22px; color: #CBD5E1; line-height: 1.5;}
.limit b, .notice b {color: #FFFFFF;}
div.stButton > button, div.stDownloadButton > button {
    background: #20C6B7; color: #101827; font-weight: 700; border: none;
    border-radius: 12px; padding: 0.6rem 1.8rem;}
div.stButton > button:hover, div.stDownloadButton > button:hover {
    background: #35D4C4; color: #101827;}
div.stButton > button:active, div.stDownloadButton > button:active {
    background: #15AFA3;}
[data-testid="stSidebar"] {background: #172438; border-right: 1px solid #334155;}

/* Native sidebar navigation buttons */

[data-testid="stSidebar"] div.stButton > button {
    width: 100%;
    min-height: 48px;
    box-sizing: border-box;
    justify-content: flex-start;
    text-align: left;
    padding: 12px 14px;
    background: #1E293B;
    color: #CBD5E1;
    border: 1px solid #334155;
    border-left: 4px solid transparent;
    border-radius: 7px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.2s ease,
                border-color 0.2s ease,
                color 0.2s ease;
}

/* Navigation button text */

[data-testid="stSidebar"] div.stButton > button p {
    color: #CBD5E1 !important;
    font-size: 14px !important;
    font-weight: 600;
    text-align: left;
}

/* Hover effect */

[data-testid="stSidebar"] div.stButton > button:hover {
    background: #263D4D;
    border-color: #20C6B7;
    color: #F8FAFC;
}

/* Currently selected page */

[data-testid="stSidebar"] div.stButton >
button[data-testid="stBaseButton-primary"] {
    background: #174541;
    border: 1px solid #20C6B7;
    border-left: 4px solid #20C6B7;
    color: #20C6B7;
}

/* Selected page text */

[data-testid="stSidebar"] div.stButton >
button[data-testid="stBaseButton-primary"] p {
    color: #20C6B7 !important;
}

/* Selected page hover */

[data-testid="stSidebar"] div.stButton >
button[data-testid="stBaseButton-primary"]:hover {
    background: #1C514C;
    border-color: #20C6B7;
}

/* Keyboard accessibility */

[data-testid="stSidebar"] div.stButton > button:focus-visible {
    outline: 2px solid #20C6B7;
    outline-offset: 2px;
}

/* Reduced-motion accessibility */

@media (prefers-reduced-motion: reduce) {
    [data-testid="stSidebar"] div.stButton > button {
        transition: none !important;
    }
}
[data-testid="stSidebar"] p, [data-testid="stSidebar"] caption, [data-testid="stSidebar"] .stCaption {
    color: #94A3B8 !important;}
[data-testid="stMetric"] {background: #1E293B; border: 1px solid #334155;
    border-radius: 12px; padding: 16px 20px;}
[data-testid="stMetric"] label {color: #94A3B8 !important;}
[data-testid="stMetric"] [data-testid="stMetricValue"] {color: #FFFFFF !important;}
.sample-card {background: #1E293B; border: 1px dashed #334155;
    border-radius: 12px; padding: 28px 26px; text-align: center;}
.sample-card .q {font-size: 3rem; line-height: 1; color: #20C6B7;}
.sample-card .t {font-size: 1.15rem; font-weight: 700; color: #FFFFFF;
    margin: 8px 0 2px 0;}
.guess {border-radius: 10px; padding: 10px 14px; margin-top: 12px;
    font-weight: 600; font-size: 0.95rem;}
.guess-ok {background: #20C6B7; color: #101827;}
.guess-bad {background: #F59E0B; color: #101827;}
.section-label {color: #20C6B7; font-size: 0.78rem; font-weight: 800;
    letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 8px;}

/* ---------------------------------------------------------------- animations
   Respect reduced-motion accessibility preference */
@media (prefers-reduced-motion: reduce) {
    .block-container, .act, .result-appear,
    .stApp svg:not(.hero svg),
    [data-testid="stMetricValue"],
    div.stButton > button, div.stDownloadButton > button {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }
}

/* Page transition: subtle fade-in on navigation */
.block-container {
    animation: none;
}
@keyframes pageFadeIn {
    from { opacity: 0; transform: translateY(6px); }
    to { opacity: 1; transform: translateY(0); }
}

/* When the loading overlay is present, strip transforms/animations
   from block-container so position:fixed is relative to the viewport,
   not a transformed containing block. Normal page animations resume
   once the overlay is removed (no :has match). */
.block-container:has(.loading-overlay),
[data-testid="stMainBlockContainer"]:has(.loading-overlay) {
    animation: none !important;
    transform: none !important;
    filter: none !important;
    perspective: none !important;
    contain: none !important;
}

/* Activity cards: lift + teal glow on hover */
.act {
    transition: transform 0.3s ease, box-shadow 0.3s ease, border-color 0.3s ease;
}
.act:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 24px -4px rgba(32, 198, 183, 0.15);
    border-color: #20C6B7;
}

/* Individual activity icon hover animations */

.act-walking:hover .icon {
    animation: harIconWalk 1s ease-in-out infinite;
}

.act-walking-upstairs:hover .icon {
    animation: harIconUp 1s ease-in-out infinite;
}

.act-walking-downstairs:hover .icon {
    animation: harIconDown 1s ease-in-out infinite;
}

.act-sitting:hover .icon {
    animation: harIconSit 1.6s ease-in-out infinite;
}

.act-standing:hover .icon {
    animation: harIconStand 1.5s ease-in-out infinite;
}

.act-laying:hover .icon {
    animation: harIconLay 2s ease-in-out infinite;
}

/* Walking: gentle side-to-side movement */
@keyframes harIconWalk {
    0%, 100% { transform: translateX(0); }
    25% { transform: translateX(-5px); }
    75% { transform: translateX(5px); }
}

/* Walking upstairs: subtle upward movement */
@keyframes harIconUp {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-6px); }
}

/* Walking downstairs: subtle downward movement */
@keyframes harIconDown {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(6px); }
}

/* Sitting: gentle pulse */
@keyframes harIconSit {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.08); }
}

/* Standing: gentle sway */
@keyframes harIconStand {
    0%, 100% { transform: rotate(0deg); }
    25% { transform: rotate(-5deg); }
    75% { transform: rotate(5deg); }
}

/* Laying: slow breathing effect */
@keyframes harIconLay {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.05); }
}

/* Activity icon accessibility */
@media (prefers-reduced-motion: reduce) {
    .act:hover .icon {
        animation: none !important;
    }
}

/* Buttons: smooth hover/click transitions */
div.stButton > button, div.stDownloadButton > button {
    transition: all 0.2s ease;
}

/* Dashboard metrics: smooth entrance for Accuracy, Precision, Recall, F1-score */
[data-testid="stMetricValue"] {
    animation: metricValueIn 0.8s ease-out forwards;
}
@keyframes metricValueIn {
    from { opacity: 0; transform: scale(0.92); }
    to { opacity: 1; transform: scale(1); }
}

/* Prediction result: fade-in + subtle zoom when it appears */
.result-appear {
    animation: resultAppear 0.6s ease-out forwards;
}
@keyframes resultAppear {
    from { opacity: 0; transform: scale(0.94); }
    to { opacity: 1; transform: scale(1); }
}

/* Charts: subtle entrance fade (Altair/Vega SVG output) */
.stApp svg:not(.hero svg) {
    animation: chartFadeIn 0.7s ease-out forwards;
}
@keyframes chartFadeIn {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_results(path):
    return pd.read_csv(path)


@st.cache_data
def load_summary(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def to_name(value):
    """Turn a label (1-6 or text) into an activity name."""
    text = str(value).strip()
    if text in LABELS:
        return text
    try:
        i = int(float(text))
        if 1 <= i <= 6:
            return LABELS[i - 1]
    except ValueError:
        pass
    return text


def read_table(source):
    """Read a CSV with or without a header row."""
    raw = pd.read_csv(source, header=None)
    first = pd.to_numeric(raw.iloc[0], errors="coerce")
    if first.isna().any():
        raw.columns = raw.iloc[0].astype(str).str.strip()
        raw = raw.iloc[1:].reset_index(drop=True)
    return raw


def split_features(df):
    """Return (features, true_labels, error)."""
    labels = None
    if "true_label" in df.columns:
        labels = df["true_label"].map(to_name).reset_index(drop=True)
        df = df.drop(columns=["true_label"])
    if df.shape[1] != N_FEATURES:
        return None, None, (f"Expected {N_FEATURES} columns but found "
                            f"{df.shape[1]}. Upload a file with the "
                            f"{N_FEATURES} sensor features, such as "
                            "sample_upload.csv.")
    feats = df.apply(pd.to_numeric, errors="coerce")
    if feats.isna().any().any():
        return None, None, ("The file has empty or non-numeric values. "
                            "Every cell must be a number.")
    return feats.reset_index(drop=True), labels, None


def run_model(model, X):
    values = X.values
    pred = model.predict(values)
    names = [to_name(p) for p in pred]
    probs = None
    classes = [to_name(c) for c in getattr(model, "classes_", [])]
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(values)
    return names, probs, classes


def result_card(name, probs_row, actual=None):
    color = COLORS.get(name, "#20C6B7")
    conf = None
    if probs_row is not None:
        conf = float(np.max(probs_row)) * 100
    conf_text = f"{conf:.0f}%" if conf is not None else "-"
    parts = ['<div class="result-card-centered result-appear">']
    parts.append(f'<span class="result-icon-large">{ICONS.get(name, "🏃")}</span>')
    parts.append(f'<p class="result-name-large" style="color:{color}">{escape(name)}</p>')
    parts.append('<div class="badge-row">')
    parts.append(
        f'<div class="confidence-badge">'
        f'<span class="conf-label">Confidence</span>'
        f'<span>{conf_text}</span>'
        f'</div>')
    if actual is not None:
        if actual == name:
            parts.append('<span class="badge badge-ok">Matches the saved record label</span>')
        else:
            parts.append('<span class="badge badge-bad">Saved record label: '
                         f'{escape(actual)}</span>')
    parts.append('</div>')
    blurb = ACTIVITIES.get(name)
    if blurb:
        parts.append(f'<p class="hint">{escape(blurb)}</p>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def confidence_chart(probs_row, classes, title="Prediction confidence"):
    """Bar chart of class probabilities for one saved record."""
    frame = pd.DataFrame({
        "Activity": classes,
        "Confidence": [float(p) * 100 for p in probs_row],
    })
    chart = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Confidence:Q", title="Confidence (%)",
                    scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("Activity:N", sort="-x", title=None),
            color=alt.Color(
                "Activity:N",
                scale=alt.Scale(domain=LABELS,
                                range=[COLORS[name] for name in LABELS]),
                legend=None),
            tooltip=["Activity", alt.Tooltip("Confidence:Q", format=".1f")],
        )
        .properties(height=220, title=title)
    )
    st.altair_chart(chart, use_container_width=True)


def add_history(source, name, probs_row, actual=None):
    conf = f"{float(np.max(probs_row)) * 100:.0f}%" if probs_row is not None else "-"
    st.session_state.history.append({
        "Time": time.strftime("%H:%M:%S"),
        "Source": source,
        "Predicted": name,
        "Confidence": conf,
        "Dataset label": actual if actual is not None else "-",
    })


def record_banner():
    st.markdown(
        '<div class="notice"><b>Uploaded-record prediction.</b> '
        "This screen classifies saved rows of 561 engineered features. "
        "It does not read a phone accelerometer or gyroscope, and the rows "
        "are not live sensor readings.</div>",
        unsafe_allow_html=True)


def limitations_html():
    return (
        '<div class="limit"><b>Dataset limits</b><br>'
        "The UCI HAR records were collected in a controlled experiment, not "
        "during free daily life. A Samsung Galaxy S II was fixed on the waist. "
        "The published group is 30 volunteers aged 19–48. This is not a sample "
        "of elderly participants, and the system has not been tested on elderly "
        "people. A phone in a pocket, bag, or hand can look different to the "
        "model. Each row is a 2.56-second window already converted to 561 "
        "normalized features.</div>"
    )


def pct(value):
    return f"{float(value) * 100:.2f}%"


def selection_frame(results):
    if "Role" in results.columns:
        return results[results["Role"] == "selection"].copy()
    return results.iloc[0:0].copy()


def final_test_row(results):
    if "Role" in results.columns:
        rows = results[results["Role"] == "final_test"]
        if len(rows):
            return rows.iloc[0]
    return None


def highlight_diag(frame):
    styles = pd.DataFrame("", index=frame.index, columns=frame.columns)
    for label in frame.index:
        if label in frame.columns:
            styles.loc[label, label] = (
                "background-color: #20C6B7; color: #101827; font-weight: 800;")
    return styles


def show_cm_table(path):
    cm = pd.read_csv(path, index_col=0)
    cm.index.name = "Actual"
    st.dataframe(
        cm.style.apply(highlight_diag, axis=None).format("{:.0f}"),
        use_container_width=True)
    st.caption("Rows are the activity in the dataset. Columns are the model's "
               "prediction. Diagonal cells are correct.")


def describe_cm(cm, names):
    """Per-activity recall and the biggest off-diagonal mix-up."""
    totals = cm.sum(axis=1)
    per = {names[i]: cm[i, i] / totals[i] * 100 for i in range(len(names))
           if totals[i] > 0}
    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(np.argmax(off), off.shape)
    mix = (names[i], names[j], int(off[i, j])) if off[i, j] > 0 else None
    return per, mix


def metric_glossary():
    with st.expander("What do these scores mean?"):
        st.markdown(
            "- **Accuracy:** share of rows whose activity label matches the prediction.\n"
            "- **Precision:** when the model names an activity, how often that name is right. "
            "The table uses a weighted average across the six activities.\n"
            "- **Recall:** of the rows that truly are an activity, how many the model found. "
            "Also a weighted average in the comparison table.\n"
            "- **F1-score:** the balance of precision and recall. "
            "Validation F1 chooses the saved model.\n"
            "- **Train time / predict time:** wall-clock seconds on the split named in that row. "
            "Validation and test times use different numbers of rows, so they are not a speed contest."
        )


def pick_random(key, size):
    st.session_state[key] = int(np.random.randint(1, size + 1))


if "history" not in st.session_state:
    st.session_state.history = []

if "app_initialized" not in st.session_state:
    # First execution: render custom loading screen, then perform loading.
    # Rendering first ensures the overlay reaches the browser before the
    # potentially slow load_model() call runs.
    st.markdown(LOADING_CSS, unsafe_allow_html=True)
    st.markdown(LOADING_HTML, unsafe_allow_html=True)

    summary = load_summary(SUMMARY_PATH) if SUMMARY_PATH.exists() else None
    results = load_results(RESULTS_PATH) if RESULTS_PATH.exists() else None
    model = load_model()

    st.session_state.app_initialized = True
    st.session_state.summary = summary
    st.session_state.results = results
    st.session_state.model = model

    # Rerun so the app displays without the loading overlay.
    st.rerun()
else:
    # Subsequent executions: use values stored during initialization.
    summary = st.session_state.summary
    results = st.session_state.results
    model = st.session_state.model

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Physical Activity Recognition")
    st.caption("Classifies six activities from waist-worn smartphone features "
               "in the UCI HAR dataset.")
    if "nav_page" not in st.session_state:
        st.session_state.nav_page = "Dashboard"

    NAV_LABELS = {
        "Dashboard": "▦ Dashboard",
        "Predict activity": "◎ Predict Activity",
        "Upload records": "⇧ Upload Records",
        "Model performance": "▥ Model Performance",
        "Prediction history": "◷ Prediction History",
        "Dataset and sensors": "▤ Dataset and Sensors",
    }

    def select_page(name):
        st.session_state.nav_page = name

    st.markdown("**Navigate**")

    for name in PAGES:
        st.button(
            NAV_LABELS[name],
            key=f"nav_{name}",
            width="stretch",
            type="primary" if st.session_state.nav_page == name
            else "secondary",
            on_click=select_page,
            args=(name,),
        )

    page = st.session_state.nav_page
    st.divider()
    if summary is not None:
        st.markdown(f"**Saved model**  \n{summary['selected_model']}")
        st.caption("Chosen by validation F1-score, then retrained on the full "
                   "training set. Test scores did not decide the winner.")
    else:
        st.caption("Run python train_model.py to choose and save a model.")
    st.caption("Predictions on this app use saved or uploaded feature rows, "
               "not a live phone stream.")

if not MODEL_PATH.exists():
    st.error("model.joblib was not found. Run `python train_model.py` first, "
             "then start the app again.")
    st.stop()


def page_dashboard():
    selected = summary["selected_model"] if summary else "the saved model"
    st.markdown(
        '<div class="hero">'
        '<div style="display:flex; align-items:center; gap:12px; margin-bottom:6px;">'
        '<span style="font-size:2.5rem;">🏥</span>'
        '<h1 style="margin:0; font-size:2rem; font-weight:800; letter-spacing:-0.5px;">'
        'Smart Human Activity Recognition System</h1>'
        '</div>'
        '<p style="color:#CBD5E1; margin:0; font-size:1.02rem; max-width:640px; line-height:1.45;">'
        'An intelligent machine learning system that classifies six physical activities '
        'using smartphone sensor features.</p>'
        '<svg width="360" height="120" viewBox="0 0 360 120" fill="none">'
        '<polyline points="0,80 20,80 35,40 50,100 65,30 80,95 95,50 110,80 140,80 '
        "155,60 170,100 185,45 200,90 215,70 230,80 260,80 275,35 290,105 305,50 "
        '320,85 335,70 360,80" stroke="#20C6B7" stroke-width="3" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
        "</svg></div>",
        unsafe_allow_html=True)

    st.markdown('<div class="section-label">Activities</div>',
                unsafe_allow_html=True)
    st.subheader("What the six activities mean")
    for start in (0, 3):
        columns = st.columns(3, gap="medium")
        for column, name in zip(columns, LABELS[start:start + 3]):
            with column:
                st.markdown(
                    f'<div class="act act-{name.lower().replace(" ", "-")}">'
                    f'<div class="icon">{ICONS[name]}</div>'
                    f'<div class="kicker">{name} Activity</div>'
                    f'<div class="name" style="color:{COLORS[name]}">{escape(name)}</div>'
                    f'<p class="desc">{escape(ACTIVITIES[name])}</p>'
                    "</div>",
                    unsafe_allow_html=True)
        st.write("")

    st.markdown('<div class="section-label">Official test evaluation</div>',
                unsafe_allow_html=True)
    st.subheader("Held-out test scores")
    test_row = final_test_row(results) if results is not None else None
    if test_row is None:
        st.info("model_results.csv has no final test row yet. "
                "Run python train_model.py.")
    else:
        st.caption(
            "These four scores come from the official UCI test volunteers. "
            "They were calculated once in train_model.py, after the model was "
            "chosen and retrained. This page does not rescore the test set.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", pct(test_row["Accuracy"]))
        c2.metric("Precision", pct(test_row["Precision"]))
        c3.metric("Recall", pct(test_row["Recall"]))
        c4.metric("F1-score", pct(test_row["F1-score"]))

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown('<div class="section-label">How a model is chosen</div>',
                    unsafe_allow_html=True)
        if summary is None:
            st.info("selection_summary.json was not found. Run train_model.py.")
        else:
            val = summary["validation"]
            st.markdown(
                '<div class="card">'
                f"<b>{escape(summary['selected_model'])}</b> is the saved model. "
                "KNN and Random Forest were fit on part of the training "
                f"volunteers ({val['n_fit_samples']:,} windows, subjects "
                f"{escape(str(val['fit_subjects']))}). "
                f"They were compared on the other training volunteers "
                f"({val['n_validation_samples']:,} windows, subjects "
                f"{escape(str(val['validation_subjects']))}). "
                "The higher validation F1-score won. That algorithm was then "
                "trained again on every training window. Only that retrained "
                "model was scored on the official test volunteers "
                f"({summary['final_test']['n_test_samples']:,} windows)."
                "</div>",
                unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-label">Read this before generalizing</div>',
                    unsafe_allow_html=True)
        st.markdown(limitations_html(), unsafe_allow_html=True)


def page_predict():
    st.header("Predict activity")
    st.write("Choose a saved demo record, optionally make a guess, then run "
             "the model. The activity label stays hidden until you predict.")
    record_banner()
    if not DEMO_PATH.exists():
        st.warning("demo_samples.csv was not found in the project folder.")
        return

    demo = read_table(DEMO_PATH)
    feats, labels, err = split_features(demo)
    if err:
        st.error(err)
        return

    score_box = st.container()
    st.write("")
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.subheader("Pick a saved record")
        choice = st.radio("Show records of", ["Any activity"] + LABELS,
                          horizontal=True)
        if labels is not None and choice != "Any activity":
            pool = [i for i in range(len(feats)) if labels.iloc[i] == choice]
        else:
            pool = list(range(len(feats)))
        if not pool:
            st.warning("No records for that activity in demo_samples.csv.")
        else:
            key = f"pos_{choice}"
            if key not in st.session_state:
                st.session_state[key] = 1
            if len(pool) > 1:
                pos = int(st.number_input(
                    f"Record number (1 to {len(pool)})",
                    min_value=1, max_value=len(pool), step=1, key=key))
            else:
                pos = 1
                st.caption("Only one record is available for this activity.")
            b1, b2 = st.columns(2)
            with b1:
                st.button("Random record", on_click=pick_random,
                          args=(key, len(pool)))
            with b2:
                go = st.button("Predict activity", key="predict_sample")
            guess = st.selectbox("Your guess (optional)", ["Skip"] + LABELS)

            idx = pool[pos - 1]
            with right:
                if go:
                    names, probs, classes = run_model(model, feats.iloc[[idx]])
                    actual = labels.iloc[idx] if labels is not None else None
                    p_row = probs[0] if probs is not None else None
                    result_card(names[0], p_row, actual)
                    if p_row is not None and classes:
                        confidence_chart(p_row, classes)
                    if guess != "Skip":
                        if guess == names[0]:
                            st.markdown(
                                '<div class="guess guess-ok">You guessed the '
                                "same activity as the model.</div>",
                                unsafe_allow_html=True)
                        else:
                            st.markdown(
                                '<div class="guess guess-bad">You guessed '
                                f"{escape(guess)}. The model says "
                                f"{escape(names[0])}.</div>",
                                unsafe_allow_html=True)
                    add_history(f"Sample #{idx + 1}", names[0], p_row, actual)
                else:
                    st.markdown(
                        '<div class="sample-card">'
                        '<div class="q">?</div>'
                        f'<div class="t">Saved record #{idx + 1} is ready</div>'
                        '<div class="hint">The activity is hidden. Make a guess, '
                        "then select Predict activity.</div></div>",
                        unsafe_allow_html=True)

            st.write("")
            st.markdown("**Sensor feature signature**")
            st.caption("First 120 of the 561 features for this saved record. "
                       "The model uses all 561 features, not this preview.")
            sig = feats.iloc[idx, :120].astype(float).reset_index(drop=True)
            st.area_chart(sig, height=170, color="#20C6B7",
                          use_container_width=True)

    scored = [h for h in st.session_state.history
              if str(h["Source"]).startswith("Sample")
              and h["Dataset label"] != "-"]
    right_n = sum(1 for h in scored if h["Predicted"] == h["Dataset label"])
    with score_box:
        m1, m2, m3 = st.columns(3)
        m1.metric("Records predicted", len(scored))
        m2.metric("Labels matched", right_n)
        m3.metric("Agreement this session",
                  f"{right_n / len(scored) * 100:.0f}%" if scored else "-")
        st.caption(
            "Demo records are validation volunteers from the training split. "
            "The saved model was later trained on all training volunteers, so "
            "this session agreement is not the official test accuracy. "
            "Open Model performance for the test scores.")


def page_upload():
    st.header("Upload records")
    st.write("Classify a CSV of feature rows you already have.")
    record_banner()
    st.markdown(
        f'<p class="hint">Use exactly {N_FEATURES} numeric columns and at most '
        f"{MAX_ROWS} rows. A header row is optional. "
        "sample_upload.csv in the project folder is a working example. "
        "Those example rows were taken from the training split and are not a "
        "live recording.</p>",
        unsafe_allow_html=True)
    up = st.file_uploader("Choose a CSV file", type=["csv"])
    if up is not None:
        st.session_state["upload_bytes"] = up.getvalue()
        st.session_state["upload_name"] = up.name

    payload = st.session_state.get("upload_bytes")
    if not payload:
        return

    name = st.session_state.get("upload_name", "upload.csv")
    st.caption(f"File in memory: {name}")
    if st.button("Remove uploaded file"):
        st.session_state.pop("upload_bytes", None)
        st.session_state.pop("upload_name", None)
        st.rerun()

    try:
        table = read_table(io.BytesIO(payload))
    except Exception:
        st.error("This file could not be read as a CSV. Upload a valid CSV file.")
        return

    feats, labels, err = split_features(table)
    if err:
        st.error(err)
        return
    if len(feats) > MAX_ROWS:
        st.error(f"The file has {len(feats)} rows. The maximum is {MAX_ROWS}.")
        return

    st.success(f"File accepted: {len(feats)} rows, {feats.shape[1]} columns. "
               "Ready for uploaded-record prediction.")
    if not st.button("Predict activities", key="predict_upload"):
        return

    names, probs, classes = run_model(model, feats)
    out = pd.DataFrame({
        "Row": range(1, len(names) + 1),
        "Predicted": [f"{ICONS.get(x, '')} {x}" for x in names],
    })
    if labels is not None:
        out["Dataset label"] = labels
    if probs is not None:
        out["Confidence"] = [f"{p.max() * 100:.0f}%" for p in probs]
        confidence_values = [float(p.max()) * 100 for p in probs]
    else:
        confidence_values = None

    st.markdown(
        '<div class="notice">The table below classifies the uploaded file. '
        "It is not a live accelerometer or gyroscope feed.</div>",
        unsafe_allow_html=True)
    c1, c2 = st.columns([1.3, 1], gap="large")
    with c1:
        st.dataframe(out, hide_index=True, use_container_width=True)
    with c2:
        st.markdown("**Predicted activities in this file**")
        counts = pd.Series(names).value_counts().reindex(LABELS).fillna(0)
        count_chart = (
            alt.Chart(counts.rename_axis("Activity").reset_index(name="Rows"))
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X("Rows:Q", title="Rows"),
                y=alt.Y("Activity:N", sort=LABELS, title=None),
                color=alt.Color(
                    "Activity:N",
                    scale=alt.Scale(domain=LABELS,
                                    range=[COLORS[n] for n in LABELS]),
                    legend=None),
                tooltip=["Activity", "Rows"],
            )
            .properties(height=220)
        )
        st.altair_chart(count_chart, use_container_width=True)

    if confidence_values is not None:
        st.markdown("**Prediction confidence by row**")
        conf_frame = pd.DataFrame({
            "Row": [str(i) for i in range(1, len(confidence_values) + 1)],
            "Confidence": confidence_values,
            "Activity": names,
        })
        conf_chart = (
            alt.Chart(conf_frame)
            .mark_bar(size=18)
            .encode(
                x=alt.X("Row:N", title="Uploaded row", sort=None),
                y=alt.Y("Confidence:Q", title="Confidence (%)",
                        scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "Activity:N",
                    scale=alt.Scale(domain=LABELS,
                                    range=[COLORS[n] for n in LABELS])),
                tooltip=["Row", "Activity",
                         alt.Tooltip("Confidence:Q", format=".1f")],
            )
            .properties(height=260)
        )
        st.altair_chart(conf_chart, use_container_width=True)

    for i, nm in enumerate(names):
        actual = labels.iloc[i] if labels is not None else None
        add_history(f"Upload row {i + 1}", nm,
                    probs[i] if probs is not None else None, actual)


def page_performance():
    st.header("Model performance")
    st.write("KNN and Random Forest are compared on validation volunteers. "
             "The official test set is reported only for the model that was "
             "saved.")
    if results is None:
        st.info("model_results.csv was not found. Run python train_model.py.")
        return

    if summary is not None:
        val = summary["validation"]
        st.markdown(
            '<div class="card"><b>Evaluation protocol</b><br>'
            "Training data is used to fit the models. A separate validation "
            "set, made from other training volunteers, is used to choose "
            "between KNN and Random Forest. The winner is trained again on "
            "the full training set. The published test volunteers are used "
            "only for the final scores and the final confusion matrix. "
            f"Fit subjects: {escape(str(val['fit_subjects']))}. "
            f"Validation subjects: {escape(str(val['validation_subjects']))}. "
            f"Test subjects: {escape(str(summary['final_test']['test_subjects']))}."
            "</div>",
            unsafe_allow_html=True)

    st.subheader("1. Validation comparison")
    selection = selection_frame(results)
    if selection.empty:
        st.info("No validation rows are in model_results.csv. "
                "Retrain with the current train_model.py so the test set "
                "is not used to pick the model.")
    else:
        rank_col = "F1-score" if "F1-score" in selection.columns else None
        if rank_col is not None:
            best = selection.loc[selection[rank_col].idxmax()]
            st.markdown(
                '<div class="card"><div class="result-top">'
                '<div class="result-icon">1</div><div>'
                f'<p class="result-name">{escape(str(best["Model"]))}</p>'
                f'<p class="result-sub">Best validation {escape(rank_col)}: '
                f'{best[rank_col]:.4f}. This algorithm is retrained on the '
                "full training set and saved as model.joblib. The test score "
                "is not part of this choice.</p></div></div></div>",
                unsafe_allow_html=True)
        show_cols = [c for c in [
            "Model", "Split", "Samples", "Accuracy", "Precision", "Recall",
            "F1-score", "Train time (s)", "Predict time (s)"]
            if c in selection.columns]
        chart_cols = [c for c in ["Accuracy", "Precision", "Recall", "F1-score"]
                      if c in selection.columns]
        c1, c2 = st.columns([1, 1.15], gap="large")
        with c1:
            st.dataframe(selection[show_cols], hide_index=True,
                         use_container_width=True)
        with c2:
            long = selection.melt(id_vars="Model", value_vars=chart_cols,
                                  var_name="Metric", value_name="Score")
            chart = (
                alt.Chart(long)
                .mark_bar()
                .encode(
                    x=alt.X("Metric:N", title=None),
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("Model:N"),
                    xOffset="Model:N",
                    tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(height=280, title="Validation scores")
            )
            st.altair_chart(chart, use_container_width=True)
        metric_glossary()

    st.subheader("2. Official test scores")
    test_row = final_test_row(results)
    if test_row is None:
        st.info("The final test row is missing. Run python train_model.py.")
    else:
        st.caption(f"{test_row['Model']} after retraining on the full training "
                   f"set, scored on {int(test_row['Samples']):,} official test "
                   "windows. This app displays the saved scores and does not "
                   "recompute them.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", pct(test_row["Accuracy"]))
        c2.metric("Precision", pct(test_row["Precision"]))
        c3.metric("Recall", pct(test_row["Recall"]))
        c4.metric("F1-score", pct(test_row["F1-score"]))

        if PER_CLASS_PATH.exists():
            per = load_results(str(PER_CLASS_PATH))
            test_per = per[per["Split"] == "test"]
            if len(test_per):
                st.markdown("**Per-activity test scores**")
                st.dataframe(test_per.drop(columns=["Split"]), hide_index=True,
                             use_container_width=True)
                f1_chart = (
                    alt.Chart(test_per)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("F1-score:Q", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("Activity:N", sort=LABELS, title=None),
                        color=alt.Color(
                            "Activity:N",
                            scale=alt.Scale(
                                domain=LABELS,
                                range=[COLORS[n] for n in LABELS]),
                            legend=None),
                        tooltip=["Activity", "Precision", "Recall", "F1-score",
                                 "Support"],
                    )
                    .properties(height=240, title="Test F1-score by activity")
                )
                st.altair_chart(f1_chart, use_container_width=True)

    st.subheader("3. Confusion matrices")
    st.markdown(
        '<div class="card"><b>How to read a confusion matrix</b><br>'
        "Each row is the <b>real</b> activity and each column is what the model "
        "<b>predicted</b>. The diagonal holds the correct predictions. A number "
        "off the diagonal is a mistake, for example Sitting predicted as "
        "Standing. The two validation matrices are the comparison used to "
        "choose a model. The test matrix is the final evaluation of the saved "
        "model only.</div>",
        unsafe_allow_html=True)
    st.write("")
    st.markdown("**Validation matrices (model selection)**")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("**KNN**")
        if CM_KNN.exists():
            st.image(str(CM_KNN), use_container_width=True)
        if CM_KNN_CSV.exists():
            show_cm_table(CM_KNN_CSV)
    with c2:
        st.markdown("**Random Forest**")
        if CM_RF.exists():
            st.image(str(CM_RF), use_container_width=True)
        if CM_RF_CSV.exists():
            show_cm_table(CM_RF_CSV)

    st.markdown("**Official test matrix (saved model, after full retraining)**")
    if CM_TEST.exists():
        st.image(str(CM_TEST), use_container_width=True)
    if CM_TEST_CSV.exists():
        show_cm_table(CM_TEST_CSV)
        cm = pd.read_csv(CM_TEST_CSV, index_col=0)
        names = list(cm.index)
        per, mix = describe_cm(cm.values, names)
        if per:
            easiest = max(per, key=per.get)
            hardest = min(per, key=per.get)
            msg = (f"On the official test matrix, **{easiest}** has the highest "
                   f"recall ({per[easiest]:.1f}%) and **{hardest}** has the "
                   f"lowest ({per[hardest]:.1f}%).")
            if mix:
                msg += (f" The largest mix-up is **{mix[0]}** predicted as "
                        f"**{mix[1]}**, {mix[2]} times.")
            st.markdown(msg)
    else:
        st.info("confusion_matrix_test.png was not found. Run train_model.py.")


def page_history():
    st.header("Prediction history")
    st.write("Predictions from saved demo records and uploaded files in this "
             "browser session.")
    if not st.session_state.history:
        st.markdown(
            '<div class="card hint">No predictions yet. Run one under '
            "Predict activity or Upload records.</div>",
            unsafe_allow_html=True)
        return

    hist = pd.DataFrame(st.session_state.history)
    counts = hist["Predicted"].value_counts().reindex(LABELS).fillna(0)
    chart = (
        alt.Chart(counts.rename_axis("Activity").reset_index(name="Predictions"))
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Predictions:Q"),
            y=alt.Y("Activity:N", sort=LABELS, title=None),
            color=alt.Color(
                "Activity:N",
                scale=alt.Scale(domain=LABELS,
                                range=[COLORS[n] for n in LABELS]),
                legend=None),
            tooltip=["Activity", "Predictions"],
        )
        .properties(height=220, title="Activities predicted this session")
    )
    st.altair_chart(chart, use_container_width=True)
    st.dataframe(hist, hide_index=True, use_container_width=True)
    c1, c2, _ = st.columns([1, 1, 2])
    with c1:
        st.download_button("Download history", hist.to_csv(index=False),
                           "prediction_history.csv", "text/csv")
    with c2:
        if st.button("Clear history"):
            st.session_state.history = []
            st.rerun()


def page_dataset():
    st.header("Dataset and sensors")
    st.subheader("Purpose")
    st.write(
        "The system is a classifier for six physical activities recorded by "
        "a waist-worn smartphone: Walking, Walking Upstairs, Walking "
        "Downstairs, Sitting, Standing, and Laying. It does not diagnose "
        "health conditions, and it does not monitor a person continuously.")

    st.subheader("UCI Human Activity Recognition Using Smartphones")
    st.write(
        "The original files stay in data/UCI HAR Dataset. Training uses "
        "train/X_train.txt and train/y_train.txt. The published test files "
        "are reserved for the final evaluation inside train_model.py. "
        "Features are the 561 time- and frequency-domain values released "
        "with the dataset, already scaled to the range -1 to 1.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Published volunteers", "30")
    c2.metric("Age range in the study", "19–48")
    c3.metric("Features per window", "561")
    st.caption(
        "Anguita, Ghio, Oneto, Parra, and Reyes-Ortiz, ESANN 2013. "
        "The copy in this project includes the dataset README: 30 volunteers "
        "performed the six activities while wearing a Samsung Galaxy S II on "
        "the waist. Signals were recorded at 50 Hz, windowed at 2.56 seconds "
        "with 50% overlap, and labeled from video. About 70% of the volunteers "
        "are in the published training split and the rest are in the test split.")

    st.subheader("Limitations")
    st.markdown(limitations_html(), unsafe_allow_html=True)
    st.markdown(
        "- **Controlled collection.** Activities were scripted and filmed. "
        "The recordings are not a full day of unstructured movement.\n"
        "- **Waist placement.** The phone position is part of the signal. "
        "Another placement is outside what this model was trained on.\n"
        "- **Who is represented.** Adults aged 19 to 48 took part. The dataset "
        "does not specifically represent elderly people, and no result here "
        "comes from an elderly test group.\n"
        "- **Windowed features.** The app never sees raw x, y, and z streams. "
        "A row must already be the 561 UCI features."
    )

    st.subheader("Smartphone sensors")
    st.markdown(
        '<div class="notice"><b>Live sensor monitoring is not available.</b> '
        "A Streamlit page on this computer cannot read the accelerometer and "
        "gyroscope of a phone. Even if a browser exposed motion events, those "
        "raw samples are not the 561-feature vectors this model expects. "
        "Calling an uploaded CSV a live reading would be incorrect. The "
        "working feature is uploaded-record prediction.</div>",
        unsafe_allow_html=True)
    st.write(
        "A real phone connection would need a separate capture app that "
        "records the accelerometer and gyroscope at 50 Hz, applies the same "
        "filtering and 2.56-second windowing as the UCI study, and only then "
        "sends one 561-feature row to this model. That pipeline is not part "
        "of this application. Until it exists, use Upload records or the "
        "saved demo records.")
    st.write(
        "The dataset license shipped in data/UCI HAR Dataset/README.txt "
        "prohibits commercial use and asks for a citation when the data are "
        "used in a publication.")


pages = {
    "Dashboard": page_dashboard,
    "Predict activity": page_predict,
    "Upload records": page_upload,
    "Model performance": page_performance,
    "Prediction history": page_history,
    "Dataset and sensors": page_dataset,
}
page_placeholder = st.empty()

with page_placeholder.container():
    pages[page]()
