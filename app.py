"""
Network Attack Detection — demo app
Run it with:  streamlit run app.py
"""

import json
import os

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Network Attack Detection",
    page_icon="🛡️",
    layout="wide",
)

MODEL_PATH = "model.pkl"
FEATURES_PATH = "features.pkl"
INFO_PATH = "model_info.json"
DATA_DIR = "data"

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.block-container { padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1200px; }

.hero {
    position: relative;
    padding: 48px 32px;
    border-radius: 26px;
    text-align: center;
    overflow: hidden;
    background: radial-gradient(circle at 15% 15%, #1b3b6f 0%, #0b1524 48%, #05080f 100%);
    border: 1px solid rgba(76, 201, 240, 0.22);
    box-shadow: 0 24px 70px rgba(0, 0, 0, 0.55);
    margin-bottom: 26px;
    animation: fadeUp 0.6s ease both;
}
.hero::after {
    content: "";
    position: absolute;
    inset: -40%;
    background: conic-gradient(from 0deg, rgba(76,201,240,0.16), transparent 30%, rgba(247,37,133,0.16) 60%, transparent 85%);
    animation: spin 16s linear infinite;
    pointer-events: none;
}
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }

.hero h1 {
    position: relative;
    margin: 0;
    font-size: 44px;
    font-weight: 800;
    letter-spacing: -0.5px;
    background: linear-gradient(90deg, #4cc9f0, #a06cd5, #f72585);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p {
    position: relative;
    margin: 12px 0 0 0;
    font-size: 17px;
    color: rgba(230, 237, 243, 0.75);
}
.hero .pill {
    position: relative;
    display: inline-block;
    margin-top: 20px;
    padding: 7px 16px;
    border-radius: 999px;
    font-size: 13px;
    letter-spacing: 0.4px;
    color: #9fe3ff;
    background: rgba(76, 201, 240, 0.12);
    border: 1px solid rgba(76, 201, 240, 0.35);
}

.cards { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 8px 0 26px 0; }
.card {
    padding: 22px 20px;
    border-radius: 18px;
    background: linear-gradient(160deg, rgba(255,255,255,0.07), rgba(255,255,255,0.015));
    border: 1px solid rgba(255,255,255,0.09);
    box-shadow: 0 12px 30px rgba(0,0,0,0.35);
    animation: fadeUp 0.6s ease both;
}
.card .label { font-size: 13px; letter-spacing: 0.6px; text-transform: uppercase; color: rgba(230,237,243,0.55); }
.card .value { font-size: 36px; font-weight: 800; margin-top: 6px; line-height: 1.1; }
.card .note { font-size: 13px; color: rgba(230,237,243,0.5); margin-top: 4px; }
.card.attack { border-color: rgba(247, 37, 133, 0.35); }
.card.normal { border-color: rgba(76, 201, 240, 0.3); }

.section-title {
    font-size: 20px;
    font-weight: 700;
    margin: 6px 0 12px 0;
    color: #e6edf3;
}
.footer {
    margin-top: 40px;
    text-align: center;
    font-size: 12px;
    color: rgba(230,237,243,0.35);
}
[data-testid="stFileUploaderDropzone"] {
    border: 1px dashed rgba(76, 201, 240, 0.45);
    border-radius: 18px;
    background: rgba(76, 201, 240, 0.04);
}
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Load the model, the feature list and the scores saved by the notebook."""
    if not (os.path.exists(MODEL_PATH) and os.path.exists(FEATURES_PATH)):
        return None, None, {}
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)
    info = {}
    if os.path.exists(INFO_PATH):
        with open(INFO_PATH, "r", encoding="utf-8") as f:
            info = json.load(f)
    return model, features, info


def list_data_files():
    if not os.path.isdir(DATA_DIR):
        return []
    return sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith(".csv"))


def load_demo_file():
    """Read a few hundred rows from the first CSV file in the data folder."""
    files = list_data_files()
    if not files:
        return None, None
    path = os.path.join(DATA_DIR, files[-1])
    raw = pd.read_csv(path, low_memory=False, nrows=5000)
    if len(raw) > 300:
        raw = raw.sample(300, random_state=7)
    return raw, files[-1]


def prepare_features(raw, features):
    """
    Turn a raw CIC-IDS2017 CSV into the exact matrix the model expects:
    strip the spaces from the column names, keep the model features in the right order,
    make everything numeric, and drop rows that cannot be used (NaN / infinity).
    """
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]

    missing = [c for c in features if c not in df.columns]
    if missing:
        return None, missing, 0

    X = df[features].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna()

    return X, [], len(df) - len(X)


def metric_card(label, value, note="", kind=""):
    return (
        f'<div class="card {kind}"><div class="label">{label}</div>'
        f'<div class="value">{value}</div><div class="note">{note}</div></div>'
    )


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------

st.markdown(
    """
<div class="hero">
    <h1>🛡️ Network Attack Detection</h1>
    <p>Upload a network traffic CSV and the model tells you which connections are attacks</p>
    <div class="pill">CIC-IDS2017 · binary classification · normal vs attack</div>
</div>
""",
    unsafe_allow_html=True,
)

model, features, info = load_artifacts()

if model is None:
    st.error(
        "**model.pkl was not found.** Run the notebook `network_attack_detection.ipynb` "
        "from top to bottom first — its last cells create `model.pkl` and `features.pkl` in this folder."
    )
    st.stop()


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### Model")
    st.write(f"**{info.get('model', 'trained model')}**")
    if info:
        st.write(f"F1 score: **{info.get('f1', 0):.3f}**")
        st.write(f"Accuracy: **{info.get('accuracy', 0):.3f}**")
        st.write(f"Recall: **{info.get('recall', 0):.3f}**")
        st.caption(f"Trained on {info.get('n_rows', 0):,} flows · {info.get('n_features', len(features))} features")

    st.markdown("---")
    st.markdown("### How it works")
    st.write(
        "1. The CSV is cleaned the same way as the training data\n"
        "2. The model predicts every row\n"
        "3. 0 = normal traffic, 1 = attack"
    )
    st.markdown("---")
    st.caption(
        "The uploaded file must contain the same feature columns as the training data. "
        "Keeping the `Label` column is fine — the app then also shows the real accuracy."
    )

    final_estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(final_estimator, "feature_importances_"):
        st.markdown("### Top features")
        importance = pd.Series(final_estimator.feature_importances_, index=features)
        st.dataframe(
            importance.sort_values(ascending=False).head(8).rename("importance").to_frame(),
            width="stretch",
        )


# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------

st.markdown('<div class="section-title">1 · Choose the traffic</div>', unsafe_allow_html=True)

uploaded = st.file_uploader("Upload a CSV file with network flows", type="csv", key="uploader")

col_a, col_b = st.columns([1, 2])
with col_a:
    demo_clicked = st.button("▶ Run a demo sample", key="sample_btn", width="stretch")
with col_b:
    st.caption("No file ready? The demo takes 300 rows from one of the CSV files in the `data/` folder.")

if demo_clicked:
    st.session_state["use_demo"] = True

raw = None
source_name = ""

if uploaded is not None:
    raw = pd.read_csv(uploaded, low_memory=False)
    source_name = uploaded.name
elif st.session_state.get("use_demo"):
    raw, source_name = load_demo_file()
    if raw is None:
        st.warning("There are no CSV files in the `data/` folder to use for the demo.")

if raw is None:
    st.markdown(
        """
<div class="cards">
  <div class="card normal"><div class="label">Step 1</div><div class="value">📄</div><div class="note">Upload a CSV file</div></div>
  <div class="card"><div class="label">Step 2</div><div class="value">🧠</div><div class="note">The model scans every row</div></div>
  <div class="card"><div class="label">Step 3</div><div class="value">📊</div><div class="note">Results and charts appear</div></div>
  <div class="card attack"><div class="label">Step 4</div><div class="value">⬇</div><div class="note">Download the predictions</div></div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.stop()


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------

X, missing, dropped = prepare_features(raw, features)

if missing:
    st.error(
        f"This file is missing {len(missing)} column(s) that the model needs: "
        + ", ".join(f"`{c}`" for c in missing[:8])
        + (" ..." if len(missing) > 8 else "")
    )
    st.stop()

if len(X) == 0:
    st.error("No usable rows in this file (all values were empty or infinite).")
    st.stop()

with st.spinner("Scanning the traffic..."):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None

results = pd.DataFrame({
    "Prediction": np.where(predictions == 1, "Attack", "Normal"),
})
if probabilities is not None:
    results["Attack probability"] = probabilities.round(4)
results = pd.concat([results, X.reset_index(drop=True)], axis=1)

total = len(results)
attacks = int((predictions == 1).sum())
normal = total - attacks
rate = attacks / total if total else 0.0

st.markdown(f'<div class="section-title">2 · Results — {source_name}</div>', unsafe_allow_html=True)

if dropped:
    st.caption(f"{dropped:,} row(s) were skipped because they had empty or infinite values.")

st.markdown(
    f'<div class="cards">'
    f'{metric_card("Connections scanned", f"{total:,}", "rows in the file")}'
    f'{metric_card("Attacks detected", f"{attacks:,}", "predicted as attack", "attack")}'
    f'{metric_card("Normal traffic", f"{normal:,}", "predicted as normal", "normal")}'
    f'{metric_card("Attack rate", f"{rate:.1%}", "share of the traffic", "attack" if rate > 0.5 else "")}'
    f"</div>",
    unsafe_allow_html=True,
)

raw_columns = {str(c).strip(): c for c in raw.columns}
if "Label" in raw_columns:
    truth = (raw.loc[X.index, raw_columns["Label"]].astype(str).str.strip() != "BENIGN").astype(int).to_numpy()
    correct = int((truth == predictions).sum())
    st.success(f"Real accuracy on this file: **{correct / total:.2%}** ({correct:,} of {total:,} rows correct)")

chart_col, prob_col = st.columns([1, 1])

with chart_col:
    st.markdown('<div class="section-title">Traffic split</div>', unsafe_allow_html=True)
    split = pd.DataFrame({
        "Class": ["Normal", "Attack"],
        "Count": [normal, attacks],
    })
    donut = (
        alt.Chart(split)
        .mark_arc(innerRadius=85, outerRadius=140)
        .encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color(
                "Class:N",
                scale=alt.Scale(domain=["Normal", "Attack"], range=["#4cc9f0", "#f72585"]),
                legend=alt.Legend(title=None, orient="bottom"),
            ),
            tooltip=["Class", "Count"],
        )
        .properties(height=320)
    )
    st.altair_chart(donut, width="stretch")

with prob_col:
    if probabilities is not None:
        st.markdown('<div class="section-title">Attack probability</div>', unsafe_allow_html=True)
        hist = (
            alt.Chart(pd.DataFrame({"probability": probabilities}))
            .mark_bar(color="#a06cd5")
            .encode(
                x=alt.X("probability:Q", bin=alt.Bin(maxbins=30), title="probability of attack"),
                y=alt.Y("count():Q", title="connections"),
            )
            .properties(height=320)
        )
        rule = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(color="#f72585", strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart(hist + rule, width="stretch")

st.markdown('<div class="section-title">Predictions</div>', unsafe_allow_html=True)

only_attacks = st.toggle("Show only the rows predicted as attacks", key="only_attacks")

preview_cols = ["Prediction", "Attack probability"] + [
    c for c in [
        "Destination Port",
        "Flow Duration",
        "Total Fwd Packets",
        "Total Backward Packets",
        "Average Packet Size",
        "Flow Bytes/s",
    ]
    if c in results.columns
]

preview = results[preview_cols]
if only_attacks:
    preview = preview[preview["Prediction"] == "Attack"]

st.dataframe(
    preview.head(300),
    width="stretch",
    height=380,
    column_config={
        "Prediction": st.column_config.TextColumn("Prediction", width="small"),
        "Attack probability": st.column_config.ProgressColumn(
            "Attack probability", min_value=0.0, max_value=1.0, format="%.3f"
        ),
    },
)
st.caption("The download below contains every row and every feature column.")

st.download_button(
    "⬇ Download the predictions as CSV",
    data=results.to_csv(index=False).encode("utf-8"),
    file_name=f"predictions_{os.path.splitext(source_name)[0]}.csv",
    mime="text/csv",
    key="download_btn",
)

st.markdown('<div class="footer">Network Attack Detection · CIC-IDS2017 · Machine Learning project</div>', unsafe_allow_html=True)
