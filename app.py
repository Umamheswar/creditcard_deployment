import json
import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st

# IMPORTANT: model.pkl contains our custom pipeline steps, so this module must be imported before loading the pickle
import fraud_features
from fraud_features import RAW_FEATURES, V_COLS, prepare_input

HERE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="centered"
)


# Load model (cached: Streamlit re-runs this file on every click, the model must be loaded only once)
@st.cache_resource
def load_model():
    with open(os.path.join(HERE, "model.pkl"), "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_info():
    path = os.path.join(HERE, "model_info.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"threshold": 0.5}


@st.cache_data
def load_samples():
    path = os.path.join(HERE, "sample_transactions.csv")
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


try:
    model = load_model()
except Exception as err:
    st.error("Could not load model.pkl. If this is a scikit-learn version problem, re-create the file by running "
             "`python creditcard_pipeline_tracking.py` in your own environment.")
    st.exception(err)
    st.stop()

info = load_info()
samples = load_samples()

st.title("💳 Credit Card Fraud Detection App")
st.write("Enter a transaction below (or load an example) and the model will estimate how likely it is to be fraud.")

# Decision threshold (chosen during training; can be changed here)
threshold = st.sidebar.slider(
    "Decision threshold", 0.05, 0.95, float(info.get("threshold", 0.5)), 0.01,
    help="A transaction is flagged as fraud if its fraud probability is at or above this value."
)
metrics = info.get("test_metrics", {})
if metrics:
    st.sidebar.markdown("**Test-set performance**")
    st.sidebar.write(f"Precision {metrics['precision']:.2f} | Recall {metrics['recall']:.2f}")
    st.sidebar.write(f"F1 {metrics['f1']:.2f} | PR-AUC {metrics['pr_auc']:.2f}")

tab_one, tab_batch = st.tabs(["Single transaction", "Upload CSV"])

# ---------------------------------------------------------------- single transaction
with tab_one:
    # Default values (kept in session_state so the example buttons can change them)
    defaults = {"time": 50000.0, "amount": 50.0, **{c: 0.0 for c in V_COLS}}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    def load_example(kind):
        pool = samples[samples["class"] == kind]
        if not pool.empty:
            row = pool.sample(1).iloc[0]
            st.session_state["time"] = float(row["time"])
            st.session_state["amount"] = float(row["amount"])
            for c in V_COLS:
                st.session_state[c] = float(row[c])

    if not samples.empty:
        c1, c2 = st.columns(2)
        c1.button("Load a genuine example", on_click=load_example, args=(0,))
        c2.button("Load a fraud example", on_click=load_example, args=(1,))

    st.number_input("Time (seconds since the first transaction)", min_value=0.0, key="time")
    st.number_input("Amount", min_value=0.0, key="amount")

    with st.expander("Anonymised features V1 ... V28"):
        cols = st.columns(4)
        for i, c in enumerate(V_COLS):
            cols[i % 4].number_input(c.upper(), format="%.4f", step=0.1, key=c)

    if st.button("Predict"):
        input_data = pd.DataFrame([{
            "time": st.session_state["time"],
            "amount": st.session_state["amount"],
            **{c: st.session_state[c] for c in V_COLS}
        }])

        proba = float(model.predict_proba(prepare_input(input_data))[0, 1])

        st.metric("Fraud probability", f"{proba:.1%}")
        st.progress(min(max(proba, 0.0), 1.0))
        if proba >= threshold:
            st.error(f"Predicted: FRAUD (probability {proba:.1%} is above the threshold {threshold:.2f})")
        else:
            st.success(f"Predicted: Genuine (probability {proba:.1%} is below the threshold {threshold:.2f})")

# ---------------------------------------------------------------- batch upload
with tab_batch:
    st.write("Upload a CSV with columns **time, v1 ... v28** and **amount** (or `amount_log`). "
             "An optional `class` column (0/1) shows how well the model did.")
    if not samples.empty:
        st.download_button("Download a demo CSV", samples.to_csv(index=False), "sample_transactions.csv", "text/csv")

    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        data = pd.read_csv(upload)
        try:
            proba = model.predict_proba(prepare_input(data))[:, 1]
        except ValueError as err:
            st.error(str(err))
        else:
            out = data.copy()
            out["fraud_probability"] = proba
            out["is_fraud"] = (proba >= threshold).astype(int)
            st.write(f"{len(out):,} transactions scored | {int(out['is_fraud'].sum())} flagged as fraud")

            label_col = next((c for c in out.columns if c.lower() == "class"), None)
            if label_col:
                y = out[label_col].astype(int)
                tp = int(((y == 1) & (out["is_fraud"] == 1)).sum())
                fp = int(((y == 0) & (out["is_fraud"] == 1)).sum())
                fn = int(((y == 1) & (out["is_fraud"] == 0)).sum())
                st.write(f"Against the class column: caught {tp}, missed {fn}, false alarms {fp}")

            st.dataframe(out.sort_values("fraud_probability", ascending=False))
            st.download_button("Download results", out.to_csv(index=False), "scored_transactions.csv", "text/csv")
