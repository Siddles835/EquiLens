import streamlit as st
import pandas as pd
from src.demos.text_bias.demo import synth_dataset, train_and_eval, TrainConfig

st.title("🔍 Text Bias Demo (Synthetic Hiring Classifier)")

st.markdown("""
This demo trains a simple classifier on a **synthetic hiring dataset** where the label
is spuriously correlated with names (male/female). Measure **Demographic Parity** and **Equalized Odds**.
""")

n = st.slider("Dataset size", min_value=100, max_value=2000, value=500, step=100)
mit = st.radio("Mitigation", options=["none","reweigh","counterfactual"], index=0)
if st.button("Train & Evaluate"):
    df = synth_dataset(n=n, seed=7)
    _, table = train_and_eval(df, TrainConfig(mitigation=mit))
    st.subheader("Fairness Metrics")
    st.dataframe(table, use_container_width=True)
    st.caption("Lower dp_diff / eodds gaps are better. dp_ratio closer to 1.0 is better.")
