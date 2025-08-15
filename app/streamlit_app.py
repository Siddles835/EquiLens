import streamlit as st
import pandas as pd
from src.demos.text_bias.demo import synth_dataset, train_and_eval, TrainConfig
from src.demos.vision_bias.demo import run as run_vision, VisionConfig

st.set_page_config(page_title="EquiLens — The AI Fairness Lab", page_icon="🔎", layout="wide")

st.markdown("""
# 🔎 EquiLens — The AI Fairness Lab
Welcome! Explore how **bias can appear** in AI systems — and try **mitigations** live.
Use the pages in the left sidebar to run demos and export an audit report.
""")

st.info("Tip: Start with the Text Bias demo, then try mitigation and re-run metrics.")

st.markdown("## Quick Start") 
if st.button("Run a mini text-bias demo now"):
    df = synth_dataset(n=200, seed=7)
    _, metrics = train_and_eval(df, TrainConfig(mitigation='none'))
    st.write(metrics)
    st.success("Mini demo complete — check the other pages for full controls!")
