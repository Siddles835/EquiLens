import streamlit as st
import pandas as pd
from io import StringIO

st.title("📊 Export an Audit Report")
st.markdown("Upload a metrics CSV (from the Text page) and we'll format it for sharing.")

up = st.file_uploader("Upload metrics.csv", type=["csv"])
if up:
    df = pd.read_csv(up)
    st.dataframe(df)
    md = StringIO()
    md.write("# EquiLens Audit Snapshot\n\n")
    md.write(df.to_markdown(index=False))
    st.download_button("Download Markdown Report", data=md.getvalue(), file_name="audit_report.md")
