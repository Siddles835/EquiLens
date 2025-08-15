import streamlit as st

st.title("🛠️ Mitigation Tools Explained")
st.markdown("""
**Counterfactual augmentation**: duplicate samples with **names swapped** to balance representation.  
**Reweighing**: give **higher weights** to under-selected groups during training.  
**Threshold tuning**: adjust decision threshold per group to match a target selection rate.
""")
st.info("These are illustrative, not drop-in production fixes. Always pair with domain context.")
