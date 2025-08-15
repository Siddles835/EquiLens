import streamlit as st
from src.demos.vision_bias.demo import run as run_vision, VisionConfig

st.title("📷 Vision Bias Demo (Brightness Sensitivity)")
st.markdown("""
A toy detector is sensitive to **brightness**. Darker images get lower scores.
Turn on normalization to reduce the gap.
""")

b = st.slider("Brightness factor (lower = darker)", 0.3, 1.3, 0.6, 0.05)
norm = st.checkbox("Normalize brightness (autocontrast)", value=False)

if st.button("Run Vision Demo"):
    img, base_score, dark_score = run_vision(VisionConfig(brightness=b, normalize=norm))
    st.image(img, caption=f"Adjusted image (brightness={b:.2f}, normalize={norm})", width=256)
    st.write({"baseline_score": base_score, "adjusted_score": dark_score})
    if dark_score < base_score:
        st.warning("Adjusted image scored lower — mitigation may help.")
    else:
        st.success("Gap reduced — normalization helped!")
