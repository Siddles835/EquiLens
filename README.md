# EquiLens-AI-Fairness-Lab
**EquiLens — The AI Fairness Lab**  
A polished, hands-on platform to **demonstrate, measure, and mitigate algorithmic bias** in text and simple vision pipelines. Built for students, clubs, and nonprofits.

## ✨ What’s inside
- **Streamlit app** with multi-page UI
- **Text bias demo** (synthetic hiring classifier) with fairness metrics
- **Vision bias demo** (brightness-sensitive toy detector) with mitigation
- **Mitigations**: counterfactual augmentation, reweighing, threshold tuning
- **Audit report** export

## 🚀 One-time setup (VS Code)
1. **Install Python 3.10+** (Windows: from python.org; Mac: `brew install python@3.11`).
2. Open **VS Code** → **Extensions**: install *Python*, *Pylance*, *Black Formatter*, *isort*, *Jupyter*.
3. `File → Open Folder…` and select this repo folder `EquiLens-AI-Fairness-Lab`.
4. Open VS Code terminal (``Ctrl+` ``) and create a virtual env:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
5. VS Code will prompt to use `.venv` as the interpreter — click **Yes**.

## ▶️ Run the platform
- **Streamlit app**:
  ```bash
  streamlit run app/streamlit_app.py
  ```
- **Text bias demo (CLI)**:
  ```bash
  python -m src.demos.text_bias.demo --save metrics.csv
  ```

## 🧪 Project structure
```
EquiLens-AI-Fairness-Lab/
├─ app/
│  ├─ streamlit_app.py
│  └─ pages/
├─ src/
│  ├─ demos/text_bias/
│  ├─ demos/vision_bias/
│  └─ utils.py
├─ docs/posts/
├─ scripts/
└─ tests/
```

## 🧭 Suggested next steps
- Add your school logo to `assets/` and update the hero text in the Streamlit home page.
- Record short explainer videos and drop markdown notes into `docs/posts/`.
- Share the GitHub repo with your CS club, library, or a local nonprofit.
