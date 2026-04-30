import streamlit as st
import joblib
import numpy as np
import pandas as pd

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }

  /* Background */
  .stApp {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    min-height: 100vh;
  }

  /* Header card */
  .header-card {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 20px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    text-align: center;
    backdrop-filter: blur(12px);
  }
  .header-card h1 {
    color: #ffffff;
    font-size: 2.2rem;
    font-weight: 700;
    margin: 0 0 0.4rem 0;
  }
  .header-card p {
    color: rgba(255,255,255,0.55);
    font-size: 1rem;
    margin: 0;
  }

  /* Section label */
  .section-label {
    color: rgba(255,255,255,0.45);
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin: 1.6rem 0 0.8rem 0;
  }

  /* Slider label overrides */
  label { color: rgba(255,255,255,0.85) !important; font-size: 0.9rem !important; }

  /* Input containers */
  .stSlider > div { padding: 0 !important; }
  .stSlider [data-testid="stThumbValue"] { color: #a78bfa !important; font-weight: 600; }
  .stSlider [data-baseweb="slider"] div[role="slider"] {
    background: linear-gradient(135deg, #7c3aed, #a78bfa) !important;
    border: 2px solid #c4b5fd !important;
  }
  .stSlider [data-baseweb="slider"] div[data-testid="stSliderTrackFill"] {
    background: linear-gradient(90deg, #7c3aed, #a78bfa) !important;
  }

  /* Number input */
  input[type="number"] {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 10px !important;
    color: #ffffff !important;
  }

  /* Predict button */
  .stButton > button {
    background: linear-gradient(135deg, #7c3aed, #6d28d9) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.85rem 2.5rem !important;
    font-size: 1.05rem !important;
    font-weight: 600 !important;
    width: 100% !important;
    letter-spacing: 0.03em !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 20px rgba(124,58,237,0.4) !important;
    margin-top: 1rem !important;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #6d28d9, #5b21b6) !important;
    box-shadow: 0 6px 28px rgba(124,58,237,0.6) !important;
    transform: translateY(-1px) !important;
  }

  /* Result cards */
  .result-safe {
    background: linear-gradient(135deg, rgba(16,185,129,0.18), rgba(5,150,105,0.10));
    border: 1px solid rgba(52,211,153,0.4);
    border-radius: 18px;
    padding: 2rem;
    text-align: center;
    margin-top: 1.5rem;
  }
  .result-risk {
    background: linear-gradient(135deg, rgba(239,68,68,0.18), rgba(185,28,28,0.10));
    border: 1px solid rgba(252,165,165,0.4);
    border-radius: 18px;
    padding: 2rem;
    text-align: center;
    margin-top: 1.5rem;
  }
  .result-title {
    font-size: 1.6rem;
    font-weight: 700;
    margin-bottom: 0.4rem;
  }
  .result-sub {
    font-size: 0.92rem;
    opacity: 0.75;
  }

  /* Probability bar */
  .prob-row {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin-top: 1.2rem;
  }
  .prob-label {
    font-size: 0.82rem;
    color: rgba(255,255,255,0.6);
    width: 56px;
    text-align: right;
    flex-shrink: 0;
  }
  .prob-bar-wrap {
    flex: 1;
    background: rgba(255,255,255,0.08);
    border-radius: 99px;
    height: 10px;
    overflow: hidden;
  }
  .prob-bar-fill-safe {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #10b981, #34d399);
  }
  .prob-bar-fill-risk {
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #ef4444, #f87171);
  }
  .prob-val {
    font-size: 0.85rem;
    font-weight: 600;
    color: rgba(255,255,255,0.85);
    width: 42px;
    flex-shrink: 0;
  }

  /* Feature insight cards */
  .insight-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.7rem;
    margin-top: 1rem;
  }
  .insight-chip {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 0.7rem 0.9rem;
  }
  .insight-chip-name {
    font-size: 0.72rem;
    color: rgba(255,255,255,0.45);
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }
  .insight-chip-val {
    font-size: 1rem;
    font-weight: 600;
    color: #c4b5fd;
    margin-top: 0.15rem;
  }

  /* Divider */
  hr { border-color: rgba(255,255,255,0.08) !important; }

  /* Hide Streamlit chrome */
  #MainMenu, footer, header { visibility: hidden; }
  .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 680px; }
</style>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load("naive_mod.joblib")

try:
    model = load_model()
except Exception:
    st.error("⚠️ Could not load model. Make sure `naive_mod.joblib` is in the same directory.")
    st.stop()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-card">
  <h1>🩺 Diabetes Risk Predictor</h1>
  <p>Gaussian Naïve Bayes · Enter your health metrics below for an instant risk assessment</p>
</div>
""", unsafe_allow_html=True)

# ── Input form ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">📋 Clinical Metrics</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.slider("Pregnancies", 0, 17, 2,
        help="Number of times pregnant")
    glucose = st.slider("Glucose (mg/dL)", 0, 200, 120,
        help="Plasma glucose concentration (2-hour oral glucose tolerance test)")
    blood_pressure = st.slider("Blood Pressure (mmHg)", 0, 122, 70,
        help="Diastolic blood pressure")
    skin_thickness = st.slider("Skin Thickness (mm)", 0, 99, 20,
        help="Triceps skin fold thickness")

with col2:
    insulin = st.slider("Insulin (μU/mL)", 0, 846, 80,
        help="2-Hour serum insulin")
    bmi = st.slider("BMI (kg/m²)", 0.0, 67.1, 28.5, step=0.1,
        help="Body Mass Index")
    dpf = st.slider("Diabetes Pedigree Function", 0.078, 2.42, 0.50, step=0.01,
        help="Diabetes pedigree function (genetic influence score)")
    age = st.slider("Age (years)", 21, 81, 35,
        help="Age in years")

# ── Predict ───────────────────────────────────────────────────────────────────
st.markdown("")
predict_btn = st.button("⚡  Predict Diabetes Risk")

if predict_btn:
    features = np.array([[pregnancies, glucose, blood_pressure,
                          skin_thickness, insulin, bmi, dpf, age]])
    prediction = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    p_safe = proba[0]
    p_risk = proba[1]

    st.markdown("<hr>", unsafe_allow_html=True)

    if prediction == 0:
        emoji, label, color_cls, advice = (
            "✅", "Low Risk — No Diabetes Detected", "result-safe",
            "Your metrics suggest a lower likelihood of diabetes. Maintain a balanced diet and regular exercise."
        )
    else:
        emoji, label, color_cls, advice = (
            "⚠️", "High Risk — Diabetes Indicated", "result-risk",
            "Your metrics suggest an elevated diabetes risk. Please consult a healthcare professional for further evaluation."
        )

    st.markdown(f"""
    <div class="{color_cls}">
      <div class="result-title">{emoji} {label}</div>
      <div class="result-sub">{advice}</div>

      <div class="prob-row">
        <span class="prob-label">No Risk</span>
        <div class="prob-bar-wrap">
          <div class="prob-bar-fill-safe" style="width:{p_safe*100:.1f}%"></div>
        </div>
        <span class="prob-val">{p_safe*100:.1f}%</span>
      </div>

      <div class="prob-row">
        <span class="prob-label">Risk</span>
        <div class="prob-bar-wrap">
          <div class="prob-bar-fill-risk" style="width:{p_risk*100:.1f}%"></div>
        </div>
        <span class="prob-val">{p_risk*100:.1f}%</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Feature summary ───────────────────────────────────────────────────────
    st.markdown('<div class="section-label" style="margin-top:1.6rem">📊 Your Input Summary</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="insight-grid">
      <div class="insight-chip"><div class="insight-chip-name">Pregnancies</div><div class="insight-chip-val">{pregnancies}</div></div>
      <div class="insight-chip"><div class="insight-chip-name">Glucose</div><div class="insight-chip-val">{glucose} mg/dL</div></div>
      <div class="insight-chip"><div class="insight-chip-name">Blood Pressure</div><div class="insight-chip-val">{blood_pressure} mmHg</div></div>
      <div class="insight-chip"><div class="insight-chip-name">Skin Thickness</div><div class="insight-chip-val">{skin_thickness} mm</div></div>
      <div class="insight-chip"><div class="insight-chip-name">Insulin</div><div class="insight-chip-val">{insulin} μU/mL</div></div>
      <div class="insight-chip"><div class="insight-chip-name">BMI</div><div class="insight-chip-val">{bmi:.1f} kg/m²</div></div>
      <div class="insight-chip"><div class="insight-chip-name">Pedigree Function</div><div class="insight-chip-val">{dpf:.2f}</div></div>
      <div class="insight-chip"><div class="insight-chip-name">Age</div><div class="insight-chip-val">{age} yrs</div></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <p style="color:rgba(255,255,255,0.3); font-size:0.75rem; text-align:center; margin-top:2rem;">
      ⚕️ This tool is for informational purposes only and is not a substitute for professional medical advice.
    </p>
    """, unsafe_allow_html=True)