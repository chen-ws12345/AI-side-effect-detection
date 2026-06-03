import streamlit as st
import pandas as pd
import numpy as np
from src.guardrails import evaluate_clinical_safety_guardrails

st.set_page_config(page_title="Oncology AI Trial Interface",
                   layout="wide", initial_sidebar_state="expanded")

# Custom Title Header
st.title("🏥 Oncology Clinical AI Trial Dashboard")
st.subheader("Interactive Proactive Adverse-Event Monitoring Portal")
st.markdown("---")

st.markdown("""
### Project Objective
This interface simulates an active clinical trial infrastructure. It leverages a **multimodal predictive engine** 
parsing both structured Electronic Health Records (EHR) data and unstructured free-text clinical narratives to generate 
automated, real-time warnings for severe treatment-related side effects before acute hospitalization occurs.
""")

# Setup Columns for Layout
col_input, col_display = st.columns([1, 2])

with col_input:
    st.header("📋 Patient Data Entry")

    st.subheader("Demographics & Regimen")
    cancer_type = st.selectbox("Primary Oncology Diagnosis", [
                               "NSCLC (Lung)", "Breast Cancer", "Colorectal"])
    age = st.slider("Patient Age (Years)", 30, 90, 64)
    cycle = st.slider("Current Treatment Cycle", 1, 8, 3)

    st.subheader("Structured Lab Quantities")
    wbc = st.slider("White Blood Cell Count (x10^9/L)",
                    1.0, 15.0, 4.5, step=0.1)
    plt = st.slider("Platelet Count (x10^9/L)", 30, 500, 210, step=5)
    creatinine = st.slider("Serum Creatinine (mg/dL)",
                           0.3, 3.0, 0.9, step=0.05)

    st.subheader("Medical History Checkboxes")
    hx_thrombosis = st.checkbox(
        "Prior History of Deep Vein Thrombosis (DVT) / PE")

    st.subheader("Unstructured Clinical Progress Notes")
    text_note = st.text_area(
        "Free-Text Progress Narrative (Simulating NLP Parser)",
        value="Patient reports minor fatigue post recent cycle. Denies any sudden shortness of breath or unusual extremity swelling."
    )

# Logic Processing Layer
# 1. Execute Simulated NLP Keyword Extraction Engine
nlp_thrombosis = 1 if any(word in text_note.lower()
                          for word in ["swelling", "tenderness", "calf"]) else 0
nlp_respiratory = 1 if any(word in text_note.lower() for word in [
                           "dyspnea", "shortness", "tightness", "breath"]) else 0

# 2. Compute Probabilistic Risk Prediction Matrix (Calculated fallback formula for interactive demo state)
base_risk = 0.08
if wbc < 3.5:
    base_risk += 0.25
if plt < 120:
    base_risk += 0.20
if hx_thrombosis:
    base_risk += 0.15
if nlp_thrombosis == 1:
    base_risk += 0.30
if nlp_respiratory == 1:
    base_risk += 0.25
if creatinine > 1.4:
    base_risk += 0.10

ml_risk_probability = min(max(base_risk, 0.02), 0.98)

# 3. Process structured boundaries through the Safety Guardrails
patient_dictionary = {"wbc_count": wbc, "platelet_count": plt}
clinical_alert = evaluate_clinical_safety_guardrails(
    ml_risk_probability, patient_dictionary)

with col_display:
    st.header("📊 Real-Time AI Inference Engine Output")

    # Metrics breakdown
    m1, m2 = st.columns(2)
    with m1:
        st.metric(
            label="Computed AI Risk Probability (Severe Side-Effect Target)",
            value=f"{ml_risk_probability * 100:.1f}%"
        )
        st.progress(ml_risk_probability)

    with m2:
        # Visual color highlights based on alert severity status
        st.markdown(
            f"""
            <div style="background-color:{clinical_alert['color']}; padding:18px; border-radius:8px; color:white; font-weight:bold; text-align:center;">
                STATUS: {clinical_alert['status'].upper()}
            </div>
            """,
            unsafe_allowed_html=True
        )

    st.markdown("### 🚨 Trial Automated Warning Output Summary")
    st.info(f"**Recommended Action Logic:** {clinical_alert['action']}")

    # Show extracted NLP features to prove competence in text processing
    st.markdown("---")
    st.subheader("🔍 Real-time NLP Named Entity & Feature Extraction Matrix")
    st.write("Below are the variables dynamically parsed from the free-text inputs by our text engineering layer:")

    nlp_df = pd.DataFrame({
        "Extracted NLP Marker Token": ["Thrombosis Symptom Clues", "Respiratory Distress Clues"],
        "Detected In Text Input": ["TRUE ✅" if nlp_thrombosis else "FALSE ❌", "TRUE ✅" if nlp_respiratory else "FALSE ❌"],
        "Inferred Risk Influence Weight": ["High Risk Booster (+30%)", "High Risk Booster (+25%)"]
    })
    st.table(nlp_df)

    st.markdown("---")
    st.caption("🔒 Portfolio System Notice: This interface relies entirely on isolated local logic schemas and synthetic toy data models built purely for portfolio demonstration validation.")
