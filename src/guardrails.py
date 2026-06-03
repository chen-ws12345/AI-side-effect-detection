def evaluate_clinical_safety_guardrails(ml_probability, patient_metrics):
    """
    Applies strict clinical logic gates on top of machine learning probabilities
    to prevent false negatives in high-risk patient safety situations.
    """
    # Safety Override 1: Severe Neutropenia Risk (Critically low White Blood Cell Count)
    if patient_metrics["wbc_count"] < 2.0:
        return {
            "status": "CRITICAL ALARM (Safety Guardrail Override)",
            "action": "Immediate medical review required. High risk of neutropenic sepsis. Hold next chemotherapy cycle.",
            "color": "darkred",
            "code": "CRIT_WBC"
        }

    # Safety Override 2: Critical Thrombosis Risk (Extreme Platelet Deficiency)
    if patient_metrics["platelet_count"] < 50:
        return {
            "status": "CRITICAL ALARM (Safety Guardrail Override)",
            "action": "Immediate hematology consult required. High spontaneous bleeding risk.",
            "color": "darkred",
            "code": "CRIT_PLT"
        }

    # Model Driven Thresholds
    if ml_probability >= 0.70:
        return {
            "status": "High Risk Classification",
            "action": "Automated EHR Trial Warning triggered. Flag chart for proactive toxicity intervention and specialist call within 12 hours.",
            "color": "#e65c00",
            "code": "ML_HIGH"
        }
    elif ml_probability >= 0.35:
        return {
            "status": "Moderate Risk Classification",
            "action": "Issue preventative automated guidance sheet to patient. Request secondary nurse review prior to next cycle.",
            "color": "#ffcc00",
            "code": "ML_MOD"
        }
    else:
        return {
            "status": "Low Risk Profile",
            "action": "Maintain routine clinical standard of care workflows.",
            "color": "green",
            "code": "ML_LOW"
        }
