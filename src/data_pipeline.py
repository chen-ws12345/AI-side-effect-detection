import pandas as pd
import numpy as np


def generate_synthetic_clinical_data(num_patients=600):
    """
    Generates realistic synthetic oncology data matching EHR patterns.
    Includes patient demographics, lab values, and unstructured free-text notes.
    """
    np.random.seed(42)

    # 1. Simulate basic EHR patient data
    data = {
        "patient_id": range(5000, 5000 + num_patients),
        "age": np.random.randint(35, 85, size=num_patients),
        "cancer_type": np.random.choice(["NSCLC (Lung)", "Breast Cancer", "Colorectal"], size=num_patients, p=[0.4, 0.4, 0.2]),
        "treatment_cycle": np.random.randint(1, 7, size=num_patients),
        # white blood cells count (x10^9/L)
        "wbc_count": np.random.uniform(1.8, 12.0, size=num_patients).round(1),
        # Platelets (x10^9/L) -> key for Thrombosis Risk
        "platelet_count": np.random.uniform(40, 450, size=num_patients).round(0),
        # Kidney function (mg/dL)
        "creatinine": np.random.uniform(0.4, 2.2, size=num_patients).round(2),
        "historical_thrombosis": np.random.choice([0, 1], size=num_patients, p=[0.92, 0.08])
    }

    df = pd.DataFrame(data)

    # 2. Generate unstructured clinical notes based on clinical state
    notes = []
    for _, row in df.iterrows():
        note_templates = [
            f"Patient is a {int(row['age'])}yo managed for {row['cancer_type']}. Currently tolerating regimen well, minor fatigue reported.",
            f"Cycle {int(row['treatment_cycle'])} follow-up. Patient mentions persistent localized swelling and calf tenderness.",
            f"Routine assessment. Onset of mild dyspnea noted over the weekend. Decreased activity tolerance.",
            f"Reviewing lab trends for {row['cancer_type']}. Patient reports intermittent chest tightness but denies severe pain."
        ]

        # Inject high-risk text indicators if platelet count is dangerously low or high
        if row['platelet_count'] < 100 or row['historical_thrombosis'] == 1:
            note = np.random.choice(note_templates[1:4])  # Inject symptom text
        else:
            note = note_templates[0]

        notes.append(note)

    df["clinical_notes"] = notes

    # 3. Deterministic Ground Truth mapping (Target variable: Severe Adverse Event)
    # High risk if low WBC (Neutropenia), extreme platelets, or key clinical phrases are present
    df["severe_adverse_event"] = 0

    high_risk_condition = (
        (df["wbc_count"] < 3.0) |
        (df["platelet_count"] < 75) |
        (df["clinical_notes"].str.contains(
            "swelling|tenderness|dyspnea", case=False))
    )

    # Assign target with a realistic amount of stochastic noise
    df.loc[high_risk_condition, "severe_adverse_event"] = np.random.choice(
        [0, 1], size=high_risk_condition.sum(), p=[0.2, 0.8])
    df.loc[~high_risk_condition, "severe_adverse_event"] = np.random.choice(
        [0, 1], size=(~high_risk_condition).sum(), p=[0.93, 0.07])

    return df


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    df = generate_synthetic_clinical_data()
    df.to_csv("data/synthetic_oncology_ehr.csv", index=False)
    print(
        f"🎉 Generated {len(df)} synthetic clinical records in 'data/synthetic_oncology_ehr.csv'")
