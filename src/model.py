import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
import lightgbm as lgb
import joblib
import os


def extract_nlp_features(df):
    """
    Simulates clinical text feature engineering.
    Parses unstructured text notes for critical risk indicators.
    """
    df = df.copy()
    # Flag explicit clinical symptoms mentioned in free-text clinical notes
    df["nlp_mention_thrombosis_symptoms"] = df["clinical_notes"].str.contains(
        "swelling|tenderness|calf", case=False).astype(int)
    df["nlp_mention_respiratory_distress"] = df["clinical_notes"].str.contains(
        "dyspnea|chest tightness", case=False).astype(int)
    return df


def train_pipeline(data_path="data/synthetic_oncology_ehr.csv"):
    if not os.path.exists(data_path):
        from data_pipeline import generate_synthetic_clinical_data
        os.makedirs("data", exist_ok=True)
        df = generate_synthetic_clinical_data()
        df.to_csv(data_path, index=False)
    else:
        df = pd.read_csv(data_path)

    # Process text features
    df = extract_nlp_features(df)

    # Encode categorical variables cleanly
    df = pd.get_dummies(df, columns=["cancer_type"], drop_first=False)

    # Features & Targets
    feature_cols = [
        "age", "treatment_cycle", "wbc_count", "platelet_count", "creatinine",
        "historical_thrombosis", "nlp_mention_thrombosis_symptoms", "nlp_mention_respiratory_distress",
        "cancer_type_Breast Cancer", "cancer_type_Colorectal", "cancer_type_NSCLC (Lung)"
    ]

    X = df[feature_cols]
    y = df["severe_adverse_event"]

    # Stratified split to preserve sparse clinical outcome balance
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y)

    # Initialize and train LightGBM
    model = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)

    # Evaluate performance
    probs = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)

    print("--- Model Training Evaluation ---")
    print(f"Validation ROC-AUC: {auc:.4f}")

    # Save the pipeline artifact
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/toxicity_lgb_model.pkl")
    print("💾 Model artifact successfully saved to 'models/toxicity_lgb_model.pkl'")
    return model


if __name__ == "__main__":
    train_pipeline()
