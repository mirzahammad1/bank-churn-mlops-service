"""
Bank Churn MLOps Service - Model Training Script
================================================
Run from the repository root:
    python train_model.py

Produces: backend/model.pkl
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

# ── 1. Load Dataset ───────────────────────────────────────────────────────────
CSV_PATH = os.path.join("data", "bank_churn_modelling.csv")
print(f"[INFO] Loading dataset from '{CSV_PATH}' ...")
df = pd.read_csv(CSV_PATH)
print(f"[INFO] Dataset shape: {df.shape}")
print(f"[INFO] Columns: {list(df.columns)}\n")

# ── 2. Rename columns to standard names (strip spaces) ───────────────────────
df = df.rename(columns={
    "Num Of Products":  "NumOfProducts",
    "Has Credit Card":  "HasCrCard",
    "Is Active Member": "IsActiveMember",
    "Estimated Salary": "EstimatedSalary",
    "Churn":            "Exited",
})

# ── 3. Select Features & Target ───────────────────────────────────────────────
FEATURES = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
TARGET = "Exited"

X = df[FEATURES].copy()
y = df[TARGET].copy()

print(f"[INFO] Class distribution:\n{y.value_counts()}\n")

# ── 4. Preprocessing Pipeline ────────────────────────────────────────────────
CATEGORICAL = ["Geography", "Gender"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            CATEGORICAL,
        )
    ],
    remainder="passthrough",
)

# ── 5. Train / Test Split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"[INFO] Train: {len(X_train)} rows  |  Test: {len(X_test)} rows")

# ── 6. Build Pipeline & Train ─────────────────────────────────────────────────
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier",   RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )),
])

print("[INFO] Training RandomForestClassifier ...")
pipeline.fit(X_train, y_train)
print("[INFO] Training complete.\n")

# ── 7. Evaluate ───────────────────────────────────────────────────────────────
y_pred  = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
roc_auc  = roc_auc_score(y_test, y_proba)
cm       = confusion_matrix(y_test, y_pred)

print("=" * 55)
print(f"  Accuracy  : {accuracy:.4f}")
print(f"  ROC-AUC   : {roc_auc:.4f}")
print(f"\n  Confusion Matrix:\n{cm}")
print(f"\n  Classification Report:\n{classification_report(y_test, y_pred)}")
print("=" * 55)

# ── 8. Save Model ─────────────────────────────────────────────────────────────
os.makedirs("backend", exist_ok=True)
MODEL_PATH = os.path.join("backend", "model.pkl")

with open(MODEL_PATH, "wb") as f:
    pickle.dump(pipeline, f)

print(f"\n[INFO] Model saved -> '{MODEL_PATH}'")
print("[DONE] Now start the FastAPI backend.")
