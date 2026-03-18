"""
model.py  –  Loads model.pkl and exposes predict_churn()
"""

import os
import pickle
import pandas as pd

# ── Resolve path to model.pkl (sits one level above app/) ────────────────────
_HERE       = os.path.dirname(os.path.abspath(__file__))          # .../backend/app/
_MODEL_PATH = os.path.normpath(os.path.join(_HERE, "..", "model.pkl"))

# ── Feature names expected by the trained pipeline ───────────────────────────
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

# ── Load once at import time ──────────────────────────────────────────────────
def _load_model():
    if not os.path.exists(_MODEL_PATH):
        raise FileNotFoundError(
            f"model.pkl not found at '{_MODEL_PATH}'.\n"
            "Run  'python train_model.py'  from the bank_churn_app/ directory first."
        )
    with open(_MODEL_PATH, "rb") as f:
        return pickle.load(f)

_model = _load_model()
print(f"[model.py] Model loaded from '{_MODEL_PATH}'")


# ── Public API ────────────────────────────────────────────────────────────────
def predict_churn(features_dict: dict) -> dict:
    """
    Accept a dict with keys matching FEATURES.
    Returns {"prediction": 0 or 1, "probability": float}
    """
    # Build a single-row DataFrame in the exact column order the pipeline expects
    row = {feat: [features_dict[feat]] for feat in FEATURES}
    df  = pd.DataFrame(row)

    prediction  = int(_model.predict(df)[0])
    probability = float(_model.predict_proba(df)[0][1])   # prob of churn (class 1)

    return {"prediction": prediction, "probability": round(probability, 4)}
