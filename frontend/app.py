"""
app.py  –  Streamlit Frontend for Bank Churn Prediction
Run from bank_churn_app/frontend/:
    streamlit run app.py
"""

import os
import streamlit as st
import requests
import json

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bank Churn Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Backend URL ───────────────────────────────────────────────────────────────
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #1a5276;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .result-churn {
        background: #fdecea;
        border-left: 6px solid #e74c3c;
        padding: 1.2rem 1.5rem;
        border-radius: 6px;
        font-size: 1.3rem;
        font-weight: 600;
        color: #c0392b;
    }
    .result-stay {
        background: #eafaf1;
        border-left: 6px solid #27ae60;
        padding: 1.2rem 1.5rem;
        border-radius: 6px;
        font-size: 1.3rem;
        font-weight: 600;
        color: #1e8449;
    }
    .section-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #1a5276;
        border-bottom: 2px solid #aed6f1;
        padding-bottom: 4px;
        margin-bottom: 1rem;
    }
    .info-box {
        background: #eaf4fb;
        border-radius: 6px;
        padding: 0.8rem 1rem;
        font-size: 0.9rem;
        color: #154360;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<div class="main-header">🏦 Bank Churn Predictor</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Enter customer details below and click <b>Predict Churn</b> '
    'to find out if the customer is likely to leave the bank.</div>',
    unsafe_allow_html=True,
)

# ── Sidebar – API Status ──────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    **Model:** Random Forest Classifier  
    **Dataset:** Bank Churn Modelling (10,000 rows)  
    **Accuracy:** ~84% | ROC-AUC: ~86%  
    **Backend:** FastAPI @ `localhost:8000`  
    **Frontend:** Streamlit @ `localhost:8501`
    """)

    st.divider()
    st.subheader("🔌 API Status")
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=3)
        if r.status_code == 200:
            st.success("✅ Backend is running")
        else:
            st.error("❌ Backend returned an error")
    except Exception:
        st.error("❌ Backend is NOT reachable.\nStart it with:\n```\nuvicorn app.main:app --reload\n```")

    st.divider()
    st.subheader("📋 Sample Input")
    st.markdown("""
    ```json
    {
      "CreditScore": 619,
      "Geography": "France",
      "Gender": "Female",
      "Age": 42,
      "Tenure": 2,
      "Balance": 0.0,
      "NumOfProducts": 1,
      "HasCrCard": 1,
      "IsActiveMember": 1,
      "EstimatedSalary": 101348.88
    }
    ```
    """)

# ── Input Form ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">👤 Customer Information</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**Personal Details**")
    geography = st.selectbox(
        "Geography (Country)",
        options=["France", "Germany", "Spain"],
        index=0,
        help="Country where the customer resides",
    )
    gender = st.selectbox(
        "Gender",
        options=["Female", "Male"],
        index=0,
        help="Customer's gender",
    )
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=42,
        step=1,
        help="Customer's age (18–100)",
    )

with col2:
    st.markdown("**Financial Details**")
    credit_score = st.number_input(
        "Credit Score",
        min_value=300,
        max_value=850,
        value=619,
        step=1,
        help="Customer credit score (300–850)",
    )
    balance = st.number_input(
        "Account Balance ($)",
        min_value=0.0,
        max_value=300000.0,
        value=0.0,
        step=100.0,
        format="%.2f",
        help="Customer's current bank balance",
    )
    estimated_salary = st.number_input(
        "Estimated Salary ($)",
        min_value=0.0,
        max_value=300000.0,
        value=101348.88,
        step=100.0,
        format="%.2f",
        help="Customer's estimated annual salary",
    )

with col3:
    st.markdown("**Account Details**")
    tenure = st.number_input(
        "Tenure (years with bank)",
        min_value=0,
        max_value=10,
        value=2,
        step=1,
        help="Number of years the customer has been with the bank",
    )
    num_of_products = st.selectbox(
        "Number of Products",
        options=[1, 2, 3, 4],
        index=0,
        help="Number of bank products the customer uses",
    )
    has_cr_card = st.radio(
        "Has Credit Card?",
        options=[1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
        index=0,
        horizontal=True,
        help="Does the customer have a credit card?",
    )
    is_active_member = st.radio(
        "Is Active Member?",
        options=[1, 0],
        format_func=lambda x: "Yes" if x == 1 else "No",
        index=0,
        horizontal=True,
        help="Is the customer an active bank member?",
    )

# ── Predict Button ────────────────────────────────────────────────────────────
st.divider()
col_btn, col_empty = st.columns([1, 3])
with col_btn:
    predict_clicked = st.button("🔮 Predict Churn", type="primary", use_container_width=True)

# ── Send request & display result ────────────────────────────────────────────
if predict_clicked:
    payload = {
        "CreditScore":     int(credit_score),
        "Geography":       geography,
        "Gender":          gender,
        "Age":             int(age),
        "Tenure":          int(tenure),
        "Balance":         float(balance),
        "NumOfProducts":   int(num_of_products),
        "HasCrCard":       int(has_cr_card),
        "IsActiveMember":  int(is_active_member),
        "EstimatedSalary": float(estimated_salary),
    }

    st.markdown("---")
    st.subheader("🎯 Prediction Result")

    with st.spinner("Sending request to API …"):
        try:
            response = requests.post(
                f"{BACKEND_URL}/predict",
                json=payload,
                timeout=10,
            )

            if response.status_code == 200:
                result = response.json()
                pred       = result["prediction"]
                prob       = result["probability"]
                churn_lbl  = result["churn_label"]

                # ── Result display ────────────────────────────────────────────
                if pred == 1:
                    st.markdown(
                        f'<div class="result-churn">⚠️ Prediction: <b>CHURN</b> — '
                        f'This customer is likely to leave the bank.</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="result-stay">✅ Prediction: <b>NO CHURN</b> — '
                        f'This customer is likely to stay with the bank.</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("")  # spacer

                # Probability bar
                col_m1, col_m2, col_m3 = st.columns(3)
                with col_m1:
                    st.metric("Prediction", churn_lbl)
                with col_m2:
                    st.metric("Churn Probability", f"{prob * 100:.1f}%")
                with col_m3:
                    st.metric("Churn Code", pred)

                st.progress(prob, text=f"Churn probability: {prob * 100:.1f}%")

                # ── Request / Response JSON ───────────────────────────────────
                with st.expander("📦 View API Request / Response"):
                    col_req, col_res = st.columns(2)
                    with col_req:
                        st.markdown("**Request (POST /predict)**")
                        st.json(payload)
                    with col_res:
                        st.markdown("**Response from API**")
                        st.json(result)

            elif response.status_code == 422:
                st.error("❌ Validation Error – check your input values.")
                st.json(response.json())
            else:
                st.error(f"❌ API returned status {response.status_code}")
                st.text(response.text)

        except requests.exceptions.ConnectionError:
            st.error(
                "❌ Could not connect to the FastAPI backend.\n\n"
                "Make sure it is running:\n"
                "```\ncd bank_churn_app/backend\nuvicorn app.main:app --reload\n```"
            )
        except requests.exceptions.Timeout:
            st.error("❌ Request timed out. Is the backend running?")
        except Exception as e:
            st.error(f"❌ Unexpected error: {e}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center><small>MLOps Assignment 02 · Bank Churn Prediction · "
    "FastAPI + Streamlit · atomcamp</small></center>",
    unsafe_allow_html=True,
)
