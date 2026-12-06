
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# --------------------------------
# 1. Dashboard configuration
# --------------------------------

st.set_page_config(
    page_title="Telecom Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# 2. Dashboard title
# --------------------------------

st.title("📊 Telecom Customer Churn Dashboard")
st.write(
    "Analyze customer churn, understand retention risks, "
    "and identify customers who may need attention."
)

# --------------------------------
# 3. Load customer prediction data
# --------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "customer_churn_predictions.csv"
)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)

try:
    df = load_data()
except FileNotFoundError:
    st.error(f"Prediction file not found: {DATA_FILE}")
    st.stop()

# --------------------------------
# 4. Key business metrics
# --------------------------------

total_customers = len(df)

high_count = (df["RetentionPriority"] == "High").sum()
medium_count = (df["RetentionPriority"] == "Medium").sum()
low_count = (df["RetentionPriority"] == "Low").sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("High Priority", f"{high_count:,}")
col3.metric("Medium Priority", f"{medium_count:,}")
col4.metric("Low Priority", f"{low_count:,}")

st.divider()

# --------------------------------
# Monthly Revenue Business Metrics
# --------------------------------

st.subheader("Monthly Revenue Risk Analysis")

revenue_at_risk_file = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "retention_business_report.csv"
)

if revenue_at_risk_file.exists():

    revenue_df = pd.read_csv(revenue_at_risk_file)

    total_monthly_revenue = revenue_df["MonthlyCharges"].sum()

    estimated_revenue_at_risk = (
        revenue_df["MonthlyRevenueAtRisk"].sum()
    )

    revenue_col1, revenue_col2 = st.columns(2)

    revenue_col1.metric(
        "Total Monthly Revenue",
        f"${total_monthly_revenue:,.2f}"
    )

    revenue_col2.metric(
        "Estimated Monthly Revenue at Risk",
        f"${estimated_revenue_at_risk:,.2f}"
    )

else:
    st.warning("Retention business report not found.")


# --------------------------------
# Churn prediction distribution
# --------------------------------

st.subheader("Churn Prediction Distribution")

churn_counts = (
    df["PredictedChurn"]
    .map({1: "Likely to Churn", 0: "Not Likely to Churn"})
    .value_counts()
    .reset_index()
)

churn_counts.columns = ["Prediction", "Customers"]

fig_churn = px.pie(
    churn_counts,
    names="Prediction",
    values="Customers",
    title="Predicted Churn vs Non-Churn Customers",
    hole=0.45
)

st.plotly_chart(fig_churn, use_container_width=True)

# --------------------------------
# 5. Customer priority chart
# --------------------------------

st.subheader("Customer Retention Priority")

priority_counts = (
    df["RetentionPriority"]
    .value_counts()
    .reindex(["High", "Medium", "Low"], fill_value=0)
    .reset_index()
)

priority_counts.columns = ["Priority", "Customers"]

fig = px.bar(
    priority_counts,
    x="Priority",
    y="Customers",
    color="Priority",
    title="Customers by Retention Priority",
    text="Customers"
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------

# --------------------------------
# 6. Customer prediction table with filter
# --------------------------------

st.subheader("Customer Churn Predictions")

min_probability, max_probability = st.slider(
    "Select churn probability range (%)",
    min_value=0,
    max_value=100,
    value=(0, 100)
)

selected_priority = st.selectbox(
    "Filter customers by retention priority",
    ["All", "High", "Medium", "Low"]
)

filtered_df = df.copy()

filtered_df = filtered_df[
    filtered_df["ChurnProbability"].between(
        min_probability / 100,
        max_probability / 100
    )
]

if selected_priority != "All":
    filtered_df = filtered_df[
        filtered_df["RetentionPriority"] == selected_priority
    ]

display_columns = [
    col for col in [
        "CustomerID",
        "ChurnProbability",
        "PredictedChurn",
        "RetentionPriority"
    ]
    if col in filtered_df.columns
]

st.write(f"Showing {len(filtered_df):,} customers")

if display_columns:
    st.dataframe(
        filtered_df[display_columns].head(100),
        use_container_width=True
    )
else:
    st.warning("Expected prediction columns were not found.")

st.caption(
    "Predictions are model estimates, not guarantees of customer churn."
)

# ==========================================
# LIVE CUSTOMER CHURN PREDICTION
# ==========================================

import requests

st.divider()

st.header("Live Customer Churn Prediction")
st.write(
    "Enter customer information to receive a live "
    "churn prediction from the deployed machine learning API."
)

API_URL = "https://telecom-customer-churn-prediction-g8la.onrender.com/predict"

with st.form("live_prediction_form"):

    st.subheader("Customer Information")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", 0, 72, 12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Multiple Lines", ["Yes", "No", "No phone service"]
        )
        internet_service = st.selectbox(
            "Internet Service", ["DSL", "Fiber optic", "No"]
        )
        online_security = st.selectbox(
            "Online Security", ["Yes", "No", "No internet service"]
        )
        online_backup = st.selectbox(
            "Online Backup", ["Yes", "No", "No internet service"]
        )

    with col2:
        device_protection = st.selectbox(
            "Device Protection", ["Yes", "No", "No internet service"]
        )
        tech_support = st.selectbox(
            "Tech Support", ["Yes", "No", "No internet service"]
        )
        streaming_tv = st.selectbox(
            "Streaming TV", ["Yes", "No", "No internet service"]
        )
        streaming_movies = st.selectbox(
            "Streaming Movies", ["Yes", "No", "No internet service"]
        )
        contract = st.selectbox(
            "Contract", ["Month-to-month", "One year", "Two year"]
        )
        paperless_billing = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )
        monthly_charges = st.number_input(
            "Monthly Charges ($)", min_value=0.0, value=70.0
        )
        total_charges = st.number_input(
            "Total Charges ($)", min_value=0.0, value=840.0
        )

    submitted = st.form_submit_button("Predict Churn")

if submitted:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    try:
        with st.spinner("Getting prediction from ML model..."):
            response = requests.post(
                API_URL,
                json=customer_data,
                timeout=90
            )

        if response.status_code == 200:
            result = response.json()

            st.success("Prediction completed successfully!")

            st.metric(
                "Churn Probability",
                f"{result['churn_probability']:.2%}"
            )

            st.write(
                "**Prediction:**",
                result["prediction_label"]
            )

            st.write(
                "**Retention Priority:**",
                result["retention_priority"]
            )

            st.write(
                "**Decision Threshold:**",
                f"{result['decision_threshold']:.0%}"
            )

        else:
            st.error(f"API Error: {response.status_code}")
            st.code(response.text)

    except requests.exceptions.RequestException as error:
        st.error(f"Could not connect to prediction API: {error}")
