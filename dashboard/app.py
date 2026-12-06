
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
