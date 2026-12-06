# Telecom Customer Churn Prediction & Retention Prioritization

An end-to-end Machine Learning application that predicts telecom customer churn, estimates churn probability, and prioritizes customers for retention efforts.

## Live Applications

- **Interactive Streamlit Dashboard:** https://telecom-customer-churn-prediction-akjgmylouikz5nbvy7htmp.streamlit.app/
- **FastAPI Backend:** https://telecom-customer-churn-prediction-g8la.onrender.com/
- **Interactive API Documentation:** https://telecom-customer-churn-prediction-g8la.onrender.com/docs

## Project Overview

Customer churn is a major business challenge for telecom companies. Losing customers affects recurring revenue and increases customer acquisition costs.

This project uses Machine Learning to identify customers who may be likely to leave a telecom service provider. It also assigns retention priority levels to help businesses identify customers who may benefit from targeted retention efforts.

## Business Objectives

- Predict the probability of customer churn.
- Identify customers who are more likely to leave.
- Classify customers into High, Medium, and Low retention priority groups.
- Estimate monthly revenue at risk.
- Provide individual and batch predictions through an API.
- Visualize customer churn insights through an interactive dashboard.

## Dataset

- Source: IBM Telco Customer Churn dataset
- Customer records: 7,043
- Original columns: 21
- Target variable: `Churn`

The dataset contains customer demographics, account information, service subscriptions, contract details, tenure, and billing information.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, Logistic Regression |
| Model Processing | StandardScaler, OneHotEncoder, ColumnTransformer |
| Backend | FastAPI, Uvicorn |
| Dashboard | Streamlit |
| API Integration | REST API, Requests |
| Model Storage | Joblib |
| Version Control | Git, GitHub |
| Deployment | Render, Streamlit Community Cloud |

## Machine Learning Workflow

1. Exploratory Data Analysis (EDA)
2. Data quality checks and missing-value treatment
3. Data preprocessing and feature transformation
4. Training and validation data preparation
5. Logistic Regression model training
6. Decision threshold evaluation
7. Final model evaluation on a held-out test set
8. Churn probability prediction
9. Retention priority assignment
10. Revenue-at-risk analysis

## Model Performance

Final held-out test results:

| Metric | Result |
|---|---:|
| Accuracy | 74.95% |
| Churn Precision | 52% |
| Churn Recall | 75% |
| Churn F1-score | 0.62 |
| ROC-AUC | 0.842 |

A decision threshold of **0.30** was selected to prioritize identifying more potential churners.

This increases churn recall but also results in more false-positive predictions.

## Retention Prioritization

Customers are assigned retention priority using illustrative business rules based on predicted churn probability:

| Churn Probability | Retention Priority |
|---|---|
| 70% and above | High |
| 40% to below 70% | Medium |
| Below 40% | Low |

The churn classification threshold (30%) and retention priority thresholds serve different business purposes.

## Application Features

### Streamlit Dashboard

- Customer overview and KPI metrics
- Churn distribution visualization
- Retention priority analysis
- Customer priority filtering
- Churn probability range filtering
- Estimated monthly revenue-at-risk metrics
- Live customer churn prediction form connected to FastAPI

### FastAPI Backend

- `GET /` – API health message
- `GET /health` – Health check
- `POST /predict` – Individual customer prediction
- `POST /batch-predict` – Multiple customer predictions

The API returns churn probability, predicted churn status, prediction label, retention priority, and decision threshold.

## Project Architecture

```text
Customer Information
        |
        v
Streamlit
