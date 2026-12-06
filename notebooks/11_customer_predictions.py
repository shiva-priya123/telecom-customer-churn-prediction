
import pandas as pd
import joblib

# 1. Load the trained pipeline
saved_data = joblib.load("models/telecom_churn_pipeline.joblib")

model = saved_data["model"]
threshold = saved_data["threshold"]

# 2. Load original customer dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 3. Prepare customer input data
X = df.drop(columns=["Churn", "customerID"]).copy()

X["TotalCharges"] = pd.to_numeric(
    X["TotalCharges"], errors="coerce"
)

# 4. Generate churn probabilities
probabilities = model.predict_proba(X)[:, 1]

# 5. Generate churn predictions
predictions = (probabilities >= threshold).astype(int)

# 6. Assign retention risk levels
def assign_risk(probability):
    if probability >= 0.70:
        return "High"
    elif probability >= 0.40:
        return "Medium"
    else:
        return "Low"

risk_levels = [assign_risk(p) for p in probabilities]

# 7. Create customer prediction report
results = pd.DataFrame({
    "CustomerID": df["customerID"],
    "ActualChurn": df["Churn"],
    "ChurnProbability": probabilities.round(4),
    "PredictedChurn": predictions,
    "RetentionPriority": risk_levels
})

# 8. Display first 10 customers
print("\nCUSTOMER CHURN PREDICTIONS")
print(results.head(10).to_string(index=False))

# 9. Display retention priority summary
print("\nRETENTION PRIORITY SUMMARY")
print(results["RetentionPriority"].value_counts())

# 10. Save predictions
results.to_csv(
    "data/processed/customer_churn_predictions.csv",
    index=False
)

print("\nCustomer predictions saved successfully!")
