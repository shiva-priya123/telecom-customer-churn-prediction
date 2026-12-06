
import pandas as pd

# 1. Load original customer data
customers = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# 2. Load our prediction results
predictions = pd.read_csv(
    "data/processed/customer_churn_predictions.csv"
)

# 3. Combine customer details and predictions
report = customers.merge(
    predictions,
    left_on="customerID",
    right_on="CustomerID"
)

# 4. Convert monthly charges to numeric
report["MonthlyCharges"] = pd.to_numeric(
    report["MonthlyCharges"],
    errors="coerce"
)

# 5. Calculate estimated monthly revenue at risk
report["MonthlyRevenueAtRisk"] = (
    report["MonthlyCharges"] *
    report["ChurnProbability"]
)

# 6. Sort customers by churn probability
report = report.sort_values(
    by="ChurnProbability",
    ascending=False
)

# 7. Display high-priority customers
high_priority = report[
    report["RetentionPriority"] == "High"
]

print("\nHIGH-PRIORITY CUSTOMERS")
print(
    high_priority[
        [
            "CustomerID",
            "Contract",
            "MonthlyCharges",
            "ChurnProbability",
            "MonthlyRevenueAtRisk"
        ]
    ].head(10).to_string(index=False)
)

# 8. Retention priority summary
print("\nRETENTION BUSINESS SUMMARY")

summary = report.groupby("RetentionPriority").agg(
    CustomerCount=("CustomerID", "count"),
    AverageMonthlyCharges=("MonthlyCharges", "mean"),
    EstimatedMonthlyRevenueAtRisk=(
        "MonthlyRevenueAtRisk", "sum"
    )
)

print(summary.round(2))

# 9. Total estimated monthly revenue at risk
total_risk = report["MonthlyRevenueAtRisk"].sum()

print("\nTOTAL ESTIMATED MONTHLY REVENUE AT RISK:")
print(round(total_risk, 2))

# 10. Save business report
report.to_csv(
    "data/processed/retention_business_report.csv",
    index=False
)

print("\nRetention business report saved successfully!")
