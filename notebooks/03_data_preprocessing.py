
import pandas as pd
import os

# Step 1: Load dataset
data_path = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")

df = pd.read_csv(data_path)

print("Original Dataset Shape:", df.shape)

# Step 2: Remove customerID
df = df.drop("customerID", axis=1)

# Step 3: Convert TotalCharges into numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Step 4: Check missing values
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())

# Step 5: Handle missing values
df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Step 6: Encode target variable
df["Churn"] = df["Churn"].map({
    "Yes": 1,
    "No": 0
})

# Step 7: Convert categorical columns into numerical columns
df = pd.get_dummies(df, drop_first=True, dtype=int)

# Step 8: Separate features and target
X = df.drop("Churn", axis=1)
y = df["Churn"]

print("\nProcessed Dataset Shape:", df.shape)
print("Features Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum().sum())

print("\nTarget Distribution:")
print(y.value_counts())

# Step 9: Save processed dataset
os.makedirs("data/processed", exist_ok=True)

X.to_csv("data/processed/X.csv", index=False)
y.to_csv("data/processed/y.csv", index=False)

print("\nPreprocessing Completed Successfully!")
