
import pandas as pd

# 1. Load the telecom dataset
df = pd.read_csv(
    "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

# 2. Display first five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# 3. Display dataset dimensions
print("\nDATASET SHAPE")
print(df.shape)

# 4. Display column names
print("\nCOLUMN NAMES")
print(df.columns.tolist())

# 5. Display data types
print("\nDATA TYPES")
print(df.dtypes)

# 6. Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 7. Dataset information
print("\nDATASET INFORMATION")
df.info()

# 8. Statistical summary of numerical columns
print("\nNUMERICAL SUMMARY")
print(df.describe())

# 9. Statistical summary of all columns
print("\nCOMPLETE DATA SUMMARY")
print(df.describe(include="all"))

# 10. Check duplicate records
print("\nDUPLICATE RECORDS")
print(df.duplicated().sum())

# 11. Check unique values in each column
print("\nUNIQUE VALUES")
print(df.nunique())

# 12. Analyze customer churn
print("\nCHURN DISTRIBUTION")
print(df["Churn"].value_counts())

# 13. Analyze churn percentage
print("\nCHURN PERCENTAGE")
print(df["Churn"].value_counts(normalize=True) * 100)

# 14. Investigate TotalCharges

print("\nTOTAL CHARGES DATA TYPE")
print(df["TotalCharges"].dtype)

# Check blank or whitespace values
blank_values = df["TotalCharges"].str.strip().eq("").sum()

print("\nBLANK TOTAL CHARGES")
print(blank_values)

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Check missing values after conversion
print("\nMISSING VALUES AFTER CONVERSION")
print(df["TotalCharges"].isnull().sum())

# Investigate customers with zero tenure
print("\nCUSTOMERS WITH ZERO TENURE")
print(df[df["tenure"] == 0][
    ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
])

# ==========================================
# 15. DATA CLEANING
# ==========================================

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Replace missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)

# Verify data cleaning
print("\nAFTER DATA CLEANING")

print("\nDATA TYPES")
print(df.dtypes)

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nTOTAL CHARGES SUMMARY")
print(df["TotalCharges"].describe())

print("\nFINAL DATASET SHAPE")
print(df.shape)
