
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

# 1. Load original dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 2. Prepare target and input features
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

y = df["Churn"].map({"No": 0, "Yes": 1})

X = df.drop(columns=["Churn", "customerID"])

# 3. Split original data into training/validation and test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Create a separate validation set
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

# 5. Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

# 6. Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 7. Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        drop="first"
    ))
])

# 8. Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# 9. Build complete ML pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=3000,
        random_state=42
    ))
])

# 10. Train using training data only
model.fit(X_train, y_train)

# 11. Evaluate different thresholds on validation data
val_probabilities = model.predict_proba(X_val)[:, 1]

print("\nVALIDATION THRESHOLD COMPARISON")

for threshold in [0.30, 0.40, 0.50]:
    predictions = (val_probabilities >= threshold).astype(int)

    print(f"\nThreshold: {threshold}")
    print("Precision:", precision_score(y_val, predictions))
    print("Recall:", recall_score(y_val, predictions))
    print("F1:", f1_score(y_val, predictions))

# Keep 0.30 as our initial business-focused candidate
threshold = 0.30

# 12. Retrain using training + validation data
model.fit(X_train_val, y_train_val)

# 13. Evaluate once on untouched test data
test_probabilities = model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= threshold).astype(int)

print("\nFINAL PIPELINE MODEL EVALUATION")
print("\nAccuracy:")
print(accuracy_score(y_test, test_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(classification_report(y_test, test_predictions))

print("\nROC-AUC:")
print(roc_auc_score(y_test, test_probabilities))

# 14. Save complete pipeline
os.makedirs("models", exist_ok=True)

joblib.dump({
    "model": model,
    "threshold": threshold,
    "input_columns": X.columns.tolist()
}, "models/telecom_churn_pipeline.joblib")

print("\nComplete pipeline saved successfully!")
