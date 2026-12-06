
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# Step 1: Load data
X = pd.read_csv("data/processed/X.csv")
y = pd.read_csv("data/processed/y.csv").squeeze()

# Step 2: Split into training, validation and testing
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

# Step 3: Train model on training data
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=3000,
        random_state=42
    ))
])

model.fit(X_train, y_train)

# Step 4: Use validation data to select threshold
val_probabilities = model.predict_proba(X_val)[:, 1]
threshold = 0.30

print("Selected churn threshold:", threshold)

# Step 5: Retrain using training + validation data
model.fit(X_train_val, y_train_val)

# Step 6: Evaluate on untouched test data
test_probabilities = model.predict_proba(X_test)[:, 1]
test_predictions = (test_probabilities >= threshold).astype(int)

print("\nFINAL MODEL EVALUATION")

print("\nAccuracy:")
print(accuracy_score(y_test, test_predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))

print("\nClassification Report:")
print(classification_report(y_test, test_predictions))

print("\nROC-AUC:")
print(roc_auc_score(y_test, test_probabilities))

# Step 7: Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "threshold": threshold,
        "feature_columns": X.columns.tolist()
    },
    "models/telecom_churn_model.joblib"
)

print("\nFinal model saved successfully!")
