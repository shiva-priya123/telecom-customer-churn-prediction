
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Step 1: Load data
X = pd.read_csv("data/processed/X.csv")
y = pd.read_csv("data/processed/y.csv").squeeze()

# Step 2: Create training, validation and test sets
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25, random_state=42, stratify=y_train_val
)

# Step 3: Train Logistic Regression
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=3000, random_state=42))
])

model.fit(X_train, y_train)

# Step 4: Get churn probabilities on validation data
probabilities = model.predict_proba(X_val)[:, 1]

# Step 5: Compare different thresholds
print("\nTHRESHOLD TUNING RESULTS")

for threshold in [0.50, 0.40, 0.30]:

    predictions = (probabilities >= threshold).astype(int)

    print(f"\nThreshold: {threshold}")

    print("Precision:", round(
        precision_score(y_val, predictions), 3
    ))

    print("Recall:", round(
        recall_score(y_val, predictions), 3
    ))

    print("F1 Score:", round(
        f1_score(y_val, predictions), 3
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(y_val, predictions))

print("\nThreshold comparison completed!")
