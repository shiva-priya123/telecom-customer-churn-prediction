
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Step 1: Load data
X = pd.read_csv("data/processed/X.csv")
y = pd.read_csv("data/processed/y.csv").squeeze()

# Step 2: Split data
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

# Step 3: Train Logistic Regression
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=3000,
        random_state=42
    ))
])

model.fit(X_train, y_train)

# Step 4: Extract model coefficients
coefficients = model.named_steps["classifier"].coef_[0]

# Step 5: Create feature importance table
importance = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": coefficients,
    "Importance": abs(coefficients)
})

# Step 6: Sort by importance
importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 CUSTOMER CHURN FEATURES")

print(importance.head(15).to_string(index=False))

# Step 7: Save results
importance.to_csv(
    "data/processed/feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully!")
