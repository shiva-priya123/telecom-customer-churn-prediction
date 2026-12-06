
import pandas as pd
from sklearn.model_selection import train_test_split

# Load processed data
X = pd.read_csv("data/processed/X.csv")
y = pd.read_csv("data/processed/y.csv").squeeze()

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display results
print("Training and Testing Split Completed!")

print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("\nTraining Target:", y_train.shape)
print("Testing Target:", y_test.shape)

print("\nChurn Distribution in Training Data:")
print(y_train.value_counts(normalize=True) * 100)

print("\nChurn Distribution in Testing Data:")
print(y_test.value_counts(normalize=True) * 100)
