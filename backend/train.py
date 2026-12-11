
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "stress_unique_records.csv"
MODEL_PATH = BASE_DIR / "models" / "stress_model.pkl"

# Load dataset
df = pd.read_csv(DATA_PATH)

X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Keep identical input combinations in the same group
groups = X.astype(str).agg("_".join, axis=1)

# Split data into training and testing sets
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(splitter.split(X, y, groups))

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]
y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_groups = groups.iloc[train_idx]

# Define models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=4,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=4,
        random_state=42
    )
}

# Group-aware cross-validation
cv = GroupKFold(n_splits=5)

best_model = None
best_model_name = None
best_cv_accuracy = -1

print("\nMODEL COMPARISON USING 5-FOLD GROUP CROSS-VALIDATION")

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        groups=train_groups,
        scoring="accuracy"
    )

    mean_accuracy = scores.mean()

    print(f"\n{name}")
    print("Fold accuracies:", scores)
    print(f"Mean CV accuracy: {mean_accuracy:.4f}")
    print(f"Standard deviation: {scores.std():.4f}")

    if mean_accuracy > best_cv_accuracy:
        best_cv_accuracy = mean_accuracy
        best_model = model
        best_model_name = name

# Train selected model on the complete training set
best_model.fit(X_train, y_train)

# Evaluate on the untouched test set
predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, predictions)

print("\nFINAL MODEL:", best_model_name)
print(f"Mean CV Accuracy: {best_cv_accuracy:.4f}")
print(f"Final Test Accuracy: {test_accuracy:.4f}")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        labels=[1, 2, 3, 4, 5],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=[1, 2, 3, 4, 5]))

# Save selected model
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(best_model, MODEL_PATH)

print(f"\nModel saved successfully: {MODEL_PATH}")
