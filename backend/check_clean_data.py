import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "stress_unique_records.csv"

df = pd.read_csv(DATA_PATH)

print("Cleaned Dataset Shape:", df.shape)

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStress Level Distribution:")
print(df.iloc[:, -1].value_counts().sort_index())


X = df.iloc[:, :-1]
y = df.iloc[:, -1]

print("\nInput Features:")
print(X.head())

print("\nTarget:")
print(y.head())

print("\nX Shape:", X.shape)
print("y Shape:", y.shape)

from sklearn.model_selection import GroupShuffleSplit

groups = X.astype(str).agg("_".join, axis=1)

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

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

train_groups = set(groups.iloc[train_idx])
test_groups = set(groups.iloc[test_idx])

print("\nCommon groups:", train_groups.intersection(test_groups))

