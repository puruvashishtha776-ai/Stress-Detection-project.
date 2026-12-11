
import pandas as pd
from pathlib import Path

# Get the project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Build the dataset path
DATA_PATH = BASE_DIR / "dataset" / "Student Stress Factors (2).csv"

# Load dataset
df = pd.read_csv(DATA_PATH)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())


# Check stress level distribution

target = df.columns[-1]

print("\nStress Level Distribution:")
print(df[target].value_counts().sort_index())

print("\nStress Level Percentages:")
print(df[target].value_counts(normalize=True).sort_index() * 100)

# Check duplicate records
print("\nDuplicate Rows:")
print(df.duplicated().sum())



# Investigate duplicate records

print("\nTotal records:", len(df))
print("Unique complete records:", len(df.drop_duplicates()))

# Check duplicates based only on input features
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

print("\nUnique input combinations:", len(X.drop_duplicates()))

# Check whether identical inputs have different stress labels
check = df.groupby(list(X.columns))[y.name].nunique()

print("\nInput combinations with conflicting stress labels:")
print((check > 1).sum())

# Show the most frequently repeated records
print("\nMost repeated records:")
print(df.value_counts().head(10))


# Find input combinations having different stress labels

features = df.columns[:-1].tolist()
target = df.columns[-1]

grouped = df.groupby(features)[target]

conflicts = grouped.nunique()
conflicts = conflicts[conflicts > 1]

print("\nConflicting input combinations:")
print(conflicts)

print("\nDetailed conflicting records:")

for inputs in conflicts.index:
    mask = (df[features] == pd.Series(
        inputs, index=features
    )).all(axis=1)

    print("\nInput values:")
    print(inputs)

    print("Stress label counts:")
    print(df.loc[mask, target].value_counts().sort_index())


# Check frequency of complete records

record_frequency = df.value_counts()

print("\nHow many times are records repeated?")
print(record_frequency.value_counts().sort_index())

print("\nMinimum repetition:", record_frequency.min())
print("Maximum repetition:", record_frequency.max())


# Remove exact duplicate rows

df_clean = df.drop_duplicates().reset_index(drop=True)

print("\nOriginal dataset:", len(df))
print("After removing exact duplicates:", len(df_clean))

# Save cleaned dataset
OUTPUT_PATH = BASE_DIR / "dataset" / "stress_unique_records.csv"

df_clean.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved successfully!")
print("File:", OUTPUT_PATH)
