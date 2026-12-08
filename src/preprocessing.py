import pandas as pd
import numpy as np
import os

print("\n========== CREDIT DATA PREPROCESSING ==========")

# 1. Load original dataset
df = pd.read_csv("data/raw/application_train.csv")

print("Original Dataset Shape:", df.shape)

# 2. Preserve demographic information separately
protected_groups = df[["CODE_GENDER"]].copy()

protected_groups["CODE_GENDER"] = (
    protected_groups["CODE_GENDER"].fillna("XNA")
)

os.makedirs("data/processed", exist_ok=True)

protected_groups.to_csv(
    "data/processed/protected_groups.csv",
    index=False
)

# 3. Remove ID and target
df = df.drop(columns=["SK_ID_CURR"])

X = df.drop(columns=["TARGET", "CODE_GENDER"])
y = df["TARGET"]

# 4. Identify numerical and categorical columns
numeric_cols = X.select_dtypes(include=np.number).columns

categorical_cols = X.select_dtypes(
    exclude=np.number
).columns

# 5. Handle missing numerical values
for col in numeric_cols:
    X[col] = X[col].fillna(X[col].median())

# 6. Handle missing categorical values
for col in categorical_cols:
    mode = X[col].mode()

    if not mode.empty:
        X[col] = X[col].fillna(mode[0])
    else:
        X[col] = X[col].fillna("Unknown")

# 7. One-hot encoding
X = pd.get_dummies(
    X,
    drop_first=True,
    dtype=int
)

# 8. Add target
processed_df = X.copy()
processed_df["TARGET"] = y

# 9. Save processed dataset
processed_df.to_csv(
    "data/processed/credit_data.csv",
    index=False
)

# 10. Display results
print("\n========== PREPROCESSING RESULTS ==========")

print("Original Features:", df.shape[1] - 2)
print("Processed Features:", X.shape[1])

print("Final Dataset Shape:", processed_df.shape)

print(
    "Missing Values:",
    processed_df.isnull().sum().sum()
)

print(
    "\nGender information saved separately:",
    "data/processed/protected_groups.csv"
)

print("\nPreprocessing Completed Successfully!")