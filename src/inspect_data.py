
import pandas as pd
import os

file_path = "data/raw/application_train.csv"

if not os.path.exists(file_path):
    print("ERROR: Dataset not found!")
    exit()

print("Loading Home Credit dataset...")

df = pd.read_csv(file_path)

print("\n========== DATASET SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

print("\n========== TARGET DISTRIBUTION ==========")
print(df["TARGET"].value_counts())

print("\n========== TARGET PERCENTAGE ==========")
print(df["TARGET"].value_counts(normalize=True) * 100)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum().sort_values(ascending=False).head(20))

print("\n========== DATA TYPES ==========")
print(df.dtypes.value_counts())

print("\nDataset inspection completed!")
