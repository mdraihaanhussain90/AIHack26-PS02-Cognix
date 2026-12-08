
import pandas as pd
import joblib

print("\n========== MODEL DIAGNOSTICS ==========\n")

# Load processed training data and model
data = pd.read_csv("data/processed/credit_data.csv")
model = joblib.load("models/credit_risk_model.pkl")

# 1. Check target distribution
print("1. TARGET DISTRIBUTION")

print(data["TARGET"].value_counts())
print("\nDefault percentage:")
print(data["TARGET"].mean() * 100, "%")

# 2. Check training feature ranges
features = [
    "AGE",
    "ANNUAL_INCOME",
    "LOAN_AMOUNT",
    "MONTHLY_EMI",
    "EMPLOYMENT_YEARS",
    "FAMILY_MEMBERS",
    "CHILDREN",
    "LOAN_INCOME_RATIO",
    "EMI_INCOME_RATIO"
]

print("\n2. TRAINING DATA RANGES")

print(data[features].describe().round(2).to_string())

# 3. Check categorical values
print("\n3. CATEGORICAL VALUES")

for column in ["EDUCATION", "EMPLOYMENT_TYPE"]:
    print(f"\n{column}:")
    print(data[column].value_counts().head(15))

# 4. Check model classes
print("\n4. MODEL CLASSES")

classifier = model.named_steps["classifier"]

print("Classes:", classifier.classes_)

# 5. Test the three sample applicants
samples = pd.DataFrame([
    {
        "AGE": 35,
        "ANNUAL_INCOME": 1200000,
        "LOAN_AMOUNT": 200000,
        "MONTHLY_EMI": 5000,
        "EMPLOYMENT_YEARS": 10,
        "FAMILY_MEMBERS": 3,
        "CHILDREN": 1,
        "LOAN_INCOME_RATIO": 200000 / 1200000,
        "EMI_INCOME_RATIO": 5000 / (1200000 / 12),
        "EDUCATION": "Higher education",
        "EMPLOYMENT_TYPE": "Working"
    },
    {
        "AGE": 28,
        "ANNUAL_INCOME": 500000,
        "LOAN_AMOUNT": 300000,
        "MONTHLY_EMI": 12000,
        "EMPLOYMENT_YEARS": 3,
        "FAMILY_MEMBERS": 4,
        "CHILDREN": 2,
        "LOAN_INCOME_RATIO": 300000 / 500000,
        "EMI_INCOME_RATIO": 12000 / (500000 / 12),
        "EDUCATION": "Secondary / secondary special",
        "EMPLOYMENT_TYPE": "Commercial associate"
    },
    {
        "AGE": 22,
        "ANNUAL_INCOME": 180000,
        "LOAN_AMOUNT": 500000,
        "MONTHLY_EMI": 15000,
        "EMPLOYMENT_YEARS": 0,
        "FAMILY_MEMBERS": 5,
        "CHILDREN": 0,
        "LOAN_INCOME_RATIO": 500000 / 180000,
        "EMI_INCOME_RATIO": 15000 / (180000 / 12),
        "EDUCATION": "Incomplete higher",
        "EMPLOYMENT_TYPE": "Student"
    }
])

print("\n5. SAMPLE PREDICTIONS")

probabilities = model.predict_proba(samples)

for i, probability in enumerate(probabilities):

    default_index = list(classifier.classes_).index(1)

    pd_probability = probability[default_index]

    print(
        f"Sample {i + 1}: "
        f"{pd_probability * 100:.2f}% default probability"
    )

print("\n========== DIAGNOSTICS COMPLETED ==========")
