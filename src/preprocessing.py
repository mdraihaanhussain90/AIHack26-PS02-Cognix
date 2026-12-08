
import pandas as pd
import numpy as np
import os

print("\n========== CREDIT DATA PREPROCESSING ==========")

# =========================================
# 1. LOAD ORIGINAL DATASET
# =========================================

df = pd.read_csv("data/raw/application_train.csv")

print("Original Dataset Shape:", df.shape)

required_columns = [
    "TARGET",
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "CNT_FAM_MEMBERS",
    "CNT_CHILDREN",
    "NAME_EDUCATION_TYPE",
    "NAME_INCOME_TYPE",
    "CODE_GENDER"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    raise ValueError(f"Missing original columns: {missing}")


# =========================================
# 2. CREATE FEATURE DATAFRAME
# =========================================

data = pd.DataFrame(index=df.index)

# Basic applicant information
data["AGE"] = (-df["DAYS_BIRTH"] / 365.25).round(0)

data["ANNUAL_INCOME"] = df["AMT_INCOME_TOTAL"]

data["LOAN_AMOUNT"] = df["AMT_CREDIT"]

data["MONTHLY_EMI"] = df["AMT_ANNUITY"]

# Employment experience
employment_days = df["DAYS_EMPLOYED"].replace(365243, np.nan)

data["EMPLOYMENT_YEARS"] = -employment_days / 365.25

data["FAMILY_MEMBERS"] = df["CNT_FAM_MEMBERS"]

data["CHILDREN"] = df["CNT_CHILDREN"]


# =========================================
# 3. FINANCIAL FEATURES
# =========================================

data["LOAN_INCOME_RATIO"] = (
    data["LOAN_AMOUNT"] /
    data["ANNUAL_INCOME"].replace(0, np.nan)
)

data["EMI_INCOME_RATIO"] = (
    data["MONTHLY_EMI"] /
    (data["ANNUAL_INCOME"] / 12).replace(0, np.nan)
)

if "AMT_GOODS_PRICE" in df.columns:

    data["GOODS_PRICE"] = df["AMT_GOODS_PRICE"]

    data["GOODS_CREDIT_RATIO"] = (
        data["GOODS_PRICE"] /
        data["LOAN_AMOUNT"].replace(0, np.nan)
    )

if "AMT_ANNUITY" in df.columns:

    data["CREDIT_TERM_MONTHS"] = (
        data["LOAN_AMOUNT"] /
        data["MONTHLY_EMI"].replace(0, np.nan)
    )

data["INCOME_PER_PERSON"] = (
    data["ANNUAL_INCOME"] /
    data["FAMILY_MEMBERS"].replace(0, np.nan)
)


# =========================================
# 4. CREDIT HISTORY / EXTERNAL SCORES
# =========================================

external_score_columns = [
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3"
]

for col in external_score_columns:

    if col in df.columns:
        data[col] = df[col]


# =========================================
# 5. APPLICANT STABILITY FEATURES
# =========================================

# Convert negative day values into years

day_features = {
    "DAYS_REGISTRATION": "REGISTRATION_YEARS",
    "DAYS_ID_PUBLISH": "ID_PUBLISH_YEARS",
    "DAYS_LAST_PHONE_CHANGE": "PHONE_CHANGE_YEARS"
}

for original_col, new_col in day_features.items():

    if original_col in df.columns:

        values = df[original_col].replace(365243, np.nan)

        data[new_col] = -values / 365.25


# =========================================
# 6. REGIONAL FEATURES
# =========================================

regional_features = [
    "REGION_POPULATION_RELATIVE",
    "REGION_RATING_CLIENT",
    "REGION_RATING_CLIENT_W_CITY"
]

for col in regional_features:

    if col in df.columns:
        data[col] = df[col]


# =========================================
# 7. SOCIAL CIRCLE FEATURES
# =========================================

social_features = [
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE",
    "DEF_60_CNT_SOCIAL_CIRCLE"
]

for col in social_features:

    if col in df.columns:
        data[col] = df[col]


# =========================================
# 8. CREDIT BUREAU ENQUIRIES
# =========================================

bureau_features = [
    "AMT_REQ_CREDIT_BUREAU_HOUR",
    "AMT_REQ_CREDIT_BUREAU_DAY",
    "AMT_REQ_CREDIT_BUREAU_WEEK",
    "AMT_REQ_CREDIT_BUREAU_MON",
    "AMT_REQ_CREDIT_BUREAU_QRT",
    "AMT_REQ_CREDIT_BUREAU_YEAR"
]

for col in bureau_features:

    if col in df.columns:
        data[col] = df[col]


# =========================================
# 9. CATEGORICAL FEATURES
# =========================================

categorical_mapping = {
    "NAME_EDUCATION_TYPE": "EDUCATION",
    "NAME_INCOME_TYPE": "EMPLOYMENT_TYPE",
    "OCCUPATION_TYPE": "OCCUPATION_TYPE",
    "ORGANIZATION_TYPE": "ORGANIZATION_TYPE",
    "NAME_CONTRACT_TYPE": "CONTRACT_TYPE",
    "FLAG_OWN_CAR": "OWN_CAR",
    "FLAG_OWN_REALTY": "OWN_REALTY",
    "NAME_FAMILY_STATUS": "FAMILY_STATUS",
    "NAME_HOUSING_TYPE": "HOUSING_TYPE"
}

for original_col, new_col in categorical_mapping.items():

    if original_col in df.columns:

        data[new_col] = (
            df[original_col]
            .fillna("Unknown")
            .astype(str)
        )


# =========================================
# 10. PRESERVE PROTECTED ATTRIBUTES
# =========================================

protected = pd.DataFrame(index=df.index)

protected["GENDER"] = df["CODE_GENDER"].fillna("XNA")

protected["AGE_GROUP"] = pd.cut(
    data["AGE"],
    bins=[0, 25, 35, 45, 55, 100],
    labels=["18-25", "26-35", "36-45", "46-55", "55+"]
).astype(str)


# =========================================
# 11. ADD TARGET
# =========================================

data["TARGET"] = df["TARGET"].values


# =========================================
# 12. CHECK DATA
# =========================================

# Replace infinite values with missing values.
data = data.replace([np.inf, -np.inf], np.nan)

# Remove rows with missing target, if any.
data = data.dropna(subset=["TARGET"])

protected = protected.loc[data.index]


# =========================================
# 13. SAVE PROCESSED DATA
# =========================================

os.makedirs("data/processed", exist_ok=True)

data.to_csv(
    "data/processed/credit_data.csv",
    index=False
)

protected.to_csv(
    "data/processed/protected_groups.csv",
    index=False
)


# =========================================
# 14. DISPLAY RESULTS
# =========================================

print("\n========== PREPROCESSING RESULTS ==========")

print("Processed Dataset Shape:", data.shape)

print("\nTotal Model Input Features:", len(data.columns) - 1)

print("\nNumeric Features:")

print(
    data.drop(columns=["TARGET"])
    .select_dtypes(include=np.number)
    .columns.tolist()
)

print("\nCategorical Features:")

print(
    data.drop(columns=["TARGET"])
    .select_dtypes(include=["object"])
    .columns.tolist()
)

print("\nTarget Distribution:")

print(data["TARGET"].value_counts())

print("\nMissing Values:")

print(data.isnull().sum())

print("\nProtected Information Saved Separately:")
print("Gender and age groups")

print("\nSaved:")
print("data/processed/credit_data.csv")
print("data/processed/protected_groups.csv")

print("\n========== PREPROCESSING COMPLETED ==========")
