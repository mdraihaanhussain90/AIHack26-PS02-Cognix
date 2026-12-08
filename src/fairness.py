import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from fairlearn.metrics import (
    MetricFrame,
    selection_rate,
    demographic_parity_difference
)

print("\n========== CREDIT SCORING FAIRNESS ANALYSIS ==========")

# 1. Load processed dataset
df = pd.read_csv("data/processed/credit_data.csv")

# 2. Load protected demographic information
protected = pd.read_csv(
    "data/processed/protected_groups.csv"
)

# 3. Prepare features and target
X = df.drop("TARGET", axis=1)
y = df["TARGET"]

# 4. Recreate train-test split
indices = np.arange(len(df))

train_idx, test_idx = train_test_split(
    indices,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx].reset_index(drop=True)

gender = protected.iloc[test_idx][
    "CODE_GENDER"
].reset_index(drop=True)

# 5. Load trained model
model = joblib.load("models/credit_risk_model.pkl")

# 6. Generate predictions
risk_probabilities = model.predict_proba(X_test)[:, 1]

approval_predictions = (
    risk_probabilities < 0.5
).astype(int)

# 7. Create fairness dataset
fairness_data = pd.DataFrame({
    "Gender": gender,
    "Approved": approval_predictions
})

print("\n========== GROUP DISTRIBUTION ==========")

print(fairness_data["Gender"].value_counts())

# 8. Exclude XNA because it has only two applicants
# This analysis compares the F and M groups.

fairness_data = fairness_data[
    fairness_data["Gender"].isin(["F", "M"])
].copy()

print("\n========== APPROVAL RATES ==========")

approval_rates = (
    fairness_data.groupby("Gender")["Approved"].mean() * 100
)

print(approval_rates.round(2))

# 9. Calculate Female-Male approval gap
approval_gap = abs(
    approval_rates["F"] - approval_rates["M"]
)

print("\nFemale Approval Rate:", round(approval_rates["F"], 2), "%")
print("Male Approval Rate:", round(approval_rates["M"], 2), "%")

print("Approval Rate Gap:", round(approval_gap, 2), "%")

# 10. Fairlearn evaluation
metric_frame = MetricFrame(
    metrics=selection_rate,
    y_true=y_test[fairness_data.index],
    y_pred=fairness_data["Approved"].values,
    sensitive_features=fairness_data["Gender"]
)

print("\n========== FAIRLEARN RESULTS ==========")

print(
    "Selection Rate by Gender:"
)

print((metric_frame.by_group * 100).round(2))

dp_difference = demographic_parity_difference(
    y_true=y_test[fairness_data.index],
    y_pred=fairness_data["Approved"].values,
    sensitive_features=fairness_data["Gender"]
)

print(
    "\nDemographic Parity Difference:",
    round(dp_difference, 4)
)

# 11. Final result
print("\n========== FAIRNESS SUCCESS METRIC ==========")

print("Approval Rate Gap:", round(approval_gap, 2), "%")
print("Target: Less than 10%")

if approval_gap < 10:
    print("FAIRNESS TARGET ACHIEVED!")
else:
    print("FAIRNESS TARGET NOT ACHIEVED.")

print("\nNote: XNA excluded due to very small sample size.")

print("\n========== FAIRNESS ANALYSIS COMPLETED ==========")