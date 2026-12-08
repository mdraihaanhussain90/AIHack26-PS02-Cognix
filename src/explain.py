import pandas as pd
import numpy as np
import joblib
import shap
import os
import matplotlib.pyplot as plt

print("\n========== SHAP EXPLAINABLE AI ==========")

# 1. Load dataset
print("\nLoading dataset...")

df = pd.read_csv("data/processed/credit_data.csv")

X = df.drop("TARGET", axis=1)
y = df["TARGET"]

# 2. Load trained model
print("Loading trained model...")

model = joblib.load("models/credit_risk_model.pkl")

# 3. Select sample records
X_background = X.sample(
    n=min(100, len(X)),
    random_state=42
)

X_explain = X.sample(
    n=min(200, len(X)),
    random_state=21
)

# 4. Handle Logistic Regression Pipeline
if hasattr(model, "named_steps"):

    print("Detected model pipeline.")

    scaler = model.named_steps["scaler"]
    estimator = model.named_steps["model"]

    background_transformed = scaler.transform(X_background)
    explain_transformed = scaler.transform(X_explain)

    print("\nCalculating SHAP values...")

    explainer = shap.LinearExplainer(
        estimator,
        background_transformed
    )

    shap_values = explainer(explain_transformed)

    feature_names = X.columns

else:

    print("Detected standalone model.")

    print("\nCalculating SHAP values...")

    explainer = shap.Explainer(
        model,
        X_background
    )

    shap_values = explainer(X_explain)

    feature_names = X.columns

# 5. Save output directory
os.makedirs("results", exist_ok=True)

# 6. Global feature importance
print("\n========== TOP 15 IMPORTANT FEATURES ==========")

values = shap_values.values

# Handle binary classification output
if values.ndim == 3:
    values = values[:, :, 1]

importance = np.abs(values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print(importance_df.head(15).to_string(index=False))

importance_df.to_csv(
    "results/shap_feature_importance.csv",
    index=False
)

# 7. SHAP bar plot
print("\nGenerating SHAP feature importance plot...")

plt.figure()

shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.tight_layout()

plt.savefig(
    "results/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 8. SHAP beeswarm plot
print("Generating SHAP summary plot...")

plt.figure()

shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.tight_layout()

plt.savefig(
    "results/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 9. Individual applicant explanation
print("\n========== INDIVIDUAL APPLICANT EXPLANATION ==========")

applicant = X_explain.iloc[0:1]

probability = model.predict_proba(applicant)[0][1]

print("Predicted Default Risk:", round(probability * 100, 2), "%")

if probability >= 0.5:
    print("Prediction: HIGHER RISK")
else:
    print("Prediction: LOWER RISK")

# 10. Save individual SHAP waterfall plot
print("\nGenerating individual explanation...")

shap.plots.waterfall(
    shap_values[0],
    max_display=15,
    show=False
)

plt.tight_layout()

plt.savefig(
    "results/shap_individual_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n========== SHAP COMPLETED SUCCESSFULLY ==========")

print("Generated Files:")
print("1. results/shap_feature_importance.csv")
print("2. results/shap_feature_importance.png")
print("3. results/shap_summary.png")
print("4. results/shap_individual_explanation.png")