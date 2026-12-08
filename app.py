import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix
)

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="CreditScore AI",
    page_icon="💳",
    layout="wide"
)

# ==========================================
# LOAD DATA AND MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/credit_risk_model.pkl")


@st.cache_data
def load_data():
    df = pd.read_csv("data/processed/credit_data.csv")
    protected = pd.read_csv(
        "data/processed/protected_groups.csv"
    )

    return df, protected


model = load_model()
df, protected = load_data()

X = df.drop("TARGET", axis=1)
y = df["TARGET"]

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("💳 CreditScore AI")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Credit Risk Prediction",
        "Model Performance",
        "Fairness Analysis",
        "SHAP Explainability"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "AI-powered credit risk assessment "
    "with explainability and fairness monitoring."
)

# ==========================================
# DASHBOARD HOME
# ==========================================

if page == "Dashboard":

    st.title("💳 CreditScore AI Dashboard")

    st.write(
        "An intelligent credit scoring system "
        "for evaluating applicant default risk."
    )

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Applicants",
        f"{len(df):,}"
    )

    col2.metric(
        "Total Features",
        X.shape[1]
    )

    col3.metric(
        "Default Cases",
        f"{int(y.sum()):,}"
    )

    col4.metric(
        "Default Rate",
        f"{y.mean() * 100:.2f}%"
    )

    st.markdown("---")

    st.subheader("Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:

        st.write("Target Distribution")

        target_counts = y.value_counts().rename(
            index={
                0: "Non-Default",
                1: "Default"
            }
        )

        st.bar_chart(target_counts)

    with col2:

        st.write("First Five Records")

        st.dataframe(
            df.head(),
            use_container_width=True
        )

    st.success(
        "CreditScore AI system is ready."
    )

# ==========================================
# CREDIT RISK PREDICTION
# ==========================================

elif page == "Credit Risk Prediction":

    st.title("🔍 Credit Risk Prediction")

    st.write(
        "Select an applicant from the dataset "
        "to evaluate their predicted credit risk."
    )

    applicant_number = st.number_input(
        "Applicant Record Number",
        min_value=0,
        max_value=len(X) - 1,
        value=0,
        step=1
    )

    applicant = X.iloc[[int(applicant_number)]]

    st.subheader("Applicant Information")

    st.dataframe(
        applicant.T.rename(
            columns={applicant.index[0]: "Value"}
        ),
        use_container_width=True
    )

    if st.button("Predict Credit Risk"):

        probability = model.predict_proba(
            applicant
        )[0][1]

        risk_percentage = probability * 100

        st.markdown("---")

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        col1.metric(
            "Default Risk Probability",
            f"{risk_percentage:.2f}%"
        )

        if probability >= 0.5:

            col2.error("Higher Predicted Risk")

            st.warning(
                "The model predicts a higher likelihood "
                "of loan default."
            )

        else:

            col2.success("Lower Predicted Risk")

            st.success(
                "The model predicts a lower likelihood "
                "of loan default."
            )

        st.progress(float(probability))

        st.caption(
            "This is an experimental model prediction, "
            "not an actual lending decision."
        )

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    indices = np.arange(len(df))

    _, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    roc = roc_auc_score(
        y_test,
        probabilities
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "ROC-AUC",
        f"{roc:.4f}"
    )

    col3.metric(
        "KS Statistic",
        f"{max(
            probabilities[y_test.values == 0].size,
            probabilities[y_test.values == 1].size
        ) if False else 'See training report'}"
    )

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        predictions
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Non-Default", "Actual Default"],
        columns=["Predicted Non-Default", "Predicted Default"]
    )

    st.dataframe(cm_df)

    st.subheader("ROC-AUC Target")

    if roc >= 0.75:

        st.success(
            "ROC-AUC target of 0.75 achieved."
        )

    else:

        st.warning(
            f"Current ROC-AUC: {roc:.4f}. "
            "Target: 0.7500."
        )

# ==========================================
# FAIRNESS ANALYSIS
# ==========================================

elif page == "Fairness Analysis":

    st.title("⚖️ Fairness Analysis")

    st.write(
        "Comparison of approval rates across "
        "gender groups."
    )

    indices = np.arange(len(df))

    _, test_idx = train_test_split(
        indices,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_test = X.iloc[test_idx]

    probabilities = model.predict_proba(X_test)[:, 1]

    approval_predictions = (
        probabilities < 0.5
    ).astype(int)

    fairness_data = pd.DataFrame({
        "Gender": protected.iloc[test_idx][
            "CODE_GENDER"
        ].values,
        "Approved": approval_predictions
    })

    fairness_data = fairness_data[
        fairness_data["Gender"].isin(["F", "M"])
    ]

    approval_rates = (
        fairness_data.groupby("Gender")[
            "Approved"
        ].mean() * 100
    )

    gap = abs(
        approval_rates["F"] -
        approval_rates["M"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Female Approval Rate",
        f"{approval_rates['F']:.2f}%"
    )

    col2.metric(
        "Male Approval Rate",
        f"{approval_rates['M']:.2f}%"
    )

    col3.metric(
        "Approval Rate Gap",
        f"{gap:.2f}%"
    )

    st.subheader("Approval Rate Comparison")

    st.bar_chart(approval_rates)

    if gap < 10:

        st.success(
            "Approval-rate gap is below 10%."
        )

    else:

        st.warning(
            "Approval-rate gap exceeds the 10% target."
        )

    st.caption(
        "XNA is excluded because its test-set sample "
        "contains too few applicants. Demographic "
        "parity alone does not establish fairness."
    )

# ==========================================
# SHAP EXPLAINABILITY
# ==========================================

elif page == "SHAP Explainability":

    st.title("🧠 Explainable AI - SHAP")

    st.write(
        "Understand which features influence "
        "the credit risk predictions."
    )

    importance_path = (
        "results/shap_feature_importance.csv"
    )

    plot_path = (
        "results/shap_feature_importance.png"
    )

    summary_path = (
        "results/shap_summary.png"
    )

    individual_path = (
        "results/shap_individual_explanation.png"
    )

    if os.path.exists(importance_path):

        importance = pd.read_csv(
            importance_path
        )

        st.subheader("Top 15 Important Features")

        st.dataframe(
            importance.head(15),
            use_container_width=True
        )

        st.bar_chart(
            importance.head(15).set_index("Feature")
        )

    if os.path.exists(plot_path):

        st.subheader("SHAP Feature Importance")

        st.image(
            plot_path,
            use_container_width=True
        )

    if os.path.exists(summary_path):

        st.subheader("SHAP Summary Plot")

        st.image(
            summary_path,
            use_container_width=True
        )

    if os.path.exists(individual_path):

        st.subheader("Individual Applicant Explanation")

        st.image(
            individual_path,
            use_container_width=True
        )

    st.info(
        "The individual SHAP plot currently represents "
        "the sample applicant used when explain.py ran. "
        "It is not automatically updated when selecting "
        "a different applicant in the prediction page."
    )

# ==========================================
# FOOTER
# ==========================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "CreditScore AI | PS02 Credit Scoring Project"
)