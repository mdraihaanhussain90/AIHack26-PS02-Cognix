# Explainable Credit Scoring for First-Time Borrowers

An AI-powered credit risk assessment system that predicts the probability of loan default, classifies applicants into risk categories, and explains credit decisions using Explainable AI (SHAP).

## Project Overview

Traditional credit scoring systems often depend heavily on historical credit records. This can make credit assessment difficult for individuals with limited or no credit history.

This project explores an explainable machine learning approach to credit risk assessment. It analyzes applicant information, estimates the probability of default, provides risk classifications, and generates explanations to make model predictions easier to understand.

## Key Features

- **Credit Risk Prediction:** Predicts the probability of loan default using machine learning.
- **Risk Classification:** Classifies applicants into Low, Medium, and High risk categories.
- **Explainable AI:** Uses SHAP-based explanations to identify factors influencing predictions.
- **What-if Simulator:** Allows users to modify income, loan amount, and monthly EMI to explore changes in predicted risk.
- **Fairness Audit:** Examines model performance and outcomes across demographic groups.
- **Decision Report:** Generates applicant-specific credit assessment reports.
- **Model Performance Dashboard:** Displays evaluation metrics and model comparison results.
- **Model Card:** Documents model information, intended use, and limitations.
- **CPU Execution:** Designed to run locally without requiring a GPU.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Fairness Analysis | Fairlearn |
| Data Visualization | Matplotlib, Seaborn |
| Web Application | Streamlit |
| Model Persistence | Joblib |

## Machine Learning Models

The project compares multiple machine learning algorithms:

1. Logistic Regression
2. Random Forest
3. Extra Trees
4. Hist Gradient Boosting

The best-performing model is selected based on validation ROC-AUC and subsequently calibrated.

## Dataset

**Dataset:** Home Credit Default Risk

The project uses the Home Credit Default Risk dataset for model development and evaluation.

Dataset source:

https://www.kaggle.com/competitions/home-credit-default-risk/data

The original dataset is preprocessed to create applicant-friendly features, including:

- Age
- Annual Income
- Loan Amount
- Monthly EMI
- Employment Years
- Loan-to-Income Ratio
- EMI-to-Income Ratio
- Education
- Employment Type
- Occupation Type
- Housing Type

Protected demographic attributes are stored separately for fairness analysis.

**Note:** The dataset is not specifically collected from first-time borrowers in India. The project is a prototype demonstrating explainable credit risk assessment.

## Project Structure

```text
PS02-Credit-Scoring/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── credit_risk_model.pkl
│
├── notebooks/
│   └── data_analysis.ipynb
│
├── results/
│   ├── calibration_curve.png
│   ├── model_comparison.csv
│   ├── model_metrics.json
│   ├── shap_feature_importance.csv
│   ├── shap_feature_importance.png
│   ├── shap_individual_explanation.png
│   ├── shap_summary.png
│   ├── test_inputs.csv
│   ├── test_predictions.csv
│   └── test_targets.csv
│
└── src/
    ├── diagnose.py
    ├── explain.py
    ├── fairness.py
    ├── inspect_data.py
    ├── preprocessing.py
    ├── train.py
    └── tune_model.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/mdraihaanhussain90/AIHack26-PS02-Cognix.git
```

```bash
cd AIHack26-PS02-Cognix
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the Home Credit Default Risk dataset from Kaggle.

Place `application_train.csv` inside:

```text
data/raw/application_train.csv
```

### 5. Run preprocessing

```bash
python src/preprocessing.py
```

This generates the processed dataset and protected demographic groups.

### 6. Train the model

```bash
python src/train.py
```

This trains and evaluates the machine learning models, selects the best model, and saves the trained model and evaluation results.

### 7. Launch the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## Model Performance

The following results were obtained on the held-out test dataset using the selected Hist Gradient Boosting model.

| Evaluation Metric | Test Result |
|---|---:|
| Accuracy | 91.96% |
| ROC-AUC | 0.7623 |
| KS Statistic | 0.3896 |
| Brier Score | 0.0675 |
| Log Loss | 0.2449 |

The model achieved the target ROC-AUC of 0.75.

**Important:** Accuracy alone does not represent default detection performance. At the default 0.50 classification threshold, the model has low recall for the default class. Threshold selection and further validation are necessary before practical lending use.

## Explainable AI

SHAP (SHapley Additive exPlanations) is used to interpret model predictions.

The application provides explanations to help users understand:

- Which applicant features influence the prediction.
- Which factors increase estimated default risk.
- Which factors decrease estimated default risk.
- How individual applicant characteristics contribute to the model output.

## Fairness and Responsible AI

The project includes fairness analysis across demographic groups.

Its objectives include:

- Examining differences in model outcomes.
- Comparing group-level prediction performance.
- Identifying potential demographic disparities.
- Encouraging transparent and responsible credit assessment.

Fairness metrics are diagnostic tools and do not independently establish that a model is fair.

## Limitations

- The model is trained using the Home Credit Default Risk dataset.
- The dataset does not specifically represent Indian first-time borrowers.
- Predictions depend on the quality and distribution of training data.
- A high ROC-AUC does not guarantee good default detection at a particular decision threshold.
- SHAP explanations describe model behavior and do not establish causation.
- The application is a research and demonstration prototype, not a production-ready lending decision system.

## Future Scope

- Train and validate using datasets representative of first-time borrowers.
- Improve default detection and classification thresholds.
- Expand fairness evaluation.
- Integrate additional explainability techniques.
- Explore real-time credit assessment and secure deployment.

## Project Objective

To demonstrate how machine learning, Explainable AI, and fairness analysis can contribute to more transparent and understandable credit risk assessment, particularly for individuals with limited traditional credit history.

---

**Project:** Explainable Credit Scoring for First-Time Borrowers  
**Problem Statement:** PS-02 – Credit Scoring  
**Repository:** AIHack26-PS02-Cognix

*Developed as an AI/ML project prototype.*
