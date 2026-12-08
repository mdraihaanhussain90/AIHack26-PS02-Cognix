import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# 1. PAGE CONFIGURATION AND PATHS
# ============================================================

st.set_page_config(
    page_title="CreditScore AI",
    page_icon="🏦",
    layout="wide",
)


# ============================================================
# PREMIUM FINTECH VISUAL THEME
# ============================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: #0B1120;
    color: #E5EAF5;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Main headings */
h1 {
    color: #F8FAFC !important;
    font-weight: 800 !important;
    letter-spacing: -1px;
}

h2, h3 {
    color: #E2E8F0 !important;
    font-weight: 700 !important;
}

/* Paragraphs and captions */
p, label, .stMarkdown {
    color: #CBD5E1;
}

[data-testid="stCaptionContainer"] {
    color: #94A3B8;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111B2E;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] h1 {
    color: #60A5FA !important;
}

/* Sidebar navigation */
[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 8px;
}

[data-testid="stSidebar"] [role="radio"] {
    background: #17243A;
    padding: 12px 14px;
    border-radius: 10px;
    border: 1px solid transparent;
}

[data-testid="stSidebar"] [role="radio"]:hover {
    background: #203653;
    border-color: #3B82F6;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #17243A, #111C30);
    border: 1px solid #293B55;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0 5px 18px rgba(0,0,0,0.18);
}

[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
    font-size: 14px !important;
}

[data-testid="stMetricValue"] {
    color: #60A5FA !important;
    font-weight: 800 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(100deg, #2563EB, #0EA5E9);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(100deg, #1D4ED8, #0284C7);
    border: none;
    transform: translateY(-2px);
    box-shadow: 0 5px 15px rgba(37,99,235,0.25);
}

/* Input fields */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"] {
    background: #17243A !important;
    color: #F8FAFC !important;
    border-radius: 9px !important;
}

/* Forms and bordered containers */
[data-testid="stForm"],
[data-testid="stExpander"] {
    background: #111C30;
    border: 1px solid #293B55;
    border-radius: 14px;
    padding: 15px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #293B55;
    border-radius: 12px;
    overflow: hidden;
}

/* Progress bar */
.stProgress > div > div > div {
    background: linear-gradient(90deg, #2563EB, #22D3EE);
}

/* Dividers */
hr {
    border-color: #293B55 !important;
}

/* Alerts */
[data-testid="stAlert"] {
    border-radius: 12px;
}

/* Charts */
[data-testid="stImage"] img {
    border-radius: 12px;
}

/* Footer */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)
 

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "credit_risk_model.pkl"
METRICS_PATH = BASE_DIR / "results" / "model_metrics.json"
DATA_PATH = BASE_DIR / "data" / "processed" / "credit_data.csv"
PROTECTED_PATH = BASE_DIR / "data" / "processed" / "protected_groups.csv"
RESULTS_DIR = BASE_DIR / "results"

# ============================================================
# 2. LOAD MODEL, METRICS AND FEATURE METADATA
# ============================================================

@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)


@st.cache_data
def load_metrics(path, modified_time):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_training_data(path, modified_time):
    return pd.read_csv(path)


if not MODEL_PATH.exists():
    st.error(f"Trained model not found: {MODEL_PATH}")
    st.info("Run this from the project root first: python src\\train.py")
    st.stop()

try:
    model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.stop()

metrics = {}
if METRICS_PATH.exists():
    try:
        metrics = load_metrics(str(METRICS_PATH), METRICS_PATH.stat().st_mtime)
    except Exception as exc:
        st.warning(f"Could not read model_metrics.json: {exc}")

if not hasattr(model, "feature_names_in_"):
    st.error(
        "The saved model does not expose feature_names_in_. "
        "Please check that src/train.py saved the complete preprocessing pipeline."
    )
    st.stop()

FEATURES = list(model.feature_names_in_)
if "TARGET" in FEATURES:
    FEATURES.remove("TARGET")

training_data = None
if DATA_PATH.exists():
    try:
        training_data = load_training_data(
            str(DATA_PATH), DATA_PATH.stat().st_mtime
        )
        missing = [c for c in FEATURES if c not in training_data.columns]
        if missing:
            st.error(f"Training data is missing model features: {missing}")
            st.stop()
    except Exception as exc:
        st.error(f"Could not load processed training data: {exc}")
        st.stop()
else:
    st.error(f"Processed training data not found: {DATA_PATH}")
    st.info(
        "The app uses this file to populate all 41 inputs with valid "
        "training categories and sensible numeric defaults."
    )
    st.stop()

# Identify categorical and numeric fields from the actual processed dataset.
CATEGORICAL_FEATURES = [
    c for c in FEATURES
    if (
        pd.api.types.is_object_dtype(training_data[c])
        or pd.api.types.is_string_dtype(training_data[c])
        or isinstance(training_data[c].dtype, pd.CategoricalDtype)
    )
]
NUMERIC_FEATURES = [c for c in FEATURES if c not in CATEGORICAL_FEATURES]

# Keep model feature order exactly as it was during training.
training_data = training_data[FEATURES].copy()

# ============================================================
# 3. SESSION STATE
# ============================================================

if "applicant" not in st.session_state:
    st.session_state.applicant = None

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "baseline_applicant" not in st.session_state:
    st.session_state.baseline_applicant = None

# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def metric_value(key, percentage=False, decimals=4):
    value = metrics.get(key)
    if value is None:
        return "N/A"
    try:
        value = float(value)
        return f"{value:.2%}" if percentage else f"{value:.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def classify_risk(pd_probability):
    """Illustrative PD bands; not validated lending cutoffs."""
    if pd_probability < 0.20:
        return "Low Risk", "A"
    if pd_probability < 0.40:
        return "Medium Risk", "B"
    return "High Risk", "C"


def predict_pd(applicant_frame):
    """Return calibrated class-1 probability from the complete pipeline."""
    probability = float(model.predict_proba(applicant_frame[FEATURES])[0, 1])
    return float(np.clip(probability, 0.0, 1.0))


def numeric_default(column):
    values = pd.to_numeric(training_data[column], errors="coerce").dropna()
    if values.empty:
        return 0.0
    value = float(values.median())
    if pd.api.types.is_integer_dtype(training_data[column]):
        return int(round(value))
    return value


def category_options(column):
    values = training_data[column].dropna().astype(str).unique().tolist()
    values = sorted(values)
    return values if values else ["Unknown"]


def pretty_name(name):
    replacements = {
        "AGE": "Age",
        "ANNUAL_INCOME": "Annual income",
        "LOAN_AMOUNT": "Loan amount",
        "MONTHLY_EMI": "Monthly EMI",
        "EMPLOYMENT_YEARS": "Employment experience (years)",
        "FAMILY_MEMBERS": "Family members",
        "CHILDREN": "Number of children",
        "LOAN_INCOME_RATIO": "Loan-to-income ratio",
        "EMI_INCOME_RATIO": "EMI-to-monthly-income ratio",
        "GOODS_PRICE": "Goods price",
        "GOODS_CREDIT_RATIO": "Goods-to-credit ratio",
        "CREDIT_TERM_MONTHS": "Credit term (months)",
        "INCOME_PER_PERSON": "Income per person",
        "EXT_SOURCE_1": "External source 1 score",
        "EXT_SOURCE_2": "External source 2 score",
        "EXT_SOURCE_3": "External source 3 score",
        "REGISTRATION_YEARS": "Registration duration (years)",
        "ID_PUBLISH_YEARS": "ID publication duration (years)",
        "PHONE_CHANGE_YEARS": "Years since phone change",
        "REGION_POPULATION_RELATIVE": "Relative regional population",
        "REGION_RATING_CLIENT": "Region rating",
        "REGION_RATING_CLIENT_W_CITY": "Region rating (city)",
        "OBS_30_CNT_SOCIAL_CIRCLE": "Social-circle observations (30 days)",
        "DEF_30_CNT_SOCIAL_CIRCLE": "Social-circle defaults (30 days)",
        "OBS_60_CNT_SOCIAL_CIRCLE": "Social-circle observations (60 days)",
        "DEF_60_CNT_SOCIAL_CIRCLE": "Social-circle defaults (60 days)",
        "AMT_REQ_CREDIT_BUREAU_HOUR": "Credit bureau enquiries (hour)",
        "AMT_REQ_CREDIT_BUREAU_DAY": "Credit bureau enquiries (day)",
        "AMT_REQ_CREDIT_BUREAU_WEEK": "Credit bureau enquiries (week)",
        "AMT_REQ_CREDIT_BUREAU_MON": "Credit bureau enquiries (month)",
        "AMT_REQ_CREDIT_BUREAU_QRT": "Credit bureau enquiries (quarter)",
        "AMT_REQ_CREDIT_BUREAU_YEAR": "Credit bureau enquiries (year)",
        "EDUCATION": "Education",
        "EMPLOYMENT_TYPE": "Employment type",
        "OCCUPATION_TYPE": "Occupation type",
        "ORGANIZATION_TYPE": "Organization type",
        "CONTRACT_TYPE": "Contract type",
        "OWN_CAR": "Owns a car",
        "OWN_REALTY": "Owns property",
        "FAMILY_STATUS": "Family status",
        "HOUSING_TYPE": "Housing type",
    }
    return replacements.get(name, name.replace("_", " ").title())


def create_input_form():
    """Render every feature expected by the trained model."""
    applicant = {}

    with st.form("complete_applicant_form"):
        st.caption(
            f"The trained model expects {len(FEATURES)} input features: "
            f"{len(NUMERIC_FEATURES)} numeric and "
            f"{len(CATEGORICAL_FEATURES)} categorical."
        )

        st.subheader("Numeric and financial information")
        st.caption(
            "Defaults are training-data medians. Replace them with the "
            "applicant's actual values. Monetary values use dataset units, "
            "not verified Indian rupees."
        )

        numeric_cols = st.columns(2)
        for index, feature in enumerate(NUMERIC_FEATURES):
            with numeric_cols[index % 2]:
                default = numeric_default(feature)
                if isinstance(default, int):
                    value = st.number_input(
                        pretty_name(feature),
                        value=int(default),
                        step=1,
                        key=f"numeric_{feature}",
                    )
                else:
                    value = st.number_input(
                        pretty_name(feature),
                        value=float(default),
                        step=0.1,
                        format="%.4f",
                        key=f"numeric_{feature}",
                    )
                applicant[feature] = value

        st.markdown("---")
        st.subheader("Categorical information")
        categorical_cols = st.columns(2)
        for index, feature in enumerate(CATEGORICAL_FEATURES):
            options = category_options(feature)
            default_series = training_data[feature].dropna().astype(str)
            mode = (
                default_series.mode().iloc[0]
                if not default_series.mode().empty
                else options[0]
            )
            selected_index = options.index(mode) if mode in options else 0

            with categorical_cols[index % 2]:
                applicant[feature] = st.selectbox(
                    pretty_name(feature),
                    options,
                    index=selected_index,
                    key=f"category_{feature}",
                )

        st.markdown("---")
        st.subheader("Fairness audit attribute")
        gender_options = ["Female", "Male", "Other / Not specified"]
        gender = st.selectbox(
            "Gender (not passed to the prediction model)",
            gender_options,
            key="audit_gender",
        )

        submitted = st.form_submit_button(
            "🔍 ASSESS CREDIT RISK",
            use_container_width=True,
        )

    if submitted:
        frame = pd.DataFrame([applicant], columns=FEATURES)
        # Restore the same dtypes expected by the training data.
        for feature in NUMERIC_FEATURES:
            frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
        for feature in CATEGORICAL_FEATURES:
            frame[feature] = frame[feature].astype(str)

        st.session_state.applicant = frame
        st.session_state.baseline_applicant = frame.copy()
        try:
            probability = predict_pd(frame)
            risk, grade = classify_risk(probability)
            st.session_state.prediction = {
                "probability": probability,
                "risk_category": risk,
                "risk_grade": grade,
                "gender": gender,
                "age": frame.iloc[0].get("AGE", None),
                "assessment_date": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                "threshold": 0.50,
            }
            st.success("Assessment completed.")
        except Exception as exc:
            st.session_state.prediction = None
            st.error(f"Prediction failed: {exc}")


def show_assessment_result():
    if st.session_state.prediction is None:
        return

    result = st.session_state.prediction
    st.markdown("---")
    st.header("Assessment result")

    c1, c2, c3 = st.columns(3)
    c1.metric("Estimated Probability of Default", f"{result['probability']:.2%}")
    c2.metric("Risk category", result["risk_category"])
    c3.metric("Risk grade", result["risk_grade"])

    st.progress(result["probability"])
    st.caption(
        "Demonstration bands: Low below 20%; Medium from 20% to below 40%; "
        "High at 40% or above. These thresholds are illustrative, not validated "
        "credit approval rules."
    )
    st.warning(
        "This is an experimental model score, not a loan approval or rejection. "
        "The dataset is not specifically representative of Indian first-time borrowers."
    )


def shap_explanation(applicant_frame):
    """
    Explain the complete model pipeline while giving SHAP a numeric-only
    representation. Categorical values are encoded as category IDs for SHAP,
    then decoded before calling the original sklearn pipeline.
    """
    try:
        import shap
    except ImportError as exc:
        raise RuntimeError(
            "SHAP is not installed. Install it with: pip install shap"
        ) from exc

    # Build stable category mappings from the processed training data.
    category_levels = {}
    category_to_code = {}

    for feature in CATEGORICAL_FEATURES:
        values = training_data[feature].dropna().astype(str)
        mode = values.mode().iloc[0] if not values.empty else "Unknown"
        levels = sorted(set(values.tolist()))
        if mode not in levels:
            levels.append(mode)
        if not levels:
            levels = ["Unknown"]

        category_levels[feature] = levels
        category_to_code[feature] = {
            category: index for index, category in enumerate(levels)
        }

    def encode_frame(frame):
        """Convert mixed-type model inputs into a numeric SHAP matrix."""
        encoded = pd.DataFrame(index=frame.index)

        for feature in FEATURES:
            if feature in CATEGORICAL_FEATURES:
                values = frame[feature].fillna(
                    category_levels[feature][0]
                ).astype(str)
                mapping = category_to_code[feature]
                encoded[feature] = values.map(mapping).fillna(0).astype(float)
            else:
                encoded[feature] = pd.to_numeric(
                    frame[feature], errors="coerce"
                )

        return encoded[FEATURES].to_numpy(dtype=float)

    def decode_and_predict(encoded_rows):
        """Decode categorical IDs and obtain PD from the original pipeline."""
        values = np.asarray(encoded_rows, dtype=float)
        if values.ndim == 1:
            values = values.reshape(1, -1)

        decoded = pd.DataFrame(values, columns=FEATURES)

        for feature in CATEGORICAL_FEATURES:
            levels = category_levels[feature]
            codes = np.rint(
                pd.to_numeric(decoded[feature], errors="coerce")
            ).astype(int)
            codes = np.clip(codes, 0, len(levels) - 1)
            decoded[feature] = [levels[code] for code in codes]

        for feature in NUMERIC_FEATURES:
            decoded[feature] = pd.to_numeric(
                decoded[feature], errors="coerce"
            )

        return model.predict_proba(decoded[FEATURES])[:, 1]

    # A numeric background prevents SHAP from attempting string subtraction.
    background_frame = training_data[FEATURES].sample(
        n=min(20, len(training_data)), random_state=42
    ).copy()
    background_encoded = encode_frame(background_frame)
    applicant_encoded = encode_frame(applicant_frame[FEATURES])

    explainer = shap.Explainer(
        decode_and_predict,
        shap.maskers.Independent(background_encoded),
        algorithm="permutation",
        feature_names=FEATURES,
    )

    explanation = explainer(
        applicant_encoded,
        max_evals=2 * len(FEATURES) + 1,
    )

    values = np.asarray(explanation.values)
    if values.ndim == 2:
        values = values[0]
    values = values.reshape(-1)

    output = pd.DataFrame({
        "Feature": FEATURES,
        "SHAP Value": values,
        "Absolute Impact": np.abs(values),
    }).sort_values("Absolute Impact", ascending=False).head(10)

    output["Feature"] = output["Feature"].map(pretty_name)
    return output


def find_probability_column(frame):
    candidates = [
        "predicted_probability", "probability", "pd",
        "PROBABILITY", "PD", "default_probability",
        "PREDICTED_PROBABILITY",
    ]
    for name in candidates:
        if name in frame.columns:
            return name

    numeric = frame.select_dtypes(include=np.number).columns.tolist()
    if numeric:
        return numeric[-1]
    return None


def fairness_audit(threshold):
    """
    Fairness audit is performed only when exact test-row indices are saved.
    Required optional file: results/test_indices.csv with a row_index column.
    """
    index_path = RESULTS_DIR / "test_indices.csv"
    predictions_path = RESULTS_DIR / "test_predictions.csv"
    targets_path = RESULTS_DIR / "test_targets.csv"

    missing_files = [
        str(path.name)
        for path in [index_path, predictions_path, targets_path, PROTECTED_PATH]
        if not path.exists()
    ]
    if missing_files:
        return None, (
            "Fairness audit is not available yet. Missing files: "
            + ", ".join(missing_files)
            + ". The current training outputs do not preserve the test-row "
              "indices required to align protected groups with test predictions."
        )

    try:
        indices = pd.read_csv(index_path)
        predictions = pd.read_csv(predictions_path)
        targets = pd.read_csv(targets_path)
        protected = pd.read_csv(PROTECTED_PATH)

        index_col = "row_index" if "row_index" in indices.columns else indices.columns[0]
        row_indices = pd.to_numeric(indices[index_col], errors="raise").astype(int)

        prob_col = find_probability_column(predictions)
        if prob_col is None:
            return None, "Could not identify the predicted probability column."

        probability = pd.to_numeric(predictions[prob_col], errors="coerce").to_numpy()
        target_col = "TARGET" if "TARGET" in targets.columns else targets.columns[-1]
        actual = pd.to_numeric(targets[target_col], errors="coerce").to_numpy()

        if len(row_indices) != len(probability) or len(actual) != len(probability):
            return None, "Test indices, predictions and targets have different row counts."

        if row_indices.min() < 0 or row_indices.max() >= len(protected):
            return None, "Saved test indices do not match protected_groups.csv."

        audit = protected.iloc[row_indices.to_numpy()].reset_index(drop=True).copy()
        audit["actual"] = actual
        audit["pd"] = probability
        audit["predicted_default"] = (probability >= threshold).astype(int)
        audit["approved_proxy"] = 1 - audit["predicted_default"]

        group_columns = [
            c for c in ["CODE_GENDER", "AGE_GROUP"]
            if c in audit.columns
        ]
        if not group_columns:
            return None, "No CODE_GENDER or AGE_GROUP columns were found."

        summaries = []
        for group_col in group_columns:
            for group_value, group in audit.groupby(group_col, dropna=False):
                tp = int(((group["predicted_default"] == 1) & (group["actual"] == 1)).sum())
                fn = int(((group["predicted_default"] == 0) & (group["actual"] == 1)).sum())
                fp = int(((group["predicted_default"] == 1) & (group["actual"] == 0)).sum())
                tn = int(((group["predicted_default"] == 0) & (group["actual"] == 0)).sum())

                summaries.append({
                    "Attribute": group_col,
                    "Group": str(group_value),
                    "Applicants": len(group),
                    "Approval proxy rate": group["approved_proxy"].mean(),
                    "Default detection rate (TPR)": tp / (tp + fn) if tp + fn else np.nan,
                    "False positive rate": fp / (fp + tn) if fp + tn else np.nan,
                    "Observed default rate": group["actual"].mean(),
                })

        summary = pd.DataFrame(summaries)
        gaps = {}
        for attribute in group_columns:
            subset = summary[summary["Attribute"] == attribute]
            rates = subset["Approval proxy rate"].dropna()
            gaps[attribute] = float(rates.max() - rates.min()) if len(rates) >= 2 else np.nan

        return (summary, gaps), None
    except Exception as exc:
        return None, f"Could not calculate fairness metrics: {exc}"


# ============================================================
# 5. SIDEBAR
# ============================================================

st.sidebar.title("🏦 CreditScore AI")
st.sidebar.caption("Explainable Credit Scoring System | PS-02")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "New Applicant Assessment",
        "What-if Simulator",
        "Model Performance",
        "Fairness Audit",
        "Decision Report",
        "Model Card",
    ],
)

st.sidebar.markdown("---")
st.sidebar.success("Trained model loaded")
st.sidebar.caption(f"Model inputs: {len(FEATURES)} features")
st.sidebar.caption("Local CPU execution")

# ============================================================
# 6. DASHBOARD
# ============================================================

if page == "Dashboard":
    st.title("🏦 Explainable Credit Scoring System")
    st.subheader("AI-powered experimental credit-risk assessment")

    a, b, c, d = st.columns(4)
    a.metric("ROC-AUC", metric_value("roc_auc"))
    b.metric("Accuracy", metric_value("accuracy", percentage=True))
    c.metric("KS Statistic", metric_value("ks_statistic"))
    d.metric("Brier Score", metric_value("brier_score"))

    st.markdown("---")
    st.subheader("Project capabilities")
    st.write(
        """
        - Probability of Default (PD) estimation
        - Low, Medium and High illustrative risk bands
        - SHAP explanations for individual assessments
        - What-if simulation for income, loan amount and EMI
        - Held-out test performance dashboard
        - Gender and age-group fairness audit when aligned test indices are available
        - Downloadable assessment report
        - Model card and responsible-use limitations
        """
    )

    st.info(
        f"The current model uses {len(FEATURES)} features "
        f"({len(NUMERIC_FEATURES)} numeric and {len(CATEGORICAL_FEATURES)} categorical)."
    )
    st.warning(
        "Research prototype only. It was trained on Home Credit Default Risk data, "
        "not a representative dataset of Indian first-time borrowers. "
        "Do not use it to make real lending decisions."
    )

# ============================================================
# 7. NEW APPLICANT ASSESSMENT
# ============================================================

elif page == "New Applicant Assessment":
    st.title("📝 New Applicant Assessment")
    st.write("Enter applicant information. All model features are collected below.")
    create_input_form()
    show_assessment_result()

    if st.session_state.prediction is not None:
        st.markdown("---")
        st.subheader("Explainable AI — SHAP")
        st.caption(
            "SHAP values explain how input features move the model's estimated "
            "probability relative to the selected background sample. They describe "
            "model behaviour, not causation or proof of creditworthiness."
        )
        if st.button("Generate SHAP explanation", type="primary"):
            with st.spinner("Calculating SHAP values. This may take a little time..."):
                try:
                    explanation = shap_explanation(st.session_state.applicant)
                    st.dataframe(
                        explanation[["Feature", "SHAP Value"]],
                        use_container_width=True,
                        hide_index=True,
                    )
                    st.bar_chart(
                        explanation.set_index("Feature")["SHAP Value"]
                    )
                except Exception as exc:
                    st.error(f"SHAP explanation could not be generated: {exc}")

# ============================================================
# 8. WHAT-IF SIMULATOR
# ============================================================

elif page == "What-if Simulator":
    st.title("🧪 What-if Simulator")
    st.write(
        "Change income, loan amount or EMI and compare the resulting model score "
        "with the saved applicant baseline."
    )

    if st.session_state.applicant is None or st.session_state.prediction is None:
        st.info("Complete a New Applicant Assessment first.")
    else:
        baseline = st.session_state.applicant.copy()
        base_row = baseline.iloc[0]
        st.caption(
            "The simulator updates the three entered values and recalculates "
            "LOAN_INCOME_RATIO and EMI_INCOME_RATIO when those features exist. "
            "It does not recalculate every other engineered feature."
        )

        with st.form("what_if_form"):
            income = st.number_input(
                "Annual income (dataset units)",
                min_value=1.0,
                value=float(base_row["ANNUAL_INCOME"]),
                step=1000.0,
            )
            loan = st.number_input(
                "Loan amount (dataset units)",
                min_value=1.0,
                value=float(base_row["LOAN_AMOUNT"]),
                step=1000.0,
            )
            emi = st.number_input(
                "Monthly EMI (dataset units)",
                min_value=0.0,
                value=float(base_row["MONTHLY_EMI"]),
                step=100.0,
            )
            run_simulation = st.form_submit_button(
                "Run what-if simulation",
                use_container_width=True,
            )

        if run_simulation:
            scenario = baseline.copy()
            scenario.loc[scenario.index[0], "ANNUAL_INCOME"] = income
            scenario.loc[scenario.index[0], "LOAN_AMOUNT"] = loan
            scenario.loc[scenario.index[0], "MONTHLY_EMI"] = emi

            if "LOAN_INCOME_RATIO" in FEATURES:
                scenario.loc[scenario.index[0], "LOAN_INCOME_RATIO"] = loan / income
            if "EMI_INCOME_RATIO" in FEATURES:
                scenario.loc[scenario.index[0], "EMI_INCOME_RATIO"] = emi / (income / 12)

            try:
                baseline_pd = predict_pd(baseline)
                scenario_pd = predict_pd(scenario)
                delta = scenario_pd - baseline_pd

                x, y, z = st.columns(3)
                x.metric("Original PD", f"{baseline_pd:.2%}")
                y.metric("Scenario PD", f"{scenario_pd:.2%}", f"{delta:+.2%}")
                z.metric("Scenario risk band", classify_risk(scenario_pd)[0])

                st.write(
                    "The score increased." if delta > 0
                    else "The score decreased." if delta < 0
                    else "The score did not change."
                )
                st.warning(
                    "This is a model sensitivity demonstration, not a loan offer. "
                    "Only the listed inputs and the two named ratios are changed."
                )
            except Exception as exc:
                st.error(f"Scenario prediction failed: {exc}")

# ============================================================
# 9. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":
    st.title("📈 Model Performance — Held-out Test Set")

    c1, c2, c3 = st.columns(3)
    c1.metric("ROC-AUC", metric_value("roc_auc"))
    c2.metric("Accuracy", metric_value("accuracy", percentage=True))
    c3.metric("KS Statistic", metric_value("ks_statistic"))

    c4, c5, c6 = st.columns(3)
    c4.metric("Brier Score", metric_value("brier_score"))
    c5.metric("Log Loss", metric_value("log_loss"))
    c6.metric("Default Rate", metric_value("default_rate", percentage=True))

    st.markdown("---")
    st.subheader("Model details")
    st.write("**Algorithm:**", metrics.get("model", "See model_metrics.json"))
    st.write("**Calibration:**", metrics.get("calibration_method", "Not recorded"))
    st.write("**Training records:**", metrics.get("training_records", "N/A"))
    st.write("**Testing records:**", metrics.get("testing_records", "N/A"))
    st.write("**Input features:**", len(FEATURES))

    roc_auc = metrics.get("roc_auc")
    if roc_auc is not None:
        if float(roc_auc) >= 0.75:
            st.success("The reported ROC-AUC meets the project's 0.75 target.")
        else:
            st.warning("The reported ROC-AUC is below the project's 0.75 target.")

    calibration_plot = RESULTS_DIR / "calibration_curve.png"
    if calibration_plot.exists():
        st.subheader("Calibration curve")
        st.image(
            str(calibration_plot),
            caption="Predicted probabilities compared with observed default frequencies.",
            use_container_width=True,
        )

    comparison_path = RESULTS_DIR / "model_comparison.csv"
    if comparison_path.exists():
        st.subheader("Model comparison")
        try:
            st.dataframe(pd.read_csv(comparison_path), use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not load model comparison: {exc}")

    st.warning(
        "Accuracy can be misleading for imbalanced credit data. Review default "
        "recall, precision, confusion matrix and threshold behaviour as well as ROC-AUC."
    )

# ============================================================
# 10. FAIRNESS AUDIT
# ============================================================

elif page == "Fairness Audit":
    st.title("⚖️ Fairness Audit")
    st.write(
        "This page compares approval-proxy rates and error rates across available "
        "gender and age groups using held-out test predictions."
    )

    threshold = st.slider(
        "Default prediction threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="A predicted default is counted when estimated PD is at or above this threshold.",
    )

    result, error = fairness_audit(threshold)
    if error:
        st.warning(error)
        st.info(
            "To enable this audit, save the original X_test row indices from "
            "src/train.py to results/test_indices.csv with a column named row_index. "
            "Do not align protected groups by row order after a shuffled split."
        )
    else:
        summary, gaps = result
        st.subheader("Group-level metrics")
        st.dataframe(
            summary.style.format({
                "Approval proxy rate": "{:.2%}",
                "Default detection rate (TPR)": "{:.2%}",
                "False positive rate": "{:.2%}",
                "Observed default rate": "{:.2%}",
            }),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Approval-proxy rate gaps")
        for attribute, gap in gaps.items():
            if np.isnan(gap):
                st.info(f"{attribute}: not enough groups to calculate a gap.")
            else:
                st.metric(f"{attribute} maximum group gap", f"{gap:.2%}")
                if gap < 0.10:
                    st.success(f"{attribute}: below the 10% project reference target.")
                else:
                    st.warning(f"{attribute}: above the 10% project reference target.")

        st.caption(
            "Approval proxy = 1 − predicted-default indicator. This is a simplified "
            "demonstration metric, not a complete legal or statistical fairness assessment. "
            "Group sizes, confidence intervals, equal opportunity, calibration and "
            "intersectional effects should also be reviewed."
        )

# ============================================================
# 11. DECISION REPORT
# ============================================================

elif page == "Decision Report":
    st.title("📄 Applicant Assessment Report")

    if st.session_state.applicant is None or st.session_state.prediction is None:
        st.info("Complete a New Applicant Assessment first.")
    else:
        row = st.session_state.applicant.iloc[0]
        result = st.session_state.prediction
        report_lines = [
            "CREDIT RISK ASSESSMENT REPORT",
            "=" * 48,
            f"Assessment date: {result['assessment_date']}",
            "",
            "APPLICANT INPUTS",
            "-" * 48,
        ]
        for feature in FEATURES:
            report_lines.append(f"{pretty_name(feature)}: {row[feature]}")

        report_lines += [
            "",
            "ASSESSMENT RESULTS",
            "-" * 48,
            f"Estimated Probability of Default: {result['probability']:.2%}",
            f"Risk Category: {result['risk_category']}",
            f"Risk Grade: {result['risk_grade']}",
            "",
            "RISK BANDS (ILLUSTRATIVE)",
            "-" * 48,
            "Low Risk: PD below 20%",
            "Medium Risk: PD from 20% to below 40%",
            "High Risk: PD of 40% or more",
            "",
            "MODEL INFORMATION",
            "-" * 48,
            f"Algorithm: {metrics.get('model', 'Calibrated Hist Gradient Boosting pipeline')}",
            "Dataset: Home Credit Default Risk",
            "Explainability: SHAP (when generated)",
            "Execution: Local CPU",
            "",
            "IMPORTANT LIMITATIONS",
            "-" * 48,
            "This is an experimental educational assessment, not a loan approval or rejection.",
            "The model was trained on historical Home Credit Default Risk data.",
            "The dataset is not specifically representative of Indian first-time borrowers.",
            "The source dataset monetary units have not been verified as Indian rupees.",
            "The estimated probability is not validated for a new population or country.",
            "SHAP explains model behaviour, not causality or correctness.",
            "A real lending use case requires independent validation, governance and compliance review.",
        ]
        report = "\n".join(report_lines)
        st.text_area("Generated report", report, height=500)
        st.download_button(
            "⬇️ Download assessment report",
            data=report,
            file_name="credit_assessment_report.txt",
            mime="text/plain",
            use_container_width=True,
        )

# ============================================================
# 12. MODEL CARD
# ============================================================

elif page == "Model Card":
    st.title("ℹ️ Model Card")

    st.subheader("Model details")
    st.write("**Project:** Explainable Credit Scoring for First-Time Borrowers")
    st.write("**Algorithm:**", metrics.get("model", "Calibrated Hist Gradient Boosting"))
    st.write("**Dataset:** Home Credit Default Risk")
    st.write("**Model inputs:**", len(FEATURES))
    st.write("**Explainability:** SHAP")
    st.write("**Execution:** Local CPU")
    st.write("**Output:** Estimated model probability of default")

    st.markdown("---")
    st.subheader("Risk classification")
    st.write(
        """
        - **Low Risk (A):** PD below 20%
        - **Medium Risk (B):** PD from 20% to below 40%
        - **High Risk (C):** PD of 40% or more
        """
    )
    st.caption("These are illustrative bands and are not validated lending thresholds.")

    st.markdown("---")
    st.subheader("Intended use")
    st.write(
        """
        - Educational demonstration of a credit-risk modelling workflow
        - Experimental PD estimation and risk grouping
        - Demonstration of model explainability using SHAP
        - Model performance and fairness research
        - What-if sensitivity demonstration
        """
    )

    st.markdown("---")
    st.subheader("Features used by the model")
    st.write(f"**Numeric features ({len(NUMERIC_FEATURES)}):**")
    st.write(", ".join(NUMERIC_FEATURES))
    st.write(f"**Categorical features ({len(CATEGORICAL_FEATURES)}):**")
    st.write(", ".join(CATEGORICAL_FEATURES))

    st.markdown("---")
    st.subheader("Limitations and responsible use")
    st.write(
        """
        - The model uses historical Home Credit Default Risk data.
        - The dataset is not specifically designed for Indian first-time borrowers.
        - Source monetary units have not been verified as INR; applicant inputs must
          use a consistent scale with the training data.
        - Removing gender from model inputs does not guarantee fairness.
        - Age is included as a model feature and should be examined in fairness audits.
        - SHAP values describe model behaviour, not causal reasons.
        - The risk bands are demonstration thresholds, not approved lending rules.
        - The model must not independently approve or reject real loan applications.
        - Deployment would require representative data, independent validation,
          security controls, monitoring and legal/compliance review.
        """
    )

    st.markdown("---")
    st.subheader("Evaluation results")
    st.write("**Training records:**", metrics.get("training_records", "N/A"))
    st.write("**Testing records:**", metrics.get("testing_records", "N/A"))
    st.write("**ROC-AUC:**", metric_value("roc_auc"))
    st.write("**KS Statistic:**", metric_value("ks_statistic"))
    st.write("**Brier Score:**", metric_value("brier_score"))
    st.write("**Log Loss:**", metric_value("log_loss"))

# ============================================================
# 13. FOOTER
# ============================================================

st.sidebar.markdown("---")
st.sidebar.caption("PS-02 | Explainable Credit Scoring")
st.sidebar.caption("Educational proof-of-concept")
