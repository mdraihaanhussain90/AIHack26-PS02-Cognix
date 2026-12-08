
import pandas as pd
import numpy as np
import joblib
import os
import json
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)

from sklearn.calibration import CalibratedClassifierCV, calibration_curve

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    brier_score_loss,
    log_loss
)

print("\n========== CREDIT SCORING MODEL TRAINING ==========")

RANDOM_STATE = 42

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


# =========================================
# 1. LOAD DATA
# =========================================

df = pd.read_csv("data/processed/credit_data.csv")

X = df.drop(columns=["TARGET"])
y = df["TARGET"].astype(int)

print("\nDataset Shape:", df.shape)
print("Total Input Features:", X.shape[1])

print("\nTarget Distribution:")
print(y.value_counts())

print("\nDefault Rate:", round(y.mean() * 100, 2), "%")


# =========================================
# 2. AUTOMATIC FEATURE DETECTION
# =========================================

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("\nNumeric Features:", len(numeric_features))
print(numeric_features)

print("\nCategorical Features:", len(categorical_features))
print(categorical_features)

if not numeric_features and not categorical_features:
    raise ValueError("No usable input features found.")


# =========================================
# 3. SPLIT DATA
# =========================================

# 60% training
# 20% validation
# 20% testing

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_train_val
)

print("\nTraining Records:", len(X_train))
print("Validation Records:", len(X_val))
print("Testing Records:", len(X_test))


# =========================================
# 4. NUMERICAL PREPROCESSING
# =========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# =========================================
# 5. CATEGORICAL PREPROCESSING
# =========================================

try:
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

except TypeError:
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse=False
    )

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", encoder)
])


# =========================================
# 6. COMBINE PREPROCESSING
# =========================================

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

print("\nFitting preprocessing on training data...")

X_train_processed = preprocessor.fit_transform(X_train)

X_val_processed = preprocessor.transform(X_val)

print("Processed Training Shape:", X_train_processed.shape)
print("Processed Validation Shape:", X_val_processed.shape)


# =========================================
# 7. DEFINE MODELS
# =========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=3000,
        random_state=RANDOM_STATE
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=150,
        max_depth=15,
        min_samples_leaf=20,
        max_features="sqrt",
        n_jobs=-1,
        random_state=RANDOM_STATE
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=150,
        max_depth=15,
        min_samples_leaf=20,
        max_features="sqrt",
        n_jobs=-1,
        random_state=RANDOM_STATE
    ),

    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.08,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=RANDOM_STATE
    )
}


# =========================================
# 8. MODEL COMPARISON
# =========================================

comparison_results = []
trained_models = {}

print("\n========== MODEL COMPARISON ==========")

for name, classifier in models.items():

    print(f"\nTraining {name}...")

    try:

        classifier.fit(
            X_train_processed,
            y_train
        )

        probabilities = classifier.predict_proba(
            X_val_processed
        )[:, 1]

        predictions = (
            probabilities >= 0.50
        ).astype(int)

        accuracy = accuracy_score(
            y_val,
            predictions
        )

        roc = roc_auc_score(
            y_val,
            probabilities
        )

        brier = brier_score_loss(
            y_val,
            probabilities
        )

        loss = log_loss(
            y_val,
            probabilities
        )

        good_scores = probabilities[
            y_val.to_numpy() == 0
        ]

        bad_scores = probabilities[
            y_val.to_numpy() == 1
        ]

        ks = ks_2samp(
            good_scores,
            bad_scores
        ).statistic

        comparison_results.append({

            "model": name,
            "accuracy": float(accuracy),
            "roc_auc": float(roc),
            "ks_statistic": float(ks),
            "brier_score": float(brier),
            "log_loss": float(loss)

        })

        trained_models[name] = classifier

        print("Accuracy:", round(accuracy, 4))
        print("ROC-AUC:", round(roc, 4))
        print("KS:", round(ks, 4))
        print("Brier Score:", round(brier, 4))
        print("Log Loss:", round(loss, 4))

    except Exception as error:

        print(f"\nERROR training {name}: {error}")


# =========================================
# 9. SELECT BEST MODEL
# =========================================

if not comparison_results:
    raise RuntimeError("All model training attempts failed.")

comparison_df = pd.DataFrame(comparison_results)

comparison_df = comparison_df.sort_values(
    by="roc_auc",
    ascending=False
).reset_index(drop=True)

print("\n========== MODEL COMPARISON RESULTS ==========")

print(comparison_df.to_string(index=False))

comparison_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

best_name = comparison_df.iloc[0]["model"]

best_classifier = trained_models[best_name]

print("\nSelected Model:", best_name)

print(
    "Validation ROC-AUC:",
    round(comparison_df.iloc[0]["roc_auc"], 4)
)


# =========================================
# 10. FINAL PREPROCESSING
# =========================================

print("\nPreparing final training dataset...")

final_preprocessor = clone(preprocessor)

X_train_val_processed = final_preprocessor.fit_transform(
    X_train_val
)

X_test_processed = final_preprocessor.transform(
    X_test
)

print("Final Training Shape:", X_train_val_processed.shape)
print("Final Testing Shape:", X_test_processed.shape)


# =========================================
# 11. CALIBRATE BEST MODEL
# =========================================

print("\nCalibrating selected model...")

try:

    calibrated_classifier = CalibratedClassifierCV(
        estimator=clone(best_classifier),
        method="sigmoid",
        cv=3,
        ensemble=False
    )

except TypeError:

    calibrated_classifier = CalibratedClassifierCV(
        base_estimator=clone(best_classifier),
        method="sigmoid",
        cv=3,
        ensemble=False
    )

calibrated_classifier.fit(
    X_train_val_processed,
    y_train_val
)

print("Calibration completed.")


# =========================================
# 12. BUILD FINAL PIPELINE
# =========================================

model = Pipeline([
    ("preprocessor", final_preprocessor),
    ("classifier", calibrated_classifier)
])


# =========================================
# 13. FINAL TEST PREDICTIONS
# =========================================

probabilities_all = model.predict_proba(X_test)

classifier = model.named_steps["classifier"]

positive_class_index = list(
    classifier.classes_
).index(1)

probabilities = probabilities_all[:, positive_class_index]

predictions = (
    probabilities >= 0.50
).astype(int)


# =========================================
# 14. FINAL MODEL EVALUATION
# =========================================

accuracy = accuracy_score(
    y_test,
    predictions
)

roc = roc_auc_score(
    y_test,
    probabilities
)

brier = brier_score_loss(
    y_test,
    probabilities
)

loss = log_loss(
    y_test,
    probabilities
)

good_scores = probabilities[
    y_test.to_numpy() == 0
]

bad_scores = probabilities[
    y_test.to_numpy() == 1
]

ks = ks_2samp(
    good_scores,
    bad_scores
).statistic


# =========================================
# 15. DISPLAY RESULTS
# =========================================

print("\n========== FINAL MODEL PERFORMANCE ==========")

print("Selected Model:", best_name)
print("Accuracy:", round(accuracy, 4))
print("ROC-AUC:", round(roc, 4))
print("KS Statistic:", round(ks, 4))
print("Brier Score:", round(brier, 4))
print("Log Loss:", round(loss, 4))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("Confusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions
    )
)


# =========================================
# 16. CALIBRATION CURVE
# =========================================

fraction_positive, mean_predicted = calibration_curve(
    y_test,
    probabilities,
    n_bins=10,
    strategy="quantile"
)

plt.figure(figsize=(8, 6))

plt.plot(
    mean_predicted,
    fraction_positive,
    marker="o",
    label=f"Calibrated {best_name}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Default Probability")
plt.ylabel("Observed Default Frequency")
plt.title("Probability Calibration Curve")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/calibration_curve.png",
    dpi=300
)

plt.close()


# =========================================
# 17. SAVE MODEL
# =========================================

joblib.dump(
    model,
    "models/credit_risk_model.pkl"
)

print("\nBest calibrated model saved successfully.")


# =========================================
# 18. SAVE METRICS
# =========================================

metrics = {

    "model": f"Calibrated {best_name}",

    "accuracy": float(accuracy),
    "roc_auc": float(roc),
    "ks_statistic": float(ks),
    "brier_score": float(brier),
    "log_loss": float(loss),

    "default_rate": float(y.mean()),

    "training_records": int(len(X_train_val)),
    "testing_records": int(len(X_test)),

    "input_features": int(X.shape[1]),
    "numeric_features": int(len(numeric_features)),
    "categorical_features": int(len(categorical_features)),

    "calibration_method": "Sigmoid",
    "classification_threshold": 0.50,

    "selected_model": best_name,

    "validation_model_comparison": comparison_results

}

with open(
    "results/model_metrics.json",
    "w"
) as file:

    json.dump(
        metrics,
        file,
        indent=4
    )


# =========================================
# 19. SAVE TEST DATA
# =========================================

X_test.to_csv(
    "results/test_inputs.csv",
    index=False
)

y_test.to_csv(
    "results/test_targets.csv",
    index=False
)

test_predictions = pd.DataFrame({

    "Actual": y_test.to_numpy(),

    "Predicted": predictions,

    "Default_Probability": probabilities

})

test_predictions.to_csv(
    "results/test_predictions.csv",
    index=False
)


# =========================================
# 20. FINAL SUMMARY
# =========================================

print("\n========== SAVED FILES ==========")

print("models/credit_risk_model.pkl")
print("results/model_metrics.json")
print("results/model_comparison.csv")
print("results/calibration_curve.png")
print("results/test_inputs.csv")
print("results/test_targets.csv")
print("results/test_predictions.csv")

if roc >= 0.75:
    print("\nROC-AUC TARGET ACHIEVED!")
else:
    print("\nROC-AUC TARGET NOT ACHIEVED.")

print("\n========== TRAINING COMPLETED ==========")
