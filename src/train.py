import pandas as pd
import numpy as np
import joblib
import os
import time

from scipy.stats import ks_2samp

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)


# ==========================================
# 1. LOAD PROCESSED DATASET
# ==========================================

print("\n========== CREDIT SCORING MODEL TRAINING ==========")

print("\nLoading Processed Dataset...")

df = pd.read_csv("data/processed/credit_data.csv")

X = df.drop("TARGET", axis=1)
y = df["TARGET"]

print("Dataset Shape:", X.shape)
print("Target Distribution:")
print(y.value_counts())


# ==========================================
# 2. SPLIT DATASET
# ==========================================

print("\nSplitting Dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


# ==========================================
# 3. MODEL EVALUATION FUNCTION
# ==========================================

results = {}

def evaluate_model(name, model):

    print(f"\n========== {name} RESULTS ==========")

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    roc = roc_auc_score(y_test, probabilities)

    good_scores = probabilities[y_test.values == 0]
    bad_scores = probabilities[y_test.values == 1]

    ks = ks_2samp(good_scores, bad_scores).statistic

    print("Accuracy:", round(accuracy, 4))
    print("ROC-AUC:", round(roc, 4))
    print("KS Statistic:", round(ks, 4))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    results[name] = {
        "model": model,
        "accuracy": accuracy,
        "roc_auc": roc,
        "ks": ks
    }


# ==========================================
# 4. LOGISTIC REGRESSION
# ==========================================

print("\nTraining Logistic Regression...")

lr = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])

lr.fit(X_train, y_train)

evaluate_model("Logistic Regression", lr)


# ==========================================
# 5. RANDOM FOREST
# ==========================================

print("\nTraining Random Forest...")

rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

evaluate_model("Random Forest", rf)


# ==========================================
# 6. EXTRA TREES CLASSIFIER
# ==========================================

print("\nTraining Extra Trees Classifier...")

et = ExtraTreesClassifier(
    n_estimators=150,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

et.fit(X_train, y_train)

evaluate_model("Extra Trees", et)


# ==========================================
# 7. COMPARE ALL MODELS
# ==========================================

print("\n========== MODEL COMPARISON ==========")

for name, result in results.items():

    print(
        f"{name}: "
        f"Accuracy={result['accuracy']:.4f}, "
        f"ROC-AUC={result['roc_auc']:.4f}, "
        f"KS={result['ks']:.4f}"
    )


# ==========================================
# 8. SELECT BEST MODEL
# ==========================================

best_name = max(
    results,
    key=lambda name: results[name]["roc_auc"]
)

best_model = results[best_name]["model"]

best_auc = results[best_name]["roc_auc"]

best_ks = results[best_name]["ks"]


# ==========================================
# 9. SAVE BEST MODEL
# ==========================================

os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/credit_risk_model.pkl")


# ==========================================
# 10. FINAL SUCCESS METRICS
# ==========================================

print("\n========== FINAL MODEL SUCCESS METRICS ==========")

print("Best Model:", best_name)

print("Best ROC-AUC:", round(best_auc, 4))

print("KS Statistic:", round(best_ks, 4))

if best_auc >= 0.75:
    print("\nSUCCESS: ROC-AUC TARGET ACHIEVED!")
else:
    print("\nROC-AUC TARGET NOT ACHIEVED YET.")

print("\nModel saved successfully!")

print("Location: models/credit_risk_model.pkl")

print("\n========== TRAINING COMPLETED ==========")