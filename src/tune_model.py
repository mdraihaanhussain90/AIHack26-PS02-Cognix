import pandas as pd
import numpy as np
import joblib
import os

from scipy.stats import ks_2samp

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

print("\n========== CREDIT SCORING HYPERPARAMETER TUNING ==========")

# 1. Load dataset
print("\nLoading dataset...")

df = pd.read_csv("data/processed/credit_data.csv")

X = df.drop("TARGET", axis=1)
y = df["TARGET"]

print("Dataset Shape:", X.shape)

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# 3. Create pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        max_iter=3000,
        random_state=42
    ))
])

# 4. Hyperparameter combinations
parameters = {
    "model__C": [0.01, 0.1, 0.5, 1, 2, 5, 10],
    "model__class_weight": [None, "balanced"]
}

# 5. Grid Search
print("\nStarting Grid Search...")

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=parameters,
    scoring="roc_auc",
    cv=3,
    n_jobs=1,
    verbose=2
)

grid.fit(X_train, y_train)

# 6. Best parameters
print("\n========== BEST PARAMETERS ==========")

print("Best Parameters:", grid.best_params_)
print("Best Cross-Validation ROC-AUC:", round(grid.best_score_, 4))

# 7. Evaluate on test dataset
best_model = grid.best_estimator_

predictions = best_model.predict(X_test)
probabilities = best_model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
roc = roc_auc_score(y_test, probabilities)

good_scores = probabilities[y_test.values == 0]
bad_scores = probabilities[y_test.values == 1]

ks = ks_2samp(good_scores, bad_scores).statistic

print("\n========== FINAL TEST RESULTS ==========")

print("Accuracy:", round(accuracy, 4))
print("ROC-AUC:", round(roc, 4))
print("KS Statistic:", round(ks, 4))

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

# 8. Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/credit_risk_model.pkl"
)

print("\nBest model saved successfully!")

if roc >= 0.75:
    print("SUCCESS: ROC-AUC TARGET ACHIEVED!")
else:
    print("ROC-AUC TARGET NOT ACHIEVED YET.")

print("\n========== TUNING COMPLETED ==========")