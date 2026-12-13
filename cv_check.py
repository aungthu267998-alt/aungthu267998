import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from test_features import extract_url_features

# 1. Load dataset and sample 10,000 rows
df = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")
sample_df = (
    df[["URL", "label"]]
    .dropna()
    .sample(n=10000, random_state=42)
    .reset_index(drop=True)
)

X = pd.DataFrame([extract_url_features(u) for u in sample_df["URL"]])
y = sample_df["label"].astype(int)

# 2. Define models and Stratified K-Fold cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
gb = GradientBoostingClassifier(random_state=42)
lr = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
)
ensemble = VotingClassifier(
    estimators=[("rf", rf), ("gb", gb), ("lr", lr)],
    voting="soft",
    n_jobs=-1,
)

models = {
    "Logistic Regression": lr,
    "Random Forest": rf,
    "Gradient Boosting": gb,
    "Soft Voting Ensemble": ensemble,
}

# 3. 
rows = []
for name, clf in models.items():
    acc_scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    f1_scores = cross_val_score(clf, X, y, cv=cv, scoring="f1", n_jobs=-1)
    rows.append({
        "Model": name,
        "CV Accuracy (Mean ± SD)": f"{acc_scores.mean():.4f} ± {acc_scores.std():.4f}",
        "CV F1-Score (Mean ± SD)": f"{f1_scores.mean():.4f} ± {f1_scores.std():.4f}",
    })

results_df = pd.DataFrame(rows)
print("=== Stratified 5-Fold Cross-Validation Results (10,000 Sample Rows) ===")
print(results_df.to_string(index=False))