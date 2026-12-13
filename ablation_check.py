import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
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

X_full = pd.DataFrame([extract_url_features(u) for u in sample_df["URL"]])
X_no_https = X_full.drop(columns=["is_https"])
y = sample_df["label"].astype(int)

# 2. Train / Test split (80% train, 20% test) with stratification
train_idx, test_idx = train_test_split(
    X_full.index, test_size=0.2, random_state=42, stratify=y
)
y_train, y_test = y.loc[train_idx], y.loc[test_idx]


def evaluate_feature_set(X_data: pd.DataFrame, label_name: str) -> list:
    X_train, X_test = X_data.loc[train_idx], X_data.loc[test_idx]
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    rows = []
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        rows.append({
            "Feature Set": label_name,
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "F1-Score": round(f1_score(y_test, y_pred), 4),
        })
    return rows


# 3. Ablation Study: Evaluate models with and without the 'is_https' feature
results = evaluate_feature_set(X_full, "All 14 Features") + evaluate_feature_set(
    X_no_https, "Without is_https (13)"
)
results_df = pd.DataFrame(results)

print("=== Ablation Study: Impact of 'is_https' Feature ===")
print(results_df.to_string(index=False))