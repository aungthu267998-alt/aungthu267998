import time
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
sample_df = df[["URL", "label"]].dropna().sample(n=10000, random_state=42)

X = pd.DataFrame([extract_url_features(u) for u in sample_df["URL"]])
y = sample_df["label"].astype(int)

# 2. Train / Test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Define models to compare
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

# 4. Train and evaluate each model on metrics and inference latency
results = []
for name, clf in models.items():
    clf.fit(X_train, y_train)

    start_time = time.perf_counter()
    y_pred = clf.predict(X_test)
    elapsed_ms = (time.perf_counter() - start_time) * 1000
    per_url_ms = elapsed_ms / len(X_test)

    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1-Score": round(f1_score(y_test, y_pred), 4),
        "Predict (ms / 2000)": round(elapsed_ms, 2),
        "Latency (ms/URL)": round(per_url_ms, 4),
    })

results_df = pd.DataFrame(results)
print("=== Model Comparison (10,000 Sample Rows, 80/20 Split) ===")
print(results_df.to_string(index=False))