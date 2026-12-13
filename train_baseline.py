import time
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from test_features import extract_url_features

# 1. Load dataset & sample 10,000 rows
df = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")
sample_df = df[["URL", "label"]].dropna().sample(n=10000, random_state=42)

# 2. Feature extraction for the sampled dataset
X = pd.DataFrame([extract_url_features(u) for u in sample_df["URL"]])
y = sample_df["label"].astype(int)

# 3. Train / Test split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Random Forest baseline model train
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# 5. Model evaluation on test set
start_time = time.perf_counter()
y_pred = model.predict(X_test)
elapsed_ms = (time.perf_counter() - start_time) * 1000
per_url_ms = elapsed_ms / len(X_test)

print("=== Baseline Random Forest Results (URL-only Features) ===")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score : {f1_score(y_test, y_pred):.4f}")
print(f"Test batch ({len(X_test)} URLs) time: {elapsed_ms:.2f} ms ({per_url_ms:.4f} ms/URL)\n")
print(classification_report(y_test, y_pred, target_names=["Phishing (0)", "Legitimate (1)"]))

# 6. Feature importance  (Explainable feature engineering )
importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("=== Top Feature Importances ===")
print(importances.head(10))