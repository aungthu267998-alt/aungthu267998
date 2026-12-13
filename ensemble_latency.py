import time
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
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

urls = sample_df["URL"].tolist()
y = sample_df["label"].astype(int)

# 2. Train / Test split (80% train, 20% test)
train_idx, test_idx = train_test_split(
    sample_df.index, test_size=0.2, random_state=42, stratify=y
)
train_urls = [urls[i] for i in train_idx]
test_urls = [urls[i] for i in test_idx]
y_train, y_test = y.loc[train_idx], y.loc[test_idx]

# 3. Extract features for train and test sets
X_train = pd.DataFrame([extract_url_features(u) for u in train_urls])
X_test = pd.DataFrame([extract_url_features(u) for u in test_urls])

# 4. Train an ensemble model (Random Forest + Gradient Boosting + Logistic Regression)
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
ensemble.fit(X_train, y_train)

# 5. Evaluate the ensemble model on the test set
start_e2e = time.perf_counter()
X_test_timed = pd.DataFrame([extract_url_features(u) for u in test_urls])
y_pred = ensemble.predict(X_test_timed)
e2e_ms = (time.perf_counter() - start_e2e) * 1000
e2e_per_url_ms = e2e_ms / len(test_urls)

print("=== Soft Voting Ensemble Results (2,000 Test URLs) ===")
print(f"Accuracy       : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision      : {precision_score(y_test, y_pred):.4f}")
print(f"Recall         : {recall_score(y_test, y_pred):.4f}")
print(f"F1-Score       : {f1_score(y_test, y_pred):.4f}")
print(f"End-to-End Time: {e2e_ms:.2f} ms ({e2e_per_url_ms:.4f} ms/URL)")