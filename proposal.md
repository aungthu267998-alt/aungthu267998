# SE-310 Project Proposal: Fast and Explainable Phishing URL Detection Using Lexical, Structural, and Domain Features

## 1. Problem Statement & Motivation
Phishing attacks increasingly rely on deceptive, short-lived, and HTTPS-enabled URLs to bypass traditional blocklists and deceive users. Content-based or webpage-rendering detection methods can introduce noticeable delay and security exposure when visiting suspicious links. Therefore, a **lightweight, real-time, and explainable URL-level detection pipeline** is needed to classify URLs rapidly before full page interaction occurs.

## 2. Literature Context
Prior research on machine learning-based phishing URL detection—such as **Sahingoz et al. (2019)**—demonstrates that URL lexical, structural, and host-based attributes can effectively distinguish phishing URLs from legitimate ones without requiring live webpage content. Furthermore, modern benchmark datasets such as the **PhiUSIIL Phishing URL Dataset** (235,795 records, 56 features) provide diverse real-world phishing and legitimate URL samples for evaluating feature-driven classifiers.

## 3. Proposed System & Feature Engineering
We design a modular Python pipeline (`test_features.py`, `train_baseline.py`, `compare_models.py`, `ablation_check.py`, `ensemble_latency.py`, and `cv_check.py`) that extracts **17 interpretable URL features** without external network calls:

- **Lexical Features (10):** `url_length`, `digit_count`, `dot_count`, `hyphen_count`, `at_count`, `qmark_count`, `equal_count`, `slash_count`, `url_entropy`, `digit_ratio`
- **Structural Features (4):** `is_https`, `subdomain_count`, `has_ip`, `path_length`
- **Domain Features (3):** `domain_length`, `has_suspicious_word`, `has_suspicious_tld`

## 4. Experimental Results

### 4.1 Model Comparison (10,000 Sample Rows, 14 Features, 80/20 Split)
| Model | Accuracy | Precision | Recall | F1-Score | Predict Latency (ms/URL) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.9930 | 0.9879 | 1.0000 | 0.9939 | 0.0015 |
| Random Forest | 0.9945 | 0.9939 | 0.9965 | 0.9952 | 0.0235 |
| Gradient Boosting | 0.9955 | 0.9939 | 0.9982 | 0.9961 | 0.0030 |

### 4.2 Soft Voting Ensemble & End-to-End Latency (2,000 Test URLs)
Combining `RandomForestClassifier`, `GradientBoostingClassifier`, and standardized `LogisticRegression` via **soft voting** achieves:
- **Accuracy:** `0.9960`
- **Precision / Recall / F1-Score:** `0.9939` / `0.9991` / `0.9965`
- **End-to-End Latency (Feature Extraction + Prediction):** `102.65 ms` total (`0.0513 ms/URL`)

### 4.3 Stratified 5-Fold Cross-Validation (10,000 Sample Rows, 17 Features)
| Model | CV Accuracy (Mean ± SD) | CV F1-Score (Mean ± SD) |
| :--- | :---: | :---: |
| Logistic Regression | 0.9937 ± 0.0031 | 0.9945 ± 0.0027 |
| Random Forest | 0.9930 ± 0.0015 | 0.9939 ± 0.0013 |
| Gradient Boosting | 0.9936 ± 0.0024 | 0.9944 ± 0.0021 |
| Soft Voting Ensemble | 0.9947 ± 0.0020 | 0.9954 ± 0.0017 |

### 4.4 Ablation Study (`is_https` Removed, 14-Feature Baseline) & Key Insight
Removing `is_https` shows that `Random Forest` maintains strong performance (**Accuracy: `0.9840`**, **F1-Score: `0.9860`**), whereas `Logistic Regression` drops to `0.8440` and `Gradient Boosting` to `0.9555`. This demonstrates that relying heavily on HTTPS presence can be risky as attackers adopt HTTPS, motivating the addition of `url_entropy`, `digit_ratio`, and `has_suspicious_tld` in the expanded 17-feature set.

## 5. Planned Next Steps & Milestones
1. **Full-Dataset Scaling & Error Analysis:** Evaluate the 17-feature pipeline across the full PhiUSIIL dataset and inspect false positives/false negatives.
2. **Documentation & Submission:** Convert `proposal.md` to PDF for submission and push project files to GitHub.