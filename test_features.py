import math
import re
from urllib.parse import urlparse
import pandas as pd


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    length = len(text)
    counts = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    entropy = 0.0
    for count in counts.values():
        p = count / length
        entropy -= p * math.log2(p)
    return round(entropy, 4)


def extract_url_features(url: str) -> dict:
    url_str = str(url).strip()
    parsed = urlparse(url_str)
    hostname = (parsed.hostname or "").lower()
    path = parsed.path or ""

    # 1. Lexical Features 
    url_length = len(url_str)
    digit_count = sum(1 for c in url_str if c.isdigit())
    dot_count = url_str.count(".")
    hyphen_count = url_str.count("-")
    at_count = url_str.count("@")
    qmark_count = url_str.count("?")
    equal_count = url_str.count("=")
    slash_count = url_str.count("/")
    url_entropy = _shannon_entropy(url_str)
    digit_ratio = round(digit_count / url_length, 4) if url_length > 0 else 0.0

    # 2. Structural Features 
    is_https = 1 if parsed.scheme.lower() == "https" else 0
    subdomain_count = max(0, hostname.count(".") - 1) if hostname else 0
    has_ip = 1 if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", hostname) else 0
    path_length = len(path)

    # 3. Additional Features 
    domain_length = len(hostname)
    keywords = ["login", "verify", "update", "secure", "bank", "account", "signin", "confirm"]
    url_lower = url_str.lower()
    has_suspicious_word = 1 if any(kw in url_lower for kw in keywords) else 0

    suspicious_tlds = (".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".click", ".work", ".zip")
    has_suspicious_tld = 1 if any(hostname.endswith(tld) for tld in suspicious_tlds) else 0

    return {
        "url_length": url_length,
        "digit_count": digit_count,
        "dot_count": dot_count,
        "hyphen_count": hyphen_count,
        "at_count": at_count,
        "qmark_count": qmark_count,
        "equal_count": equal_count,
        "slash_count": slash_count,
        "url_entropy": url_entropy,
        "digit_ratio": digit_ratio,
        "is_https": is_https,
        "subdomain_count": subdomain_count,
        "has_ip": has_ip,
        "path_length": path_length,
        "domain_length": domain_length,
        "has_suspicious_word": has_suspicious_word,
        "has_suspicious_tld": has_suspicious_tld,
    }


if __name__ == "__main__":
    test_urls = [
        "https://www.google.com",
        "http://secure-login-update-account.example.xyz/verify?id=12345",
    ]
    print("=== Sample URL Feature Test (17 Features) ===")
    for u in test_urls:
        print(u)
        print(" ->", extract_url_features(u))

    df = pd.read_csv("PhiUSIIL_Phishing_URL_Dataset.csv")
    sample_df = df[["URL", "label"]].dropna().head(5000).copy()

    X = pd.DataFrame([extract_url_features(u) for u in sample_df["URL"]])
    y = sample_df["label"]

    print("\n=== Extracted Feature Matrix Shape ===")
    print("X shape:", X.shape, "| y shape:", y.shape)
    print(X[["url_entropy", "digit_ratio", "has_suspicious_tld"]].head(5))