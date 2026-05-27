import pandas as pd, joblib, numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from urllib.parse import urlparse
import tldextract, re
from difflib import SequenceMatcher

print("Loading dataset...")
df = pd.read_csv("../dataset.csv")

# Flip label: dataset has 1=legit, 0=phishing → we want 1=phishing
df["phishing"] = (df["label"] == 0).astype(int)

SUSPICIOUS_TLDS = {"tk", "ml", "ga", "cf", "gq", "pw", "cc"}
BRANDS = ["paypal", "facebook", "instagram", "microsoft",
          "netflix", "amazon", "ebay", "bankofamerica"]

def get_sim(domain):
    d = domain.lower()
    scores = [SequenceMatcher(None, d, b).ratio() for b in BRANDS]
    best = max(scores)
    return round(best, 3) if best < 1.0 else 0.0

def build_features(url):
    try:
        parsed = urlparse(str(url))
        ext = tldextract.extract(str(url))
        domain = ext.domain or ""
        tld = ext.suffix or ""
        subdomain = ext.subdomain or ""
        sub_count = len(subdomain.split(".")) if subdomain and subdomain != "www" else 0
        full = str(url)
        total = max(len(full), 1)
        letters = sum(c.isalpha() for c in full)
        digits = sum(c.isdigit() for c in full)
        special = sum(not c.isalnum() and c not in [".", "/", ":", "-", "_"] for c in full)
        obf = full.count("%") + full.lower().count("0x")
        return {
            "f_url_len"      : len(full),
            "f_domain_len"   : len(domain),
            "f_is_ip"        : int(bool(re.match(r"\d{1,3}(\.\d{1,3}){3}", parsed.netloc or ""))),
            "f_tld_len"      : len(tld),
            "f_sim"          : get_sim(domain),
            "f_char_cont"    : round(letters / total, 3),
            "f_tld_legit"    : 0.05 if tld in SUSPICIOUS_TLDS else 0.85,
            "f_url_char_prob": round(1 - special / total, 3),
            "f_subdomains"   : sub_count,
            "f_has_obf"      : int(obf > 0),
            "f_obf_ratio"    : round(obf / total, 3),
            "f_letter_ratio" : round(letters / total, 3),
            "f_digit_ratio"  : round(digits / total, 3),
            "f_equals"       : full.count("="),
            "f_qmark"        : full.count("?"),
            "f_ampersand"    : full.count("&"),
            "f_special_ratio": round(special / total, 3),
            "f_is_https"     : int(parsed.scheme == "https"),
        }
    except:
        return None

print("Extracting features from URLs (takes 3-5 min)...")
rows = []
labels = []
for i, row in df.iterrows():
    feats = build_features(row["URL"])
    if feats:
        rows.append(feats)
        labels.append(row["phishing"])
    if i % 20000 == 0:
        print(f"  {i}/{len(df)} done...")

X = pd.DataFrame(rows)
y = np.array(labels)
COLS = list(X.columns)

print(f"\nPhishing: {y.sum()}, Safe: {(y==0).sum()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print("Training model...")
model = XGBClassifier(
    n_estimators=300, max_depth=5,
    learning_rate=0.05, eval_metric="logloss",
    random_state=42, scale_pos_weight=1
)
model.fit(X_train, y_train,
          eval_set=[(X_test, y_test)],
          verbose=False)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("✅ Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

# Show sample predictions so we can verify
sample_safe = X_test[y_test == 0].iloc[:3]
sample_phish = X_test[y_test == 1].iloc[:3]
print("\nSample SAFE predictions (should be near 0):")
print(model.predict_proba(sample_safe)[:, 1])
print("Sample PHISHING predictions (should be near 1):")
print(model.predict_proba(sample_phish)[:, 1])

joblib.dump((model, COLS), "model.pkl")
print("\n✅ Model saved to model.pkl")
print("COLS:", COLS)
