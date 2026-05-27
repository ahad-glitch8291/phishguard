from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib, shap, numpy as np, pandas as pd, re, tldextract
from urllib.parse import urlparse
from difflib import SequenceMatcher

app = Flask(__name__)
CORS(app)

model, COLS = joblib.load("model.pkl")
explainer = shap.TreeExplainer(model)

HUMAN_LABELS = {
    "f_url_len"       : "Unusually long URL",
    "f_domain_len"    : "Suspiciously long domain name",
    "f_is_ip"         : "URL uses an IP address instead of a domain",
    "f_tld_len"       : "Unusual domain extension length",
    "f_sim"           : "URL closely mimics a known brand",
    "f_char_cont"     : "Suspicious character pattern in URL",
    "f_tld_legit"     : "Domain extension has low legitimacy score (.tk .ml etc)",
    "f_url_char_prob" : "Unusual character composition in URL",
    "f_subdomains"    : "Too many subdomains — suspicious structure",
    "f_has_obf"       : "URL contains obfuscated/hidden characters",
    "f_obf_ratio"     : "High obfuscation ratio in URL",
    "f_letter_ratio"  : "Abnormal letter ratio in URL",
    "f_digit_ratio"   : "High digit ratio — unusual for legit sites",
    "f_equals"        : "Multiple equals signs — suspicious query string",
    "f_qmark"         : "Multiple question marks in URL",
    "f_ampersand"     : "Multiple ampersands — unusual URL structure",
    "f_special_ratio" : "High special character ratio in URL",
    "f_is_https"      : "No HTTPS — connection is not secure",
}

SUSPICIOUS_TLDS = {"tk", "ml", "ga", "cf", "gq", "pw", "cc", "su", "buzz", "click"}

BRANDS = ["paypal", "facebook", "instagram", "microsoft",
          "netflix", "amazon", "ebay", "bankofamerica"]

# These domains are always safe — never flag them
WHITELIST = {
    "google", "github", "youtube", "twitter", "linkedin", "reddit",
    "apple", "amazon", "microsoft", "facebook", "instagram", "netflix",
    "stackoverflow", "wikipedia", "medium", "notion", "vercel", "render",
    "kaggle", "openai", "anthropic", "cloudflare", "dropbox", "spotify",
    "yahoo", "bing", "adobe", "salesforce", "slack", "zoom", "stripe",
    "shopify", "wordpress", "github", "gitlab", "bitbucket", "heroku",
}

def get_sim(domain):
    d = domain.lower()
    scores = [SequenceMatcher(None, d, b).ratio() for b in BRANDS]
    best = max(scores)
    return round(best, 3) if best < 1.0 else 0.0

def extract_features(url: str) -> dict:
    parsed = urlparse(url)
    ext = tldextract.extract(url)
    domain = ext.domain or ""
    tld = ext.suffix or ""
    subdomain = ext.subdomain or ""
    sub_count = len(subdomain.split(".")) if subdomain and subdomain != "www" else 0
    full = url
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

@app.route("/scan", methods=["POST"])
def scan():
    url = request.json.get("url", "").strip()
    if not url:
        return jsonify({"error": "No URL provided"}), 400
    try:
        ext = tldextract.extract(url)
        domain = (ext.domain or "").lower()

        # Whitelisted domain — always safe
        if domain in WHITELIST:
            return jsonify({
                "score": 2,
                "label": "safe",
                "flags": [],
                "url": url,
                "note": "Domain is in trusted whitelist"
            })

        feats = extract_features(url)
        X = pd.DataFrame([feats])[COLS]
        prob = float(model.predict_proba(X)[0][1])

        # Raise threshold to 0.75 to reduce false positives
        is_phishing = prob >= 0.75

        shap_vals = explainer.shap_values(X)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[1]
        sv = shap_vals[0]

        flags = []
        for col, val in zip(COLS, sv):
            if val > 0.05:
                flags.append({
                    "feature": col,
                    "impact": round(float(val), 3),
                    "label": HUMAN_LABELS.get(col, col)
                })
        flags = sorted(flags, key=lambda x: x["impact"], reverse=True)[:5]

        return jsonify({
            "score": round(prob * 100),
            "label": "phishing" if is_phishing else "safe",
            "flags": flags,
            "url": url
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/health")
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(debug=True, port=5001)
