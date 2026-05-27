import joblib, pandas as pd, tldextract, re
from urllib.parse import urlparse
from difflib import SequenceMatcher

model, COLS = joblib.load("model.pkl")

SUSPICIOUS_TLDS = {"tk", "ml", "ga", "cf", "gq", "pw", "cc"}
LEGIT_DOMAINS = {"google", "github", "youtube", "apple", "microsoft"}
BRANDS = ["paypal", "facebook", "instagram", "microsoft", "netflix",
          "amazon", "ebay", "bankofamerica", "wellsfargo", "appleid"]

def get_similarity(domain):
    d = domain.lower()
    if d in LEGIT_DOMAINS:
        return 0.0
    scores = [SequenceMatcher(None, d, b).ratio() for b in BRANDS]
    best = max(scores)
    return round(best, 3) if best >= 0.75 else 0.0

def extract_features(url):
    parsed = urlparse(url)
    ext = tldextract.extract(url)
    domain = ext.domain or ""
    tld = ext.suffix or ""
    subdomain = ext.subdomain or ""
    subdomain_count = len(subdomain.split(".")) if subdomain and subdomain != "www" else 0
    full = url
    total = max(len(full), 1)
    letters = sum(c.isalpha() for c in full)
    digits = sum(c.isdigit() for c in full)
    special = sum(not c.isalnum() and c not in [".", "/", ":", "-", "_"] for c in full)
    obf_chars = full.count("%") + full.lower().count("0x")
    return {
        "URLLength": len(full), "DomainLength": len(domain),
        "IsDomainIP": int(bool(re.match(r"\d{1,3}(\.\d{1,3}){3}", parsed.netloc or ""))),
        "TLDLength": len(tld), "URLSimilarityIndex": get_similarity(domain),
        "CharContinuationRate": round(letters/total, 3),
        "TLDLegitimateProb": 0.05 if tld in SUSPICIOUS_TLDS else 0.85,
        "URLCharProb": round(1 - special/total, 3),
        "NoOfSubDomain": subdomain_count, "HasObfuscation": int(obf_chars > 0),
        "NoOfObfuscatedChar": obf_chars, "ObfuscationRatio": round(obf_chars/total, 3),
        "NoOfLettersInURL": letters, "LetterRatioInURL": round(letters/total, 3),
        "NoOfDegitsInURL": digits, "DegitRatioInURL": round(digits/total, 3),
        "NoOfEqualsInURL": full.count("="), "NoOfQMarkInURL": full.count("?"),
        "NoOfAmpersandInURL": full.count("&"),
        "NoOfOtherSpecialCharsInURL": special,
        "SpacialCharRatioInURL": round(special/total, 3),
        "IsHTTPS": int(parsed.scheme == "https"),
    }

urls = [
    "https://google.com",
    "https://github.com",
    "https://apple.com",
    "http://paypa1-login.verify-account.tk/confirm",
    "http://192.168.1.1/banking/login",
    "http://google-security-alert.ml/verify",
]

print(f"\n{'URL':<50} {'PROB':>6}  {'FEATS'}")
print("-" * 90)
for url in urls:
    feats = extract_features(url)
    X = pd.DataFrame([feats])[COLS]
    prob = model.predict_proba(X)[0][1]
    key_feats = f"sim={feats['URLSimilarityIndex']} https={feats['IsHTTPS']} sub={feats['NoOfSubDomain']} tld={feats['TLDLegitimateProb']}"
    print(f"{url:<50} {prob:>6.3f}  {key_feats}")
