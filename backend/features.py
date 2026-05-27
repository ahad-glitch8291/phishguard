import re, tldextract
from urllib.parse import urlparse

SUSPICIOUS_TLDS = {"tk", "ml", "ga", "cf", "gq", "xyz", "top"}
BRANDS = ["paypal", "google", "amazon", "facebook",
          "apple", "microsoft", "netflix", "instagram"]

def typosquat_score(domain):
    from difflib import SequenceMatcher
    scores = [SequenceMatcher(None, domain.lower(), b).ratio()
              for b in BRANDS]
    best = max(scores)
    return round(best, 3) if best < 1.0 else 0.0

def extract_features(url: str) -> dict:
    parsed = urlparse(url)
    ext    = tldextract.extract(url)
    domain = ext.domain or ""
    path   = parsed.path or ""

    return {
        "url_length"       : len(url),
        "has_https"        : int(parsed.scheme == "https"),
        "has_ip"           : int(bool(re.match(r"\d{1,3}(\.\d{1,3}){3}", parsed.netloc))),
        "subdomain_count"  : len(ext.subdomain.split(".")) if ext.subdomain else 0,
        "special_chars"    : url.count("@") + url.count("!"),
        "hyphen_count"     : domain.count("-"),
        "digit_ratio"      : round(sum(c.isdigit() for c in url) / max(len(url), 1), 3),
        "path_depth"       : path.count("/"),
        "suspicious_tld"   : int(ext.suffix in SUSPICIOUS_TLDS),
        "domain_length"    : len(domain),
        "has_port"         : int(bool(parsed.port)),
        "typosquat"        : typosquat_score(domain),
    }

FEATURE_NAMES = list(extract_features("http://example.com").keys())
