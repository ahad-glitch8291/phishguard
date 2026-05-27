import pandas as pd, joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

print("Loading dataset...")
df = pd.read_csv("../dataset.csv")

# Only URL-based columns — no webpage fetching required
COLS = [
    "URLLength", "DomainLength", "IsDomainIP", "TLDLength",
    "URLSimilarityIndex", "CharContinuationRate", "TLDLegitimateProb",
    "URLCharProb", "NoOfSubDomain", "HasObfuscation", "NoOfObfuscatedChar",
    "ObfuscationRatio", "NoOfLettersInURL", "LetterRatioInURL",
    "NoOfDegitsInURL", "DegitRatioInURL", "NoOfEqualsInURL",
    "NoOfQMarkInURL", "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL", "IsHTTPS"
]

X = df[COLS].fillna(0)
y = df["label"].values

# Flip: dataset has 1=legit, 0=phishing — we want 1=phishing
y = (y == 0).astype(int)

print(f"Phishing: {y.sum()}, Safe: {(y==0).sum()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

print("Training model...")
model = XGBClassifier(
    n_estimators=200, max_depth=6,
    learning_rate=0.1, eval_metric="logloss",
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("✅ Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print(classification_report(y_test, y_pred))

joblib.dump((model, COLS), "model.pkl")
print("✅ Model saved!")
