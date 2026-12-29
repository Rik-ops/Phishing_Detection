import os
import re
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# === Paths ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(BASE_DIR, "data", "raw", "phishing_urls.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

print(f"📂 Loading dataset: {DATA_CSV}")
df = pd.read_csv(DATA_CSV)
print(f"✅ Dataset loaded: {len(df)} rows")
print(f"🧩 Columns: {list(df.columns)}")

# === Clean dataset ===
df.columns = [c.strip() for c in df.columns]
df = df.dropna(subset=['URL', 'Label'])

# Convert labels
df['Label'] = df['Label'].astype(str).str.lower().str.strip()
df['label'] = df['Label'].replace({
    'bad': 1, 'phishing': 1, 'malicious': 1, 'phish': 1,
    'good': 0, 'legit': 0, 'benign': 0, 'safe': 0
})
df = df.dropna(subset=['label'])
df['label'] = df['label'].astype(int)
df = df.drop(columns=['Label'])
print(f"✅ Cleaned dataset: {len(df)} usable rows")

# === Feature extraction ===
def extract_features(url):
    url = str(url).lower()
    whitelist = [
        "google.com", "youtube.com", "facebook.com", "amazon.com",
        "wikipedia.org", "twitter.com", "instagram.com", "microsoft.com",
        "apple.com", "bankofamerica.com"
    ]
    features = {
        "url_length": len(url),
        "num_dots": url.count('.'),
        "num_hyphens": url.count('-'),
        "num_digits": sum(c.isdigit() for c in url),
        "num_special": sum(1 for c in url if not c.isalnum()),
        "has_ip": 1 if re.search(r'\d{1,3}(?:\.\d{1,3}){3}', url) else 0,
        "has_at": 1 if '@' in url else 0,
        "has_https": 1 if 'https' in url else 0,
        "has_login": 1 if 'login' in url else 0,
        "has_bank": 1 if 'bank' in url else 0,
        "has_free": 1 if 'free' in url else 0,
        "has_secure": 1 if 'secure' in url else 0,
        "has_verify": 1 if 'verify' in url else 0,
        "has_account": 1 if 'account' in url else 0,
        "contains_google": 1 if 'google' in url else 0,
        "contains_amazon": 1 if 'amazon' in url else 0,
        "is_whitelisted": 1 if any(domain in url for domain in whitelist) else 0
    }
    return features

# Extract features quickly (sample for speed)
print("⚙️ Extracting features...")
df = df.sample(min(10000, len(df)), random_state=42)  # only 10k for speed
features = df['URL'].apply(extract_features).apply(pd.Series)
X = features
y = df['label']

# === Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# === Train model ===
print("🚀 Training RandomForest model (fast mode)...")
model = RandomForestClassifier(
    n_estimators=100, max_depth=15, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

# === Evaluate ===
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {acc:.2%}")

# === Save model ===
model_path = os.path.join(MODEL_DIR, "url_model.joblib")
joblib.dump(model, model_path)
print(f"💾 Model saved → {model_path}")

# Save feature names
feature_path = os.path.join(MODEL_DIR, "url_features.joblib")
joblib.dump(list(X.columns), feature_path)
print(f"📋 Feature columns saved → {feature_path}")

print("✅ URL phishing model training complete!")
