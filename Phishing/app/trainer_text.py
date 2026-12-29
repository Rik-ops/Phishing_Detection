import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib

# === Paths ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "sms_spam.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

print(f"📂 Loading dataset from: {DATA_PATH}")

# === Read dataset ===
df = pd.read_csv(DATA_PATH, sep='\t', names=['label', 'message'], encoding='utf-8')
print(f"✅ Loaded dataset with {len(df)} rows")

# === Clean and preprocess ===
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df = df.dropna()

# === Train-test split ===
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# === Build pipeline ===
model = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', max_features=5000)),
    ('clf', MultinomialNB())
])

# === Train ===
print("🚀 Training SMS text classifier...")
model.fit(X_train, y_train)

# === Evaluate ===
y_pred = model.predict(X_test)
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))
print(f"✅ Accuracy: {accuracy_score(y_test, y_pred):.2%}")

# === Save model ===
model_path = os.path.join(MODEL_DIR, "text_model.joblib")
joblib.dump(model, model_path)

print(f"\n💾 Model saved successfully → {model_path}")
