import os
import re
import sqlite3
import pandas as pd
from flask import Flask, render_template, request, jsonify
import joblib

app = Flask(__name__)

# === Paths ===
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "history.db")
MODEL_DIR = os.path.join(os.path.dirname(BASE_DIR), "models")

# === Load models ===
text_model = joblib.load(os.path.join(MODEL_DIR, "text_model.joblib"))
url_model = joblib.load(os.path.join(MODEL_DIR, "url_model.joblib"))
url_features = joblib.load(os.path.join(MODEL_DIR, "url_features.joblib"))

print(f"✅ Models loaded from {MODEL_DIR}")

# === Database setup ===
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            input TEXT,
            result TEXT,
            probability REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()

init_db()

# === Feature extractor (same as trainer) ===
def extract_features(url):
    url = str(url).lower()
    whitelist = [
        "google.com", "youtube.com", "facebook.com", "amazon.com",
        "wikipedia.org", "twitter.com", "instagram.com", "microsoft.com",
        "apple.com", "bankofamerica.com"
    ]
    return {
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

# === Helpers ===
def insert_record(input_text, result, probability):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("INSERT INTO records (input, result, probability) VALUES (?, ?, ?)", 
                (input_text, result, probability))
    conn.commit()
    conn.close()

# === Routes ===
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/history')
def history():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM records ORDER BY timestamp DESC", conn)
    conn.close()
    return render_template('history.html', tables=df.to_dict(orient='records'))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        message = request.form['message'].strip()

        # === Whitelist override ===
        safe_domains = ["google.com", "youtube.com", "facebook.com", "amazon.com",
                        "wikipedia.org", "twitter.com", "instagram.com", "microsoft.com",
                        "apple.com", "bankofamerica.com"]
        if any(domain in message.lower() for domain in safe_domains):
            result, prob = "Safe", 99.0
        elif '.' in message:  # URL
            feats = pd.DataFrame([extract_features(message)])
            feats = feats.reindex(columns=url_features, fill_value=0)
            pred = url_model.predict(feats)[0]
            prob = url_model.predict_proba(feats).max() * 100
            result = "Phishing" if pred == 1 else "Safe"
        else:  # Text
            pred = text_model.predict([message])[0]
            prob = text_model.predict_proba([message]).max() * 100
            result = "Phishing" if pred == 1 else "Safe"

        insert_record(message, result, prob)
        return render_template('index.html', message=message, result=result, probability=prob)

    except Exception as e:
        print(f"Unexpected error: {e}")
        return jsonify({"error": "internal server error"}), 500

if __name__ == '__main__':
    app.run(debug=True)
