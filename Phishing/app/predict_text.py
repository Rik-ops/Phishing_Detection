import joblib
import re

MODEL_PATH = r"E:\Phishing\models\text_model.joblib"

# Load the trained model
print("📦 Loading trained model...")
model = joblib.load(MODEL_PATH)
print("✅ Model loaded successfully!\n")

# Clean text just like training
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", " url ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def predict_message(message):
    cleaned = clean_text(message)
    prediction = model.predict([cleaned])[0]
    prob = model.predict_proba([cleaned])[0][prediction]
    label = "SPAM / PHISHING ⚠️" if prediction == 1 else "HAM / SAFE ✅"
    print(f"\n📩 Message: {message}")
    print(f"🧹 Cleaned: {cleaned}")
    print(f"🔍 Prediction: {label} (confidence: {prob:.2f})")
    return label, prob

# Example test messages
examples = [
    "WINNER!! You have won a $1000 Walmart gift card. Click here to claim.",
    "Hey, are we still meeting tomorrow?",
    "Even my brother is not like to speak with me. They treat me like aids patent.",
    "URGENT! Update your bank account details immediately to avoid suspension."
]

for msg in examples:
    predict_message(msg)
