import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
SMS_CSV = os.path.join(DATA_RAW_DIR, "sms_spam.csv")
URLS_CSV = os.path.join(DATA_RAW_DIR, "phishing_urls.csv")

MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

TEXT_MODEL_PATH = os.path.join(MODELS_DIR, "text_model.joblib")
TEXT_VECT_PATH = os.path.join(MODELS_DIR, "text_vectorizer.joblib")
URL_MODEL_PATH = os.path.join(MODELS_DIR, "url_model.joblib")

DB_PATH = os.path.join(BASE_DIR, "incidents.db")

RANDOM_STATE = 42

# Email alert config (set via env)
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASS = os.getenv("SMTP_PASS", "")
ALERT_FROM = os.getenv("ALERT_FROM", SMTP_USER or "alerts@example.com")
ALERT_TO = os.getenv("ALERT_TO", "security-team@example.com")  # comma-separated
ALERT_THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.8"))
