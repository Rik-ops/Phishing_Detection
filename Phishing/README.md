# AI Phishing Detection (Dual-model)

Structure:
- data/raw/: input datasets (sms_spam.csv and phishing_urls.csv)
- models/: saved models
- app/: FastAPI app, templates, trainer, utils

How to run:
1. Install packages:
   pip install -r requirements.txt

2. Put datasets:
   - data/raw/sms_spam.csv  (UCI SMS Spam Collection)
   - data/raw/phishing_urls.csv (Kaggle Phishing URLs)

3. Start server:
   uvicorn app.main:app --reload

4. Open dashboard:
   http://127.0.0.1:8000/

Notes:
- Set SMTP env vars before running to enable email alerts:
  SMTP_USER, SMTP_PASS, ALERT_TO, ALERT_FROM, SMTP_HOST, SMTP_PORT
