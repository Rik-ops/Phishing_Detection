# app/debug_check_models.py
import joblib, os, pandas as pd
from app.config import TEXT_MODEL_PATH, URL_MODEL_PATH, SMS_CSV, URLS_CSV

print("Model files exist?")
print(" TEXT model:", os.path.exists(TEXT_MODEL_PATH), TEXT_MODEL_PATH)
print(" URL model: ", os.path.exists(URL_MODEL_PATH), URL_MODEL_PATH)

# Try to load text model and test a few known spam/ham examples
try:
    text_model = joblib.load(TEXT_MODEL_PATH)
    print("\nLoaded text model pipeline:", type(text_model))
    # If pipeline, it expects raw text; otherwise adapt
    test_samples = [
        "Congratulations! You won a free iPhone. Click http://scam.example now",
        "Dear customer, your account has been suspended. Verify: http://fakebank.example",
        "Hi mom, I'll be there in 10 minutes."
    ]
    preds = text_model.predict(test_samples)
    if hasattr(text_model, "predict_proba"):
        probs = text_model.predict_proba(test_samples)
    else:
        probs = None
    print("Text preds:", preds)
    print("Text probs:", probs)
except Exception as e:
    print("Failed loading text model:", e)

# Try URL model if it exists (two styles possible: pipeline on raw URL or RF on features)
try:
    url_model = joblib.load(URL_MODEL_PATH)
    print("\nLoaded url model:", type(url_model))
    url_tests = [
        "http://paypal.verify-user-login.com",
        "https://www.google.com",
        "http://secure-bank-login.example"
    ]
    try:
        up = url_model.predict(url_tests)
        print("URL preds (pipeline):", up)
    except Exception:
        # maybe URL model expects numeric features: try using a simple features extractor
        def simple_feats(u):
            return [
                len(u),
                u.count('.'),
                int('https' in u),
                sum(c.isdigit() for c in u),
                int('@' in u)
            ]
        import pandas as pd
        X = pd.DataFrame([simple_feats(u) for u in url_tests])
        up = url_model.predict(X)
        print("URL preds (feature table):", up)
except Exception as e:
    print("Failed loading url model:", e)
