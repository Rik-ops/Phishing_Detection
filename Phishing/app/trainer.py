# app/trainer.py
import pandas as pd
import joblib
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from app.config import *
from app.preprocess import simple_clean
from app.features_url import extract_url_features

def train_text_model(save_paths=(TEXT_MODEL_PATH, TEXT_VECT_PATH)):
    if not os.path.exists(SMS_CSV):
        raise FileNotFoundError(f"SMS dataset not found at {SMS_CSV}")
    # Many SMS datasets are tab or comma separated with label,text columns
    df = pd.read_csv(SMS_CSV, encoding='latin-1', header=None, names=['label', 'text'], usecols=[0,1])
    df = df.dropna(subset=['text'])
    df['label'] = df['label'].map({'spam':1, 'ham':0}).fillna(0).astype(int)
    X = df['text'].astype(str).map(simple_clean)
    y = df['label'].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    vect = TfidfVectorizer(ngram_range=(1,2), max_features=20000)
    X_train_vec = vect.fit_transform(X_train)
    clf = MultinomialNB()
    clf.fit(X_train_vec, y_train)
    preds = clf.predict(vect.transform(X_test))
    acc = accuracy_score(y_test, preds)
    joblib.dump(clf, save_paths[0])
    joblib.dump(vect, save_paths[1])
    return {"accuracy": acc, "report": classification_report(y_test, preds, output_dict=True)}

def train_url_model(save_path=URL_MODEL_PATH):
    if not os.path.exists(URLS_CSV):
        raise FileNotFoundError(f"URL dataset not found at {URLS_CSV}")
    df = pd.read_csv(URLS_CSV)
    # Many Kaggle datasets have columns like 'URL' and 'Label' or 'Result'
    # Try to detect columns
    text_col = None
    label_col = None
    for c in df.columns:
        if c.lower() in ('url', 'website', 'link'):
            text_col = c
        if c.lower() in ('label','result','class','status'):
            label_col = c
    if text_col is None:
        # fallback to first column
        text_col = df.columns[0]
    if label_col is None:
        # fallback: try 'Phishing' column or assume last col is label
        label_col = df.columns[-1]
    # Normalize label to 0/1
    df = df[[text_col, label_col]].dropna()
    df = df.rename(columns={text_col: 'url', label_col: 'label'})
    # Attempt mapping common label words
    df['label'] = df['label'].apply(lambda x: 1 if str(x).strip().lower() in ('phishing','phish','1','malicious','bad','defaced') else 0)
    # Extract features
    feats = df['url'].apply(extract_url_features).tolist()
    X = pd.DataFrame(feats)
    y = df['label'].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    clf = RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    joblib.dump(clf, save_path)
    return {"accuracy": acc, "report": classification_report(y_test, preds, output_dict=True)}
