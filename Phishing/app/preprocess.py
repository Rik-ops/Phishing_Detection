# app/preprocess.py
import re
import nltk

# download once
try:
    nltk.data.find('tokenizers/punkt')
except Exception:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

STOPWORDS = set(stopwords.words("english"))
LEM = WordNetLemmatizer()

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w{2,4}\b")
NONALPHANUM = re.compile(r"[^a-zA-Z0-9\s]")

def simple_clean(text: str) -> str:
    text = text or ""
    text = text.lower()
    text = URL_RE.sub(" <URL> ", text)
    text = EMAIL_RE.sub(" <EMAIL> ", text)
    text = NONALPHANUM.sub(" ", text)
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    tokens = [LEM.lemmatize(t) for t in tokens]
    return " ".join(tokens)
