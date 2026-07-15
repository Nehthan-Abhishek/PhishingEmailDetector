import os, re, joblib, sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from scipy.sparse import hstack, csr_matrix

SUSPICIOUS_KEYWORDS = [
    "verify","update","password","urgent","click","suspend","locked","confirm",
    "bank","account","gift","lottery","win","claim","payment","billing","refund",
    "verify your","verify account","security alert"
]
URL_RE = re.compile(r'https?://[^\s<>"]+|www\.[^\s<>"]+', re.IGNORECASE)

def extract_features(subject, body, full_text=None):
    txt = (subject or "") + "\n" + (body or "")
    full = full_text if full_text is not None else txt
    urls = URL_RE.findall(full)
    num_urls = len(urls)
    lower = txt.lower()
    num_keywords = sum(1 for k in SUSPICIOUS_KEYWORDS if k in lower)
    num_exclaims = txt.count('!')
    words = re.findall(r'\w+', txt)
    avg_word_len = (sum(len(w) for w in words) / len(words)) if words else 0
    letters = [c for c in txt if c.isalpha()]
    up_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if letters else 0
    feat = [num_urls, num_keywords, num_exclaims, avg_word_len, up_ratio]
    return np.array(feat, dtype=float), txt

def load_dataset_from_csv(csv_path):
    df_raw = pd.read_csv(csv_path)
    df_raw = df_raw.dropna(subset=["Email Text", "Email Type"])
    records = []
    for _, row in df_raw.iterrows():
        textblob = str(row["Email Text"]).strip()
        label = str(row["Email Type"]).strip().lower()
        if label == "phishing email":
            label = "phish"
        else:
            label = "legit"
        features, _ = extract_features("", textblob, textblob)
        records.append({
            "subject": "",
            "body": textblob,
            "text": textblob,
            "num_urls": features[0],
            "num_keywords": features[1],
            "num_exclaims": features[2],
            "avg_word_len": features[3],
            "upper_ratio": features[4],
            "label": label
        })
    return pd.DataFrame(records)

def rule_based_decision(subject, body, full_text=None):
    feats, _ = extract_features(subject, body, full_text)
    num_urls, num_keywords, num_exclaims, avg_word_len, up_ratio = feats
    if num_urls >= 1 and num_keywords >= 1:
        return True, "URL + suspicious keywords"
    if num_keywords >= 3:
        return True, "Many suspicious keywords"
    if num_urls >= 2:
        return True, "Multiple links"
    if up_ratio > 0.35 and num_keywords >= 1:
        return True, "All caps + keywords"
    return False, "No rule triggered"

def train_and_save_model(df, model_path="phish_model.joblib"):
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=15000
    )
    X_text = vec.fit_transform(df['text'].fillna(''))
    numeric_cols = ['num_urls','num_keywords','num_exclaims','avg_word_len','upper_ratio']
    X_num = csr_matrix(df[numeric_cols].astype(float).values)
    X = hstack([X_text, X_num])
    y = df['label'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = LogisticRegression(
        solver="liblinear",
        max_iter=3000,
        class_weight="balanced",
        random_state=42
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    print("=== ML Model Evaluation ===")
    print("Accuracy:", accuracy_score(y_test, preds))
    print(f"Accuracy Percentage: {accuracy_score(y_test, preds)*100:.2f}%")
    print(classification_report(y_test, preds))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))
    joblib.dump({'vectorizer': vec, 'clf': clf, 'num_cols': numeric_cols}, model_path)
    print("Saved model to", model_path)
    return vec, clf, numeric_cols

def load_model(model_path="phish_model.joblib"):
    obj = joblib.load(model_path)
    return obj['vectorizer'], obj['clf'], obj['num_cols']

def interactive_mode(vec, clf, num_cols):
    print("\nInteractive mode. Type 'text' to paste text, or 'exit'.")
    while True:
        cmd = input("Choice (text/exit): ").strip().lower()
        if cmd == 'exit':
            break
        if cmd == 'text':
            print("Paste the raw email text (end input with a blank line):")
            lines=[]
            while True:
                line = input()
                if line=="":
                    break
                lines.append(line)
            full = "\n".join(lines)
            if full.splitlines() and full.splitlines()[0].lower().startswith("subject:"):
                s = full.splitlines()[0][8:].strip()
                b = "\n".join(full.splitlines()[1:])
            else:
                s = ""
                b = full
            rule_flag, rule_reason = rule_based_decision(s,b,full)
            print("Rule-based flag:", rule_flag, "-", rule_reason)
            feats, txt = extract_features(s,b,full)
            Xtxt = vec.transform([txt])
            from scipy.sparse import csr_matrix
            Xhdr = csr_matrix(np.array([feats], dtype=float))
            Xfull = hstack([Xtxt, Xhdr])
            pred = clf.predict(Xfull)[0]
            print("ML prediction:", pred)
            print("Features: urls={}, keywords={}, exclaims={}, avg_word_len={:.1f}, upper_ratio={:.2f}".format(
                int(feats[0]), int(feats[1]), int(feats[2]), feats[3], feats[4]
            ))
        else:
            print("Unknown command.")

if __name__ == "__main__":
    csv_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "Phishing_Email.csv"
    )
    print("Loading dataset from:", csv_path)
    df = load_dataset_from_csv(csv_path)
    print("Loaded rows:", len(df))
    print(df[['text','label']].head())
    vec, clf, num_cols = train_and_save_model(df, model_path=os.path.join(os.path.dirname(__file__),'..','phish_model.joblib'))
    interactive_mode(vec, clf, num_cols)
