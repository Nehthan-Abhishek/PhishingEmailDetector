# gui_phishing_detector.py
# Tkinter GUI for Phishing Email Detector
# Place this file in the scripts/ folder of your project and run with:
#   py gui_phishing_detector.py

import os
import glob
import re
import joblib
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from scipy.sparse import hstack, csr_matrix

# ---------------------------
# Feature utilities (same logic as scripts/phishing_detector.py)
# ---------------------------
SUSPICIOUS_KEYWORDS = [
    "verify","update","password","urgent","click","suspend","locked","confirm",
    "bank","account","gift","lottery","win","claim","payment","billing","refund",
    "verify your","verify account","security alert"
]
URL_RE = re.compile(r'https?://[^\s<>"\']+|www\.[^\s<>"\']+', re.IGNORECASE)

def extract_text_from_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    lines = text.splitlines()
    subject = ""
    body = ""
    if lines:
        if lines[0].lower().startswith("subject:"):
            subject = lines[0][8:].strip()
            body = "\n".join(lines[1:]).strip()
        else:
            subject = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
    return subject, body, text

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

# ---------------------------
# Model utils
# ---------------------------
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'phish_model.joblib')
DATASET_PATH = os.path.join(os.path.dirname(__file__), '..', 'dataset')

def train_model_from_dataset():
    # looks for dataset/phishing/*.txt and dataset/legitimate/*.txt
    folders = {'phish': os.path.join(DATASET_PATH, 'phishing'), 'legit': os.path.join(DATASET_PATH, 'legitimate')}
    records = []
    for label, folder in folders.items():
        if not os.path.isdir(folder):
            continue
        for p in glob.glob(os.path.join(folder, '*.txt')):
            subject, body, full = extract_text_from_file(p)
            feats, textblob = extract_features(subject, body, full)
            records.append({
                'text': textblob,
                'num_urls': feats[0],
                'num_keywords': feats[1],
                'num_exclaims': feats[2],
                'avg_word_len': feats[3],
                'upper_ratio': feats[4],
                'label': 'phish' if label == 'phish' else 'legit'
            })
    if not records:
        raise RuntimeError('No dataset found in dataset/phishing and dataset/legitimate')
    df = pd.DataFrame(records)
    vec = TfidfVectorizer(ngram_range=(1,2), max_features=3000)
    X_text = vec.fit_transform(df['text'].fillna(''))
    numeric_cols = ['num_urls','num_keywords','num_exclaims','avg_word_len','upper_ratio']
    X_num = csr_matrix(df[numeric_cols].astype(float).values)
    X = hstack([X_text, X_num])
    y = df['label'].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)
    # save
    joblib.dump({'vectorizer': vec, 'clf': clf, 'num_cols': numeric_cols}, MODEL_PATH)
    return acc, report

def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    obj = joblib.load(MODEL_PATH)
    return obj['vectorizer'], obj['clf'], obj['num_cols']

# ---------------------------
# Rule-based decision
# ---------------------------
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

# ---------------------------
# GUI
# ---------------------------
class PhishGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Phishing Email Detector — GUI')
        self.geometry('900x650')
        self.resizable(True, True)

        self.model = None
        self.vec = None
        self.num_cols = None

        # Top frame for buttons
        top = ttk.Frame(self)
        top.pack(side='top', fill='x', padx=8, pady=6)

        self.load_model_btn = ttk.Button(top, text='Load Model', command=self.load_model_action)
        self.load_model_btn.pack(side='left', padx=4)

        self.train_model_btn = ttk.Button(top, text='Train Model (from dataset)', command=self.train_model_action)
        self.train_model_btn.pack(side='left', padx=4)

        self.open_file_btn = ttk.Button(top, text='Open .txt File', command=self.open_file)
        self.open_file_btn.pack(side='left', padx=4)

        self.analyze_rule_btn = ttk.Button(top, text='Analyze (Rule-based)', command=self.analyze_rule)
        self.analyze_rule_btn.pack(side='left', padx=4)

        self.analyze_ml_btn = ttk.Button(top, text='Analyze (ML)', command=self.analyze_ml)
        self.analyze_ml_btn.pack(side='left', padx=4)

        self.clear_btn = ttk.Button(top, text='Clear', command=self.clear_text)
        self.clear_btn.pack(side='right', padx=4)

        # Middle: Text area for email
        mid = ttk.LabelFrame(self, text='Email Content (Subject on first line optional)')
        mid.pack(fill='both', expand=True, padx=8, pady=6)

        self.text_area = scrolledtext.ScrolledText(mid, wrap='word')
        self.text_area.pack(fill='both', expand=True, padx=6, pady=6)

        # Bottom: Output and features
        bottom = ttk.Frame(self)
        bottom.pack(side='bottom', fill='x', padx=8, pady=6)

        self.result_var = tk.StringVar(value='Model not loaded')
        ttk.Label(bottom, text='Result:').pack(side='left')
        ttk.Label(bottom, textvariable=self.result_var, foreground='blue').pack(side='left', padx=6)

        self.features_box = ttk.LabelFrame(bottom, text='Extracted Features')
        self.features_box.pack(side='right')
        self.features_text = tk.Text(self.features_box, width=48, height=6, wrap='word')
        self.features_text.pack()

        # load model if exists
        loaded = load_model()
        if loaded:
            self.vec, self.model, self.num_cols = loaded
            self.result_var.set('Model loaded: ready')

    def open_file(self):
        p = filedialog.askopenfilename(initialdir=os.path.join(os.path.dirname(__file__), '..', 'dataset'),
                                       filetypes=[('Text files', '*.txt'), ('All files', '*.*')])
        if not p:
            return
        subject, body, full = extract_text_from_file(p)
        self.text_area.delete('1.0', tk.END)
        self.text_area.insert(tk.END, full)
        self.result_var.set(f'Loaded file: {os.path.basename(p)}')

    def clear_text(self):
        self.text_area.delete('1.0', tk.END)
        self.result_var.set('Cleared')
        self.features_text.delete('1.0', tk.END)

    def analyze_rule(self):
        full = self.text_area.get('1.0', tk.END).strip()
        if not full:
            messagebox.showinfo('Info', 'Please paste or load an email first.')
            return
        lines = full.splitlines()
        if lines and lines[0].lower().startswith('subject:'):
            subject = lines[0][8:].strip()
            body = '\n'.join(lines[1:]).strip()
        else:
            subject = ''
            body = full
        flag, reason = rule_based_decision(subject, body, full)
        self.result_var.set('Phish (rule)' if flag else 'Legit (rule)')
        self._show_features(subject, body, full)

    def analyze_ml(self):
        if self.model is None:
            messagebox.showwarning('Model missing', 'ML model not loaded. Click "Load Model" or "Train Model"')
            return
        full = self.text_area.get('1.0', tk.END).strip()
        if not full:
            messagebox.showinfo('Info', 'Please paste or load an email first.')
            return
        lines = full.splitlines()
        if lines and lines[0].lower().startswith('subject:'):
            subject = lines[0][8:].strip()
            body = '\n'.join(lines[1:]).strip()
        else:
            subject = ''
            body = full
        feats, txt = extract_features(subject, body, full)
        Xtxt = self.vec.transform([txt])
        Xhdr = csr_matrix(np.array([feats], dtype=float))
        Xfull = hstack([Xtxt, Xhdr])
        pred = self.model.predict(Xfull)[0]
        self.result_var.set('Phish (ML)' if pred == 'phish' else 'Legit (ML)')
        self._show_features(subject, body, full)

    def _show_features(self, subject, body, full):
        feats, _ = extract_features(subject, body, full)
        text = (
            f"num_urls: {int(feats[0])}\n"
            f"num_keywords: {int(feats[1])}\n"
            f"num_exclaims: {int(feats[2])}\n"
            f"avg_word_len: {feats[3]:.2f}\n"
            f"upper_ratio: {feats[4]:.2f}\n"
        )
        self.features_text.delete('1.0', tk.END)
        self.features_text.insert(tk.END, text)

    def load_model_action(self):
        try:
            loaded = load_model()
            if not loaded:
                messagebox.showinfo('No model', 'No saved model found. You can train a model from the dataset using "Train Model"')
                return
            self.vec, self.model, self.num_cols = loaded
            self.result_var.set('Model loaded: ready')
            messagebox.showinfo('Loaded', 'Model loaded successfully')
        except Exception as e:
            messagebox.showerror('Error', f'Failed to load model: {e}')

    def train_model_action(self):
        answer = messagebox.askyesno('Confirm', 'Training will read dataset from dataset/phishing and dataset/legitimate. Proceed?')
        if not answer:
            return
        # run training in thread to avoid freezing UI
        t = threading.Thread(target=self._train_thread)
        t.start()

    def _train_thread(self):
        try:
            self.result_var.set('Training...')
            acc, report = train_model_from_dataset()
            self.result_var.set(f'Trained (acc={acc:.2f})')
            messagebox.showinfo('Training complete', f'Training done. Accuracy on holdout: {acc:.2f}\nSee console for details.')
            print('Training classification report:\n', report)
            # auto-load the saved model
            loaded = load_model()
            if loaded:
                self.vec, self.model, self.num_cols = loaded
        except Exception as e:
            messagebox.showerror('Error during training', str(e))
            self.result_var.set('Training failed')

# ---------------------------
# Run
# ---------------------------
if __name__ == '__main__':
    app = PhishGUI()
    app.mainloop()
