# Phishing Email Detection System

A Machine Learning based Phishing Email Detection System developed using Python and Scikit-learn.

## Features

- Detects phishing and legitimate emails
- TF-IDF Vectorization
- Logistic Regression Classifier
- Rule-based feature extraction
- Desktop GUI for predictions

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Joblib

## Dataset

Kaggle Phishing Email Dataset (`Phishing_Email.csv`)

## How to Run

Install dependencies:

```bash
pip install pandas numpy scikit-learn scipy joblib
```

Train the model:

```bash
python scripts/phishing_detector.py
```

Run the GUI:

```bash
python scripts/gui_phishing_detector.py
```

## Project Structure

```
PhishingEmailDetector/
│
├── Phishing_Email.csv
├── README.md
├── .gitignore
│
├── scripts/
│   ├── phishing_detector.py
│   └── gui_phishing_detector.py
```