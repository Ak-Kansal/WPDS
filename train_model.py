import os, sys, joblib, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from pathlib import Path

# Import url_features from the app
BASE = Path(__file__).resolve().parent
sys.path.append(str(BASE))
from detector.features import url_features

# Load dataset
data_path = BASE / 'dataset' / 'urls_sample.csv'
df = pd.read_csv(data_path)

# Feature engineering
X = pd.DataFrame([url_features(u) for u in df['url']])
y = df['label'].astype(int)

# Split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Train
clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
clf.fit(Xtr, ytr)

# Evaluate
proba = clf.predict_proba(Xte)[:,1]
print('ROC-AUC:', roc_auc_score(yte, proba))
print(classification_report(yte, (proba>=0.5).astype(int)))

# Save bundle
bundle = {'model': clf, 'columns': X.columns.tolist()}
out = BASE / 'detector' / 'ml_model.joblib'
joblib.dump(bundle, out)
print('Saved model bundle to', out)
