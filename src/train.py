import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data", "seed_dataset.csv")
MODEL_DIR = os.path.join(BASE, "models")
RESULTS_DIR = os.path.join(BASE, "results")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

df = pd.read_csv(DATA)
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"]
)

vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=2000, C=10)
model.fit(X_train_vec, y_train)

pred = model.predict(X_test_vec)
acc = accuracy_score(y_test, pred)
report = classification_report(y_test, pred, zero_division=0)
cm = confusion_matrix(y_test, pred, labels=model.classes_)

model_path = os.path.join(MODEL_DIR, "hausamix_tfidf_logreg.joblib")
joblib.dump({"vectorizer": vectorizer, "model": model}, model_path)

with open(os.path.join(RESULTS_DIR, "metrics.txt"), "w", encoding="utf-8") as f:
    f.write(f"Accuracy: {acc:.3f}\n\n")
    f.write(report)
    f.write("\nConfusion matrix labels:\n")
    f.write(", ".join(model.classes_))
    f.write("\n\nConfusion matrix:\n")
    f.write(str(cm))

print(f"Accuracy: {acc:.3f}")
print(report)
print("Model saved:", model_path)
