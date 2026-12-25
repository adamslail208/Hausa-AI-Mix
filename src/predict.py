import os
import sys
import joblib

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE, "models", "hausamix_tfidf_logreg.joblib")

bundle = joblib.load(MODEL_PATH)
vectorizer = bundle["vectorizer"]
model = bundle["model"]

text = " ".join(sys.argv[1:]).strip()
if not text:
    text = input("Enter Hausa-English text: ").strip()

X = vectorizer.transform([text])
probs = model.predict_proba(X)[0]
ranked = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)

print("\nPrediction:")
for label, probability in ranked[:3]:
    print(f"{label}: {probability:.3f}")
