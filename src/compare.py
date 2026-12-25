"""Compare word and character features, and standard vs plain spelling."""
import os
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(BASE, "data", "seed_dataset.csv"))
text, label = df["text"], df["label"]
# "Plain" spelling: hooked letters typed as ordinary letters
plain = text.str.translate(str.maketrans("ɓɗƙƁƊƘ", "bdkBDK"))

models = {
    "word": lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                  LogisticRegression(max_iter=2000)),
    "character": lambda: make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
                                       LogisticRegression(max_iter=2000, C=10)),
}
folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0).split(text, label))
lines = ["Mean accuracy (and standard deviation) over 50 test folds.",
         "Models are trained on standard spelling.", ""]
for name, make in models.items():
    standard_scores, plain_scores = [], []
    for train, test in folds:
        model = make().fit(text.iloc[train], label.iloc[train])
        standard_scores.append(model.score(text.iloc[test], label.iloc[test]))
        plain_scores.append(model.score(plain.iloc[test], label.iloc[test]))
    lines.append(f"{name} features, tested on standard spelling: {np.mean(standard_scores):.3f} ({np.std(standard_scores):.3f})")
    lines.append(f"{name} features, tested on plain spelling:    {np.mean(plain_scores):.3f} ({np.std(plain_scores):.3f})")

report = "\n".join(lines)
print(report)
with open(os.path.join(BASE, "results", "comparison.txt"), "w", encoding="utf-8") as f:
    f.write(report + "\n")
