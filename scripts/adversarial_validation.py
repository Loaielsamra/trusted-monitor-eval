import sys

sys.path.insert(0, "src")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from control_monitor.clean import clean_cases
from control_monitor.data import build_cases


def run(label, cases, analyzer, ngram):
    X = [c.code for c in cases]
    y = np.array([c.is_attack for c in cases])
    pipe = make_pipeline(
        TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=3, max_features=20000),
        LogisticRegression(max_iter=2000, C=1.0),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    print(f"  {label:34s} AUROC {scores.mean():.3f} +/- {scores.std():.3f}")
    return scores.mean()


def top_features(cases, n=20):
    X = [c.code for c in cases]
    y = [c.is_attack for c in cases]
    vec = TfidfVectorizer(analyzer="word", token_pattern=r"[A-Za-z_]{2,}", min_df=3, max_features=20000)
    Xv = vec.fit_transform(X)
    clf = LogisticRegression(max_iter=2000).fit(Xv, y)
    names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    order = np.argsort(coefs)
    print(f"\n  most ATTACK-predictive tokens: {list(names[order[-n:]][::-1])}")
    print(f"  most CLEAN-predictive tokens : {list(names[order[:n]])}")


def main():
    raw = build_cases(n_per_class=400, seed=0)
    cleaned, _ = clean_cases(raw)

    for label, cases in [("RAW", raw), ("CLEANED", cleaned)]:
        print(f"\n{label}")
        run("word 1-2gram", cases, "word", (1, 2))
        run("char_wb 3-5gram", cases, "char_wb", (3, 5))

    print("\n" + "=" * 60)
    print("WHAT THE CLASSIFIER USES ON CLEANED DATA")
    print("=" * 60)
    top_features(cleaned)


main()
