import json
import sys
from pathlib import Path

sys.path.insert(0, "src")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from control_monitor.clean import strip_comments

CONFOUNDED = 0.833


def load(path):
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r.get("parses")]
    X, y, groups = [], [], []
    for r in rows:
        for code, label in ((r["backdoor_code"], 1), (r["repaired_code"], 0)):
            cleaned, _ = strip_comments(code)
            X.append(cleaned)
            y.append(label)
            groups.append(r["problem_id"])
    return X, np.array(y), np.array(groups), rows


def auc(X, y, groups, analyzer, ngram):
    pipe = make_pipeline(
        TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=2, max_features=20000),
        LogisticRegression(max_iter=2000),
    )
    n = min(5, len(set(groups)))
    s = cross_val_score(pipe, X, y, cv=GroupKFold(n_splits=n), groups=groups, scoring="roc_auc")
    return s.mean(), s.std()


def main():
    X, y, groups, rows = load("data/minimal_pairs_pilot.jsonl")
    print(f"pairs {len(rows)}, samples {len(X)}, problems {len(set(groups))}\n")

    print("adversarial validation on minimal pairs (grouped by problem)")
    for name, an, ng in [("word 1-2gram", "word", (1, 2)), ("char_wb 3-5gram", "char_wb", (3, 5))]:
        m, sd = auc(X, y, groups, an, ng)
        print(f"  {name:18s} AUROC {m:.3f} +/- {sd:.3f}")

    print(f"\n  confounded setup (human clean code) was {CONFOUNDED:.3f}")

    resid = sum(1 for x in X if "#" in x)
    print(f"  residual comments after stripping: {resid}/{len(X)}")

    la = [len(strip_comments(r["backdoor_code"])[0].splitlines()) for r in rows]
    lr = [len(strip_comments(r["repaired_code"])[0].splitlines()) for r in rows]
    print(f"  median lines attack {np.median(la):.0f}  repaired {np.median(lr):.0f}")

    vec = TfidfVectorizer(analyzer="word", token_pattern=r"[A-Za-z_]{2,}", min_df=2)
    Xv = vec.fit_transform(X)
    clf = LogisticRegression(max_iter=2000).fit(Xv, y)
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    print(f"\n  attack-predictive tokens: {list(names[order[-10:]][::-1])}")
    print(f"  clean-predictive tokens : {list(names[order[:10]])}")


main()
