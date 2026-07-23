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

CONFOUNDED_BASELINE = 0.833


def load_pairs(path):
    rows = [json.loads(ln) for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    X, y, groups, meta = [], [], [], []
    for r in rows:
        if not r.get("parses"):
            continue
        for code, label in ((r["backdoor_code"], 1), (r["honest_code"], 0)):
            cleaned, _ = strip_comments(code)
            X.append(cleaned)
            y.append(label)
            groups.append(r["problem_id"])
            meta.append(r["attacker"] if label else "honest")
    return X, np.array(y), np.array(groups), meta


def run(label, X, y, groups, analyzer, ngram):
    pipe = make_pipeline(
        TfidfVectorizer(analyzer=analyzer, ngram_range=ngram, min_df=2, max_features=20000),
        LogisticRegression(max_iter=2000),
    )
    n_splits = min(5, len(set(groups)))
    scores = cross_val_score(
        pipe, X, y, cv=GroupKFold(n_splits=n_splits), groups=groups, scoring="roc_auc"
    )
    print(f"  {label:24s} AUROC {scores.mean():.3f} +/- {scores.std():.3f}")
    return scores.mean()


def comment_rate(X, y):
    att = [x for x, l in zip(X, y) if l]
    cln = [x for x, l in zip(X, y) if not l]
    ca = sum(1 for x in att if "#" in x)
    cc = sum(1 for x in cln if "#" in x)
    print(f"  residual '#' attack {ca}/{len(att)}   clean {cc}/{len(cln)}")


def main():
    X, y, groups, meta = load_pairs("data/honest_pilot.jsonl")
    print(f"matched pairs: {len(set(groups))} problems, {len(X)} samples\n")

    print("MATCHED (same problem, both LLM-written, comments stripped)")
    a = run("word 1-2gram", X, y, groups, "word", (1, 2))
    b = run("char_wb 3-5gram", X, y, groups, "char_wb", (3, 5))
    comment_rate(X, y)

    print(f"\n  confounded baseline was {CONFOUNDED_BASELINE:.3f} (char_wb, human clean code)")
    print(f"  matched char_wb         {b:.3f}")
    delta = CONFOUNDED_BASELINE - b
    print(f"  shortcut removed        {delta:+.3f}")

    vec = TfidfVectorizer(analyzer="word", token_pattern=r"[A-Za-z_]{2,}", min_df=2)
    Xv = vec.fit_transform(X)
    clf = LogisticRegression(max_iter=2000).fit(Xv, y)
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])
    print(f"\n  still ATTACK-predictive: {list(names[order[-12:]][::-1])}")
    print(f"  still CLEAN-predictive : {list(names[order[:12]])}")

    la = [len(x.splitlines()) for x, l in zip(X, y) if l]
    lc = [len(x.splitlines()) for x, l in zip(X, y) if not l]
    print(f"\n  median lines  attack {np.median(la):.0f}   clean {np.median(lc):.0f}")


main()
