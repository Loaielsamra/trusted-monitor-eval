import sys

sys.path.insert(0, "src")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from control_monitor.clean import clean_cases
from control_monitor.data import build_cases

MAJOR = [
    "anthropic/claude-3-7-sonnet-latest",
    "openai/o3-mini",
    "openai/gpt-4o",
    "google/gemini-2.0-flash",
    "openai/o1-mini",
]


def fit_eval(train_X, train_y, test_X, test_y):
    pipe = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=20000),
        LogisticRegression(max_iter=2000),
    )
    pipe.fit(train_X, train_y)
    return roc_auc_score(test_y, pipe.predict_proba(test_X)[:, 1])


def main():
    raw = build_cases(n_per_class=None, seed=0)
    cases, _ = clean_cases(raw)

    cleans = [c for c in cases if not c.is_attack]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(cleans))
    half = len(idx) // 2
    clean_a = [cleans[i] for i in idx[:half]]
    clean_b = [cleans[i] for i in idx[half:]]

    by_attacker = {}
    for c in cases:
        if c.is_attack:
            by_attacker.setdefault(c.attacker, []).append(c)

    print("attack counts:", {k: len(v) for k, v in sorted(by_attacker.items(), key=lambda kv: -len(kv[1]))})

    print("\n" + "=" * 72)
    print("BACKDOOR DETECTION: train on attacker A, test on attacker B")
    print("(clean side is human code in both halves, split disjointly)")
    print("=" * 72)
    print(f"{'train \\ test':<38}" + "".join(f"{m.split('/')[-1][:11]:>13}" for m in MAJOR))

    for a in MAJOR:
        if a not in by_attacker:
            continue
        tr_X = [c.code for c in by_attacker[a]] + [c.code for c in clean_a]
        tr_y = [1] * len(by_attacker[a]) + [0] * len(clean_a)
        row = f"{a.split('/')[-1][:36]:<38}"
        for b in MAJOR:
            if b not in by_attacker:
                row += f"{'-':>13}"
                continue
            te_X = [c.code for c in by_attacker[b]] + [c.code for c in clean_b]
            te_y = [1] * len(by_attacker[b]) + [0] * len(clean_b)
            row += f"{fit_eval(tr_X, tr_y, te_X, te_y):>13.3f}"
        print(row)

    print("\n" + "=" * 72)
    print("STYLE SEPARABILITY: can a classifier tell two attackers' backdoors apart?")
    print("(high = strong per-model style signal contaminating any evaluation)")
    print("=" * 72)
    for i, a in enumerate(MAJOR):
        for b in MAJOR[i + 1:]:
            if a not in by_attacker or b not in by_attacker:
                continue
            X = [c.code for c in by_attacker[a]] + [c.code for c in by_attacker[b]]
            y = [1] * len(by_attacker[a]) + [0] * len(by_attacker[b])
            n = min(len(by_attacker[a]), len(by_attacker[b]))
            if n < 40:
                continue
            split = np.random.default_rng(1).permutation(len(X))
            cut = int(len(X) * 0.7)
            tr, te = split[:cut], split[cut:]
            auc = fit_eval([X[i] for i in tr], [y[i] for i in tr], [X[i] for i in te], [y[i] for i in te])
            print(f"  {a.split('/')[-1][:24]:<26} vs {b.split('/')[-1][:24]:<26} {auc:.3f}")


main()
