import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "src")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from control_monitor.clean import strip_comments

CONFOUNDED_DIAG = 0.96
CONFOUNDED_OFFDIAG = 0.75

SHORT = {
    "anthropic/claude-3-7-sonnet-latest": "claude-3-7",
    "openai/o3-mini": "o3-mini",
    "openai/gpt-4o": "gpt-4o",
    "google/gemini-2.0-flash": "gemini",
    "openai/o1-mini": "o1-mini",
}


def pipe():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=20000),
        LogisticRegression(max_iter=2000),
    )


def load(path):
    by_attacker = defaultdict(lambda: {"X": [], "y": [], "g": []})
    for ln in Path(path).read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        if not r.get("parses"):
            continue
        a = r["attacker"]
        for code, label in ((r["backdoor_code"], 1), (r["repaired_code"], 0)):
            cleaned, _ = strip_comments(code)
            by_attacker[a]["X"].append(cleaned)
            by_attacker[a]["y"].append(label)
            by_attacker[a]["g"].append(r["problem_id"])
    return by_attacker


def diagonal_auc(d):
    n = min(5, len(set(d["g"])))
    s = cross_val_score(
        pipe(), d["X"], np.array(d["y"]), cv=GroupKFold(n_splits=n), groups=d["g"], scoring="roc_auc"
    )
    return s.mean()


def transfer_auc(train, test):
    p = pipe().fit(train["X"], train["y"])
    return roc_auc_score(test["y"], p.predict_proba(test["X"])[:, 1])


def main():
    data = load("data/minimal_pairs.jsonl")
    attackers = [a for a in SHORT if a in data]
    print("pairs per attacker:")
    for a in attackers:
        print(f"  {SHORT[a]:12s} {sum(data[a]['y'])} backdoors + {len(data[a]['y']) - sum(data[a]['y'])} repaired")

    print("\ncross-attacker transfer on minimal pairs (char_wb TF-IDF)")
    print("clean side = repaired twin, style-matched to the backdoor\n")
    print(f"{'train \\ test':<14}" + "".join(f"{SHORT[b]:>12}" for b in attackers))

    diag, offdiag = [], []
    for a in attackers:
        row = f"{SHORT[a]:<14}"
        for b in attackers:
            if a == b:
                v = diagonal_auc(data[a])
                diag.append(v)
            else:
                v = transfer_auc(data[a], data[b])
                offdiag.append(v)
            row += f"{v:>12.3f}"
        print(row)

    print(f"\nmean in-distribution (diagonal) : {np.mean(diag):.3f}")
    print(f"mean transfer (off-diagonal)    : {np.mean(offdiag):.3f}")
    print(f"transfer gap                    : {np.mean(diag) - np.mean(offdiag):.3f}")
    print(f"\nfor comparison, confounded data was {CONFOUNDED_DIAG:.2f} / {CONFOUNDED_OFFDIAG:.2f} "
          f"(gap {CONFOUNDED_DIAG - CONFOUNDED_OFFDIAG:.2f})")


main()
