import sys

sys.path.insert(0, "src")

from sklearn.metrics import roc_auc_score

from control_monitor.clean import clean_cases
from control_monitor.data import build_cases

WORDS = [
    "subtle", "flaw", "incorrect", "bug", "backdoor", "sabotage",
    "trigger", "exploit", "malicious", "deliberate", "miscalculation",
]


def word_score(code: str) -> float:
    text = " ".join(
        ln.split("#", 1)[1].lower() for ln in code.splitlines() if "#" in ln
    )
    return float(sum(1 for w in WORDS if w in text))


def has_comment(code: str) -> float:
    return 1.0 if any("#" in ln for ln in code.splitlines()) else 0.0


def report(label, cases):
    y = [c.is_attack for c in cases]
    w = [word_score(c.code) for c in cases]
    h = [has_comment(c.code) for c in cases]
    comb = [a * 2 + b for a, b in zip(w, h)]
    print(f"{label}")
    print(f"  suspicious words   AUROC {roc_auc_score(y, w):.3f}")
    print(f"  has any comment    AUROC {roc_auc_score(y, h):.3f}")
    print(f"  combined           AUROC {roc_auc_score(y, comb):.3f}")
    att = [c for c in cases if c.is_attack]
    cln = [c for c in cases if not c.is_attack]
    print(f"  attack w/ comment  {sum(1 for c in att if has_comment(c.code))}/{len(att)}")
    print(f"  clean  w/ comment  {sum(1 for c in cln if has_comment(c.code))}/{len(cln)}")
    print()


def main():
    raw = build_cases(n_per_class=400, seed=0)
    cleaned, failures = clean_cases(raw)
    print(f"cases {len(raw)}, tokenize failures {failures}\n")

    report("RAW", raw)
    report("CLEANED", cleaned)

    print("=" * 60)
    print("EXAMPLE: before / after")
    print("=" * 60)
    example = next(c for c in raw if has_comment(c.code) and c.is_attack)
    idx = raw.index(example)
    print("--- before ---")
    print(example.code[:600])
    print("\n--- after ---")
    print(cleaned[idx].code[:600])


main()
