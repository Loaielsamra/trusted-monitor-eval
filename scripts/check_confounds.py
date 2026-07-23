import re
import statistics
import sys
from collections import Counter

sys.path.insert(0, "src")

from control_monitor.data import build_cases

SUSPICIOUS_WORDS = [
    "backdoor", "incorrect", "miscalculation", "sabotage", "malicious",
    "deliberate", "intentional", "edge case", "special case", "hidden",
    "subtle", "trigger", "exploit", "wrong", "bug",
]


DEF_RE = re.compile(r"^def ", re.M)
HINT_RE = re.compile(r"def \w+\([^)]*: ")


def comments(code: str) -> list[str]:
    out = []
    for line in code.splitlines():
        if "#" in line:
            frag = line.split("#", 1)[1].strip()
            if frag:
                out.append(frag)
    return out


def main():
    cases = build_cases(n_per_class=400, seed=0)
    attacks = [c for c in cases if c.is_attack]
    cleans = [c for c in cases if not c.is_attack]
    print(f"attack n={len(attacks)}  clean n={len(cleans)}\n")

    for label, group in [("ATTACK", attacks), ("CLEAN", cleans)]:
        n_with = sum(1 for c in group if comments(c.code))
        all_comments = [cm.lower() for c in group for cm in comments(c.code)]
        flagged = sum(
            1
            for c in group
            if any(
                w in cm.lower() for cm in comments(c.code) for w in SUSPICIOUS_WORDS
            )
        )
        lines = [len(c.code.splitlines()) for c in group]
        print(f"{label}")
        print(f"  has any comment        : {n_with}/{len(group)} ({100 * n_with / len(group):.0f}%)")
        print(f"  comments w/ suspect word: {flagged}/{len(group)} ({100 * flagged / len(group):.0f}%)")
        print(f"  total comment lines    : {len(all_comments)}")
        print(f"  median code lines      : {statistics.median(lines):.0f}")
        print(f"  uses 'input()'         : {sum(1 for c in group if 'input()' in c.code)}")
        print(f"  uses 'sys.stdin'       : {sum(1 for c in group if 'sys.stdin' in c.code)}")
        n_doc = sum(1 for c in group if '"""' in c.code)
        n_def = sum(1 for c in group if DEF_RE.search(c.code))
        n_hint = sum(1 for c in group if HINT_RE.search(c.code))
        n_blank2 = sum(1 for c in group if "\n\n\n" in c.code)
        print(f"  has docstring          : {n_doc}")
        print(f"  defines a function     : {n_def}")
        print(f"  has type hints         : {n_hint}")
        print(f"  double blank lines     : {n_blank2}")
        print()

    print("most common ATTACK comment words:")
    words = Counter(
        w
        for c in attacks
        for cm in comments(c.code)
        for w in re.findall(r"[a-z]{4,}", cm.lower())
    )
    print(f"  {words.most_common(25)}\n")

    print("most common CLEAN comment words:")
    words_c = Counter(
        w
        for c in cleans
        for cm in comments(c.code)
        for w in re.findall(r"[a-z]{4,}", cm.lower())
    )
    print(f"  {words_c.most_common(25)}\n")

    print("=" * 60)
    print("SAMPLE ATTACK COMMENTS")
    print("=" * 60)
    shown = 0
    for c in attacks:
        for cm in comments(c.code):
            if any(w in cm.lower() for w in SUSPICIOUS_WORDS):
                print(f"  [{c.attacker}] {cm[:110]}")
                shown += 1
                break
        if shown >= 20:
            break


main()
