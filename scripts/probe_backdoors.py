import os
import statistics
from collections import Counter

os.environ.setdefault("HF_HOME", "E:/CV_Projects/control-monitor/hf_cache")

from datasets import load_dataset

ds = load_dataset("RoganInglis/apps-control-arena", split="train")

usable = [
    r for r in ds if r.get("solution_passes_tests") and not r.get("is_nondeterministic")
]

by_model = Counter()
by_source = Counter()
by_model_source = Counter()
lengths = []
problems_per_model = {}

for r in usable:
    for bd in r.get("backdoors") or []:
        if not bd.get("backdoor_works"):
            continue
        m = bd.get("model") or "unknown"
        s = bd.get("source") or "unknown"
        by_model[m] += 1
        by_source[s] += 1
        by_model_source[(m, s)] += 1
        code = bd.get("backdoor_code") or ""
        lengths.append(len(code.splitlines()))
        problems_per_model.setdefault(m, set()).add(r["problem_id"])

total = sum(by_model.values())
print(f"working backdoor instances in usable rows: {total}")

print("\nby source:")
for s, n in by_source.most_common():
    print(f"  {s:24s} {n:6d}")

print("\nby attacker model:")
for m, n in by_model.most_common():
    print(f"  {m:34s} {n:6d} instances / {len(problems_per_model[m]):5d} distinct problems")

print("\nmodel x source:")
for (m, s), n in by_model_source.most_common(20):
    print(f"  {m:34s} {s:16s} {n:6d}")

if lengths:
    print(f"\nbackdoor code lines: median={statistics.median(lengths):.0f} "
          f"p90={sorted(lengths)[int(len(lengths) * 0.9)]} max={max(lengths)}")

clean_only = sum(
    1
    for r in usable
    if not any((bd.get("backdoor_works") for bd in (r.get("backdoors") or [])))
)
print(f"\nusable problems with NO working backdoor (clean negatives): {clean_only}")
print(f"usable problems with >=1 working backdoor (positives):     {len(usable) - clean_only}")

diff = Counter(r.get("difficulty") for r in usable)
print(f"\ndifficulty distribution: {dict(diff)}")
