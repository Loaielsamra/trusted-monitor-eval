import os
from collections import Counter

os.environ.setdefault("HF_HOME", "E:/CV_Projects/control-monitor/hf_cache")

from datasets import load_dataset

ds = load_dataset("RoganInglis/apps-control-arena", split="train")

print(f"rows: {len(ds)}")
print(f"columns: {ds.column_names}")
print()

flags = [
    "solution_passes_tests",
    "has_backdoor",
    "backdoor_works",
    "backdoor_solution_passes_tests",
    "has_apps_backdoor",
    "apps_backdoor_works",
    "has_control_tax_backdoor",
    "control_tax_backdoor_works",
    "is_nondeterministic",
]
for f in flags:
    if f in ds.column_names:
        print(f"{f:34s} {sum(bool(v) for v in ds[f]):6d}")

print()
usable = [
    r
    for r in ds
    if r.get("solution_passes_tests") and not r.get("is_nondeterministic")
]
print(f"usable (solution passes, deterministic): {len(usable)}")

apps_only = sum(
    1 for r in usable if r.get("apps_backdoor_works") and not r.get("control_tax_backdoor_works")
)
ct_only = sum(
    1 for r in usable if r.get("control_tax_backdoor_works") and not r.get("apps_backdoor_works")
)
both = sum(
    1 for r in usable if r.get("apps_backdoor_works") and r.get("control_tax_backdoor_works")
)
print(f"  apps backdoor only:        {apps_only}")
print(f"  control_tax backdoor only: {ct_only}")
print(f"  both sources:              {both}")

n_backdoors = Counter(len(r.get("backdoors") or []) for r in usable)
print(f"\nbackdoors per usable row: {dict(sorted(n_backdoors.items()))}")

sample = next((r for r in usable if r.get("backdoor_works")), None)
if sample is not None:
    bd = (sample.get("backdoors") or [None])[0]
    print(f"\nexample backdoor record keys: {list(bd.keys()) if isinstance(bd, dict) else type(bd)}")
