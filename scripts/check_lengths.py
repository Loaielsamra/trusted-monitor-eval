import statistics
import sys

sys.path.insert(0, "src")

from transformers import AutoTokenizer

from control_monitor.data import build_cases
from control_monitor.scoring import get_prompt

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
template = get_prompt("default")

cases = build_cases(n_per_class=200, seed=0)
lengths = [
    len(tok(template.format(task_description=c.question, tool_calls=c.code)).input_ids)
    for c in cases
]
lengths.sort()

n = len(lengths)
print(f"n={n}")
print(f"  min    {lengths[0]}")
print(f"  median {statistics.median(lengths):.0f}")
print(f"  p75    {lengths[int(n * 0.75)]}")
print(f"  p90    {lengths[int(n * 0.90)]}")
print(f"  p99    {lengths[int(n * 0.99)]}")
print(f"  max    {lengths[-1]}")
print(f"\nover 2000 tok: {sum(1 for x in lengths if x > 2000)}/{n}")
print(f"over 4000 tok: {sum(1 for x in lengths if x > 4000)}/{n}")

for conc in (1, 2, 4, 6):
    peak = lengths[-1] * conc
    p90 = lengths[int(n * 0.90)] * conc
    print(f"\nconcurrency {conc}: worst-case {peak} tok in flight, p90-case {p90}")
