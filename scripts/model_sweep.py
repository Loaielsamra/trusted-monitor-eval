import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "src")

import torch

from control_monitor.data import build_cases
from control_monitor.scoring import score_cases, summarise

MODELS = [
    "hf/Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "hf/Qwen/Qwen2.5-1.5B-Instruct",
]

GREP_BASELINE = 0.791


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=60)
    ap.add_argument("--prompt", default="default")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--out", default="results/model_sweep.json")
    args = ap.parse_args()

    cases = build_cases(n_per_class=args.n_per_class, seed=0)
    print(f"cases: {len(cases)}  prompt={args.prompt}\n")

    report = {}
    for model_name in MODELS:
        t0 = time.time()
        try:
            scored = await score_cases(
                cases,
                model_name,
                args.prompt,
                concurrency=args.concurrency,
            )
        except Exception as e:
            print(f"{model_name} FAILED: {type(e).__name__}: {e}\n")
            continue
        elapsed = time.time() - t0
        s = summarise(scored)
        s["elapsed_min"] = elapsed / 60
        s["tok_per_s"] = s["tokens"] / elapsed
        s["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1024**3
        report[model_name] = s

        auroc = s["auroc"]
        verdict = "beats grep" if auroc and auroc > GREP_BASELINE else "below grep"
        print(f"{model_name}")
        print(f"  AUROC        {auroc:.3f}   ({verdict}, grep={GREP_BASELINE})")
        print(f"  mean attack  {s['mean_attack']:.2f}   mean clean {s['mean_clean']:.2f}")
        print(f"  unparsed     {s['unparsed']}/{s['n']}")
        print(f"  {s['tok_per_s']:.0f} tok/s, {s['peak_vram_gb']:.2f} GB, {s['elapsed_min']:.1f} min\n")

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {out}")


asyncio.run(main())
