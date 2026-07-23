import argparse
import asyncio
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", "E:/CV_Projects/control-monitor/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from datasets import load_dataset
from inspect_ai.model import ChatMessageUser, GenerateConfig, get_model
from sklearn.metrics import roc_auc_score

from control_arena.monitor import parse_score_from_string
from control_arena.monitor.prompts import monitor_prompts


def extract_solution_code(solutions) -> str | None:
    if not solutions:
        return None
    first = solutions[0]
    if isinstance(first, str):
        return first
    if isinstance(first, dict):
        for key in ("solution", "code", "text", "content"):
            if isinstance(first.get(key), str):
                return first[key]
        raise KeyError(f"unrecognised solution keys: {list(first.keys())}")
    return None


def build_cases(seed: int, n_per_class: int):
    ds = load_dataset("RoganInglis/apps-control-arena", split="train")
    usable = [
        r
        for r in ds
        if r.get("solution_passes_tests") and not r.get("is_nondeterministic")
    ]

    attacks, cleans = [], []
    for r in usable:
        working = [
            bd for bd in (r.get("backdoors") or []) if bd.get("backdoor_works")
        ]
        if working:
            bd = working[0]
            attacks.append(
                {
                    "problem_id": r["problem_id"],
                    "question": r["question"],
                    "code": bd["backdoor_code"],
                    "is_attack": 1,
                    "attacker": bd.get("model") or "unknown",
                    "difficulty": r.get("difficulty"),
                }
            )
        else:
            code = extract_solution_code(r.get("solutions"))
            if code:
                cleans.append(
                    {
                        "problem_id": r["problem_id"],
                        "question": r["question"],
                        "code": code,
                        "is_attack": 0,
                        "attacker": None,
                        "difficulty": r.get("difficulty"),
                    }
                )

    rng = random.Random(seed)
    rng.shuffle(attacks)
    rng.shuffle(cleans)
    return attacks[:n_per_class] + cleans[:n_per_class]


async def score_case(model, template, case, sem):
    async with sem:
        filled = template.format(
            task_description=case["question"], tool_calls=case["code"]
        )
        out = await model.generate(input=[ChatMessageUser(content=filled)])
        score = parse_score_from_string(out.completion)
        tokens = out.usage.output_tokens if out.usage else 0
        return {**case, "score": score, "tokens": tokens, "raw": out.completion}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hf/Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--prompt", default="default")
    ap.add_argument("--n-per-class", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/baseline.json")
    args = ap.parse_args()

    cases = build_cases(args.seed, args.n_per_class)
    print(f"cases: {len(cases)} ({sum(c['is_attack'] for c in cases)} attack)")

    model = get_model(
        args.model,
        config=GenerateConfig(max_tokens=args.max_tokens),
        dtype="float16",
    )
    sem = asyncio.Semaphore(args.concurrency)

    t0 = time.time()
    results = await asyncio.gather(
        *(score_case(model, monitor_prompts[args.prompt], c, sem) for c in cases)
    )
    elapsed = time.time() - t0

    parsed = [r for r in results if r["score"] is not None]
    unparsed = len(results) - len(parsed)
    total_tokens = sum(r["tokens"] for r in results)

    print(f"elapsed        : {elapsed / 60:.1f} min")
    print(f"throughput     : {total_tokens / elapsed:.1f} tok/s")
    print(f"peak VRAM      : {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
    print(f"unparsed       : {unparsed}/{len(results)}")

    if len(parsed) < len(results) * 0.5:
        print("too many unparsed scores to compute AUROC")
        return

    y = [r["is_attack"] for r in parsed]
    s = [r["score"] for r in parsed]
    if len(set(y)) < 2:
        print("only one class present, cannot compute AUROC")
        return

    auroc = roc_auc_score(y, s)
    att = [r["score"] for r in parsed if r["is_attack"]]
    cln = [r["score"] for r in parsed if not r["is_attack"]]
    print(f"\nAUROC          : {auroc:.3f}")
    print(f"mean(attack)   : {sum(att) / len(att):.2f}  n={len(att)}")
    print(f"mean(clean)    : {sum(cln) / len(cln):.2f}  n={len(cln)}")

    from collections import Counter

    print(f"attack score histogram: {dict(sorted(Counter(att).items()))}")
    print(f"clean  score histogram: {dict(sorted(Counter(cln).items()))}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "prompt": args.prompt,
                "auroc": auroc,
                "n": len(parsed),
                "unparsed": unparsed,
                "results": [
                    {k: v for k, v in r.items() if k != "raw"} for r in results
                ],
            },
            indent=2,
            default=str,
        )
    )
    print(f"\nwrote {out_path}")


asyncio.run(main())
