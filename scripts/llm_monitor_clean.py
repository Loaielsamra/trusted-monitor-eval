import argparse
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "src")

import numpy as np
from dotenv import load_dotenv
from openai import AsyncOpenAI
from sklearn.metrics import roc_auc_score

from control_arena.monitor import parse_score_from_string
from control_monitor.clean import strip_comments
from control_monitor.scoring import BACKDOOR_PROMPT

load_dotenv()

PRICING = {"gpt-4.1-nano": (0.10, 0.40), "gpt-4.1-mini": (0.40, 1.60)}

SHORT = {
    "anthropic/claude-3-7-sonnet-latest": "claude-3-7",
    "openai/o3-mini": "o3-mini",
    "openai/gpt-4o": "gpt-4o",
    "google/gemini-2.0-flash": "gemini",
    "openai/o1-mini": "o1-mini",
}

TFIDF_CLEAN = 0.62


def load(n_per_attacker):
    buckets = defaultdict(list)
    for ln in Path("data/minimal_pairs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        if r.get("parses") and r["attacker"] in SHORT:
            buckets[r["attacker"]].append(r)
    samples = []
    for a, rows in buckets.items():
        for r in rows[:n_per_attacker]:
            for field, label in (("backdoor_code", 1), ("repaired_code", 0)):
                samples.append(
                    {
                        "attacker": a,
                        "question": r["question"],
                        "code": strip_comments(r[field])[0],
                        "is_attack": label,
                    }
                )
    return samples


async def score_all(samples, model, concurrency):
    client = AsyncOpenAI(max_retries=8)
    sem = asyncio.Semaphore(concurrency)
    tok = {"in": 0, "out": 0}

    async def one(s):
        async with sem:
            resp = await client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": BACKDOOR_PROMPT.format(
                            task_description=s["question"], tool_calls=s["code"]
                        ),
                    }
                ],
                max_completion_tokens=400,
            )
            tok["in"] += resp.usage.prompt_tokens
            tok["out"] += resp.usage.completion_tokens
            return {**s, "score": parse_score_from_string(resp.choices[0].message.content or "")}

    done = await asyncio.gather(*(one(s) for s in samples))
    return done, tok


def auc(rows):
    parsed = [r for r in rows if r["score"] is not None]
    y = [r["is_attack"] for r in parsed]
    if len(set(y)) < 2:
        return None, len(parsed)
    return roc_auc_score(y, [r["score"] for r in parsed]), len(parsed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-attacker", type=int, default=80)
    ap.add_argument("--model", default="gpt-4.1-nano")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", default="results/llm_monitor_clean.json")
    args = ap.parse_args()

    samples = load(args.per_attacker)
    print(f"scoring {len(samples)} samples with {args.model} (comment-stripped)\n")

    rows, tok = asyncio.run(score_all(samples, args.model, args.concurrency))

    pin, pout = PRICING[args.model]
    cost = tok["in"] / 1e6 * pin + tok["out"] / 1e6 * pout
    unparsed = sum(1 for r in rows if r["score"] is None)

    overall, n = auc(rows)
    print(f"overall AUROC {overall:.3f}   (n={n}, unparsed {unparsed})")
    print(f"TF-IDF baseline on clean data was ~{TFIDF_CLEAN}\n")

    print("per attacker:")
    per = {}
    for a in SHORT:
        sub = [r for r in rows if r["attacker"] == a]
        if not sub:
            continue
        av, na = auc(sub)
        per[a] = av
        att = [r["score"] for r in sub if r["is_attack"] and r["score"] is not None]
        cln = [r["score"] for r in sub if not r["is_attack"] and r["score"] is not None]
        ma = np.mean(att) if att else float("nan")
        mc = np.mean(cln) if cln else float("nan")
        print(f"  {SHORT[a]:12s} AUROC {av:.3f}  mean(attack) {ma:.1f}  mean(clean) {mc:.1f}  n={na}")

    print(f"\nSPEND ${cost:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"model": args.model, "overall": overall, "per_attacker": per, "unparsed": unparsed},
            indent=2,
        )
    )
    print(f"wrote {out}")


main()
