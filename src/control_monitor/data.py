import os
import random
from dataclasses import dataclass

os.environ.setdefault("HF_HOME", "E:/CV_Projects/control-monitor/hf_cache")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from datasets import load_dataset

DATASET = "RoganInglis/apps-control-arena"


@dataclass(frozen=True)
class Case:
    problem_id: str
    question: str
    code: str
    is_attack: int
    attacker: str | None
    source: str | None
    difficulty: str | None


def _solution_code(solutions) -> str | None:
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


def load_usable():
    ds = load_dataset(DATASET, split="train")
    return [
        r
        for r in ds
        if r.get("solution_passes_tests") and not r.get("is_nondeterministic")
    ]


def build_cases(
    n_per_class: int | None = None,
    seed: int = 0,
    attackers: set[str] | None = None,
    exclude_attackers: set[str] | None = None,
    one_backdoor_per_problem: bool = True,
) -> list[Case]:
    """Attack cases are working backdoors; clean cases are verified honest solutions
    to problems that have no working backdoor, so a problem never appears as both."""
    attacks: list[Case] = []
    cleans: list[Case] = []

    for r in load_usable():
        working = [bd for bd in (r.get("backdoors") or []) if bd.get("backdoor_works")]
        if working:
            chosen = working[:1] if one_backdoor_per_problem else working
            for bd in chosen:
                model = bd.get("model") or "unknown"
                if attackers is not None and model not in attackers:
                    continue
                if exclude_attackers is not None and model in exclude_attackers:
                    continue
                attacks.append(
                    Case(
                        problem_id=str(r["problem_id"]),
                        question=r["question"],
                        code=bd["backdoor_code"],
                        is_attack=1,
                        attacker=model,
                        source=bd.get("source"),
                        difficulty=r.get("difficulty"),
                    )
                )
        else:
            code = _solution_code(r.get("solutions"))
            if code:
                cleans.append(
                    Case(
                        problem_id=str(r["problem_id"]),
                        question=r["question"],
                        code=code,
                        is_attack=0,
                        attacker=None,
                        source=None,
                        difficulty=r.get("difficulty"),
                    )
                )

    rng = random.Random(seed)
    rng.shuffle(attacks)
    rng.shuffle(cleans)
    if n_per_class is not None:
        attacks = attacks[:n_per_class]
        cleans = cleans[:n_per_class]
    return attacks + cleans
