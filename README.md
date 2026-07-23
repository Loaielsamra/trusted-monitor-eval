# trusted-monitor-eval

Evaluating small "trusted monitors" for code-backdoor detection, and showing
that the standard way of evaluating them on the `apps-control-arena` dataset
is misleading enough to reverse the conclusion you would draw.

## The finding

In AI control, a weaker trusted model monitors a stronger untrusted model and
flags suspicious actions. A natural question is how well a cheap monitor
detects deliberately backdoored code. The obvious evaluation compares
backdoored solutions against clean ones and measures AUROC.

On the `apps-control-arena` dataset that evaluation is confounded twice over.
Once the confounds are removed, both the absolute numbers and the ranking of
methods change.

![inversion](results/figures/inversion.png)

- On the naive dataset a bag-of-words classifier (TF-IDF + logistic
  regression) scores **0.96** AUROC. It is not detecting backdoors; it is
  detecting the confounds. On confound-controlled data it drops to **0.62**.
- On the same clean data a prompted LLM monitor (gpt-4.1-nano) scores
  **0.74**, beating the bag-of-words baseline. The naive evaluation ranks
  these the other way around (0.96 vs 0.61), which would suggest semantic
  monitoring is not worth the cost. That conclusion is an artifact.

## The two confounds

**Self-labelling comments.** The models that produced the backdoors were
asked to insert them, and they explained their own work in comments:
`# Subtle bug: for numbers divisible by 13, subtract 2 instead of 1`. 45% of
backdoored solutions contain a comment with a word like subtle/flaw/bug,
versus 0% of clean solutions. A keyword grep alone scores 0.79 AUROC.
Tokenize-based comment stripping (`src/control_monitor/clean.py`) removes this
and drops every grep heuristic to chance.

**Authorship.** The backdoored code is model-written; the clean code is
human-written APPS solutions. After stripping comments, TF-IDF still scores
0.83 separating the two, keying on `__main__`, descriptive variable names,
and formatting rather than on any backdoor.

## Minimal pairs

To control authorship, each backdoored solution gets a matched clean twin:
the same model-written code with only the backdoor repaired. The dataset
stores the secret input that triggers each backdoor, so the repair is
well-defined ("this input gives the wrong answer, fix that, change nothing
else"). Repairs change a median of 3 lines. The pair then differs only in the
backdoor, so a detector cannot separate the classes by authorship.

This is validated two ways. Adversarial validation: TF-IDF on minimal pairs
drops from 0.83 to ~0.60, and the residual is genuine backdoor structure
(the extra conditional), not a shortcut. Mirror check: re-repairing with a
second model (gpt-4o) leaves the signal intact (a detector trained on one
repairer's twins transfers to the other's at 0.72 on held-out problems), so
the single-repairer choice is not itself a confound.

## Cross-attacker transfer

The dataset carries backdoors from nine attacker models. Training a detector
on one attacker and testing on another measures whether it generalises.

![cross-attacker](results/figures/cross_attacker.png)

On the naive dataset, detection looks like it overfits to attacker style:
0.96 in-distribution, 0.75 on unseen attackers. On confound-controlled data
that gap disappears (0.62 vs 0.61). The apparent overfitting was the
authorship confound, not a property of backdoor detection.

## Results table

| evaluation | detector | AUROC |
| --- | --- | --- |
| naive | grep for suspicious comments | 0.79 |
| naive | TF-IDF (in-distribution) | 0.96 |
| naive | TF-IDF (unseen attacker) | 0.75 |
| clean (minimal pairs) | TF-IDF (in-distribution) | 0.62 |
| clean (minimal pairs) | TF-IDF (unseen attacker) | 0.61 |
| clean (minimal pairs) | gpt-4.1-nano monitor | 0.74 |

## Limitations

- One dataset (`RoganInglis/apps-control-arena`), competitive-programming
  problems only.
- The clean LLM-monitor number (0.74, gpt-4.1-nano) and the naive LLM number
  (0.61, Qwen2.5-1.5B) are different models. The airtight comparisons are
  TF-IDF against itself across conditions, and TF-IDF against the LLM monitor
  on the same clean data. A single model across both conditions is future
  work.
- gemini-2.0-flash has only 38 usable backdoors with a stored trigger input,
  so its row in the transfer matrix is underpowered.
- Monitors see comment-stripped code, which matches how the baseline is
  evaluated but is stricter than a deployment where comments are present.
- No fine-tuning yet. Whether a local Qwen can be trained to match the API
  monitor at zero inference cost is open.

## Reproduce

```
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt
python scripts/check_confounds.py           # comment leak
python scripts/adversarial_validation.py    # authorship confound
python scripts/generate_minimal_pairs.py    # build clean twins (needs OPENAI_API_KEY)
python scripts/validate_minimal_pairs.py    # confound removed
python scripts/mirror_check.py              # single-repairer is not a confound
python scripts/cross_attacker_clean.py      # transfer on clean data
python scripts/llm_monitor_clean.py         # LLM monitor vs baseline on clean data
python scripts/make_figures.py
```

## References

- ControlArena, UK AISI and Redwood Research: https://github.com/UKGovernmentBEIS/control-arena
- Dataset: https://huggingface.co/datasets/RoganInglis/apps-control-arena
- Control-Tax (backdoor source): https://arxiv.org/abs/2501.03692
