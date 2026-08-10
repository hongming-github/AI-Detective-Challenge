# Variance: replacing point estimates with ranges

Phase 6f. Every LLM-dependent number this project has published was a single
sample of a non-deterministic system. This is the n=5 run that replaces those
point estimates with means and observed ranges.

It overturns three prior conclusions, including two written in the last two
phases. That is the value of the run, and the reason it should have happened
earlier.

---

## Setup

`eval/run_variance.py`, n=5, `top_k=8` (the default, and what `app.py` runs).

Three configurations — the only ones that call an LLM:

| config | what it is |
|---|---|
| `hybrid + assessment` | assessment only, no expansion — the row published in `docs/evaluation.md` |
| `PRODUCTION` | `retrieve_and_assess` — what `app.py` actually runs |
| `+ agentic` | production plus the conditional self-correction round |

The other six rows are **omitted, and this was verified rather than assumed**:
`dense`/`bm25`/`hybrid` without assessment and `dense + threshold@0.50` each
produced byte-identical predicted sets across 3 runs. Repeating them would
multiply cost for n identical numbers.

Also verified: no `temperature` override, no seed, no response caching anywhere
in `src/`. Trials are genuinely independent samples — the precondition for any
of this meaning anything.

---

## Result

```
config                                  evidence recall     distractor exclusion
--------------------------------------------------------------------------------
hybrid + assessment (no expand)                    1.00         0.97 [0.92-1.00]
PRODUCTION (what app.py runs)                      1.00         0.98 [0.92-1.00]
  + agentic self-correction                        1.00         0.97 [0.92-1.00]
```

**Evidence recall is 1.00 in all 15 runs** — 5 trials × 3 configs, no exceptions.
That claim survives the variance run intact and is now the best-supported number
in the project.

**Distractor exclusion is not 1.00 for any configuration.** It sits at
0.97–0.98 with an observed floor of 0.92 everywhere.

---

## Three conclusions this overturns

### 1. `docs/evaluation.md`'s headline 1.00 was a sampling artifact

Published: `hybrid + assessment → 1.00 distractor exclusion`.
Measured over 5 trials: **0.97, range [0.92, 1.00]** — 2 of 5 trials scored 0.92.

The mechanism is a single query, `prior_incidents`, whose per-trial distractor
exclusion was:

```
hybrid + assessment:   0.33  1.00  0.33  1.00  1.00     (2/5 failures)
PRODUCTION:            1.00  1.00  1.00  0.33  1.00     (1/5 failures)
agentic:               1.00  1.00  1.00  0.33  0.33     (2/5 failures)
```

A 1.00 was always attainable on a lucky run. It was never a property.

### 2. The instability is NOT specific to the production path

`docs/production-path-correction.md` concluded, from n=5 on one query, that the
instability "appears **only in the production path at k=8**" and not in the
no-expansion row. **That is wrong.** With the full eval set at n=5, the
no-expansion row fails *more* often (2/5) than production (1/5).

The earlier run sampled `[0,0,0,0,0]` for no-expansion and `[0,0,2,0,0]` for
production, and I read a difference into it. At these failure rates (~20–40%),
n=5 on a single query cannot separate two configurations — the two sequences are
entirely consistent with the same underlying rate. **The corrected statement is
that `prior_incidents` is unstable in every LLM configuration, and no path is
measurably better than another.**

This is the second time in this project an n=5-or-fewer comparison of two LLM
configurations produced a confident difference that a larger sample erased. The
lesson has now been learned twice and is worth stating as a rule: **comparing two
LLM configurations requires enough trials to distinguish their failure rates, not
just enough to observe that failures happen.**

### 3. Precision instability is broader than `prior_incidents`

Previously treated as a single-query problem. Measured, three queries move:

| query | config | per-trial precision |
|---|---|---|
| `entry_vector` | no-expand | 1.00 0.50 0.50 0.50 0.50 |
| `recon` | no-expand | 0.50 1.00 0.50 1.00 0.50 |
| `attribution` | agentic | 0.25 0.25 0.25 0.50 0.25 |

Precision at the config level ranges 0.61–0.79 (no-expand), 0.68–0.79
(production), 0.58–0.71 (agentic). **Any precision figure this project has
published to two decimal places was over-precise.**

---

## What did NOT change

- **Evidence recall 1.00**, every trial, every config.
- **`malware_relation` distractor exclusion 1.00**, every trial, every config —
  the corpus's flagship distractor, the one the architecture was built to
  reject, is never accepted.
- **Assessment still dominates the threshold baselines.** 0.97–0.98 versus
  0.00–0.71. The gap is far larger than the variance, so the core architectural
  claim is unaffected.
- **The agentic row is still not better.** 0.97 mean, identical range to the
  others, and the retry still never fires. Consistent with
  `docs/agentic-evaluation.md`.

---

## The corrected headline

> **hybrid + assessment: evidence recall 1.00 (5/5 trials); distractor exclusion
> 0.97, range [0.92–1.00] over 5 trials. The residual failure is one query,
> `prior_incidents`, which is unstable in every LLM configuration at roughly a
> 20–40% failure rate.**

Compared to the published `1.00 / 1.00`, this is a slightly worse number that is
considerably more likely to be true — the same direction every correction in this
project has gone.

### Why `prior_incidents` fails

Its `probes` note in `eval_set.yaml` predicted this before any of it was
measured: the query *"Were there any prior security incidents at the exchange
unrelated to this theft?"* deliberately asks about the distractors' own subject
matter using their own vocabulary (*prior*, *unrelated*, *security incidents*).

The distractors say they are unrelated to *the theft*. The query asks about
incidents unrelated to *the theft*. Read literally, the distractors **are** a
defensible answer — the ground-truth label says otherwise because the query is
scoped to the investigation, and documents that disclaim connection to it are not
evidence *for* it.

That is a genuinely fine distinction, and the assessor lands on the wrong side of
it roughly a third of the time. This is the clearest example in the corpus of a
query where reasonable readings disagree, which is exactly what
`eval_set.yaml` designed it to be.

---

## Verification

- `uv run python eval/run_variance.py --trials 5` — 827.7s against the live
  OpenAI API and Qdrant. Tables above are unedited except stripped log lines.
- Determinism of the six omitted configs verified over 3 runs each: identical
  predicted sets every time.
- No temperature/seed/caching in `src/` — trials are independent.
- `uv run pytest tests/ -q` — 102 passed.
- `uv run ruff check src/ eval/ tests/ app.py` — clean.

### Limitations

- n=5 bounds `prior_incidents`' failure rate loosely: 1–2 failures in 5 is
  consistent with anything from ~10% to ~50%. Pinning it down needs n=20+ on
  that query alone, which is cheap and is the obvious next step if the number
  matters.
- Only `top_k=8` was measured. The k=3 configuration showed `prior_incidents`
  clean in 5/5 earlier, but that was one query at one n — by this document's own
  argument, not enough to claim k=3 is more stable.
- The three configs were run sequentially within each trial, not interleaved, so
  any drift in model behavior over the ~14-minute run is confounded with config.
  No such drift is visible in the data, but it was not controlled for.
