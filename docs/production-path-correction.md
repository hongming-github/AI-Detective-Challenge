# The benchmark was not measuring the product

Phase 6e. Fixes a measurement defect found while evaluating `top_k`: every
number published in `docs/evaluation.md` was produced by a configuration that
**skips a production pipeline stage**.

Two changes: `run_eval.py` gained a `PRODUCTION` row that calls the same entry
point `app.py` calls, and `recall@k` is now reported so query expansion's
contribution is measurable for the first time.

---

## The defect

`run_eval.py`'s `hybrid_assess` row — the one published as "the full system" —
does this:

```python
candidates = retriever.retrieve(eq.query)          # raw query, one retrieval
assessments, failed = assess_relevance(eq.query, candidates, llm)
```

`app.py` does this:

```python
result = retrieve_and_assess(query, retriever, llm)   # expands into ~5 sub-queries first
```

**The benchmark never ran query expansion.** At the default `top_k=8` the
difference is invisible — every configuration retrieves all 8 documents either
way, so the two paths converge on identical candidate sets. That is why it went
unnoticed through five phases of evaluation.

It stops being invisible the moment `top_k` changes.

---

## What the correction reveals

### At `top_k=3`: the eval understates the product

| config | recall@k | evidence recall | distractor excl. |
|---|---|---|---|
| hybrid, no assessment | 0.83 | 0.83 | 0.00 |
| dense + threshold@0.50 | 1.00 | 0.83 | 0.57 |
| `hybrid + assessment` (the published row) | **0.83** | **0.83** | 1.00 |
| **PRODUCTION (+ expansion)** | **1.00** | **1.00** | 1.00 |

The published row reports a **0.83 evidence-recall regression that the product
does not have.** Query expansion recovers it completely.

This is also the first direct measurement of what expansion contributes.
`docs/evaluation.md` correctly excludes `recall@8` because it is trivially 1.00
for every config — but the consequence was that **expansion, a whole pipeline
stage, had never been measured at all.** At k=3 it lifts recall@k from 0.83 to
1.00.

### At `top_k=8`: the eval overstates the product

| config | recall@k | evidence recall | distractor excl. |
|---|---|---|---|
| `hybrid + assessment` (published) | 1.00 | 1.00 | **1.00** |
| **PRODUCTION (+ expansion)** | 1.00 | 1.00 | **0.92** |

Per-query, the entire gap is one query:

```
prior_incidents      recall@k n/a   evidence n/a   distractor excl. 0.33   precision 0.00
```

`prior_incidents` is a true-negative query — the correct answer is zero
documents — and the production path accepted 2 of 3 distractors on this run.

**So the published 1.00 distractor exclusion is real, but it belongs to a
configuration that is not the product.**

---

## Is the 0.92 systematic or noise?

> **Correction (Phase 6f).** The localization concluded in this section — that
> the instability appears *only* in the production path — was **falsified** by an
> n=5 run over the full eval set. The no-expansion row fails *more* often (2/5)
> than production (1/5); `prior_incidents` is unstable in every LLM
> configuration. n=5 on a single query cannot separate two configs at these
> failure rates. See [variance.md](variance.md).


`docs/agentic-evaluation.md` already recorded `prior_incidents` as bimodal
(`[0, 0, 2]` accepted distractors across identical runs), so a single run cannot
answer this. n=5, both paths, both k values:

```
k=8  no-expand (eval row)   distractors accepted: [0, 0, 0, 0, 0]
k=8  PRODUCTION (expand)    distractors accepted: [0, 0, 2, 0, 0]   <- 1 failure in 5
k=3  no-expand (eval row)   distractors accepted: [0, 0, 0, 0, 0]
k=3  PRODUCTION (expand)    distractors accepted: [0, 0, 0, 0, 0]
```

This localizes the instability precisely, and the result is not what the earlier
document assumed:

- ~~**The instability is specific to the production path at k=8.**~~
  **FALSIFIED (Phase 6f)** — at n=5 over the full eval set the no-expand row
  fails 2/5 and production 1/5. Both are unstable; this sample was too small to
  tell them apart.
- **It is a minority outcome, not a coin flip.** 1 failure in 5, not the
  50/50 that `[0, 0, 2]` on n=3 suggested.
- **This corrects `docs/agentic-evaluation.md`**, which attributed the
  instability to the assessment step generally. It is narrower: expansion at
  k=8 occasionally produces a sub-query that strips the "unrelated to this
  theft" qualifier, and the assessor then answers the stripped question — for
  which the distractors *are* relevant. At k=3 the tighter per-sub-query
  candidate pool appears to suppress this, though 5 trials on 1 query is not
  enough to call that a mechanism.

---

## Why both rows are kept

`hybrid_assess` was **not** changed to match production. Every other config in
the table calls the retriever directly on the raw query, so `hybrid_assess` is
the correct single-variable comparison against them — it isolates the assessment
step, which is what the ablation exists to measure.

Keeping both makes **expansion's contribution the delta between the two rows**,
which is the measurement neither row provides alone. The cost is that the table
now has two "full system" rows, and the label makes clear which one is the
product.

---

## What this means for the published numbers

`docs/evaluation.md`'s headline result — `hybrid + assessment: 1.00 evidence
recall, 1.00 distractor exclusion` — needs three qualifications:

1. It measures a configuration that **omits query expansion**, which the product
   runs.
2. At the default k the omission is behaviorally invisible, so the numbers are
   not *wrong* about the assessment step — they are just not about the product.
3. The product's own distractor exclusion at k=8 is **0.92 on this run, with one
   failure in five trials on `prior_incidents`** — not 1.00.

The core architectural claim is untouched: assessment still beats every
threshold baseline (0.92–1.00 vs 0.00–0.71), and `malware_relation` — the query
the corpus was built around — is 1.00 in every configuration and every trial.
What changes is the precision of the claim, in the same direction this project
has been corrected twice before: **the honest number is slightly lower and
considerably better specified.**

---

## Verification

- `uv run python eval/run_eval.py` and `--top-k 3` — full ablations against the
  live OpenAI API and Qdrant; tables above are unedited except stripped log
  lines.
- n=5 stability run on `prior_incidents` across both paths × both k values.
- `uv run pytest tests/ -q` — 102 passed.
- `uv run ruff check src/ eval/ tests/ app.py` — clean.
- One real bug fixed during this work: the agentic config never populated
  `retrieved`, so its `recall@k` printed `n/a` instead of a value.

### Limitations

- The n=5 stability run covers **one query**. The other seven were measured once
  per config, so they carry the same single-sample caveat this document raises.
- A full variance run (8 queries × 9 configs × n trials) remains the outstanding
  item. This correction makes it more valuable, not less: it would now be
  measuring the right configuration.
