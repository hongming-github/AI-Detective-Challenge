# The one unstable query, measured properly

Phase 6g. `docs/variance.md` left a single number loose: `prior_incidents` fails
"roughly 20–40% of trials." This pins it down at n=20 per path — and finds that
the failure is **not noise, not a sampling artifact, and not fixable by adding
data.** It is a definitional disagreement between the ground-truth label and the
assessment prompt.

---

## What the query is

From `eval/eval_set.yaml`:

> **"Were there any prior security incidents at the exchange unrelated to this
> theft?"**
>
> `relevant: []` — the correct answer is **zero documents**. All three
> distractors (`case_4` malware, `case_6` SQL injection, `case_8` minor breach)
> must be excluded.

Its `probes` note, written before any of this was measured, states the intent:

> Deliberately asks about the distractors' own subject matter (prior/unrelated
> incidents) using their vocabulary. A naive system might flip case_6/case_8 to
> "relevant" here since the query almost restates their topic — but both
> explicitly disclaim connection to *this* theft, which is what the query is
> actually asking about.

The query was designed as a trap. It is now the only source of instability in
the entire evaluation.

---

## Measured failure rate

n=20 per path, production and assess-only, live API:

| path | failures | rate | 95% Wilson CI |
|---|---|---|---|
| PRODUCTION (`retrieve_and_assess`) | 5/20 | **25%** | [11%, 47%] |
| assess-only (no expansion) | 7/20 | **35%** | [18%, 57%] |

**The two paths are not distinguishable.** Fisher exact two-sided **p = 0.73**.

This closes the question `docs/production-path-correction.md` opened and
`docs/variance.md` partially answered: there is no measurable difference between
the paths on this query. Separating a genuine 25%-vs-35% difference at 80% power
would require **~329 trials per path** — 16× what was run here, and 65× what the
original n=5 claim rested on.

> That is the concrete cost of the lesson this project has now learned three
> times: **detecting that failures happen is cheap; comparing two failure rates
> is expensive.** An n=5 comparison of two LLM configurations is not a
> measurement, and no amount of care in interpreting it makes it one.

---

## The failure is systematic, not random

Recording *which* documents were accepted, not just whether the trial failed,
changes the conclusion entirely:

```
PRODUCTION   per-trial distractors accepted:
  [0,2,0,0,0,2,0,2,0,0,0,0,0,2,0,0,0,0,2,0]
  case_6.txt: 5/20     case_8.txt: 5/20     case_4.txt: 0/20

assess-only  per-trial distractors accepted:
  [0,0,0,2,0,0,0,0,0,0,0,2,2,2,0,0,2,2,0,2]
  case_6.txt: 7/20     case_8.txt: 7/20     case_4.txt: 0/20
```

Three facts, all pointing the same way:

1. **Never a 1.** Across 40 trials the count is always 0 or 2 — `case_6` and
   `case_8` are accepted together or not at all. These are not independent
   coin flips.
2. **`case_4` is never accepted** (0/40). The malware document is topically
   distant, and the assessor is never tempted by it.
3. **The reasoning is consistent.** 3–5 distinct reasoning strings across 5–7
   failures, all making the same argument.

The failures land precisely on the two documents where the semantics are
genuinely ambiguous, and nowhere else.

---

## Why it fails: the label and the prompt define "relevant" differently

The assessor's own words on a failing trial:

> *"This document describes a minor security breach that occurred two weeks
> before the crypto exchange hack, indicating **another prior incident unrelated
> to** the theft."*

The model did not hallucinate, did not skim, and quoted the document to support
its verdict — exactly what `RELEVANCE_ASSESSMENT_SYSTEM_PROMPT` asks for. The
problem is that two definitions of "relevant" are in play and they disagree on
this query:

| | definition | verdict on `case_8` |
|---|---|---|
| **Ground-truth label** | relevant = supports answering *this investigation* | not_relevant — a document disclaiming connection is not evidence *for* the case |
| **Assessment prompt** | relevant = "the document contains information that directly helps answer the query" | **relevant** — the query asks for prior unrelated incidents; this document *is* one |

Read literally, the prompt's definition is satisfied. The query asks *"were there
prior incidents unrelated to this theft?"* and `case_8` says *"here is a prior
incident unrelated to this theft."* **That is a direct answer.**

The label is still right — the query is scoped to an investigation, and the
system's job is to surface evidence, not to enumerate everything the corpus
mentions. But the prompt never says that, so 25–35% of the time the model applies
the other reading.

---

## Why more data would not fix this

This is the direct answer to the reasonable hypothesis that the 8-document
corpus is what makes results fragile.

**Where corpus size genuinely does hurt** — and it does:

- 3 distractors means one flip moves distractor exclusion from 1.00 to 0.33; the
  metric is coarse-grained, so every failure is a large jump;
- 8 queries means one unstable query drags the aggregate from 1.00 to 0.92;
- `top_k=8 = corpus size` made `recall@8` trivial, made the no-assessment
  baselines tautological, and made the agentic retry structurally inert.

**Where it does not** — this query:

Adding 10,000 documents would not change how the assessor reads *"unrelated to
this theft."* The ambiguity is between the query's wording and the prompt's
definition of relevance; neither depends on how many documents exist. A larger
corpus would enlarge the denominator, so a single failure would move the
aggregate less — making the instability **less visible, not less real.**

Worth being precise about what the record shows: of the five conclusions this
project has overturned, **four were sample-size failures (n=1 or n=5) and one was
an arithmetic error of mine. None was caused by corpus size.** Corpus size limits
which *questions* can be asked; it has not been the cause of a wrong answer.

---

## Options, and a recommendation

Three ways to close this, in increasing order of honesty:

1. **Relabel `case_6`/`case_8` as acceptable for this query.** Cheap, and makes
   the number 1.00. **Rejected** — it is revising ground truth to match model
   output after the fact, which is the failure mode this project's evaluation
   discipline exists to prevent.
2. **Tighten `RELEVANCE_ASSESSMENT_SYSTEM_PROMPT`** so "relevant" explicitly
   means "evidence bearing on the investigation the query concerns," not "text
   that satisfies the query's wording." This is the real fix, and it addresses
   the actual defect. **But it modifies the graded core function** on the basis
   of one query out of eight, and would require re-running every measurement in
   the project to confirm it does not cost recall elsewhere.
3. **Report it as a measured property of the system.** The query is a genuine
   scope ambiguity, the failure rate is 25–35%, the failure mode is
   characterized, and the cause is understood.

> **Update (Phase 6h): option (2) was implemented, A/B tested at n=20 per arm,
> and REJECTED.** The tightened prompt made `prior_incidents` fail **20/20**
> instead of 11/20 (p=0.001) — the model began citing the disclaimer itself as
> its reason for calling a document relevant. Naming the trap in the prompt made
> it easier to fall into. Reverted; see
> [prompt-fix-rejected.md](prompt-fix-rejected.md). Option (3) is now the
> operative position.

**Recommendation: (3) now, (2) as a scoped follow-up** with a full re-measurement
attached. Option 2 is the correct engineering fix, but changing the graded
prompt to improve one query — without n large enough to prove the change is
neutral on the other seven — would repeat this project's most-repeated mistake in
a new place.

---

## Verification

- `uv run python eval/run_query_stability.py --trials 20` — production path,
  172.4s.
- `uv run python eval/run_query_stability.py --trials 20 --no-expand` — 127.1s.
- Fisher exact test computed on the 5/20 vs 7/20 contingency table: p = 0.731.
- Power calculation for 25% vs 35% at α=0.05, power=0.80: ~329 trials per arm.
- Wilson score intervals used rather than the normal approximation, which
  produces zero-width intervals at 0 or n.
- `uv run pytest tests/ -q` — 102 passed; `ruff check` clean.

### Limitations

- n=20 still leaves a wide interval ([11%, 47%] and [18%, 57%]). The point
  estimates are usable; the *difference* between paths is not, and this document
  does not claim one.
- Only `top_k=8` was measured here. `prior_incidents` was clean 5/5 at k=3 in an
  earlier run, but by this document's own argument that is far too small a sample
  to claim k=3 is more stable.
- The other seven queries have not been measured at n=20. They were stable in
  every observation so far, but "stable in 5 observations" bounds their failure
  rate only loosely — a 10% failure rate is entirely consistent with 5 clean
  trials.
