# The prompt fix was tried, measured, and rejected

Phase 6h. `docs/prior-incidents-analysis.md` recommended option (2): tighten
`RELEVANCE_ASSESSMENT_SYSTEM_PROMPT` so "relevant" means *evidence bearing on
the investigation* rather than *text satisfying the query's wording*.

**It was implemented, A/B tested at n=20 per arm, and made the target query
strictly worse. The change has been reverted.**

This document exists because a failed fix that was measured is worth more than
an unmeasured one that shipped.

---

## The hypothesis

`prior_incidents` asks *"Were there any prior security incidents at the exchange
unrelated to this theft?"* The correct answer is zero documents. The assessor
sometimes accepts `case_6` and `case_8`, reasoning that a document saying *"here
is a prior incident unrelated to the theft"* directly answers a query asking for
prior incidents unrelated to the theft.

The diagnosis was a definitional gap: the prompt defined `relevant` as *"the
document contains information that directly helps answer the query"*, which
`case_8` literally satisfies. The proposed fix added a paragraph stating that a
document disclaiming connection to the investigation is not evidence **even when
the query's wording is phrased in terms of what is outside the case**.

---

## Method

`eval/run_all_queries_stability.py` — all 8 queries, n=20 trials each, on the
production path (`retrieve_and_assess`), live API. 160 query-runs per arm.

Two guard rails, both built before seeing any results:

1. **Any increase on a previously-clean query is disqualifying**, regardless of
   p-value. At n=20 a genuine 0%→15% regression usually does *not* reach
   p<0.05 — verified: `0/20 vs 3/20` gives p=0.231. Treating "not significant"
   as "not worse" is the error this project has already made twice.
2. **The intended improvement must be significant**, not merely present.

The BEFORE run was launched 17 seconds before the prompt was edited; Python
imports source at startup, and `git show HEAD` confirmed the new text was absent
from the committed file — so the baseline genuinely ran the old prompt.

---

## Result

```
query                    before      after    delta        p  verdict
---------------------------------------------------------------------
entry_vector            0/20       0/20        +0%    1.000  unchanged
laundering              0/20       0/20        +0%    1.000  unchanged
malware_relation        0/20       0/20        +0%    1.000  unchanged
attribution             0/20       0/20        +0%    1.000  unchanged
recon                   0/20       0/20        +0%    1.000  unchanged
ransom_note             0/20       0/20        +0%    1.000  unchanged
rare_proper_noun        0/20       0/20        +0%    1.000  unchanged
prior_incidents        11/20      20/20       +45%    0.001  worse
```

**The target query went from 11/20 failures to 20/20 — it now fails every single
time.** p=0.0012, significant in the wrong direction.

The other seven queries were untouched at 0/20 in both arms, so the change was
precisely targeted. It just pointed the wrong way.

---

## Why it backfired

The assessor's reasoning under the new prompt, on a failing trial:

> `case_6.txt` **relevant** — *"The document describes an earlier security
> incident involving hackers attempting a SQL injection attack, **which is stated
> to be unrelated to the current investigation**."*
>
> `case_8.txt` **relevant** — *"This document details a minor security breach
> that occurred two weeks before the crypto exchange hack, **explicitly stating
> it had no direct connection** to the recent cryptocurrency theft."*

The model is now citing **the disclaimer itself as its justification for
relevance.** Before the change it reached that verdict about half the time by
implicit reasoning; after the change it reaches it every time, and says so
explicitly.

The mechanism is instructive. The added paragraph repeatedly used the phrases
*"unrelated to"*, *"no connection"*, and *"outside that matter"* in order to
explain what should be excluded. On a query that itself asks for things
*unrelated to the theft*, that vocabulary made the disclaiming sentence the most
salient feature of each candidate — without reliably conveying which direction
the exclusion runs. **Naming the trap in the prompt made the trap easier to fall
into.**

This is a specific, generalizable failure mode: a negative instruction
("X is not evidence") shares its vocabulary with the positive case it must
exclude, and raising the salience of that vocabulary can invert the intended
effect. Prompt edits that add discriminating language must be A/B tested, not
reasoned about.

---

## A second finding: the baseline itself moved

`docs/prior-incidents-analysis.md` measured `prior_incidents` at **5/20 (25%)**
on the production path. The BEFORE arm here, same query, same path, same code,
measured **11/20 (55%)**.

Both are legitimate n=20 samples. Their Wilson intervals — [11%, 47%] and
[34%, 74%] — overlap, so they are not formally contradictory, but the point
estimates differ by 30 points.

**This is the strongest evidence yet in this project that even n=20 is thin for
this query**, and it retroactively justifies the decision to run a fresh BEFORE
arm rather than compare against the earlier number. Had the earlier 5/20 been
reused as the baseline, the comparison would have been 5/20 → 20/20 and the
conclusion (reject) would coincidentally have been the same — but for partly
wrong reasons.

---

## Decision

**Reverted.** `RELEVANCE_ASSESSMENT_SYSTEM_PROMPT` is byte-identical to its
previous state (verified by diff against `git show HEAD`). The scope-check and
query-refinement prompts added in earlier phases are unaffected.

Reverting to a state with a known 25–55% failure rate on one query is not a
satisfying outcome, but it is the correct one: the alternative on the table
makes that query fail 100% of the time.

### What this leaves

Option (3) from `docs/prior-incidents-analysis.md` — report the instability as a
measured property — is now the operative position, and it is better supported
than before:

- the failure rate is bracketed (25–55% across two n=20 samples);
- the failure mode is fully characterized (`case_6` + `case_8` together, never
  `case_4`, never singly);
- the cause is understood (a genuine scope ambiguity between the query's wording
  and the investigative framing);
- **and the obvious fix has been tried and shown to make it worse.**

Option (1) — relabelling the ground truth to match the model — remains rejected
on principle.

### If someone revisits this

Two directions this experiment did not test:

- **Positive framing instead of negative.** Define what evidence *is* ("a
  document is evidence when it advances the investigation") without naming the
  disclaimer pattern at all. The failure above suggests the disclaimer
  vocabulary is what did the damage.
- **Moving the constraint out of the shared prompt.** A per-query scope hint, or
  a second pass that only re-examines documents whose reasoning cites a
  disclaimer, would avoid changing the graded core for all 8 queries.

Neither should ship without the same A/B treatment, and any future comparison
should budget for **n≫20**, given that two n=20 samples of the same
configuration differed by 30 points.

---

## Verification

- `uv run python eval/run_all_queries_stability.py --trials 20 --label BEFORE` —
  1365.5s, 160 query-runs.
- Same command with `--label AFTER` after the prompt edit — 160 query-runs.
- `uv run python eval/compare_stability.py before.json after.json` — Fisher
  exact per query; implementation validated against hand-computed values
  (`5/20 vs 7/20 → p=0.731` matching the independent calculation in
  `docs/prior-incidents-analysis.md`).
- Revert verified: `diff` of the assessment prompt against `git show
  HEAD:src/prompts.py` is empty.
- `uv run pytest tests/ -q` — 102 passed. `ruff check` — clean.
- Case-neutrality grep over `src/` and `app.py` — empty.
