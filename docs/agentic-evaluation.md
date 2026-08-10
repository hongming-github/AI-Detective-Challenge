# Agentic Self-Correction: Implementation and Measured Result

Phase 6. A conditional self-correction round (`src/agentic.py`) was implemented and
measured against the existing ablation. This document reports what it does, what
the eval showed, and why the mechanism is **not** recommended for this corpus on
the evidence collected.

The headline is not the one this work set out to find. The agentic layer is
measurably inert here — and the eval that established that also surfaced a
**pre-existing instability in the baseline** that the ablation table had been
reporting as a clean 1.00.

---

## What was built

`retrieve_with_retry()` in `src/agentic.py`: round 1 is byte-for-byte
`retrieve_and_assess`. If round 1 returns zero `relevant` verdicts, an LLM reads
**the rejection reasons** and decides whether a differently-worded search is
worth running.

The feedback signal is what makes it agentic rather than "expansion twice":
`expand_query` writes sub-queries knowing only the question, before any document
has been seen. `refine_query` writes them knowing what was already read and *why*
each candidate was ruled out.

Four design constraints, each defending against a specific failure:

| Constraint | Defends against |
|---|---|
| Retry is **conditional** on zero evidence | Paying for a second round on queries that already succeeded |
| Refiner may **decline** to retry | Manufacturing findings on true-negative queries |
| `max_rounds=2` hard cap | Unbounded spend on a query with no answer |
| Round 2 assesses against the **original** query | Accepting documents that answer a reformulated question |

The third and fourth matter most. A retry loop that cannot decline to retry is a
mechanism for converting "no evidence exists" into a false positive — and on this
corpus, the documents it would resurrect are precisely the distractors the
architecture exists to reject. `_parse_refinement_response` therefore **fails
closed**: any malformed refiner output means "do not retry."

21 offline tests in `tests/test_agentic.py`; the ones with teeth assert the retry
does *not* fire.

---

## Measured result

Full 8-query eval, live OpenAI API and Qdrant, wall time 121.8s:

| config | evidence recall | distractor exclusion |
|---|---|---|
| dense only, no assessment | 1.00 | 0.00 |
| dense + threshold@0.50 | 0.83 | 0.71 |
| hybrid + assessment (full) | 1.00 | **1.00** |
| **+ agentic self-correction** | **1.00** | **0.92** |

The agentic row is *worse*. But the trace explains why, and the explanation is
not the one the number suggests:

```
query                 rounds  refiner ran   retried  assessed
-------------------------------------------------------------
entry_vector               1        False     False         8
laundering                 1        False     False         8
malware_relation           1         True     False         8
attribution                1        False     False         8
recon                      1        False     False         8
ransom_note                1        False     False         8
rare_proper_noun           1        False     False         8
prior_incidents            1        False     False         8
-------------------------------------------------------------

Refiner invoked on 1/8 queries; actually retried on 0/8.

Refiner decisions:
  [DECLINE] malware_relation: The rejection reasons indicate that the corpus
            does not contain evidence linking the malware campaign to the theft.
```

**The retry never ran. Not once.** So the self-correction mechanism cannot be the
cause of the 0.92 — no second retrieval or assessment call was ever issued.

Two things follow, and they need separating.

### 1. The refiner's one decision was correct

`malware_relation` is the only query that invoked the refiner, and it **declined**
— correctly identifying that the corpus genuinely contains no evidence linking the
malware campaign to the theft. This is the exact behavior the "may decline" design
exists for. An unconditional retry loop would have reworded the query until
something matched, and the only thing available to match is `case_4`, the
distractor.

That is a real, if narrow, validation: on the one query where a naive agentic loop
would have done damage, the guard held.

### 2. The 0.92 came from a confound, not from the retry

`run_agentic_config` differed from `hybrid_assess` in **two** ways, not one:

- the retry was available (measured: never used), and
- it runs **query expansion**, which `hybrid_assess` does not — that row calls
  `assess_relevance` directly on raw retriever output.

Isolating the variable on `prior_incidents`, the query that dropped to 0.33:

```
QUERY: Were there any prior security incidents at the exchange unrelated to this theft?
expected relevant: NONE (true negative)

[A] expansion ON, retry DISABLED   -> distractors accepted: none
[B] expansion OFF, retry DISABLED  -> distractors accepted: ['case_6.txt', 'case_8.txt']
```

The regression is **not** caused by the agentic layer. It reproduces with the
retry hard-disabled, and it reproduces in the direction opposite to the ablation
table's suggestion: in this isolation run, expansion-ON was the configuration that
got it *right*.

---

## The finding that matters: the baseline's 1.00 is not stable

Running the same configuration three times:

```
=== prior_incidents: "Were there any prior security incidents ... unrelated to this theft?"
  expansion ON : distractors accepted per trial = [2, 2, 2]
  expansion OFF: distractors accepted per trial = [0, 0, 2]

=== malware_relation: "Was the malware campaign related to the theft?"
  expansion ON : distractors accepted per trial = [0, 0, 0]
  expansion OFF: distractors accepted per trial = [0, 0, 0]
```

Read this carefully, because it says three separate things:

> **Correction (Phase 6e).** The attribution below is too broad. An n=5 run
> across both retrieval paths and both k values localized the instability: it
> appears **only in the production path (expansion on) at k=8**, at 1 failure in
> 5 — not in the no-expansion row at either k, and not at k=3 at all. See
> [production-path-correction.md](production-path-correction.md).

**First, `prior_incidents` is genuinely unstable under the current pipeline.**
Expansion-OFF — which is *the configuration the published ablation table
measures* — accepted 0, 0, then 2 distractors across three identical runs. The
`hybrid + assessment = 1.00` distractor exclusion figure in `docs/evaluation.md`
is a **single sample of a bimodal outcome**, not a stable property. The full-eval
run above happened to sample the good side; trial 3 here sampled the bad one.

**Second, the single-run isolation result was misleading and is corrected here.**
The isolation run showed expansion-ON clean and expansion-OFF dirty; three trials
show expansion-ON consistently accepting 2 distractors (`[2, 2, 2]`) and
expansion-OFF mostly clean. One run of each was not enough to tell them apart, and
the first conclusion drawn from it — "expansion got it right" — was wrong. Stated
plainly rather than quietly amended: **n=1 comparisons between two LLM
configurations are not measurements.**

**Third, `malware_relation` is rock-solid in both configurations** (`[0,0,0]`
either way). The corpus's flagship distractor is never accepted. The instability
is confined to `prior_incidents`, and it has a plausible cause: that query
*deliberately asks about the distractors' own subject matter* using their
vocabulary ("prior", "unrelated", "security incidents"). Its `probes` note in
`eval_set.yaml` anticipates exactly this pressure. Under expansion, sub-queries
like *"historical security breaches at the exchange"* strip away the
"unrelated to this theft" qualifier that makes the correct answer "none" — so the
assessor is asked a subtly different question than the investigator asked.

---

## Conclusion

**The agentic self-correction layer is not recommended for this corpus**, on the
following grounds:

1. **It never fires.** 1/8 queries invoked the refiner; 0/8 retried. On a corpus
   where `top_k=8` retrieves every document, round 1 has already seen everything —
   there is nothing a second retrieval can surface. The mechanism is structurally
   inert here, exactly as predicted before implementation.
2. **Its one decision was correct but redundant.** Declining to retry on
   `malware_relation` produced the same output as not having the mechanism at all.
3. **It costs one extra LLM call on every zero-evidence query** for that null
   result.

It is kept in the codebase, behind an explicit call site rather than wired into
`app.py`, because the conditions under which it *would* earn its cost are known
and are the conditions the architecture already targets (`docs/architecture.md`:
10K–100K documents):

- when `top_k << corpus size`, round 1 no longer sees everything, and "the wording
  missed it" becomes a real failure mode rather than an impossible one;
- multi-hop questions, where round 2's query depends on an entity discovered in
  round 1.

Neither condition holds at 8 documents. **The honest summary is that this was
measured, found inert, and retained as scaffolding for a corpus size the project
does not yet have** — not that it improved anything.

### The more valuable outcome

The eval built to measure the agentic layer instead found a **stability defect in
the existing baseline**. `prior_incidents` flips between 0 and 2 accepted
distractors across identical runs, which means:

- `docs/evaluation.md`'s `hybrid + assessment → 1.00 distractor exclusion` should
  be read as "1.00 on the sampled run," not as a stable property;
- the ablation table has been reporting single-sample results for a
  non-deterministic system throughout;
- **the fix is not more agentic machinery — it is running each config n times and
  reporting variance.**

That is a bigger correction to the project's claims than anything the retry loop
would have contributed, and it was only visible because the agentic row's
unexpected 0.92 forced a look underneath an aggregate that had previously always
agreed with the design narrative.

---

## Verification

- `uv run pytest tests/ -v` — **86 passed** (65 pre-existing + 21 new), no API key
  or Qdrant required.
- `uv run python eval/run_eval.py` — full 8-query run against the live OpenAI API
  (`gpt-4o-mini`) and Qdrant; output above is unedited except for stripped log
  lines. Wall time 121.8s.
- `uv run python eval/run_eval.py --quick` — 3-query subset, 51.5s.
- Isolation and 3-trial stability runs: scripts are reproducible from the code
  quoted above (`retrieve_with_retry(..., expand=..., max_rounds=1)`).
- Case-neutrality: `grep -riE "tornado|solana|phishing|5 million|ransom|crypto"
  src/ app.py` → empty, including the new `QUERY_REFINEMENT_SYSTEM_PROMPT`.
- `uv run ruff check` → clean.

### Known limitation of this evaluation

The 3-trial stability check covers **2 of 8 queries**. The remaining six were
measured once each, so their reported figures carry the same single-sample caveat
this document raises about `prior_incidents`. A full variance run over all 8
queries × n trials × 8 configs was not performed — it is the obvious next step and
would replace every point estimate in `docs/evaluation.md` with a mean and a
range.
