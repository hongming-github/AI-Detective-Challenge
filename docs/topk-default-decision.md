# Should `similarity_top_k` default drop from 8 to 3?

Phase 6c. `docs/topk-experiment.md` produced a side finding: at `top_k=3`,
evidence recall and distractor exclusion both held at 1.00 while "assessing 3
documents instead of 8." That reads like a free cost reduction, so it was
measured properly before changing a default.

**Decision: keep `similarity_top_k=8`.** The cost saving does not exist. The
reasoning below is the useful part.

---

## The error in the original claim

`top_k` is the per-retrieval limit, but the production path does not run one
retrieval per query. `retrieve_and_assess` expands the query into ~5 sub-queries,
runs the retriever once per sub-query, and **unions the deduplicated results**
before a single batched assessment call.

So the number of documents actually assessed is not `k`. It is
`|union of k results across N sub-queries|`, which on an 8-document corpus
saturates quickly.

Measured on the real production path (`retrieve_and_assess`, expansion on), n=3:

| | evidence recall | distractor excl. | precision | **docs assessed/query** |
|---|---|---|---|---|
| `top_k=3` | 1.00 | 1.00 | 0.75 | **7.5** |
| `top_k=8` | 1.00 | 0.97 | 0.73 | **8.0** |

**7.5 versus 8.0 — a ~6% reduction, not the ~60% the k value suggests.** Five
sub-queries × top-3 each covers almost the entire corpus. The assessment call is
where the token cost lives, and it barely moves.

---

## Two measurement errors this exposed, both worth stating

**1. The eval's `hybrid_assess` row does not represent production.**
`run_eval.py` calls `assess_relevance` directly on raw retriever output — no
expansion. `app.py` calls `retrieve_and_assess`, which expands. At `top_k=8` the
distinction is invisible (everything is retrieved either way), which is why it
went unnoticed. At `top_k=3` it is stark:

```
full ablation @ k=3:  hybrid + assessment (full)    evidence recall 0.83
production path @ k=3: retrieve_and_assess          evidence recall 1.00
```

The published ablation row would have reported a 0.83 recall regression that the
actual product does not have. **A benchmark that skips a production stage stops
being a benchmark the moment the config changes.**

**2. The "3 documents instead of 8" claim in `docs/topk-experiment.md` was
wrong** and is corrected here. That document measured configs where the claim
happened not to matter; it should not have been stated as a cost benefit without
counting documents actually assessed.

---

## What the measurement does show

`top_k=3` is *slightly* better on quality, not worse:

- distractor exclusion 1.00 (3/3 trials) vs 0.97 at k=8, where one trial dropped
  to 0.92 — consistent with the `prior_incidents` instability recorded in
  `docs/agentic-evaluation.md`;
- precision 0.75 vs 0.73, well inside the run-to-run variance both configs show
  (0.69–0.79 vs 0.61–0.79), so not a real difference.

A narrower candidate pool per sub-query appears to make the assessor marginally
more stable. But the effect is one trial's worth of signal on one query, and the
whole point of this project's eval discipline is not to promote that to a finding.

---

## Decision

**Keep the default at 8.** Changing it would buy ~6% fewer assessed documents in
exchange for touching the parameter every published number in
`docs/evaluation.md` depends on. That trade is not worth it on this corpus.

The situation reverses at scale. When the corpus is 10K–100K documents,
sub-query results stop overlapping — the union no longer saturates — and `top_k`
becomes the real cost lever it appears to be here. **`top_k=3` is the right
default for the corpus this architecture targets, and the wrong one for the
corpus it currently has.** The `--top-k` flag added to `run_eval.py` makes that
re-measurable when the corpus grows, without another code change.

---

## Verification

- `uv run python eval/run_eval.py --top-k 3` — full 8-query ablation at k=3
  against the live API.
- Production-path comparison (`retrieve_and_assess`, expansion on, k ∈ {3, 8},
  n=3 each) — the table above; this is the measurement the decision rests on.
- `uv run pytest tests/ -q` — 86 passed.
- No production default was changed. `run_eval.py` gained a `--top-k` flag that
  defaults to `None`, leaving `build_retriever`'s own default untouched when the
  flag is absent.
