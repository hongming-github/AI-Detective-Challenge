# Retrieval Strategy

## The choice: Multi-Step Retrieval

**We chose multi-step over single-step.** Single-step retrieval cannot solve this task — not
"performs worse," but *structurally cannot*, for two independent reasons that we measured
before writing the code.

---

## Why single-step fails here

### Reason 1: the answer is not in any one document

Single-step retrieval returns the closest matching document. But evidence for an investigative
question is **distributed across documents**: the entry vector is in one file, the fund movement
in another, the recon activity in a third.

Ask *"how did the attacker do it?"* and there is no single closest document that answers it. The
best possible single-step result is a partial answer that reads like a complete one — the worst
kind of wrong for an investigator.

### Reason 2: the corpus is built to defeat similarity search

Three of the eight case files are **distractors that are topically identical to the real
evidence and explicitly state they are irrelevant**:

> "However, there is no direct link between this malware and the stolen cryptocurrency funds."
> — case_4

Measured vocabulary overlap across the corpus:

| Term | Appears in |
|---|---|
| security | 7 of 8 files |
| exchange | 7 of 8 files |
| hacker | 6 of 8 files |

An embedding of a distractor sits close to an embedding of real evidence because they discuss
the same subject in the same words. Worse, the disclaiming sentence *increases* lexical overlap
with the query while *reversing* the document's evidentiary value.

**No *fixed* similarity threshold separates these.** We measured this rather than asserting it,
and the result is narrower than the claim we started with — worth stating precisely, because the
precise version is the stronger one.

Per query, a threshold often *does* work. On *"How were the stolen funds laundered?"* the
evidence scores 0.645/0.644 and the best distractor 0.410 — a cutoff at 0.5 separates them
cleanly. Any claim that "similarity can't tell these apart" is simply false for that query.

The problem is that a threshold must be **one fixed number across all queries**, and no such
number exists. Measured over the full eval set:

| Constraint | Value |
|---|---|
| Must keep the weakest real evidence (case_1, "Who is responsible?") | t ≤ **0.179** |
| Must reject the strongest distractor (case_4, "Was the malware campaign related?") | t > **0.665** |

The constraints conflict by 3.7×. And the counter-example is not a fluke — it is *structural*:
on the query whose true answer is "no", the distractor is the **single highest-scoring document
in the entire evaluation set** (0.665, ranked #1 of 8). At a cutoff of 0.65 it is the *only*
surviving document.

That is not a bug in the embedding. *"Was the malware campaign related?"* and *"the malware was
not related"* are near-identical semantically. **The distractor is maximally similar precisely
because it addresses the question — it just answers it negatively.** Similarity measures
aboutness; it cannot measure polarity.

Single-step retrieval therefore returns the distractor with a high score and no way to know it
shouldn't. The failure is silent and confident.

---

## The three steps

The task specifies that multi-step means *"retrieve supporting evidence first."* We interpret
that deliberately: we retrieve **candidates** first, then **read them** to decide which are
actually supporting evidence. Retrieval proposes; reading disposes.

```
query → 1. expand → 2. hybrid retrieve + RRF fuse → 3. assess by reading → report
```

### Step 1 — Query expansion

An LLM rewrites the question into sub-queries covering distinct investigation facets. Real
output for *"How were the stolen funds laundered?"*:

```
How were the stolen funds laundered?          (original, always retained)
Methods of laundering stolen funds
Key individuals involved in the laundering process
Timeline of transactions related to the stolen funds
Locations used for laundering activities
```

This directly addresses failure Reason 1: each sub-query can reach a document the original
query would miss. The original is always kept, so a failed expansion degrades to "search what
was asked" rather than losing the query.

### Step 2 — Hybrid retrieval (dense + BM25), fused with RRF

Dense and lexical retrieval run in parallel over the same corpus and are merged by Reciprocal
Rank Fusion.

**BM25 is load-bearing, not a checkbox.** In a topically uniform corpus, dense embeddings smear
documents together — but the *discriminating* terms are rare proper nouns, exactly where lexical
matching wins. Measured on the real corpus:

| Query | Top result | Score | Everything else |
|---|---|---|---|
| "Tornado Cash mixer" | case_5 | **3.09** | **0.00** |
| "SQL injection database" | case_6 | 2.09 | 0.81 |
| "Solana wallet" | case_2 | 1.35 | 0.49 |

The 3.09-vs-zero separation is the argument. Dense retrieval cannot produce that gap here.

RRF is rank-based, which matters: scores from different retrievers and different sub-queries are
not comparable to each other, and RRF does not require them to be.

### Step 3 — Relevance assessment (the step that makes it work)

One batched LLM call reads every candidate and returns a verdict — `relevant` / `ambiguous` /
`not_relevant` — plus reasoning grounded in the document's own words.

This addresses failure Reason 2. Similarity cannot act on the sentence *"there is no direct
link"*. Reading can. Real output:

| Document | Verdict | Reasoning (verbatim, abridged) |
|---|---|---|
| case_5 (evidence) | `relevant` | "details how the stolen cryptocurrency was moved through a decentralized mixer..." |
| case_4 (distractor) | `not_relevant` | "**explicitly states there is no direct link** between this malware and the stolen cryptocurrency funds" |

Verified stable across repeated runs: **3/3 distractors demoted, 2/2 evidence documents
retained.**

One call for N candidates, not N calls — batching is deliberate, for latency and cost. It also
introduced a real bug (see "What went wrong" below).

### Measured against the alternatives

Full ablation in [evaluation.md](evaluation.md); the summary, over 8 hand-labeled queries:

| Config | Evidence recall | Distractor exclusion |
|---|---|---|
| dense only, no assessment | 1.00 | 0.00 |
| bm25 only, no assessment | 1.00 | 0.00 |
| hybrid, no assessment | 1.00 | 0.00 |
| dense + threshold @ 0.50 | 0.83 | 0.71 |
| dense + threshold @ 0.55 | 0.58 | 0.71 |
| **hybrid + assessment (full)** | **1.00** | **1.00** |

Two honest caveats about this table:

The three `no assessment` rows score 0.00 **by construction, not by measurement** — if
"predicted relevant" means "retrieved at all", a system that rejects nothing must exclude
nothing. That comparison proves a tautology, so we added the threshold rows as a real
competitor.

**The threshold baseline is genuinely competitive.** At t=0.50 it excludes 71% of distractors —
not a strawman. The full system wins by holding recall at 1.00 while thresholding sacrifices it
(0.83 at t=0.50, 0.58 at t=0.55): the cutoff that rejects distractors also discards real
evidence. The assessment step's advantage is that it **generalizes across queries** without
per-query tuning — not that similarity is helpless.

---

## Why not a cross-encoder reranker

A reranker fixes rank **order**. Our failure mode is **exclusion**.

case_4 is genuinely, correctly, topically relevant to a query about the theft — a reranker
scores it high and is *right* to. The trap survives. A reranker adds a model download and
latency while solving nothing that a reading step doesn't already solve better.

Rejecting it with a reason is the honest engineering answer; adding it reflexively would be
cargo cult.

---

## Ranking and confidence

Every retrieved document carries a confidence score and a reason. **Confidence is banded by
verdict, with position inside the band set by evidence quality:**

| Verdict | Band |
|---|---|
| `relevant` | 0.667 – 1.0 |
| `ambiguous` | 0.333 – 0.667 |
| `not_relevant` | 0.0 – 0.333 |

Position within the band = `0.5 × llm_confidence + 0.5 × retrieval_rank_score` (RRF min-max
normalized within the result set).

**Why bands rather than weights:** ordering becomes *structural* rather than a hope about
multiplier magnitudes. Verified adversarially — a distractor given the **best** retrieval score
in the set *and* 0.95 model confidence:

| Document | Verdict | Confidence |
|---|---|---|
| case_5 (evidence) | relevant | **0.767** |
| case_7 | ambiguous | 0.516 |
| case_4 (distractor, best RRF score) | not_relevant | **0.325** |

The distractor is capped below real evidence **no matter how well it retrieves**.

**Demoted documents are kept in the result set and displayed with their exclusion reason.** That
is a product decision, not debug output: showing a document that scored well on retrieval and
was then rejected *for a stated reason* is the clearest evidence the system does more than
cosine similarity.

---


## Summary

| Decision | Rationale |
|---|---|
| **Multi-step** over single-step | Evidence spans documents; no fixed similarity threshold works across queries (measured: needs t > 0.665 *and* t ≤ 0.179) |
| Query expansion | Reaches evidence a single query structurally cannot |
| Hybrid dense + BM25 | Discriminating terms are rare proper nouns; measured 3.09 vs 0.00 |
| RRF fusion | Rank-based — cross-retriever scores aren't comparable |
| **LLM relevance assessment** | The only mechanism that can read a disclaimer |
| No cross-encoder reranker | Fixes order; our problem is exclusion |
| Verdict-banded confidence | Makes correct ordering structural, not incidental |
