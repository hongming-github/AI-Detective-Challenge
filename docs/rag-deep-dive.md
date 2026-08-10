# RAG in Practice: What Similarity Search Cannot Do

*A walk through a production-shaped RAG pipeline, using a corpus deliberately built to break the
naive version of it.*

---

## The setup

Eight case files from a cybercrime investigation. A detective asks a question. The system must
retrieve the relevant evidence and write a cited report.

This sounds like a textbook RAG exercise, and the textbook solution is four lines:

```python
index = VectorStoreIndex.from_documents(documents)
engine = index.as_query_engine(similarity_top_k=3)
print(engine.query("Was the malware campaign related to the theft?"))
```

That solution is wrong here, and the way it is wrong is worth understanding, because it is the
same way it is wrong on most real corpora. The failure is not "slightly lower recall." It is a
confident, well-cited, wrong answer.

Here is the document that breaks it — `case_4.txt`, in full:

> A cybersecurity firm reported an increase in malware infections targeting corporate devices.
> The malware was designed to capture keystrokes and send them to remote servers.
>
> Investigators found evidence that some of the malware-infected devices belonged to financial
> institutions. **However, there is no direct link between this malware and the stolen
> cryptocurrency funds.**
>
> Experts believe the malware campaign was orchestrated by a well-known hacker group, but its
> primary targets were banking institutions rather than crypto exchanges.

Now ask: *"Was the malware campaign related to the theft?"*

The true answer is **no**, and this document is where the "no" lives. But an embedding model
does not read it that way. Measured against a live Qdrant instance with OpenAI
`text-embedding-3-small`:

```
Query: "Was the malware campaign related to the theft?"
  case_4  0.6649   ← the distractor, ranked #1 of 8
  ...
```

`case_4` is not merely retrieved. It is **the single highest-scoring document across the entire
8-query evaluation set** — higher than any real evidence document scores on any query. A naive
pipeline with `top_k=3` puts it first, hands it to the LLM as context, and the LLM writes a
report about a malware campaign.

Why? Because *"was the malware campaign related to the theft?"* and *"there is no direct link
between this malware and the stolen funds"* share nearly all of their vocabulary and differ only
in **polarity**. Cosine similarity has no representation for negation.

> **Similarity measures aboutness. It does not measure polarity.**
>
> The document that answers your question "no" is maximally similar to your question —
> *because* it addresses it.

This is the whole article. Everything below is engineering in response to that one sentence.

---

## Part 1 — Ingestion: the details that quietly ruin retrieval

Before retrieval can be interesting, ingestion has to not sabotage it. Two things matter more
than people expect.

### 1.1 Metadata gets embedded unless you stop it

LlamaIndex's `SimpleDirectoryReader` stamps filesystem metadata onto every `Document`:
`file_path`, `file_size`, `file_type`, `creation_date`, `last_modified_date`, `file_name`. By
default, **that metadata is rendered into the text that gets embedded.**

So the vector for `case_4.txt` is not an embedding of the case file. It is an embedding of:

```
file_path: /srv/investigations/corpus/Sample/case_4.txt
file_size: 612
file_type: text/plain
creation_date: 2026-08-01
...
A cybersecurity firm reported an increase in malware infections...
```

Every document in the corpus gets the same ~40 tokens of near-identical prefix. On a corpus
already suffering from excessive similarity, this **actively pushes embeddings closer together**.
It is also non-portable: the same corpus at a different path produces different vectors.

The fix is per-key, and the reasoning differs per key:

```python
filesystem_keys = [
    "file_path", "file_size", "file_type",
    "creation_date", "last_modified_date", "file_name",
]

# `source` — KEEP in both views. Short, stable citation key ("case_1.txt") the
#   LLM needs in order to cite; varies per-doc, so it does no embedding harm.
# `case_id` — EXCLUDE from embedding (constant across a whole ingestion run, so
#   it adds zero discriminating signal), keep for the LLM for citation
#   disambiguation in a multi-case context.
# filesystem keys — EXCLUDE from both. Noise for embedding, noise for reasoning,
#   non-portable, and they leak local directory structure into generated reports.
doc.excluded_embed_metadata_keys = list(dict.fromkeys([*filesystem_keys, "case_id"]))
doc.excluded_llm_metadata_keys = list(filesystem_keys)
```

*(from `src/ingest.py`)*

The metadata stays on the node — it is still available for filtering and citation lookup. It
just stops polluting the two text views that matter.

**The general point:** "what gets embedded" and "what the node stores" are different questions.
Frameworks blur them by default, and the default is wrong.

### 1.2 Build for the corpus you'll have, not the one you have

Eight ~150-word files do not need chunking, batching, or persistence. A corpus of 10K–100K
documents needs all three, and retrofitting them is a rewrite.

```python
def chunk_documents(docs, chunk_size=512, chunk_overlap=64):
    """Real chunker, not a stub — required at 10K-100K scale even though the
    ~150-word sample files won't actually split."""
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.get_nodes_from_documents(docs)


embed_model = OpenAIEmbedding(
    model=EMBED_MODEL,
    api_key=get_openai_api_key(),
    embed_batch_size=100,   # one API call per 100 chunks, not one per chunk
)

# Idempotent: a second run must not pay for re-embedding.
if collection_exists and existing_count > 0 and not force:
    logger.info("collection %r already has %d points; skipping re-embedding", ...)
    return VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
```

The idempotency check is the one people skip. At 8 documents, re-embedding costs nothing. At
100K, an accidental re-ingest in CI is a real bill and a ten-minute stall.

Note the subtlety on the skip path: it **still needs `embed_model`**, because
`VectorStoreIndex.from_vector_store` uses it to embed *queries* at search time. Skipping
document embedding does not mean skipping the embedder.

---

## Part 2 — Retrieval: why dense-only loses

### 2.1 The corpus is topically uniform

Measured term overlap across the eight files:

| Term | Appears in |
|---|---|
| security | 7 of 8 files |
| exchange | 7 of 8 files |
| hacker | 6 of 8 files |

Every document is about the same incident, in the same words. Dense embeddings smear together.
What actually *discriminates* between these documents is rare proper nouns — and rare proper
nouns are exactly where lexical matching beats dense retrieval.

Measured BM25 scores on the real corpus:

| Query | Top result | Score | Everything else |
|---|---|---|---|
| "Tornado Cash mixer" | case_5 | **3.09** | **0.00** |
| "SQL injection database" | case_6 | 2.09 | 0.81 |
| "Solana wallet" | case_2 | 1.35 | 0.49 |

A 3.09-vs-0.00 separation. Dense retrieval cannot produce that gap on this corpus — an embedding
of "Tornado Cash" is close to embeddings of every other crypto-laundering phrase, which is the
whole point of embeddings and precisely the wrong behavior when the proper noun *is* the signal.

**This is the general argument for hybrid retrieval,** and it is stronger than "hybrid is
usually better": dense retrieval generalizes across vocabulary, which is a feature when the user
paraphrases and a bug when a rare exact token is the discriminating evidence. Real corpora have
both. So run both.

### 2.2 Fusing them: RRF, and why not score normalization

The naive fusion is to normalize both score sets and take a weighted sum. Don't. A BM25 score of
3.09 and a cosine similarity of 0.6649 are not on comparable scales, are not comparably
distributed, and the mapping between them shifts per query.

Reciprocal Rank Fusion sidesteps the problem by discarding magnitudes entirely and using only
rank:

```
RRF(d) = sum over retrievers r of  1 / (k + rank_r(d))        with k = 60
```

```python
def build_retriever(index, nodes, *, similarity_top_k=8, mode="hybrid"):
    if mode == "dense":
        return index.as_retriever(similarity_top_k=similarity_top_k)
    if mode == "bm25":
        return BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=similarity_top_k)

    dense = index.as_retriever(similarity_top_k=similarity_top_k)
    bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=similarity_top_k)
    return QueryFusionRetriever(
        retrievers=[dense, bm25],
        mode=FUSION_MODES.RECIPROCAL_RANK,
        similarity_top_k=similarity_top_k,
        num_queries=1,   # we do query expansion ourselves; don't pay for it twice
        use_async=False,
    )
```

*(from `src/retrieval.py`)*

Two design notes worth stealing:

- **`mode` exists for the ablation, not for production.** The evaluation harness needs to measure
  each leg in isolation. Exposing that as a parameter on the one function that builds retrievers
  means the fusion recipe is defined in exactly one place, instead of being re-implemented in the
  eval script and silently drifting.
- **`num_queries=1` disables the framework's own internal LLM query expansion.** We do expansion
  explicitly, one level up. Leaving the default on would issue a second, redundant, invisible LLM
  call per retrieval. Framework defaults that silently call an LLM are a recurring source of
  mystery latency and cost.

### 2.3 Query expansion: because the answer isn't in one document

Ask *"How did the hacker gain access?"* The entry vector is in `case_1`. The credential-stuffing
reconnaissance that preceded it is in `case_3`. **No single document answers the question.**
Single-step retrieval's best possible output is a partial answer that reads like a complete one
— the worst failure mode for an investigator.

So an LLM rewrites the question into facets first. Real output for *"How were the stolen funds
laundered?"*:

```
How were the stolen funds laundered?              ← original, always retained
Methods of laundering stolen funds
Key individuals involved in the laundering process
Timeline of transactions related to the stolen funds
Locations used for laundering activities
```

```python
def expand_query(query: str, llm: LLM) -> tuple[list[str], bool]:
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=QUERY_EXPANSION_SYSTEM_PROMPT),
        ChatMessage(role=MessageRole.USER,   content=build_query_expansion_prompt(query)),
    ]
    failed = False
    try:
        response = llm.chat(messages)
        sub_queries = _parse_expansion_response(response.message.content or "")
        if not sub_queries:
            failed = True
    except Exception:
        logger.exception("query expansion failed for %r; falling back to original", query)
        sub_queries, failed = [], True

    # The original query is ALWAYS included: expansion failure degrades to
    # "search for what was asked", never to "lose the question".
    return [query] + [q for q in sub_queries if q and q != query], failed
```

Then each sub-query hits the retriever, and results are deduplicated by node id, keeping the best
score seen:

```python
best_by_node_id: dict[str, NodeWithScore] = {}
for sub_query in sub_queries:
    for candidate in retriever.retrieve(sub_query):
        node_id = candidate.node.node_id
        existing = best_by_node_id.get(node_id)
        if existing is None or (candidate.score or 0.0) > (existing.score or 0.0):
            best_by_node_id[node_id] = candidate
```

A document surfaced by three sub-queries is assessed once, not three times.

---

## Part 3 — The step that actually solves the problem

Retrieval has now done everything retrieval can do. `case_4` is still ranked #1 for
*"Was the malware campaign related to the theft?"*, because it deserves to be — it is the most
topically relevant document in the corpus for that question.

The standard next move is a **similarity threshold**. It is a real competitor and deserves a real
measurement, not a strawman.

### 3.1 Thresholding, measured honestly

Sweep `t ∈ {0.45, 0.50, 0.55}` over dense cosine scores across all 8 hand-labeled queries:

| config | evidence recall | distractor exclusion |
|---|---|---|
| dense only, no assessment | 1.00 | 0.00 |
| bm25 only, no assessment | 1.00 | 0.00 |
| hybrid, no assessment | 1.00 | 0.00 |
| dense + threshold@0.45 | 0.83 | 0.62 |
| dense + threshold@0.50 | 0.83 | **0.71** |
| dense + threshold@0.55 | 0.58 | 0.71 |
| **hybrid + assessment (full system)** | **1.00** | **0.97** [0.92–1.00] |

The assessment row is a mean over 5 trials with the observed range; the retrieval-only rows are
deterministic and need none. That bracket is not decoration — an earlier version of this article
reported **1.00** there, because the first run of the eval happened to produce 1.00. Five runs do
not. Part 9 is about what else that discovery took down with it.

**Thresholding excludes 71% of distractors.** That is not nothing. On individual queries it is
perfect. Here are the real dense scores for *"How were the stolen funds laundered?"*:

```
case_2  0.6453  EVIDENCE
case_5  0.6439  EVIDENCE
case_1  0.4332
case_4  0.4102  DISTRACTOR
case_6  0.3831  DISTRACTOR
case_3  0.3393
case_7  0.3381
case_8  0.3253  DISTRACTOR
```

Any cutoff in `(0.4102, 0.6439]` separates evidence from distractors perfectly. **On this query,
you do not need an LLM at all.** Claiming "similarity search can't tell these apart" would be
straightforwardly false.

So the honest question is not *"does a threshold work?"* It is: **does one fixed threshold work
across every query?** Because a threshold is one number, chosen once, at deploy time — you do not
get to retune it per query, since retuning requires knowing the answer.

Measured across the whole eval set:

```
BEST-SINGLE-THRESHOLD ANALYSIS (dense cosine, whole eval set)
==============================================================
Weakest expected-relevant score (must be KEPT, so t <= this):
  0.1786  case_1.txt  (query: attribution)
Strongest distractor score (must be REJECTED, so t > this):
  0.6649  case_4.txt  (query: malware_relation)

NOT FEASIBLE: no single fixed threshold works across the whole eval set.
  Need t > 0.6649 to reject distractor 'case_4.txt' (query 'malware_relation'),
  but need t <= 0.1786 to keep evidence 'case_1.txt' (query 'attribution').
  0.6649 >= 0.1786: the constraints conflict directly.
```

The constraints conflict by **3.7×**, in the wrong direction. And the conflict is structural, not
noise: on the one query whose true answer is "no," the distractor outscores every piece of real
evidence in the entire corpus.

> **The accurate claim is narrower than the exciting one.** It is not "similarity cannot
> separate distractors from evidence" — it demonstrably can, on 5 of 8 queries at `t=0.50`. It is
> **"no fixed threshold generalizes across queries, and the query where it fails hardest fails by
> the maximum possible margin."**

That narrower claim is the one that justifies the architecture, and it is the one an interviewer
should push you toward. A candidate who says "we added an LLM reranker because similarity search
doesn't work" has not measured anything.

### 3.2 The reading step

The fix is to make something actually *read* the document and decide whether it is evidence — not
whether it is *about* the right topic.

```python
def assess_relevance(query, candidates, llm) -> tuple[list[Assessment], bool]:
    """ONE batched LLM call for all candidates, never one call per candidate."""
    if not candidates:
        return [], False

    texts = [c.node.get_content() for c in candidates]
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=RELEVANCE_ASSESSMENT_SYSTEM_PROMPT),
        ChatMessage(role=MessageRole.USER,
                    content=build_relevance_assessment_prompt(query, texts)),
    ]

    failed = False
    try:
        raw_text = (llm.chat(messages).message.content or "")
    except Exception:
        logger.exception("relevance assessment LLM call failed for query %r", query)
        raw_text, failed = "", True

    parsed = _parse_assessment_response(raw_text, len(candidates))
    return [
        Assessment(node=c.node, retrieval_score=c.score or 0.0,
                   verdict=verdict, reasoning=reasoning, llm_confidence=confidence)
        for c, (verdict, reasoning, confidence) in zip(candidates, parsed)
    ], failed
```

The load-bearing part of the prompt:

```text
Search retrieves documents that are topically similar to the query, but topical
similarity is not the same as being evidence for the query — some retrieved
documents will discuss the same subject matter as the query while explicitly
stating that they are unrelated, unconnected, or irrelevant to it. A document
like that is NOT evidence for the query, even though it shares vocabulary with
documents that are.

For each candidate, decide: does this document actually support answering the
investigator's query, based on what it says — not merely what it is about?
```

And the real output for the query that defeats every threshold:

Real output (verbatim, abridged), on the query that defeats every threshold:

| Document | Verdict | Reasoning |
|---|---|---|
| case_5 (evidence) | `relevant` | "details how the stolen cryptocurrency was moved through a decentralized mixer..." |
| case_4 (distractor) | `not_relevant` | "**explicitly states there is no direct link** between this malware and the stolen cryptocurrency funds" |

Verified stable across repeated runs: **3/3 distractors demoted, 2/2 evidence documents
retained.**

Retrieval ranked `case_4` #1. Reading demoted it to the bottom, **and quoted the sentence that
did it.**

### 3.3 The bug this design causes, and the prompt fix

Batching every candidate into one call is right for latency. It also introduces a failure mode
that took a real eval run to catch.

On *"How were the stolen funds laundered?"*, ground truth is two documents: `case_5` (mixer) and
`case_2` (structuring funds into an anonymous wallet). `case_5` is the more on-the-nose document.
In the batched call, **`case_5` squeezed `case_2` out** — the model returned `case_2` as
ambiguous, because when you show an LLM a list, it starts ranking the list against itself instead
of judging each item against the query.

The report was then written on half the available evidence, and looked complete.

The fix is prompt-level, and it is more forceful than you'd expect to need:

```text
Assess every candidate independently, strictly against the query alone, as if it
were the only document you had been shown. Never compare one candidate to
another, and never let one candidate's verdict or reasoning influence another's.
More than one candidate can be "relevant" at once — each is judged on its own
merits, not ranked against the rest. A candidate that answers the query less
directly, less completely, or less precisely than another candidate is NOT on
that basis "ambiguous" or "not_relevant" — completeness relative to a sibling
document is not part of this decision.
```

**Generalizable lesson:** batching is a latency optimization that silently changes the task from
*classification* to *ranking*. If you batch, say so in the prompt, and write the regression test.
`laundering` in `eval/eval_set.yaml` exists solely to catch this class of bug.

### 3.4 Parse defensively; degrade visibly

Two rules, both learned the hard way.

**Malformed LLM output must degrade per-candidate, never crash the pipeline:**

```python
def _parse_assessment_response(text, expected_count) -> list[tuple[str, str, float]]:
    fallback = ("ambiguous",
                "assessment response was missing or malformed for this candidate", 0.0)
    results = [fallback] * expected_count
    ...
    for item in assessments:
        try:
            index = item["index"]
            if not isinstance(index, int) or not (0 <= index < expected_count):
                continue                       # out-of-range index: ignore, don't crash
            verdict = item.get("verdict")
            if verdict not in VALID_VERDICTS:
                results[index] = ("ambiguous",
                                  f"model returned an unrecognized verdict {verdict!r}", 0.0)
                continue
            confidence = max(0.0, min(1.0, float(item.get("confidence", 0.0))))
            results[index] = (verdict, str(item.get("reasoning") or "no reasoning"), confidence)
        except Exception:
            logger.warning("could not parse individual assessment item: %r", item)
            continue                           # one bad item must not kill the other seven
    return results
```

It is a pure function — no LLM call — so the entire failure surface is unit-testable without a
network.

**A dead pipeline stage must be visible, not merely survivable.** Every stage returns a `failed`
flag alongside its result:

```python
@dataclass
class RetrievalResult:
    query: str
    sub_queries: list[str]
    assessments: list[Assessment] = field(default_factory=list)
    expansion_failed: bool = False
    assessment_failed: bool = False
```

The distinction matters enormously. If assessment fails and every candidate silently falls back
to `"ambiguous"`, the UI shows eight plausibly-hedged verdicts. It looks like a cautious system.
It is a dead one. `assessment_failed=True` lets the caller say so.

> **A pipeline that looks healthy while a core stage is dead is worse than one that visibly
> fails.**

---

## Part 4 — Confidence scores that mean something

Naive approach: `confidence = retrieval_score * verdict_weight`.

This breaks immediately, and the arithmetic shows why. RRF scores are `1/(60+rank)` ≈ **0.016**.
Multiply by any weight and every candidate lands in `[0.003, 0.033]`. Every UI confidence bar is
a flat sliver. The scores are technically ordered and practically meaningless.

Two fixes:

**1. Normalize within the result set.** RRF scores are only meaningful in relative terms anyway,
so min-max normalizing within the set loses nothing and recovers the full `[0, 1]` range:

```python
def __post_init__(self) -> None:
    if not self.assessments:
        return
    scores = [a.retrieval_score for a in self.assessments]
    lo, hi = min(scores), max(scores)
    spread = hi - lo
    for a in self.assessments:
        # all-tied or single-candidate sets have no spread — fall back to
        # best-in-set rather than dividing by zero
        a.retrieval_rank_score = 1.0 if spread == 0 else (a.retrieval_score - lo) / spread
```

**2. Band by verdict, so the verdict is structurally dominant.**

```python
VERDICT_BAND = {
    "relevant":     (2/3, 1.0),
    "ambiguous":    (1/3, 2/3),
    "not_relevant": (0.0, 1/3),
}

@property
def within_band(self) -> float:
    return 0.5 * self.llm_confidence + 0.5 * self.retrieval_rank_score

@property
def final_confidence(self) -> float:
    low, high = VERDICT_BAND.get(self.verdict, VERDICT_BAND["not_relevant"])
    return low + self.within_band * (high - low)
```

The verdict picks the band; evidence quality picks the position within it.

This guarantees the product's key property **structurally, not by luck of magnitudes**: a
distractor that dominated retrieval (`retrieval_rank_score = 1.0`) but was read and demoted to
`not_relevant` is capped at `1/3`. It can never outrank a `relevant` document, whose band starts
at `2/3`. No tuning of a multiplier can accidentally break that.

Note also that the demoted document is **not zeroed and not deleted** — it keeps a nonzero,
sortable score, because the UI shows it. Which brings us to the actual product decision.

---

## Part 5 — Show the rejects

Most RAG systems throw away what they filter out. This one displays it:

```
EVIDENCE
  (none — no documents survived assessment for this query)

RETRIEVED BUT EXCLUDED
  case_4.txt   not_relevant
    "explicitly states there is no direct link between this malware and the
     stolen cryptocurrency funds"
```

For *"Was the malware campaign related to the theft?"* the correct answer is **zero evidence
documents**, and the entire finding lives in the rejection. A system that returns an empty
result set here is right but useless. A system that shows you *what it rejected and why* has
answered the question: the malware campaign was not related, and here is the document that says
so.

This is not debug output. It is the deliverable. In any domain where a human is accountable for
the conclusion — legal, medical, compliance, investigation — **the audit trail of what was
considered and discarded is part of the answer.**

---

## Part 6 — Prompt engineering constraints worth knowing

Two constraints shaped every prompt in this system, and both are the kind of thing that gets
asked about.

### 6.1 Prefix-cache friendliness

Prompt caching is a **prefix match**. One byte of drift near the front invalidates everything
after it. So every prompt is ordered **static → volatile**:

1. Static prefix, byte-identical across all requests: system role, output schema, report
   structure.
2. Volatile suffix, per request: retrieved evidence, then the user's query.

The classic mistake is a report generator whose system prompt opens with
`f"Report generated on {datetime.now()}"`. That single line pushes volatile bytes to position
zero and **destroys the cache on every single request, forever.**

Note where the query goes:

```python
def build_relevance_assessment_prompt(query: str, candidates: list[str]) -> str:
    """Assemble the assessment user turn: candidates first, query LAST."""
    numbered = "\n".join(
        f"[{i}] {json.dumps(text, sort_keys=True)}" for i, text in enumerate(candidates)
    )
    return (
        f"{RELEVANCE_ASSESSMENT_CANDIDATES_LABEL}{numbered}"
        f"\n\n{RELEVANCE_ASSESSMENT_QUERY_LABEL}{query}"
    )
```

Candidates before query, because across requests hitting the same candidate set (re-assessment,
retries), the query is the only part that varies. And `sort_keys=True` on the serialization, so
identical data always produces identical bytes.

**One honest caveat, which is itself an interview-worthy point:** at this corpus size the static
prefix is ~721 tokens, below OpenAI's 1024-token cache minimum. **Caching does not actually
engage yet.** It engages for free once larger candidate sets push the prefix past the threshold.
Claiming "we implemented prompt caching" today would be false; the ordering is correct, costs
nothing to get right up front, and would be expensive to retrofit.

### 6.2 Case-neutrality

**No prompt contains a single case-specific fact.** No "Tornado Cash," no "$5 million," no
"phishing." Prompts describe the *task shape*; all case content arrives as retrieved context at
runtime.

Enforced mechanically:

```bash
grep -riE "tornado|solana|phishing|crypto|malware|ransom" src/ app.py   # must return nothing
```

Two payoffs. First, the system runs unchanged on a completely different investigation — the
prompts encode "how to assess evidence," not "facts about this theft." Second, it happens to
guarantee 6.1: **a prompt with no case facts in it is automatically a stable prefix.** The two
constraints point the same direction.

---

## Part 7 — Report generation: two traps

```python
def generate_report(query, assessments, llm) -> Report:
    included = [a for a in assessments if a.verdict in ("relevant", "ambiguous")]
    excluded = [a for a in assessments if a.verdict == "not_relevant"]

    if not included:
        # Do NOT call the LLM over an empty evidence set. There is nothing to
        # ground a report in, and asking anyway invites invention.
        return Report(query=query, markdown=NO_EVIDENCE_TEMPLATE, sources_used=[],
                      sources_excluded=[(_source(a), a.verdict) for a in excluded], ...)

    status_label = {"relevant": "confirmed", "ambiguous": "ambiguous"}
    evidence = [(_source(a), status_label[a.verdict], a.node.get_content()) for a in included]
    ...
```

**Trap 1 — never prompt an LLM over an empty evidence set.** "Write a report using only this
evidence: []" is an invitation to hallucinate. Return a fixed template instead.

**Trap 2 — ambiguous evidence must survive as ambiguous.** It is neither dropped (losing real
signal) nor promoted (overclaiming). It goes to the LLM tagged `status=ambiguous`, and the prompt
requires the label be preserved in the output:

```text
Treat "confirmed" and "ambiguous" evidence differently. Present confirmed
evidence as established. Ambiguous evidence must be explicitly labeled as
ambiguous/unconfirmed wherever it is used — never state it as settled fact.
```

The report structure also mandates a **`## Gaps`** section:

```text
## Gaps
What the query asks about that the evidence does NOT establish: missing
attribution, missing steps, unconfirmed claims, or facets the evidence simply
doesn't address. This section must not be empty if any such gap exists — do not
paper over incomplete evidence.
```

For *"Who is responsible?"*, where the corpus never names an individual, this is what makes the
system say "the evidence does not identify a specific actor" instead of confidently naming a
suspect.

### A bug only a real API call finds

```python
def build_llm() -> LLM:
    """For expansion + assessment: JSON mode on, both prompts demand strict JSON."""
    return OpenAI(model=LLM_MODEL, api_key=get_openai_api_key(),
                  additional_kwargs={"response_format": {"type": "json_object"}})


def build_report_llm() -> LLM:
    """Deliberately a SEPARATE instance. The report prompt wants Markdown, not JSON —
    reusing the JSON-mode instance produces a live 400 from the real API:
    "'messages' must contain the word 'json' ... to use response_format of type
    'json_object'". Caught only by running against the real API."""
    return OpenAI(model=LLM_MODEL, api_key=get_openai_api_key())
```

There was a second one in the same family. Query expansion was originally written as
`llm.complete(prompt, system_prompt=...)`. That is not a real OpenAI parameter — LlamaIndex
forwards it straight through to the SDK, which rejects it with
`got an unexpected keyword argument 'system_prompt'`. **Query expansion was silently dead on
every call** until a real-API run surfaced it. The fix is explicit `ChatMessage` roles:

```python
messages = [
    ChatMessage(role=MessageRole.SYSTEM, content=QUERY_EXPANSION_SYSTEM_PROMPT),
    ChatMessage(role=MessageRole.USER,   content=build_query_expansion_prompt(query)),
]
```

> **Mocked tests cannot find this class of bug.** Both failures are in the shape of the request
> the provider accepts, and a mock accepts anything. Every code path that calls a real API needs
> at least one real run before you claim it works.

Note also *why* the system prompt is passed per-call rather than via the LLM constructor's
`system_prompt` kwarg: this LLM instance is shared between expansion and assessment, which have
completely different system prompts. Baking one in would leak it into the other.

---

## Part 8 — Evaluation, and letting it prove you wrong

Ground truth for all 8 documents was hand-labeled *before* running anything:

```yaml
- id: malware_relation
  query: "Was the malware campaign related to the theft?"
  relevant: []
  ambiguous: []
  not_relevant: [case_4]
  probes: >
    The true answer is "no" — case_4 explicitly disclaims any link. Expects ZERO
    relevant documents; the finding lives entirely in the rejection. A system
    that returns case_4 as relevant here has failed at the one thing this
    architecture exists to do.
```

### Choosing metrics that measure something

**recall@8 is deliberately excluded.** With an 8-document corpus and `similarity_top_k=8`, every
configuration returns all 8 documents for every query. recall@8 is trivially 1.00 regardless of
whether the retriever is any good. Reporting it would be reporting a number that measures
nothing.

The three metrics that do measure something:

- **Distractor exclusion rate** — of the distractors retrieved, what fraction were kept out of
  the predicted-relevant set. *This is the metric for this corpus.*
- **Evidence recall** — of expected-relevant documents, what fraction survived. This is the
  regression test for the batching bug in §3.3.
- **Precision** — of documents predicted relevant, what fraction were expected-relevant.

Queries with no expected-relevant documents report recall and precision as `n/a`, not a
misleading `0/0`.

The same discipline applies to baselines. The `no assessment` rows score 0.00 distractor
exclusion **by construction** — `top_k = corpus size`, so "predicted relevant" is "all 8
documents," always. That is a tautology, not a finding, and it would be true of a random
retriever. Those rows are kept because they are the correct baseline for *evidence recall*, but
their exclusion column is explicitly not cited as evidence for anything. The real baseline is the
threshold sweep in §3.1.

### Where the system loses

Full-system precision is not 1.00. On *"Who is responsible?"*:

```
case_1.txt   relevant      "describes how the hacker executed a phishing attack..."
case_2.txt   relevant      "explains how the stolen funds were moved..."
case_3.txt   relevant      "discusses failed login attempts and credential-stuffing..."
case_5.txt   relevant      "details how the stolen cryptocurrency was moved through..."
case_4.txt   not_relevant  (correctly excluded)
case_6.txt   not_relevant  (correctly excluded)
case_7.txt   not_relevant  "does not provide information about who is responsible"
case_8.txt   not_relevant  (correctly excluded)
```

The model marked four documents relevant; the label expected one. All three true distractors were
still correctly excluded — this is not a distractor leak. It is the model taking a broader reading
of "responsible" than the label did, treating "describes what the attacker did" as partially
answering "who is responsible."

**The ground truth was not revised to match.** The label reflects a reading of the corpus made
before the eval ran; changing it afterward to improve a number is how evals stop measuring
anything. The discrepancy is reported as-is.

### The eval falsified the design narrative

The original `docs/retrieval-strategy.md` asserted: *"no similarity threshold separates these."*

The threshold sweep disproved it. Thresholding works on **5 of 8 queries** at `t=0.50`. The
document was corrected to the narrower, measured claim: no *fixed* threshold works *across*
queries, because the constraints conflict by 3.7×.

> **An evaluation that can only agree with you isn't measuring anything.**

---

## Part 9 — What measurement did to the rest of this article

Everything above was written after the system was built and evaluated once. Then it was
evaluated properly. **Five of this article's claims did not survive**, and the pattern in how
they failed is more useful than any of the individual corrections.

### 9.1 The headline 1.00 was a lucky sample

The published result was `1.00 evidence recall, 1.00 distractor exclusion`. Five identical runs:

| config | evidence recall | distractor exclusion |
|---|---|---|
| hybrid + assessment | 1.00 (5/5) | 0.97 [0.92–1.00] |
| production path | 1.00 (5/5) | 0.98 [0.92–1.00] |
| + agentic retry | 1.00 (5/5) | 0.97 [0.92–1.00] |

Evidence recall survived — 1.00 in all 15 runs, and it is now the best-supported number here.
Distractor exclusion did not. **A 1.00 was always attainable on a lucky run; it was never a
property.**

Every LLM-dependent figure in a RAG eval is a sample from a distribution. Reporting one to two
decimal places without a range is reporting the sample as though it were the parameter.

### 9.2 The benchmark was not measuring the product

Worse than a noisy number: the eval harness called `assess_relevance` directly on raw retriever
output. `app.py` calls `retrieve_and_assess`, which **expands the query into sub-queries first.**

The benchmark never ran query expansion — an entire pipeline stage.

It went unnoticed through five phases because at `top_k=8` on an 8-document corpus both paths
retrieve everything, so they converge. Change `top_k` to 3 and they diverge immediately:

| config | recall@k | evidence recall |
|---|---|---|
| `hybrid + assessment` (published) | **0.83** | **0.83** |
| production path (+ expansion) | **1.00** | **1.00** |

The published row reported a recall regression the product does not have. And the fix produced
the first direct measurement of what query expansion contributes: **recall@k 0.83 → 1.00,
precision 0.64 → 0.82.** That stage had never been measured, because at `top_k = corpus size`
recall is trivially 1.00 for everything — the same property that (correctly) got recall@8
excluded from the metrics also hid expansion's entire contribution.

> **A benchmark that skips a production stage stops being a benchmark the moment the config
> changes.** Check that your eval calls the same entry point your application does.

### 9.3 n=5 is not enough to compare two configurations

Three separate conclusions in this project came from small-sample comparisons, and larger
samples erased all three. The last one is the clearest: one query, `prior_incidents`, measured at
n=20 on both retrieval paths.

```
production:  5/20 = 25%   95% CI [11%, 47%]
no-expand:   7/20 = 35%   95% CI [18%, 57%]
Fisher exact two-sided: p = 0.73
```

Not distinguishable. Separating a genuine 25%-vs-35% difference at 80% power needs **~329 trials
per arm** — 16× what was run, 65× what the original claim rested on.

Then, measuring the *same* query and *same* path again later: **11/20 (55%)**, against the
earlier 5/20 (25%). Both are legitimate n=20 samples whose confidence intervals overlap.

> **Detecting that failures happen is cheap. Comparing two failure rates is expensive.** These
> are different experiments with budgets that differ by an order of magnitude, and conflating
> them is the single most repeated mistake in this project.

### 9.4 The obvious prompt fix made things strictly worse

One query accounts for all remaining instability. It asks *"Were there any prior security
incidents at the exchange **unrelated to this theft**?"* — a true-negative query where the
correct answer is zero documents.

The assessor accepts the distractors 25–55% of the time, and its reasoning is not unreasonable:

> *"This document describes a minor security breach two weeks before the hack, indicating
> another prior incident unrelated to the theft."*

The document says *"here is a prior incident unrelated to the theft."* The query asks for prior
incidents unrelated to the theft. **Under the prompt's own definition — "contains information
that directly helps answer the query" — that is a direct answer.** The label says otherwise
because the query is scoped to an investigation, and a document disclaiming connection is not
evidence *for* the case. The prompt never said that.

So: tighten the prompt. Add a paragraph saying a document disclaiming connection is not evidence
*even when the query is phrased in terms of what lies outside the case.* A/B tested, n=20 per
arm, 320 query-runs:

```
query                 before    after   delta      p
entry_vector           0/20     0/20     +0%   1.000
...  (six queries unchanged) ...
prior_incidents       11/20    20/20    +45%   0.001   <-- WORSE
```

**The target query went from failing half the time to failing every time.** The other seven were
untouched, so the edit was precisely targeted — it just pointed the wrong way.

The reasoning after the change shows exactly what happened:

> `case_6` **relevant** — *"…**which is stated to be unrelated to the current investigation**."*

The model now cites the disclaimer **as its justification for relevance.** The added paragraph
had to say *"unrelated to"*, *"no connection"*, *"outside that matter"* in order to explain what
to exclude — and on a query that itself asks about unrelated matters, that vocabulary made the
disclaiming sentence the most salient feature of every candidate, without reliably conveying
which direction the exclusion runs.

> **Naming the trap in the prompt made it easier to fall into.** A negative instruction shares
> its vocabulary with the positive case it must exclude; raising the salience of that vocabulary
> can invert the intended effect. Prompt edits that add discriminating language must be A/B
> tested, not reasoned about.

Reverted. The system keeps a known 25–55% failure rate on one query, because the alternative
makes it 100%.

### 9.5 The A/B harness needs a guard rail that ignores p-values

One design detail worth stealing. The acceptance rule was **not** "no significant regression."
It was **"no regression at all on any previously-clean query, regardless of p-value."**

Why: at n=20, a real 0% → 15% regression usually does not reach significance. Verified —
`0/20 vs 3/20` gives **p = 0.231**. A naive significance test waves a genuine regression through
as "no change."

Significance is the right bar for *claiming an improvement*. It is the wrong bar for *clearing a
regression*, because the null hypothesis is doing the opposite of the work you want.

### 9.6 What survived

The corrections are narrowing, not demolishing:

- **Evidence recall 1.00** — 15/15 runs, every configuration.
- **`malware_relation` distractor exclusion 1.00** — every trial, every configuration. The query
  the corpus was built around, and the one that defeats every threshold, never fails.
- **Assessment still dominates thresholding** — 0.97 vs 0.00–0.71. The gap is an order of
  magnitude larger than the variance, so the core architectural argument is untouched.
- **The 3.7× threshold conflict** — deterministic, reproducible exactly, unaffected by any of
  this.

Every correction moved a number slightly *down* and its specification considerably *up*. That is
what measurement does to a design narrative when you let it.

### 9.7 A postscript on agentic RAG

While measuring, the obvious next feature was built: a self-correcting retrieval round that
re-searches when a query returns no evidence, using the LLM's own rejection reasons as feedback.

It was measured at three retrieval depths (`top_k` 8, 3, 1) and found **inert at all of them —
for three different reasons.** At k=8 round 1 already sees every document. At k=3 expansion
already restores recall to 1.00, so no round comes back empty. At k=1, where recall is genuinely
broken, the trigger condition (`zero relevant verdicts`) never fires, because a query that finds
one of its two evidence documents is not empty. **The trigger is negatively correlated with the
cases it should serve** — it activates almost exclusively on true-negative queries, where
retrying is exactly wrong.

It is not wired into the product.

The same technique *was* adopted elsewhere, though — one LLM call before expansion that
classifies whether the input is a question or a statement, fixing a real defect where a query
whose wording overlapped the domain got silently reinterpreted and answered at high confidence.
Measured: **0/8 false alarms** on the labeled queries, stable across 5 trials.

> Same technique, opposite decisions. The retry was rejected because three measurements said it
> did nothing; the scope check was adopted because a reproducible defect said it was needed.
> **The deciding input was evidence, not whether the technique was fashionable.**

---

## Summary: the decisions, and the reason for each

| Decision | Reason |
|---|---|
| Exclude filesystem metadata from embeddings | Identical noise across all docs pushes vectors together; non-portable |
| Hybrid dense + BM25 | Discriminating terms are rare proper nouns (3.09 vs 0.00 BM25 separation) |
| RRF over score normalization | Scores from different retrievers aren't comparable; ranks are |
| Multi-query expansion | Evidence spans documents; one query structurally can't reach it all |
| **LLM relevance assessment** | **No fixed threshold generalizes across queries — reading does** |
| One batched assessment call | Latency — but requires an explicit anti-ranking instruction |
| Confidence banded by verdict | Guarantees demoted docs sort below relevant ones structurally |
| Show excluded documents | For a "no" answer, the rejection *is* the finding |
| Case-neutral static prompts | Portability across cases; free prefix-cache stability |
| Separate LLM instance for reports | JSON mode is per-prompt-shape, not per-application |
| Real-API verification | Two live bugs were invisible to mocked tests |
| Report ranges, not point estimates | The published 1.00 was one sample of a 0.92–1.00 distribution |
| Eval calls the product's entry point | The benchmark had been skipping query expansion entirely |
| Regression bar ignores p-values | At n=20, a real 0%→15% regression scores p=0.23 |
| Agentic retry built, measured, **not shipped** | Inert at three retrieval depths, for three different reasons |
| Prompt fix A/B tested, **reverted** | Made the target query fail 20/20 instead of 11/20 |

If there is one thing to carry out of the architecture: **retrieval proposes, reading disposes.**
Similarity search is a proposal mechanism. It measures aboutness, and aboutness is not evidence.
Any corpus where a document can be maximally on-topic while being explicitly irrelevant — which
is most real corpora containing negations, disclaimers, exclusions, or superseded records — needs
a step that reads the text and decides.

And one thing to carry out of the process. Every number in the first eight parts of this article
was true when written and produced by a real run against a real API. Five of them were still
wrong, because a single run of a non-deterministic system is a sample, not a measurement — and
because a benchmark can silently diverge from the thing it claims to benchmark.

> **The system was easier to build than to measure honestly, and the measurement is what found
> every real defect.**

---

## Reproducing this

```bash
uv sync
cp .env.example .env                        # add OPENAI_API_KEY
docker run -d --name qdrant -p 6333:6333 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant

uv run python -m src.ingest                 # embed the corpus
uv run streamlit run app.py                 # the UI

uv run pytest tests/ -v                     # 102 tests, no API key or Qdrant needed
uv run python eval/run_eval.py              # full ablation against the real API
uv run python eval/run_variance.py          # n=5 variance over the LLM configs
uv run python eval/run_all_queries_stability.py --trials 20 --out before.json
uv run python eval/compare_stability.py before.json after.json   # A/B a prompt change
```

**Stack:** LlamaIndex · Qdrant · OpenAI (`gpt-4o-mini` + `text-embedding-3-small`) · Streamlit

Every number in this article comes from a real run against a live Qdrant instance and the
OpenAI API — the ablation table, the threshold analysis, and the per-query scores are the
unedited output of `eval/run_eval.py`.
