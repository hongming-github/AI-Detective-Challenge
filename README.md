# AI Detective — RAG for Cybercrime Investigation

A detective asks a question; the system retrieves candidate case files, **reads each one to
decide whether it is actually evidence**, and writes a cited investigation report.

The corpus is adversarial by design: three of the eight case files are topically identical to
the real evidence but explicitly state they are unrelated. Similarity search ranks them highly
and cannot tell the difference — so this system doesn't rely on similarity alone.

---

## Quick start

**Prerequisites:** Python 3.12+, [uv](https://docs.astral.sh/uv/), Docker, an OpenAI API key.

```bash
# 1. Install dependencies
uv sync

# 2. Add your OpenAI API key
cp .env.example .env
#    then edit .env and set OPENAI_API_KEY=sk-...

# 3. Start Qdrant (vector database)
docker run -d --name qdrant -p 6333:6333 \
  -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant

# 4. Ingest the case files (embeds 8 documents — takes a few seconds)
uv run python -m src.ingest

# 5. Run the UI
uv run streamlit run app.py
```

Open http://localhost:8501 and ask a question.

### Try these queries

| Query | What it demonstrates |
|---|---|
| `How were the stolen funds laundered?` | Evidence spread across two documents |
| `How did the hacker gain access?` | Multi-facet retrieval (entry vector + recon) |
| **`Was the malware campaign related to the theft?`** | **The interesting one.** The true answer is *no*. Every candidate is retrieved, read, and rejected — see the *Retrieved but excluded* section for the reason each one was thrown out. |
| `Who is responsible?` | Thin evidence; the report says so instead of inventing an answer |

---

## What you're looking at

The UI has two sections, and the second is the point:

- **Evidence** — documents that survived assessment, with confidence scores.
- **Retrieved but excluded** — documents that retrieved *well* but were read and rejected,
  each shown **with the sentence that disqualified it**. This is deliberate: it's the clearest
  demonstration that the system does more than cosine similarity.

The sidebar shows the sub-queries the system generated, so you can see the multi-step strategy
actually ran.

---

## Other commands

```bash
# Run the test suite (65 tests, no API key or Qdrant needed)
uv run pytest tests/ -v

# Run the evaluation suite against the real API (~70s, costs a few cents)
uv run python eval/run_eval.py
uv run python eval/run_eval.py --quick   # 3-query subset

# Re-ingest from scratch (deletes and rebuilds the collection)
uv run python -m src.ingest --force
```

---

## Architecture

```
query → 1. expand → 2. hybrid retrieve (dense + BM25) + RRF fuse → 3. assess by reading → report
```

| Step | What it does | Why |
|---|---|---|
| **1. Query expansion** | LLM rewrites the question into sub-queries covering distinct facets | Evidence spans multiple documents; one query can't reach it all |
| **2. Hybrid retrieval** | Dense (Qdrant) + BM25, fused with Reciprocal Rank Fusion | The corpus is topically uniform, so embeddings smear together — the discriminating terms are rare proper nouns, where BM25 wins |
| **3. Relevance assessment** | One batched LLM call reads every candidate and returns a verdict + reasoning | **The step that makes this work.** Similarity can't act on "there is no direct link"; reading can |

**Stack:** LlamaIndex · Qdrant · OpenAI (`gpt-4o-mini` + `text-embedding-3-small`) · Streamlit

---

## Results

Measured over 8 hand-labeled queries ([full ablation](docs/evaluation.md)):

| Config | Evidence recall | Distractor exclusion |
|---|---|---|
| dense / bm25 / hybrid, no assessment | 1.00 | 0.00 |
| dense + similarity threshold @ 0.50 | 0.83 | 0.71 |
| **hybrid + assessment (full system)** | **1.00** | **1.00** |

The threshold baseline is a real competitor, not a strawman — it excludes 71% of distractors.
The full system wins by holding recall at 1.00 where thresholding sacrifices it.

**Why no fixed threshold works:** the eval set needs `t > 0.665` to reject the strongest
distractor, but `t ≤ 0.179` to keep the weakest real evidence. On *"Was the malware campaign
related?"* — a question whose true answer is *no* — the distractor is the **highest-scoring
document in the entire eval set**. That isn't an embedding bug: *"was X related?"* and *"X was
not related"* are near-identical semantically. **Similarity measures aboutness, not polarity.**

---

## Documentation

| Document | Contents |
|---|---|
| [docs/retrieval-strategy.md](docs/retrieval-strategy.md) | **Why multi-step over single-step**, why hybrid + BM25, why no reranker |
| [docs/architecture.md](docs/architecture.md) | Diagrams and component design |
| [docs/evaluation.md](docs/evaluation.md) | Methodology, metrics, full ablation |

---

## Design notes

**Prompts contain no case-specific facts.** The system works unchanged on a different
investigation — prompts describe the task shape; all case content arrives as retrieved context.
Enforced mechanically:

```bash
grep -riE "tornado|solana|phishing|crypto|malware|ransom" src/ app.py   # returns nothing
```

**Prompts are prefix-cache-friendly** — static content first, volatile content (evidence, then
the query) last, so the shared prefix stays byte-identical across requests. Worth being precise:
at this corpus size the static prefix is ~721 tokens, below OpenAI's 1024-token cache minimum,
so **caching does not actually engage yet** — it engages for free once larger candidate sets push
the prefix past the threshold. Claiming "we implemented prompt caching" today would be false; the
ordering is correct and costs nothing to get right up front.

**Built for a larger corpus than the sample.** Ingestion is directory-driven, chunking is real,
embeddings are batched (one API call for N chunks), and the index persists — a second
`src.ingest` run skips re-embedding rather than paying for it again.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `OPENAI_API_KEY is not set` | `cp .env.example .env`, then add your key |
| `Could not reach Qdrant` | `docker start qdrant`, or re-run the `docker run` above |
| UI shows no evidence for a query | May be correct — check *Retrieved but excluded* for why each candidate was rejected |
