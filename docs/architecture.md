# Architecture

## Services

Three containers, orchestrated by `compose.yaml`.

```mermaid
flowchart TB
    subgraph ui["ui container"]
        ST["Streamlit<br/>thin httpx client"]
    end
    subgraph api["api container"]
        FA["FastAPI<br/>/query /report /health"]
        PIPE["pipeline:<br/>expand → retrieve → fuse → assess"]
        BM["BM25 index<br/>in-memory"]
        FA --> PIPE
        PIPE --> BM
    end
    subgraph qd["qdrant container"]
        QV[("Qdrant<br/>named volume")]
    end
    ST -->|"POST /query"| FA
    PIPE -->|"dense search"| QV
    PIPE --> SQL[("SQLite<br/>per-case history")]
    PIPE -.optional.-> S3[("S3<br/>report upload")]
```

The UI holds no pipeline logic — it calls the API over HTTP. This keeps the retrieval path
testable without driving a browser, gives us a `/health` endpoint for compose to gate on, and
lets UI and pipeline scale independently.

## Ingest path

Runs once, offline. Directory-driven — not a hardcoded list of 8 files.

```mermaid
flowchart LR
    A["Sample/*.txt"] --> B["SimpleDirectoryReader"]
    B --> C["SentenceSplitter<br/>~500 tok + overlap"]
    C --> D["Batched embeddings<br/>text-embedding-3-small"]
    D --> E[("Qdrant collection<br/>persisted")]
    C --> F[("BM25 index<br/>in-memory")]
```

Chunking and batching are real, not stubs. The sample files are ~150 words each and won't
actually split — the machinery is there because the target is ~10K–100K documents, and
re-embedding on every run is the thing that breaks at that size.

## Query path

This is the graded core.

```mermaid
flowchart TD
    Q["Detective query"] --> EX["1 · Query expansion<br/>LLM → sub-queries"]
    EX --> DR["Dense retrieve<br/>Qdrant"]
    EX --> BR["BM25 retrieve<br/>rare proper nouns"]
    DR --> RRF["2 · RRF fusion<br/>rank-based merge"]
    BR --> RRF
    RRF --> AS["3 · assess_relevance<br/>ONE batched LLM call<br/>hand-written"]
    AS --> R["relevant"]
    AS --> AM["ambiguous"]
    AS --> NR["not_relevant<br/>← distractors die here"]
    R --> GEN["Report generation<br/>case-neutral prompt"]
    AM --> GEN
    GEN --> UI["Streamlit UI"]
    NR -.->|"shown with reason"| UI
    GEN --> MEM[("SQLite")]
    GEN -.optional.-> S3[("S3")]
```

### 1 · Query expansion

An LLM rewrites the detective's question into several sub-queries covering investigation facets
(entry vector, fund movement, attribution). A hacker's activity spans multiple documents — the
entry vector in one file, the laundering in another — so a single query structurally cannot
reach all the evidence for "how did they do it."

### 2 · Hybrid retrieval + RRF fusion

Dense and BM25 run in parallel, merged by Reciprocal Rank Fusion.

**BM25 is not decoration here.** The corpus is topically uniform — every document is about the
same crypto hack, so they smear together in embedding space. What actually distinguishes them
are rare proper nouns ("Tornado Cash", "Solana", "SQL injection"), which is exactly where
lexical matching beats dense.

RRF is rank-based, so scores from different retrievers and different sub-queries don't need to
be comparable to each other — which they aren't.

### 3 · Relevance assessment

**The step that makes this work.** One batched LLM call reads every candidate and returns a
verdict (`relevant` / `ambiguous` / `not_relevant`) plus reasoning.

The corpus contains documents that are topically identical to the real evidence but explicitly
irrelevant — they *say so in plain text*. Cosine similarity ranks them high; it has no way to
act on the sentence "there is no direct link between this malware and the stolen cryptocurrency
funds." A reading step does.

One call for all candidates, not one per candidate — latency matters.

### Rejected: cross-encoder reranking

A reranker fixes rank **order**. The failure mode here is **exclusion**. A distractor is
genuinely, correctly topically relevant — a reranker scores it high and the trap survives. It
would add a model download and latency while solving nothing.

## Confidence

Final confidence fuses the retrieval score with the assessment verdict. This lets the UI show a
document that scored 0.71 on similarity but was demoted to `not_relevant`, with the reason
stated.

Surfacing excluded evidence is deliberate: it's the clearest demonstration that the system does
more than cosine similarity.

## Design constraints

Two constraints shape every prompt in this system:

- **Case-neutral prompts** — no case facts in any prompt; the system must work unchanged on a
  different case.
- **Prefix-cache-friendly prompts** — static content first, volatile content last, so the
  shared prefix stays byte-identical across requests.

These point the same direction: a prompt with no case facts is automatically a stable prefix.

## Fallbacks

| Risk | Fallback |
|---|---|
| Qdrant container misbehaves | Chroma, embedded — same LlamaIndex `VectorStoreIndex` interface, one-line swap |
| LlamaIndex version churn (6 packages) | Plain `openai` + direct client calls; core logic unchanged, only plumbing |

Taking a fallback beats losing the demo.
