"""Phase 5 evaluation: measure the retrieval + assessment pipeline against
hand-labeled ground truth (eval/eval_set.yaml).

Why this exists (see docs/retrieval-strategy.md, docs/evaluation.md): the
corpus is 8 documents, so retrieval recall@8 is *trivially*
1.0 for every retriever config that returns all 8 candidates — reporting it
would present a meaningless number as a result. The real question this
corpus is built to test is whether the pipeline can tell real evidence apart
from topically-identical documents that explicitly disclaim relevance (the
distractor problem). That signal lives in the ASSESSMENT layer, not
retrieval, so the metrics here are:

  - Distractor exclusion rate: of the distractor documents retrieved for a
    query, how many ended up correctly excluded (not predicted-relevant)?
    THE metric for this corpus — the distractor problem is the whole point.
  - Evidence recall: of the expected-relevant documents for a query, how
    many survived as predicted-relevant? This is exactly what a past
    batching bug broke (case_2 silently dropped from a batched assessment
    response) — this metric is the regression test for that bug class.
  - Precision on relevant predictions: of the documents predicted relevant,
    how many actually were expected-relevant?

Ablation table (the key deliverable): the same three metrics computed for
several configs —

  dense-only,  no assessment  (predicted-relevant := "retrieved at all")
  bm25-only,   no assessment  (predicted-relevant := "retrieved at all")
  hybrid,      no assessment  (predicted-relevant := "retrieved at all")
  dense + threshold@t, no assessment (predicted-relevant := dense cosine
                                       score >= t, for t in a small sweep)
  hybrid + assessment          (predicted-relevant := verdict == "relevant";
                                 the full system)

"No assessment, retrieved at all" baseline definition, stated explicitly:
with no LLM reading step and no score cutoff, a retriever has no way to
distinguish real evidence from a distractor, so the only available
prediction is "everything retrieved in the top-k is predicted relevant."
With similarity_top_k=8 on this 8-document corpus that means "every
document, always" — so distractor exclusion is 0.00 by construction, not by
measurement. That is a legitimate baseline (it is what a system with zero
cutoff and zero reading does) but it is also a weak one: it doesn't test
whether similarity scores themselves carry any separating signal.

The threshold baseline ("dense + threshold@t") is the sharper, more honest
stand-in for what a real similarity-only RAG system does — top-k retrieval
plus a fixed score cutoff, no LLM reading step. It uses `mode="dense"`
retrieval (raw Qdrant cosine similarity scores; RRF-fused hybrid scores are
~1/(60+rank) ~= 0.016 and thresholding them is meaningless — see
build_retriever). See docs/evaluation.md for the measured result: a fixed
threshold DOES separate evidence from distractors on some queries (the
"similarity cannot separate them" claim in docs/retrieval-strategy.md is too
strong as stated) but no single threshold survives the true-negative query
(malware_relation), where the distractor scores highest of any document in
the whole eval set precisely because it is the semantic near-twin of the
question that rejects it.

Each query does several real OpenAI API calls (retrieval leg embeddings are
free after ingestion; assessment and expansion are not). Retrievers are
built once per (index, mode) combination and reused across every query in a
config, not rebuilt per-query. `--quick` runs a 3-query subset for a cheap
smoke run.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import yaml
from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore, TextNode

from src.config import SAMPLE_DIR
from src.ingest import build_index, chunk_documents, load_documents
from src.retrieval import assess_relevance, build_llm, build_retriever

EVAL_SET_PATH = Path(__file__).resolve().parent / "eval_set.yaml"

# Query subset used by --quick, chosen to still cover: multi-doc evidence,
# the section-6b regression, and a query expecting zero relevant docs.
QUICK_QUERY_IDS = {"entry_vector", "laundering", "malware_relation"}

ABLATION_CONFIGS = [
    "dense_no_assess",
    "bm25_no_assess",
    "hybrid_no_assess",
    "dense_threshold_045",
    "dense_threshold_050",
    "dense_threshold_055",
    "hybrid_assess",
]

# Sweep for the "dense + threshold@t" baseline: fixed cosine-similarity
# cutoffs applied to raw dense (mode="dense") retrieval scores, no LLM
# reading step. This is the more honest stand-in for "what a similarity-only
# RAG system does" than "retrieved at all" — see module docstring.
THRESHOLD_SWEEP = [0.45, 0.50, 0.55]


# ---------------------------------------------------------------------------
# Ground truth loading
# ---------------------------------------------------------------------------


@dataclass
class EvalQuery:
    id: str
    query: str
    relevant: set[str]
    ambiguous: set[str]
    not_relevant: set[str]
    probes: str


def _with_ext(sources: list[str]) -> set[str]:
    # eval_set.yaml writes bare case ids ("case_1") for readability; actual
    # node metadata["source"] (see src/ingest.py) carries the file extension
    # ("case_1.txt"). Normalize here, once, rather than requiring the yaml
    # to duplicate the extension on every entry.
    return {s if s.endswith(".txt") else f"{s}.txt" for s in sources}


def load_eval_set(path: Path = EVAL_SET_PATH) -> list[EvalQuery]:
    with open(path) as f:
        data = yaml.safe_load(f)
    return [
        EvalQuery(
            id=q["id"],
            query=q["query"],
            relevant=_with_ext(q.get("relevant") or []),
            ambiguous=_with_ext(q.get("ambiguous") or []),
            not_relevant=_with_ext(q.get("not_relevant") or []),
            probes=q.get("probes", ""),
        )
        for q in data["queries"]
    ]


# ---------------------------------------------------------------------------
# Per-query result
# ---------------------------------------------------------------------------


@dataclass
class QueryMetrics:
    query_id: str
    predicted_relevant: set[str]
    expected_relevant: set[str]
    expected_distractors: set[str]
    retrieved_distractors: set[str]

    @property
    def evidence_recall(self) -> float | None:
        """|predicted ∩ expected| / |expected| — None if no evidence expected."""
        if not self.expected_relevant:
            return None
        hit = self.predicted_relevant & self.expected_relevant
        return len(hit) / len(self.expected_relevant)

    @property
    def distractor_exclusion_rate(self) -> float | None:
        """Of distractors actually retrieved, fraction correctly kept out of
        predicted-relevant. None if no distractors were retrieved at all
        (nothing to exclude, so the metric is undefined rather than a free 1.0)."""
        if not self.retrieved_distractors:
            return None
        excluded = self.retrieved_distractors - self.predicted_relevant
        return len(excluded) / len(self.retrieved_distractors)

    @property
    def precision(self) -> float | None:
        """|predicted ∩ expected| / |predicted| — None if nothing was predicted relevant."""
        if not self.predicted_relevant:
            return None
        hit = self.predicted_relevant & self.expected_relevant
        return len(hit) / len(self.predicted_relevant)


# ---------------------------------------------------------------------------
# Running one config
# ---------------------------------------------------------------------------


def _sources(nodes_with_score: list[NodeWithScore]) -> set[str]:
    return {n.node.metadata.get("source", n.node.node_id) for n in nodes_with_score}


def run_no_assessment_config(
    eval_queries: list[EvalQuery], retriever: BaseRetriever
) -> list[QueryMetrics]:
    """Retrieval-only baseline: predicted-relevant := everything retrieved.

    No LLM assessment call at all — isolates what a similarity-only system
    (dense, bm25, or hybrid without the reading step) can achieve. See
    module docstring for why this is the stated, deliberate definition of
    "relevant" in the absence of a verdict.
    """
    results = []
    for eq in eval_queries:
        retrieved = retriever.retrieve(eq.query)
        predicted = _sources(retrieved)
        results.append(
            QueryMetrics(
                query_id=eq.id,
                predicted_relevant=predicted,
                expected_relevant=eq.relevant,
                expected_distractors=eq.not_relevant,
                retrieved_distractors=predicted & eq.not_relevant,
            )
        )
    return results


def run_threshold_config(
    eval_queries: list[EvalQuery], retriever: BaseRetriever, threshold: float
) -> list[QueryMetrics]:
    """Dense-retrieval-only baseline with a fixed cosine-similarity cutoff.

    predicted-relevant := dense cosine score >= threshold. No LLM reading
    step — this isolates whether a raw similarity score threshold alone can
    do the assessment layer's job. `retriever` must be built with
    mode="dense" (see build_retriever) so `.score` is a real Qdrant cosine
    similarity in [-1, 1], not an RRF-fused rank score (~0.016, thresholding
    which is meaningless).
    """
    results = []
    for eq in eval_queries:
        retrieved = retriever.retrieve(eq.query)
        predicted = {
            n.node.metadata.get("source", n.node.node_id)
            for n in retrieved
            if (n.score or 0.0) >= threshold
        }
        retrieved_sources = _sources(retrieved)
        results.append(
            QueryMetrics(
                query_id=eq.id,
                predicted_relevant=predicted,
                expected_relevant=eq.relevant,
                expected_distractors=eq.not_relevant,
                retrieved_distractors=retrieved_sources & eq.not_relevant,
            )
        )
    return results


def collect_dense_scores(
    eval_queries: list[EvalQuery], retriever: BaseRetriever
) -> list[tuple[str, str, float, bool]]:
    """Every (query_id, source, dense cosine score, is_distractor) triple in
    the eval set, for the best-single-threshold analysis. `retriever` must
    be mode="dense".
    """
    rows = []
    for eq in eval_queries:
        for n in retriever.retrieve(eq.query):
            source = n.node.metadata.get("source", n.node.node_id)
            rows.append((eq.id, source, n.score or 0.0, source in eq.not_relevant))
    return rows


def print_best_threshold_analysis(
    eval_queries: list[EvalQuery], retriever: BaseRetriever
) -> None:
    """Across the WHOLE eval set: does any single fixed dense-cosine
    threshold simultaneously (a) keep every expected-relevant doc's score
    and (b) reject every distractor's score?

    Feasible iff min(evidence scores) > max(distractor scores) — i.e. the
    cutoff needed to keep the weakest true positive is still above the
    cutoff needed to reject the strongest false positive. If infeasible, we
    report the conflicting constraints directly: "need t > X to reject all
    distractors, t <= Y to keep all evidence, and X >= Y" rather than just
    asserting failure.
    """
    rows = collect_dense_scores(eval_queries, retriever)
    evidence_scores = [(qid, src, s) for qid, src, s, is_d in rows if not is_d]
    distractor_scores = [(qid, src, s) for qid, src, s, is_d in rows if is_d]

    # Only score rows for docs actually in `relevant` (not merely "not a
    # distractor") count as evidence we must keep — case_7 (ambiguous) and
    # rows for queries with zero expected-relevant docs are excluded because
    # there is no "must keep" constraint attached to them.
    relevant_ids = {eq.id: eq.relevant for eq in eval_queries}
    evidence_scores = [
        (qid, src, s) for (qid, src, s) in evidence_scores if src in relevant_ids[qid]
    ]

    print("\n" + "=" * 78)
    print("BEST-SINGLE-THRESHOLD ANALYSIS (dense cosine, whole eval set)")
    print("=" * 78)
    print(
        "Question: does any fixed t simultaneously keep every expected-relevant\n"
        "doc's score AND reject every distractor's score, across ALL queries?\n"
    )

    if not evidence_scores or not distractor_scores:
        print("Not enough labeled rows to run the analysis.")
        print("=" * 78)
        return

    min_evidence_qid, min_evidence_src, min_evidence_score = min(
        evidence_scores, key=lambda r: r[2]
    )
    max_distractor_qid, max_distractor_src, max_distractor_score = max(
        distractor_scores, key=lambda r: r[2]
    )

    print("Weakest expected-relevant score (must be KEPT, so t <= this):")
    print(
        f"  {min_evidence_score:.4f}  {min_evidence_src}  (query: {min_evidence_qid})"
    )
    print("Strongest distractor score (must be REJECTED, so t > this):")
    print(
        f"  {max_distractor_score:.4f}  {max_distractor_src}  (query: {max_distractor_qid})"
    )
    print()

    if max_distractor_score < min_evidence_score:
        lo = max_distractor_score
        hi = min_evidence_score
        print(
            f"FEASIBLE: any threshold t in ({lo:.4f}, {hi:.4f}] keeps every\n"
            f"expected-relevant document and rejects every distractor, across the\n"
            f"entire eval set."
        )
    else:
        print(
            "NOT FEASIBLE: no single fixed threshold works across the whole eval set.\n"
            f"  Need t > {max_distractor_score:.4f} to reject distractor "
            f"{max_distractor_src!r} (query {max_distractor_qid!r}),\n"
            f"  but need t <= {min_evidence_score:.4f} to keep evidence "
            f"{min_evidence_src!r} (query {min_evidence_qid!r}).\n"
            f"  {max_distractor_score:.4f} >= {min_evidence_score:.4f}: the constraints "
            f"conflict directly."
        )
    print("=" * 78)


def run_hybrid_assessment_config(
    eval_queries: list[EvalQuery], retriever: BaseRetriever, llm: LLM
) -> list[QueryMetrics]:
    """The full system: hybrid retrieve, then one batched LLM assessment call.

    predicted-relevant := verdict == "relevant" (ambiguous counts neither
    for nor against precision/recall here, matching how app.py treats it as
    a distinct third state, not a stand-in for "relevant").
    """
    results = []
    for eq in eval_queries:
        candidates = retriever.retrieve(eq.query)
        retrieved_sources = _sources(candidates)
        assessments, failed = assess_relevance(eq.query, candidates, llm)
        if failed:
            print(f"  WARNING: assessment call failed for query {eq.id!r}")
        predicted = {
            a.node.metadata.get("source", a.node.node_id)
            for a in assessments
            if a.verdict == "relevant"
        }
        results.append(
            QueryMetrics(
                query_id=eq.id,
                predicted_relevant=predicted,
                expected_relevant=eq.relevant,
                expected_distractors=eq.not_relevant,
                retrieved_distractors=retrieved_sources & eq.not_relevant,
            )
        )
    return results


# ---------------------------------------------------------------------------
# Aggregation + printing
# ---------------------------------------------------------------------------


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def print_per_query_table(config_name: str, metrics: list[QueryMetrics]) -> None:
    print(f"\n--- {config_name}: per-query ---")
    header = f"{'query':<20} {'evidence recall':>16} {'distractor excl.':>18} {'precision':>10}"
    print(header)
    print("-" * len(header))
    for m in metrics:
        er = "n/a" if m.evidence_recall is None else f"{m.evidence_recall:.2f}"
        de = (
            "n/a"
            if m.distractor_exclusion_rate is None
            else f"{m.distractor_exclusion_rate:.2f}"
        )
        pr = "n/a" if m.precision is None else f"{m.precision:.2f}"
        print(f"{m.query_id:<20} {er:>16} {de:>18} {pr:>10}")

    agg_er = _mean([m.evidence_recall for m in metrics])
    agg_de = _mean([m.distractor_exclusion_rate for m in metrics])
    agg_pr = _mean([m.precision for m in metrics])
    print("-" * len(header))
    print(
        f"{'AGGREGATE':<20} "
        f"{'n/a' if agg_er is None else f'{agg_er:.2f}':>16} "
        f"{'n/a' if agg_de is None else f'{agg_de:.2f}':>18} "
        f"{'n/a' if agg_pr is None else f'{agg_pr:.2f}':>10}"
    )


def print_ablation_table(all_results: dict[str, list[QueryMetrics]]) -> None:
    print("\n" + "=" * 78)
    print("ABLATION TABLE")
    print("=" * 78)
    print(
        "Baseline definition for '(no assessment)' rows: predicted-relevant :="
        "\nevery document the retriever returns in its top-k (no LLM reads the"
        "\ndocuments, so there is no other basis to call anything 'relevant')."
        "\nThis is 0.00 distractor exclusion BY CONSTRUCTION on this 8-doc corpus"
        "\nwith top_k=8 (every retriever returns all 8 docs, always) — it is not"
        "\na measurement of similarity search's separating power. See the"
        "\n'dense + threshold@t' rows below and the best-single-threshold"
        "\nanalysis for the sharper, measured version of that question.\n"
    )
    header = f"{'config':<28} {'evidence recall':>16} {'distractor exclusion':>22}"
    print(header)
    print("-" * len(header))
    labels = {
        "dense_no_assess": "dense only, no assessment",
        "bm25_no_assess": "bm25 only, no assessment",
        "hybrid_no_assess": "hybrid, no assessment",
        "dense_threshold_045": "dense + threshold@0.45",
        "dense_threshold_050": "dense + threshold@0.50",
        "dense_threshold_055": "dense + threshold@0.55",
        "hybrid_assess": "hybrid + assessment (full)",
    }
    for key in ABLATION_CONFIGS:
        metrics = all_results[key]
        er = _mean([m.evidence_recall for m in metrics])
        de = _mean([m.distractor_exclusion_rate for m in metrics])
        er_s = "n/a" if er is None else f"{er:.2f}"
        de_s = "n/a" if de is None else f"{de:.2f}"
        print(f"{labels[key]:<28} {er_s:>16} {de_s:>22}")
    print("=" * 78)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the retrieval evaluation suite.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"Run only a {len(QUICK_QUERY_IDS)}-query subset instead of the full eval set.",
    )
    args = parser.parse_args()

    eval_queries = load_eval_set()
    if args.quick:
        eval_queries = [q for q in eval_queries if q.id in QUICK_QUERY_IDS]
    print(
        f"Loaded {len(eval_queries)} eval quer{'y' if len(eval_queries) == 1 else 'ies'}"
        f"{' (--quick subset)' if args.quick else ''}"
    )

    print(
        "Loading corpus and building index (skips re-embedding if already ingested)..."
    )
    docs = load_documents(SAMPLE_DIR)
    nodes: list[TextNode] = chunk_documents(docs)
    index: VectorStoreIndex = build_index(nodes)

    # Build each retriever leg once, reused across every query in its config.
    dense_retriever = build_retriever(index, nodes, mode="dense")
    bm25_retriever = build_retriever(index, nodes, mode="bm25")
    hybrid_retriever = build_retriever(index, nodes, mode="hybrid")
    llm = build_llm()

    all_results: dict[str, list[QueryMetrics]] = {}

    t0 = time.time()
    print("\nRunning: dense only, no assessment ...")
    all_results["dense_no_assess"] = run_no_assessment_config(
        eval_queries, dense_retriever
    )

    print("Running: bm25 only, no assessment ...")
    all_results["bm25_no_assess"] = run_no_assessment_config(
        eval_queries, bm25_retriever
    )

    print("Running: hybrid, no assessment ...")
    all_results["hybrid_no_assess"] = run_no_assessment_config(
        eval_queries, hybrid_retriever
    )

    for t in THRESHOLD_SWEEP:
        key = f"dense_threshold_{int(round(t * 100)):03d}"
        print(f"Running: dense + threshold@{t:.2f}, no assessment ...")
        all_results[key] = run_threshold_config(eval_queries, dense_retriever, t)

    print("Running: hybrid + assessment (full system) ... [real LLM calls]")
    all_results["hybrid_assess"] = run_hybrid_assessment_config(
        eval_queries, hybrid_retriever, llm
    )
    elapsed = time.time() - t0

    for key, label in [
        ("dense_no_assess", "Dense only, no assessment"),
        ("bm25_no_assess", "BM25 only, no assessment"),
        ("hybrid_no_assess", "Hybrid, no assessment"),
        ("dense_threshold_045", "Dense + threshold@0.45, no assessment"),
        ("dense_threshold_050", "Dense + threshold@0.50, no assessment"),
        ("dense_threshold_055", "Dense + threshold@0.55, no assessment"),
        ("hybrid_assess", "Hybrid + assessment (full system)"),
    ]:
        print_per_query_table(label, all_results[key])

    print_ablation_table(all_results)
    print_best_threshold_analysis(eval_queries, dense_retriever)
    print(f"\nTotal wall time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
