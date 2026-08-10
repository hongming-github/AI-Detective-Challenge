"""Replace every point estimate in the ablation with a mean and a range.

WHY
---
This project has now been burned three times by single-sample results:

  - docs/agentic-evaluation.md found `prior_incidents` flipping between 0 and 2
    accepted distractors across identical runs, meaning the published
    "1.00 distractor exclusion" was one sample of a bimodal outcome;
  - an n=1 comparison of expansion-on vs expansion-off produced a conclusion
    that three trials then reversed;
  - docs/production-path-correction.md localized the instability to exactly one
    (config, k) combination at 1 failure in 5 — a rate n=3 would often miss
    entirely.

Every one of those was a case of reporting a number for a non-deterministic
system as though it were a property. This script exists so the published table
stops doing that.

WHAT IT RUNS, AND WHAT IT DELIBERATELY SKIPS
--------------------------------------------
Only the three configurations that call an LLM:

    hybrid_assess   assessment only, no expansion (the published ablation row)
    production      retrieve_and_assess — what app.py actually runs
    agentic         production + the conditional self-correction round

The other six rows in run_eval.py (dense/bm25/hybrid without assessment, and the
three dense+threshold rows) are **deterministic**: same query, same index, same
scores, same predicted set, every time. Re-running them n times would multiply
cost and wall time while producing n identical numbers and zero variance
information. They are measured once by run_eval.py and are not repeated here.

WHAT IS REPORTED
----------------
Per config and per metric: mean over trials, min, max, and the per-trial values
so a bimodal outcome is visible as bimodal rather than averaged into a
plausible-looking middle. Per query, the number of trials in which the metric
was not perfect — because "which query is unstable" is more actionable than a
config-level standard deviation.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from dataclasses import dataclass, field

from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.llms import LLM
from llama_index.core.schema import TextNode

from eval.run_eval import (
    EvalQuery,
    QueryMetrics,
    load_eval_set,
    run_agentic_config,
    run_hybrid_assessment_config,
    run_production_config,
)
from src.config import SAMPLE_DIR
from src.ingest import build_index, chunk_documents, load_documents
from src.retrieval import build_llm, build_retriever

DEFAULT_TRIALS = 5

METRICS = [
    ("recall@k", "recall_at_k"),
    ("evidence recall", "evidence_recall"),
    ("distractor excl.", "distractor_exclusion_rate"),
    ("precision", "precision"),
]


@dataclass
class ConfigVariance:
    name: str
    trials: list[list[QueryMetrics]] = field(default_factory=list)

    def trial_means(self, attr: str) -> list[float]:
        """Aggregate `attr` over queries once per trial, skipping n/a values."""
        out = []
        for trial in self.trials:
            vals = [getattr(m, attr) for m in trial]
            vals = [v for v in vals if v is not None]
            if vals:
                out.append(sum(vals) / len(vals))
        return out

    def summary(self, attr: str) -> tuple[float, float, float] | None:
        vals = self.trial_means(attr)
        if not vals:
            return None
        return sum(vals) / len(vals), min(vals), max(vals)

    def unstable_queries(self, attr: str) -> dict[str, list[float]]:
        """Per-query values across trials, for queries that ever varied.

        Config-level variance says a config is unreliable; this says *where*,
        which is the part that can be acted on.
        """
        by_query: dict[str, list[float]] = defaultdict(list)
        for trial in self.trials:
            for m in trial:
                v = getattr(m, attr)
                if v is not None:
                    by_query[m.query_id].append(v)
        return {q: vs for q, vs in by_query.items() if len(set(vs)) > 1}


def print_config(cv: ConfigVariance, n_trials: int) -> None:
    print(f"\n--- {cv.name} (n={n_trials}) ---")
    header = f"{'metric':<20} {'mean':>6} {'min':>6} {'max':>6}   per-trial"
    print(header)
    print("-" * (len(header) + 12))
    for label, attr in METRICS:
        s = cv.summary(attr)
        if s is None:
            print(f"{label:<20} {'n/a':>6}")
            continue
        mean, lo, hi = s
        per = " ".join(f"{v:.2f}" for v in cv.trial_means(attr))
        flag = "  <-- VARIES" if hi - lo > 1e-9 else ""
        print(f"{label:<20} {mean:>6.2f} {lo:>6.2f} {hi:>6.2f}   {per}{flag}")

    for label, attr in METRICS:
        unstable = cv.unstable_queries(attr)
        for qid, vals in unstable.items():
            per = " ".join(f"{v:.2f}" for v in vals)
            print(f"    unstable: {qid} [{label}] -> {per}")


def print_headline(runs: dict[str, ConfigVariance], n_trials: int) -> None:
    print("\n" + "=" * 78)
    print(f"VARIANCE TABLE (n={n_trials}, top_k=8, LLM configs only)")
    print("=" * 78)
    print(
        "Deterministic rows (dense/bm25/hybrid without assessment, and the\n"
        "dense+threshold sweep) are omitted: identical input produces identical\n"
        "output, so repeating them yields n identical numbers and no variance.\n"
    )
    header = f"{'config':<32} {'evidence recall':>22} {'distractor exclusion':>24}"
    print(header)
    print("-" * len(header))
    for key in ["hybrid_assess", "production", "agentic"]:
        cv = runs[key]
        cells = []
        for attr in ["evidence_recall", "distractor_exclusion_rate"]:
            s = cv.summary(attr)
            if s is None:
                cells.append("n/a")
                continue
            mean, lo, hi = s
            cells.append(
                f"{mean:.2f}" if hi - lo < 1e-9 else f"{mean:.2f} [{lo:.2f}-{hi:.2f}]"
            )
        print(f"{cv.name:<32} {cells[0]:>22} {cells[1]:>24}")
    print("-" * len(header))
    print("A single value means every trial agreed. [lo-hi] is the observed range.")
    print("=" * 78)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Variance run over the LLM-dependent eval configs."
    )
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    eval_queries: list[EvalQuery] = load_eval_set()
    top_k_kwargs = {} if args.top_k is None else {"similarity_top_k": args.top_k}
    print(
        f"Loaded {len(eval_queries)} eval queries | trials={args.trials}"
        f"{'' if args.top_k is None else f' | top_k={args.top_k}'}"
    )
    print("Loading corpus and building index...")
    docs = load_documents(SAMPLE_DIR)
    nodes: list[TextNode] = chunk_documents(docs)
    index: VectorStoreIndex = build_index(nodes)
    retriever: BaseRetriever = build_retriever(
        index, nodes, mode="hybrid", **top_k_kwargs
    )
    llm: LLM = build_llm()

    runs = {
        "hybrid_assess": ConfigVariance("hybrid + assessment (no expand)"),
        "production": ConfigVariance("PRODUCTION (what app.py runs)"),
        "agentic": ConfigVariance("  + agentic self-correction"),
    }

    t0 = time.time()
    for trial in range(args.trials):
        print(f"\nTrial {trial + 1}/{args.trials} ...")
        print("  hybrid + assessment ...")
        runs["hybrid_assess"].trials.append(
            run_hybrid_assessment_config(eval_queries, retriever, llm)
        )
        print("  production ...")
        runs["production"].trials.append(
            run_production_config(eval_queries, retriever, llm)
        )
        print("  agentic ...")
        metrics, _traces = run_agentic_config(eval_queries, retriever, llm)
        runs["agentic"].trials.append(metrics)
    elapsed = time.time() - t0

    for key in ["hybrid_assess", "production", "agentic"]:
        print_config(runs[key], args.trials)
    print_headline(runs, args.trials)
    print(f"\nTotal wall time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
