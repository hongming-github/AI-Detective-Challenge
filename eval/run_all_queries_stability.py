"""Per-query failure rate over many trials, for ALL queries — the A/B harness.

WHY
---
docs/prior-incidents-analysis.md recommends tightening
RELEVANCE_ASSESSMENT_SYSTEM_PROMPT so "relevant" means "evidence bearing on the
investigation" rather than "text satisfying the query's wording". That prompt is
the graded core of this project, and changing it to fix 1 query out of 8 is only
defensible if the change is shown to be neutral on the other 7.

"Shown to be neutral" needs a real baseline. Every prior comparison in this
project that rested on n=1 or n=5 was later overturned (see docs/variance.md),
and the power analysis in docs/prior-incidents-analysis.md put the cost of
separating a 25%-vs-35% difference at ~329 trials per arm. This harness cannot
afford that, and does not pretend to: what it CAN do at n=20 is detect a large
regression (a query going from 0/20 to 10/20 failures), which is the failure
mode that matters when editing a prompt.

Read the output accordingly: a query moving 0/20 -> 0/20 is strong evidence of
no large regression; a query moving 0/20 -> 2/20 is NOT evidence of a small one.

WHAT COUNTS AS A FAILURE
------------------------
Per query, per trial, the predicted-relevant set is compared against the labels:
  - any expected-relevant document missing        -> recall failure
  - any expected-not-relevant document accepted   -> distractor failure
Either one makes the trial a failure for that query. Both are recorded
separately, because a prompt edit that trades one for the other is exactly what
this is meant to catch — tightening "relevant" could plausibly fix distractor
failures while creating recall failures, and an aggregate would hide that.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.config import SAMPLE_DIR
from src.ingest import build_index, chunk_documents, load_documents
from src.retrieval import build_llm, build_retriever, retrieve_and_assess

from eval.run_eval import EvalQuery, load_eval_set

DEFAULT_TRIALS = 20


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval — stays in [0,1] and non-degenerate at 0 or n."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


@dataclass
class QueryStability:
    query_id: str
    trials: int = 0
    recall_failures: int = 0
    distractor_failures: int = 0
    any_failure: int = 0
    accepted_distractors: dict[str, int] = field(default_factory=dict)
    missed_evidence: dict[str, int] = field(default_factory=dict)

    def record(self, predicted: set[str], eq: EvalQuery) -> None:
        self.trials += 1
        missed = eq.relevant - predicted
        bad = predicted & eq.not_relevant
        if missed:
            self.recall_failures += 1
            for s in missed:
                self.missed_evidence[s] = self.missed_evidence.get(s, 0) + 1
        if bad:
            self.distractor_failures += 1
            for s in bad:
                self.accepted_distractors[s] = self.accepted_distractors.get(s, 0) + 1
        if missed or bad:
            self.any_failure += 1

    def as_dict(self) -> dict:
        lo, hi = wilson_interval(self.any_failure, self.trials)
        return {
            "query_id": self.query_id,
            "trials": self.trials,
            "any_failure": self.any_failure,
            "recall_failures": self.recall_failures,
            "distractor_failures": self.distractor_failures,
            "rate": self.any_failure / self.trials if self.trials else None,
            "ci_low": lo,
            "ci_high": hi,
            "accepted_distractors": self.accepted_distractors,
            "missed_evidence": self.missed_evidence,
        }


def print_table(stats: list[QueryStability], label: str) -> None:
    print("\n" + "=" * 82)
    print(f"PER-QUERY STABILITY — {label}")
    print("=" * 82)
    header = (
        f"{'query':<20} {'fail':>7} {'rate':>7} {'95% CI':>16} "
        f"{'recall':>8} {'distr':>7}"
    )
    print(header)
    print("-" * len(header))
    for s in stats:
        d = s.as_dict()
        ci = f"[{d['ci_low']:.0%}, {d['ci_high']:.0%}]"
        print(
            f"{s.query_id:<20} {s.any_failure:>3}/{s.trials:<3} "
            f"{d['rate']:>6.0%} {ci:>16} "
            f"{s.recall_failures:>8} {s.distractor_failures:>7}"
        )
    print("-" * len(header))
    total_f = sum(s.any_failure for s in stats)
    total_t = sum(s.trials for s in stats)
    print(f"{'TOTAL':<20} {total_f:>3}/{total_t:<3} {total_f / total_t:>6.0%}")
    for s in stats:
        if s.accepted_distractors:
            items = ", ".join(
                f"{k}:{v}" for k, v in sorted(s.accepted_distractors.items())
            )
            print(f"  {s.query_id} accepted -> {items}")
        if s.missed_evidence:
            items = ", ".join(f"{k}:{v}" for k, v in sorted(s.missed_evidence.items()))
            print(f"  {s.query_id} MISSED   -> {items}")
    print("=" * 82)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-query stability over N trials (A/B baseline harness)."
    )
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument(
        "--label", default="run", help="Label for this run, used in output/filename."
    )
    parser.add_argument(
        "--out", default=None, help="Write JSON results here for later comparison."
    )
    args = parser.parse_args()

    eval_queries = load_eval_set()
    print(f"queries={len(eval_queries)} trials={args.trials} label={args.label!r}")
    docs = load_documents(SAMPLE_DIR)
    nodes = chunk_documents(docs)
    index = build_index(nodes)
    retriever = build_retriever(index, nodes, mode="hybrid")
    llm = build_llm()

    stats = {eq.id: QueryStability(eq.id) for eq in eval_queries}

    t0 = time.time()
    for i in range(args.trials):
        for eq in eval_queries:
            res = retrieve_and_assess(eq.query, retriever, llm)
            predicted = {
                a.node.metadata.get("source", a.node.node_id) for a in res.relevant
            }
            stats[eq.id].record(predicted, eq)
        print(f"  trial {i + 1}/{args.trials} done", flush=True)
    elapsed = time.time() - t0

    ordered = [stats[eq.id] for eq in eval_queries]
    print_table(ordered, args.label)
    print(f"\nWall time: {elapsed:.1f}s")

    if args.out:
        payload = {
            "label": args.label,
            "trials": args.trials,
            "queries": [s.as_dict() for s in ordered],
        }
        Path(args.out).write_text(json.dumps(payload, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
