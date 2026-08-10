"""Pin down the failure rate of a single unstable query.

WHY A SEPARATE SCRIPT
---------------------
docs/variance.md left exactly one number loose: `prior_incidents` fails in
"roughly 20-40% of trials", which is what 1-2 failures in 5 supports and no
more. That interval is too wide to act on — it does not distinguish "a rare
edge case" from "a coin flip on every third run".

Running the whole eval more times is the expensive way to narrow it: 7 of the 8
queries are already stable across every measurement taken so far, so ~87% of
that spend would re-confirm what is not in question. This script runs ONE query
many times instead, which buys a tight interval on the number that is actually
uncertain for a fraction of the cost.

WHAT IT RECORDS
---------------
Not just pass/fail. For each trial it records *which* documents were accepted
and the assessor's stated reasoning, because on this query the interesting
question is not "how often" but "does it fail the same way every time". A
failure mode that is always the same two documents for the same stated reason
is a systematic disagreement about the query's scope; one that varies is noise.

A Wilson score interval is reported rather than a bare proportion: at n=20 the
normal approximation is unreliable near 0 and 1, and this project has already
been burned once by reading more into a small sample than it supported.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import Counter

from src.config import SAMPLE_DIR
from src.ingest import build_index, chunk_documents, load_documents
from src.retrieval import (
    assess_relevance,
    build_llm,
    build_retriever,
    retrieve_and_assess,
)

from eval.run_eval import load_eval_set

DEFAULT_QUERY_ID = "prior_incidents"
DEFAULT_TRIALS = 20


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because it stays inside [0, 1] and
    behaves sensibly when the observed count is 0 or n — both of which are
    plausible outcomes here and both of which the normal approximation reports
    as a zero-width interval, i.e. false certainty.
    """
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = (z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure one query's failure rate over many trials."
    )
    parser.add_argument("--query-id", default=DEFAULT_QUERY_ID)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument(
        "--no-expand",
        action="store_true",
        help="Use the eval's assess-only path instead of the production path.",
    )
    args = parser.parse_args()

    eq = {q.id: q for q in load_eval_set()}[args.query_id]
    print(f"query   : {eq.query}")
    print(f"expected: {sorted(eq.relevant) or 'NONE (true negative)'}")
    print(f"distract: {sorted(eq.not_relevant)}")
    print(
        f"path    : {'assess-only (no expansion)' if args.no_expand else 'PRODUCTION'}"
        f" | trials={args.trials}\n"
    )

    docs = load_documents(SAMPLE_DIR)
    nodes = chunk_documents(docs)
    index = build_index(nodes)
    retriever = build_retriever(index, nodes, mode="hybrid")
    llm = build_llm()

    failures = 0
    accepted_counter: Counter[str] = Counter()
    reasons: dict[str, list[str]] = {}
    per_trial: list[int] = []

    t0 = time.time()
    for i in range(args.trials):
        if args.no_expand:
            assessments, _ = assess_relevance(
                eq.query, retriever.retrieve(eq.query), llm
            )
        else:
            assessments = retrieve_and_assess(eq.query, retriever, llm).assessments

        accepted = {
            a.node.metadata.get("source", a.node.node_id): a.reasoning
            for a in assessments
            if a.verdict == "relevant"
        }
        bad = {s: r for s, r in accepted.items() if s in eq.not_relevant}
        per_trial.append(len(bad))
        if bad:
            failures += 1
            for src, reason in bad.items():
                accepted_counter[src] += 1
                reasons.setdefault(src, []).append(reason)
        print(
            f"  trial {i + 1:>2}/{args.trials}: "
            f"{'FAIL' if bad else 'ok  '} "
            f"distractors accepted = {sorted(bad) if bad else '[]'}",
            flush=True,
        )
    elapsed = time.time() - t0

    lo, hi = wilson_interval(failures, args.trials)
    print("\n" + "=" * 74)
    print(f"FAILURE RATE — {args.query_id}")
    print("=" * 74)
    print(f"  failed {failures}/{args.trials} trials = {failures / args.trials:.0%}")
    print(f"  95% Wilson interval: [{lo:.0%}, {hi:.0%}]")
    print(f"  distractors accepted per trial: {per_trial}")

    if accepted_counter:
        print("\n  which distractors, and how often:")
        for src, count in accepted_counter.most_common():
            print(f"    {src}: {count}/{args.trials} trials")
        print("\n  is the failure mode consistent?")
        for src, rs in reasons.items():
            distinct = len(set(rs))
            print(
                f"    {src}: {distinct} distinct reasoning string(s) "
                f"across {len(rs)} failures"
            )
            print(f"      e.g. {rs[0][:150]}")
    print("=" * 74)
    print(f"\nWall time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
