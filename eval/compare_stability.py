"""Compare two run_all_queries_stability.py JSON outputs — the A/B verdict.

Reports, per query, the before/after failure counts and a Fisher exact p-value.
Two guard rails are built in, both learned the hard way in this project:

1. **A regression check that does not require significance.** A prompt edit is
   accepted only if no query gets *worse*, and "not significantly worse" is a
   much weaker claim than "not worse" at n=20. So any increase in failures on a
   previously-clean query is flagged loudly regardless of its p-value — with
   n=20 per arm, a real 0%->15% regression would usually not reach p<0.05, and
   treating that as "no change" is precisely the error to avoid.

2. **Significance is reported for the intended fix, not assumed.** The target
   query must show a real improvement, not a lucky sample. docs/variance.md and
   docs/prior-incidents-analysis.md both document conclusions this project drew
   from differences that later evaporated.
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test on [[a,b],[c,d]].

    Exact rather than chi-square because the expected cell counts here are
    routinely below 5, where the chi-square approximation is not valid.
    """
    n = a + b + c + d
    if n == 0:
        return 1.0

    def prob(x: int, y: int, z: int, w: int) -> float:
        return comb(x + y, x) * comb(z + w, z) / comb(n, x + z)

    observed = prob(a, b, c, d)
    total = 0.0
    k = a + c
    for i in range(0, min(a + b, k) + 1):
        j = k - i
        if 0 <= j <= c + d:
            p = prob(i, a + b - i, j, c + d - j)
            if p <= observed + 1e-12:
                total += p
    return min(1.0, total)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two stability runs.")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument(
        "--target",
        default="prior_incidents",
        help="The query the change was intended to fix.",
    )
    args = parser.parse_args()

    before = json.loads(Path(args.before).read_text())
    after = json.loads(Path(args.after).read_text())
    b_by = {q["query_id"]: q for q in before["queries"]}
    a_by = {q["query_id"]: q for q in after["queries"]}

    print("=" * 84)
    print(f"A/B COMPARISON — {before['label']} vs {after['label']}")
    print("=" * 84)
    header = (
        f"{'query':<20} {'before':>10} {'after':>10} {'delta':>8} {'p':>8}  verdict"
    )
    print(header)
    print("-" * len(header))

    regressions, improvements = [], []
    for qid in b_by:
        b, a = b_by[qid], a_by.get(qid)
        if a is None:
            continue
        bf, bt = b["any_failure"], b["trials"]
        af, at = a["any_failure"], a["trials"]
        p = fisher_exact_two_sided(bf, bt - bf, af, at - af)
        delta = af / at - bf / bt

        if af > bf:
            verdict = "REGRESSION" if bf == 0 else "worse"
            regressions.append(qid)
        elif af < bf:
            verdict = "improved" + (" (significant)" if p < 0.05 else " (n.s.)")
            improvements.append((qid, p))
        else:
            verdict = "unchanged"

        print(
            f"{qid:<20} {bf:>4}/{bt:<5} {af:>4}/{at:<5} "
            f"{delta:>+7.0%} {p:>8.3f}  {verdict}"
        )
    print("-" * len(header))

    print("\nVERDICT")
    if regressions:
        print(f"  REJECT — {len(regressions)} quer(y/ies) got worse: {regressions}")
        print("  Any increase on a previously-clean query is disqualifying at this n:")
        print("  a real 0%->15% regression would usually not reach p<0.05, so")
        print("  'not significant' is not evidence of 'not worse'.")
    else:
        print("  No query regressed.")

    tgt_b, tgt_a = b_by.get(args.target), a_by.get(args.target)
    if tgt_b and tgt_a:
        p = fisher_exact_two_sided(
            tgt_b["any_failure"],
            tgt_b["trials"] - tgt_b["any_failure"],
            tgt_a["any_failure"],
            tgt_a["trials"] - tgt_a["any_failure"],
        )
        print(
            f"\n  target {args.target}: "
            f"{tgt_b['any_failure']}/{tgt_b['trials']} -> "
            f"{tgt_a['any_failure']}/{tgt_a['trials']}, p={p:.4f}"
        )
        if tgt_a["any_failure"] < tgt_b["any_failure"] and p < 0.05:
            print("  The intended fix is supported by the data.")
        elif tgt_a["any_failure"] < tgt_b["any_failure"]:
            print("  Improved, but NOT significant at this n — do not claim a fix.")
        else:
            print("  The intended fix did NOT work.")
    print("=" * 84)


if __name__ == "__main__":
    main()
