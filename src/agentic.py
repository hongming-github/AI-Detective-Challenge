"""Conditional self-correcting retrieval — one optional extra round, not an agent loop.

This is the narrowest useful form of "agentic RAG" for this corpus. The
distinction that matters:

    retrieve_and_assess()  — fixed control flow. Expand, retrieve, assess. Always
                             the same number of LLM calls, always the same shape.
    retrieve_with_retry()  — the control flow depends on the RESULT. If round one
                             found evidence, nothing else happens and this costs
                             exactly what the fixed pipeline costs. If it found
                             nothing, an LLM reads the rejection reasons and
                             decides whether a differently-worded search is worth
                             running.

The feedback signal is what makes it agentic rather than just "expansion twice":
`expand_query` writes sub-queries knowing only the question, before any document
has been seen. `refine_query` writes them knowing which documents were already
read and *why* each was ruled out.

WHY THE RETRY IS CONDITIONAL, AND WHY IT CAN DECLINE
----------------------------------------------------
The obvious version of this — always run N rounds, keep going until something
matches — is actively harmful on this corpus, and the eval says so numerically.
Two of the eight labeled queries (`malware_relation`, `prior_incidents`) have
zero expected-relevant documents: the truthful answer is "no supporting evidence
exists." Those are exactly the queries where round one legitimately returns
nothing, so those are exactly the queries an unconditional retry loop would fire
on. Retrying until something matches converts a correct empty result into a
false positive, which on this corpus means resurrecting the distractor the whole
architecture exists to reject.

So `refine_query` is allowed — and prompted — to answer "no, stop." A retry
mechanism that cannot decline to retry is a mechanism for manufacturing
findings. See docs/agentic-evaluation.md for the measured result.

Round count is hard-capped by `max_rounds` (default 2). There is no unbounded
`while not done` loop: an LLM that can keep requesting rounds is an LLM that can
burn an unbounded budget on a query with no answer.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore

from src.prompts import (
    QUERY_REFINEMENT_SYSTEM_PROMPT,
    build_query_refinement_prompt,
)
from src.retrieval import (
    Assessment,
    RetrievalResult,
    assess_relevance,
    expand_query,
)

logger = logging.getLogger(__name__)

# Hard ceiling on total retrieval+assessment rounds. 2 means "the original
# pass, plus at most one self-correction". Raising this is a cost decision,
# not a quality one, until an eval shows extra rounds recover evidence that
# round two missed.
DEFAULT_MAX_ROUNDS = 2


@dataclass
class RefinementDecision:
    """The refiner's answer: retry with these queries, or stop, and why."""

    should_retry: bool
    queries: list[str]
    rationale: str
    failed: bool = False


@dataclass
class AgenticResult:
    """A RetrievalResult plus the trace of how many rounds it took and why.

    Wraps rather than subclasses RetrievalResult so existing callers
    (app.py, report generation) can keep consuming `.result` unchanged —
    the agentic layer is additive, and a caller that doesn't care about the
    trace doesn't have to know it exists.
    """

    result: RetrievalResult
    rounds: int = 1
    refinement: RefinementDecision | None = None
    # Every query string actually sent to the retriever, in order, across all
    # rounds — the audit trail of what the system searched for on the
    # investigator's behalf. Shown in the UI for the same reason excluded
    # documents are: a system that silently reformulated the question must
    # say so.
    queries_run: list[str] = field(default_factory=list)

    @property
    def retried(self) -> bool:
        return self.rounds > 1


def _parse_refinement_response(text: str) -> RefinementDecision:
    """Parse the refiner's JSON. Any malformed output means "don't retry".

    Failing closed is deliberate: the failure mode of a bad parse must be
    "behave exactly like the non-agentic pipeline", never "retry with
    garbage". A pure function, so the whole failure surface is testable
    without an LLM.
    """
    try:
        data = json.loads(text)
    except Exception:
        logger.warning("could not parse query refinement response: %r", text)
        return RefinementDecision(
            should_retry=False,
            queries=[],
            rationale="refinement response was not valid JSON; did not retry",
            failed=True,
        )

    should_retry = data.get("should_retry")
    if not isinstance(should_retry, bool):
        return RefinementDecision(
            should_retry=False,
            queries=[],
            rationale="refinement response omitted a boolean 'should_retry'; did not retry",
            failed=True,
        )

    rationale = data.get("rationale")
    rationale = str(rationale) if rationale else "no rationale provided"

    if not should_retry:
        return RefinementDecision(should_retry=False, queries=[], rationale=rationale)

    raw_queries = data.get("queries")
    queries = (
        [str(q).strip() for q in raw_queries if isinstance(q, str) and q.strip()]
        if isinstance(raw_queries, list)
        else []
    )
    if not queries:
        # "retry" with nothing to search for is not a retry.
        return RefinementDecision(
            should_retry=False,
            queries=[],
            rationale=(
                f"{rationale} (retry requested but no usable queries were "
                f"supplied, so no second round ran)"
            ),
            failed=True,
        )

    return RefinementDecision(should_retry=True, queries=queries, rationale=rationale)


def refine_query(
    query: str, assessments: list[Assessment], llm: LLM
) -> RefinementDecision:
    """Given a round that found no evidence, decide whether to search again.

    The rejection reasons — not just the query — are the input, which is the
    entire point: the refiner knows what has already been read and ruled
    out. Returns should_retry=False on any LLM or parse failure, so a broken
    refiner degrades to the fixed pipeline rather than to an unbounded or
    garbage retry.
    """
    rejections = [(a.verdict, a.reasoning) for a in assessments]
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=QUERY_REFINEMENT_SYSTEM_PROMPT),
        ChatMessage(
            role=MessageRole.USER,
            content=build_query_refinement_prompt(query, rejections),
        ),
    ]
    try:
        response = llm.chat(messages)
    except Exception:
        logger.exception("query refinement LLM call failed for %r", query)
        return RefinementDecision(
            should_retry=False,
            queries=[],
            rationale="refinement call failed; did not retry",
            failed=True,
        )
    return _parse_refinement_response(response.message.content or "")


def _retrieve_candidates(
    queries: list[str], retriever: BaseRetriever
) -> list[NodeWithScore]:
    """Run every query and dedupe by node id, keeping the best score seen.

    Same dedupe rule as retrieve_and_assess — a document surfaced by two
    queries is assessed once, not twice.
    """
    best_by_node_id: dict[str, NodeWithScore] = {}
    for q in queries:
        for candidate in retriever.retrieve(q):
            node_id = candidate.node.node_id
            existing = best_by_node_id.get(node_id)
            if existing is None or (candidate.score or 0.0) > (existing.score or 0.0):
                best_by_node_id[node_id] = candidate
    return list(best_by_node_id.values())


def retrieve_with_retry(
    query: str,
    retriever: BaseRetriever,
    llm: LLM,
    *,
    expand: bool = True,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
) -> AgenticResult:
    """Full pipeline, with one conditional self-correction round on empty evidence.

    Round 1 is byte-for-byte the behavior of retrieve_and_assess. The extra
    round fires only when round 1 produced zero "relevant" verdicts AND the
    assessment step actually ran (a failed assessment means we don't know
    whether there was evidence, so refining off its non-existent reasoning
    would be refining off noise).

    The second round assesses against the ORIGINAL query, not the refined
    one: the refined phrasing is a retrieval instrument, but relevance is
    always judged against what the investigator actually asked. Assessing
    against the reformulated query is how a system talks itself into
    accepting documents that answer a question nobody asked — the failure
    already documented in README's "domain-ambiguous queries" section.
    """
    if expand:
        sub_queries, expansion_failed = expand_query(query, llm)
    else:
        sub_queries, expansion_failed = [query], False

    queries_run = list(sub_queries)
    candidates = _retrieve_candidates(sub_queries, retriever)
    assessments, assessment_failed = assess_relevance(query, candidates, llm)

    result = RetrievalResult(
        query=query,
        sub_queries=sub_queries,
        assessments=assessments,
        expansion_failed=expansion_failed,
        assessment_failed=assessment_failed,
    )

    found_evidence = bool(result.relevant)
    if found_evidence or assessment_failed or max_rounds < 2:
        return AgenticResult(result=result, rounds=1, queries_run=queries_run)

    decision = refine_query(query, assessments, llm)
    if not decision.should_retry:
        logger.info("refiner declined to retry %r: %s", query, decision.rationale)
        return AgenticResult(
            result=result, rounds=1, refinement=decision, queries_run=queries_run
        )

    logger.info("refiner retrying %r with %d new queries", query, len(decision.queries))
    queries_run.extend(decision.queries)
    retry_candidates = _retrieve_candidates(decision.queries, retriever)

    # Assess only what round 1 did NOT already read. Re-judging a document
    # the assessor already rejected costs tokens to (at best) reproduce the
    # same verdict, and at worst flips it under different phrasing — which
    # would be the retry loop overturning its own correct rejection.
    seen_node_ids = {a.node.node_id for a in assessments}
    fresh = [c for c in retry_candidates if c.node.node_id not in seen_node_ids]

    if not fresh:
        logger.info("retry surfaced no documents that round 1 had not already read")
        return AgenticResult(
            result=result, rounds=2, refinement=decision, queries_run=queries_run
        )

    retry_assessments, retry_failed = assess_relevance(query, fresh, llm)

    merged = RetrievalResult(
        query=query,
        sub_queries=queries_run,
        assessments=assessments + retry_assessments,
        expansion_failed=expansion_failed,
        assessment_failed=assessment_failed or retry_failed,
    )
    return AgenticResult(
        result=merged, rounds=2, refinement=decision, queries_run=queries_run
    )
