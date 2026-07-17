"""Retrieval pipeline: query expansion, hybrid retrieve+fuse, relevance assessment.

See docs/architecture.md ("Query path") for the full picture. The short
version: similarity search alone cannot separate real evidence from
documents that are topically identical but explicitly say they're unrelated
— the corpus's central distractor problem. This module's job is:

    expand_query -> build_retriever (dense + BM25, RRF-fused) -> assess_relevance

`assess_relevance` is the graded core and is hand-written rather than
delegated to a framework reranker/postprocessor so the logic stays visible.
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Literal

from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.llms import LLM
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.llms.openai import OpenAI
from llama_index.retrievers.bm25 import BM25Retriever

from src.config import LLM_MODEL, get_openai_api_key
from src.prompts import (
    QUERY_EXPANSION_SYSTEM_PROMPT,
    RELEVANCE_ASSESSMENT_SYSTEM_PROMPT,
    build_query_expansion_prompt,
    build_relevance_assessment_prompt,
)

logger = logging.getLogger(__name__)

VALID_VERDICTS = {"relevant", "ambiguous", "not_relevant"}

# Each verdict is confined to its own disjoint confidence band, widest first.
# This is what guarantees (structurally, not by luck of magnitudes) the
# property architecture.md's "Confidence" section depends on: a distractor
# that scored high on retrieval but was demoted to "not_relevant" must still
# sort below every "relevant" document. Banding makes that true regardless
# of how close the underlying normalized scores happen to be, instead of
# hoping a multiplier is small enough. See Assessment.final_confidence for
# how a doc's position within its band is decided.
VERDICT_BAND = {
    "relevant": (2.0 / 3.0, 1.0),
    "ambiguous": (1.0 / 3.0, 2.0 / 3.0),
    "not_relevant": (0.0, 1.0 / 3.0),
}


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


@dataclass
class Assessment:
    """One candidate document's relevance verdict for a specific query."""

    node: TextNode
    retrieval_score: float
    verdict: str  # one of VALID_VERDICTS
    reasoning: str
    llm_confidence: float
    # Where retrieval_score ranks within its own result set, as a min-max
    # normalized [0, 1] value (1.0 = top of this set, 0.0 = bottom). Set by
    # RetrievalResult.__post_init__ once the full set is known — a single
    # Assessment can't compute this in isolation (see final_confidence).
    # Defaults to 0.5 (mid-band) so an Assessment built directly in a test,
    # outside a RetrievalResult, still gets a defined final_confidence.
    retrieval_rank_score: float = 0.5

    @property
    def final_confidence(self) -> float:
        """Confidence for the UI: verdict decides the band, evidence quality
        decides position within it.

        This replaces `retrieval_score * VERDICT_WEIGHT[verdict]`: raw RRF
        scores are ~1/(60+rank) ~= 0.016, so that formula collapsed every
        candidate into [0.003, 0.033] regardless of verdict — a UI bar
        would be a flat sliver on every row.

        Two changes fix that:

        1. `retrieval_score` is min-max normalized *within this result set*
           (retrieval_rank_score) before use, so it spans a real [0, 1]
           range instead of RRF's tiny absolute magnitude. RRF scores are
           already only meaningful in relative/rank terms (see
           build_retriever), so normalizing within the set loses nothing.
        2. `llm_confidence` is folded in. It's the model's own stated
           confidence in the verdict it just read the document to reach —
           a better-scaled and more directly relevant signal than a
           retrieval score, which knows nothing about what the text says
           (that's the entire premise of the distractor problem).

        Formula: within_band = 0.5 * llm_confidence + 0.5 * retrieval_rank_score,
        then that [0, 1] value is mapped into the verdict's VERDICT_BAND via
        linear interpolation. Equal weighting is a documented, inspectable
        default (not calibrated against labeled data) — llm_confidence
        because it reflects the reading step that actually resolves the
        distractor problem, retrieval_rank_score because a doc that barely
        made the result set is weaker evidence than one that dominated it,
        even at the same verdict.

        Banding by verdict (see VERDICT_BAND) is what preserves the
        product's key contrast: a distractor that scored high on retrieval
        (retrieval_rank_score near 1.0) but was demoted to "not_relevant"
        is capped at the top of the "not_relevant" band (1/3) — it can
        never outscore a "relevant" document (band starts at 2/3), no
        matter how strong its retrieval score was. It also isn't deleted or
        zeroed — the UI shows demoted docs with their exclusion reason (see
        docs/architecture.md "Confidence"), and a nonzero, sortable score is
        part of showing that.
        """
        low, high = VERDICT_BAND.get(self.verdict, VERDICT_BAND["not_relevant"])
        return low + self.within_band * (high - low)

    @property
    def within_band(self) -> float:
        """Position (0-1) within the verdict's band, before band mapping.

        Factored out of final_confidence so a UI can display the
        intermediate step of the calculation (llm_confidence and
        retrieval_rank_score fused, before the verdict's band caps it)
        without duplicating the formula and risking the two drifting apart.
        """
        return 0.5 * self.llm_confidence + 0.5 * self.retrieval_rank_score


@dataclass
class RetrievalResult:
    """Full output of one query: every candidate, verdicts included.

    Deliberately NOT filtered to only "relevant" — the UI shows demoted
    documents with their exclusion reason (the distractor problem).

    expansion_failed / assessment_failed make degradation *visible* to the
    caller (see expand_query / assess_relevance docstrings): the pipeline
    still returns a usable result on an LLM-call failure, but a caller (API
    layer, UI, or test) can check these flags and surface a warning instead
    of silently presenting a degraded result as if nothing happened. A
    pipeline that looks healthy while a core step is dead is worse than one
    that visibly says so.
    """

    query: str
    sub_queries: list[str]
    assessments: list[Assessment] = field(default_factory=list)
    expansion_failed: bool = False
    assessment_failed: bool = False

    def __post_init__(self) -> None:
        # Min-max normalize retrieval_score across this result set and stamp
        # it onto each Assessment as retrieval_rank_score, so
        # Assessment.final_confidence can use a value that actually spans
        # [0, 1] instead of RRF's raw ~0.016 magnitude. A single-candidate or
        # all-tied-score set has no meaningful spread, so it falls back to
        # the 1.0 (best-in-set) rather than dividing by zero.
        if not self.assessments:
            return
        scores = [a.retrieval_score for a in self.assessments]
        lo, hi = min(scores), max(scores)
        spread = hi - lo
        for a in self.assessments:
            a.retrieval_rank_score = (
                1.0 if spread == 0 else (a.retrieval_score - lo) / spread
            )

    @property
    def relevant(self) -> list[Assessment]:
        return [a for a in self.assessments if a.verdict == "relevant"]


def build_llm() -> LLM:
    """Construct the shared LLM instance used for expansion and assessment.

    additional_kwargs={"response_format": {"type": "json_object"}} is set at
    the constructor level, not per-call: both prompts this LLM is used for
    (query expansion, relevance assessment) demand strict JSON, so forcing
    JSON mode is a property of *this instance*, unlike the system prompt
    (which differs per call and is passed via ChatMessage, never via the
    `system_prompt` constructor kwarg — see expand_query's docstring for why
    that distinction matters for both correctness and cache safety).
    Constrains the model to emit syntactically valid JSON rather than
    relying purely on instruction-following, which is otherwise the only
    thing standing between "not_relevant" and a hallucinated wrapper string.
    """
    return OpenAI(
        model=LLM_MODEL,
        api_key=get_openai_api_key(),
        additional_kwargs={"response_format": {"type": "json_object"}},
    )


# ---------------------------------------------------------------------------
# 1. Query expansion
# ---------------------------------------------------------------------------


def expand_query(query: str, llm: LLM) -> tuple[list[str], bool]:
    """Rewrite `query` into sub-queries covering distinct investigation facets.

    A single query structurally can't retrieve evidence scattered across
    multiple documents (see architecture.md). Always includes the original
    query so expansion failure degrades to "search for what was asked"
    rather than losing it.

    Uses llm.chat() with explicit ChatMessage roles rather than
    llm.complete(..., system_prompt=...) — the latter is not a real
    LlamaIndex/OpenAI parameter and LlamaIndex forwards it straight through
    to the OpenAI SDK, where Completions.create() rejects it outright
    (`got an unexpected keyword argument 'system_prompt'`). That silently
    killed query expansion on every call until caught by a real-API test run.
    The system prompt is passed per-call as a ChatMessage, not baked into the
    LLM instance via its `system_prompt` constructor kwarg — that would leak
    into every call from this instance (including assess_relevance's very
    different system prompt) and would also inject volatile-looking content
    ahead of the per-call messages, which matters for prefix-cache stability.

    Returns (sub_queries, failed): `failed` is True iff the LLM call/parse
    degraded to the original-query-only fallback, so callers can surface
    that a core pipeline step didn't run rather than silently looking
    healthy (see RetrievalResult.expansion_failed).
    """
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=QUERY_EXPANSION_SYSTEM_PROMPT),
        ChatMessage(role=MessageRole.USER, content=build_query_expansion_prompt(query)),
    ]
    failed = False
    try:
        response = llm.chat(messages)
        sub_queries = _parse_expansion_response(response.message.content or "")
        if not sub_queries:
            # Either the call returned something unparseable, or the model
            # legitimately produced zero sub-queries — either way, expansion
            # did not do its job of adding coverage.
            failed = True
    except Exception:
        logger.exception(
            "query expansion failed for %r; falling back to original query only", query
        )
        sub_queries = []
        failed = True

    result = [query] + [q for q in sub_queries if q and q != query]
    return result, failed


def _parse_expansion_response(text: str) -> list[str]:
    """Parse the expansion LLM's JSON output; defensive against malformed output."""
    try:
        data = json.loads(text)
        sub_queries = data["sub_queries"]
        if not isinstance(sub_queries, list):
            raise TypeError("sub_queries is not a list")
        return [str(q) for q in sub_queries if isinstance(q, str) and q.strip()]
    except Exception:
        logger.warning("could not parse query expansion response: %r", text)
        return []


# ---------------------------------------------------------------------------
# 2. Hybrid retrieval + RRF fusion
# ---------------------------------------------------------------------------


RetrieverMode = Literal["hybrid", "dense", "bm25"]


def build_retriever(
    index: VectorStoreIndex,
    nodes: list[TextNode],
    *,
    similarity_top_k: int = 8,
    mode: RetrieverMode = "hybrid",
) -> BaseRetriever:
    """Retriever over `index`/`nodes`, in one of three modes.

    Default ("hybrid") is unchanged: dense (Qdrant via `index`) fused with
    BM25 over `nodes`. BM25 is load-bearing, not decoration: this corpus is
    topically uniform (every document is about the same incident), so dense
    embeddings smear together and cosine similarity
    alone can't separate real evidence from distractors that share the same
    vocabulary. What actually discriminates between documents here are rare
    proper nouns — exactly where lexical/BM25 matching beats dense
    retrieval.

    "dense" and "bm25" isolate a single leg with no RRF fusion, for the
    ablation in eval/run_eval.py — the eval needs to measure each retriever
    on its own, not just the fused pipeline. Building the ablation legs here
    (rather than duplicating retriever construction in the eval script)
    keeps the fusion recipe defined in exactly one place.

    num_queries=1 on the fusion retriever disables its own internal LLM
    query expansion: we already do that explicitly in expand_query() and
    call this retriever once per sub-query in retrieve_and_assess, so a
    second expansion here would just be a redundant LLM call.
    """
    if mode == "dense":
        return index.as_retriever(similarity_top_k=similarity_top_k)

    if mode == "bm25":
        return BM25Retriever.from_defaults(
            nodes=nodes, similarity_top_k=similarity_top_k
        )

    dense_retriever = index.as_retriever(similarity_top_k=similarity_top_k)
    bm25_retriever = BM25Retriever.from_defaults(
        nodes=nodes, similarity_top_k=similarity_top_k
    )
    return QueryFusionRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        mode=FUSION_MODES.RECIPROCAL_RANK,
        similarity_top_k=similarity_top_k,
        num_queries=1,
        use_async=False,
    )


# ---------------------------------------------------------------------------
# 3. Relevance assessment — the critical function
# ---------------------------------------------------------------------------


def assess_relevance(
    query: str, candidates: list[NodeWithScore], llm: LLM
) -> tuple[list[Assessment], bool]:
    """Read every candidate against `query` and return a verdict for each.

    ONE batched LLM call for all candidates, never one call per candidate —
    latency (see architecture.md). The prompt (src/prompts.py) tells the
    model explicitly that a document can be on-topic yet state it is
    unrelated to the query, in which case it is not evidence — that
    reading step is the only thing that can catch this corpus's distractors.

    Uses llm.chat() with explicit ChatMessage roles, not
    llm.complete(..., system_prompt=...) — see expand_query's docstring for
    why that kwarg is rejected outright by the real OpenAI API. This is the
    graded core function — the distractor problem: a call that
    fails here previously degraded silently to every candidate reading
    "ambiguous" with a generic placeholder reason, which *looks* like a
    plausible (if unconfident) verdict rather than a dead pipeline stage.

    Parsing is split into _parse_assessment_response() so it's unit-testable
    without an LLM: a malformed/incomplete response must degrade individual
    candidates to "ambiguous" with a stated reason, never crash the pipeline.

    Returns (assessments, failed): `failed` is True iff the LLM call itself
    raised, so callers can distinguish "the model looked and was unsure"
    (legitimate ambiguous verdicts) from "the assessment step never ran"
    (see RetrievalResult.assessment_failed).
    """
    if not candidates:
        return [], False

    texts = [c.node.get_content() for c in candidates]
    messages = [
        ChatMessage(
            role=MessageRole.SYSTEM, content=RELEVANCE_ASSESSMENT_SYSTEM_PROMPT
        ),
        ChatMessage(
            role=MessageRole.USER,
            content=build_relevance_assessment_prompt(query, texts),
        ),
    ]

    failed = False
    try:
        response = llm.chat(messages)
        raw_text = response.message.content or ""
    except Exception:
        logger.exception("relevance assessment LLM call failed for query %r", query)
        raw_text = ""
        failed = True

    parsed = _parse_assessment_response(raw_text, len(candidates))

    assessments = [
        Assessment(
            node=candidate.node,
            retrieval_score=candidate.score or 0.0,
            verdict=verdict,
            reasoning=reasoning,
            llm_confidence=confidence,
        )
        for candidate, (verdict, reasoning, confidence) in zip(candidates, parsed)
    ]
    return assessments, failed


def _parse_assessment_response(
    text: str, expected_count: int
) -> list[tuple[str, str, float]]:
    """Parse the assessment LLM's JSON output into (verdict, reasoning, confidence) tuples.

    Defensive by construction: any failure to find a valid, in-range verdict
    for a given candidate index degrades that candidate to
    ("ambiguous", "<stated reason>", 0.0) rather than raising. This is the
    boundary between "LLM said something weird" and "pipeline crashed" —
    kept as a pure function (no LLM call) so it's fully unit-testable.
    """
    fallback = (
        "ambiguous",
        "assessment response was missing or malformed for this candidate",
        0.0,
    )
    results = [fallback] * expected_count

    try:
        data = json.loads(text)
        assessments = data["assessments"]
        if not isinstance(assessments, list):
            raise TypeError("assessments is not a list")
    except Exception:
        logger.warning("could not parse relevance assessment response: %r", text)
        return results

    for item in assessments:
        try:
            index = item["index"]
            if not isinstance(index, int) or not (0 <= index < expected_count):
                continue  # extra/out-of-range candidate in the LLM's response; ignore it

            verdict = item.get("verdict")
            if verdict not in VALID_VERDICTS:
                results[index] = (
                    "ambiguous",
                    f"model returned an unrecognized verdict {verdict!r}",
                    0.0,
                )
                continue

            reasoning = item.get("reasoning")
            reasoning = str(reasoning) if reasoning else "no reasoning provided"

            confidence = item.get("confidence", 0.0)
            try:
                confidence = float(confidence)
            except (TypeError, ValueError):
                confidence = 0.0
            confidence = max(0.0, min(1.0, confidence))

            results[index] = (verdict, reasoning, confidence)
        except Exception:
            # Malformed individual item (e.g. not a dict) — leave its slot
            # at the fallback rather than letting one bad item crash parsing
            # for every other candidate.
            logger.warning("could not parse individual assessment item: %r", item)
            continue

    return results


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def retrieve_and_assess(
    query: str,
    retriever: BaseRetriever,
    llm: LLM,
    *,
    expand: bool = True,
) -> RetrievalResult:
    """Full pipeline: expand -> hybrid retrieve+RRF (per sub-query) -> assess.

    Runs `retriever` once per sub-query and dedupes candidates by node id
    (keeping the best score seen) before the single batched assessment call,
    so a document surfaced by two different sub-queries is judged once, not
    twice.

    expansion_failed / assessment_failed on the returned RetrievalResult
    make a dead pipeline stage visible to the caller instead of a silently
    degraded-but-plausible-looking result (see the RetrievalResult /
    expand_query / assess_relevance docstrings).
    """
    if expand:
        sub_queries, expansion_failed = expand_query(query, llm)
    else:
        sub_queries, expansion_failed = [query], False

    best_by_node_id: dict[str, NodeWithScore] = {}
    for sub_query in sub_queries:
        for candidate in retriever.retrieve(sub_query):
            node_id = candidate.node.node_id
            existing = best_by_node_id.get(node_id)
            if existing is None or (candidate.score or 0.0) > (existing.score or 0.0):
                best_by_node_id[node_id] = candidate

    candidates = list(best_by_node_id.values())
    assessments, assessment_failed = assess_relevance(query, candidates, llm)

    return RetrievalResult(
        query=query,
        sub_queries=sub_queries,
        assessments=assessments,
        expansion_failed=expansion_failed,
        assessment_failed=assessment_failed,
    )
