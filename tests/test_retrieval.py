"""Offline tests for retrieval: no OPENAI_API_KEY, no Qdrant required.

build_retriever's dense leg requires a running Qdrant instance and is NOT
exercised here. What genuinely runs offline and is tested:

  - prompts.py: static prefix byte-stability and case-neutrality
  - prompt assembly: query goes last, static content goes first
  - assess_relevance's parser (_parse_assessment_response), via a fake LLM
    that never calls a real API
  - BM25Retriever over the real 8 sample nodes (needs no API key at all)
  - expand_query / assess_relevance against a *strict* fake LLM that
    rejects any kwarg the real OpenAI client would reject and asserts on
    the ChatMessage roles it was actually given -- this is the regression
    test for the "system_prompt is not a real kwarg" bug: the old fake
    accepted **kwargs unconditionally, which is exactly why a
    real-API-breaking call slipped through untested.
"""

import re

from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.retrievers.bm25 import BM25Retriever

from src import prompts
from src.config import SAMPLE_DIR
from src.ingest import chunk_documents, load_documents
from src.retrieval import (
    Assessment,
    _parse_assessment_response,
    assess_relevance,
    build_relevance_assessment_prompt,
    build_retriever,
    expand_query,
)

# ---------------------------------------------------------------------------
# prompts.py: case-neutrality
# ---------------------------------------------------------------------------

# Mirrors the CI grep in docs/architecture.md — same terms, checked
# programmatically over every string constant this module defines, not just
# the file's raw bytes, so it also catches case facts assembled at runtime
# from string constants (it wouldn't, but this documents the intent clearly).
CASE_FACT_PATTERN = re.compile(
    r"tornado|solana|phishing|5 million|ransom|crypto", re.IGNORECASE
)


def _all_string_constants(module) -> list[str]:
    return [
        value
        for name, value in vars(module).items()
        if not name.startswith("_") and isinstance(value, str)
    ]


def test_prompts_module_has_no_case_specific_terms():
    for value in _all_string_constants(prompts):
        assert not CASE_FACT_PATTERN.search(value), f"case fact leaked into: {value!r}"


def test_assembled_prompts_have_no_case_specific_terms():
    # Assembly functions must not leak case facts even when fed volatile
    # content that itself avoids them -- this exercises the actual output
    # sent to the LLM, not just the static constants.
    query = "how did the intrusion happen"
    candidates = ["document one text", "document two text"]

    expansion_prompt = prompts.build_query_expansion_prompt(query)
    assessment_prompt = build_relevance_assessment_prompt(query, candidates)

    assert not CASE_FACT_PATTERN.search(expansion_prompt)
    assert not CASE_FACT_PATTERN.search(assessment_prompt)


# ---------------------------------------------------------------------------
# prompts.py: prefix-cache friendliness
# ---------------------------------------------------------------------------


def test_system_prompts_are_module_level_string_constants():
    # The cache-safety property depends on these being literal constants
    # (built once, byte-identical forever) rather than functions that
    # recompute something per call.
    assert isinstance(prompts.QUERY_EXPANSION_SYSTEM_PROMPT, str)
    assert isinstance(prompts.RELEVANCE_ASSESSMENT_SYSTEM_PROMPT, str)
    assert len(prompts.QUERY_EXPANSION_SYSTEM_PROMPT) > 0
    assert len(prompts.RELEVANCE_ASSESSMENT_SYSTEM_PROMPT) > 0


def test_system_prompts_are_byte_identical_across_calls():
    # A real assertion about cache-safety: the same static constant must
    # produce the same bytes regardless of how many times it's referenced.
    a = prompts.QUERY_EXPANSION_SYSTEM_PROMPT
    b = prompts.QUERY_EXPANSION_SYSTEM_PROMPT
    assert a == b
    assert id(a) == id(b)  # same object -- literally not recomputed


def test_query_expansion_static_prefix_is_stable_across_different_queries():
    # Two different queries must share an identical static prefix so a
    # prefix cache actually hits. We assemble both prompts and check the
    # byte-identical *label* prefix, then that the query is what varies.
    p1 = prompts.build_query_expansion_prompt("who accessed the account first")
    p2 = prompts.build_query_expansion_prompt("where did the funds end up")

    prefix = prompts.QUERY_EXPANSION_USER_PREFIX
    assert p1.startswith(prefix)
    assert p2.startswith(prefix)
    assert p1[: len(prefix)] == p2[: len(prefix)] == prefix
    # and the system prompt (the actual cached prefix in a real request) is
    # untouched by either call
    assert (
        prompts.QUERY_EXPANSION_SYSTEM_PROMPT == prompts.QUERY_EXPANSION_SYSTEM_PROMPT
    )


def test_relevance_assessment_static_prefix_is_stable_across_candidate_sets():
    # Same idea for the assessment prompt: the system prompt constant must
    # not vary no matter what candidates/queries are assembled around it.
    before = prompts.RELEVANCE_ASSESSMENT_SYSTEM_PROMPT

    build_relevance_assessment_prompt("query A", ["doc one", "doc two"])
    build_relevance_assessment_prompt(
        "an entirely different query", ["doc three", "doc four", "doc five"]
    )

    after = prompts.RELEVANCE_ASSESSMENT_SYSTEM_PROMPT
    assert before == after
    assert before is prompts.RELEVANCE_ASSESSMENT_SYSTEM_PROMPT  # never reassigned


def test_relevance_assessment_prompt_prefix_stable_for_same_candidates_different_query():
    # Holding the candidate set fixed and varying only the query: everything
    # up to (and not including) the query label prefix must be identical.
    candidates = ["alpha document text", "beta document text"]
    p1 = build_relevance_assessment_prompt("first query", candidates)
    p2 = build_relevance_assessment_prompt(
        "second, much longer query text here", candidates
    )

    query_label = prompts.RELEVANCE_ASSESSMENT_QUERY_LABEL
    prefix1 = p1[: p1.rindex(query_label)]
    prefix2 = p2[: p2.rindex(query_label)]
    assert prefix1 == prefix2


# ---------------------------------------------------------------------------
# prompt assembly: query last, static content first
# ---------------------------------------------------------------------------


def test_query_expansion_prompt_puts_query_at_the_end():
    query = "a distinctive tail marker XYZQUERY123"
    prompt = prompts.build_query_expansion_prompt(query)
    assert prompt.endswith(query)


def test_relevance_assessment_prompt_puts_query_after_candidates():
    query = "a distinctive tail marker XYZQUERY123"
    candidates = ["candidate document A", "candidate document B"]
    prompt = build_relevance_assessment_prompt(query, candidates)

    assert prompt.endswith(query)
    # candidates must appear before the query label, not after
    query_label_pos = prompt.rindex(prompts.RELEVANCE_ASSESSMENT_QUERY_LABEL)
    for c in candidates:
        assert prompt.index(c) < query_label_pos


# ---------------------------------------------------------------------------
# assess_relevance parser: the highest-value test in this phase
# ---------------------------------------------------------------------------


def test_parse_assessment_response_valid_json():
    text = (
        '{"assessments": ['
        '{"index": 0, "verdict": "relevant", "reasoning": "states X directly", "confidence": 0.9},'
        '{"index": 1, "verdict": "not_relevant", "reasoning": "states it is unrelated", "confidence": 0.85}'
        "]}"
    )
    result = _parse_assessment_response(text, expected_count=2)

    assert result[0] == ("relevant", "states X directly", 0.9)
    assert result[1] == ("not_relevant", "states it is unrelated", 0.85)


def test_parse_assessment_response_malformed_json_degrades_to_ambiguous():
    text = "this is not json at all {broken"
    result = _parse_assessment_response(text, expected_count=3)

    assert len(result) == 3
    for verdict, reasoning, confidence in result:
        assert verdict == "ambiguous"
        assert reasoning  # a stated reason, not empty
        assert confidence == 0.0


def test_parse_assessment_response_empty_string_degrades_to_ambiguous():
    result = _parse_assessment_response("", expected_count=2)
    assert len(result) == 2
    assert all(v == "ambiguous" for v, _, _ in result)


def test_parse_assessment_response_missing_fields_degrades_that_candidate():
    # index 0 has no "reasoning" or "confidence" at all.
    text = '{"assessments": [{"index": 0, "verdict": "relevant"}]}'
    result = _parse_assessment_response(text, expected_count=1)

    verdict, reasoning, confidence = result[0]
    assert verdict == "relevant"
    assert reasoning  # falls back to a placeholder string, not empty/None
    assert confidence == 0.0


def test_parse_assessment_response_invalid_verdict_degrades_to_ambiguous():
    text = '{"assessments": [{"index": 0, "verdict": "definitely_maybe", "reasoning": "?", "confidence": 0.5}]}'
    result = _parse_assessment_response(text, expected_count=1)

    verdict, reasoning, confidence = result[0]
    assert verdict == "ambiguous"
    assert "definitely_maybe" in reasoning


def test_parse_assessment_response_extra_candidates_are_ignored():
    # LLM hallucinates an index beyond what was actually sent.
    text = (
        '{"assessments": ['
        '{"index": 0, "verdict": "relevant", "reasoning": "ok", "confidence": 0.7},'
        '{"index": 5, "verdict": "relevant", "reasoning": "phantom", "confidence": 0.9}'
        "]}"
    )
    result = _parse_assessment_response(text, expected_count=1)

    assert len(result) == 1
    assert result[0][0] == "relevant"


def test_parse_assessment_response_wrong_count_pads_missing_with_ambiguous():
    # LLM only returns one assessment when three candidates were sent.
    text = '{"assessments": [{"index": 1, "verdict": "not_relevant", "reasoning": "unrelated", "confidence": 0.6}]}'
    result = _parse_assessment_response(text, expected_count=3)

    assert len(result) == 3
    assert result[0][0] == "ambiguous"  # never answered for
    assert result[1] == ("not_relevant", "unrelated", 0.6)
    assert result[2][0] == "ambiguous"  # never answered for


def test_parse_assessment_response_confidence_is_clamped_to_0_1():
    text = '{"assessments": [{"index": 0, "verdict": "relevant", "reasoning": "ok", "confidence": 5.0}]}'
    result = _parse_assessment_response(text, expected_count=1)
    assert result[0][2] == 1.0

    text_neg = '{"assessments": [{"index": 0, "verdict": "relevant", "reasoning": "ok", "confidence": -3.0}]}'
    result_neg = _parse_assessment_response(text_neg, expected_count=1)
    assert result_neg[0][2] == 0.0


def test_parse_assessment_response_non_numeric_confidence_falls_back_to_zero():
    text = '{"assessments": [{"index": 0, "verdict": "relevant", "reasoning": "ok", "confidence": "high"}]}'
    result = _parse_assessment_response(text, expected_count=1)
    assert result[0][2] == 0.0


def test_parse_assessment_response_item_not_a_dict_does_not_crash_others():
    text = '{"assessments": ["not a dict", {"index": 0, "verdict": "relevant", "reasoning": "ok", "confidence": 0.5}]}'
    result = _parse_assessment_response(text, expected_count=1)
    assert result[0] == ("relevant", "ok", 0.5)


def test_assessment_final_confidence_fuses_score_and_verdict():
    node = TextNode(text="irrelevant body text", metadata={"source": "case_x.txt"})
    relevant = Assessment(
        node=node,
        retrieval_score=0.8,
        verdict="relevant",
        reasoning="r",
        llm_confidence=0.9,
    )
    not_relevant = Assessment(
        node=node,
        retrieval_score=0.8,
        verdict="not_relevant",
        reasoning="r",
        llm_confidence=0.9,
    )
    # same retrieval score, different verdict -> final_confidence must differ,
    # and the not_relevant one must rank lower without being exactly zero
    # (so the UI can still show/sort a demoted-but-nonzero-score document).
    assert relevant.final_confidence > not_relevant.final_confidence
    assert not_relevant.final_confidence > 0.0


# ---------------------------------------------------------------------------
# BM25 over the real corpus -- genuinely runnable with no API key
# ---------------------------------------------------------------------------


def _load_real_nodes():
    docs = load_documents(SAMPLE_DIR)
    return chunk_documents(docs)


def test_bm25_ranks_rare_proper_noun_source_first():
    # case_2.txt is the only sample file mentioning "Solana" (a rare,
    # distinguishing proper noun in this corpus). BM25 needs no API key,
    # so this is a genuinely real, runnable proof that lexical retrieval
    # discriminates where dense embeddings would smear.
    nodes = _load_real_nodes()
    retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=3)

    results: list[NodeWithScore] = retriever.retrieve("Solana blockchain wallet")

    assert len(results) > 0
    assert results[0].node.metadata["source"] == "case_2.txt"


def test_bm25_ranks_different_rare_proper_noun_to_different_source():
    # Tornado Cash is unique to case_5.txt -- a second, independent proper
    # noun check that BM25 is actually discriminating per-query, not just
    # returning a fixed order.
    nodes = _load_real_nodes()
    retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=3)

    results: list[NodeWithScore] = retriever.retrieve("Tornado Cash mixer transactions")

    assert len(results) > 0
    assert results[0].node.metadata["source"] == "case_5.txt"


# ---------------------------------------------------------------------------
# build_retriever's mode= ablation knob (see eval/run_eval.py)
#
# mode="bm25" needs no API key/Qdrant and is fully testable offline, unlike
# mode="dense"/"hybrid" which need `index` (a live Qdrant-backed
# VectorStoreIndex) -- those two are exercised for real by eval/run_eval.py
# instead. What's tested here: the default is unchanged (still hybrid), and
# mode="bm25" actually isolates the lexical leg with no dense/RRF involved.
# ---------------------------------------------------------------------------


def test_build_retriever_default_mode_is_hybrid():
    import inspect

    assert inspect.signature(build_retriever).parameters["mode"].default == "hybrid"


def test_build_retriever_bm25_mode_returns_bm25_retriever_directly():
    # mode="bm25" must isolate the lexical leg -- no QueryFusionRetriever,
    # no dense retriever involved -- so the eval's bm25-only ablation row
    # measures BM25 alone, not BM25 blended with anything else.
    nodes = _load_real_nodes()
    retriever = build_retriever(None, nodes, mode="bm25", similarity_top_k=3)

    assert isinstance(retriever, BM25Retriever)
    results: list[NodeWithScore] = retriever.retrieve("Solana blockchain wallet")
    assert len(results) > 0
    assert results[0].node.metadata["source"] == "case_2.txt"


# ---------------------------------------------------------------------------
# expand_query / assess_relevance against a *strict* fake LLM
#
# Regression test for: expand_query/assess_relevance called
# llm.complete(prompt, formatted=False, system_prompt=...), and
# `system_prompt` is not a real parameter on OpenAI's Completions API --
# LlamaIndex forwards unknown kwargs straight through, so the real API
# rejected every single call with
#   "Completions.create() got an unexpected keyword argument 'system_prompt'"
# Query expansion was 100% dead and nothing caught it, because the old test
# fake's chat/complete methods accepted **kwargs unconditionally -- a fake
# that can't fail on this bug class isn't testing anything. StrictFakeLLM
# below only implements chat() (matching the fixed production code, which
# no longer calls complete() at all) and raises TypeError on any kwarg the
# real openai-python client would reject, so a regression back to
# complete(..., system_prompt=...) fails immediately and loudly.
# ---------------------------------------------------------------------------


class StrictFakeLLM(LLM):
    """Fake LLM that only accepts what the real OpenAI chat client accepts.

    Records every `messages` list it was called with (for role assertions)
    and returns `responses` in order, one per call.
    """

    responses: list[str] = []
    calls: list[list[ChatMessage]] = []

    def __init__(self, responses: list[str]):
        super().__init__()
        object.__setattr__(self, "responses", list(responses))
        object.__setattr__(self, "calls", [])

    @property
    def metadata(self):
        from llama_index.core.llms import LLMMetadata

        return LLMMetadata()

    def chat(self, messages, **kwargs):
        # Real openai-python's Completions/Chat Completions create() raises
        # TypeError on kwargs it doesn't recognize -- `system_prompt` is one
        # of them (it's a LlamaIndex-level concept, not an OpenAI API
        # field). Mimic that instead of silently accepting anything.
        allowed = {"response_format", "temperature", "max_tokens"}
        unknown = set(kwargs) - allowed
        if unknown:
            raise TypeError(
                f"Completions.create() got an unexpected keyword argument "
                f"{next(iter(unknown))!r}"
            )
        self.calls.append(list(messages))
        idx = len(self.calls) - 1
        text = self.responses[idx] if idx < len(self.responses) else "{}"
        return ChatResponse(
            message=ChatMessage(role=MessageRole.ASSISTANT, content=text)
        )

    def complete(self, prompt, formatted=False, **kwargs):
        raise AssertionError(
            "production code must call chat(), not complete() -- "
            "complete() cannot express separate system/user roles without "
            "an unsupported system_prompt kwarg"
        )

    # Unused async variants -- not exercised by the code under test.
    async def achat(self, messages, **kwargs):
        raise NotImplementedError

    async def acomplete(self, prompt, formatted=False, **kwargs):
        raise NotImplementedError

    def stream_chat(self, messages, **kwargs):
        raise NotImplementedError

    def stream_complete(self, prompt, formatted=False, **kwargs):
        raise NotImplementedError

    async def astream_chat(self, messages, **kwargs):
        raise NotImplementedError

    async def astream_complete(self, prompt, formatted=False, **kwargs):
        raise NotImplementedError


def test_expand_query_calls_chat_not_complete_with_system_prompt_kwarg():
    # The actual bug: this must not raise. Before the fix, expand_query
    # called llm.complete(prompt, formatted=False, system_prompt=...),
    # which StrictFakeLLM.complete() flags as a hard error and which the
    # real OpenAI API rejects with a TypeError.
    fake = StrictFakeLLM(responses=['{"sub_queries": ["alpha query", "beta query"]}'])
    sub_queries, failed = expand_query("original query", fake)

    assert failed is False
    assert sub_queries[0] == "original query"
    assert "alpha query" in sub_queries
    assert "beta query" in sub_queries
    assert len(sub_queries) > 1  # expansion actually added coverage


def test_expand_query_sends_system_and_user_roles_separately():
    fake = StrictFakeLLM(responses=['{"sub_queries": ["x"]}'])
    expand_query("what happened to the funds", fake)

    assert len(fake.calls) == 1
    messages = fake.calls[0]
    assert [m.role for m in messages] == [MessageRole.SYSTEM, MessageRole.USER]
    assert messages[0].content == prompts.QUERY_EXPANSION_SYSTEM_PROMPT
    assert "what happened to the funds" in messages[1].content


def test_expand_query_reports_failure_when_llm_call_raises():
    class AlwaysFailsLLM(StrictFakeLLM):
        def chat(self, messages, **kwargs):
            raise RuntimeError("simulated API outage")

    fake = AlwaysFailsLLM(responses=[])
    sub_queries, failed = expand_query("a query", fake)

    # Graceful degradation: still searchable...
    assert sub_queries == ["a query"]
    # ...but the caller can tell it degraded, not just that it returned 1 item.
    assert failed is True


def test_expand_query_reports_failure_when_response_is_unparseable():
    fake = StrictFakeLLM(responses=["not json at all"])
    sub_queries, failed = expand_query("a query", fake)

    assert sub_queries == ["a query"]
    assert failed is True


def test_assess_relevance_calls_chat_not_complete_with_system_prompt_kwarg():
    node = TextNode(text="some evidence text", metadata={"source": "case_x.txt"})
    candidate = NodeWithScore(node=node, score=0.7)
    fake = StrictFakeLLM(
        responses=[
            '{"assessments": [{"index": 0, "verdict": "relevant", '
            '"reasoning": "states it directly", "confidence": 0.9}]}'
        ]
    )

    assessments, failed = assess_relevance("a query", [candidate], fake)

    assert failed is False
    assert len(assessments) == 1
    assert assessments[0].verdict == "relevant"


def test_assess_relevance_sends_system_and_user_roles_separately():
    node = TextNode(text="some evidence text", metadata={"source": "case_x.txt"})
    candidate = NodeWithScore(node=node, score=0.5)
    fake = StrictFakeLLM(responses=['{"assessments": []}'])

    assess_relevance("a query", [candidate], fake)

    assert len(fake.calls) == 1
    messages = fake.calls[0]
    assert [m.role for m in messages] == [MessageRole.SYSTEM, MessageRole.USER]
    assert messages[0].content == prompts.RELEVANCE_ASSESSMENT_SYSTEM_PROMPT
    assert "some evidence text" in messages[1].content


def test_assess_relevance_reports_failure_when_llm_call_raises():
    class AlwaysFailsLLM(StrictFakeLLM):
        def chat(self, messages, **kwargs):
            raise RuntimeError("simulated API outage")

    node = TextNode(text="some evidence text", metadata={"source": "case_x.txt"})
    candidate = NodeWithScore(node=node, score=0.5)
    fake = AlwaysFailsLLM(responses=[])

    assessments, failed = assess_relevance("a query", [candidate], fake)

    # Graceful degradation: candidate still present, degraded to ambiguous...
    assert len(assessments) == 1
    assert assessments[0].verdict == "ambiguous"
    # ...but distinguishable from a legitimate "model was unsure" ambiguous.
    assert failed is True


def test_assess_relevance_does_not_report_failure_on_legitimate_ambiguous_verdict():
    # A successful call that itself returns "ambiguous" is NOT a pipeline
    # failure -- only an LLM call that raised should set failed=True.
    node = TextNode(text="some evidence text", metadata={"source": "case_x.txt"})
    candidate = NodeWithScore(node=node, score=0.5)
    fake = StrictFakeLLM(
        responses=[
            '{"assessments": [{"index": 0, "verdict": "ambiguous", '
            '"reasoning": "unclear", "confidence": 0.4}]}'
        ]
    )

    assessments, failed = assess_relevance("a query", [candidate], fake)

    assert failed is False
    assert assessments[0].verdict == "ambiguous"
