"""Offline tests for the conditional self-correction round: no API key, no Qdrant.

What matters here is control flow, and specifically the cases where the extra
round must NOT fire:

  - round 1 found evidence            -> no refinement call at all (cost guard)
  - the refiner says "stop"           -> no second retrieval (false-positive guard)
  - the refiner returns garbage       -> fail closed, behave like the fixed pipeline
  - assessment itself failed          -> don't refine off reasoning that doesn't exist

The last three are the ones with teeth. A retry loop that cannot decline to
retry manufactures findings on queries whose true answer is "no evidence" (see
src/agentic.py's module docstring), so "declines correctly" is the property
under test, not "retries successfully".
"""

import json

import pytest
from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole
from llama_index.core.llms import LLM
from llama_index.core.schema import NodeWithScore, TextNode

from src import prompts
from src.agentic import (
    AgenticResult,
    _parse_refinement_response,
    refine_query,
    retrieve_with_retry,
)
from src.retrieval import Assessment

# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class StrictFakeLLM(LLM):
    """Same contract as tests/test_retrieval.py's StrictFakeLLM.

    Copied rather than imported for the reason the original gives: each test
    module stays runnable on its own, and the fake's strictness (rejecting
    kwargs the real OpenAI client rejects) is the point of it existing.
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
        raise AssertionError("production code must call chat(), not complete()")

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


class FakeRetriever:
    """Returns a fixed candidate list per query string, recording every call."""

    def __init__(self, by_query: dict[str, list[NodeWithScore]], default=None):
        self.by_query = by_query
        self.default = default if default is not None else []
        self.queries: list[str] = []

    def retrieve(self, query: str) -> list[NodeWithScore]:
        self.queries.append(query)
        return self.by_query.get(query, self.default)


def _node(source: str, text: str = "some text") -> NodeWithScore:
    """Node whose id is derived from `source`, so the same source retrieved
    twice is the same node — which is what the dedupe path keys on."""
    node = TextNode(text=text, id_=f"node::{source}", metadata={"source": source})
    return NodeWithScore(node=node, score=0.5)


def _expansion(*subs: str) -> str:
    return json.dumps({"sub_queries": list(subs)})


def _assessment(*verdicts: str) -> str:
    return json.dumps(
        {
            "assessments": [
                {
                    "index": i,
                    "verdict": v,
                    "reasoning": f"reason {i}",
                    "confidence": 0.9,
                }
                for i, v in enumerate(verdicts)
            ]
        }
    )


def _refinement(should_retry: bool, queries=None, rationale="because") -> str:
    return json.dumps(
        {
            "should_retry": should_retry,
            "queries": queries or [],
            "rationale": rationale,
        }
    )


# ---------------------------------------------------------------------------
# Prompt constraints — the same two rules the rest of the prompts obey
# ---------------------------------------------------------------------------


def test_refinement_prompt_is_case_neutral():
    import re

    pattern = re.compile(r"tornado|solana|phishing|5 million|ransom|crypto", re.I)
    assert not pattern.search(prompts.QUERY_REFINEMENT_SYSTEM_PROMPT)


def test_refinement_prompt_puts_query_last():
    built = prompts.build_query_refinement_prompt(
        "the investigator question", [("not_relevant", "explicitly disclaims")]
    )
    assert built.rstrip().endswith("the investigator question")
    assert built.index("explicitly disclaims") < built.index(
        "the investigator question"
    )


def test_refinement_prompt_is_deterministic():
    args = ("q", [("not_relevant", "a"), ("ambiguous", "b")])
    assert prompts.build_query_refinement_prompt(
        *args
    ) == prompts.build_query_refinement_prompt(*args)


# ---------------------------------------------------------------------------
# Parser — fails closed
# ---------------------------------------------------------------------------


def test_parse_refinement_accepts_a_retry():
    d = _parse_refinement_response(
        _refinement(True, ["alpha", "beta"], "worth retrying")
    )
    assert d.should_retry is True
    assert d.queries == ["alpha", "beta"]
    assert d.rationale == "worth retrying"
    assert d.failed is False


def test_parse_refinement_accepts_a_decline():
    d = _parse_refinement_response(_refinement(False, [], "corpus has no evidence"))
    assert d.should_retry is False
    assert d.queries == []
    assert d.failed is False


@pytest.mark.parametrize(
    "text",
    [
        "not json at all",
        "",
        "{}",  # no should_retry key
        '{"should_retry": "yes"}',  # not a bool
    ],
)
def test_parse_refinement_fails_closed_on_malformed_output(text):
    d = _parse_refinement_response(text)
    assert d.should_retry is False, "a malformed refiner response must never retry"
    assert d.failed is True


def test_parse_refinement_treats_retry_with_no_queries_as_a_decline():
    d = _parse_refinement_response(_refinement(True, [], "retry please"))
    assert d.should_retry is False
    assert d.failed is True


def test_refine_query_returns_no_retry_when_the_call_raises():
    class AlwaysFailsLLM(StrictFakeLLM):
        def chat(self, messages, **kwargs):
            raise RuntimeError("boom")

    d = refine_query("q", [], AlwaysFailsLLM(responses=[]))
    assert d.should_retry is False
    assert d.failed is True


def test_refine_query_passes_rejection_reasons_to_the_llm():
    fake = StrictFakeLLM(responses=[_refinement(False)])
    node = TextNode(text="t", metadata={"source": "case_x.txt"})
    assessments = [
        Assessment(
            node=node,
            retrieval_score=0.5,
            verdict="not_relevant",
            reasoning="explicitly disclaims any connection",
            llm_confidence=0.9,
        )
    ]
    refine_query("who did it?", assessments, fake)

    user_turn = fake.calls[0][1].content
    assert "explicitly disclaims any connection" in user_turn
    assert fake.calls[0][0].role == MessageRole.SYSTEM
    assert fake.calls[0][1].role == MessageRole.USER


# ---------------------------------------------------------------------------
# Control flow — when the extra round must NOT fire
# ---------------------------------------------------------------------------


def test_no_refinement_call_when_round_one_found_evidence():
    """The cost guard: a successful query must cost exactly what the fixed
    pipeline costs — expansion + assessment, and nothing else."""
    fake = StrictFakeLLM(
        responses=[_expansion("sub a"), _assessment("relevant", "not_relevant")]
    )
    retriever = FakeRetriever({}, default=[_node("case_1.txt"), _node("case_4.txt")])

    out = retrieve_with_retry("q", retriever, fake)

    assert isinstance(out, AgenticResult)
    assert out.rounds == 1
    assert out.retried is False
    assert out.refinement is None
    assert len(fake.calls) == 2, "expansion + assessment only; no refinement call"
    assert len(out.result.relevant) == 1


def test_refiner_declining_prevents_a_second_retrieval():
    """The false-positive guard, and the whole reason the refiner may say no.

    This is the true-negative query shape: everything retrieved was read and
    correctly rejected. The system must accept the empty answer.
    """
    fake = StrictFakeLLM(
        responses=[
            _expansion("sub a"),
            _assessment("not_relevant", "not_relevant"),
            _refinement(False, [], "documents explicitly disclaim any connection"),
        ]
    )
    retriever = FakeRetriever({}, default=[_node("case_4.txt"), _node("case_6.txt")])

    out = retrieve_with_retry("q", retriever, fake)

    assert out.rounds == 1
    assert out.retried is False
    assert out.refinement is not None
    assert out.refinement.should_retry is False
    # expand_query always retains the original, so round 1 legitimately runs
    # 2 retrievals ("q" + "sub a"). What must be absent is the refined query.
    assert retriever.queries == ["q", "sub a"], "no second retrieval round may run"
    assert out.result.relevant == []


def test_malformed_refiner_output_degrades_to_the_fixed_pipeline():
    fake = StrictFakeLLM(
        responses=[
            _expansion("sub a"),
            _assessment("not_relevant"),
            "this is not json",
        ]
    )
    retriever = FakeRetriever({}, default=[_node("case_4.txt")])

    out = retrieve_with_retry("q", retriever, fake)

    assert out.rounds == 1
    assert out.refinement is not None and out.refinement.failed is True
    assert retriever.queries == ["q", "sub a"]


def test_no_refinement_when_the_assessment_step_itself_failed():
    """A failed assessment means we don't know whether evidence existed.

    Refining off reasoning the assessor never produced is refining off
    fallback placeholder text, so the retry must not fire.
    """

    class AssessmentFailsLLM(StrictFakeLLM):
        def chat(self, messages, **kwargs):
            self.calls.append(list(messages))
            if len(self.calls) == 1:
                return ChatResponse(
                    message=ChatMessage(
                        role=MessageRole.ASSISTANT, content=_expansion("sub a")
                    )
                )
            raise RuntimeError("assessment down")

    fake = AssessmentFailsLLM(responses=[])
    retriever = FakeRetriever({}, default=[_node("case_1.txt")])

    out = retrieve_with_retry("q", retriever, fake)

    assert out.rounds == 1
    assert out.refinement is None
    assert out.result.assessment_failed is True


def test_max_rounds_one_disables_the_retry_entirely():
    fake = StrictFakeLLM(responses=[_expansion("sub a"), _assessment("not_relevant")])
    retriever = FakeRetriever({}, default=[_node("case_4.txt")])

    out = retrieve_with_retry("q", retriever, fake, max_rounds=1)

    assert out.rounds == 1
    assert out.refinement is None
    assert len(fake.calls) == 2


# ---------------------------------------------------------------------------
# Control flow — when it DOES fire
# ---------------------------------------------------------------------------


def test_retry_runs_refined_queries_and_merges_new_evidence():
    fake = StrictFakeLLM(
        responses=[
            _expansion("sub a"),
            _assessment("not_relevant"),  # round 1: one candidate, rejected
            _refinement(True, ["better phrasing"], "wording likely missed it"),
            _assessment("relevant"),  # round 2: one NEW candidate, accepted
        ]
    )
    retriever = FakeRetriever(
        {
            "q": [_node("case_4.txt")],
            "sub a": [_node("case_4.txt")],
            "better phrasing": [_node("case_4.txt"), _node("case_5.txt")],
        }
    )

    out = retrieve_with_retry("q", retriever, fake)

    assert out.rounds == 2
    assert out.retried is True
    assert "better phrasing" in retriever.queries
    assert "better phrasing" in out.queries_run
    # Both rounds' assessments are preserved — the rejected doc is not dropped.
    assert len(out.result.assessments) == 2
    assert {a.node.metadata["source"] for a in out.result.relevant} == {"case_5.txt"}


def test_retry_does_not_reassess_documents_round_one_already_read():
    """Re-judging a rejected document costs tokens to reproduce a verdict at
    best, and overturns a correct rejection at worst."""
    fake = StrictFakeLLM(
        responses=[
            _expansion("sub a"),
            _assessment("not_relevant"),
            _refinement(True, ["better phrasing"], "retry"),
        ]
    )
    # The refined query surfaces only the SAME document round 1 already read.
    retriever = FakeRetriever(
        {
            "q": [_node("case_4.txt")],
            "sub a": [_node("case_4.txt")],
            "better phrasing": [_node("case_4.txt")],
        }
    )

    out = retrieve_with_retry("q", retriever, fake)

    assert out.rounds == 2
    assert len(fake.calls) == 3, "no second assessment call: nothing new to read"
    assert len(out.result.assessments) == 1


def test_second_round_assesses_against_the_original_query_not_the_refined_one():
    """Relevance is always judged against what the investigator asked.

    Judging against the reformulated query is how a system accepts documents
    that answer a question nobody asked.
    """
    fake = StrictFakeLLM(
        responses=[
            _expansion("sub a"),
            _assessment("not_relevant"),
            _refinement(True, ["totally different wording"], "retry"),
            _assessment("relevant"),
        ]
    )
    retriever = FakeRetriever(
        {
            "q": [_node("case_4.txt")],
            "sub a": [_node("case_4.txt")],
            "totally different wording": [_node("case_5.txt")],
        }
    )

    retrieve_with_retry("the original investigator question", retriever, fake)

    second_assessment_user_turn = fake.calls[3][1].content
    assert second_assessment_user_turn.rstrip().endswith(
        "the original investigator question"
    )
    assert "totally different wording" not in second_assessment_user_turn


def test_queries_run_records_the_full_audit_trail():
    fake = StrictFakeLLM(
        responses=[
            _expansion("sub a", "sub b"),
            _assessment("not_relevant"),
            _refinement(True, ["refined one"], "retry"),
            _assessment("relevant"),
        ]
    )
    retriever = FakeRetriever(
        {"refined one": [_node("case_9.txt")]}, default=[_node("case_4.txt")]
    )

    out = retrieve_with_retry("original q", retriever, fake)

    assert out.queries_run == ["original q", "sub a", "sub b", "refined one"]
