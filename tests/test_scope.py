"""Offline tests for the scope check: no API key, no Qdrant.

The property under test is NOT "does it classify correctly" — that needs a real
model and is measured in docs/scope-check.md. It is that the stage is
**incapable of changing pipeline behavior**:

  - any malformed or failed response produces no advisory (fails OPEN, the
    opposite of the refinement parser's fail-closed, because a warning users
    learn to ignore is worse than a missing one);
  - a well-formed question produces no advisory;
  - check_scope never raises.

Plus the two prompt rules every prompt in this project obeys: case-neutral, and
volatile content last.
"""

import json
import re

from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole
from llama_index.core.llms import LLM

from src import prompts
from src.scope import ScopeAssessment, _parse_scope_response, check_scope


class StrictFakeLLM(LLM):
    """Same contract as tests/test_retrieval.py's StrictFakeLLM."""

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


def _resp(form: str, requires: bool = False, reading: str = "") -> str:
    return json.dumps(
        {
            "form": form,
            "requires_reinterpretation": requires,
            "reading": reading,
        }
    )


# ---------------------------------------------------------------------------
# Prompt rules
# ---------------------------------------------------------------------------


def test_scope_prompt_is_case_neutral():
    pattern = re.compile(r"tornado|solana|phishing|5 million|ransom|crypto", re.I)
    assert not pattern.search(prompts.SCOPE_CHECK_SYSTEM_PROMPT)


def test_scope_prompt_puts_query_last():
    built = prompts.build_scope_check_prompt("the submitted text")
    assert built.rstrip().endswith("the submitted text")


def test_scope_prompt_is_deterministic():
    assert prompts.build_scope_check_prompt("x") == prompts.build_scope_check_prompt(
        "x"
    )


# ---------------------------------------------------------------------------
# A well-formed question must never warn
# ---------------------------------------------------------------------------


def test_plain_question_produces_no_advisory():
    got = _parse_scope_response(_resp("question"))
    assert got.form == "question"
    assert got.is_advisory is False
    assert got.advisory == ""


# ---------------------------------------------------------------------------
# Fails OPEN — a broken check must be indistinguishable from no check
# ---------------------------------------------------------------------------


def test_malformed_json_produces_no_advisory():
    for text in ["not json", "", "[]"]:
        got = _parse_scope_response(text)
        assert got.is_advisory is False, f"{text!r} must not raise a warning"
        assert got.failed is True


def test_unrecognized_form_produces_no_advisory():
    got = _parse_scope_response(_resp("nonsense_form"))
    assert got.is_advisory is False
    assert got.failed is True


def test_missing_form_produces_no_advisory():
    got = _parse_scope_response('{"requires_reinterpretation": true}')
    assert got.is_advisory is False
    assert got.failed is True


def test_non_boolean_reinterpretation_flag_is_coerced_not_fatal():
    got = _parse_scope_response(
        '{"form": "question", "requires_reinterpretation": "y"}'
    )
    assert got.form == "question"
    assert got.requires_reinterpretation is False
    assert got.is_advisory is False


def test_check_scope_returns_no_advisory_when_the_call_raises():
    class AlwaysFailsLLM(StrictFakeLLM):
        def chat(self, messages, **kwargs):
            raise RuntimeError("boom")

    got = check_scope("anything", AlwaysFailsLLM(responses=[]))
    assert got.is_advisory is False
    assert got.failed is True


# ---------------------------------------------------------------------------
# The cases that must warn
# ---------------------------------------------------------------------------


def test_statement_produces_an_advisory():
    got = _parse_scope_response(_resp("statement"))
    assert got.is_advisory is True
    assert "statement" in got.advisory.lower()


def test_statement_advisory_includes_the_assumed_reading():
    got = _parse_scope_response(
        _resp("statement", reading="what search strategy the actor used")
    )
    assert "what search strategy the actor used" in got.advisory


def test_unintelligible_produces_an_advisory():
    got = _parse_scope_response(_resp("unintelligible"))
    assert got.is_advisory is True
    assert "unreliable" in got.advisory.lower()


def test_question_needing_reinterpretation_produces_an_advisory():
    got = _parse_scope_response(
        _resp("question", requires=True, reading="a narrower reading")
    )
    assert got.is_advisory is True
    assert "a narrower reading" in got.advisory


# ---------------------------------------------------------------------------
# Wiring
# ---------------------------------------------------------------------------


def test_check_scope_sends_system_and_user_roles():
    fake = StrictFakeLLM(responses=[_resp("question")])
    check_scope("who did it?", fake)
    assert fake.calls[0][0].role == MessageRole.SYSTEM
    assert fake.calls[0][1].role == MessageRole.USER
    assert fake.calls[0][1].content.rstrip().endswith("who did it?")


def test_check_scope_makes_exactly_one_call():
    fake = StrictFakeLLM(responses=[_resp("question")])
    check_scope("q", fake)
    assert len(fake.calls) == 1


def test_scope_assessment_defaults_to_silent():
    assert (
        ScopeAssessment(
            form="question", requires_reinterpretation=False, reading=""
        ).is_advisory
        is False
    )
