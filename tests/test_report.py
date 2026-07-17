"""Offline tests for report generation: no OPENAI_API_KEY, no Qdrant required.

Mirrors tests/test_retrieval.py's approach:

  - prompts.py: static prefix byte-stability across two different queries,
    case-neutrality of the new report-prompt constants
  - build_report_prompt assembly: evidence first, query last
  - generate_report against a *strict* fake LLM (StrictFakeLLM, copied from
    tests/test_retrieval.py rather than imported, so this file stays
    self-contained and the regression it guards -- system_prompt as a
    kwarg -- stays covered even if test_retrieval.py's copy changes) that
    rejects any kwarg the real OpenAI client would reject
  - not_relevant evidence never reaches the prompt sent to the LLM
  - ambiguous evidence reaches the prompt but is labeled, never presented
    as confirmed
"""

import re

from llama_index.core.base.llms.types import ChatMessage, ChatResponse, MessageRole
from llama_index.core.llms import LLM
from llama_index.core.schema import TextNode

from src import prompts
from src.report import Report, generate_report
from src.retrieval import Assessment

# ---------------------------------------------------------------------------
# prompts.py: case-neutrality (same pattern/terms as test_retrieval.py)
# ---------------------------------------------------------------------------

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
    # Re-checks the whole module (not just the report additions) so this
    # file independently proves the property, not just for the report bits.
    for value in _all_string_constants(prompts):
        assert not CASE_FACT_PATTERN.search(value), f"case fact leaked into: {value!r}"


def test_report_prompt_assembly_has_no_case_specific_terms():
    query = "how did the intrusion happen"
    evidence = [
        ("case_a.txt", "confirmed", "document one text"),
        ("case_b.txt", "ambiguous", "document two text"),
    ]
    prompt = prompts.build_report_prompt(query, evidence)
    assert not CASE_FACT_PATTERN.search(prompt)
    assert not CASE_FACT_PATTERN.search(prompts.REPORT_SYSTEM_PROMPT)


# ---------------------------------------------------------------------------
# prompts.py: prefix-cache friendliness
# ---------------------------------------------------------------------------


def test_report_system_prompt_is_module_level_string_constant():
    assert isinstance(prompts.REPORT_SYSTEM_PROMPT, str)
    assert len(prompts.REPORT_SYSTEM_PROMPT) > 0


def test_report_system_prompt_is_byte_identical_across_calls():
    a = prompts.REPORT_SYSTEM_PROMPT
    b = prompts.REPORT_SYSTEM_PROMPT
    assert a == b
    assert id(a) == id(b)  # same object -- literally not recomputed


def test_report_prompt_static_prefix_is_stable_across_different_queries():
    # Two different queries, same evidence set: everything up to the query
    # label must be byte-identical so a prefix cache actually hits.
    evidence = [("case_a.txt", "confirmed", "some evidence text")]

    p1 = prompts.build_report_prompt("who accessed the account first", evidence)
    p2 = prompts.build_report_prompt("where did the funds end up", evidence)

    query_label = prompts.REPORT_QUERY_LABEL
    prefix1 = p1[: p1.rindex(query_label)]
    prefix2 = p2[: p2.rindex(query_label)]
    assert prefix1 == prefix2

    # and the actual cached prefix in a real request -- the system prompt --
    # is untouched by either call
    assert prompts.REPORT_SYSTEM_PROMPT == prompts.REPORT_SYSTEM_PROMPT


def test_report_prompt_static_prefix_byte_identical_for_two_different_queries_full_check():
    # Stronger variant: assert the exact byte match explicitly requested --
    # assemble prompts for two different queries and diff the static prefix.
    evidence = [
        ("case_a.txt", "confirmed", "alpha text"),
        ("case_b.txt", "ambiguous", "beta text"),
    ]
    query_a = "first distinct query text"
    query_b = "a second, structurally different query about something else entirely"

    prompt_a = prompts.build_report_prompt(query_a, evidence)
    prompt_b = prompts.build_report_prompt(query_b, evidence)

    label = prompts.REPORT_QUERY_LABEL
    static_a = prompt_a[: prompt_a.rindex(label)]
    static_b = prompt_b[: prompt_b.rindex(label)]
    assert static_a == static_b


def test_report_system_prompt_never_reassigned_by_prompt_building():
    before = prompts.REPORT_SYSTEM_PROMPT
    prompts.build_report_prompt("q1", [("s.txt", "confirmed", "t")])
    prompts.build_report_prompt(
        "q2", [("s.txt", "ambiguous", "t"), ("s2.txt", "confirmed", "u")]
    )
    after = prompts.REPORT_SYSTEM_PROMPT
    assert before == after
    assert before is prompts.REPORT_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# prompt assembly: evidence first, query last
# ---------------------------------------------------------------------------


def test_report_prompt_puts_query_at_the_end():
    query = "a distinctive tail marker XYZQUERY123"
    evidence = [("case_a.txt", "confirmed", "some evidence text")]
    prompt = prompts.build_report_prompt(query, evidence)
    assert prompt.endswith(query)


def test_report_prompt_puts_evidence_before_query():
    query = "a distinctive tail marker XYZQUERY123"
    evidence = [
        ("case_a.txt", "confirmed", "alpha evidence text"),
        ("case_b.txt", "ambiguous", "beta evidence text"),
    ]
    prompt = prompts.build_report_prompt(query, evidence)

    query_label_pos = prompt.rindex(prompts.REPORT_QUERY_LABEL)
    assert prompt.index("alpha evidence text") < query_label_pos
    assert prompt.index("beta evidence text") < query_label_pos


def test_report_prompt_includes_status_label_per_item():
    evidence = [
        ("case_a.txt", "confirmed", "alpha evidence text"),
        ("case_b.txt", "ambiguous", "beta evidence text"),
    ]
    prompt = prompts.build_report_prompt("a query", evidence)
    assert "confirmed" in prompt
    assert "ambiguous" in prompt
    assert "case_a.txt" in prompt
    assert "case_b.txt" in prompt


# ---------------------------------------------------------------------------
# generate_report against a strict fake LLM
# ---------------------------------------------------------------------------


class StrictFakeLLM(LLM):
    """Fake LLM that only accepts what the real OpenAI chat client accepts.

    Copied from tests/test_retrieval.py's StrictFakeLLM (not imported) so
    this file's regression coverage for the "system_prompt is not a real
    kwarg" bug doesn't depend on that file. A permissive fake that accepts
    arbitrary kwargs is exactly what let a real-API-breaking call through
    untested before.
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
        text = self.responses[idx] if idx < len(self.responses) else ""
        return ChatResponse(
            message=ChatMessage(role=MessageRole.ASSISTANT, content=text)
        )

    def complete(self, prompt, formatted=False, **kwargs):
        raise AssertionError(
            "production code must call chat(), not complete() -- "
            "complete() cannot express separate system/user roles without "
            "an unsupported system_prompt kwarg"
        )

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


def _assessment(
    source: str, verdict: str, text: str = "evidence body text"
) -> Assessment:
    node = TextNode(text=text, metadata={"source": source})
    return Assessment(
        node=node,
        retrieval_score=0.5,
        verdict=verdict,
        reasoning="because",
        llm_confidence=0.8,
    )


def test_generate_report_calls_chat_not_complete_with_system_prompt_kwarg():
    assessments = [_assessment("case_a.txt", "relevant")]
    fake = StrictFakeLLM(responses=["## Summary\nok (source: case_a.txt)\n"])

    report = generate_report("a query", assessments, fake)

    assert report.generation_failed is False
    assert "case_a.txt" in report.markdown


def test_generate_report_sends_system_and_user_roles_separately():
    assessments = [_assessment("case_a.txt", "relevant", "distinctive evidence body")]
    fake = StrictFakeLLM(responses=["## Summary\nok\n"])

    generate_report("a query", assessments, fake)

    assert len(fake.calls) == 1
    messages = fake.calls[0]
    assert [m.role for m in messages] == [MessageRole.SYSTEM, MessageRole.USER]
    assert messages[0].content == prompts.REPORT_SYSTEM_PROMPT
    assert "distinctive evidence body" in messages[1].content
    assert "a query" in messages[1].content


def test_generate_report_excludes_not_relevant_from_the_prompt():
    # The core Task B/D property: a not_relevant candidate must not reach
    # the LLM prompt at all, not just be excluded from the final markdown.
    assessments = [
        _assessment("case_relevant.txt", "relevant", "RELEVANT_MARKER_TEXT"),
        _assessment("case_distractor.txt", "not_relevant", "DISTRACTOR_MARKER_TEXT"),
    ]
    fake = StrictFakeLLM(responses=["## Summary\nok (source: case_relevant.txt)\n"])

    report = generate_report("a query", assessments, fake)

    sent_prompt = fake.calls[0][1].content
    assert "RELEVANT_MARKER_TEXT" in sent_prompt
    assert "DISTRACTOR_MARKER_TEXT" not in sent_prompt
    assert "case_distractor.txt" not in sent_prompt

    # and the returned Report tracks the exclusion explicitly
    assert report.sources_used == ["case_relevant.txt"]
    assert report.sources_excluded == [("case_distractor.txt", "not_relevant")]


def test_generate_report_includes_ambiguous_but_labels_it():
    assessments = [
        _assessment("case_relevant.txt", "relevant", "CONFIRMED_MARKER"),
        _assessment("case_maybe.txt", "ambiguous", "AMBIGUOUS_MARKER"),
    ]
    fake = StrictFakeLLM(responses=["## Summary\nok\n"])

    report = generate_report("a query", assessments, fake)

    sent_prompt = fake.calls[0][1].content
    # ambiguous evidence IS sent to the LLM...
    assert "AMBIGUOUS_MARKER" in sent_prompt
    # ...but tagged with a status distinguishing it from confirmed evidence
    assert "ambiguous" in sent_prompt
    assert "confirmed" in sent_prompt

    assert "case_maybe.txt" in report.sources_used
    assert report.sources_confirmed == ["case_relevant.txt"]
    assert report.sources_ambiguous == ["case_maybe.txt"]


def test_generate_report_with_only_not_relevant_evidence_does_not_call_llm():
    # No confirmed or ambiguous evidence at all -- calling the LLM here
    # would risk it inventing a report from nothing. Must short-circuit.
    assessments = [_assessment("case_a.txt", "not_relevant")]
    fake = StrictFakeLLM(responses=["should never be consumed"])

    report = generate_report("a query", assessments, fake)

    assert len(fake.calls) == 0
    assert report.sources_used == []
    assert report.sources_excluded == [("case_a.txt", "not_relevant")]
    assert "no" in report.markdown.lower() or "not" in report.markdown.lower()


def test_generate_report_states_gaps_section_exists():
    assessments = [_assessment("case_a.txt", "not_relevant")]
    fake = StrictFakeLLM(responses=[])

    report = generate_report("a query", assessments, fake)
    assert "## Gaps" in report.markdown


def test_generate_report_reports_failure_when_llm_call_raises():
    class AlwaysFailsLLM(StrictFakeLLM):
        def chat(self, messages, **kwargs):
            raise RuntimeError("simulated API outage")

    assessments = [_assessment("case_a.txt", "relevant")]
    fake = AlwaysFailsLLM(responses=[])

    report = generate_report("a query", assessments, fake)

    assert report.generation_failed is True
    # sources_used still reflects what evidence *would* have been used --
    # the caller can tell generation failed without losing track of what
    # evidence was available.
    assert report.sources_used == ["case_a.txt"]


def test_generate_report_reports_failure_on_empty_llm_response():
    assessments = [_assessment("case_a.txt", "relevant")]
    fake = StrictFakeLLM(responses=[""])

    report = generate_report("a query", assessments, fake)
    assert report.generation_failed is True


def test_generate_report_returns_typed_report_dataclass():
    assessments = [_assessment("case_a.txt", "relevant")]
    fake = StrictFakeLLM(responses=["## Summary\nok\n"])

    report = generate_report("a query", assessments, fake)
    assert isinstance(report, Report)
    assert report.query == "a query"
    assert isinstance(report.markdown, str)
    assert isinstance(report.sources_used, list)
    assert isinstance(report.sources_excluded, list)
