"""Report generation: turn assessed retrieval evidence into a Markdown report.

See docs/architecture.md ("Query path") — this is the stage after
`assess_relevance`. Only evidence the assessment stage actually vouched for
goes into the report body:

    "relevant"     -> fed to the LLM as confirmed evidence
    "ambiguous"    -> fed to the LLM too, but explicitly labeled as such
    "not_relevant" -> excluded entirely; distractors do not reach the report

Confirming/excluding here is a second, cheaper enforcement of the same
distractor-exclusion property `assess_relevance` establishes — a bug that
let a not_relevant doc leak into report generation would be silent
otherwise, since the report LLM has no way to know a document was supposed
to be excluded.
"""

import logging
from dataclasses import dataclass, field

from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.llms import LLM
from llama_index.llms.openai import OpenAI

from src.config import LLM_MODEL, get_openai_api_key
from src.prompts import REPORT_SYSTEM_PROMPT, build_report_prompt
from src.retrieval import Assessment

logger = logging.getLogger(__name__)


def build_report_llm() -> LLM:
    """Construct the LLM instance used for report generation.

    Deliberately a separate instance from retrieval.build_llm(), which sets
    additional_kwargs={"response_format": {"type": "json_object"}} at the
    constructor level for its two prompts (query expansion, relevance
    assessment), both of which demand strict JSON. The report prompt wants
    Markdown, not JSON — passing that same JSON-mode instance here produces
    a live 400 from the real API ("'messages' must contain the word 'json'
    ... to use response_format of type 'json_object'"), caught by running
    generate_report against the real OpenAI API — this is exactly the class
    of bug that only a real API call surfaces, same as the query-expansion
    `system_prompt` kwarg bug (see expand_query's docstring in
    src/retrieval.py). A plain, unconstrained instance is correct here.
    """
    return OpenAI(model=LLM_MODEL, api_key=get_openai_api_key())


@dataclass
class Report:
    """Structured output of report generation.

    Deliberately not a bare string: the UI needs to show which sources fed
    the report and which were excluded (and why), and a later S3-upload
    phase needs the same structure to persist alongside the Markdown body
    rather than re-deriving it from the text.
    """

    query: str
    markdown: str
    sources_used: list[str]
    sources_excluded: list[tuple[str, str]]  # (source, verdict) for excluded docs
    generation_failed: bool = False
    # Sources that were passed to the LLM with a "confirmed" label, a subset
    # of sources_used (excludes ambiguous-but-included sources). Kept
    # separate so a caller can distinguish "the report cites this as
    # established fact" from "the report discusses this but flagged it as
    # unconfirmed" without re-parsing the Markdown.
    sources_confirmed: list[str] = field(default_factory=list)
    sources_ambiguous: list[str] = field(default_factory=list)


def generate_report(query: str, assessments: list[Assessment], llm: LLM) -> Report:
    """Generate a Markdown investigation report from assessed evidence.

    Only "relevant" and "ambiguous" assessments are given to the LLM;
    "not_relevant" assessments never reach the prompt (see module
    docstring). Ambiguous evidence is passed through but tagged with an
    explicit "ambiguous" status the prompt instructs the model to preserve
    (see REPORT_SYSTEM_PROMPT) — it must not be silently dropped, and it
    must not be presented as confirmed.

    Uses llm.chat() with explicit ChatMessage roles, matching
    expand_query/assess_relevance in src/retrieval.py — see those
    docstrings for why llm.complete(..., system_prompt=...) is wrong (it's
    not a real OpenAI parameter and the real API rejects it outright).

    Returns a Report with generation_failed=True if the LLM call itself
    raises, so a caller can surface that report generation didn't actually
    run rather than silently showing an empty/fallback report as if it
    succeeded (same pattern as RetrievalResult.expansion_failed /
    .assessment_failed).
    """
    included = [a for a in assessments if a.verdict in ("relevant", "ambiguous")]
    excluded = [a for a in assessments if a.verdict == "not_relevant"]

    sources_used = [_source(a) for a in included]
    sources_confirmed = [_source(a) for a in included if a.verdict == "relevant"]
    sources_ambiguous = [_source(a) for a in included if a.verdict == "ambiguous"]
    sources_excluded = [(_source(a), a.verdict) for a in excluded]

    if not included:
        # Nothing to report on. Don't call the LLM over an empty evidence
        # set — there's nothing for it to ground a report in, and doing so
        # risks it inventing content instead of saying "no evidence."
        markdown = (
            "## Summary\n"
            "No relevant or ambiguous evidence was found for this query.\n\n"
            "## Timeline\n"
            "Not available — no evidence to sequence.\n\n"
            "## Findings\n"
            "None.\n\n"
            "## Gaps\n"
            "The retrieved evidence set did not contain anything the "
            "assessment stage judged relevant or ambiguous to this query.\n\n"
            "## Recommended next steps\n"
            "Broaden the query or verify that evidence covering this "
            "question has been ingested.\n"
        )
        return Report(
            query=query,
            markdown=markdown,
            sources_used=[],
            sources_excluded=sources_excluded,
            sources_confirmed=[],
            sources_ambiguous=[],
        )

    status_label = {"relevant": "confirmed", "ambiguous": "ambiguous"}
    evidence = [
        (_source(a), status_label[a.verdict], a.node.get_content()) for a in included
    ]

    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=REPORT_SYSTEM_PROMPT),
        ChatMessage(
            role=MessageRole.USER, content=build_report_prompt(query, evidence)
        ),
    ]

    failed = False
    try:
        response = llm.chat(messages)
        markdown = (response.message.content or "").strip()
        if not markdown:
            failed = True
    except Exception:
        logger.exception("report generation LLM call failed for query %r", query)
        markdown = ""
        failed = True

    if failed:
        markdown = (
            "## Summary\n"
            "Report generation failed — the report-writing model call did "
            "not return usable output.\n\n"
            "## Timeline\nNot available.\n\n"
            "## Findings\nNot available.\n\n"
            "## Gaps\n"
            "The report body could not be generated. Confirmed/ambiguous "
            "evidence was retrieved but not written up; see sources_used.\n\n"
            "## Recommended next steps\n"
            "Retry report generation.\n"
        )

    return Report(
        query=query,
        markdown=markdown,
        sources_used=sources_used,
        sources_excluded=sources_excluded,
        generation_failed=failed,
        sources_confirmed=sources_confirmed,
        sources_ambiguous=sources_ambiguous,
    )


def _source(assessment: Assessment) -> str:
    """Citation key for an assessment's underlying document.

    Falls back to the node id if `source` metadata is missing (shouldn't
    happen post-ingest — see src/ingest.py — but a report must never crash
    over a missing citation key).
    """
    return assessment.node.metadata.get("source") or assessment.node.node_id
