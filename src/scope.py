"""Scope check: detect when a query is being silently reinterpreted.

THE DEFECT THIS ADDRESSES
-------------------------
Documented in README under "Known limitation: domain-ambiguous queries", and
reproduced before this module was written:

    "What was the attack strategy?"                    -> 4 relevant documents
    "The expanded search strategy that actually ran."  -> 4 relevant documents

Those two inputs return identical results. The first is a real investigative
question. The second is a sentence *about this software* — but words like
search, strategy, ran, executed belong to both vocabularies, so the model
resolves the ambiguity toward the only domain it can see, reads it as "what
search/strategy did the attacker run?", and answers *that* at high confidence.

The verdicts are defensible under that reading. **The defect is the missing
signal, not the verdicts**: the system never says it reinterpreted the
question. An investigator sees a confident, well-cited answer to a question
they did not ask.

WHY A SEPARATE STAGE, AND WHY IT ONLY WARNS
-------------------------------------------
The obvious fix — instruct the assessor to reject anything needing
reinterpretation — trades a rare false positive for false *negatives* on
legitimately terse questions ("Who is responsible?" is terse and real). For an
investigator, a missed document is the worse error. So this stage does not
gate, filter, or reject anything: `retrieve_and_assess` behaves identically
whether or not a scope check ran. It attaches an advisory the UI can surface.

It runs BEFORE expansion because that is the last moment the original wording
still exists. Expansion rewrites the query into domain-shaped sub-queries; by
the time anything downstream sees it, the ambiguity has already been resolved
and the evidence of reinterpretation is gone.

The prompt asks about grammatical FORM (question vs. statement), not
answerability. Answerability is what retrieval and assessment already decide,
with the documents in hand; this stage has none. Form is the one thing it can
judge that no later stage can, because every later stage has already assumed
the input was a question.

COST
----
One extra LLM call per query, on a short prompt. It is opt-in
(`check_scope=True`) rather than mandatory, so the cost is a caller's decision
and the existing evaluated pipeline is unchanged by default.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.llms import LLM

from src.prompts import SCOPE_CHECK_SYSTEM_PROMPT, build_scope_check_prompt

logger = logging.getLogger(__name__)

VALID_FORMS = {"question", "statement", "unintelligible"}


@dataclass
class ScopeAssessment:
    """What the scope check concluded about one query's form.

    `advisory` is the user-facing sentence, or "" when there is nothing to
    warn about. Keeping the raw fields alongside it lets a caller apply its
    own policy without re-deriving the classification from prose.
    """

    form: str
    requires_reinterpretation: bool
    reading: str
    advisory: str = ""
    failed: bool = False

    @property
    def is_advisory(self) -> bool:
        """True iff the caller should surface a warning alongside results."""
        return bool(self.advisory)


def _advisory_for(form: str, requires_reinterpretation: bool, reading: str) -> str:
    """Turn a classification into the sentence shown to the investigator.

    Deliberately phrased as "what the system did" rather than "your input was
    wrong": the reinterpretation may well be what the user wanted, and the
    system is not in a position to know. It reports its own behavior and lets
    the user judge — which is the entire fix.
    """
    if form == "unintelligible":
        return (
            "This input could not be read as a question. Any results below "
            "should be treated as unreliable."
        )
    if form == "statement":
        base = (
            "This input reads as a statement rather than a question. It was "
            "searched as though it were asking about its subject matter."
        )
        if reading:
            return f"{base} Interpreted as: {reading}"
        return base
    if requires_reinterpretation:
        base = (
            "This question was interpreted more specifically than its wording states."
        )
        if reading:
            return f"{base} Interpreted as: {reading}"
        return base
    return ""


def _parse_scope_response(text: str) -> ScopeAssessment:
    """Parse the classifier's JSON. Any failure means "no advisory".

    Fails open, unlike the refinement parser's fail-closed: a broken scope
    check must leave the pipeline exactly as it was before this module
    existed. Warning on a parse error would train users to ignore the
    warning, which costs more than the missed advisory.
    """
    fallback = ScopeAssessment(
        form="question", requires_reinterpretation=False, reading="", failed=True
    )
    try:
        data = json.loads(text)
    except Exception:
        logger.warning("could not parse scope check response: %r", text)
        return fallback

    # Valid JSON is not necessarily a JSON *object*: "[]" and "null" parse
    # fine and then blow up on .get(). Caught by a test that fed it "[]" --
    # without this the whole point of failing open is defeated, since
    # check_scope would raise instead of returning a silent assessment.
    if not isinstance(data, dict):
        logger.warning("scope check response was not a JSON object: %r", text)
        return fallback

    form = data.get("form")
    if form not in VALID_FORMS:
        logger.warning("scope check returned unrecognized form %r", form)
        return fallback

    requires = data.get("requires_reinterpretation")
    if not isinstance(requires, bool):
        requires = False

    reading = data.get("reading")
    reading = str(reading).strip() if reading else ""

    return ScopeAssessment(
        form=form,
        requires_reinterpretation=requires,
        reading=reading,
        advisory=_advisory_for(form, requires, reading),
    )


def check_scope(query: str, llm: LLM) -> ScopeAssessment:
    """Classify `query`'s form, before expansion rewrites it.

    Never raises and never blocks: on any LLM or parse failure this returns a
    no-advisory assessment, so a caller that ignores the result gets exactly
    the pre-existing behavior.
    """
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content=SCOPE_CHECK_SYSTEM_PROMPT),
        ChatMessage(role=MessageRole.USER, content=build_scope_check_prompt(query)),
    ]
    try:
        response = llm.chat(messages)
    except Exception:
        logger.exception("scope check LLM call failed for %r", query)
        return ScopeAssessment(
            form="question", requires_reinterpretation=False, reading="", failed=True
        )
    return _parse_scope_response(response.message.content or "")
