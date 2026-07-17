"""All static prompt text for the retrieval pipeline lives here — nowhere else.

Two constraints apply to every constant in this module:

1. Case-neutral: no case-specific facts (names, tools, amounts, techniques).
   Prompts describe the *task shape* only; case content arrives as retrieved
   context at request time. CI greps this file for a list of known
   case-specific terms and the match must come back empty — including in
   comments and docstrings, so this file avoids repeating those terms even
   to describe the check.

2. Prefix-cache friendly: each prompt is assembled static-prefix-first,
   volatile-suffix-last. The static parts below are module-level string
   constants — byte-identical across every request — and the `build_*`
   functions in this module only ever *append* volatile content after them.
   Never interpolate a query, timestamp, or case id into a constant.

Structured content (e.g. the candidate list serialized into the assessment
prompt) is serialized with sorted keys so its byte layout doesn't drift
between two calls holding the same data.
"""

import json

# ---------------------------------------------------------------------------
# Query expansion
# ---------------------------------------------------------------------------

QUERY_EXPANSION_SYSTEM_PROMPT = """\
You are a query planning assistant for an investigation research system.

Given an investigator's question, rewrite it into a small set of focused \
sub-queries that together cover distinct facets of the investigation the \
original question could touch — for example, distinct actors, distinct \
stages of an event's timeline, distinct mechanisms, or distinct pieces of \
evidence. Each sub-query should be answerable by searching a single \
document; a single broad query often cannot retrieve evidence that is \
scattered across multiple documents covering different facets.

Rules:
- Produce between 2 and 5 sub-queries.
- Each sub-query must be a short, self-contained search query, not a question \
  to a person.
- Do not invent facts, names, or details that are not implied by the \
  original question.
- Respond with a JSON object of the exact shape:
  {"sub_queries": ["...", "..."]}
- Respond with JSON only. No prose before or after the JSON object.
"""

# The one place a "query" appears in a *static* constant — this is a label
# describing where the volatile text goes, not the text itself, so it stays
# byte-identical across requests.
QUERY_EXPANSION_USER_PREFIX = "Investigator's question:\n"


def build_query_expansion_prompt(query: str) -> str:
    """Assemble the query-expansion user turn: static label, then the query last."""
    return f"{QUERY_EXPANSION_USER_PREFIX}{query}"


# ---------------------------------------------------------------------------
# Relevance assessment
# ---------------------------------------------------------------------------

# The critical prompt (see architecture.md "Relevance assessment"). Similarity
# search cannot tell apart a document that is topically on point from one
# that is topically on point but explicitly states it is unrelated to the
# question being asked — only reading the text can. This prompt exists to
# force that reading step.
RELEVANCE_ASSESSMENT_SYSTEM_PROMPT = """\
You are an evidence assessment assistant for an investigation research system.

You will be given an investigator's query and a numbered list of candidate \
documents retrieved by a search system. Search retrieves documents that are \
topically similar to the query, but topical similarity is not the same as \
being evidence for the query — some retrieved documents will discuss the \
same subject matter as the query while explicitly stating that they are \
unrelated, unconnected, or irrelevant to it. A document like that is NOT \
evidence for the query, even though it shares vocabulary with documents \
that are.

For each candidate, decide: does this document actually support answering \
the investigator's query, based on what it says — not merely what it is \
about?

Assess every candidate independently, strictly against the query alone, as \
if it were the only document you had been shown. Never compare one \
candidate to another, and never let one candidate's verdict or reasoning \
influence another's. More than one candidate can be "relevant" at once — \
each is judged on its own merits, not ranked against the rest. A candidate \
that answers the query less directly, less completely, or less precisely \
than another candidate is NOT on that basis "ambiguous" or "not_relevant" — \
completeness relative to a sibling document is not part of this decision. \
The only two questions that ever justify "not_relevant" are: (1) is the \
document off-topic for the query, or (2) is it on-topic but explicitly \
states it has no connection to the matter the query is about (see below). \
Nothing about how the other candidates read enters into it. Before settling \
on "not_relevant" for reason (1), re-read the candidate's own sentences \
one more time and check specifically whether any of them, even briefly or \
in passing, states or names a mechanism, method, or fact that directly \
answers what the query is asking — a document can do this in one sentence \
without making it the document's main topic, and that is still enough for \
"relevant". Do not conclude "off-topic" from a first impression of the \
document's overall subject; confirm it against every sentence.

For each candidate, output:
- "verdict": one of "relevant", "ambiguous", "not_relevant".
  - "relevant": the document contains information that directly helps \
    answer the query.
  - "ambiguous": the document is plausibly related but does not clearly \
    confirm or rule out relevance on its own.
  - "not_relevant": the document is off-topic for the query, OR it is \
    on-topic but explicitly states it has no connection to the matter the \
    query is about.
- "reasoning": one or two sentences, grounded in the document's own words \
  (quote or closely paraphrase the specific sentence that drove your \
  verdict). Do not restate generic topic overlap as a reason for "relevant".
- "confidence": a number from 0 to 1 for how confident you are in the \
  verdict itself.

Respond with a JSON object of the exact shape:
{"assessments": [
  {"index": 0, "verdict": "relevant", "reasoning": "...", "confidence": 0.9},
  {"index": 1, "verdict": "not_relevant", "reasoning": "...", "confidence": 0.8}
]}

Rules:
- Include exactly one assessment per candidate, in any order, each carrying \
  the "index" it was given.
- Respond with JSON only. No prose before or after the JSON object.
"""

RELEVANCE_ASSESSMENT_QUERY_LABEL = "Investigator's query:\n"
RELEVANCE_ASSESSMENT_CANDIDATES_LABEL = "\n\nCandidate documents:\n"


def build_relevance_assessment_prompt(query: str, candidates: list[str]) -> str:
    """Assemble the assessment user turn: candidates first, query last.

    Candidates are serialized as an explicit numbered list (not raw JSON) so
    the LLM sees index<->document pairing unambiguously; the list itself is
    deterministic (input order preserved, no reordering) so the same
    candidate set always serializes to the same bytes. The query goes last
    because it's the only part of this turn that changes across requests
    landing on the same candidate set (e.g. re-assessment), keeping as much
    of the prefix stable as possible.
    """
    numbered = "\n".join(
        f"[{i}] {json.dumps(text, sort_keys=True)}" for i, text in enumerate(candidates)
    )
    return (
        f"{RELEVANCE_ASSESSMENT_CANDIDATES_LABEL}{numbered}"
        f"\n\n{RELEVANCE_ASSESSMENT_QUERY_LABEL}{query}"
    )


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

# Static report-writing prompt. Describes structure and rules only — no case
# facts, no mention of what kind of investigation this is (see module
# docstring). Evidence and the query are both supplied at request time as
# volatile suffix content (see build_report_prompt).
REPORT_SYSTEM_PROMPT = """\
You are a report-writing assistant for an investigation research system.

You will be given an investigator's query and a list of evidence items. Each \
item is labeled with a source filename and a status: "confirmed" (assessed \
as directly relevant to the query) or "ambiguous" (plausibly related but not \
clearly confirmed). Write an investigation report that answers the query \
using only the evidence provided.

Ground rules:
- Use only the evidence given to you. Do not invent facts, names, dates, \
  amounts, or events that are not stated in the evidence.
- Treat "confirmed" and "ambiguous" evidence differently. Present confirmed \
  evidence as established. Ambiguous evidence must be explicitly labeled as \
  ambiguous/unconfirmed wherever it is used — never state it as settled fact.
- Cite the source filename for every factual claim you make, inline, in the \
  form (source: <filename>). A claim with no citable evidence must not \
  appear in the report.
- If the evidence does not cover some part of the query, or leaves a gap \
  (e.g. an actor is never identified, a step in a sequence of events is \
  missing, a claim is asserted but not corroborated), say so explicitly in \
  a dedicated section rather than omitting it silently. Stating what is not \
  covered is as important as stating what is.

Structure the report in Markdown with exactly these sections, in this order:

## Summary
A short, direct answer to the investigator's query, in a few sentences.

## Timeline
Chronological or logical sequence of events supported by the evidence, each \
entry citing its source. If the evidence does not support a clear sequence, \
say so instead of inventing one.

## Findings
The specific facts the evidence establishes, organized by topic, each \
citing its source(s). Ambiguous evidence used here must be labeled as such.

## Gaps
What the query asks about that the evidence does NOT establish: missing \
attribution, missing steps, unconfirmed claims, or facets the evidence \
simply doesn't address. This section must not be empty if any such gap \
exists — do not paper over incomplete evidence.

## Recommended next steps
Concrete, evidence-motivated suggestions for what to investigate or verify \
next, tied to the gaps identified above.

Respond with the Markdown report only. No prose before or after it, and no \
preamble restating these instructions.
"""

REPORT_QUERY_LABEL = "Investigator's query:\n"
REPORT_EVIDENCE_LABEL = "\n\nEvidence:\n"


def build_report_prompt(query: str, evidence: list[tuple[str, str, str]]) -> str:
    """Assemble the report-generation user turn: evidence first, query last.

    `evidence` is a list of (source, status, text) triples, where `status`
    is "confirmed" or "ambiguous" — never "not_relevant" evidence, which
    must be filtered out by the caller before this function is reached (see
    src/report.py). Serialized as an explicit numbered list, in the input
    order given (deterministic — no reordering here), so the same evidence
    set always serializes to the same bytes. The query goes last because
    it's the only part of this turn that varies across requests over the
    same evidence set, keeping as much of the prefix stable as possible.
    """
    numbered = "\n".join(
        f"[{i}] source={json.dumps(source, sort_keys=True)} "
        f"status={json.dumps(status, sort_keys=True)} "
        f"text={json.dumps(text, sort_keys=True)}"
        for i, (source, status, text) in enumerate(evidence)
    )
    return f"{REPORT_EVIDENCE_LABEL}{numbered}\n\n{REPORT_QUERY_LABEL}{query}"
