"""Streamlit UI: detective enters a query, sees ranked evidence + a report.

Thin client for now — imports src/ directly rather than calling an API,
because FastAPI is phase 7 (see docs/architecture.md). When that lands, the
two calls in run_query() become httpx calls to /query and /report; the
rendering below shouldn't need to change since it already works off the same
RetrievalResult/Report dataclasses those endpoints will return.

Two product requirements this file exists to satisfy (see
docs/retrieval-strategy.md "Ranking and confidence"):
  - every retrieved document shows a confidence score AND why it got its
    verdict (the assessment reasoning, not just a number)
  - demoted documents ("not_relevant") are shown too, with the reason they
    were excluded — the clearest evidence the system reads documents rather
    than just ranking them by similarity
"""

import logging

import streamlit as st
from llama_index.core import VectorStoreIndex
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.llms import LLM
from llama_index.core.schema import TextNode
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from src.config import SAMPLE_DIR, get_openai_api_key
from src.ingest import build_index, chunk_documents, load_documents
from src.report import Report, build_report_llm, generate_report
from src.scope import ScopeAssessment, check_scope
from src.retrieval import (
    VERDICT_BAND,
    Assessment,
    RetrievalResult,
    build_llm,
    build_retriever,
    retrieve_and_assess,
)

logger = logging.getLogger(__name__)

st.set_page_config(page_title="AI Detective", layout="wide")


# ---------------------------------------------------------------------------
# Cached construction — must not rebuild the index/BM25/LLM on every rerun.
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading corpus and connecting to Qdrant...")
def get_retriever_and_llms() -> tuple[BaseRetriever, LLM, LLM]:
    """Build the retriever and both LLM instances once per server process.

    Cached with st.cache_resource because rebuilding the BM25 index and
    reopening the Qdrant connection on every keystroke/rerun would be slow
    and pointless — this should happen once per server process, not once per
    query. Raises RuntimeError (missing/blank key) or a Qdrant connection
    error on failure; callers (main()) catch these and render an actionable
    message instead of a stack trace.
    """
    get_openai_api_key()  # raises RuntimeError with an actionable message if unset/blank
    docs = load_documents(SAMPLE_DIR)
    nodes: list[TextNode] = chunk_documents(docs)
    index: VectorStoreIndex = build_index(nodes)
    retriever = build_retriever(index, nodes)
    return retriever, build_llm(), build_report_llm()


def run_query(query: str) -> tuple[RetrievalResult, Report, ScopeAssessment]:
    """Run the full pipeline for one query.

    The scope check runs FIRST, before expansion rewrites the wording — that
    is the last moment the user's original phrasing still exists (see
    src/scope.py). It never gates or filters: retrieval and assessment run
    identically regardless of what it concludes, and its only effect is an
    advisory rendered above the results.
    """
    retriever, llm, report_llm = get_retriever_and_llms()

    with st.spinner("Checking query..."):
        scope = check_scope(query, llm)

    with st.spinner("Expanding query and retrieving evidence..."):
        result = retrieve_and_assess(query, retriever, llm)

    with st.spinner("Generating investigation report..."):
        report = generate_report(query, result.assessments, report_llm)

    return result, report, scope


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

VERDICT_STYLE = {
    "relevant": ("Evidence", "green"),
    "ambiguous": ("Ambiguous", "orange"),
    "not_relevant": ("Excluded", "red"),
}


def render_confidence_breakdown(assessment: Assessment) -> None:
    """Show the arithmetic behind final_confidence: inputs -> within_band -> band -> final.

    Collapsed under the card so the reasoning text stays the most prominent
    element (see render_assessment_card). Every number here is read off the
    real Assessment fields / VERDICT_BAND (imported from src.retrieval so the
    UI can't drift from the implementation) — nothing is invented or
    recomputed with a duplicated formula.
    """
    low, high = VERDICT_BAND.get(assessment.verdict, VERDICT_BAND["not_relevant"])
    within_band = assessment.within_band
    final = assessment.final_confidence

    st.markdown("Two inputs are fused, then capped by the verdict's band.")

    col1, col2 = st.columns(2)
    with col1:
        st.metric(
            "Retrieval rank score (normalized RRF)",
            f"{assessment.retrieval_rank_score:.2f}",
        )
        st.progress(assessment.retrieval_rank_score)
        st.caption(
            f"raw RRF: {assessment.retrieval_score:.3f} — RRF scores are ~1/(60+rank), so raw magnitude is tiny; normalized within this result set to span 0-1."
        )
    with col2:
        st.metric("Model confidence in its verdict", f"{assessment.llm_confidence:.2f}")
        st.progress(assessment.llm_confidence)
        st.caption(
            "How confident the model was after reading the document, not a retrieval signal."
        )

    st.markdown("**Step 1 — position within the band:**")
    st.markdown(
        f"`0.5 × {assessment.llm_confidence:.2f} (llm_conf) + 0.5 × "
        f"{assessment.retrieval_rank_score:.2f} (rrf_norm) = {within_band:.2f}`"
    )

    st.markdown("**Step 2 — the verdict's band:**")
    st.markdown(f"`{assessment.verdict} → [{low:.2f}, {high:.2f}]`")

    st.markdown("**Step 3 — final confidence:**")
    st.markdown(
        f"`position {within_band:.2f} within [{low:.2f}, {high:.2f}] → {final:.2f}`"
    )

    if assessment.verdict == "not_relevant" and within_band >= 0.5:
        st.caption(
            f"Retrieved well ({assessment.retrieval_rank_score:.2f}) and the model was "
            f"confident ({assessment.llm_confidence:.2f}), but the verdict caps this at "
            f"{high:.2f}. It cannot outrank real evidence."
        )


def render_assessment_card(assessment: Assessment) -> None:
    """One evidence/excluded card: filename, confidence bar, verdict, reasoning, snippet.

    Reasoning is rendered prominently, not tucked in an expander — it is the
    answer to "why was this document chosen (or rejected)", the thing
    requirement #5 asks the UI to show. The confidence breakdown lives in a
    collapsed expander below it for exactly that reason: supporting detail,
    not the headline.
    """
    source = assessment.node.metadata.get("source", assessment.node.node_id)
    label, color = VERDICT_STYLE.get(assessment.verdict, ("Unknown", "gray"))
    confidence = assessment.final_confidence

    st.markdown(f"**{source}** &nbsp; :{color}[{label}]")
    col1, col2 = st.columns([4, 1])
    with col1:
        st.progress(confidence)
    with col2:
        st.caption(f"confidence: {confidence:.2f}")

    st.markdown(f"*Why:* {assessment.reasoning}")

    with st.expander("How this score was calculated"):
        render_confidence_breakdown(assessment)

    with st.expander("Document snippet"):
        text = assessment.node.get_content()
        st.text(text[:800] + ("..." if len(text) > 800 else ""))

    st.divider()


def render_results(
    result: RetrievalResult, report: Report, scope: ScopeAssessment | None = None
) -> None:
    """Render sub-queries, evidence, excluded documents, and the report.

    The scope advisory renders FIRST and outside any expander. It exists
    because the results below may answer a subtly different question than the
    one submitted (see src/scope.py), and a caveat the user has to open a
    panel to find does not fix that. `scope` is optional so a caller that
    never ran the check renders exactly as before.
    """
    if scope is not None and scope.is_advisory:
        st.info(f"**How your input was read** — {scope.advisory}")

    if result.expansion_failed or result.assessment_failed:
        stages = []
        if result.expansion_failed:
            stages.append("query expansion")
        if result.assessment_failed:
            stages.append("relevance assessment")
        st.warning(
            f"Pipeline degraded: {', '.join(stages)} did not run successfully. "
            "Results below are from a fallback path, not full multi-step retrieval."
        )
    if report.generation_failed:
        st.warning("Report generation did not return usable output; see below.")

    with st.sidebar:
        st.subheader("Sub-queries")
        st.caption("The expanded search strategy that actually ran.")
        for sq in result.sub_queries:
            st.markdown(f"- {sq}")

    ranked = sorted(result.assessments, key=lambda a: a.final_confidence, reverse=True)
    evidence = [a for a in ranked if a.verdict in ("relevant", "ambiguous")]
    excluded = [a for a in ranked if a.verdict == "not_relevant"]

    st.header("Evidence")
    if not evidence:
        # An empty evidence list is a finding, not a null result: every candidate
        # was read and rejected. For a question whose true answer is "no", the
        # answer lives in the exclusion reasons below, so point the user at them
        # rather than reporting "nothing found" over a correct negative.
        st.info(
            f"**No supporting evidence found.** All {len(excluded)} retrieved "
            "candidates were read and rejected — see the reasons below. For a "
            "question whose answer is genuinely negative, that rejection *is* "
            "the finding."
        )
    for a in evidence:
        render_assessment_card(a)

    st.header(f"Retrieved but excluded ({len(excluded)})")
    st.caption(
        "These documents retrieved well enough to be candidates but were read "
        "and rejected — shown with the reason, not hidden."
    )
    for a in excluded:
        render_assessment_card(a)

    st.header("Investigation report")
    st.markdown(report.markdown)
    st.download_button(
        "Download report (Markdown)",
        data=report.markdown,
        file_name="investigation_report.md",
        mime="text/markdown",
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def main() -> None:
    st.title("AI Detective")
    st.caption(
        "Enter an investigation question. The system expands it into sub-queries, "
        "retrieves candidate evidence, reads each candidate to assess relevance, "
        "and writes a report from what it confirms."
    )

    query = st.text_input("Query", placeholder="e.g. How did the attacker gain access?")
    submitted = st.button("Investigate", type="primary")

    # Streamlit reruns this whole script on ANY widget interaction — including a
    # download click, which is not a form submit and leaves `submitted` False.
    # Rendering directly off `submitted` therefore wiped the results the moment
    # the user downloaded the report, and recovering them meant re-running the
    # pipeline (~15s of real API calls) to recompute what we already had. So the
    # results live in session_state: compute only on submit, render on every run.
    if submitted and query.strip():
        try:
            # run_query has its own per-stage spinners; don't nest another.
            result, report, scope = run_query(query.strip())
        except RuntimeError as e:
            # get_openai_api_key() raises RuntimeError with an actionable message.
            st.session_state.pop("results", None)
            st.error(str(e))
            return
        # ResponseHandlingException is what qdrant_client actually raises when the
        # server is unreachable — it wraps the underlying connection error rather
        # than surfacing a bare ConnectionError, so catching only the latter let a
        # stack trace through on the single most likely setup failure.
        except (
            ConnectionError,
            ResponseHandlingException,
            UnexpectedResponse,
        ) as e:
            st.session_state.pop("results", None)
            st.error(
                "Could not reach Qdrant. Is it running? "
                f"(expected at the configured QDRANT_URL)\n\nDetails: {e}"
            )
            return
        st.session_state["results"] = (result, report, scope)

    stored = st.session_state.get("results")
    if stored is None:
        return

    render_results(*stored)


main()
