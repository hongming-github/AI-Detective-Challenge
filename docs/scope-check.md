# Scope check: making silent reinterpretation visible

Phase 6d. Fixes the defect recorded in README under *"Known limitation:
domain-ambiguous queries"* — the only known issue in this project with a direct
user impact rather than a methodological one.

---

## The defect

Reproduced against the live system before any code was written:

| Query | Relevant documents |
|---|---|
| *"What was the attack strategy?"* | 4 |
| *"The expanded search strategy that actually ran."* | 4 |

Identical results. The first is a real investigative question. The second is a
sentence *about this software* — but *search*, *strategy*, *ran*, *executed*
belong to both ordinary software vocabulary and ordinary investigation
vocabulary. The model resolves the ambiguity toward the only domain it can see,
reads it as *"what search/strategy did the attacker actually run?"*, and answers
**that** at high confidence.

Under that reading the verdicts are defensible. The reasoning text even shows the
substitution happening — it closes with *"…which directly relates to the query
about the theft"*, attributing to the query a subject the query never mentioned.

**The defect is the missing signal, not the verdicts.** The system never says it
reinterpreted anything. An investigator sees a confident, well-cited answer to a
question they did not ask.

---

## The fix

`src/scope.py`: one LLM call, before expansion, that classifies the **form** of
the submitted text — question, statement, or unintelligible — and reports whether
answering requires reading it as a different question than its words express.

Three design decisions carry the weight:

**1. It warns; it never gates.** Retrieval and assessment run identically
regardless of what it concludes. README's own analysis of this defect explains
why: instructing the assessor to reject anything needing reinterpretation trades
a rare false positive for false *negatives* on legitimately terse questions
(*"Who is responsible?"* is terse and real), and for an investigator a missed
document is the worse error. So the output is an advisory rendered above the
results, not a filter.

**2. It runs before expansion.** That is the last moment the user's original
wording still exists. Expansion rewrites the query into domain-shaped
sub-queries; by the time any later stage sees it, the ambiguity has already been
resolved and the evidence of reinterpretation is gone.

**3. It asks about form, not answerability.** Answerability is what retrieval and
assessment already decide, with the documents in hand — this stage has none.
Grammatical form is the one thing it can judge that no later stage can, precisely
because every later stage has already assumed the input was a question.

It **fails open**: any malformed response, unrecognized classification, or LLM
error yields no advisory, leaving behavior identical to before this module
existed. This is the opposite of `src/agentic.py`'s fail-closed parser, and
deliberately so — a warning users learn to ignore costs more than a missed one.

---

## Measured result

### It separates the two previously-identical queries

```
QUERY: 'What was the attack strategy?'
  relevant documents: 4   (unchanged by the check)
  advisory: (none — shown as a normal question)

QUERY: 'The expanded search strategy that actually ran.'
  relevant documents: 4   (unchanged by the check)
  advisory: This input reads as a statement rather than a question. It was
            searched as though it were asking about its subject matter.
```

Same four documents in both cases — the check changed nothing about retrieval,
exactly as designed. What changed is that the user can now tell the two apart.

### Zero false alarms on the real eval set

The metric that matters most: a warning that fires on legitimate questions is
worse than no warning at all. All 8 hand-labeled eval queries:

```
ok [question] How did the hacker gain access?
ok [question] How were the stolen funds laundered?
ok [question] Was the malware campaign related to the theft?
ok [question] Who is responsible?                                    <- terse, still fine
ok [question] Was there any suspicious activity before the breach?
ok [question] Was a ransom demand made in connection with this incident?
ok [question] Was a decentralized mixer used to move the funds?
ok [question] Were there any prior security incidents ... unrelated to this theft?

false alarms: 0/8
```

*"Who is responsible?"* is the important row. It is exactly the terse,
thin-evidence question that a naive over-strict check would flag, and it passes
clean.

### Suspect input

| Input | Classified | Warns |
|---|---|---|
| *"The expanded search strategy that actually ran."* | statement | yes |
| *"The system retrieves documents and assesses them."* | statement | yes |
| *"asdfghjkl"* | unintelligible | yes |
| *"What is the best recipe for banana bread?"* | question | **no** |

The banana-bread row is correct behavior, not a miss. It *is* a well-formed
question — it is simply about something the corpus does not cover, which
retrieval and assessment already handle correctly by returning zero documents
(README's own table records this). Warning there would duplicate a working
mechanism and dilute the signal.

### Stability

A flickering warning is worse than none. Five trials per query:

```
STABLE ['statement','statement','statement','statement','statement']        'The expanded search strategy that actually ran.'
STABLE ['question','question','question','question','question']             'Who is responsible?'
STABLE ['question','question','question','question','question']             'What was the attack strategy?'
STABLE ['unintelligible' × 5]                                               'asdfghjkl'
```

No flicker on any boundary case — notably better than the `prior_incidents`
instability found elsewhere in this project (`docs/agentic-evaluation.md`).

---

## Cost

One extra LLM call per query, on a short prompt (~350 tokens of static system
prompt plus the query). The advisory path adds no retrieval and no assessment
work.

Unlike the agentic retry — measured inert at three retrieval depths and left out
of `app.py` — **this stage is wired into the product**, because it fixes a defect
that reproduces on demand and its cost is bounded and constant.

---

## A note on what this is

This is the one place the agentic idea earned its keep in this project. It is a
routing decision made by an LLM before the fixed pipeline runs — the "scope check
before expansion" that README proposed as the better fix, and the minimal form of
the pre-retrieval routing step that agentic RAG frameworks generalize.

The difference from what was rejected in `docs/agentic-evaluation.md` is that
this one was justified by a reproducible defect first, and its cost is one call
rather than an unbounded loop. Same technique, different evidence.

---

## Verification

- Defect reproduced pre-fix and separation confirmed post-fix against the live
  OpenAI API and Qdrant (transcripts above, unedited except stripped log lines).
- False-alarm rate measured over all 8 hand-labeled eval queries: **0/8**.
- Stability: 5 trials × 4 boundary queries, no flicker.
- `uv run pytest tests/ -q` — **102 passed** (86 prior + 16 new in
  `tests/test_scope.py`), no API key or Qdrant needed.
- `uv run ruff check src/ eval/ tests/ app.py` — clean.
- Case-neutrality: `grep -riE "tornado|solana|phishing|5 million|ransom|crypto"
  src/ app.py` → empty, including `SCOPE_CHECK_SYSTEM_PROMPT`.
- One real bug was caught by the offline tests: `"[]"` is valid JSON but not an
  object, so `.get()` raised instead of failing open. Fixed with an
  `isinstance(data, dict)` guard.

### Limitations

- Measured on 12 inputs total (8 eval queries + 4 probes). That is enough to show
  0/8 false alarms on the labeled set, not enough to characterize behavior across
  the space of domain-ambiguous phrasings.
- The classifier sees only the query. A statement that happens to be phrased as a
  question (*"Did the system retrieve eight documents?"*) would pass as a
  question, since form is all this stage judges.
- The advisory text is fixed per classification rather than generated, so it
  cannot explain *why* a particular input read as a statement beyond echoing the
  model's assumed reading.
