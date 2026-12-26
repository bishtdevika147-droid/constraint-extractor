# constraint-extractor

Turns free-text job requirements into a validated structured profile, across
multiple turns, with memory that accumulates instead of overwriting.

This is the "conversation that learns what a person wants" piece: `"I'm a third
year student in Gurgaon, I want LLM agent work, I would never take a sales
role"` becomes a typed object the ranker can consume.

## Results (measured)

`python -m extractor eval --rules` on a hand-labelled set of 10 messages:

| Field | Accuracy |
|---|---|
| `require_locations` | 100% |
| `seniority` | 100% |
| `wants_contains` | 100% |
| `years` | 100% |
| `skills_any` | 87.5% |
| `avoid_contains` | **77.8%** |
| **overall (field-level)** | **91.2%** |
| **exact-case** | **80%** |

Multi-turn memory checks: 5/5 pass (retains first-turn constraints, adds
second-turn entities, no duplicates, grows monotonically).

The 77.8% on `avoid_contains` is the honest weak spot: free-phrasing "never
take" statements is where regex loses to an LLM. That is exactly why the
LLM path exists, and the rule baseline is kept as the offline reference so the
gap is measurable rather than asserted.

## Why this is not just a wrapper around one API call

The interesting parts are the failure semantics:

1. **No silent fallback.** The ranking project degrades to a deterministic
   ranker when the model misbehaves. This one does not: an invalid extraction
   would look like a successful empty profile, which is worse than an error. It
   raises `ExtractionError` after a retry budget, and that behaviour is tested.
2. **Retry is corrective.** The retry re-sends the conversation plus the
   validation error, so the model gets a chance to repair rather than resample.
3. **Merge, not replace.** Constraints are keyed by `(kind, polarity, value)`.
   Re-stating a constraint doesn't duplicate it, and an opposite-polarity
   statement is a separate slot rather than an overwrite. The `source_span` on
   every constraint keeps the audit trail from value back to the user's words.
4. **Two backends, one interface.** `RuleExtractor` (offline, deterministic) and
   `RetryingExtractor` (Claude, tool-use). Same `extract()` signature, so the
   eval can score either against the same labels.

## Architecture

```
free text (turn N)
      |
      v
ConversationState (all turns so far)
      |
      v
[RuleExtractor | Claude tool-use]  -> raw ExtractedProfile
      |
      v
Pydantic validation (types, ranges, lengths, enums)
      |
      v
merge_profiles(new, accumulated)   -> dedupe by (kind, polarity, value)
      |
      v
final profile: wants, skills, seniority, locations_ok, must_avoid
```

Output shape consumed by the matcher:

```json
{
  "wants": "build LLM agents with tool use",
  "skills": ["Python", "RAG"],
  "seniority": "intern",
  "constraints": [
    {"kind": "location", "value": "Gurugram", "polarity": "require", "source_span": "gurgaon"},
    {"kind": "other", "value": "sales", "polarity": "avoid", "source_span": "never take a sales role"}
  ]
}
```

## Quickstart

```bash
python -m venv .venv && .venv/Scripts/activate
pip install -e ".[dev]"

python -m extractor extract "Third year in Gurgaon, I want LLM work, never a sales role"
python -m extractor repl                 # interactive multi-turn
python -m extractor eval --rules         # offline baseline scores
python -m extractor serve                # FastAPI on :8001
python -m pytest                         # 22 tests
```

With Claude:
```bash
export ANTHROPIC_API_KEY=sk-...
python -m extractor extract "..."        # uses the LLM path automatically
python -m extractor eval                 # scores the LLM path against the same gold set
```

## API

```
GET    /health
POST   /say              {session_id, message} -> {profile, usage}
GET    /session/{id}     -> {turns, profile}
DELETE /session/{id}
```

## Tests

22 tests. The ones worth reading:

- `test_no_silent_fallback_to_empty_profile` — asserts a failure is loud.
- `test_merge_keeps_opposite_polarity_as_separate_slot` — the subtle merge rule.
- `test_invalid_then_valid_retries_once` — corrective retry, not blind resample.
- `test_multi_turn_accumulates_memory` — the actual product behaviour.

## What I would do next

1. Grow the labelled set past 100 messages and report per-field confidence
   intervals; 10 cases is enough to build, not enough to claim.
2. Add a contradiction detector: refuse to hold both "require Pune" and
   "avoid Pune", and ask the user which one they meant.
3. Compare the rule baseline against the LLM path per field and route each field
   to whichever is cheaper and more accurate — regex for locations, LLM for
   "never take" phrasing.
