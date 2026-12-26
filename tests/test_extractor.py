from __future__ import annotations

import httpx
import pytest

from extractor.agent import ExtractionError, RetryingExtractor, RuleExtractor
from extractor.conversation import Conversation
from extractor.schemas import (
    Constraint,
    ConversationState,
    ExtractedProfile,
    Turn,
    merge_profiles,
)


def profile_payload(**overrides) -> dict:
    base = {
        "headline": "student",
        "wants": "build llm agents",
        "skills": ["Python", "RAG"],
        "years_experience": 0.0,
        "seniority": "intern",
        "confidence": 0.9,
        "constraints": [
            {"kind": "location", "value": "Gurugram", "polarity": "require", "source_span": "gurgaon"},
            {"kind": "other", "value": "sales", "polarity": "avoid", "source_span": "sales"},
        ],
    }
    base.update(overrides)
    return base


def tool_body(payload: dict) -> dict:
    return {
        "content": [{"type": "tool_use", "name": "submit_profile", "input": payload}],
        "usage": {"input_tokens": 200, "output_tokens": 80},
    }


def client_returning(bodies: list[dict], status: int = 200) -> httpx.Client:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        idx = min(calls["n"], len(bodies) - 1)
        calls["n"] += 1
        return httpx.Response(status, json=bodies[idx])

    return httpx.Client(transport=httpx.MockTransport(handler))


def state_with(message: str) -> ConversationState:
    return ConversationState(turns=[Turn(role="user", content=message)])


# ---------------------------------------------------------------- schema/merge


def test_blank_constraint_value_is_rejected():
    with pytest.raises(Exception):
        Constraint(kind="location", value="   ")


def test_constraint_value_is_trimmed():
    c = Constraint(kind="location", value="  Pune  ")
    assert c.value == "Pune"


def test_skills_are_deduped_case_insensitively_first_wins():
    p = ExtractedProfile(skills=["Python", "python", "RAG", "rag "], seniority="intern")
    assert p.skills == ["Python", "RAG"]


def test_locations_and_avoids_are_split_by_polarity():
    p = ExtractedProfile.model_validate(profile_payload())
    assert p.locations_ok == ["Gurugram"]
    assert p.must_avoid == ["sales"]


def test_merge_unions_constraints_without_duplicates():
    old = ExtractedProfile.model_validate(profile_payload())
    new = ExtractedProfile(
        seniority="intern",
        constraints=[Constraint(kind="other", value="SALES", polarity="avoid")],
    )
    merged = merge_profiles(new, old)
    avoids = [c.value.lower() for c in merged.constraints if c.polarity == "avoid"]
    assert avoids.count("sales") == 1


def test_merge_keeps_opposite_polarity_as_separate_slot():
    old = ExtractedProfile(
        constraints=[Constraint(kind="location", value="Pune", polarity="avoid")]
    )
    new = ExtractedProfile(
        constraints=[Constraint(kind="location", value="Pune", polarity="require")]
    )
    merged = merge_profiles(new, old)
    assert len(merged.constraints) == 2


def test_merge_keeps_old_scalars_when_new_is_default():
    old = ExtractedProfile(headline="old", wants="old wants", seniority="junior", years_experience=2.0)
    new = ExtractedProfile(seniority="intern", years_experience=0.0)
    merged = merge_profiles(new, old)
    assert merged.headline == "old"
    assert merged.wants == "old wants"
    assert merged.seniority == "junior"
    assert merged.years_experience == 2.0


def test_merge_takes_new_scalars_when_present():
    old = ExtractedProfile(headline="old", seniority="intern")
    new = ExtractedProfile(headline="new", seniority="junior")
    merged = merge_profiles(new, old)
    assert merged.headline == "new"
    assert merged.seniority == "junior"


# ---------------------------------------------------------------- rule baseline


def test_rule_extractor_picks_up_location_skill_and_avoid():
    profile, _ = RuleExtractor().extract(
        state_with("Third year student in Gurgaon. I want LLM work with Python. Never take a sales role.")
    )
    assert "Gurugram" in profile.locations_ok
    assert any("python" == s.lower() for s in profile.skills)
    assert any("sales" in v.lower() for v in profile.must_avoid)
    assert profile.seniority == "intern"


def test_rule_extractor_maps_final_year_to_junior():
    profile, _ = RuleExtractor().extract(state_with("Final year student looking for data roles."))
    assert profile.seniority == "junior"


def test_rule_extractor_reads_years_of_experience():
    profile, _ = RuleExtractor().extract(state_with("I have 2 years of experience with React."))
    assert profile.years_experience == 2.0


def test_rule_extractor_avoid_patterns_variants():
    for message in [
        "I would never take a night shift.",
        "anything but an unpaid internship",
        "no bond please",
    ]:
        profile, _ = RuleExtractor().extract(state_with(message))
        assert profile.must_avoid, message


def test_rule_extractor_reports_usage():
    ex = RuleExtractor()
    ex.extract(state_with("python remote"))
    assert ex.usage["requests"] == 1


# ---------------------------------------------------------------- LLM path


def test_requires_api_key():
    with pytest.raises(ValueError):
        RetryingExtractor("")


def test_successful_extraction_and_usage():
    client = client_returning([tool_body(profile_payload())])
    ex = RetryingExtractor("sk-test", client=client)
    profile, usage = ex.extract(state_with("hi"))
    assert profile.seniority == "intern"
    assert "Python" in profile.skills
    assert usage["input_tokens"] == 200


def test_invalid_then_valid_retries_once():
    bad = tool_body({"seniority": "wizard"})
    good = tool_body(profile_payload())
    client = client_returning([bad, good])
    ex = RetryingExtractor("sk-test", client=client, max_retries=2)
    profile, usage = ex.extract(state_with("hi"))
    assert profile.wants == "build llm agents"
    assert usage["requests"] == 2
    assert usage["retries"] == 1


def test_missing_tool_call_raises_after_budget():
    body = {"content": [{"type": "text", "text": "prose instead"}], "usage": {"input_tokens": 5, "output_tokens": 5}}
    client = client_returning([body])
    ex = RetryingExtractor("sk-test", client=client, max_retries=1)
    with pytest.raises(ExtractionError):
        ex.extract(state_with("hi"))


def test_http_error_raises_after_budget():
    client = client_returning([{"error": "boom"}], status=500)
    ex = RetryingExtractor("sk-test", client=client, max_retries=1)
    with pytest.raises(ExtractionError):
        ex.extract(state_with("hi"))


def test_no_silent_fallback_to_empty_profile():
    """A failure must be loud: returning an empty profile would look like success."""
    body = {"content": [{"type": "text", "text": "nope"}], "usage": {"input_tokens": 1, "output_tokens": 1}}
    client = client_returning([body])
    ex = RetryingExtractor("sk-test", client=client, max_retries=0)
    with pytest.raises(ExtractionError):
        ex.extract(state_with("hi"))


# ---------------------------------------------------------------- conversation


def test_multi_turn_accumulates_memory():
    conv = Conversation(extractor=RuleExtractor())
    conv.say("Third year student in Pune. I want LLM work with Python. Never take a sales role.")
    first = conv.profile
    conv.say("Actually remote is fine too, and I know Docker.")
    second = conv.profile

    assert any("sales" in v.lower() for v in second.must_avoid)
    assert "Pune" in second.locations_ok
    assert "Remote" in second.locations_ok
    assert any(s.lower() == "docker" for s in second.skills)
    assert len(second.constraints) >= len(first.constraints)


def test_reset_clears_conversation():
    conv = Conversation(extractor=RuleExtractor())
    conv.say("Python remote")
    conv.reset()
    assert conv.state.turns == []
    assert conv.profile.constraints == []


def test_usage_accumulates_across_turns():
    conv = Conversation(extractor=RuleExtractor())
    conv.say("python")
    conv.say("react")
    assert conv.usage_total["requests"] == 2
