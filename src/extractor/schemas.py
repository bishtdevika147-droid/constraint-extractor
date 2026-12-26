from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Seniority = Literal["intern", "junior", "mid", "senior"]
ConstraintKind = Literal["location", "salary", "seniority", "employment", "domain", "other"]


class Constraint(BaseModel):
    kind: ConstraintKind
    value: str = Field(min_length=1, max_length=120)
    polarity: Literal["require", "avoid"] = "require"
    source_span: str = Field(
        default="",
        description="The substring of the user's message this constraint came from.",
    )

    @field_validator("value")
    @classmethod
    def _strip(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("constraint value must not be blank")
        return cleaned


class ExtractedProfile(BaseModel):
    """The structured object the agent must produce from free text."""

    headline: str = Field(default="", max_length=160)
    wants: str = Field(default="", max_length=600)
    skills: list[str] = Field(default_factory=list, max_length=40)
    years_experience: float = Field(default=0.0, ge=0, le=60)
    seniority: Seniority = "intern"
    constraints: list[Constraint] = Field(default_factory=list, max_length=30)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("skills")
    @classmethod
    def _dedupe_skills(cls, v: list[str]) -> list[str]:
        seen: dict[str, str] = {}
        for skill in v:
            cleaned = skill.strip()
            if cleaned:
                seen.setdefault(cleaned.lower(), cleaned)
        return list(seen.values())

    @property
    def locations_ok(self) -> list[str]:
        return [c.value for c in self.constraints if c.kind == "location" and c.polarity == "require"]

    @property
    def must_avoid(self) -> list[str]:
        return [c.value for c in self.constraints if c.polarity == "avoid"]


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ConversationState(BaseModel):
    """Memory across turns: constraints accumulate, later turns override earlier ones
    for the same (kind, polarity) slot."""

    profile: ExtractedProfile = Field(default_factory=ExtractedProfile)
    turns: list[Turn] = Field(default_factory=list)

    def merged(self) -> ExtractedProfile:
        return merge_profiles(self.profile)


def merge_profiles(new: ExtractedProfile, old: ExtractedProfile | None = None) -> ExtractedProfile:
    """Union constraints, replace scalar fields when the new value is non-empty.

    Constraints are keyed by (kind, polarity, lowercased value) so re-stating a
    constraint does not duplicate it, while an opposite-polarity statement
    ("I actually do want Bengaluru") is kept as a distinct slot.
    """
    if old is None:
        return new
    merged_constraints: dict[tuple[str, str, str], Constraint] = {}
    for constraint in [*old.constraints, *new.constraints]:
        key = (constraint.kind, constraint.polarity, constraint.value.lower())
        merged_constraints[key] = constraint
    return ExtractedProfile(
        headline=new.headline or old.headline,
        wants=new.wants or old.wants,
        skills=new.skills or old.skills,
        years_experience=new.years_experience if new.years_experience != 0.0 else old.years_experience,
        seniority=new.seniority if new.seniority != "intern" else old.seniority,
        constraints=list(merged_constraints.values()),
        confidence=max(new.confidence, old.confidence),
    )
