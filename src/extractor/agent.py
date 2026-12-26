from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable

import httpx
from pydantic import ValidationError

from .schemas import ConversationState, ExtractedProfile

log = logging.getLogger(__name__)

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

SYSTEM_PROMPT = """You convert a person's words about the job they want into a structured profile.

Rules:
- Extract only what they actually said or unambiguously implied. Never invent a skill.
- Set confidence below 1.0 when the statement is vague; below 0.5 when you had to infer.
- "I would never take X" / "no X" / "anything but X" => a constraint with polarity "avoid".
- "I want X" / "must be X" / "only X" => a constraint with polarity "require".
- seniority: infer from their year of study or explicit statement; default to "intern".
- wants: a compact restatement of the goal, in their voice, under 60 words.
- Fill source_span with the exact substring you based a constraint on.

Call submit_profile exactly once. Do not reply in prose."""

TOOL_SCHEMA = {
    "name": "submit_profile",
    "description": "Submit the structured candidate profile extracted from the message.",
    "input_schema": {
        "type": "object",
        "properties": {
            "headline": {"type": "string", "maxLength": 160},
            "wants": {"type": "string", "maxLength": 600},
            "skills": {"type": "array", "items": {"type": "string"}, "maxItems": 40},
            "years_experience": {"type": "number", "minimum": 0, "maximum": 60},
            "seniority": {"type": "string", "enum": ["intern", "junior", "mid", "senior"]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "constraints": {
                "type": "array",
                "maxItems": 30,
                "items": {
                    "type": "object",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "enum": ["location", "salary", "seniority", "employment", "domain", "other"],
                        },
                        "value": {"type": "string", "maxLength": 120},
                        "polarity": {"type": "string", "enum": ["require", "avoid"]},
                        "source_span": {"type": "string", "maxLength": 200},
                    },
                    "required": ["kind", "value", "polarity"],
                },
            },
        },
        "required": ["headline", "wants", "skills", "seniority", "confidence", "constraints"],
    },
}


class ExtractionError(RuntimeError):
    """Raised when the profile cannot be produced within the retry budget."""


class RetryingExtractor:
    """LLM extractor with schema validation, idempotent retry and a hard failure mode.

    The retry re-sends the same conversation plus a description of what was wrong.
    Unlike the ranking project, this one has no safe fallback: silently returning
    a half-empty profile would look like a successful extraction. It raises
    ExtractionError instead, and the caller decides what to do.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "claude-sonnet-4-5",
        max_retries: int = 2,
        timeout: float = 45.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("RetryingExtractor requires an API key")
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries
        self._client = client or httpx.Client(timeout=timeout)
        self._usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0, "retries": 0}

    @property
    def usage(self) -> dict[str, int]:
        return dict(self._usage)

    def _payload(self, state: ConversationState, nudge: str = "") -> dict:
        messages = [{"role": t.role, "content": t.content} for t in state.turns]
        if nudge:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous submission was rejected by schema validation: {nudge}. "
                        "Call submit_profile again with a valid object."
                    ),
                }
            )
        return {
            "model": self.model,
            "max_tokens": 2048,
            "temperature": 0,
            "system": SYSTEM_PROMPT,
            "tools": [TOOL_SCHEMA],
            "tool_choice": {"type": "tool", "name": "submit_profile"},
            "messages": messages,
        }

    def _call(self, state: ConversationState, nudge: str = "") -> ExtractedProfile:
        resp = self._client.post(
            ANTHROPIC_URL,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": ANTHROPIC_VERSION,
                "content-type": "application/json",
            },
            json=self._payload(state, nudge),
        )
        resp.raise_for_status()
        body = resp.json()
        self._usage["requests"] += 1
        self._usage["input_tokens"] += int(body.get("usage", {}).get("input_tokens", 0))
        self._usage["output_tokens"] += int(body.get("usage", {}).get("output_tokens", 0))

        tool_input = next(
            (
                block.get("input")
                for block in body.get("content", [])
                if block.get("type") == "tool_use" and block.get("name") == "submit_profile"
            ),
            None,
        )
        if tool_input is None:
            raise ValueError("model did not call submit_profile")
        return ExtractedProfile.model_validate(tool_input)

    def extract(self, state: ConversationState) -> tuple[ExtractedProfile, dict[str, int]]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                profile = self._call(state)
                if attempt:
                    self._usage["retries"] += attempt
                return profile, self.usage
            except (httpx.HTTPError, ValidationError, ValueError) as exc:
                last_error = exc
                log.warning("extract attempt %d/%d failed: %s", attempt + 1, self.max_retries + 1, exc)
        raise ExtractionError(f"could not extract a valid profile: {last_error}") from last_error


# --------------------------------------------------------------------------
# Offline rule-based extractor. Same interface, no network.
# This is the deterministic baseline the scores in the eval are reported against.
# --------------------------------------------------------------------------

_LOCATION_HINTS = [
    "bengaluru", "bangalore", "gurugram", "gurgaon", "hyderabad", "pune", "mumbai",
    "noida", "chennai", "delhi", "remote",
]

_AVOID_PATTERNS = [
    re.compile(r"(?:i would |i'd )?never (?:take|do|work)\s+(.+?)(?:[.,;]|$)", re.I),
    re.compile(r"anything but\s+(.+?)(?:[.,;]|$)", re.I),
    re.compile(r"no\s+(unpaid|sales|cold calling|night shift|bond)(.*?)(?:[.,;]|$)", re.I),
]

_REQUIRE_PATTERNS = [
    re.compile(r"(?:i want|i'd like|looking for|prefer)\s+(?:to\s+)?(?:work\s+(?:in|on)\s+)?(.+?)(?:[.,;]|$)", re.I),
    re.compile(r"must be\s+(.+?)(?:[.,;]|$)", re.I),
    re.compile(r"only\s+(.+?)(?:[.,;]|$)", re.I),
]

_SKILLS = [
    "python", "java", "c++", "javascript", "typescript", "sql", "react", "node",
    "fastapi", "django", "flask", "pytorch", "tensorflow", "scikit-learn", "numpy",
    "pandas", "opencv", "yolo", "docker", "kubernetes", "aws", "git", "figma",
    "postgresql", "mongodb", "rag", "llm", "prompt engineering", "function calling",
]

_STUDY_YEAR = {
    "first year": "intern", "1st year": "intern",
    "second year": "intern", "2nd year": "intern",
    "third year": "intern", "3rd year": "intern",
    "final year": "junior", "fourth year": "junior", "4th year": "junior",
}


class RuleExtractor:
    """Deterministic regex/keyword baseline. No API key, no network."""

    name = "rules"

    def __init__(self) -> None:
        self._usage = {"input_tokens": 0, "output_tokens": 0, "requests": 0, "retries": 0}

    @property
    def usage(self) -> dict[str, int]:
        return dict(self._usage)

    def extract(self, state: ConversationState) -> tuple[ExtractedProfile, dict[str, int]]:
        text = " ".join(t.content for t in state.turns if t.role == "user")
        low = text.lower()
        constraints = []

        for city in _LOCATION_HINTS:
            if city in low:
                canonical = {"bangalore": "Bengaluru", "gurgaon": "Gurugram"}.get(city, city.title())
                constraints.append(
                    {"kind": "location", "value": canonical, "polarity": "require", "source_span": city}
                )

        for pattern in _AVOID_PATTERNS:
            for match in pattern.finditer(text):
                phrase = (match.group(1) or "").strip(" .")
                if not phrase:
                    continue
                constraints.append(
                    {"kind": "other", "value": phrase[:120], "polarity": "avoid", "source_span": match.group(0).strip()}
                )

        wants = ""
        for pattern in _REQUIRE_PATTERNS:
            match = pattern.search(text)
            if match:
                wants = match.group(1).strip(" .")
                break

        skills = [s for s in _SKILLS if s in low]
        display = {"scikit-learn": "scikit-learn", "llm": "LLM", "rag": "RAG", "sql": "SQL"}
        skills = [display.get(s, s.title() if len(s) > 3 else s.upper()) for s in skills]

        seniority = next((v for k, v in _STUDY_YEAR.items() if k in low), "intern")
        years = 0.0
        year_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)", low)
        if year_match:
            years = float(year_match.group(1))

        profile = ExtractedProfile(
            headline=text.strip().split(".")[0][:160],
            wants=wants[:600],
            skills=skills,
            years_experience=years,
            seniority=seniority,
            constraints=constraints,
            confidence=0.55,
        )
        self._usage["requests"] += 1
        return profile, self.usage


def get_extractor(settings) -> RuleExtractor | RetryingExtractor:
    if settings.api_key:
        return RetryingExtractor(
            api_key=settings.api_key,
            model=settings.model,
            max_retries=settings.max_retries,
            timeout=settings.timeout,
        )
    return RuleExtractor()
