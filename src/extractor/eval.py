from __future__ import annotations

import json
from pathlib import Path

from .schemas import ExtractedProfile, merge_profiles

# Hand-labelled gold set. Each case is (message, expected profile subset).
# Kept as a module constant so the eval has no external dependency and the
# labels are reviewable in code review.
GOLD_CASES: list[dict] = [
    {
        "id": "g01",
        "message": "I'm a third year CSE student in Gurgaon. I want to build LLM agents. Skills: Python, RAG. I would never take a sales role.",
        "expect": {
            "seniority": "intern",
            "skills_any": ["Python", "RAG"],
            "require_locations": ["Gurugram"],
            "avoid_contains": ["sales"],
            "wants_contains": "llm",
        },
    },
    {
        "id": "g02",
        "message": "Looking for backend work with Postgres and Docker, remote is fine, anything but unpaid internships.",
        "expect": {
            "skills_any": ["PostgreSQL", "Docker"],
            "require_locations": ["Remote"],
            "avoid_contains": ["unpaid"],
        },
    },
    {
        "id": "g03",
        "message": "Final year student. I want data analyst roles in Bengaluru. No night shift.",
        "expect": {
            "seniority": "junior",
            "require_locations": ["Bengaluru"],
            "avoid_contains": ["night shift"],
            "wants_contains": "data",
        },
    },
    {
        "id": "g04",
        "message": "I want to work on computer vision with OpenCV and PyTorch. I have 1 year of project experience. No cold calling.",
        "expect": {
            "skills_any": ["OpenCV", "PyTorch"],
            "years": 1.0,
            "avoid_contains": ["cold calling"],
        },
    },
    {
        "id": "g05",
        "message": "Second year, interested in frontend. React and TypeScript. Must be in Pune.",
        "expect": {
            "skills_any": ["React", "TypeScript"],
            "require_locations": ["Pune"],
            "seniority": "intern",
        },
    },
    {
        "id": "g06",
        "message": "I want QA automation work with Selenium and Pytest. Remote only. Never anything unpaid.",
        "expect": {
            "skills_any": ["Selenium", "Pytest"],
            "require_locations": ["Remote"],
            "avoid_contains": ["unpaid"],
        },
    },
    {
        "id": "g07",
        "message": "Final year design student, I want UX roles in Mumbai using Figma. No telecalling.",
        "expect": {
            "seniority": "junior",
            "skills_any": ["Figma"],
            "require_locations": ["Mumbai"],
            "avoid_contains": ["telecalling"],
        },
    },
    {
        "id": "g08",
        "message": "Third year, I'd like to do ML engineering with scikit-learn and Pandas. No bond.",
        "expect": {
            "skills_any": ["scikit-learn", "Pandas"],
            "avoid_contains": ["bond"],
            "seniority": "intern",
        },
    },
    {
        "id": "g09",
        "message": "I want to build LLM-powered agents with tool use and retrieval, and evaluate output quality. Gurugram or remote. I would never take a sales role.",
        "expect": {
            "require_locations": ["Gurugram", "Remote"],
            "avoid_contains": ["sales"],
            "wants_contains": "llm",
        },
    },
    {
        "id": "g10",
        "message": "Looking for a security internship in Hyderabad. Python is my strongest language. Anything but night shift.",
        "expect": {
            "require_locations": ["Hyderabad"],
            "skills_any": ["Python"],
            "avoid_contains": ["night shift"],
        },
    },
]


def _norm_set(values: list[str]) -> set[str]:
    return {v.strip().lower() for v in values}


def score_case(profile: ExtractedProfile, expect: dict) -> dict[str, bool | None]:
    """Per-field scoring. A field absent from the expectation is not scored."""
    results: dict[str, bool | None] = {}

    if "seniority" in expect:
        results["seniority"] = profile.seniority == expect["seniority"]

    if "skills_any" in expect:
        have = _norm_set(profile.skills)
        results["skills_any"] = any(s.lower() in have for s in expect["skills_any"])

    if "require_locations" in expect:
        have = _norm_set(profile.locations_ok)
        results["require_locations"] = any(loc.lower() in have for loc in expect["require_locations"])

    if "avoid_contains" in expect:
        avoided = _norm_set(profile.must_avoid)
        results["avoid_contains"] = any(
            any(needle in value for value in avoided) for needle in _norm_set(expect["avoid_contains"])
        )

    if "wants_contains" in expect:
        results["wants_contains"] = expect["wants_contains"].lower() in profile.wants.lower()

    if "years" in expect:
        results["years"] = abs(profile.years_experience - float(expect["years"])) < 1e-6

    return results


def evaluate(extractor_factory, cases: list[dict] | None = None) -> dict:
    from .conversation import Conversation

    cases = cases or GOLD_CASES
    per_field: dict[str, list[bool]] = {}
    per_case: list[dict] = []
    usage_total = {"input_tokens": 0, "output_tokens": 0, "requests": 0, "retries": 0}

    for case in cases:
        conv = Conversation(extractor=extractor_factory())
        profile = conv.say(case["message"])
        scored = score_case(profile, case["expect"])
        for field, ok in scored.items():
            if ok is not None:
                per_field.setdefault(field, []).append(bool(ok))
        for key in usage_total:
            usage_total[key] += conv.usage_total.get(key, 0)
        per_case.append(
            {
                "id": case["id"],
                "fields": scored,
                "passed": all(v for v in scored.values() if v is not None),
                "profile": profile.model_dump(),
            }
        )

    field_scores = {
        field: round(sum(vals) / len(vals), 3) for field, vals in sorted(per_field.items())
    }
    all_fields = [v for vals in per_field.values() for v in vals]
    return {
        "cases": len(cases),
        "field_accuracy": field_scores,
        "overall_field_accuracy": round(sum(all_fields) / len(all_fields), 3) if all_fields else 0.0,
        "exact_case_accuracy": round(sum(1 for c in per_case if c["passed"]) / len(per_case), 3),
        "usage": usage_total,
        "per_case": per_case,
    }


def evaluate_multi_turn(extractor_factory) -> dict:
    """Memory test: a second turn must update the accumulated profile, not replace it."""
    from .conversation import Conversation

    conv = Conversation(extractor=extractor_factory())
    conv.say("Third year CSE student. I want LLM agent work. I would never take a sales role.")
    after_first = conv.profile.model_dump()
    conv.say("Actually remote is fine too, and I know Docker and FastAPI.")
    after_second = conv.profile.model_dump()

    def _has(profile: dict, value: str, key: str) -> bool:
        return any(value.lower() in str(item).lower() for item in profile[key])

    checks = {
        "retains_first_turn_constraint": _has(after_second, "sales", "constraints"),
        "adds_second_turn_location": _has(after_second, "remote", "constraints"),
        "adds_second_turn_skill": _has(after_second, "docker", "skills"),
        "does_not_duplicate_constraints": len(after_second["constraints"])
        == len({(c["kind"], c["polarity"], c["value"].lower()) for c in after_second["constraints"]}),
        "constraint_count_grows": len(after_second["constraints"]) > len(after_first["constraints"]),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "first_turn": after_first,
        "second_turn": after_second,
    }


def write_gold(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for case in GOLD_CASES:
            fh.write(json.dumps(case) + "\n")
    return len(GOLD_CASES)
