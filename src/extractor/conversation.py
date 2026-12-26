from __future__ import annotations

import json
import logging

from .agent import get_extractor
from .schemas import ConversationState, ExtractedProfile, Turn, merge_profiles

log = logging.getLogger(__name__)


class Conversation:
    """Multi-turn extraction with accumulated memory.

    Each turn is extracted against the whole conversation, then merged into the
    running profile. Merging is what makes "actually, remote is fine" update a
    constraint instead of appending a contradicting one.
    """

    def __init__(self, extractor=None, settings=None) -> None:
        if extractor is None:
            if settings is None:
                from .config import Settings

                settings = Settings()
            extractor = get_extractor(settings)
        self.extractor = extractor
        self.state = ConversationState()
        self.usage_total = {"input_tokens": 0, "output_tokens": 0, "requests": 0, "retries": 0}

    @property
    def profile(self) -> ExtractedProfile:
        return self.state.profile

    def say(self, message: str) -> ExtractedProfile:
        self.state.turns.append(Turn(role="user", content=message))
        before = dict(self.extractor.usage)
        profile, _ = self.extractor.extract(self.state)
        self.state.profile = merge_profiles(profile, self.state.profile)
        # The extractor reports cumulative usage; accumulate only the delta so a
        # multi-turn session is not double-counted.
        after = self.extractor.usage
        for key in self.usage_total:
            self.usage_total[key] += after.get(key, 0) - before.get(key, 0)
        self.state.turns.append(
            Turn(role="assistant", content=json.dumps(profile.model_dump(), ensure_ascii=False))
        )
        log.info("turn extracted: %d constraints total", len(self.state.profile.constraints))
        return self.state.profile

    def reset(self) -> None:
        self.state = ConversationState()
