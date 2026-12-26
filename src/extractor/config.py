from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


@dataclass(frozen=True)
class Settings:
    api_key: str | None = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY") or None)
    model: str = field(default_factory=lambda: _env("EXTRACTOR_MODEL", "claude-sonnet-4-5"))
    max_retries: int = field(default_factory=lambda: int(_env("EXTRACTOR_RETRIES", "2")))
    timeout: float = 45.0
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")

    @property
    def gold_path(self) -> Path:
        return self.data_dir / "gold.jsonl"

    @property
    def history_path(self) -> Path:
        return self.data_dir / "history.jsonl"
