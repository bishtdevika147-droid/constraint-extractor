from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .conversation import Conversation
from .schemas import ExtractedProfile, Turn

app = FastAPI(
    title="constraint-extractor",
    version="0.1.0",
    description="Turns free-text job requirements into a validated structured profile.",
)

_sessions: dict[str, Conversation] = {}
_settings = Settings()


class SayRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=4000)


class SayResponse(BaseModel):
    profile: ExtractedProfile
    usage: dict[str, int]


class SessionSnapshot(BaseModel):
    turns: list[Turn]
    profile: ExtractedProfile


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "backend": "llm" if _settings.api_key else "rules"}


@app.post("/say", response_model=SayResponse)
def say(req: SayRequest) -> SayResponse:
    conv = _sessions.get(req.session_id)
    if conv is None:
        conv = Conversation(settings=_settings)
        _sessions[req.session_id] = conv
    try:
        profile = conv.say(req.message)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return SayResponse(profile=profile, usage=conv.usage_total)


@app.get("/session/{session_id}", response_model=SessionSnapshot)
def snapshot(session_id: str) -> SessionSnapshot:
    conv = _sessions.get(session_id)
    if conv is None:
        raise HTTPException(status_code=404, detail="unknown session")
    return SessionSnapshot(turns=conv.state.turns, profile=conv.state.profile)


@app.delete("/session/{session_id}")
def reset(session_id: str) -> dict[str, bool]:
    conv = _sessions.pop(session_id, None)
    return {"deleted": conv is not None}
