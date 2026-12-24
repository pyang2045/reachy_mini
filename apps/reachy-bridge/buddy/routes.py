"""Buddy service and FastAPI routes."""

import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import APIRouter
from pydantic import BaseModel

from .react import (
    generate_reaction,
    hatch_persona,
    is_transcript,
    read_transcript_tail,
    transcripts_root,
)
from .state import BUDDY_PATH, Persona, load_persona, save_persona, set_muted
from .tracker import BUDDY_TUNING, BuddyGovernor, SessionTracker, Signal

logger = logging.getLogger(__name__)


class MuteRequest(BaseModel):
    """Request to mute or unmute the buddy."""

    muted: bool


class BuddyService:
    """Owns persona, per-session trackers, and the global governor."""

    def __init__(
        self,
        enqueue: Callable[[str, str], None],
        robot_busy: Callable[[], bool],
        client_factory: Callable[[], Any],
        clock: Callable[[], float] = time.monotonic,
        rand: Callable[[], float] = random.random,
        persona_path: Path = BUDDY_PATH,
    ) -> None:
        """Wire the service to its injected dependencies."""
        self._enqueue = enqueue
        self._robot_busy = robot_busy
        self._client_factory = client_factory
        self._clock = clock
        self._rand = rand
        self._persona_path = persona_path
        self._client: Optional[Any] = None
        self._trackers: dict[str, SessionTracker] = {}
        self._governor = BuddyGovernor(clock=clock)

    def _get_client(self) -> Optional[Any]:
        if self._client is None:
            try:
                self._client = self._client_factory()
            except Exception as e:
                logger.warning(f"[buddy] no Gemini client: {e}")
                return None
        return self._client

    def _tracker(self, session_id: str) -> SessionTracker:
        self._evict_stale()
        if session_id not in self._trackers:
            self._trackers[session_id] = SessionTracker(
                session_id, clock=self._clock, rand=self._rand
            )
        return self._trackers[session_id]

    def _evict_stale(self) -> None:
        cutoff = self._clock() - BUDDY_TUNING["session_idle_evict_seconds"]
        for sid in [s for s, t in list(self._trackers.items()) if t.last_seen < cutoff]:
            # pop, not del: routes run in a threadpool and may race here
            self._trackers.pop(sid, None)

    def handle_event(self, event: dict[str, Any]) -> str:
        """Fold an event in and react if both gates open."""
        persona = load_persona(self._persona_path)
        if persona is None:
            return "dormant"

        session_id = str(event.get("session_id", "unknown"))
        self._governor.note_session(session_id)

        signal = self._tracker(session_id).observe(event)
        if signal is None:
            return "ignored"

        if not self._governor.admit(
            muted=persona.muted, robot_busy=self._robot_busy()
        ):
            return "gated"

        project = None
        if self._governor.ambiguous():
            cwd = str(event.get("cwd", ""))
            project = os.path.basename(cwd.rstrip("/")) or None

        return self._react(
            persona, signal, str(event.get("transcript_path", "")), project
        )

    def _react(
        self,
        persona: Persona,
        signal: Signal,
        transcript_path: str,
        project: Optional[str],
    ) -> str:
        try:
            client = self._get_client()
            if client is None:
                return "gated"
            tail = ""
            if transcript_path:
                if is_transcript(transcript_path, transcripts_root()):
                    tail = read_transcript_tail(transcript_path)
                else:
                    logger.warning("[buddy] ignoring path outside the transcripts")
            result = generate_reaction(client, persona, signal, tail, project)
            if result is None:
                return "gated"
            line, mood = result
            self._enqueue(mood, line)
            logger.info(f"[buddy] {persona.name} ({signal.reason}): {line}")
            return "reacted"
        except Exception as e:
            logger.warning(f"[buddy] reaction failed: {e}")
            return "gated"
        finally:
            self._governor.release()

    def pet(self) -> str:
        """Force a reaction, bypassing cooldown and the notable-signal stage."""
        persona = load_persona(self._persona_path)
        if persona is None:
            return "dormant"
        if not self._governor.admit(
            muted=persona.muted, robot_busy=self._robot_busy(), force=True
        ):
            return "gated"
        return self._react(persona, Signal("pet"), "", None)

    def hatch(self) -> dict[str, Any]:
        """Generate a persona if none exists. Idempotent."""
        existing = load_persona(self._persona_path)
        if existing is not None:
            return {"status": "already_hatched", "name": existing.name}

        client = self._get_client()
        if client is None:
            return {"status": "error", "message": "Gemini client unavailable"}

        persona = hatch_persona(client)
        if persona is None:
            return {"status": "error", "message": "hatch generation failed"}

        save_persona(persona, self._persona_path)
        return {
            "status": "hatched",
            "name": persona.name,
            "personality": persona.personality,
        }

    def set_mute(self, muted: bool) -> dict[str, Any]:
        """Persist the mute flag on the persona."""
        persona = set_muted(muted, self._persona_path)
        if persona is None:
            return {"status": "dormant"}
        return {"status": "muted" if muted else "unmuted", "name": persona.name}

    def status(self) -> dict[str, Any]:
        """Report hatch state, mute state, and cooldown."""
        persona = load_persona(self._persona_path)
        return {
            "hatched": persona is not None,
            "name": persona.name if persona else None,
            "muted": persona.muted if persona else False,
            "active": persona is not None and not persona.muted,
            "cooldown_remaining": round(self._governor.cooldown_remaining(), 1),
            "sessions_tracked": len(self._trackers),
        }


_service: Optional[BuddyService] = None
router = APIRouter(prefix="/buddy", tags=["buddy"])


def init_buddy(service: BuddyService) -> None:
    """Install the service instance the routes delegate to."""
    global _service
    _service = service


@router.post("/event")
def buddy_event(event: dict) -> dict:
    """Receive a raw Claude Code hook payload."""
    if _service is None:
        return {"status": "unavailable"}
    return {"status": _service.handle_event(event)}


@router.post("/pet")
def buddy_pet() -> dict:
    """Force a reaction."""
    if _service is None:
        return {"status": "unavailable"}
    return {"status": _service.pet()}


@router.post("/hatch")
def buddy_hatch() -> dict:
    """Create the persona if absent."""
    if _service is None:
        return {"status": "unavailable"}
    return _service.hatch()


@router.post("/mute")
def buddy_mute(req: MuteRequest) -> dict:
    """Mute or unmute."""
    if _service is None:
        return {"status": "unavailable"}
    return _service.set_mute(req.muted)


@router.get("/status")
def buddy_status() -> dict:
    """Report hatch state, mute state, and cooldown."""
    if _service is None:
        return {"hatched": False, "active": False, "muted": False}
    return _service.status()
