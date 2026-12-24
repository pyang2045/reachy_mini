"""Bridge REST routes."""

from typing import Optional

from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()
_state = None


def init_routes(state) -> None:
    """Install the BridgeState instance the routes delegate to."""
    global _state
    _state = state


EMOTION_CATEGORIES: dict[str, list[str]] = {
    "idle": ["boredom1", "boredom2", "tired1", "indifferent1", "sleep1"],
    "attention": ["inquiring1", "inquiring2", "curious1", "attentive1", "attentive2"],
    "success": ["success1", "success2", "enthusiastic1", "proud1", "cheerful1"],
    "greeting": ["welcoming1", "welcoming2", "enthusiastic2", "helpful1"],
}


class PlayRequest(BaseModel):
    """Request to play an emotion with optional voice."""

    emotion: Optional[str] = None
    category: Optional[str] = None
    voice_file: Optional[str] = None
    tts_text: Optional[str] = None
    event: Optional[str] = None


@router.post("/play")
async def play(req: PlayRequest) -> dict:
    """Queue an emotion + optional voice for playback."""
    if not req.emotion and not req.category and not req.voice_file and not req.tts_text:
        return {"status": "error", "message": "Provide at least one of: emotion, category, voice_file, tts_text"}

    # The older emotion hook reports here that Claude Code is waiting.
    if (noticed := _state.notices.observe_older_hook(req.event)) is not None:
        return {"status": noticed}

    # Hooks send these whenever Claude Code finishes something, which would cut
    # into a chat. Requests for attention, or for one certain move, still play.
    if req.category not in (None, "attention") and not req.emotion:
        if _state.in_conversation:
            return {"status": "skipped", "message": "The pet is in a conversation"}

    _state.queue.put(req)
    emotion = _state._resolve_emotion(req)
    return {
        "status": "queued",
        "queue_depth": _state.queue.qsize(),
        "emotion": emotion,
        "has_voice": bool(req.voice_file or req.tts_text),
    }


@router.get("/status")
async def get_status() -> dict:
    """Get bridge service status."""
    return {
        "connected": _state.mini is not None,
        "queue_depth": _state.queue.qsize(),
        "currently_playing": _state.currently_playing,
        "running": _state.running,
    }


@router.get("/tracking/status")
async def tracking_status() -> dict:
    """Get face tracking status."""
    tracker = _state.face_tracker
    if not tracker:
        return {"enabled": False, "face_detected": False, "fps": 0.0, "paused_for_emotion": False, "looking_at_camera": False, "gaze_confidence": 0.0}
    return {
        "enabled": tracker.enabled,
        "face_detected": tracker.face_detected,
        "fps": round(tracker.fps, 1),
        "paused_for_emotion": tracker.paused_for_emotion,
        "looking_at_camera": tracker.looking_at_camera,
        "gaze_confidence": tracker.gaze_confidence,
    }


@router.post("/tracking/enable")
async def tracking_enable() -> dict:
    """Enable face tracking."""
    if _state.face_tracker:
        _state.face_tracker.enable()
    return {"status": "enabled"}


@router.post("/tracking/disable")
async def tracking_disable() -> dict:
    """Disable face tracking."""
    if _state.face_tracker:
        _state.face_tracker.disable()
    return {"status": "disabled"}


@router.get("/voice-chat/status")
async def voice_chat_status() -> dict:
    """Get voice chat session status."""
    vc = _state.voice_chat
    if not vc:
        return {"ready": False, "error": None, "session_active": False, "is_paused": False, "is_listening": False, "is_thinking": False, "is_speaking": False, "turn_count": 0, "last_reply_ms": None, "feeling": None}
    return {
        "ready": vc.ready,
        "error": vc.error,
        "session_active": vc.session_active,
        "is_paused": vc.is_paused,
        "is_listening": vc.is_listening,
        "is_thinking": vc.is_thinking,
        "is_speaking": vc.is_speaking,
        "turn_count": vc.turn_count,
        "last_reply_ms": vc.last_reply_ms,
        "feeling": _state.mood.feeling(),
    }


@router.post("/voice-chat/start")
async def voice_chat_start() -> dict:
    """Manually start a voice chat session (for testing without camera)."""
    if not _state.voice_chat:
        return {"status": "error", "message": "Voice chat not initialized"}
    _state.voice_chat.start_session()
    return {"status": "started"}


@router.post("/voice-chat/pause")
async def voice_chat_pause() -> dict:
    """Pause the voice chat session (finishes the current sentence first)."""
    if not _state.voice_chat:
        return {"status": "error", "message": "Voice chat not initialized"}
    _state.voice_chat.pause_session()
    return {"status": "paused"}


@router.post("/voice-chat/stop")
async def voice_chat_stop() -> dict:
    """Fully stop and tear down the voice chat session."""
    if not _state.voice_chat:
        return {"status": "error", "message": "Voice chat not initialized"}
    _state.voice_chat.stop_session()
    return {"status": "stopped"}


@router.get("/emotions")
async def list_emotions() -> dict:
    """List available emotions and categories."""
    return {
        "categories": EMOTION_CATEGORIES,
        "all_emotions": _state.emotions.list_moves() if _state.emotions else [],
    }
