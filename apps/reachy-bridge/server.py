"""Reachy Mini Bridge Service — queued emotion + voice playback via REST API."""

import logging
import logging.handlers
import os
import random
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from queue import Empty, Queue
from typing import AsyncIterator, Optional

import numpy as np
import soundfile as sf
from buddy.routes import BuddyService, init_buddy
from buddy.routes import router as buddy_router
from face_tracker import FaceTracker
from fastapi import FastAPI
from pydantic import BaseModel
from tts import generate_speech
from voice_chat import VoiceChat

from reachy_mini import ReachyMini
from reachy_mini.motion.recorded_move import RecordedMoves

LOG_FILE = Path(__file__).parent / "bridge.log"
LOG_MAX_BYTES = 1 * 1024 * 1024  # 1 MB

logging.basicConfig(
    level=os.environ.get("LOGLEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.handlers.RotatingFileHandler(
            LOG_FILE, maxBytes=LOG_MAX_BYTES, backupCount=1,
        ),
    ],
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Reachy Mini Bridge", version="1.0.0")

EMOTIONS_DATASET = "pollen-robotics/reachy-mini-emotions-library"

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


class BridgeState:
    """Holds the persistent SDK connection, emotion library, and work queue."""

    def __init__(self) -> None:
        self.queue: Queue[PlayRequest] = Queue()
        self.mini: Optional[ReachyMini] = None
        self.emotions: Optional[RecordedMoves] = None
        self.worker_thread: Optional[threading.Thread] = None
        self.running = False
        self.currently_playing: Optional[str] = None
        self.emotion_playing = threading.Event()
        self.voice_chat: Optional[VoiceChat] = None
        self.face_tracker: Optional[FaceTracker] = None

    def start(self) -> None:
        logger.info("Connecting to Reachy Mini...")
        self.mini = ReachyMini(media_backend="default")
        logger.info("Loading emotions library...")
        self.emotions = RecordedMoves(EMOTIONS_DATASET)
        logger.info(f"Loaded {len(self.emotions.list_moves())} emotions")

        self.running = True
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()

        self.voice_chat = VoiceChat(self.mini, self.emotion_playing)

        self.face_tracker = FaceTracker(
            self.mini,
            self.emotion_playing,
            on_gaze_lock=self.voice_chat.start_session,
            on_gaze_unlock=self.voice_chat.pause_session,
        )
        self.face_tracker.start()

        def _make_client():
            from google import genai

            api_key = os.environ["GEMINI_API_KEY"]
            return genai.Client(api_key=api_key)

        init_buddy(
            BuddyService(
                enqueue=self._buddy_enqueue,
                robot_busy=self._buddy_robot_busy,
                client_factory=_make_client,
            )
        )
        logger.info("Buddy mode initialised")

        # Queue startup sequence
        self.queue.put(PlayRequest(category="greeting", event="startup"))
        logger.info("Bridge service ready")

    def stop(self) -> None:
        self.running = False
        if self.voice_chat:
            self.voice_chat.stop_session()
        if self.face_tracker:
            self.face_tracker.stop()
        if self.mini:
            self.mini.__exit__(None, None, None)

    def _buddy_enqueue(self, category: str, tts_text: str) -> None:
        """Queue a buddy reaction as an ordinary play request."""
        self.queue.put(PlayRequest(category=category, tts_text=tts_text, event="buddy"))

    def _buddy_robot_busy(self) -> bool:
        """Report whether the robot is mid-emotion or in a live voice-chat session.

        A paused session does not count: pause_session() leaves session_active
        True and sets is_paused True, so checking session_active alone would
        keep the buddy silent forever after the first gaze-triggered chat.
        """
        if self.emotion_playing.is_set():
            return True
        vc = self.voice_chat
        if vc is None:
            return False
        return bool(vc.session_active and not vc.is_paused)

    def _resolve_emotion(self, req: PlayRequest) -> Optional[str]:
        """Resolve a PlayRequest to a specific emotion name."""
        if req.emotion:
            return req.emotion
        if req.category and req.category in EMOTION_CATEGORIES:
            return random.choice(EMOTION_CATEGORIES[req.category])
        return None

    def _worker(self) -> None:
        """Process queue items one at a time."""
        while self.running:
            try:
                req = self.queue.get(timeout=1.0)
            except Empty:
                continue

            try:
                source = f" [event={req.event}]" if req.event else ""
                emotion_name = self._resolve_emotion(req)
                logger.info(f"Processing request{source}: emotion={emotion_name}, category={req.category}, tts={bool(req.tts_text)}")

                # Move to initial position on startup
                if req.event == "startup" and self.mini:
                    logger.info("Moving to initial position...")
                    self.mini.goto_target(np.eye(4), antennas=[0.0, 0.0], duration=2.0)

                # Generate TTS audio if requested
                tts_path: Optional[Path] = None
                if req.tts_text:
                    logger.info(f"Generating TTS: {req.tts_text!r}")
                    tts_path = generate_speech(req.tts_text)

                # Pause face tracking during playback
                self.emotion_playing.set()
                try:
                    # Play voice on robot speaker, then wait for audio duration
                    voice_path = req.voice_file or (str(tts_path) if tts_path else None)
                    if voice_path and self.mini:
                        data, samplerate = sf.read(voice_path)
                        duration = len(data) / samplerate
                        logger.info(f"Playing voice: {voice_path} ({duration:.1f}s)")
                        self.mini.media.play_sound(voice_path)
                        time.sleep(duration + 0.2)

                    # Play emotion animation
                    if emotion_name and self.emotions and self.mini:
                        self.currently_playing = emotion_name
                        logger.info(f"Playing emotion: {emotion_name}")
                        move = self.emotions.get(emotion_name)
                        self.mini.play_move(move, initial_goto_duration=1.0)
                        self.currently_playing = None

                    # Return to neutral before resuming tracking
                    if self.mini:
                        self.mini.goto_target(head=np.eye(4), duration=0.5)
                finally:
                    self.emotion_playing.clear()

                # Clean up temp TTS file
                if tts_path and tts_path.exists():
                    os.unlink(tts_path)

            except Exception as e:
                logger.error(f"Error processing queue item: {e}")
                self.currently_playing = None
                self.emotion_playing.clear()
            finally:
                self.queue.task_done()


state = BridgeState()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    state.start()
    yield
    state.stop()


app.router.lifespan_context = lifespan
app.include_router(buddy_router)


@app.post("/play")
async def play(req: PlayRequest) -> dict:
    """Queue an emotion + optional voice for playback."""
    if not req.emotion and not req.category and not req.voice_file and not req.tts_text:
        return {"status": "error", "message": "Provide at least one of: emotion, category, voice_file, tts_text"}

    state.queue.put(req)
    emotion = state._resolve_emotion(req)
    return {
        "status": "queued",
        "queue_depth": state.queue.qsize(),
        "emotion": emotion,
        "has_voice": bool(req.voice_file or req.tts_text),
    }


@app.get("/status")
async def get_status() -> dict:
    """Get bridge service status."""
    return {
        "connected": state.mini is not None,
        "queue_depth": state.queue.qsize(),
        "currently_playing": state.currently_playing,
        "running": state.running,
    }


@app.get("/tracking/status")
async def tracking_status() -> dict:
    """Get face tracking status."""
    tracker = state.face_tracker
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


@app.post("/tracking/enable")
async def tracking_enable() -> dict:
    """Enable face tracking."""
    if state.face_tracker:
        state.face_tracker.enable()
    return {"status": "enabled"}


@app.post("/tracking/disable")
async def tracking_disable() -> dict:
    """Disable face tracking."""
    if state.face_tracker:
        state.face_tracker.disable()
    return {"status": "disabled"}


@app.get("/voice-chat/status")
async def voice_chat_status() -> dict:
    """Get voice chat session status."""
    vc = state.voice_chat
    if not vc:
        return {"session_active": False, "is_paused": False, "is_listening": False, "is_thinking": False, "is_speaking": False, "turn_count": 0}
    return {
        "session_active": vc.session_active,
        "is_paused": vc.is_paused,
        "is_listening": vc.is_listening,
        "is_thinking": vc.is_thinking,
        "is_speaking": vc.is_speaking,
        "turn_count": vc.turn_count,
    }


@app.post("/voice-chat/start")
async def voice_chat_start() -> dict:
    """Manually start a voice chat session (for testing without camera)."""
    if not state.voice_chat:
        return {"status": "error", "message": "Voice chat not initialized"}
    state.voice_chat.start_session()
    return {"status": "started"}


@app.post("/voice-chat/pause")
async def voice_chat_pause() -> dict:
    """Pause the voice chat session (keeps Gemini connection alive)."""
    if not state.voice_chat:
        return {"status": "error", "message": "Voice chat not initialized"}
    state.voice_chat.pause_session()
    return {"status": "paused"}


@app.post("/voice-chat/stop")
async def voice_chat_stop() -> dict:
    """Fully stop and tear down the voice chat session."""
    if not state.voice_chat:
        return {"status": "error", "message": "Voice chat not initialized"}
    state.voice_chat.stop_session()
    return {"status": "stopped"}


@app.get("/emotions")
async def list_emotions() -> dict:
    """List available emotions and categories."""
    return {
        "categories": EMOTION_CATEGORIES,
        "all_emotions": state.emotions.list_moves() if state.emotions else [],
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("REACHY_BRIDGE_PORT", "8100"))
    uvicorn.run(app, host="0.0.0.0", port=port)
