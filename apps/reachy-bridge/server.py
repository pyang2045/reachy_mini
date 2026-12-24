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
from fastapi import FastAPI
from reachy_mini import ReachyMini
from reachy_mini.motion.recorded_move import RecordedMoves

from buddy.routes import BuddyService, init_buddy
from buddy.routes import router as buddy_router
from face_tracker import FaceTracker
from routes import EMOTION_CATEGORIES, PlayRequest, init_routes
from routes import router as bridge_router
from tts import generate_speech
from voice_chat import VoiceChat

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


def _make_gemini_client():
    """Build the Gemini client used by buddy mode.

    ``HttpOptions.timeout`` is in MILLISECONDS -- the SDK divides it by
    1000 before handing it to httpx. Left at the SDK default (``None``),
    a hung request waits forever: ``_react``'s ``finally`` never runs, the
    governor's pending slot never releases, and the buddy goes silently
    dead until the process restarts. 10_000 is the design's hard 10s
    timeout, and setting it here (not per-call) also covers hatch_persona.
    """
    from google import genai
    from google.genai import types

    api_key = os.environ["GEMINI_API_KEY"]
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=10_000),  # milliseconds
    )


class BridgeState:
    """Holds the persistent SDK connection, emotion library, and work queue."""

    def __init__(self) -> None:
        """Set up idle state; nothing connects until started."""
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
        """Connect to the robot and start the worker, tracker, chat, and buddy."""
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

        init_buddy(
            BuddyService(
                enqueue=self._buddy_enqueue,
                robot_busy=self._buddy_robot_busy,
                client_factory=_make_gemini_client,
            )
        )
        logger.info("Buddy mode initialised")

        # Queue startup sequence
        self.queue.put(PlayRequest(category="greeting", event="startup"))
        logger.info("Bridge service ready")

    def stop(self) -> None:
        """Stop everything started by start() and disconnect."""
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
                    try:
                        tts_path = generate_speech(req.tts_text)
                    except Exception as e:
                        # Lose the voice, keep the body language.
                        logger.warning(f"TTS failed, playing emotion only: {e}")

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
init_routes(state)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Run the bridge for as long as the app is up."""
    state.start()
    yield
    state.stop()


app.router.lifespan_context = lifespan
app.include_router(buddy_router)
app.include_router(bridge_router)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("REACHY_BRIDGE_PORT", "8100"))
    # Nothing here is authenticated, so only this machine can connect by default.
    host = os.environ.get("REACHY_BRIDGE_HOST", "127.0.0.1")
    uvicorn.run(app, host=host, port=port)
