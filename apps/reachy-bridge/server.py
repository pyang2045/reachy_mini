"""Reachy Mini Bridge Service — queued emotion + voice playback via REST API."""

import logging
import logging.handlers
import os
import random
import threading
import time
from concurrent.futures import Future
from contextlib import asynccontextmanager
from pathlib import Path
from queue import Empty, Queue
from typing import Any, AsyncIterator, Optional

import soundfile as sf
from fastapi import FastAPI
from reachy_mini import ReachyMini
from reachy_mini.motion.recorded_move import RecordedMoves

from buddy.routes import BuddyService, init_buddy
from buddy.routes import router as buddy_router
from buddy.state import load_persona
from face_tracker import FaceTracker
from pet import apple, devices, models, script, volume
from pet.mood import IdleLife, Mood
from pet.motion import MotionMixer
from pet.notices import Notices
from routes import EMOTION_CATEGORIES, PlayRequest, init_routes
from routes import router as bridge_router
from tts import tts_local
from voice_chat import VoiceChat, VoiceUnavailable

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

# How often, at most, the pet says how it feels without being asked. 0: never.
SPEAK_EVERY_MINUTES = float(os.environ.get("REACHY_PET_SPEAK_MINUTES", "20"))

# How a line sounds, and what it does to the pet's mood, for each category.
VOICE_EMOTIONS = {
    "idle": "calm",
    "attention": "curious",
    "success": "happy",
    "greeting": "happy",
}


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
        self.mixer: Optional[MotionMixer] = None
        self.mood = Mood()
        self.idle_life: Optional[IdleLife] = None
        self.notices = Notices(
            tell=self._tell_waiting,
            busy=self._robot_busy,
            chatting=lambda: self.in_conversation,
        )

    def start(self) -> None:
        """Connect to the robot and start the worker, tracker, chat, and buddy."""
        models.check_brain()
        logger.info("Chat model: %s", models.BRAIN)
        logger.info("Connecting to Reachy Mini...")
        self.mini = ReachyMini(media_backend="default")
        if devices.ENABLED:
            logger.info("Checking the robot's microphone, speaker and camera...")
            devices.check(self.mini.media)
            volume.restore()
        logger.info("Loading emotions library...")
        try:
            self.emotions = RecordedMoves(EMOTIONS_DATASET)
            logger.info(f"Loaded {len(self.emotions.list_moves())} emotions")
        except Exception as e:
            logger.warning(f"No recorded emotions, using built-in gestures: {e}")

        self.mixer = MotionMixer(self.mini)
        self.mixer.start()
        # Sways the head with whatever it says. Added by the mixer rather than
        # the daemon, which cannot tell when the sum is out of reach.
        self.mini.media.enable_wobbling(self.mixer.set_sway)

        self.running = True
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()

        self.voice_chat = VoiceChat(
            self.mini, self.mixer, self.mood, load_persona, facing=self._facing, view=self._see
        )
        self.voice_chat.start()

        self.face_tracker = FaceTracker(
            self.mini,
            self.mixer,
            self.emotion_playing,
            hearing=lambda: self.voice_chat.is_hearing,
        )
        self.face_tracker.start()

        init_buddy(
            BuddyService(
                enqueue=self._buddy_enqueue,
                robot_busy=lambda: self._robot_busy() or self.in_conversation,
                think=self.voice_chat.think,
                notice=self.notices.observe,
            )
        )
        logger.info("Buddy mode initialised")

        self.idle_life = IdleLife(
            self.mood,
            express=self.mixer.express,
            set_posture=self.mixer.set_posture,
            speak=self._share_feeling,
            busy=self._robot_busy,
            may_speak=self._may_share_feeling,
            speak_every=SPEAK_EVERY_MINUTES * 60,
        )
        threading.Thread(target=self._idle_loop, daemon=True).start()

        # Queue startup sequence
        self.queue.put(PlayRequest(category="greeting", event="startup"))
        logger.info("Bridge service ready")

    def stop(self) -> None:
        """Stop everything started by start() and disconnect."""
        self.running = False
        if self.voice_chat:
            self.voice_chat.shutdown()
        if self.face_tracker:
            self.face_tracker.stop()
        if self.mixer:
            self.mixer.stop()
        if self.mini:
            self.mini.__exit__(None, None, None)

    def _buddy_enqueue(self, category: str, tts_text: str) -> None:
        """Queue a buddy reaction as an ordinary play request."""
        self.queue.put(PlayRequest(category=category, tts_text=tts_text, event="buddy"))

    def _robot_busy(self) -> bool:
        """Report whether the robot is mid-emotion, or in a spoken exchange.

        Merely listening does not count: someone sitting in view would
        otherwise keep the buddy and the idle life silent all day.
        """
        if self.emotion_playing.is_set() or not self.queue.empty():
            return True
        return self.voice_chat is not None and self.voice_chat.busy

    def _facing(self) -> Optional[bool]:
        """Whether the person in view faces the robot; None if nobody is in view."""
        tracker = self.face_tracker
        if tracker is None or not tracker.someone_here:
            return None
        return tracker.looking_at_camera

    def _see(self) -> Optional[Any]:
        """Return the camera's latest picture. It is kept in memory only."""
        return self.face_tracker.view() if self.face_tracker else None

    @property
    def in_conversation(self) -> bool:
        """Whether someone is chatting with the pet."""
        return self.voice_chat is not None and self.voice_chat.in_conversation

    def _may_share_feeling(self) -> bool:
        persona = load_persona()
        muted = persona is not None and persona.muted
        return not muted and self.voice_chat is not None and self.voice_chat.ready

    def _share_feeling(self, feeling: str) -> None:
        """Say one line about how the pet feels."""
        if self.voice_chat is None:
            return
        persona = load_persona()
        try:
            raw = self.voice_chat.think(
                script.system_prompt(
                    persona.name if persona else script.DEFAULT_NAME,
                    persona.personality if persona else script.DEFAULT_PERSONALITY,
                ),
                script.feeling_prompt(feeling),
            )
            reader = script.ReplyReader()
            lines = reader.feed(raw) + reader.finish()
            # A chat may have started while the line was being written.
            if lines and not self._robot_busy():
                self.voice_chat.say(lines[0].text, lines[0].emotion)
                logger.info(f"[idle] feeling {feeling}, said a line")
        except Exception as e:
            logger.warning(f"[idle] could not share a feeling: {e}")

    def _tell_waiting(self, words: str, plain: str) -> Optional[Future[bool]]:
        """Tell the person that Claude Code is waiting for them."""
        persona = load_persona()
        away = self.mood.quiet_hours and self.mood.seconds_alone() > 60
        silent = (persona is not None and persona.muted) or away
        voice = self.voice_chat
        if silent or voice is None or not voice.ready:
            # The move brings its own little sound, except when asked for quiet.
            if silent and self.mixer:
                self.mixer.express("surprised")
            else:
                self.queue.put(PlayRequest(category="attention", event="claude"))
            return None
        if self.in_conversation:
            return voice.say(words, "curious", reminder=plain)
        self.queue.put(
            PlayRequest(category="attention", tts_text=words, event="claude")
        )
        return None

    def _idle_loop(self) -> None:
        """Let the pet live its life whenever nothing else is happening."""
        while self.running and self.idle_life:
            try:
                if self.face_tracker and self.face_tracker.face_detected:
                    self.mood.note_presence()
                if self.voice_chat:
                    self.voice_chat.notice(
                        self.face_tracker.someone_here if self.face_tracker else None
                    )
                if self.voice_chat and self.voice_chat.is_speaking:
                    self.idle_life.note_spoke()
                self.notices.tick()
                self.idle_life.tick()
            except Exception as e:
                logger.warning(f"[idle] {e}")
            time.sleep(1.0)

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

                self._perform(req, emotion_name)

            except Exception as e:
                logger.error(f"Error processing queue item: {e}")
                self.currently_playing = None
                self.emotion_playing.clear()
            finally:
                self.queue.task_done()

    def _perform(self, req: PlayRequest, emotion_name: Optional[str]) -> None:
        """Speak and move at the same time, returning when both are done."""
        feeling = VOICE_EMOTIONS.get(req.category or "", "calm")
        speech: Optional[Future[bool]] = None
        spoken_until = 0.0

        # Pause face tracking during playback
        self.emotion_playing.set()
        try:
            if req.voice_file and self.mini:
                spoken_until = self._play_file(req.voice_file)
            elif req.tts_text:
                speech, spoken_until = self._say(req, feeling)

            if self.mixer:
                if emotion_name and self.emotions:
                    self.currently_playing = emotion_name
                    logger.info(f"Playing emotion: {emotion_name}")
                    move = self.emotions.get(emotion_name)
                    if move.sound_path and not (req.voice_file or req.tts_text):
                        self.mini.media.play_sound(str(move.sound_path))
                    self.mixer.play(move).wait(timeout=move.duration + 2.0)
                    self.currently_playing = None
                elif not speech:
                    self.mixer.express(feeling)
            self.mood.feel(feeling)

            if speech:
                speech.result(timeout=30.0)
            time.sleep(max(0.0, spoken_until - time.monotonic()))
        finally:
            self.currently_playing = None
            self.emotion_playing.clear()

    def _play_file(self, path: str) -> float:
        """Start a sound file and return when it will end."""
        info = sf.info(path)
        self.mini.media.play_sound(path)
        return time.monotonic() + info.frames / info.samplerate + 0.2

    def _say(
        self, req: PlayRequest, feeling: str
    ) -> tuple[Optional[Future[bool]], float]:
        """Start speaking a request's text, in the pet's voice if it is ready."""
        text = req.tts_text or ""
        try:
            if self.voice_chat:
                return self.voice_chat.say(text, feeling), 0.0
        except VoiceUnavailable as e:
            logger.warning(f"The pet's voice is not available: {e}")
        if req.event == "buddy" or not self.mini:
            return None, 0.0
        # Notices such as "I need your approval" must still be heard.
        try:
            path = tts_local(text)
        except Exception as e:
            logger.warning(f"No speech, moving only: {e}")
            return None, 0.0
        until = self._play_file(str(path))
        threading.Timer(until - time.monotonic() + 1, path.unlink).start()
        return None, until


state = BridgeState()
init_routes(state)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Run the bridge for as long as the app is up."""
    try:
        state.start()
    except (devices.DeviceError, apple.Unavailable) as e:
        for problem in e.problems:
            logger.error("Cannot start: %s", problem)
        state.stop()
        raise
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
