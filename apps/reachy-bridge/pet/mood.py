"""How the pet feels between conversations, and what it does about it."""

import random
import threading
import time
from collections.abc import Callable
from datetime import datetime

from .emotions import EMOTIONS

# How each feeling is described to the language model, and the gestures it
# shows while nobody is talking to it.
FEELINGS: dict[str, tuple[str, tuple[str, ...]]] = {
    "calm": ("平靜、放鬆", ("calm", "curious")),
    "happy": ("很開心", ("happy", "love", "proud")),
    "sad": ("有點低落", ("sad", "shy")),
    "lonely": ("有點寂寞，想有人陪它聊天", ("sad", "curious", "shy")),
    "bored": ("有點無聊", ("confused", "annoyed", "curious")),
    "sleepy": ("很想睡覺", ("sleepy",)),
}

BORED_AFTER = 20 * 60.0
LONELY_AFTER = 60 * 60.0
ASLEEP_AFTER = 15 * 60.0
# Joy halves this often, so one good or bad moment fades within the hour.
JOY_HALF_LIFE = 20 * 60.0
QUIET_FROM, QUIET_UNTIL = 22, 8


class Mood:
    """A slowly changing mood, nudged by what happens to the pet."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        hour: Callable[[], int] = lambda: datetime.now().hour,
    ) -> None:
        """Start calm, as if someone had just been there."""
        self._clock = clock
        self._hour = hour
        self._lock = threading.Lock()
        self._joy = 0.0
        self._joy_at = clock()
        self._last_chat = clock()
        self._last_seen = clock()

    def _current_joy(self, now: float) -> float:
        return float(self._joy * 0.5 ** ((now - self._joy_at) / JOY_HALF_LIFE))

    def feel(self, emotion: str) -> None:
        """Let an expressed emotion rub off on the mood."""
        if emotion in EMOTIONS:
            self.nudge(EMOTIONS[emotion].joy)

    def nudge(self, amount: float) -> None:
        """Raise or lower joy, which stays within -1 and 1."""
        now = self._clock()
        with self._lock:
            self._joy = max(-1.0, min(1.0, self._current_joy(now) + amount))
            self._joy_at = now

    def note_chat(self) -> None:
        """Record that someone is talking with the pet."""
        with self._lock:
            self._last_chat = self._last_seen = self._clock()

    def note_presence(self) -> None:
        """Record that someone is in view."""
        with self._lock:
            self._last_seen = self._clock()

    def seconds_alone(self) -> float:
        """Return how long ago the pet last saw or heard anyone."""
        with self._lock:
            return self._clock() - self._last_seen

    @property
    def asleep(self) -> bool:
        """Whether the pet has been alone long enough to doze off."""
        return self.seconds_alone() > ASLEEP_AFTER

    @property
    def quiet_hours(self) -> bool:
        """Whether it is too late or early to speak unprompted."""
        hour = self._hour()
        return hour >= QUIET_FROM or hour < QUIET_UNTIL

    def feeling(self) -> str:
        """Name the current feeling, one of FEELINGS."""
        now = self._clock()
        with self._lock:
            joy = self._current_joy(now)
            unchatted = now - self._last_chat
        if joy > 0.35:
            return "happy"
        if joy < -0.35:
            return "sad"
        if self.quiet_hours:
            return "sleepy"
        if unchatted > LONELY_AFTER:
            return "lonely"
        if unchatted > BORED_AFTER:
            return "bored"
        return "calm"


class IdleLife:
    """Decides, once a second, whether an idle pet stirs or speaks."""

    GESTURE_GAP = (15.0, 45.0)

    def __init__(
        self,
        mood: Mood,
        express: Callable[[str], None],
        set_posture: Callable[[str], None],
        speak: Callable[[str], None],
        busy: Callable[[], bool],
        may_speak: Callable[[], bool],
        speak_every: float,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        """Wire up the pet. `speak_every` is in seconds; 0 keeps it silent."""
        self._mood = mood
        self._express = express
        self._set_posture = set_posture
        self._speak = speak
        self._busy = busy
        self._may_speak = may_speak
        self._speak_every = speak_every
        self._clock = clock
        self._rng = rng or random.Random()
        self._asleep = False
        self._next_gesture = clock() + self._rng.uniform(*self.GESTURE_GAP)
        self._next_speech = clock() + self._speech_gap()

    def _speech_gap(self) -> float:
        return self._speak_every * self._rng.uniform(1.0, 1.6)

    def note_spoke(self) -> None:
        """Restart the wait, so the pet does not pipe up right after talking."""
        self._next_speech = self._clock() + self._speech_gap()

    def tick(self) -> None:
        """Advance one step."""
        now = self._clock()
        if self._busy():
            # Something else has the robot, and chat manages posture itself.
            self._asleep = False
            self._next_gesture = now + self._rng.uniform(*self.GESTURE_GAP)
            return

        if self._mood.asleep != self._asleep:
            self._asleep = not self._asleep
            self._set_posture("asleep" if self._asleep else "neutral")
            if not self._asleep:
                self._express("surprised")
                # What came due while it slept is long out of date.
                self._next_gesture = now + self._rng.uniform(*self.GESTURE_GAP)
                self.note_spoke()
        if self._asleep:
            return

        feeling = self._mood.feeling()
        if (
            self._speak_every > 0
            and now >= self._next_speech
            and not self._mood.quiet_hours
            and self._mood.seconds_alone() < 30
            and self._may_speak()
        ):
            self.note_spoke()
            self._speak(feeling)
        elif now >= self._next_gesture:
            self._next_gesture = now + self._rng.uniform(*self.GESTURE_GAP)
            self._express(self._rng.choice(FEELINGS[feeling][1]))
