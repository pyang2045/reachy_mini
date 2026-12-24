"""Single owner of the robot's motors, blending every source of movement.

Gaze, posture, breathing, emotion gestures and recorded moves used to take
turns, so the robot could not move while it talked. Here they are summed into
one target at a fixed rate, along with the sway that follows its voice.
"""

import logging
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any, Optional

import numpy as np
from reachy_mini.kinematics.analytical_kinematics import AnalyticalKinematics
from reachy_mini.utils.interpolation import compose_world_offset
from scipy.spatial.transform import Rotation

from .emotions import EMOTIONS, POSE_SIZE, POSTURES, Pose, pose

logger = logging.getLogger(__name__)

RATE_HZ = 50.0

# Per-axis limits on the summed offsets, in the units of `Pose`.
_LIMIT = pose(x=20, y=20, z=20, roll=22, pitch=25, yaw=35, body=70)
_LIMIT[6:8] = np.radians(150)
# Someone at the desk is usually well above the robot. 40 degrees is what the
# robot is rated for; `Reach` still has the last word.
_LOWEST = -_LIMIT
_LOWEST[4] = np.radians(-40)
# Fastest change per second, so an interrupted gesture never snaps.
_SPEED = pose(x=120, y=120, z=120, roll=150, pitch=150, yaw=150, body=90)
_SPEED[6:8] = np.radians(500)
# Recorded moves were authored for the robot and may be faster than that.
_MOVE_SPEED = _SPEED * 2.5

_POSTURE_SECONDS = 0.25
_GAZE_SECONDS = 0.25
_MOVE_FADE = 0.4
_SWAY_SECONDS = 0.03
# Share of the way to the edge of the robot's reach that a pose may go.
_REACH = 0.95


def to_pose(
    head: Optional[np.ndarray],
    antennas: Optional[Any] = None,
    body_yaw: Optional[float] = None,
) -> Pose:
    """Flatten SDK targets into a pose."""
    out = np.zeros(POSE_SIZE)
    if head is not None:
        out[:3] = head[:3, 3]
        out[3:6] = Rotation.from_matrix(head[:3, :3]).as_euler("xyz")
    if antennas is not None:
        out[6:8] = antennas
    if body_yaw is not None:
        out[8] = body_yaw
    return out


def to_head(p: Pose) -> np.ndarray:
    """Return the 4x4 head matrix of a pose."""
    head = np.eye(4)
    head[:3, :3] = Rotation.from_euler("xyz", p[3:6]).as_matrix()
    head[:3, 3] = p[:3]
    return head


class Reach:
    """Keeps head poses within what the robot's legs can do.

    The limits above are per axis, but the reach is not: a head that is up
    high can barely tilt. The daemon rejects a pose beyond it.
    """

    def __init__(self) -> None:
        """Load the robot's geometry."""
        self._kinematics = AnalyticalKinematics()

    def allows(self, p: Pose) -> bool:
        """Whether the robot can take this pose."""
        joints = self._kinematics.ik(to_head(p), body_yaw=float(p[8]))
        return not np.isnan(joints).any()

    def limit(self, p: Pose) -> Pose:
        """Return the pose, drawn towards neutral if it is out of reach."""
        if self.allows(self._scaled(p, 1 / _REACH)):
            return p
        low, high = 0.0, 1.0 / _REACH
        for _ in range(8):
            middle = (low + high) / 2
            if self.allows(self._scaled(p, middle)):
                low = middle
            else:
                high = middle
        return self._scaled(p, low * _REACH)

    @staticmethod
    def _scaled(p: Pose, amount: float) -> Pose:
        out = p.copy()
        out[:6] *= amount
        return out


class MotionMixer:
    """Blends gaze, posture, gestures and recorded moves into one target."""

    def __init__(
        self, mini: Any, clock: Callable[[], float] = time.monotonic
    ) -> None:
        """Set up a neutral robot; nothing moves until start()."""
        self._mini = mini
        self._clock = clock
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._posture_name = "neutral"
        self._posture = np.zeros(POSE_SIZE)
        self._gaze_target = np.zeros(POSE_SIZE)
        self._gaze = np.zeros(POSE_SIZE)
        self._gestures: list[tuple[float, str]] = []  # (start time, emotion)
        self._move: Optional[Any] = None
        self._move_start = 0.0
        self._move_done = threading.Event()
        self._move_done.set()
        self._out = np.zeros(POSE_SIZE)
        self._sway_target = np.zeros(POSE_SIZE)
        self._sway = np.zeros(POSE_SIZE)
        self._reach = Reach()
        self._last_tick: Optional[float] = None

    def start(self) -> None:
        """Start driving the motors from wherever the robot is now."""
        try:
            self._out = to_pose(
                self._mini.get_current_head_pose(),
                self._mini.get_present_antenna_joint_positions(),
            )
        except Exception as e:
            logger.warning("Motion: starting pose unknown, assuming neutral: %s", e)
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop driving the motors."""
        self._stop.set()
        self._move_done.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def set_sway(self, offsets: Sequence[float]) -> None:
        """Follow the voice: head x, y, z in metres, roll, pitch, yaw in radians."""
        sway = np.zeros(POSE_SIZE)
        sway[:6] = offsets
        self._sway_target = sway

    def look(self, head: np.ndarray, body_yaw: float) -> None:
        """Follow a gaze target."""
        with self._lock:
            self._gaze_target = to_pose(head, body_yaw=body_yaw)

    def look_away(self) -> None:
        """Drop the gaze target and drift back to centre."""
        with self._lock:
            self._gaze_target = np.zeros(POSE_SIZE)

    def set_posture(self, name: str) -> None:
        """Hold a named posture until another is set."""
        with self._lock:
            self._posture_name = name

    def express(self, emotion: str, at: Optional[float] = None) -> None:
        """Play an emotion's gesture now, or when the clock reaches `at`."""
        if emotion not in EMOTIONS:
            return
        start = self._clock() if at is None else at
        with self._lock:
            # Each new gesture ends the ones before it, so they never pile up.
            self._gestures = [g for g in self._gestures if g[0] < start]
            self._gestures.append((start, emotion))

    def cancel_gestures(self) -> None:
        """Forget gestures that have not started, such as after a barge-in."""
        now = self._clock()
        with self._lock:
            self._gestures = [g for g in self._gestures if g[0] <= now]

    def play(self, move: Any) -> threading.Event:
        """Play a recorded move over everything else; the event marks its end."""
        with self._lock:
            self._move_done.set()
            self._move_done = threading.Event()
            self._move = move
            self._move_start = self._clock()
            return self._move_done

    @property
    def playing_move(self) -> bool:
        """Whether a recorded move is running."""
        return self._move is not None

    def tick(self) -> Pose:
        """Compute the next target. Called at RATE_HZ."""
        now = self._clock()
        dt = 1 / RATE_HZ if self._last_tick is None else now - self._last_tick
        dt = min(max(dt, 0.0), 0.1)
        self._last_tick = now

        with self._lock:
            posture = POSTURES[self._posture_name]
            asleep = self._posture_name == "asleep"
            gaze = self._gaze_target
            move, move_start = self._move, self._move_start
            started = [g for g in self._gestures if g[0] <= now]
            if started:
                current = started[-1]
                done = now - current[0] >= EMOTIONS[current[1]].duration
                keep = [] if done else [current]
                self._gestures = keep + [g for g in self._gestures if g[0] > now]
            else:
                current = None

        self._posture += (posture - self._posture) * min(1.0, dt / _POSTURE_SECONDS)
        self._gaze += (gaze - self._gaze) * min(1.0, dt / _GAZE_SECONDS)

        target = self._gaze + self._posture + self._breathing(now, asleep)
        if current is not None:
            target = target + EMOTIONS[current[1]].at(now - current[0])
        target = np.clip(target, _LOWEST, _LIMIT)

        speed = _SPEED
        if move is not None:
            t = now - move_start
            left = move.duration - t
            try:
                if left > 0:
                    played = to_pose(*move.evaluate(min(t, move.duration - 1e-2)))
                    fade = min(1.0, t / _MOVE_FADE, left / _MOVE_FADE)
                    target = target * (1 - fade) + played * fade
                    speed = _MOVE_SPEED
            except Exception as e:
                logger.warning("Motion: dropping a broken move: %s", e)
                left = 0.0
            if left <= 0:
                with self._lock:
                    # A newer move may have replaced this one meanwhile.
                    if self._move is move:
                        self._move = None
                        self._move_done.set()

        step = speed * dt
        self._out = self._out + np.clip(target - self._out, -step, step)
        self._sway += (self._sway_target - self._sway) * min(1.0, dt / _SWAY_SECONDS)
        head = compose_world_offset(to_head(self._out), to_head(self._sway))
        return self._reach.limit(to_pose(head, self._out[6:8], self._out[8]))

    @staticmethod
    def _breathing(now: float, asleep: bool) -> Pose:
        rate, depth = (0.12, 1.5) if asleep else (0.22, 1.0)
        wave = float(np.sin(2 * np.pi * rate * now))
        return pose(z=2 * depth * wave, pitch=0.8 * depth * wave, open_=2 * wave)

    def _run(self) -> None:
        failures = 0
        while not self._stop.is_set():
            started = time.monotonic()
            try:
                p = self.tick()
                self._mini.set_target(
                    head=to_head(p), antennas=p[6:8].tolist(), body_yaw=float(p[8])
                )
                failures = 0
            except Exception as e:
                failures += 1
                if failures in (1, 100) or failures % 3000 == 0:
                    logger.warning("Motion: target rejected (%d in a row): %s", failures, e)
            self._stop.wait(max(0.0, 1 / RATE_HZ - (time.monotonic() - started)))
