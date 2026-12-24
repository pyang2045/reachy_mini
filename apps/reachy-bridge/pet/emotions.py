"""The pet's emotions: how each one moves the robot and colours its voice.

A pose is nine numbers, all offsets from neutral: head x, y, z (metres), head
roll, pitch, yaw (radians; positive pitch looks down), right antenna, left
antenna, body yaw (radians). Antennas are mirrored, so (-a, +a) opens both by
`a`: 0 is straight up, about 3 is folded down.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

Pose = npt.NDArray[np.float64]
POSE_SIZE = 9


def pose(
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    open_: float = 0.0,
    skew: float = 0.0,
    body: float = 0.0,
) -> Pose:
    """Build a pose from millimetres and degrees.

    `open_` lowers both antennas; `skew` swings them the same way.
    """
    r = math.radians
    return np.array(
        [
            x / 1000,
            y / 1000,
            z / 1000,
            r(roll),
            r(pitch),
            r(yaw),
            r(skew - open_),
            r(skew + open_),
            r(body),
        ]
    )


@dataclass(frozen=True)
class Emotion:
    """One emotion's gesture, vocal style, and effect on the pet's mood."""

    duration: float
    shape: Callable[[float], Pose]
    style: str
    joy: float

    def at(self, t: float) -> Pose:
        """Return the gesture's offset `t` seconds in, easing in and out."""
        if not 0.0 < t < self.duration:
            return np.zeros(POSE_SIZE)
        ramp = min(0.35, self.duration / 3)
        edge = min(t, self.duration - t, ramp) / ramp
        return self.shape(t) * (edge * edge * (3 - 2 * edge))


def _wave(t: float, hz: float) -> float:
    return math.sin(2 * math.pi * hz * t)


# Styles are Chinese because Chinese is the pet's main language; the voice
# model follows them for English lines too.
EMOTIONS: dict[str, Emotion] = {
    "calm": Emotion(
        1.6, lambda t: pose(pitch=4 * abs(_wave(t, 0.6))), "語氣自然、親切", 0.0
    ),
    "happy": Emotion(
        2.2,
        lambda t: pose(
            z=5 + 3 * _wave(t, 1.6), roll=7 * _wave(t, 0.8), skew=22 * _wave(t, 2.4)
        ),
        "開心、輕快，帶著笑意",
        0.15,
    ),
    "excited": Emotion(
        2.4,
        lambda t: pose(
            z=8 + 5 * _wave(t, 2.2),
            pitch=-7,
            yaw=6 * _wave(t, 1.1),
            open_=18 * _wave(t, 3.0),
        ),
        "非常興奮、充滿活力",
        0.25,
    ),
    "love": Emotion(
        2.6,
        lambda t: pose(x=6, roll=12, pitch=3, skew=12 * _wave(t, 1.2), open_=12),
        "溫柔、甜甜的，很喜歡對方",
        0.2,
    ),
    "proud": Emotion(
        2.2, lambda t: pose(z=10, pitch=-11, open_=-8), "得意、有自信", 0.15
    ),
    "curious": Emotion(
        2.2,
        lambda t: pose(x=8, roll=14, pitch=-3, yaw=5, skew=-18),
        "好奇、語尾微微上揚",
        0.05,
    ),
    "surprised": Emotion(
        1.6,
        lambda t: pose(x=-8, z=10, pitch=-12, open_=-12),
        "驚訝、睜大眼睛的感覺",
        0.05,
    ),
    "confused": Emotion(
        2.2,
        lambda t: pose(roll=-13, yaw=5 * _wave(t, 0.7), skew=28),
        "困惑、有點遲疑",
        -0.02,
    ),
    "shy": Emotion(
        2.4,
        lambda t: pose(x=-5, roll=8, pitch=12, yaw=-14, open_=45),
        "害羞、小小聲",
        0.05,
    ),
    "sad": Emotion(
        3.0,
        lambda t: pose(z=-10, pitch=17, yaw=4 * _wave(t, 0.4), open_=95),
        "難過、語速慢一點",
        -0.2,
    ),
    "annoyed": Emotion(
        1.8,
        lambda t: pose(pitch=5, yaw=11 * _wave(t, 1.5), open_=40),
        "有點不服氣，但還是很可愛",
        -0.1,
    ),
    "sleepy": Emotion(
        3.4,
        lambda t: pose(
            z=-8, roll=6, pitch=12 + 6 * _wave(t, 0.35), open_=70
        ),
        "想睡覺、慵懶、慢慢地說",
        0.0,
    ),
}

DEFAULT_EMOTION = "calm"

# Held while the pet waits on something, instead of playing once.
# Antennas rest 10 degrees open, because they shake when exactly upright.
POSTURES: dict[str, Pose] = {
    "neutral": pose(open_=10),
    "listening": pose(x=4, roll=6, pitch=-3, open_=4),
    "thinking": pose(roll=-6, pitch=-8, yaw=8, open_=10, skew=20),
    "asleep": pose(z=-12, pitch=18, open_=110),
}
