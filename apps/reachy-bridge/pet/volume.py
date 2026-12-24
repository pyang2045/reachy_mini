"""How loud the robot's own speaker is, which its person can change by asking."""

import logging
import re
from typing import Any, Optional

from . import settings

logger = logging.getLogger(__name__)

STEP = 15  # points out of 100 for "a bit louder"
QUIETEST = 20  # still audible; lower only when asked for silence

_ABOUT = re.compile(
    r"音量|聲|声|安靜|安静|吵|聽不|听不|volume|loud|quiet|soft|mute|silen|noisy"
    r"|hear you|turn .*(up|down)|speak up",
    re.I,
)
_SILENCE = re.compile(
    r"靜音|静音|(不要|別|别|不准).{0,3}(出聲|出声|說話|说话|講話)|安靜|安静|關掉|关掉"
    r"|mute|silen|be quiet|volume.*(zero|off)|音量.*(零|0)",
    re.I,
)


def about(said: str) -> bool:
    """Whether the person's words are about how loud something is."""
    return bool(_ABOUT.search(said) or _SILENCE.search(said))


def _speaker() -> Optional[Any]:
    """Return control of the robot's speaker, never of the computer's own."""
    from reachy_mini.daemon.app.routers.volume_control import (
        SOUND_CARD_NAMES,
        create_volume_control,
    )

    # Found anew each time: replugging the robot changes the device.
    control = create_volume_control()
    # Without the robot's sound card this controls the computer's own speaker.
    name = str(control.output_device.name).lower()
    return control if any(card in name for card in SOUND_CARD_NAMES) else None


def current() -> Optional[int]:
    """Return the volume from 0 to 100, or None if it cannot be read."""
    try:
        speaker = _speaker()
        level = speaker.get_output_volume() if speaker else -1
    except Exception as e:
        logger.warning("Cannot read the speaker's volume: %s", e)
        return None
    return level if level >= 0 else None


def _set(level: int) -> bool:
    try:
        speaker = _speaker()
        if speaker is None or not speaker.set_output_volume(level):
            logger.warning("Cannot set the robot's speaker volume")
            return False
    except Exception as e:
        logger.warning("Cannot set the robot's speaker volume: %s", e)
        return False
    logger.info("Speaker volume: %d%%", level)
    return True


def restore() -> None:
    """Go back to the volume that was last asked for, if any."""
    level = settings.load("volume")
    if isinstance(level, int) and QUIETEST <= level <= 100:
        _set(level)


def change(ask: str, said: str) -> Optional[str]:
    """Do what the language model understood, if the person's words agree.

    `ask` is "+", "-" or a level. Returns "done", "loudest", "quietest" or
    "failed", or None if nothing was asked for.
    """
    asked = re.fullmatch(r"([+-])|(\d{1,3})\s*%?", ask.strip())
    if asked is None or not about(said):
        return None
    if asked[1]:
        now = current()
        if now is None:
            return "failed"
        if asked[1] == "+" and now >= 100:
            return "loudest"
        if asked[1] == "-" and now <= QUIETEST:
            return "quietest"
        level = now + STEP if asked[1] == "+" else now - STEP
    else:
        level = int(asked[2])
        if level == 0 and _SILENCE.search(said):
            # Not kept: a pet that starts up mute would seem broken.
            return "done" if _set(0) else "failed"
    level = max(QUIETEST, min(100, level))
    if not _set(level):
        return "failed"
    settings.save("volume", level)
    return "done"
