"""Startup check that the robot's own microphone, speaker and camera work.

The SDK quietly falls back to the computer's default microphone and speaker,
and a camera can open without ever giving a picture. The pet refuses to start
in either case, rather than listen or look through the wrong thing.
"""

import ctypes
import ctypes.util
import logging
import os
import platform
import time
from collections.abc import Callable
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

# For simulation, which has none of these devices.
ENABLED = os.environ.get("REACHY_PET_CHECK_DEVICES", "1") != "0"
SOUND_TIMEOUT = 12.0  # the sound pipeline alone can take 5 s to open
PICTURE_TIMEOUT = 10.0
_PICTURES = 3

_DEFAULTS = {"autoaudiosrc", "autoaudiosink"}
_MICROPHONES = {"osxaudiosrc", "pulsesrc", "alsasrc", "wasapi2src"}
_SPEAKERS = {"osxaudiosink", "pulsesink", "alsasink", "wasapi2sink"}


class DeviceError(RuntimeError):
    """One or more of the robot's own devices cannot be used."""

    def __init__(self, problems: list[str]) -> None:
        """Keep each problem, in words the person can act on."""
        super().__init__(" ".join(problems))
        self.problems = problems


def check(
    media: Any,
    find: Optional[Callable[[str], bool]] = None,
    clock: Callable[[], float] = time.monotonic,
    pause: Callable[[float], None] = time.sleep,
) -> None:
    """Raise DeviceError unless the robot's devices are found and working.

    Leaves the sound pipeline open, ready for the chat.
    """
    find = find or _found
    problems = _check_sound(media, find, clock, pause)
    problems += _check_camera(media, find, clock, pause)
    if problems:
        raise DeviceError(problems)
    logger.info("Devices: the robot's own microphone, speaker and camera work")


def _check_sound(
    media: Any,
    find: Callable[[str], bool],
    clock: Callable[[], float],
    pause: Callable[[float], None],
) -> list[str]:
    opened = _opened(media)
    problems = []
    for name, kind, wanted in (
        ("microphone", "Source", _MICROPHONES),
        ("speaker", "Sink", _SPEAKERS),
    ):
        # What the SDK opened counts, not only what is plugged in now.
        if not find(kind) or not opened & wanted or opened & _DEFAULTS:
            problems.append(
                f"The robot's {name} was not found. Check its USB cable and power."
            )
    if problems:
        return problems

    # Microphone and speaker share one pipeline: it only runs if both open.
    media.start_playing()
    deadline = clock() + SOUND_TIMEOUT
    any_data = False
    while clock() < deadline:
        sample = media.get_audio_sample()
        if sample is None:
            pause(0.02)
            continue
        any_data = True
        # A real microphone always has some noise; exact zeros mean a fault.
        if np.any(sample):
            return []
    if _denied("soun"):
        return [_permission("microphone")]
    if any_data:
        return [
            "The robot's microphone gives only silence. Unplug the robot, plug it "
            "back in and try again."
        ]
    return [
        "The robot's microphone or speaker could not be opened: no sound arrived. "
        "Close other apps that use them and try again."
    ]


def _check_camera(
    media: Any,
    find: Callable[[str], bool],
    clock: Callable[[], float],
    pause: Callable[[float], None],
) -> list[str]:
    if not find("Video"):
        if _denied("vide"):
            return [_permission("camera")]
        return ["The robot's camera was not found. Check its USB cable and power."]
    if media.camera is not None:
        deadline = clock() + PICTURE_TIMEOUT
        pictures = 0
        while clock() < deadline:
            if media.get_frame() is None:
                pause(0.02)
                continue
            pictures += 1
            if pictures >= _PICTURES:
                return []
    if _denied("vide"):
        return [_permission("camera")]
    return [
        "The robot's camera was found, but no pictures arrive. Another app may be "
        "using it, or GStreamer is not version 1.28.9."
    ]


def _permission(device: str) -> str:
    return (
        f"macOS does not allow this app to use the {device}. Allow it in System "
        f"Settings > Privacy & Security > {device.capitalize()}, then start again."
    )


def _found(kind: str) -> bool:
    """Whether one of the robot's devices is connected, by its name."""
    from reachy_mini.media.device_detection import get_audio_device, get_video_device

    if kind == "Video":
        return bool(get_video_device()[0])
    return get_audio_device(kind) is not None


def _opened(media: Any) -> set[str]:
    """Return the kinds of sound source and sink the SDK built."""
    pipeline = getattr(media.audio, "_pipeline", None)
    kinds: set[str] = set()
    if pipeline is None:
        return kinds
    for elements in (pipeline.iterate_sources(), pipeline.iterate_sinks()):
        while (element := elements.next()[1]) is not None:
            kinds.add(element.get_factory().get_name())
    return kinds


def _denied(media_type: str) -> bool:
    """Whether macOS refuses this app the camera ("vide") or microphone ("soun")."""
    if platform.system() != "Darwin":
        return False
    try:
        path = "/System/Library/Frameworks/AVFoundation.framework/AVFoundation"
        ctypes.CDLL(path)
        objc = ctypes.CDLL(ctypes.util.find_library("objc"))
        objc.objc_getClass.restype = objc.sel_registerName.restype = ctypes.c_void_p
        objc.objc_getClass.argtypes = objc.sel_registerName.argtypes = [ctypes.c_char_p]
        send = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
        text = ctypes.CFUNCTYPE(
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p
        )(send)(
            objc.objc_getClass(b"NSString"),
            objc.sel_registerName(b"stringWithUTF8String:"),
            media_type.encode(),
        )
        status = ctypes.CFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
        )(send)(
            objc.objc_getClass(b"AVCaptureDevice"),
            objc.sel_registerName(b"authorizationStatusForMediaType:"),
            text,
        )
    except Exception as e:
        logger.debug("Devices: permission unknown: %s", e)
        return False
    return status in (1, 2)  # restricted, denied
