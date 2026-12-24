from types import SimpleNamespace

import numpy as np
import pytest

from pet import devices

OWN = {"osxaudiosrc", "osxaudiosink"}


class Media:
    def __init__(self, sound=1e-4, picture=True):
        self.audio = None
        self.camera = SimpleNamespace()
        self.sound = sound
        self.picture = picture
        self.opened = False

    def start_playing(self):
        self.opened = True

    def get_audio_sample(self):
        return None if self.sound is None else np.full((160, 2), self.sound)

    def get_frame(self):
        return np.zeros((2, 2, 3)) if self.picture else None


@pytest.fixture
def run(monkeypatch):
    """Return the problems found, without waiting for real."""

    def run(media=None, opened=OWN, missing=(), denied=()):
        now = [0.0]

        def clock():
            now[0] += 0.01
            return now[0]

        monkeypatch.setattr(devices, "_opened", lambda media: set(opened))
        monkeypatch.setattr(devices, "_denied", lambda kind: kind in denied)
        try:
            devices.check(
                media or Media(), lambda kind: kind not in missing, clock, lambda s: None
            )
        except devices.DeviceError as e:
            return e.problems
        return []

    return run


def test_working_devices_pass(run):
    media = Media()

    assert run(media) == []
    assert media.opened


def test_the_computers_own_microphone_and_speaker_are_refused(run):
    media = Media()
    problems = run(media, opened={"autoaudiosrc", "autoaudiosink"})

    assert "robot's microphone was not found" in problems[0]
    assert "robot's speaker was not found" in problems[1]
    assert not media.opened


def test_every_missing_device_is_named(run):
    problems = run(missing=("Source", "Sink", "Video"))

    assert [w for p in problems for w in ("microphone", "speaker", "camera") if w in p] == [
        "microphone",
        "speaker",
        "camera",
    ]


@pytest.mark.parametrize(
    "media, denied, expected",
    [
        (Media(sound=0.0), (), "only silence"),
        (Media(sound=None), (), "could not be opened"),
        (Media(sound=0.0), ("soun",), "macOS does not allow this app to use the microphone"),
        (Media(picture=False), (), "no pictures arrive"),
        (Media(picture=False), ("vide",), "macOS does not allow this app to use the camera"),
    ],
)
def test_the_reason_is_given(run, media, denied, expected):
    problems = run(media, denied=denied)

    assert len(problems) == 1 and expected in problems[0]
