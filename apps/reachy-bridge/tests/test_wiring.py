import runpy
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

import server
from buddy.react import MOODS
from pet.emotions import EMOTIONS
from pet.motion import MotionMixer
from routes import EMOTION_CATEGORIES, PlayRequest
from voice_chat import VoiceUnavailable


def test_import_server_succeeds():
    """Regression guard: a circular import here broke once, only visible
    under `python server.py`, invisible to a suite that never imports it."""
    assert server.app is not None


def test_buddy_routes_are_registered():
    paths = server.app.openapi()["paths"]
    for path in ("/buddy/event", "/buddy/pet", "/buddy/hatch", "/buddy/mute", "/buddy/status"):
        assert path in paths


def test_pre_existing_bridge_routes_are_registered():
    paths = server.app.openapi()["paths"]
    for path in (
        "/play",
        "/status",
        "/emotions",
        "/tracking/status",
        "/tracking/enable",
        "/tracking/disable",
        "/voice-chat/status",
        "/voice-chat/start",
        "/voice-chat/pause",
        "/voice-chat/stop",
    ):
        assert path in paths


@pytest.fixture
def client():
    # BridgeState.start() never ran (that's what would touch hardware), so
    # buddy.routes._service is still None here, same as at bare import time.
    return TestClient(server.app)


def test_buddy_event_reports_unavailable_when_service_not_started(client):
    response = client.post("/buddy/event", json={})
    assert response.status_code == 200
    assert response.json() == {"status": "unavailable"}


def test_buddy_pet_reports_unavailable_when_service_not_started(client):
    response = client.post("/buddy/pet")
    assert response.status_code == 200
    assert response.json() == {"status": "unavailable"}


def test_buddy_hatch_reports_unavailable_when_service_not_started(client):
    response = client.post("/buddy/hatch")
    assert response.status_code == 200
    assert response.json() == {"status": "unavailable"}


def test_buddy_mute_reports_unavailable_when_service_not_started(client):
    response = client.post("/buddy/mute", json={"muted": True})
    assert response.status_code == 200
    assert response.json() == {"status": "unavailable"}


def test_buddy_status_reports_dormant_shape_when_service_not_started(client):
    # /buddy/status has no _service-is-None case matching {"status": ...};
    # it returns its own dormant shape instead. Assert what it actually does.
    response = client.get("/buddy/status")
    assert response.status_code == 200
    assert response.json() == {"hatched": False, "active": False, "muted": False}


def test_buddy_moods_match_the_bridge_emotion_categories():
    # A mood the worker cannot resolve would speak with no body language.
    assert set(MOODS) == set(EMOTION_CATEGORIES)
    assert set(server.VOICE_EMOTIONS) == set(EMOTION_CATEGORIES)
    assert set(server.VOICE_EMOTIONS.values()) <= set(EMOTIONS)


class FakeMove:
    duration = 0.1
    sound_path = None

    def evaluate(self, t):
        return np.eye(4), [0.0, 0.0], 0.0


class FakeVoice:
    """Speaks for as long as `spoken` is unset."""

    busy = False
    ready = True

    def __init__(self, unavailable=False):
        self.said = []
        self.spoken = Future()
        self._unavailable = unavailable

    def say(self, text, emotion):
        if self._unavailable:
            raise VoiceUnavailable("not installed")
        self.said.append((text, emotion))
        return self.spoken


@pytest.fixture
def bridge():
    state = server.BridgeState()
    state.mini = SimpleNamespace(media=None, set_target=lambda **kwargs: None)
    state.mixer = MotionMixer(state.mini)
    state.mixer._thread = threading.Thread(target=state.mixer._run, daemon=True)
    state.mixer._thread.start()
    state.emotions = SimpleNamespace(get=lambda name: FakeMove())
    yield state
    state.mixer.stop()


def test_the_robot_moves_while_it_is_still_talking(bridge):
    bridge.voice_chat = FakeVoice()
    request = PlayRequest(emotion="curious1", tts_text="hello", category="attention")
    worker = threading.Thread(target=bridge._perform, args=(request, "curious1"))
    worker.start()
    deadline = time.monotonic() + 2
    while not bridge.mixer.playing_move and time.monotonic() < deadline:
        time.sleep(0.005)

    assert bridge.mixer.playing_move
    assert not bridge.voice_chat.spoken.done()
    assert bridge.voice_chat.said == [("hello", "curious")]

    bridge.voice_chat.spoken.set_result(None)
    worker.join(timeout=3)
    assert not worker.is_alive()
    assert not bridge.emotion_playing.is_set()


def test_emotion_still_plays_when_there_is_no_voice_at_all(bridge, monkeypatch):
    def no_say(text):
        raise RuntimeError("no TTS engine")

    monkeypatch.setattr(server, "tts_local", no_say)
    bridge.voice_chat = FakeVoice(unavailable=True)
    played = []
    play = bridge.mixer.play
    bridge.mixer.play = lambda move: played.append(move) or play(move)

    bridge._perform(PlayRequest(emotion="curious1", tts_text="hello"), "curious1")

    assert len(played) == 1
    assert not bridge.emotion_playing.is_set()


def test_the_pet_never_falls_back_to_the_robotic_voice(bridge, monkeypatch):
    monkeypatch.setattr(
        server, "tts_local", lambda text: pytest.fail("used the fallback voice")
    )
    bridge.voice_chat = FakeVoice(unavailable=True)

    bridge._perform(PlayRequest(tts_text="hi", event="buddy"), None)


def test_a_feeling_is_spoken_in_one_line(bridge, monkeypatch):
    monkeypatch.setattr(server, "load_persona", lambda: None)
    voice = bridge.voice_chat = FakeVoice()
    voice.think = lambda system, prompt: "[sad] 好安靜喔。[happy] 還有第二句。"

    bridge._share_feeling("lonely")

    assert voice.said == [("好安靜喔。", "sad")]


@pytest.mark.parametrize(
    ("env", "expected"), [(None, "127.0.0.1"), ("0.0.0.0", "0.0.0.0")]
)
def test_bridge_only_listens_locally_unless_told_otherwise(monkeypatch, env, expected):
    if env is None:
        monkeypatch.delenv("REACHY_BRIDGE_HOST", raising=False)
    else:
        monkeypatch.setenv("REACHY_BRIDGE_HOST", env)
    seen = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **kwargs: seen.update(kwargs))

    runpy.run_path(server.__file__, run_name="__main__")

    assert seen["host"] == expected


def test_hook_reactions_do_not_cut_into_a_chat(client, monkeypatch):
    chat = SimpleNamespace(in_conversation=True)
    state = server.BridgeState()
    state.voice_chat = chat
    monkeypatch.setattr("routes._state", state)

    def play(**request):
        return client.post("/play", json=request).json()["status"]

    assert play(category="success") == "skipped"
    assert play(category="attention", tts_text="I need you") == "queued"
    chat.in_conversation = False
    assert play(category="success") == "queued"


def test_the_pet_does_not_start_without_the_robots_devices(monkeypatch):
    closed = []
    robot = SimpleNamespace(media=None, __exit__=lambda *_: closed.append(True))
    state = server.BridgeState()

    def refuse(media):
        raise server.devices.DeviceError(["The robot's camera was not found."])

    monkeypatch.setattr(server, "state", state)
    monkeypatch.setattr(server, "ReachyMini", lambda **_: robot)
    monkeypatch.setattr(server.devices, "check", refuse)

    with pytest.raises(server.devices.DeviceError, match="camera"):
        with TestClient(server.app):
            pass
    assert closed and state.mixer is None
