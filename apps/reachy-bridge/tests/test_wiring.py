import runpy
import threading

import pytest
from fastapi.testclient import TestClient

import server
from buddy.react import MOODS
from routes import EMOTION_CATEGORIES, PlayRequest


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


def test_emotion_still_plays_when_speech_generation_fails(monkeypatch):
    class FakeMini:
        def __init__(self):
            self.moves = []

        def play_move(self, move, **kwargs):
            self.moves.append(move)

        def goto_target(self, *args, **kwargs):
            pass

    class FakeEmotions:
        def get(self, name):
            return name

    def broken_speech(text):
        raise RuntimeError("no TTS engine")

    monkeypatch.setattr(server, "generate_speech", broken_speech)
    state = server.BridgeState()
    state.mini, state.emotions, state.running = FakeMini(), FakeEmotions(), True
    worker = threading.Thread(target=state._worker, daemon=True)
    worker.start()
    try:
        state.queue.put(PlayRequest(emotion="curious1", tts_text="hello"))
        state.queue.join()
    finally:
        state.running = False
        worker.join(timeout=5)

    assert state.mini.moves == ["curious1"]
    assert not state.emotion_playing.is_set()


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
