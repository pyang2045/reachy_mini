import pytest
from fastapi.testclient import TestClient

import server


def test_import_server_succeeds():
    """Regression guard: a circular import here broke once, only visible
    under `python server.py`, invisible to a suite that never imports it."""
    assert server.app is not None


def test_buddy_routes_are_registered():
    paths = {r.path for r in server.app.routes}
    for path in ("/buddy/event", "/buddy/pet", "/buddy/hatch", "/buddy/mute", "/buddy/status"):
        assert path in paths


def test_pre_existing_bridge_routes_are_registered():
    paths = {r.path for r in server.app.routes}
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
