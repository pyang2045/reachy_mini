import json
from unittest import mock

from buddy.state import Persona, load_persona, save_persona, set_muted


def test_load_returns_none_when_absent(tmp_path):
    assert load_persona(tmp_path / "nope.json") is None


def test_save_then_load_roundtrips(tmp_path):
    path = tmp_path / "buddy.json"
    save_persona(Persona("Pip", "dry and fatalistic", "2026-08-11T14:22:00Z"), path)

    loaded = load_persona(path)

    assert loaded == Persona("Pip", "dry and fatalistic", "2026-08-11T14:22:00Z", False)


def test_load_returns_none_on_corrupt_file(tmp_path):
    path = tmp_path / "buddy.json"
    path.write_text("{not json")

    assert load_persona(path) is None


def test_load_returns_none_on_missing_required_field(tmp_path):
    path = tmp_path / "buddy.json"
    path.write_text(json.dumps({"name": "Pip"}))

    assert load_persona(path) is None


def test_set_muted_persists(tmp_path):
    path = tmp_path / "buddy.json"
    save_persona(Persona("Pip", "dry", "2026-08-11T14:22:00Z"), path)

    set_muted(True, path)

    assert load_persona(path).muted is True


def test_set_muted_is_noop_without_persona(tmp_path):
    assert set_muted(True, tmp_path / "nope.json") is None


def test_load_returns_none_on_non_utf8_bytes(tmp_path):
    path = tmp_path / "buddy.json"
    path.write_bytes(b"\xff\xfe\x00binary")

    assert load_persona(path) is None


def test_set_muted_returns_none_when_save_fails(tmp_path):
    path = tmp_path / "buddy.json"
    save_persona(Persona("Pip", "dry", "2026-08-11T14:22:00Z"), path)

    with mock.patch("buddy.state.save_persona", side_effect=OSError("Permission denied")):
        result = set_muted(True, path)

    assert result is None
