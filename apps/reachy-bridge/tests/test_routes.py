import pytest

from buddy.routes import BuddyService
from buddy.state import Persona, save_persona


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeClient:
    """Returns a canned structured response."""

    def __init__(self, text='{"line": "well then", "mood": "attention"}'):
        self._text = text
        self.calls = 0
        self.models = self

    def generate_content(self, **kwargs):
        self.calls += 1
        return type("R", (), {"text": self._text})()


@pytest.fixture
def persona_path(tmp_path):
    path = tmp_path / "buddy.json"
    save_persona(Persona("Pip", "dry", "2026-08-11T00:00:00Z"), path)
    return path


def build(persona_path, clock=None, busy=False, client=None):
    played = []
    service = BuddyService(
        enqueue=lambda category, tts_text: played.append((category, tts_text)),
        robot_busy=lambda: busy,
        client_factory=lambda: client or FakeClient(),
        clock=clock or FakeClock(),
        rand=lambda: 1.0,
        persona_path=persona_path,
    )
    return service, played


def failure_event(session="s1"):
    return {
        "hook_event_name": "PostToolUseFailure",
        "session_id": session,
        "tool_name": "Bash",
        "tool_input": {"command": "pytest"},
        "cwd": "/Users/x/git/reachy_mini",
    }


def test_dormant_without_persona(tmp_path):
    service, played = build(tmp_path / "absent.json")

    assert service.handle_event(failure_event()) == "dormant"
    assert played == []


def test_non_notable_event_is_ignored(persona_path):
    service, played = build(persona_path)

    assert service.handle_event(failure_event()) == "ignored"
    assert played == []


def test_third_failure_reacts_and_enqueues(persona_path):
    service, played = build(persona_path)
    service.handle_event(failure_event())
    service.handle_event(failure_event())

    assert service.handle_event(failure_event()) == "reacted"
    assert played == [("attention", "well then")]


def test_second_reaction_is_gated_by_cooldown(persona_path):
    service, played = build(persona_path)
    for _ in range(3):
        service.handle_event(failure_event())
    for _ in range(3):
        result = service.handle_event(failure_event())

    assert result == "gated"
    assert len(played) == 1


def test_robot_busy_gates(persona_path):
    service, played = build(persona_path, busy=True)
    for _ in range(3):
        result = service.handle_event(failure_event())

    assert result == "gated"
    assert played == []


def test_muted_gates(persona_path):
    service, played = build(persona_path)
    service.set_mute(True)
    for _ in range(3):
        result = service.handle_event(failure_event())

    assert result == "gated"
    assert played == []


def test_bad_model_output_produces_no_speech(persona_path):
    service, played = build(persona_path, client=FakeClient("{garbage"))
    for _ in range(3):
        service.handle_event(failure_event())

    assert played == []


def test_slot_is_released_after_failed_generation(persona_path):
    """A failed reaction must not wedge the pending slot forever."""
    clock = FakeClock()
    service, played = build(persona_path, clock=clock, client=FakeClient("{garbage"))
    for _ in range(3):
        service.handle_event(failure_event())

    clock.advance(10_000)
    service._client = FakeClient()
    for _ in range(3):
        service.handle_event(failure_event())

    assert len(played) == 1


def test_pet_bypasses_cooldown(persona_path):
    service, played = build(persona_path)
    for _ in range(3):
        service.handle_event(failure_event())

    assert service.pet() == "reacted"
    assert len(played) == 2


def test_pet_respects_mute(persona_path):
    service, played = build(persona_path)
    service.set_mute(True)

    assert service.pet() == "gated"


def test_multi_session_shares_cooldown(persona_path):
    service, played = build(persona_path)
    for session in ("s1", "s2", "s3"):
        for _ in range(3):
            service.handle_event(failure_event(session))

    assert len(played) == 1


def test_status_reports_hatched_and_name(persona_path):
    service, _ = build(persona_path)

    status = service.status()

    assert status["hatched"] is True
    assert status["name"] == "Pip"
    assert status["muted"] is False


def test_idle_sessions_are_evicted(persona_path):
    clock = FakeClock()
    service, _ = build(persona_path, clock=clock)
    service.handle_event(failure_event("old"))
    clock.advance(7201)
    service.handle_event(failure_event("new"))

    assert service.status()["sessions_tracked"] == 1


@pytest.mark.parametrize(
    ("name", "is_sent"),
    [
        ("projects/demo/s1.jsonl", True),
        ("projects/demo/notes.txt", False),
        ("secret.jsonl", False),
        ("projects/../secret.jsonl", False),
        ("projects/demo/link.jsonl", False),
    ],
)
def test_only_claude_transcripts_reach_gemini(
    persona_path, tmp_path, monkeypatch, name, is_sent
):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    demo = tmp_path / "projects" / "demo"
    demo.mkdir(parents=True)
    for path in (demo / "s1.jsonl", demo / "notes.txt", tmp_path / "secret.jsonl"):
        path.write_text("CONTENTS")
    (demo / "link.jsonl").symlink_to(tmp_path / "secret.jsonl")

    prompts = []

    class Recorder(FakeClient):
        def generate_content(self, **kwargs):
            prompts.append(kwargs["contents"])
            return super().generate_content(**kwargs)

    service, played = build(persona_path, client=Recorder())
    event = {**failure_event(), "transcript_path": str(tmp_path / name)}
    for _ in range(3):
        service.handle_event(event)

    assert len(played) == 1
    assert ("CONTENTS" in prompts[0]) is is_sent
