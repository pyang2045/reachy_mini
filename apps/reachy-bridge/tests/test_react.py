import json

from buddy.react import (
    MOODS,
    REASON_BLURBS,
    build_prompt,
    generate_reaction,
    hatch_persona,
    parse_reaction,
    read_transcript_tail,
)
from buddy.state import Persona
from buddy.tracker import Signal

PERSONA = Persona("Pip", "dry and fatalistic", "2026-08-11T14:22:00Z")


def test_parse_accepts_valid_reaction():
    raw = json.dumps({"line": "third time, huh", "mood": "attention"})

    assert parse_reaction(raw) == ("third time, huh", "attention")


def test_parse_rejects_overlong_line():
    raw = json.dumps({"line": "x" * 121, "mood": "success"})

    assert parse_reaction(raw) is None


def test_parse_accepts_line_at_exactly_the_cap():
    raw = json.dumps({"line": "x" * 120, "mood": "success"})

    assert parse_reaction(raw) is not None


def test_parse_rejects_unknown_mood():
    raw = json.dumps({"line": "hi", "mood": "smug"})

    assert parse_reaction(raw) is None


def test_parse_rejects_malformed_json():
    assert parse_reaction("{not json") is None


def test_parse_rejects_missing_field():
    assert parse_reaction(json.dumps({"line": "hi"})) is None


def test_parse_rejects_empty_line():
    assert parse_reaction(json.dumps({"line": "  ", "mood": "idle"})) is None


def test_all_moods_are_accepted():
    for mood in MOODS:
        raw = json.dumps({"line": "ok", "mood": mood})
        assert parse_reaction(raw) == ("ok", mood)


def test_prompt_includes_persona_and_reason():
    prompt = build_prompt(
        PERSONA, Signal("fail_streak", {"count": 3}), "some transcript"
    )

    assert "Pip" in prompt
    assert "dry and fatalistic" in prompt
    assert "fail_streak" in prompt


def test_prompt_includes_project_when_given():
    prompt = build_prompt(PERSONA, Signal("end_of_turn"), "t", project="reachy_mini")

    assert "reachy_mini" in prompt


def test_prompt_omits_project_when_absent():
    prompt = build_prompt(PERSONA, Signal("end_of_turn"), "t")

    assert "reachy_mini" not in prompt


def test_transcript_tail_returns_last_n_chars(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("a" * 100 + "TAIL")

    assert read_transcript_tail(str(path), limit=4) == "TAIL"


def test_transcript_tail_handles_missing_file():
    assert read_transcript_tail("/nonexistent/path") == ""


def test_transcript_tail_handles_none():
    assert read_transcript_tail(None) == ""


class FakeClient:
    """Minimal fake Gemini client for testing hatch_persona."""

    def __init__(self, text):
        self._text = text
        self.models = self

    def generate_content(self, **kwargs):
        """Return a fake response with the configured text."""
        return type("R", (), {"text": self._text})()


def test_hatch_returns_persona_from_valid_json():
    client = FakeClient(json.dumps({"name": "Pip", "personality": "dry"}))

    result = hatch_persona(client)

    assert result is not None
    assert result.name == "Pip"
    assert result.personality == "dry"


def test_hatch_returns_none_on_empty_name():
    client = FakeClient(json.dumps({"name": "  ", "personality": "dry"}))

    result = hatch_persona(client)

    assert result is None


def test_hatch_returns_none_on_empty_personality():
    client = FakeClient(json.dumps({"name": "Pip", "personality": "  "}))

    result = hatch_persona(client)

    assert result is None


def test_hatch_truncates_overlong_fields():
    client = FakeClient(
        json.dumps(
            {
                "name": "x" * 50,
                "personality": "y" * 300,
            }
        )
    )

    result = hatch_persona(client)

    assert result is not None
    assert len(result.name) == 32
    assert len(result.personality) == 200


def test_hatch_returns_none_on_malformed_json():
    client = FakeClient("{garbage")

    result = hatch_persona(client)

    assert result is None


def test_generation_leaves_room_for_thinking_tokens():
    client = FakeClient(json.dumps({"line": "hm", "mood": "idle"}))
    seen = {}
    original = client.models.generate_content

    def record(**kwargs):
        seen.update(kwargs)
        return original(**kwargs)

    client.models = type("M", (), {"generate_content": staticmethod(record)})()

    assert generate_reaction(client, PERSONA, Signal("pet"), "") == ("hm", "idle")
    # A cap near the visible answer's size gets spent on thinking instead.
    assert seen["config"].max_output_tokens >= 1024


def test_every_reason_has_a_plain_language_blurb():
    reasons = {
        "fail_streak",
        "repeat_edit",
        "long_turn",
        "red_to_green",
        "end_of_turn",
        "pet",
    }

    assert reasons <= set(REASON_BLURBS)
