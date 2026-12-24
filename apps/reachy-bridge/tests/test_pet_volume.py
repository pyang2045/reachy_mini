from types import SimpleNamespace

import pytest

from pet import person, settings, volume
from pet.script import ReplyReader


class Speaker:
    def __init__(self, level, name="Reachy Mini Audio"):
        self.level = level
        self.output_device = SimpleNamespace(name=name)

    def get_output_volume(self):
        return self.level

    def set_output_volume(self, level):
        self.level = level
        return True


@pytest.fixture
def speaker(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "PATH", tmp_path / "pet.json")
    speaker = Speaker(60)
    monkeypatch.setattr(
        "reachy_mini.daemon.app.routers.volume_control.create_volume_control",
        lambda: speaker,
    )
    return speaker


@pytest.mark.parametrize(
    ("ask", "said", "level"),
    [
        ("-", "小聲一點", 45),
        ("+", "Speak louder please", 75),
        ("50", "音量調到五十", 50),
        ("5", "音量調到五", volume.QUIETEST),
        ("0", "最小聲", volume.QUIETEST),
        ("999", "最大聲", 100),
    ],
)
def test_a_new_volume_is_kept_after_a_restart(speaker, ask, said, level):
    assert volume.change(ask, said) == "done"
    assert speaker.level == level
    speaker.level = 90
    volume.restore()
    assert speaker.level == level


def test_silence_on_request_ends_with_a_restart(speaker):
    volume.change("40", "音量四十")
    assert volume.change("0", "請你靜音") == "done"
    assert speaker.level == 0
    assert volume.change("+", "大聲一點") == "done"
    assert speaker.level == volume.QUIETEST
    speaker.level = 0
    volume.restore()
    assert speaker.level == volume.QUIETEST


def test_the_ends_of_the_range_are_reported(speaker):
    speaker.level = 100
    assert volume.change("+", "大聲一點") == "loudest"
    speaker.level = volume.QUIETEST
    assert volume.change("-", "小聲一點") == "quietest"


@pytest.mark.parametrize(("ask", "said"), [("+", "你好"), ("loud", "大聲一點")])
def test_nothing_else_changes_the_volume(speaker, ask, said):
    assert volume.change(ask, said) is None
    assert speaker.level == 60


def test_the_computers_own_speaker_is_never_touched(speaker):
    speaker.output_device = SimpleNamespace(name="Mac mini Speakers")
    assert volume.current() is None
    assert volume.change("+", "大聲一點") == "failed"
    assert volume.change("30", "音量三十") == "failed"
    settings.save("volume", 30)
    volume.restore()
    assert speaker.level == 60


def test_name_and_volume_are_kept_together(speaker, monkeypatch):
    monkeypatch.setattr(person, "_names", None)
    volume.change("50", "音量五十")
    person.rename("老闆", "叫我老闆")
    volume.change("70", "音量七十")
    monkeypatch.setattr(person, "_names", None)
    assert person.names()[0] == "老闆"
    assert settings.load("volume") == 70
    monkeypatch.setattr(person, "_names", None)


@pytest.mark.parametrize("ask", ["+", "-", "50", "50%"])
def test_the_volume_is_taken_out_of_the_reply(ask):
    reader = ReplyReader()
    lines = []
    for letter in f"[volume: {ask}][happy] 好喔！":
        lines += reader.feed(letter)
    lines += reader.finish()
    assert reader.volume == ask.rstrip("%")
    assert [line.text for line in lines] == ["好喔！"]
