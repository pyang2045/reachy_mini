import sys
import time
import types
from types import SimpleNamespace

import numpy as np
import pytest

from pet import apple, models, script


class TooLong(Exception):
    pass


class Blocked(Exception):
    pass


class Refused(Exception):
    pass


class FakeSession:
    made: list["FakeSession"] = []
    script: list = []

    def __init__(self, instructions, model):
        self.instructions = instructions
        self.asked = []
        self.finished = 0
        FakeSession.made.append(self)

    async def stream_response(self, text, options=None):
        self.asked.append(text)
        reply = FakeSession.script.pop(0)
        if isinstance(reply, Exception):
            raise reply
        for i in range(1, len(reply) + 1):
            yield "".join(reply[:i])
        self.finished += 1


@pytest.fixture
def sdk(monkeypatch):
    FakeSession.made, FakeSession.script = [], []
    fake = types.ModuleType("apple_fm_sdk")
    fake.state = (True, None)
    fake.SystemLanguageModel = lambda: SimpleNamespace(is_available=lambda: fake.state)
    fake.LanguageModelSession = FakeSession
    fake.GenerationOptions = lambda **options: options
    fake.ExceededContextWindowSizeError = TooLong
    fake.GuardrailViolationError = Blocked
    fake.RefusalError = Refused
    monkeypatch.setitem(sys.modules, "apple_fm_sdk", fake)
    return fake


def test_streams_only_what_is_new(sdk):
    FakeSession.script = [["[happy] 你好", "！", "今天好嗎？"]]
    assert list(apple.Brain().reply("sys", "嗨", 160)) == [
        "[happy] 你好", "！", "今天好嗎？",
    ]  # fmt: skip


def test_one_conversation_until_forgotten(sdk):
    FakeSession.script = [["一"], ["二"], ["三"], ["四"]]
    brain = apple.Brain()
    list(brain.reply("sys", "a", 160))
    list(brain.reply("sys", "b", 160))
    assert list(brain.stream("other", "aside", 160)) == ["三"]
    assert FakeSession.made[0].asked == ["a", "b"]
    brain.forget()
    list(brain.reply("sys", "c", 160))
    assert FakeSession.made[-1].asked == ["c"]


def test_an_interrupted_reply_is_still_read_to_its_end(sdk):
    FakeSession.script = [["一", "二", "三"], ["四"]]
    brain = apple.Brain()
    reply = brain.reply("sys", "a", 160)
    assert next(reply) == "一"
    reply.close()
    assert list(brain.reply("sys", "b", 160)) == ["四"]
    assert len(FakeSession.made) == 1
    assert FakeSession.made[0].finished == 2


def test_a_full_conversation_starts_over_and_still_answers(sdk):
    FakeSession.script = [["一"], TooLong(), ["二"]]
    brain = apple.Brain()
    list(brain.reply("sys", "a", 160))
    assert list(brain.reply("sys", "b", 160)) == ["二"]
    assert FakeSession.made[1].asked == ["b"]


def test_a_long_conversation_starts_over_before_it_is_full(sdk):
    FakeSession.script = [["一"], ["二"]]
    brain = apple.Brain()
    list(brain.reply("sys", "a" * apple.MAX_CONVERSATION_CHARS, 160))
    list(brain.reply("sys", "b", 160))
    assert len(FakeSession.made) == 2


@pytest.mark.parametrize("error", [Blocked(), Refused()])
def test_a_refusal_is_spoken_and_then_forgotten(sdk, error):
    FakeSession.script = [error, ["好"]]
    brain = apple.Brain()
    said = "".join(brain.reply("sys", script.with_feeling("Tell me", "calm"), 160))
    assert said.startswith("[confused] I'm not sure")
    assert list(brain.reply("sys", "b", 160)) == ["好"]
    assert len(FakeSession.made) == 2


def test_a_refusal_about_facts_is_spoken_too(sdk):
    FakeSession.script = [Blocked()]
    said = "".join(apple.Brain().stream("sys", script.from_facts("新聞？", "x"), 160))
    assert "這個我不太會回答" in said


def test_a_silent_model_does_not_hang_the_pet(sdk, monkeypatch):
    monkeypatch.setattr(apple, "PATIENCE", 0.05)
    brain = apple.Brain()
    FakeSession.script = [["一"], ["二"]]
    list(brain.reply("sys", "a", 160))
    brain._turn.acquire()  # as if the last reply never ended
    with pytest.raises(TimeoutError):
        list(brain.reply("sys", "a", 160))


def test_says_what_to_do_when_the_model_is_not_there(sdk, monkeypatch):
    sdk.state = (False, SimpleNamespace(name="MODEL_NOT_READY"))
    with pytest.raises(apple.Unavailable, match="Try again later"):
        apple.check()
    monkeypatch.setitem(sys.modules, "apple_fm_sdk", None)
    with pytest.raises(apple.Unavailable, match="pip install apple-fm-sdk"):
        apple.check()


def test_the_setting_is_checked(sdk, monkeypatch):
    sdk.state = (False, SimpleNamespace(name="MODEL_NOT_READY"))
    monkeypatch.setattr(models, "BRAIN", "qwen")
    models.check_brain()  # Apple's model does not matter then
    monkeypatch.setattr(models, "BRAIN", "apple")
    with pytest.raises(apple.Unavailable):
        models.check_brain()
    monkeypatch.setattr(models, "BRAIN", "aple")
    with pytest.raises(apple.Unavailable, match="use qwen or apple"):
        models.check_brain()


def test_apple_chats_and_qwen_looks(sdk):
    pet = object.__new__(models.LocalModels)
    pet._apple = apple.Brain()
    pet._cache = None
    pet._eyes = SimpleNamespace(look=lambda *a: iter(["貓"]))
    FakeSession.script = [["甲"], ["乙"], ["丙"]]
    assert list(pet.reply("sys", "a")) == ["甲"]
    assert list(pet.stream("sys", "a")) == ["乙"]
    assert pet.complete("sys", "a") == "丙"
    assert list(pet.look("sys", "a", np.zeros((2, 2, 3), np.uint8))) == ["貓"]


def test_marks_the_model_makes_up_are_not_spoken():
    reader = script.ReplyReader()
    lines = reader.feed("[calm] 現在是[time: 18:32]六點半喔。") + reader.finish()
    assert [line.text for line in lines] == ["現在是六點半喔。"]


def test_the_pet_stops_before_reaching_for_the_robot(sdk, monkeypatch):
    import server

    sdk.state = (False, SimpleNamespace(name="APPLE_INTELLIGENCE_NOT_ENABLED"))
    monkeypatch.setattr(models, "BRAIN", "apple")
    monkeypatch.setattr(server, "ReachyMini", None)
    with pytest.raises(apple.Unavailable, match="Turn on Apple Intelligence"):
        server.BridgeState().start()


def test_the_sample_replies_are_left_out(sdk):
    FakeSession.script = [["好"]]
    system = script.chat_prompt("Reachy", script.DEFAULT_PERSONALITY, sight=True)
    assert "我就知道你可以" in system
    list(apple.Brain().reply(system, "嗨", 160))
    given = FakeSession.made[0].instructions
    assert "對方說「" not in given and "You are back" not in given
    assert "[excited]" in given and "只說會唸出來的話" in given and "[look:" in given


def test_wakes_a_resting_model_once_and_apart_from_the_conversation(sdk, monkeypatch):
    FakeSession.script = [["H"], ["好"]]
    brain = apple.Brain()
    brain.wake()
    brain.wake()  # it is already waking up
    for _ in range(100):
        if FakeSession.made and FakeSession.made[0].finished:
            break
        time.sleep(0.01)
    assert len(FakeSession.made) == 1
    assert list(brain.reply("sys", "a", 160)) == ["好"]
    brain.wake()  # just used
    assert [s.asked for s in FakeSession.made] == [["Hi"], ["a"]]
