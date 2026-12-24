import pytest

from pet import person, script
from pet import settings as saved


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    monkeypatch.setattr(saved, "PATH", tmp_path / "pet.json")
    restart(monkeypatch)
    return tmp_path / "pet.json"


def restart(monkeypatch):
    monkeypatch.setattr(person, "_names", None)


@pytest.mark.parametrize(
    ("setting", "names"),
    [
        ("主人/Master", ("主人", "Master")),
        ("Boss", ("Boss", "Boss")),
        ("", ("", "")),
        ("[happy]老闆\n/", ("happy老闆", "happy老闆")),
    ],
)
def test_the_setting_names_the_person(monkeypatch, setting, names):
    monkeypatch.setenv("REACHY_PET_CALLS_ME", setting)
    assert person.names() == names


def test_the_pet_is_told_what_to_call_its_person(monkeypatch):
    assert "Master" in script.chat_prompt("Pip", "dry")
    monkeypatch.setenv("REACHY_PET_CALLS_ME", "")
    restart(monkeypatch)
    assert "Master" not in script.chat_prompt("Pip", "dry")


@pytest.mark.parametrize(
    ("setting", "said", "names"),
    [
        ("老闆", "以後叫我老闆。", ("老闆", "老闆")),
        ("老闆/Boss", "Please call me boss", ("老闆", "Boss")),
        ("", "不要再叫我主人了", ("", "")),
        ("", "Stop calling me Master", ("", "")),
    ],
)
def test_a_name_asked_for_is_kept_after_a_restart(monkeypatch, setting, said, names):
    monkeypatch.setenv("REACHY_PET_CALLS_ME", "大王")
    assert person.rename(setting, said)
    assert person.names() == names
    restart(monkeypatch)
    assert person.names() == names


@pytest.mark.parametrize(
    ("setting", "said"),
    [
        ("老闆", "今天老闆又罵人了"),
        ("笨蛋", "以後叫我老闆"),
        ("", "以後叫我老闆"),
        ("", "你好"),
    ],
)
def test_nothing_else_changes_the_name(settings, setting, said):
    assert not person.rename(setting, said)
    assert person.names() == ("主人", "Master")
    assert not settings.exists()


@pytest.mark.parametrize(
    ("line", "spoken"),
    [
        ("主人，你今天好嗎？", "你今天好嗎？"),
        ("主人你累了嗎？", "你累了嗎？"),
        ("主人今天辛苦了！", "你今天辛苦了！"),
        ("好的主人！", "好的！"),
        ("晚安，主人。", "晚安。"),
        ("對了主人，Claude Code 在等你！", "對了，Claude Code 在等你！"),
        ("我好想主人！", "我好想你！"),
        ("我陪主人聊天。", "我陪你聊天。"),
        ("好喔！主人，走吧！", "好喔！走吧！"),
        ("主人！", ""),
        ("Master, how are you?", "How are you?"),
        ("You did it, Master!", "You did it!"),
        ("Hello Master!", "Hello!"),
        ("Hey, Master, look!", "Hey, look!"),
        ("I'll master this.", "I'll master this."),
    ],
)
def test_a_line_without_the_name_still_reads_well(line, spoken):
    assert person.without_name(line) == spoken


def test_a_chosen_name_that_means_someone_else_stays(monkeypatch):
    monkeypatch.setenv("REACHY_PET_CALLS_ME", "老闆")
    assert person.without_name("老闆，休息一下吧，老闆！") == "休息一下吧！"
    assert person.without_name("你的老闆今天在嗎？") == "你的老闆今天在嗎？"


def test_the_name_is_used_only_now_and_then():
    now = [0.0]
    name = person.Sparingly(lambda: now[0])
    assert name.limit("主人，早安！") == "主人，早安！"
    assert name.limit("主人，吃飯了嗎？") == "吃飯了嗎？"
    assert not name.due
    now[0] += person.NAME_GAP + 1
    assert name.limit("主人，晚安！") == "主人，晚安！"


@pytest.mark.parametrize("content", ["", "[]", "{}", "\udcff"])
def test_a_broken_file_is_ignored(settings, content):
    settings.write_bytes(content.encode("utf-8", "surrogateescape"))
    assert person.names() == ("主人", "Master")


@pytest.mark.parametrize(
    ("said", "name"),
    [
        ("以後叫我老闆。", "老闆"),
        ("你可以叫我小美嗎？", "小美"),
        ("以後就叫我阿明好了", "阿明"),
        ("From now on, call me Captain.", "Captain"),
        ("Can you call me Boss from now on?", "Boss"),
        ("call me Sam", "Sam"),
        ("不要再叫我主人了。", ""),
        ("Stop calling me Master.", ""),
        ("明天早上七點叫我起床。", None),
        ("你可以叫我起床嗎？", None),
        ("我老闆今天又叫我加班。", None),
        ("你叫我什麼？", None),
        ("不要叫我去洗碗", None),
        ("Can you call me back?", None),
        ("Please call me at five.", None),
        ("你好", None),
    ],
)
def test_plain_requests_for_a_name(said, name):
    assert person.request(said) == name
