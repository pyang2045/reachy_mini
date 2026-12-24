import pytest

from pet.emotions import EMOTIONS
from pet.script import Line, ReplyReader, language_of, system_prompt, with_feeling


def read(text, size=1):
    reader = ReplyReader()
    lines = []
    for i in range(0, len(text), size):
        lines += reader.feed(text[i : i + size])
    return lines + reader.finish()


@pytest.mark.parametrize("size", [1, 2, 3, 7, 100])
def test_a_reply_splits_the_same_however_it_arrives(size):
    assert read("[happy] 你回來啦！[curious] 今天過得怎麼樣？", size) == [
        Line("happy", "你回來啦！"),
        Line("curious", "今天過得怎麼樣？"),
    ]


def test_the_opening_line_starts_at_a_comma():
    reader = ReplyReader()

    assert reader.feed("[happy] 我今天一直在等你回來，") == [
        Line("happy", "我今天一直在等你回來，")
    ]
    # Later lines wait for the sentence to end.
    assert reader.feed("因為我真的有好多好多話，") == []


def test_a_very_short_opening_is_not_cut_off():
    assert read("[happy] 嗨，你好。") == [Line("happy", "嗨，你好。")]


def test_english_and_decimals():
    assert read("[proud] It is 3.5 degrees. Nice!") == [
        Line("proud", "It is 3.5 degrees."),
        Line("proud", "Nice!"),
    ]


def test_unknown_or_missing_tags_never_get_spoken():
    assert read("[dance] 好。") == [Line("calm", "好。")]
    assert read("【sad】好吧。") == [Line("sad", "好吧。")]


def test_only_speakable_text_is_kept():
    text = "".join(line.text for line in read("[happy] 太好了😀（揮揮天線）！"))
    assert text == "太好了！"


def test_a_reply_with_no_words_says_nothing():
    assert read("[happy] ……") == []


def test_the_prompt_offers_every_emotion():
    prompt = system_prompt("Pip", "調皮")

    assert "Pip" in prompt
    assert all(f"[{name}]" in prompt for name in EMOTIONS)


def test_mixed_lines_use_the_chinese_voice():
    assert language_of("這個 bug 好難") == "chinese"
    assert language_of("good morning") == "english"


def test_each_turn_asks_for_the_language_that_was_spoken():
    assert "Reply only in English" in with_feeling("How are you?", "calm")
    assert "繁體中文" in with_feeling("這個 bug 好難", "calm")


def test_stray_scripts_are_not_read_aloud():
    assert read("[happy] 今天สวัสดี天氣好。") == [Line("happy", "今天天氣好。")]


@pytest.mark.parametrize(
    "reply, spoken, lookup",
    [
        ("[weather: 台北]", [], ("weather", "台北")),
        ("[weather: ]", [], ("weather", "")),
        ("【Search：昨天 棒球！】後面", [], ("search", "昨天 棒球！")),
        ("[happy] 我看看。[search: 新聞]", ["我看看。"], ("search", "新聞")),
        ("[happy] 你好。", ["你好。"], None),
    ],
)
def test_a_lookup_request_is_never_spoken(reply, spoken, lookup):
    reader = ReplyReader()
    lines = [line for c in reply for line in reader.feed(c)] + reader.finish()

    assert [line.text for line in lines] == spoken
    assert reader.lookup == lookup


@pytest.mark.parametrize("size", [1, 3, 100])
def test_a_new_name_is_taken_out_of_the_reply(size):
    reader, text, lines = ReplyReader(), "[name: 老闆/Boss][happy] 好的，老闆！", []
    for i in range(0, len(text), size):
        lines += reader.feed(text[i : i + size])
    lines += reader.finish()

    assert reader.rename == "老闆/Boss"
    assert "".join(line.text for line in lines) == "好的，老闆！"
    assert lines[0].emotion == "happy"


def test_a_calm_mood_is_not_mentioned():
    assert "平靜" not in with_feeling("你好", "calm")
    assert "寂寞" in with_feeling("你好", "lonely")


def test_an_aside_with_commas_is_not_spoken():
    reader = ReplyReader()
    lines = []
    for piece in ["[calm] （頭微微垂下，天線輕輕", "搖晃，看著你）", "好，我安靜。"]:
        lines += reader.feed(piece)
    lines += reader.finish()
    assert [line.text for line in lines] == ["好，我安靜。"]


def test_a_line_does_not_start_with_the_comma_after_a_mark():
    reader = ReplyReader()
    lines = reader.feed("[name: 老闆]，以後就這樣囉！") + reader.finish()
    assert [line.text for line in lines] == ["以後就這樣囉！"]
