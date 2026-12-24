import pytest

from pet.emotions import EMOTIONS
from pet.models import language_of
from pet.script import Line, ReplyReader, system_prompt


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
