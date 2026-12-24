import pytest

from pet import sight


@pytest.mark.parametrize(
    "said",
    [
        "你看到什麼？", "你看得到我嗎？", "你現在能看見什麼", "我手上拿的是什麼？",
        "我手上有幾根手指", "你覺得我今天穿得怎麼樣？", "看一下這個", "幫我唸一下這上面寫什麼。",
        "What do you see?", "What am I holding?", "How do I look?",
    ],
)  # fmt: skip
def test_plain_questions_about_the_view(said):
    assert sight.request(said)


@pytest.mark.parametrize(
    "said",
    [
        "你今天過得怎麼樣？", "我看到一部很好看的電影。", "明天台北會下雨嗎？",
        "你昨天看了什麼電影", "What is the latest iPhone?", "我穿外套出門會太熱嗎，今天氣溫幾度",
    ],
)  # fmt: skip
def test_other_talk_does_not_make_it_look(said):
    assert not sight.request(said)
