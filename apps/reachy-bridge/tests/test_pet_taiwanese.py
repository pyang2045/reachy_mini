"""Asking for Taiwanese, and getting text ready for its voice."""

import pytest

from pet import taiwanese


@pytest.mark.parametrize(
    "said, asked",
    [
        ("跟我說台語", "on"),
        ("你以後都說台語好不好", "on"),
        ("說台語。", "on"),
        ("我們來切換成台語", "on"),
        ("Speak Taiwanese to me", "on"),
        ("「謝謝」的台語怎麼說？", "once"),
        ("用台語跟我說早安", "once"),
        ("你會說台語嗎？", "once"),
        ("How do you say good night in Taiwanese?", "once"),
        ("不要說台語了", "off"),
        ("換回國語", "off"),
        ("說中文就好", "off"),
        ("Go back to Mandarin", "off"),
        ("我阿嬤只會說台語", None),
        ("我今天聽了一首台語歌", None),
        ("你的中文說得真好", None),
        ("我在台灣", None),
    ],
)
def test_it_changes_language_only_when_asked(said, asked):
    assert taiwanese.request(said) == asked


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("現在19:25", "現在十九點二十五分"),
        ("8:00見", "八點見"),
        ("23°C，降雨機率80%", "二十三度，降雨機率百分之八十"),
        ("2026年12月", "二零二六年十二月"),
        ("1,050元", "一千零五十元"),
        ("股價105.5", "股價一百零五點五"),
        ("20500人", "二萬零五百人"),
        ("打0912", "打零九一二"),
        ("GPT5和M4", "GPT5和M4"),
        ("沒有數字", "沒有數字"),
    ],
)
def test_numbers_become_words(written, spoken):
    assert taiwanese.spell_numbers(written) == spoken


@pytest.mark.parametrize(
    "poj, tailo",
    [
        ("Góa chin hoaⁿ-hí", "Guá tsin huann-hí"),
        ("chhut-mn̂g", "tshut-mn̂g"),
        ("gōa-kháu lo̍h-hō͘", "guā-kháu lo̍h-hōo"),
        ("lêng-kham", "lîng-kham"),
        ("sek-sāi", "sik-sāi"),
        ("bōe-hiáu", "buē-hiáu"),
        ("chúi", "tsuí"),
        ("chiú", "tsiú"),
        ("m̄-sī", "m̄-sī"),
        ("Guá tsit-má tsiok huann-hí", "Guá tsit-má tsiok huann-hí"),
    ],
)
def test_romanization_is_respelled_for_the_voice(poj, tailo):
    assert taiwanese.tailo(poj) == tailo


def test_a_translation_with_leftover_hanzi_is_not_read():
    assert taiwanese.usable("Lí hó!")
    assert not taiwanese.usable("Lí 好")
    assert not taiwanese.usable("。")
