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


def test_lines_go_through_hanzi_and_numbers_through_the_dictionary():
    answers = {
        ("別擔心", "HAN"): "免煩惱",
        ("免煩惱", "POJ"): "Bián hoân-ló",
        ("今天二十三度", "HAN"): "今仔日二十三度",
        ("你的 bug 修好了嗎", "POJ"): "Lí ê bug siu-hó--ah--bô",
        ("你的 bug 呢", "POJ"): "Lí ê chhàu-thâng--leh",
        ("現在七點", "HAN"): "這馬暗時",
    }

    def romanize(text):
        return taiwanese.romanize(
            text, lambda t, s: answers[t, s], lambda hanzi: "Kin-á-ji̍t jī-tsa̍p-sann tōo"
        )

    assert romanize("別擔心") == "Bián huân-ló"
    assert romanize("今天二十三度") == "Kin-á-ji̍t jī-tsa̍p-sann tōo"
    assert romanize("你的 bug 修好了嗎") == "Lí ê bug siu-hó--ah--bô"
    assert romanize("你的 bug 呢") == ""  # the word was lost
    assert romanize("現在七點") == ""  # so was the hour


def test_the_dictionary_reads_numbers():
    pytest.importorskip("taibun")
    line = taiwanese._by_dictionary("哇，今仔日台北二十三度")
    assert "tsa̍p-sann" in line and taiwanese.usable(line)


@pytest.mark.parametrize("words", ["我有一點累", "千萬別忘記", "萬一下雨"])
def test_words_that_look_like_numbers_are_not(words):
    assert not taiwanese._NUMBER.search(words)


@pytest.mark.parametrize(
    "number, said",
    [
        ("二十三", "jī-tsa̍p-sann"),
        ("十九", "tsa̍p-káu"),
        ("十一", "tsa̍p-it"),
        ("一百零五", "tsi̍t-pah-khòng-gōo"),
        ("二百", "nn̄g-pah"),
        ("二", "nn̄g"),
        ("二零二六", "jī-khòng-jī-lio̍k"),
    ],
)
def test_numbers_are_read_as_one_word(number, said):
    assert taiwanese.say_number(number) == said


def test_rare_spellings_are_understood():
    assert taiwanese.tailo("hō· hoaᴺ") == "hōo huann"


def test_a_line_takes_only_the_time_there_is(monkeypatch):
    assert taiwanese.pace(-1.0) == (8, False)
    assert taiwanese.pace(3.0) == (16, False)
    assert taiwanese.pace(6.0) == (32, True)
    monkeypatch.setattr(taiwanese, "QUICK", False)
    assert taiwanese.pace(-1.0) == (32, True)


def test_a_quick_line_skips_the_second_translation_when_it_can():
    calls = []

    def translate(text, script):
        calls.append(script)
        return "免煩惱" if script == "HAN" else "Bián hoân-ló"

    def quick(reading):
        calls.clear()
        return taiwanese.romanize("別擔心", translate, lambda _: reading, careful=False)

    assert quick("Bián huân-ló") == "Bián huân-ló"
    assert calls == ["HAN"]
    assert quick("Bián 煩惱") == "Bián huân-ló"  # the dictionary lacks a word
    assert calls == ["HAN", "POJ"]
