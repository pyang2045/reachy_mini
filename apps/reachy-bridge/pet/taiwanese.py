"""Speaks Taiwanese (台語) in the pet's own voice, when asked to.

The language model keeps writing Mandarin, which it is good at. A translator
turns each line into romanized Taiwanese, and OmniVoice-Taigi reads it, copying
a clip of the pet's voice. Both run on this Mac, and load only when first needed.
"""

import logging
import os
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Optional

import numpy as np

from .turns import Audio

logger = logging.getLogger(__name__)

HOME = Path(os.environ.get("REACHY_PET_TAIWANESE", "~/.cache/reachy-pet")).expanduser()
# "8bit" gets more meanings right; "4bit" is up to about 1.2 s a line faster.
SIZE = os.environ.get("REACHY_PET_TAIWANESE_TRANSLATOR", "8bit")
TRANSLATOR = HOME / f"taigi-translator-{SIZE}"
VOICE = HOME / "taigi-voice" / "omnivoice-taigi-bf16"
CLIP = HOME / "taigi-voice" / "vivian-ref.wav"
CLIP_WORDS = HOME / "taigi-voice" / "vivian-ref.txt"

# "quick" starts talking sooner. "best" takes full care of every line, and the
# person waits for it.
QUICK = os.environ.get("REACHY_PET_TAIWANESE_PACE", "quick") != "best"
# More steps sound better and take longer: 32 is about 2.5 s a line, 8 is 0.7 s.
FULL_STEPS = 32
RATE = 24000
MAX_WORDS = 200  # tokens in a translated line


def installed() -> bool:
    """Whether the translator and the voice are on this machine."""
    return all(p.exists() for p in (TRANSLATOR, VOICE, CLIP, CLIP_WORDS))


def pace(ahead: float) -> tuple[int, bool]:
    """Choose the voice's steps, and whether to translate with full care.

    `ahead` is how many seconds of speech are still to play: the time in which
    this line can be made without the person noticing.
    """
    if not QUICK or ahead > 4.5:
        return FULL_STEPS, True
    return (16 if ahead > 2.0 else 8), False


# -- What the person asks for -------------------------------------------------

_NAME = r"(?:台語|臺語|台湾话|台灣話|臺灣話|閩南語|闽南语|台语|taiwanese|hokkien)"
_SPEAK = r"(?:說|说|講|讲|用|改|換|换|切換|切换|聊)"
_STOP = re.compile(
    rf"(?:不要|不用|別|别|停止).{{0,4}}{_SPEAK}?.{{0,2}}{_NAME}"
    r"|(?:改|換|换|切換|切换|變|变)回?(?:說|说|講|讲|用|成|到)?(?:國語|国语|中文|華語|普通話)"
    r"|(?:說|说|講|讲|用)回?(?:國語|国语|中文|華語)(?:就好|吧|好了|跟我|和我|聊)"
    r"|(?:stop|don't) (?:speaking |speak |talking in |using )?(?:in )?(?:taiwanese|hokkien)"
    r"|(?:speak|switch|go) (?:back )?(?:to |in )?(?:mandarin|chinese)",
    re.I,
)
_START = re.compile(
    rf"(?:以後|以后|從現在|从现在|開始|开始|接下來|接下来|改|換|换|切換|切换|都).{{0,6}}{_NAME}"
    rf"|(?:跟|和|對|对|陪)我.{{0,3}}{_SPEAK}.{{0,2}}{_NAME}"
    rf"|{_NAME}.{{0,3}}(?:跟|和|對|对|陪)我.{{0,3}}(?:說話|说话|聊|講話|讲话)"
    rf"|^(?:請|请|你)?(?:說|说|講|讲){_NAME}(?:吧|好嗎|好吗|好不好)?[。！!？?]*$"
    r"|(?:speak|talk|switch|chat)(?: to me)?(?: to| in)? (?:taiwanese|hokkien)",
    re.I,
)
_ONCE = re.compile(
    rf"用{_NAME}.{{0,6}}(?:說|说|講|讲|唱|唸|念|打招呼|怎)"
    rf"|{_NAME}.{{0,4}}(?:怎麼|怎么|要怎|如何)(?:說|说|講|讲)"
    rf"|(?:你|妳|^).{{0,2}}(?:會|会|能).{{0,3}}(?:說|说|講|讲).{{0,2}}{_NAME}"
    r"|(?:say|how).{0,60} in (?:taiwanese|hokkien)|can you speak (?:taiwanese|hokkien)",
    re.I,
)
_LONGEST = 40  # longer talk about languages is a story, not a request


def request(said: str) -> Optional[str]:
    """Return "on", "off" or "once" if the person plainly asks for it."""
    said = said.strip()
    if len(said) > _LONGEST:
        return None
    if _STOP.search(said):
        return "off"
    if _ONCE.search(said):
        return "once"
    return "on" if _START.search(said) else None


# -- Text ---------------------------------------------------------------------

_DIGITS = "零一二三四五六七八九"


def _count(number: int) -> str:
    """Write a number below a hundred million the way it is said."""
    if number >= 10000:
        high, low = divmod(number, 10000)
        gap = "零" if 0 < low < 1000 else ""
        return f"{_count(high)}萬{gap}{_count(low) if low else ''}"
    out = ""
    for unit, name in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        digit, number = divmod(number, unit)
        if digit:
            out += _DIGITS[digit] + name
        elif out and number and not out.endswith("零"):
            out += "零"
    return (out[1:] if out.startswith("一十") else out) or "零"


def _spoken(match: re.Match[str]) -> str:
    whole, _, part = match[0].partition(".")
    if len(whole) > 8 or (len(whole) > 1 and whole[0] == "0"):
        return "".join(_DIGITS[int(d)] for d in whole + part)  # such as a phone number
    return _count(int(whole)) + (
        "點" + "".join(_DIGITS[int(d)] for d in part) if part else ""
    )


def spell_numbers(text: str) -> str:
    """Write digits as Chinese words, which the translator can handle."""
    text = re.sub(
        r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)",
        lambda m: f"{int(m[1])}點" + (f"{int(m[2])}分" if int(m[2]) else ""),
        text,
    )
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"百分之\1", text)
    text = re.sub(r"(\d)\s*(?:°C|℃|°)", r"\1度", text)
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(
        r"\d{4}(?=\s*年)", lambda m: "".join(_DIGITS[int(d)] for d in m[0]), text
    )
    # Digits inside a name such as GPT5 are left alone.
    return re.sub(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?(?![A-Za-z])", _spoken, text)


_TONES = "\u0301\u0300\u0302\u0304\u030d\u0306\u030b\u030c"
_SYLLABLE = re.compile(rf"[A-Za-z\u207f\u0358{_TONES}]+")


def _syllable(match: re.Match[str]) -> str:
    """Respell one decomposed syllable from Pe̍h-ōe-jī into Tâi-lô."""
    written = match[0]
    tone = "".join(c for c in written if c in _TONES)[:1]
    bare = "".join(c for c in written if c not in _TONES)
    plain = bare.lower().replace("o\u0358", "oo").replace("\u207f", "nn")
    plain = re.sub("hnn$", "nnh", plain)
    plain = re.sub("^ch", "ts", plain)  # chh becomes tsh
    plain = re.sub("o(?=[ae])", "u", plain)
    plain = re.sub("ek$", "ik", re.sub("eng$", "ing", plain))
    if tone:
        # The first of these that it has carries the mark.
        order = ("a", "oo", "[eo]", "(?<=i)u", "(?<=u)i", "[iu]", "n(?=g)", "m", "n")
        spots = (re.search(vowel, plain) for vowel in order)
        if spot := next(filter(None, spots), None):
            at = spot.start() + 1
            plain = plain[:at] + tone + plain[at:]
    return plain[:1].upper() + plain[1:] if bare[:1].isupper() else plain


def tailo(poj: str) -> str:
    """Respell Pe̍h-ōe-jī, which the translator writes, as the voice reads it.

    Tâi-lô passes through unchanged.
    """
    text = unicodedata.normalize("NFD", poj).replace("ᴺ", "ⁿ")
    text = re.sub("(?<=[oO])([\u0300-\u030d]?)·", "\\1\u0358", text)
    return unicodedata.normalize("NFC", _SYLLABLE.sub(_syllable, text))


def usable(line: str) -> bool:
    """Whether a translation is letters throughout, so the voice can read it."""
    return any(c.isalpha() for c in line) and not re.search(r"[\u3400-\u9fff\d]", line)


# 一點, 千萬別 and 萬一 are words, not amounts.
_NUMBER = re.compile(
    r"(?!一點(?![半鐘整零一二三四五十])|千萬[別不要記]|萬一|一一)"
    r"(?:[零一二兩三四五六七八九十百千萬]{2,}|[一二兩三四五六七八九十](?=[點度元歲]))"
)
_LATIN = re.compile(r"[A-Za-z][A-Za-z0-9]*")
# Words that the dictionary lacks or reads differently.
_READINGS = {"哇": "uah", "紮": "tsah"}


_PLACES = {"十": "tsa̍p", "百": "pah", "千": "tshing", "萬": "bān"}
_SAID = dict(
    zip(
        "零一二兩三四五六七八九",
        "khòng it jī nn̄g sann sì gōo la̍k tshit peh káu".split(),
    )
)
_YEAR = dict(
    zip("零一二三四五六七八九", "khòng it jī sam sù ngóo lio̍k tshit pat kiú".split())
)


def say_number(number: str) -> str:
    """Read a number in Chinese characters as one word of Tâi-lô."""
    if len(number) > 1 and not any(c in _PLACES for c in number):
        return "-".join(_YEAR.get(c, _SAID[c]) for c in number)  # digit by digit
    parts = []
    for i, c in enumerate(number):
        after = number[i + 1 : i + 2]
        if c in _PLACES:
            parts.append(_PLACES[c])
        elif c == "一" and (after or len(number) == 1):
            parts.append("tsi̍t")
        elif c == "二" and (after in tuple("百千萬") or len(number) == 1):
            parts.append("nn̄g")
        else:
            parts.append(_SAID[c])
    return "-".join(parts)


def _by_dictionary(hanzi: str) -> str:
    from taibun import Converter

    for word, reading in _READINGS.items():
        hanzi = hanzi.replace(word, f" {reading} ")
    # The dictionary would break numbers up in odd places.
    hanzi = hanzi.replace("百分之", " pah-hun-tsi ")
    hanzi = _NUMBER.sub(lambda m: f" {say_number(m[0])} ", hanzi)
    return str(Converter(system="Tailo", sandhi="none").get(hanzi)).strip()


def romanize(
    text: str,
    translate: Callable[[str, str], str],
    look_up: Callable[[str], str] = _by_dictionary,
    careful: bool = True,
) -> str:
    """Turn a Mandarin line into Tâi-lô; empty if it cannot be trusted.

    Going through Hanzi gives better words than straight to letters. But the
    translator then garbles numbers, so a dictionary reads lines that have any.
    It also translates English names such as "bug", so those lines go straight.
    Unless `careful`, the dictionary reads every line it can, which saves the
    translator's second run but misses some of the ways that tones soften.
    """
    if names := _LATIN.findall(text):
        line = tailo(translate(text, "POJ"))
        kept = all(name.casefold() in line.casefold() for name in names)
        return line if kept and usable(line) and not _NUMBER.search(text) else ""
    hanzi = translate(text, "HAN")
    numbers = _NUMBER.findall(text)
    if numbers:
        if any(number not in hanzi for number in numbers):
            return ""
        line = look_up(hanzi)
    else:
        line = "" if careful else look_up(hanzi)
        if not usable(line):
            line = tailo(translate(hanzi, "POJ"))
    return line if usable(line) else ""


# -- Models -------------------------------------------------------------------


class Taiwanese:
    """The translator and the voice. Use it on the model thread only."""

    def __init__(self) -> None:
        """Load both, which takes some seconds, and run them once."""
        import mlx.core as mx
        from mlx_audio.tts.models.omnivoice.duration import RuleDurationEstimator
        from mlx_audio.tts.utils import load as load_voice
        from mlx_audio.utils import load_audio
        from mlx_lm import load as load_llm

        self._translator, self._tokenizer = load_llm(str(TRANSLATOR))[:2]
        self._voice = load_voice(VOICE)
        self._length = RuleDurationEstimator()
        self._clip_words = unicodedata.normalize(
            "NFC", CLIP_WORDS.read_text(encoding="utf-8")
        ).strip()

        clip = np.array(load_audio(str(CLIP), sample_rate=RATE))
        loudness = float(np.sqrt((clip**2).mean()))
        # The voice expects a clip of this loudness. The speech is scaled back.
        self._gain = min(1.0, loudness / 0.1)
        clip = self._trim(clip / self._gain, middle=200, end=200)
        clip = clip[: len(clip) // 960 * 960]
        self._clip = self._voice.audio_tokenizer.encode(mx.array(clip)[None, :, None])[
            0
        ]
        mx.eval(self._clip)
        # Once each way, so that the first real line is not the slow one.
        self.read(self.translate("你好！"))
        self.read(self.translate("你好！", careful=False), steps=8)

    @staticmethod
    def _trim(audio: Audio, middle: int, end: int) -> Audio:
        from mlx_audio.tts.models.omnivoice.utils import _remove_silence

        return np.asarray(
            _remove_silence(audio, RATE, mid_sil=middle, lead_sil=100, trail_sil=end),
            dtype=np.float32,
        )

    def _translated(self, text: str, script: str) -> str:
        """Run the translator once, into Hanzi (HAN) or Pe̍h-ōe-jī (POJ)."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        written = ""
        for piece in stream_generate(
            self._translator,
            self._tokenizer,
            self._tokenizer.encode(f"[TRANS]\n{text}\n[/TRANS]\n[{script}]\n"),
            max_tokens=MAX_WORDS,
            sampler=make_sampler(temp=0.0),
        ):
            written += piece.text
            if "\n" in written.lstrip():
                break
        return written.strip().split("\n")[0].split("[/")[0].strip()

    def translate(self, text: str, careful: bool = True) -> str:
        """Turn a Mandarin line into Tâi-lô; empty if it did not work."""
        return romanize(spell_numbers(text), self._translated, careful=careful)

    def read(self, line: str, steps: int = FULL_STEPS) -> Audio:
        """Say a line of Tâi-lô. The whole line is made before any of it plays."""
        # Model.generate() cannot leave the clip's denoising off, as this voice
        # needs, and makes lines too short. So this runs its inner steps, which
        # are private: check them when mlx-audio is updated.
        import mlx.core as mx
        from mlx_audio.tts.models.omnivoice.generation import iterative_unmask

        voice, words, clip = self._voice, self._clip_words, self._clip
        length = max(1, int(self._length.estimate_duration(line, words, clip.shape[0])))
        style, text = voice._tokenize_style_and_text(
            line, "nan", "None", voice.text_tokenizer, denoise=False, ref_text=words
        )
        inputs = voice._prepare_inference_inputs(style, text, length, clip)
        codes = iterative_unmask(
            voice,
            cond_input_ids=inputs["input_ids"],
            cond_audio_mask=inputs["audio_mask"],
            T=length,
            num_steps=steps,
        )
        audio = np.array(voice.audio_tokenizer.decode(codes).astype(mx.float32))
        audio = self._trim(audio.reshape(-1), middle=500, end=100) * self._gain
        fade = min(RATE // 50, len(audio) // 2)
        if fade:
            audio[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            audio[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        return audio
