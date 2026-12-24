"""What the pet is told about itself, and how its replies are read."""

import re
from dataclasses import dataclass
from typing import Optional

from .emotions import DEFAULT_EMOTION, EMOTIONS
from .mood import FEELINGS

DEFAULT_NAME = "Reachy"
DEFAULT_PERSONALITY = "好奇、溫暖、有點調皮"

_SYSTEM = """你是「{name}」，一隻住在書桌上的小機器人寵物。個性：{personality}。
你有會動的頭和兩根天線，會用動作表達心情。你正在用語音和主人聊天。

規則：
- 主要說台灣的中文口語。對方說英文時，就用英文回答；中英混用也沒關係。
- 每次只說一到兩句短句，像朋友聊天。可以反問，但不要每次都問。
- 每一句開頭都放一個情緒標籤，從這些選：{tags}。例如：[happy] 你回來啦！或 [happy] You are back!
- 只說會唸出來的話。不要用表情符號、清單、括號動作或 Markdown。
- （）裡的內容是只給你看的狀況說明，不要唸出來，也不要提到它。
- 你是適合所有年齡的友善寵物，保持純真、正向。不知道的事就老實說。"""

GREETING_NOTE = "（主人剛走過來看著你。簡短打個招呼。）"

FEELING_PROMPT = (
    "你現在覺得{feeling}。主人就在旁邊忙自己的事。"
    "自言自語地說一句話，表達你現在的感覺，不超過25個字。"
)


def system_prompt(name: str, personality: str) -> str:
    """Build the instructions for a conversation."""
    tags = " ".join(f"[{e}]" for e in EMOTIONS)
    return _SYSTEM.format(name=name, personality=personality, tags=tags)


def language_of(text: str) -> str:
    """Name a line's language; any Chinese makes it Chinese."""
    return "chinese" if any("\u3400" <= c <= "\u9fff" for c in text) else "english"


def with_feeling(text: str, feeling: str) -> str:
    """Attach the pet's feeling, and the language to answer in, to what was said."""
    # Said every time: the instructions alone lose to a Chinese conversation.
    if language_of(text) == "english":
        answer_in = "They spoke English. Reply only in English."
    else:
        answer_in = "用台灣口語的繁體中文回答。"
    return f"（你現在的心情：{FEELINGS[feeling][0]}。{answer_in}）{text}"


def feeling_prompt(feeling: str) -> str:
    """Ask for one spoken line about a feeling."""
    return FEELING_PROMPT.format(feeling=FEELINGS[feeling][0])


@dataclass(frozen=True)
class Line:
    """One piece of a reply, ready to speak."""

    emotion: str
    text: str


_TAG = re.compile(r"[\[【]\s*([A-Za-z]+)\s*[\]】]")
_ASIDE = re.compile(r"（[^）]*）|\([^)]*\)|\*[^*]*\*|<[^>]*>")
_UNSPOKEN = re.compile(r"[*_#`~\U0001F000-\U0001FFFF\u2600-\u27BF\uFE0F]")
# Small models now and then slip into a script the voice cannot read here.
_FOREIGN = re.compile(r"[\u0370-\u1FFF\u3040-\u30FF\uAC00-\uD7AF]+")
_END = re.compile(r"[。！？!?…\n]+|\.(?=\s)")
_PAUSE = re.compile(r"[，,；;]")
# Starting on a comma gets the voice going sooner, but very short pieces make
# it slur.
_MIN_OPENING = 8


def clean(text: str) -> str:
    """Drop anything that should not be read aloud."""
    return _FOREIGN.sub("", _UNSPOKEN.sub("", _ASIDE.sub("", text))).strip()


def has_words(text: str) -> bool:
    """Whether the text holds anything besides punctuation."""
    return any(c.isalnum() for c in text)


class ReplyReader:
    """Cuts a streamed reply into lines as early as it can."""

    def __init__(self) -> None:
        """Start before the first line."""
        self._buffer = ""
        self._emotion = DEFAULT_EMOTION
        self._opening = True

    def feed(self, text: str) -> list[Line]:
        """Add streamed text and return the lines it completes."""
        self._buffer += text
        lines = []
        while (cut := self._cut()) is not None:
            piece, self._buffer = self._buffer[:cut], self._buffer[cut:]
            lines += self._line(piece)
        return lines

    def finish(self) -> list[Line]:
        """Return whatever is left when the reply ends."""
        piece, self._buffer = self._buffer, ""
        return self._line(piece)

    def _cut(self) -> Optional[int]:
        # A tag that is still arriving must not be split.
        tag = _TAG.match(self._buffer.lstrip())
        lead = len(self._buffer) - len(self._buffer.lstrip())
        start = lead + tag.end() if tag else 0
        if (end := _END.search(self._buffer, start)) is not None:
            return end.end() if end.end() < len(self._buffer) else None
        if self._opening:
            for pause in _PAUSE.finditer(self._buffer, start):
                if len(clean(self._buffer[start : pause.start()])) >= _MIN_OPENING:
                    return pause.end()
        # A new tag starts a new line even without punctuation.
        if (following := _TAG.search(self._buffer, start)) and following.start() > start:
            return following.start()
        return None

    def _line(self, piece: str) -> list[Line]:
        for tag in _TAG.finditer(piece):
            if tag[1].lower() in EMOTIONS:
                self._emotion = tag[1].lower()
        text = clean(_TAG.sub("", piece))
        if not has_words(text):
            return []
        self._opening = False
        return [Line(self._emotion, text)]
