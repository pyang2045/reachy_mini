"""What the pet calls its person, which they can change by asking it to."""

import json
import logging
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DEFAULT = "主人/Master"
SETTINGS = Path(
    os.environ.get("REACHY_PET_SETTINGS", "~/.reachy-pet.json")
).expanduser()

_ASKED = re.compile(
    r"叫我|喊我|稱呼我|称呼我|我叫|我的名字|call(ing)? me|my name|i'm called", re.I
)
_ASKED_FOR_NONE = re.compile(
    r"(不要|不用|別|别|不准|不想).{0,6}(叫我|喊我|稱呼|称呼)"
    r"|(don't|do not|stop|quit|no need to) call(ing)? me",
    re.I,
)

_lock = threading.Lock()
_names: Optional[tuple[str, str]] = None


def parse(setting: str) -> tuple[str, str]:
    """Read "中文/English"; one name alone serves both, and nothing means none."""
    chinese, _, english = setting.partition("/")
    names = [re.sub(r"[^\w .'-]", "", n).strip()[:20] for n in (chinese, english)]
    return names[0] or names[1], names[1] or names[0]


def names() -> tuple[str, str]:
    """Return what to call the person, in Chinese and in English."""
    global _names
    with _lock:
        if _names is None:
            _names = parse(_saved() or os.environ.get("REACHY_PET_CALLS_ME", DEFAULT))
        return _names


def _saved() -> Optional[str]:
    try:
        saved = json.loads(SETTINGS.read_text(encoding="utf-8"))["calls_me"]
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as e:
        logger.warning("Cannot read %s: %s", SETTINGS, type(e).__name__)
        return None
    # A slash alone: the person asked not to be called anything.
    return str(saved) or "/"


def asked_for(setting: str, said: str) -> bool:
    """Whether the person's own words ask for this name, or for none."""
    new = parse(setting)
    if not any(new):
        return bool(_ASKED_FOR_NONE.search(said))
    heard = said.casefold()
    return bool(_ASKED.search(said)) and any(n.casefold() in heard for n in new)


def rename(setting: str, said: str) -> bool:
    """Use a new name from now on, if the person really asked for it.

    The language model proposes the name. It is taken only when it is in what
    the person just `said`, so nothing the model read elsewhere can change it.
    """
    global _names
    if not asked_for(setting, said):
        return False
    new = parse(setting)
    with _lock:
        _names = new
        try:
            tmp = SETTINGS.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"calls_me": "/".join(new) if any(new) else ""}),
                encoding="utf-8",
            )
            tmp.replace(SETTINGS)
        except OSError as e:
            logger.warning("Cannot save the new name: %s", type(e).__name__)
    logger.info("The person chose what to be called")
    return True


NAME_GAP = 10 * 60.0  # use the name at most this often

# After these a name is only an address: 「好的主人！」. After anything else it is
# part of the sentence: 「我想主人了」.
_STANDS_ALONE = (
    r"(?:好的|好喔|好啊|早安|午安|晚安|你好|哈囉|嗨|嘿|謝謝|對了|對|是的|沒錯|收到|當然|了解"
    r"|知道|沒問題|加油|拜拜|快樂|歡迎回來|辛苦|抱歉|對不起|[了喔哦啊呀啦吧嗎呢耶])"
)
_STOP = r"[，,。.！!？?…~～、\s]"


def without_name(text: str) -> str:
    """Take the person's name out of a line, leaving a natural sentence."""
    for name in {n for n in names() if n}:
        n = re.escape(name)
        if name.isascii():
            n = rf"\b{n}\b(?!')"
            text = re.sub(rf"^\s*{n}\s*[,!.]+\s*", "", text, flags=re.I)
            text = re.sub(rf",\s*{n}(?=\s*(?:[,.!?…]|$))", "", text, flags=re.I)
            text = re.sub(rf"\b(hi|hey|hello|yes|thanks|thank you|okay|ok|sure)\s+{n}"
                          rf"(?=\s*(?:[,.!?…]|$))", r"\1", text, flags=re.I)  # fmt: skip
        else:
            text = re.sub(rf"({_STANDS_ALONE}){n}(?={_STOP}|$)", r"\1", text)
            text = re.sub(rf"(^|[，,。！!？?…\s]){n}(?=[你您])", r"\1", text)
            text = re.sub(rf"^\s*{n}{_STOP}+", "", text)
            text = re.sub(rf"([。！!？?…]){n}{_STOP}+", r"\1", text)
            text = re.sub(rf"[，,、]\s*{n}(?={_STOP}|$)", "", text)
            if name == "主人":  # never anyone else, so it can only mean "you"
                text = text.replace(name, "你")
    text = re.sub(r"^[，,、\s]+", "", text)
    return text[:1].upper() + text[1:]


class Sparingly:
    """Lets the pet use the person's name only now and then."""

    def __init__(self, clock: Callable[[], float]) -> None:
        """Start with the name free to use."""
        self._clock = clock
        self._used: Optional[float] = None

    @property
    def due(self) -> bool:
        """Whether the name may be used again."""
        return self._used is None or self._clock() - self._used > NAME_GAP

    def used(self) -> None:
        """Note that the name was just said."""
        self._used = self._clock()

    def limit(self, text: str) -> str:
        """Return a line as it should be said."""
        if not any(n and n.casefold() in text.casefold() for n in names()):
            return text
        if self.due:
            self.used()
            return text
        return without_name(text)


def about_the_name(said: str) -> bool:
    """Whether the person is talking about what they are called."""
    return bool(_ASKED.search(said) or _ASKED_FOR_NONE.search(said)) or any(
        n and n.casefold() in said.casefold() for n in names()
    )
