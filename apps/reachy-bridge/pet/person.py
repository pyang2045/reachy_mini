"""What the pet calls its person, which they can change by asking it to."""

import json
import logging
import os
import re
import threading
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
