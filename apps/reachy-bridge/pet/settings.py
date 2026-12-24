"""What the person asked the pet to remember, kept across restarts."""

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PATH = Path(os.environ.get("REACHY_PET_SETTINGS", "~/.reachy-pet.json")).expanduser()

_lock = threading.Lock()


def _read() -> dict[str, Any]:
    try:
        saved = json.loads(PATH.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            return saved
        logger.warning("Cannot read %s: not a set of settings", PATH)
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as e:
        logger.warning("Cannot read %s: %s", PATH, type(e).__name__)
    return {}


def load(key: str) -> Any:
    """Return a saved setting, or None."""
    with _lock:
        return _read().get(key)


def save(key: str, value: Any) -> None:
    """Keep a setting. Failing to is not worth stopping for."""
    with _lock:
        try:
            tmp = PATH.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({**_read(), key: value}, ensure_ascii=False),
                encoding="utf-8",
            )
            tmp.replace(PATH)
        except OSError as e:
            logger.warning("Cannot save %s: %s", key, type(e).__name__)
