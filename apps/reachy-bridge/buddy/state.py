"""Persona persistence for buddy mode."""

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

BUDDY_PATH = Path.home() / ".claude" / "reachy-buddy.json"


@dataclass
class Persona:
    """The buddy's identity, generated once at hatch time."""

    name: str
    personality: str
    hatched_at: str
    muted: bool = False


def load_persona(path: Path = BUDDY_PATH) -> Optional[Persona]:
    """Load the persona, returning None if absent, unreadable, or malformed."""
    try:
        data = json.loads(path.read_text())
        return Persona(
            name=data["name"],
            personality=data["personality"],
            hatched_at=data["hatched_at"],
            muted=bool(data.get("muted", False)),
        )
    except FileNotFoundError:
        return None
    except (
        json.JSONDecodeError,
        KeyError,
        TypeError,
        OSError,
        UnicodeDecodeError,
    ) as e:
        logger.warning(f"[buddy] persona unreadable at {path}: {e}")
        return None


def save_persona(persona: Persona, path: Path = BUDDY_PATH) -> None:
    """Write the persona atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(asdict(persona), indent=2))
    tmp.replace(path)


def set_muted(muted: bool, path: Path = BUDDY_PATH) -> Optional[Persona]:
    """Toggle mute. Returns updated persona or None if save fails."""
    persona = load_persona(path)
    if persona is None:
        return None
    persona.muted = muted
    try:
        save_persona(persona, path)
    except Exception as e:
        logger.warning(f"[buddy] failed to persist muted state: {e}")
        return None
    return persona
