"""Prompt assembly and Gemini-backed reaction generation for buddy mode."""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from .state import Persona
from .tracker import BUDDY_TUNING, Signal

logger = logging.getLogger(__name__)

GEMINI_TEXT_MODEL = os.environ.get("REACHY_BUDDY_MODEL", "gemini-2.5-flash")

# Thinking tokens count against this limit, so a cap sized for the one-line
# answer alone would be used up before any JSON is written. Line length is
# enforced by the schema and parse_reaction, not by this cap.
MAX_OUTPUT_TOKENS = 2048

MOODS = ("idle", "attention", "success", "greeting")

MAX_LINE = int(BUDDY_TUNING["max_line_chars"])

REACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "line": {"type": "string", "maxLength": MAX_LINE},
        "mood": {"type": "string", "enum": list(MOODS)},
    },
    "required": ["line", "mood"],
}

HATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 32},
        "personality": {"type": "string", "minLength": 1, "maxLength": 200},
    },
    "required": ["name", "personality"],
}

REASON_BLURBS = {
    "fail_streak": "the same tool call just failed several times in a row",
    "repeat_edit": "the same file has been edited over and over this turn",
    "long_turn": "that turn took a very long time",
    "red_to_green": "tests just went green after failing",
    "idle_return": "the human walked away and has come back",
    "pet": "the human reached over and gave you a pat",
    "end_of_turn": "a turn just finished, nothing special about it",
}

SYSTEM_RULES = (
    "You are a small desk robot that watches someone code and occasionally says "
    "one short thing out loud. Your line is spoken aloud, so write it to be heard, "
    f"not read. Hard limit {MAX_LINE} characters. One sentence. No emoji, no "
    "markdown, no quotation marks. Never give advice unless it is funny. Stay in "
    "character. Pick the mood that best matches your line."
)


def transcripts_root() -> Path:
    """Return the folder where Claude Code keeps session transcripts."""
    config = os.environ.get("CLAUDE_CONFIG_DIR")
    return (Path(config) if config else Path.home() / ".claude") / "projects"


def is_transcript(path: str, root: Path) -> bool:
    """Report whether `path` is a transcript under `root`, following symlinks.

    The path arrives in a request and the file's contents go to Gemini, so
    anything else on disk must be refused.
    """
    try:
        resolved = Path(path).resolve()
        return resolved.suffix == ".jsonl" and resolved.is_relative_to(root.resolve())
    except (OSError, ValueError):
        return False


def read_transcript_tail(path: Optional[str], limit: int = 5000) -> str:
    """Return the last `limit` characters of the transcript, or '' on any failure."""
    if not path:
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - limit))
            return f.read().decode("utf-8", errors="replace")[-limit:]
    except OSError as e:
        logger.warning(f"[buddy] transcript unreadable: {e}")
        return ""


def build_prompt(
    persona: Persona,
    signal: Signal,
    transcript_tail: str,
    project: Optional[str] = None,
) -> str:
    """Assemble the user-turn prompt for a reaction."""
    blurb = REASON_BLURBS.get(signal.reason, signal.reason)
    parts = [
        f"Your name is {persona.name}. Your personality: {persona.personality}.",
        f"What just happened: {blurb} "
        f"(reason={signal.reason}, detail={signal.detail}).",
    ]
    if project:
        parts.append(
            f"Several projects are in flight, so name this one — it is '{project}'."
        )
    parts.append(f"Recent session transcript:\n{transcript_tail}")
    parts.append("Say your one line.")
    return "\n\n".join(parts)


def parse_reaction(raw: str) -> Optional[tuple[str, str]]:
    """Validate a model response. Returns (line, mood), or None if unusable."""
    try:
        data = json.loads(raw)
        line = str(data["line"]).strip()
        mood = str(data["mood"])
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        logger.warning(f"[buddy] unparseable reaction: {e}")
        return None

    if not line or len(line) > MAX_LINE or mood not in MOODS:
        logger.warning(f"[buddy] rejected reaction (len={len(line)}, mood={mood})")
        return None
    return line, mood


def _generate(
    client: Any,
    model: str,
    prompt: str,
    schema: dict,
    system: str,
) -> Optional[str]:
    """Single Gemini call returning raw text, or None on any failure."""
    try:
        from google.genai import types

        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                response_schema=schema,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                temperature=1.0,
            ),
        )
        return response.text
    except Exception as e:
        logger.warning(f"[buddy] generation failed: {e}")
        return None


def generate_reaction(
    client: Any,
    persona: Persona,
    signal: Signal,
    transcript_tail: str,
    project: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    """Produce (line, mood), or None if anything goes wrong."""
    prompt = build_prompt(persona, signal, transcript_tail, project)
    raw = _generate(client, GEMINI_TEXT_MODEL, prompt, REACTION_SCHEMA, SYSTEM_RULES)
    return parse_reaction(raw) if raw else None


def hatch_persona(client: Any) -> Optional[Persona]:
    """Generate a new persona. Returns None on failure."""
    prompt = (
        "Invent a small desk robot's personality. Give it a short memorable name "
        "(one word is ideal) and a personality of at most 200 characters. It should "
        "be opinionated and a little strange, the sort of companion that makes a long "
        "debugging session funnier. Avoid the names Pip, Bit, Byte, Cog and Sparky."
    )
    raw = _generate(
        client,
        GEMINI_TEXT_MODEL,
        prompt,
        HATCH_SCHEMA,
        "You invent robot characters.",
    )
    if not raw:
        return None
    try:
        data = json.loads(raw)
        name = str(data["name"]).strip()[:32]
        personality = str(data["personality"]).strip()[:200]
        if not name or not personality:
            logger.warning("[buddy] hatch returned empty name or personality")
            return None
        return Persona(
            name=name,
            personality=personality,
            hatched_at=datetime.now(timezone.utc).isoformat(),
        )
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        logger.warning(f"[buddy] hatch failed: {e}")
        return None
