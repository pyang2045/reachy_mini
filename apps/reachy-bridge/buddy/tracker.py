"""Notable-event detection and global rate limiting for buddy mode."""

import logging
import random
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

BUDDY_TUNING: dict[str, float] = {
    "fail_streak_threshold": 3,
    "repeat_edit_threshold": 4,
    "long_turn_seconds": 180,
    "end_of_turn_probability": 0.2,
    "cooldown_seconds": 600,
    "session_idle_evict_seconds": 7200,
    "attribution_window_seconds": 300,
    "max_line_chars": 120,
}

TEST_CMD_PATTERN = re.compile(
    r"\b(pytest|npm (run )?test|cargo test|go test|ruff|mypy)\b"
)

EDIT_TOOLS = {"Edit", "Write", "NotebookEdit"}


@dataclass
class Signal:
    """A notable moment worth commenting on."""

    reason: str
    detail: dict = field(default_factory=dict)


class SessionTracker:
    """Per-session counters. One instance per Claude Code session_id."""

    def __init__(
        self,
        session_id: str,
        clock: Callable[[], float] = time.monotonic,
        rand: Callable[[], float] = random.random,
    ) -> None:
        """Initialize counters for a single session."""
        self.session_id = session_id
        self._clock = clock
        self._rand = rand
        self.last_seen = clock()
        self._fail_streak = 0
        self._red_cmd: Optional[str] = None
        self._red_count = 0
        self._edits: Counter[str] = Counter()
        self._turn_started: Optional[float] = None

    def observe(self, event: dict[str, Any]) -> Optional[Signal]:
        """Fold a hook payload into session state; return a Signal if one fires."""
        try:
            return self._observe(event)
        except Exception as e:  # never break the caller
            logger.warning(f"[buddy] tracker error: {e}")
            return None

    def _observe(self, event: dict[str, Any]) -> Optional[Signal]:
        self.last_seen = self._clock()
        name = event.get("hook_event_name")

        if name == "UserPromptSubmit":
            self._turn_started = self._clock()
            return None

        if name == "PostToolUseFailure":
            return self._on_failure(event)

        if name == "PostToolUse":
            return self._on_success(event)

        if name == "Stop":
            return self._on_stop()

        if name == "Notification":
            if "idle" in str(event.get("title", "")):
                return Signal("idle_return")
            return None

        return None

    def _command(self, event: dict[str, Any]) -> str:
        tool_input = event.get("tool_input") or {}
        return str(tool_input.get("command", ""))

    def _on_failure(self, event: dict[str, Any]) -> Optional[Signal]:
        command = self._command(event)
        if TEST_CMD_PATTERN.search(command):
            if command == self._red_cmd:
                self._red_count += 1
            else:
                self._red_cmd = command
                self._red_count = 1

        self._fail_streak += 1
        if self._fail_streak >= BUDDY_TUNING["fail_streak_threshold"]:
            count = self._fail_streak
            self._fail_streak = 0
            return Signal("fail_streak", {"count": count})
        return None

    def _on_success(self, event: dict[str, Any]) -> Optional[Signal]:
        tool = event.get("tool_name")

        if tool in EDIT_TOOLS:
            path = str((event.get("tool_input") or {}).get("file_path", ""))
            if path:
                self._edits[path] += 1
                if self._edits[path] >= BUDDY_TUNING["repeat_edit_threshold"]:
                    count = self._edits[path]
                    self._edits[path] = 0
                    return Signal("repeat_edit", {"file": path, "count": count})
            return None

        command = self._command(event)
        self._fail_streak = 0

        if self._red_cmd is not None and command == self._red_cmd:
            count, self._red_cmd, self._red_count = self._red_count, None, 0
            if count >= 2:
                return Signal("red_to_green", {"failures": count})
        return None

    def _on_stop(self) -> Optional[Signal]:
        started, self._turn_started = self._turn_started, None
        self._edits.clear()

        if started is not None:
            elapsed = self._clock() - started
            if elapsed > BUDDY_TUNING["long_turn_seconds"]:
                return Signal("long_turn", {"seconds": round(elapsed)})

        if self._rand() < BUDDY_TUNING["end_of_turn_probability"]:
            return Signal("end_of_turn")
        return None


class BuddyGovernor:
    """Global gate protecting the robot as a single shared resource."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        """Initialize the governor with no pending reaction and no cooldown."""
        self._clock = clock
        self.last_reaction_at: Optional[float] = None
        self._pending = False
        self._sessions: dict[str, float] = {}
        self._lock = threading.RLock()

    def note_session(self, session_id: str) -> None:
        """Record activity so attribution can tell single- from multi-session."""
        with self._lock:
            self._sessions[session_id] = self._clock()

    def ambiguous(self) -> bool:
        """Report whether 2+ sessions were active within the attribution window."""
        with self._lock:
            cutoff = self._clock() - BUDDY_TUNING["attribution_window_seconds"]
            return sum(1 for seen in self._sessions.values() if seen >= cutoff) >= 2

    def cooldown_remaining(self) -> float:
        """Time remaining on the global cooldown, or 0.0 if expired or never started."""
        with self._lock:
            if self.last_reaction_at is None:
                return 0.0
            elapsed = self._clock() - self.last_reaction_at
            return max(0.0, BUDDY_TUNING["cooldown_seconds"] - elapsed)

    def admit(self, *, muted: bool, robot_busy: bool, force: bool = False) -> bool:
        """Claim the pending slot if allowed. Caller must release() afterwards."""
        with self._lock:
            if muted or robot_busy or self._pending:
                return False
            if not force and self.cooldown_remaining() > 0:
                return False
            self._pending = True
            self.last_reaction_at = self._clock()
            return True

    def release(self) -> None:
        """Free the pending slot once a reaction finishes or fails."""
        with self._lock:
            self._pending = False
