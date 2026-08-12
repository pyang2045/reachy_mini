# Reachy Buddy Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give Reachy Mini a persistent persona that watches Claude Code sessions and occasionally voices an opinion through the robot's body and speaker.

**Architecture:** A `buddy/` package inside the existing `apps/reachy-bridge` FastAPI service. Cheap Python heuristics decide *whether* to react; a single Gemini Flash call decides *what* to say. Reactions are enqueued as ordinary `PlayRequest`s so they inherit the bridge's FIFO serialization and never fight the face tracker. A thin shell hook forwards Claude Code events and falls through to today's reflexive emotion hook when buddy is off.

**Tech Stack:** Python 3.10+, `fastapi`, `pydantic`, `google-genai` (already a bridge dependency), `pytest`. Bash + `jq` + `curl` for the hook.

**Design doc:** `docs/plans/2026-08-11-reachy-buddy-mode-design.md`

## Global Constraints

- **`apps/` is outside repo CI.** `testpaths = ["tests/unit_tests"]` and mypy `files = ["src/", "examples/"]`. Buddy tests live in `apps/reachy-bridge/tests/` and run explicitly: `.venv/bin/python -m pytest apps/reachy-bridge/tests/ -v`. **Do not add `apps/` to `testpaths`** — CI lacks `fastapi` and `google-genai` and would fail at import.
- **Every buddy failure degrades to silence.** No buddy code path may raise into the queue worker, block a hook, or slow the coding loop.
- **Buddy never touches the `ReachyMini` SDK directly.** It only enqueues `PlayRequest`.
- **All time and randomness must be injectable.** Every module taking `clock`/`rand` accepts them as constructor arguments defaulting to `time.monotonic` / `random.random`. No `sleep` in tests.
- **Line cap is 120 chars**, enforced in `response_schema` as `maxLength` *and* re-checked in code.
- **Transcript tail cap is 5000 chars.**
- **Emotion categories are exactly** `idle`, `attention`, `success`, `greeting` — reuse `EMOTION_CATEGORIES` from `server.py`; do not invent new ones.
- **Ruff scope:** buddy *source* (`apps/reachy-bridge/buddy/`, `server.py`) must pass
  `ruff check --select I --select D --ignore D203 --ignore D213` at line length 88.
  `apps/reachy-bridge/tests/` is EXCLUDED via `apps/reachy-bridge/.ruff.toml`, mirroring the
  root config's existing `tests/*` exclusion (that glob is root-anchored and misses this
  nested path). Do not edit the root `pyproject.toml` to achieve this — it is in `lint.yml`'s
  path filter, so touching it triggers a repo-wide lint that surfaces 15 pre-existing
  violations in `apps/` predating buddy mode.
- Pre-existing D/I violations in `server.py`, `face_tracker.py` and `voice_chat.py` are OUT
  OF SCOPE — do not fix them. `face_tracker.py:171` also carries two F841 unused locals
  (`r00`, `r10`), noted for the owner, not for this plan.

---

## File Structure

| File | Responsibility |
|---|---|
| `apps/reachy-bridge/buddy/__init__.py` | Package marker; re-exports public names |
| `apps/reachy-bridge/buddy/state.py` | `Persona` dataclass, load/save, mute |
| `apps/reachy-bridge/buddy/tracker.py` | `BUDDY_TUNING`, `Signal`, `SessionTracker`, `BuddyGovernor` |
| `apps/reachy-bridge/buddy/react.py` | Schema, prompt assembly, Gemini call, parsing |
| `apps/reachy-bridge/buddy/routes.py` | `APIRouter` with the five `/buddy/*` endpoints |
| `apps/reachy-bridge/tests/conftest.py` | `sys.path` wiring so tests import the bridge |
| `apps/reachy-bridge/tests/test_*.py` | One test module per buddy module |
| `~/.claude/hooks/reachy-buddy-hook.sh` | Forwards events; falls through when buddy off |
| `~/.claude/commands/buddy.md` | `/buddy` slash command |

---

## Task 1: Test scaffolding

**Files:**
- Create: `apps/reachy-bridge/tests/conftest.py`
- Create: `apps/reachy-bridge/tests/test_scaffolding.py`
- Create: `apps/reachy-bridge/buddy/__init__.py`

**Interfaces:**
- Consumes: nothing
- Produces: importable `buddy` package; `pytest` runnable against `apps/reachy-bridge/tests/`

- [ ] **Step 1: Create the package marker**

`apps/reachy-bridge/buddy/__init__.py`:

```python
"""Buddy mode — a persistent persona that reacts to Claude Code sessions."""
```

- [ ] **Step 2: Write conftest so tests can import bridge modules**

`apps/reachy-bridge/tests/conftest.py`:

```python
"""Make the bridge package importable from tests."""

import sys
from pathlib import Path

BRIDGE_ROOT = Path(__file__).resolve().parent.parent
if str(BRIDGE_ROOT) not in sys.path:
    sys.path.insert(0, str(BRIDGE_ROOT))
```

- [ ] **Step 3: Write the failing scaffolding test**

`apps/reachy-bridge/tests/test_scaffolding.py`:

```python
def test_buddy_package_importable():
    import buddy

    assert buddy.__doc__ is not None
```

- [ ] **Step 4: Run it**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/ -v`
Expected: PASS (1 test). If it fails with `ModuleNotFoundError: buddy`, the conftest path is wrong.

- [ ] **Step 5: Commit**

```bash
git add apps/reachy-bridge/buddy/__init__.py apps/reachy-bridge/tests/
git commit -m "test: add buddy test scaffolding"
```

---

## Task 2: Persona state

**Files:**
- Create: `apps/reachy-bridge/buddy/state.py`
- Test: `apps/reachy-bridge/tests/test_state.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `Persona(name: str, personality: str, hatched_at: str, muted: bool = False)` — dataclass
  - `load_persona(path: Path = BUDDY_PATH) -> Persona | None`
  - `save_persona(persona: Persona, path: Path = BUDDY_PATH) -> None`
  - `set_muted(muted: bool, path: Path = BUDDY_PATH) -> Persona | None`
  - `BUDDY_PATH: Path`

- [ ] **Step 1: Write the failing tests**

`apps/reachy-bridge/tests/test_state.py`:

```python
import json

from buddy.state import Persona, load_persona, save_persona, set_muted


def test_load_returns_none_when_absent(tmp_path):
    assert load_persona(tmp_path / "nope.json") is None


def test_save_then_load_roundtrips(tmp_path):
    path = tmp_path / "buddy.json"
    save_persona(Persona("Pip", "dry and fatalistic", "2026-08-11T14:22:00Z"), path)

    loaded = load_persona(path)

    assert loaded == Persona("Pip", "dry and fatalistic", "2026-08-11T14:22:00Z", False)


def test_load_returns_none_on_corrupt_file(tmp_path):
    path = tmp_path / "buddy.json"
    path.write_text("{not json")

    assert load_persona(path) is None


def test_load_returns_none_on_missing_required_field(tmp_path):
    path = tmp_path / "buddy.json"
    path.write_text(json.dumps({"name": "Pip"}))

    assert load_persona(path) is None


def test_set_muted_persists(tmp_path):
    path = tmp_path / "buddy.json"
    save_persona(Persona("Pip", "dry", "2026-08-11T14:22:00Z"), path)

    set_muted(True, path)

    assert load_persona(path).muted is True


def test_set_muted_is_noop_without_persona(tmp_path):
    assert set_muted(True, tmp_path / "nope.json") is None
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/test_state.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'buddy.state'`

- [ ] **Step 3: Implement**

`apps/reachy-bridge/buddy/state.py`:

```python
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
    except (json.JSONDecodeError, KeyError, TypeError, OSError) as e:
        logger.warning(f"[buddy] persona unreadable at {path}: {e}")
        return None


def save_persona(persona: Persona, path: Path = BUDDY_PATH) -> None:
    """Write the persona atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(asdict(persona), indent=2))
    tmp.replace(path)


def set_muted(muted: bool, path: Path = BUDDY_PATH) -> Optional[Persona]:
    """Toggle mute. Returns the updated persona, or None if not hatched."""
    persona = load_persona(path)
    if persona is None:
        return None
    persona.muted = muted
    save_persona(persona, path)
    return persona
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/test_state.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add apps/reachy-bridge/buddy/state.py apps/reachy-bridge/tests/test_state.py
git commit -m "feat: add buddy persona persistence"
```

---

## Task 3: SessionTracker — notable signals

**Files:**
- Create: `apps/reachy-bridge/buddy/tracker.py`
- Test: `apps/reachy-bridge/tests/test_tracker_signals.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `BUDDY_TUNING: dict[str, float]`
  - `TEST_CMD_PATTERN: re.Pattern`
  - `Signal(reason: str, detail: dict)` — dataclass
  - `SessionTracker(session_id: str, clock=time.monotonic, rand=random.random)`
  - `SessionTracker.observe(event: dict) -> Signal | None`
  - `SessionTracker.last_seen: float`

`observe` takes a raw Claude Code hook payload. Relevant keys: `hook_event_name`, `tool_name`, `tool_input`, `tool_response`, `session_id`, `cwd`, `transcript_path`.

- [ ] **Step 1: Write the failing tests**

`apps/reachy-bridge/tests/test_tracker_signals.py`:

```python
from buddy.tracker import SessionTracker


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def tracker(rand_value=1.0):
    return SessionTracker("s1", clock=FakeClock(), rand=lambda: rand_value)


def failure(tool="Bash", command="pytest"):
    return {
        "hook_event_name": "PostToolUseFailure",
        "tool_name": tool,
        "tool_input": {"command": command},
    }


def success(tool="Bash", command="pytest"):
    return {
        "hook_event_name": "PostToolUse",
        "tool_name": tool,
        "tool_input": {"command": command},
    }


def test_two_failures_do_not_fire():
    t = tracker()
    assert t.observe(failure()) is None
    assert t.observe(failure()) is None


def test_third_consecutive_failure_fires():
    t = tracker()
    t.observe(failure())
    t.observe(failure())

    signal = t.observe(failure())

    assert signal is not None
    assert signal.reason == "fail_streak"
    assert signal.detail["count"] == 3


def test_success_resets_fail_streak():
    t = tracker()
    t.observe(failure())
    t.observe(failure())
    t.observe(success())

    assert t.observe(failure()) is None


def test_red_to_green_fires_after_two_failures():
    t = tracker()
    t.observe(failure(command="pytest tests/"))
    t.observe(failure(command="pytest tests/"))

    signal = t.observe(success(command="pytest tests/"))

    assert signal is not None
    assert signal.reason == "red_to_green"


def test_non_test_command_does_not_trigger_red_to_green():
    t = tracker()
    t.observe(failure(command="ls /nope"))
    t.observe(failure(command="ls /nope"))

    signal = t.observe(success(command="ls /nope"))

    assert signal is None


def test_fourth_edit_to_same_file_fires():
    t = tracker()
    edit = {
        "hook_event_name": "PostToolUse",
        "tool_name": "Edit",
        "tool_input": {"file_path": "/a/b.py"},
    }
    for _ in range(3):
        assert t.observe(edit) is None

    signal = t.observe(edit)

    assert signal is not None
    assert signal.reason == "repeat_edit"
    assert signal.detail["file"] == "/a/b.py"


def test_edits_to_different_files_do_not_fire():
    t = tracker()
    for i in range(5):
        event = {
            "hook_event_name": "PostToolUse",
            "tool_name": "Edit",
            "tool_input": {"file_path": f"/a/{i}.py"},
        }
        assert t.observe(event) is None


def test_long_turn_fires_on_stop():
    clock = FakeClock()
    t = SessionTracker("s1", clock=clock, rand=lambda: 1.0)
    t.observe({"hook_event_name": "UserPromptSubmit"})
    clock.advance(200)

    signal = t.observe({"hook_event_name": "Stop"})

    assert signal is not None
    assert signal.reason == "long_turn"


def test_short_turn_does_not_fire_when_roll_fails():
    clock = FakeClock()
    t = SessionTracker("s1", clock=clock, rand=lambda: 1.0)
    t.observe({"hook_event_name": "UserPromptSubmit"})
    clock.advance(5)

    assert t.observe({"hook_event_name": "Stop"}) is None


def test_end_of_turn_fires_when_roll_succeeds():
    clock = FakeClock()
    t = SessionTracker("s1", clock=clock, rand=lambda: 0.0)
    t.observe({"hook_event_name": "UserPromptSubmit"})
    clock.advance(5)

    signal = t.observe({"hook_event_name": "Stop"})

    assert signal is not None
    assert signal.reason == "end_of_turn"


def test_idle_notification_fires():
    t = tracker()

    signal = t.observe({"hook_event_name": "Notification", "title": "idle_prompt"})

    assert signal is not None
    assert signal.reason == "idle_return"


def test_stop_resets_edit_counts():
    t = tracker()
    edit = {
        "hook_event_name": "PostToolUse",
        "tool_name": "Edit",
        "tool_input": {"file_path": "/a/b.py"},
    }
    t.observe(edit)
    t.observe(edit)
    t.observe({"hook_event_name": "Stop"})

    for _ in range(3):
        assert t.observe(edit) is None
    assert t.observe(edit).reason == "repeat_edit"


def test_unknown_event_is_ignored():
    assert tracker().observe({"hook_event_name": "SomethingElse"}) is None


def test_malformed_event_does_not_raise():
    assert tracker().observe({}) is None
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/test_tracker_signals.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'buddy.tracker'`

- [ ] **Step 3: Implement**

`apps/reachy-bridge/buddy/tracker.py`:

```python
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

        # red_to_green is keyed to the SPECIFIC failing command and is
        # deliberately independent of _fail_streak: a streak that already fired
        # fail_streak must still be able to report the eventual fix.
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
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/test_tracker_signals.py -v`
Expected: PASS (14 tests)

- [ ] **Step 5: Commit**

```bash
git add apps/reachy-bridge/buddy/tracker.py apps/reachy-bridge/tests/test_tracker_signals.py
git commit -m "feat: add buddy notable-event detection"
```

---

## Task 4: BuddyGovernor — global gating

**Files:**
- Modify: `apps/reachy-bridge/buddy/tracker.py` (append `BuddyGovernor`)
- Test: `apps/reachy-bridge/tests/test_governor.py`

**Interfaces:**
- Consumes: `BUDDY_TUNING`, `Signal` from Task 3
- Produces:
  - `BuddyGovernor(clock=time.monotonic)`
  - `.admit(*, muted: bool, robot_busy: bool, force: bool = False) -> bool`
  - `.release() -> None`
  - `.note_session(session_id: str) -> None`
  - `.ambiguous(  ) -> bool` — True when 2+ sessions seen within the attribution window
  - `.cooldown_remaining() -> float`
  - `.last_reaction_at: float | None`

`admit` returns True *and claims the pending slot*. The caller must call `release()` when the reaction completes or fails.

- [ ] **Step 1: Write the failing tests**

`apps/reachy-bridge/tests/test_governor.py`:

```python
from buddy.tracker import BUDDY_TUNING, BuddyGovernor


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def test_first_admit_succeeds():
    assert BuddyGovernor(clock=FakeClock()).admit(muted=False, robot_busy=False) is True


def test_muted_blocks():
    assert BuddyGovernor(clock=FakeClock()).admit(muted=True, robot_busy=False) is False


def test_robot_busy_blocks():
    assert BuddyGovernor(clock=FakeClock()).admit(muted=False, robot_busy=True) is False


def test_second_admit_blocked_by_pending_slot():
    g = BuddyGovernor(clock=FakeClock())
    g.admit(muted=False, robot_busy=False)

    assert g.admit(muted=False, robot_busy=False) is False


def test_cooldown_blocks_until_elapsed():
    clock = FakeClock()
    g = BuddyGovernor(clock=clock)
    g.admit(muted=False, robot_busy=False)
    g.release()

    assert g.admit(muted=False, robot_busy=False) is False

    clock.advance(BUDDY_TUNING["cooldown_seconds"] + 1)

    assert g.admit(muted=False, robot_busy=False) is True


def test_force_bypasses_cooldown():
    g = BuddyGovernor(clock=FakeClock())
    g.admit(muted=False, robot_busy=False)
    g.release()

    assert g.admit(muted=False, robot_busy=False, force=True) is True


def test_force_does_not_bypass_mute():
    assert BuddyGovernor(clock=FakeClock()).admit(
        muted=True, robot_busy=False, force=True
    ) is False


def test_force_does_not_bypass_robot_busy():
    assert BuddyGovernor(clock=FakeClock()).admit(
        muted=False, robot_busy=True, force=True
    ) is False


def test_force_does_not_bypass_pending_slot():
    g = BuddyGovernor(clock=FakeClock())
    g.admit(muted=False, robot_busy=False)

    assert g.admit(muted=False, robot_busy=False, force=True) is False


def test_single_session_is_not_ambiguous():
    g = BuddyGovernor(clock=FakeClock())
    g.note_session("s1")

    assert g.ambiguous() is False


def test_two_sessions_are_ambiguous():
    g = BuddyGovernor(clock=FakeClock())
    g.note_session("s1")
    g.note_session("s2")

    assert g.ambiguous() is True


def test_stale_session_drops_out_of_ambiguity():
    clock = FakeClock()
    g = BuddyGovernor(clock=clock)
    g.note_session("s1")
    clock.advance(BUDDY_TUNING["attribution_window_seconds"] + 1)
    g.note_session("s2")

    assert g.ambiguous() is False


def test_cooldown_is_global_across_sessions():
    """Three sessions must still yield one reaction, not three."""
    clock = FakeClock()
    g = BuddyGovernor(clock=clock)
    admitted = 0
    for session in ("s1", "s2", "s3"):
        g.note_session(session)
        if g.admit(muted=False, robot_busy=False):
            admitted += 1
            g.release()

    assert admitted == 1
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/test_governor.py -v`
Expected: FAIL with `ImportError: cannot import name 'BuddyGovernor'`

- [ ] **Step 3: Implement — append to `apps/reachy-bridge/buddy/tracker.py`**

```python
class BuddyGovernor:
    """Global gate protecting the robot as a single shared resource."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.last_reaction_at: Optional[float] = None
        self._pending = False
        self._sessions: dict[str, float] = {}
        # RLock, not Lock: admit() calls cooldown_remaining(), which is also guarded.
        self._lock = threading.RLock()

    def note_session(self, session_id: str) -> None:
        """Record activity so attribution can tell single- from multi-session."""
        self._sessions[session_id] = self._clock()

    def ambiguous(self) -> bool:
        """True when 2+ sessions were active within the attribution window."""
        cutoff = self._clock() - BUDDY_TUNING["attribution_window_seconds"]
        return sum(1 for seen in self._sessions.values() if seen >= cutoff) >= 2

    def cooldown_remaining(self) -> float:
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
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/ -v`
Expected: PASS (all tests from Tasks 1–4)

- [ ] **Step 5: Commit**

```bash
git add apps/reachy-bridge/buddy/tracker.py apps/reachy-bridge/tests/test_governor.py
git commit -m "feat: add buddy global governor with shared cooldown"
```

---

## Task 5: Reaction generation

**Files:**
- Create: `apps/reachy-bridge/buddy/react.py`
- Test: `apps/reachy-bridge/tests/test_react.py`

**Interfaces:**
- Consumes: `Persona` (Task 2), `Signal` and `BUDDY_TUNING` (Task 3)
- Produces:
  - `REACTION_SCHEMA: dict`, `HATCH_SCHEMA: dict`
  - `GEMINI_TEXT_MODEL: str`
  - `MOODS: tuple[str, ...]`
  - `build_prompt(persona, signal, transcript_tail, project=None) -> str`
  - `parse_reaction(raw: str) -> tuple[str, str] | None` — returns `(line, mood)` or None
  - `read_transcript_tail(path: str | None, limit: int = 5000) -> str`
  - `generate_reaction(client, persona, signal, transcript_tail, project=None) -> tuple[str, str] | None`
  - `hatch_persona(client) -> Persona | None`

**Note:** `gemini-2.5-flash` is a *text* model — deliberately different from the `gemini-2.5-flash-native-audio-preview-*` constant in `voice_chat.py`.

- [ ] **Step 1: Write the failing tests**

`apps/reachy-bridge/tests/test_react.py`:

```python
import json

from buddy.react import (
    MOODS,
    build_prompt,
    parse_reaction,
    read_transcript_tail,
)
from buddy.state import Persona
from buddy.tracker import Signal

PERSONA = Persona("Pip", "dry and fatalistic", "2026-08-11T14:22:00Z")


def test_parse_accepts_valid_reaction():
    raw = json.dumps({"line": "third time, huh", "mood": "attention"})

    assert parse_reaction(raw) == ("third time, huh", "attention")


def test_parse_rejects_overlong_line():
    raw = json.dumps({"line": "x" * 121, "mood": "success"})

    assert parse_reaction(raw) is None


def test_parse_accepts_line_at_exactly_the_cap():
    raw = json.dumps({"line": "x" * 120, "mood": "success"})

    assert parse_reaction(raw) is not None


def test_parse_rejects_unknown_mood():
    raw = json.dumps({"line": "hi", "mood": "smug"})

    assert parse_reaction(raw) is None


def test_parse_rejects_malformed_json():
    assert parse_reaction("{not json") is None


def test_parse_rejects_missing_field():
    assert parse_reaction(json.dumps({"line": "hi"})) is None


def test_parse_rejects_empty_line():
    assert parse_reaction(json.dumps({"line": "  ", "mood": "idle"})) is None


def test_all_moods_are_accepted():
    for mood in MOODS:
        raw = json.dumps({"line": "ok", "mood": mood})
        assert parse_reaction(raw) == ("ok", mood)


def test_prompt_includes_persona_and_reason():
    prompt = build_prompt(PERSONA, Signal("fail_streak", {"count": 3}), "some transcript")

    assert "Pip" in prompt
    assert "dry and fatalistic" in prompt
    assert "fail_streak" in prompt


def test_prompt_includes_project_when_given():
    prompt = build_prompt(PERSONA, Signal("end_of_turn"), "t", project="reachy_mini")

    assert "reachy_mini" in prompt


def test_prompt_omits_project_when_absent():
    prompt = build_prompt(PERSONA, Signal("end_of_turn"), "t")

    assert "reachy_mini" not in prompt


def test_transcript_tail_returns_last_n_chars(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("a" * 100 + "TAIL")

    assert read_transcript_tail(str(path), limit=4) == "TAIL"


def test_transcript_tail_handles_missing_file():
    assert read_transcript_tail("/nonexistent/path") == ""


def test_transcript_tail_handles_none():
    assert read_transcript_tail(None) == ""
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/test_react.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'buddy.react'`

- [ ] **Step 3: Implement**

`apps/reachy-bridge/buddy/react.py`:

```python
"""Prompt assembly and Gemini-backed reaction generation for buddy mode."""

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from .state import Persona
from .tracker import BUDDY_TUNING, Signal

logger = logging.getLogger(__name__)

GEMINI_TEXT_MODEL = "gemini-2.5-flash"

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
    "end_of_turn": "a turn just finished, nothing special about it",
}

SYSTEM_RULES = (
    "You are a small desk robot that watches someone code and occasionally says "
    "one short thing out loud. Your line is spoken aloud, so write it to be heard, "
    f"not read. Hard limit {MAX_LINE} characters. One sentence. No emoji, no "
    "markdown, no quotation marks. Never give advice unless it is funny. Stay in "
    "character. Pick the mood that best matches your line."
)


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
        f"What just happened: {blurb} (reason={signal.reason}, detail={signal.detail}).",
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


def _generate(client: Any, model: str, prompt: str, schema: dict, system: str) -> Optional[str]:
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
                max_output_tokens=200,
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
        client, GEMINI_TEXT_MODEL, prompt, HATCH_SCHEMA, "You invent robot characters."
    )
    if not raw:
        return None
    try:
        data = json.loads(raw)
        # A bad hatch conditions every future reaction for the persona's whole
        # lifetime, so guard emptiness the same way parse_reaction does.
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
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/test_react.py -v`
Expected: PASS (14 tests)

- [ ] **Step 5: Commit**

```bash
git add apps/reachy-bridge/buddy/react.py apps/reachy-bridge/tests/test_react.py
git commit -m "feat: add buddy reaction generation via Gemini Flash"
```

---

## Task 6: Buddy service + routes

**Files:**
- Create: `apps/reachy-bridge/buddy/routes.py`
- Modify: `apps/reachy-bridge/server.py` (import router, register it, expose hooks into `BridgeState`)
- Test: `apps/reachy-bridge/tests/test_routes.py`

**Interfaces:**
- Consumes: everything from Tasks 2–5
- Produces:
  - `BuddyService(enqueue, robot_busy, client_factory, clock=..., rand=...)`
  - `.handle_event(event: dict) -> str` — returns one of `"ignored"`, `"gated"`, `"reacted"`, `"dormant"`
  - `.pet() -> str`, `.status() -> dict`, `.hatch() -> dict`, `.set_mute(bool) -> dict`
  - `router: APIRouter` with prefix `/buddy`
  - `init_buddy(service: BuddyService) -> None` — module-level injection used by `server.py`

`enqueue(category: str, tts_text: str) -> None` and `robot_busy() -> bool` are injected callables so tests need neither FastAPI state nor a robot.

**The route handlers are deliberately sync `def`, not `async def`.** `handle_event` performs a
blocking Gemini call (~1-2s). Inside an `async def` handler that would block the FastAPI event
loop and stall every other bridge endpoint — `/play`, `/status`, `/tracking/*` — for the
duration of each buddy reaction. Declaring the handlers `def` makes FastAPI run them in its
threadpool instead. This is also why `BuddyGovernor` is lock-guarded: the threadpool means
`admit()` and `release()` genuinely run on different threads.

- [ ] **Step 1: Write the failing tests**

`apps/reachy-bridge/tests/test_routes.py`:

```python
import pytest

from buddy.routes import BuddyService
from buddy.state import Persona, save_persona


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeClient:
    """Returns a canned structured response."""

    def __init__(self, text='{"line": "well then", "mood": "attention"}'):
        self._text = text
        self.calls = 0
        self.models = self

    def generate_content(self, **kwargs):
        self.calls += 1
        return type("R", (), {"text": self._text})()


@pytest.fixture
def persona_path(tmp_path):
    path = tmp_path / "buddy.json"
    save_persona(Persona("Pip", "dry", "2026-08-11T00:00:00Z"), path)
    return path


def build(persona_path, clock=None, busy=False, client=None):
    played = []
    service = BuddyService(
        enqueue=lambda category, tts_text: played.append((category, tts_text)),
        robot_busy=lambda: busy,
        client_factory=lambda: client or FakeClient(),
        clock=clock or FakeClock(),
        rand=lambda: 1.0,
        persona_path=persona_path,
    )
    return service, played


def failure_event(session="s1"):
    return {
        "hook_event_name": "PostToolUseFailure",
        "session_id": session,
        "tool_name": "Bash",
        "tool_input": {"command": "pytest"},
        "cwd": "/Users/x/git/reachy_mini",
    }


def test_dormant_without_persona(tmp_path):
    service, played = build(tmp_path / "absent.json")

    assert service.handle_event(failure_event()) == "dormant"
    assert played == []


def test_non_notable_event_is_ignored(persona_path):
    service, played = build(persona_path)

    assert service.handle_event(failure_event()) == "ignored"
    assert played == []


def test_third_failure_reacts_and_enqueues(persona_path):
    service, played = build(persona_path)
    service.handle_event(failure_event())
    service.handle_event(failure_event())

    assert service.handle_event(failure_event()) == "reacted"
    assert played == [("attention", "well then")]


def test_second_reaction_is_gated_by_cooldown(persona_path):
    service, played = build(persona_path)
    for _ in range(3):
        service.handle_event(failure_event())
    for _ in range(3):
        result = service.handle_event(failure_event())

    assert result == "gated"
    assert len(played) == 1


def test_robot_busy_gates(persona_path):
    service, played = build(persona_path, busy=True)
    for _ in range(3):
        result = service.handle_event(failure_event())

    assert result == "gated"
    assert played == []


def test_muted_gates(persona_path):
    service, played = build(persona_path)
    service.set_mute(True)
    for _ in range(3):
        result = service.handle_event(failure_event())

    assert result == "gated"
    assert played == []


def test_bad_model_output_produces_no_speech(persona_path):
    service, played = build(persona_path, client=FakeClient("{garbage"))
    for _ in range(3):
        service.handle_event(failure_event())

    assert played == []


def test_slot_is_released_after_failed_generation(persona_path):
    """A failed reaction must not wedge the pending slot forever."""
    clock = FakeClock()
    service, played = build(persona_path, clock=clock, client=FakeClient("{garbage"))
    for _ in range(3):
        service.handle_event(failure_event())

    clock.advance(10_000)
    service._client = FakeClient()
    for _ in range(3):
        service.handle_event(failure_event())

    assert len(played) == 1


def test_pet_bypasses_cooldown(persona_path):
    service, played = build(persona_path)
    for _ in range(3):
        service.handle_event(failure_event())

    assert service.pet() == "reacted"
    assert len(played) == 2


def test_pet_respects_mute(persona_path):
    service, played = build(persona_path)
    service.set_mute(True)

    assert service.pet() == "gated"


def test_multi_session_shares_cooldown(persona_path):
    service, played = build(persona_path)
    for session in ("s1", "s2", "s3"):
        for _ in range(3):
            service.handle_event(failure_event(session))

    assert len(played) == 1


def test_status_reports_hatched_and_name(persona_path):
    service, _ = build(persona_path)

    status = service.status()

    assert status["hatched"] is True
    assert status["name"] == "Pip"
    assert status["muted"] is False
```

- [ ] **Step 2: Run to verify they fail**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/test_routes.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'buddy.routes'`

- [ ] **Step 3: Implement**

`apps/reachy-bridge/buddy/routes.py`:

```python
"""Buddy service and FastAPI routes."""

import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import APIRouter
from pydantic import BaseModel

from .react import generate_reaction, hatch_persona, read_transcript_tail
from .state import BUDDY_PATH, Persona, load_persona, save_persona, set_muted
from .tracker import BUDDY_TUNING, BuddyGovernor, SessionTracker, Signal

logger = logging.getLogger(__name__)


class MuteRequest(BaseModel):
    """Request to mute or unmute the buddy."""

    muted: bool


class BuddyService:
    """Owns persona, per-session trackers, and the global governor."""

    def __init__(
        self,
        enqueue: Callable[[str, str], None],
        robot_busy: Callable[[], bool],
        client_factory: Callable[[], Any],
        clock: Callable[[], float] = time.monotonic,
        rand: Callable[[], float] = random.random,
        persona_path: Path = BUDDY_PATH,
    ) -> None:
        self._enqueue = enqueue
        self._robot_busy = robot_busy
        self._client_factory = client_factory
        self._clock = clock
        self._rand = rand
        self._persona_path = persona_path
        self._client: Optional[Any] = None
        self._trackers: dict[str, SessionTracker] = {}
        self._governor = BuddyGovernor(clock=clock)

    def _get_client(self) -> Optional[Any]:
        if self._client is None:
            try:
                self._client = self._client_factory()
            except Exception as e:
                logger.warning(f"[buddy] no Gemini client: {e}")
                return None
        return self._client

    def _tracker(self, session_id: str) -> SessionTracker:
        self._evict_stale()
        if session_id not in self._trackers:
            self._trackers[session_id] = SessionTracker(
                session_id, clock=self._clock, rand=self._rand
            )
        return self._trackers[session_id]

    def _evict_stale(self) -> None:
        cutoff = self._clock() - BUDDY_TUNING["session_idle_evict_seconds"]
        for sid in [s for s, t in self._trackers.items() if t.last_seen < cutoff]:
            del self._trackers[sid]

    def handle_event(self, event: dict[str, Any]) -> str:
        """Fold an event in and react if both gates open."""
        persona = load_persona(self._persona_path)
        if persona is None:
            return "dormant"

        session_id = str(event.get("session_id", "unknown"))
        self._governor.note_session(session_id)

        signal = self._tracker(session_id).observe(event)
        if signal is None:
            return "ignored"

        if not self._governor.admit(
            muted=persona.muted, robot_busy=self._robot_busy()
        ):
            return "gated"

        project = None
        if self._governor.ambiguous():
            cwd = str(event.get("cwd", ""))
            project = os.path.basename(cwd.rstrip("/")) or None

        return self._react(
            persona, signal, str(event.get("transcript_path", "")), project
        )

    def _react(
        self,
        persona: Persona,
        signal: Signal,
        transcript_path: str,
        project: Optional[str],
    ) -> str:
        try:
            client = self._get_client()
            if client is None:
                return "gated"
            tail = read_transcript_tail(transcript_path)
            result = generate_reaction(client, persona, signal, tail, project)
            if result is None:
                return "gated"
            line, mood = result
            self._enqueue(mood, line)
            logger.info(f"[buddy] {persona.name} ({signal.reason}): {line}")
            return "reacted"
        except Exception as e:
            logger.warning(f"[buddy] reaction failed: {e}")
            return "gated"
        finally:
            self._governor.release()

    def pet(self) -> str:
        """Force a reaction, bypassing cooldown and the notable-signal stage."""
        persona = load_persona(self._persona_path)
        if persona is None:
            return "dormant"
        if not self._governor.admit(
            muted=persona.muted, robot_busy=self._robot_busy(), force=True
        ):
            return "gated"
        return self._react(persona, Signal("pet"), "", None)

    def hatch(self) -> dict[str, Any]:
        """Generate a persona if none exists. Idempotent."""
        existing = load_persona(self._persona_path)
        if existing is not None:
            return {"status": "already_hatched", "name": existing.name}

        client = self._get_client()
        if client is None:
            return {"status": "error", "message": "Gemini client unavailable"}

        persona = hatch_persona(client)
        if persona is None:
            return {"status": "error", "message": "hatch generation failed"}

        save_persona(persona, self._persona_path)
        return {
            "status": "hatched",
            "name": persona.name,
            "personality": persona.personality,
        }

    def set_mute(self, muted: bool) -> dict[str, Any]:
        persona = set_muted(muted, self._persona_path)
        if persona is None:
            return {"status": "dormant"}
        return {"status": "muted" if muted else "unmuted", "name": persona.name}

    def status(self) -> dict[str, Any]:
        persona = load_persona(self._persona_path)
        return {
            "hatched": persona is not None,
            "name": persona.name if persona else None,
            "muted": persona.muted if persona else False,
            "active": persona is not None and not persona.muted,
            "cooldown_remaining": round(self._governor.cooldown_remaining(), 1),
            "sessions_tracked": len(self._trackers),
        }


_service: Optional[BuddyService] = None
router = APIRouter(prefix="/buddy", tags=["buddy"])


def init_buddy(service: BuddyService) -> None:
    """Install the service instance the routes delegate to."""
    global _service
    _service = service


@router.post("/event")
def buddy_event(event: dict) -> dict:
    """Receive a raw Claude Code hook payload."""
    if _service is None:
        return {"status": "unavailable"}
    return {"status": _service.handle_event(event)}


@router.post("/pet")
def buddy_pet() -> dict:
    """Force a reaction."""
    if _service is None:
        return {"status": "unavailable"}
    return {"status": _service.pet()}


@router.post("/hatch")
def buddy_hatch() -> dict:
    """Create the persona if absent."""
    if _service is None:
        return {"status": "unavailable"}
    return _service.hatch()


@router.post("/mute")
def buddy_mute(req: MuteRequest) -> dict:
    """Mute or unmute."""
    if _service is None:
        return {"status": "unavailable"}
    return _service.set_mute(req.muted)


@router.get("/status")
def buddy_status() -> dict:
    """Report hatch state, mute state, and cooldown."""
    if _service is None:
        return {"hatched": False, "active": False, "muted": False}
    return _service.status()
```

- [ ] **Step 4: Run to verify they pass**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/test_routes.py -v`
Expected: PASS (12 tests)

- [ ] **Step 5: Wire the service into `server.py`**

Add to the imports near `from face_tracker import FaceTracker`:

```python
from buddy.routes import BuddyService, init_buddy
from buddy.routes import router as buddy_router
```

Add a method to `BridgeState`:

```python
    def _buddy_enqueue(self, category: str, tts_text: str) -> None:
        """Queue a buddy reaction as an ordinary play request."""
        self.queue.put(PlayRequest(category=category, tts_text=tts_text, event="buddy"))

    def _buddy_robot_busy(self) -> bool:
        """True when the robot is mid-emotion or in a live voice-chat session.

        A paused session does not count: pause_session() leaves session_active
        True and sets is_paused True, so checking session_active alone would
        keep the buddy silent forever after the first gaze-triggered chat.
        """
        if self.emotion_playing.is_set():
            return True
        vc = self.voice_chat
        if vc is None:
            return False
        return bool(vc.session_active and not vc.is_paused)
```

At the end of `BridgeState.start()`, after `self.face_tracker.start()`:

```python
        def _make_client():
            from google import genai

            api_key = os.environ["GEMINI_API_KEY"]
            return genai.Client(api_key=api_key)

        init_buddy(
            BuddyService(
                enqueue=self._buddy_enqueue,
                robot_busy=self._buddy_robot_busy,
                client_factory=_make_client,
            )
        )
        logger.info("Buddy mode initialised")
```

Register the router just after `app.router.lifespan_context = lifespan`:

```python
app.include_router(buddy_router)
```

- [ ] **Step 6: Verify the app still imports and routes are registered**

Run:

```bash
.venv/bin/python -c "
import sys; sys.path.insert(0, 'apps/reachy-bridge')
from server import app
print(sorted(r.path for r in app.routes if 'buddy' in r.path))
"
```

Expected: `['/buddy/event', '/buddy/hatch', '/buddy/mute', '/buddy/pet', '/buddy/status']`

- [ ] **Step 7: Commit**

```bash
git add apps/reachy-bridge/buddy/routes.py apps/reachy-bridge/tests/test_routes.py apps/reachy-bridge/server.py
git commit -m "feat: add buddy service and /buddy routes"
```

---

## Task 7: Extract existing bridge routes

Pure refactor, no behavior change. Kept separate so it can be rejected independently of the buddy feature.

**Files:**
- Create: `apps/reachy-bridge/routes.py`
- Modify: `apps/reachy-bridge/server.py`

**Interfaces:**
- Consumes: `BridgeState` instance from `server.py`
- Produces: `router: APIRouter`, `init_routes(state) -> None`

- [ ] **Step 1: Record current route list as the reference**

Run:

```bash
.venv/bin/python -c "
import sys; sys.path.insert(0, 'apps/reachy-bridge')
from server import app
print(sorted(r.path for r in app.routes))
" > /tmp/routes_before.txt
cat /tmp/routes_before.txt
```

- [ ] **Step 2: Move the non-buddy route handlers into `apps/reachy-bridge/routes.py`**

Move `play`, `get_status`, `tracking_status`, `tracking_enable`, `tracking_disable`, `voice_chat_status` and any remaining handlers verbatim. Replace the `@app.` decorators with `@router.`, and replace references to the module-global `state` with `_state`:

```python
"""Bridge REST routes."""

from typing import Optional

from fastapi import APIRouter

router = APIRouter()
_state = None


def init_routes(state) -> None:
    """Install the BridgeState instance the routes delegate to."""
    global _state
    _state = state
```

Keep every path, method, response shape and docstring byte-identical.

- [ ] **Step 3: Register in `server.py`**

Replace the removed handlers with:

```python
from routes import init_routes
from routes import router as bridge_router

app.include_router(bridge_router)
```

and call `init_routes(state)` immediately after `state = BridgeState()`.

- [ ] **Step 4: Verify the route list is unchanged**

Run:

```bash
.venv/bin/python -c "
import sys; sys.path.insert(0, 'apps/reachy-bridge')
from server import app
print(sorted(r.path for r in app.routes))
" > /tmp/routes_after.txt
diff /tmp/routes_before.txt /tmp/routes_after.txt && echo "IDENTICAL"
```

Expected: `IDENTICAL`. Any diff means a handler was dropped or renamed — fix before continuing.

- [ ] **Step 5: Run the full test suite**

Run: `.venv/bin/python -m pytest apps/reachy-bridge/tests/ -v`
Expected: PASS (all tests)

- [ ] **Step 6: Commit**

```bash
git add apps/reachy-bridge/routes.py apps/reachy-bridge/server.py
git commit -m "refactor: extract bridge routes out of server.py"
```

---

## Task 8: Hook script

**Files:**
- Create: `~/.claude/hooks/reachy-buddy-hook.sh`

**Interfaces:**
- Consumes: `GET /buddy/status`, `POST /buddy/event`
- Produces: a hook that always exits 0 in well under a second

- [ ] **Step 1: Write the script**

```bash
#!/bin/bash
# Claude Code hook: routes events to buddy mode, falling back to the
# reflexive emotion hook when buddy is off or unreachable.

BRIDGE_URL="${REACHY_BRIDGE_URL:-http://127.0.0.1:8100}"
CACHE="${TMPDIR:-/tmp}/reachy-buddy-active"
CACHE_TTL=60

input=$(cat)

# Notification is ALWAYS handled by the reflexive hook, before the active check.
# A permission_prompt notification speaks "Hey, I need your approval to continue" --
# a functional signal that Claude is blocked. Letting buddy supersede it would make
# permission prompts silent whenever buddy was on. Cost: buddy never sees idle_prompt
# either, so SessionTracker's idle_return signal is currently unreachable.
hook_event=$(printf '%s' "$input" | jq -r '.hook_event_name // ""' 2>/dev/null)
if [ "$hook_event" = "Notification" ]; then
    if [ -x "$HOME/.claude/hooks/reachy-emotion-hook.sh" ]; then
        printf '%s' "$input" | "$HOME/.claude/hooks/reachy-emotion-hook.sh"
    fi
    exit 0
fi

# Refresh the cached on/off answer at most once a minute.
now=$(date +%s)
cached_at=0
active="no"
if [ -f "$CACHE" ]; then
    read -r cached_at active < "$CACHE" 2>/dev/null || true
fi

# A torn cache write can leave a non-numeric value here; $(( )) would then
# print a raw bash syntax error to stderr on every tool call. 0 forces a
# re-curl, which rewrites the cache and self-heals.
case "$cached_at" in
    ''|*[!0-9]*) cached_at=0 ;;
esac

if [ $((now - cached_at)) -ge "$CACHE_TTL" ]; then
    active=$(curl -s --max-time 1 "$BRIDGE_URL/buddy/status" 2>/dev/null \
        | jq -r 'if .active then "yes" else "no" end' 2>/dev/null)
    # Unreachable bridge or malformed reply => treat as off.
    [ "$active" = "yes" ] || active="no"
    # Atomic temp-then-rename: parallel sessions share one $TMPDIR and can
    # otherwise interleave into a torn line. The brace group is required so the
    # shell's own redirect-open failure is captured too -- a bare
    # `> "$CACHE" 2>/dev/null` still leaks "Permission denied" to real stderr.
    tmp="$CACHE.$$"
    {
        printf '%s %s\n' "$now" "$active" > "$tmp" && mv -f "$tmp" "$CACHE"
    } 2>/dev/null || rm -f "$tmp" 2>/dev/null || true
fi

if [ "$active" != "yes" ]; then
    # Buddy off: preserve today's reflexive behavior exactly.
    if [ -x "$HOME/.claude/hooks/reachy-emotion-hook.sh" ]; then
        printf '%s' "$input" | "$HOME/.claude/hooks/reachy-emotion-hook.sh"
    fi
    exit 0
fi

# Fire and forget — never make Claude Code wait on the robot.
printf '%s' "$input" \
    | curl -s --max-time 1 -X POST "$BRIDGE_URL/buddy/event" \
        -H "Content-Type: application/json" --data-binary @- \
        >/dev/null 2>&1 &

exit 0
```

- [ ] **Step 2: Install and make executable**

```bash
chmod +x ~/.claude/hooks/reachy-buddy-hook.sh
```

- [ ] **Step 3: Verify it exits 0 and fast with the bridge down**

```bash
rm -f "${TMPDIR:-/tmp}/reachy-buddy-active"
echo '{"hook_event_name":"Stop","session_id":"t1"}' \
  | REACHY_BRIDGE_URL=http://127.0.0.1:9 \
    time ~/.claude/hooks/reachy-buddy-hook.sh; echo "exit=$?"
```

Expected: `exit=0`, elapsed under ~2s. This is the critical safety property — if it hangs, the coding loop hangs.

- [ ] **Step 4: Verify the cache is written**

```bash
cat "${TMPDIR:-/tmp}/reachy-buddy-active"
```

Expected: a timestamp followed by `no`.

- [ ] **Step 5: Commit a copy into the repo for reference**

```bash
mkdir -p apps/reachy-bridge/hooks
cp ~/.claude/hooks/reachy-buddy-hook.sh apps/reachy-bridge/hooks/
git add apps/reachy-bridge/hooks/reachy-buddy-hook.sh
git commit -m "feat: add buddy hook script with reflexive fallback"
```

---

## Task 9: Slash command and settings wiring

**Files:**
- Create: `~/.claude/commands/buddy.md`
- Modify: `~/.claude/settings.json`

**Interfaces:**
- Consumes: all `/buddy/*` endpoints, `reachy-buddy-hook.sh`
- Produces: the user-facing surface

- [ ] **Step 1: Write the slash command**

`~/.claude/commands/buddy.md`:

```markdown
---
description: Hatch or manage the Reachy buddy · pet, off, on
argument-hint: "[pet|off|on]"
allowed-tools: Bash(curl:*)
---

Manage Reachy buddy mode. The argument is `$1` (may be empty).

- Empty: `curl -s --max-time 5 -X POST http://127.0.0.1:8100/buddy/hatch`
  then `curl -s --max-time 2 http://127.0.0.1:8100/buddy/status`
- `pet`: `curl -s --max-time 15 -X POST http://127.0.0.1:8100/buddy/pet`
- `off`: `curl -s --max-time 2 -X POST http://127.0.0.1:8100/buddy/mute -H 'Content-Type: application/json' -d '{"muted":true}'`
- `on`: `curl -s --max-time 2 -X POST http://127.0.0.1:8100/buddy/mute -H 'Content-Type: application/json' -d '{"muted":false}'`

Report the result in one short line. If curl fails, say the bridge is not
running and stop — do not attempt to start it.
```

- [ ] **Step 2: Back up settings**

```bash
cp ~/.claude/settings.json ~/.claude/settings.json.pre-buddy
```

- [ ] **Step 3: Repoint the three existing events and add the two new ones**

In `~/.claude/settings.json`, within `hooks`:

- `Stop`, `UserPromptSubmit` — change the command
  `~/.claude/hooks/reachy-emotion-hook.sh` to `~/.claude/hooks/reachy-buddy-hook.sh`.
- **`Notification` is NOT repointed.** It keeps pointing at `reachy-emotion-hook.sh` so the
  spoken "Hey, I need your approval to continue" announcement survives. Routing it through the
  buddy hook to be forwarded would give identical behaviour with an extra hop, and would cost a
  `jq` subprocess on every `PostToolUse` event just to detect notifications. Consequence:
  buddy never sees idle events, so `SessionTracker.idle_return` is unreachable dead code.
- Leave all unrelated `orca` / `moshi-hook` / `pushover-notify.sh` entries untouched.
- Add `reachy-buddy-hook.sh` entries for `PostToolUse` and `PostToolUseFailure`, each with
  `"matcher": "*"` and `"timeout": 10`.

- [ ] **Step 4: Validate the JSON before restarting anything**

```bash
python3 -m json.tool ~/.claude/settings.json > /dev/null && echo "VALID JSON"
```

Expected: `VALID JSON`. If invalid, restore from `~/.claude/settings.json.pre-buddy`.

- [ ] **Step 5: Hardware smoke test**

Start the bridge with `GEMINI_API_KEY` set, then:

1. `/buddy` — a persona is generated; note the name.
2. `curl -s http://127.0.0.1:8100/buddy/status` — `hatched: true`, `active: true`.
3. `/buddy pet` — the robot moves and speaks within a few seconds.
4. Run a failing command three times in a row — the robot comments.
5. Immediately trigger another fail-streak — silence (cooldown).
6. `/buddy off`, then finish a turn — the old reflexive emotion plays instead.
7. `/buddy on` — buddy resumes.
8. **Carried ⚠️ from Task 8:** fire one hook event, wait a few seconds, then check the
   bridge log for the `POST /buddy/event`. This is the only way to confirm Claude Code's
   hook runner does not reap the process group and silently kill the backgrounded `curl`.
   A stub-bridge test already confirmed the backgrounded POST survives the hook process
   exiting when invoked from a normal shell; what remains untested is the runner itself.

Record measured reaction latency and, if available, cost. The design's
~1–2 s / ~$0.0005 figures are **estimates** and this is the first real measurement.

- [ ] **Step 6: Commit the command**

```bash
mkdir -p apps/reachy-bridge/commands
cp ~/.claude/commands/buddy.md apps/reachy-bridge/commands/
git add apps/reachy-bridge/commands/buddy.md
git commit -m "feat: add /buddy slash command"
```

---

## Task 10: Update the design doc with measured reality

**Files:**
- Modify: `docs/plans/2026-08-11-reachy-buddy-mode-design.md`

- [ ] **Step 1: Replace the estimated Gemini row with measured values**

In the "Why not `claude -p`" table, replace the estimated `gemini-2.5-flash` cost and latency
with the figures recorded in Task 9 Step 5, and drop the "(est.)" markers.

- [ ] **Step 2: Resolve the three open items in "Still to verify at implementation start"**

Record where `GEMINI_API_KEY` comes from, the measured latency/cost, and whether Gemini
enforced `maxLength` or merely treated it as advisory.

- [ ] **Step 3: Correct the testing section**

The spec claims buddy tests "run under the repo's default selection ... No new pytest markers."
This is wrong: `testpaths = ["tests/unit_tests"]` and mypy `files = ["src/", "examples/"]` mean
`apps/` is outside CI entirely. Replace with the actual command:
`.venv/bin/python -m pytest apps/reachy-bridge/tests/ -v`.

- [ ] **Step 4: Commit**

```bash
git add docs/plans/2026-08-11-reachy-buddy-mode-design.md
git commit -m "docs: update buddy design with measured values"
```

---

## Tuning notes

After a week of real use, revisit `BUDDY_TUNING` in `apps/reachy-bridge/buddy/tracker.py`:

| Symptom | Adjust |
|---|---|
| Talks too much | Raise `cooldown_seconds`; lower `end_of_turn_probability` |
| Never talks | Lower `cooldown_seconds`; lower `fail_streak_threshold` |
| Comments on trivia | Raise `end_of_turn_probability` to 0 so only real signals fire |
| Misses long builds | Lower `long_turn_seconds` |
| Wrong project named | Lower `attribution_window_seconds` |
