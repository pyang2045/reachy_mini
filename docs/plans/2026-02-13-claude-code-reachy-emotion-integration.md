# Claude Code + Reachy Mini Emotion Integration — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make Reachy Mini react to Claude Code events (idle, permission, stop, user prompt) with queued emotions + optional voice, and expose full SDK control as MCP tools for interactive agent use.

**Architecture:** Three components — (1) a standalone bridge service (FastAPI on port 8100) with a FIFO queue, TTS, and WAV support that routes to the Reachy Mini SDK, (2) shell hook scripts that `curl` to the bridge, and (3) a FastMCP-based MCP server for interactive control from Claude Code.

**Tech Stack:** Python 3.10+ with `fastapi`, `uvicorn`, `fastmcp`, `reachy_mini`, `openai` (TTS), `pyttsx3` (local TTS fallback). Bash for hooks.

---

## Architecture

```
      HOOKS / SHELL / MCP / FUTURE VOICE
             |
        curl POST :8100
             |
             v
    +-----------------------------------+
    | BRIDGE SERVICE (standalone :8100) |
    |                                   |
    | POST /play                        |
    |   { emotion, category,            |
    |     voice_file, tts_text }        |
    |                                   |
    | +-- Queue (FIFO) ----------+      |
    | | 1. emotion:greeting +TTS |      |
    | | 2. emotion:idle +wav     |      |
    | +--- processed one-by-one -+      |
    |                                   |
    | GET /status  (queue depth, etc.)  |
    | GET /emotions (list available)    |
    |                                   |
    | ReachyMini SDK (persistent)       |
    | TTS: OpenAI API or pyttsx3        |
    | Audio: SDK play_sound()           |
    +----------------+------------------+
                     |
                SDK calls
                     |
              +------v------+
              | DAEMON :8000|
              +------+------+
                     |
              +------v------+
              |    ROBOT    |
              +-------------+

    MCP SERVER (Claude Code tools)
    |
    | motion tools: SDK direct (instant)
    | emotion tools: curl to bridge (queued)
    |
```

---

## Task 1: Create the bridge service

**Files:**
- Create: `~/.claude/services/reachy-bridge/server.py`
- Create: `~/.claude/services/reachy-bridge/tts.py`
- Create: `~/.claude/services/reachy-bridge/requirements.txt`

### Step 1: Create project directory

Run:
```bash
mkdir -p ~/.claude/services/reachy-bridge
```

### Step 2: Write requirements.txt

```
fastapi>=0.115,<1
uvicorn[standard]>=0.34,<1
reachy_mini
numpy
openai>=1.0
pyttsx3>=2.90
```

### Step 3: Write the TTS module

Create `~/.claude/services/reachy-bridge/tts.py`:

```python
"""Configurable TTS engine: OpenAI API (high quality) or pyttsx3 (local fallback)."""

import logging
import os
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


def tts_openai(text: str, voice: str = "nova") -> Path:
    """Generate speech via OpenAI TTS API. Returns path to temp WAV file."""
    from openai import OpenAI

    client = OpenAI()
    response = client.audio.speech.create(model="tts-1", voice=voice, input=text)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    response.stream_to_file(tmp.name)
    return Path(tmp.name)


def tts_local(text: str) -> Path:
    """Generate speech via pyttsx3 (offline). Returns path to temp WAV file."""
    import pyttsx3

    engine = pyttsx3.init()
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    engine.save_to_file(text, tmp.name)
    engine.runAndWait()
    return Path(tmp.name)


def generate_speech(text: str) -> Path:
    """Generate speech using the best available TTS engine.

    Uses OpenAI if OPENAI_API_KEY is set, otherwise falls back to pyttsx3.
    """
    if os.environ.get("OPENAI_API_KEY"):
        try:
            return tts_openai(text)
        except Exception as e:
            logger.warning(f"OpenAI TTS failed, falling back to local: {e}")
            return tts_local(text)
    else:
        return tts_local(text)
```

### Step 4: Write the bridge service

Create `~/.claude/services/reachy-bridge/server.py`:

```python
"""Reachy Mini Bridge Service — queued emotion + voice playback via REST API."""

import logging
import os
import random
import threading
from pathlib import Path
from queue import Empty, Queue
from typing import Optional

from fastapi import FastAPI
from pydantic import BaseModel
from reachy_mini import ReachyMini
from reachy_mini.motion.recorded_move import RecordedMoves

from tts import generate_speech

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Reachy Mini Bridge", version="1.0.0")

EMOTIONS_DATASET = "pollen-robotics/reachy-mini-emotions-library"

EMOTION_CATEGORIES: dict[str, list[str]] = {
    "idle": ["boredom1", "boredom2", "tired1", "indifferent1", "sleep1"],
    "attention": ["inquiring1", "inquiring2", "curious1", "attentive1", "attentive2"],
    "success": ["success1", "success2", "enthusiastic1", "proud1", "cheerful1"],
    "greeting": ["welcoming1", "welcoming2", "enthusiastic2", "helpful1"],
}


class PlayRequest(BaseModel):
    """Request to play an emotion with optional voice."""

    emotion: Optional[str] = None
    category: Optional[str] = None
    voice_file: Optional[str] = None
    tts_text: Optional[str] = None


class BridgeState:
    """Holds the persistent SDK connection, emotion library, and work queue."""

    def __init__(self) -> None:
        self.queue: Queue[PlayRequest] = Queue()
        self.mini: Optional[ReachyMini] = None
        self.emotions: Optional[RecordedMoves] = None
        self.worker_thread: Optional[threading.Thread] = None
        self.running = False
        self.currently_playing: Optional[str] = None

    def start(self) -> None:
        logger.info("Connecting to Reachy Mini...")
        self.mini = ReachyMini(media_backend="default")
        logger.info("Loading emotions library...")
        self.emotions = RecordedMoves(EMOTIONS_DATASET)
        logger.info(f"Loaded {len(self.emotions.list_moves())} emotions")

        self.running = True
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()
        logger.info("Bridge service ready")

    def stop(self) -> None:
        self.running = False
        if self.mini:
            self.mini.__exit__(None, None, None)

    def _resolve_emotion(self, req: PlayRequest) -> Optional[str]:
        """Resolve a PlayRequest to a specific emotion name."""
        if req.emotion:
            return req.emotion
        if req.category and req.category in EMOTION_CATEGORIES:
            return random.choice(EMOTION_CATEGORIES[req.category])
        return None

    def _worker(self) -> None:
        """Process queue items one at a time."""
        while self.running:
            try:
                req = self.queue.get(timeout=1.0)
            except Empty:
                continue

            try:
                emotion_name = self._resolve_emotion(req)

                # Play TTS voice (generates WAV, then plays via SDK)
                tts_path: Optional[Path] = None
                if req.tts_text:
                    logger.info(f"Generating TTS: {req.tts_text!r}")
                    tts_path = generate_speech(req.tts_text)

                # Play custom voice file
                voice_path = req.voice_file or (str(tts_path) if tts_path else None)
                if voice_path and self.mini:
                    logger.info(f"Playing voice: {voice_path}")
                    self.mini.media.play_sound(voice_path)

                # Play emotion animation
                if emotion_name and self.emotions and self.mini:
                    self.currently_playing = emotion_name
                    logger.info(f"Playing emotion: {emotion_name}")
                    move = self.emotions.get(emotion_name)
                    self.mini.play_move(move, initial_goto_duration=1.0)
                    self.currently_playing = None

                # Clean up temp TTS file
                if tts_path and tts_path.exists():
                    os.unlink(tts_path)

            except Exception as e:
                logger.error(f"Error processing queue item: {e}")
                self.currently_playing = None
            finally:
                self.queue.task_done()


state = BridgeState()


@app.on_event("startup")
async def startup() -> None:
    state.start()


@app.on_event("shutdown")
async def shutdown() -> None:
    state.stop()


@app.post("/play")
async def play(req: PlayRequest) -> dict:
    """Queue an emotion + optional voice for playback."""
    if not req.emotion and not req.category and not req.voice_file and not req.tts_text:
        return {"status": "error", "message": "Provide at least one of: emotion, category, voice_file, tts_text"}

    state.queue.put(req)
    emotion = state._resolve_emotion(req)
    return {
        "status": "queued",
        "queue_depth": state.queue.qsize(),
        "emotion": emotion,
        "has_voice": bool(req.voice_file or req.tts_text),
    }


@app.get("/status")
async def status() -> dict:
    """Get bridge service status."""
    return {
        "connected": state.mini is not None,
        "queue_depth": state.queue.qsize(),
        "currently_playing": state.currently_playing,
        "running": state.running,
    }


@app.get("/emotions")
async def list_emotions() -> dict:
    """List available emotions and categories."""
    return {
        "categories": EMOTION_CATEGORIES,
        "all_emotions": state.emotions.list_moves() if state.emotions else [],
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("REACHY_BRIDGE_PORT", "8100"))
    uvicorn.run(app, host="0.0.0.0", port=port)
```

### Step 5: Create venv and install dependencies

Run:
```bash
cd ~/.claude/services/reachy-bridge
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 6: Test the server starts

Run (requires Reachy Mini daemon running on :8000):
```bash
cd ~/.claude/services/reachy-bridge
source .venv/bin/activate
python server.py
```

Expected: Server starts on port 8100, connects to Reachy Mini, loads emotions.

Test endpoints:
```bash
# Check status
curl http://localhost:8100/status

# List emotions
curl http://localhost:8100/emotions

# Play an emotion by category
curl -X POST http://localhost:8100/play -H 'Content-Type: application/json' -d '{"category": "greeting"}'

# Play a specific emotion with TTS
curl -X POST http://localhost:8100/play -H 'Content-Type: application/json' -d '{"emotion": "curious1", "tts_text": "Hey, I need your help!"}'
```

### Step 7: Commit

```bash
cd ~/.claude/services/reachy-bridge && git init && git add . && git commit -m "feat: reachy mini bridge service with queue, TTS, and emotion playback"
```

---

## Task 2: Create the Claude Code hook scripts

**Files:**
- Create: `~/.claude/hooks/reachy-emotion-hook.sh`

### Step 1: Write the hook script

This reads Claude Code hook JSON from stdin, maps event to category + optional TTS text, and POSTs to the bridge service.

```bash
#!/bin/bash
# Claude Code hook: queues Reachy Mini emotions via the bridge service.
# Receives JSON on stdin from Claude Code hook system.

BRIDGE_URL="${REACHY_BRIDGE_URL:-http://localhost:8100}"

# Read full stdin
input=$(cat)

# Extract hook event name
hook_event=$(echo "$input" | jq -r '.hook_event_name // ""')

# Map event to emotion category and optional TTS
category=""
tts_text=""

case "$hook_event" in
    "Notification")
        notification_type=$(echo "$input" | jq -r '.title // ""')
        case "$notification_type" in
            *"idle"*|*"idle_prompt"*)
                category="idle"
                ;;
            *"permission"*|*"permission_prompt"*)
                category="attention"
                tts_text="Hey, I need your approval to continue."
                ;;
            *)
                category="attention"
                ;;
        esac
        ;;
    "Stop")
        category="success"
        ;;
    "UserPromptSubmit")
        category="greeting"
        ;;
    *)
        exit 0
        ;;
esac

# Build JSON payload
payload=$(jq -n \
    --arg cat "$category" \
    --arg tts "$tts_text" \
    '{category: $cat} + (if $tts != "" then {tts_text: $tts} else {} end)')

# POST to bridge (background, fail silently)
curl -s -X POST "${BRIDGE_URL}/play" \
    -H 'Content-Type: application/json' \
    -d "$payload" \
    > /dev/null 2>&1 &

exit 0
```

### Step 2: Make executable and test with mock JSON

Run:
```bash
chmod +x ~/.claude/hooks/reachy-emotion-hook.sh

# Test idle notification
echo '{"hook_event_name":"Notification","title":"idle_prompt"}' | ~/.claude/hooks/reachy-emotion-hook.sh

# Test permission notification (with TTS)
echo '{"hook_event_name":"Notification","title":"permission_prompt"}' | ~/.claude/hooks/reachy-emotion-hook.sh

# Test stop
echo '{"hook_event_name":"Stop"}' | ~/.claude/hooks/reachy-emotion-hook.sh

# Test user prompt
echo '{"hook_event_name":"UserPromptSubmit","user_prompt":"hello"}' | ~/.claude/hooks/reachy-emotion-hook.sh
```

Expected: Each queues an emotion on the bridge service. Permission prompt also generates TTS.

### Step 3: Commit

```bash
cd ~/.claude && git add hooks/reachy-emotion-hook.sh && git commit -m "feat: claude code hook for reachy emotion bridge"
```

---

## Task 3: Register hooks in Claude Code settings

**Files:**
- Modify: `~/.claude/settings.json`

### Step 1: Update the hooks section

Add `reachy-emotion-hook.sh` to the existing Notification matcher, and add Stop + UserPromptSubmit hooks.

The `hooks` section should become:

```json
{
  "hooks": {
    "Notification": [
      {
        "matcher": "idle_prompt|permission_prompt",
        "hooks": [
          {
            "type": "command",
            "command": "~/.claude/hooks/pushover-notify.sh",
            "timeout": 10
          },
          {
            "type": "command",
            "command": "~/.claude/hooks/reachy-emotion-hook.sh",
            "timeout": 10
          }
        ]
      }
    ],
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "~/.claude/hooks/reachy-emotion-hook.sh",
            "timeout": 10
          }
        ]
      }
    ],
    "UserPromptSubmit": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "~/.claude/hooks/reachy-emotion-hook.sh",
            "timeout": 10
          }
        ]
      }
    ]
  }
}
```

### Step 2: Validate JSON

Run:
```bash
jq . ~/.claude/settings.json > /dev/null
```

### Step 3: Commit

```bash
cd ~/.claude && git add settings.json && git commit -m "feat: register reachy emotion hooks for Notification, Stop, UserPromptSubmit"
```

---

## Task 4: Create the MCP server

**Files:**
- Create: `~/.claude/mcp/reachy-mini-mcp/server.py`
- Create: `~/.claude/mcp/reachy-mini-mcp/requirements.txt`

### Step 1: Create project directory

Run:
```bash
mkdir -p ~/.claude/mcp/reachy-mini-mcp
```

### Step 2: Write requirements.txt

```
fastmcp>=2.0,<3
reachy_mini
numpy
requests
```

### Step 3: Write the MCP server

Create `~/.claude/mcp/reachy-mini-mcp/server.py`:

```python
"""Reachy Mini MCP Server — robot control tools for Claude Code and Claude agents.

Motion tools (move_head, set_antennas, etc.) use the SDK directly for instant response.
Emotion tools route through the bridge service (port 8100) for proper queuing.
"""

from typing import Optional

import numpy as np
import requests
from fastmcp import FastMCP
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

BRIDGE_URL = "http://localhost:8100"

mcp = FastMCP(
    "Reachy Mini",
    instructions=(
        "Control a Reachy Mini robot. The robot has a 6-DOF head (Stewart platform), "
        "body rotation, and 2 antenna motors. Use play_emotion for expressive animations "
        "(queued via bridge service), and motion tools (move_head, set_antennas, etc.) for "
        "direct instant control. All angles are in degrees, positions in millimeters."
    ),
)

_mini: Optional[ReachyMini] = None


def _get_mini() -> ReachyMini:
    global _mini
    if _mini is None:
        _mini = ReachyMini(media_backend="no_media")
    return _mini


# --- Emotion tools (routed through bridge for queuing) ---


@mcp.tool
def play_emotion(name_or_category: str, tts_text: str = "") -> str:
    """Play a pre-defined emotion animation on Reachy Mini, optionally with TTS voice.

    Emotions are queued — if another is playing, this waits its turn.

    Args:
        name_or_category: An emotion category ("idle", "attention", "success", "greeting")
            or a specific emotion name ("happy1", "curious1", etc.).
        tts_text: Optional text to speak via TTS while playing the emotion.
    """
    payload: dict = {}
    categories = ["idle", "attention", "success", "greeting"]
    if name_or_category in categories:
        payload["category"] = name_or_category
    else:
        payload["emotion"] = name_or_category
    if tts_text:
        payload["tts_text"] = tts_text
    resp = requests.post(f"{BRIDGE_URL}/play", json=payload, timeout=5)
    return str(resp.json())


@mcp.tool
def list_emotions() -> dict:
    """List all available emotions and categories."""
    resp = requests.get(f"{BRIDGE_URL}/emotions", timeout=5)
    return resp.json()


@mcp.tool
def bridge_status() -> dict:
    """Get the bridge service status (queue depth, currently playing, etc.)."""
    resp = requests.get(f"{BRIDGE_URL}/status", timeout=5)
    return resp.json()


# --- Motion tools (SDK direct for instant control) ---


@mcp.tool
def move_head(
    x: float = 0, y: float = 0, z: float = 0,
    roll: float = 0, pitch: float = 0, yaw: float = 0,
    duration: float = 1.0,
) -> str:
    """Move the robot head to a target position and orientation.

    Args:
        x: X offset in mm (forward/backward).
        y: Y offset in mm (left/right).
        z: Z offset in mm (up/down). Range roughly -20 to +20.
        roll: Roll angle in degrees [-40, 40].
        pitch: Pitch angle in degrees [-40, 40].
        yaw: Yaw angle in degrees [-180, 180].
        duration: Movement duration in seconds (minimum 0.5).
    """
    mini = _get_mini()
    pose = create_head_pose(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, mm=True, degrees=True)
    mini.goto_target(head=pose, duration=max(duration, 0.5))
    return f"Head moved to x={x} y={y} z={z} roll={roll} pitch={pitch} yaw={yaw} in {duration}s"


@mcp.tool
def set_antennas(left: float = 0, right: float = 0, duration: float = 0.5) -> str:
    """Set antenna positions in degrees.

    Args:
        left: Left antenna angle in degrees.
        right: Right antenna angle in degrees.
        duration: Movement duration in seconds (minimum 0.5).
    """
    mini = _get_mini()
    mini.goto_target(antennas=[np.radians(right), np.radians(left)], duration=max(duration, 0.5))
    return f"Antennas set to left={left} right={right} degrees"


@mcp.tool
def rotate_body(yaw: float, duration: float = 1.0) -> str:
    """Rotate the robot body.

    Args:
        yaw: Body yaw angle in degrees [-160, 160].
        duration: Movement duration in seconds (minimum 0.5).
    """
    mini = _get_mini()
    mini.goto_target(body_yaw=np.radians(yaw), duration=max(duration, 0.5))
    return f"Body rotated to yaw={yaw} degrees"


@mcp.tool
def goto_target(
    x: float = 0, y: float = 0, z: float = 0,
    roll: float = 0, pitch: float = 0, yaw: float = 0,
    left_antenna: Optional[float] = None,
    right_antenna: Optional[float] = None,
    body_yaw: Optional[float] = None,
    duration: float = 1.0,
) -> str:
    """Combined movement: head + antennas + body in one smooth motion.

    All angles in degrees, positions in mm.

    Args:
        x: Head X offset in mm.
        y: Head Y offset in mm.
        z: Head Z offset in mm.
        roll: Head roll in degrees [-40, 40].
        pitch: Head pitch in degrees [-40, 40].
        yaw: Head yaw in degrees [-180, 180].
        left_antenna: Left antenna in degrees (None to keep current).
        right_antenna: Right antenna in degrees (None to keep current).
        body_yaw: Body yaw in degrees [-160, 160] (None to keep current).
        duration: Movement duration in seconds (minimum 0.5).
    """
    mini = _get_mini()
    pose = create_head_pose(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, mm=True, degrees=True)
    antennas = None
    if left_antenna is not None and right_antenna is not None:
        antennas = [np.radians(right_antenna), np.radians(left_antenna)]
    body_yaw_rad = np.radians(body_yaw) if body_yaw is not None else None
    mini.goto_target(head=pose, antennas=antennas, body_yaw=body_yaw_rad, duration=max(duration, 0.5))
    return f"Goto target complete in {duration}s"


@mcp.tool
def look_at(u: int, v: int, duration: float = 1.0) -> str:
    """Make the robot look at a point in the camera image frame.

    Args:
        u: Horizontal pixel coordinate (0=left, 640=right).
        v: Vertical pixel coordinate (0=top, 480=bottom).
        duration: Movement duration in seconds.
    """
    mini = _get_mini()
    mini.look_at_image(u, v, duration=max(duration, 0.5))
    return f"Looking at pixel ({u}, {v})"


@mcp.tool
def get_position() -> dict:
    """Get current robot state: head pose, antenna positions, head joints."""
    mini = _get_mini()
    head_pose = mini.get_current_head_pose()
    joints, antennas = mini.get_current_joint_positions()
    return {
        "head_pose_4x4": head_pose.tolist(),
        "antenna_positions_rad": antennas,
        "head_joint_positions_rad": joints,
    }


@mcp.tool
def wake_up() -> str:
    """Wake up the robot — moves to initial position and plays wake-up sound."""
    _get_mini().wake_up()
    return "Robot is awake"


@mcp.tool
def go_to_sleep() -> str:
    """Put the robot to sleep — moves head down and plays sleep sound."""
    _get_mini().goto_sleep()
    return "Robot is asleep"


if __name__ == "__main__":
    mcp.run()
```

### Step 4: Create venv and install dependencies

Run:
```bash
cd ~/.claude/mcp/reachy-mini-mcp
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 5: Test imports

Run:
```bash
cd ~/.claude/mcp/reachy-mini-mcp
source .venv/bin/activate
python -c "from server import mcp; print('MCP server imports OK')"
```

### Step 6: Commit

```bash
cd ~/.claude/mcp/reachy-mini-mcp && git init && git add . && git commit -m "feat: reachy mini MCP server with bridge-routed emotions and direct motion control"
```

---

## Task 5: Register MCP server in Claude Code

**Files:**
- Modify: `~/.claude/settings.json`

### Step 1: Add MCP server configuration

Add to `~/.claude/settings.json`:

```json
{
  "mcpServers": {
    "reachy-mini": {
      "command": "~/.claude/mcp/reachy-mini-mcp/.venv/bin/python",
      "args": ["~/.claude/mcp/reachy-mini-mcp/server.py"]
    }
  }
}
```

### Step 2: Validate JSON

Run:
```bash
jq . ~/.claude/settings.json > /dev/null
```

### Step 3: Commit

```bash
cd ~/.claude && git add settings.json && git commit -m "feat: register reachy-mini MCP server in claude code settings"
```

---

## Task 6: End-to-end integration test

**Files:** None (testing only)

### Step 1: Start the bridge service

Run:
```bash
cd ~/.claude/services/reachy-bridge
source .venv/bin/activate
python server.py
```

Verify: connects to Reachy Mini, loads emotions, listening on :8100.

### Step 2: Test bridge directly

```bash
# Status check
curl http://localhost:8100/status

# Queue multiple emotions rapidly (should play sequentially, not drop)
curl -X POST http://localhost:8100/play -H 'Content-Type: application/json' -d '{"category": "greeting"}'
curl -X POST http://localhost:8100/play -H 'Content-Type: application/json' -d '{"category": "success"}'
curl -X POST http://localhost:8100/play -H 'Content-Type: application/json' -d '{"emotion": "curious1", "tts_text": "Hello there!"}'

# Check queue depth
curl http://localhost:8100/status
```

Expected: All three play in order. Queue depth decreases as each completes.

### Step 3: Test hooks via Claude Code

Start a new Claude Code session with bridge running. Verify:
1. Type a message → greeting emotion queued
2. Let Claude idle > 60s → idle emotion queued
3. Claude requests permission → attention emotion + TTS "Hey, I need your approval" queued
4. Claude finishes task → success emotion queued

### Step 4: Test MCP tools via Claude Code

In Claude Code session, ask:
1. "Wake up the robot" → direct SDK call
2. "Play a happy emotion and say hello" → routed through bridge with TTS
3. "Move head up 10mm" → direct SDK call
4. "What's the bridge queue status?" → bridge_status tool

### Step 5: Test concurrent access

While a hook-triggered emotion is playing, use MCP to move the head.
Expected: MCP motion tool waits for bridge emotion to finish (daemon lock), or issues warning. No crashes.
