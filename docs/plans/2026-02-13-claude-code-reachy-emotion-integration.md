# Claude Code + Reachy Mini Emotion Integration — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make Reachy Mini react to Claude Code events (idle, permission, stop, user prompt) with emotions, and expose full SDK control as MCP tools for interactive agent use.

**Architecture:** Two components — (1) shell scripts that fire `curl` to the existing daemon REST API for automatic hook reactions, and (2) a FastMCP-based MCP server wrapping the ReachyMini SDK for full interactive control from Claude Code or Claude Agent SDK.

**Tech Stack:** Bash (hooks), Python 3.10+ with `fastmcp` and `reachy_mini` (MCP server), existing Reachy Mini daemon REST API.

---

## Task 1: Create the reusable emotion CLI script

**Files:**
- Create: `~/.claude/hooks/reachy-emotion.sh`

**Step 1: Write the script**

```bash
#!/bin/bash
# Reusable CLI to play Reachy Mini emotions via the daemon REST API.
# Usage: reachy-emotion.sh <category|emotion_name>
# Categories: idle, attention, success, greeting
# Direct: reachy-emotion.sh happy1

set -euo pipefail

DAEMON_URL="${REACHY_MINI_URL:-http://localhost:8000}"
DATASET="pollen-robotics/reachy-mini-emotions-library"

# Category -> emotion lists
declare -A CATEGORIES
CATEGORIES[idle]="boredom1 boredom2 tired1 indifferent1 sleep1"
CATEGORIES[attention]="inquiring1 inquiring2 curious1 attentive1 attentive2"
CATEGORIES[success]="success1 success2 enthusiastic1 proud1 cheerful1"
CATEGORIES[greeting]="welcoming1 welcoming2 enthusiastic2 helpful1"

pick_random() {
    local items=($1)
    echo "${items[$((RANDOM % ${#items[@]}))]}"
}

input="${1:-}"
if [ -z "$input" ]; then
    echo "Usage: reachy-emotion.sh <category|emotion_name>" >&2
    echo "Categories: ${!CATEGORIES[*]}" >&2
    exit 1
fi

# If input is a category, pick random emotion from it; otherwise use directly
if [[ -v "CATEGORIES[$input]" ]]; then
    emotion=$(pick_random "${CATEGORIES[$input]}")
else
    emotion="$input"
fi

# Fire and forget — background curl, fail silently
curl -s -X POST \
    "${DAEMON_URL}/api/move/play/recorded-move-dataset/${DATASET}/${emotion}" \
    > /dev/null 2>&1 &

exit 0
```

**Step 2: Make it executable and test manually**

Run:
```bash
chmod +x ~/.claude/hooks/reachy-emotion.sh
# Test with a direct emotion (daemon must be running)
~/.claude/hooks/reachy-emotion.sh curious1
# Test with a category
~/.claude/hooks/reachy-emotion.sh idle
# Test with no args (should print usage)
~/.claude/hooks/reachy-emotion.sh
```

Expected: Robot plays the emotion; no-args prints usage to stderr and exits 1.

**Step 3: Commit**

```bash
cd ~/.claude && git add hooks/reachy-emotion.sh && git commit -m "feat: add reusable reachy-emotion CLI script"
```

---

## Task 2: Create the Claude Code hook script

**Files:**
- Create: `~/.claude/hooks/reachy-emotion-hook.sh`

**Step 1: Write the hook script**

This reads the Claude Code hook JSON from stdin, maps event type to emotion category, and calls `reachy-emotion.sh`.

```bash
#!/bin/bash
# Claude Code hook: plays Reachy Mini emotions on attention-requiring events.
# Receives JSON on stdin from Claude Code hook system.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# Read full stdin
input=$(cat)

# Extract hook event name
hook_event=$(echo "$input" | jq -r '.hook_event_name // ""')

# Map event to emotion category
case "$hook_event" in
    "Notification")
        # Sub-classify by notification type
        notification_type=$(echo "$input" | jq -r '.title // ""')
        case "$notification_type" in
            *"idle"*|*"idle_prompt"*)
                category="idle"
                ;;
            *"permission"*|*"permission_prompt"*)
                category="attention"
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
        # Unknown event, skip
        exit 0
        ;;
esac

# Fire emotion (non-blocking)
"${SCRIPT_DIR}/reachy-emotion.sh" "$category" &

# Always exit 0 so we never block Claude Code
exit 0
```

**Step 2: Make executable and test with mock JSON**

Run:
```bash
chmod +x ~/.claude/hooks/reachy-emotion-hook.sh

# Test idle notification
echo '{"hook_event_name":"Notification","title":"idle_prompt"}' | ~/.claude/hooks/reachy-emotion-hook.sh

# Test permission notification
echo '{"hook_event_name":"Notification","title":"permission_prompt"}' | ~/.claude/hooks/reachy-emotion-hook.sh

# Test stop event
echo '{"hook_event_name":"Stop"}' | ~/.claude/hooks/reachy-emotion-hook.sh

# Test user prompt event
echo '{"hook_event_name":"UserPromptSubmit","user_prompt":"hello"}' | ~/.claude/hooks/reachy-emotion-hook.sh
```

Expected: Each fires a different emotion category on the robot.

**Step 3: Commit**

```bash
cd ~/.claude && git add hooks/reachy-emotion-hook.sh && git commit -m "feat: add claude code hook for reachy emotion events"
```

---

## Task 3: Register hooks in Claude Code settings

**Files:**
- Modify: `~/.claude/settings.json`

**Step 1: Add reachy-emotion-hook to existing Notification hook and add Stop + UserPromptSubmit hooks**

The current settings.json `hooks` section is:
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
          }
        ]
      }
    ]
  }
}
```

Update it to:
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

**Step 2: Verify the JSON is valid**

Run:
```bash
jq . ~/.claude/settings.json > /dev/null
```

Expected: no errors.

**Step 3: Test end-to-end by starting a new Claude Code session**

Start Claude Code, type something (should trigger UserPromptSubmit → greeting emotion), let it idle (should trigger idle → boredom emotion).

**Step 4: Commit**

```bash
cd ~/.claude && git add settings.json && git commit -m "feat: register reachy emotion hooks for Notification, Stop, UserPromptSubmit"
```

---

## Task 4: Create the MCP server with FastMCP

**Files:**
- Create: `~/.claude/mcp/reachy-mini-mcp/server.py`
- Create: `~/.claude/mcp/reachy-mini-mcp/requirements.txt`

**Step 1: Create the project directory**

Run:
```bash
mkdir -p ~/.claude/mcp/reachy-mini-mcp
```

**Step 2: Write requirements.txt**

```
fastmcp>=2.0,<3
reachy_mini
numpy
```

**Step 3: Write the MCP server**

Create `~/.claude/mcp/reachy-mini-mcp/server.py`:

```python
"""Reachy Mini MCP Server — exposes robot control as tools for Claude Code and Claude agents."""

import random
from typing import Optional

import numpy as np
from fastmcp import FastMCP
from reachy_mini import ReachyMini
from reachy_mini.motion.recorded_move import RecordedMoves
from reachy_mini.utils import create_head_pose

mcp = FastMCP(
    "Reachy Mini",
    instructions=(
        "Control a Reachy Mini robot. The robot has a 6-DOF head (Stewart platform), "
        "body rotation, and 2 antenna motors. Use play_emotion for expressive animations, "
        "move_head for positioning, and goto_target for combined movements. "
        "All angles are in degrees, positions in millimeters."
    ),
)

# Persistent connection — created on first tool call, reused across calls
_mini: Optional[ReachyMini] = None
_emotions: Optional[RecordedMoves] = None

EMOTION_CATEGORIES: dict[str, list[str]] = {
    "idle": ["boredom1", "boredom2", "tired1", "indifferent1", "sleep1"],
    "attention": ["inquiring1", "inquiring2", "curious1", "attentive1", "attentive2"],
    "success": ["success1", "success2", "enthusiastic1", "proud1", "cheerful1"],
    "greeting": ["welcoming1", "welcoming2", "enthusiastic2", "helpful1"],
}

EMOTIONS_DATASET = "pollen-robotics/reachy-mini-emotions-library"


def _get_mini() -> ReachyMini:
    global _mini
    if _mini is None:
        _mini = ReachyMini(media_backend="no_media")
    return _mini


def _get_emotions() -> RecordedMoves:
    global _emotions
    if _emotions is None:
        _emotions = RecordedMoves(EMOTIONS_DATASET)
    return _emotions


@mcp.tool
def play_emotion(name_or_category: str) -> str:
    """Play a pre-defined emotion animation on Reachy Mini.

    Args:
        name_or_category: Either an emotion category ("idle", "attention", "success",
            "greeting") which picks a random emotion from that group, or a specific
            emotion name like "happy1", "curious1", etc. Use list_emotions to see all
            available emotions.
    """
    mini = _get_mini()
    emotions = _get_emotions()

    if name_or_category in EMOTION_CATEGORIES:
        emotion = random.choice(EMOTION_CATEGORIES[name_or_category])
    else:
        emotion = name_or_category

    move = emotions.get(emotion)
    mini.play_move(move, initial_goto_duration=1.0)
    return f"Played emotion: {emotion} ({move.description})"


@mcp.tool
def list_emotions() -> dict[str, list[str]]:
    """List all available emotions and categories.

    Returns a dict with "categories" (category -> emotion list mapping) and
    "all_emotions" (flat list of every emotion name).
    """
    emotions = _get_emotions()
    return {
        "categories": EMOTION_CATEGORIES,
        "all_emotions": emotions.list_moves(),
    }


@mcp.tool
def move_head(
    x: float = 0,
    y: float = 0,
    z: float = 0,
    roll: float = 0,
    pitch: float = 0,
    yaw: float = 0,
    duration: float = 1.0,
) -> str:
    """Move the robot head to a target position and orientation.

    Args:
        x: X offset in mm (forward/backward).
        y: Y offset in mm (left/right).
        z: Z offset in mm (up/down). Positive = up. Range roughly -20 to +20.
        roll: Roll angle in degrees. Range [-40, 40].
        pitch: Pitch angle in degrees. Range [-40, 40].
        yaw: Yaw angle in degrees. Range [-180, 180].
        duration: Movement duration in seconds (minimum 0.5).
    """
    mini = _get_mini()
    pose = create_head_pose(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw, mm=True, degrees=True)
    mini.goto_target(head=pose, duration=max(duration, 0.5))
    return f"Head moved to x={x} y={y} z={z} roll={roll} pitch={pitch} yaw={yaw} in {duration}s"


@mcp.tool
def set_antennas(left: float = 0, right: float = 0, duration: float = 0.5) -> str:
    """Set antenna positions.

    Args:
        left: Left antenna angle in degrees.
        right: Right antenna angle in degrees.
        duration: Movement duration in seconds (minimum 0.5).
    """
    mini = _get_mini()
    left_rad = np.radians(left)
    right_rad = np.radians(right)
    mini.goto_target(antennas=[right_rad, left_rad], duration=max(duration, 0.5))
    return f"Antennas set to left={left} right={right} degrees"


@mcp.tool
def rotate_body(yaw: float, duration: float = 1.0) -> str:
    """Rotate the robot body.

    Args:
        yaw: Body yaw angle in degrees. Range [-160, 160].
        duration: Movement duration in seconds (minimum 0.5).
    """
    mini = _get_mini()
    yaw_rad = np.radians(yaw)
    mini.goto_target(body_yaw=yaw_rad, duration=max(duration, 0.5))
    return f"Body rotated to yaw={yaw} degrees"


@mcp.tool
def goto_target(
    x: float = 0,
    y: float = 0,
    z: float = 0,
    roll: float = 0,
    pitch: float = 0,
    yaw: float = 0,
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
        left_antenna: Left antenna angle in degrees (None to keep current).
        right_antenna: Right antenna angle in degrees (None to keep current).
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
        u: Horizontal pixel coordinate (0 = left, 640 = right for default resolution).
        v: Vertical pixel coordinate (0 = top, 480 = bottom for default resolution).
        duration: Movement duration in seconds.
    """
    mini = _get_mini()
    mini.look_at_image(u, v, duration=max(duration, 0.5))
    return f"Looking at pixel ({u}, {v})"


@mcp.tool
def get_position() -> dict:
    """Get current robot state: head pose, antenna positions."""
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
    mini = _get_mini()
    mini.wake_up()
    return "Robot is awake"


@mcp.tool
def go_to_sleep() -> str:
    """Put the robot to sleep — moves head down and plays sleep sound."""
    mini = _get_mini()
    mini.goto_sleep()
    return "Robot is asleep"


if __name__ == "__main__":
    mcp.run()
```

**Step 4: Create a venv and install dependencies**

Run:
```bash
cd ~/.claude/mcp/reachy-mini-mcp
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Step 5: Test the server starts without errors**

Run:
```bash
cd ~/.claude/mcp/reachy-mini-mcp
source .venv/bin/activate
python -c "from server import mcp; print('MCP server imports OK')"
```

Expected: prints "MCP server imports OK" with no errors.

**Step 6: Commit**

```bash
cd ~/.claude/mcp/reachy-mini-mcp && git init && git add . && git commit -m "feat: reachy mini MCP server with full SDK control tools"
```

---

## Task 5: Register MCP server in Claude Code

**Files:**
- Modify: `~/.claude/settings.json`

**Step 1: Add MCP server configuration**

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

**Step 2: Verify JSON is valid**

Run:
```bash
jq . ~/.claude/settings.json > /dev/null
```

**Step 3: Test by starting a new Claude Code session**

Start Claude Code and verify the reachy-mini MCP tools appear. Try:
- "List the available emotions on my Reachy Mini"
- "Make Reachy Mini look curious"
- "Move the robot head up 10mm"

**Step 4: Commit**

```bash
cd ~/.claude && git add settings.json && git commit -m "feat: register reachy-mini MCP server in claude code settings"
```

---

## Task 6: End-to-end integration test

**Files:** None (testing only)

**Step 1: Verify hooks work**

Start Claude Code session. Verify:
1. Typing a message → robot plays a greeting emotion
2. Letting Claude idle > 60s → robot plays an idle/boredom emotion
3. Claude requests permission → robot plays an attention/inquiry emotion
4. Claude stops → robot plays a success emotion

**Step 2: Verify MCP tools work**

In Claude Code session, ask:
1. "Wake up the robot" → `wake_up` tool fires
2. "Nod the head" → `move_head` with pitch
3. "Play the happy1 emotion" → `play_emotion` tool
4. "What position is the robot in?" → `get_position` returns data

**Step 3: Verify no interference**

Check that hooks and MCP tools don't conflict (hooks use daemon REST API, MCP uses SDK — different paths, same robot, daemon handles locking via `_play_move_lock`).
