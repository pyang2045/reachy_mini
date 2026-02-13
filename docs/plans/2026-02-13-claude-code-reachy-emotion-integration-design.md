# Claude Code + Reachy Mini Emotion Integration

## Summary

Integrate Reachy Mini with Claude Code so the robot reacts to coding events and can be interactively controlled by Claude agents.

Two components:
1. **Hooks + shell scripts** — automatic emotion reactions to Claude Code events
2. **MCP server** — full SDK control as tools for Claude Code and Claude Agent SDK

## Architecture

```
PURPOSE             | MECHANISM          | TRIGGER
--------------------+--------------------+--------------------
Automatic reactions | Hook -> shell ->   | Claude Code events
(idle, permission,  | curl to daemon     | (no agent involved)
 stop, user prompt) | REST API           |
                    |                    |
Interactive control | Claude Code calls  | Agent decides during
(move head, nod,    | MCP tools directly | conversation
 look at, emote)    |                    |
```

```
      CLAUDE CODE                        ANY CLAUDE AGENT
    +-------------------+              +--------------------+
    |  Hook events      |              |  Agent SDK app     |
    |  (idle, stop,     |              |  (voice, chat,     |
    |   permission)     |              |   automation)      |
    +--------+----------+              +--------+-----------+
             |                                  |
             |  +-----------------------------+ |
             +-->   MCP Server: reachy-mini   <-+
                |                             |
                |  Tools:                     |
                |  - play_emotion(category)   |
                |  - move_head(x,y,z,r,p,y)  |
                |  - set_antennas(l, r)       |
                |  - rotate_body(yaw)         |
                |  - goto_target(...)         |
                |  - look_at(x, y)            |
                |  - get_position()           |
                |  - wake_up() / sleep()      |
                |                             |
                |  Persistent ReachyMini      |
                |  SDK connection             |
                +---------+-------------------+
                          |
                   +------v------+
                   | REACHY MINI |
                   |  (hardware) |
                   +-------------+

      SHELL / OTHER APPS
    +--------------------+
    | Can still use      |
    | daemon REST API    |
    | via curl           |
    +--------------------+
```

## Component 1: Hooks + Shell Scripts

### Files

- `~/.claude/hooks/reachy-emotion.sh` — reusable CLI script
- `~/.claude/hooks/reachy-emotion-hook.sh` — Claude Code hook entry point
- `~/.claude/settings.json` — hook registration (alongside existing Pushover hooks)

### Emotion Category Mapping

| Category  | Emotions                                            | Triggered by       |
|-----------|-----------------------------------------------------|---------------------|
| idle      | boredom1, boredom2, tired1, indifferent1, sleep1    | idle_prompt         |
| attention | inquiring1, inquiring2, curious1, attentive1, attentive2 | permission_prompt |
| success   | success1, success2, enthusiastic1, proud1, cheerful1 | Stop              |
| greeting  | welcoming1, welcoming2, enthusiastic2, helpful1     | UserPromptSubmit    |

### Behavior

- `reachy-emotion-hook.sh` reads JSON from stdin, extracts event type, maps to category
- Calls `reachy-emotion.sh <category>` which picks a random emotion and fires curl in background
- Fire-and-forget: no blocking, fails silently if daemon is down
- `reachy-emotion.sh` is independently usable from any terminal

### Daemon REST API (already exists)

```
POST /api/move/play/recorded-move-dataset/pollen-robotics/reachy-mini-emotions-library/{emotion_name}
```

## Component 2: MCP Server

### Transport

stdio (standard Claude Code MCP integration)

### Tools

| Tool            | Parameters                                    | Description                          |
|-----------------|-----------------------------------------------|--------------------------------------|
| play_emotion    | category (string) or emotion_name (string)    | Play a pre-defined emotion animation |
| move_head       | x, y, z, roll, pitch, yaw, duration           | Move head to target pose             |
| set_antennas    | left, right, duration                         | Set antenna positions                |
| rotate_body     | yaw, duration                                 | Rotate body                          |
| goto_target     | head, antennas, body_yaw, duration            | Combined goto                        |
| look_at         | x, y (image coords)                           | Look at point in camera frame        |
| get_position    | (none)                                        | Get current head/antenna/body state  |
| wake_up         | (none)                                        | Wake up the robot                    |
| sleep           | (none)                                        | Put robot to sleep                   |
| list_emotions   | (none)                                        | List available emotions              |

### Connection

- Maintains persistent `ReachyMini()` connection to daemon at localhost:8000
- Pre-loads emotion library on startup
- Graceful reconnection on connection loss

## Phasing

- **Phase 1 (this design):** Hooks + MCP server
- **Phase 2 (future):** Voice recognition integration — agent listens to speech, reacts with emotions + head movement via same MCP server

## Dependencies

- Reachy Mini daemon must be running at localhost:8000
- Python MCP SDK (`mcp` package)
- Reachy Mini SDK (`reachy_mini` package)

## Configuration

MCP server registered in `~/.claude/settings.json` or project `.mcp.json`:

```json
{
  "mcpServers": {
    "reachy-mini": {
      "command": "python",
      "args": ["/path/to/reachy_mini_mcp_server.py"]
    }
  }
}
```
