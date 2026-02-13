# Claude Code + Reachy Mini Emotion Integration — Design

## Summary

Integrate Reachy Mini with Claude Code so the robot reacts to coding events and can be interactively controlled by Claude agents.

Three components:
1. **Bridge service** — standalone FastAPI app (port 8100) with FIFO queue, TTS, and WAV support
2. **Hooks** — shell scripts that POST to the bridge on Claude Code events
3. **MCP server** — full SDK control as tools; emotions route through bridge, motion is direct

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
```

## Component 1: Bridge Service

Standalone FastAPI app at `~/.claude/services/reachy-bridge/`.

- **Persistent ReachyMini SDK connection** — no reconnect overhead
- **FIFO queue** — emotions never dropped, processed one-by-one
- **TTS** — configurable: OpenAI API if `OPENAI_API_KEY` set, else pyttsx3 (local)
- **WAV playback** — custom voice files via SDK `play_sound()`
- **Endpoints:** `POST /play`, `GET /status`, `GET /emotions`

## Component 2: Hook Scripts

`~/.claude/hooks/reachy-emotion-hook.sh` — reads Claude Code JSON, maps to category, POSTs to bridge.

### Emotion Category Mapping

| Category  | Emotions                                            | Triggered by       |
|-----------|-----------------------------------------------------|---------------------|
| idle      | boredom1, boredom2, tired1, indifferent1, sleep1    | idle_prompt         |
| attention | inquiring1, inquiring2, curious1, attentive1, attentive2 | permission_prompt |
| success   | success1, success2, enthusiastic1, proud1, cheerful1 | Stop              |
| greeting  | welcoming1, welcoming2, enthusiastic2, helpful1     | UserPromptSubmit    |

Permission prompt also triggers TTS: "Hey, I need your approval to continue."

## Component 3: MCP Server

FastMCP server at `~/.claude/mcp/reachy-mini-mcp/`.

| Tool            | Route     | Description                          |
|-----------------|-----------|--------------------------------------|
| play_emotion    | → bridge  | Queued emotion + optional TTS        |
| list_emotions   | → bridge  | List available emotions              |
| bridge_status   | → bridge  | Queue depth, currently playing       |
| move_head       | → SDK     | Direct instant head control          |
| set_antennas    | → SDK     | Direct instant antenna control       |
| rotate_body     | → SDK     | Direct instant body rotation         |
| goto_target     | → SDK     | Combined head+antenna+body           |
| look_at         | → SDK     | Look at camera pixel coordinate      |
| get_position    | → SDK     | Read current robot state             |
| wake_up         | → SDK     | Wake up sequence                     |
| go_to_sleep     | → SDK     | Sleep sequence                       |

## Concurrency

- Bridge queue serializes emotions — no drops
- MCP motion tools use SDK directly — may conflict with bridge emotion if daemon lock is held
- Daemon `_play_move_lock` prevents hardware conflicts (second request warned/dropped)

## Phasing

- **Phase 1 (this design):** Bridge + Hooks + MCP server
- **Phase 2 (future):** Voice recognition → emotions via bridge

## Dependencies

- Reachy Mini daemon running at localhost:8000
- Bridge service running at localhost:8100
- Python: `fastapi`, `uvicorn`, `fastmcp`, `reachy_mini`, `openai`, `pyttsx3`
