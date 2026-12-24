---
description: Hatch or manage the Reachy buddy · pet, off, on
argument-hint: "[pet|off|on]"
allowed-tools: Bash(curl:*)
---

Manage Reachy buddy mode via the bridge service on port 8100. The argument is `$1` and may be empty.

Run exactly one curl for the given argument, then report the result in one short line.

- **empty** — hatch if needed, then show status:
  `curl -s --max-time 20 -X POST http://127.0.0.1:8100/buddy/hatch`
  then `curl -s --max-time 2 http://127.0.0.1:8100/buddy/status`
  If the hatch returns `already_hatched`, just report the name and status.

- **`pet`** — force a reaction, bypassing the cooldown:
  `curl -s --max-time 20 -X POST http://127.0.0.1:8100/buddy/pet`
  The robot moves and speaks a few seconds later. `pet` still respects mute, a busy
  robot, and an in-flight reaction, so `gated` is a normal answer, not an error.

- **`off`** — mute:
  `curl -s --max-time 2 -X POST http://127.0.0.1:8100/buddy/mute -H 'Content-Type: application/json' -d '{"muted":true}'`
  While muted the robot falls back to the reflexive emotions it played before buddy mode.

- **`on`** — unmute:
  `curl -s --max-time 2 -X POST http://127.0.0.1:8100/buddy/mute -H 'Content-Type: application/json' -d '{"muted":false}'`

If the hatch reports `local model unavailable`, the voice models are still loading or not
installed. Say so, with the reason from `curl -s --max-time 2 http://127.0.0.1:8100/voice-chat/status`.

If curl fails to connect, say the bridge is not running and stop. **Do not try to start it** —
it needs the robot attached and is started by hand.

To remove buddy mode from Claude Code entirely, see the "Disabling and removing" section of
`docs/plans/2026-08-11-reachy-buddy-mode-design.md` in the reachy_mini repo, or run:
`cp ~/.claude/settings.json.pre-buddy ~/.claude/settings.json`
