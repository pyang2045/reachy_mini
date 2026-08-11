# Reachy Buddy Mode — Design

## Summary

Reimplement Claude Code's removed `/buddy` companion feature using Reachy Mini as the
buddy's physical body, driven by the existing `apps/reachy-bridge` service and current
Claude Code hooks.

The buddy is a persistent persona that watches your coding sessions and occasionally
voices an opinion — through the robot's body and speaker, never the terminal.

## Background: what `/buddy` was

`/buddy` shipped in Claude Code up to 2.1.96 and was removed in 2.1.97. Mechanics
recovered from the 2.1.96 bundle:

- **Genome** — deterministic from the account UUID: species, eye, hat, rarity, stats,
  1% shiny. Drove ASCII art frames in the terminal.
- **Soul** — one LLM call with a JSON schema producing a name and personality.
- **Reactions** — `POST /api/organizations/{org}/claude_code/buddy_react` with
  `{name, personality, species, rarity, stats, transcript≤5000, reason, recent, addressed}`,
  returning a one-line opinion. Server-subsidized: "your buddy won't count toward your usage."
- **Surface** — `/buddy` to hatch, `/buddy pet`, `/buddy off`, plus a 15s teaser hint.
- **Self-description** — "it'll watch you work and occasionally have opinions."

### What carries over, and what does not

| Original | Here | Why |
|---|---|---|
| ASCII art, species, eye, hat | **Dropped** | The robot is the body |
| Rarity, stats, shiny | **Dropped** | Existed to make a collectible ASCII pet feel special |
| Name + personality (soul) | **Kept** | The actual source of character |
| Transcript-conditioned reactions | **Kept** | The thing that made it feel alive |
| 5000-char transcript cap | **Kept** | Sensible cost/context balance |
| `recent` dedup list | **Dropped (v1)** | Solved constant reactions; our gate makes them rare |
| `addressed` / say-its-name | **Dropped** | `/buddy pet` serves as the on-demand poke |
| `/buddy`, `pet`, `off`/`on` | **Kept** | Restores the original surface |
| Free reactions | **Not free** | Drives the whole gating design below |

## What already exists

- **Bridge** (`apps/reachy-bridge/server.py`, port 8100) — persistent `ReachyMini` SDK
  connection, FIFO queue with a single worker, Google WaveNet TTS, emotions library,
  face tracking with gaze-lock, Gemini-backed voice chat, and an `emotion_playing` event
  that pauses face tracking during playback.
- **Hook** `~/.claude/hooks/reachy-emotion-hook.sh` — wired to `Stop`, `UserPromptSubmit`,
  and `Notification` (`idle_prompt|permission_prompt`), mapping events to fixed emotion
  categories.
- **Categories** — `idle`, `attention`, `success`, `greeting`.

Today's integration is **reflexive**: event fires, random emotion from a fixed category.
Buddy mode is **characterful**: a persona reads what actually happened and has an opinion.

## Decisions

| # | Decision | Choice |
|---|---|---|
| 1 | Expression channel | Robot speaks + moves. Terminal stays clean. |
| 2 | Triggers | Notable events, idle/walked-away, rate-limited end-of-turn |
| 3 | Persona | Name + personality only |
| 4 | Reaction engine | `claude -p --model haiku` (subscription auth, no new key) |
| 5 | Coexistence | Buddy supersedes reflexive hook when active; `/buddy off` restores it |
| 6 | Notable detection | Python heuristics gate; LLM only writes the line |
| 7 | Topology | Buddy as a module inside the bridge |
| 8 | Multi-instance | Watch all sessions; name the project when ambiguous |

Because expression is **speech**, annoyance is the primary design risk. Nearly every
constraint below exists to make the buddy speak rarely and well.

## Architecture

```mermaid
sequenceDiagram
    participant CC as Claude Code
    participant H as reachy-buddy-hook.sh
    participant B as buddy (in bridge)
    participant Q as Bridge FIFO queue
    participant R as Reachy Mini

    CC->>H: Stop / Notification JSON (stdin)
    Note over H: exit 0 if REACHY_BUDDY_INTERNAL=1
    H->>B: GET /buddy/status (cached 60s)
    alt buddy off
        H->>H: fall through to reachy-emotion-hook.sh
    else buddy on
        H-)B: POST /buddy/event (curl --max-time 1, backgrounded)
    end
    H->>CC: exit 0 immediately

    Note over B: SessionTracker updates counters
    alt gate closed (common)
        B--xB: silence, $0 spent
    else gate open
        B->>B: claude -p --model haiku
        B->>Q: PlayRequest(category=mood, tts_text=line)
        Q->>R: emotion move + WaveNet speech
    end
```

### Modules

New package `apps/reachy-bridge/buddy/`:

| File | Responsibility |
|---|---|
| `state.py` | Persona load/save, mute flag, hatch |
| `tracker.py` | `SessionTracker` (per session) + `BuddyGovernor` (global) + `BUDDY_TUNING` |
| `react.py` | Prompt assembly, `claude -p` subprocess, output parsing |
| `routes.py` | FastAPI endpoints |

**Refactor folded in:** `server.py` is ~330 lines doing app setup, queue worker, and every
route. Existing routes move to a `routes/` package alongside `buddy/`, leaving `server.py`
as app wiring plus `BridgeState`. Scoped to what buddy touches — `face_tracker.py` and
`voice_chat.py` are not reorganized.

### Boundaries

- Buddy **never touches the SDK directly**. It only enqueues a `PlayRequest`, exactly as
  `/play` does, inheriting queue serialization and the `emotion_playing` gate. It can never
  fight the face tracker for the motors.
- `SessionTracker` is keyed by `session_id` from the hook payload; evicted after 2h idle.
- `BuddyGovernor` is a single global instance guarding the robot as a shared resource.
- **Supersession lives in the hook, not the bridge.** The hook checks `GET /buddy/status`
  (cached 60s in a tempfile) and either forwards to buddy or falls through to the existing
  reflexive path. One event, one robot motion.

### Endpoints

| Endpoint | Purpose |
|---|---|
| `POST /buddy/event` | Hook forwards raw hook JSON; returns immediately |
| `POST /buddy/hatch` | Generate persona if absent; idempotent |
| `POST /buddy/pet` | Force a reaction, bypassing cooldown |
| `GET /buddy/status` | `{hatched, name, muted, last_reaction_at, cooldown_remaining}` |
| `POST /buddy/mute` | `{muted: bool}` |

## Persona

`~/.claude/reachy-buddy.json`, global to the robot (one robot, one buddy — not per-project):

```json
{
  "name": "Pip",
  "personality": "dry, a little fatalistic; has seen many refactors fail",
  "hatched_at": "2026-08-11T14:22:00Z",
  "muted": false
}
```

Hatching is one `claude -p --model haiku` call with a JSON schema, mirroring the original's
soul call. It runs once on first `/buddy`. If the file exists it is never regenerated.

## Gating pipeline

Both stages must pass.

```mermaid
flowchart TD
    E[hook event] --> T[SessionTracker per session_id]
    T --> G{notable signal fired?}
    G -->|no| X[silence · $0]
    G -->|yes| C1{muted?}
    C1 -->|yes| X
    C1 -->|no| C2{cooldown elapsed?}
    C2 -->|no| X
    C2 -->|yes| C3{pending slot free?}
    C3 -->|no| X
    C3 -->|yes| C4{robot busy?}
    C4 -->|yes| X
    C4 -->|no| R[claude -p haiku → speak]
```

### Stage 1 — notable signals (per session; any one opens the gate)

| Signal | Threshold | Source |
|---|---|---|
| Consecutive tool failures | ≥ 3 | `PostToolUseFailure` |
| Repeat edits, one file | ≥ 4 in a turn | `PostToolUse` on Edit/Write |
| Long turn | > 3 min | `UserPromptSubmit` → `Stop` delta |
| Red → green | fail streak ≥ 2, then success | Bash tool exit codes, command matching `TEST_CMD_PATTERN` |
| Idle return | — | existing `idle_prompt` Notification |
| Plain end-of-turn | 1-in-5 roll | `Stop` |

### Stage 2 — governor (global)

- Not muted
- ≥ 10 min since the last reaction
- No buddy item already pending (**single pending slot**)
- Robot not mid-emotion (`emotion_playing`) and not in an active voice-chat session

The single pending slot matters: if several sessions finish turns together, reactions would
otherwise stack behind a ~4–6s queue and speak about moments long past. Buddy reactions are
ephemeral — a dropped one costs nothing, a late one is actively confusing.

The `robot busy` check is equally load-bearing: a buddy that talks over your own voice-chat
conversation with the robot would be genuinely irritating.

`TEST_CMD_PATTERN` is a regex over the Bash tool's `command` field, defaulting to
`\b(pytest|npm (run )?test|cargo test|go test|ruff|mypy)\b`. Commands that do not match are
ignored by the red→green signal (they still count toward the fail-streak signal).

`/buddy pet` bypasses **only** the cooldown and the notable-signal stage. It still respects
mute, the single pending slot, and the robot-busy check — petting should never make the buddy
talk over an active voice-chat session.

All thresholds live in one `BUDDY_TUNING` dict at the top of `tracker.py`. **These numbers
are initial guesses and are expected to need tuning in the first week of use.**

## Multi-instance behavior

Multiple Claude Code instances on one machine share one robot.

- **Counters** are isolated per `session_id`.
- **Cooldown** is global — otherwise three instances mean three times the talking.
- **Attribution**: when 2+ sessions have been active within 5 minutes, the reaction is
  prefixed with the project basename from `cwd`. Single-session usage is unchanged.

```
one session:     "third time on that test, huh"
three sessions:  "over in reachy_mini — third time on that test"
```

## Reaction generation

```
env REACHY_BUDDY_INTERNAL=1 \
claude -p --model haiku \
  --output-format json \
  --allowedTools "" \
  --append-system-prompt "<persona + rules>"
```

Run with `cwd=<tempdir>` and a hard 20s timeout.

Three load-bearing details:

- **`REACHY_BUDDY_INTERNAL=1`** — the recursion guard. `claude -p` triggers the user's hooks,
  which POST to the bridge, which spawns `claude -p` — an infinite loop. The hook script exits
  0 immediately when it sees this variable.
  `--bare` would also skip hooks but forces API-key auth (OAuth is never read), defeating the
  reason for choosing the CLI. The env guard is the correct fix.
- **`--allowedTools ""`** — the buddy writes one sentence; it has no business touching the
  filesystem.
- **`cwd=<tempdir>`** — prevents `claude -p` auto-discovering the project `CLAUDE.md`, which
  would inflate tokens and muddy the persona.

**Prompt inputs:** persona; trigger reason and its counters; transcript tail capped at 5000
chars (read from `transcript_path`); project basename when attribution is ambiguous.

**Output** — a single JSON object so mood and line come from one call:

```json
{ "line": "third time on that test, huh", "mood": "attention" }
```

`mood` is constrained to the four existing `EMOTION_CATEGORIES`, so the buddy reuses the
already-loaded emotion library and requires no new motion work. The line is capped at 120
characters; anything longer is **discarded rather than truncated**, since a chopped-off
sentence sounds broken through TTS. The result becomes one
`PlayRequest(category=mood, tts_text=line)`.

## Error handling

**Principle: every buddy failure degrades to silence.** This is a novelty attached to a daily
driver; it must never block, slow, or break the coding loop.

| Failure | Behavior |
|---|---|
| Bridge down | Hook's `curl --max-time 1` is backgrounded; hook exits 0 regardless |
| `GET /buddy/status` fails/times out | Treat as **buddy off** — fall through to the reflexive path |
| `claude -p` timeout/error | Log, release pending slot, no reaction |
| Malformed or over-long JSON | Discard; never speak a partial line |
| TTS fails | Play the emotion move silently — body language survives |
| Persona missing/corrupt | Log; re-hatch on next `/buddy` |
| Robot disconnected | Existing queue-worker error path handles it |

## Testing

The gating logic is pure and hardware-free, which is most of the risk surface.

**Unit** (`tests/unit_tests/` conventions, no hardware):

- Each notable signal: fail streak, repeat edits, long turn, red→green
- Governor: cooldown via an **injected clock** (no `sleep`), mute, single-pending-slot
- **Multi-session isolation**: three `session_id`s — counters stay separate, and the global
  cooldown still throttles to one reaction
- Prompt assembly; output parsing including >120-char and malformed cases

**Integration:** FastAPI `TestClient` over `/buddy/*` with a stubbed generator and fake
queue — endpoints only, no subprocess, no robot.

**Hardware smoke** (manual checklist): hatch, pet, force a fail-streak, confirm `/buddy off`
falls back to reflexive behavior.

All tests are pure unit tests and run under the repo's default selection
(`pytest -m 'not audio and not video and not audio_gstreamer and not video_gstreamer and not wireless and not wireless_gstreamer'`).
No new pytest markers.

## Hook wiring (`~/.claude/settings.json`)

Supersession means `reachy-buddy-hook.sh` **replaces** the `reachy-emotion-hook.sh` entries
rather than sitting beside them — the buddy hook falls through to the reflexive script itself
when buddy is off. Two events are new.

| Event | Today | After | Note |
|---|---|---|---|
| `Stop` | `reachy-emotion-hook.sh` | `reachy-buddy-hook.sh` | Replaced |
| `UserPromptSubmit` | `reachy-emotion-hook.sh` | `reachy-buddy-hook.sh` | Replaced; starts the turn timer |
| `Notification` (`idle_prompt\|permission_prompt`) | `reachy-emotion-hook.sh` | `reachy-buddy-hook.sh` | Replaced; matcher unchanged |
| `PostToolUse` | — | `reachy-buddy-hook.sh` | **New** — repeat-edit and red→green signals |
| `PostToolUseFailure` | — | `reachy-buddy-hook.sh` | **New** — fail-streak signal |

`PostToolUse` fires on **every tool call**, so the buddy hook must stay cheap on that path:
the backgrounded `curl --max-time 1` plus the 60s-cached status check is the entire cost, and
it must return before doing anything else. The unrelated `orca` and `moshi-hook` entries on
these events are left untouched.

## Assumptions to verify before implementing

These are unverified CLI behaviors the design leans on. Each is cheap to check and belongs at
the front of the implementation plan.

1. **`--allowedTools ""`** — confirm an empty value denies all tools rather than being rejected
   as a malformed flag. `--max-turns 1` may be the simpler cage.
2. **`--output-format json`** wraps model text in a result envelope, so the `{line, mood}`
   object arrives as a **string inside that envelope** — parsing is two-layer.
3. **No JSON-schema flag exists for `claude -p`.** Unlike the original's API call, the hatch
   schema is prompt-and-parse, so persona generation needs validation and a retry.
4. **`PostToolUse` / `PostToolUseFailure` payload contents** — confirm they expose the Bash
   `command` text and failure state. If exit codes are not recoverable from the payload, the
   red→green signal needs a different source; this is the only item that could ripple back
   into the design.

## Command surface

`~/.claude/commands/buddy.md`, mirroring the original:

| Invocation | Behavior |
|---|---|
| `/buddy` | Hatch if needed, else show status |
| `/buddy pet` | Force a reaction, bypassing cooldown |
| `/buddy off` / `on` | Toggle mute; `off` restores today's reflexive emotions |

## Explicitly out of scope for v1

- `recent`-reaction dedup (the gate already makes reactions rare)
- Name-addressing / the `addressed` flag (`/buddy pet` covers on-demand)
- Rarity, stats, shiny, species
- Terminal output of any kind
- Reorganizing `face_tracker.py` or `voice_chat.py`
