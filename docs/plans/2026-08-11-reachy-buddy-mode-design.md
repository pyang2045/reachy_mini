# Reachy Buddy Mode — Design

> **Updated 2026-12-24.** Speech, language and motion have since been redesigned: see
> [Reachy Pet Mode](2026-12-24-reachy-pet-voice-chat-design.md). Nothing goes to Gemini or
> Google any more, so the engine, TTS and `GEMINI_API_KEY` sections below are history.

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
| 4 | Reaction engine | `gemini-2.5-flash` via the `genai` client already in the bridge |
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

    CC->>H: hook JSON (stdin)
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
        B->>B: gemini-2.5-flash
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
| `react.py` | Prompt assembly, Gemini call, output parsing/validation |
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
| `GET /buddy/status` | `{hatched, name, muted, active, cooldown_remaining, sessions_tracked}` |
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

Hatching is one `gemini-2.5-flash` call with a `response_schema`, mirroring the original's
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
    C4 -->|no| R[gemini-2.5-flash → speak]
```

### Stage 1 — notable signals (per session; any one opens the gate)

| Signal | Threshold | Source |
|---|---|---|
| Consecutive tool failures | ≥ 3 | `PostToolUseFailure` |
| Repeat edits, one file | ≥ 4 in a turn | `PostToolUse` on Edit/Write |
| Long turn | > 3 min | `UserPromptSubmit` → `Stop` delta |
| Red → green | same command failed ≥ 2, then succeeds | Bash tool exit codes, command matching `TEST_CMD_PATTERN` |
| ~~Idle return~~ | — | **Removed.** See below. |
| Plain end-of-turn | 1-in-5 roll | `Stop` |

### Stage 2 — governor (global)

- Not muted
- ≥ 10 min since the last reaction
- No buddy item already pending (**single pending slot**)
- Robot not mid-emotion (`emotion_playing`) and not in an active voice-chat session

`red_to_green` is keyed to the **specific** failing command and is deliberately independent
of the fail-streak counter. Two earlier designs were wrong and were caught in review: a shared
boolean went stale so unrelated failures faked a recovery, and resetting the counter when
`fail_streak` fired meant only a streak of exactly two could ever report a fix — foreclosing
the long-struggle-then-green case that motivates the signal in the first place.

The single pending slot matters: if several sessions finish turns together, reactions would
otherwise stack behind a ~4–6s queue and speak about moments long past. Buddy reactions are
ephemeral — a dropped one costs nothing, a late one is actively confusing.

The `robot busy` check is equally load-bearing: a buddy that talks over your own voice-chat
conversation with the robot would be genuinely irritating.

### Notification events never reach buddy

`Notification` is forwarded to `reachy-emotion-hook.sh` unconditionally, *before* the
buddy-active check. The reason is a functional one: a `permission_prompt` notification today
speaks "Hey, I need your approval to continue." That announcement tells the human, possibly from
another room, that Claude is blocked. Letting buddy supersede `Notification` would have made
permission prompts silent whenever buddy was on — a regression the per-task reviews could not see,
because it only appears when the tracker, the hook, and the reflexive script are read together.

The cost of that choice: buddy loses its only source of idle events, so the `idle_return` signal
is unreachable. It is retained in `SessionTracker` as dead code pending a future non-Notification
source (the face tracker's gaze-unlock is the obvious candidate). Splitting by notification title
— permission to the reflexive hook, idle to buddy — would recover it, at the cost of parsing the
title in the hook before routing.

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

A single `generate_content` call on `gemini-2.5-flash` (a **text** model — distinct from the
`gemini-2.5-flash-native-audio-preview-*` constant `voice_chat.py` uses), reusing the same
`genai.Client` and `GEMINI_API_KEY`. Hard 10s timeout.

```python
types.GenerateContentConfig(
    system_instruction=persona_prompt,
    response_mime_type="application/json",
    response_schema=REACTION_SCHEMA,   # line (maxLength 120) + mood enum
    max_output_tokens=2048,            # thinking tokens count against this
    temperature=1.0,
)
```

**Prompt inputs:** persona; trigger reason and its counters; transcript tail capped at 5000
chars (read from `transcript_path`); project basename when attribution is ambiguous.

**Output:**

```json
{ "line": "third time on that test, huh", "mood": "attention" }
```

`mood` is constrained to the four existing `EMOTION_CATEGORIES`, so the buddy reuses the
already-loaded emotion library and requires no new motion work.

The 120-char cap goes in the **schema as `maxLength`**, not only the prompt — measured
behavior showed the model ignoring a prompt-only instruction and returning 147 chars. The
discard rule stays as a backstop: an over-long line is **discarded rather than truncated**,
since a chopped-off sentence sounds broken through TTS. The result becomes one
`PlayRequest(category=mood, tts_text=line)`.

### Why not `claude -p`

Measured on the real CLI (2.1.227, `--model haiku`, warm cache):

| | cost / reaction | latency | prompt tokens |
|---|---|---|---|
| `claude -p` | **$0.032** | **~11 s** | ~58,000 |
| `gemini-2.5-flash` | ~$0.0005 (est.) | ~1–2 s (est.) | ~2,000 |

`claude -p` runs a full agentic loop (`num_turns: 3`) and loads the entire Claude Code system
prompt and tool definitions on every call to produce one sentence — ~$30/month at a 10-minute
cooldown, with the buddy commenting 11 seconds after the moment it is reacting to.

**A hazard disappears with it.** `claude -p` fires the user's own hooks, which POST to the
bridge, which spawns `claude -p` — unbounded recursion, previously guarded by a
`REACHY_BUDDY_INTERNAL=1` env var. With an in-process API call there is no subprocess and no
recursion, so **the guard is removed entirely**. (`--bare` was rejected as an alternative
guard: it skips hooks but forces API-key auth and never reads OAuth.)

## Error handling

**Principle: every buddy failure degrades to silence.** This is a novelty attached to a daily
driver; it must never block, slow, or break the coding loop.

| Failure | Behavior |
|---|---|
| Bridge down | Hook's `curl --max-time 1` is backgrounded; hook exits 0 regardless |
| `GET /buddy/status` fails/times out | Treat as **buddy off** — fall through to the reflexive path |
| Gemini call timeout/error | Log, release pending slot, no reaction. The cooldown still applies, as backoff |
| Malformed or over-long JSON | Discard; never speak a partial line |
| TTS fails | Play the emotion move silently — body language survives |
| Persona missing/corrupt | Log; re-hatch on next `/buddy` |
| `GEMINI_API_KEY` unset | Buddy stays dormant; log once, fall through to reflexive |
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

The bridge tests are outside the repo's default `testpaths` and CI path filters. Run them with:

```bash
python -m pytest apps/reachy-bridge/tests -v
```

They need no robot. The hook tests run the real script against a stub bridge and are skipped
when `bash`, `curl` or `jq` is missing.

## Hook wiring (`~/.claude/settings.json`)

Supersession means `reachy-buddy-hook.sh` **replaces** the `reachy-emotion-hook.sh` entries
rather than sitting beside them — the buddy hook falls through to the reflexive script itself
when buddy is off. Two events are new.

| Event | Today | After | Note |
|---|---|---|---|
| `Stop` | `reachy-emotion-hook.sh` | `reachy-buddy-hook.sh` | Replaced |
| `UserPromptSubmit` | `reachy-emotion-hook.sh` | `reachy-buddy-hook.sh` | Replaced; starts the turn timer |
| `Notification` (`idle_prompt\|permission_prompt`) | `reachy-emotion-hook.sh` | `reachy-buddy-hook.sh` | **Always forwarded to the reflexive hook**, before the active check |
| `PostToolUse` | — | `reachy-buddy-hook.sh` | **New** — repeat-edit and red→green signals |
| `PostToolUseFailure` | — | `reachy-buddy-hook.sh` | **New** — fail-streak signal |

`PostToolUse` fires on **every tool call**, so the buddy hook must stay cheap on that path:
the backgrounded `curl --max-time 1` plus the 60s-cached status check is the entire cost, and
it must return before doing anything else. The unrelated `orca` and `moshi-hook` entries on
these events are left untouched.

## Assumptions — verified 2026-08-11

Checked empirically against Claude Code 2.1.227 and the repo `.venv`:

| Assumption | Result |
|---|---|
| `PostToolUse` / `PostToolUseFailure` expose command + failure state | ✅ `tool_name`, `tool_input`, `tool_response`, `session_id`, `transcript_path` all present — red→green has a source |
| `google-genai` supports structured output | ✅ `.venv` has `response_schema`, `response_mime_type`, `system_instruction`, `max_output_tokens` |
| `claude -p` cost/latency acceptable | ❌ **$0.032 and ~11 s per reaction** — caused the switch to Gemini |
| Model respects a prompt-only length limit | ❌ Returned 147 chars against a 120-char instruction — cap must be schema-enforced |

Findings that no longer apply after the engine switch, kept for the record: `--allowedTools ""`
is accepted and denies all tools; `--output-format json` exposes a **top-level parsed
`structured_output` object** (single-layer parsing, not two); and `--json-schema` does exist,
contrary to an earlier assumption.

### Model choice

`REACHY_BUDDY_MODEL` overrides the default `gemini-2.5-flash`. Google's
[deprecations page](https://ai.google.dev/gemini-api/docs/deprecations) (page dated 2026-10-22)
says the 2.5 models are only open to accounts that used them recently, so a key without that
history needs a newer Flash model.

### Access

The bridge has no authentication, so it listens on `127.0.0.1` only. `REACHY_BRIDGE_HOST` can
open it to the network; anyone who can reach it can then move the robot and play any audio file
on the machine. Buddy only sends Gemini `.jsonl` files under Claude Code's `projects` folder.

### Still to verify with a live key and robot

1. **`GEMINI_API_KEY` provenance.** It is not in the shell profile and there is no `.env` —
   the bridge is launched with it supplied some other way. Buddy needs the same key, so
   establish where it comes from before wiring anything.
2. **Live Gemini latency and cost** for this prompt shape. The table above is estimated, not
   measured — no key was available at design time. Measure on the first real call.
3. **`response_schema` enforcement of `maxLength`.** Confirm Gemini honors it rather than
   treating it as advisory. If advisory, the discard backstop carries the whole cap.

## Command surface

`~/.claude/commands/buddy.md`, mirroring the original:

| Invocation | Behavior |
|---|---|
| `/buddy` | Hatch if needed, else show status |
| `/buddy pet` | Force a reaction, bypassing cooldown |
| `/buddy off` / `on` | Toggle mute; `off` restores today's reflexive emotions |

## Disabling and removing

Buddy mode touches three things outside this repo: `~/.claude/settings.json`,
`~/.claude/hooks/reachy-buddy-hook.sh`, and `~/.claude/commands/buddy.md`. Git cannot revert
any of them. There are four levels of undo, cheapest first.

### Level 1 — mute it (seconds, reversible)

```
/buddy off
```

Or without the bridge running, edit `~/.claude/reachy-buddy.json` and set `"muted": true`.

The hooks stay wired. `reachy-buddy-hook.sh` sees `active: false` from `GET /buddy/status` and
falls through to `reachy-emotion-hook.sh`, so the robot goes back to exactly the reflexive
emotions it played before buddy mode. `/buddy on` re-enables.

**This is the right answer for "buddy is annoying me today."**

### Level 2 — stop the bridge (already the default state)

If the bridge on :8100 is not running, the hook's status check fails, `active` is treated as
`no`, and it falls through to the reflexive hook. Cost is a ~1s-bounded connect attempt once per
60s per session, then ~18ms cached. Buddy is inert with zero configuration change.

### Level 3 — unwire the hooks (restores pre-buddy Claude Code exactly)

```bash
cp ~/.claude/settings.json.pre-buddy ~/.claude/settings.json
```

That backup was written immediately before the wiring edit. Restoring it undoes all four
changes at once. **Verify before relying on it:**

```bash
python3 -m json.tool ~/.claude/settings.json > /dev/null && echo VALID
```

If the backup is stale — because other settings changed since — do it surgically instead. Four
edits, all under `hooks`:

1. `Stop` → change `~/.claude/hooks/reachy-buddy-hook.sh` back to `~/.claude/hooks/reachy-emotion-hook.sh`
2. `UserPromptSubmit` → same change
3. `PostToolUse` → delete the whole group whose only hook is `reachy-buddy-hook.sh` (matcher `*`)
4. `PostToolUseFailure` → delete the same kind of group

Leave `Notification` alone — it was never repointed. Do not touch the `orca`, `moshi-hook` or
`pushover-notify.sh` entries.

Changes take effect for sessions started afterwards.

### Level 4 — remove it completely

After Level 3:

```bash
rm ~/.claude/hooks/reachy-buddy-hook.sh
rm ~/.claude/commands/buddy.md
rm ~/.claude/reachy-buddy.json          # the persona — deleting it means a NEW buddy on next hatch
rm -f "${TMPDIR:-/tmp}/reachy-buddy-active"
```

Optionally `rm ~/.claude/settings.json.pre-buddy` once you are satisfied.

The bridge itself (`apps/reachy-bridge`) predates buddy mode and should stay — deleting the
`buddy/` package would break `server.py`'s imports. To strip buddy from the bridge, revert the
`feat/buddy-mode` branch rather than deleting files by hand.

### What each level leaves behind

| Level | Robot reacts to Claude Code | Hooks wired | Files on disk |
|---|---|---|---|
| 1 — muted | Yes, reflexive emotions | Yes | All |
| 2 — bridge down | No | Yes | All |
| 3 — unwired | Yes, reflexive emotions | No buddy | All |
| 4 — removed | Yes, reflexive emotions | No buddy | None |

Note that levels 1, 3 and 4 all leave the robot reacting via `reachy-emotion-hook.sh`, which
predates buddy mode. To silence the robot entirely, remove the `reachy-emotion-hook.sh` entries
too, or stop the bridge.

### Sanity check after any change

```bash
python3 -m json.tool ~/.claude/settings.json > /dev/null && echo "VALID JSON"
echo '{"hook_event_name":"Stop","session_id":"t"}' | ~/.claude/hooks/reachy-buddy-hook.sh; echo "exit=$?"
```

The hook must exit 0. It is wired to `PostToolUse`, which fires on every tool call, so a hook
that hangs or errors degrades every session on the machine.

## Explicitly out of scope for v1

- `recent`-reaction dedup (the gate already makes reactions rare)
- Name-addressing / the `addressed` flag (`/buddy pet` covers on-demand)
- Rarity, stats, shiny, species
- Terminal output of any kind
- Reorganizing `face_tracker.py` or `voice_chat.py`
