#!/bin/bash
# Claude Code hook: routes events to buddy mode, falling back to the
# reflexive emotion hook when buddy is off or unreachable.

BRIDGE_URL="${REACHY_BRIDGE_URL:-http://127.0.0.1:8100}"
CACHE="${TMPDIR:-/tmp}/reachy-buddy-active"
CACHE_TTL=60

input=$(cat)

# Refresh the cached on/off answer at most once a minute.
now=$(date +%s)
cached_at=0
active="no"
if [ -f "$CACHE" ]; then
    read -r cached_at active < "$CACHE" 2>/dev/null || true
fi

if [ $((now - cached_at)) -ge "$CACHE_TTL" ]; then
    active=$(curl -s --max-time 1 "$BRIDGE_URL/buddy/status" 2>/dev/null \
        | jq -r 'if .active then "yes" else "no" end' 2>/dev/null)
    # Unreachable bridge or malformed reply => treat as off.
    [ "$active" = "yes" ] || active="no"
    printf '%s %s\n' "$now" "$active" > "$CACHE" 2>/dev/null || true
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
