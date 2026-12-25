#!/bin/bash
# Runs the robot and one version of the pet until it is told to stop.
#
#   run-pet.sh taiwanese|qwen|apple
#
# Prints READY once the pet listens, or "PROBLEM: <why>" on one line. SIGTERM stops
# the pet, then the robot, which goes to sleep. The exit status is 0 after a clean stop.

HOME_DIR=${REACHY_PET_HOME:-$HOME/.reachy-pet}
DAEMON_PORT=8000
PET_PORT=8100
START_LIMIT=300
STOP_LIMIT=30
SERIAL=""
# shellcheck source=/dev/null
[ -f "$HOME_DIR/config" ] && . "$HOME_DIR/config"

DAEMON_LOG=$HOME_DIR/logs/daemon.log
PET_LOG=$HOME_DIR/logs/pet.log
OWNER=$PPID

daemon_pid=""
pet_pid=""
problem=""

report() { # the first problem is the cause; later ones follow from it
  [ -n "$problem" ] && return
  problem=$1
  echo "PROBLEM: $1"
}

stop_one() { # name, pid
  [ -n "$2" ] && kill -0 "$2" 2>/dev/null || return 0
  echo "Stopping $1..."
  kill "$2" 2>/dev/null
  local i
  for ((i = 0; i < STOP_LIMIT; i++)); do
    kill -0 "$2" 2>/dev/null || return 0
    sleep 1
  done
  report "$1 (process $2) did not stop within $STOP_LIMIT seconds."
}

cleanup() {
  trap '' INT TERM HUP PIPE
  trap - EXIT
  stop_one "the pet" "$pet_pid"
  # The pet needs the robot until its end, so the robot goes last.
  stop_one "the robot" "$daemon_pid"
  echo "Finished."
  [ -z "$problem" ]
  exit
}

fail() {
  report "$1"
  cleanup
}

pause() { # also stops everything when the app that started this is gone
  kill -0 "$OWNER" 2>/dev/null || cleanup
  sleep 1
}

case "$1" in
taiwanese)
  COPY=$HOME_DIR/taiwanese
  # 8bit has more exact wording than 4bit, which is quicker.
  export REACHY_PET_TAIWANESE_TRANSLATOR=8bit
  export REACHY_PET_SETTINGS=$COPY/pet.json
  ;;
qwen) COPY=$HOME_DIR/pet ;;
apple)
  COPY=$HOME_DIR/pet
  export REACHY_PET_BRAIN=apple
  ;;
*)
  report "there is no version called '$1'."
  exit 2
  ;;
esac

[ -d "$COPY/src/apps/reachy-bridge" ] || fail "the pet's folder $COPY is missing."
for port in $DAEMON_PORT $PET_PORT; do
  if nc -z -G 2 127.0.0.1 "$port" >/dev/null 2>&1; then
    fail "port $port is already in use, so the robot or the pet is already running somewhere else."
  fi
done
[ -e "$SERIAL" ] || fail "the robot was not found. Check its USB cable and power."

trap cleanup INT TERM HUP PIPE EXIT
mkdir -p "$HOME_DIR/logs"
PYTHON=$COPY/venv/bin/python
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 DO_NOT_TRACK=1

: >"$DAEMON_LOG" # an old log would look like a finished start
: >"$PET_LOG"
cd "$COPY" || fail "the pet's folder $COPY is missing."
# Job control gives each program its own process group, so a signal to this
# script's group cannot stop the robot before the pet.
set -m
REACHY_CENTRAL_URL=http://127.0.0.1:9 \
  "$PYTHON" "$COPY/venv/bin/reachy-mini-daemon" -p "$SERIAL" --no-nfc \
  --fastapi-host 127.0.0.1 --fastapi-port "$DAEMON_PORT" \
  >"$DAEMON_LOG" 2>&1 </dev/null &
daemon_pid=$!
set +m

waited=0
until grep -q "Daemon started successfully" "$DAEMON_LOG"; do
  kill -0 "$daemon_pid" 2>/dev/null || fail "the robot software stopped by itself. Details are in $DAEMON_LOG"
  [ "$waited" -ge "$START_LIMIT" ] && fail "the robot was not ready in time. Details are in $DAEMON_LOG"
  pause
  waited=$((waited + 1))
done
echo "The robot is awake."

cd "$COPY/src/apps/reachy-bridge" || fail "the pet's folder is missing."
set -m
"$PYTHON" server.py >"$PET_LOG" 2>&1 </dev/null &
pet_pid=$!
set +m

waited=0
until grep -q "Devices:" "$PET_LOG" && grep -q "Voice chat ready" "$PET_LOG"; do
  ended=""
  kill -0 "$pet_pid" 2>/dev/null || ended=yes # looked up first, so its last lines are in the log
  if grep -q "Cannot start:" "$PET_LOG"; then
    sleep 1 # the pet writes one line per device
    fail "$(sed -n 's/.*Cannot start: //p' "$PET_LOG" | paste -s -d ' ' -)"
  fi
  [ -n "$ended" ] && fail "the pet stopped by itself. Details are in $PET_LOG"
  grep -q "Voice chat unavailable" "$PET_LOG" && fail "the pet's voice did not load. Details are in $PET_LOG"
  [ "$waited" -ge "$START_LIMIT" ] && fail "the pet was not ready in time. Details are in $PET_LOG"
  pause
  waited=$((waited + 1))
done
echo "READY"

while kill -0 "$pet_pid" 2>/dev/null; do
  kill -0 "$daemon_pid" 2>/dev/null || fail "the robot software stopped by itself. Details are in $DAEMON_LOG"
  pause
done
fail "the pet stopped by itself. Details are in $PET_LOG"
