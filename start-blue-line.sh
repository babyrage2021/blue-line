#!/usr/bin/env bash
# Start Blue Line on this PC when the game is on.
# If it is already running, this start stops and leaves the first one alone.
# The stream can already be playing. From Windows, open http://THIS-PC:8770

cd "$(dirname "$(readlink -f "$0")")"

# The brackets keep this check from matching itself.
if pgrep -f "[b]lue-line.py run" >/dev/null 2>&1; then
  echo "Blue Line is already running. This start was stopped."
  exit 0
fi

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
uid="$(id -u)"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$uid}"
if [[ -z "${DBUS_SESSION_BUS_ADDRESS:-}" && -S "$XDG_RUNTIME_DIR/bus" ]]; then
  export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus"
fi

exec python3 public/blue-line.py run
