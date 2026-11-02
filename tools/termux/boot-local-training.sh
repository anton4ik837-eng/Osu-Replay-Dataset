#!/data/data/com.termux/files/usr/bin/bash
# Starts ONLY the local training daemon. Does not start the replay collector
# and does not enqueue or trigger a training run by itself.

set -u

HOME_DIR="${HOME:?}"
REPO_DIR="${OSU_AI_REPO_DIR:-$HOME_DIR/osu-ai/repo}"
DAEMON="$REPO_DIR/training/local_training_daemon.py"
LOG_DIR="$HOME_DIR/osu-ai/logs"
LOG_FILE="$LOG_DIR/local-training-daemon.log"
TOKEN_FILE="$HOME_DIR/.config/osu-ai-training/device.json"

mkdir -p "$LOG_DIR"

if [ ! -f "$DAEMON" ]; then
  printf '%s\n' "Local training daemon not found: $DAEMON" >> "$LOG_FILE"
  exit 1
fi

if [ ! -s "$TOKEN_FILE" ]; then
  printf '%s\n' "Device pairing token is missing: $TOKEN_FILE" >> "$LOG_FILE"
  exit 1
fi

if ! command -v python >/dev/null 2>&1; then
  printf '%s\n' "Python is not available in Termux PATH" >> "$LOG_FILE"
  exit 1
fi

# Avoid starting a second polling process after a repeated boot event.
if pgrep -f '[l]ocal_training_daemon.py' >/dev/null 2>&1; then
  exit 0
fi

cd "$REPO_DIR" || exit 1
nohup python "$DAEMON" >> "$LOG_FILE" 2>&1 < /dev/null &
printf 'Started local training daemon: pid=%s at %s\n' "$!" "$(date -Iseconds)" >> "$LOG_FILE"
