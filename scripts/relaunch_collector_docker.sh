#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_DIR"
ENV_FILE=${1:-.env.jetson}
[[ -f "$ENV_FILE" ]] || { echo "Missing environment file: $ENV_FILE" >&2; exit 1; }

# Run as the SSH user so systemctl --user addresses the existing collector.
# Elevate Docker alone if its socket is not accessible to that user.
DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then
  echo "Docker requires sudo access. Authenticate in this terminal when prompted."
  sudo -v
  DOCKER=(sudo docker)
fi
"${DOCKER[@]}" info >/dev/null
export COLLECTOR_UID="$(id -u)"
export COLLECTOR_GID="$(id -g)"
export COLLECTOR_HOST_STORAGE="$PROJECT_DIR/data/captures"
COMPOSE=("${DOCKER[@]}" compose --env-file "$ENV_FILE" -f compose.collector.yml)

"${COMPOSE[@]}" config --quiet
echo "Building the collector image; the current camera interface stays online."
"${COMPOSE[@]}" build capsule-collector

# Credentials may expire during a long build. Refresh before releasing cameras.
if [[ ${DOCKER[0]} == sudo ]]; then sudo -v; fi
mkdir -p data/captures
LOCAL_WAS_ACTIVE=false
COUNTER_WAS_ACTIVE=false
if systemctl --user is-active --quiet capsule-collector; then
  LOCAL_WAS_ACTIVE=true
fi
if [[ $("${DOCKER[@]}" inspect --format '{{.State.Running}}' yolo-capsule 2>/dev/null || true) == true ]]; then
  COUNTER_WAS_ACTIVE=true
fi

restore_on_error() {
  trap - ERR
  echo "Docker collector did not become ready. Stopping it and restoring the previous camera owner." >&2
  "${COMPOSE[@]}" stop capsule-collector || true
  if $LOCAL_WAS_ACTIVE; then
    systemd-run --user --unit=capsule-collector --collect \
      --working-directory="$PROJECT_DIR" --property=TimeoutStopSec=20s \
      "$PROJECT_DIR/.venv/bin/python" -m src.collector.main || true
  elif $COUNTER_WAS_ACTIVE; then
    "${DOCKER[@]}" start yolo-capsule || true
  fi
}
trap restore_on_error ERR

if $LOCAL_WAS_ACTIVE; then systemctl --user stop capsule-collector; fi
if $COUNTER_WAS_ACTIVE; then "${DOCKER[@]}" stop yolo-capsule; fi
"${COMPOSE[@]}" up -d --force-recreate --wait --wait-timeout 180 capsule-collector
trap - ERR
echo "Docker collector is healthy. Forward port 8001 and open http://localhost:8001"
echo "Images and imaging settings remain in $COLLECTOR_HOST_STORAGE"
