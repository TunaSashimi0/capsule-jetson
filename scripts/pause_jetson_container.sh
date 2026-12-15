#!/usr/bin/env bash
# Preserve an immutable image reference and stop an explicitly selected old container.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ${1:-} == --help ]]; then
  echo "Usage: sudo bash scripts/pause_jetson_container.sh CONTAINER [--disable-restart]"
  exit 0
fi
container_name=$1
disable_restart=${2:-}
if [[ -n $disable_restart && $disable_restart != --disable-restart ]]; then
  echo "Unknown option: $disable_restart" >&2
  exit 2
fi

image_id=$(docker inspect --type container --format '{{.Image}}' "$container_name")
old_restart=$(docker inspect --type container --format '{{.HostConfig.RestartPolicy.Name}}' "$container_name")
archive_tag="yolo-capsule:archive-$(date -u +%Y%m%dT%H%M%S%NZ)"
docker image tag "$image_id" "$archive_tag"
echo "Preserved old image: $archive_tag ($image_id)"
echo "Previous restart policy: $old_restart"
if [[ $disable_restart == --disable-restart ]]; then
  docker update --restart=no "$container_name"
fi
docker stop --time 30 "$container_name"
docker inspect --type container --format 'Container {{.Name}}: {{.State.Status}}, restart={{.HostConfig.RestartPolicy.Name}}' "$container_name"
echo "The old container and image remain available. No image was built or removed."
