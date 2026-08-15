#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
run_user="${SUDO_USER:-$USER}"
run_group="$(id -gn "$run_user")"
template="$repo_dir/deploy/studyloop-full-experiment.service.in"
generated="$(mktemp)"
trap 'rm -f "$generated"' EXIT

if [[ ! "$repo_dir" =~ ^/[A-Za-z0-9._/-]+$ ]]; then
  echo "Unsupported repository path: $repo_dir" >&2
  exit 1
fi
if [[ ! "$run_user" =~ ^[A-Za-z_][A-Za-z0-9_-]*[$]?$ ]] \
  || [[ ! "$run_group" =~ ^[A-Za-z_][A-Za-z0-9_-]*[$]?$ ]]; then
  echo "Unsupported service user or group" >&2
  exit 1
fi
if [[ ! -f "$repo_dir/.env" ]]; then
  echo "Missing $repo_dir/.env" >&2
  exit 1
fi
if find "$repo_dir/.env" -perm /077 -print -quit | grep -q .; then
  echo "$repo_dir/.env must not be readable or writable by group/other" >&2
  echo "Run: chmod 600 '$repo_dir/.env'" >&2
  exit 1
fi

mkdir -p "$repo_dir/results/experiments/studyloop-full-source-grounded-v2-final"
sed \
  -e "s|@RUN_USER@|$run_user|g" \
  -e "s|@RUN_GROUP@|$run_group|g" \
  -e "s|@REPO_DIR@|$repo_dir|g" \
  "$template" >"$generated"

sudo install -m 0644 "$generated" /etc/systemd/system/studyloop-full-experiment.service
sudo systemctl daemon-reload
sudo systemctl enable studyloop-full-experiment.service
echo "Installed studyloop-full-experiment.service for $run_user at $repo_dir"
echo "Start it with: sudo systemctl start studyloop-full-experiment.service"
