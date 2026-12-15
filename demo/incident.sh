#!/usr/bin/env bash
# Demo: simulate a camera incident. Camera 8 goes dark DARK_AFTER_S seconds from now (default 20),
# as with a dirty lens or nightfall. The viewer flags it within one sampling cycle; Grafana's
# ImageDrift alert fires about 2-3 minutes later (2-minute average above 3, held for 1 minute).
set -euo pipefail
cd "$(dirname "$0")/.."
DARK_CAMERAS="${DARK_CAMERAS:-8}" DARK_AFTER_S="${1:-20}" \
  docker compose -f docker-compose.accelerated.yml up -d --no-deps cameras
echo "Camera ${DARK_CAMERAS:-8} will go dark in ${1:-20} s. Undo with: bash demo/reset.sh"
