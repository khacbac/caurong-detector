#!/usr/bin/env bash
# Demo: end the camera incident; every camera replays the footage normally again.
set -euo pipefail
cd "$(dirname "$0")/.."
DARK_CAMERAS="" docker compose -f docker-compose.accelerated.yml up -d --no-deps cameras
echo "All cameras back to normal."
