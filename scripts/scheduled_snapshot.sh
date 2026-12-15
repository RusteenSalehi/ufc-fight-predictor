#!/usr/bin/env bash
# One odds snapshot (about 2 credits), appended to data/logs/snapshots.log.
# Run by Windows Task Scheduler through wsl.exe every 6 hours (see docs/ROADMAP or the task notes).
set -u
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$PATH"  # a non-interactive wsl.exe shell lacks uv's directory
mkdir -p data/logs
exec 9> data/logs/ufc.lock  # shared with daily_pipeline.sh so the two never overlap
flock -w 1800 9 || { echo "$(date -u +%FT%TZ) skipped: lock held" >> data/logs/snapshots.log; exit 1; }
{
  echo "=== $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
  uv run python -m ufc.odds snapshot
  echo "exit $?"
} >> data/logs/snapshots.log 2>&1
