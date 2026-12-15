#!/usr/bin/env bash
# Daily local pipeline (D81): ingest fetch -> ingest load -> predict refresh -> deploy pages.
# Run by Windows Task Scheduler through wsl.exe (steps in docs/SCHEDULING.md). Stops at the
# first failing step; never deploys after a failed or STOPPED refresh.
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$PATH"            # uv; a non-interactive wsl.exe shell lacks it
# shellcheck disable=SC1091
[ -s "$HOME/.nvm/nvm.sh" ] && . "$HOME/.nvm/nvm.sh" >/dev/null   # npm, for the deploy build
mkdir -p data/logs
LOG=data/logs/pipeline.log
FAIL=data/logs/LAST_FAILURE.txt
KEY="$HOME/.ssh/ufc_deploy"                     # deploy key, see docs/SCHEDULING.md
# BatchMode: a missing or passphrase-protected key fails at once instead of hanging unattended.
[ -f "$KEY" ] && export GIT_SSH_COMMAND="ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes"

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() { echo "$(stamp) $*" >> "$LOG"; }

# Same lock file as scheduled_snapshot.sh: runs queue up, never overlap.
exec 9> data/logs/ufc.lock
if ! flock -w 1800 9; then
  log "SKIPPED: lock held for 30 minutes"
  exit 1
fi

fail() { # fail STEP
  { echo "step: $1"; echo "time: $(stamp)"; echo "--- last output ---"; tail -n 20 "$OUT"; } > "$FAIL"
  log "FAILED at $1; see $FAIL"
  # Toast through Windows PowerShell; best effort, never changes the exit code.
  powershell.exe -NoProfile -Command "
    [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType=WindowsRuntime] | Out-Null
    \$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent('ToastText02')
    \$t = \$x.GetElementsByTagName('text')
    \$t.Item(0).AppendChild(\$x.CreateTextNode('UFC pipeline failed')) | Out-Null
    \$t.Item(1).AppendChild(\$x.CreateTextNode('Step: $1. See data/logs/LAST_FAILURE.txt')) | Out-Null
    \$id = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe'
    [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier(\$id).Show([Windows.UI.Notifications.ToastNotification]::new(\$x))
  " >/dev/null 2>&1 || true
  exit 1
}

run() { # run STEP COMMAND...
  local step=$1; shift
  OUT=$(mktemp); log "START $step"
  timeout 45m "$@" > "$OUT" 2>&1
  local rc=$?
  sed "s/^/$(stamp) [$step] /" "$OUT" >> "$LOG"
  [ $rc -eq 0 ] || fail "$step (exit $rc)"
  # A refresh that stops can still exit 0; never deploy after one.
  if [ "$step" = "predict refresh" ] && grep -q "STOPPED" "$OUT"; then fail "$step (STOPPED)"; fi
  rm -f "$OUT"
}

log "=== pipeline start ==="
run "ingest fetch"   uv run python -m ufc.ingest fetch
run "ingest load"    uv run python -m ufc.ingest load
run "predict refresh" uv run python -m ufc.predict refresh
run "deploy pages"   uv run python -m ufc.deploy pages
rm -f "$FAIL"
log "=== pipeline OK ==="
