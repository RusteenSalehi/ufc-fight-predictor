#!/usr/bin/env bash
# Daily pipeline (D81, D82): [state load] -> backup -> ingest fetch -> ingest load ->
# predict refresh -> state check or save -> deploy pages -> prune backups.
# Runs on the laptop (Windows Task Scheduler through wsl.exe, docs/SCHEDULING.md) and in
# GitHub Actions (.github/workflows/pipeline.yml, docs/CLOUD_PIPELINE.md). Stops at the first
# failing step, so a failed refresh or a failed check never deploys.
#   UFC_STATE=1       data/ is the state repo: load its database first, save it after the check
#   DRY_RUN=1         save nothing, deploy with --dry-run, prune nothing
#   UFC_DEPLOY_KEY    SSH key for the gh-pages push (default ~/.ssh/ufc_deploy)
cd "$(dirname "$0")/.." || exit 1
export PATH="$HOME/.local/bin:$PATH"            # uv; a non-interactive wsl.exe shell lacks it
# shellcheck disable=SC1091
[ -s "$HOME/.nvm/nvm.sh" ] && . "$HOME/.nvm/nvm.sh" >/dev/null   # npm, for the deploy build
UFC_STATE=${UFC_STATE:-0}
DRY_RUN=${DRY_RUN:-0}
mkdir -p data/logs
LOG=data/logs/pipeline.log
FAIL=data/logs/LAST_FAILURE.txt
KEY="${UFC_DEPLOY_KEY:-$HOME/.ssh/ufc_deploy}"   # deploy key, see docs/SCHEDULING.md
# BatchMode: a missing or passphrase-protected key fails at once instead of hanging unattended.
DEPLOY_SSH=""
[ -f "$KEY" ] && DEPLOY_SSH="ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes"

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() { echo "$(stamp) $*" | tee -a "$LOG"; }

# Same lock file as scheduled_snapshot.sh: runs queue up, never overlap.
exec 9> data/logs/ufc.lock
if ! flock -w 1800 9; then
  log "SKIPPED: lock held for 30 minutes"
  exit 1
fi

fail() { # fail STEP
  { echo "step: $1"; echo "time: $(stamp)"; echo "--- last output ---"; tail -n 20 "$OUT"; } > "$FAIL"
  log "FAILED at $1; see $FAIL"
  # Toast through Windows PowerShell, on the laptop only; never changes the exit code.
  command -v powershell.exe >/dev/null && powershell.exe -NoProfile -Command "
    [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType=WindowsRuntime] | Out-Null
    \$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent('ToastText02')
    \$t = \$x.GetElementsByTagName('text')
    \$t.Item(0).AppendChild(\$x.CreateTextNode('UFC pipeline failed')) | Out-Null
    \$t.Item(1).AppendChild(\$x.CreateTextNode('Step: $1. See data/logs/LAST_FAILURE.txt')) | Out-Null
    \$id = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe'
    [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier(\$id).Show([Windows.UI.Notifications.ToastNotification]::new(\$x))
  " >/dev/null 2>&1
  exit 1
}

run() { # run STEP COMMAND...
  local step=$1; shift
  OUT=$(mktemp); log "START $step"
  timeout 45m "$@" > "$OUT" 2>&1
  local rc=$?
  sed "s/^/$(stamp) [$step] /" "$OUT" | tee -a "$LOG"
  [ $rc -eq 0 ] || fail "$step (exit $rc)"   # a STOPPED refresh exits 1 (RefreshResult.ok)
  rm -f "$OUT"
}

log "=== pipeline start (state $UFC_STATE, dry run $DRY_RUN) ==="
[ "$UFC_STATE" = 1 ] && run "state load" uv run python -m ufc.deploy state-load
BEFORE=()
if [ -f data/ufc.db ]; then
  BACKUP="data/backups/ufc-$(date -u +%Y%m%dT%H%M%SZ).db"
  mkdir -p data/backups
  run "backup" cp data/ufc.db "$BACKUP"    # its time marks which live cut-offs are frozen
  BEFORE=(--before "$BACKUP")
fi
run "ingest fetch"    uv run python -m ufc.ingest fetch
run "ingest load"     uv run python -m ufc.ingest load
run "predict refresh" uv run python -m ufc.predict refresh
if [ "$UFC_STATE" = 1 ] && [ "$DRY_RUN" != 1 ]; then
  run "state save" uv run python -m ufc.deploy state-save "${BEFORE[@]}"
else
  run "state check" uv run python -m ufc.deploy state-check "${BEFORE[@]}"
fi
if [ "$DRY_RUN" = 1 ]; then
  run "deploy pages" uv run python -m ufc.deploy pages --dry-run
else
  if [ -n "$DEPLOY_SSH" ]; then   # an empty GIT_SSH_COMMAND would break ssh, so set it only here
    GIT_SSH_COMMAND="$DEPLOY_SSH" run "deploy pages" uv run python -m ufc.deploy pages
  else
    run "deploy pages" uv run python -m ufc.deploy pages
  fi
  if [ "$UFC_STATE" = 1 ]; then
    run "prune backups" uv run python -m ufc.deploy state-prune
  else
    run "prune backups" uv run python -m ufc.deploy state-prune --local
  fi
fi
rm -f "$FAIL"
log "=== pipeline OK ==="
