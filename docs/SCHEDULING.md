# Scheduling the daily pipeline on the laptop (D81)

**The pipeline now runs on GitHub Actions (D82, `docs/CLOUD_PIPELINE.md`).** This page is the rollback: use it only after setting the state repo's `PIPELINE_LIVE` to `false`. Once `data/` is the state repo's checkout, run the task with `UFC_STATE=1` (Arguments `-d Ubuntu -e env UFC_STATE=1 bash /home/rusteen/ufc-fight-predictor/scripts/daily_pipeline.sh`), so each run saves to the state repo.

`scripts/daily_pipeline.sh` backs up `ufc.db` to `data/backups/`, runs `ingest fetch`, `ingest load`, `predict refresh`, the state check (or save), `deploy pages`, then prunes old backups by the D82 rule, stopping at the first failure. Log: `data/logs/pipeline.log`. On failure: `data/logs/LAST_FAILURE.txt` (step and last 20 lines) plus a Windows toast; the file is deleted after a fully successful run. `scripts/scheduled_snapshot.sh` shares the lock `data/logs/ufc.lock`, so the two wait for each other (up to 30 minutes).

## Git auth for the unattended push

| Option | Unattended after a reboot? | Exposure if the key leaks |
|---|---|---|
| ssh-agent via `keychain` | No: the agent starts empty after each WSL restart, so someone must type the passphrase once per boot | Your main key: every repo you own |
| Deploy key (write access, this repo only) | Yes | This one repo |

**Recommended: a deploy key.** The 2 PM run must work after a reboot with nobody at the keyboard, which keychain cannot do. Your main key keeps its passphrase and is never touched.

```bash
ssh-keygen -t ed25519 -N "" -C "ufc-pipeline deploy key" -f ~/.ssh/ufc_deploy
cat ~/.ssh/ufc_deploy.pub
```

GitHub, repo `ufc-fight-predictor` → Settings → Deploy keys → Add deploy key, paste the public key, tick **Allow write access**. The script uses the key only when `~/.ssh/ufc_deploy` exists, through `GIT_SSH_COMMAND` (`IdentitiesOnly`, `BatchMode`), so nothing is stored in the repo or in git config. Check it: `GIT_SSH_COMMAND="ssh -i ~/.ssh/ufc_deploy -o IdentitiesOnly=yes" git ls-remote origin`.

Limit: a deploy key cannot be restricted to one branch; it could push `main` too. The scripts only push `gh-pages`. If you want that enforced, add a branch ruleset on `main` that requires pull requests (deploy keys cannot bypass it).

## Windows Task Scheduler

1. Start menu → **Task Scheduler** → **Create Task** (not "Basic Task").
2. **General:** name `UFC daily pipeline`; select **Run only when user is logged on** (WSL distros belong to your user session; "whether logged on or not" will not see your distro); leave "Run with highest privileges" off.
3. **Triggers → New:** Daily, start today at `2:00:00 PM`, recur every 1 day, Enabled → OK.
4. **Actions → New:** Start a program.
   - Program/script: `wsl.exe`
   - Arguments: `-d Ubuntu -e bash /home/rusteen/ufc-fight-predictor/scripts/daily_pipeline.sh` (run `wsl -l` and use your distro's exact name if it is not `Ubuntu`)
5. **Conditions:** tick **Wake the computer to run this task**. If the laptop is on battery, also untick "Start the task only if the computer is on AC power".
6. **Settings:** tick **Run task as soon as possible after a scheduled start is missed**; set "Stop the task if it runs longer than" to 2 hours; "If the task is already running" → **Do not start a new instance**.
7. OK. Right-click the task → **Run** once and check `data/logs/pipeline.log`.

Limits: waking works from sleep, not from shutdown or hibernate unless your power settings allow wake timers (Power Options → Advanced → Sleep → Allow wake timers: Enable). The missed-start rule runs the task when you next log in.
