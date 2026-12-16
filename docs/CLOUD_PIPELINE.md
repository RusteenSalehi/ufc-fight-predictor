# Cloud pipeline (D82)

The routine pipeline (ingest fetch and load, predict refresh, deploy pages, odds snapshots) runs on scheduled GitHub Actions in a private state repo, so no personal machine has to be on. The design was approved on 2026-12-15 with the answers recorded in section 3. Section 10 lists what must be done by hand on GitHub.

Measured on 2026-12-15, on the laptop's `data/`, unless marked as an estimate.

| Piece | Where |
|---|---|
| Integrity check, save, load, retention | `src/ufc/deploy/state.py`; `uv run python -m ufc.deploy state-check / state-save / state-load / state-pull / state-prune` |
| Portability gate | `uv run python -m ufc.predict verify` (`src/ufc/predict/verify.py`, read-only) |
| One pipeline for the laptop and the cloud | `scripts/daily_pipeline.sh` |
| The workflow logic (reusable, runs only when called) | `.github/workflows/pipeline.yml` |
| The private repo's files | `scripts/state_repo/gitignore`, `scripts/state_repo/workflows/{daily,odds,verify}.yml` |
| Tests | `tests/test_deploy_state.py`, `tests/test_daily_pipeline.py`, `tests/test_workflows.py`, and the verify and STOPPED tests in `tests/test_predict_refresh.py` |

## 1. State inventory

| Path | Size | Written by the routine pipeline? | Read by it? | Kind |
|---|---|---|---|---|
| `ufc.db` | 16.1 MB (16,084,992 bytes); 5.4 MB gzipped | load, refresh | every step | **Mixed, see below** |
| `models/approved.json` | 41 bytes | never (user only) | refresh | **Irreplaceable** (the user's decision) |
| `models/<version>/` (4 versions) | 2.1 MB total, approved one 396 KB; JSON text | never | refresh (approved one) | **Irreplaceable in practice**: live predictions name these versions by hash |
| `models/test_evaluations.jsonl`, `models/test_diagnostics.jsonl` | 0.4 KB, 3.2 KB | never | no | **Irreplaceable**: the ledgers of every test-period read |
| `reports/` (eval, m45, m46, revision, diagnostics) | 7.9 MB | never | refresh reads `eval/` and `m45/` (1.4 MB each) for `performance.json` | Keep: regenerating them reads the test period again |
| `odds/raw/` (8 snapshots + sidecars) | 736 KB; one snapshot is about 100 KB, 3.2 KB gzipped | odds snapshot | refresh (market fields, closing line) | **Irreplaceable**: past odds cannot be re-fetched on the free plan |
| `publish/archive/predictions/` (37 files, 9 events) | 528 KB | refresh (append only) | deploy | **Irreplaceable**: the evidence for the live record (D66) |
| `publish/public/` (45 bout pages, `upcoming.json`, `performance.json`) | 1.2 MB; 104 KB gzipped | refresh (rewritten) | deploy | Reproducible from `ufc.db` + models + reports + odds |
| `external/greco/` | 12 MB | fetch | load | Reproducible: `ingest fetch` |
| `external/greco_history/` | 3 MB | never (only `scripts/profile_history.py`) | no | Laptop only |
| `cache/wikipedia/` (18 files) | 2.9 MB | refresh | refresh, one-hour cache | Reproducible; not kept |
| `features/` | 7.0 MB | `models train` only | no | Reproducible; not kept |
| `logs/` | 8 KB | the scripts | no | Replaced by Actions run logs |

Inside `ufc.db`:

| Table | Rows | Kind |
|---|---|---|
| `predictions` | 181 (98 superseded), 4.0 MB | **Irreplaceable**: the live record (D53, D67). 3.7 MB of JSON in 27 days, so roughly 4 MB a month (estimate) |
| `refresh_log` | 72 | **Irreplaceable** (append-only history) |
| `upcoming_events`, `upcoming_bouts`, `provisional_fighters`, `attribute_backfill`, `wikipedia_results` | 12, 89, 8, 21, 14 | **Irreplaceable**: what Wikipedia said at the time; predictions reference these rows |
| `events`, `fighters`, `bouts`, `bout_round_stats`, `bout_fighter_stats`, `source_files`, `ingest_issues` | 801, 4,630, 9,047, 42,474, 18,048, 6, 78 | Reproducible from the upstream snapshot (`ingest load`) |

Because one file holds both kinds, the whole database is treated as irreplaceable.

## 2. Where state lives

The state can never go in the public repo (raw odds prices cannot be published under The Odds API's terms, and the dataset's license is unclear).

**Chosen: a private repo for the small files, and the database as a release asset in that repo.**
- The repo holds `models/`, `reports/`, `odds/raw/`, `publish/`, `db.json` (the current asset's name, SHA-256 of the gzipped and the raw file, size, the run that saved it), its `.gitignore` and the three caller workflows. Initial size is about 7 MB compressed; growth is an estimated few MB a month.
- Each run that changes the database uploads a new, never-overwritten asset `ufc-<UTC time>.db.gz` to that month's release (`db-2026-12`), then commits the new `db.json`. Earlier assets stay as dated backups until the retention rule (section 3) drops them. The commit is the switch: an upload followed by a failed commit leaves an unused asset and the old state.
- GitHub limits: each asset under 2 GiB, up to 1,000 assets per release, no limit on total release size or bandwidth.

**Rejected:**
- *Committing the database to git.* One measured quiet day (a reload with a new upstream timestamp, no new fights) rewrote 7.3 million of its 16.1 million bytes, yet git stored it as a 175 KB delta. The problem is size: GitHub warns above 50 MB and rejects files over 100 MB, which at about 4 MB a month the file would reach around mid-2027 and 2028. Gzipping it defeats the delta (5.4 MB a day, about 2 GB a year), and pruning would mean rewriting the history of the repo that holds the live record.
- *Actions cache* (evicted after 7 days unused) and *artifacts* (500 MB on Free, at most 90 days): not durable.
- *Git LFS:* 10 GiB of storage and 10 GiB of bandwidth a month on Free, and every version is stored whole. It can bill when a payment method is on file.
- *Object storage* (R2, B2, S3): another account and usually a card; AWS needs approval (hard rule 4).

**Where the workflows run:** in the private repo, so logs, failure issues and secrets stay private. A public repo's logs are public, and GitHub turns off its schedules after 60 days without activity. The logic is `.github/workflows/pipeline.yml` in this repo (`on: workflow_call` only). The private repo's three callers hold the cron lines and call it at `@main`.

**Layout:** `data/` is the checkout of the state repo, on the runner and on the laptop. Its `.gitignore` excludes `ufc.db`, `backups/`, `external/`, `cache/`, `features/` and `logs/`. Every command keeps its default paths.

## 3. Integrity

**One writer at a time.** Every caller sets `concurrency: {group: ufc-state, cancel-in-progress: false}`. GitHub keeps one running and at most one pending run per group; a later arrival replaces the pending one. That can drop a queued odds snapshot but never runs two at once. State pushes are fast-forward only, never forced: if anything else pushed meanwhile, the push is rejected and the run fails without losing anything.

**A dated backup before every write.** `daily_pipeline.sh` copies `ufc.db` to `data/backups/ufc-<UTC time>.db` before the first step that writes it. In the cloud, the database the run starts from is also an immutable release asset, checked against both hashes in `db.json` by `state-load`. A mismatch stops the run.

**The check** (`state-check`, and the first thing `state-save` does, so state cannot be saved without it) compares that backup with the new database, and the checkout with its last commit. One problem means nothing is uploaded, committed or deployed. The rules, as approved:

1. **Schema:** `PRAGMA integrity_check` is `ok`, and the tables and columns equal those of `schema.sql`.
2. **Predictions:** no row is deleted, and every column is identical, except that `superseded_at` and `superseded_reason` may go from NULL to a value, once. A value, once set, never changes.
3. **The live pick:** for every bout whose event's live cut-off (D67) had passed when the run started (the backup's time), the prediction the live record scores, and whether the bout counts as cancelled, must be the same after the run. A supersede after the cut-off passes. A backdated supersede, or a backdated new prediction, that would change the pick fails. Tested both ways.
4. **Row counts:** no table loses rows, except `ingest_issues`, `source_files` and `wikipedia_results`, which are replaced by design. `bout_round_stats` and `bout_fighter_stats` may be replaced per bout, but the run fails if either total drops by more than 1%, or if any bout that had rows in either has none.
5. **Live outcomes:** every bout the live record had settled (`scored` or `no_result`) must keep its status and outcome. A change is allowed only through the disputed flow (D77): the bout is now `disputed`, or its ID is in `result_confirmations.csv`. Anything else fails, including a settled bout going back to `pending`.
6. **Files:** under `publish/archive/` and `odds/raw/`, files may be added, never changed, deleted or renamed. `models/` and `reports/` may not change in a run (`approved.json` is the user's). Otherwise only `db.json` and `publish/public/` may change; anything else fails.
7. **Deploy only from saved state:** when `data/` is a git checkout, `deploy pages` (except `--dry-run`) refuses while `publish/` has uncommitted changes, so the site never shows archive files the state repo does not hold.

**Report directories need a deliberate promote step.** Rule 6 means a new or changed directory under `reports/` (for example `reports/debut/`, written by `ufc.models.debut`, D83) is refused by the check. Such files stay local on the laptop until a person decides to promote them: commit them to the state repo by hand, outside a pipeline run, then let runs start from that commit. No code does this, and the check is not relaxed for it.

**Order of a daily run:** state load → backup → fetch → load → refresh → state save (check, upload, commit, push) → deploy → prune.

**Retention** (`state-prune`, after a successful deploy): never prune the backup `db.json` names, or the last backup taken at or before any event's live cut-off. Of the rest, keep the newest per UTC day for 30 days, per ISO week for a year, and per month after that. `archive/` is in git and never pruned. On the laptop, `state-prune --local` applies the same rule to `data/backups/`.

## 4. Secrets and auth

| Credential | Where | Scope | Used by |
|---|---|---|---|
| `GITHUB_TOKEN` (automatic) | private repo; `permissions: contents: write, issues: write` | that repo only; expires with the job | state checkout and push, release assets, the failure issue, and `ingest fetch`'s one `api.github.com` call |
| `PAGES_DEPLOY_KEY` (secret) | a new deploy key with write access on the public repo | the public repo only | the `gh-pages` push. The workflow writes it to a 0600 file in the runner's temp directory and unsets the variable. The script passes it only to the deploy step, through `GIT_SSH_COMMAND` |
| `ODDS_API_KEY` (secret) | private repo | The Odds API | the odds snapshot step, and the deploy's "key not in any file" check |

- No personal access token is used. The laptop's `~/.ssh/ufc_deploy` stays a separate key, so revoking one never breaks the other.
- A deploy key can push any branch, so `main` gets a ruleset (section 10).
- GitHub's SSH host keys come from `gh api meta` over HTTPS, not from trust on first use. The code checkout uses `persist-credentials: false`.
- Secrets are masked in logs by GitHub. The failure issue's text passes through `ufc.deploy redact`, which masks `ODDS_API_KEY`, `GH_TOKEN` and `GITHUB_TOKEN`, because GitHub masks logs only, not text we post.

## 5. Schedules and free-tier math

| Workflow | Cron (UTC) | Why |
|---|---|---|
| daily | `17 19 * * *` | upstream commits land around 18:00 UTC; minute 17 avoids GitHub's busy top of the hour |
| odds | `41 0,6,12,18 * * *` | every 6 hours; the 18:41 run ends before the 19:17 daily |

Scheduled runs happen only while the private repo's variable `PIPELINE_LIVE` is `true`. That variable is the on/off switch. Manual runs (`workflow_dispatch`) default to dry runs. GitHub cron is best effort: runs can start late or be skipped under load. A skipped odds run near a card can leave a bout without a closing line (`stale_snapshot`, D72).

**Actions:** GitHub Free includes $12 of compute a month for private repos. A standard Linux runner costs $0.005 a minute on arm64 and $0.006 on x64, and each job is rounded up to the whole minute. Estimates, to be replaced by measured times after the first runs:

| Job | Billed minutes (estimate) | Runs a month | Minutes a month |
|---|---|---|---|
| daily: checkouts, `uv sync --locked`, Node and `npm ci`, gitleaks build, fetch, load (1.6 s locally), refresh (about 2 min locally), save, build and deploy, prune | 8 | 31 | 248 |
| odds: checkouts, `uv sync`, one snapshot, save | 2 | 124 | 248 |
| **Total** | | | **about 500 (about $2.50 of the $12)** |

**Odds credits:** 500 a month on the Starter plan, reset on the 1st. A snapshot costs 2 (`us,eu`, h2h; the log shows "last call cost 2"), so 4 a day × 2 × 31 = 248 at most. The refusal below 50 remaining stays. Dry runs never call the API.

## 6. Portability

The runner is `ubuntu-24.04-arm`, the laptop's architecture. The current GitHub docs list it for private repos on the included allowance; no changelog announcement confirms it yet. If the label is refused, the private repo's variable `UFC_RUNNER=ubuntu-24.04` switches to x86_64. Either way, the gate below must pass on the runner actually used before going live.

`inputs_sha256` hashes the model inputs at full float precision, so a last-bit difference on the runner would supersede every current prediction on the first cloud refresh. **`uv run python -m ufc.predict verify`** (read-only) checks every current prediction of a scheduled event made by the approved model:
1. **Inputs:** rebuilt from the database at the event date, they must give exactly the stored `inputs_sha256` (with the stored limited-data reasons).
2. **Probability:** the stored inputs scored by the approved model must be within **1e-9** of the stored probability.

It exits non-zero on any failure, or when it has nothing to check. Run on the laptop on 2026-12-15: 45 of 45 predictions bit-identical, largest probability difference 0, PASS. It is valid only while the database is the one those predictions were made from, so it runs right after migration (section 10, step 7). **If it fails on the runner: stop and report. Do not change the input hash or re-predict to work around it.**

## 7. Failure visibility

- **Email:** GitHub emails the person who last edited a scheduled workflow when its run fails (see section 10 for the setting).
- **Issue:** on failure (not in dry runs, not for `verify`), one open issue per task, labeled `pipeline-failure-daily` or `pipeline-failure-odds`, gets a comment (or is opened). It holds the task, the time, the run link, and `data/logs/LAST_FAILURE.txt` (the failed step and its last 20 lines), redacted. The task's next full success closes it.
- **A failed refresh never deploys:**
  1. `daily_pipeline.sh` stops at the first non-zero step; prune and deploy come after the save.
  2. A refresh that stops (`STOPPED`) exits 1: `RefreshResult.ok` is false. The old script also grepped for `STOPPED`; D81 said that path exited 0, but it does not, and a test now pins the exit code, so the grep was removed.
  3. Deploy runs only after `state-save`, which runs the check first, and it refuses unsaved `publish/` files.
- **Tests:** the check on synthetic databases and git checkouts (`test_deploy_state.py`). The script run with a stub `uv` that fails at each step in turn: no deploy, no prune, a `LAST_FAILURE.txt` (`test_daily_pipeline.py`). The workflow properties: one queue, no `continue-on-error`, the daily job going through the script (`test_workflows.py`).
- **Dry run:** `dry_run: true` (the default for manual runs) does fetch, load, refresh, `state-check` and `deploy pages --dry-run` on the runner's copy. It takes no odds snapshot, uploads, pushes and prunes nothing, and opens no issue.

## 8. The laptop afterwards, and rollback

- **Look at the state:** `uv run python -m ufc.deploy state-pull` (fast-forward `git pull` of `data/`, then the database `db.json` names; a different local `ufc.db` is moved to `data/backups/`, never overwritten). Then every read-only command works: `show`, `matchup`, `verify`, `odds match`, `odds explore`, `npm run dev`.
- **Overrides and result confirmations** live in the code repo: push them to `main`, and the next cloud run uses them.
- **Approve a model or add a refit:** `state-pull`, change `models/`, then `git -C data add models && git -C data commit -m "..." && git -C data push`, while no run is active (Actions tab). If the push is rejected because a run pushed first: `git -C data pull --rebase`, then push again.
- **Never run refresh, odds snapshot or deploy on the laptop while `PIPELINE_LIVE` is `true`.**

**Rollback to local:** set `PIPELINE_LIVE` to `false`; run `uv run python -m ufc.deploy state-pull`; recreate the laptop deploy key if it was revoked (`docs/SCHEDULING.md`); change the Windows task's arguments to `-d Ubuntu -e env UFC_STATE=1 bash /home/rusteen/ufc-fight-predictor/scripts/daily_pipeline.sh` and enable it, and enable the odds snapshot task. With `UFC_STATE=1` the laptop saves to the state repo after each run (it needs `gh auth login` and `gh auth setup-git`), so the cloud can take over again later. **Back to the cloud:** disable both Windows tasks, make sure `git -C data status` is clean, then set `PIPELINE_LIVE` to `true`.

## 9. Costs and risks

**What could ever bill you:**
- *GitHub Actions:* with no payment method on file, usage is blocked once the included $12 is used up; nothing is billed. With one on file, the $0 budget in section 10 is what stops it. Only standard runners are used.
- *Git LFS:* not used. *Releases and repo storage:* no charge in GitHub's current docs.
- *The Odds API:* the free Starter plan has no card attached; only upgrading the plan could bill.
- *AWS:* nothing.

**Risks:**
- Cron is best effort: late or skipped runs, mostly a problem for odds snapshots near a card.
- `ubuntu-24.04-arm` for private repos is documented but not announced; the fallback depends on `verify` passing on x86_64.
- Wikipedia or GitHub may refuse requests from shared cloud IPs. A refresh then fails, nothing is saved or deployed, and an issue is opened.
- Callers use `@main`: a push to the public `main` changes the production pipeline at the next run.
- A leaked deploy key can push to the public repo (revocable; the ruleset keeps it off `main`).
- Whoever controls your GitHub account controls the code, the state and the site: use two-factor authentication.
- Backup assets: retention keeps about 30 daily, 48 weekly and then one monthly copy, roughly 100 files of 5 to 25 MB once the rule settles (estimate).
- Raw odds sit in a private GitHub repo rather than on the laptop. That is storage, not publication; the deploy's safety check still keeps them off the site.

## 10. Setup by hand, in order

Nothing below has been done; each step is yours. `OWNER` is your GitHub user name. The private repo is called `ufc-state` here; another name works if every command uses it.

1. **Billing.**
   - Payment method: open https://github.com/settings/billing (avatar → Settings → **Billing and licensing**) and look at **Payment information**. If no card or PayPal account is listed, GitHub cannot bill you, and Actions stops when the included $12 is used up.
   - Budget, either way: on the same page open **Budgets and alerts** → **New budget**. Budget type: **Product-level budget**; product: **Actions**; scope: your account; amount: **0**. If **Stop usage when budget limit is reached** is shown, tick it (GitHub's docs say user-level budgets always stop at the limit). Click **Create budget**.
   - Under **Budgets and alerts**, also turn on **Included usage alerts** (email at 90% and 100% of the included amount).
   - GitHub's docs do not say whether 0 is accepted or how a $0 budget interacts with the included $12. If the form refuses 0, or runs are blocked before the $12 is used, tell me before going further.
2. **Notifications:** https://github.com/settings/notifications → **System** → **Actions**: email on, **Only notify for failed workflows**.
3. **Review and push this branch** to the public repo's `main`. The callers run `pipeline.yml@main`, so it must be there first.
4. **Pause the laptop:** Task Scheduler → right-click **UFC daily pipeline** → **Disable**; the same for the odds snapshot task. Then check that no run holds the lock: `flock -n data/logs/ufc.lock true && echo free`.
5. **Back up `data/` outside the repo** and keep it for 30 days after go-live: `tar czf ~/ufc-data-premigration.tgz -C ~/ufc-fight-predictor data`
6. **Create the private repo and upload the state once** (from `~/ufc-fight-predictor`):
   ```bash
   gh repo create ufc-state --private --description "UFC predictor pipeline state (private)"
   cd data
   cp ../scripts/state_repo/gitignore .gitignore
   mkdir -p .github/workflows && cp ../scripts/state_repo/workflows/*.yml .github/workflows/
   git init -b main
   git add -A
   git status --short | cut -c4- | cut -d/ -f1 | sort -u   # expect: .github .gitignore models odds publish reports
   git commit -m "Initial state from the laptop"
   gh auth setup-git
   git remote add origin https://github.com/OWNER/ufc-state.git
   git push -u origin main    # if refused for the workflow files: gh auth refresh -s workflow, then push again
   cd ..
   uv run python -m ufc.deploy state-save   # uploads ufc.db to release db-YYYY-MM, commits db.json
   cat data/db.json
   ```
7. **Verify locally, right away** (before any run touches the database): `uv run python -m ufc.predict verify` must print `PASS`.
8. **Credentials on GitHub:**
   - New deploy key for the cloud: `ssh-keygen -t ed25519 -N "" -C "ufc cloud gh-pages" -f ~/ufc_cloud_deploy`. Public repo → **Settings** → **Deploy keys** → **Add deploy key**: title `cloud pipeline (gh-pages)`, paste `~/ufc_cloud_deploy.pub`, tick **Allow write access**.
   - Secrets in the private repo, without printing them:
     ```bash
     gh secret set PAGES_DEPLOY_KEY -R OWNER/ufc-state < ~/ufc_cloud_deploy
     grep '^ODDS_API_KEY=' .env | cut -d= -f2- | gh secret set ODDS_API_KEY -R OWNER/ufc-state
     shred -u ~/ufc_cloud_deploy ~/ufc_cloud_deploy.pub   # GitHub holds the only copy now
     ```
   - Variable: `gh variable set PIPELINE_LIVE -R OWNER/ufc-state --body false`
   - Ruleset on the public repo: **Settings** → **Rules** → **Rulesets** → **New ruleset** → **New branch ruleset**. Name `protect main`, enforcement **Active**, target **Include default branch**, rules **Restrict deletions**, **Block force pushes**, **Require a pull request before merging** (0 approvals). Under **Bypass list** add **Repository admin**, so your own pushes to `main` still work. Do not add deploy keys to the bypass list.
   - Private repo → **Settings** → **Actions** → **General**: Actions permissions **Allow all actions and reusable workflows** (the default).
9. **Verify on the runner:** private repo → **Actions** → **verify** → **Run workflow**. The log shows `aarch64` and must end with `PASS`. If the job stays "Waiting for a runner" for more than 10 minutes, cancel it, run `gh variable set UFC_RUNNER -R OWNER/ufc-state --body ubuntu-24.04`, and run it again (it then shows `x86_64`). **If it prints FAIL, stop here and tell me.**
10. **Dry runs:** **Actions** → **daily** → **Run workflow** with **dry_run** ticked. The log should show fetch, load, refresh, `state check passed`, and the deploy's "files passed every check". Then the same for **odds** (it reports that no snapshot was taken).
11. **Go live:** **Actions** → **daily** → **Run workflow** with **dry_run** unticked, and watch it. Check: a new commit in `ufc-state`, a new asset in its release, the site updated after about ten minutes, no open issue. Then `gh variable set PIPELINE_LIVE -R OWNER/ufc-state --body true`. The next odds run is at the next :41 of 00, 06, 12 or 18 UTC.
12. **After two weeks of clean runs:** delete the laptop's deploy key (public repo → **Settings** → **Deploy keys**) and `~/.ssh/ufc_deploy`. A rollback recreates it (`docs/SCHEDULING.md`). Keep the Windows tasks disabled.
