# Cloud pipeline: design (proposal, not implemented)

Goal: run the routine pipeline (ingest fetch and load, predict refresh, deploy pages, odds snapshots) on scheduled GitHub Actions, so no personal machine has to be on. This file is the design for review. Nothing in it is built yet. Once approved, it becomes a DECISIONS entry and the implementation follows it exactly.

Measured on 2026-12-15, on the laptop's `data/`, unless marked as an estimate.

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
| `external/greco_history/` | 3 MB | never (only `scripts/profile_history.py`) | no | Laptop only; old upstream commits can be re-fetched |
| `cache/wikipedia/` (18 files) | 2.9 MB | refresh | refresh, one-hour cache | Reproducible; not kept |
| `features/` | 7.0 MB | `models train` only | no | Reproducible; not kept |
| `logs/` | 8 KB | the local scripts | no | Replaced by Actions run logs |

Inside `ufc.db` (rows; bytes from `dbstat`):

| Table | Rows | Kind |
|---|---|---|
| `predictions` | 181 (98 superseded), 4.0 MB | **Irreplaceable**: the live record (D53, D67). It grew 3.7 MB of JSON in 27 days, so roughly 4 MB a month (estimate) |
| `refresh_log` | 72 | **Irreplaceable** (append-only history) |
| `upcoming_events`, `upcoming_bouts`, `provisional_fighters`, `attribute_backfill`, `wikipedia_results` | 12, 89, 8, 21, 14 | **Irreplaceable**: what Wikipedia said at the time; predictions reference these rows |
| `events`, `fighters`, `bouts`, `bout_round_stats`, `bout_fighter_stats`, `source_files`, `ingest_issues` | 801, 4,630, 9,047, 42,474, 18,048, 6, 78 | Reproducible from the upstream snapshot (`ingest load`) |

Because one file holds both kinds, the whole database is treated as irreplaceable.

## 2. Where state lives

The state can never go in the public repo (raw odds prices cannot be published under The Odds API's terms, and the dataset's license is unclear). The options:

**(a) A private repo, committing everything, the database included, on each run.**
- One measured quiet day (a reload with a new upstream timestamp and no new fights) changed 7.3 million of the database's 16.1 million bytes: `last_seen_at` is rewritten on every row. Git still stored that version as a **175 KB delta**, after `git gc --aggressive`. Fight days add new pages, so growth would be larger but similar in scale.
- GitHub's own repacking is outside our control. If a version is stored without a delta, each day costs the full 5.4 MB compressed: **about 2 GB a year** (estimate), past GitHub's "ideally under 1 GB" guidance.
- **Hard limit:** GitHub rejects files over 100 MB and warns above 50 MB. At about 4 MB a month (estimate) the raw file would reach 50 MB around mid-2027 and 100 MB around 2028. Committing it gzipped avoids the limit but defeats delta compression (back to 5.4 MB a day).
- Old versions can be pruned only by rewriting history and force-pushing a repo that holds the live record.

**(b) A private repo for the small files, and the database as a GitHub Release asset in that repo.** *(recommended)*
- The repo holds `models/`, `reports/`, `odds/raw/`, `publish/` and a pointer file `db.json` (asset name, SHA-256 of the gzipped and the raw file, size, run link). Initial size about 7 MB compressed; growth an estimated few MB a month (odds snapshots gzip to 3 KB each, and the public files are mostly unchanged from day to day).
- Each run that writes the database uploads a **new, never-overwritten** asset, `ufc-<UTC timestamp>.db.gz`, to a release named for the month (`db-2026-12`), then commits the new `db.json`. Every earlier asset stays: that is the dated backup. The commit of `db.json` is the switch, so an upload followed by a failed commit leaves an unused asset and the old state, never a half state.
- Limits (GitHub docs): each asset under 2 GiB, up to 1,000 assets per release (one release a month keeps this far away), and no limit on total release size or bandwidth. Private-repo releases are visible only to people with access to the repo.
- Storage: about 5 to 25 MB a day as the file grows, so 2 to 9 GB a year if nothing is ever deleted (estimate). No pruning is built now. Old assets can be deleted later by hand with one `gh` command, without touching history.

**(c) Other free options considered.**
- *Actions cache:* entries unused for 7 days are evicted. Not durable.
- *Actions artifacts:* 500 MB of storage on Free and at most 90 days of retention. Not durable.
- *Git LFS:* 10 GiB of storage and 10 GiB of bandwidth a month on Free. LFS keeps each version whole (16 MB raw a day, about 6 GB a year), so it would reach the cap in about 18 months, and above the cap it can bill if a payment method is on file.
- *Object storage (Cloudflare R2, Backblaze B2, S3):* another account, usually a card on file, and AWS needs approval (hard rule 4). Not worth it for one file.

**Recommendation: (b).** It costs one `gh release upload` and one download per run, keeps the repo small, makes every database version an immutable dated backup, and lets old backups be removed without rewriting history. (a) is simpler today but runs into the 100 MB file limit.

**Where the workflows run.** The scheduled workflows live in the **private** repo, so their logs, failure issues and secrets stay private. Their logic lives in this repo as a reusable workflow (`.github/workflows/pipeline.yml`, `on: workflow_call`), so it is versioned, reviewed and tested with the code. The private repo holds two short caller files with the cron schedules. Running in the public repo instead would make every run log public, and GitHub turns off a public repo's schedules after 60 days without activity.

**Layout on the runner and the laptop:** `data/` *is* the checkout of the state repo. Its own `.gitignore` excludes `ufc.db`, `external/`, `cache/`, `features/`, `logs/` and `backups/`. Every command keeps its default paths.

## 3. Integrity

**One writer at a time.** Both caller workflows set `concurrency: {group: ufc-state, cancel-in-progress: false}`, so their runs queue instead of overlapping. GitHub keeps one running and at most one pending run per group: a third run that arrives while one is pending replaces it. That can drop a queued odds snapshot; it never runs two at once. The state push is fast-forward only, never forced. If anything else pushed in the meantime (for example the laptop), the push is rejected and the run fails without losing anything.

**A dated backup before every write.** The pipeline script copies `ufc.db` to `data/backups/ufc-<UTC timestamp>.db` before the first step that writes it. In the cloud, the database the run starts from is also an immutable release asset, and the script checks its SHA-256 against `db.json` before using it. A mismatch stops the run.

**The check before saving state** (`uv run python -m ufc.deploy state-check`, new). It compares the backup with the new database, and the state checkout with its last commit. Any failure means nothing is uploaded, committed or deployed:

1. **Schema:** `PRAGMA integrity_check` returns `ok`; every table and column of `src/ufc/db/schema.sql` is present, and none appeared or disappeared during the run.
2. **Predictions:** every row in the backup is in the new database with every column identical. One exception, required by D53: `superseded_at` and `superseded_reason` may go from NULL to a value. They may never change once set.
3. **Row counts:** no table loses rows, with these exemptions, each printed when it applies: `ingest_issues` and `source_files` (the report of the last load, replaced whole by design), `bout_round_stats` and `bout_fighter_stats` (replaced per bout when upstream corrects a bout), and `wikipedia_results` (re-read per event, D77). **This list needs your confirmation.**
4. **Files** (the state checkout against its last commit): under `publish/archive/` and `odds/raw/`, files may be added but never changed, deleted or renamed. `models/` and `reports/` may not change at all in a scheduled run (`approved.json` is the user's). The only other files a run may change are `db.json` and `publish/public/`.
5. **Deploy only from saved state:** if `data/` is a git checkout, `deploy pages` refuses to run while `publish/` has uncommitted changes. The site therefore never shows predictions or archive files that are not already in the state repo. Without this, a later deploy would drop public archive files that were never saved.

**Order of a daily run:** load state → backup → fetch → load → refresh → state-check → save (upload the database, commit, push) → deploy. Deploying last means a failed save can never leave the site ahead of the record. A failed deploy is fixed by the next run.

## 4. Secrets and auth

| Credential | Where | Scope | Used by |
|---|---|---|---|
| `GITHUB_TOKEN` (automatic) | private repo, `permissions: contents: write, issues: write` | that repo only, expires when the job ends | reading and writing the state repo and its releases, the failure issue, and `ingest fetch`'s one `api.github.com` call |
| `PAGES_DEPLOY_KEY` (secret) | a **new** deploy key with write access on the public repo; its private half is a secret in the private repo | the public repo only | the push of `gh-pages`, through `GIT_SSH_COMMAND`, given only to the deploy step |
| `ODDS_API_KEY` (secret) | private repo | The Odds API | the odds snapshot step, and the deploy step's "key not in any file" check |

- No personal access token is needed. A fine-grained PAT would also work, but it is tied to your account, expires and must be rotated, and has no narrower scope than a deploy key.
- The deploy key can push any branch, not just `gh-pages`. Add a ruleset on the public repo's `main` that requires pull requests (rulesets are free on public repos, and deploy keys cannot bypass them). The laptop's `~/.ssh/ufc_deploy` stays separate, so revoking one key never breaks the other.
- The code repo is checked out with `persist-credentials: false`. Secrets go to individual steps as `env`, never to the whole job. GitHub masks secret values in logs. The odds code already never prints the key (`redact`). The failure-issue text is passed through the same redaction, because masking applies to logs only, not to text we post.
- `ingest fetch` makes its one `api.github.com` call with `GITHUB_TOKEN` when the variable is set (a one-line change). Unauthenticated calls from shared runner IPs hit the 60-requests-an-hour limit.
- `UFC_WIKI_CONTACT` is not set in the cloud, so the default (the repo URL) applies.

## 5. Schedules and free-tier math

| Workflow | Cron (UTC) | Why |
|---|---|---|
| daily | `17 19 * * *` | upstream commits land around 18:00 UTC; minute 17 avoids GitHub's busy top of the hour |
| odds | `41 0,6,12,18 * * *` | every 6 hours; the 18:41 run ends before the 19:17 daily |

GitHub cron is best effort: runs can start late, and under heavy load some are skipped. A skipped odds run near a card can leave a bout without a closing line (`stale_snapshot`, D72). Both workflows also allow a manual run (`workflow_dispatch`).

**Actions (GitHub docs).** GitHub Free includes $12 of compute a month for private repos. A standard Linux runner costs $0.006 a minute on x64 and $0.005 on arm64, and each job is rounded up to the whole minute. That is 2,000 x64 minutes or 2,400 arm64 minutes.

| Job | Estimated billed minutes | Runs a month | Minutes a month |
|---|---|---|---|
| daily: setup (checkouts, `uv sync --locked` with cache, Node and `npm ci`, gitleaks), fetch, load (1.6 s locally), refresh (about 2 min locally, from `refresh_log`), check, save, build and deploy | 8 | 31 | 248 |
| odds: checkout, `uv sync`, one snapshot, save | 2 | 124 | 248 |
| **Total** | | | **about 500 (about $2.50 of the $12), estimate** |

Even at three times the estimate, it stays under the allowance. The first real runs replace these estimates with measured times.

**Odds credits.** The Starter plan has 500 credits a month, reset on the 1st. A snapshot costs 2 (`us,eu`, h2h; the log shows "last call cost 2"). So 4 a day × 2 × 31 = **248 credits a month at most**, leaving about 250 for manual snapshots. The existing refusal below 50 remaining stays. Dry runs never call the API.

## 6. Portability

The current docs list a standard **arm64** runner, `ubuntu-24.04-arm`, for private repos on the included allowance. The plan uses it, so the runner has the same architecture as the laptop. It is still a different CPU, so the check below runs anyway. If the label is refused, the fallback is `ubuntu-24.04` (x86_64), and the same check decides.

What must match, and why it matters: a prediction's `inputs_sha256` hashes the model inputs at full float precision (`predict.py`). If any input differs in its last bit on the runner, the first cloud refresh supersedes **every** current prediction with "inputs changed". The numbers would hardly move, but the record would be churned and the archive would fill with new snapshots.

**The check** (`uv run python -m ufc.predict verify`, new, read-only like `show`, D60). For every current prediction of a scheduled event:
1. **Inputs:** rebuild the model inputs from the database at the event date and compare them with the stored `model_inputs`. They must be **bit-identical**: the digest, computed with the stored limited-data reasons, must equal `inputs_sha256`.
2. **Probability:** score the stored inputs with the approved model. |p − stored p| ≤ **1e-9**. The site shows one decimal of a percent, but agreement this tight is expected from the same library versions (pinned by `uv.lock`, installed with `--locked`) and shows that nothing else differs.
3. It reports the counts and the largest difference, and exits non-zero on any failure.

**When:** first on the laptop against the migrated state (it must pass 100%, which proves the check itself is sound), then on the runner through a manual `verify` workflow before the first scheduled run, and again whenever the runner image, `uv.lock` or the approved model changes. It is valid only while the database matches the one the predictions were made from, which is why it runs right after migration. **If the inputs check fails, do not cut over.** The options then (round the inputs before hashing, accept a one-time supersede wave, or stay local) would be a separate decision.

## 7. Failure visibility

- **Email:** GitHub emails the person who last edited a scheduled workflow's cron when its run fails. Check Settings → Notifications → Actions → "Only notify for failed workflows" with email on.
- **Issue:** a final step with `if: failure()` opens one issue in the private repo, labeled `pipeline-failure`, or comments on it if it is already open. It holds the workflow, the failed step, the exit code, the UTC time, the run link, and the last 20 lines of that step's output after redaction (the existing `LAST_FAILURE.txt` content). The next fully successful run comments and closes it.
- **A failed refresh never deploys,** by three independent layers:
  1. The pipeline script stops at the first non-zero step, as `daily_pipeline.sh` does now.
  2. `predict refresh` exits non-zero when it prints `STOPPED`. Today that path exits 0, and the script greps for it. Fixing the cause in `ufc.predict.__main__` also protects the laptop.
  3. Deploy runs only after the state check and the save succeed (section 3), and refuses unsaved `publish/` files.
- **Tests (phase 2):** the state check is tested on synthetic databases: an edited prediction, a deleted prediction, a superseded one (allowed), a row-count drop, a changed archive file, and a schema change. The pipeline script is run with stub `uv`, `gh` and `git` commands on `PATH` that fail at each step in turn, or print `STOPPED`, and the test asserts that deploy was never invoked and nothing was saved.
- **Dry run:** `workflow_dispatch` with `dry_run: true` (the default for manual runs) does everything on the runner's copy: fetch, load, refresh, state-check, then `deploy pages --dry-run`. It takes no odds snapshot, uploads nothing, pushes nothing and opens no issue.

**One pipeline script for both hosts:** `scripts/daily_pipeline.sh` gains the backup, state-check and save steps (save only when `UFC_STATE_SAVE=1`), honors `DRY_RUN=1`, and shows the Windows toast only where `powershell.exe` exists. The cloud and the laptop then run the same steps in the same order.

## 8. Migration

1. **Pause the laptop:** disable both Windows tasks ("UFC daily pipeline" and the odds snapshot). Make sure no run is active (`data/logs/ufc.lock` is free).
2. **Back up locally:** `sqlite3 data/ufc.db ".backup ..."` and a tarball of `data/`, both outside the repo. Keep them until the cloud has run cleanly for 30 days.
3. **Create the private repo** (empty), then turn `data/` into its checkout: `git -C data init -b main`, add the state `.gitignore`, then one save run of the script with `--initial`. It creates the month's release, uploads the database, writes `db.json`, commits and pushes. Everything is uploaded once, from the laptop.
4. **Credentials:** create the new deploy key, add `PAGES_DEPLOY_KEY` and `ODDS_API_KEY` as secrets, add the ruleset on the public `main`, and check the billing budget (section 9).
5. **Callers:** commit the two caller workflows to the private repo with `workflow_dispatch` only, no cron yet.
6. **Verify:** `ufc.predict verify` on the laptop (100%), then the `verify` workflow on the runner.
7. **Dry runs:** dispatch daily and odds with `dry_run: true` and read the logs.
8. **Go live:** add the cron lines. Watch the first scheduled daily and odds runs. Revoke the laptop's deploy key after two weeks of clean runs (it is recreated if you roll back).

**The laptop afterwards:** `scripts/state_pull.sh` (`git -C data pull --ff-only`, then download the database that `db.json` names; any local `ufc.db` is moved to `data/backups/` first, never overwritten). After that, every read-only command works: `show`, `matchup`, `odds match`, `odds explore`, `npm run dev`. Overrides and result confirmations live in the code repo: push them to `main`, and the next cloud run uses them. To approve a model or add a refit: pull, change `models/`, commit and push to the state repo while no run is active. A race makes that run fail safely (fast-forward only). Never run refresh, odds snapshot or deploy locally while the cloud schedule is on.

**Rollback to local:** disable both workflows in the private repo (Actions → workflow → Disable), run `scripts/state_pull.sh`, recreate the laptop deploy key if it was revoked, and re-enable the Windows tasks. To return to the cloud later, run the save step once from the laptop (it needs your own push access to the private repo), disable the tasks, then enable the workflows.

## 9. Costs and risks

**What could ever bill you:**
- *GitHub Actions:* with **no payment method** on file, usage is blocked once the $12 is used up. Nothing is billed; runs simply stop until the 1st. **If a payment method is on file**, check Settings → Billing → Budgets: Actions needs a $0 budget with "stop usage" on. Only standard runners are used; larger runners are not available on Free.
- *Git LFS:* not used.
- *Releases and repo storage:* no charge on GitHub's current docs.
- *The Odds API:* the free Starter plan has no card attached, so it cannot bill. Upgrading the plan is the only way it could.
- *AWS:* nothing is used.

**Risks:**
- Cron is best effort: late or skipped runs, mostly a problem for odds snapshots near a card.
- `ubuntu-24.04-arm` for private repos is not confirmed by a changelog, only by the docs' runner table. The x86_64 fallback depends on the verify check.
- Wikipedia or GitHub can refuse requests from shared cloud IPs. A refresh then fails: nothing is saved or deployed, and an issue is opened.
- Pushes to the public `main` change the production pipeline at the next run, because callers use `@main`, as the laptop uses its working tree today.
- The deploy key, if leaked, can push to the public repo. It is revocable, and the `main` ruleset limits it to other branches.
- Anyone who controls your GitHub account controls the code, the state and the site. Use two-factor authentication.
- Backup assets accumulate (about 2 to 9 GB a year, estimate) until pruned by hand.
- Raw odds now sit in a private GitHub repo rather than on the laptop. That is storage, not publication. The deploy's safety check still keeps them off the site.
