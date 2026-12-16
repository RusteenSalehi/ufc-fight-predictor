# CLAUDE.md

Instructions for Claude Code working in this repository. Read this file and everything in `docs/` before starting any task.

## What this project is

A public web app that predicts upcoming UFC fights with a machine learning model, explains each prediction, tracks the model's real track record, and includes a grounded AI analyst. It is a portfolio project. Credibility matters more than flash.

Key documents:
- `docs/SPEC.md`: what V1 includes and what is deferred
- `docs/ARCHITECTURE.md`: data flow, schema, storage, AWS design, cost limits
- `docs/ML_REQUIREMENTS.md`: leakage rules, features, evaluation protocol (non-negotiable)
- `docs/DECISIONS.md`: log of design decisions; append to it (see below)
- `docs/ROADMAP.md`: milestones and their order
- `docs/MODEL_REPORT.md`: selection, ablation, test-period and backtest results (generated block; see below)

## Environment

- WSL2 Ubuntu on an ARM64 (aarch64) laptop. The repo lives in the Linux home directory. Never move work to `/mnt/c`.
- Python 3.12, managed by `uv`. Run everything through `uv run` (for example `uv run pytest`, `uv run python -m ufc.ingest load`).
- Add dependencies with `uv add` and state why in your summary. Check aarch64 Linux support before adding anything with compiled code.

## Data sources

- **Completed fights:** the Greco1899/scrape_ufc_stats CSV snapshot, pinned to an upstream commit and downloaded into `data/external/greco/` by `uv run python -m ufc.ingest fetch`. `uv run python -m ufc.ingest load` validates it and loads `data/ufc.db`. Everything in `src/ufc/ingest/` exists to serve this (DECISIONS D13 to D22).
- **Upcoming cards (planned, M5):** English Wikipedia through the MediaWiki API (DECISIONS D16). Treat what it returns as untrusted input.
- **Completed-event results fallback (D77):** upstream stopped updating after 2026-11-22. The refresh reads results of events the dataset lacks from their Wikipedia pages into `wikipedia_results`, used only to score live predictions and settle the betting record. Never read them in features, training or `bouts`. A disagreement with upstream is settled only by the user, in `src/ufc/publish/result_confirmations.csv`.
- **ufcstats.com is never requested.** UFCStats URLs inside the dataset are parsed for their IDs only.

## Repository layout

```
src/ufc/
  ingest/     snapshot download, parsing, name-to-ID resolution, validation gate, CLI
  db/         schema.sql and idempotent loaders (SQLite)
  features/   as-of feature computation, Elo, opponent adjustment, matchup features
  models/     splits with a test-period lock, baselines, XGBoost and LightGBM, calibration,
              selection, evaluation, walk-forward backtest, model registry, report, CLI
  predict/    Wikipedia client and card parsing, fighter resolution, card changes,
              staleness, attribute backfill, predictions, card checks, CLI (M5)
  publish/    artifact schemas, bout pages, upcoming and performance JSON, the
              validation gate, the prediction archive, live scoring (M6)
  deploy/     GitHub Pages deploy: build, assemble, safety check, push gh-pages (D80);
              the state repo's check, save, load and retention (D82)
  odds/       forward odds capture from The Odds API (raw snapshots), matching to our bouts,
              the closing line and the pre-registered betting record (D62, D72, D73)
  analyst/    AI analyst backend (later)
scripts/      one-off and operational scripts (fixture generator, reports, the daily
              pipeline); state_repo/ holds the private state repo's .gitignore and callers
.github/      workflows/pipeline.yml: the reusable cloud pipeline (D82)
tests/        pytest; synthetic dataset fixtures in tests/fixtures/greco/, saved
              Wikipedia API responses in tests/fixtures/wikipedia/
web/          static frontend (M7): React + TypeScript + Vite, Tailwind, React Router, Recharts,
              Vitest; schema/ holds the exported JSON Schema, src/types/ the generated types
infra/        AWS CDK app in Python (later)
data/         gitignored here; the checkout of the private state repo (D82). Also holds the
              local-only external/greco snapshot, ufc.db, features/, backups/
```

Do not create `infra/` or `analyst/` until the roadmap reaches them.

## Models

- `uv run python -m ufc.models train` selects on validation and saves a candidate under `data/models/`. It also rewrites `data/features/` with the feature table it chose.
- `uv run python -m ufc.models evaluate` is the only command that scores a candidate on test-period rows. Each run is recorded in `data/models/test_evaluations.jsonl`. Do not run it to compare ideas; change something, select on validation, and evaluate a finalized candidate once.
- `uv run python -m ufc.models.diagnostics` is analysis only (DECISIONS D45). It also reads test-period rows, records each run in `data/models/test_diagnostics.jsonl`, and writes `data/reports/diagnostics/`. Nothing it reports may be used to change a selection decision.
- `uv run python -m ufc.models.revision run` and `... calibration-window` are the M4.5 model-revision analysis (DECISIONS D54 to D57): variants compared on validation, the walk-forward backtest, and the 2025-2026 folds as a secondary, already-seen check logged in `test_diagnostics.jsonl`. Analysis only; it saves no model.
- `uv run python -m ufc.models.revision_m46 transform`, `... run` and `... ablation` are the M4.6 analysis of expected-outcome features (DECISIONS D63): the performance model's sanity checks and example bouts, family 16 against the M4.5 recipe under the pre-registered D63 rule, and the per-family ablation with family 16. Records in `data/reports/m46/`. Analysis only; it saves no model. `transform` and `run` read test-period bouts and are logged in `test_diagnostics.jsonl`.
- `uv run python -m ufc.models.revision_m47 run` and `... ablation` are the M4.7 analysis of individual decline (family 17, `decline`, DECISIONS D84): family 17 against the M4.5 recipe under the pre-registered D84 rule (including calibration on fighters aged 32+), the M4.5 slices, and the per-family ablation with family 17. Records in `data/reports/m47/`. Analysis only; it saves no model. `run` reads the 2025-2026 folds and is logged in `test_diagnostics.jsonl`.
- `uv run python -m ufc.models.debut` is analysis only: calibration on bouts with exactly one debutant, from the saved M4.5-recipe predictions in `data/reports/m46/`, written to `data/reports/debut/debut.json`. It reads the 2025-2026 folds and is logged in `test_diagnostics.jsonl`.
- Candidate feature columns outside `FEATURES` (`CANDIDATE_NAMES` in `features/matchup.py`, DECISIONS D55; family 14, `schedule`; family 16, `performance`, D63; family 17, `decline`, D84) are read by a model only if its feature list names them. Family 15 (`age_shape`) was adopted in D58. Adding a family to the model is a recipe change, not a side effect of a build.
- `uv run python -m ufc.models train --recipe-of VERSION` saves a candidate with VERSION's recipe and the current feature families, nothing re-tuned (DECISIONS D58). The M4.5 candidate and its refit keep their records in `data/reports/m45/` (pass `--reports data/reports/m45` to `evaluate` and `refit` for them); `data/reports/eval/` holds the M4 candidate's records, which the generated block of `docs/MODEL_REPORT.md` is built from.
- `uv run python -m ufc.models refit` fits the candidate's recipe on every completed bout and saves a new version whose manifest has a `lineage` entry (DECISIONS D47). A refit has no held-out test; `evaluate` refuses it. Its only out-of-sample evidence is live predictions. The Platt slope uses the rolling 2023-onward window by default (D58); `--calibration-window recent` is the D47 window. The refit record compares the new refit with the approved model when there is one.
- `uv run python -m ufc.models report` rewrites the generated block of `docs/MODEL_REPORT.md`. Numbers in that file's hand-written part must come from the block.
- `data/models/approved.json` is edited by the user only. No code and no session writes it.
- `uv run python -m ufc.odds snapshot` makes one The Odds API call (about 2 credits) and stores the raw response in `data/odds/raw/` (gitignored). The key is `ODDS_API_KEY` in `.env`; never print or log it. It refuses below 50 remaining credits. The betting evaluation is pre-registered in `docs/ML_REQUIREMENTS.md` (D62) and must not be changed after odds results are seen.
- `uv run python -m ufc.odds match` is read-only: how the stored snapshots match our bouts, partial matches that need an override in `src/ufc/odds/odds_overrides.csv` (with evidence, never fuzzy matching), and each card's closing-line status. The refresh reads the snapshots itself (`--odds`) for the bout pages' market fields and the model-vs-market record; public files carry derived values only, never raw prices (D73).
- `uv run python -m ufc.odds explore --event-date D [--book KEY]` is read-only and exploratory (D74): one card against one book's early line, every line labeled as not part of the official record. It writes nothing and never picks a best price across books.
- `uv run python -m ufc.predict show` and `... matchup "A" "B"` are read-only (DECISIONS D60): they open the database read-only and never write `predictions` or `data/publish/`. `matchup` output is hypothetical and is never stored.
- `uv run python -m ufc.predict refresh` reads upcoming cards from Wikipedia and predicts with the model `approved.json` names (DECISIONS D48 to D53). Without an approved model it stores cards but predicts and publishes nothing. It then publishes `data/publish/public/` (bout pages, `upcoming.json`, `performance.json` with the live record) and archive snapshots, all validated first or none written (D65 to D67). Files under `data/publish/archive/` are evidence for the live record: never edit, move or delete them. Backtest numbers in `performance.json` are copied from the evaluation record in `data/reports/` (`--reports` to point elsewhere). When it reports provisional fighters or unresolved bouts, check them; a fix is an override with evidence in `src/ufc/predict/wikipedia_overrides.csv`, never fuzzy matching.

## Frontend

- Node 24 LTS through nvm; run npm from `web/`. `npm run dev` serves the site at http://localhost:5173 and `data/publish/public/` at `/data/` (nothing is copied into `web/`). `npm run check` runs the type check, lint, Vitest and the type-drift check; run it, and `uv run pytest`, before reporting frontend work as done.
- The site reads only the published JSON. It never computes or adjusts a probability; the one conversion it does (fair moneyline on the home page) uses the publisher's formula and is pinned by a test (D69).
- Types in `web/src/types/artifacts.ts` are generated, never edited. After changing `ufc.publish.schemas`, run `npm run types:gen` (it calls `uv run python -m ufc.publish schema`) and commit both the schema and the types.
- Test fixtures under `web/src/test/fixtures/` are synthetic and written by `uv run python scripts/make_web_fixtures.py`; never copy a published artifact into them (it holds real names and results).
- No number on the site is typed by hand: metrics come from the artifacts, and any figure in page text must name the command that produces it. Keep "what the model weighs" wording; never present SHAP factors as causes.
- Avoid source directories named `data`, `lib`, `models`, `artifacts` or `dist`: `.gitignore` ignores them at any depth.
- Routing must keep working as a static site (D71): new routes are client-side paths without file extensions.
- `uv run python -m ufc.deploy pages` publishes the site to GitHub Pages (D80): it builds with base `/ufc-fight-predictor/`, assembles the build, `data/publish/public/` and `data/publish/archive/predictions/` in a worktree of the orphan `gh-pages` branch, runs the safety check, then commits and pushes `gh-pages` only. `--dry-run` assembles and checks without committing. Run it only when the user asks; never push `main`. A new parameterless route also goes in `STATIC_ROUTES` (`src/ufc/deploy/pages.py`).

- `scripts/daily_pipeline.sh` runs state load (with `UFC_STATE=1`), a dated backup of `ufc.db`, fetch, load, refresh, `state-save` (or `state-check`), deploy and backup pruning in order, and stops at the first failure (a refresh that prints STOPPED exits 1). `DRY_RUN=1` saves, pushes and prunes nothing. It logs to `data/logs/pipeline.log`, writes `data/logs/LAST_FAILURE.txt` on failure, and shows a Windows toast on the laptop. It shares `data/logs/ufc.lock` with `scripts/scheduled_snapshot.sh`.
- **The pipeline runs on GitHub Actions (D82, `docs/CLOUD_PIPELINE.md`).** `.github/workflows/pipeline.yml` is reusable only; the private state repo's callers (`scripts/state_repo/workflows/`) schedule it while its variable `PIPELINE_LIVE` is `true`. `data/` is the checkout of that private repo, and the database is a release asset named by `data/db.json`. While the cloud schedule is live, never run refresh, odds snapshot or deploy on the laptop; `uv run python -m ufc.deploy state-pull` fetches the state to look at it. The Windows tasks (D81, `docs/SCHEDULING.md`) are the rollback. Never change auth to use the main SSH key, and never store credentials in the repo.
- `uv run python -m ufc.deploy state-check` is the integrity check before any state is saved; `state-save` runs it first. Never weaken its rules to get a run through: a failure means the live record would change, so stop and report it. `state-prune` deletes backups only by the D82 retention rule.
- `uv run python -m ufc.predict verify` is read-only: it checks that this machine reproduces the current predictions' input hashes exactly. It is the portability gate before going live on a runner. If it fails, stop and report; never change the input hash or re-predict to get around it.

Use American English spelling everywhere.

## Hard rules

1. **No data leakage.** Follow `docs/ML_REQUIREMENTS.md` exactly. Any feature for a bout on date D uses only bouts on events strictly before D. Fighter-profile career stats (SLpM, Str. Acc., TD Def., and similar) are never used for training. If a requested change would risk leakage, stop and explain.
2. **No invented numbers.** Never write metrics, accuracy figures, or results into docs, READMEs, or the UI unless they were produced by code in this repo and can be reproduced with a documented command.
3. **Never commit data or secrets.** Nothing under `data/`, no `.env`, no API keys, no model binaries. The pre-commit secret scan must pass. No rows from the dataset, not even excerpts, in tests or docs: test fixtures are synthetic (`scripts/make_synthetic_fixtures.py`), and a test that needs real rows reads them from `data/external/greco/` and skips when absent (DECISIONS D15).
4. **No AWS changes without explicit approval.** Do not run `cdk deploy`, create resources, or change IAM unless the user approves the specific action in this session after seeing a cost estimate.
5. **No code requests ufcstats.com, and the bot challenge is never worked around.** UFCStats serves a JavaScript proof-of-work challenge on every page (DECISIONS D13). Do not write code that fetches from ufcstats.com, solve or bypass the challenge, drive a headless browser at it, or spoof a browser User-Agent. If a task seems to need UFCStats pages, stop and ask. Network code that does exist (the snapshot download, later the Wikipedia client) uses timeouts on every request, retries with backoff, and a descriptive User-Agent, and no fixture or test touches the network.
6. **Tests must pass** before you report a task as done. If a test fails, report it honestly; do not weaken or delete tests to make them pass.

## How to work

- Before writing code, give a short plan: what you will build, files you will touch, and assumptions. Then proceed unless something is ambiguous in a way that affects the database schema or the leakage rules; in that case ask.
- Work in small increments. Commit after each logical step with a clear message (imperative mood, under 72 characters for the subject). Do not push; the user reviews and pushes.
- Prefer pure functions for parsing and feature logic so they are easy to test.
- Use type hints and dataclasses (or pydantic where validation matters). Use `logging`, not `print`, in library code.
- Ruff handles lint and format; run `uv run ruff check --fix` and `uv run ruff format` before committing.
- When you make a non-obvious design choice, append an entry to `docs/DECISIONS.md` in the existing format: the decision, alternatives considered, and why. Keep entries short. The user will use this file to explain the project in interviews, so write it so a person can defend the choice.
- End every session with a summary: what was done, test status, commits made, open issues, and the suggested next step.
