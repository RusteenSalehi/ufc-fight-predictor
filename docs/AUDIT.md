# Complexity audit

Date: 2026-11-24. Scope: `src/ufc/`, `web/src/`, `scripts/`. This is a report only: nothing in the code
was changed. Line counts below are estimates of code removed, measured with `wc -l` and by reading the
code. They are not model metrics.

**Summary.** The codebase is already lean at the top level. A scan of every top-level function, class
and constant against the whole tree (src, scripts, tests, web scripts, config) found no unreferenced
definitions. The real complexity is in three places:

1. **Two dependencies and two scripts that nothing uses.** `shap`, `beautifulsoup4` and `lxml` are
   imported only by `scripts/check_env.py`, a setup check from M0 that no document or test refers to.
   SHAP values come from XGBoost's own `pred_contribs` (`src/ufc/models/gbm.py:116`).
   `scripts/explain_bouts.py` is the draft that `ufc.predict.explain` and `predict show` replaced.
2. **Small helpers copied 3 to 5 times** in the model-analysis modules: JSON writing, parsing the
   feature config, and appending to the test-look ledger.
3. **Finished analyses that stay in the main code path.** The M4.5 and M4.6 revisions are done: D56 and
   D64 rejected `schedule` (family 14) and the family-16 features. Their candidate columns and the
   performance Elo are still built on every feature build, and about 2,600 lines of analysis modules
   remain. Removing them is the largest saving, but it is a decision for you (batch 6), not a cleanup.

Expected savings: about 560 lines and 3 dependencies in the low-risk batches (1 to 4). About 2,900 more
lines if you approve batch 6.

---

## Findings by module

Risk means how likely the change is to break something or move a documented number. "Low" means
the change is mechanical and the existing tests cover it.

### scripts/

| # | Simplification | Lines | Risk |
|---|---|---|---|
| S1 | Delete `scripts/check_env.py` (M0 environment check; no doc, test or hook refers to it). Then `uv remove shap beautifulsoup4 lxml`: this script is their only importer (checked with grep over src, scripts and tests). Update `docs/ARCHITECTURE.md:236`, which justifies the Lambda container image with "XGBoost and SHAP". | -123, **-3 deps** | low |
| S2 | Delete `scripts/explain_bouts.py`. Its own docstring calls it "the M6 SHAP method in draft". `ufc.predict.explain.contributions` and `uv run python -m ufc.predict show` now do the same job, with the same symmetrised TreeSHAP. `docs/MODEL_REPORT.md:765` (hand-written part) cites it as the trigger for M4.5: change that to cite the script at its last commit. | -376 | low |
| S3 | `scripts/data_quality.py:45` `table()` is a near-copy of `src/ufc/models/report.py:43` `table()`. Import the report one; it also treats a `bool` correctly. Verify that `docs/DATA_QUALITY.md` regenerates byte for byte. | -11 | low |
| | `make_synthetic_fixtures.py`, `make_web_fixtures.py`, `save_wikipedia_fixtures.py`: test infrastructure. **NOT bloat.** | 0 | |
| | `profile_history.py`: analysis behind D46, with a test. Keep it unless batch 6 is approved; see M2 for its ledger write. | 0 | |

### src/ufc/ingest/ and src/ufc/db/

No material findings. The three small issue helpers in `transform.py` (`_error`, `_warning`, `_info`)
are clear as they are. `fetch.get_with_retries` and the Wikipedia transport look alike, but they handle
different protocols (MediaWiki `maxlag` and request spacing). Merging them would add parameters, not
remove code.

### src/ufc/odds/

No findings. `load_key`, `redact` and the credit floor handle the secret and the spending limit. **NOT
bloat.** Its `http_transport` makes exactly one call with no retry loop. That is deliberate (each call
costs credits), so it is not a copy of the Wikipedia transport.

### src/ufc/predict/

| # | Simplification | Lines | Risk |
|---|---|---|---|
| P2 | `_pct` exists in both `predict/__main__.py:31` and `predict/show.py:50`. Keep one and import it. | -3 | low |
| | `predict.py:49` `feature_config()`: one of five copies, see F1. | (in F1) | |
| | `show.connect_readonly` beside `db.connect`: this is the read-only guarantee of D60. **NOT bloat.** | 0 | |
| | `__main__.print_summary` is long (ruff C901), but it is straight-line CLI output. Splitting it would add helpers without removing logic. | 0 | |

### src/ufc/publish/

| # | Simplification | Lines | Risk |
|---|---|---|---|
| P1 | `live.py:164` `_dataset_id` repeats `artifacts.py:174` `dataset_id`; the only difference is a `None` check that the shared one already has. Make `live.py` import `dataset_id`. | -6 | low |
| | Atomic writes are implemented four times with small differences: `gate._replace` (a hidden temporary file, `.name.tmp`), `features/build._replace_atomically` (takes a writer callback), the Wikipedia cache, and the models' `_write_json` (M1). Merging them across packages would need a new shared module to save about 10 lines. **Leave them.** | 0 | |
| | The `_consistent` validators in `schemas.py`, the gate in `gate.py`, and `check_archive` / `write_snapshot` (append-only archive): **NOT bloat.** | 0 | |

### src/ufc/models/

| # | Simplification | Lines | Risk |
|---|---|---|---|
| M1 | `_write_json` appears three times with identical code: `__main__.py:92`, `diagnostics.py:509` and `revision.py:785`. Keep one, in `registry.py` next to `_dump`, which already uses the same JSON format. | -10 | low |
| M2 | The test-look ledger (`test_diagnostics.jsonl`) is appended in four places: `revision._log_test_look`, inline in `diagnostics.py:548`, `revision_m46` (through the revision import), and inline in `scripts/profile_history.py:246`. The profile_history copy leaves out the `git_*` fields that the other copies record. Make one `registry.log_test_look(models, what)` and call it from all four. This keeps the safety mechanism and makes its entries consistent. | -15 | low |
| M5 | `report.py:100` `_header` takes an unused `config` argument; two `lines = ...; return lines` patterns (ruff RET504). | -3 | low |
| M4 | Three `run_fold`s (`walkforward.py:55`, `revision.py:403`, `diagnostics.py:437`) repeat the same steps: build the features at the fold's `train_end`, create `Splits` and unlock it if asked, then take the train, validation and scored rows. Move these steps into one `fold_rows(...)` in `walkforward.py`. Worth doing only if batch 6 is declined, because two of the three callers are frozen analyses. | -30 | medium (on the test-period lock's call path) |
| M6 | `symmetric.favoured_probability` is used by one test only. Inline `np.maximum(p, 1 - p)` into that test. Optional. | -4 | low |
| | `revision.validation_summary` and `backtest_summary` look like copies of the same functions in `revision_m46`, but they write differently shaped records (`data/reports/m45`, `m46`). Merging them would change saved record formats. **Leave them.** | 0 | |
| | `baselines.logistic_from_dict` is used only by a test. It is the loader for a field the registry saves, so keep it. | 0 | |
| | `plots.py` (matplotlib): its PNGs go to gitignored `data/reports/` for local review, and the site draws its own charts. You could drop it (-466 lines, -1 dependency), but that removes a review aid. That is your call, so it is not in the batches. | (0) | |
| | LightGBM in `gbm.py`: selection (D38) compares both libraries. Removing it would make the documented selection impossible to reproduce. **NOT bloat.** | 0 | |

### src/ufc/features/

| # | Simplification | Lines | Risk |
|---|---|---|---|
| F1 | Five copies of "turn a saved config dict into a `FeatureConfig`" (parse `train_end`, then `FeatureConfig(**raw)`): `models/__main__.py:110`, `revision.py:776`, `diagnostics.py:537`, `predict/predict.py:49` and `scripts/profile_history.py:233`. Add one `FeatureConfig.from_dict` in `features/config.py`, next to the class, as `FittedParams`, `RatePriors` and others already do. This only parses settings; no feature computation changes. | -14 | low |
| F2 | Candidate families that were not adopted are still built on every feature build: `schedule` (family 14, rejected in D56) and `performance` (family 16, rejected in D64). This covers the four `schedule` columns and `_schedule` in `fighter.py`, the seven family-16 columns, the performance Elo (`store.py:181-257`, `performance.fit_performance_elo`, the fit in `build.py:108-110`), the candidate column block in `matchup.py:91-210`, and the `catch_weight_adjacent` option (used only by a `revision.py` variant). `PerformanceModel` itself must stay: `publish/history.py:79` uses it for the site's "deserved" display. See batch 6. | about -250 | high |

### web/src/

| # | Simplification | Lines | Risk |
|---|---|---|---|
| W1 | `format.ts:66` `formatNumber` has no caller or test. Delete it. | -3 | low |
| | Everything else is referenced and small. `react-is` is a peer dependency of Recharts, and `clearDataCache` is used by the test setup. `src/types/artifacts.ts` is generated: never edit it by hand. | 0 | |

---

## NOT bloat (safety mechanisms; leave as they are)

- **Leakage and symmetry:** `tests/test_features_leakage.py`, `test_features_spot_check.py`,
  `test_features_symmetry.py`, `test_models_symmetry.py`, `models/symmetric.py`, `_symmetry_check` in
  `models/__main__.py`, and `features/elo.run_elo`. `run_elo` is used only by tests, but it is the
  reference replay the Elo leakage tests compare the tracker against.
- **Validation gates:** `ingest/validate.py` and `ingest/pipeline.gate_failures`; `publish/gate.py` and
  the `_consistent` validators in `publish/schemas.py`; `predict/publish.validate`. Also
  `predict/cards_db.apply_card`, which applies a card whole or not at all (D50); it is long, but every
  branch is a rule.
- **Test-period lock:** `models/splits.Splits` with `unlock_test`; the `test_evaluations.jsonl` and
  `test_diagnostics.jsonl` ledgers (M2 merges how they are written, never whether they are written).
- **Idempotency and evidence:** the upserts in `db/loaders.py` and `find_stale_bouts`; the
  all-or-nothing card apply; the append-only archive (`write_snapshot`, `check_archive`); and the atomic
  file replaces.
- **Bot-challenge rule and polite network code:** the descriptive User-Agent in `ingest/fetch.py` and
  `predict/wikipedia.user_agent`, timeouts, retries, spacing, and `maxlag`.
- **Secrets:** `odds/capture.load_key`, `redact`, and the minimum-credits refusal.
- **Read-only commands:** `predict/show.connect_readonly` (D60).
- **Tests in general.** Nothing here proposes removing or weakening a test. The one exception is batch
  6, which would delete tests together with the code they test, and only if you approve.

---

## Refactor batches (lowest risk first)

Each batch is one commit (or a few). Each must pass `uv run pytest` and `npm run check` (from `web/`)
before the next starts.

**Batch 1: dead code and dependencies.** S1, S2, W1. About -500 lines, -3 dependencies.
Run `uv sync` after the removal and confirm the aarch64 lock still resolves. Update `ARCHITECTURE.md:236`
and `MODEL_REPORT.md:765`. Nothing at runtime imports the removed files.

**Batch 2: small merges outside the model code.** P1, P2, S3. About -20 lines. Check: rerun
`scripts/data_quality.py` and confirm `git diff docs/DATA_QUALITY.md` is empty.

**Batch 3: model housekeeping, no change to training.** M5, M1, M2. About -28 lines. Check: one
analysis command that writes to the ledger (for example the `profile_history` test) produces an entry
with the same fields as before, plus the `git_*` fields that were missing.

**Batch 4: config parsing.** F1. About -14 lines. It touches the code that loads the approved model's
pipeline for `predict refresh`, so also run `uv run python -m ufc.predict show` before and after and
diff the output.

**Batch 5: training and backtest code paths.** M6, and M4 only if batch 6 is declined. About -34
lines. Check: `evaluate` must not be rerun to verify this (CLAUDE.md). Use the existing walk-forward
tests, plus `diagnostics.reproduces` / `revision.reproduces_backtest`, which check that a refactored fold
repeats the saved backtest exactly.

**Batch 6: retire the finished analyses (needs your decision; high risk).** Tag the current commit
(for example `analysis-m45-m46`). Then remove `models/revision.py` (954), `models/revision_m46.py`
(606), `models/diagnostics.py` (633) and `scripts/profile_history.py` (426), plus F2 (about 250 in
`features/`). That is about -2,900 lines. What to weigh:

- Hard rule 2 requires numbers in `MODEL_REPORT.md` to be reproducible with a documented command. After
  this batch, those commands work only at the tag. CLAUDE.md, the ROADMAP and the MODEL_REPORT would
  have to say so.
- Their tests (`test_models_revision*.py`, `test_models_diagnostics.py`, `test_profile_history.py`,
  and parts of `test_features_candidates.py` and `test_features_performance.py`) would be deleted with
  them. That needs your explicit approval, because the project rule is to never delete tests.
- F2 changes the columns of the feature table and the fitted-parameter files.
  `FittedParams.from_dict` must keep reading saved pipelines (including the approved model's) that
  contain `performance` and `performance_elo` keys. The leakage and symmetry tests must pass unchanged.

If you decline batch 6, do M4 in batch 5 instead and keep everything else as it is.

---

Not checked: I read the model-analysis, predict, publish and odds modules closely. I skimmed `ingest/`,
`features/fighter.py`, `matchup.py`, `models/select.py`, `refit.py`, `report.py` and the web pages
without reading every line. I ran no command that writes data, trains or evaluates.

---

## Status

- **Batch 1 (S1, S2, W1): done.** Removed `scripts/check_env.py`, `scripts/explain_bouts.py`,
  `formatNumber`, and the `shap`, `beautifulsoup4` and `lxml` dependencies (`uv sync` resolves).
- **Batch 2 (P1, P2, S3): done.** `live.py` uses `artifacts.dataset_id`; `predict.show.pct` is the one
  percent formatter; `scripts/data_quality.py` uses `ufc.models.report.table`. The generated block of
  `DATA_QUALITY.md` is identical before and after, run with the same `--today` against the same database.
- **Batch 3 (M1, M2, M5): done.** `registry.write_json` and `registry.log_test_look` replace three and
  four copies. The `profile_history` ledger entries now carry the `git_*` fields like the others (a test
  covers `log_test_look`). The generated block of `MODEL_REPORT.md` is identical before and after.
- **Batch 4 (F1): done.** `FeatureConfig.from_dict` replaces five copies. `feature_config_from` and
  `predict.feature_config` stay as one-line callers (a test uses the first). `predict show` output is
  identical before and after.
- **Batch 5: declined.** Not done, including M4 and M6.
- **Batch 6: declined.** The analysis modules (`revision.py`, `revision_m46.py`, `diagnostics.py`,
  `scripts/profile_history.py`) and the family 14 and 16 candidate code stay. They are the reproducible
  evidence behind the numbers in `docs/MODEL_REPORT.md` (hard rule 2).
