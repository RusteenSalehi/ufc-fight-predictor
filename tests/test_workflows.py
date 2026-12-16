"""The cloud workflows keep the properties D82 relies on: one queue for every job that
touches the state, no step that ignores a failure, and the daily job going through
scripts/daily_pipeline.sh (whose stop-at-first-failure is tested in test_daily_pipeline)."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PIPELINE = ROOT / ".github/workflows/pipeline.yml"
CALLERS = sorted((ROOT / "scripts/state_repo/workflows").glob("*.yml"))


def load(path: Path) -> dict:
    doc = yaml.safe_load(path.read_text())
    doc["on"] = doc.pop(True, doc.get("on"))  # YAML 1.1 reads the key `on` as True
    return doc


def steps() -> list[dict]:
    return load(PIPELINE)["jobs"]["run"]["steps"]


def test_the_pipeline_is_reusable_only():
    assert set(load(PIPELINE)["on"]) == {"workflow_call"}


def test_no_step_continues_after_a_failure():
    for step in steps():
        assert not step.get("continue-on-error"), step["name"]
        assert "always()" not in str(step.get("if", "")), step["name"]


def test_the_daily_job_runs_the_tested_script():
    (daily,) = [s for s in steps() if s["name"] == "Daily pipeline"]
    assert daily["run"].rstrip().endswith("bash scripts/daily_pipeline.sh")
    assert daily["env"]["UFC_STATE"] == "1"


def test_the_odds_job_saves_only_after_its_snapshot():
    (odds,) = [s for s in steps() if s["name"] == "Odds snapshot"]
    run = odds["run"]
    assert run.index("ufc.odds snapshot") < run.index("state-save")


def test_failure_steps_run_only_on_failure_and_never_in_a_dry_run():
    (opened,) = [s for s in steps() if s["name"].startswith("Open or update")]
    assert opened["if"].startswith("failure() && !inputs.dry_run")


def test_every_caller_shares_one_queue_and_schedules_only_when_live():
    assert {p.stem for p in CALLERS} == {"daily", "odds", "verify"}
    for path in CALLERS:
        doc = load(path)
        assert doc["concurrency"] == {"group": "ufc-state", "cancel-in-progress": False}
        (job,) = doc["jobs"].values()
        assert job["uses"].endswith("/.github/workflows/pipeline.yml@main")
        if "schedule" in doc["on"]:
            assert "vars.PIPELINE_LIVE == 'true'" in job["if"]
            assert "workflow_dispatch' && inputs.dry_run" in job["with"]["dry_run"]
