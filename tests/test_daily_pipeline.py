"""scripts/daily_pipeline.sh with stub commands: a failing step stops the run, so a
failed refresh, check or save never deploys (D81, D82). Nothing real is run."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/daily_pipeline.sh"
STUB = """#!/usr/bin/env bash
echo "$*" >> "$CALLS"
case "$*" in *"$FAIL_AT"*) [ -n "$FAIL_AT" ] && { echo "boom"; exit 1; } ;; esac
exit 0
"""


def pipeline(tmp_path: Path, fail_at: str = "", **env: str):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy(SCRIPT, repo / "scripts/daily_pipeline.sh")
    (repo / "data").mkdir()
    (repo / "data/ufc.db").write_text("db")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(STUB)
    (bin_dir / "uv").chmod(0o755)
    calls = tmp_path / "calls.log"
    calls.touch()
    run = subprocess.run(
        ["bash", str(repo / "scripts/daily_pipeline.sh")],
        check=False,
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path / "home"),
            "CALLS": str(calls),
            "FAIL_AT": fail_at,
            **env,
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    steps = [line.split(" ", 4)[4] for line in calls.read_text().splitlines()]
    return run.returncode, steps, repo / "data/logs/LAST_FAILURE.txt"


CLOUD = {"UFC_STATE": "1"}


@pytest.mark.parametrize(
    "fail_at, env",
    [
        ("deploy state-load", CLOUD),
        ("ingest fetch", CLOUD),
        ("ingest load", CLOUD),
        ("predict refresh", CLOUD),  # a STOPPED refresh exits 1 too
        ("deploy state-save", CLOUD),
        ("deploy state-check", {}),
    ],
)
def test_a_failed_step_stops_the_run_before_any_deploy(tmp_path, fail_at, env):
    code, steps, failure = pipeline(tmp_path, fail_at, **env)
    assert code == 1
    assert steps[-1].startswith(fail_at.split(" ", 1)[1])
    assert not any(s.startswith("pages") for s in steps)
    assert not any(s.startswith("state-prune") for s in steps)
    assert failure.read_text().startswith("step: ")


def test_the_cloud_run_saves_state_before_it_deploys(tmp_path):
    code, steps, failure = pipeline(tmp_path, **CLOUD)
    assert code == 0 and not failure.exists()
    names = [s.split(" --")[0] for s in steps]
    assert names == [
        "state-load",
        "fetch",
        "load",
        "refresh",
        "state-save",
        "pages",
        "state-prune",
    ]
    assert steps[4].startswith("state-save --before data/backups/ufc-")


def test_a_dry_run_saves_nothing_and_deploys_with_dry_run(tmp_path):
    code, steps, _ = pipeline(tmp_path, DRY_RUN="1", **CLOUD)
    assert code == 0
    assert "state-save" not in " ".join(steps)
    assert steps[-1] == "pages --dry-run"
    assert any(s.startswith("state-check --before") for s in steps)


def test_the_laptop_run_checks_and_prunes_local_backups(tmp_path):
    code, steps, _ = pipeline(tmp_path)
    assert code == 0
    assert steps[0] == "fetch" and steps[-1] == "state-prune --local"
    assert any(s.startswith("state-check --before") for s in steps)
