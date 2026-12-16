"""The state check, save, load and retention (DECISIONS D82). Synthetic data only."""

from __future__ import annotations

import gzip
import json
import shutil
import sqlite3
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from ufc.db.connection import connect
from ufc.deploy import state

F1, F2 = "a" * 16, "b" * 16
EVENT = "e" * 16
DONE = "c" * 16
PAST, FUTURE = "wb" + "1" * 16, "wb" + "2" * 16
GITIGNORE = Path(__file__).parents[1] / "scripts/state_repo/gitignore"
RUN_START = datetime(2026, 12, 15, 19, 0, tzinfo=UTC)  # after PAST's cut-off
T = "2026-12-01T00:00:00Z"


def insert(conn: sqlite3.Connection, table: str, **values) -> None:
    """A row with every NOT NULL column not given set to 0."""
    for _, name, _, notnull, _, _ in conn.execute(f"PRAGMA table_info({table})"):
        if notnull and name not in values:
            values[name] = 0
    cols = ", ".join(values)
    conn.execute(
        f"INSERT INTO {table} ({cols}) VALUES ({', '.join('?' * len(values))})",
        tuple(values.values()),
    )


def prediction(conn, pid, bout, created, event_date, **extra):
    insert(
        conn,
        "predictions",
        prediction_id=pid,
        bout_id=bout,
        model_version="m1",
        created_at=created,
        event_date=event_date,
        fighter_a_ref=F1,
        fighter_b_ref=F2,
        p_fighter_a=0.6,
        p_fighter_b=0.4,
        inputs_sha256="x",
        features_json="{}",
        limited_reasons_json="[]",
        **extra,
    )


@pytest.fixture
def before(tmp_path) -> Path:
    """A completed bout F1 beat F2 on 2026-12-05 with a live prediction, and a
    future card."""
    path = tmp_path / "before.db"
    conn = connect(path)
    with conn:
        for fid in (F1, F2):
            insert(conn, "fighters", fighter_id=fid, name=fid)
        insert(conn, "events", event_id=EVENT, name="E", date="2026-12-05",
               status="completed", first_seen_at=T, last_seen_at=T)  # fmt: skip
        insert(conn, "bouts", bout_id=DONE, event_id=EVENT, fighter_a_id=F1,
               fighter_b_id=F2, bout_type_raw="x", status="completed", result="win",
               winner_id=F1, has_stats=1, first_seen_at=T, last_seen_at=T)  # fmt: skip
        for fid in (F1, F2):
            insert(conn, "bout_fighter_stats", bout_id=DONE, fighter_id=fid)
            for rnd in range(1, 101):
                insert(
                    conn, "bout_round_stats", bout_id=DONE, fighter_id=fid, round=rnd
                )
        for key, pageid, day in (("wp:1", 1, "2026-12-05"), ("wp:2", 2, "2027-01-10")):
            insert(conn, "upcoming_events", event_key=key, pageid=pageid, page_title=key,
                   name=key, date=day, status="scheduled", first_seen_at=T,
                   last_seen_at=T)  # fmt: skip
        for bout, key, order in ((PAST, "wp:1", 1), (FUTURE, "wp:2", 1)):
            insert(conn, "upcoming_bouts", bout_id=bout, event_key=key, card_order=order,
                   weight_class_raw="LW", name_a="A", name_b="B", fighter_a_ref=F1,
                   fighter_b_ref=F2, method_a="x", method_b="x", status="scheduled",
                   first_seen_at=T, last_seen_at=T)  # fmt: skip
        prediction(conn, 1, PAST, "2026-12-01T12:00:00Z", "2026-12-05")
        prediction(conn, 2, FUTURE, "2026-12-01T12:00:00Z", "2027-01-10")
        insert(conn, "refresh_log", run_at=T, level="info", message="m")
        insert(conn, "ingest_issues", severity="info", check_name="c", message="m")
    conn.close()
    return path


def after(before: Path, sql: str = "", *args) -> Path:
    path = before.with_name("after.db")
    shutil.copy(before, path)
    if sql:
        conn = sqlite3.connect(path)
        with conn:
            conn.executescript(sql) if not args else conn.execute(sql, args)
        conn.close()
    return path


def problems(before, path, confirmed=frozenset()):
    return state.check_db(before, path, RUN_START, confirmed)


def test_an_unchanged_database_passes(before):
    assert problems(before, after(before)) == []


def test_new_rows_and_new_predictions_pass(before):
    path = after(
        before,
        "UPDATE predictions SET superseded_at = '2026-12-14T00:00:00Z', "
        "superseded_reason = 'inputs changed' WHERE prediction_id = 2;"
        "INSERT INTO refresh_log (run_at, level, message) VALUES ('t', 'info', 'n');",
    )
    conn = sqlite3.connect(path)
    with conn:
        prediction(conn, 3, FUTURE, "2026-12-14T00:00:00Z", "2027-01-10")
    conn.close()
    assert problems(before, path) == []


@pytest.mark.parametrize(
    "sql, expected",
    [
        (
            "UPDATE predictions SET p_fighter_a = 0.61 WHERE prediction_id = 2",
            "p_fighter_a",
        ),
        (
            "UPDATE predictions SET created_at = '2026-12-01T12:00:01Z' WHERE prediction_id = 2",
            "created_at",
        ),
        ("DELETE FROM predictions WHERE prediction_id = 2", "deleted"),
    ],
)
def test_an_edited_or_deleted_prediction_fails(before, sql, expected):
    assert any(expected in p for p in problems(before, after(before, sql)))


def test_superseded_fields_change_only_once_from_null(before):
    first = after(
        before,
        "UPDATE predictions SET superseded_at = '2026-12-14T00:00:00Z', "
        "superseded_reason = 'inputs changed' WHERE prediction_id = 2",
    )
    assert problems(before, first) == []
    again = first.with_name("again.db")
    shutil.copy(first, again)
    conn = sqlite3.connect(again)
    with conn:
        conn.execute(
            "UPDATE predictions SET superseded_reason = 'other' WHERE prediction_id = 2"
        )
    conn.close()
    assert problems(first, again) == ["prediction 2: superseded_reason changed"]


def test_superseding_after_the_cut_off_keeps_the_live_pick(before):
    # PAST's cut-off is 2026-12-04T10:00Z; superseding afterwards changes nothing scored.
    path = after(
        before,
        "UPDATE predictions SET superseded_at = '2026-12-10T00:00:00Z', "
        "superseded_reason = 'event over' WHERE prediction_id = 1",
    )
    assert problems(before, path) == []


def test_a_backdated_supersede_that_would_cancel_the_live_bout_fails(before):
    path = after(
        before,
        "UPDATE predictions SET superseded_at = '2026-12-03T00:00:00Z', "
        "superseded_reason = 'cancelled' WHERE prediction_id = 1",
    )
    assert any("scored prediction changed" in p for p in problems(before, path))


def test_a_backdated_new_prediction_that_would_replace_the_live_one_fails(before):
    path = after(before)
    conn = sqlite3.connect(path)
    with conn:
        conn.execute(
            "UPDATE predictions SET superseded_at = '2026-12-02T00:00:00Z', "
            "superseded_reason = 'inputs changed' WHERE prediction_id = 1"
        )
        prediction(conn, 3, PAST, "2026-12-02T00:00:00Z", "2026-12-05")
    conn.close()
    assert any("scored prediction changed" in p for p in problems(before, path))


def test_a_pick_may_change_before_its_cut_off(before):
    early = RUN_START.replace(year=2026, month=12, day=1, hour=13)
    path = after(before)
    conn = sqlite3.connect(path)
    with conn:
        conn.execute(
            "UPDATE predictions SET superseded_at = '2026-12-02T00:00:00Z', "
            "superseded_reason = 'inputs changed' WHERE prediction_id = 1"
        )
        prediction(conn, 3, PAST, "2026-12-02T00:00:00Z", "2026-12-05")
    conn.close()
    assert state.check_db(before, path, early, frozenset()) == []


def test_a_changed_live_outcome_fails_unless_disputed_or_confirmed(before):
    flipped = after(
        before, "UPDATE bouts SET winner_id = ? WHERE bout_id = ?", F2, DONE
    )
    assert any("outside the disputed flow" in p for p in problems(before, flipped))
    assert problems(before, flipped, frozenset({PAST})) == []

    disputed = after(before)
    conn = sqlite3.connect(disputed)
    with conn:
        conn.execute("UPDATE bouts SET winner_id = ? WHERE bout_id = ?", (F2, DONE))
        insert(conn, "wikipedia_results", event_key="wp:1", card_order=1, name_first="A",
               name_second="B", ref_first=F1, ref_second=F2, result="win", method="KO",
               fetched_at=T)  # fmt: skip
    conn.close()
    assert problems(before, disputed) == []


def test_a_settled_bout_going_back_to_pending_fails(before):
    path = after(before, "DELETE FROM events")  # the dataset no longer has the event
    assert any("outside the disputed flow" in p for p in problems(before, path))


def test_row_counts_may_not_fall_except_in_exempt_tables(before):
    assert problems(before, after(before, "DELETE FROM ingest_issues")) == []
    assert problems(before, after(before, "DELETE FROM refresh_log")) == [
        "refresh_log: 1 rows fell to 0"
    ]


def test_bout_stats_may_be_replaced_within_one_percent(before):
    small = after(before, "DELETE FROM bout_round_stats WHERE round = 100")
    assert problems(before, small) == []  # 2 of 200 rows
    large = after(before, "DELETE FROM bout_round_stats WHERE round > 97")
    assert problems(before, large) == [
        "bout_round_stats: 200 rows fell to 194 (over 1%)"
    ]


def test_a_bout_that_had_stats_may_not_end_with_none(before):
    path = after(before, "DELETE FROM bout_fighter_stats")
    assert (
        "bout_fighter_stats: bout cccccccccccccccc had stats and has none"
        in problems(before, path)
    )


def test_a_schema_change_fails(before):
    path = after(before, "ALTER TABLE predictions ADD COLUMN extra TEXT")
    assert problems(before, path) == [
        "schema: tables or columns differ from schema.sql"
    ]


# --- files ---------------------------------------------------------------------------


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.fixture
def checkout(tmp_path) -> Path:
    repo = tmp_path / "state"
    for rel in (
        "publish/archive/predictions/wp-1/a.json",
        "publish/public/upcoming.json",
        "odds/raw/s.json",
        "models/approved.json",
        "reports/eval/r.json",
        "db.json",
    ):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("{}")
    shutil.copy(GITIGNORE, repo / ".gitignore")
    git(repo, "init", "-q", "-b", "main")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "init")
    return repo


def test_allowed_changes_pass(checkout):
    (checkout / "publish/archive/predictions/wp-1/b.json").write_text("{}")
    (checkout / "odds/raw/t.json").write_text("{}")
    (checkout / "publish/public/upcoming.json").write_text('{"new": 1}')
    (checkout / "db.json").write_text('{"new": 1}')
    assert state.check_files(checkout) == []


@pytest.mark.parametrize(
    "change",
    [
        lambda r: (r / "publish/archive/predictions/wp-1/a.json").write_text("[]"),
        lambda r: (r / "publish/archive/predictions/wp-1/a.json").unlink(),
        lambda r: (r / "odds/raw/s.json").unlink(),
        lambda r: (r / "models/approved.json").write_text('{"version": "x"}'),
        lambda r: (r / "models/new.json").write_text("{}"),
        lambda r: (r / "reports/eval/r.json").write_text("[]"),
        lambda r: (r / "stray.txt").write_text("x"),
    ],
)
def test_forbidden_changes_fail(checkout, change):
    change(checkout)
    assert len(state.check_files(checkout)) == 1


# --- save and load -------------------------------------------------------------------


class FakeGh:
    """Release assets in a dict instead of GitHub."""

    def __init__(self):
        self.assets: dict[str, bytes] = {}
        self.releases: set[str] = set()

    def __call__(self, cwd: Path, *args: str) -> str:
        if args[:2] == ("release", "view"):
            if args[2] not in self.releases:
                raise state.StateError("release not found")
        elif args[:2] == ("release", "create"):
            self.releases.add(args[2])
        elif args[:2] == ("release", "upload"):
            path = Path(args[3])
            self.assets[path.name] = path.read_bytes()
        elif args[:2] == ("release", "download"):
            name, folder = args[4], Path(args[6])
            (folder / name).write_bytes(self.assets[name])
        else:
            raise AssertionError(args)
        return ""


def test_save_uploads_a_changed_database_and_load_restores_it(
    before, checkout, tmp_path, monkeypatch
):
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    git(checkout, "remote", "add", "origin", str(remote))
    git(checkout, "push", "-q", "origin", "main")
    git(checkout, "config", "user.name", "t")
    git(checkout, "config", "user.email", "t@t")
    gh = FakeGh()
    monkeypatch.setattr(state, "_gh", gh)
    db = checkout / "ufc.db"
    shutil.copy(before, db)

    assert state.save(checkout, db, RUN_START) == "saved"
    pointer = state.read_pointer(checkout)
    assert pointer["release"] == "db-2026-12"
    assert pointer["asset"] == "ufc-20261215T190000Z.db.gz"
    assert gzip.decompress(gh.assets[pointer["asset"]]) == before.read_bytes()
    assert git(remote, "log", "--oneline", "main").count("\n") == 2
    # Unchanged: no new asset, no commit.
    assert state.save(checkout, db, RUN_START + timedelta(hours=1)) == "unchanged"
    assert len(gh.assets) == 1

    db.write_bytes(b"local edit")
    assert state.load(checkout, db, RUN_START) == "loaded"
    assert db.read_bytes() == before.read_bytes()
    kept = checkout / "backups" / "ufc-20261215T190000Z.db"
    assert kept.read_bytes() == b"local edit"  # never overwritten
    assert state.load(checkout, db, RUN_START) == "current"


def test_load_refuses_an_asset_whose_hash_differs(checkout, monkeypatch):
    gh = FakeGh()
    gh.assets["ufc-20261215T190000Z.db.gz"] = gzip.compress(b"tampered")
    monkeypatch.setattr(state, "_gh", gh)
    (checkout / "db.json").write_text(
        json.dumps(
            {
                "release": "db-2026-12",
                "asset": "ufc-20261215T190000Z.db.gz",
                "sha256": "0" * 64,
                "sha256_gz": "0" * 64,
            }
        )
    )
    with pytest.raises(state.StateError, match="SHA-256"):
        state.load(checkout, checkout / "ufc.db", RUN_START)
    assert not (checkout / "ufc.db").exists()


# --- retention -----------------------------------------------------------------------


NOW = datetime(2028, 6, 15, 20, 0, tzinfo=UTC)


def backups(*moments: datetime) -> list[state.Backup]:
    return state.parse_backups(
        (f"ufc-{m.strftime(state.STAMP)}.db.gz", str(i)) for i, m in enumerate(moments)
    )


def kept(found, latest=None, cutoffs=()):
    drop = {b.name for b in state.to_prune(found, NOW, latest, cutoffs)}
    return sorted(b.taken_at for b in found if b.name not in drop)


def test_newest_per_day_within_30_days():
    day = NOW - timedelta(days=3)
    found = backups(day.replace(hour=1), day.replace(hour=19), day.replace(hour=23))
    assert kept(found) == [day.replace(hour=23)]


def test_newest_per_week_within_a_year_and_per_month_after():
    monday = datetime(2028, 1, 3, 19, tzinfo=UTC)  # ISO week 1 of 2028
    week = [monday + timedelta(days=d) for d in range(7)]
    old = [datetime(2026, 12, d, 19, tzinfo=UTC) for d in (1, 10, 31)]
    assert kept(backups(*week, *old)) == [
        datetime(2026, 12, 31, 19, tzinfo=UTC),
        week[-1],
    ]


def test_the_latest_and_the_last_before_each_cut_off_are_never_pruned():
    cutoff = datetime(2028, 1, 4, 10, tzinfo=UTC)
    monday = datetime(2028, 1, 3, 19, tzinfo=UTC)
    week = [monday + timedelta(days=d) for d in range(7)]
    found = backups(*week)
    assert kept(found) == [week[-1]]
    assert kept(found, found[2].name) == [week[2], week[-1]]
    assert kept(found, None, [cutoff]) == [week[0], week[-1]]  # last before the cut-off


def test_names_that_are_not_backups_are_ignored():
    assert state.parse_backups([("notes.txt", "1"), ("ufc-bad.db.gz", "2")]) == []


def test_redact_masks_every_secret_value():
    assert state.redact("key=abc tok=xyz", {"A": "abc", "B": "xyz", "C": ""}) == (
        "key=*** tok=***"
    )
