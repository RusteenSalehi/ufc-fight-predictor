"""The pipeline's state in a private GitHub repo (DECISIONS D82).

``data/`` is a checkout of the state repo: models, reports, raw odds and the
published files are committed; the database is a gzipped release asset that
``db.json`` names. Before any state is saved, ``check`` compares the backup
taken at the start of the run with the new database, and the checkout with its
last commit. Nothing is saved, and nothing deployed, if it finds a problem.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import re
import shutil
import sqlite3
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from ufc.db.connection import init_schema
from ufc.predict.staleness import dataset_last_event
from ufc.publish.live import LiveOutcome, live_cutoff, read_live_inputs, score_live

logger = logging.getLogger(__name__)

POINTER = "db.json"
BACKUPS = "backups"
# Replaced whole, or per event, by design: a smaller count is not a loss (D82).
EXEMPT_TABLES = frozenset({"ingest_issues", "source_files", "wikipedia_results"})
# Replaced per bout when upstream corrects a bout; bounded instead of exempt.
STATS_TABLES = ("bout_round_stats", "bout_fighter_stats")
MAX_STATS_DROP = 0.01
SUPERSEDE_COLUMNS = ("superseded_at", "superseded_reason")
SETTLED = ("scored", "no_result")
NAME = re.compile(r"^ufc-(\d{8}T\d{6}Z)\.db(\.gz)?$")
STAMP = "%Y%m%dT%H%M%SZ"


class StateError(RuntimeError):
    pass


# --- the check -----------------------------------------------------------------------


def _open(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _columns(conn: sqlite3.Connection) -> dict[str, tuple[str, ...]]:
    tables = [
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    return {
        t: tuple(r[1] for r in conn.execute(f"PRAGMA table_info({t})")) for t in tables
    }


def _expected_columns() -> dict[str, tuple[str, ...]]:
    conn = sqlite3.connect(":memory:")
    init_schema(conn)
    return _columns(conn)


def _count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def _live(
    conn: sqlite3.Connection, confirmed: frozenset[str]
) -> dict[str, LiveOutcome]:
    bouts, predictions, results, links, wikipedia = read_live_inputs(conn)
    outcomes = score_live(
        bouts,
        predictions,
        results,
        links,
        dataset_last_event(conn),
        date.max,  # every bout, so a future card's pick is compared too
        wikipedia,
        confirmed,
    )
    return {o.bout.bout_id: o for o in outcomes}


def _pick(o: LiveOutcome | None) -> tuple[int | None, bool]:
    """Which prediction the live record scores, and whether it was off the card."""
    if o is None:
        return (None, False)
    return (
        o.prediction.prediction_id if o.prediction else None,
        o.status == "cancelled",
    )


def _settled(o: LiveOutcome | None) -> tuple[str, str | None] | None:
    if o is None or o.status not in SETTLED:
        return None
    return (o.status, o.to_dict()["outcome"])


def check_db(
    before: Path, after: Path, frozen_before: datetime, confirmed: frozenset[str]
) -> list[str]:
    """Problems between the backup and the new database. Live picks are frozen
    for events whose cut-off was at or before ``frozen_before`` (the run's start)."""
    old, new = _open(before), _open(after)
    try:
        problems = [
            f"integrity_check: {r[0]}"
            for r in new.execute("PRAGMA integrity_check")
            if r[0] != "ok"
        ]
        columns = _columns(new)
        if columns != _expected_columns():
            problems.append("schema: tables or columns differ from schema.sql")
            return problems  # the checks below assume the schema

        # Predictions: never deleted or edited; superseded once, NULL to a value (D53).
        names = columns["predictions"]
        stored = {
            r["prediction_id"]: r for r in new.execute("SELECT * FROM predictions")
        }
        for row in old.execute("SELECT * FROM predictions"):
            pid = row["prediction_id"]
            now = stored.get(pid)
            if now is None:
                problems.append(f"prediction {pid}: deleted")
                continue
            for c in names:
                if row[c] == now[c]:
                    continue
                if c in SUPERSEDE_COLUMNS and row[c] is None:
                    continue
                problems.append(f"prediction {pid}: {c} changed")

        # Row counts.
        for table in sorted(_columns(old)):
            if table in EXEMPT_TABLES:
                continue
            was, now_n = _count(old, table), _count(new, table)
            if table in STATS_TABLES:
                if now_n < was * (1 - MAX_STATS_DROP):
                    problems.append(f"{table}: {was} rows fell to {now_n} (over 1%)")
                had = {
                    r[0] for r in old.execute(f"SELECT DISTINCT bout_id FROM {table}")
                }
                has = {
                    r[0] for r in new.execute(f"SELECT DISTINCT bout_id FROM {table}")
                }
                for bout in sorted(had - has):
                    problems.append(f"{table}: bout {bout} had stats and has none")
            elif now_n < was:
                problems.append(f"{table}: {was} rows fell to {now_n}")

        # The live record: past cut-offs keep their pick; settled outcomes stay.
        old_live, new_live = _live(old, confirmed), _live(new, confirmed)
        for bout_id in sorted(old_live.keys() | new_live.keys()):
            o, n = old_live.get(bout_id), new_live.get(bout_id)
            event_date = (o or n).bout.event_date  # type: ignore[union-attr]
            if live_cutoff(event_date) <= frozen_before and _pick(o) != _pick(n):
                problems.append(
                    f"live record, bout {bout_id}: the scored prediction changed after "
                    f"the cut-off ({_pick(o)} -> {_pick(n)})"
                )
            was_settled = _settled(o)
            if was_settled is None or _settled(n) == was_settled:
                continue
            if (n is not None and n.status == "disputed") or bout_id in confirmed:
                continue
            problems.append(
                f"live record, bout {bout_id}: outcome {was_settled} changed to "
                f"{_settled(n) or (n.status if n else 'missing')} outside the disputed flow"
            )
        return problems
    finally:
        old.close()
        new.close()


def _git(state: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=state, check=True, capture_output=True, text=True
        ).stdout
    except subprocess.CalledProcessError as exc:
        raise StateError(f"git {' '.join(args)}: {exc.stderr.strip()}") from exc


def pull(state: Path) -> None:
    _git(state, "pull", "--ff-only")


def is_checkout(state: Path) -> bool:
    return (state / ".git").exists()


def check_files(state: Path) -> list[str]:
    """Changes in the checkout since its last commit that a run may not make."""
    problems = []
    out = _git(state, "status", "--porcelain=v1", "-z", "--untracked-files=all")
    for entry in filter(None, out.split("\0")):
        code, path = entry[:2], entry[3:]
        new = code == "??"
        if path == POINTER or path.startswith("publish/public/"):
            continue
        if path.startswith(("publish/archive/", "odds/raw/")):
            if not new:
                problems.append(
                    f"{path}: changed or deleted ({code.strip()}); append only"
                )
        elif path.startswith(("models/", "reports/")):
            problems.append(
                f"{path}: a scheduled run may not change models/ or reports/"
            )
        else:
            problems.append(f"{path}: unexpected change ({code.strip()})")
    return problems


def check(
    state: Path,
    db: Path,
    before: Path | None,
    confirmed: frozenset[str],
    frozen_before: datetime | None = None,
) -> list[str]:
    problems = []
    if before is not None:
        if not db.exists():
            return [f"{db}: missing after the run"]
        if frozen_before is None:
            frozen_before = datetime.fromtimestamp(before.stat().st_mtime, UTC)
        problems += check_db(before, db, frozen_before, confirmed)
    if is_checkout(state):
        problems += check_files(state)
    return problems


# --- save and load -------------------------------------------------------------------


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_pointer(state: Path) -> dict | None:
    path = state / POINTER
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _gh(state: Path, *args: str) -> str:
    try:
        return subprocess.run(
            ["gh", *args], cwd=state, check=True, capture_output=True, text=True
        ).stdout
    except subprocess.CalledProcessError as exc:
        raise StateError(f"gh {args[0]}: {exc.stderr.strip()}") from exc


def save(state: Path, db: Path, now: datetime, run_url: str | None = None) -> str:
    """Upload the database if it changed, commit, push. The caller has checked."""
    pointer = read_pointer(state)
    if db.exists() and (pointer is None or pointer.get("sha256") != sha256(db)):
        name = f"ufc-{now.strftime(STAMP)}.db.gz"
        release = f"db-{now:%Y-%m}"
        gz = state / BACKUPS / name
        gz.parent.mkdir(parents=True, exist_ok=True)
        with db.open("rb") as src, gzip.open(gz, "wb") as dst:
            shutil.copyfileobj(src, dst)
        try:
            _gh(state, "release", "view", release)
        except StateError:
            notes = "Database backups (ufc-<UTC time>.db.gz); db.json names the current one."
            _gh(
                state,
                "release",
                "create",
                release,
                "--title",
                release,
                "--notes",
                notes,
            )
        _gh(state, "release", "upload", release, str(gz))
        pointer = {
            "release": release,
            "asset": name,
            "sha256": sha256(db),
            "sha256_gz": sha256(gz),
            "bytes": db.stat().st_size,
            "saved_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "run": run_url,
        }
        (state / POINTER).write_text(
            json.dumps(pointer, indent=2) + "\n", encoding="utf-8"
        )
        logger.info("uploaded %s to release %s", name, release)
    _git(state, "add", "--all")
    if not _git(state, "status", "--porcelain"):
        logger.info("state unchanged; nothing to commit")
        return "unchanged"
    _git(state, "commit", "-q", "-m", f"State at {now:%Y-%m-%dT%H:%M:%SZ}")
    _git(state, "push", "origin", "HEAD")  # fast-forward only: never --force
    logger.info("state committed and pushed")
    return "saved"


def load(state: Path, db: Path, now: datetime) -> str:
    """Put the database ``db.json`` names at ``db``, checked against its hashes.
    A different local database is moved to ``backups/``, never overwritten."""
    pointer = read_pointer(state)
    if pointer is None:
        raise StateError(f"no {POINTER} in {state}")
    if db.exists():
        if sha256(db) == pointer["sha256"]:
            return "current"
        kept = state / BACKUPS / f"ufc-{now.strftime(STAMP)}.db"
        kept.parent.mkdir(parents=True, exist_ok=True)
        db.rename(kept)
        logger.info("kept the local database as %s", kept)
    folder = state / BACKUPS / "download"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    _gh(
        state,
        "release",
        "download",
        pointer["release"],
        "-p",
        pointer["asset"],
        "-D",
        str(folder),
    )
    gz = folder / pointer["asset"]
    if sha256(gz) != pointer["sha256_gz"]:
        raise StateError(f"{pointer['asset']}: SHA-256 differs from {POINTER}")
    tmp = db.with_suffix(".db.part")
    with gzip.open(gz, "rb") as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    if sha256(tmp) != pointer["sha256"]:
        tmp.unlink()
        raise StateError(f"{pointer['asset']}: unpacked SHA-256 differs from {POINTER}")
    tmp.rename(db)
    shutil.rmtree(folder)
    return "loaded"


# --- retention -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Backup:
    name: str
    taken_at: datetime
    ref: str  # an asset ID or a local path


def parse_backups(items: Iterable[tuple[str, str]]) -> list[Backup]:
    """(name, ref) pairs; names that are not ``ufc-<UTC time>.db[.gz]`` are ignored."""
    out = []
    for name, ref in items:
        if m := NAME.match(name):
            taken = datetime.strptime(m.group(1), STAMP).replace(tzinfo=UTC)
            out.append(Backup(name, taken, ref))
    return out


def to_prune(
    backups: Iterable[Backup],
    now: datetime,
    latest: str | None,
    cutoffs: Iterable[datetime],
) -> list[Backup]:
    """The backups the retention rule drops: keep the latest, the last one taken
    at or before each live cut-off, then the newest per day for 30 days, per
    ISO week for a year, and per month after that."""
    backups = sorted(backups, key=lambda b: b.taken_at, reverse=True)
    keep = {latest}
    for cutoff in cutoffs:
        before = next((b for b in backups if b.taken_at <= cutoff), None)
        if before is not None:
            keep.add(before.name)
    seen: set[tuple] = set()
    for b in backups:  # newest first, so the first of each period is kept
        age = now - b.taken_at
        if age <= timedelta(days=30):
            period: tuple = ("day", b.taken_at.date())
        elif age <= timedelta(days=365):
            period = ("week", *b.taken_at.isocalendar()[:2])
        else:
            period = ("month", b.taken_at.year, b.taken_at.month)
        if period not in seen:
            seen.add(period)
            keep.add(b.name)
    return [b for b in backups if b.name not in keep]


def event_cutoffs(db: Path) -> list[datetime]:
    conn = _open(db)
    try:
        return [
            live_cutoff(date.fromisoformat(r[0]))
            for r in conn.execute("SELECT DISTINCT date FROM upcoming_events")
        ]
    finally:
        conn.close()


def release_backups(state: Path) -> list[Backup]:
    jq = ".[] | .assets[] | [.name, (.id | tostring)] | @tsv"
    out = _gh(state, "api", "repos/{owner}/{repo}/releases", "--paginate", "--jq", jq)
    return parse_backups(tuple(line.split("\t")) for line in out.splitlines() if line)  # type: ignore[misc]


def prune(
    state: Path, db: Path, now: datetime, *, local: bool, dry_run: bool
) -> list[str]:
    """Delete backups the retention rule drops: release assets, or with ``local``
    the files in ``backups/``. Returns their names."""
    if local:
        folder = state / BACKUPS
        found = parse_backups((p.name, str(p)) for p in folder.glob("ufc-*"))
        latest = None
    else:
        found = release_backups(state)
        latest = (read_pointer(state) or {}).get("asset")
    drop = to_prune(found, now, latest, event_cutoffs(db) if db.exists() else [])
    for b in drop:
        if dry_run:
            continue
        if local:
            Path(b.ref).unlink()
        else:
            _gh(
                state,
                "api",
                "-X",
                "DELETE",
                f"repos/{{owner}}/{{repo}}/releases/assets/{b.ref}",
            )
    return [b.name for b in drop]


def redact(text: str, secrets: Mapping[str, str]) -> str:
    for value in secrets.values():
        if value:
            text = text.replace(value, "***")
    return text
