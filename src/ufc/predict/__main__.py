"""Command line for upcoming cards and predictions.

uv run python -m ufc.predict refresh   read cards from Wikipedia, predict with the
                                       approved model, publish the site's artifacts
                                       under data/publish/ (public/ and archive/)
uv run python -m ufc.predict show      print stored predictions (read-only)
uv run python -m ufc.predict matchup   predict a hypothetical bout (read-only, not stored)
uv run python -m ufc.predict verify    recompute current predictions; exact inputs (read-only)
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from datetime import UTC, date, datetime
from pathlib import Path

from ufc.db.connection import connect
from ufc.ingest import source
from ufc.models import registry
from ufc.predict import publish, show
from ufc.predict.refresh import RefreshResult, refresh
from ufc.predict.resolve import load_wikipedia_overrides, resolver_from_snapshot
from ufc.predict.verify import verify
from ufc.predict.wikipedia import DEFAULT_CACHE, Wikipedia, http_transport
from ufc.publish import gate
from ufc.publish.performance import DEFAULT_REPORTS


def print_summary(result: RefreshResult, publish_dir: Path) -> None:
    print(f"Refresh at {result.run_at}: {result.requests} Wikipedia request(s)")
    if result.stopped:
        print(f"STOPPED, nothing changed: {result.stopped}")
        return
    added = sum(len(c.added) for c in result.changes)
    cancelled = sum(len(c.cancelled) for c in result.changes)
    restored = sum(len(c.restored) for c in result.changes)
    print(
        f"Cards: {len(result.changes)} read, {added} bouts added, {cancelled} cancelled, "
        f"{restored} restored"
    )
    for page, error in result.event_errors.items():
        print(f"  NOT APPLIED {page}: {error}")
    s = result.staleness
    if s is not None:
        print(f"Dataset: last event {s.dataset_last_event}; staleness {s.status}")
        for m in s.missing:
            print(f"  missing: {m['name']} ({m['date']}), read: {m['read']}")
    if result.results is not None:
        for page, n in result.results.read.items():
            print(f"Wikipedia results (scoring only): {page}: {n} bout(s)")
        for page, error in result.results.errors.items():
            print(f"  RESULTS NOT READ {page}: {error}")
    for line in result.short_events:
        print(f"  DATA GAP, dataset has fewer bouts than Wikipedia: {line}")
    if result.backfill is not None:
        print(
            f"Attribute backfill: {result.backfill.fields_written} field(s) from "
            f"{result.backfill.pages_requested} article(s)"
        )
    if result.model_error:
        print(f"Predictions: none ({result.model_error})")
    elif result.predictions is not None:
        p = result.predictions
        print(
            f"Predictions with {result.model_version}: {len(p.made)} new, "
            f"{len(p.unchanged)} unchanged, {len(p.superseded)} superseded"
        )
    for provisional, fighter_id in result.linked:
        print(f"Linked {provisional} to dataset fighter {fighter_id}")
    if result.possible_veterans:
        print("Possible veterans: confirm or add an override")
        for v in result.possible_veterans:
            print(f"  {v.name} ({v.provisional_id}; {', '.join(v.weight_classes)}):")
            for fighter_id, name in v.candidates:
                print(f"    {name} {fighter_id}")
    if result.published:
        print(f"Published: {result.published.parent}")
        if result.archived:
            print(f"Archived {len(result.archived)} new snapshot(s):")
            for path in result.archived:
                print(f"  {path}")
        else:
            print("No card changed since its last archive snapshot.")
    else:
        print("Not published; the last good artifacts are unchanged:")
        for problem in result.publish_problems[:10]:
            print(f"  - {problem}")
    if result.live_counts:
        counts = ", ".join(f"{k} {v}" for k, v in result.live_counts.items() if v)
        print(f"Live record: {counts}")
    for line in result.disputed:
        print(f"!!! RESULT DISAGREEMENT, not scored until confirmed: {line}")

    path = publish_dir / gate.PUBLIC / gate.UPCOMING_FILE
    if not path.exists():
        return
    record = json.loads(path.read_text(encoding="utf-8"))
    if not record["events"]:
        return
    event = record["events"][0]
    print()
    print(
        f"Next card: {event['name']}, {event['date']} (Wikipedia rev {event['wikipedia_revision']})"
    )
    for bout in event["bouts"]:
        a, b = bout["fighter_a"], bout["fighter_b"]
        line = (
            f"  {a['name']} {show.pct(bout['p_fighter_a'])}  vs.  "
            f"{show.pct(bout['p_fighter_b'])} {b['name']}  [{bout['weight_class']}]"
        )
        print(line)
        for reason in bout["limited_data_reasons"]:
            print(f"      limited data: {reason}")
    for bout in event["unresolved_bouts"]:
        print(
            f"  UNRESOLVED {bout['fighter_a']['name']} vs. {bout['fighter_b']['name']}: "
            f"{bout['reason']}"
        )
    later = record["events"][1:]
    if later:
        counts = ", ".join(f"{e['name']} ({len(e['bouts'])})" for e in later)
        print(f"Later cards with predictions: {counts}")


def run_refresh(args: argparse.Namespace) -> int:
    if not args.db.exists():
        print(f"No database at {args.db}; run the ingest load first.", file=sys.stderr)
        return 1
    if not (args.snapshot / source.FIGHTER_TOTT_FILE).exists():
        print(
            f"No snapshot in {args.snapshot}; run the ingest fetch first.",
            file=sys.stderr,
        )
        return 1
    resolver = resolver_from_snapshot(args.snapshot, load_wikipedia_overrides())
    client = Wikipedia(http_transport(), args.cache)
    moment = datetime.now(UTC)
    conn = connect(args.db)
    try:
        result = refresh(
            conn,
            client,
            resolver,
            models_root=args.models,
            publish_dir=args.publish,
            today=moment.date(),
            now=moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
            reports_root=args.reports,
            odds_dir=args.odds,
        )
    finally:
        conn.close()
    print_summary(result, args.publish)
    return 0 if result.ok else 1


def _today() -> date:
    return date.today()


def _width(args: argparse.Namespace) -> int:
    return args.width or shutil.get_terminal_size((100, 24)).columns


def run_show(args: argparse.Namespace) -> int:
    try:
        conn = show.connect_readonly(args.db)
        try:
            lines = show.show(conn, _today(), args.event, args.all, _width(args))
        finally:
            conn.close()
    except show.ShowError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print("\n".join(lines).rstrip())
    return 0


def run_matchup(args: argparse.Namespace) -> int:
    try:
        on = date.fromisoformat(args.date) if args.date else _today()
    except ValueError:
        print(f"--date must be YYYY-MM-DD, got {args.date!r}", file=sys.stderr)
        return 1
    if not (args.snapshot / source.FIGHTER_TOTT_FILE).exists():
        print(
            f"No snapshot in {args.snapshot}; run the ingest fetch first.",
            file=sys.stderr,
        )
        return 1
    try:
        resolver = resolver_from_snapshot(args.snapshot, load_wikipedia_overrides())
        conn = show.connect_readonly(args.db)
        try:
            result = show.predict_matchup(
                conn,
                resolver,
                args.models,
                args.fighter_a,
                args.fighter_b,
                on,
                args.weight_class,
            )
        finally:
            conn.close()
    except show.ShowError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print("\n".join(show.format_hypothetical(result, _width(args))))
    return 0


def run_verify(args: argparse.Namespace) -> int:
    try:
        conn = show.connect_readonly(args.db)
        try:
            report = verify(conn, args.models, _today())
        finally:
            conn.close()
    except (show.ShowError, registry.RegistryError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print("\n".join(report.lines()))
    return 0 if report.ok else 1


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    parser = argparse.ArgumentParser(
        prog="python -m ufc.predict", description=__doc__.split("\n")[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser(
        "refresh", help="read cards, predict, write the JSON dump"
    )
    cmd.add_argument("--db", type=Path, default=Path("data/ufc.db"))
    cmd.add_argument("--snapshot", type=Path, default=Path("data/external/greco"))
    cmd.add_argument("--models", type=Path, default=registry.DEFAULT_ROOT)
    cmd.add_argument("--publish", type=Path, default=publish.DEFAULT_DIR)
    cmd.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    cmd.add_argument(
        "--reports",
        type=Path,
        default=DEFAULT_REPORTS,
        help="where to find the approved model's evaluation records",
    )
    cmd.add_argument(
        "--odds",
        type=Path,
        default=Path("data/odds/raw"),
        help="stored odds snapshots (ufc.odds snapshot) for the market fields",
    )
    shown = commands.add_parser("show", help="print stored predictions (read-only)")
    shown.add_argument("--db", type=Path, default=Path("data/ufc.db"))
    shown.add_argument(
        "--width", type=int, default=None, help="default: terminal width"
    )
    which = shown.add_mutually_exclusive_group()
    which.add_argument("--event", help="event name (exact, else a substring)")
    which.add_argument("--all", action="store_true", help="every stored upcoming card")
    hyp = commands.add_parser(
        "matchup", help="predict a hypothetical bout; nothing is stored"
    )
    hyp.add_argument("fighter_a")
    hyp.add_argument("fighter_b")
    hyp.add_argument("--date", help="YYYY-MM-DD, default today")
    hyp.add_argument(
        "--weight-class", help="default: the division they share most recently"
    )
    hyp.add_argument("--db", type=Path, default=Path("data/ufc.db"))
    hyp.add_argument("--snapshot", type=Path, default=Path("data/external/greco"))
    hyp.add_argument("--models", type=Path, default=registry.DEFAULT_ROOT)
    hyp.add_argument("--width", type=int, default=None, help="default: terminal width")
    ver = commands.add_parser(
        "verify", help="check this machine reproduces the current predictions"
    )
    ver.add_argument("--db", type=Path, default=Path("data/ufc.db"))
    ver.add_argument("--models", type=Path, default=registry.DEFAULT_ROOT)
    args = parser.parse_args(argv)
    if args.command == "verify":
        return run_verify(args)
    if args.command == "show":
        return run_show(args)
    if args.command == "matchup":
        return run_matchup(args)
    return run_refresh(args)


if __name__ == "__main__":
    sys.exit(main())
