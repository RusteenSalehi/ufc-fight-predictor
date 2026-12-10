"""uv run python -m ufc.odds snapshot   one MMA h2h call, raw response stored in data/odds/raw/.
uv run python -m ufc.odds match      read-only: how stored snapshots match our bouts (D72).
uv run python -m ufc.odds explore    read-only, exploratory: one card against one book's early line.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from ufc.odds import capture
from ufc.odds import match as odds


def run_match(args: argparse.Namespace) -> int:
    """Print matches, partial and ambiguous feed bouts, and each card's closing
    status. Opens the database read-only and writes nothing."""
    from ufc.predict.resolve import load_wikipedia_overrides, resolver_from_snapshot
    from ufc.predict.show import ShowError, connect_readonly

    try:
        snapshots = odds.load_snapshots(args.dir)
        conn = connect_readonly(args.db)
    except (odds.OddsDataError, ShowError) as exc:
        print(f"Cannot match: {exc}", file=sys.stderr)
        return 1
    try:
        links = dict(
            conn.execute("SELECT provisional_id, fighter_id FROM provisional_fighters")
        )
        names = dict(conn.execute("SELECT event_key, name FROM upcoming_events"))
        matcher = odds.Matcher(
            odds.read_our_bouts(conn),
            resolver_from_snapshot(args.snapshot, load_wikipedia_overrides()),
            links,
            odds.load_odds_overrides(),
        )
    finally:
        conn.close()
    book = odds.OddsBook.build(snapshots, matcher)
    for m in book.matches:
        print(
            f"{m.snapshot.name} (received {m.snapshot.taken_at:%Y-%m-%d %H:%M}Z): "
            f"{len(m.snapshot.bouts)} feed bouts, {len(m.hits)} matched, "
            f"{len(m.ambiguous)} ambiguous, {len(m.partial)} partial"
        )
    latest = book.matches[-1] if book.matches else None
    for label, rows in (
        ("Ambiguous", latest.ambiguous if latest else []),
        (
            "Partial (one name matched; an override may be needed)",
            latest.partial if latest else [],
        ),
    ):
        if rows:
            print(f"\n{label}, latest snapshot:")
            for feed, ids in rows:
                ours = "; ".join(
                    f"{matcher.bouts[i].a.name} vs {matcher.bouts[i].b.name}"
                    for i in ids
                )
                print(
                    f"  feed: {feed.home} vs {feed.away} ({feed.commence:%Y-%m-%d})"
                    f"   ours: {ours}"
                )
    print("\nCards (closing line as pre-registered):")
    for key in sorted({b.event_key for b in matcher.bouts.values()}):
        start = book.card_start(key)
        if start is None:
            continue
        lines = [
            book.closing(b) for b, ob in matcher.bouts.items() if ob.event_key == key
        ]
        reasons = Counter(
            x.reason if isinstance(x, odds.Excluded) else "closing line" for x in lines
        )
        print(
            f"  {names.get(key, key)}: starts {start:%Y-%m-%d %H:%M}Z; "
            + ", ".join(f"{k} {v}" for k, v in sorted(reasons.items()))
        )
        details = {x.detail for x in lines if isinstance(x, odds.Excluded)}
        if len(details) == 1:
            print(f"    {details.pop()}")
    return 0


def run_explore(args: argparse.Namespace) -> int:
    """Exploratory report; opens the database read-only and writes nothing."""
    from datetime import date

    from ufc.odds import explore
    from ufc.predict.resolve import load_wikipedia_overrides, resolver_from_snapshot
    from ufc.predict.show import ShowError, connect_readonly
    from ufc.predict.staleness import dataset_last_event
    from ufc.publish import live

    try:
        snapshots = odds.load_snapshots(args.dir)
        conn = connect_readonly(args.db)
    except (odds.OddsDataError, ShowError) as exc:
        print(f"Cannot explore: {exc}", file=sys.stderr)
        return 1
    try:
        bouts, predictions, results, links, wikipedia = live.read_live_inputs(conn)
        last = dataset_last_event(conn)
        matcher = odds.Matcher(
            odds.read_our_bouts(conn),
            resolver_from_snapshot(args.snapshot, load_wikipedia_overrides()),
            dict(
                conn.execute(
                    "SELECT provisional_id, fighter_id FROM provisional_fighters"
                )
            ),
            odds.load_odds_overrides(),
        )
    finally:
        conn.close()
    day = date.fromisoformat(args.event_date)
    outcomes = live.score_live(
        bouts,
        predictions,
        results,
        links,
        last,
        date.today(),
        wikipedia,
        live.load_confirmations(),
    )
    book = odds.OddsBook.build(snapshots, matcher)
    for line in explore.labeled(explore.report(outcomes, book, day, args.book)):
        print(line)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ufc.odds")
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot", help="one call to the MMA h2h market")
    snap.add_argument(
        "--regions", default="us,eu", help="comma list; each region costs 1 credit"
    )
    snap.add_argument("--out", type=Path, default=capture.DEFAULT_DIR)
    found = sub.add_parser(
        "match", help="read-only: match stored snapshots to our bouts"
    )
    found.add_argument("--dir", type=Path, default=capture.DEFAULT_DIR)
    found.add_argument("--db", type=Path, default=Path("data/ufc.db"))
    found.add_argument("--snapshot", type=Path, default=Path("data/external/greco"))
    ex = sub.add_parser(
        "explore", help="read-only, EXPLORATORY: one card against one book's early line"
    )
    ex.add_argument("--event-date", required=True, help="YYYY-MM-DD")
    ex.add_argument(
        "--book", default="pinnacle", help="one bookmaker key, never best-of"
    )
    ex.add_argument(
        "--snapshot-choice",
        dest="choice",
        default="latest-before-card",
        choices=["latest-before-card"],
    )
    ex.add_argument("--dir", type=Path, default=capture.DEFAULT_DIR)
    ex.add_argument("--db", type=Path, default=Path("data/ufc.db"))
    ex.add_argument("--snapshot", type=Path, default=Path("data/external/greco"))
    args = parser.parse_args(argv)
    if args.command == "match":
        return run_match(args)
    if args.command == "explore":
        return run_explore(args)

    try:
        key = capture.load_key()
        snapshot = capture.take_snapshot(key, out_dir=args.out, regions=args.regions)
    except capture.OddsError as exc:
        print(f"Not captured: {exc}", file=sys.stderr)
        return 1
    s = capture.summarize(snapshot.body)
    c = snapshot.meta["credit_headers"]
    print(f"Saved {snapshot.raw_path} (+ {snapshot.meta_path.name})")
    print(
        f"Credits: used {c['x-requests-used']}, remaining {c['x-requests-remaining']}, last call cost {c['x-requests-last']}"
    )
    print(f"Events: {s['events']}; with a moneyline: {s['with_moneyline']}")
    print(
        "Bookmakers (events carried): "
        + (", ".join(f"{k} {v}" for k, v in s["bookmakers"].items()) or "none")
    )
    print(
        "Start times (events): "
        + ", ".join(f"{k} x{v}" for k, v in s["commence_times"].items())
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
