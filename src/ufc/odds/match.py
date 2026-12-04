"""Stored odds snapshots matched to our bouts, and the pre-registered closing
line (docs/ML_REQUIREMENTS.md, "Betting evaluation"; DECISIONS D62, D72).

Snapshots are the raw files ``capture.take_snapshot`` wrote. Each is checked
against its sidecar's SHA-256 before it is read; a file that fails is an
error for the whole set, never skipped, because skipping one could make an
earlier snapshot the "closing" one.

**Matching.** The feed lists every MMA bout it prices, one event per bout.
A feed bout matches one of ours when its start time's UTC date is within a
day of our event date and each of its two names matches a different side of
our bout. A name matches a side through, in order:

1. ``odds_overrides.csv``: a name as the feed writes it, mapped to a dataset
   ID or a provisional fighter's reference, with evidence;
2. the card's own name or linked article title, compared by ``name_key``
   (accents, case and punctuation ignored, as everywhere);
3. the ingest's resolver (its overrides and Wikipedia's, a name of exactly
   one profile, a shared name settled by our bout's weight class) giving the
   side's dataset ID.

No fuzzy matching (D17). A feed bout that matches two of ours, or one of
ours matched by two feed bouts in a snapshot, is ambiguous and not used. A
feed bout with only one matching name is reported as partial: usually a
spelling that needs an override.

**Closing line.** A card starts at the earliest start time among the feed
bouts that name one of its fighters (matched, ambiguous or partial), each
taken from the latest snapshot that lists it; counting the uncertain ones
can only make the start, and so the close, earlier. The closing
snapshot is the last one received at or before that moment; if it is more
than 24 hours older, or the bout has no unique match or no Pinnacle price in
it, the bout is excluded with that reason. No price is ever taken from
another snapshot or another book.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from importlib import resources
from pathlib import Path

from ufc.ingest.identity import FighterResolver, Override, load_overrides
from ufc.ingest.parsing import name_key
from ufc.odds.betting import REFERENCE_BOOK, SOURCE, Excluded, Price, no_vig
from ufc.publish.artifacts import dataset_id
from ufc.publish.live import parse_moment
from ufc.publish.schemas import fair_moneyline

MAX_CLOSING_AGE = timedelta(hours=24)
DATE_WINDOW = timedelta(days=1)

_DISAMBIGUATION = re.compile(r"\s*\([^()]*\)\s*$")


class OddsDataError(ValueError):
    """A stored snapshot is missing its sidecar, fails its hash or is malformed."""


# --- snapshots -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FeedBout:
    event_id: str
    commence: datetime
    home: str
    away: str
    pinnacle: dict[str, float] | None  # American price by outcome name
    books: Mapping[str, dict[str, float]] = field(default_factory=dict)  # every book


@dataclass(frozen=True, slots=True)
class Snapshot:
    name: str
    taken_at: datetime  # the sidecar's received_at: no price in it is later
    bouts: tuple[FeedBout, ...]


def _valid_american(value) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(value)
        and abs(value) >= 100
    )


def _book_prices(
    event: Mapping, key: str, home: str, away: str
) -> dict[str, float] | None:
    """One book's h2h prices if they name exactly the two fighters with valid
    American prices; otherwise ``None`` (the bout then has no price there)."""
    for book in event.get("bookmakers") or ():
        if book.get("key") != key:
            continue
        for market in book.get("markets") or ():
            if market.get("key") != "h2h":
                continue
            outcomes = market.get("outcomes") or ()
            prices = {o.get("name"): o.get("price") for o in outcomes}
            if (
                len(outcomes) == 2
                and set(prices) == {home, away}
                and all(_valid_american(v) for v in prices.values())
            ):
                return {k: float(v) for k, v in prices.items()}
    return None


def parse_snapshot(name: str, body: bytes, meta: Mapping) -> Snapshot:
    if hashlib.sha256(body).hexdigest() != meta.get("raw_sha256"):
        raise OddsDataError(f"{name}: content does not match its sidecar's SHA-256")
    try:
        taken_at = parse_moment(meta["received_at"])
        events = json.loads(body)
        if not isinstance(events, list):
            raise TypeError("top level is not a list")
        bouts = []
        for ev in events:
            home, away = ev["home_team"], ev["away_team"]
            if not (isinstance(home, str) and isinstance(away, str)) or home == away:
                raise TypeError(f"event {ev.get('id')!r} has bad team names")
            keys = {b.get("key") for b in ev.get("bookmakers") or ()}
            books = {
                k: p
                for k in sorted(x for x in keys if isinstance(x, str))
                if (p := _book_prices(ev, k, home, away))
            }
            bouts.append(
                FeedBout(
                    str(ev["id"]),
                    parse_moment(ev["commence_time"]),
                    home,
                    away,
                    _book_prices(ev, REFERENCE_BOOK, home, away),
                    books,
                )
            )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise OddsDataError(f"{name}: malformed snapshot ({exc})") from None
    return Snapshot(name, taken_at, tuple(bouts))


def load_snapshots(directory: Path | None) -> list[Snapshot]:
    """Every stored snapshot, oldest first. ``[]`` if there is no directory."""
    if directory is None or not directory.is_dir():
        return []
    out = []
    for raw in sorted(directory.glob("*.json")):
        if raw.name.endswith(".meta.json"):
            continue
        sidecar = raw.with_name(f"{raw.stem}.meta.json")
        try:
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise OddsDataError(f"{raw.name}: unreadable sidecar ({exc})") from None
        out.append(parse_snapshot(raw.name, raw.read_bytes(), meta))
    return sorted(out, key=lambda s: (s.taken_at, s.name))


# --- our bouts -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Side:
    name: str
    page: str | None
    ref: str | None


@dataclass(frozen=True, slots=True)
class OurBout:
    bout_id: str
    event_key: str
    event_date: date
    weight_class: str | None
    a: Side
    b: Side


def read_our_bouts(conn: sqlite3.Connection) -> list[OurBout]:
    """Every upcoming bout, cancelled ones included (the pairing is what
    matters; a cancelled bout is never scored or published anyway)."""
    return [
        OurBout(
            r["bout_id"],
            r["event_key"],
            date.fromisoformat(r["date"]),
            r["weight_class"],
            Side(r["name_a"], r["page_a"], r["fighter_a_ref"]),
            Side(r["name_b"], r["page_b"], r["fighter_b_ref"]),
        )
        for r in conn.execute(
            """SELECT b.*, e.date FROM upcoming_bouts b
               JOIN upcoming_events e USING (event_key)"""
        )
    ]


def load_odds_overrides(path: Path | None = None) -> list[Override]:
    """Names as the odds feed writes them; ``fighter_id`` is a dataset ID or
    a provisional reference, ``fight_id`` an upcoming bout ID if set."""
    if path is None:
        path = Path(str(resources.files("ufc.odds").joinpath("odds_overrides.csv")))
    return load_overrides(path)


# --- matching ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Hit:
    feed: FeedBout
    swapped: bool  # True if the feed's home fighter is our fighter B


@dataclass(slots=True)
class SnapshotMatch:
    snapshot: Snapshot
    hits: dict[str, list[Hit]] = field(default_factory=dict)  # by our bout ID
    ambiguous: list[tuple[FeedBout, list[str]]] = field(default_factory=list)
    partial: list[tuple[FeedBout, list[str]]] = field(default_factory=list)

    def starts(self, bout_id: str) -> list[datetime]:
        """Start times of every feed bout that names a fighter of this bout:
        matched, ambiguous or partial. Used only for the card's start."""
        return [h.feed.commence for h in self.hits.get(bout_id, [])] + [
            feed.commence
            for feed, ids in (*self.ambiguous, *self.partial)
            if bout_id in ids
        ]


class Matcher:
    def __init__(
        self,
        bouts: Iterable[OurBout],
        resolver: FighterResolver,
        links: Mapping[str, str | None],
        overrides: Iterable[Override] = (),
    ) -> None:
        self.bouts = {b.bout_id: b for b in bouts}
        self._by_date: dict[date, list[OurBout]] = defaultdict(list)
        for b in self.bouts.values():
            self._by_date[b.event_date].append(b)
        self._resolver = resolver
        self._links = links
        self._overrides = {
            (name_key(o.name), o.fight_id): o.fighter_id for o in overrides
        }

    def names_side(self, name: str, bout: OurBout, side: Side) -> bool:
        key = name_key(name)
        target = dataset_id(side.ref, self._links)
        for k in ((key, bout.bout_id), (key, None)):
            if k in self._overrides:
                ref = self._overrides[k]
                return ref == side.ref or (target is not None and ref == target)
        own = {name_key(side.name)}
        if side.page:
            own.add(name_key(_DISAMBIGUATION.sub("", side.page)))
        if key in own:
            return True
        if target is None:
            return False
        return (
            self._resolver.resolve(name, bout.bout_id, bout.weight_class).fighter_id
            == target
        )

    def candidates(self, commence: datetime) -> list[OurBout]:
        day = commence.date()
        return [
            b
            for offset in (-DATE_WINDOW, timedelta(0), DATE_WINDOW)
            for b in self._by_date.get(day + offset, ())
        ]

    def match(self, snapshot: Snapshot) -> SnapshotMatch:
        out = SnapshotMatch(snapshot)
        for feed in snapshot.bouts:
            hits, partial = [], []
            for bout in self.candidates(feed.commence):
                ha, hb = (self.names_side(feed.home, bout, s) for s in (bout.a, bout.b))
                aa, ab = (self.names_side(feed.away, bout, s) for s in (bout.a, bout.b))
                straight, crossed = ha and ab, hb and aa
                if straight or crossed:
                    hits.append(
                        (bout.bout_id, crossed and not straight, straight and crossed)
                    )
                elif ha or hb or aa or ab:
                    partial.append(bout.bout_id)
            if len(hits) == 1 and not hits[0][2]:
                bout_id, swapped, _ = hits[0]
                out.hits.setdefault(bout_id, []).append(Hit(feed, swapped))
            elif hits:
                out.ambiguous.append((feed, [h[0] for h in hits]))
            elif partial:
                out.partial.append((feed, partial))
        return out


# --- prices --------------------------------------------------------------------------


def price_in(
    m: SnapshotMatch, bout_id: str, book: str = REFERENCE_BOOK
) -> Price | Excluded:
    """The bout's price at ``book`` in one snapshot. Only the exploratory report
    passes another book than Pinnacle; the pre-registered paths never do."""
    hits = m.hits.get(bout_id, [])
    name = m.snapshot.name
    if len(hits) > 1 or any(bout_id in ids for _, ids in m.ambiguous):
        return Excluded("ambiguous", f"more than one possible match in {name}")
    if not hits:
        return Excluded("unmatched", f"no feed bout matched in {name}")
    hit = hits[0]
    prices = hit.feed.pinnacle if book == REFERENCE_BOOK else hit.feed.books.get(book)
    if prices is None:
        reason = "no_pinnacle_price" if book == REFERENCE_BOOK else "no_book_price"
        label = "Pinnacle" if book == REFERENCE_BOOK else book
        return Excluded(reason, f"no {label} moneyline in {name}")
    a_name, b_name = (
        (hit.feed.away, hit.feed.home)
        if hit.swapped
        else (hit.feed.home, hit.feed.away)
    )
    ml_a, ml_b = prices[a_name], prices[b_name]
    p_a, p_b, overround = no_vig(ml_a, ml_b)
    return Price(
        name, m.snapshot.taken_at, hit.feed.commence, ml_a, ml_b, p_a, p_b, overround
    )


@dataclass(slots=True)
class OddsBook:
    """Every snapshot matched to our bouts; answers closing and latest prices."""

    matches: list[SnapshotMatch]  # oldest first
    bouts: Mapping[str, OurBout]
    _starts: dict[str, datetime | None] = field(default_factory=dict)

    @classmethod
    def build(cls, snapshots: Sequence[Snapshot], matcher: Matcher) -> OddsBook:
        return cls([matcher.match(s) for s in snapshots], matcher.bouts)

    def card_start(self, event_key: str) -> datetime | None:
        """The earliest start among the card's bouts in the feed, each from
        the latest snapshot that lists it. Partial and ambiguous matches
        count here: an earlier start can only move the close earlier."""
        if event_key in self._starts:
            return self._starts[event_key]
        starts = []
        for bout_id, bout in self.bouts.items():
            if bout.event_key != event_key:
                continue
            for m in reversed(self.matches):
                if times := m.starts(bout_id):
                    starts.append(min(times))
                    break
        self._starts[event_key] = min(starts, default=None)
        return self._starts[event_key]

    def closing(self, bout_id: str) -> Price | Excluded:
        bout = self.bouts.get(bout_id)
        start = self.card_start(bout.event_key) if bout else None
        if start is None:
            return Excluded("unmatched", "no bout of the card matched in any snapshot")
        before = [m for m in self.matches if m.snapshot.taken_at <= start]
        if not before:
            return Excluded(
                "no_snapshot_before_start",
                f"no snapshot at or before {start:%Y-%m-%dT%H:%MZ}",
            )
        last = before[-1]
        if start - last.snapshot.taken_at > MAX_CLOSING_AGE:
            return Excluded(
                "stale_snapshot",
                f"last snapshot before the start ({last.snapshot.name}) is "
                f"{(start - last.snapshot.taken_at) / timedelta(hours=1):.1f} hours old",
            )
        return price_in(last, bout_id)

    def bet_time(self, bout_id: str, predicted_at: datetime) -> Price | Excluded:
        """The pre-registered bet-time price (D76): the first snapshot received
        strictly after the prediction and at least 24 hours before the card
        start. A missing price in it is never filled from a later snapshot."""
        bout = self.bouts.get(bout_id)
        start = self.card_start(bout.event_key) if bout else None
        if start is None:
            return Excluded("unmatched", "no bout of the card matched in any snapshot")
        latest = start - MAX_CLOSING_AGE
        first = next(
            (m for m in self.matches if predicted_at < m.snapshot.taken_at <= latest),
            None,
        )
        if first is None:
            return Excluded(
                "no_bet_time_snapshot",
                f"no snapshot after the prediction and by {latest:%Y-%m-%dT%H:%MZ}",
            )
        return price_in(first, bout_id)

    def latest(self, bout_id: str, now: datetime) -> Price | Excluded:
        """The bout's price in the latest snapshot received by ``now``, if it
        was taken before the bout's start (never an in-play price)."""
        taken = [m for m in self.matches if m.snapshot.taken_at <= now]
        if not taken:
            return Excluded("no_snapshot_before_start", "no odds snapshot yet")
        price = price_in(taken[-1], bout_id)
        if isinstance(price, Price) and price.taken_at > price.commence:
            return Excluded(
                "no_snapshot_before_start", "latest snapshot is after the start"
            )
        return price


def market_fields(line: Price | Excluded, p_model_a: float) -> dict:
    """A bout page's ``market`` block: derived values only, never the raw
    prices (D72)."""
    if isinstance(line, Excluded):
        return {"unavailable": f"{line.reason}: {line.detail}"}
    gap = p_model_a - line.p_a
    return {
        "source": SOURCE,
        "bookmaker": REFERENCE_BOOK,
        "captured_at": line.taken_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "p_fighter_a_no_vig": line.p_a,
        "p_fighter_b_no_vig": line.p_b,
        "no_vig_moneyline": {
            "fighter_a": fair_moneyline(line.p_a),
            "fighter_b": fair_moneyline(line.p_b),
        },
        "model_minus_market_fighter_a": gap,
        "model_minus_market_fighter_b": -gap,
    }
