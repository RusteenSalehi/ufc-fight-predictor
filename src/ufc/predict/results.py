"""Results of completed card bouts from Wikipedia, for scoring only (D77).

Upstream stopped updating after 2026-11-22, so the dataset may never get an
event whose live predictions need scoring. The event's own Wikipedia page,
the one its card was read from, lists each completed bout as
``{{MMAevent bout|class|winner|def.|loser|method|round|time|...}}``, or with
``vs.`` and a method of "Draw ..." or "No Contest ...".

These rows go to ``wikipedia_results`` and nowhere else. They are read by
live scoring (``ufc.publish.live``) for events the dataset does not have,
and never by features or training: the dataset stays exactly what the model
was evaluated on.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date

from ufc.ingest.identity import FighterResolver
from ufc.predict.cards import CardBout, CardParseError, parse_card
from ufc.predict.cards_db import log
from ufc.predict.resolve import resolve_fighter
from ufc.predict.wikipedia import CARD_MAX_AGE_S, Wikipedia, WikipediaError

logger = logging.getLogger(__name__)

_DRAW = re.compile(r"^draw\b", re.IGNORECASE)
_NO_CONTEST = re.compile(r"^(?:no[\s-]contest|nc)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class BoutResult:
    """One completed bout. For a win, ``first`` is the winner."""

    order: int
    first: str
    second: str
    result: str  # win, draw, nc
    method: str
    end_round: int | None
    end_time: str | None


def parse_result(bout: CardBout) -> BoutResult | None:
    """The result of one card row; ``None`` if it has not been fought.
    A row whose connector and method contradict each other is refused."""
    if not bout.completed:
        return None
    method = bout.result
    tied = (
        "draw" if _DRAW.match(method) else "nc" if _NO_CONTEST.match(method) else None
    )
    if bout.connector == "def.":
        if tied or not method:
            raise CardParseError(f"bout {bout.order}: 'def.' with method {method!r}")
        result = "win"
    elif tied:
        result = tied
    else:
        raise CardParseError(
            f"bout {bout.order}: 'vs.' with method {method!r}, neither draw nor no contest"
        )
    return BoutResult(
        bout.order,
        bout.fighter_a.name,
        bout.fighter_b.name,
        result,
        method,
        int(bout.end_round) if bout.end_round.isdigit() else None,
        bout.end_time or None,
    )


@dataclass(slots=True)
class ResultsFetch:
    read: dict[str, int] = field(default_factory=dict)  # event page -> results stored
    errors: dict[str, str] = field(default_factory=dict)


def fetch_results(
    conn: sqlite3.Connection,
    client: Wikipedia,
    resolver: FighterResolver,
    last: date | None,
    today: date,
    now: str,
) -> ResultsFetch:
    """Read results for stored events dated after the dataset's last event
    and before today. Each event's rows are replaced whole, or, if its page
    cannot be read or parsed, left as they were."""
    out = ResultsFetch()
    if last is None:
        return out
    events = conn.execute(
        "SELECT event_key, pageid, page_title FROM upcoming_events "
        "WHERE date > ? AND date < ? ORDER BY date",
        (last.isoformat(), today.isoformat()),
    ).fetchall()
    if not events:
        return out
    try:
        pages = client.pages([e["page_title"] for e in events], CARD_MAX_AGE_S)
    except WikipediaError as exc:
        for e in events:
            out.errors[e["page_title"]] = f"could not be fetched: {exc}"
        return out
    for e in events:
        title, key = e["page_title"], e["event_key"]
        page = pages.get(title)
        try:
            if page is None or not page.exists:
                raise CardParseError("page not found")
            if page.pageid != e["pageid"]:
                raise CardParseError(
                    f"page ID {page.pageid} is not the card's {e['pageid']}"
                )
            card = parse_card(page.wikitext or "")
            parsed = [(b, parse_result(b)) for b in card.bouts]
        except CardParseError as exc:
            out.errors[title] = str(exc)
            with conn:
                log(
                    conn,
                    now,
                    "error",
                    f"results not read ({exc}); kept as they were",
                    key,
                )
            continue
        rows = []
        for bout, r in parsed:
            if r is None:
                continue
            refs = [
                resolve_fighter(resolver, f, "", bout.weight_class).ref
                for f in (bout.fighter_a, bout.fighter_b)
            ]
            rows.append(
                (key, r.order, r.first, r.second, *refs, r.result, r.method)
                + (r.end_round, r.end_time, page.revid, now)
            )
        with conn:
            conn.execute("DELETE FROM wikipedia_results WHERE event_key = ?", (key,))
            conn.executemany(
                "INSERT INTO wikipedia_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows
            )
            log(conn, now, "info", f"{len(rows)} result(s) read from Wikipedia", key)
        out.read[title] = len(rows)
    return out


def short_events(conn: sqlite3.Connection) -> list[str]:
    """Completed events where the dataset has fewer bouts than the stored
    Wikipedia card (D79). A missing bout also means no stats for its fighters.
    Only events with stored Wikipedia results can be compared."""
    rows = conn.execute(
        """
        SELECT e.name, e.date, COUNT(*) AS wiki,
               (SELECT COUNT(*) FROM bouts b JOIN events d USING (event_id)
                WHERE d.date = e.date) AS dataset
        FROM wikipedia_results r JOIN upcoming_events e USING (event_key)
        GROUP BY e.event_key HAVING dataset > 0 AND dataset < wiki
        ORDER BY e.date
        """
    )
    return [f"{n} ({d}): dataset {ds} bouts, Wikipedia {w}" for n, d, w, ds in rows]
