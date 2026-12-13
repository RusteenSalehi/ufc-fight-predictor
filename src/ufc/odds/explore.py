"""Read-only exploratory look at one card against one book's early line.

NOT the pre-registered evaluation (D62, D72): the price comes from the last
snapshot at or before the card's start with no 24-hour limit, from the book
the caller names (Pinnacle by default), and nothing here feeds
``performance.json``. One book per run; prices are never mixed or "best-of".
Pure formatting over already-read inputs; this module opens nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np

from ufc.models import metrics
from ufc.odds import betting
from ufc.odds.betting import STAKE, STRATEGIES, Excluded, Price
from ufc.odds.match import OddsBook, price_in
from ufc.publish.live import LiveOutcome
from ufc.publish.schemas import fair_moneyline

LABEL = (
    "EXPLORATORY: early-line snapshot, not the pre-registered closing line; "
    "not part of the official record."
)


def _ml(x: float) -> str:
    return f"{x:+.0f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in (header, *rows)) for i in range(len(header))]
    return [
        "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip()
        for r in (header, *rows)
    ]


def report(
    outcomes: Sequence[LiveOutcome], book: OddsBook, event_date: date, book_key: str
) -> list[str]:
    """Lines (unlabelled) for every live bout of the card dated ``event_date``;
    cancelled bouts are left out and named in one footer line."""
    day = [o for o in outcomes if o.bout.event_date == event_date]
    rows = [o for o in day if o.status != "cancelled"]
    cancelled = [o for o in day if o.status == "cancelled"]
    if not rows:
        return [f"No predicted bouts on {event_date}."]
    tally = {k: {"bets": 0, "wins": 0, "refunds": 0, "profit": 0.0} for k in STRATEGIES}
    scored_p: list[tuple[float, float, float]] = []  # model p_a, market p_a, label
    names = [name for name, _ in STRATEGIES.values()]
    table: list[list[str]] = []
    for o in rows:
        b, p = o.bout, o.prediction
        title = f"{b.name_a} vs {b.name_b}"
        if p is None:
            table.append(
                [
                    title,
                    "",
                    "",
                    "",
                    "",
                    f"no prediction ({o.status})",
                    *[""] * len(names),
                ]
            )
            continue
        start = book.card_start(b.event_key)
        before = [m for m in book.matches if start and m.snapshot.taken_at <= start]
        line: Price | Excluded = (
            price_in(before[-1], b.bout_id, book_key)
            if before
            else Excluded("no_snapshot_before_start", "no snapshot before the start")
        )
        pa = p.p_fighter_a
        head = [title, f"{pa:.3f}", f"{fair_moneyline(pa)} / {fair_moneyline(1 - pa)}"]
        if isinstance(line, Excluded):
            note = f"no {book_key} price ({line.reason}: {line.detail})"
            table.append([*head, "", "", note, *[""] * len(names)])
            continue
        winner = None
        if o.status == "scored":
            winner = "fighter_a" if o.label == 1.0 else "fighter_b"
            result = b.name_a if winner == "fighter_a" else b.name_b
        else:
            result = o.result.result if o.result else o.status
        settled = o.status in ("scored", "no_result")
        outs = []
        for key, (name, _) in STRATEGIES.items():
            side = betting.pick(key, pa, line.p_a)
            if side is None:
                outs.append("no bet")
            elif not settled:
                outs.append(f"{side[-1].upper()} (unsettled)")
            else:
                profit = betting.settle(side, line, winner)
                t = tally[key]
                t["profit"] += profit
                if winner is None:
                    t["refunds"] += 1
                else:
                    t["bets"] += 1
                    t["wins"] += profit > 0
                outs.append(f"{side[-1].upper()} {profit:+.2f}")
        table.append(
            [
                *head,
                f"{_ml(line.american_a)} / {_ml(line.american_b)}",
                f"{line.p_a:.3f}",
                result,
                *outs,
            ]
        )
        if o.status == "scored":
            scored_p.append((pa, line.p_a, o.label))  # type: ignore[arg-type]

    lines = [f"Card {event_date}, book {book_key}"]
    lines += _table(
        [
            "Bout",
            "Model A",
            "Fair A / B",
            f"{book_key} A / B",
            "Vig-free A",
            "Result",
            *names,
        ],
        table,
    )
    lines.append("Totals per strategy ($100 flat, settled bouts only):")
    for key, (name, _) in STRATEGIES.items():
        t = tally[key]
        staked = STAKE * t["bets"]
        roi = f"{t['profit'] / staked:+.1%}" if staked else "n/a"
        lines.append(
            f"  {name}: {t['bets']} bets, {t['wins']} won, {t['refunds']} refunded,"
            f" staked {staked:.0f}, profit {t['profit']:+.2f}, ROI {roi}"
        )
    if scored_p:
        m, k, y = (np.array(c) for c in zip(*scored_p, strict=True))
        lines.append(
            f"Model vs market on {len(y)} scored bouts with a {book_key} price:"
        )
        for who, p in (("model", m), ("market", k)):
            lines.append(
                f"  {who}: log loss {metrics.bout_log_loss(p, y).mean():.4f},"
                f" accuracy {metrics.bout_correct(p, y).mean():.3f}"
            )
    else:
        lines.append("No scored bouts with a price: no log loss or accuracy.")
    if cancelled:
        lines.append(
            "Cancelled, not evaluated: "
            + "; ".join(f"{o.bout.name_a} vs {o.bout.name_b}" for o in cancelled)
        )
    return lines


def labeled(lines: Sequence[str]) -> list[str]:
    """The label once as a header and once as a footer."""
    return [LABEL, "", *lines, "", LABEL]
