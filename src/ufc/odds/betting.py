"""The pre-registered betting evaluation on live predictions
(docs/ML_REQUIREMENTS.md, "Betting evaluation"; DECISIONS D62, D72).

Pure functions. Nothing here may change after odds results are seen; a
change needs a new DECISIONS entry, and the original definition is still
reported.

- Vig removal is proportional: each implied probability over their sum.
- A $100 stake on American price ``o`` wins ``o`` if ``o > 0`` and
  ``10000 / |o|`` if ``o < 0``; a loss costs $100; a draw or no contest is a
  refund (zero profit), counted apart and not part of the amount staked.
- Strategies: the market favorite; the model's pick (more than 50%); and
  the model's edge (model minus market at least 0.05, inclusive).
- ROI interval: 95% percentile bootstrap over the sample's bouts, 10,000
  draws, seed 0.
- Closing line value (D76): for model-pick and model-edge bets placed at the
  bet-time price, the vig-free closing probability of the side minus its
  vig-free bet-time probability; mean with a 95% bootstrap over bets.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

import numpy as np

from ufc.models import metrics

if TYPE_CHECKING:
    from ufc.publish.live import LiveOutcome

SOURCE = "The Odds API"
REFERENCE_BOOK = "pinnacle"

# Exclusion reasons, in the order the closing-line rules are applied.
EXCLUSIONS = (
    "unmatched",
    "ambiguous",
    "no_snapshot_before_start",
    "stale_snapshot",
    "no_pinnacle_price",
)

STAKE = 100.0
EDGE = 0.05
EDGE_TOLERANCE = 1e-9  # 0.55 - 0.50 is not exactly 0.05 in floating point
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 0

STRATEGIES = {
    "market_favourite": (
        "Market favorite",
        "Bet the fighter with the higher vig-free market probability; no bet on an exact tie.",
    ),
    "model_pick": (
        "Model pick",
        "Bet the fighter the model gives more than 50%, at that fighter's closing price.",
    ),
    "model_edge": (
        "Model edge",
        (
            "Bet a fighter only when the model's probability is at least 5 percentage "
            "points above the market's."
        ),
    ),
}

DISCLAIMER = (
    "This is a simulation of fixed rules on past bouts, not betting advice. "
    "No money was staked. With a small number of bets the totals are mostly "
    "noise: read the interval, not the sign."
)

RULES = [
    (
        "Reference price: Pinnacle's moneyline. A bout without one in the closing "
        "snapshot is excluded, never priced from another book."
    ),
    (
        "Closing line: the last odds snapshot taken at or before the card's first "
        "bout, and at most 24 hours before it; otherwise the bout is excluded."
    ),
    (
        "Market probability: each implied probability divided by their sum "
        "(proportional vig removal)."
    ),
    (
        "Flat $100 per bet at the closing price. Draws and no contests refund the "
        "stake and are counted separately."
    ),
    "Model probability: the live prediction scored in the live record.",
    "ROI interval: 95% percentile bootstrap over bouts, 10,000 draws, seed 0.",
    (
        "These rules were fixed on 2026-11-18, before any odds results existed "
        "(DECISIONS D62)."
    ),
]


@dataclass(frozen=True, slots=True)
class Price:
    """Pinnacle's price for our bout in one snapshot, oriented to our fighters."""

    snapshot: str
    taken_at: datetime
    commence: datetime
    american_a: float
    american_b: float
    p_a: float  # vig removed
    p_b: float
    overround: float  # sum of the two implied probabilities, minus 1


@dataclass(frozen=True, slots=True)
class Excluded:
    reason: str  # one of EXCLUSIONS
    detail: str


def implied(american: float) -> float:
    if american > 0:
        return 100.0 / (american + 100.0)
    return -american / (-american + 100.0)


def no_vig(american_a: float, american_b: float) -> tuple[float, float, float]:
    """Vig-free probabilities of both fighters, and the overround removed."""
    ia, ib = implied(american_a), implied(american_b)
    total = ia + ib
    p_a = ia / total
    return p_a, 1.0 - p_a, total - 1.0


def win_profit(american: float) -> float:
    return american * STAKE / 100.0 if american > 0 else 100.0 * STAKE / -american


def pick(strategy: str, p_model_a: float, p_market_a: float) -> str | None:
    """``"fighter_a"``, ``"fighter_b"`` or ``None`` (no bet)."""
    if strategy == "market_favourite":
        diff = p_market_a - 0.5
        if diff == 0:
            return None
        return "fighter_a" if diff > 0 else "fighter_b"
    if strategy == "model_pick":
        if p_model_a == 0.5:
            return None
        return "fighter_a" if p_model_a > 0.5 else "fighter_b"
    if strategy == "model_edge":
        gap = p_model_a - p_market_a
        if gap >= EDGE - EDGE_TOLERANCE:
            return "fighter_a"
        if -gap >= EDGE - EDGE_TOLERANCE:
            return "fighter_b"
        return None
    raise ValueError(f"unknown strategy {strategy!r}")


def settle(side: str, price: Price, winner: str | None) -> float:
    """Profit of a $100 bet on ``side``; ``winner`` is ``None`` for a refund."""
    if winner is None:
        return 0.0
    if side != winner:
        return -STAKE
    return win_profit(price.american_a if side == "fighter_a" else price.american_b)


def roi_interval(
    stakes: np.ndarray, profits: np.ndarray
) -> tuple[float | None, float | None]:
    """95% percentile bootstrap of ROI, resampling bouts (no-bet bouts carry
    zero stake and profit, so each draw has the sample's size)."""
    n = len(stakes)
    if n == 0 or stakes.sum() == 0:
        return None, None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))
    staked = stakes[idx].sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        roi = profits[idx].sum(axis=1) / staked
    roi = roi[staked > 0]
    low, high = np.percentile(roi, [2.5, 97.5])
    return float(low), float(high)


def _metrics(p: np.ndarray, y: np.ndarray) -> dict | None:
    if not len(p):
        return None
    out = metrics.summary(p, y)
    out["ece"] = out["ece"] if np.isfinite(out["ece"]) else None
    return out


def _bout_row(o: LiveOutcome) -> dict:
    return {
        "bout_id": o.bout.bout_id,
        "event_name": o.bout.event_name,
        "event_date": o.bout.event_date.isoformat(),
        "fighter_a": o.bout.name_a,
        "fighter_b": o.bout.name_b,
    }


def record(
    outcomes: Sequence[LiveOutcome],
    closing: Mapping[str, Price | Excluded],
    bet_time: Mapping[str, Price | Excluded] | None = None,
) -> dict:
    """The ``model_vs_market`` section of ``performance.json``. ``outcomes``
    are the live record's; ``closing`` and ``bet_time`` give each bout's
    closing and bet-time price or the reason it has none."""
    settled = [o for o in outcomes if o.status in ("scored", "no_result")]
    sample, excluded = [], []
    for o in settled:
        line = closing[o.bout.bout_id]
        if isinstance(line, Price):
            sample.append((o, line))
        else:
            excluded.append(
                {**_bout_row(o), "reason": line.reason, "detail": line.detail}
            )

    tally = {
        k: {"bets": 0, "wins": 0, "refunds": 0, "no_bet": 0, "profit": 0.0}
        for k in STRATEGIES
    }
    columns = {k: ([], []) for k in STRATEGIES}  # stake and profit per sample bout
    bouts = []
    for o, line in sample:
        winner = (
            ("fighter_a" if o.label == 1.0 else "fighter_b")
            if o.status == "scored"
            else None
        )
        p_model = o.prediction.p_fighter_a  # type: ignore[union-attr]
        bets = {}
        for key in STRATEGIES:
            t = tally[key]
            side = pick(key, p_model, line.p_a)
            profit = settle(side, line, winner) if side else 0.0
            if side is None:
                t["no_bet"] += 1
            elif winner is None:
                t["refunds"] += 1
            else:
                t["bets"] += 1
                t["wins"] += profit > 0
            t["profit"] += profit
            columns[key][0].append(STAKE if side and winner else 0.0)
            columns[key][1].append(profit)
            bets[key] = {"side": side, "profit": profit} if side else None
        bouts.append(
            {
                **_bout_row(o),
                "closing_snapshot_at": line.taken_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "p_model_fighter_a": p_model,
                "p_market_fighter_a": line.p_a,
                "outcome": winner or o.result.result,  # type: ignore[union-attr]
                "bets": bets,
                "running_profit": {k: tally[k]["profit"] for k in STRATEGIES},
            }
        )

    strategies = []
    for key, (name, rule) in STRATEGIES.items():
        t = tally[key]
        staked = STAKE * t["bets"]
        low, high = roi_interval(*(np.array(c, dtype=float) for c in columns[key]))
        strategies.append(
            {
                "key": key,
                "name": name,
                "rule": rule,
                **{k: t[k] for k in ("bets", "wins", "refunds", "no_bet")},
                "losses": t["bets"] - t["wins"],
                "staked": staked,
                "profit": t["profit"],
                "roi": t["profit"] / staked if staked else None,
                "roi_low": low,
                "roi_high": high,
                "hit_rate": t["wins"] / t["bets"] if t["bets"] else None,
            }
        )

    scored = [(o, line) for o, line in sample if o.status == "scored"]
    y = np.array([o.label for o, _ in scored])
    p_model = np.array([o.prediction.p_fighter_a for o, _ in scored])  # type: ignore[union-attr]
    p_market = np.array([line.p_a for _, line in scored])
    counts = dict.fromkeys(EXCLUSIONS, 0)
    for e in excluded:
        counts[e["reason"]] += 1
    return {
        "label": "Live: the model's live predictions against the closing market",
        "disclaimer": DISCLAIMER,
        "rules": RULES,
        "source": SOURCE,
        "reference_book": REFERENCE_BOOK,
        "unavailable": None,
        "sample": {
            "settled_live_bouts": len(settled),
            "bouts": len(sample),
            "scored": len(scored),
            "refunded": len(sample) - len(scored),
        },
        "exclusions": counts,
        "average_overround": (
            float(np.mean([line.overround for _, line in sample])) if sample else None
        ),
        "metrics": {"model": _metrics(p_model, y), "market": _metrics(p_market, y)},
        "strategies": strategies,
        "bouts": bouts,
        "excluded": excluded,
        "clv": clv(outcomes, closing, bet_time or {}),
    }


CLV_STRATEGIES = ("model_pick", "model_edge")
# CLV exclusions, in the order the rules are applied (first failing rule).
CLV_EXCLUSIONS = ("no_closing_price", "no_bet_time_snapshot", "no_bet_time_price")

CLV_EXPLANATION = (
    "Closing line value (CLV) is how much the closing market's probability for "
    "the fighter bet on moved from the price available when the bet could be "
    "placed; positive means the market moved toward the model."
)
CLV_RULE = (
    "Bet-time price: the first odds snapshot taken after the prediction was "
    "published and at least 24 hours before the card's first bout. Model-edge "
    "bets are decided at that price. Fixed on 2026-12-04, before any December 5 "
    "result (DECISIONS D76)."
)


def mean_interval(values: np.ndarray) -> tuple[float | None, float | None]:
    """95% percentile bootstrap of the mean, resampling ``values``."""
    n = len(values)
    if n == 0:
        return None, None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = values[rng.integers(0, n, size=(BOOTSTRAP_DRAWS, n))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def clv(
    outcomes: Sequence[LiveOutcome],
    closing: Mapping[str, Price | Excluded],
    bet_time: Mapping[str, Price | Excluded],
) -> dict:
    """Closing line value of the model's bets on settled live bouts (D76)."""
    settled = [o for o in outcomes if o.status in ("scored", "no_result")]
    counts = dict.fromkeys(CLV_EXCLUSIONS, 0)
    values: dict[str, list[float]] = {k: [] for k in CLV_STRATEGIES}
    bouts = []
    for o in settled:
        close = closing[o.bout.bout_id]
        bet = bet_time.get(o.bout.bout_id) or Excluded("no_bet_time_snapshot", "")
        if not isinstance(close, Price):
            counts["no_closing_price"] += 1
            continue
        if not isinstance(bet, Price):
            reason = bet.reason == "no_bet_time_snapshot"
            counts["no_bet_time_snapshot" if reason else "no_bet_time_price"] += 1
            continue
        p_model = o.prediction.p_fighter_a  # type: ignore[union-attr]
        move_a = close.p_a - bet.p_a
        bets = {}
        for key in CLV_STRATEGIES:
            side = pick(key, p_model, bet.p_a)
            if side is None:
                bets[key] = None
                continue
            value = move_a if side == "fighter_a" else -move_a
            values[key].append(value)
            bets[key] = {"side": side, "clv": value}
        bouts.append(
            {
                **_bout_row(o),
                "bet_time_snapshot_at": bet.taken_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "closing_snapshot_at": close.taken_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "p_model_fighter_a": p_model,
                "p_bet_time_fighter_a": bet.p_a,
                "p_closing_fighter_a": close.p_a,
                "bets": bets,
            }
        )
    strategies = []
    for key in CLV_STRATEGIES:
        v = np.array(values[key], dtype=float)
        low, high = mean_interval(v)
        strategies.append(
            {
                "key": key,
                "name": STRATEGIES[key][0],
                "bets": len(v),
                "no_bet": len(bouts) - len(v),
                "mean_clv": float(v.mean()) if len(v) else None,
                "mean_clv_low": low,
                "mean_clv_high": high,
                "positive_share": float((v > 0).mean()) if len(v) else None,
            }
        )
    return {
        "explanation": CLV_EXPLANATION,
        "rule": CLV_RULE,
        "sample": {"settled_live_bouts": len(settled), "bouts": len(bouts)},
        "exclusions": counts,
        "strategies": strategies,
        "bouts": bouts,
    }


def unavailable(reason: str) -> dict:
    """The section when stored odds cannot be read at all."""
    return {**record([], {}), "unavailable": reason}
