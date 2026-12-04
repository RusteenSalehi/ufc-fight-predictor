"""M12 live part: odds matched to our bouts, the pre-registered closing line,
vig removal, settlement and the model-vs-market record (D62, D72). All odds
here are synthetic; no test touches the network."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from ufc.ingest.identity import FighterResolver, Override, Profile
from ufc.odds import betting
from ufc.odds import match as odds
from ufc.odds.betting import Excluded, Price
from ufc.publish import live
from ufc.publish.schemas import Market, ModelVsMarket

T0 = datetime(2030, 1, 5, 19, 0, tzinfo=UTC)  # first bout of the synthetic card


def stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def feed(eid, commence, home, away, pinnacle=None, other=None) -> dict:
    books = []
    for key, prices in (("pinnacle", pinnacle), ("book_one", other)):
        if prices is not None:
            books.append(
                {
                    "key": key,
                    "title": key,
                    "last_update": stamp(commence),
                    "markets": [
                        {
                            "key": "h2h",
                            "outcomes": [
                                {"name": home, "price": prices[0]},
                                {"name": away, "price": prices[1]},
                            ],
                        }
                    ],
                }
            )
    return {
        "id": eid,
        "sport_key": "mma_mixed_martial_arts",
        "commence_time": stamp(commence),
        "home_team": home,
        "away_team": away,
        "bookmakers": books,
    }


def save(directory: Path, taken_at: datetime, events: list[dict]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    body = json.dumps(events).encode()
    name = taken_at.strftime("%Y%m%dT%H%M%SZ")
    (directory / f"{name}.json").write_bytes(body)
    meta = {
        "requested_at": taken_at.isoformat(),
        "received_at": taken_at.isoformat(),
        "raw_sha256": hashlib.sha256(body).hexdigest(),
    }
    (directory / f"{name}.meta.json").write_text(json.dumps(meta))
    return directory / f"{name}.json"


def snap(taken_at: datetime, events: list[dict]) -> odds.Snapshot:
    body = json.dumps(events).encode()
    meta = {
        "received_at": taken_at.isoformat(),
        "raw_sha256": hashlib.sha256(body).hexdigest(),
    }
    return odds.parse_snapshot(stamp(taken_at), body, meta)


IDS = {
    n: f"{i:016x}"
    for i, n in enumerate(
        ["Alpha One", "Bravo Two", "Charlie Three", "Delta Four", "Shara Mago"], 1
    )
}


def bout(
    bout_id,
    a,
    b,
    day=date(2030, 1, 5),
    event="wp:1",
    ref_a=None,
    ref_b=None,
    page_a=None,
):
    return odds.OurBout(
        bout_id,
        event,
        day,
        "Lightweight",
        odds.Side(a, page_a, ref_a if ref_a is not None else IDS.get(a)),
        odds.Side(b, None, ref_b if ref_b is not None else IDS.get(b)),
    )


B1 = "wb" + "1" * 16
B2 = "wb" + "2" * 16
B3 = "wb" + "3" * 16


def matcher(bouts, overrides=(), links=None):
    resolver = FighterResolver([Profile(i, (n,), 155) for n, i in IDS.items()])
    return odds.Matcher(bouts, resolver, links or {}, overrides)


# --- vig, payout, strategies ---------------------------------------------------------


def test_implied_probability_and_proportional_vig_removal():
    assert betting.implied(-150) == pytest.approx(0.6)
    assert betting.implied(130) == pytest.approx(100 / 230)
    assert betting.implied(100) == betting.implied(-100) == 0.5
    p_a, p_b, over = betting.no_vig(-150, 130)
    assert p_a + p_b == 1.0
    assert p_a / p_b == pytest.approx(0.6 / (100 / 230))  # ratio kept: proportional
    assert over == pytest.approx(0.6 + 100 / 230 - 1)
    assert betting.no_vig(-110, -110)[:2] == (0.5, 0.5)


def test_payout_on_a_flat_100_stake():
    assert betting.win_profit(150) == 150
    assert betting.win_profit(-200) == 50
    assert betting.win_profit(100) == betting.win_profit(-100) == 100
    price = Price("s", T0, T0, -200.0, 170.0, 0.6, 0.4, 0.0)
    assert betting.settle("fighter_a", price, "fighter_a") == 50
    assert betting.settle("fighter_b", price, "fighter_b") == 170
    assert betting.settle("fighter_a", price, "fighter_b") == -100
    assert betting.settle("fighter_b", price, None) == 0.0  # draw or NC: refund


@pytest.mark.parametrize(
    ("model", "market", "expected"),
    [
        (0.55, 0.50, "fighter_a"),  # exactly 5 points: inclusive
        (0.53, 0.48, "fighter_a"),  # 0.05 in floating point is a hair under
        (0.5499, 0.50, None),
        (0.45, 0.50, "fighter_b"),  # the other fighter's edge
        (0.4501, 0.50, None),
        (0.70, 0.30, "fighter_a"),
    ],
)
def test_edge_threshold_is_five_points_inclusive(model, market, expected):
    assert betting.pick("model_edge", model, market) == expected


def test_ties_place_no_bet():
    assert betting.pick("market_favourite", 0.7, 0.5) is None
    assert betting.pick("market_favourite", 0.7, 0.4) == "fighter_b"
    assert betting.pick("model_pick", 0.5, 0.7) is None
    assert betting.pick("model_pick", 0.51, 0.7) == "fighter_a"


# --- snapshots -----------------------------------------------------------------------


def test_snapshots_are_read_oldest_first_and_checked_against_their_hash(tmp_path):
    save(tmp_path, T0, [feed("e1", T0, "Alpha One", "Bravo Two", (-150, 130))])
    save(tmp_path, T0 - timedelta(hours=2), [])
    loaded = odds.load_snapshots(tmp_path)
    assert [s.taken_at for s in loaded] == [T0 - timedelta(hours=2), T0]
    assert loaded[1].bouts[0].pinnacle == {"Alpha One": -150, "Bravo Two": 130}
    assert odds.load_snapshots(tmp_path / "missing") == []

    raw = save(tmp_path, T0 + timedelta(hours=1), [])
    raw.write_bytes(b"[ ]")
    with pytest.raises(odds.OddsDataError, match="SHA-256"):
        odds.load_snapshots(tmp_path)


def test_a_malformed_snapshot_is_an_error_not_a_skip():
    body = json.dumps([{"id": "x", "home_team": "A"}]).encode()
    meta = {
        "received_at": T0.isoformat(),
        "raw_sha256": hashlib.sha256(body).hexdigest(),
    }
    with pytest.raises(odds.OddsDataError, match="malformed"):
        odds.parse_snapshot("bad", body, meta)


def test_a_pinnacle_entry_of_the_wrong_shape_is_no_price():
    s = snap(
        T0,
        [
            feed("e1", T0, "Alpha One", "Bravo Two", (-150, 50)),  # |price| < 100
            feed("e2", T0, "Charlie Three", "Delta Four", other=(-150, 130)),
        ],
    )
    assert [b.pinnacle for b in s.bouts] == [None, None]


# --- matching ------------------------------------------------------------------------


def test_names_match_in_either_order_and_ignore_accents_and_case():
    m = matcher([bout(B1, "Alpha One", "Bravo Two")])
    got = m.match(snap(T0, [feed("e1", T0, "BRAVO TWÖ", "alpha one", (-150, 130))]))
    (hit,) = got.hits[B1]
    assert hit.swapped
    price = odds.price_in(got, B1)
    assert isinstance(price, Price)
    assert (price.american_a, price.american_b) == (130, -150)  # oriented to our A


def test_an_unknown_spelling_is_partial_until_an_override_names_it():
    bouts = [bout(B1, "Shara Mago", "Alpha One")]
    s = snap(T0, [feed("e1", T0, "Sharabutdin Mago", "Alpha One", (-150, 130))])
    got = matcher(bouts).match(s)
    assert not got.hits and [ids for _, ids in got.partial] == [[B1]]
    assert odds.price_in(got, B1) == Excluded(
        "unmatched", f"no feed bout matched in {s.name}"
    )
    override = Override("Sharabutdin Mago", None, IDS["Shara Mago"], "evidence")
    assert B1 in matcher(bouts, [override]).match(s).hits


def test_the_resolver_matches_a_name_the_card_spelled_differently():
    # The card wrote a variant that an override resolved; the feed writes the dataset's name.
    bouts = [bout(B1, "Al One", "Bravo Two", ref_a=IDS["Alpha One"])]
    got = matcher(bouts).match(snap(T0, [feed("e1", T0, "Alpha One", "Bravo Two")]))
    assert B1 in got.hits


def test_a_debutant_matches_by_card_name_or_an_override_to_his_provisional_ref():
    ref = "wp:Echo Five (fighter)"
    bouts = [
        bout(B1, "Echo Five", "Alpha One", ref_a=ref, page_a="Echo Five (fighter)")
    ]
    assert (
        B1
        in matcher(bouts)
        .match(snap(T0, [feed("e1", T0, "Echo Five", "Alpha One")]))
        .hits
    )
    other = snap(T0, [feed("e1", T0, "Ekko Five", "Alpha One")])
    assert B1 not in matcher(bouts).match(other).hits
    assert (
        B1
        in matcher(bouts, [Override("Ekko Five", None, ref, "evidence")])
        .match(other)
        .hits
    )


def test_dates_outside_a_day_of_the_event_never_match():
    bouts = [bout(B1, "Alpha One", "Bravo Two")]
    m = matcher(bouts)
    assert (
        B1
        in m.match(
            snap(T0, [feed("e", T0 + timedelta(days=1), "Alpha One", "Bravo Two")])
        ).hits
    )
    far = snap(T0, [feed("e", T0 + timedelta(days=2), "Alpha One", "Bravo Two")])
    assert not m.match(far).hits and not m.match(far).partial


def test_a_pairing_on_two_cards_in_the_window_is_ambiguous():
    bouts = [
        bout(B1, "Alpha One", "Bravo Two"),
        bout(B2, "Alpha One", "Bravo Two", day=date(2030, 1, 6), event="wp:2"),
    ]
    got = matcher(bouts).match(
        snap(T0, [feed("e1", T0, "Alpha One", "Bravo Two", (-150, 130))])
    )
    assert not got.hits and sorted(got.ambiguous[0][1]) == [B1, B2]
    assert odds.price_in(got, B1).reason == "ambiguous"


def test_two_feed_bouts_for_one_of_ours_are_ambiguous():
    s = snap(
        T0,
        [
            feed("e1", T0, "Alpha One", "Bravo Two", (-150, 130)),
            feed("e2", T0, "Bravo Two", "Alpha One", (-140, 120)),
        ],
    )
    got = matcher([bout(B1, "Alpha One", "Bravo Two")]).match(s)
    assert odds.price_in(got, B1).reason == "ambiguous"


# --- the closing line ----------------------------------------------------------------


CARD = [bout(B1, "Alpha One", "Bravo Two"), bout(B2, "Charlie Three", "Delta Four")]


def card_feed(first_price=(-150, 130), second_commence=T0 + timedelta(hours=2)):
    return [
        feed("e1", T0, "Alpha One", "Bravo Two", first_price),
        feed("e2", second_commence, "Charlie Three", "Delta Four", (-200, 170)),
    ]


def book(*snaps):
    return odds.OddsBook.build(list(snaps), matcher(CARD))


def test_card_start_is_the_earliest_bout_in_the_latest_listing():
    early = snap(
        T0 - timedelta(hours=30), card_feed(second_commence=T0 - timedelta(hours=1))
    )
    later = snap(T0 - timedelta(hours=3), card_feed())
    assert book(early).card_start("wp:1") == T0 - timedelta(hours=1)
    assert book(early, later).card_start("wp:1") == T0  # the schedule moved


def test_closing_uses_a_snapshot_taken_exactly_at_the_start_and_never_after():
    at = snap(T0, card_feed((-150, 130)))
    after = snap(T0 + timedelta(seconds=1), card_feed((-300, 250)))
    line = book(at, after).closing(B1)
    assert isinstance(line, Price) and line.american_a == -150 and line.taken_at == T0
    # The second bout starts later, but the card's start governs both.
    assert book(at, after).closing(B2).taken_at == T0


def test_closing_is_valid_at_exactly_24_hours_and_stale_one_second_more():
    edge = book(snap(T0 - timedelta(hours=24), card_feed()))
    assert isinstance(edge.closing(B1), Price)
    stale = book(snap(T0 - timedelta(hours=24, seconds=1), card_feed()))
    assert stale.closing(B1).reason == "stale_snapshot"


def test_no_snapshot_before_the_start_is_excluded():
    only_after = book(snap(T0 + timedelta(minutes=5), card_feed()))
    assert only_after.closing(B1).reason == "no_snapshot_before_start"


def test_a_missing_pinnacle_price_is_never_filled_from_another_snapshot_or_book():
    earlier = snap(T0 - timedelta(hours=5), card_feed((-150, 130)))
    last = snap(
        T0 - timedelta(hours=1),
        [
            feed("e1", T0, "Alpha One", "Bravo Two", other=(-150, 130)),
            feed(
                "e2",
                T0 + timedelta(hours=2),
                "Charlie Three",
                "Delta Four",
                (-200, 170),
            ),
        ],
    )
    assert book(earlier, last).closing(B1).reason == "no_pinnacle_price"
    # A bout absent from the closing snapshot is not priced from an earlier one.
    gone = snap(T0 - timedelta(hours=1), card_feed()[1:])
    assert book(earlier, gone).closing(B1).reason == "unmatched"


def test_a_card_never_matched_is_unmatched():
    assert book(snap(T0 - timedelta(hours=1), [])).closing(B1).reason == "unmatched"


def test_latest_price_for_the_bout_page_is_never_in_play():
    b = book(
        snap(T0 - timedelta(hours=1), card_feed()),
        snap(T0 + timedelta(minutes=10), card_feed()),
    )
    assert isinstance(b.latest(B1, T0 - timedelta(minutes=1)), Price)
    assert b.latest(B1, T0 + timedelta(hours=1)).reason == "no_snapshot_before_start"
    assert isinstance(b.latest(B2, T0 + timedelta(hours=1)), Price)  # starts later


def test_market_fields_are_derived_only_and_validate():
    line = book(snap(T0 - timedelta(hours=1), card_feed())).latest(B1, T0)
    fields = odds.market_fields(line, 0.7)
    m = Market.model_validate(fields)
    assert m.fighter_a_american is None and m.p_fighter_a_no_vig == line.p_a
    assert m.model_minus_market_fighter_a == pytest.approx(0.7 - line.p_a)
    assert Market.model_validate(
        odds.market_fields(Excluded("unmatched", "x"), 0.7)
    ).unavailable
    with pytest.raises(ValueError):
        Market.model_validate({**fields, "fighter_a_american": -150})


# --- the record ----------------------------------------------------------------------


def outcome(bout_id, status, p_a, label=None, result="win", day=date(2030, 1, 5)):
    card_bout = live.CardBout(
        bout_id, "wp:1", "Synthetic 1", day, "A " + bout_id[-2:], "B " + bout_id[-2:]
    )
    pred = live.PredictionRow(
        1, bout_id, "v1", T0 - timedelta(days=2), "x", "y", p_a, False, None, None
    )
    res = live.Result("r" + bout_id[-15:], day, "x", "y", result, None)
    return live.LiveOutcome(card_bout, status, None, pred, res, label)


def price(american_a, american_b, at=T0 - timedelta(hours=1)):
    p_a, p_b, over = betting.no_vig(american_a, american_b)
    return Price("s", at, T0, american_a, american_b, p_a, p_b, over)


IDS3 = ["wb" + f"{i:016x}" for i in range(1, 6)]


def test_settlement_refunds_and_exclusions_in_the_record():
    win_dog, fav_lost, draw, excluded, pending = IDS3
    outcomes = [
        outcome(
            win_dog, "scored", 0.60, label=1.0
        ),  # model likes the market underdog A
        outcome(
            fav_lost, "scored", 0.70, label=0.0
        ),  # model and market favor A, B wins
        outcome(draw, "no_result", 0.55, result="draw"),
        outcome(
            excluded, "scored", 0.90, label=1.0
        ),  # would have won big: must not count
        outcome(pending, "pending", 0.50),
    ]
    closing = {
        win_dog: price(150, -170),  # market p_a about 0.39
        fav_lost: price(-200, 170),  # market p_a about 0.65
        draw: price(-120, 100),
        excluded: Excluded("stale_snapshot", "30 hours old"),
        pending: price(100, -100),
    }
    rec = betting.record(outcomes, closing)
    ModelVsMarket.model_validate(rec)
    assert rec["sample"] == {
        "settled_live_bouts": 4,
        "bouts": 3,
        "scored": 2,
        "refunded": 1,
    }
    assert (
        rec["exclusions"]["stale_snapshot"] == 1
        and sum(rec["exclusions"].values()) == 1
    )
    assert [b["bout_id"] for b in rec["excluded"]] == [excluded]
    assert excluded not in {b["bout_id"] for b in rec["bouts"]}
    s = {x["key"]: x for x in rec["strategies"]}
    # Market favorite: B in bout 1 (loses), A in bout 2 (loses), A in the draw (refund).
    assert (s["market_favourite"]["bets"], s["market_favourite"]["refunds"]) == (2, 1)
    assert (
        s["market_favourite"]["profit"] == -200
        and s["market_favourite"]["staked"] == 200
    )
    # Model pick: A, A, A. Wins +150, loses 100, refund.
    assert s["model_pick"]["profit"] == 50 and s["model_pick"]["roi"] == 0.25
    assert s["model_pick"]["hit_rate"] == 0.5
    # Model edge: bout 1 (0.60 vs 0.39) yes; bout 2 (0.70 vs 0.65) yes; draw (0.55 vs 0.52) no.
    assert (s["model_edge"]["bets"], s["model_edge"]["no_bet"]) == (2, 1)
    assert s["model_edge"]["profit"] == 50
    assert [b["running_profit"]["model_pick"] for b in rec["bouts"]] == [150, 50, 50]
    assert rec["bouts"][2]["bets"]["model_pick"] == {"side": "fighter_a", "profit": 0.0}
    # Market and model scored on the same two decided bouts.
    assert rec["metrics"]["model"]["n"] == rec["metrics"]["market"]["n"] == 2
    low, high = s["model_pick"]["roi_low"], s["model_pick"]["roi_high"]
    assert low <= 0.25 <= high
    assert betting.record(outcomes, closing) == rec  # bootstrap seed is fixed


def test_no_odds_gives_an_empty_record_that_validates():
    rec = betting.unavailable("no odds snapshots stored yet")
    ModelVsMarket.model_validate(rec)
    assert rec["sample"]["bouts"] == 0 and all(
        s["roi"] is None for s in rec["strategies"]
    )


def test_the_record_refuses_an_excluded_bout_in_the_totals():
    a, b = IDS3[:2]
    rec = betting.record(
        [outcome(a, "scored", 0.6, label=1.0), outcome(b, "scored", 0.6, label=1.0)],
        {a: price(150, -170), b: Excluded("no_pinnacle_price", "x")},
    )
    tampered = {**rec, "bouts": rec["bouts"] + [{**rec["bouts"][0], "bout_id": b}]}
    with pytest.raises(ValueError):
        ModelVsMarket.model_validate(tampered)


def test_a_partially_matched_bout_still_moves_the_card_start_earlier():
    # The feed spells the opener's fighter differently; its earlier start
    # still counts, so a snapshot after it is never the close.
    s = snap(
        T0 - timedelta(minutes=30),
        [
            feed("e1", T0 - timedelta(hours=1), "Alfa Uno", "Bravo Two", (-150, 130)),
            feed(
                "e2",
                T0 + timedelta(hours=2),
                "Charlie Three",
                "Delta Four",
                (-200, 170),
            ),
        ],
    )
    b = book(s)
    assert b.card_start("wp:1") == T0 - timedelta(hours=1)
    assert b.closing(B2).reason == "no_snapshot_before_start"


# --- closing line value (D76) --------------------------------------------------------

PREDICTED = T0 - timedelta(hours=48)
DAY_BEFORE = T0 - timedelta(hours=24)


def test_bet_time_needs_a_snapshot_strictly_after_the_prediction():
    at = snap(PREDICTED, card_feed((-150, 130)))
    after = snap(PREDICTED + timedelta(seconds=1), card_feed((-170, 150)))
    line = book(at, after).bet_time(B1, PREDICTED)
    assert isinstance(line, Price) and line.taken_at == PREDICTED + timedelta(seconds=1)
    assert book(at).bet_time(B1, PREDICTED).reason == "no_bet_time_snapshot"


def test_bet_time_is_valid_at_exactly_24_hours_before_the_start_not_one_second_later():
    edge = book(snap(DAY_BEFORE, card_feed()))
    assert edge.bet_time(B1, PREDICTED).taken_at == DAY_BEFORE
    late = book(snap(DAY_BEFORE + timedelta(seconds=1), card_feed()))
    assert late.bet_time(B1, PREDICTED).reason == "no_bet_time_snapshot"


def test_bet_time_takes_the_first_qualifying_snapshot_and_never_fills_a_gap():
    first = snap(PREDICTED + timedelta(hours=1), card_feed((-150, 130)))
    second = snap(PREDICTED + timedelta(hours=2), card_feed((-300, 250)))
    assert book(first, second).bet_time(B1, PREDICTED).american_a == -150
    no_pin = snap(
        PREDICTED + timedelta(hours=1),
        [feed("e1", T0, "Alpha One", "Bravo Two", other=(-150, 130)), card_feed()[1]],
    )
    assert book(no_pin, second).bet_time(B1, PREDICTED).reason == "no_pinnacle_price"


def clv_rows(rec, key):
    return [b["bets"][key] for b in rec["clv"]["bouts"]]


def test_clv_is_closing_minus_bet_time_probability_of_the_side_bet_on():
    toward_a, toward_b = IDS3[:2]
    outcomes = [
        outcome(toward_a, "scored", 0.60, label=0.0),  # result does not matter
        outcome(toward_b, "scored", 0.30, label=1.0),  # the model picks B
    ]
    bet = {toward_a: price(150, -170), toward_b: price(-150, 130)}
    close = {toward_a: price(120, -140), toward_b: price(-120, 100)}
    rec = betting.record(outcomes, close, bet)
    ModelVsMarket.model_validate(rec)
    picks = clv_rows(rec, "model_pick")
    # A's probability rose: positive for a bet on A.
    assert picks[0]["side"] == "fighter_a"
    assert picks[0]["clv"] == pytest.approx(close[toward_a].p_a - bet[toward_a].p_a)
    assert picks[0]["clv"] > 0
    # A's probability fell, so B's rose: positive for a bet on B.
    assert picks[1]["side"] == "fighter_b"
    assert picks[1]["clv"] == pytest.approx(close[toward_b].p_b - bet[toward_b].p_b)
    assert picks[1]["clv"] > 0
    s = {x["key"]: x for x in rec["clv"]["strategies"]}
    assert s["model_pick"]["positive_share"] == 1.0
    assert s["model_pick"]["mean_clv"] == pytest.approx(
        (picks[0]["clv"] + picks[1]["clv"]) / 2
    )
    low, high = s["model_pick"]["mean_clv_low"], s["model_pick"]["mean_clv_high"]
    assert low <= s["model_pick"]["mean_clv"] <= high
    # A move away from the model is negative.
    away = betting.record(outcomes[:1], {toward_a: price(200, -240)}, bet)
    assert clv_rows(away, "model_pick")[0]["clv"] < 0
    assert away["clv"]["strategies"][0]["positive_share"] == 0.0


def test_the_edge_bet_is_decided_at_the_bet_time_price():
    bid = IDS3[0]
    o = [outcome(bid, "scored", 0.50, label=1.0)]
    # Bet time: market 0.40 for A, edge 0.10, bet A. Close: 0.48, edge 0.02.
    rec = betting.record(o, {bid: price(108, -108)}, {bid: price(150, -150)})
    edge = clv_rows(rec, "model_edge")[0]
    assert edge["side"] == "fighter_a" and edge["clv"] > 0
    # The closing-price strategy would not have bet this bout.
    assert rec["bouts"][0]["bets"]["model_edge"] is None
    # The reverse: no edge at bet time, so no CLV bet whatever the close.
    rec = betting.record(o, {bid: price(150, -150)}, {bid: price(108, -108)})
    assert clv_rows(rec, "model_edge") == [None]
    assert rec["clv"]["strategies"][1]["no_bet"] == 1
    ModelVsMarket.model_validate(rec)


def test_clv_exclusions_are_counted_by_first_failing_rule():
    ok, no_close, no_snap, no_price, pending = IDS3
    outcomes = [
        outcome(ok, "scored", 0.6, label=1.0),
        outcome(no_close, "scored", 0.6, label=1.0),
        outcome(no_snap, "no_result", 0.6, result="draw"),
        outcome(no_price, "scored", 0.6, label=1.0),
        outcome(pending, "pending", 0.6),
    ]
    close = {
        ok: price(150, -170),
        no_close: Excluded("stale_snapshot", "x"),
        no_snap: price(150, -170),
        no_price: price(150, -170),
        pending: price(150, -170),
    }
    bet = {
        ok: price(160, -180),
        no_close: Excluded("no_bet_time_snapshot", "x"),  # closing is checked first
        no_snap: Excluded("no_bet_time_snapshot", "x"),
        no_price: Excluded("no_pinnacle_price", "x"),
        pending: price(160, -180),
    }
    rec = betting.record(outcomes, close, bet)
    ModelVsMarket.model_validate(rec)
    assert rec["clv"]["sample"] == {"settled_live_bouts": 4, "bouts": 1}
    assert rec["clv"]["exclusions"] == {
        "no_closing_price": 1,
        "no_bet_time_snapshot": 1,
        "no_bet_time_price": 1,
    }
    assert [b["bout_id"] for b in rec["clv"]["bouts"]] == [ok]
    # Without any bet-time prices every bout is excluded, and nothing is reported.
    empty = betting.record(outcomes, close)
    assert empty["clv"]["sample"]["bouts"] == 0
    assert all(s["mean_clv"] is None for s in empty["clv"]["strategies"])
    ModelVsMarket.model_validate(empty)
    # The schema refuses a mean that is not the mean of the listed bets.
    bad = {
        **rec["clv"],
        "strategies": [{**rec["clv"]["strategies"][0], "mean_clv": 0.5}],
    }
    with pytest.raises(ValueError):
        ModelVsMarket.model_validate(
            {
                **rec,
                "clv": {
                    **bad,
                    "strategies": bad["strategies"] + rec["clv"]["strategies"][1:],
                },
            }
        )
