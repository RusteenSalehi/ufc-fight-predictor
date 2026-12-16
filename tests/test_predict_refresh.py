"""The refresh end to end on an invented league and invented Wikipedia pages.

The league's winners are random, so nothing here checks that predictions are
good; it checks what is stored, labeled, superseded and published, and that
a failed or broken read changes nothing.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from tests.feature_helpers import random_league
from tests.model_helpers import FAST
from tests.wiki_helpers import query_response
from ufc.db.connection import connect
from ufc.features.build import build_features, build_meta
from ufc.features.config import FeatureConfig
from ufc.features.data import FighterAttrs
from ufc.features.matchup import FEATURE_NAMES, LEVEL_NAMES, build_matchup
from ufc.ingest.identity import FighterResolver, Override, Profile
from ufc.models import registry
from ufc.models.calibrate import PLATT
from ufc.models.design import FeatureSpec
from ufc.models.recipe import Recipe, fit_recipe
from ufc.models.splits import fit_rows, labeled
from ufc.predict.backfill import backfill, merged_attributes
from ufc.predict.predict import feature_store, model_inputs
from ufc.predict.refresh import refresh
from ufc.predict.wikipedia import Wikipedia, WikipediaError

TODAY = date(2026, 11, 17)
NOW = "2026-11-17T12:00:00Z"
LATER = "2026-11-18T12:00:00Z"
CONFIG = FeatureConfig(train_end=date(2020, 12, 31), shrink_minutes=15.0)


@pytest.fixture(scope="module")
def league():
    return random_league(seed=11, n_fighters=40, n_events=110, start=date(2017, 1, 7))


@pytest.fixture(scope="module")
def model_root(league, tmp_path_factory):
    """A small model, saved and approved in a temporary registry."""
    root = tmp_path_factory.mktemp("models")
    data = league.data()
    build = build_features(data, CONFIG)
    frame = build.frame
    spec = FeatureSpec(FEATURE_NAMES, LEVEL_NAMES)
    recipe = Recipe(FAST["xgboost"], 8.0, spec, PLATT)
    train = fit_rows(frame[frame["date"] <= np.datetime64("2020-12-31")])
    valid = labeled(frame[frame["date"] > np.datetime64("2020-12-31")])
    candidate, _ = fit_recipe(recipe, train, valid, date(2020, 12, 31))
    saved = registry.save_candidate(
        root,
        candidate,
        config={
            "recipe": {
                k: recipe.to_dict()[k]
                for k in ("gbm", "half_life_years", "calibration")
            }
        },
        feature_pipeline=build_meta(build, None),
        metrics={},
        dataset={"training_sha256": registry.dataset_hash(train, spec)},
        git={},
        created_at=NOW,
    )
    (root / registry.APPROVED_FILE).write_text(json.dumps({"version": saved.version}))
    return root


def fighter_name(league, index):
    return league.dataset.fighters[index].name


@pytest.fixture(scope="module")
def names(league):
    fighters = league.dataset.fighters
    # Indices from 20 up: the cards below use fighters 1 to 14.
    no_height = next(
        i for i, f in enumerate(fighters) if i >= 20 and f.height_cm is None
    )
    has_height = next(
        i for i, f in enumerate(fighters) if i >= 20 and f.height_cm is not None
    )
    last = max(e.date for e in league.dataset.events)
    return {
        "no_height": fighters[no_height].name,
        "has_height": fighters[has_height].name,
        "has_height_cm": fighters[has_height].height_cm,
        "last": last,
        "f": [f.name for f in fighters],
    }


def resolver_for(league):
    return FighterResolver(
        [Profile(f.fighter_id, (f.name,), 155) for f in league.dataset.fighters]
    )


def listing(scheduled, past):
    def rows(events):
        return "".join(
            f"|-\n|[[{page}]]\n|{{{{dts|{d.year}|{d.month}|{d.day}}}}}\n|Arena\n"
            for page, d in events
        )

    return (
        '==Scheduled events==\n{| class="wikitable"\n! Event\n'
        + rows(scheduled)
        + '|}\n\n==Past events==\n{| class="wikitable"\n! Event\n'
        + rows(past)
        + "|}\n"
    )


def bout_template(a, b, weight="Lightweight", connector="vs."):
    return f"{{{{MMAevent bout\n|{weight}\n|{a}\n|{connector}\n|{b}\n|\n|\n|\n|\n}}}}\n"


def card(*bouts):
    return (
        "==Fight card==\n{{MMAevent}}\n{{MMAevent card|Main card}}\n"
        + "".join(bouts)
        + "{{MMAevent end}}\n"
    )


INFOBOX = (
    "{{Infobox martial artist\n| name = X\n| height = 6 ft 1 in\n| reach = 76 in\n"
    "| birth_date = {{Birth date and age|1996|4|2}}\n}}\nText."
)


class Pages:
    """A transport over invented pages; any title set is answered."""

    def __init__(self, pages):
        self.pages = dict(pages)
        self.fail = False
        self.requests = 0

    def __call__(self, params):
        self.requests += 1
        if self.fail:
            raise WikipediaError("network down")
        titles = params["titles"].split("|")
        body = query_response({t: self.pages.get(t) for t in titles})
        for page in body["query"]["pages"]:
            if "pageid" in page:
                page["pageid"] = 5000 + sorted(self.pages).index(page["title"])
        return body


@pytest.fixture
def world(league, names, model_root, tmp_path):
    f = names["f"]
    past_day = date(2026, 11, 14)
    pages = {
        "List of UFC events": listing(
            [("UFC Test 2", date(2026, 12, 5)), ("UFC Test 1", date(2026, 11, 21))],
            [("UFC Past", past_day)],
        ),
        "UFC Test 1": card(
            bout_template(f"[[{f[1]}]]", f[2]),
            bout_template(f"[[{names['no_height']}]]", f[4]),
            bout_template(f[5], "[[Newcomer Person]]"),
            bout_template(f[6], "TBD"),
            bout_template(f"[[{names['has_height']}]]", f[8]),
        ),
        "UFC Test 2": card(bout_template(f[9], f[10]), bout_template(f[11], f[12])),
        "UFC Past": card(bout_template(f[2], f[13], connector="def.")),
        names["no_height"]: INFOBOX,
        "Newcomer Person": INFOBOX,
        names["has_height"]: INFOBOX,
        f[1]: "An article without an infobox.",
    }
    db = tmp_path / "ufc.db"
    league.write_db(db)
    return {
        "pages": Pages(pages),
        "db": db,
        "models": model_root,
        "publish": tmp_path / "publish",
        "reports": tmp_path / "reports",
        "resolver": resolver_for(league),
        "names": names,
    }


def run(world, now=NOW, models=None, today=TODAY):
    conn = connect(world["db"])
    try:
        return refresh(
            conn,
            Wikipedia(world["pages"]),
            world["resolver"],
            models_root=models or world["models"],
            publish_dir=world["publish"],
            today=today,
            now=now,
            reports_root=world["reports"],
            odds_dir=world.get("odds"),
        ), conn.execute(
            "SELECT * FROM upcoming_bouts ORDER BY event_key, card_order"
        ).fetchall()
    finally:
        conn.close()


def query(world, sql, *args):
    conn = connect(world["db"])
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


UPCOMING = Path("public") / "upcoming.json"


def published(world):
    return json.loads((world["publish"] / UPCOMING).read_text())


def bout_page(world, bout):
    return json.loads((world["publish"] / "public" / bout["detail"]).read_text())


def test_first_refresh_stores_predicts_labels_and_publishes(world):
    result, bouts = run(world)
    assert result.stopped is None and not result.event_errors
    assert result.published and not result.publish_problems and result.ok
    assert len(bouts) == 7
    f = world["names"]["f"]
    by_pair = {(b["name_a"], b["name_b"]): b for b in bouts}
    newcomer = by_pair[(f[5], "Newcomer Person")]
    assert (
        newcomer["fighter_b_ref"] == "wp:Newcomer Person"
        and newcomer["method_b"] == "provisional"
    )
    tbd = by_pair[(f[6], "TBD")]
    assert tbd["fighter_a_ref"] is None and "placeholder" in tbd["unresolved_reason"]

    predictions = query(world, "SELECT * FROM predictions WHERE superseded_at IS NULL")
    assert len(predictions) == 6 == len(result.predictions.made)
    for p in predictions:
        assert p["p_fighter_a"] + p["p_fighter_b"] == 1.0
        assert p["is_live"] == 1 and p["model_version"] == result.model_version
    reasons = {p["bout_id"]: json.loads(p["limited_reasons_json"]) for p in predictions}
    assert any(
        r.startswith("debut: Newcomer Person") for r in reasons[newcomer["bout_id"]]
    )
    stale = reasons[by_pair[(f[1], f[2])]["bout_id"]]
    assert any(r.startswith(f"stale stats: {f[2]} fought at UFC Past") for r in stale)

    record = published(world)
    assert [e["name"] for e in record["events"]] == ["UFC Test 1", "UFC Test 2"]
    first = record["events"][0]
    assert len(first["bouts"]) == 4 and len(first["unresolved_bouts"]) == 1
    assert record["staleness"]["status"] == "behind"
    assert record["staleness"]["missing_events"][0]["page"] == "UFC Past"
    assert record["model"]["version"] == result.model_version
    assert "Wikipedia" in record["attribution"]
    # Every predicted bout's page carries its plain-language "why", rendered
    # from what is stored with the prediction, for the favored fighter.
    for event in record["events"]:
        for bout in event["bouts"]:
            why = bout_page(world, bout)["why"]
            favored = bout["predicted_winner"]
            assert why is not None and why["favored"] == favored
            if favored is None:
                assert why["summary"].startswith("The model rates this bout even")
                continue
            assert why["summary"].startswith("The model favors")
            assert bout[favored]["name"] in why["summary"]
            assert len(why["for"]) <= 3
    stored = query(world, "SELECT shap_json FROM predictions")
    assert all(json.loads(r["shap_json"])["log_odds_toward_a"] for r in stored)


def test_backfill_fills_gaps_only_and_never_overrides_upstream(world):
    run(world)
    names = world["names"]
    rows = query(
        world, "SELECT fighter_ref, field, value, page_title FROM attribute_backfill"
    )
    by_ref = {}
    for r in rows:
        by_ref.setdefault(r["fighter_ref"], {})[r["field"]] = r["value"]
    assert set(by_ref["wp:Newcomer Person"]) == {"height_cm", "reach_cm", "dob"}
    gap_id = query(
        world, "SELECT fighter_id FROM fighters WHERE name = ?", names["no_height"]
    )[0][0]
    assert "height_cm" in by_ref[gap_id]
    full_id = query(
        world, "SELECT fighter_id FROM fighters WHERE name = ?", names["has_height"]
    )[0][0]
    assert "height_cm" not in by_ref.get(
        full_id, {}
    )  # upstream has it: not even stored
    upstream_height = query(
        world, "SELECT height_cm FROM fighters WHERE fighter_id = ?", full_id
    )[0][0]
    assert upstream_height == names["has_height_cm"]  # fighters table untouched


def test_merged_attributes_prefer_upstream_even_over_an_older_backfill():
    conn = connect(":memory:")
    conn.execute(
        "INSERT INTO attribute_backfill VALUES ('x', 'height_cm', '190.0', 'wikipedia', 'X', 1, ?)",
        (NOW,),
    )
    conn.execute(
        "INSERT INTO attribute_backfill VALUES ('x', 'dob', '1990-01-02', 'wikipedia', 'X', 1, ?)",
        (NOW,),
    )
    upstream = {"x": FighterAttrs("x", height_cm=180.0, reach_cm=None, dob=None)}
    merged, sources = merged_attributes(conn, upstream)
    assert merged["x"].height_cm == 180.0 and merged["x"].dob == date(1990, 1, 2)
    assert sources == {"x": {"dob": "wikipedia"}}
    assert upstream["x"].dob is None  # the input is not modified


def test_backfill_looks_up_nothing_when_upstream_is_complete():
    conn = connect(":memory:")
    calls = []
    client = Wikipedia(lambda p: calls.append(p) or {})
    full = {"x": FighterAttrs("x", 180.0, 185.0, "Orthodox", date(1990, 1, 1))}
    result = backfill(conn, client, {"x": "X"}, full, NOW)
    assert result.pages_requested == 0 and not calls


def test_refreshing_again_with_nothing_changed_keeps_every_prediction(world):
    run(world)
    before = query(world, "SELECT prediction_id, inputs_sha256 FROM predictions")
    result, _ = run(world, LATER)
    assert result.predictions.made == [] and len(result.predictions.unchanged) == 6
    assert (
        query(world, "SELECT prediction_id, inputs_sha256 FROM predictions") == before
    )
    seen = query(world, "SELECT DISTINCT last_seen_at FROM upcoming_bouts")
    assert [r[0] for r in seen] == [LATER]


def test_cancellation_and_replacement_supersede_and_predict(world):
    run(world)
    f = world["names"]["f"]
    world["pages"].pages["UFC Test 2"] = card(
        bout_template(f[9], f[14])  # f[10] replaced; f[11] vs f[12] cancelled
    )
    result, bouts = run(world, LATER)
    change = next(c for c in result.changes if len(c.cancelled))
    assert len(change.cancelled) == 2 and len(change.added) == 1
    status = {(b["name_a"], b["name_b"]): b["status"] for b in bouts}
    assert (
        status[(f[9], f[10])] == "cancelled" and status[(f[11], f[12])] == "cancelled"
    )
    assert status[(f[9], f[14])] == "scheduled"
    superseded = query(
        world,
        "SELECT superseded_reason FROM predictions WHERE superseded_at = ?",
        LATER,
    )
    assert [r[0] for r in superseded] == ["bout cancelled", "bout cancelled"]
    event = next(e for e in published(world)["events"] if e["name"] == "UFC Test 2")
    assert [
        (b["fighter_a"]["name"], b["fighter_b"]["name"]) for b in event["bouts"]
    ] == [(f[9], f[14])]


def snapshot_state(world):
    return (
        query(world, "SELECT * FROM upcoming_bouts ORDER BY bout_id"),
        query(world, "SELECT * FROM predictions ORDER BY prediction_id"),
        query(world, "SELECT * FROM upcoming_events ORDER BY event_key"),
    )


def test_a_page_that_fails_to_parse_cancels_nothing(world):
    run(world)
    f = world["names"]["f"]
    bouts_before = query(world, "SELECT * FROM upcoming_bouts ORDER BY bout_id")
    preds_before = query(world, "SELECT * FROM predictions ORDER BY prediction_id")
    world["pages"].pages["UFC Test 2"] = card(
        bout_template(f[9], f[10], connector="beats")
    )
    result, _ = run(world, LATER)
    assert "UFC Test 2" in result.event_errors and not result.ok
    after = {b["bout_id"]: b for b in query(world, "SELECT * FROM upcoming_bouts")}
    for b in bouts_before:
        assert after[b["bout_id"]]["status"] == b["status"]
        assert after[b["bout_id"]]["cancelled_at"] is None
    assert (
        query(world, "SELECT * FROM predictions ORDER BY prediction_id") == preds_before
    )
    errors = query(world, "SELECT message FROM refresh_log WHERE level = 'error'")
    assert any("card not read" in r[0] for r in errors)


@pytest.mark.parametrize("broken", ["empty", "most_gone"])
def test_an_implausible_card_cancels_nothing(world, broken):
    run(world)
    f = world["names"]["f"]
    before = snapshot_state(world)
    world["pages"].pages["UFC Test 1"] = (
        "No card yet."
        if broken == "empty"
        else card(bout_template(f"[[{f[1]}]]", f[2]))
    )
    result, _ = run(world, LATER)
    assert "UFC Test 1" in result.event_errors
    after = snapshot_state(world)
    (key,) = query(
        world, "SELECT event_key FROM upcoming_events WHERE page_title = 'UFC Test 1'"
    )

    def of_event(rows):
        return [tuple(r) for r in rows if r["event_key"] == key[0]]

    assert of_event(after[0]) == of_event(before[0])  # not even last_seen_at moves
    assert [tuple(r) for r in after[1]] == [tuple(r) for r in before[1]]


def test_a_failed_schedule_read_changes_nothing_and_publishes_nothing(world):
    run(world)
    path = world["publish"] / UPCOMING
    good = path.read_text()
    before = snapshot_state(world)
    world["pages"].fail = True
    result, _ = run(world, LATER)
    assert result.stopped and not result.ok
    assert [[tuple(r) for r in t] for t in snapshot_state(world)] == [
        [tuple(r) for r in t] for t in before
    ]
    assert path.read_text() == good


def test_without_an_approved_model_nothing_is_predicted_or_published(world, tmp_path):
    empty = tmp_path / "no-models"
    empty.mkdir()
    result, bouts = run(world, models=empty)
    assert result.model_error and "approved.json" in result.model_error
    assert len(bouts) == 7
    assert not query(world, "SELECT * FROM predictions")
    assert result.published is None and not (world["publish"] / UPCOMING).exists()


def test_predictions_are_symmetric(world, league):
    run(world)
    candidate, manifest = registry.load_approved(world["models"])
    pipeline = registry.read_json(
        world["models"], manifest["version"], "feature_pipeline.json"
    )
    data = league.data()
    store = feature_store(data, pipeline, data.fighters)
    names = candidate.spec.names
    for row in query(
        world,
        """SELECT p.*, b.weight_class FROM predictions p JOIN upcoming_bouts b USING (bout_id)
        WHERE p.superseded_at IS NULL""",
    ):
        on = date.fromisoformat(row["event_date"])
        a, b = row["fighter_a_ref"], row["fighter_b_ref"]
        if a.startswith("wp") or b.startswith("wp"):
            continue  # provisional attributes are merged in the refresh's store
        ab = candidate.predict_pair(
            model_inputs(build_matchup(store, a, b, on, row["weight_class"]), names)
        )
        ba = candidate.predict_pair(
            model_inputs(build_matchup(store, b, a, on, row["weight_class"]), names)
        )
        assert ab[0][0] == ba[1][0] and ab[1][0] == ba[0][0]
        assert ab[0][0] + ab[1][0] == 1.0


def test_a_debutant_whose_article_cites_a_dataset_profile_is_not_predicted(
    world, league
):
    known = league.dataset.fighters[30].fighter_id
    world["pages"].pages["Newcomer Person"] = INFOBOX.replace(
        "Text.", f"<ref>http://ufcstats.com/fighter-details/{known}</ref>"
    )
    _, bouts = run(world)
    f = world["names"]["f"]
    row = next(b for b in bouts if b["name_b"] == "Newcomer Person")
    assert row["fighter_b_ref"] is None and known in row["unresolved_reason"]
    assert row["method_b"] == "article-cites-dataset-profile"
    assert not query(
        world, "SELECT * FROM predictions WHERE bout_id = ?", row["bout_id"]
    )
    event = published(world)["events"][0]
    assert any(u["fighter_a"]["name"] == f[5] for u in event["unresolved_bouts"])


def test_a_possible_veteran_is_listed_and_labeled_but_never_linked(world, league):
    # A dataset lightweight, written on the card with an extra first name.
    near = {"Featherweight", "Lightweight", "Welterweight"}
    fighters = league.dataset.fighters
    k = next(
        i
        for i in range(20, len(fighters))
        if any(
            b.weight_class in near
            and fighters[i].fighter_id in (b.fighter_a_id, b.fighter_b_id)
            for b in league.dataset.bouts
        )
    )
    veteran, f = fighters[k], world["names"]["f"]
    world["pages"].pages["UFC Test 2"] += card(
        bout_template(f"Carlos {veteran.name}", f[15])
    ).replace("==Fight card==\n{{MMAevent}}\n", "")
    result, bouts = run(world)
    pid = f"wpname:carlos {veteran.name.lower()}"
    (found,) = [v for v in result.possible_veterans if v.provisional_id == pid]
    assert (veteran.fighter_id, veteran.name) in found.candidates
    assert not any(
        v.provisional_id == "wp:Newcomer Person" for v in result.possible_veterans
    )
    row = next(b for b in bouts if b["fighter_a_ref"] == pid)
    assert (
        query(
            world,
            "SELECT fighter_id FROM provisional_fighters WHERE provisional_id = ?",
            pid,
        )[0][0]
        is None
    )
    (old,) = query(world, "SELECT * FROM predictions WHERE bout_id = ?", row["bout_id"])
    assert any(
        r.startswith(
            f"identity unconfirmed: Carlos {veteran.name} may be {veteran.name}"
        )
        for r in json.loads(old["limited_reasons_json"])
    )

    # A person confirms him with an override: linked, and the prediction made
    # with the wrong identity stays in the record, its values untouched.
    world["resolver"] = FighterResolver(
        [Profile(x.fighter_id, (x.name,), 155) for x in fighters],
        [Override(f"Carlos {veteran.name}", None, veteran.fighter_id, "checked")],
    )
    result, bouts = run(world, now=LATER)
    assert not any(v.provisional_id == pid for v in result.possible_veterans)
    assert (
        query(
            world,
            "SELECT fighter_id FROM provisional_fighters WHERE provisional_id = ?",
            pid,
        )[0][0]
        == veteran.fighter_id
    )
    kept = query(
        world, "SELECT * FROM predictions WHERE prediction_id = ?", old["prediction_id"]
    )[0]
    unchanged = [c for c in old.keys() if not c.startswith("superseded")]  # noqa: SIM118 (sqlite3.Row iterates values)
    assert [kept[c] for c in unchanged] == [old[c] for c in unchanged]
    assert kept["superseded_reason"] == "inputs changed"  # D53: a newer row replaces it


def test_a_past_card_fighter_linked_this_run_is_not_listed(world, league):
    f, fighters = world["names"]["f"], league.dataset.fighters
    veteran = fighters[20]
    world["pages"].pages["UFC Test 1"] += card(
        bout_template(f"Carlos {veteran.name}", f[15], weight="Catch Weight")
    ).replace("==Fight card==\n{{MMAevent}}\n", "")
    pid = f"wpname:carlos {veteran.name.lower()}"
    result, _ = run(world)
    assert any(v.provisional_id == pid for v in result.possible_veterans)
    # After the card's date, step 6 links him once an override exists.
    world["resolver"] = FighterResolver(
        [Profile(x.fighter_id, (x.name,), 155) for x in fighters],
        [Override(f"Carlos {veteran.name}", None, veteran.fighter_id, "checked")],
    )
    result, _ = run(world, now=LATER, today=date(2026, 11, 22))
    assert (pid, veteran.fighter_id) in result.linked
    assert not any(v.provisional_id == pid for v in result.possible_veterans)


def test_verify_reproduces_every_current_prediction_and_catches_drift(world):
    from ufc.predict.verify import verify

    run(world)
    conn = connect(world["db"])
    try:
        report = verify(conn, world["models"], TODAY)
        assert report.ok and report.checked > 0, report.lines()
        assert report.max_input_diff == 0 and report.max_p_diff == 0
        (pid,) = conn.execute(
            "SELECT min(prediction_id) FROM predictions WHERE superseded_at IS NULL"
        ).fetchone()
        conn.execute(
            "UPDATE predictions SET inputs_sha256 = 'x', p_fighter_a = p_fighter_a / 2 "
            "WHERE prediction_id = ?",
            (pid,),
        )
        drifted = verify(conn, world["models"], TODAY)
    finally:
        conn.close()
    assert not drifted.ok
    assert drifted.input_mismatches == [f"prediction {pid}"]
    assert drifted.max_p_diff > 1e-3


def test_verify_fails_when_there_is_nothing_to_check(world):
    from ufc.predict.verify import verify

    conn = connect(world["db"])
    try:
        assert not verify(conn, world["models"], TODAY).ok
    finally:
        conn.close()


def test_a_stopped_refresh_exits_non_zero(world, monkeypatch, tmp_path):
    from ufc.predict import __main__ as cli
    from ufc.predict.refresh import RefreshResult

    snapshot = tmp_path / "greco"
    snapshot.mkdir()
    (snapshot / "ufc_fighter_tott.csv").write_text("")
    monkeypatch.setattr(cli, "resolver_from_snapshot", lambda *a: None)
    calls = []

    def stopped(*a, **k):
        calls.append(1)
        return RefreshResult(run_at=NOW, stopped="network")

    monkeypatch.setattr(cli, "refresh", stopped)
    args = ["refresh", "--db", str(world["db"]), "--snapshot", str(snapshot)]
    args += ["--publish", str(world["publish"]), "--cache", str(tmp_path / "c")]
    assert cli.main(args) == 1
    assert calls == [1]  # failed because the refresh stopped, not before it
