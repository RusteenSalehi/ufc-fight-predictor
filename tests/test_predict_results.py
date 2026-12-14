"""Results of completed bouts from Wikipedia (D77): parsing, and that they
can never reach the dataset or the feature tables."""

from pathlib import Path

import pytest

from ufc.predict.cards import CardParseError, parse_card
from ufc.predict.results import parse_result, short_events

SRC = Path(__file__).parents[1] / "src" / "ufc"


def row(a, b, connector, method="", rnd="", time=""):
    return f"{{{{MMAevent bout|Lightweight|{a}|{connector}|{b}|{method}|{rnd}|{time}|}}}}\n"


def results(*rows):
    card = parse_card("{{MMAevent card|Main card}}\n" + "".join(rows))
    return [parse_result(b) for b in card.bouts]


def test_a_win_lists_the_winner_first_with_method_round_and_time():
    (r,) = results(row("[[Ann Lee]]", "Bea Roe (c)", "def.", "KO (punch)", "2", "3:12"))
    assert (r.first, r.second, r.result) == ("Ann Lee", "Bea Roe", "win")
    assert (r.method, r.end_round, r.end_time) == ("KO (punch)", 2, "3:12")


def test_a_disqualification_is_a_win():
    (r,) = results(
        row("Ann", "Bea", "def.", "Disqualification (illegal knee)", "1", "4:00")
    )
    assert r.result == "win" and r.first == "Ann"


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("Draw (split)", "draw"),
        ("Draw (majority)", "draw"),
        ("No Contest (accidental eye poke)", "nc"),
        ("No contest (overturned)", "nc"),
        ("NC (overturned)", "nc"),
    ],
)
def test_draws_and_no_contests_are_listed_with_vs(method, expected):
    (r,) = results(row("Ann", "Bea", "vs.", method, "3", "5:00"))
    assert r.result == expected


def test_a_bout_not_yet_fought_has_no_result():
    assert results(row("Ann", "Bea", "vs.")) == [None]


@pytest.mark.parametrize(
    ("connector", "method"),
    [
        ("def.", "No Contest (overturned)"),
        ("def.", "Draw (split)"),
        ("def.", ""),
        ("vs.", "Decision (unanimous)"),
    ],
)
def test_a_row_that_contradicts_itself_is_refused(connector, method):
    with pytest.raises(CardParseError):
        results(row("Ann", "Bea", connector, method, "3", "5:00"))


def test_no_feature_model_or_ingest_code_reads_wikipedia_results():
    for package in ("features", "models", "ingest", "db"):
        for path in (SRC / package).rglob("*.py"):
            assert "wikipedia_results" not in path.read_text(encoding="utf-8"), path


def test_short_events_names_an_event_whose_dataset_card_is_smaller():
    import sqlite3

    c = sqlite3.connect(":memory:")
    c.executescript(
        """
        CREATE TABLE upcoming_events (event_key, name, date);
        CREATE TABLE wikipedia_results (event_key);
        CREATE TABLE events (event_id, date);
        CREATE TABLE bouts (event_id);
        INSERT INTO upcoming_events VALUES ('wp:1', 'UFC Test', '2026-12-05'),
                                           ('wp:2', 'UFC Full', '2026-12-12'),
                                           ('wp:3', 'UFC Absent', '2026-12-19');
        INSERT INTO wikipedia_results VALUES ('wp:1'), ('wp:1'), ('wp:2'), ('wp:3');
        INSERT INTO events VALUES ('e1', '2026-12-05'), ('e2', '2026-12-12');
        INSERT INTO bouts VALUES ('e1'), ('e2');
        """
    )
    assert short_events(c) == ["UFC Test (2026-12-05): dataset 1 bouts, Wikipedia 2"]
