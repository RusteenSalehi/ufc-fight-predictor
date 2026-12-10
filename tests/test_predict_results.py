"""Results of completed bouts from Wikipedia (D77): parsing, and that they
can never reach the dataset or the feature tables."""

from pathlib import Path

import pytest

from ufc.predict.cards import CardParseError, parse_card
from ufc.predict.results import parse_result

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
