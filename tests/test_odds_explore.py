"""The exploratory odds report: labeled on every line, one book, and it
writes nothing (not the database, not data/publish/)."""

# ruff: noqa: F811, F401
import argparse
from datetime import UTC, datetime

import pytest

from tests.test_odds_market import feed, save
from tests.test_predict_refresh import league, model_root, names, run, world
from tests.test_predict_show import state
from ufc.odds import __main__ as cli
from ufc.odds import explore


def test_explore_labels_every_line_uses_one_book_and_writes_nothing(
    world, tmp_path, monkeypatch, capsys
):
    result, _ = run(world)
    assert result.ok
    f = world["names"]["f"]
    start = datetime(2026, 11, 21, 19, 0, tzinfo=UTC)
    odds_dir = tmp_path / "odds"
    save(
        odds_dir,
        datetime(2026, 11, 18, 12, 0, tzinfo=UTC),
        [feed("e1", start, f[1], f[2], pinnacle=(-150, 130), other=(-200, 170))],
    )
    monkeypatch.setattr(
        "ufc.predict.resolve.resolver_from_snapshot", lambda *_: world["resolver"]
    )
    before = state(world)
    args = argparse.Namespace(
        event_date="2026-11-21",
        book="book_one",
        dir=odds_dir,
        db=world["db"],
        snapshot=tmp_path,
    )
    assert cli.run_explore(args) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == explore.LABEL and out[-1] == explore.LABEL
    assert out.count(explore.LABEL) == 2
    text = "\n".join(out)
    assert "book book_one" in text and "-200 / +170" in text
    assert "-150" not in text  # Pinnacle's price is not mixed in
    assert state(world) == before
