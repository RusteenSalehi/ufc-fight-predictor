"""Debutant calibration: orientation, buckets and the verdict (synthetic)."""

import numpy as np
import pandas as pd
import pytest

from ufc.models.debut import calibration, experienced_view, verdict


def test_the_view_is_always_the_experienced_fighter():
    frame = pd.DataFrame(
        {
            "a_debut": [True, False, False, True, False],
            "b_debut": [False, True, False, True, True],
            "label": [1.0, 1.0, 1.0, 0.0, np.nan],
        }
    )
    view = experienced_view(frame, np.array([0.3, 0.8, 0.5, 0.5, 0.6]))
    # Only rows 0 and 1: exactly one debutant and a result.
    assert view["p"].tolist() == pytest.approx([0.7, 0.8])
    assert view["won"].tolist() == [0.0, 1.0]


def test_buckets_and_verdict():
    view = pd.DataFrame({"p": [0.45] * 100 + [0.65] * 100, "won": [1.0] * 200})
    r = calibration(view)
    assert r["n"] == 200 and r["debutant_win_rate"] == 0.0
    used = [b for b in r["buckets"] if b["n"]]
    assert [(b["low"], b["n"]) for b in used] == [(0.4, 100), (0.6, 100)]
    assert (
        verdict(r) == "too soft on debutants"
    )  # the experienced side wins more than predicted
    assert verdict(calibration(view.assign(won=0.0))) == "too harsh on debutants"
    even = pd.DataFrame({"p": [0.5] * 200, "won": [1.0, 0.0] * 100})
    assert verdict(calibration(even)) == "about right"
