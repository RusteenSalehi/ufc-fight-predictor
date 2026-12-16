"""M4.7 revision helpers: the D84 rule as code, and the 32+ slice."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ufc.models.revision import BACKTEST, VALIDATION
from ufc.models.revision_m47 import DECLINE, age32_view, apply_rule


def _record(delta, high, backtest, gaps):
    """``gaps``: {period: (base gap, decline gap)}."""
    return {
        VALIDATION: {
            "variants": {
                "decline": {"raw": {"delta": delta, "delta_interval": [-1.0, high]}}
            }
        },
        BACKTEST: {"variants": {"decline": {"delta": backtest}}},
        "age32": {
            period: {
                "base": {"one_32_plus": {"gap": base}},
                "decline": {"one_32_plus": {"gap": var}},
            }
            for period, (base, var) in gaps.items()
        },
    }


GOOD = {VALIDATION: (0.02, -0.01), BACKTEST: (-0.02, 0.02)}


@pytest.mark.parametrize(
    ("delta", "high", "backtest", "gaps", "adopt"),
    [
        (-0.001, 0.0005, -0.0003, GOOD, True),  # equal |gap| is "not worse"
        (-0.001, 0.0005, 0.0001, GOOD, False),  # backtest does not improve
        (-0.001, 0.0010, -0.0003, GOOD, False),  # upper end not below +0.001
        (0.0001, 0.0009, -0.0003, GOOD, False),  # not negative
        (-0.001, 0.0005, -0.0003, {**GOOD, VALIDATION: (0.01, -0.02)}, False),
        (-0.001, 0.0005, -0.0003, {**GOOD, BACKTEST: (0.01, 0.011)}, False),
    ],
)
def test_rule_needs_all_three_criteria(delta, high, backtest, gaps, adopt):
    assert apply_rule(_record(delta, high, backtest, gaps))["adopt"] is adopt


def test_age32_slice_takes_the_older_side_and_skips_unknown_ages():
    # A 34 vs 28 (A is 32+), A 27 vs 33 (B is 32+), both 35, both 25, unknown.
    a = np.array([34.0, 27.0, 35.0, 25.0, np.nan])
    b = np.array([28.0, 33.0, 35.0, 25.0, 30.0])
    frame = pd.DataFrame(
        {"d_age": a - b, "lvl_age": (a + b) / 2, "label": [1.0, 1.0, 0.0, 1.0, 1.0]}
    )
    views = age32_view(frame, np.array([0.7, 0.6, 0.4, 0.5, 0.5]))
    np.testing.assert_allclose(views["one"]["p"], [0.7, 0.4])
    np.testing.assert_allclose(views["one"]["y"], [1.0, 0.0])
    assert len(views["both"]) == 1


def test_the_variant_adds_the_eight_family_17_columns():
    assert len(DECLINE) == 8 and all(n.startswith("d_decline_") for n in DECLINE)
