"""M4.7 family 17, individual decline (DECISIONS D84).

Leakage and listing-order symmetry are covered by the whole-table tests in
test_features_leakage.py and test_features_symmetry.py. This file checks the
values against the windows they are defined from.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tests.feature_helpers import random_league
from ufc.features.build import build_features
from ufc.features.components import IDX
from ufc.features.config import FeatureConfig
from ufc.features.fighter import DECLINE_MIN_STAT_BOUTS, POS, fighter_vector


@pytest.fixture(scope="module")
def builds():
    data = random_league().data()
    config = FeatureConfig(
        train_end=data.bouts[int(len(data.bouts) * 0.6)].date, shrink_minutes=15.0
    )
    shrunk = build_features(data, config)
    plain = build_features(data, replace(config, shrink_minutes=0.0))
    return data, shrunk.store, plain.store


def _change(vector: np.ndarray, name: str) -> float:
    return vector[POS[f"{name}_l3"]] - vector[POS[f"{name}_career"]]


def test_decline_is_unshrunk_recent_minus_career_and_its_age_product(builds):
    data, shrunk, plain = builds
    checked = short = 0
    for bout in data.bouts:
        for fid in (bout.fighter_a_id, bout.fighter_b_id):
            o = bout.date.toordinal()
            v = fighter_vector(shrunk, fid, o, bout.weight_class)
            u = fighter_vector(plain, fid, o, bout.weight_class)
            history = shrunk.history(fid)
            n_stat = history.cum[history.index_before(o)][IDX["n_stat"]]
            if n_stat < DECLINE_MIN_STAT_BOUTS:
                assert np.isnan(v[POS["decline_sapm"]])
                short += 1
                continue
            expected = {
                "sig_diff_pm": _change(u, "slpm") - _change(u, "sapm"),
                "sapm": _change(u, "sapm"),
                "kd_abs_per15": _change(u, "kd_abs_per15"),
                "deserved": v[POS["deserved_l3"]] - v[POS["deserved_career"]],
            }
            for name, value in expected.items():
                got = v[POS[f"decline_{name}"]]
                np.testing.assert_allclose(got, value, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(
                    v[POS[f"decline_{name}_x_age32"]],
                    got * v[POS["age_past_32"]],
                    rtol=1e-12,
                )
            checked += 1
    assert checked > 50 and short > 50
