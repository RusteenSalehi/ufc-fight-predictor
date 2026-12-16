"""Does this machine reproduce the stored predictions? (DECISIONS D82)

Read-only. For every current prediction of an event after ``today`` made by
the approved model, the model inputs are rebuilt from the database and must
give the stored ``inputs_sha256`` exactly (otherwise the next refresh would
supersede the prediction), and the stored inputs scored by the model must give
the stored probability within ``TOLERANCE``. Valid only while the database is
the one the predictions were made from, so it runs right after a migration.
"""

from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from ufc.features.data import load_feature_data
from ufc.features.matchup import build_matchup
from ufc.models import registry
from ufc.predict.backfill import merged_attributes
from ufc.predict.predict import _clean, feature_store, inputs_digest, model_inputs

TOLERANCE = 1e-9


@dataclass(slots=True)
class VerifyReport:
    version: str
    checked: int = 0
    other_model: int = 0
    input_mismatches: list[str] = field(default_factory=list)
    max_input_diff: float = 0.0
    max_p_diff: float = 0.0

    @property
    def ok(self) -> bool:
        return (
            self.checked > 0
            and not self.input_mismatches
            and self.max_p_diff <= TOLERANCE
        )

    def lines(self) -> list[str]:
        return [
            (
                f"Model {self.version}: {self.checked} current prediction(s) checked, "
                f"{self.other_model} by another model skipped"
            ),
            (
                f"Inputs: {self.checked - len(self.input_mismatches)} of {self.checked} "
                f"bit-identical (largest difference {self.max_input_diff:.3g})"
            ),
            *(f"  inputs differ: {m}" for m in self.input_mismatches),
            (
                f"Probability: largest difference {self.max_p_diff:.3g} "
                f"(tolerance {TOLERANCE:g})"
            ),
            "PASS" if self.ok else "FAIL",
        ]


def _diff(a: float | None, b: float | None) -> float:
    if a is None or b is None:
        return 0.0 if a is b else math.inf
    return abs(a - b)


def verify(conn: sqlite3.Connection, models_root: Path, today: date) -> VerifyReport:
    candidate, manifest = registry.load_approved(models_root)
    version = manifest["version"]
    pipeline = registry.read_json(models_root, version, "feature_pipeline.json")
    data = load_feature_data(conn)
    merged, _ = merged_attributes(conn, data.fighters)
    store = feature_store(data, pipeline, merged)
    names = candidate.spec.names
    report = VerifyReport(version)
    rows = conn.execute(
        """
        SELECT p.*, b.weight_class AS bout_weight_class
        FROM predictions p JOIN upcoming_bouts b USING (bout_id)
        WHERE p.superseded_at IS NULL AND p.event_date > ?
        ORDER BY p.prediction_id
        """,
        (today.isoformat(),),
    ).fetchall()
    for row in rows:
        if row["model_version"] != version:
            report.other_model += 1
            continue
        report.checked += 1
        features = json.loads(row["features_json"])
        stored = [features["model_inputs"][n] for n in names]
        weight_class = features.get("weight_class", row["bout_weight_class"])
        on = date.fromisoformat(row["event_date"])
        matchup = build_matchup(
            store, row["fighter_a_ref"], row["fighter_b_ref"], on, weight_class
        )
        rebuilt = [_clean(float(v)) for v in model_inputs(matchup, names).iloc[0]]
        digest = inputs_digest(
            {
                "model_version": version,
                "fighter_a_ref": row["fighter_a_ref"],
                "fighter_b_ref": row["fighter_b_ref"],
                "event_date": row["event_date"],
                "weight_class": weight_class,
                "inputs": rebuilt,
                "limited_reasons": json.loads(row["limited_reasons_json"]),
            }
        )
        if digest != row["inputs_sha256"]:
            report.input_mismatches.append(f"prediction {row['prediction_id']}")
        report.max_input_diff = max(
            [
                report.max_input_diff,
                *(_diff(a, b) for a, b in zip(rebuilt, stored, strict=True)),
            ]
        )
        x = pd.DataFrame(
            [[math.nan if v is None else v for v in stored]], columns=list(names)
        )
        p_a = float(candidate.predict_pair(x)[0][0])
        report.max_p_diff = max(report.max_p_diff, abs(p_a - row["p_fighter_a"]))
    return report
