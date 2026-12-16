"""Model revision M4.7: individual decline (family 17).

    uv run python -m ufc.models.revision_m47 run       # D84 rule: validation, backtest
    uv run python -m ufc.models.revision_m47 ablation  # per-family ablation with family 17

Analysis only: nothing here saves a model, writes the registry or changes
which model is live (DECISIONS D84). The base is the recipe of the M4.5
candidate (``--eval data/reports/m45``), the recipe of the production refit.
No upcoming bout is read: features are built from completed bouts only.

Evidence is kept apart as in M4.5 and M4.6: validation (2023 to 2024,
pipeline fitted through 2022, five seeds) and the walk-forward backtest 2013
to 2024 decide; the 2025 and 2026 folds read the test period, are reported as
a secondary, already-seen check and logged in
``data/models/test_diagnostics.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from ufc.features.build import build_features
from ufc.features.matchup import CANDIDATE_FEATURES, FAMILY_MEMBERS
from ufc.models import registry
from ufc.models.metrics import bout_log_loss
from ufc.models.revision import (
    BACKTEST,
    SECONDARY,
    VALIDATION,
    Variant,
    backtest_summary,
    reproduces_backtest,
    run_backtest,
    run_validation,
    seed_mean_probability,
    slice_metrics,
    validation_summary,
)
from ufc.models.revision_m46 import _context
from ufc.models.select import ablate
from ufc.models.splits import SPLIT_DATES, Splits, labeled
from ufc.models.tune import SEEDS
from ufc.models.walkforward import FIRST_YEAR

logger = logging.getLogger(__name__)

DEFAULT_EVAL = Path("data/reports/m45")
DEFAULT_OUT = Path("data/reports/m47")

DECLINE: tuple[str, ...] = tuple(
    f.name for f in CANDIDATE_FEATURES if f.family == "decline"
)
VARIANTS: tuple[Variant, ...] = (Variant("base"), Variant("decline", DECLINE))
"""Registered in DECISIONS D84 before any variant was run."""

UPPER_BOUND = 0.001
"""D84 criterion 1: the interval's upper end must be below this."""
OLD = 32.0
"""D84 criterion 3: the age that makes a fighter "32+"."""


# --- the 32+ slice ---------------------------------------------------------------


def age32_view(frame: pd.DataFrame, p_a: np.ndarray) -> dict[str, pd.DataFrame]:
    """``one``: bouts where exactly one fighter is 32+ (both ages known),
    from that fighter's side (``p`` his probability, ``y`` whether he won).
    ``both``: bouts where both are, from A's side (log loss does not depend
    on the side; the calibration gap of the two sides cancels exactly)."""
    d = frame["d_age"].to_numpy(dtype=np.float64)
    mean = frame["lvl_age"].to_numpy(dtype=np.float64)
    a_old, b_old = mean + d / 2 >= OLD, mean - d / 2 >= OLD
    known = ~np.isnan(d)
    p_a = np.asarray(p_a, dtype=np.float64)
    y = frame["label"].to_numpy(dtype=np.float64)
    one = known & (a_old != b_old)
    both = known & a_old & b_old
    return {
        "one": pd.DataFrame(
            {
                "p": np.where(a_old, p_a, 1.0 - p_a)[one],
                "y": np.where(a_old, y, 1.0 - y)[one],
            }
        ),
        "both": pd.DataFrame({"p": p_a[both], "y": y[both]}),
    }


def age32_table(frame: pd.DataFrame, columns: Mapping[str, np.ndarray]) -> dict:
    """``slice_metrics`` of the 32+ slice for each probability column, and
    the log loss of bouts with both fighters 32+."""
    out: dict = {}
    for name, p_a in columns.items():
        views = age32_view(frame, p_a)
        both = views["both"]
        out[name] = {
            "one_32_plus": slice_metrics(views["one"]["p"], views["one"]["y"]),
            "both_32_plus": {
                "n": len(both),
                "log_loss": float(bout_log_loss(both["p"], both["y"]).mean())
                if len(both)
                else None,
            },
        }
    return out


# --- the rule --------------------------------------------------------------------


def apply_rule(record: Mapping) -> dict:
    """D84: adopt only if (1) the paired validation difference (uncalibrated,
    seed mean) is negative and its 95% interval's upper end is below +0.001;
    (2) pooled backtest log loss 2013 to 2024 is lower than base's; (3) in
    bouts with exactly one fighter 32+, the absolute calibration gap is not
    larger than base's, on the backtest and on validation."""
    v = record[VALIDATION]["variants"]["decline"]["raw"]
    b = record[BACKTEST]["variants"]["decline"]
    gaps = {
        period: {
            name: abs(record["age32"][period][name]["one_32_plus"]["gap"])
            for name in ("base", "decline")
        }
        for period in (VALIDATION, BACKTEST)
    }
    criteria = {
        "1_validation_negative_and_upper_below_0.001": bool(
            v["delta"] < 0 and v["delta_interval"][1] < UPPER_BOUND
        ),
        "2_backtest_improves": bool(b["delta"] < 0),
        "3_age32_calibration_not_worse": bool(
            all(g["decline"] <= g["base"] for g in gaps.values())
        ),
    }
    return {
        "rule": "DECISIONS D84",
        "criteria": criteria,
        "validation_delta": v["delta"],
        "validation_delta_interval": v["delta_interval"],
        "backtest_delta": b["delta"],
        "age32_abs_gap": gaps,
        "adopt": all(criteria.values()),
    }


def coverage(frame: pd.DataFrame) -> dict:
    """Share of bouts with each family 17 column known, by period (training
    and validation only; the test period stays locked)."""
    splits = Splits(frame)
    return {
        period: {
            "n": len(rows),
            **{c: float(rows[c].notna().mean()) for c in DECLINE},
        }
        for period, rows in (("train", splits.train()), ("valid", splits.valid()))
    }


# --- commands ----------------------------------------------------------------------


def run(args: argparse.Namespace) -> int:
    version, candidate, config, data = _context(args)
    names = [v.name for v in VARIANTS]
    base_frame = build_features(data, config).frame
    record: dict = {
        "candidate": version,
        "variants": {
            v.name: {"antisymmetric_added": list(v.antisymmetric)} for v in VARIANTS
        },
        "seeds": list(args.seeds),
        "coverage": coverage(base_frame),
    }
    logger.info("validation: %d variants x %d seeds", len(VARIANTS), len(args.seeds))
    valid = run_validation(
        data, candidate.recipe, config, list(VARIANTS), args.seeds, args.jobs
    )
    registered = candidate.predict(
        labeled(Splits(base_frame).valid()), calibrated=False
    )
    record["validation_reproduces_candidate"] = (
        bool(np.array_equal(valid[f"base|{args.seeds[0]}|raw"].to_numpy(), registered))
        if args.seeds[0] == SEEDS[0]
        else None
    )
    record[VALIDATION] = validation_summary(valid, names)

    years = list(range(FIRST_YEAR, SPLIT_DATES.test_start.year))
    reason = None
    if args.secondary:
        last = max(b.date for b in data.bouts).year
        years += list(range(SPLIT_DATES.test_start.year, last + 1))
        reason = (
            f"model revision M4.7 of {version} (analysis only; 2025-2026 reported "
            "as a secondary, already-seen check, not used for any decision)"
        )
        registry.log_test_look(args.models, reason)
    logger.info("backtest: %d years x %d variants", len(years), len(VARIANTS))
    bouts = run_backtest(
        data, candidate.recipe, config, list(VARIANTS), years, reason, args.jobs
    )
    saved = json.loads((args.eval / "walk_forward.json").read_text())
    record["backtest_reproduces_saved"] = reproduces_backtest(bouts, saved)
    before = bouts[bouts["year"] < SPLIT_DATES.test_start.year]
    record[BACKTEST] = backtest_summary(before, names)
    record["backtest_by_year"] = {
        str(year): {
            "n": len(rows),
            **{
                name: float(
                    bout_log_loss(
                        rows[name].to_numpy(), rows["label"].to_numpy(dtype=np.float64)
                    ).mean()
                )
                for name in names
            },
        }
        for year, rows in bouts.groupby("year")
    }
    record["age32"] = {
        VALIDATION: age32_table(
            valid, {n: seed_mean_probability(valid, n, "cal") for n in names}
        ),
        BACKTEST: age32_table(before, {n: before[n].to_numpy() for n in names}),
    }
    if args.secondary:
        after = bouts[bouts["year"] >= SPLIT_DATES.test_start.year]
        record[SECONDARY] = backtest_summary(after, names)
        record["age32"][SECONDARY] = age32_table(
            after, {n: after[n].to_numpy() for n in names}
        )
    record["rule"] = apply_rule(record)

    args.out.mkdir(parents=True, exist_ok=True)
    registry.write_json(args.out / "revision.json", record)
    valid.to_parquet(args.out / "validation.parquet", index=False)
    bouts.to_parquet(args.out / "backtest.parquet", index=False)
    print(f"Wrote {args.out / 'revision.json'}")
    print(
        f"validation reproduces candidate: {record['validation_reproduces_candidate']}"
    )
    print(f"backtest reproduces saved: {record['backtest_reproduces_saved']}")
    for name in names:
        v = record[VALIDATION]["variants"][name]["raw"]
        b = record[BACKTEST]["variants"][name]
        print(
            f"  {name:8} validation {v['log_loss']:.4f} delta {v['delta']:+.4f} "
            f"({v['delta_interval'][0]:+.4f} to {v['delta_interval'][1]:+.4f}) | "
            f"backtest {b['log_loss']:.4f} delta {b['delta']:+.4f}"
        )
    print(f"age 32+ |gap|: {record['rule']['age32_abs_gap']}")
    print(f"D84 rule: {record['rule']['criteria']} -> adopt={record['rule']['adopt']}")
    return 0


def ablation(args: argparse.Namespace) -> int:
    """The per-family ablation with family 17 in the model (seeds 0 to 4),
    on the candidate's validation pipeline. Reported, not part of the rule."""
    version, candidate, config, data = _context(args)
    splits = Splits(build_features(data, config).frame)
    splits.assert_test_locked("revision M4.7: ablation")
    recipe = VARIANTS[1].recipe(candidate.recipe)
    families = {**FAMILY_MEMBERS, "decline": DECLINE}
    result = ablate(splits, recipe, families, args.seeds, args.jobs)
    splits.assert_test_locked("revision M4.7: ablation")
    out = {"candidate": version, "with": "decline", "ablation": result}
    args.out.mkdir(parents=True, exist_ok=True)
    registry.write_json(args.out / "ablation.json", out)
    print(f"Wrote {args.out / 'ablation.json'}; full {result['full_log_loss']:.4f}")
    for row in result["families"]:
        print(
            f"  {row['family']:18} n={row['n_features']:3d} "
            f"delta {row['delta']:+.4f} ({row['delta_low']:+.4f} to {row['delta_high']:+.4f})"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ufc.models.revision_m47", description=__doc__.split("\n")[0]
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--db", type=Path, default=Path("data/ufc.db"))
        p.add_argument("--models", type=Path, default=registry.DEFAULT_ROOT)
        p.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
        p.add_argument("--out", type=Path, default=DEFAULT_OUT)
        p.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
        p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))

    r = sub.add_parser("run", help="validation and backtest under the D84 rule")
    common(r)
    r.add_argument(
        "--no-secondary",
        dest="secondary",
        action="store_false",
        help="leave out the 2025 and 2026 folds (the test period)",
    )
    r.set_defaults(func=run)
    a = sub.add_parser("ablation", help="per-family ablation with family 17")
    common(a)
    a.set_defaults(func=ablation)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
