"""Debutant calibration: is the model too soft, too harsh, or about right on
bouts where exactly one fighter is a UFC debutant?

    uv run python -m ufc.models.debut

Analysis only: it saves no model and changes no selection. For each sample it
takes the labeled bouts with exactly one debutant, turns every prediction into
the experienced fighter's probability, and reports calibration by bucket and
overall (mean predicted against actual win rate, with intervals).

Samples:

- validation 2023-2024: the M4.5 candidate (the production refit's recipe),
  from the M4.6 record (``validation.parquet``, seed 0, checked to reproduce
  the candidate's recorded validation log loss exactly). Its Platt
  calibrator was fitted on these same bouts, so this sample is not fully out
  of sample.
- walk-forward 2013-2024: the M4.5 recipe's yearly folds, from the M4.6
  record (``data/reports/m46/backtest.parquet``, column ``base``; that run
  checked it reproduces the saved backtest exactly). Out of sample.
- walk-forward 2025-2026: the same folds in the test period, already seen.
  Reading them is logged in ``data/models/test_diagnostics.jsonl``.

The verdict is read from the walk-forward 2013-2024 sample, the one fully
out of sample and not looked at before: the experienced fighter's mean
predicted probability minus their actual win rate, with a bootstrap interval.
An interval above zero is "too harsh on debutants", below zero "too soft",
and one that holds zero "about right".
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ufc.features.build import FEATURES_FILE
from ufc.models import registry
from ufc.models.metrics import bootstrap_mean_interval, log_loss, wilson_interval
from ufc.models.splits import SPLIT_DATES

logger = logging.getLogger(__name__)

DEFAULT_FEATURES = Path("data/features")
DEFAULT_EVAL = Path("data/reports/m45")
DEFAULT_M46 = Path("data/reports/m46")
VALID_COLUMN = "base|0|cal"
DEFAULT_OUT = Path("data/reports/debut")
EDGES = (0.0, 0.4, 0.5, 0.6, 0.7, 1.0)
"""Buckets of the experienced fighter's probability. Fixed before the run;
wider at the ends, where there are few bouts."""
N_BOOT = 2000


def experienced_view(frame: pd.DataFrame, p_a: np.ndarray) -> pd.DataFrame:
    """Labeled bouts with exactly one debutant, as the experienced fighter's
    probability ``p`` and result ``won`` (1 if they won)."""
    one = (frame["a_debut"] ^ frame["b_debut"]).to_numpy() & frame[
        "label"
    ].notna().to_numpy()
    b_new = frame["b_debut"].to_numpy()[one]
    p = np.asarray(p_a, dtype=np.float64)[one]
    y = frame["label"].to_numpy(dtype=np.float64)[one]
    return pd.DataFrame(
        {"p": np.where(b_new, p, 1.0 - p), "won": np.where(b_new, y, 1.0 - y)}
    )


def calibration(view: pd.DataFrame, edges=EDGES) -> dict:
    """Buckets and overall figures for one sample."""
    p, won = view["p"].to_numpy(), view["won"].to_numpy()
    index = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    buckets = []
    for i in range(len(edges) - 1):
        m = index == i
        n = int(m.sum())
        wins = float(won[m].sum())
        low, high = wilson_interval(wins, n)
        buckets.append(
            {
                "low": edges[i],
                "high": edges[i + 1],
                "n": n,
                "mean_predicted": float(p[m].mean()) if n else None,
                "actual": wins / n if n else None,
                "actual_low": low if n else None,
                "actual_high": high if n else None,
            }
        )
    n = len(p)
    low, high = wilson_interval(float(won.sum()), n)
    gap = bootstrap_mean_interval(p - won, n_boot=N_BOOT)
    return {
        "n": n,
        "mean_predicted": float(p.mean()) if n else None,
        "actual": float(won.mean()) if n else None,
        "actual_low": low,
        "actual_high": high,
        "debutant_win_rate": float(1.0 - won.mean()) if n else None,
        "debutant_win_rate_interval": [1.0 - high, 1.0 - low],
        "gap_predicted_minus_actual": gap,
        "log_loss": log_loss(p, won),
        "buckets": buckets,
    }


def verdict(record: dict) -> str:
    gap = record["gap_predicted_minus_actual"]
    if gap["low"] > 0:
        return "too harsh on debutants"
    if gap["high"] < 0:
        return "too soft on debutants"
    return "about right"


def markdown(samples: dict) -> str:
    """The tables for docs/MODEL_REPORT.md."""
    out = []
    for name, r in samples.items():
        g = r["gap_predicted_minus_actual"]
        out += [
            (
                f"**{name}**: {r['n']} bouts; experienced fighter predicted "
                f"{100 * r['mean_predicted']:.1f}%, won {100 * r['actual']:.1f}% "
                f"({100 * r['actual_low']:.1f} to {100 * r['actual_high']:.1f}); "
                f"gap {100 * g['mean']:+.1f} pts ({100 * g['low']:+.1f} to "
                f"{100 * g['high']:+.1f}); debutant win rate "
                f"{100 * r['debutant_win_rate']:.1f}%; verdict: {r['verdict']}."
            ),
            "",
            (
                "| experienced fighter's probability | bouts | mean predicted | actual"
                " win rate | 95% interval |"
            ),
            "|---|---:|---:|---:|---:|",
        ]
        for b in r["buckets"]:
            if not b["n"]:
                continue
            out.append(
                f"| {100 * b['low']:.0f}% to {100 * b['high']:.0f}% | {b['n']} | "
                f"{100 * b['mean_predicted']:.1f}% | {100 * b['actual']:.1f}% | "
                f"{100 * b['actual_low']:.1f} to {100 * b['actual_high']:.1f} |"
            )
        out.append("")
    return "\n".join(out)


def _with_flags(frame: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    out = frame.merge(flags, on="bout_id", how="left", suffixes=("", "_table"))
    if out["a_debut"].isna().any():
        raise ValueError("bouts missing from the feature table")
    if not (out["label"].isna() | (out["label"] == out["label_table"])).all():
        raise ValueError("labels differ from the feature table")
    out[["a_debut", "b_debut"]] = out[["a_debut", "b_debut"]].astype(bool)
    return out


def year_table(by_year: dict) -> str:
    out = [
        "| year | bouts | mean predicted | actual win rate | gap (pts) | 95% interval |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for year, r in by_year.items():
        note = (
            " (test period, already seen)"
            if year >= SPLIT_DATES.test_start.year
            else ""
        )
        out.append(
            f"| {year}{note} | {r['n']} | {100 * r['mean_predicted']:.1f}% | "
            f"{100 * r['actual']:.1f}% | {100 * r['gap']:+.1f} | "
            f"{100 * r['gap_low']:+.1f} to {100 * r['gap_high']:+.1f} |"
        )
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(prog="python -m ufc.models.debut")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--models", type=Path, default=registry.DEFAULT_ROOT)
    parser.add_argument("--eval", type=Path, default=DEFAULT_EVAL)
    parser.add_argument("--m46", type=Path, default=DEFAULT_M46)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    selection = json.loads((args.eval / "selection.json").read_text())
    version = selection["version"]
    # Debut flags count earlier bouts only; no fitted parameter touches them.
    flags = pd.read_parquet(
        args.features / FEATURES_FILE,
        columns=["bout_id", "label", "a_debut", "b_debut"],
    ).rename(columns={"label": "label_table"})

    valid = _with_flags(pd.read_parquet(args.m46 / "validation.parquet"), flags)
    # Seed 0 is the registered candidate's fit: it must reproduce its record.
    recorded = selection["validation"]["by_attributes"]["no attribute gap"]["model"]
    got = log_loss(valid[VALID_COLUMN].to_numpy(), valid["label"].to_numpy())
    if got != recorded["log_loss"] or len(valid) != recorded["n"]:
        raise ValueError(f"{VALID_COLUMN} does not reproduce {version}'s validation")

    registry.log_test_look(
        args.models,
        f"debutant calibration of {version}, 2025-2026 folds (analysis only)",
    )
    backtest = _with_flags(pd.read_parquet(args.m46 / "backtest.parquet"), flags)
    early = backtest[backtest["year"] < SPLIT_DATES.test_start.year]
    late = backtest[backtest["year"] >= SPLIT_DATES.test_start.year]
    recent = early[early["year"] >= SPLIT_DATES.valid_start.year]

    samples = {
        "walk-forward 2013-2024 (out of sample; decides the verdict)": calibration(
            experienced_view(early, early["base"].to_numpy())
        ),
        "walk-forward 2023-2024 (out of sample, the validation years)": calibration(
            experienced_view(recent, recent["base"].to_numpy())
        ),
        "validation 2023-2024 (registered candidate; calibrator fitted on these "
        "bouts)": calibration(experienced_view(valid, valid[VALID_COLUMN].to_numpy())),
        "walk-forward 2025-2026 (test period, already seen)": calibration(
            experienced_view(late, late["base"].to_numpy())
        ),
    }
    for r in samples.values():
        r["verdict"] = verdict(r)
    by_year = {}
    for year, rows in backtest.groupby("year"):
        r = calibration(experienced_view(rows, rows["base"].to_numpy()))
        g = r["gap_predicted_minus_actual"]
        by_year[int(year)] = {
            k: r[k]
            for k in ("n", "mean_predicted", "actual", "actual_low", "actual_high")
        } | {"gap": g["mean"], "gap_low": g["low"], "gap_high": g["high"]}
    record = {
        "candidate": version,
        "edges": list(EDGES),
        "n_boot": N_BOOT,
        "samples": samples,
        "walk_forward_by_year": by_year,
        "verdict": next(iter(samples.values()))["verdict"],
    }
    args.out.mkdir(parents=True, exist_ok=True)
    registry.write_json(args.out / "debut.json", record)
    sys.stdout.write(markdown(samples) + year_table(by_year))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
