"""Possible veterans: dataset fighters a provisional fighter might be (D78).

A provisional fighter matches no profile under the exact name rules (D49) and
is treated as a debutant. Wikipedia sometimes writes a veteran's name
differently ("Carlos Diego Ferreira" for the dataset's "Diego Ferreira").
This lists, for a person to check, dataset fighters who share his last name,
or whose name contains his or the reverse, and who fought in the same or an
adjacent weight class. It never links: a candidate is evidence, not a match.
A fighter with candidates is "identity unconfirmed" until an override in
``wikipedia_overrides.csv`` resolves him, or a person dismisses each
candidate in ``not_same_fighter.csv``.
"""

from __future__ import annotations

import csv
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from ufc.ingest.identity import WEIGHT_CLASS_LIMITS_LBS
from ufc.ingest.parsing import clean, name_key
from ufc.predict.cards import CardFighter
from ufc.predict.resolve import _names

DISMISSAL_COLUMNS = ("provisional_id", "fighter_id", "note")
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
_DIVISIONS = list(WEIGHT_CLASS_LIMITS_LBS)  # lightest first


def _last_name(key: str) -> str | None:
    words = [w for w in key.split() if w not in _SUFFIXES]
    return words[-1] if words else None


def _rank(weight_class: str | None) -> tuple[bool, int] | None:
    if weight_class is None:
        return None
    division = weight_class.removeprefix("Women's ")
    if division not in _DIVISIONS:
        return None  # catch weight, open weight
    return weight_class != division, _DIVISIONS.index(division)


def _near(bout_class: str | None, classes: Iterable[str | None]) -> bool:
    target = _rank(bout_class)
    if target is None:
        return True  # shortcut: an unranked bout class filters nothing; fine while rare
    return any(
        r is not None and r[0] == target[0] and abs(r[1] - target[1]) <= 1
        for r in map(_rank, classes)
    )


def _related(a: str, b: str) -> bool:
    if _last_name(a) is not None and _last_name(a) == _last_name(b):
        return True
    return f" {a} " in f" {b} " or f" {b} " in f" {a} "


def possible_veterans(
    names: Iterable[str],
    weight_classes: Iterable[str | None],
    dataset: Mapping[str, tuple[str, set[str | None]]],
) -> list[tuple[str, str]]:
    """(fighter ID, name) of dataset fighters related by name to any of
    ``names`` who fought near any of ``weight_classes``; ``dataset`` maps a
    fighter ID to his name and the classes of his bouts."""
    keys = [name_key(n) for n in names]
    weight_classes = list(weight_classes)
    return sorted(
        (
            (fid, name)
            for fid, (name, classes) in dataset.items()
            if any(_related(k, name_key(name)) for k in keys)
            and any(_near(w, classes) for w in weight_classes)
        ),
        key=lambda c: (c[1], c[0]),
    )


def load_dismissals(path: Path | None = None) -> set[tuple[str, str]]:
    """(provisional ID, fighter ID) pairs a person checked: not the same fighter."""
    if path is None:
        path = Path(
            str(resources.files("ufc.predict").joinpath("not_same_fighter.csv"))
        )
    reader = csv.DictReader(path.read_text(encoding="utf-8").splitlines())
    if tuple(reader.fieldnames or ()) != DISMISSAL_COLUMNS:
        raise ValueError(f"{path.name} must have columns {list(DISMISSAL_COLUMNS)}")
    rows = list(reader)
    if any(not clean(r["note"]) for r in rows):
        raise ValueError(f"{path.name}: every dismissal needs a note with evidence")
    return {(clean(r["provisional_id"]), clean(r["fighter_id"])) for r in rows}


@dataclass(frozen=True, slots=True)
class PossibleVeteran:
    provisional_id: str
    name: str
    weight_classes: tuple[str, ...]
    candidates: list[tuple[str, str]]  # (fighter ID, name)


def check_provisionals(
    conn: sqlite3.Connection, dismissed: set[tuple[str, str]]
) -> list[PossibleVeteran]:
    """Every unlinked provisional fighter on a scheduled bout who has
    candidates left after the dismissals."""
    dataset: dict[str, tuple[str, set[str | None]]] = {}
    for row in conn.execute(
        """
        SELECT f.fighter_id, f.name, b.weight_class FROM fighters f
        JOIN bouts b ON f.fighter_id IN (b.fighter_a_id, b.fighter_b_id)
        """
    ):
        dataset.setdefault(row[0], (row[1], set()))[1].add(row[2])
    found: dict[str, tuple[CardFighter, set[str | None]]] = {}
    for row in conn.execute(
        """
        SELECT p.provisional_id, p.name, p.page_title, b.weight_class
        FROM provisional_fighters p JOIN upcoming_bouts b
          ON p.provisional_id IN (b.fighter_a_ref, b.fighter_b_ref)
        WHERE p.fighter_id IS NULL AND b.status = 'scheduled'
        ORDER BY p.provisional_id
        """
    ):
        found.setdefault(row[0], (CardFighter(row[1], row[2]), set()))[1].add(row[3])
    out = []
    for pid, (fighter, classes) in found.items():
        candidates = [
            c
            for c in possible_veterans(_names(fighter), classes, dataset)
            if (pid, c[0]) not in dismissed
        ]
        if candidates:
            out.append(
                PossibleVeteran(
                    pid,
                    fighter.name,
                    tuple(sorted(c or "?" for c in classes)),
                    candidates,
                )
            )
    return out
