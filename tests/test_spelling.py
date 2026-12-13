import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRITISH = re.compile(
    r"\b(favour\w*|defence\w*|colour\w*|labell\w*|behaviour\w*|modell\w*|normalis\w*"
    r"|centre\w*|organis\w*|analyse\w*|analysing|optimis\w*)\b",
    re.IGNORECASE,
)
SUFFIXES = {".py", ".md", ".ts", ".tsx", ".json", ".css", ".html"}
# Historical references to the D75 rename, quoted on purpose: the migration
# script as a whole, and in DECISIONS.md only these exact backticked keys.
SKIP_FILES = {"scripts/migrate_d75_keys.py"}
QUOTED_KEYS = {
    "docs/DECISIONS.md": [
        f"`{k}`"
        for k in (
            "favourite_win_rate",
            "favoured",
            "favoured_name",
            "n_labelled",
            "mean_favoured_*",
            "mean_favourite",
            "elo_favourite_mean",
        )
    ]
}


def test_no_british_spellings() -> None:
    hits = []
    for d in ("src", "web/src", "scripts", "docs"):
        for p in (ROOT / d).rglob("*"):
            rel = p.relative_to(ROOT).as_posix()
            if rel in SKIP_FILES:
                continue
            if p.suffix in SUFFIXES and p.is_file() and "node_modules" not in p.parts:
                for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                    for quoted in QUOTED_KEYS.get(rel, ()):
                        line = line.replace(quoted, "")
                    if BRITISH.search(line):
                        hits.append(f"{rel}:{i}")
    assert not hits, hits[:20]
