import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BRITISH = re.compile(
    r"\b(favour\w*|defence\w*|colour\w*|labell\w*|behaviour\w*|modell\w*|normalis\w*"
    r"|centre\w*|organis\w*|analyse\w*|analysing|optimis\w*)\b",
    re.IGNORECASE,
)
SUFFIXES = {".py", ".md", ".ts", ".tsx", ".json", ".css", ".html"}


def test_no_british_spellings() -> None:
    hits = []
    for d in ("src", "web/src", "scripts", "docs"):
        for p in (ROOT / d).rglob("*"):
            if p.suffix in SUFFIXES and p.is_file() and "node_modules" not in p.parts:
                for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                    if BRITISH.search(line):
                        hits.append(f"{p.relative_to(ROOT)}:{i}")
    assert not hits, hits[:20]
