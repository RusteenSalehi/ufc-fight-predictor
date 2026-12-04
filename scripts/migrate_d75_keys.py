"""Rename the JSON keys D75 renamed in stored data, changing no values.

Stored reports predate D75 and still carry the British keys, which the publish
gate rejects. Re-running evaluation would reopen the test period, so rename the
keys in place. Each changed file is backed up next to itself as <name>.pre-d75.
data/publish is skipped: `ufc.predict refresh` regenerates it (archive is evidence).
"""

import json
import re
import shutil
import sys
from pathlib import Path

RENAMES = {
    "favourite_win_rate": "favorite_win_rate",
    "favoured_name": "favored_name",
    "favoured": "favored",
}
SKIP = {"publish", "external", "raw"}  # raw odds snapshots are stored as received
KEY = re.compile('"(' + "|".join(RENAMES) + r')"(\s*:)')


def renamed(o):
    if isinstance(o, dict):
        return {RENAMES.get(k, k): renamed(v) for k, v in o.items()}
    if isinstance(o, list):
        return [renamed(v) for v in o]
    return o


def main(root: Path = Path("data")) -> None:
    changed = 0
    for p in sorted(root.rglob("*")):
        if p.suffix not in (".json", ".jsonl") or SKIP & set(p.relative_to(root).parts):
            continue
        text = p.read_text()
        counts = {k: len(re.findall('"' + k + r'"\s*:', text)) for k in RENAMES}
        if not any(counts.values()):
            continue
        new = KEY.sub(lambda m: f'"{RENAMES[m.group(1)]}"{m.group(2)}', text)
        loads = (
            (lambda t: [json.loads(x) for x in t.splitlines() if x.strip()])
            if p.suffix == ".jsonl"
            else json.loads
        )
        # only keys may differ: same structure and values once the old file is renamed
        assert loads(new) == renamed(loads(text)), p
        shutil.copy2(p, p.with_name(p.name + ".pre-d75"))
        p.write_text(new)
        changed += 1
        print(p, {k: v for k, v in counts.items() if v})
    print(f"{changed} file(s) changed")


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:]))
