"""uv run python -m ufc.deploy pages             build, check, commit to gh-pages, push it
uv run python -m ufc.deploy pages --dry-run   build and check only; nothing committed or pushed
"""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path

from ufc.deploy import pages
from ufc.odds.capture import OddsError, load_key

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ufc.deploy")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pages", help="publish the site to the gh-pages branch")
    p.add_argument(
        "--dry-run", action="store_true", help="assemble and check, do not push"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        secrets: tuple[str, ...] = (load_key(),)
    except OddsError:
        secrets = ()
    repo = Path(__file__).resolve().parents[3]
    work = Path(tempfile.mkdtemp(prefix="ufc-pages-"))
    try:
        return pages.deploy(repo, work, dry_run=args.dry_run, secrets=secrets)
    except pages.DeployError as exc:
        logger.error("Cannot deploy: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
