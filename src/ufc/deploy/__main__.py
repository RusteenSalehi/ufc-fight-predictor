"""uv run python -m ufc.deploy pages             build, check, commit to gh-pages, push it
uv run python -m ufc.deploy pages --dry-run   build and check only; nothing committed or pushed
uv run python -m ufc.deploy state-check       the integrity check before saving state (D82)
uv run python -m ufc.deploy state-save        the check, then upload the database and push data/
uv run python -m ufc.deploy state-load        fetch the database db.json names, hash-checked
uv run python -m ufc.deploy state-pull        git pull data/ (fast-forward only), then state-load
uv run python -m ufc.deploy state-prune       drop backups the retention rule allows
uv run python -m ufc.deploy redact            stdin to stdout with secret values masked
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from ufc.deploy import pages, state
from ufc.odds.capture import OddsError, load_key
from ufc.publish.live import load_confirmations

logger = logging.getLogger(__name__)
SECRET_ENV = ("ODDS_API_KEY", "GH_TOKEN", "GITHUB_TOKEN")


def run_pages(args: argparse.Namespace) -> int:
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


def run_check(args: argparse.Namespace) -> bool:
    problems = state.check(args.state, args.db, args.before, load_confirmations())
    for p in problems:
        logger.error("STATE CHECK: %s", p)
    if problems:
        logger.error("%d problem(s); nothing saved", len(problems))
    else:
        logger.info("state check passed")
    return not problems


def run_state(args: argparse.Namespace) -> int:
    now = datetime.now(UTC)
    if args.command == "state-check":
        return 0 if run_check(args) else 1
    if args.command == "state-save":
        if not state.is_checkout(args.state):
            logger.error("%s is not a checkout of the state repo", args.state)
            return 1
        if not run_check(args):
            return 1
        run = os.environ.get("GITHUB_RUN_ID")
        url = (
            f"{os.environ['GITHUB_SERVER_URL']}/{os.environ['GITHUB_REPOSITORY']}"
            f"/actions/runs/{run}"
            if run
            else None
        )
        state.save(args.state, args.db, now, url)
        return 0
    if args.command == "state-pull":
        state.pull(args.state)
    if args.command in ("state-load", "state-pull"):
        logger.info("database: %s", state.load(args.state, args.db, now))
        return 0
    dropped = state.prune(
        args.state, args.db, now, local=args.local, dry_run=args.dry_run
    )
    verb = "would drop" if args.dry_run else "dropped"
    logger.info("%s %d backup(s): %s", verb, len(dropped), ", ".join(dropped) or "none")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ufc.deploy")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pages", help="publish the site to the gh-pages branch")
    p.add_argument(
        "--dry-run", action="store_true", help="assemble and check, do not push"
    )
    for name, text in (
        ("state-check", "compare the run's backup with the new state"),
        ("state-save", "check, upload the database, commit and push data/"),
        ("state-load", "download the database db.json names"),
        ("state-pull", "pull data/ (fast-forward only), then state-load"),
        ("state-prune", "delete backups the retention rule drops"),
    ):
        s = sub.add_parser(name, help=text)
        s.add_argument("--state", type=Path, default=Path("data"))
        s.add_argument("--db", type=Path, default=Path("data/ufc.db"))
        if name in ("state-check", "state-save"):
            s.add_argument(
                "--before", type=Path, help="the backup taken at the start of the run"
            )
        if name == "state-prune":
            s.add_argument(
                "--local", action="store_true", help="data/backups/, not release assets"
            )
            s.add_argument(
                "--dry-run", action="store_true", help="list, delete nothing"
            )
    sub.add_parser("redact", help="mask secret values from the environment")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "pages":
        return run_pages(args)
    if args.command == "redact":
        secrets = {k: os.environ.get(k, "") for k in SECRET_ENV}
        sys.stdout.write(state.redact(sys.stdin.read(), secrets))
        return 0
    try:
        return run_state(args)
    except state.StateError as exc:
        logger.error("State: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
