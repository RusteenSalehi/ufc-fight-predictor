"""Publish the static site and its data to GitHub Pages (DECISIONS D80).

The site is assembled into a worktree of the orphan ``gh-pages`` branch, so no
data file ever touches ``main``. Nothing is committed or pushed unless every
safety check passes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import subprocess
from pathlib import Path

from pydantic import BaseModel, ValidationError

from ufc.publish.schemas import ArchiveSnapshot, BoutArtifact, Performance, Upcoming

logger = logging.getLogger(__name__)

BASE_PATH = "/ufc-fight-predictor/"
BRANCH = "gh-pages"
# Client-side routes with no parameter (web/src/routes.tsx); bout pages are added per file.
STATIC_ROUTES = ("performance", "methodology")
DATA_DIR = (
    "data"  # site path of data/publish/public; the frontend reads BASE_URL + "data"
)
ARCHIVE_DIR = "archive/predictions"
NOJEKYLL = ".nojekyll"

# Keys of a raw The Odds API response; no public artifact uses any of them (D73).
RAW_ODDS_KEY = re.compile(rb'"(bookmakers|price|outcomes|markets|last_update)"\s*:')
# The schema keeps raw American prices null; anything else is a raw price.
AMERICAN_PRICE = re.compile(rb'"\w*american"\s*:\s*+(?!null\b)')


class DeployError(RuntimeError):
    pass


def expected_files(dist: Path, public: Path, archive: Path) -> dict[str, Path | None]:
    """Every file the deploy directory may hold, mapped to the file it must
    equal byte for byte (``None``: an empty file)."""
    out: dict[str, Path | None] = {
        p.relative_to(dist).as_posix(): p for p in dist.rglob("*") if p.is_file()
    }
    index = dist / "index.html"
    if not index.is_file():
        raise DeployError(f"{index} is missing; did the build run?")
    # GitHub Pages has no rewrites but serves /x from x.html with a 200.
    routes = list(STATIC_ROUTES) + [
        f"bout/{p.stem}" for p in sorted((public / "bouts").glob("*.json"))
    ]
    for route in routes:
        out[f"{route}.html"] = index
    out["404.html"] = index
    out[NOJEKYLL] = None
    for root, prefix in ((public, DATA_DIR), (archive, ARCHIVE_DIR)):
        for p in root.rglob("*"):
            if p.is_file():
                out[f"{prefix}/{p.relative_to(root).as_posix()}"] = p
    return out


def assemble(dest: Path, files: dict[str, Path | None]) -> None:
    """Replace everything in ``dest`` except ``.git`` with ``files``."""
    for child in dest.iterdir():
        if child.name == ".git":
            continue
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    for rel, src in files.items():
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if src is None:
            target.write_bytes(b"")
        else:
            shutil.copyfile(src, target)


def _schema_for(rel: str) -> type[BaseModel] | None:
    if rel == f"{DATA_DIR}/upcoming.json":
        return Upcoming
    if rel == f"{DATA_DIR}/performance.json":
        return Performance
    if re.fullmatch(rf"{DATA_DIR}/bouts/[^/]+\.json", rel):
        return BoutArtifact
    if re.fullmatch(rf"{ARCHIVE_DIR}/[^/]+/[^/]+\.json", rel):
        return ArchiveSnapshot
    return None


def check(
    dest: Path,
    files: dict[str, Path | None],
    odds_dir: Path,
    secrets: tuple[str, ...] = (),
) -> list[str]:
    """Problems that must stop the push; empty when ``dest`` is safe to publish."""
    problems: list[str] = []
    present = {
        p.relative_to(dest).as_posix(): p
        for p in dest.rglob("*")
        if p.is_file() and ".git" not in p.relative_to(dest).parts
    }
    for rel in sorted(present.keys() - files.keys()):
        problems.append(
            f"{rel}: not part of the built site, public/ or archive/predictions/"
        )
    for rel in sorted(files.keys() - present.keys()):
        problems.append(f"{rel}: missing")

    odds_hashes = {
        hashlib.sha256(p.read_bytes()).hexdigest(): p
        for p in (odds_dir.rglob("*") if odds_dir.is_dir() else ())
        if p.is_file()
    }
    for rel, path in sorted(present.items()):
        body = path.read_bytes()
        src = files.get(rel, path)
        if rel in files and body != (b"" if src is None else src.read_bytes()):
            problems.append(f"{rel}: differs from its source")
        if (odds := odds_hashes.get(hashlib.sha256(body).hexdigest())) is not None:
            problems.append(f"{rel}: identical to {odds}")
        if m := RAW_ODDS_KEY.search(body) or AMERICAN_PRICE.search(body):
            problems.append(f"{rel}: raw bookmaker price field {m.group(0)[:40]!r}")
        if any(s.encode() in body for s in secrets):
            problems.append(f"{rel}: contains a secret")
        if rel.startswith((f"{DATA_DIR}/", f"{ARCHIVE_DIR}/")):
            model = _schema_for(rel)
            if model is None:
                problems.append(f"{rel}: no artifact schema for this path")
                continue
            try:
                raw = json.loads(body)
                # Snapshots archived before D75 say schema_version 1 and are never
                # rewritten; their fields are unchanged in version 2.
                if (
                    model is ArchiveSnapshot
                    and isinstance(raw, dict)
                    and raw.get("schema_version") == 1
                ):
                    raw["schema_version"] = 2
                model.model_validate(raw)
            except ValidationError as exc:
                problems.append(f"{rel}: {exc.errors()[0]['msg']}")
            except ValueError as exc:
                problems.append(f"{rel}: not JSON: {exc}")
    return problems


def _git(*args: str, cwd: Path | None = None) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
        ).stdout.strip()
    except subprocess.CalledProcessError as exc:
        raise DeployError(
            f"git {' '.join(args)} failed ({exc.returncode}): "
            f"{(exc.stderr or exc.stdout or '').strip()}"
        ) from exc


def _find_gitleaks() -> str:
    """The gitleaks on PATH, else the copy pre-commit installed for this repo."""
    found = shutil.which("gitleaks") or next(
        iter(
            sorted(
                Path.home().glob(
                    ".cache/pre-commit/repo*/golangenv-default/bin/gitleaks"
                )
            )
        ),
        None,
    )
    if not found:
        raise DeployError(
            "gitleaks not found (PATH or the pre-commit cache); refusing to deploy "
            "without a secret scan. Run `uv run pre-commit install-hooks`."
        )
    return str(found)


def scan_secrets(dest: Path) -> list[str]:
    """Run gitleaks over the assembled files (not git history); problems if it finds any."""
    run = subprocess.run(
        [_find_gitleaks(), "dir", "--no-banner", "--redact", str(dest)],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if run.returncode == 0:
        return []
    return [f"gitleaks ({run.returncode}): {(run.stdout + run.stderr).strip()}"]


def _add_worktree(repo: Path, where: Path) -> None:
    remote = (
        subprocess.run(
            ["git", "ls-remote", "--exit-code", "--heads", "origin", BRANCH],
            cwd=repo,
            capture_output=True,
            timeout=60,
            check=False,
        ).returncode
        == 0
    )
    if remote:
        _git("fetch", "origin", BRANCH, cwd=repo)
        _git("worktree", "add", "-B", BRANCH, str(where), f"origin/{BRANCH}", cwd=repo)
    elif _git("branch", "--list", BRANCH, cwd=repo):
        _git("worktree", "add", str(where), BRANCH, cwd=repo)
    else:
        _git("worktree", "add", "--orphan", "-b", BRANCH, str(where), cwd=repo)


def deploy(
    repo: Path,
    work: Path,
    *,
    dry_run: bool,
    secrets: tuple[str, ...] = (),
) -> int:
    """Build, assemble into ``work``, check, then (unless ``dry_run``) commit
    to ``gh-pages`` and push it. Returns a process exit code."""
    web = repo / "web"
    data = repo / "data"
    # D82: the site never shows files the state repo does not hold yet.
    if (
        not dry_run
        and (data / ".git").exists()
        and _git("status", "--porcelain", "--", "publish", cwd=data)
    ):
        raise DeployError(
            "data/publish/ has changes not saved to the state repo; "
            "run `uv run python -m ufc.deploy state-save` first"
        )
    logger.info("building the site with base %s", BASE_PATH)
    subprocess.run(
        ["npm", "run", "build", "--", f"--base={BASE_PATH}"], cwd=web, check=True
    )
    files = expected_files(
        web / "dist",
        repo / "data/publish/public",
        repo / "data/publish/archive/predictions",
    )
    if not dry_run:
        _add_worktree(repo, work)
    try:
        work.mkdir(parents=True, exist_ok=True)
        assemble(work, files)
        problems = check(work, files, repo / "data/odds", secrets)
        problems += scan_secrets(work)
        if problems:
            for p in problems:
                logger.error("UNSAFE: %s", p)
            logger.error(
                "%d problem(s); nothing was committed or pushed", len(problems)
            )
            return 1
        logger.info("%d files passed every check", len(files))
        if dry_run:
            logger.info(
                "dry run: site assembled in %s; nothing committed or pushed", work
            )
            return 0
        _git(
            "add", "--all", "--force", ".", cwd=work
        )  # --force: .gitignore names data/
        if not _git("status", "--porcelain", cwd=work):
            logger.info("gh-pages already matches this build; nothing to push")
            return 0
        head = _git("rev-parse", "--short", "HEAD", cwd=repo)
        dirty = "-dirty" if _git("status", "--porcelain", cwd=repo) else ""
        # --no-verify: the shared pre-commit hook needs a config the orphan branch lacks;
        # scan_secrets above already scanned exactly these files.
        _git(
            "commit",
            "--no-verify",
            "-q",
            "-m",
            f"Deploy site from {head}{dirty}",
            cwd=work,
        )
        subprocess.run(
            ["git", "push", "origin", BRANCH], cwd=work, check=True, timeout=300
        )
        logger.info("pushed %s", BRANCH)
        return 0
    finally:
        if not dry_run:
            _git("worktree", "remove", "--force", str(work), cwd=repo)
