"""The GitHub Pages deploy's assembly and safety check (D80). No git, no npm:
the build is a stand-in and the data are the web's synthetic fixtures."""

import shutil
from pathlib import Path

import pytest

from ufc.deploy import pages

FIXTURES = Path(__file__).resolve().parents[1] / "web/src/test/fixtures"


@pytest.fixture
def site(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app</html>")
    (dist / "assets/index-abc.js").write_text("console.log(1)")
    public = tmp_path / "public"
    (public / "bouts").mkdir(parents=True)
    shutil.copy(FIXTURES / "upcoming.json", public / "upcoming.json")
    shutil.copy(FIXTURES / "performance-live.json", public / "performance.json")
    shutil.copy(FIXTURES / "bout.json", public / "bouts/wb0000000000000001.json")
    archive = tmp_path / "archive"
    archive.mkdir()
    odds = tmp_path / "odds"
    odds.mkdir()
    (odds / "snap.json").write_text('{"secretless": "raw response"}')
    files = pages.expected_files(dist, public, archive)
    dest = tmp_path / "out"
    dest.mkdir()
    pages.assemble(dest, files)
    return dest, files, odds


def test_a_clean_site_passes_and_every_route_loads_the_app(site):
    dest, files, odds = site
    assert pages.check(dest, files, odds) == []
    for route in ("performance", "methodology", "bout/wb0000000000000001", "404"):
        assert (dest / f"{route}.html").read_text() == "<html>app</html>"
    assert (dest / ".nojekyll").read_bytes() == b""
    assert (dest / "data/upcoming.json").is_file()


def test_assemble_removes_stale_files_but_keeps_git(site):
    dest, files, _ = site
    (dest / ".git").mkdir()
    (dest / "stale.json").write_text("{}")
    pages.assemble(dest, files)
    assert (dest / ".git").is_dir()
    assert not (dest / "stale.json").exists()


def test_an_extra_or_altered_file_fails(site):
    dest, files, odds = site
    (dest / "notes.txt").write_text("x")
    (dest / "assets/index-abc.js").write_text("changed")
    problems = pages.check(dest, files, odds)
    assert any(p.startswith("notes.txt: not part of") for p in problems)
    assert any(p.startswith("assets/index-abc.js: differs") for p in problems)


@pytest.mark.parametrize(
    "text",
    [
        '{"bookmakers": []}',
        '{"outcomes": [{"name": "A", "price": -150}]}',
        '{"fighter_a_american": -150}',
        '{"fighter_b_american":  120}',
    ],
)
def test_a_raw_bookmaker_price_field_fails(site, text):
    dest, files, odds = site
    (dest / "assets/index-abc.js").write_text(text)
    files["assets/index-abc.js"] = dest / "assets/index-abc.js"  # same bytes as source
    assert any("raw bookmaker price" in p for p in pages.check(dest, files, odds))


def test_a_copy_of_a_stored_odds_file_fails(site):
    dest, files, odds = site
    shutil.copy(odds / "snap.json", dest / "assets/leak.json")
    files["assets/leak.json"] = odds / "snap.json"
    assert any("identical to" in p for p in pages.check(dest, files, odds))


def test_artifacts_are_validated_against_their_schema(site, tmp_path):
    dest, files, odds = site
    bad = tmp_path / "bad.json"
    bad.write_text('{"schema_version": 2, "kind": "prediction_archive"}')
    rel = f"{pages.ARCHIVE_DIR}/wp-1/2026-01-01T00-00-00Z.json"
    (dest / rel).parent.mkdir(parents=True)
    shutil.copy(bad, dest / rel)
    files[rel] = bad
    (dest / "data/upcoming.json").write_text("not json")
    files["data/upcoming.json"] = dest / "data/upcoming.json"
    problems = pages.check(dest, files, odds)
    assert any(p.startswith(rel) for p in problems)
    assert any(p.startswith("data/upcoming.json: not JSON") for p in problems)


def test_a_secret_in_any_file_fails(site):
    dest, files, odds = site
    assert pages.check(dest, files, odds, secrets=("console.log",)) == [
        "assets/index-abc.js: contains a secret"
    ]


def test_gitleaks_findings_fail_the_deploy(site, tmp_path, monkeypatch):
    dest, _, _ = site
    fake = tmp_path / "gitleaks"
    fake.write_text("#!/bin/sh\necho leak found; exit 1\n")
    fake.chmod(0o755)
    monkeypatch.setattr(pages, "_find_gitleaks", lambda: str(fake))
    assert "leak found" in pages.scan_secrets(dest)[0]
    fake.write_text("#!/bin/sh\nexit 0\n")
    assert pages.scan_secrets(dest) == []


def test_git_failure_shows_stderr(tmp_path):
    with pytest.raises(pages.DeployError, match="not a git repository"):
        pages._git("status", cwd=tmp_path)


def test_no_verify_commit_skips_a_failing_hook(tmp_path):
    """The shared pre-commit hook aborts where no .pre-commit-config.yaml exists."""
    ident = ["-c", "user.name=t", "-c", "user.email=t@t"]
    pages._git("init", "-q", cwd=tmp_path)
    hook = tmp_path / ".git/hooks/pre-commit"
    hook.write_text("#!/bin/sh\necho no config >&2; exit 1\n")
    hook.chmod(0o755)
    (tmp_path / "a").write_text("x")
    pages._git("add", "a", cwd=tmp_path)
    with pytest.raises(pages.DeployError, match="no config"):
        pages._git(*ident, "commit", "-q", "-m", "t", cwd=tmp_path)
    pages._git(*ident, "commit", "--no-verify", "-q", "-m", "t", cwd=tmp_path)


def test_deploy_refuses_publish_files_the_state_repo_does_not_hold(
    tmp_path, monkeypatch
):
    """D82: when data/ is the state checkout, unsaved publish/ files stop the deploy
    before anything is built; a dry run is allowed."""
    data = tmp_path / "data"
    (data / "publish/public").mkdir(parents=True)
    pages._git("init", "-q", cwd=data)
    (data / "publish/public/upcoming.json").write_text("{}")
    built = []
    real = pages.subprocess.run

    def run(cmd, *a, **k):
        if cmd[0] != "git":
            built.append(cmd)
            return None
        return real(cmd, *a, **k)

    monkeypatch.setattr(pages.subprocess, "run", run)
    with pytest.raises(pages.DeployError, match="not saved to the state repo"):
        pages.deploy(tmp_path, tmp_path / "work", dry_run=False)
    assert built == []
