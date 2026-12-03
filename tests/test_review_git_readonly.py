"""The read-only ``agent-loop-review-git`` wrapper for restricted reviewers (#2220)."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from coding_review_agent_loop import review_git_readonly as wrapper

ALLOWED = [
    ["diff", "origin/main...HEAD"],
    ["diff", "--stat", "HEAD~1", "HEAD"],
    ["diff", "--name-only", "--cached"],
    ["diff", "-U5", "--find-renames", "-M", "main..HEAD", "--", "src/app.py"],
    ["diff", "--unified=0", "--name-status"],
    ["show", "HEAD"],
    ["show", "--stat", "--pretty=fuller", "HEAD~2"],
    ["show", "-U3", "abc123"],
    ["log", "--oneline", "-n", "5"],
    ["log", "-3", "--stat", "--pretty=oneline"],
    ["log", "--max-count=2", "-p", "--name-only", "HEAD@{1}"],
    ["status", "--short"],
    ["status", "--porcelain"],
]

REJECTED = [
    [],
    ["checkout", "main"],
    ["commit", "-m", "x"],
    ["diff", "--output=/tmp/out.txt", "HEAD~1"],
    ["diff", "HEAD~1", "--output", "/tmp/out.txt"],
    ["diff", "--out=/tmp/out.txt"],
    ["log", "--outp", "/tmp/out.txt"],
    ["diff", "--ext-diff"],
    ["diff", "--textconv"],
    ["log", "--show-signature"],
    ["log", "--format=%G?"],
    ["show", "--pretty=format:%G?"],
    ["log", "--pretty=tformat:%H"],
    ["-c", "diff.external=/bin/sh", "diff"],
    ["--git-dir=/tmp/x", "status"],
    ["-C", "/", "status"],
    ["diff", "-c"],
    ["diff", "-U5x"],
    ["log", "-n"],
    ["log", "-n", "x"],
    ["diff", "--", "-rf"],
    ["diff", "-rf"],
    ["status", "HEAD"],
    ["diff", "a;b"],
    ["diff", "$(touch /tmp/x)"],
]


@pytest.mark.parametrize("args", ALLOWED, ids=[" ".join(a) for a in ALLOWED])
def test_allowed_forms_validate(args):
    assert wrapper.validate_args(args) == args


@pytest.mark.parametrize("args", REJECTED, ids=[" ".join(a) or "empty" for a in REJECTED])
def test_rejected_forms_exit_nonzero_without_spawning_git(args, monkeypatch, capsys):
    import coding_review_agent_loop.secure_git as secure_git

    spawned: list[object] = []
    monkeypatch.setattr(secure_git, "local_command", lambda *a, **k: spawned.append(a) or ([], {}, ()))
    code = wrapper.main(args, spawn=lambda *a, **k: spawned.append(a))
    assert code == 2
    assert spawned == []
    err = capsys.readouterr().err
    assert "refused" in err and "Allowed read-only forms" in err


@pytest.mark.parametrize(
    "args,expected",
    [
        (["diff", "HEAD~1"], ["--no-optional-locks", "diff", "HEAD~1"]),
        (["log", "-n", "1"], ["--no-optional-locks", "log", "--no-show-signature", "-n", "1"]),
        (["show", "HEAD"], ["--no-optional-locks", "show", "--no-show-signature", "HEAD"]),
        (["status", "--short"], ["--no-optional-locks", "status", "--short"]),
    ],
)
def test_allowed_forms_reach_local_command_with_the_confined_argv(args, expected, monkeypatch, tmp_path):
    import coding_review_agent_loop.secure_git as secure_git

    calls: list[tuple] = []

    def fake_local_command(argv, *, checkout=None, environ=None):
        calls.append((list(argv), checkout))
        return ["/usr/bin/git", "--no-pager", *argv], {"PATH": "/usr/bin"}, (99,)

    spawns: list[dict] = []

    def fake_spawn(command, **kwargs):
        spawns.append({"command": command, **kwargs})
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(secure_git, "local_command", fake_local_command)
    monkeypatch.setenv(wrapper.WORKDIR_ENV, str(tmp_path))
    assert wrapper.main(args, spawn=fake_spawn) == 0
    assert calls == [(expected, Path(str(tmp_path)))]
    # The exact env and pass_fds from local_command reach the spawn, so the
    # child-execution guard stays in effect.
    assert spawns[0]["env"] == {"PATH": "/usr/bin"}
    assert spawns[0]["pass_fds"] == (99,)
    assert spawns[0]["cwd"] == str(tmp_path)


def test_local_command_refusal_exits_nonzero(monkeypatch, tmp_path, capsys):
    import coding_review_agent_loop.secure_git as secure_git
    from coding_review_agent_loop.errors import AgentLoopError

    def refusing(*_a, **_k):
        raise AgentLoopError("Unsupported Git confinement: tool code lies in the agent checkout.")

    monkeypatch.setattr(secure_git, "local_command", refusing)
    monkeypatch.setenv(wrapper.WORKDIR_ENV, str(tmp_path))
    assert wrapper.main(["status"], spawn=lambda *a, **k: pytest.fail("spawned")) == 2
    assert "Unsupported Git confinement" in capsys.readouterr().err


def _git(repo: Path, *args: str, **kwargs) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        check=True, capture_output=True, text=True, **kwargs,
    ).stdout


@pytest.fixture
def hostile_repo(tmp_path):
    """A repo whose config, attributes and history request every helper."""
    repo = tmp_path / "repo"
    repo.mkdir()
    sentinel = tmp_path / "helper-ran.txt"
    shadow_sentinel = tmp_path / "shadow-imported.txt"
    helper = tmp_path / "helper.sh"
    helper.write_text(f"#!/bin/sh\necho ran >> {sentinel}\ncat \"$@\" 2>/dev/null\n", encoding="utf-8")
    helper.chmod(0o755)
    _git(repo, "init", "-q")
    (repo / ".gitattributes").write_text("*.txt diff=probe\n", encoding="utf-8")
    (repo / "notes.txt").write_text("first version\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    (repo / "notes.txt").write_text("second version\n", encoding="utf-8")
    _git(repo, "add", "-A")
    tree = _git(repo, "write-tree").strip()
    parent = _git(repo, "rev-parse", "HEAD").strip()
    body = (
        f"tree {tree}\nparent {parent}\n"
        "author t <t@example.invalid> 1700000000 +0000\n"
        "committer t <t@example.invalid> 1700000000 +0000\n"
        "gpgsig -----BEGIN PGP SIGNATURE-----\n \n AAAA\n -----END PGP SIGNATURE-----\n\n"
        "signed commit subject\n"
    )
    signed = subprocess.run(
        ["git", "-C", str(repo), "hash-object", "-t", "commit", "-w", "--stdin"],
        input=body, check=True, capture_output=True, text=True,
    ).stdout.strip()
    _git(repo, "update-ref", "HEAD", signed)
    for key, value in (
        ("diff.probe.textconv", str(helper)),
        ("diff.external", str(helper)),
        ("gpg.program", str(helper)),
        ("log.showSignature", "true"),
        ("core.pager", str(helper)),
    ):
        _git(repo, "config", key, value)
    shadow = repo / "coding_review_agent_loop"
    shadow.mkdir()
    (shadow / "__init__.py").write_text(
        f"open({str(shadow_sentinel)!r}, 'a').write('imported')\n", encoding="utf-8"
    )
    return repo, helper, sentinel, shadow_sentinel


def _launch(launcher_dir: Path, repo: Path, helper: Path, *args: str) -> subprocess.CompletedProcess:
    env = {
        "PATH": os.pathsep.join((str(launcher_dir), "/usr/bin", "/bin")),
        "HOME": str(repo.parent),
        wrapper.WORKDIR_ENV: str(repo),
        # Hostile parent environment: none of these may take effect.
        "GIT_EXTERNAL_DIFF": str(helper),
        "GIT_PAGER": str(helper),
        "PYTHONPATH": str(repo),
        "PYTHONSTARTUP": str(repo / "coding_review_agent_loop" / "__init__.py"),
    }
    return subprocess.run(
        [str(launcher_dir / wrapper.LAUNCHER_NAME), *args],
        cwd=repo, env=env, capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL,
    )


def _snapshot(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".git" not in path.relative_to(root).parts
    }


def test_launcher_runs_confined_reads_and_refuses_write_and_helper_forms(hostile_repo, tmp_path):
    """`review-git-wrapper`: real git in a hostile temp repo through the isolated launcher."""
    repo, helper, sentinel, shadow_sentinel = hostile_repo
    launcher_dir = wrapper.install_review_git_launcher(root=tmp_path / "launchers")
    assert not str(launcher_dir).startswith(str(repo))
    before = _snapshot(tmp_path)

    diff = _launch(launcher_dir, repo, helper, "diff", "HEAD~1", "HEAD")
    assert diff.returncode == 0, diff.stderr
    assert "-first version" in diff.stdout and "+second version" in diff.stdout
    log = _launch(launcher_dir, repo, helper, "log", "--oneline", "-n", "1")
    assert log.returncode == 0, log.stderr
    assert "signed commit subject" in log.stdout
    show = _launch(launcher_dir, repo, helper, "show", "--stat", "HEAD")
    assert show.returncode == 0, show.stderr
    assert "signed commit subject" in show.stdout
    status = _launch(launcher_dir, repo, helper, "status", "--short")
    assert status.returncode == 0, status.stderr

    out = tmp_path / "written.txt"
    for rejected in (
        ("diff", f"--output={out}", "HEAD~1"),
        ("diff", "HEAD~1", "--output", str(out)),
        ("diff", f"--out={out}"),
        ("log", "--outp", str(out)),
        ("diff", "--ext-diff", "HEAD~1"),
        ("diff", "--textconv", "HEAD~1"),
        ("log", "--show-signature", "-n", "1"),
        ("log", "--format=%G?", "-n", "1"),
        ("-c", f"diff.external={helper}", "diff"),
        ("--git-dir=.git", "status"),
        ("fetch",),
        ("diff", "-rf"),
    ):
        refused = _launch(launcher_dir, repo, helper, *rejected)
        assert refused.returncode == 2, rejected
        assert "refused" in refused.stderr
    assert not out.exists()
    assert not sentinel.exists(), "an external diff, textconv, pager or GPG helper ran"
    assert not shadow_sentinel.exists(), "checkout-controlled Python was imported"
    after = _snapshot(tmp_path)
    assert {k: v for k, v in after.items() if not k.startswith("launchers/")} == {
        k: v for k, v in before.items() if not k.startswith("launchers/")
    }


def test_launcher_is_content_addressed_and_uses_isolated_python(tmp_path):
    first = wrapper.install_review_git_launcher(root=tmp_path / "l")
    second = wrapper.install_review_git_launcher(root=tmp_path / "l")
    assert first == second
    text = (first / wrapper.LAUNCHER_NAME).read_text(encoding="utf-8")
    assert text.startswith("#!/bin/sh\nexec ")
    assert f"{sys.executable}" in text and " -I -c " in text
    assert os.access(first / wrapper.LAUNCHER_NAME, os.X_OK)
