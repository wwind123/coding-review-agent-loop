"""Real temporary git repositories for unpushed-commit salvage tests (#2255)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from agent_loop_helpers import FakeRunner
from coding_review_agent_loop.runner import CommandResult

_IDENTITY = ("-c", "user.name=Salvage Test", "-c", "user.email=salvage@example.invalid",
             "-c", "commit.gpgsign=false", "-c", "init.defaultBranch=main")


def git(cwd: Path, *args: str) -> str:
    completed = subprocess.run(
        ("git", *_IDENTITY, *args), cwd=cwd, check=True, capture_output=True, text=True,
        stdin=subprocess.DEVNULL,
    )
    return completed.stdout


class GitRunner(FakeRunner):
    """Runs git for real; every other command keeps FakeRunner's fakes.

    ``fail_git`` names git subcommands that return exit 128, to simulate a
    failing unpushed-commit probe.
    """

    def __init__(self, *, fail_git: tuple[str, ...] = (), **kwargs):
        super().__init__(**kwargs)
        self.fail_git = fail_git
        self.git_calls: list[tuple[str, ...]] = []

    def run(self, args, *, cwd, input_text=None, check=True, env=None):
        cmd = tuple(str(arg) for arg in args)
        if cmd[:1] != ("git",):
            return super().run(args, cwd=cwd, input_text=input_text, check=check, env=env)
        self.git_calls.append(cmd)
        if len(cmd) > 1 and cmd[1] in self.fail_git:
            return CommandResult(list(cmd), Path(cwd), "", "fatal: simulated probe failure", 128)
        completed = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        return CommandResult(list(cmd), Path(cwd), completed.stdout, completed.stderr, completed.returncode)


def make_issue_repo(root: Path, *, branch: str = "issue-2598-work") -> Path:
    """A clone of a bare origin with ``main`` pushed and ``branch`` checked out."""
    origin = root / "origin.git"
    origin.mkdir(parents=True)
    git(origin, "init", "--bare", "-q")
    checkout = root / "checkout"
    git(root, "clone", "-q", str(origin), str(checkout))
    (checkout / "file.txt").write_text("old\n", encoding="utf-8")
    git(checkout, "add", "file.txt")
    git(checkout, "commit", "-q", "-m", "initial")
    git(checkout, "push", "-q", "origin", "HEAD:main")
    git(checkout, "fetch", "-q", "origin")
    git(checkout, "switch", "-q", "-c", branch)
    return checkout


def commit_change(checkout: Path, text: str, message: str, *, name: str = "file.txt") -> str:
    (checkout / name).write_text(text, encoding="utf-8")
    git(checkout, "add", name)
    git(checkout, "commit", "-q", "-m", message)
    return git(checkout, "rev-parse", "HEAD").strip()
