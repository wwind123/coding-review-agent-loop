"""``agent-loop-review-git``: the read-only Git entry point for restricted reviewers (#2220).

An Antigravity reviewer runs under a per-run policy whose shell allow list
names no raw ``git``, ``sed`` or ``rg`` entry, because each has an option that
writes a file or launches a child (``git diff --output``, external diff and
textconv drivers, signature helpers, ``sed -i``, ``rg --pre``).  Git reads go
through this wrapper instead.

The wrapper is a positive validator.  The first argument must be one of the
allowed subcommands, and every later argument must be an exact member of that
subcommand's option allow list, a revision matching a fixed grammar, or a path
after a literal ``--``.  Everything else is rejected before Git is spawned.
Accepted commands run through :func:`secure_git.local_command`, which pins the
system Git, disables external diff, textconv and signature helpers through
config overrides, closes the environment and installs the child-execution
guard.

The wrapper is started by a content-addressed ``#!/bin/sh`` launcher written
under the private scratch root (outside every checkout) that runs this module
with ``python -I``, so neither the working directory nor ``PYTHONPATH`` can
shadow the package.
"""

from __future__ import annotations

import hashlib
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence

LAUNCHER_NAME = "agent-loop-review-git"
WORKDIR_ENV = "AGENT_LOOP_WORKDIR"

_REVISION_PART = r"[A-Za-z0-9][A-Za-z0-9._/@^~{}-]*"
_REVISION_RE = re.compile(rf"^{_REVISION_PART}(\.\.\.?{_REVISION_PART})?$")
_DIGITS_RE = re.compile(r"^[0-9]{1,6}$")
_PRETTY_NAMES = ("oneline", "short", "medium", "full", "fuller")

# Exact flag spellings per subcommand.  Value forms are matched below.
_FLAGS: dict[str, frozenset[str]] = {
    "diff": frozenset({"--stat", "--name-only", "--name-status", "--cached", "--find-renames", "-M"}),
    "show": frozenset({"--stat", "--name-only", "--name-status"}),
    "log": frozenset({"--oneline", "--stat", "--name-only", "-p"}),
    "status": frozenset({"--short", "--porcelain"}),
}
SUBCOMMANDS = tuple(_FLAGS)

ALLOWED_FORMS = (
    "diff: --stat --name-only --name-status --cached --find-renames -M -U<n> --unified=<n>",
    "show: --stat --name-only --name-status -U<n> --pretty=<oneline|short|medium|full|fuller>",
    "log: --oneline --stat --name-only -p -n <n> -<n> --max-count=<n> "
    "--pretty=<oneline|short|medium|full|fuller>",
    "status: --short --porcelain",
    "plus revisions (for example HEAD, origin/main...HEAD) and paths after a literal --",
)


class ReviewGitRejected(ValueError):
    """The requested Git form is not on the read-only allow list."""


def _value_option(subcommand: str, arg: str) -> bool:
    if subcommand in {"diff", "show"} and arg.startswith("-U") and _DIGITS_RE.match(arg[2:]):
        return True
    if subcommand == "diff" and arg.startswith("--unified=") and _DIGITS_RE.match(arg[len("--unified="):]):
        return True
    if subcommand in {"show", "log"} and arg.startswith("--pretty=") and arg[len("--pretty="):] in _PRETTY_NAMES:
        return True
    if subcommand == "log":
        if arg.startswith("--max-count=") and _DIGITS_RE.match(arg[len("--max-count="):]):
            return True
        if arg.startswith("-") and _DIGITS_RE.match(arg[1:]):
            return True
    return False


def validate_args(args: Sequence[str]) -> list[str]:
    """The validated argv (without ``git``), or raise :class:`ReviewGitRejected`."""
    items = [str(arg) for arg in args]
    if not items:
        raise ReviewGitRejected("missing subcommand")
    subcommand = items[0]
    if subcommand not in _FLAGS:
        raise ReviewGitRejected(f"subcommand {subcommand!r} is not allowed")
    validated = [subcommand]
    index = 1
    paths = False
    while index < len(items):
        arg = items[index]
        if paths:
            if not arg or arg.startswith("-") or "\x00" in arg:
                raise ReviewGitRejected(f"path {arg!r} is not allowed")
            validated.append(arg)
        elif arg == "--":
            paths = True
            validated.append(arg)
        elif arg in _FLAGS[subcommand] or _value_option(subcommand, arg):
            validated.append(arg)
        elif subcommand == "log" and arg == "-n":
            if index + 1 >= len(items) or not _DIGITS_RE.match(items[index + 1]):
                raise ReviewGitRejected("-n needs a number")
            validated.extend((arg, items[index + 1]))
            index += 1
        elif subcommand != "status" and _REVISION_RE.match(arg):
            validated.append(arg)
        else:
            raise ReviewGitRejected(f"argument {arg!r} is not allowed for {subcommand}")
        index += 1
    return validated


def confined_argv(validated: Sequence[str]) -> list[str]:
    """The ``local_command`` argument list for a validated request."""
    rest = list(validated)
    if rest[0] in {"log", "show"}:
        rest.insert(1, "--no-show-signature")
    return ["--no-optional-locks", *rest]


def _usage(reason: str) -> str:
    return (
        f"{LAUNCHER_NAME}: refused: {reason}.\n"
        "Allowed read-only forms:\n" + "".join(f"  {form}\n" for form in ALLOWED_FORMS)
    )


def main(argv: Sequence[str] | None = None, *, spawn=subprocess.run) -> int:
    """Validate, then run one confined Git read; returns Git's exit status."""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        validated = validate_args(args)
    except ReviewGitRejected as exc:
        sys.stderr.write(_usage(str(exc)))
        return 2
    workdir = os.environ.get(WORKDIR_ENV) or os.getcwd()
    from .errors import AgentLoopError
    from .secure_git import local_command

    try:
        command, env, pass_fds = local_command(confined_argv(validated), checkout=Path(workdir))
    except AgentLoopError as exc:
        sys.stderr.write(f"{LAUNCHER_NAME}: refused: {exc}\n")
        return 2
    completed = spawn(command, env=env, pass_fds=pass_fds, cwd=workdir, check=False)
    return int(completed.returncode)


def _launcher_text() -> str:
    package_parent = str(Path(__file__).resolve().parent.parent)
    code = (
        f"import sys; sys.path.insert(0, {package_parent!r}); "
        "from coding_review_agent_loop.review_git_readonly import main; "
        "sys.exit(main())"
    )
    return f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -I -c {shlex.quote(code)} \"$@\"\n"


def install_review_git_launcher(root: Path | None = None) -> Path:
    """Write the launcher into a private, content-addressed directory; returns it."""
    from .scratch import make_private_dirs, scratch_root

    text = _launcher_text()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    directory = make_private_dirs((root or scratch_root() / "review-git") / digest)
    launcher = directory / LAUNCHER_NAME
    if not launcher.is_file() or launcher.read_text(encoding="utf-8") != text:
        from .agent_executable import _atomic_write_executable

        _atomic_write_executable(directory, launcher, text)
    return directory


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
