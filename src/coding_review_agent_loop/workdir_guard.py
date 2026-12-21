"""Validation helpers for keeping coder-reported work inside the assigned checkout."""

from __future__ import annotations

import ipaddress
import re
import shlex
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Literal, Sequence
from urllib.parse import urlsplit

from .errors import AgentLoopError, ReportWorkdirRefusal
from .scratch import scratch_root
from .protocol_discuss_types import (
    DiscussEvidenceClaim,
)
from .test_runtime import (
    ManagedWrapperTraversal,
    TestRuntimeConfigurationError,
    managed_wrapper_traversal,
    parse_managed_test_command,
)


TEST_SECTION_RE = re.compile(r"(?im)^\s*tests(?:\s+run)?\s*:\s*(?P<body>.*)$")
WINDOWS_PATH_RE = re.compile(r"(?<![\w.-])[A-Za-z]:\\[^\s`'\"|;&)<>]+")
URL_SCHEME_RE = re.compile(r"(?i)https?://")
# Stops at a comma and refuses to consume into a subsequent http(s) scheme, so
# a concatenated/delimited string such as "http://127.0.0.1/foo,http://evil.com"
# yields two separate URL values instead of one that only reveals its first host.
URL_VALUE_RE = re.compile(r"(?i)https?://(?:(?!https?://)[^\s'\"`;&|()<>,])+")
BACKTICK_SPAN_RE = re.compile(r"`([^`]*)`")
VAR_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
INTERPRETER_BASENAME_RE = re.compile(r"^(python|pypy)\d*(\.\d+)?$")

# Origin of a reported test-command string.
Origin = Literal["structured", "response"]

# These probes are deliberately kept in the workdir guard module so the
# Claude recovery path and the coder-reported-PR HEAD guard share the same
# read-only Git command contract without sharing exception policy.
GitProbeKind = Literal["available", "command-failed", "blank", "exception"]


@dataclass(frozen=True)
class GitProbeResult:
    """The result of one bounded, read-only Git probe."""

    command: tuple[str, ...]
    kind: GitProbeKind
    value: str | None = None
    returncode: int | None = None
    exception_type: str | None = None
    detail: str | None = None

    @property
    def available(self) -> bool:
        return self.kind == "available"


@dataclass(frozen=True)
class WorkdirSnapshot:
    """HEAD and porcelain status captured from one assigned checkout."""

    head: GitProbeResult
    status: GitProbeResult

    @property
    def available(self) -> bool:
        return self.head.available and self.status.available


@dataclass(frozen=True)
class WorkdirReplayEvidence:
    """Replacement evidence plus an optional fail-closed replay refusal."""

    reason: str
    replay_refusal_kind: str | None = None
    replay_refusal_detail: str | None = None


def _workdir_probe_label(snapshot: WorkdirSnapshot) -> str:
    def describe(probe: GitProbeResult) -> str:
        if probe.kind == "available":
            return repr(probe.value)
        if probe.kind == "exception":
            return f"{probe.exception_type}: {probe.detail}"
        if probe.kind == "command-failed":
            return f"returncode={probe.returncode!r}"
        return "blank"

    return f"HEAD={describe(snapshot.head)}, status={describe(snapshot.status)}"


def gate_workdir_replay(
    provider_label: str,
    reason: str,
    *,
    before_snapshot: WorkdirSnapshot | None,
    after_snapshot: WorkdirSnapshot | None,
) -> WorkdirReplayEvidence:
    """Allow replay only when both checkout snapshots are available and equal.

    The provider label is deliberately supplied by each backend so refusal
    diagnostics identify the actual backend while the metadata contract stays
    provider-neutral.
    """
    if before_snapshot is None and after_snapshot is None:
        return WorkdirReplayEvidence(reason)
    if before_snapshot is None or not before_snapshot.available:
        detail = (
            f"{provider_label} replay refused: before workdir snapshot unavailable "
            f"({ _workdir_probe_label(before_snapshot) if before_snapshot else 'missing'})."
        )
        return WorkdirReplayEvidence(reason, "before-unavailable", detail)
    if after_snapshot is None or not after_snapshot.available:
        detail = (
            f"{provider_label} replay refused: after workdir snapshot unavailable "
            f"({ _workdir_probe_label(after_snapshot) if after_snapshot else 'missing'})."
        )
        return WorkdirReplayEvidence(reason, "after-unavailable", detail)
    if before_snapshot.head.value != after_snapshot.head.value:
        detail = (
            f"{provider_label} replay refused: assigned checkout HEAD changed during "
            f"invocation (before={before_snapshot.head.value!r}, "
            f"after={after_snapshot.head.value!r})."
        )
        return WorkdirReplayEvidence(reason, "changed-head", detail)
    if before_snapshot.status.value != after_snapshot.status.value:
        detail = (
            f"{provider_label} replay refused: dirty workdir status changed during "
            f"invocation (before={before_snapshot.status.value!r}, "
            f"after={after_snapshot.status.value!r})."
        )
        return WorkdirReplayEvidence(reason, "changed-status", detail)
    return WorkdirReplayEvidence(reason)


# (args, workdir) -> an object with returncode/stdout/stderr, replacing the
# runner's bare ``git`` for probes that must not honor checkout config.
GitProbeRunner = Callable[[tuple[str, ...], Path], object]


def _git_probe(
    runner: object,
    *,
    workdir: Path,
    args: tuple[str, ...],
    tolerate_exceptions: bool,
    git_runner: GitProbeRunner | None = None,
) -> GitProbeResult:
    command = ("git", *args)
    try:
        if git_runner is not None:
            result = git_runner(args, workdir)
        else:
            result = runner.run(command, cwd=workdir, check=False)  # type: ignore[attr-defined]
    except (AgentLoopError, OSError) as exc:
        if not tolerate_exceptions:
            raise
        return GitProbeResult(
            command=command,
            kind="exception",
            exception_type=type(exc).__name__,
            detail=str(exc),
        )
    if result.returncode != 0:
        return GitProbeResult(
            command=command,
            kind="command-failed",
            returncode=result.returncode,
            detail=result.stderr or None,
        )
    if args == ("rev-parse", "HEAD"):
        value = result.stdout.strip()
        if not value:
            return GitProbeResult(command=command, kind="blank", returncode=result.returncode)
        return GitProbeResult(
            command=command,
            kind="available",
            value=value,
            returncode=result.returncode,
        )
    # `git status --porcelain` uses an empty stdout as the authoritative clean
    # worktree state. Preserve all non-empty bytes so dirty-status comparisons
    # remain exact and do not normalize away meaningful changes.
    return GitProbeResult(
        command=command,
        kind="available",
        value=result.stdout,
        returncode=result.returncode,
    )


def read_workdir_head(
    runner: object,
    workdir: Path,
    *,
    tolerate_exceptions: bool = False,
    git_runner: GitProbeRunner | None = None,
) -> GitProbeResult:
    """Read only ``git rev-parse HEAD`` from ``workdir``."""
    return _git_probe(
        runner,
        workdir=workdir,
        args=("rev-parse", "HEAD"),
        tolerate_exceptions=tolerate_exceptions,
        git_runner=git_runner,
    )


def capture_workdir_snapshot(
    runner: object,
    workdir: Path,
    *,
    tolerate_exceptions: bool = False,
    git_runner: GitProbeRunner | None = None,
) -> WorkdirSnapshot:
    """Capture HEAD and ``git status --porcelain`` without mutating the checkout.

    ``git_runner`` replaces the bare ``git`` (sandboxed mode passes the
    hardened, config-gated runner so a coder-planted hook or filter in a
    shared checkout never runs before a turn).
    """
    return WorkdirSnapshot(
        head=read_workdir_head(
            runner,
            workdir,
            tolerate_exceptions=tolerate_exceptions,
            git_runner=git_runner,
        ),
        status=_git_probe(
            runner,
            workdir=workdir,
            args=("status", "--porcelain"),
            tolerate_exceptions=tolerate_exceptions,
            git_runner=git_runner,
        ),
    )

# ---------------------------------------------------------------------------
# Toolchain / runner recognition (path pass, program-role tokens only).
# ---------------------------------------------------------------------------

RUNNER_BASENAMES = {
    "python", "pypy", "pytest", "py.test", "tox", "nox", "node", "npm", "npx",
    "yarn", "pnpm", "deno", "ruby", "bundle", "rake", "go", "cargo", "java",
    "gradle", "mvn", "dotnet", "make", "uv", "poetry", "pipenv", "pdm",
    "hatch", "sh", "bash", "zsh",
}

# Network clients that count as command heads for URL classification purposes.
NETWORK_CLIENT_BASENAMES = {"curl", "wget", "http", "httpie"}

WRAPPER_PROGRAMS = {
    "env", "sudo", "nohup", "nice", "time", "timeout", "stdbuf", "command", "xargs",
}

_EXACT_TOOLCHAIN_DIRS = {
    "/bin", "/sbin", "/usr/bin", "/usr/sbin", "/usr/local/bin", "/usr/local/sbin",
    "/opt/homebrew/bin", "/opt/local/bin", "/snap/bin",
}

_TOOLCHAIN_PARENT_RES = [
    re.compile(r"(^|/)(\.venv|venv|\.env|env|virtualenv)/(bin|Scripts)$"),
    re.compile(r"(^|/)node_modules/\.bin$"),
    re.compile(r"(^|/)\.pyenv/versions/[^/]+/bin$"),
    re.compile(r"(^|/)\.rbenv/versions/[^/]+/bin$"),
    re.compile(r"(^|/)\.nvm/versions/node/[^/]+/bin$"),
    re.compile(r"(^|/)(conda|miniconda3|anaconda3)/bin$"),
    re.compile(r"(^|/)(conda|miniconda3|anaconda3)/envs/[^/]+/bin$"),
    re.compile(r"(^|/)nix/store/[^/]+/bin$"),
]

# Working-directory flags: strictly validated, no exemption ever applies.
WORKDIR_FLAGS = {"cd", "pushd", "-C", "--directory", "--chdir", "--cwd", "--rootdir"}
WORKDIR_FLAG_PREFIXES = ("--directory=", "--chdir=", "--cwd=", "--rootdir=")

# interpreter_value role: flags/env-vars whose *value* names an interpreter or
# library/toolchain path rather than a test location.
INTERPRETER_VALUE_FLAGS = {"--python", "--interpreter", "--with-python", "--python-executable"}
INTERPRETER_VALUE_ENV_VARS = {"PYTHONPATH", "VIRTUAL_ENV", "NODE_PATH", "JAVA_HOME", "PATH"}

# Report destinations are not execution inputs.  Keep this vocabulary
# deliberately explicit so an arbitrary outside path cannot be hidden behind
# a generic option.
OUTPUT_VALUE_FLAGS = {
    "--output",
    "--output-dir",
    "--output-file",
    "--report",
    "--report-file",
}
OUTPUT_VALUE_FLAG_PREFIXES = tuple(f"{flag}=" for flag in OUTPUT_VALUE_FLAGS)

# ---------------------------------------------------------------------------
# Package acquisition (URL pass exclusion).
# ---------------------------------------------------------------------------

DIRECT_PACKAGE_MANAGERS = {
    "pip", "pip3", "uv", "poetry", "pipenv", "npm", "yarn", "pnpm", "gem",
    "bundle", "cargo", "go", "apt", "apt-get", "brew", "git",
}
MODULE_PACKAGE_MANAGERS = {"pip", "uv", "poetry", "pipenv", "ensurepip", "installer", "build"}
ACQUISITION_SUBCOMMANDS = {
    "install", "add", "download", "wheel", "get", "fetch", "clone", "pull", "sync", "restore",
}

# ---------------------------------------------------------------------------
# URL attachment (narrative / prose) vocabulary.
# ---------------------------------------------------------------------------

EXECUTION_VERBS = {
    "ran", "run", "runs", "running", "executed", "executing", "invoked", "invoking",
    "hit", "hitting", "curled", "pinged", "queried", "tested", "retested",
    "exercised", "smoke-tested",
}
TARGET_PREPOSITIONS = {"against", "at", "on", "onto", "to", "via", "toward", "towards", "targeting"}
NEGATION_TOKENS = {
    "not", "never", "no", "none", "without", "skipped", "skipping", "avoided", "unable",
}
DETERMINERS = {"the", "a", "our"}

# Windows-specific toolchain recognition (used only for the WINDOWS_PATH_RE branch).
_WINDOWS_RUNNER_BASENAMES = {"python.exe", "python3.exe", "pytest.exe", "py.exe"}
_WINDOWS_TOOLCHAIN_PARENT_RES = [
    re.compile(r"(?i)\\python\d*(\.\d+)?$"),
    re.compile(r"(?i)\\scripts$"),
    re.compile(r"(?i)\\node_modules\\\.bin$"),
]


def _canonical(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def _is_inside(path: Path, assigned_workdir: Path) -> bool:
    try:
        path.relative_to(assigned_workdir)
        return True
    except ValueError:
        return False


def _normalize_reported_path(raw_path: str) -> Path | None:
    cleaned = raw_path.strip().strip("`'\".,")
    if not cleaned:
        return None
    if cleaned.startswith("$HOME/"):
        cleaned = str(Path.home()) + cleaned[len("$HOME") :]
    if cleaned.startswith("~/") or cleaned.startswith("/"):
        return _canonical(Path(cleaned))
    if WINDOWS_PATH_RE.fullmatch(cleaned):
        return Path(cleaned)
    return None


# Standard streams a redirect or operand may name without testing anything
# outside the checkout (#2134).  Compared literally, never canonicalized:
# /dev/stdout resolves to /proc/self/fd/1, and other spellings such as
# /dev/../dev/null, /dev/fd/1 or /dev/tty keep the ordinary path handling.
_STANDARD_DEVICE_PATHS = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/stdin"})


def _is_standard_device_path(raw_path: str) -> bool:
    return raw_path.strip().strip("`'\".,") in _STANDARD_DEVICE_PATHS


# ---------------------------------------------------------------------------
# Token-level predicates shared by the path pass and the URL pass.
# ---------------------------------------------------------------------------


def _strip_wrap(token: str) -> str:
    return token.strip("`'\"")


def _is_url_token(token: str) -> bool:
    return bool(URL_SCHEME_RE.search(_strip_wrap(token)))


def _url_values(token: str) -> tuple[str, ...]:
    return tuple(
        match.group(0).rstrip(".,")
        for match in URL_VALUE_RE.finditer(_strip_wrap(token))
    )


def _has_unmatched_url_scheme(token: str) -> bool:
    """True if a `https?://` occurrence in ``token`` is not the start of any
    `URL_VALUE_RE` match.

    This catches both a bare/incomplete scheme with no host at all
    (`_url_values` yields nothing for it, e.g. a lone "http://") and a
    scheme immediately followed by a *nested* scheme (e.g.
    "http://https://localhost"): the outer "http://" can supply zero
    characters to `URL_VALUE_RE`'s mandatory `+` group because the negative
    lookahead refuses to let it consume into the nested "https://", so the
    only match `_url_values` finds is the *inner* URL. Evaluating just that
    inner fragment for loopback-ness (as opposed to the outer scheme's own,
    unrelated host) would let a non-loopback outer target hide behind a
    loopback-looking inner fragment.
    """
    text = _strip_wrap(token)
    matched_starts = {match.start() for match in URL_VALUE_RE.finditer(text)}
    return any(
        match.start() not in matched_starts for match in URL_SCHEME_RE.finditer(text)
    )


def _is_loopback_url(url: str) -> bool:
    # WHATWG URL consumers (Node, browsers, and browser-driven E2E clients)
    # treat a backslash as a path separator for special schemes like
    # http(s), so "http://live.example\@localhost" resolves to live.example
    # there even though `urlsplit` reports "localhost" as the hostname.
    # Refuse to classify authority syntax that could disagree between
    # parsers instead of trusting `urlsplit` alone.
    if "\\" in url:
        return False
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    if host is None:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_path_like_token(token: str) -> bool:
    if _is_url_token(token):
        return False
    cleaned = _strip_wrap(token)
    if not cleaned:
        return False
    return "/" in cleaned or "\\" in cleaned or cleaned.startswith("~") or cleaned.startswith("$HOME/")


def _is_path_shaped(token: str) -> bool:
    return token.startswith("/") or token.startswith("~/") or token == "~" or token.startswith("$HOME/")


def _word(token: str) -> str:
    return token.strip("`'\".,;:!?()").lower()


def _is_bare_word(token: str) -> bool:
    if not token:
        return False
    if token.startswith("-"):
        return False
    if VAR_ASSIGNMENT_RE.match(token):
        return False
    if _is_path_like_token(token) or _is_url_token(token):
        return False
    return True


def _is_negation_word(word: str) -> bool:
    return word in NEGATION_TOKENS or word.endswith("n't")


def _is_runner_basename(name: str) -> bool:
    if name in RUNNER_BASENAMES:
        return True
    return bool(INTERPRETER_BASENAME_RE.match(name))


def _is_command_shaped(token: str) -> bool:
    if _is_path_like_token(token):
        return True
    name = Path(_strip_wrap(token)).name.rstrip(".,;:!?")
    return _is_runner_basename(name) or name in NETWORK_CLIENT_BASENAMES


def _is_toolchain_executable(token: str) -> bool:
    cleaned = _strip_wrap(token).strip(".,")
    if not cleaned:
        return False
    p = Path(cleaned)
    name = p.name
    if _is_runner_basename(name):
        return True
    parent_str = str(p.parent)
    if parent_str in _EXACT_TOOLCHAIN_DIRS:
        return True
    for pattern in _TOOLCHAIN_PARENT_RES:
        if pattern.search(parent_str):
            return True
    return False


def _is_windows_toolchain_executable(token: str) -> bool:
    cleaned = _strip_wrap(token).strip(".,")
    if not cleaned:
        return False
    name = cleaned.rsplit("\\", 1)[-1].lower()
    if name in _WINDOWS_RUNNER_BASENAMES:
        return True
    parent = cleaned.rsplit("\\", 1)[0] if "\\" in cleaned else ""
    return any(pattern.search(parent) for pattern in _WINDOWS_TOOLCHAIN_PARENT_RES)


_WRAPPER_VALUE_OPTIONS = {
    "timeout": {"-k", "--kill-after", "-s", "--signal"},
    "sudo": {"-u", "-g"},
    "nice": {"-n"},
    "stdbuf": {"-i", "-o", "-e"},
    "env": {"-u", "--unset", "-C", "--chdir"},
    "xargs": {"-n", "-P", "-I"},
}

_TIMEOUT_DURATION_RE = re.compile(
    r"(?P<number>[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?P<suffix>[smhd])?$",
    re.ASCII,
)


def _program_basename(token: str) -> str:
    """Return a platform-neutral executable basename without treating /foo as an option."""
    return _strip_wrap(token).rstrip(".,;:!?").replace("\\", "/").rsplit("/", 1)[-1].lower()


def _consume_wrapper_options(tokens: Sequence[str], start: int, wrapper: str) -> int | None:
    """Consume GNU-style wrapper options, preserving unknown options as valueless."""
    i = start
    value_options = _WRAPPER_VALUE_OPTIONS.get(wrapper, set())
    while i < len(tokens):
        token = tokens[i]
        if token == "--":
            return i + 1
        # Deliberately do not recognize slash-prefixed Windows tokens as options.
        if not token.startswith("-") or _is_path_like_token(token):
            return i
        option, sep, option_value = token.partition("=")
        if option in value_options:
            if sep:
                i += 1
                continue
            # Attached short values, such as -k10s or -n10, are valid.
            if option.startswith("-") and not option.startswith("--") and len(token) > len(option):
                i += 1
                continue
            if i + 1 >= len(tokens):
                return None
            i += 2
            continue
        if token.startswith("-") and not token.startswith("--"):
            attached_option = next(
                (known for known in value_options if token.startswith(known) and len(token) > len(known)),
                None,
            )
            if attached_option is not None:
                i += 1
                continue
        # Ordinary classification retains its historical permissive traversal.
        i += 1
    return i


def _parse_wrapper(tokens: Sequence[str], index: int, wrapper: str) -> int | None:
    next_index = _consume_wrapper_options(tokens, index + 1, wrapper)
    if next_index is None:
        return None
    if wrapper == "timeout":
        if next_index >= len(tokens) or not _TIMEOUT_DURATION_RE.fullmatch(tokens[next_index]):
            return None
        next_index += 1
    if next_index >= len(tokens):
        return None
    return next_index


def _wrapper_traversal(
    tokens: Sequence[str], *, managed: bool = False,
) -> ManagedWrapperTraversal:
    if managed:
        return managed_wrapper_traversal(tokens)
    positions: set[int] = set()
    i = 0
    recognized_prefix = False
    assignments_allowed = True
    while i < len(tokens):
        if VAR_ASSIGNMENT_RE.match(tokens[i]) and (not managed or assignments_allowed):
            i += 1
            continue
        wrapper = _program_basename(tokens[i])
        if wrapper not in WRAPPER_PROGRAMS:
            positions.add(i)
            return ManagedWrapperTraversal(recognized_prefix, positions, i)
        recognized_prefix = True
        positions.add(i)
        next_index = _parse_wrapper(tokens, i, wrapper)
        if next_index is None:
            return ManagedWrapperTraversal(True, positions, None)
        i = next_index
        # Shell assignments are transparent before the initial command, and
        # env accepts them as operands before its command.  Other execution
        # prefixes treat an assignment-shaped operand as the program to run.
        assignments_allowed = wrapper == "env"
    return ManagedWrapperTraversal(recognized_prefix, positions, None)


def _program_position_indices(tokens: Sequence[str]) -> tuple[set[int], int | None]:
    traversal = _wrapper_traversal(tokens)
    return traversal.program_positions, traversal.effective_head_index


def _effective_head_index(tokens: Sequence[str]) -> int | None:
    return _wrapper_traversal(tokens).effective_head_index


# ---------------------------------------------------------------------------
# Clause splitting.
# ---------------------------------------------------------------------------

ClauseMode = Literal["structured", "code", "narrative"]
_SHELL_PUNCTUATION = ";&|()"
_SHELL_PUNCTUATION_CHARS = frozenset(_SHELL_PUNCTUATION)


@dataclass
class _Clause:
    tokens: list[str]
    mode: ClauseMode
    command_by_contract: bool
    # Where a working-directory change stops applying: the nesting level of a
    # shell -c script, and whether the text has a subshell or substitution.
    shell_depth: int = 0
    in_subshell: bool = False
    # Per-token redirect provenance derived from source text (#2134):
    # "operator", "glued-device", "fd-dup", or None for an ordinary word.
    # None for the whole clause means no token is redirect syntax.
    redirect_kinds: tuple[RedirectKind, ...] | None = None


RedirectKind = Literal["operator", "glued-device", "fd-dup"] | None


def _clause_redirect_kinds(clause: _Clause) -> tuple[RedirectKind, ...]:
    kinds = clause.redirect_kinds
    if kinds is None or len(kinds) != len(clause.tokens):
        return (None,) * len(clause.tokens)
    return kinds


def _tokenize(text: str) -> list[str]:
    tokens = _strict_tokenize(text)
    return tokens if tokens is not None else text.split()


_SHELL_WHITESPACE = " \t\r\n"
_REDIRECT_OPERATOR_RE = re.compile(r"\d*(?:>>?|<)")
_FD_DUP_OPERATOR_RE = re.compile(r"\d*[<>]")
_FD_DUP_TARGET_RE = re.compile(r"\d+|-")


def _strict_tokenize(text: str) -> list[str] | None:
    """The single shlex configuration; ``None`` for unlexable text (#2137)."""
    try:
        # ``shlex.split`` only separates operators surrounded by whitespace.
        # A shell does not impose that restriction, so use punctuation-aware
        # lexing to keep adjacent commands from hiding in an argument token.
        lexer = shlex.shlex(text, posix=True, punctuation_chars=_SHELL_PUNCTUATION)
        lexer.whitespace_split = True
        lexer.commenters = ""
        return list(lexer)
    except ValueError:
        return None


def _scan_shell_words(text: str) -> list[tuple[str, int, int]] | None:
    """Lex like :func:`_tokenize`, keeping each token's source offsets.

    Returns ``(decoded, start, end)`` triples, or ``None`` for text the
    scanner cannot lex the way shlex does.
    """
    words: list[tuple[str, int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in _SHELL_WHITESPACE:
            i += 1
            continue
        start = i
        if ch in _SHELL_PUNCTUATION_CHARS:
            while i < n and text[i] in _SHELL_PUNCTUATION_CHARS:
                i += 1
            words.append((text[start:i], start, i))
            continue
        decoded: list[str] = []
        while i < n:
            ch = text[i]
            if ch in _SHELL_WHITESPACE or ch in _SHELL_PUNCTUATION_CHARS:
                break
            if ch == "'":
                end = text.find("'", i + 1)
                if end < 0:
                    return None
                decoded.append(text[i + 1 : end])
                i = end + 1
            elif ch == '"':
                i += 1
                while True:
                    if i >= n:
                        return None
                    inner = text[i]
                    if inner == '"':
                        i += 1
                        break
                    if inner == "\\" and i + 1 < n and text[i + 1] in '"\\':
                        decoded.append(text[i + 1])
                        i += 2
                        continue
                    decoded.append(inner)
                    i += 1
            elif ch == "\\":
                if i + 1 >= n:
                    return None
                decoded.append(text[i + 1])
                i += 2
            else:
                decoded.append(ch)
                i += 1
        words.append(("".join(decoded), start, i))
    return words


def _redirect_kind(raw: str, decoded: str) -> RedirectKind:
    """Classify a token as redirect syntax from its raw, unquoted source."""
    if _REDIRECT_OPERATOR_RE.fullmatch(raw):
        return "operator"
    match = _REDIRECT_OPERATOR_RE.match(raw)
    if match and decoded[match.end() :] in _STANDARD_DEVICE_PATHS:
        # An unquoted operator glued to a (possibly quoted) device target.
        return "glued-device"
    return None


def _annotated_tokens(text: str) -> tuple[list[str], list[RedirectKind]] | None:
    """Tokens of ``text`` with redirect provenance taken from its source.

    Contiguous, unquoted fd duplication (``2>&1``, ``>&2``, ``2>&-``) is
    joined into one ``fd-dup`` token so it never splits a clause.  Returns
    ``None`` when the source cannot be lexed exactly like :func:`_tokenize`;
    callers then keep today's behaviour with no provenance.
    """
    words = _scan_shell_words(text)
    if words is None or [word for word, _, _ in words] != _strict_tokenize(text):
        return None
    tokens: list[str] = []
    kinds: list[RedirectKind] = []
    ends: list[int] = []
    index = 0
    while index < len(words):
        word, start, end = words[index]
        if (
            word == "&" and text[start:end] == "&" and tokens
            and index + 1 < len(words)
            and ends[-1] == start and words[index + 1][1] == end
            and _FD_DUP_OPERATOR_RE.fullmatch(text[words[index - 1][1] : ends[-1]])
            and _FD_DUP_TARGET_RE.fullmatch(text[words[index + 1][1] : words[index + 1][2]])
        ):
            next_end = words[index + 1][2]
            joined_start = words[index - 1][1]
            tokens[-1] = text[joined_start:next_end]
            kinds[-1] = "fd-dup"
            ends[-1] = next_end
            index += 2
            continue
        raw = text[start:end]
        tokens.append(word)
        kinds.append(
            None if word and set(raw) <= _SHELL_PUNCTUATION_CHARS else _redirect_kind(raw, word)
        )
        ends.append(end)
        index += 1
    return tokens, kinds


def _join_preserving_redirects(
    tokens: Sequence[str], kinds: Sequence[RedirectKind] | None
) -> str:
    """Serialize tokens so re-lexing restores the same tokens and kinds.

    Redirect syntax is emitted unquoted; every other token is quoted, so a
    literal that merely looks like a redirect stays a literal.
    """
    if kinds is None or len(kinds) != len(tokens):
        return shlex.join(tokens)
    return " ".join(
        token if kind is not None else shlex.quote(token)
        for token, kind in zip(tokens, kinds)
    )


def _split_into_clauses(text: str, mode: ClauseMode) -> list[_Clause]:
    annotated = _annotated_tokens(text)
    if annotated is None:
        tokens = _tokenize(text)
        token_kinds: list[RedirectKind] = [None] * len(tokens)
    else:
        tokens, token_kinds = annotated
    in_subshell = any(
        token and set(token) <= _SHELL_PUNCTUATION_CHARS and ("(" in token or ")" in token)
        for token in tokens
    )
    clauses: list[_Clause] = []
    current: list[str] = []
    current_kinds: list[RedirectKind] = []
    command_by_contract = True

    def flush(next_by_contract: bool) -> None:
        nonlocal current, current_kinds, command_by_contract
        if current:
            clauses.append(
                _Clause(
                    tokens=current,
                    mode=mode,
                    command_by_contract=command_by_contract if mode == "structured" else False,
                    in_subshell=in_subshell,
                    redirect_kinds=tuple(current_kinds),
                )
            )
        current = []
        current_kinds = []
        command_by_contract = next_by_contract

    for token, kind in zip(tokens, token_kinds):
        if token and set(token) <= _SHELL_PUNCTUATION_CHARS and kind is None:
            flush(True)
            continue
        current.append(token)
        current_kinds.append(kind)
        if not token:
            continue
        last_char = token[-1]
        if last_char in ".!?;" and token not in {".", ".."} and not _is_path_like_token(token):
            flush(False)
        elif mode == "narrative" and last_char == "," and not _is_path_like_token(token):
            flush(False)
    flush(False)
    return clauses


def _segments_for_entry(command: str, origin: Origin) -> list[tuple[str, ClauseMode]]:
    """Return (text, mode) segments; mode is 'structured', 'code', or 'narrative'."""
    if origin == "structured":
        return [(command, "structured")]
    segments: list[tuple[str, ClauseMode]] = []
    last_end = 0
    for match in BACKTICK_SPAN_RE.finditer(command):
        if match.start() > last_end:
            segments.append((command[last_end : match.start()], "narrative"))
        segments.append((match.group(1), "code"))
        last_end = match.end()
    if last_end < len(command):
        segments.append((command[last_end:], "narrative"))
    return segments


def _clauses_for_entry(command: str, origin: Origin) -> list[_Clause]:
    clauses: list[_Clause] = []
    for text, mode in _segments_for_entry(command, origin):
        for clause in _split_into_clauses(text, mode):
            clauses.extend(_expand_shell_clause(clause))
    return clauses


def _shell_command_index(tokens: Sequence[str]) -> int | None:
    head = _effective_head_index(tokens)
    if head is None or _program_basename(tokens[head]) not in {"sh", "bash", "zsh"}:
        return None
    index = head + 1
    while index < len(tokens):
        option = tokens[index]
        if option in {"--login", "--noprofile", "--norc"}:
            index += 1
            continue
        if re.fullmatch(r"-[elux]*o", option):
            # ``-o`` takes an option name, including when combined with
            # operand-free flags as in ``-euo pipefail``.
            if index + 1 >= len(tokens):
                raise AgentLoopError("Cannot validate shell -o option without its operand.")
            index += 2
            continue
        if re.fullmatch(r"-[celux]+", option):
            if "c" in option:
                return index + 1 if index + 1 < len(tokens) else None
            index += 1
            continue
        if not option.startswith("-"):
            # A shell operand is normally a script path. A quoted command-like
            # blob is neither a safely identifiable script path nor an explicit
            # command-string invocation, so refuse it instead of allowing paths
            # embedded in the blob to bypass token-level validation.
            if any(character.isspace() for character in option):
                raise AgentLoopError("Cannot validate multi-word shell script operand.")
            return None
        if re.fullmatch(r"-[A-Za-z]+", option) and "c" in option:
            # ``c`` makes the next operand executable text, even when it is
            # grouped with a shell flag that this scanner does not support.
            # Refuse the ambiguous cluster instead of treating that text as an
            # ordinary non-path argument and skipping its embedded paths.
            raise AgentLoopError(
                "Cannot validate shell command string after an unsupported shell option."
            )
        if any(re.fullmatch(r"-[A-Za-z]*c[A-Za-z]*", later) for later in tokens[index + 1 :]):
            raise AgentLoopError(
                "Cannot validate shell command string after an unsupported shell option."
            )
        return None
    return None


def _expand_shell_clause(clause: _Clause, depth: int = 0) -> list[_Clause]:
    index = _shell_command_index(clause.tokens)
    if index is None:
        return [clause]
    if depth >= 8:
        raise AgentLoopError("Test report shell-command nesting exceeds the validation limit.")
    script = clause.tokens[index]
    try:
        shlex.split(script)
    except ValueError as exc:
        raise AgentLoopError("Cannot validate malformed quoted shell command in test report.") from exc
    # Keep the launcher, environment, and positional arguments under the normal
    # checks. Only the -c operand is executable text rather than a path argument.
    kinds = _clause_redirect_kinds(clause)
    outer = _Clause(
        tokens=clause.tokens[:index] + clause.tokens[index + 1 :],
        mode=clause.mode,
        command_by_contract=clause.command_by_contract,
        shell_depth=clause.shell_depth,
        in_subshell=clause.in_subshell,
        redirect_kinds=kinds[:index] + kinds[index + 1 :],
    )
    expanded = [outer]
    for inner in _split_into_clauses(script, "structured"):
        inner = replace(
            inner,
            shell_depth=clause.shell_depth + 1,
            in_subshell=inner.in_subshell or clause.in_subshell,
        )
        expanded.extend(_expand_shell_clause(inner, depth + 1))
    return expanded


# ---------------------------------------------------------------------------
# Path pass: assign a role to every path-shaped token in a clause.
# ---------------------------------------------------------------------------


def _grep_pattern_indices(tokens: Sequence[str], head: int | None) -> set[int]:
    """Find grep patterns so a slash in a regex is not mistaken for a path."""
    if head is None:
        return set()
    program = _program_basename(tokens[head])
    start = head + 1
    if program == "git":
        while start < len(tokens):
            token = tokens[start]
            if token in {"-C", "-c", "--git-dir", "--work-tree"}:
                start += 2
            elif token.startswith("-"):
                start += 1
            else:
                break
        if start >= len(tokens) or tokens[start] != "grep":
            return set()
        start += 1
    elif program not in {"grep", "egrep", "fgrep"}:
        return set()

    patterns: set[int] = set()
    has_pattern = False
    index = start
    while index < len(tokens):
        token = tokens[index]
        if token == "--":
            # Options end here. If no option supplied a pattern, the next
            # positional token is the pattern; later tokens are file operands.
            if not has_pattern and index + 1 < len(tokens):
                patterns.add(index + 1)
            break
        if token in {"-e", "--regexp"}:
            if index + 1 >= len(tokens):
                break
            patterns.add(index + 1)
            has_pattern = True
            index += 2
            continue
        if token.startswith("--regexp=") or re.match(r"^-[A-Za-z]*e.+", token):
            patterns.add(index)
            has_pattern = True
            index += 1
            continue
        if token in {"-f", "--file"}:
            has_pattern = True
            index += 2
            continue
        if token.startswith("--file=") or re.match(r"^-[A-Za-z]*f.+", token):
            has_pattern = True
            index += 1
            continue
        if token in {
            "-m", "--max-count", "-A", "--after-context", "-B", "--before-context",
            "-C", "--context", "-D", "--devices", "-d", "--directories",
            "--binary-files", "--exclude", "--exclude-dir",
            "--include", "--label", "--group-separator", "--threads",
        }:
            # These options consume the next token, which cannot be the
            # positional pattern. Keep that token subject to path checks.
            index += 2
            continue
        if token.startswith("-"):
            index += 1
            continue
        if not has_pattern:
            patterns.add(index)
            has_pattern = True
        index += 1
    return patterns


# Output-only pytest options whose confined scratch value is accepted as an
# ``output`` in both the display partition and the strict validator (#2255).
# Configuration, ignore, working-directory and plugin options are deliberately
# absent: they change what runs, so their values keep the ordinary guard.
_SCRATCH_OUTPUT_OPTIONS = frozenset({
    "--basetemp", "--junitxml", "--junit-xml", "--cache-dir", "--html", "--log-file",
})
# Options whose value loads code or chooses a program; never a scratch input,
# even after npm's forwarding separator.
_PROGRAM_VALUE_OPTIONS = frozenset({
    "--require", "--import", "--loader", "--experimental-loader", "--test-reporter",
    "--exec", "--node-options", "--interpreter", "--python",
})


def _confined_scratch_value(value: str) -> bool:
    """Whether ``value`` lies lexically *and* canonically under the confined scratch dir.

    Relative values, ``..`` components and symlink escapes are refused; the
    repository stores and run checkouts beside ``scratch/`` under the shared
    root are never confined.
    """
    try:
        root = scratch_root()
        confined = root / "scratch"
        if confined.resolve() != root.parent.resolve() / root.name / "scratch":
            return False
        path = Path(value).expanduser()
        return bool(
            value and path.is_absolute() and ".." not in path.parts
            and path.is_relative_to(confined)
            and path.resolve().is_relative_to(confined.resolve())
        )
    except (OSError, RuntimeError, ValueError):
        return False


def _scratch_long_option_values(
    tokens: Sequence[str], start: int, end: int, *, strict: bool = False
) -> dict[int, str]:
    """Confined values of generic long options in ``tokens[start:end]``.

    Eligible occurrences only; never a path-wide exemption.  The scan stops at
    a ``--`` terminator, a separate value never consumes an option-shaped next
    token, and guarded options (configuration, working directory, interpreter,
    known outputs, booleans) never qualify.  ``strict`` scans, which grant
    receipt authority, also refuse code-loading/program options.
    """
    guarded = (
        _VALUE_TAKING_OPTIONS | WORKDIR_FLAGS | INTERPRETER_VALUE_FLAGS
        | OUTPUT_VALUE_FLAGS | _BOOLEAN_LONG_FLAGS
    )
    if strict:
        guarded = guarded | _PROGRAM_VALUE_OPTIONS
    values: dict[int, str] = {}
    index = start
    end = min(end, len(tokens))
    while index < end:
        token = tokens[index]
        if token == "--":
            break
        flag, equals, value = token.partition("=")
        if token.startswith("--") and flag not in guarded:
            value_index = index if equals else index + 1
            if not equals:
                if value_index >= end:
                    break
                value = tokens[value_index]
                if value.startswith("-"):
                    index += 1
                    continue
            if _confined_scratch_value(value):
                values[value_index] = value
            if not equals:
                index += 1
        index += 1
    return values


def _scratch_output_option_values(tokens: Sequence[str], head: int | None) -> dict[int, str]:
    """Confined values of the known output-only options (separate or ``=`` form)."""
    values: dict[int, str] = {}
    index = (head + 1) if head is not None else len(tokens)
    while index < len(tokens):
        token = tokens[index]
        if token == "--" and index != _npm_forwarding_separator(tokens, head):
            break
        flag, equals, value = token.partition("=")
        if flag in _SCRATCH_OUTPUT_OPTIONS:
            if equals:
                if _confined_scratch_value(value):
                    values[index] = value
            elif index + 1 < len(tokens):
                value = tokens[index + 1]
                if not value.startswith("-") and _confined_scratch_value(value):
                    values[index + 1] = value
                index += 1
        index += 1
    return values


def _scratch_option_values(tokens: Sequence[str], head: int | None) -> dict[int, str]:
    """Display-only confined values of generic long options (#2236).

    npm's recognized forwarding separator is skipped rather than treated as a
    terminator; a second ``--`` ends the scan.
    """
    if head is None:
        return {}
    forwarding = _npm_forwarding_separator(tokens, head)
    if forwarding is None:
        return _scratch_long_option_values(tokens, head + 1, len(tokens))
    values = _scratch_long_option_values(tokens, head + 1, forwarding)
    values.update(_scratch_long_option_values(tokens, forwarding + 1, len(tokens)))
    return values


def _npm_forwarded_scratch_values(tokens: Sequence[str], forwarding: int | None) -> dict[int, str]:
    """Confined long-option values npm forwards to its script (both modes, #2255)."""
    if forwarding is None:
        return {}
    return _scratch_long_option_values(tokens, forwarding + 1, len(tokens), strict=True)


def _verified_forwarded_scratch_suffix(
    argv: Sequence[str] | str, executed_argv: Sequence[str] | None
) -> int:
    """Length of the npm-forwarded suffix verifiably appended to ``executed_argv``.

    ``executed_argv`` is the argv package-script resolution froze: the script
    body followed by the tokens npm forwarded, with no separator.  The suffix
    is trusted only when it equals, token for token, the forwarded tokens of
    the reported ``npm run NAME -- ...`` command (with no second ``--``), and
    at least one of those tokens is a long option with a confined scratch
    value.  Otherwise 0: no exemption.
    """
    if not executed_argv:
        return 0
    tokens = list(_argv_tokens(argv))
    try:
        managed = parse_managed_test_command(tokens, allow_command_name_launcher=True)
    except (ValueError, TestRuntimeConfigurationError):
        managed = None
    if managed is not None:
        tokens = list(managed.inner_argv)
    _, head = _program_position_indices(tokens)
    forwarding = _npm_forwarding_separator(tokens, head)
    if forwarding is None:
        return 0
    forwarded = tokens[forwarding + 1 :]
    if not forwarded or "--" in forwarded:
        return 0
    executed = [str(item) for item in executed_argv]
    count = len(forwarded)
    if count >= len(executed) or executed[-count:] != forwarded:
        return 0
    if not _scratch_long_option_values(forwarded, 0, count, strict=True):
        return 0
    return count


def _npm_forwarding_separator(tokens: Sequence[str], head: int | None) -> int | None:
    """Recognize npm run/run-script NAME -- after known wrappers.

    A second separator belongs to the script and keeps terminator semantics.
    Unrecognized npm layouts and other package managers remain strict.
    """
    if head is None or len(tokens) <= head + 3:
        return None
    if (_program_basename(tokens[head]) == "npm"
            and tokens[head + 1] in {"run", "run-script"}
            and not tokens[head + 2].startswith("-")
            and tokens[head + 3] == "--"):
        return head + 3
    return None


def _path_roles(
    clause: _Clause, *, display_partition: bool = False, forwarded_scratch_suffix: int = 0
) -> list[tuple[str, str]]:
    tokens = clause.tokens
    n = len(tokens)
    program_positions, head = _program_position_indices(tokens)
    grep_patterns = _grep_pattern_indices(tokens, head)
    forwarding = _npm_forwarding_separator(tokens, head)

    first_path_idx = next((i for i, t in enumerate(tokens) if _is_path_shaped(t)), None)
    promoted_idx: int | None = None
    if clause.mode == "narrative" and first_path_idx is not None:
        if all(_is_bare_word(t) for t in tokens[:first_path_idx]) and _is_toolchain_executable(
            tokens[first_path_idx]
        ):
            promoted_idx = first_path_idx

    results: list[tuple[str, str]] = []
    # Eligible confined scratch values, index -> (value, role).  Display adds
    # generic long options (#2236); both modes accept known output-only
    # options and npm-forwarded script options (#2255), and a verified
    # forwarded suffix of a frozen package-script argv.
    option_values: dict[int, tuple[str, str]] = {}
    if display_partition:
        option_values.update(
            (i, (v, "scratch_input")) for i, v in _scratch_option_values(tokens, head).items()
        )
    option_values.update(
        (i, (v, "scratch_input"))
        for i, v in _npm_forwarded_scratch_values(tokens, forwarding).items()
    )
    if 0 < forwarded_scratch_suffix < n:
        suffix_start = n - forwarded_scratch_suffix
        option_values.update(
            (i, (v, "scratch_input"))
            for i, v in _scratch_long_option_values(tokens, suffix_start, n, strict=True).items()
        )
    option_values.update(
        (i, (v, "output")) for i, v in _scratch_output_option_values(tokens, head).items()
    )
    idx = 0
    terminated = False
    while idx < n:
        token = tokens[idx]
        if idx in grep_patterns:
            idx += 1
            continue
        if idx == forwarding:
            idx += 1
            continue
        if token == "--" and (head is None or idx > head):
            terminated = True
            idx += 1
            continue
        if terminated:
            value = token.split("=", 1)[-1] if token.startswith("-") else token
            if _is_path_shaped(value):
                results.append((value, "argument"))
            idx += 1
            continue
        if idx in option_values:
            results.append(option_values[idx])
            idx += 1
            continue

        matched_prefix = False
        for prefix in WORKDIR_FLAG_PREFIXES:
            if token.startswith(prefix):
                results.append((token[len(prefix) :], "working_directory"))
                matched_prefix = True
                break
        if matched_prefix:
            idx += 1
            continue
        for flag in INTERPRETER_VALUE_FLAGS:
            if token.startswith(flag + "="):
                results.append((token[len(flag) + 1 :], "interpreter_value"))
                matched_prefix = True
                break
        if matched_prefix:
            idx += 1
            continue

        for prefix in OUTPUT_VALUE_FLAG_PREFIXES:
            if token.startswith(prefix):
                results.append((token[len(prefix) :], "output"))
                matched_prefix = True
                break
        if matched_prefix:
            idx += 1
            continue

        env_match = VAR_ASSIGNMENT_RE.match(token)
        if env_match:
            eq_idx = token.index("=")
            var_name = token[:eq_idx]
            value = token[eq_idx + 1 :]
            if var_name in INTERPRETER_VALUE_ENV_VARS:
                parts = value.split(":") if var_name == "PATH" else [value]
                for part in parts:
                    if part:
                        results.append((part, "interpreter_value"))
            idx += 1
            continue

        if token in WORKDIR_FLAGS and idx + 1 < n:
            results.append((tokens[idx + 1], "working_directory"))
            idx += 2
            continue

        if token in INTERPRETER_VALUE_FLAGS and idx + 1 < n:
            results.append((tokens[idx + 1], "interpreter_value"))
            idx += 2
            continue

        if token in OUTPUT_VALUE_FLAGS and idx + 1 < n:
            results.append((tokens[idx + 1], "output"))
            idx += 2
            continue

        # Forwarded options retain strict equals-value extraction after npm's
        # separator; known destinations were already handled above.
        if ((forwarding is not None and idx > forwarding and token.startswith("-"))
                or token.partition("=")[0] in {
            "-c", "--config", "--config-file", "--confcutdir",
            "--ignore", "--ignore-glob", "--cov-config",
        }) and "=" in token:
            value = token.split("=", 1)[1]
            if _is_path_shaped(value):
                results.append((value, "argument"))
                idx += 1
                continue

        if _is_path_shaped(token):
            if idx in program_positions or idx == promoted_idx:
                results.append((token, "program"))
            else:
                results.append((token, "argument"))
        idx += 1

    return results


def _check_path_role(
    raw_path: str,
    role: str,
    *,
    command: str,
    assigned: Path,
    path_violations: list[str] | None = None,
) -> None:
    if role == "argument" and _is_standard_device_path(raw_path):
        # A redirect to or from a standard stream, or such an operand, tests
        # nothing outside the checkout (#2134).  Program and working-directory
        # uses keep the ordinary check.
        return
    path = _normalize_reported_path(raw_path)
    if path is None:
        return
    if path == assigned or _is_inside(path, assigned):
        return
    if role == "program" and _is_toolchain_executable(raw_path):
        return
    if role == "interpreter_value":
        return
    if role in {"output", "scratch_input"}:
        return
    if path_violations is not None:
        # The caller degrades this report to out-of-checkout context instead
        # of rejecting the whole payload; every other check still applies.
        path_violations.append(raw_path)
        if role == "program" and isinstance(path_violations, _PathLog):
            path_violations.program_outside = True
        return
    pointer = "" if _under_confined_scratch(raw_path) else scratch_refusal_pointer()
    raise (_OutsideProgramError if role == "program" else AgentLoopError)(
        "Coder reported tests from outside the assigned checkout: "
        f"{raw_path!r} in command {command!r}. Assigned checkout: {assigned}"
        f"{pointer}"
    )


def _check_fixture_path(
    fixture: str,
    *,
    command: str,
    assigned: Path,
    path_violations: list[str] | None,
) -> None:
    """A ``run-tests --fixture`` script must be a tracked file in the checkout.

    The broker resolves a relative fixture against the checkout, so a relative
    value is checked there; it is never a scratch input or an output (#2236).
    """
    candidate = Path(fixture.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = assigned / candidate
    _check_path_role(
        str(candidate),
        "argument",
        command=command,
        assigned=assigned,
        path_violations=path_violations,
    )


def _under_confined_scratch(raw_path: str) -> bool:
    try:
        confined = (scratch_root() / "scratch").resolve()
        return _canonical(Path(raw_path.strip().strip("`'\".,"))).is_relative_to(confined)
    except (OSError, RuntimeError, ValueError):
        return False


def scratch_refusal_pointer() -> str:
    """Where temporary test data belongs, appended to outside-path refusals (#2236)."""
    return (
        " Put temporary sockets, fixture data, outputs and collection "
        f"directories under {scratch_root() / 'scratch'}/<subdir> and pass "
        "them as --option VALUE (output options such as "
        f"{', '.join(sorted(_SCRATCH_OUTPUT_OPTIONS))}, or a long option npm "
        "forwards after 'npm run NAME --', are accepted there); a run-tests --fixture script must stay a "
        "tracked file inside the checkout; other paths outside the checkout "
        "are refused."
    )


class _OutsideProgramError(AgentLoopError):
    """An interpreter or executable outside the checkout; may carry a remedy (#1651)."""


def _with_dependency_hint(exc: AgentLoopError, dependency_hint: str | None) -> AgentLoopError | None:
    """The same refusal with the advisory remedy appended, or None to re-raise unchanged."""
    if not dependency_hint or not isinstance(exc, _OutsideProgramError):
        return None
    from .worktree_hints import with_remedy

    return _OutsideProgramError(with_remedy(str(exc), dependency_hint))


def _windows_path_is_exempt(command: str, raw_windows: str, origin: Origin) -> bool:
    # Windows paths use backslashes, which `shlex` treats as POSIX escape
    # characters and would otherwise mangle; use plain whitespace splitting
    # here instead of the shared shlex-based clause tokenizer.
    if not _is_windows_toolchain_executable(raw_windows):
        return False
    for segment_text, _mode in _segments_for_entry(command, origin):
        tokens = segment_text.split()
        idx = next((i for i, t in enumerate(tokens) if t.strip("`'\".,") == raw_windows), None)
        if idx is None:
            continue
        traversal = _wrapper_traversal(tokens)
        if traversal.effective_head_index != idx:
            return False
        if idx > 0 and tokens[idx - 1] in WORKDIR_FLAGS:
            return False
        return True
    return False


# ---------------------------------------------------------------------------
# URL pass: package-acquisition exemption.
# ---------------------------------------------------------------------------


def _acquisition_exempt(clause: _Clause) -> bool:
    tokens = clause.tokens
    n = len(tokens)
    idx = _effective_head_index(tokens)
    if idx is None or idx >= n:
        return False
    head = tokens[idx]
    head_name = Path(_strip_wrap(head)).name

    def next_is_acquisition_subcommand(start: int) -> bool:
        j = start
        while j < n and tokens[j].startswith("-"):
            j += 1
        return j < n and tokens[j] in ACQUISITION_SUBCOMMANDS

    if head_name in DIRECT_PACKAGE_MANAGERS:
        return next_is_acquisition_subcommand(idx + 1)

    if INTERPRETER_BASENAME_RE.match(head_name):
        j = idx + 1
        module: str | None = None
        while j < n:
            tok = tokens[j]
            if tok == "-m" and j + 1 < n:
                module = tokens[j + 1]
                j += 2
                break
            if tok.startswith("-m") and tok != "-m":
                module = tok[2:]
                j += 1
                break
            if tok.startswith("-"):
                j += 1
                continue
            break
        if module is not None and module in MODULE_PACKAGE_MANAGERS:
            return next_is_acquisition_subcommand(j)
    return False


# ---------------------------------------------------------------------------
# URL pass: clause classification.
# ---------------------------------------------------------------------------

UrlMode = Literal["STRICT_COMMAND", "NARRATIVE_COMMAND", "PROSE"]


def _is_command_clause(clause: _Clause) -> bool:
    if clause.mode == "structured" and clause.command_by_contract:
        return True
    tokens = clause.tokens
    traversal = _wrapper_traversal(tokens)
    if traversal.recognized_prefix and traversal.effective_head_index is None:
        # A malformed recognized wrapper remains command syntax.  It gets no
        # nested-program exemption, but must not hide live URLs as prose.
        return True
    idx = traversal.effective_head_index
    if idx is None or idx >= len(tokens):
        return False
    return _is_command_shaped(tokens[idx])


def _url_mode(clause: _Clause) -> UrlMode:
    if not _is_command_clause(clause):
        return "PROSE"
    if clause.mode == "structured" and clause.command_by_contract:
        return "STRICT_COMMAND"
    if clause.mode == "code":
        return "STRICT_COMMAND"
    return "NARRATIVE_COMMAND"


# ---------------------------------------------------------------------------
# URL pass: narrative/prose attachment (rules 1-4) with verb negation.
# ---------------------------------------------------------------------------


def _walk_span(tokens: Sequence[str], start: int, n: int) -> list[str]:
    targets: list[str] = []
    j = start
    still_leading = True
    while j < n:
        tok = tokens[j]
        if _is_url_token(tok):
            targets.append(tok)
            j += 1
            still_leading = False
            continue
        if tok.startswith("-"):
            still_leading = False
            j += 1
            if j < n and not tokens[j].startswith("-") and not _is_url_token(tokens[j]):
                j += 1
            continue
        if _is_path_like_token(tok) or "=" in tok:
            still_leading = False
            j += 1
            continue
        if still_leading:
            j += 1
            continue
        break
    return targets


def _is_negated_occurrence(tokens: Sequence[str], idx: int) -> bool:
    start = max(0, idx - 3)
    for k in range(start, idx):
        if _is_negation_word(_word(tokens[k])):
            return True
    return False


def _execution_phrase_end(
    tokens: Sequence[str],
    start: int,
    n: int,
    *,
    stop_at_negation: bool = True,
) -> int:
    """End (exclusive) of the phrase attached to an execution verb.

    The phrase normally stops at a negation word or at the next execution verb,
    so a later negated or separately-reported clause never lends its URL to this
    verb (and vice versa: the next verb gets its own phrase, subject to its
    own negation check). Wrapper traversal passes ``stop_at_negation=False``
    because a wrapper option operand can itself be a negation word.
    """
    j = start
    while j < n:
        word = _word(tokens[j])
        if word in EXECUTION_VERBS or (stop_at_negation and _is_negation_word(word)):
            break
        j += 1
    return j


def _malformed_wrapper_recovery_targets(
    tokens: Sequence[str],
    start: int,
    n: int,
    *,
    wrapper_positions: set[int] | None = None,
) -> list[str]:
    """Recover a command-shaped head without making later URLs commands.

    A malformed wrapper prefix is still useful evidence that a nearby command
    head was intended, but only before the same negation-aware boundary used by
    prose attachment. Once a head is recovered, its command span remains
    clause-wide so incidental words such as ``no proxy`` cannot hide a URL.
    """
    phrase_end = _execution_phrase_end(tokens, start, n)
    if wrapper_positions is None:
        traversal = _wrapper_traversal(tokens[start:phrase_end])
        wrapper_positions = {
            start + position for position in traversal.program_positions
        }
    head_idx = next(
        (
            idx
            for idx in range(start, phrase_end)
            if idx not in wrapper_positions
            and _program_basename(tokens[idx]) not in WRAPPER_PROGRAMS
            and not _is_url_token(tokens[idx])
            and _is_command_shaped(tokens[idx])
        ),
        None,
    )
    if head_idx is None:
        return []
    return _walk_span(tokens, head_idx, n)


def _head_opened_span_targets(clause: _Clause) -> list[str]:
    tokens = clause.tokens
    n = len(tokens)
    traversal = _wrapper_traversal(tokens)
    head_idx = traversal.effective_head_index
    if head_idx is not None and head_idx < n:
        if _is_url_token(tokens[head_idx]):
            return [tokens[head_idx]]
        if _is_command_shaped(tokens[head_idx]):
            return _walk_span(tokens, head_idx, n)
        return []
    if traversal.recognized_prefix:
        return _malformed_wrapper_recovery_targets(
            tokens,
            0,
            n,
            wrapper_positions=traversal.program_positions,
        )
    return []


def _prepositional_url_targets(tokens: Sequence[str], start: int, end: int) -> list[str]:
    """URLs attached to any target preposition within ``tokens[start:end]``.

    Scanning every preposition in the phrase -- not just the first one --
    matters because an earlier, non-URL prepositional object would otherwise
    hide the real target ("ran the suite against the production environment
    at https://live.example").
    """
    found: list[str] = []
    for k in range(start, end):
        if _word(tokens[k]) not in TARGET_PREPOSITIONS:
            continue
        if _is_negated_occurrence(tokens, k):
            continue
        m = k + 1
        if m < end and _word(tokens[m]) in DETERMINERS:
            m += 1
        if m < end and _is_url_token(tokens[m]):
            found.append(tokens[m])
    return found


def _verb_based_targets(clause: _Clause) -> list[str]:
    tokens = clause.tokens
    n = len(tokens)
    targets: list[str] = []
    for idx, raw in enumerate(tokens):
        if _word(raw) not in EXECUTION_VERBS:
            continue
        if _is_negated_occurrence(tokens, idx):
            continue

        start = idx + 1
        j = start
        if j < n and _word(tokens[j]) in DETERMINERS:
            j += 1

        wrapper_end = _execution_phrase_end(tokens, j, n, stop_at_negation=False)
        traversal = _wrapper_traversal(tokens[j:wrapper_end])
        if traversal.effective_head_index is not None:
            head_idx = j + traversal.effective_head_index
            if _is_url_token(tokens[head_idx]):
                targets.append(tokens[head_idx])
            elif _is_command_shaped(tokens[head_idx]):
                targets.extend(_walk_span(tokens, head_idx, n))

        phrase_end = _execution_phrase_end(tokens, start, n)
        attached = _prepositional_url_targets(tokens, start, phrase_end)
        if attached:
            targets.extend(attached)
            continue
        if traversal.recognized_prefix and traversal.effective_head_index is None:
            targets.extend(
                _malformed_wrapper_recovery_targets(
                    tokens,
                    j,
                    n,
                    wrapper_positions={
                        j + position for position in traversal.program_positions
                    },
                )
            )
    return targets


def _url_targets_in_clause(clause: _Clause) -> list[str]:
    mode = _url_mode(clause)
    if mode == "STRICT_COMMAND":
        if _acquisition_exempt(clause):
            return []
        return [t for t in clause.tokens if _is_url_token(t)]
    targets: list[str] = []
    if mode == "NARRATIVE_COMMAND":
        targets.extend(_head_opened_span_targets(clause))
    targets.extend(_verb_based_targets(clause))
    return targets


# ---------------------------------------------------------------------------
# Top-level validation entry points.
# ---------------------------------------------------------------------------


class _PathLog(list):
    """Out-of-checkout path violations plus where the run's test targets lie."""

    def __init__(self) -> None:
        super().__init__()
        self.inside_target = False
        self.outside_target = False
        self.cwd_outside = False
        # The current directory can no longer be proven: a popd, ``cd -``, a
        # relative or unresolvable cd, or a cd whose scope may have ended.
        self.cwd_unknown = False
        self.cwd_depth = 0
        # A target whose location cannot be proven blocks the context label.
        self.ambiguous_target = False
        # An interpreter or executable outside the checkout was named.
        self.program_outside = False


# Options whose following operand is a value (config file, plugin, expression,
# worker count, report path, ...) rather than a test target.  The list can
# never be complete, so an absolute path after an *unknown* option is also
# ignored; see _record_test_targets for why that is the fail-safe direction.
_VALUE_TAKING_OPTIONS = frozenset({
    "-c", "-p", "-k", "-m", "-o", "-n", "-r", "-W", "--config", "--config-file",
    "--confcutdir", "--basetemp", "--cache-dir", "--ignore", "--ignore-glob",
    "--deselect", "--cov", "--cov-config", "--cov-report", "--override-ini",
    "--junitxml", "--junit-xml", "--html", "--log-file", "--log-level",
    "--import-mode", "--numprocesses", "--dist", "--maxfail", "--tb",
    "--timeout", "--timeout-method", "--durations", "--capture", "--color",
    "--rootdir",
})
# Flags known to take no value, so a following path is a test operand.
_BOOLEAN_SHORT_FLAGS_RE = re.compile(r"-[qvxslh]+")
_BOOLEAN_LONG_FLAGS = frozenset({
    "--quiet", "--verbose", "--exitfirst", "--lf", "--last-failed", "--ff",
    "--failed-first", "--sw", "--stepwise", "--no-header", "--strict-markers",
    "--showlocals", "--collect-only", "--co",
})
# Options that change the process working directory.  pytest's --rootdir is
# deliberately absent: it selects configuration, not where operands resolve.
_CWD_FLAGS = frozenset({"-C", "--directory", "--chdir", "--cwd"})
_CWD_FLAG_PREFIXES = ("--directory=", "--chdir=", "--cwd=")
# Clause heads that never run tests themselves.  A shell's own clause is here
# because its -c script is expanded into separate clauses.
_NON_TEST_HEADS = frozenset({
    "pwd", "echo", "printf", "true", "false", "ls", "cat", "export", "set",
    "source", ".", "mkdir", "rm", "cp", "mv", "which", "git", "grep",
    "egrep", "fgrep",
    "sh", "bash", "zsh",
})


def _record_test_targets(clause: _Clause, *, assigned: Path, log: _PathLog) -> None:
    """Note whether a clause's test targets lie inside and/or outside the checkout.

    This is fail-safe: a run counts as out-of-checkout context only with
    positive evidence that everything it tested lies elsewhere.  Every
    positional operand that does not resolve outside -- relative paths, bare
    words such as ``tests``, node IDs such as ``test_a.py::t`` -- is an inside
    target, resolved against the current directory.  That is the confined
    in-checkout ``cwd`` unless a ``cd``/``pushd`` clause or a real
    working-directory option (``-C``, ``--chdir``, ...) moved it; ``--rootdir``
    does not.  A test clause with no positional operand tests its current
    directory.  An outside path after a value-taking or unknown option is not
    a target, so an unrecognized report or config path can never turn an
    in-checkout run into context; an inside path there still counts, and
    every token after ``--`` is an operand.

    The directory is tracked only through resolvable absolute moves outside
    any subshell.  After ``popd``, ``cd -``, a relative or unresolvable
    target, a subshell or substitution, or the end of the ``sh -c`` script
    that moved it, the directory is unknown and a relative or implicit target
    is ambiguous, which keeps the run authoritative.
    """

    def outside(raw: str) -> bool | None:
        path = _normalize_reported_path(raw)
        if path is None:
            return None
        return not (path == assigned or _is_inside(path, assigned))

    tokens = clause.tokens
    if log.cwd_depth > clause.shell_depth:
        # The shell -c script that moved the directory has exited.
        log.cwd_unknown = True
    # A redirect to or from a standard stream is neither an inside nor an
    # outside target (#2134).  Only source-derived redirect syntax counts; a
    # quoted literal such as '>/dev/null' remains an ordinary operand.
    kinds = _clause_redirect_kinds(clause)
    redirect_indices: set[int] = set()
    for position, kind in enumerate(kinds):
        if kind in {"glued-device", "fd-dup"}:
            redirect_indices.add(position)
        elif (
            kind == "operator" and position + 1 < len(tokens)
            and _is_standard_device_path(tokens[position + 1])
        ):
            redirect_indices.update({position, position + 1})
    if tokens and len(redirect_indices) == len(tokens):
        # Nothing but standard-stream redirects, e.g. the tail of ``&>``.
        return
    _, head = _program_position_indices(tokens)
    if head is None or head >= len(tokens):
        return
    head_name = _program_basename(tokens[head])
    forwarding = _npm_forwarding_separator(tokens, head)
    if head_name in {"cd", "pushd", "popd"}:
        moved = outside(tokens[head + 1]) if head + 1 < len(tokens) else None
        if moved is None or clause.in_subshell or head_name == "popd":
            # Only one resolvable move outside any subshell is tracked; a
            # restore or unresolvable target leaves the directory unknown.
            log.cwd_unknown = True
        else:
            log.cwd_outside = moved
            log.cwd_depth = max(log.cwd_depth, clause.shell_depth)
        return
    if head_name in _NON_TEST_HEADS:
        return

    cwd_outside: bool | None = None if log.cwd_unknown else log.cwd_outside
    index = head + 1
    while index < len(tokens):
        token = tokens[index]
        if index == forwarding:
            index += 1
            continue
        if token == "--":
            break
        if token in _CWD_FLAGS and index + 1 < len(tokens):
            cwd_outside = outside(tokens[index + 1])
            index += 2
            continue
        for prefix in _CWD_FLAG_PREFIXES:
            if token.startswith(prefix):
                cwd_outside = outside(token[len(prefix) :])
        index += 1

    def record_relative() -> None:
        if cwd_outside is None:
            log.ambiguous_target = True
        elif cwd_outside:
            log.outside_target = True
        else:
            log.inside_target = True

    saw_positional = False
    terminated = False
    for index in range(head + 1, len(tokens)):
        token = tokens[index]
        previous = tokens[index - 1]
        if index in redirect_indices or _is_standard_device_path(token):
            # A literal device operand cannot be a checkout or baseline target.
            continue
        if terminated:
            # After ``--`` every token is an operand, never an option value.
            cleaned = _strip_wrap(token)
            if not cleaned:
                continue
            saw_positional = True
            if _is_path_shaped(cleaned):
                if outside(cleaned):
                    log.outside_target = True
                else:
                    log.inside_target = True
            else:
                record_relative()
            continue
        if index == forwarding:
            continue
        if token == "--":
            terminated = True
            continue
        if (
            token.startswith("-")
            or VAR_ASSIGNMENT_RE.match(token)
            or _is_url_token(token)
            or previous in _CWD_FLAGS
            or previous in WORKDIR_FLAGS
            or previous in _VALUE_TAKING_OPTIONS
            or previous in INTERPRETER_VALUE_FLAGS
            or previous in OUTPUT_VALUE_FLAGS
        ):
            continue
        cleaned = _strip_wrap(token)
        if not cleaned or cleaned.isdigit():
            continue
        after_unknown_option = previous.startswith("-") and not (
            _BOOLEAN_SHORT_FLAGS_RE.fullmatch(previous) or previous in _BOOLEAN_LONG_FLAGS
        )
        if _is_path_shaped(cleaned):
            is_outside = outside(cleaned)
            if after_unknown_option and is_outside:
                # Possibly an option value; an inside path still counts.
                continue
            saw_positional = True
            if is_outside:
                log.outside_target = True
            else:
                log.inside_target = True
            continue
        saw_positional = True
        record_relative()
    if not saw_positional:
        record_relative()


def _validate_command_contents(
    command: str,
    *,
    assigned: Path,
    origin: Origin,
    path_violations: list[str] | None = None,
    display_partition: bool = False,
    forwarded_scratch_suffix: int = 0,
) -> None:
    for raw_windows in WINDOWS_PATH_RE.findall(command):
        if _windows_path_is_exempt(command, raw_windows, origin):
            continue
        raise AgentLoopError(
            "Coder reported tests from a Windows-style path that cannot be "
            "validated against the assigned Unix checkout: "
            f"{raw_windows!r} in command {command!r}. Assigned checkout: {assigned}"
        )

    clauses = _clauses_for_entry(command, origin)
    # A preflight (pwd/git status) can precede a managed test command. Apply
    # the exact wrapper contract per clause, not just to the whole report.
    ordinary_clauses: list[_Clause] = []
    for clause in clauses:
        if not _validate_managed_command(
            _join_preserving_redirects(clause.tokens, clause.redirect_kinds),
            assigned=assigned,
            origin="structured" if clause.mode in {"structured", "code"} else "response",
            path_violations=path_violations, display_partition=display_partition,
        ):
            ordinary_clauses.append(clause)

    # A verified forwarded suffix belongs to the single frozen script argv; it
    # never applies to a command that splits into several clauses.
    suffix = forwarded_scratch_suffix if len(clauses) == 1 else 0
    for clause in ordinary_clauses:
        for raw_path, role in _path_roles(
            clause, display_partition=display_partition, forwarded_scratch_suffix=suffix
        ):
            _check_path_role(
                raw_path,
                role,
                command=command,
                assigned=assigned,
                path_violations=path_violations,
            )
        if isinstance(path_violations, _PathLog):
            _record_test_targets(clause, assigned=assigned, log=path_violations)

    for clause in ordinary_clauses:
        for target in _url_targets_in_clause(clause):
            if _has_unmatched_url_scheme(target):
                # A scheme occurrence that produced no (or the wrong)
                # matched URL value -- a bare "http://" with no host, or an
                # outer scheme immediately followed by a nested one such as
                # "http://https://localhost" -- is unverifiable rather than
                # provably loopback; treat it as a live target instead of
                # silently skipping it or judging it by an unrelated inner
                # fragment.
                raise AgentLoopError(
                    "Coder reported tests run against a live remote target: "
                    f"{target!r} in command {command!r}. Assigned checkout: {assigned}"
                )
            for url in _url_values(target):
                if _is_loopback_url(url):
                    continue
                raise AgentLoopError(
                    "Coder reported tests run against a live remote target: "
                    f"{url!r} in command {command!r}. Assigned checkout: {assigned}"
                )


def _validate_managed_command(
    command: str,
    *,
    assigned: Path,
    origin: Origin,
    path_violations: list[str] | None = None,
    display_partition: bool = False,
) -> bool:
    # The managed wrapper itself is an absolute executable outside the checkout
    # by design, and its memory directory is an output location.  Once the
    # exact contract is recognized, validate leading shell assignments and the
    # inner executable/targets so the wrapper cannot hide an escape.
    try:
        tokens = shlex.split(command)
        prefix_len = _wrapper_traversal(tokens, managed=True).effective_head_index
        if prefix_len is None:
            return False
        # Only checkout validation recognizes ``--fixture`` (#2236): the fixture
        # script is checked below and the inner command becomes its own
        # clause.  Evidence admissibility and the measurement search keep the
        # default parser, so a ``--fixture`` command stays fail-closed there.
        managed = parse_managed_test_command(
            tokens, allow_command_name_launcher=True, allow_fixture_option=True
        )
    except (ValueError, TestRuntimeConfigurationError):
        managed = None
    if managed is not None:
        if managed.fixture is not None:
            _check_fixture_path(
                managed.fixture, command=command, assigned=assigned,
                path_violations=path_violations,
            )
        # Leading assignments are command syntax even when extracted from a
        # prose response; the inner report retains its original source mode.
        if prefix_len:
            _validate_command_contents(
                shlex.join(tokens[:prefix_len]),
                assigned=assigned,
                origin="structured",
                path_violations=path_violations, display_partition=display_partition,
            )
        _validate_single_command(
            _join_preserving_redirects(
                managed.inner_argv, _managed_inner_redirect_kinds(command, managed.inner_argv)
            ),
            assigned=assigned,
            origin=origin,
            path_violations=path_violations, display_partition=display_partition,
        )
        return True
    return False


def _managed_inner_redirect_kinds(
    command: str, inner_argv: Sequence[str]
) -> list[RedirectKind] | None:
    """Redirect kinds for the wrapper's inner argv, when they align exactly.

    The inner argv must be the exact token-for-token suffix of the annotated
    source tokens with no shell punctuation in it; otherwise there is no
    provenance and the inner command is serialized as plain literals.
    """
    annotated = _annotated_tokens(command)
    if annotated is None or not inner_argv:
        return None
    tokens, kinds = annotated
    count = len(inner_argv)
    if count > len(tokens) or tokens[-count:] != list(inner_argv):
        return None
    suffix_kinds = kinds[-count:]
    if any(
        token and set(token) <= _SHELL_PUNCTUATION_CHARS and kind is None
        for token, kind in zip(tokens[-count:], suffix_kinds)
    ):
        return None
    return suffix_kinds


def _validate_single_command(
    command: str,
    *,
    assigned: Path,
    origin: Origin,
    path_violations: list[str] | None = None,
    display_partition: bool = False,
    forwarded_scratch_suffix: int = 0,
) -> None:
    if not _validate_managed_command(
        command, assigned=assigned, origin=origin, path_violations=path_violations, display_partition=display_partition
    ):
        _validate_command_contents(
            command, assigned=assigned, origin=origin, path_violations=path_violations,
            display_partition=display_partition,
            forwarded_scratch_suffix=forwarded_scratch_suffix,
        )


def validate_test_commands_within_workdir(
    tests_run: Sequence[str] | None,
    *,
    assigned_workdir: Path,
    origin: Origin = "structured",
    dependency_hint: str | None = None,
) -> None:
    """Refuse out-of-checkout test commands.

    ``dependency_hint`` is advisory text appended to an out-of-checkout
    interpreter/executable refusal; it never changes whether a command is refused.
    """
    if not tests_run:
        return
    assigned = _canonical(assigned_workdir)
    for command in tests_run:
        try:
            _validate_single_command(command, assigned=assigned, origin=origin)
        except AgentLoopError as exc:
            hinted = _with_dependency_hint(exc, dependency_hint)
            if hinted is None:
                raise
            raise hinted from exc


@dataclass(frozen=True)
class ReportedTestsPartition:
    """Display-only ``tests_run`` split by whether it ran in the assigned checkout."""

    in_checkout: tuple[str, ...] | None
    out_of_checkout: tuple[str, ...] = ()


def partition_reported_tests_by_workdir(
    tests_run: Sequence[str] | None, *, assigned_workdir: Path,
    dependency_hint: str | None = None,
) -> ReportedTestsPartition:
    try:
        return _partition_reported_tests_by_workdir(
            tests_run, assigned_workdir=assigned_workdir, dependency_hint=dependency_hint
        )
    except AgentLoopError as exc:
        raise ReportWorkdirRefusal(str(exc)) from exc


def _partition_reported_tests_by_workdir(
    tests_run: Sequence[str] | None,
    *,
    assigned_workdir: Path,
    dependency_hint: str | None = None,
) -> ReportedTestsPartition:
    """Separate out-of-checkout context runs from a display-only test report.

    A coder may honestly report a baseline run on a clean copy of the base
    branch.  That run is context, not evidence: it is split out so it never
    becomes a self-reported evidence row, and it does not reject the whole
    hand-off.  Only a run proven to test *only* outside the checkout degrades
    this way.  A command that names an outside path but may also test the
    checkout -- mixed operands, an outside config or ignore path, a directory
    the guard cannot track -- is ambiguous and refused with guidance to run
    the two separately.  Live remote targets, unvalidatable Windows paths, and
    malformed shell text still fail closed, as do receipt citations, which
    keep using the strict validator.
    """
    if not tests_run:
        return ReportedTestsPartition(in_checkout=None if tests_run is None else ())
    assigned = _canonical(assigned_workdir)
    kept: list[str] = []
    context: list[str] = []
    for command in tests_run:
        violations = _PathLog()
        _validate_single_command(
            command, assigned=assigned, origin="structured", path_violations=violations,
            display_partition=True,
        )
        measurement = _names_measurement_program(command)
        if measurement and _is_outside_measurement(command, assigned=Path(assigned_workdir)):
            context.append(command)
        elif not violations and not (
            measurement
            and not _is_inside_measurement(command, assigned=Path(assigned_workdir))
        ):
            kept.append(command)
        elif not measurement and _tests_only_outside(violations):
            context.append(command)
        else:
            located = (
                "names a path outside the assigned checkout "
                f"({', '.join(repr(p) for p in violations)})"
                if violations
                else "names a measurement whose operands are not provably inside "
                "the checkout (a relative path leaving it, a glob, a variable, "
                "a command substitution, a quote, a shell operator or an "
                "option that takes a value)"
            )
            message = (
                f"Coder reported a test command that {located} "
                "but may also test the checkout itself, in command "
                f"{command!r}. Report in-checkout tests and any baseline run "
                "outside the checkout as separate commands; a baseline command "
                "must name only outside test targets. A measurement of an "
                "outside directory is context only as its own entry: one of "
                f"{', '.join(sorted(_MEASUREMENT_PROGRAMS))}, run bare or after "
                "agent-loop run-tests --, with flag-only options and plain "
                "absolute outside paths, and no quotes, variables, globs, "
                "'=', '::', ~, cd or shell operators. Assigned checkout: "
                f"{assigned}"
            )
            if violations and not all(_under_confined_scratch(p) for p in violations):
                message += scratch_refusal_pointer()
            if violations.program_outside and dependency_hint:
                from .worktree_hints import with_remedy

                message = with_remedy(message, dependency_hint)
            raise AgentLoopError(message)
    return ReportedTestsPartition(in_checkout=tuple(kept), out_of_checkout=tuple(context))


_PACKAGE_MANAGER_HEADS = frozenset({"npm", "pnpm", "yarn"})


def _argv_tokens(argv: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(argv, str):
        try:
            return tuple(shlex.split(argv))
        except ValueError:
            return (argv,)
    return tuple(str(item) for item in argv)


def is_package_manager_command(argv: Sequence[str] | str) -> bool:
    """Find npm/pnpm/yarn through the same wrappers as checkout validation."""
    command = argv if isinstance(argv, str) else shlex.join(_argv_tokens(argv))
    try:
        clauses = _clauses_for_entry(command, "structured")
    except AgentLoopError:
        # The path guard independently refuses unvalidatable shell syntax.
        return False
    for clause in clauses:
        tokens = clause.tokens
        try:
            managed = parse_managed_test_command(tokens, allow_command_name_launcher=True)
        except TestRuntimeConfigurationError:
            managed = None
        if managed is not None:
            if is_package_manager_command(managed.inner_argv):
                return True
            continue
        head = _effective_head_index(tokens)
        if head is not None and _program_basename(tokens[head]) in _PACKAGE_MANAGER_HEADS:
            return True
    return False


def command_is_admissible_evidence(
    argv: Sequence[str] | str,
    *,
    assigned_workdir: Path,
    executed_argv: Sequence[str] | None = None,
) -> bool:
    """Return whether a recorded test command may back an evidence selector.

    A command that targets a location outside the assigned checkout is
    context, not evidence, even when the managed broker ran it from inside the
    checkout (#991).  Anything the guard cannot validate is inadmissible too.

    A package-manager command (``npm run <script>``) hides its operands in
    package.json, so it is admissible only with the ``executed_argv`` the
    runner froze at resolution time (#1294); that argv is validated as well.
    """
    if is_package_manager_command(argv) and not executed_argv:
        return False
    violations = _command_path_violations(argv, assigned_workdir=assigned_workdir)
    if violations is None or violations:
        return False
    if executed_argv:
        executed = _command_path_violations(
            executed_argv, assigned_workdir=assigned_workdir,
            forwarded_scratch_suffix=_verified_forwarded_scratch_suffix(argv, executed_argv),
        )
        return executed is not None and not executed
    return True


def command_targets_outside_workdir(
    argv: Sequence[str] | str,
    *,
    assigned_workdir: Path,
    executed_argv: Sequence[str] | None = None,
) -> bool:
    """Return whether a validatable command tests *only* outside the checkout.

    Unlike :func:`command_is_admissible_evidence`, a command the guard cannot
    validate is *not* reported as outside: callers use this to relabel a run
    as context, and an unvalidatable failure must stay authoritative.  A mixed
    run that also names an in-checkout test target, or whose only outside
    path is an option value such as a config or ignore path, is not context
    either: its failure may be a real in-checkout failure.  When
    ``executed_argv`` is supplied it is the argv judged (#1294).
    """
    judged = executed_argv if executed_argv else argv
    log = _command_path_violations(
        judged, assigned_workdir=assigned_workdir,
        forwarded_scratch_suffix=_verified_forwarded_scratch_suffix(argv, executed_argv),
    )
    if not isinstance(log, _PathLog) or not log:
        return False
    command = judged if isinstance(judged, str) else shlex.join(_argv_tokens(judged))
    if _names_measurement_program(command):
        # A measurement is context only through the allowlist (#2052); the
        # test-runner predicate never applies to it.
        return _is_outside_measurement(command, assigned=assigned_workdir)
    return _tests_only_outside(log)


# Out-of-checkout measurement allowlist (#2052).  A ``tests_run`` entry that
# measures outside paths (``du -sk /tmp/scratch``) tests nothing, so it is
# context rather than an ambiguous test run.  The rule is deliberately
# narrow and never models the shell: anything it does not recognise is
# simply not a measurement, and falls back to the ordinary classification
# (which refuses an entry naming an outside path, and the coder is re-asked
# once with the refusal).  A wrong refusal is cheap; a wrong acceptance is
# not.  Paths are compared lexically and never resolved: a symlink outside
# the checkout counts as outside.
_MEASUREMENT_PROGRAMS: dict[str, tuple[str, frozenset[str]]] = {
    # program: (boolean short flag letters, boolean long flags)
    "du": ("abchklmsxDHLPS0", frozenset({
        "--all", "--apparent-size", "--bytes", "--total", "--human-readable",
        "--si", "--summarize", "--one-file-system", "--separate-dirs",
        "--count-links", "--dereference", "--dereference-args",
        "--no-dereference", "--null", "--inodes",
    })),
    "ls": ("aAcdFghilnopQrRsStuUvX1", frozenset({
        "--all", "--almost-all", "--human-readable", "--directory",
        "--recursive", "--classify", "--inode", "--numeric-uid-gid",
        "--reverse", "--size",
    })),
    "wc": ("clLmw", frozenset({
        "--bytes", "--chars", "--lines", "--max-line-length", "--words",
    })),
    "stat": ("fLt", frozenset({"--dereference", "--file-system", "--terse"})),
    "sha256sum": ("btz", frozenset({"--binary", "--text", "--zero", "--tag"})),
    "md5sum": ("btz", frozenset({"--binary", "--text", "--zero", "--tag"})),
    "file": ("bhiLksz", frozenset({
        "--brief", "--mime", "--mime-type", "--mime-encoding", "--dereference",
        "--no-dereference", "--uncompress", "--keep-going", "--special-files",
    })),
    "df": ("ahHiklPT", frozenset({
        "--all", "--human-readable", "--si", "--inodes", "--local",
        "--portability", "--print-type", "--total",
    })),
    # find has its own expression grammar; see _find_measurement_operands.
    "find": ("", frozenset()),
}
# Launcher spellings accepted before ``run-tests``; each is matched exactly.
_MEASUREMENT_LAUNCHERS = frozenset({
    "agent-loop",
    '"${AGENT_LOOP_EXECUTABLE:-agent-loop}"',
    '"$AGENT_LOOP_EXECUTABLE"',
})
# Every word of the measured command must consist only of these characters,
# which carry no shell meaning: no quote, backslash, ``$``, backtick, ``~``,
# glob or brace character, ``=``, ``#``, ``!`` or shell operator.
_MEASUREMENT_WORD_RE = re.compile(r"[A-Za-z0-9_./,+@%:-]+")
_FIND_TYPE_LETTERS = frozenset("bcdflps")
_FIND_PLAIN_PREDICATES = frozenset({"-print", "-print0", "-empty", "-o", "-a", "-not"})


def _measurement_words(command: str) -> list[str] | None:
    """The measured program's words, after an optional run-tests launcher."""
    if "\n" in command or "\r" in command:
        return None
    words = command.split()
    if len(words) >= 3 and words[0] in _MEASUREMENT_LAUNCHERS and words[1] == "run-tests":
        index = 2
        if words[index] == "--timeout-seconds":
            if index + 1 >= len(words) or not words[index + 1].isdigit():
                return None
            index += 2
        if index >= len(words) or words[index] != "--":
            return None
        words = words[index + 1 :]
    if not words or not all(
        _MEASUREMENT_WORD_RE.fullmatch(word) and "::" not in word for word in words
    ):
        return None
    return words


def _find_measurement_operands(args: Sequence[str]) -> list[str] | None:
    """find's starting points, or ``None`` unless its expression is allowlisted."""
    index = 0
    starts: list[str] = []
    while index < len(args) and not args[index].startswith("-"):
        starts.append(args[index])
        index += 1
    while index < len(args):
        token = args[index]
        if token == "-type":
            if index + 1 >= len(args) or args[index + 1] not in _FIND_TYPE_LETTERS:
                return None
            index += 2
        elif token in {"-maxdepth", "-mindepth"}:
            if index + 1 >= len(args) or not args[index + 1].isdigit():
                return None
            index += 2
        elif token in _FIND_PLAIN_PREDICATES:
            index += 1
        else:
            return None
    return starts


def _flag_measurement_operands(
    args: Sequence[str], short_flags: str, long_flags: frozenset[str]
) -> list[str] | None:
    """Operands of a flag-only measurement, or ``None`` for any other option."""
    operands: list[str] = []
    terminated = False
    for token in args:
        if terminated or not token.startswith("-"):
            operands.append(token)
        elif token == "--":
            terminated = True
        elif token.startswith("--"):
            if token not in long_flags:
                return None
        elif len(token) < 2 or any(letter not in short_flags for letter in token[1:]):
            return None
    return operands


def _is_plain_outside_path(operand: str, assigned: Path) -> bool:
    """A literal absolute path that is neither the checkout, in it, nor above it.

    The classifier does not model symlinks, but refusing is always safe, so
    the operand is compared both as written and canonicalised, against the
    checkout both as given and canonicalised.
    """
    if not operand.startswith("/") or ".." in operand.split("/"):
        return False
    try:
        paths = {Path(operand), _canonical(Path(operand))}
        checkouts = {assigned, _canonical(assigned)}
    except (OSError, RuntimeError, ValueError):
        return False
    return not any(
        path == checkout or _is_inside(path, checkout) or _is_inside(checkout, path)
        for path in paths
        for checkout in checkouts
    )


def _names_measurement_program(command: str) -> bool:
    """Whether any program position in the entry names a measurement program.

    Such an entry is out-of-checkout context only through the allowlist,
    never through the test-runner predicate (#2052).  Wrappers and managed
    ``run-tests`` inner commands are searched too; an entry the clause
    splitter refuses counts as a measurement, which can only refuse more.
    """

    def search(text: str, depth: int) -> bool:
        try:
            clauses = _clauses_for_entry(text, "structured")
        except AgentLoopError:
            return True
        for clause in clauses:
            tokens = clause.tokens
            positions, head = _program_position_indices(tokens)
            indices = set(positions) | ({head} if head is not None else set())
            if any(
                0 <= index < len(tokens)
                and _program_basename(tokens[index]) in _MEASUREMENT_PROGRAMS
                for index in indices
            ):
                return True
            try:
                managed = parse_managed_test_command(
                    tokens, allow_command_name_launcher=True
                )
            except (ValueError, TestRuntimeConfigurationError):
                managed = None
            if managed is not None and depth < 8 and search(
                shlex.join(managed.inner_argv), depth + 1
            ):
                return True
        return False

    try:
        shlex.split(command)
    except ValueError:
        # Malformed quoting defeats program-position parsing (a quoted
        # launcher hides the managed inner command), so any word naming a
        # measurement program counts.
        if any(
            _program_basename(_strip_wrap(word)) in _MEASUREMENT_PROGRAMS
            for word in command.split()
        ):
            return True
    return search(command, 0)


def _allowlisted_measurement_operands(command: str) -> list[str] | None:
    """Operands of an entry that matches the measurement allowlist shape.

    The program, bare or after ``agent-loop run-tests [--timeout-seconds N]
    --`` (the launcher is recognised only in that leading position), must be
    one of :data:`_MEASUREMENT_PROGRAMS`; every option must be an
    allowlisted flag (or, for ``find``, ``-type``/``-maxdepth``/
    ``-mindepth`` with a literal value); and no word may contain shell
    syntax, so a ``cd``, an assignment, a pipeline, a quote, a glob or an
    expansion all return ``None``.
    """
    words = _measurement_words(command)
    if not words or words[0] not in _MEASUREMENT_PROGRAMS:
        return None
    short_flags, long_flags = _MEASUREMENT_PROGRAMS[words[0]]
    args = words[1:]
    if words[0] == "find":
        return _find_measurement_operands(args)
    return _flag_measurement_operands(args, short_flags, long_flags)


def _is_outside_measurement(command: str, *, assigned: Path) -> bool:
    """Whether ``command`` is an allowlisted read-only measurement of outside paths.

    Every operand must be a plain absolute path outside the checkout.
    """
    operands = _allowlisted_measurement_operands(command)
    return bool(operands) and all(
        _is_plain_outside_path(operand, assigned) for operand in operands
    )


def _is_plain_inside_path(operand: str, assigned: Path) -> bool:
    """A literal relative path with no ``..``, or an absolute path in the checkout."""
    if ".." in operand.split("/"):
        return False
    if not operand.startswith("/"):
        return True
    try:
        path = Path(operand)
        canonical_checkout = _canonical(assigned)
        resolved = _canonical(path)
        written_inside = any(
            path == checkout or _is_inside(path, checkout)
            for checkout in {assigned, canonical_checkout}
        )
        return written_inside and (
            resolved == canonical_checkout or _is_inside(resolved, canonical_checkout)
        )
    except (OSError, RuntimeError, ValueError):
        return False


def _is_inside_measurement(command: str, *, assigned: Path) -> bool:
    """Whether a measurement entry provably measures only the checkout.

    The mirror of :func:`_is_outside_measurement`: the same allowlist
    shape, with every operand a plain path inside the checkout (or none,
    which measures the confined working directory).  A measurement entry
    that is neither is refused and re-asked (#2052), so a relative path
    leaving the checkout (``../scratch``), a glob, or an operand the shell
    would expand can never be kept as an in-checkout entry.
    """
    operands = _allowlisted_measurement_operands(command)
    return operands is not None and all(
        _is_plain_inside_path(operand, assigned) for operand in operands
    )


def _tests_only_outside(log: "_PathLog") -> bool:
    """Whether a validated command names outside paths and tests nothing else."""
    return (
        bool(log)
        and log.outside_target
        and not log.inside_target
        and not log.ambiguous_target
    )


def _command_path_violations(
    argv: Sequence[str] | str,
    *,
    assigned_workdir: Path,
    forwarded_scratch_suffix: int = 0,
) -> "_PathLog | None":
    """Out-of-checkout paths in ``argv``, or ``None`` when unvalidatable.

    ``forwarded_scratch_suffix`` comes only from
    :func:`_verified_forwarded_scratch_suffix` for a frozen package-script argv.
    """
    command = argv if isinstance(argv, str) else shlex.join(str(item) for item in argv)
    if not command.strip():
        return None
    violations = _PathLog()
    try:
        _validate_single_command(
            command,
            assigned=_canonical(assigned_workdir),
            origin="structured",
            path_violations=violations,
            forwarded_scratch_suffix=forwarded_scratch_suffix,
        )
    except AgentLoopError:
        return None
    return violations


def validate_test_observation_citations_within_workdir(
    citations: Sequence[object] | None,
    *,
    assigned_workdir: Path,
    dependency_hint: str | None = None,
) -> None:
    """Apply the same checkout guard to structured receipt citations."""
    if not citations:
        return
    commands = tuple(
        str(getattr(citation, "command", ""))
        for citation in citations
    )
    try:
        validate_test_commands_within_workdir(
            commands, assigned_workdir=assigned_workdir, dependency_hint=dependency_hint
        )
    except AgentLoopError as exc:
        raise ReportWorkdirRefusal(
            "Receipt citations must be admissible checkout evidence; only generic "
            "scratch inputs on commands other than an npm-forwarded script option remain "
            "display-only and grant no receipt authority. Supply admissible replacement "
            "evidence without hiding failing observations. " + str(exc)
        ) from exc


def extract_reported_tests_from_response(text: str) -> tuple[str, ...]:
    """Return the coder's public test-report lines, avoiding quoted issue context."""
    lines = text.splitlines()
    reports: list[str] = []
    for index, line in enumerate(lines):
        match = TEST_SECTION_RE.match(line)
        if not match:
            continue
        body = match.group("body").strip()
        if body:
            reports.append(body)
            continue
        continuation: list[str] = []
        for next_line in lines[index + 1 :]:
            stripped = next_line.strip()
            if not stripped:
                if continuation:
                    break
                continue
            if stripped.startswith("<!-- AGENT_") or stripped.startswith("-- "):
                break
            if re.match(r"^#{1,6}\s+", stripped):
                break
            continuation.append(stripped.removeprefix("- ").strip())
        if continuation:
            reports.extend(continuation)
    return tuple(reports)


def validate_response_tests_within_workdir(
    text: str, *, assigned_workdir: Path, dependency_hint: str | None = None
) -> None:
    validate_test_commands_within_workdir(
        extract_reported_tests_from_response(text),
        assigned_workdir=assigned_workdir,
        origin="response",
        dependency_hint=dependency_hint,
    )


def validate_checkout_inspected_evidence(
    claims: Sequence[DiscussEvidenceClaim],
    *,
    assigned_workdir: Path,
) -> None:
    """Reject a ``checkout-inspected`` evidence claim whose ``path:line``
    source does not resolve to a real, in-range line inside the reviewer's
    assigned checkout right now.

    This is structural containment/existence checking only -- it does not
    verify the claimed fact is actually supported by that line's content.
    Claims with any other (or no) verification_basis are left untouched.
    """
    assigned = _canonical(assigned_workdir)
    for claim in claims:
        if claim.verification_basis != "checkout-inspected":
            continue
        # The parser (protocol.py) already guarantees `source` fullmatches
        # `[^\s:][^:]*:\d+`, i.e. a single colon separating a path with no
        # embedded colons from a trailing line number.
        source = claim.source or ""
        path_part, _, line_part = source.rpartition(":")
        if path_part.startswith("/") or path_part.startswith("~"):
            raise AgentLoopError(
                "checkout-inspected evidence claim used an absolute path outside "
                f"the assigned checkout: {source!r} for fact {claim.fact!r}."
            )
        if any(segment == ".." for segment in Path(path_part).parts):
            raise AgentLoopError(
                "checkout-inspected evidence claim used a path traversal segment: "
                f"{source!r} for fact {claim.fact!r}."
            )
        # No real file has anywhere near this many lines; reject before ever
        # calling int() on it. Python 3.11+ raises ValueError (not
        # AgentLoopError) for int()/str() conversions beyond its default
        # 4300-digit limit, and an unbounded `\d+` source is otherwise free
        # to carry an arbitrarily long digit string.
        if len(line_part) > 15:
            raise AgentLoopError(
                "checkout-inspected evidence claim references an implausibly "
                f"large line number: {source!r} for fact {claim.fact!r}."
            )
        resolved = _canonical(assigned / path_part)
        if not _is_inside(resolved, assigned):
            raise AgentLoopError(
                "checkout-inspected evidence claim resolves outside the assigned "
                f"checkout: {source!r} for fact {claim.fact!r}."
            )
        if not resolved.is_file():
            raise AgentLoopError(
                "checkout-inspected evidence claim references a path that is not "
                f"a file in the assigned checkout: {source!r} for fact {claim.fact!r}."
            )
        line_number = int(line_part)
        line_count = 0
        try:
            with resolved.open("rb") as handle:
                for line_count, _ in enumerate(handle, start=1):
                    pass
        except OSError as exc:
            # The already-validated path can still fail to open (deleted or
            # made unreadable between is_file() and open()); translate this
            # the same way as any other unresolvable reference instead of
            # letting an OSError escape past the AgentLoopError/repair
            # contract every other call site of this function relies on.
            raise AgentLoopError(
                "checkout-inspected evidence claim references a path that could "
                f"not be read: {source!r} for fact {claim.fact!r} ({exc})."
            ) from exc
        if not (1 <= line_number <= line_count):
            raise AgentLoopError(
                "checkout-inspected evidence claim references a line number "
                f"outside the file's range: {source!r} for fact {claim.fact!r} "
                f"(file has {line_count} lines)."
            )


def validate_assigned_head_advanced(
    *,
    before_head: str | None,
    after_head: str | None,
    assigned_workdir: Path,
) -> None:
    if not before_head or not after_head:
        return
    if before_head == after_head:
        raise AgentLoopError(
            "Coder reported a PR, but the assigned checkout HEAD did not advance. "
            f"Assigned checkout: {_canonical(assigned_workdir)}; HEAD: {after_head}"
        )
