"""Bounded local test execution policy and advisory runtime memory.

The runtime sidecar is intentionally independent from the markdown repository
profile.  It contains measurements made by agent-loop itself; text narrated by
an agent is never used as a timing sample.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shlex
import signal
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Mapping, Sequence

from .errors import AgentLoopError
from .scratch import make_private_dirs, scratch_root

DEFAULT_TEST_TIMEOUT_SECONDS = 1800
RUNTIME_SCHEMA_VERSION = 1
RUNTIME_SIDECAR_NAME = "test-runtime.json"
RUNTIME_LOCK_NAME = "test-runtime.json.lock"
COMMAND_LANE_LOCK_DIR = "command-lanes"
OVERLAP_REJECTED_EXIT_CODE = 125
OVERLAP_REJECTED_MESSAGE = "agent-loop: identical test command is already running in this invocation lane; wait for it to exit or terminate it explicitly."
MAX_OBSERVATIONS_PER_COHORT = 20
MAX_COHORTS = 200
STALE_AFTER = timedelta(days=30)
LAUNCHER_HEALTH_STALE_AFTER = timedelta(hours=24)
MAX_LAUNCHER_HEALTH_PER_IDENTITY = 8
MAX_LAUNCHER_HEALTH_IDENTITIES = 100
MAX_LAUNCHER_DIAGNOSTIC_CHARS = 240
LAUNCHER_PROBE_TIMEOUT_SECONDS = 5.0
MAX_WRAPPER_PROBE_CANDIDATES = 2
MAX_INNER_PROBE_CANDIDATES = 6
MAX_WRAPPER_PREFLIGHT_IDENTITIES_PER_INVOCATION = 8
MAX_PREFLIGHT_INVOCATION_BUCKETS = 128
PREFLIGHT_INVOCATION_TTL_SECONDS = 3600.0
_HASHED_ENV_VALUE_RE = re.compile(r"<sha256:[0-9a-f]{16}>")
_DIAGNOSTIC_SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|secret|password|token|credential)\s*[:=]\s*[^\s,;]+"
)
_DIAGNOSTIC_ASSIGNMENT_SECRET_RE = re.compile(
    r"(?i)(\b(?:aws[_-](?:access[_-]?key[_-]?id|secret[_-]?access[_-]?key|session[_-]?token)|"
    r"(?:api[_-]?key|secret|password|passwd|token|credential|authorization|private[_-]?key|dsn))\b\s*=\s*)"
    r"[^\s,;&]+"
)
_DIAGNOSTIC_FIELD_SECRET_RE = re.compile(
    r"(?i)(\b(?:[a-z0-9]+[_-])*?(?:api[_-]?key|secret|password|passwd|token|credential|"
    r"authorization|private[_-]?key|dsn)(?:[_-][a-z0-9]+)*\b\s*[:=]\s*)"
    r"[^\s,;&]+"
)
_DIAGNOSTIC_OPTION_SECRET_RE = re.compile(
    r"(?i)(?<![\w-])(--?[^\s=]*(?:api[-_]?key|token|password|passwd|secret|credential|auth)"
    r"[^\s=]*(?:=|\s+))"
    r"[^\s,;&]+"
)
_DIAGNOSTIC_AUTH_HEADER_RE = re.compile(
    r"(?im)(^|\s)((?:proxy-)?authorization\s*:\s*)(?:bearer|basic|token)\s+[^\s,;&]+"
)
_DIAGNOSTIC_URL_USERINFO_RE = re.compile(
    r"(?i)(\b(?:https?|ssh|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://)[^/@\s]+@"
)

WRAPPER_BOOTSTRAP_STATES = frozenset({"verified", "failed", "unknown"})
INNER_EXEC_STATES = frozenset({"not-attempted", "started", "failed"})
SUITE_START_STATES = frozenset({"not-started", "verified", "unknown"})
# Issue #1661: why a launched run's suite start stayed ``unknown``.  Diagnostic
# only: no admission, citability or disqualifier decision ever reads it.
SUITE_START_REASON_UNRECOGNIZED = "unrecognized-launcher"
SUITE_START_REASON_PROBE_UNAVAILABLE = "probe-unavailable"
SUITE_START_REASONS = frozenset(
    {SUITE_START_REASON_UNRECOGNIZED, SUITE_START_REASON_PROBE_UNAVAILABLE}
)
UNRECOGNIZED_INNER_LAUNCHER_DIAGNOSTIC = "unrecognized inner launcher"
LAUNCHER_HEALTH_PROVENANCES = frozenset(
    {"wrapper-probe", "parent-runner", "broker-parent", "agent-reported"}
)


@dataclass(frozen=True)
class LauncherProbeResult:
    """Bounded result of a wrapper or recognized inner-launcher probe."""

    candidate: tuple[str, ...]
    state: str
    diagnostic: str = ""
    identity: str = ""
    # Argv the real target must be spawned with for the probe result to hold.
    # Empty means ``candidate`` itself.  A normalized ``env`` prefix is bound
    # here to the authenticated system ``env`` path so a mutable spelling
    # (bare ``env`` on PATH, a symlink) cannot be swapped after the probe.
    launch_argv: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.state not in WRAPPER_BOOTSTRAP_STATES:
            raise ValueError(f"unknown launcher probe state: {self.state}")


@dataclass(frozen=True)
class LaunchState:
    """Independent wrapper, exec, and suite-boundary state."""

    wrapper_bootstrap: str = "unknown"
    inner_exec: str = "not-attempted"
    suite_start: str = "not-started"
    diagnostic: str = ""
    provenance: str = "parent-runner"

    def __post_init__(self) -> None:
        if self.wrapper_bootstrap not in WRAPPER_BOOTSTRAP_STATES:
            raise ValueError(f"unknown wrapper bootstrap state: {self.wrapper_bootstrap}")
        if self.inner_exec not in INNER_EXEC_STATES:
            raise ValueError(f"unknown inner exec state: {self.inner_exec}")
        if self.suite_start not in SUITE_START_STATES:
            raise ValueError(f"unknown suite start state: {self.suite_start}")


def suite_start_reason_for_probe(probe: "LauncherProbeResult") -> str | None:
    """The closed-set reason an ``unknown`` probe leaves a launched suite start unverified."""
    if probe.state != "unknown":
        return None
    if probe.diagnostic == UNRECOGNIZED_INNER_LAUNCHER_DIAGNOSTIC:
        return SUITE_START_REASON_UNRECOGNIZED
    return SUITE_START_REASON_PROBE_UNAVAILABLE


def coerce_suite_start_reason(value: object, suite_start: object) -> str | None:
    """Decode a persisted reason fail-closed: only a closed-set value beside ``unknown``."""
    if suite_start == "unknown" and isinstance(value, str) and value in SUITE_START_REASONS:
        return value
    return None


class TestRuntimeConfigurationError(AgentLoopError):
    """A wrapper policy was malformed or exceeded its inherited ceiling."""


def command_lane_key(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    identity: str | None = None,
) -> str:
    """The exact key of the command lane ``argv`` would take in ``cwd``."""
    values = env if env is not None else os.environ
    invocation_id = values.get("AGENT_LOOP_INVOCATION_ID", "standalone")
    # ``identity`` replaces only the normalized-argv component; cwd and
    # the invocation stay in the key exactly as before.
    normalized = identity if identity is not None else normalize_test_command(argv, cwd=cwd)
    return f"{cwd.resolve()}\0{normalized}\0{invocation_id}"


class CommandLaneLock:
    """Non-inherited advisory lock for one canonical test command lane."""

    def __init__(self, handle, path: Path, key: str):
        self.handle = handle
        self.path = path
        self.key = key

    @classmethod
    def acquire(
        cls,
        argv: Sequence[str],
        *,
        cwd: Path,
        env: Mapping[str, str] | None = None,
        identity: str | None = None,
    ) -> "CommandLaneLock | None":
        values = env if env is not None else os.environ
        key = command_lane_key(argv, cwd=cwd, env=env, identity=identity)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        root = Path(values.get("XDG_RUNTIME_DIR", "")) / "agent-loop" / COMMAND_LANE_LOCK_DIR
        if str(root) == f"agent-loop/{COMMAND_LANE_LOCK_DIR}":
            root = scratch_root() / COMMAND_LANE_LOCK_DIR
        try:
            make_private_dirs(root)
            path = root / f"{digest}.lock"
            handle = path.open("a+")
            if os.name == "nt":
                import msvcrt
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError:
                    handle.close()
                    return None
            else:
                import fcntl
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    return None
            # The descriptor is intentionally not inherited by subprocesses.
            os.set_inheritable(handle.fileno(), False)
            return cls(handle, path, key)
        except OSError:
            # A lock failure is not permission to run two potentially expensive
            # copies.  Treat unavailable lock storage as a rejected lane.
            return None

    def close(self) -> None:
        if self.handle.closed:
            return
        try:
            if os.name == "nt":
                import msvcrt
                self.handle.seek(0)
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self.handle.close()

    def __enter__(self) -> "CommandLaneLock":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()


def acquire_command_lane(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
    identity: str | None = None,
) -> CommandLaneLock | None:
    return CommandLaneLock.acquire(argv, cwd=cwd, env=env, identity=identity)


@dataclass(frozen=True)
class ManagedTestInvocation:
    """A validated absolute ``agent-loop run-tests`` invocation."""

    inner_argv: tuple[str, ...]
    timeout_seconds: float | None = None
    memory_dir: Path | None = None
    prefix_argv: tuple[str, ...] = ()
    test_workers: int | None = None
    test_worker_memory: int | None = None
    test_worker_enforcement: str | None = None
    # Only set when the caller opted in with ``allow_fixture_option`` (#2236).
    fixture: str | None = None


_MANAGED_RUN_TESTS_OPTIONS = frozenset(
    {
        "--timeout-seconds",
        "--memory-dir",
        "--test-workers",
        "--test-worker-memory",
        "--test-worker-enforcement",
    }
)


@dataclass(frozen=True)
class ManagedWrapperTraversal:
    """The wrapper traversal result shared by managed and report parsing."""

    recognized_prefix: bool
    program_positions: set[int]
    effective_head_index: int | None


@dataclass(frozen=True)
class RuntimeRecommendation:
    command: str
    fingerprint: str
    successful_samples: int
    median_seconds: float | None
    p95_seconds: float | None
    latest_success_seconds: float | None
    unresolved_timeout_seconds: float | None
    recommended_timeout_seconds: int
    confidence: str
    freshness: str
    ceiling_insufficient: bool = False


def _finite_positive(value: object, *, name: str) -> float:
    if isinstance(value, bool):
        raise TestRuntimeConfigurationError(f"{name} must be a positive finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TestRuntimeConfigurationError(f"{name} must be a positive finite number.") from exc
    if not math.isfinite(number) or number <= 0:
        raise TestRuntimeConfigurationError(f"{name} must be a positive finite number.")
    return number


def validate_timeout_ceiling(value: object, *, name: str = "timeout ceiling") -> int:
    """Validate a finite, positive integral policy value."""
    number = _finite_positive(value, name=name)
    if not number.is_integer():
        raise TestRuntimeConfigurationError(f"{name} must be a positive integer number of seconds.")
    return int(number)


def resolve_timeout_seconds(
    requested: object | None,
    *,
    policy_ceiling: object | None = None,
    default: int = DEFAULT_TEST_TIMEOUT_SECONDS,
) -> int | float:
    """Resolve one invocation's watchdog before a child process is spawned."""
    ceiling = (
        validate_timeout_ceiling(policy_ceiling, name="AGENT_LOOP_CODER_TEST_TIMEOUT_CEILING_SECONDS")
        if policy_ceiling is not None
        else validate_timeout_ceiling(default, name="default timeout ceiling")
    )
    if requested is None:
        return ceiling
    chosen = _finite_positive(requested, name="--timeout-seconds")
    if chosen > ceiling:
        raise TestRuntimeConfigurationError(
            f"--timeout-seconds ({chosen}) cannot exceed the configured test timeout ceiling ({ceiling})."
        )
    return int(chosen) if chosen.is_integer() else chosen


def inherited_timeout_ceiling(env: Mapping[str, str] | None = None) -> int:
    values = env if env is not None else os.environ
    raw = values.get("AGENT_LOOP_CODER_TEST_TIMEOUT_CEILING_SECONDS")
    if raw is None:
        return DEFAULT_TEST_TIMEOUT_SECONDS
    return validate_timeout_ceiling(raw, name="AGENT_LOOP_CODER_TEST_TIMEOUT_CEILING_SECONDS")


def _is_absolute_executable(token: str) -> bool:
    return bool(token) and Path(token).is_absolute()


def _is_bare_command_name(token: str) -> bool:
    """A PATH-resolved launcher spelling that cannot name a location.

    Only separator-free command names qualify.  A path-shaped spelling such as
    ``../agent-loop`` can point outside a checkout, so it never gains the
    report-side exemption.
    """
    return (
        bool(token)
        and not token.startswith("-")
        and "/" not in token
        and os.sep not in token
        and (os.altsep is None or os.altsep not in token)
        and token not in {".", ".."}
    )


def _is_recognized_launcher(token: str, *, allow_command_name_launcher: bool) -> bool:
    if _is_absolute_executable(token):
        return True
    return allow_command_name_launcher and _is_bare_command_name(token)


def parse_managed_test_invocation(
    argv: Sequence[str],
    *,
    allow_command_name_launcher: bool = False,
    allow_fixture_option: bool = False,
) -> ManagedTestInvocation | None:
    """Parse the exact wrapper contract, returning ``None`` for a bare command.

    A recognized-looking wrapper with malformed options raises a configuration
    error.  Consumers that inspect untrusted response text can catch that error
    and fail closed to the original command.

    The launcher must be an absolute executable by default.  Report-side
    consumers that interpret agent-reported command text pass
    ``allow_command_name_launcher=True`` so a separator-free PATH command name
    (``agent-loop run-tests ...`` or ``python3 -m coding_review_agent_loop.cli
    run-tests ...``) is recognized on the same terms.

    ``--fixture`` is rejected unless ``allow_fixture_option=True`` (#2236).
    Only the workdir guard opts in: it checks the fixture path itself and then
    validates the inner command as its own clause.  Projections that would
    drop the fixture (comment rendering, evidence, broker argv) keep failing
    closed.
    """
    tokens = tuple(str(item) for item in argv)
    prefix_len = 0
    allowed_options = (
        _MANAGED_RUN_TESTS_OPTIONS | {"--fixture"}
        if allow_fixture_option
        else _MANAGED_RUN_TESTS_OPTIONS
    )
    if (
        len(tokens) >= 2
        and _is_recognized_launcher(
            tokens[0], allow_command_name_launcher=allow_command_name_launcher
        )
        and (Path(tokens[0]).name == "agent-loop" or (
            allow_command_name_launcher
            and tokens[0] in {"$AGENT_LOOP_EXECUTABLE", "${AGENT_LOOP_EXECUTABLE}", "${AGENT_LOOP_EXECUTABLE:-agent-loop}"}
        ))
    ):
        if tokens[1] != "run-tests":
            return None
        prefix_len = 2
    elif (
        len(tokens) >= 4
        and _is_recognized_launcher(
            tokens[0], allow_command_name_launcher=allow_command_name_launcher
        )
        and tokens[1] == "-m"
        and tokens[2] == "coding_review_agent_loop.cli"
        and tokens[3] == "run-tests"
    ):
        prefix_len = 4
    else:
        return None

    timeout: float | None = None
    memory_dir: Path | None = None
    test_workers: int | None = None
    test_worker_memory: int | None = None
    test_worker_enforcement: str | None = None
    fixture: str | None = None
    seen: set[str] = set()
    index = prefix_len
    delimiter = False
    while index < len(tokens):
        token = tokens[index]
        if token == "--":
            delimiter = True
            index += 1
            break
        if not token.startswith("-"):
            raise TestRuntimeConfigurationError(
                "managed run-tests options must end with `--` before the inner command."
            )
        name, equals, value = token.partition("=")
        if name not in allowed_options or name in seen:
            raise TestRuntimeConfigurationError(f"unknown or duplicate run-tests option: {token}")
        seen.add(name)
        if not equals:
            if index + 1 >= len(tokens) or tokens[index + 1] == "--":
                raise TestRuntimeConfigurationError(f"{name} requires a value.")
            value = tokens[index + 1]
            index += 1
        if name == "--timeout-seconds":
            timeout = _finite_positive(value, name="--timeout-seconds")
        elif name in {"--test-workers", "--test-worker-memory", "--test-worker-enforcement"}:
            from .test_workers import (
                WorkerBudgetError,
                parse_enforcement,
                parse_worker_count,
                parse_worker_memory,
            )

            try:
                if name == "--test-workers":
                    test_workers = parse_worker_count(value)
                elif name == "--test-worker-memory":
                    test_worker_memory = parse_worker_memory(value)
                else:
                    test_worker_enforcement = parse_enforcement(value)
            except WorkerBudgetError as exc:
                raise TestRuntimeConfigurationError(str(exc)) from exc
        elif name == "--fixture":
            if not value or value.startswith("-"):
                raise TestRuntimeConfigurationError("--fixture requires a path value.")
            fixture = value
        else:
            if not value or value.startswith("-"):
                raise TestRuntimeConfigurationError("--memory-dir requires a path value.")
            memory_dir = Path(value)
        index += 1
    if not delimiter or index >= len(tokens):
        raise TestRuntimeConfigurationError(
            "managed run-tests requires `--` followed by a non-empty inner command."
        )
    return ManagedTestInvocation(
        tokens[index:], timeout, memory_dir, tokens[:prefix_len],
        test_workers, test_worker_memory, test_worker_enforcement,
        fixture,
    )


_MANAGED_EXECUTION_PREFIX_VALUE_OPTIONS = {
    "env": {"-u", "--unset"},
    "timeout": {"-k", "--kill-after", "-s", "--signal"},
    "nice": {"-n", "--adjustment"},
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
}
_MANAGED_EXECUTION_PREFIX_FLAG_OPTIONS = {
    "env": {"-i", "--ignore-environment"},
    "timeout": {"--foreground", "--preserve-status", "-v", "--verbose"},
    "nice": set(),
    "stdbuf": set(),
    "nohup": set(),
    "time": {"-p"},
    "command": {"-p"},
}
_MANAGED_EXECUTION_PREFIXES = frozenset(_MANAGED_EXECUTION_PREFIX_FLAG_OPTIONS)
_MANAGED_EXECUTION_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_MANAGED_TIMEOUT_DURATION_RE = re.compile(
    r"(?P<number>[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?P<suffix>[smhd])?$",
    re.ASCII,
)
_MANAGED_NICE_ADJUSTMENT_RE = re.compile(r"[+-]?[0-9]+$", re.ASCII)
_MANAGED_STDBUF_SIZE_RE = re.compile(
    r"\+?(?P<size>[0-9]+)(?P<suffix>[KMGTPE](?:i?B)?|k)?$", re.ASCII,
)
_MANAGED_TIMEOUT_SUFFIX_MULTIPLIERS = {None: 1, "s": 1, "m": 60, "h": 3600, "d": 86400}
_MANAGED_STDBUF_SUFFIX_POWERS = {
    None: 0,
    "k": 1,
    "K": 1,
    "KB": 1,
    "KiB": 1,
    "M": 2,
    "MB": 2,
    "MiB": 2,
    "G": 3,
    "GB": 3,
    "GiB": 3,
    "T": 4,
    "TB": 4,
    "TiB": 4,
    "P": 5,
    "PB": 5,
    "PiB": 5,
    "E": 6,
    "EB": 6,
    "EiB": 6,
}
_MANAGED_SIGNAL_NAMES = frozenset(
    name.removeprefix("SIG")
    for name, value in vars(signal).items()
    if re.fullmatch(r"SIG[A-Z0-9]+", name) and isinstance(value, int)
)
_MANAGED_MAX_NICE_ADJUSTMENT = (1 << 31) - 1
_MANAGED_MIN_NICE_ADJUSTMENT = -(1 << 31)
_MANAGED_MAX_TIMEOUT_SECONDS = (1 << 63) - 1
_MANAGED_MAX_STDBUF_SIZE = (1 << 64) - 1


def _managed_prefix_path_like(token: str) -> bool:
    return (
        "/" in token
        or "\\" in token
        or token.startswith("~")
        or token.startswith("$HOME/")
    )


def _managed_prefix_timeout_duration(value: str) -> bool:
    match = _MANAGED_TIMEOUT_DURATION_RE.fullmatch(value)
    if match is None or len(match.group("number")) > 64:
        return False
    try:
        with localcontext() as context:
            context.prec = 96
            seconds = Decimal(match.group("number")) * _MANAGED_TIMEOUT_SUFFIX_MULTIPLIERS[
                match.group("suffix")
            ]
    except InvalidOperation:
        return False
    return seconds.is_finite() and seconds <= _MANAGED_MAX_TIMEOUT_SECONDS


def _managed_prefix_stdbuf_size(value: str) -> bool:
    match = _MANAGED_STDBUF_SIZE_RE.fullmatch(value)
    if match is None or len(match.group("size")) > 20:
        return False
    size = int(match.group("size"))
    multiplier = 1024 ** _MANAGED_STDBUF_SUFFIX_POWERS[match.group("suffix")]
    return size <= _MANAGED_MAX_STDBUF_SIZE // multiplier


def _managed_prefix_option_value_valid(wrapper: str, option: str, value: str) -> bool:
    if not value:
        return False
    if wrapper == "env":
        return "=" not in value
    if wrapper == "nice":
        if not _MANAGED_NICE_ADJUSTMENT_RE.fullmatch(value) or len(value.lstrip("+-")) > 10:
            return False
        adjustment = int(value)
        return _MANAGED_MIN_NICE_ADJUSTMENT <= adjustment <= _MANAGED_MAX_NICE_ADJUSTMENT
    if wrapper == "timeout":
        if option in {"-k", "--kill-after"}:
            return _managed_prefix_timeout_duration(value)
        if option in {"-s", "--signal"}:
            if re.fullmatch(r"[0-9]+", value, re.ASCII):
                if len(value) > 3:
                    return False
                return int(value) == 0 or int(value) in signal.valid_signals()
            return value.upper().removeprefix("SIG") in _MANAGED_SIGNAL_NAMES
    if wrapper == "stdbuf":
        if value == "L":
            return option not in {"-i", "--input"}
        return _managed_prefix_stdbuf_size(value)
    return False


def _consume_managed_execution_prefix_options(
    tokens: Sequence[str], start: int, wrapper: str,
) -> int | None:
    value_options = _MANAGED_EXECUTION_PREFIX_VALUE_OPTIONS.get(wrapper, set())
    flag_options = _MANAGED_EXECUTION_PREFIX_FLAG_OPTIONS[wrapper]
    index = start
    while index < len(tokens):
        token = tokens[index]
        if token == "--":
            return index + 1
        if not token.startswith("-") or _managed_prefix_path_like(token):
            return index
        option, equals, option_value = token.partition("=")
        if option in value_options:
            if equals:
                if not option.startswith("--") or not _managed_prefix_option_value_valid(
                    wrapper, option, option_value
                ):
                    return None
                index += 1
                continue
            if option.startswith("-") and not option.startswith("--") and len(token) > len(option):
                if not _managed_prefix_option_value_valid(wrapper, option, token[len(option):]):
                    return None
                index += 1
                continue
            if index + 1 >= len(tokens) or not _managed_prefix_option_value_valid(
                wrapper, option, tokens[index + 1]
            ):
                return None
            index += 2
            continue
        if token.startswith("-") and not token.startswith("--"):
            attached_option = next(
                (
                    known
                    for known in value_options
                    if token.startswith(known) and len(token) > len(known)
                ),
                None,
            )
            if attached_option is not None:
                if not _managed_prefix_option_value_valid(
                    wrapper, attached_option, token[len(attached_option):]
                ):
                    return None
                index += 1
                continue
        if token not in flag_options:
            return None
        index += 1
    return index


def managed_wrapper_traversal(tokens: Sequence[str]) -> ManagedWrapperTraversal:
    """Traverse supported execution prefixes before a managed test command."""
    positions: set[int] = set()
    index = 0
    recognized_prefix = False
    assignments_allowed = True
    while index < len(tokens):
        if _MANAGED_EXECUTION_ASSIGNMENT_RE.match(tokens[index]) and assignments_allowed:
            index += 1
            continue
        wrapper = tokens[index].rsplit("/", 1)[-1]
        if wrapper not in _MANAGED_EXECUTION_PREFIXES:
            positions.add(index)
            return ManagedWrapperTraversal(recognized_prefix, positions, index)
        recognized_prefix = True
        positions.add(index)
        next_index = _consume_managed_execution_prefix_options(tokens, index + 1, wrapper)
        if next_index is None:
            return ManagedWrapperTraversal(True, positions, None)
        if wrapper == "timeout":
            if next_index >= len(tokens) or not _managed_prefix_timeout_duration(tokens[next_index]):
                return ManagedWrapperTraversal(True, positions, None)
            next_index += 1
        if next_index >= len(tokens):
            return ManagedWrapperTraversal(True, positions, None)
        index = next_index
        assignments_allowed = wrapper == "env"
    return ManagedWrapperTraversal(recognized_prefix, positions, None)


def parse_managed_test_command(
    argv: Sequence[str],
    *,
    allow_command_name_launcher: bool = False,
    allow_fixture_option: bool = False,
) -> ManagedTestInvocation | None:
    """Parse a managed wrapper after supported shell execution prefixes.

    Prefix recognition is deliberately conservative.  Once a prefix is seen,
    its options must be valid before the canonical managed invocation parser is
    applied to the remaining launcher and its options.
    """
    tokens = tuple(str(item) for item in argv)
    prefix_head = managed_wrapper_traversal(tokens).effective_head_index
    if prefix_head is None:
        return None
    return parse_managed_test_invocation(
        tokens[prefix_head:],
        allow_command_name_launcher=allow_command_name_launcher,
        allow_fixture_option=allow_fixture_option,
    )


def managed_test_wrapper_inner_command(command: str) -> str | None:
    """Project an exact report-side wrapper to broker argv, or fail closed."""
    try:
        parsed = parse_managed_test_command(
            shlex.split(command), allow_command_name_launcher=True
        )
    except (ValueError, TestRuntimeConfigurationError):
        return None
    return shlex.join(parsed.inner_argv) if parsed is not None else None


_RERUN_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def parse_rerun_citation(command: object) -> str | None:
    """Return the target receipt of an exact ``run-tests --rerun`` citation (#1999).

    Accepts only the pinned wrapper or ``agent-loop`` spelling, then
    ``run-tests``, the allowed run-tests options and exactly one ``--rerun
    <safe-id>``, with no inner command.  Anything else is ``None``.
    """
    if not isinstance(command, str):
        return None
    try:
        tokens = tuple(shlex.split(command))
    except ValueError:
        return None
    if len(tokens) >= 2 and tokens[1] == "run-tests" and (
        Path(tokens[0]).name == "agent-loop"
        and _is_recognized_launcher(tokens[0], allow_command_name_launcher=True)
        or tokens[0] in {"$AGENT_LOOP_EXECUTABLE", "${AGENT_LOOP_EXECUTABLE}", "${AGENT_LOOP_EXECUTABLE:-agent-loop}"}
    ):
        index = 2
    elif (
        len(tokens) >= 4
        and _is_recognized_launcher(tokens[0], allow_command_name_launcher=True)
        and tokens[1:4] == ("-m", "coding_review_agent_loop.cli", "run-tests")
    ):
        index = 4
    else:
        return None
    target: str | None = None
    seen: set[str] = set()
    while index < len(tokens):
        name, equals, value = tokens[index].partition("=")
        if name not in _MANAGED_RUN_TESTS_OPTIONS | {"--rerun"} or name in seen:
            return None
        seen.add(name)
        if not equals:
            if index + 1 >= len(tokens):
                return None
            value = tokens[index + 1]
            index += 1
        if not value or value.startswith("-"):
            return None
        if name == "--rerun":
            if not _RERUN_ID_RE.fullmatch(value):
                return None
            target = value
        index += 1
    return target


def _pinned_launcher_prefix() -> tuple[str, ...] | None:
    """The import-pinned running-install launcher prefix (#1632), or None."""
    from .agent_executable import agent_loop_launcher

    launcher = agent_loop_launcher()
    if launcher is None or not os.access(launcher, os.X_OK):
        return None
    return (str(launcher), "run-tests")


def resolve_wrapper_prefix() -> tuple[str, ...] | None:
    """Return the running install's pinned wrapper prefix for a coder prompt.

    Neither an ambient-PATH ``agent-loop`` (possibly another install) nor an
    unpinned ``sys.executable -m`` spelling (which a coder's ``PYTHONPATH`` or
    checkout could shadow) is ever returned (#1632).
    """
    return _pinned_launcher_prefix()


def render_test_wrapper(
    command: Sequence[str],
    *,
    timeout_seconds: int | None = None,
    memory_dir: Path | None = None,
    prefix: Sequence[str] | None = None,
) -> str:
    chosen_prefix = tuple(prefix) if prefix is not None else resolve_wrapper_prefix()
    if chosen_prefix is None:
        return shlex.join(str(item) for item in command)
    options: list[str] = []
    if timeout_seconds is not None:
        options += ["--timeout-seconds", str(timeout_seconds)]
    if memory_dir is not None:
        options += ["--memory-dir", str(memory_dir)]
    return shlex.join((*chosen_prefix, *options, "--", *(str(item) for item in command)))


def _relative_or_basename(value: str, cwd: Path) -> str:
    path = Path(value).expanduser()
    if path.is_absolute():
        try:
            return path.resolve(strict=False).relative_to(cwd.resolve()).as_posix()
        except ValueError:
            return path.name or "<external-path>"
    return value


def _inner_command(argv: Sequence[str]) -> tuple[str, ...]:
    try:
        parsed = parse_managed_test_invocation(argv)
    except TestRuntimeConfigurationError:
        parsed = None
    return parsed.inner_argv if parsed is not None else tuple(str(item) for item in argv)


def normalize_test_command(argv: Sequence[str], *, cwd: Path | None = None) -> str:
    """Canonicalize wrapper spellings while retaining meaningful inner argv."""
    base = (cwd or Path.cwd()).resolve()
    parsed: ManagedTestInvocation | None
    try:
        parsed = parse_managed_test_invocation(argv)
    except TestRuntimeConfigurationError:
        parsed = None
    inner = parsed.inner_argv if parsed is not None else tuple(str(a) for a in argv)
    normalized: list[str] = []
    for index, value in enumerate(inner):
        if "=" in value and value.split("=", 1)[0].replace("_", "").isalnum():
            key, _sep, raw = value.partition("=")
            if _HASHED_ENV_VALUE_RE.fullmatch(raw):
                normalized.append(value)
            else:
                normalized.append(f"{key}=<sha256:{hashlib.sha256(raw.encode()).hexdigest()[:16]}>")
        elif index == 0 or value.startswith("/") or value.startswith("~"):
            normalized.append(_relative_or_basename(value, base))
        else:
            normalized.append(value)
    return shlex.join(normalized)


def _safe_rel(path: Path, cwd: Path) -> str | None:
    try:
        return path.resolve(strict=False).relative_to(cwd.resolve()).as_posix()
    except ValueError:
        return None


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(64 * 1024), b""):
                digest.update(chunk)
    except (OSError, UnicodeError):
        return "unreadable"
    return digest.hexdigest()


def build_input_manifest(argv: Sequence[str], cwd: Path) -> dict[str, str]:
    """Hash cheap, command-relevant checkout inputs without inventory commands."""
    root = cwd.resolve()
    argv = _inner_command(argv)
    names = {
        "pyproject.toml", "pytest.ini", "tox.ini", "setup.cfg", "package.json",
        "package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock",
        "Pipfile.lock", "Gemfile.lock", "Cargo.lock", "go.sum", "playwright.config.ts",
        "playwright.config.js", "playwright.config.mjs",
    }
    paths: set[Path] = {root / name for name in names}
    # Explicit target files and directories influence fixtures/configuration.
    for raw in argv:
        candidate_text = (
            raw.split("=", 1)[1]
            if "=" in raw and raw.split("=", 1)[0].startswith("-")
            else raw
        )
        if raw.startswith("-") and "=" not in raw:
            continue
        candidate_path = Path(candidate_text)
        candidate = (
            (root / candidate_text).resolve(strict=False)
            if not candidate_path.is_absolute()
            else candidate_path
        )
        if candidate.is_file():
            paths.add(candidate)
        elif candidate.is_dir():
            for name in ("conftest.py", "pytest.ini", "playwright.config.ts", "playwright.config.js"):
                paths.add(candidate / name)
        parent = candidate if candidate.is_dir() else candidate.parent
        for ancestor in (parent, *parent.parents):
            fixture = ancestor / "conftest.py"
            if fixture == root.parent / "conftest.py":
                break
            paths.add(fixture)
            if ancestor == root:
                break
    manifest: dict[str, str] = {}
    for path in sorted(paths):
        relative = _safe_rel(path, root)
        if relative is None or not path.is_file():
            continue
        manifest[relative] = _hash_file(path)
    return manifest


def _resolve_executable(argv: Sequence[str], cwd: Path, values: Mapping[str, str]) -> str:
    inner = _inner_command(argv)
    if not inner:
        return ""
    raw = inner[0]
    candidate = Path(raw).expanduser()
    if candidate.is_absolute():
        return str(candidate)
    if raw.startswith((".", "~")) or candidate.parent != Path("."):
        return str((cwd / candidate).resolve(strict=False))
    try:
        resolved = shutil.which(raw, path=values.get("PATH"))
    except TypeError:
        # Test doubles and older Python-compatible shims may only accept the
        # command positional argument.  Fingerprinting must remain best-effort.
        resolved = shutil.which(raw)
    return resolved or raw


def environment_fingerprint(argv: Sequence[str], cwd: Path, *, env: Mapping[str, str] | None = None) -> str:
    values = env if env is not None else os.environ
    executable_path = _resolve_executable(argv, cwd, values)
    try:
        stat = os.stat(executable_path)
        version = f"mtime:{stat.st_mtime_ns}:size:{stat.st_size}"
    except OSError:
        version = "unknown"
    cpu_count = os.cpu_count() or 1
    cpu_bucket = next(
        (bucket for bucket in (1, 2, 4, 8, 16, 32, 64) if cpu_count <= bucket),
        64,
    )
    payload = {
        "runtime": platform.python_version(),
        "platform": platform.system().lower(),
        "release": platform.release(),
        "architecture": platform.machine(),
        "cpu_bucket": cpu_bucket,
        "executable": Path(executable_path).name,
        "version": version,
        "env_assignments": [
            f"{key}=<sha256:{hashlib.sha256(value.encode()).hexdigest()[:16]}>"
            for key, value in sorted(values.items())
            if key in {"PYTHONPATH", "VIRTUAL_ENV", "NODE_PATH", "PATH"}
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
    except ValueError:
        return None


def _collapsed_diagnostic(value: object, *, limit: int = MAX_LAUNCHER_DIAGNOSTIC_CHARS) -> str:
    text = " ".join(str(value or "").split())
    text = _DIAGNOSTIC_ASSIGNMENT_SECRET_RE.sub(r"\1<redacted>", text)
    text = _DIAGNOSTIC_OPTION_SECRET_RE.sub(r"\1<redacted>", text)
    text = _DIAGNOSTIC_AUTH_HEADER_RE.sub(r"\1\2<redacted>", text)
    text = _DIAGNOSTIC_URL_USERINFO_RE.sub(r"\1<userinfo:redacted>@", text)
    text = _DIAGNOSTIC_FIELD_SECRET_RE.sub(r"\1<redacted>", text)
    text = _DIAGNOSTIC_SECRET_RE.sub(r"\1=<redacted>", text)
    return text[:limit]


def checkout_identity(cwd: Path) -> str:
    """Hash the canonical assigned checkout without retaining its raw path."""
    canonical = str(cwd.resolve(strict=False))
    return hashlib.sha256(canonical.encode("utf-8", errors="replace")).hexdigest()


def _repository_slug(cwd: Path, repository: str | None = None) -> str:
    if repository and re.fullmatch(r"[^/\s]+/[^/\s]+", repository):
        return repository
    try:
        from .secure_git import local_command

        command, git_env, pass_fds = local_command(("config", "--local", "--no-includes", "--get", "remote.origin.url"), checkout=cwd)
        remote = subprocess.run(
            command,
            cwd=cwd,
            env=git_env,
            pass_fds=pass_fds,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        remote = ""
    match = re.search(r"(?:github\.com[:/])([^/]+/[^/]+?)(?:\.git)?$", remote)
    return match.group(1) if match else "unknown/unknown"


def launcher_environment_fingerprint(
    cwd: Path, *, environment: Mapping[str, str] | None = None
) -> str:
    """Fingerprint only stable runtime identity inputs, never raw environment values."""
    values = environment if environment is not None else os.environ
    payload = {
        "runtime": platform.python_version(),
        "platform": platform.system().lower(),
        "release": platform.release(),
        "architecture": platform.machine(),
        "virtual_env": hashlib.sha256(
            values.get("VIRTUAL_ENV", "").encode("utf-8", errors="replace")
        ).hexdigest(),
        "path": hashlib.sha256(
            values.get("PATH", "").encode("utf-8", errors="replace")
        ).hexdigest(),
        "checkout": checkout_identity(cwd),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _stat_identity(path: Path) -> dict[str, object]:
    try:
        stat = path.stat()
    except OSError:
        return {"path": str(path.resolve(strict=False)), "missing": True}
    return {
        "path": str(path.resolve(strict=False)),
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
        "mode": stat.st_mode & 0o111,
    }


def _lexical_stat_identity(path: Path) -> dict[str, object]:
    """Stat the directory entry itself so a symlink retarget is observable."""
    lexical = _lexical_absolute(path)
    try:
        stat = lexical.lstat()
    except OSError:
        return {"path": str(lexical), "missing": True}
    return {
        "path": str(lexical),
        "mtime_ns": stat.st_mtime_ns,
        "size": stat.st_size,
        "mode": stat.st_mode & 0o111,
        "symlink": lexical.is_symlink(),
    }


def _shebang_interpreter(path: Path) -> str | None:
    try:
        # Native interpreters can be large binaries. Identity checks need only
        # the script header, not a decode and split of the entire executable.
        with path.open(encoding="utf-8", errors="replace") as handle:
            if handle.read(2) != "#!":
                return None
            first = ("#!" + handle.readline()).splitlines()[0]
    except (OSError, IndexError):
        return None
    if not first.startswith("#!"):
        return None
    try:
        parts = shlex.split(first[2:].strip())
    except ValueError:
        return None
    if not parts:
        return None
    if Path(parts[0]).name == "env" and len(parts) > 1:
        if "-S" in parts:
            index = parts.index("-S") + 1
            return parts[index] if index < len(parts) else None
        return parts[1].split("=", 1)[-1] if "=" in parts[1] else parts[1]
    return parts[0]


def _resolve_candidate_path(
    token: str, *, cwd: Path, environment: Mapping[str, str]
) -> Path:
    candidate = Path(token).expanduser()
    if candidate.is_absolute():
        return candidate.resolve(strict=False)
    if token.startswith((".", "~")) or candidate.parent != Path("."):
        return (cwd / candidate).resolve(strict=False)
    try:
        resolved = shutil.which(token, path=environment.get("PATH"))
    except TypeError:
        resolved = shutil.which(token)
    return Path(resolved).resolve(strict=False) if resolved else candidate


def _lexical_candidate_path(
    token: str, *, cwd: Path, environment: Mapping[str, str]
) -> Path:
    """Resolve a command token without collapsing symlinks.

    A virtualenv's ``bin/python`` is commonly a symlink.  Its lexical path
    identifies the environment that will supply site-packages, while its
    resolved path identifies the base interpreter.  Both identities are
    needed for safe probing and cache invalidation.
    """
    candidate = Path(token).expanduser()
    if candidate.is_absolute():
        return candidate
    if token.startswith((".", "~")) or candidate.parent != Path("."):
        return cwd / candidate
    try:
        resolved = shutil.which(token, path=environment.get("PATH"))
    except TypeError:
        resolved = shutil.which(token)
    return Path(resolved) if resolved else candidate


def _resolve_shebang_path(
    shebang: str | None, *, cwd: Path, environment: Mapping[str, str]
) -> Path | None:
    if not shebang:
        return None
    return _resolve_candidate_path(shebang, cwd=cwd, environment=environment)


def _lexical_absolute(path: Path) -> Path:
    """Return an absolute path while retaining symlink spelling."""
    return Path(os.path.abspath(os.fspath(path)))


_PYTHON_INTERPRETER_NAME_RE = re.compile(
    r"(?i)(?:python(?:[0-9]+(?:\.[0-9]+)*)?|pypy(?:[0-9]+(?:\.[0-9]+)*)?|py)(?:\.exe)?$"
)


def _python_interpreter_path(
    token: str, *, cwd: Path, environment: Mapping[str, str]
) -> Path | None:
    """Resolve a command token only when it has a recognizable Python identity.

    This is deliberately a filesystem-only check.  It never starts the token
    merely to decide whether it is safe to probe.  In particular, an arbitrary
    shell script named ``python`` is not recognized.  The current interpreter
    may be addressed through any symlink that resolves to it; other candidates
    must be conventionally named, executable Python binaries in a
    ``pyvenv.cfg`` environment.  The bounded ``--version`` probe remains
    authoritative for importability.
    """
    lexical = _lexical_absolute(
        _lexical_candidate_path(token, cwd=cwd, environment=environment)
    )
    try:
        resolved = lexical.resolve(strict=False)
        current = Path(sys.executable).resolve(strict=False)
    except OSError:
        return None
    try:
        same_as_current = resolved == current or os.path.samefile(lexical, current)
    except OSError:
        same_as_current = resolved == current
    if same_as_current:
        return lexical
    if not _PYTHON_INTERPRETER_NAME_RE.fullmatch(lexical.name):
        return None
    if not lexical.is_file() or not os.access(lexical, os.X_OK):
        return None
    environment_root = _lexical_absolute(lexical.parent.parent) if lexical.parent.name.lower() in {"bin", "scripts"} else None
    if environment_root is None or not (environment_root / "pyvenv.cfg").is_file():
        return None
    # A file header is not an interpreter identity: any native executable can
    # claim ELF/MZ.  The running interpreter is the only identity available to
    # this process without starting an untrusted candidate.  A copied
    # virtualenv executable is therefore accepted only when it is byte-for-byte
    # identical to that trusted interpreter; symlinks/hardlinks are covered by
    # the samefile check above.  Other native binaries remain unknown and are
    # never spawned by the preflight.
    if not _same_file_contents(lexical, current):
        return None
    return lexical


def _same_file_contents(left: Path, right: Path) -> bool:
    """Compare two executable files without executing either one."""
    try:
        left_stat = left.stat()
        right_stat = right.stat()
    except OSError:
        return False
    if left_stat.st_size != right_stat.st_size:
        return False
    if left_stat.st_dev == right_stat.st_dev and left_stat.st_ino == right_stat.st_ino:
        return True
    try:
        with left.open("rb") as left_stream, right.open("rb") as right_stream:
            while True:
                left_chunk = left_stream.read(1024 * 1024)
                right_chunk = right_stream.read(1024 * 1024)
                if left_chunk != right_chunk:
                    return False
                if not left_chunk:
                    return True
    except OSError:
        return False


def _interpreter_environment_root(
    interpreter: Path, *, environment: Mapping[str, str]
) -> Path | None:
    """Return a likely environment root without inspecting arbitrary paths."""
    lexical = _lexical_absolute(interpreter)
    if lexical.parent.name.lower() in {"bin", "scripts"}:
        return lexical.parent.parent
    if interpreter.resolve(strict=False) == Path(sys.executable).resolve(strict=False):
        return Path(sys.prefix).resolve(strict=False)
    virtual_env = environment.get("VIRTUAL_ENV")
    if virtual_env:
        return _lexical_absolute(Path(virtual_env).expanduser())
    return None


def _pytest_dependency_paths(
    interpreter: Path, *, environment: Mapping[str, str]
) -> tuple[Path, ...]:
    """Enumerate a small, interpreter-scoped set of pytest dependency paths."""
    root = _interpreter_environment_root(interpreter, environment=environment)
    if root is None:
        return ()
    candidates: list[Path] = []
    # The fixed layouts cover POSIX/Windows virtualenvs and the running
    # interpreter's usual prefix.  Do not recursively search an environment.
    for relative in (
        Path("Lib") / "site-packages",
        Path("lib") / "site-packages",
        Path("lib64") / "site-packages",
    ):
        candidates.append(root / relative)
    lib_dir = root / "lib"
    try:
        versioned_libs = sorted(
            (entry for entry in lib_dir.iterdir() if entry.is_dir() and entry.name.startswith("python")),
            key=lambda entry: entry.name,
        )
    except OSError:
        versioned_libs = []
    candidates.extend(entry / "site-packages" for entry in versioned_libs[:8])
    paths: list[Path] = []
    for site_packages in candidates:
        paths.extend(
            (
                site_packages,
                site_packages / "pytest",
                site_packages / "pytest" / "__init__.py",
                site_packages / "pytest.py",
            )
        )
    return tuple(paths)


def _pytest_dependency_identity(
    interpreter: Path, *, environment: Mapping[str, str]
) -> dict[str, object]:
    """Fingerprint bounded pytest locations for the selected interpreter."""
    paths = _pytest_dependency_paths(interpreter, environment=environment)
    return {
        "interpreter": str(interpreter),
        "paths": [_stat_identity(path) for path in paths],
    }


def launcher_candidate_identity(
    candidate: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None = None,
    kind: str = "inner",
) -> dict[str, object]:
    """Return a cache/persistence identity with only the managed path verbatim."""
    values = environment if environment is not None else os.environ
    tokens = tuple(str(item) for item in candidate)
    resolved_path = _resolve_candidate_path(tokens[0], cwd=cwd, environment=values) if tokens else Path("")
    lexical_path = _lexical_absolute(
        _lexical_candidate_path(tokens[0], cwd=cwd, environment=values)
    ) if tokens else Path("")
    # Keep managed wrapper paths canonical, but retain the configured lexical
    # path for inner launchers so virtualenv symlinks remain distinguishable.
    path = resolved_path if kind == "wrapper" else lexical_path
    virtual_env = Path(values["VIRTUAL_ENV"]).resolve(strict=False) if values.get("VIRTUAL_ENV") else None
    shebang = _shebang_interpreter(path) if path.is_file() else None
    shebang_path = (
        _resolve_shebang_path(shebang, cwd=cwd, environment=values)
        if kind == "wrapper"
        else (
            _lexical_absolute(_lexical_candidate_path(shebang, cwd=cwd, environment=values))
            if shebang
            else None
        )
    )
    interpreter_path = shebang_path or path
    package_origin = Path(__file__).resolve(strict=False)
    if kind == "inner":
        # Never ask the agent-loop interpreter where pytest lives: that can be
        # a different environment from ``<python> -m pytest``.  The bounded
        # layout identity below is derived from the selected interpreter.
        module_origin = None
        dependency_identity = _pytest_dependency_identity(interpreter_path, environment=values)
    else:
        module_origin = None
        dependency_identity = None
    prefix = (
        tokens[:3]
        if len(tokens) >= 3 and tokens[1:3] == ("-m", "pytest")
        else tokens[:1]
    )
    identity: dict[str, object] = {
        "kind": kind,
        "path": str(path),
        "entry": _stat_identity(path),
        "entry_lexical": _lexical_stat_identity(lexical_path),
        "shebang": shebang,
        "shebang_interpreter": _stat_identity(shebang_path) if shebang_path is not None else None,
        "shebang_interpreter_lexical": (
            _lexical_stat_identity(shebang_path) if shebang_path is not None else None
        ),
        "interpreter": _stat_identity(interpreter_path),
        "interpreter_lexical": _lexical_stat_identity(interpreter_path),
        "package_origin": _stat_identity(package_origin),
        "module_origin": _stat_identity(module_origin) if module_origin is not None else None,
        "pytest_dependency": dependency_identity,
        "virtual_env": _stat_identity(virtual_env) if virtual_env is not None else None,
        "path_environment_sha256": hashlib.sha256(
            values.get("PATH", "").encode("utf-8", errors="replace")
        ).hexdigest(),
        "candidate_prefix": list(prefix),
        "cwd": checkout_identity(cwd),
    }
    return identity


def _identity_key(identity: Mapping[str, object]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()


def _redacted_identity(identity: Mapping[str, object], *, cwd: Path) -> dict[str, object]:
    """Keep the exact managed wrapper path, but redact all other external paths."""
    result: dict[str, object] = {}
    for key, value in identity.items():
        if key == "path":
            result[key] = str(value) if identity.get("kind") == "wrapper" else _relative_or_basename(str(value), cwd)
        elif key == "shebang" and isinstance(value, str):
            result[key] = _relative_or_basename(value, cwd)
        elif isinstance(value, Mapping):
            nested = dict(value)
            nested_path = nested.get("path")
            if isinstance(nested_path, str):
                keep_wrapper_path = (
                    identity.get("kind") == "wrapper"
                    and nested_path == str(identity.get("path"))
                )
                if not keep_wrapper_path:
                    nested["path"] = _relative_or_basename(nested_path, cwd)
            if key == "pytest_dependency":
                interpreter = nested.get("interpreter")
                if isinstance(interpreter, str):
                    nested["interpreter"] = _relative_or_basename(interpreter, cwd)
                paths = nested.get("paths")
                if isinstance(paths, list):
                    nested["paths"] = [
                        {
                            **dict(item),
                            "path": _relative_or_basename(str(item["path"]), cwd),
                        }
                        if isinstance(item, Mapping) and isinstance(item.get("path"), str)
                        else item
                        for item in paths
                    ]
            result[key] = nested
        elif isinstance(value, (list, tuple)):
            result[key] = [
                (
                    str(item)
                    if identity.get("kind") == "wrapper" and key == "candidate_prefix" and index == 0
                    else _relative_or_basename(str(item), cwd)
                    if isinstance(item, str) and Path(item).is_absolute()
                    else item
                )
                for index, item in enumerate(value)
            ]
        else:
            result[key] = value
    return result


def _health_scope(row: Mapping[str, object]) -> tuple[str, str, str, str]:
    return (
        str(row.get("repository", "")),
        str(row.get("checkout_sha256", "")),
        str(row.get("environment_fingerprint", "")),
        str(row.get("candidate_key", "")),
    )


def _sidecar_payload(memory_dir: Path) -> dict | None:
    path = memory_dir / RUNTIME_SIDECAR_NAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"schema_version": RUNTIME_SCHEMA_VERSION, "observations": [], "launcher_health": []}
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("schema_version") != RUNTIME_SCHEMA_VERSION:
        return None
    observations = payload.get("observations")
    if not isinstance(observations, list):
        return None
    health = payload.get("launcher_health", [])
    if not isinstance(health, list):
        health = []
    return {
        "schema_version": RUNTIME_SCHEMA_VERSION,
        "observations": [item for item in observations if isinstance(item, dict)],
        "launcher_health": [item for item in health if isinstance(item, dict)],
    }


def load_runtime_memory(memory_dir: Path) -> list[dict]:
    payload = _sidecar_payload(memory_dir)
    return list(payload["observations"]) if payload is not None else []


def load_launcher_health(memory_dir: Path | None) -> list[dict]:
    """Load health independently; malformed health rows never hide timing rows."""
    if memory_dir is None:
        return []
    payload = _sidecar_payload(memory_dir)
    if payload is None:
        return []
    rows: list[dict] = []
    for row in payload.get("launcher_health", []):
        if not isinstance(row, dict):
            continue
        if (
            isinstance(row.get("repository"), str)
            and bool(row.get("repository"))
            and isinstance(row.get("checkout_sha256"), str)
            and bool(row.get("checkout_sha256"))
            and isinstance(row.get("environment_fingerprint"), str)
            and bool(row.get("environment_fingerprint"))
            and isinstance(row.get("candidate_key"), str)
            and bool(row.get("candidate_key"))
            and isinstance(row.get("candidate_identity"), Mapping)
            and row.get("state") in WRAPPER_BOOTSTRAP_STATES
            and row.get("provenance") in LAUNCHER_HEALTH_PROVENANCES
            and _timestamp(row.get("timestamp")) is not None
            and isinstance(row.get("diagnostic", ""), str)
        ):
            safe = dict(row)
            safe["diagnostic"] = _collapsed_diagnostic(safe.get("diagnostic", ""))
            rows.append(safe)
    return rows


def _lock_file(path: Path, timeout: float = 5.0):
    handle = path.open("a+")
    deadline = time.monotonic() + timeout
    if os.name == "nt":
        import msvcrt
        while True:
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                return handle
            except OSError:
                if time.monotonic() >= deadline:
                    handle.close()
                    return None
                time.sleep(0.05)
    import fcntl
    while True:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except BlockingIOError:
            if time.monotonic() >= deadline:
                handle.close()
                return None
            time.sleep(0.05)


def _unlock_file(handle) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


LAUNCH_INTEGRITY_STATES = frozenset({"verified", "unverified"})


def launch_integrity_state(result: object, *, wrapper_boundary: bool = True) -> str:
    """Classify a runner/broker result's launch boundary for runtime history.

    Mirrors the evidence gate: only a verified wrapper bootstrap, a started
    inner exec and a verified suite start are authoritative.  Anything else
    (for example an unrecognized shell-script wrapper whose suite start is
    ``unknown``) is refused as evidence and must not become a recommendation.

    ``wrapper_boundary=False`` is for the parent-owned configured test gate,
    which has no ``run-tests`` wrapper to bootstrap; its suite start must
    still be verified.
    """
    authoritative = (
        (not wrapper_boundary or getattr(result, "wrapper_bootstrap", "unknown") == "verified")
        and getattr(result, "inner_exec", "not-attempted") == "started"
        and getattr(result, "suite_start", "not-started") == "verified"
    )
    return "verified" if authoritative else "unverified"


_LAUNCH_STATE_FIELDS: tuple[tuple[str, frozenset[str], str], ...] = (
    ("wrapper_bootstrap", WRAPPER_BOOTSTRAP_STATES, "unknown"),
    ("inner_exec", INNER_EXEC_STATES, "not-attempted"),
    ("suite_start", SUITE_START_STATES, "not-started"),
)


def _coerce_launch_state(values: Mapping[str, object]) -> dict[str, str]:
    """Return the launch triple with out-of-vocabulary values fail-closed."""
    fields: dict[str, str] = {}
    for name, vocabulary, default in _LAUNCH_STATE_FIELDS:
        value = values.get(name, default)
        fields[name] = value if isinstance(value, str) and value in vocabulary else default
    return fields


def launch_state_fields(result: object) -> dict[str, str]:
    """Read the diagnostic launch triple from a runner/broker result.

    The triple is diagnostic only; ``launch_integrity`` stays the verdict.
    """
    return _coerce_launch_state(
        {name: getattr(result, name, default) for name, _vocab, default in _LAUNCH_STATE_FIELDS}
    )


def runtime_row_is_evidence(row: Mapping[str, object]) -> bool:
    """Whether a remembered row carries an authenticated launch.

    Fail closed: rows written before ``launch_integrity`` existed carry no
    launch state, and their argv alone cannot prove the suite start was
    verified, so they are non-evidence just like an ``unverified`` row.
    """
    return row.get("launch_integrity") == "verified"


def _fixture_identity(value: object) -> tuple[str, str] | None:
    """The (path, digest) a runtime row or request is keyed by; ``None`` without one."""
    if not isinstance(value, Mapping):
        return None
    path, digest = value.get("path"), value.get("digest")
    if not isinstance(path, str) or not isinstance(digest, str):
        return ("<malformed>", "<malformed>")
    return (path, digest)


def record_test_observation(
    memory_dir: Path | None,
    *,
    argv: Sequence[str],
    cwd: Path,
    outcome: str,
    elapsed_seconds: float,
    attempted_timeout_seconds: int | float,
    policy_ceiling_seconds: int,
    returncode: int | None = None,
    commit: str | None = None,
    environment: Mapping[str, str] | None = None,
    timestamp: datetime | None = None,
    containment: Mapping[str, object] | None = None,
    lane: str | None = None,
    workers: str | None = None,
    executed_argv: Sequence[str] | None = None,
    worker_enforcement: str | None = None,
    caveats: Sequence[str] = (),
    launch_integrity: str | None = None,
    launch_state: Mapping[str, str] | None = None,
    fixture: Mapping[str, object] | None = None,
    tool_identity: Mapping[str, object] | None = None,
) -> bool:
    """Append a bounded observation; persistence failure never affects execution.

    ``tool_identity`` (issue #1632) stamps a new row with the run-tests
    client's ``tool_commit``, ``tool_dirty`` and ``tool_package_digest``.  It
    is diagnostic only, never promotes a row, and rows without it are
    unchanged.

    ``fixture`` (issue #1326) stores the fixture path and digest on the row and
    keys its timing cohort apart from fixture-less runs of the same command.
    Fixture-less rows carry no ``fixture`` key and are byte-identical.

    ``workers`` is the cohort label (``serial``, a count or ``unknown``).  When
    omitted it is derived from ``argv`` with the proven-serial rule, so an
    unconfirmed run never gains a numeric cohort.

    ``launch_integrity`` (``verified`` or ``unverified``) records whether the
    wrapper, inner exec and suite start were all authenticated.  An
    ``unverified`` row is kept only as non-evidence: it never feeds a timeout
    recommendation and is never surfaced to coders as a remembered command.

    Every new row also carries ``wrapper_bootstrap``, ``inner_exec`` and
    ``suite_start`` from ``launch_state`` as diagnostics explaining the
    verdict.  Absent or out-of-vocabulary values are stored as the fail-closed
    default; the triple never decides evidence.  Existing rows are not rewritten.
    """
    if memory_dir is None:
        return False
    try:
        memory_dir.mkdir(parents=True, exist_ok=True)
        lock = _lock_file(memory_dir / RUNTIME_LOCK_NAME)
        if lock is None:
            return False
        try:
            payload = _sidecar_payload(memory_dir)
            if payload is None:
                return False
            normalized = normalize_test_command(argv, cwd=cwd)
            fingerprint = environment_fingerprint(argv, cwd, env=environment)
            observation = {
                "normalized_command": normalized,
                "environment_fingerprint": fingerprint,
                "outcome": outcome,
                "elapsed_seconds": round(max(0.0, float(elapsed_seconds)), 6),
                "attempted_timeout_seconds": attempted_timeout_seconds,
                "policy_ceiling_seconds": policy_ceiling_seconds,
                "returncode": returncode,
                "timestamp": (timestamp or _utc_now()).astimezone(timezone.utc).isoformat(),
                "commit": commit or _git_commit(cwd),
                "input_manifest": build_input_manifest(argv, cwd),
            }
            if lane is not None:
                observation["lane"] = lane
            from .test_workers import argv_only_workers_label, row_workers_label

            observation["workers"] = workers or argv_only_workers_label(argv)
            if executed_argv is not None:
                observation["executed_argv"] = [str(item) for item in executed_argv]
            if worker_enforcement is not None:
                observation["worker_enforcement"] = worker_enforcement
            if caveats:
                observation["caveats"] = [str(item) for item in caveats]
            if launch_integrity is not None:
                # Fail closed: an unrecognized state is never evidence.
                observation["launch_integrity"] = (
                    launch_integrity if launch_integrity in LAUNCH_INTEGRITY_STATES else "unverified"
                )
            observation.update(_coerce_launch_state(launch_state or {}))
            if fixture is not None:
                identity = _fixture_identity(fixture)
                assert identity is not None
                observation["fixture"] = {"path": identity[0], "digest": identity[1]}
            if tool_identity is not None:
                commit = tool_identity.get("tool_commit")
                dirty = tool_identity.get("tool_dirty")
                digest = tool_identity.get("tool_package_digest")
                observation["tool_commit"] = (
                    str(commit)[:64] if isinstance(commit, str) and commit else None
                )
                observation["tool_dirty"] = dirty if isinstance(dirty, bool) else None
                observation["tool_package_digest"] = (
                    str(digest)[:64] if isinstance(digest, str) and digest else None
                )
            if containment is not None:
                # Evidence is already bounded by the runner.  Keep only JSON
                # values and expose unsupported telemetry explicitly.
                observation["containment"] = dict(containment)
            rows = payload["observations"]
            rows.append(observation)
            by_cohort: dict[tuple[object, ...], list[dict]] = defaultdict(list)
            for row in rows:
                key = (
                    str(row.get("normalized_command", "")),
                    str(row.get("environment_fingerprint", "")),
                    row_workers_label(row),
                    _fixture_identity(row.get("fixture")),
                )
                by_cohort[key].append(row)
            cohorts = sorted(
                by_cohort.items(),
                key=lambda pair: max((_timestamp(row.get("timestamp")) or datetime.min.replace(tzinfo=timezone.utc) for row in pair[1])),
                reverse=True,
            )[:MAX_COHORTS]
            kept: list[dict] = []
            for _key, group in cohorts:
                group.sort(key=lambda row: _timestamp(row.get("timestamp")) or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
                kept.extend(group[:MAX_OBSERVATIONS_PER_COHORT])
            payload["observations"] = kept
            fd, temp_name = tempfile.mkstemp(prefix=".test-runtime-", suffix=".tmp", dir=memory_dir)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(payload, stream, indent=2, sort_keys=True)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp_name, memory_dir / RUNTIME_SIDECAR_NAME)
            finally:
                try:
                    os.unlink(temp_name)
                except FileNotFoundError:
                    pass
            return True
        finally:
            _unlock_file(lock)
    except (OSError, ValueError, TypeError, TestRuntimeConfigurationError):
        return False


def record_launcher_health(
    memory_dir: Path | None,
    *,
    cwd: Path,
    candidate: Sequence[str] | Mapping[str, object],
    state: str,
    provenance: str,
    repository: str | None = None,
    environment: Mapping[str, str] | None = None,
    diagnostic: object = "",
    timestamp: datetime | None = None,
) -> bool:
    """Persist bounded launcher health separately from suite timing rows."""
    if memory_dir is None or state not in WRAPPER_BOOTSTRAP_STATES or provenance not in LAUNCHER_HEALTH_PROVENANCES:
        return False
    try:
        memory_dir.mkdir(parents=True, exist_ok=True)
        lock = _lock_file(memory_dir / RUNTIME_LOCK_NAME)
        if lock is None:
            return False
        try:
            payload = _sidecar_payload(memory_dir)
            if payload is None:
                return False
            if isinstance(candidate, Mapping):
                raw_identity = dict(candidate)
            else:
                raw_identity = launcher_candidate_identity(candidate, cwd=cwd, environment=environment)
            identity = _redacted_identity(raw_identity, cwd=cwd)
            key = _identity_key(raw_identity)
            now = (timestamp or _utc_now()).astimezone(timezone.utc)
            repository_name = _repository_slug(cwd, repository)
            scope = (repository_name, checkout_identity(cwd), launcher_environment_fingerprint(cwd, environment=environment), key)
            rows = []
            cutoff = now - LAUNCHER_HEALTH_STALE_AFTER
            for row in payload.get("launcher_health", []):
                if not isinstance(row, dict):
                    continue
                stamp = _timestamp(row.get("timestamp"))
                if stamp is None:
                    continue
                if _health_scope(row) != scope:
                    rows.append(row)
                elif stamp >= cutoff:
                    rows.append(row)
            if state == "verified":
                rows = [
                    row for row in rows
                    if not (_health_scope(row) == scope and row.get("state") == "failed")
                ]
            row = {
                "repository": repository_name,
                "checkout_sha256": scope[1],
                "environment_fingerprint": scope[2],
                "candidate_key": key,
                "candidate_identity": identity,
                "state": state,
                "timestamp": now.isoformat(),
                "provenance": provenance,
                "diagnostic": _collapsed_diagnostic(diagnostic),
            }
            duplicate_index = next(
                (
                    index
                    for index, existing in enumerate(rows)
                    if _health_scope(existing) == scope
                    and existing.get("state") == row["state"]
                    and existing.get("diagnostic") == row["diagnostic"]
                ),
                None,
            )
            if duplicate_index is None:
                rows.append(row)
            else:
                # A repeated failure is still live evidence. Refresh its
                # timestamp so a continuously broken launcher does not
                # disappear merely because it crossed the 24-hour window.
                rows[duplicate_index] = row
            groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
            for existing in rows:
                groups[_health_scope(existing)].append(existing)
            ordered_scopes = sorted(
                groups,
                key=lambda item: max((_timestamp(item_row.get("timestamp")) or datetime.min.replace(tzinfo=timezone.utc) for item_row in groups[item]), default=datetime.min.replace(tzinfo=timezone.utc)),
                reverse=True,
            )[:MAX_LAUNCHER_HEALTH_IDENTITIES]
            kept: list[dict] = []
            for group_key in ordered_scopes:
                group = groups[group_key]
                group.sort(key=lambda item: _timestamp(item.get("timestamp")) or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
                kept.extend(group[:MAX_LAUNCHER_HEALTH_PER_IDENTITY])
            payload["launcher_health"] = kept
            fd, temp_name = tempfile.mkstemp(prefix=".test-runtime-", suffix=".tmp", dir=memory_dir)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(payload, stream, indent=2, sort_keys=True)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp_name, memory_dir / RUNTIME_SIDECAR_NAME)
            finally:
                try:
                    os.unlink(temp_name)
                except FileNotFoundError:
                    pass
            return True
        finally:
            _unlock_file(lock)
    except (OSError, ValueError, TypeError, TestRuntimeConfigurationError):
        return False


def relevant_launcher_health(
    memory_dir: Path | None,
    *,
    cwd: Path,
    candidate: Sequence[str] | Mapping[str, object] | None = None,
    repository: str | None = None,
    environment: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> list[dict]:
    """Return fresh rows for exactly this repository/checkout/environment."""
    if memory_dir is None:
        return []
    values = environment if environment is not None else os.environ
    key = ""
    if candidate is not None:
        raw = dict(candidate) if isinstance(candidate, Mapping) else launcher_candidate_identity(candidate, cwd=cwd, environment=values)
        key = _identity_key(raw)
    scope = (_repository_slug(cwd, repository), checkout_identity(cwd), launcher_environment_fingerprint(cwd, environment=values), key)
    cutoff = (now or _utc_now()).astimezone(timezone.utc) - LAUNCHER_HEALTH_STALE_AFTER
    rows = []
    for row in load_launcher_health(memory_dir):
        if _health_scope(row)[:3] != scope[:3] or (key and row.get("candidate_key") != key):
            continue
        stamp = _timestamp(row.get("timestamp"))
        if stamp is not None and stamp >= cutoff:
            rows.append(row)
    return rows


def _wrapper_candidates(environment: Mapping[str, str] | None = None) -> list[tuple[str, ...]]:
    """The only wrapper candidate: the running install's pinned launcher (#1632).

    The launcher execs the lexical ``sys.executable`` (keeping a virtualenv's
    ``bin/python`` symlink) in isolated mode with a frozen import path, so the
    environment cannot select another ``coding_review_agent_loop``.  When it
    cannot be installed there is no candidate and no wrapper is granted.
    """
    del environment  # the pinned launcher does not depend on the caller's PATH
    prefix = _pinned_launcher_prefix()
    return [prefix][:MAX_WRAPPER_PROBE_CANDIDATES] if prefix is not None else []


_WRAPPER_PREFLIGHT_CACHE: dict[tuple[str, str], LauncherProbeResult] = {}
_WRAPPER_PREFLIGHT_IDENTITIES: dict[str, OrderedDict[str, None]] = {}
_INNER_PREFLIGHT_CACHE: dict[tuple[str, str], LauncherProbeResult] = {}
_INNER_PREFLIGHT_CANDIDATES: dict[str, set[str]] = defaultdict(set)
_WRAPPER_PREFLIGHT_INFLIGHT: dict[tuple[str, str], threading.Event] = {}
_INNER_PREFLIGHT_INFLIGHT: dict[tuple[str, str], threading.Event] = {}
_INNER_PREFLIGHT_LOCK = threading.Lock()
_PREFLIGHT_INVOCATIONS: OrderedDict[str, float] = OrderedDict()


def _invocation_is_active_locked(invocation: str) -> bool:
    return any(key[0] == invocation for key in (*_WRAPPER_PREFLIGHT_INFLIGHT, *_INNER_PREFLIGHT_INFLIGHT))


def _drop_invocation_locked(invocation: str) -> None:
    _PREFLIGHT_INVOCATIONS.pop(invocation, None)
    _WRAPPER_PREFLIGHT_IDENTITIES.pop(invocation, None)
    _INNER_PREFLIGHT_CANDIDATES.pop(invocation, None)
    for cache in (_WRAPPER_PREFLIGHT_CACHE, _INNER_PREFLIGHT_CACHE):
        for key in tuple(cache):
            if key[0] == invocation:
                del cache[key]


def _prune_invocations_locked(*, protected: set[str] = frozenset()) -> None:
    now = time.monotonic()
    for invocation, last_used in tuple(_PREFLIGHT_INVOCATIONS.items()):
        if invocation in protected or _invocation_is_active_locked(invocation):
            continue
        if (
            now - last_used > PREFLIGHT_INVOCATION_TTL_SECONDS
            or len(_PREFLIGHT_INVOCATIONS) > MAX_PREFLIGHT_INVOCATION_BUCKETS
        ):
            _drop_invocation_locked(invocation)


def _touch_invocation_locked(invocation: str) -> None:
    _PREFLIGHT_INVOCATIONS[invocation] = time.monotonic()
    _PREFLIGHT_INVOCATIONS.move_to_end(invocation)
    _prune_invocations_locked(protected={invocation})


def _store_wrapper_probe_locked(
    cache_key: tuple[str, str], result: LauncherProbeResult
) -> None:
    """Store one completed wrapper probe while bounding identity churn."""
    invocation, identity_key = cache_key
    _WRAPPER_PREFLIGHT_CACHE[cache_key] = result
    identities = _WRAPPER_PREFLIGHT_IDENTITIES.setdefault(invocation, OrderedDict())
    identities.pop(identity_key, None)
    identities[identity_key] = None
    while len(identities) > MAX_WRAPPER_PREFLIGHT_IDENTITIES_PER_INVOCATION:
        evicted_identity, _ = identities.popitem(last=False)
        _WRAPPER_PREFLIGHT_CACHE.pop((invocation, evicted_identity), None)


def _decode_probe_output(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _close_probe_pipes(process: subprocess.Popen) -> None:
    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(process, stream_name, None)
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


class _ProbeContainmentUnavailable(RuntimeError):
    """The platform cannot provide the containment required for a probe."""


class _WindowsProbeJob:
    """Own a probe process tree with a Windows Job Object.

    ``CREATE_NEW_PROCESS_GROUP`` only provides console-control isolation; it
    does not terminate descendants when the parent is killed.  A Job Object
    with ``KILL_ON_JOB_CLOSE`` gives the probe an owning boundary equivalent to
    the POSIX process group used below.  This class is instantiated only on
    Windows so importing this module remains portable and dependency-free.
    """

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle_type = wintypes.HANDLE
        self._kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        self._kernel32.CreateJobObjectW.restype = handle_type
        self._kernel32.SetInformationJobObject.argtypes = [
            handle_type,
            wintypes.INT,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        self._kernel32.SetInformationJobObject.restype = wintypes.BOOL
        self._kernel32.AssignProcessToJobObject.argtypes = [handle_type, handle_type]
        self._kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        self._kernel32.TerminateJobObject.argtypes = [handle_type, wintypes.UINT]
        self._kernel32.TerminateJobObject.restype = wintypes.BOOL
        self._kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        self._kernel32.CreateToolhelp32Snapshot.restype = handle_type
        self._kernel32.Thread32First.argtypes = [handle_type, wintypes.LPVOID]
        self._kernel32.Thread32First.restype = wintypes.BOOL
        self._kernel32.Thread32Next.argtypes = [handle_type, wintypes.LPVOID]
        self._kernel32.Thread32Next.restype = wintypes.BOOL
        self._kernel32.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self._kernel32.OpenThread.restype = handle_type
        self._kernel32.ResumeThread.argtypes = [handle_type]
        self._kernel32.ResumeThread.restype = wintypes.DWORD
        self._kernel32.CloseHandle.argtypes = [handle_type]
        self._kernel32.CloseHandle.restype = wintypes.BOOL

        class _BasicLimitInformation(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class _ExtendedLimitInformation(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimitInformation),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        self._handle = self._kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            raise ctypes.WinError(ctypes.get_last_error())
        information = _ExtendedLimitInformation()
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        information.BasicLimitInformation.LimitFlags = 0x00002000
        if not self._kernel32.SetInformationJobObject(
            self._handle,
            9,  # JobObjectExtendedLimitInformation
            ctypes.byref(information),
            ctypes.sizeof(information),
        ):
            error = ctypes.get_last_error()
            self.close()
            raise ctypes.WinError(error)

    @staticmethod
    def _process_handle(process: subprocess.Popen) -> int:
        try:
            return int(process._handle)  # type: ignore[attr-defined]
        except (AttributeError, TypeError, ValueError) as exc:
            raise OSError("probe process does not expose a Windows handle") from exc

    def assign(self, process: subprocess.Popen) -> None:
        import ctypes
        from ctypes import wintypes

        process_handle = self._process_handle(process)
        if not self._kernel32.AssignProcessToJobObject(
            self._handle, wintypes.HANDLE(process_handle)
        ):
            raise ctypes.WinError(ctypes.get_last_error())

    def terminate(self) -> None:
        if self._handle:
            self._kernel32.TerminateJobObject(self._handle, 1)

    def resume(self, process: subprocess.Popen) -> None:
        """Resume the suspended primary thread after Job Object assignment.

        ``subprocess.Popen`` closes the primary thread handle returned by
        ``CreateProcess``.  While the process is still suspended it has only
        its primary thread, so enumerate that thread by process id and resume
        it after the Job Object owns the process.
        """
        import ctypes
        from ctypes import wintypes

        class _ThreadEntry32(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ThreadID", wintypes.DWORD),
                ("th32OwnerProcessID", wintypes.DWORD),
                ("tpBasePri", wintypes.LONG),
                ("tpDeltaPri", wintypes.LONG),
                ("dwFlags", wintypes.DWORD),
            ]

        snapshot = self._kernel32.CreateToolhelp32Snapshot(0x00000004, 0)
        invalid_handle = ctypes.c_void_p(-1).value
        if snapshot in (None, invalid_handle):
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            entry = _ThreadEntry32()
            entry.dwSize = ctypes.sizeof(entry)
            if not self._kernel32.Thread32First(snapshot, ctypes.byref(entry)):
                raise ctypes.WinError(ctypes.get_last_error())
            while True:
                if entry.th32OwnerProcessID == process.pid:
                    thread = self._kernel32.OpenThread(0x0002, False, entry.th32ThreadID)
                    if not thread:
                        raise ctypes.WinError(ctypes.get_last_error())
                    try:
                        if self._kernel32.ResumeThread(thread) == 0xFFFFFFFF:
                            raise ctypes.WinError(ctypes.get_last_error())
                    finally:
                        self._kernel32.CloseHandle(thread)
                    return
                if not self._kernel32.Thread32Next(snapshot, ctypes.byref(entry)):
                    break
            raise OSError(f"suspended probe primary thread not found for pid {process.pid}")
        finally:
            self._kernel32.CloseHandle(snapshot)

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            self._kernel32.CloseHandle(handle)


def _terminate_unassigned_windows_probe(process: subprocess.Popen) -> None:
    """Best-effort cleanup if Job Object assignment loses a startup race."""
    try:
        killer = subprocess.Popen(
            ("taskkill.exe", "/PID", str(process.pid), "/T", "/F"),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            killer.communicate(timeout=1.0)
        except subprocess.TimeoutExpired:
            killer.kill()
            try:
                killer.communicate(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass
    except (OSError, subprocess.SubprocessError):
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass


def _terminate_probe_tree(
    process: subprocess.Popen, *, windows_job: _WindowsProbeJob | None = None
) -> None:
    """Terminate and reap a bounded probe and its process tree."""
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass
    elif windows_job is not None:
        # TerminateJobObject is tree-wide, even when the direct child has
        # already exited while a descendant still owns stdout/stderr.
        windows_job.terminate()
    else:
        try:
            process.terminate()
        except OSError:
            pass
    try:
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        pass
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
    elif windows_job is not None:
        windows_job.terminate()
    else:
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        # The job/process was force-terminated above.  Do not turn bounded
        # probe cleanup into an unbounded wait if a platform handle misbehaves.
        pass


PROBE_CANCEL_POLL_SECONDS = 0.05


class ProbeCancelled(Exception):
    """The inner-launcher probe was cancelled (the owning broker is stopping)."""


def _run_bounded_probe(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None,
    timeout_seconds: float,
    cancel: "threading.Event | None" = None,
) -> subprocess.CompletedProcess[str]:
    """Run a fixed probe with process-tree-aware timeout cleanup.

    ``subprocess.run(timeout=...)`` only terminates the direct child and can
    still wait forever in ``communicate()`` when a descendant retains a pipe.
    Probe children get a fresh process group, and timeout/error paths close the
    pipes after terminating and reaping that group.
    """
    popen_kwargs: dict[str, object] = {
        "cwd": cwd,
        "env": env,
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": False,
        "start_new_session": os.name == "posix",
    }
    if os.name == "nt":
        creation_flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        # Popen closes the primary thread handle after CreateProcess, so the
        # Windows Job Object supplies the owning boundary and this flag keeps
        # probe code suspended until the process has been assigned to it.
        creation_flags |= getattr(subprocess, "CREATE_SUSPENDED", 0x00000004)
        if creation_flags:
            popen_kwargs["creationflags"] = creation_flags
        popen_kwargs.pop("start_new_session", None)
    windows_job: _WindowsProbeJob | None = None
    if os.name == "nt":
        try:
            windows_job = _WindowsProbeJob()
        except Exception as exc:
            raise _ProbeContainmentUnavailable(
                f"Windows Job Object probe containment unavailable: {type(exc).__name__}"
            ) from exc
    process: subprocess.Popen | None = None
    try:
        process = subprocess.Popen([str(item) for item in argv], **popen_kwargs)
        if windows_job is not None:
            try:
                windows_job.assign(process)
            except Exception as exc:
                _terminate_unassigned_windows_probe(process)
                raise _ProbeContainmentUnavailable(
                    f"Windows Job Object probe assignment unavailable: {type(exc).__name__}"
                ) from exc
            try:
                windows_job.resume(process)
            except Exception as exc:
                _terminate_probe_tree(process, windows_job=windows_job)
                raise _ProbeContainmentUnavailable(
                    f"Windows suspended probe resume unavailable: {type(exc).__name__}"
                ) from exc
        if cancel is None:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
        else:
            probe_deadline = time.monotonic() + timeout_seconds
            while True:
                if cancel.is_set():
                    raise ProbeCancelled()
                remaining = probe_deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(
                        [str(item) for item in argv], timeout_seconds
                    )
                try:
                    stdout, stderr = process.communicate(
                        timeout=min(PROBE_CANCEL_POLL_SECONDS, remaining)
                    )
                    break
                except subprocess.TimeoutExpired:
                    continue
    except subprocess.TimeoutExpired as exc:
        assert process is not None
        _terminate_probe_tree(process, windows_job=windows_job)
        output = _decode_probe_output(getattr(exc, "output", None))
        error = _decode_probe_output(getattr(exc, "stderr", None))
        _close_probe_pipes(process)
        raise subprocess.TimeoutExpired(
            [str(item) for item in argv], timeout_seconds, output=output, stderr=error
        ) from None
    except BaseException:
        if process is not None:
            _terminate_probe_tree(process, windows_job=windows_job)
            _close_probe_pipes(process)
        raise
    else:
        assert process is not None
        result = subprocess.CompletedProcess(
            [str(item) for item in argv],
            process.returncode,
            _decode_probe_output(stdout),
            _decode_probe_output(stderr),
        )
    finally:
        if windows_job is not None:
            windows_job.close()
    return result


def run_exit_code_probe(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None,
    cwd: Path,
    timeout_seconds: float,
) -> int | None:
    """Run an interpreter probe for its exit code only; never raises (#1343).

    stdin, stdout and stderr are all ``DEVNULL``, so nothing is captured or
    buffered.  The probe gets its own process group (a Job Object on Windows)
    and the whole tree is terminated and reaped on *every* exit path -- a
    normal exit too, because a direct child that exits 0 can still leave a
    descendant running.  Returns the exit code, or ``None`` on a timeout, a
    launch error or unavailable containment.
    """
    popen_kwargs: dict[str, object] = {
        "cwd": str(cwd),
        "env": None if env is None else dict(env),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "start_new_session": os.name == "posix",
    }
    windows_job: _WindowsProbeJob | None = None
    process: subprocess.Popen | None = None
    try:
        if os.name == "nt":
            popen_kwargs.pop("start_new_session", None)
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
                subprocess, "CREATE_SUSPENDED", 0x00000004
            )
            windows_job = _WindowsProbeJob()
        process = subprocess.Popen([str(item) for item in argv], **popen_kwargs)
        if windows_job is not None:
            try:
                windows_job.assign(process)
            except Exception:
                _terminate_unassigned_windows_probe(process)
                process = None
                return None
            windows_job.resume(process)
        try:
            return process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            return None
    except Exception:
        return None
    finally:
        if process is not None:
            try:
                _terminate_probe_tree(process, windows_job=windows_job)
            except Exception:
                pass
        if windows_job is not None:
            try:
                windows_job.close()
            except Exception:
                pass


# --------------------------------------------------- foreground budget (#1343)

ENV_TEST_PYTHON = "AGENT_LOOP_TEST_PYTHON"
ENV_SHELL_CAP_MS = "AGENT_LOOP_SHELL_CAP_MS"
SHELL_CAP_UNKNOWN = "unknown"
CLAUDE_BASH_DEFAULT_ENV = "BASH_DEFAULT_TIMEOUT_MS"
CLAUDE_BASH_MAX_ENV = "BASH_MAX_TIMEOUT_MS"
# Issue #2157: Claude Code's switch that turns off ``run_in_background`` on
# Bash and subagent tools (and auto-backgrounding) while foreground parallel
# subagents still block until they finish.
CLAUDE_DISABLE_BACKGROUND_TASKS_ENV = "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"


def run_tests_foreground_budget_seconds(ceiling: float, env: Mapping[str, str] | None = None) -> int:
    """The whole foreground lifetime of one ``agent-loop run-tests`` invocation.

    Target watchdog plus the host-capacity admission wait bound (when host
    sharing is on), fixed parent overhead (snapshots, import checks, the
    broker's terminal send) and headroom of max(300 s, 20%).  Every
    shell-facing bound -- the Claude coder's Bash limits, the pre-launch notice
    and its suppression -- uses this one function.
    """
    from .lifecycle_probe import IMPORT_CHECK_TIMEOUT_SECONDS
    from .local_test_evidence import BROKER_TERMINAL_SEND_GRACE_SECONDS, MAX_SNAPSHOT_SECONDS
    from .test_workers import host_sharing_enabled, host_wait_seconds

    values = os.environ if env is None else env
    wait = host_wait_seconds(values)[0] if host_sharing_enabled(values) else 0.0
    overhead = 4 * MAX_SNAPSHOT_SECONDS + 2 * IMPORT_CHECK_TIMEOUT_SECONDS + BROKER_TERMINAL_SEND_GRACE_SECONDS
    headroom = max(300, int(float(ceiling) * 0.20))
    return int(math.ceil(float(ceiling) + wait + overhead + headroom))


def _positive_int_env(value: object) -> int | None:
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def agent_shell_environment(
    config: object,
    provider: str,
    role: str | None,
    *,
    ambient: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Orchestrator-authored shell facts for one agent invocation (#1343).

    Every backend exports ``AGENT_LOOP_TEST_PYTHON`` when it is configured and
    an explicit ``AGENT_LOOP_SHELL_CAP_MS`` that overrides any ambient value.
    Only a Claude ``coder`` turn gets a numeric cap: its default and maximum
    Bash limits are raised to the whole run-tests foreground budget (keeping a
    larger operator value), and the cap fact is the effective *default* -- the
    limit of a Bash call made without a timeout.  Every other backend and
    every read-only Claude role carries ``unknown``.  The Claude coder also
    gets ``CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`` (#2157), so it cannot end
    its turn while background work it started is still running.
    """
    from .agent_permissions import PERMISSION_CLASS_READ_ONLY, permission_class_for_role

    values = os.environ if ambient is None else ambient
    environment: dict[str, str] = {}
    test_python = getattr(config, "test_python", None)
    if test_python:
        environment[ENV_TEST_PYTHON] = str(test_python)
    if provider != "claude" or permission_class_for_role(role) == PERMISSION_CLASS_READ_ONLY:
        environment[ENV_SHELL_CAP_MS] = SHELL_CAP_UNKNOWN
        return environment
    ceiling = getattr(config, "coder_test_command_timeout_seconds", DEFAULT_TEST_TIMEOUT_SECONDS)
    budget_ms = run_tests_foreground_budget_seconds(ceiling, values) * 1000
    default_ms = max(budget_ms, _positive_int_env(values.get(CLAUDE_BASH_DEFAULT_ENV)) or 0)
    maximum_ms = max(budget_ms, default_ms, _positive_int_env(values.get(CLAUDE_BASH_MAX_ENV)) or 0)
    environment[CLAUDE_BASH_DEFAULT_ENV] = str(default_ms)
    environment[CLAUDE_BASH_MAX_ENV] = str(maximum_ms)
    environment[ENV_SHELL_CAP_MS] = str(default_ms)
    # Orchestrator-owned like the shell cap: overrides any ambient value.
    environment[CLAUDE_DISABLE_BACKGROUND_TASKS_ENV] = "1"
    return environment


def prelaunch_notice(chosen: float, policy: float, env: Mapping[str, str] | None = None) -> str | None:
    """The pre-dispatch foreground-budget notice, or ``None`` when suppressed.

    Suppressed only by an orchestrator-authored ``AGENT_LOOP_SHELL_CAP_MS``
    that covers the whole budget; ``BASH_MAX_TIMEOUT_MS`` is never trusted.
    """
    from .test_workers import host_sharing_enabled, host_wait_seconds

    values = os.environ if env is None else env
    budget = run_tests_foreground_budget_seconds(chosen, values)
    cap = _positive_int_env(values.get(ENV_SHELL_CAP_MS))
    if cap is not None and cap >= budget * 1000:
        return None
    wait = f"{host_wait_seconds(values)[0]:g}s waiting for shared test capacity, " if host_sharing_enabled(values) else ""
    remedy = (
        "Prefer $AGENT_LOOP_TEST_PYTHON with parallel workers, or narrower commands."
        if str(values.get(ENV_TEST_PYTHON) or "").strip()
        else "Prefer narrower commands, or ask the operator to configure --test-python with parallel workers."
    )
    return (
        f"agent-loop: notice: this command may run for up to {budget}s in the foreground "
        f"({wait}a {chosen:g}s target watchdog under a {policy:g}s ceiling, plus parent overhead). "
        "If your shell tool's per-command limit is shorter, the shell can kill this client first "
        "and no result will reach you; a required broad or full suite stopped that way must be "
        f"reported as not run, never as passed. {remedy} "
        "This notice is not test evidence."
    )


# Shared single-retry clause (#2246). It is interpolated verbatim into the coder
# prompt and into the sub-ceiling timeout advisory so both surfaces state the
# identical condition. The advisory cannot see the learned recommendation or the
# command output, so the clause states the conditions for the coder to check.
SELF_CAP_RETRY_RULE = (
    "Single-retry exception: if the watchdog fired at a `--timeout-seconds` cap you passed "
    "yourself that was below the rendered recommended whole-command timeout (or, when no "
    "recommendation was rendered, below the run-level ceiling), the output was still making "
    "progress (for example tests were still passing), and this run is not already that retry, "
    "rerun the same command exactly once with `--timeout-seconds` omitted. Every other timeout "
    "is terminal immediately: at the ceiling, at the rendered recommendation, with no progress, "
    "or on that retry."
)


def timeout_advisory(chosen: float, policy: float) -> str:
    base = (
        f"agent-loop: advisory: this command reached its {chosen:g}s watchdog (the policy ceiling "
        f"is {policy:g}s) and was stopped. "
    )
    tail = "This advisory is not test evidence."
    if chosen < policy:
        # An omitted --timeout-seconds always resolves to the ceiling, so a
        # sub-ceiling watchdog came from an explicit caller-chosen value.
        return (
            base
            + "The watchdog was below the ceiling, so it came from an explicit `--timeout-seconds`. "
            + SELF_CAP_RETRY_RULE
            + " Otherwise a required broad or full suite that cannot finish within the watchdog "
            "must be reported as not run, never as passed. "
            + tail
        )
    return (
        base
        + "A required broad or full suite that cannot finish within the watchdog must be "
        "reported as not run, never as passed. "
        + tail
    )


def preflight_wrapper_candidates(
    *,
    cwd: Path | None = None,
    memory_dir: Path | None = None,
    repository: str | None = None,
    environment: Mapping[str, str] | None = None,
) -> tuple[LauncherProbeResult, ...]:
    """Probe at most two safe wrapper prefixes once per invocation/candidate."""
    root = (cwd or Path.cwd()).resolve()
    values = {**os.environ, **environment} if environment is not None else dict(os.environ)
    invocation = values.get("AGENT_LOOP_INVOCATION_ID")
    results: list[LauncherProbeResult] = []
    for candidate in _wrapper_candidates(values):
        identity = launcher_candidate_identity(candidate, cwd=root, environment=values, kind="wrapper")
        cache_key = (invocation, _identity_key(identity)) if invocation else None
        flight: threading.Event | None = None
        owner = True
        result: LauncherProbeResult | None = None
        if cache_key is not None:
            with _INNER_PREFLIGHT_LOCK:
                _touch_invocation_locked(invocation)
                result = _WRAPPER_PREFLIGHT_CACHE.get(cache_key)
                if result is None:
                    flight = _WRAPPER_PREFLIGHT_INFLIGHT.get(cache_key)
                    if flight is not None:
                        owner = False
                    else:
                        flight = threading.Event()
                        _WRAPPER_PREFLIGHT_INFLIGHT[cache_key] = flight
        if not owner:
            assert flight is not None
            if flight.wait(LAUNCHER_PROBE_TIMEOUT_SECONDS + 1.0):
                with _INNER_PREFLIGHT_LOCK:
                    result = _WRAPPER_PREFLIGHT_CACHE.get(cache_key)  # type: ignore[arg-type]
            if result is None:
                result = LauncherProbeResult(
                    candidate,
                    "unknown",
                    "wrapper probe result was not published by its owner",
                    _identity_key(identity),
                )
        elif result is None:
            try:
                probe_argv = [*candidate, "--preflight"]
                try:
                    completed = _run_bounded_probe(
                        probe_argv,
                        cwd=root,
                        env=values,
                        timeout_seconds=LAUNCHER_PROBE_TIMEOUT_SECONDS,
                    )
                except subprocess.TimeoutExpired:
                    result = LauncherProbeResult(candidate, "failed", "wrapper probe timed out after 5s", _identity_key(identity))
                except _ProbeContainmentUnavailable as exc:
                    result = LauncherProbeResult(candidate, "unknown", str(exc), _identity_key(identity))
                except OSError as exc:
                    result = LauncherProbeResult(candidate, "failed", f"wrapper did not start: {type(exc).__name__}", _identity_key(identity))
                except Exception as exc:
                    # An unexpected probe implementation/environment failure is
                    # not evidence that the wrapper itself is broken.  Cache an
                    # unknown result, but always release the reservation below.
                    result = LauncherProbeResult(candidate, "unknown", f"wrapper probe raised {type(exc).__name__}", _identity_key(identity))
                else:
                    output = _collapsed_diagnostic((completed.stdout or "") + " " + (completed.stderr or ""))
                    success = completed.returncode == 0 and "agent-loop preflight: verified" in output
                    explicit_bootstrap = any(token in output.lower() for token in ("modulenotfounderror", "importerror", "no module named", "cannot import"))
                    state = "verified" if success else ("failed" if explicit_bootstrap else "unknown")
                    result = LauncherProbeResult(candidate, state, output, _identity_key(identity))
            finally:
                if cache_key is not None:
                    assert flight is not None
                    with _INNER_PREFLIGHT_LOCK:
                        if result is not None:
                            _store_wrapper_probe_locked(cache_key, result)
                        _WRAPPER_PREFLIGHT_INFLIGHT.pop(cache_key, None)
                        assert invocation is not None
                        _PREFLIGHT_INVOCATIONS[invocation] = time.monotonic()
                        _PREFLIGHT_INVOCATIONS.move_to_end(invocation)
                        flight.set()
                        _prune_invocations_locked()
            assert result is not None
            if memory_dir is not None and result.state in {"failed", "verified"}:
                record_launcher_health(
                    memory_dir,
                    cwd=root,
                    candidate=identity,
                    state=result.state,
                    provenance="wrapper-probe",
                    repository=repository,
                    environment=values,
                    diagnostic=result.diagnostic,
                )
        results.append(result)
        if result.state == "verified":
            break
    return tuple(results)


def verified_wrapper_prefix(**kwargs: object) -> tuple[str, ...] | None:
    for result in preflight_wrapper_candidates(**kwargs):
        if result.state == "verified":
            return result.candidate
    return None


_CODER_TEST_INVOCATIONS: dict[tuple[str, str, str], str | None] = {}
_CODER_TEST_INVOCATIONS_LOCK = threading.Lock()


def reset_coder_test_invocations() -> None:
    with _CODER_TEST_INVOCATIONS_LOCK:
        _CODER_TEST_INVOCATIONS.clear()


def verified_profile_test_command(memory_dir: Path | None) -> tuple[str, ...] | None:
    """Return the first command under "Verified test commands:" in the repo test profile."""
    if memory_dir is None:
        return None
    try:
        text = (Path(memory_dir) / "test-profile.md").read_text(encoding="utf-8")
    except OSError:
        return None
    in_section = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "Verified test commands:":
            in_section = True
            continue
        if not in_section:
            continue
        if not stripped:
            break
        match = re.fullmatch(r"-\s+`([^`]+)`", stripped)
        if match:
            try:
                command = tuple(shlex.split(match.group(1)))
            except ValueError:
                continue
            if command:
                return command
    return None


def resolve_coder_test_invocation(
    config: object,
    memory: object | None = None,
    cwd: Path | None = None,
    *,
    agent: str | None = None,
) -> str | None:
    """The single sandboxed coder test invocation, shared by the grant and the prompt.

    The command is ``--test-command``, else ``<--test-python> -m pytest``,
    else the first verified profile command; the wrapper is the preflight-verified, virtualenv-preserving
    prefix (never ``resolve_wrapper_prefix()``, which resolves the virtualenv
    interpreter away).  ``agent`` names the provider whose coder turn uses the
    grant (for example the Claude implementation coder of a Codex-planned
    run); its checkout is where the wrapper is verified.  The result is
    memoized per process and checkout so the permission rule and the prompt
    line are byte-identical.
    """
    from .workdirs import agent_workdir

    selected = agent or config.coder  # type: ignore[attr-defined]
    root = Path(cwd or agent_workdir(config, selected)).resolve()  # type: ignore[arg-type]
    test_python = getattr(config, "test_python", None)
    key = (str(root), str(getattr(config, "repo", "")), str(test_python or ""))
    with _CODER_TEST_INVOCATIONS_LOCK:
        if key in _CODER_TEST_INVOCATIONS:
            return _CODER_TEST_INVOCATIONS[key]
    memory_dir = getattr(memory, "memory_dir", None)
    if memory_dir is None and getattr(config, "agent_memory", False):
        memory_dir = getattr(config, "agent_memory_dir", None)
    configured = getattr(config, "test_command", None)
    if configured:
        command = tuple(configured)
    elif test_python:
        # The lexical configured interpreter (#1343): never resolved away.
        command = (str(test_python), "-m", "pytest")
    else:
        command = verified_profile_test_command(memory_dir)
    invocation: str | None = None
    reason = "no --test-command, --test-python or verified profile command"
    if command:
        prefix = verified_wrapper_prefix(
            cwd=root, memory_dir=memory_dir, repository=getattr(config, "repo", None)
        )
        if prefix is None:
            reason = "no agent-loop run-tests wrapper candidate verified"
        else:
            invocation = render_test_wrapper(command, memory_dir=memory_dir, prefix=prefix)
    if invocation is None:
        from .logging import log

        log(
            config,  # type: ignore[arg-type]
            "Warning: sandboxed coder test grant omitted "
            f"({reason}); the coder cannot run tests without approval.",
        )
    with _CODER_TEST_INVOCATIONS_LOCK:
        _CODER_TEST_INVOCATIONS.setdefault(key, invocation)
        return _CODER_TEST_INVOCATIONS[key]


_ENV_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
# Only the system ``env`` is trusted to exec the remaining argv unchanged.  A
# lookalike reached through a caller-controlled PATH or an arbitrary absolute
# path could ignore its argv and exit 0 while the probe verified the real
# interpreter, so such prefixes stay unrecognized.
_TRUSTED_ENV_PATHS = (Path("/usr/bin/env"), Path("/bin/env"))


def _root_protected_chain(path: Path) -> bool:
    """Return whether ``path`` and every ancestor are root-owned and unwritable.

    ``path`` must already be canonical (symlink-free), so a non-root user can
    neither replace the file nor any directory entry leading to it.
    """
    for entry in (path, *path.parents):
        try:
            info = entry.lstat()
        except OSError:
            return False
        if info.st_uid != 0 or info.st_mode & 0o022:
            return False
    return True


def _trusted_env_executable(token: str, *, environment: Mapping[str, str]) -> str | None:
    """Return the canonical root-protected system ``env`` that ``token`` names.

    ``token`` (a bare ``env`` looked up on the caller's PATH, or an absolute
    path) must currently resolve to the same file as a system ``env`` whose
    canonical path is root-protected end to end.  The returned canonical path
    is what the target is then spawned with, so the check does not depend on
    the mutable lookup path staying unchanged until spawn.
    """
    if os.name != "posix":
        return None
    if token == "env":
        located = shutil.which(token, path=environment.get("PATH"))
        if located is None:
            return None
        candidate = Path(located)
    elif Path(token).is_absolute():
        candidate = Path(token)
    else:
        return None
    try:
        resolved = candidate.resolve(strict=True)
    except OSError:
        return None
    for trusted in _TRUSTED_ENV_PATHS:
        try:
            canonical = trusted.resolve(strict=True)
        except OSError:
            continue
        if canonical == resolved and _root_protected_chain(canonical):
            return str(canonical)
    return None


def _split_env_prefix(
    tokens: Sequence[str], *, environment: Mapping[str, str]
) -> tuple[dict[str, str], tuple[str, ...], str | None] | None:
    """Strip a leading ``env [--] NAME=VALUE...`` prefix from a launcher argv.

    Returns ``({}, tokens, None)`` unchanged when there is no ``env`` prefix,
    the assignments, remaining target argv, and canonical trusted ``env`` path
    when the prefix is a plain assignment list, and ``None`` when ``env`` is spelled in a way whose
    effect on the target cannot be reproduced for the probe: any ``env``
    option (``-i``, ``-u``, ``-S``, ``--chdir``...), an ``env`` that is not
    the root-owned system executable (``./env``, ``/tmp/env``, or a bare
    ``env`` shadowed on ``PATH``), a malformed assignment, a nested ``env``,
    or no command.
    """
    tokens = tuple(tokens)
    if not tokens or Path(tokens[0]).name != "env":
        return {}, tokens, None
    env_path = _trusted_env_executable(tokens[0], environment=environment)
    if env_path is None:
        return None
    assignments: dict[str, str] = {}
    index = 1
    if index < len(tokens) and tokens[index] == "--":
        index += 1
    while index < len(tokens):
        token = tokens[index]
        if token.startswith("-"):
            return None
        if "=" not in token:
            break
        if not _ENV_ASSIGNMENT_RE.match(token):
            return None
        name, _, value = token.partition("=")
        assignments[name] = value
        index += 1
    remaining = tokens[index:]
    if not remaining or Path(remaining[0]).name == "env":
        return None
    return assignments, remaining, env_path


_NPX_PLAYWRIGHT_SAFE_OPTIONS = frozenset({"--no-install", "--no"})


def _npx_local_playwright_target(tokens: tuple[str, ...], *, cwd: Path) -> tuple[str, ...] | None:
    """Rewrite ``npx [--no-install|--no] playwright ...`` to the local binary.

    Only the offline-safe npx options are accepted and only when
    ``<cwd>/node_modules/.bin/playwright`` exists, so npx can never resolve or
    download a package; the rewritten argv is what both the probe and the real
    launch run (issue #1240).
    """
    if not tokens or Path(tokens[0]).name != "npx":
        return None
    index = 1
    while index < len(tokens) and tokens[index] in _NPX_PLAYWRIGHT_SAFE_OPTIONS:
        index += 1
    if index >= len(tokens) or tokens[index] != "playwright":
        return None
    local = cwd / "node_modules" / ".bin" / "playwright"
    if not local.is_file():
        return None
    return (str(local), *tokens[index + 1:])


class _NotPackageScript:
    """Sentinel: the argv is not a package-manager script invocation."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "NOT_PACKAGE_SCRIPT"


NOT_PACKAGE_SCRIPT = _NotPackageScript()

_PACKAGE_MANAGERS = frozenset({"npm", "pnpm", "yarn"})
# ``yarn <name>`` is a script only when ``<name>`` is not a yarn command.
_YARN_BUILTIN_COMMANDS = frozenset({
    "add", "audit", "autoclean", "bin", "cache", "check", "config", "create", "dedupe",
    "dlx", "exec", "explain", "generate-lock-entry", "global", "help", "import", "info",
    "init", "install", "licenses", "link", "list", "login", "logout", "node", "npm", "outdated",
    "owner", "pack", "patch", "plugin", "policies", "prune", "publish", "rebuild", "remove",
    "run", "set", "search", "tag", "team", "unlink", "unplug", "up", "upgrade",
    "upgrade-interactive", "version", "versions", "why", "workspace", "workspaces",
    "constraints", "bin", "start", "test", "stop", "restart",
})
_PACKAGE_JSON_MAX_BYTES = 1024 * 1024
# Bounds of the broker request and response argv.  The executed argv of an
# adopted package script travels back through the response, so a resolved argv
# that does not fit must never be adopted: it would be silently truncated.
EXECUTED_ARGV_MAX_ITEMS = 256
EXECUTED_ARGV_MAX_TOTAL_BYTES = 32 * 1024
EXECUTED_ARGV_MAX_ITEM_BYTES = 8 * 1024


# The response frame is capped at 128 KiB once JSON-escaped (a control character
# becomes six bytes), so the serialized executed argv gets a bounded share and
# leaves room for the other response fields.
EXECUTED_ARGV_MAX_SERIALIZED_BYTES = 48 * 1024


def argv_is_transportable(argv: Sequence[str]) -> bool:
    """Whether ``argv`` can be spawned and survives the broker transport losslessly.

    Every token must be spawnable (no NUL, strictly UTF-8 encodable, so no lone
    surrogate) and the argv must fit the item, per-item byte, raw total byte and
    JSON-serialized bounds the broker response applies.
    """
    items = [str(item) for item in argv]
    if not items or len(items) > EXECUTED_ARGV_MAX_ITEMS:
        return False
    total = 0
    for item in items:
        if "\x00" in item:
            return False
        try:
            size = len(item.encode("utf-8"))
        except UnicodeEncodeError:
            return False
        if size > EXECUTED_ARGV_MAX_ITEM_BYTES:
            return False
        total += size
    if total > EXECUTED_ARGV_MAX_TOTAL_BYTES:
        return False
    serialized = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return len(serialized) <= EXECUTED_ARGV_MAX_SERIALIZED_BYTES


_PACKAGE_BODY_FORBIDDEN_CHARS = frozenset(";&|<>$`\\()*?[]{}!#~%\r\n")
_PACKAGE_BODY_FORBIDDEN_HEADS = frozenset({"env", "npm", "pnpm", "yarn", "cross-env"})
_ASSIGNMENT_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


@dataclass(frozen=True)
class PackageScriptResolution:
    """A statically resolved ``npm|pnpm|yarn run <script>`` invocation.

    ``requested_argv`` is the caller's spelling, frozen verbatim; it stays the
    reported command and the probe ``candidate``.  ``executed_argv`` is the
    resolved single command (env prefix + script body + appended args) that is
    the only thing worker policy, the probe, the launch and evidence
    admissibility ever see.  Nothing from package.json is executed to build it.
    """

    requested_argv: tuple[str, ...]
    manager: str
    script_name: str
    body: str
    appended_args: tuple[str, ...]
    env_prefix_tokens: tuple[str, ...]
    executed_argv: tuple[str, ...]


def _package_script_request(
    target: tuple[str, ...],
) -> tuple[str, str, tuple[str, ...]] | None:
    """Parse ``(manager, script_name, appended_args)`` from a manager argv."""
    manager = Path(target[0]).name
    rest = target[1:]
    appended: tuple[str, ...] = ()
    if manager == "npm":
        if len(rest) < 2 or rest[0] not in {"run", "run-script"}:
            return None
        name, extra = rest[1], rest[2:]
        if extra:
            if extra[0] != "--":
                return None
            appended = tuple(extra[1:])
    elif manager == "pnpm":
        if len(rest) != 2 or rest[0] != "run":
            return None
        name = rest[1]
    else:
        if len(rest) == 2 and rest[0] == "run":
            name = rest[1]
        elif len(rest) == 1 and rest[0] not in _YARN_BUILTIN_COMMANDS:
            name = rest[0]
        else:
            return None
    if not name or name.startswith("-"):
        return None
    return manager, name, appended


def _read_package_scripts(cwd: Path) -> Mapping[str, object] | None:
    path = cwd / "package.json"
    try:
        if not path.is_file() or path.stat().st_size > _PACKAGE_JSON_MAX_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        # Deeply nested JSON well under the size cap raises RecursionError in
        # the decoder; like any other undecodable file it leaves the script
        # unresolved rather than aborting the run.
        return None
    scripts = data.get("scripts") if isinstance(data, dict) else None
    return scripts if isinstance(scripts, dict) else None


def _node_modules_bin_shadowed(head: str, cwd: Path) -> bool:
    return any((directory / "node_modules" / ".bin" / head).exists() for directory in (cwd, *cwd.parents))


def resolve_package_script(
    argv: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None = None
) -> "PackageScriptResolution | None | _NotPackageScript":
    """Statically resolve a package-manager script invocation (issue #1294).

    Returns ``NOT_PACKAGE_SCRIPT`` for any other argv and ``None`` for a
    package-manager form that cannot be resolved safely.  Reads only
    ``<cwd>/package.json``; never runs the manager or any script.
    """
    requested = tuple(str(item) for item in argv)
    values: Mapping[str, str] = environment if environment is not None else os.environ
    if not requested:
        return NOT_PACKAGE_SCRIPT
    split = _split_env_prefix(requested, environment=values)
    if split is None:
        return NOT_PACKAGE_SCRIPT
    _assignments, target, _env_path = split
    if not target or Path(target[0]).name not in _PACKAGE_MANAGERS:
        return NOT_PACKAGE_SCRIPT
    env_prefix = requested[: len(requested) - len(target)]
    parsed = _package_script_request(target)
    if parsed is None:
        return None
    manager, name, appended = parsed
    scripts = _read_package_scripts(cwd)
    if scripts is None:
        return None
    body = scripts.get(name)
    if not isinstance(body, str) or f"pre{name}" in scripts or f"post{name}" in scripts:
        return None
    if any(char in _PACKAGE_BODY_FORBIDDEN_CHARS for char in body):
        return None
    try:
        tokens = shlex.split(body, posix=True)
    except ValueError:
        return None
    if not tokens or _ASSIGNMENT_TOKEN_RE.match(tokens[0]):
        return None
    head = Path(tokens[0]).name
    if head in _PACKAGE_BODY_FORBIDDEN_HEADS:
        return None
    if head == "npx":
        # Never leave npx to resolve or download anything: the offline-safe
        # spellings become the local binary, anything else stays and is
        # discarded by the adoption gate.
        rewritten = _npx_local_playwright_target(tuple(tokens), cwd=cwd)
        if rewritten is not None:
            tokens = list(rewritten)
    elif tokens[0] == "playwright":
        local = cwd / "node_modules" / ".bin" / "playwright"
        if not local.is_file():
            return None
        tokens[0] = str(local)
    elif "/" not in tokens[0] and _node_modules_bin_shadowed(tokens[0], cwd):
        # npm prepends every node_modules/.bin up the tree to PATH, so any bare
        # executable (including interpreter aliases such as pypy3 or py) may be
        # shadowed by a binary the PATH lookup cannot reproduce.
        return None
    return PackageScriptResolution(
        requested_argv=requested,
        manager=manager,
        script_name=name,
        body=body,
        appended_args=appended,
        env_prefix_tokens=env_prefix,
        executed_argv=(*env_prefix, *tokens, *appended),
    )


def adopt_package_script(
    resolution: "PackageScriptResolution | None | _NotPackageScript",
    *,
    cwd: Path,
    environment: Mapping[str, str] | None = None,
) -> PackageScriptResolution | None:
    """Return ``resolution`` only if its resolved argv is a recognized launcher."""
    if not isinstance(resolution, PackageScriptResolution):
        return None
    if not argv_is_transportable(resolution.executed_argv):
        return None
    values: Mapping[str, str] = environment if environment is not None else os.environ
    if _recognized_inner_probe_with_environment(
        resolution.executed_argv, cwd=cwd, environment=values
    ) is None:
        return None
    return resolution


def resolve_adopted_package_script(
    argv: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None = None
) -> PackageScriptResolution | None:
    """Resolve once and keep the result only when it is statically recognized."""
    return adopt_package_script(
        resolve_package_script(argv, cwd=cwd, environment=environment),
        cwd=cwd,
        environment=environment,
    )


def _recognized_inner_probe_with_environment(
    argv: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None = None
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, str], tuple[str, ...], tuple[str, ...]] | None:
    """Return ``(probe, target, env_assignments, launch_argv, env_prefix)`` if recognized.

    ``env_prefix`` holds the original tokens preceding the original target
    (empty without an ``env`` prefix); ``target`` may be rewritten (npx).

    A leading plain ``env NAME=VALUE...`` prefix is normalized away so the
    probe runs the real interpreter; the stripped assignments must be applied
    to the probe environment so it observes what the target will observe.
    """
    tokens = tuple(str(item) for item in argv)
    values: Mapping[str, str] = environment if environment is not None else os.environ
    split = _split_env_prefix(tokens, environment=values)
    if split is None:
        return None
    assignments, target, env_path = split
    if assignments:
        # ``env`` resolves the command with the modified PATH, so resolve the
        # interpreter against the same merged environment.
        values = {**values, **assignments}
    env_prefix = tokens[: len(tokens) - len(target)]
    rewritten = _npx_local_playwright_target(target, cwd=cwd)
    if rewritten is not None:
        target = rewritten
    probe = _recognized_inner_probe_tokens(target, cwd=cwd, environment=values)
    if probe is None:
        return None
    launch = (env_path, *env_prefix[1:], *target) if env_path is not None else target
    return probe, target, assignments, launch, env_prefix


def recognized_inner_probe(argv: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None = None) -> tuple[str, ...] | None:
    """Return the only inner launcher forms eligible for a safe bootstrap probe."""
    resolution = resolve_package_script(argv, cwd=cwd, environment=environment)
    if resolution is None:
        return None
    if isinstance(resolution, PackageScriptResolution):
        argv = resolution.executed_argv
    recognized = _recognized_inner_probe_with_environment(argv, cwd=cwd, environment=environment)
    return recognized[0] if recognized is not None else None


def _direct_launcher_executable(token: str, *, cwd: Path, environment: Mapping[str, str]) -> str:
    executable = token
    if not Path(executable).is_absolute() and (token.startswith((".", "~")) or Path(token).parent != Path(".")):
        executable = str((cwd / Path(token)).resolve(strict=False))
    elif not Path(executable).is_absolute():
        executable = shutil.which(executable, path=environment.get("PATH")) or executable
    return executable


# Node options accepted alongside ``--test``.  This is an allow-list because
# Node has print-and-exit options (``--version``, ``--help``, ``--v8-options``,
# ``--check``, ``--eval``, ``--run``, ``--experimental-sea-config``, ...) that
# exit 0 without running a single test.  Options that take a value are only
# accepted in ``--name=value`` form so a detached value can never hide one.
_NODE_TEST_RUNNER_FLAGS = frozenset({
    "--test",
    "--test-only",
    "--test-force-exit",
    "--test-update-snapshots",
    "--experimental-test-coverage",
    "--experimental-test-module-mocks",
    "--experimental-test-snapshots",
    "--experimental-vm-modules",
    "--experimental-strip-types",
    "--experimental-transform-types",
    "--enable-source-maps",
    "--trace-warnings",
    "--trace-uncaught",
    "--no-warnings",
    "--no-deprecation",
})
_NODE_TEST_RUNNER_VALUE_OPTIONS = frozenset({
    "--test-reporter",
    "--test-reporter-destination",
    "--test-name-pattern",
    "--test-skip-pattern",
    "--test-concurrency",
    "--test-timeout",
    "--test-shard",
    "--test-isolation",
    "--test-coverage-include",
    "--test-coverage-exclude",
    "--test-coverage-lines",
    "--test-coverage-branches",
    "--test-coverage-functions",
    "--conditions",
    "--max-old-space-size",
})
# Only Node's built-in reporters: a custom reporter is a module loaded into the
# runner process.  Startup-code options (``--import``, ``--require``,
# ``--loader``, ``--test-global-setup``, ``--env-file`` which can set
# ``NODE_OPTIONS``) are deliberately absent: a preload can exit 0 before any
# test file runs, and the ``node --version`` probe cannot see that.
_NODE_BUILTIN_TEST_REPORTERS = frozenset({"spec", "tap", "dot", "junit", "lcov"})


def _first_rejected_node_argument(arguments: Sequence[str]) -> tuple[str, str] | None:
    """``(argument, category)`` of the first ``node`` argument the allow-list rejects.

    ``None`` exactly when :func:`_is_node_test_runner` accepts (issue #2036):
    the recognizer is this walk, so the explainer can never disagree with it.
    """
    selected = False
    positional_seen = False
    for argument in arguments:
        if argument == "--":
            return argument, "separator"
        if not argument.startswith("-"):
            positional_seen = True
            continue
        if argument == "--test":
            if positional_seen:
                return argument, "test-after-positional"
            selected = True
            continue
        name, has_value, value = argument.partition("=")
        if has_value:
            if name not in _NODE_TEST_RUNNER_VALUE_OPTIONS:
                return argument, "unknown-option"
            if not value:
                return argument, "empty-value"
            if name == "--test-reporter" and value not in _NODE_BUILTIN_TEST_REPORTERS:
                return argument, "code-loading"
        elif argument not in _NODE_TEST_RUNNER_FLAGS:
            return argument, (
                "separate-value" if argument in _NODE_TEST_RUNNER_VALUE_OPTIONS else "unknown-option"
            )
    return None if selected else ("", "missing-test")


def _is_node_test_runner(arguments: Sequence[str]) -> bool:
    """Return whether ``node`` argv provably runs the built-in test runner.

    ``--test`` must precede the first positional argument (after it, the flag
    would belong to a script), and every option anywhere in argv must be on
    the allow-list so no print-and-exit option can turn a zero exit into
    citable evidence that ran no tests.
    """
    return _first_rejected_node_argument(arguments) is None


# Playwright ``test`` options accepted by the recognizer.  Allow-list only:
# enumerate-and-exit (``--list``) and print-and-exit (``--help``/``--version``)
# forms and zero-test-success forms (``--pass-with-no-tests``,
# ``--only-changed``, ``--last-failed``, ``--shard``, which disables the
# "No tests found" failure) exit 0 without running a test;
# code-loading options (``--config``/``-c``, ``--tsconfig``, global-setup
# options, custom reporter modules) load arbitrary modules into the runner;
# interactive modes (``--ui``, ``--debug``) are not suite runs.  The
# ``playwright --version`` probe cannot see any of that.  Value options are only
# accepted in ``--name=value`` form so a detached value can never hide one.
_PLAYWRIGHT_TEST_FLAGS = frozenset({
    "--headed",
    "--forbid-only",
    "--fully-parallel",
    "--fail-on-flaky-tests",
    "--no-deps",
    "--quiet",
    "--ignore-snapshots",
})
_PLAYWRIGHT_TEST_VALUE_OPTIONS = frozenset({
    "--project",
    "--grep",
    "--grep-invert",
    "--workers",
    "--retries",
    "--repeat-each",
    "--timeout",
    "--max-failures",
    "--global-timeout",
    "--trace",
    "--output",
    "--reporter",
})
_PLAYWRIGHT_BUILTIN_REPORTERS = frozenset({
    "list", "line", "dot", "json", "junit", "html", "github", "null", "blob",
})


# Explanation-only classification of rejected Playwright options (issue
# #2036).  None of these sets is consulted for acceptance.
_PLAYWRIGHT_SHORT_ALIASES = {"-g": "--grep", "-gv": "--grep-invert", "-j": "--workers"}
_PLAYWRIGHT_SHORT_FLAG_ALIASES = {"-x": "--max-failures=1"}
_PLAYWRIGHT_CODE_LOADING_OPTIONS = frozenset({
    "--config", "-c", "--tsconfig", "--global-setup", "--global-teardown", "--reporter",
})
_PLAYWRIGHT_ZERO_TEST_OPTIONS = frozenset({
    "--list", "--pass-with-no-tests", "--only-changed", "--last-failed", "--shard",
    "--ui", "--ui-host", "--ui-port", "--debug", "--help", "-h", "--version", "-V",
})


def _first_rejected_playwright_argument(arguments: Sequence[str]) -> tuple[str, str] | None:
    """``(argument, category)`` of the first ``playwright`` argument the allow-list rejects.

    ``None`` exactly when :func:`_is_playwright_test_runner` accepts (issue
    #2036); the category only selects explanation wording.
    """
    if not arguments or arguments[0] != "test":
        return (arguments[0] if arguments else ""), "missing-test"
    for argument in arguments[1:]:
        if argument == "--":
            return argument, "separator"
        if not argument.startswith("-"):
            continue
        name, has_value, value = argument.partition("=")
        if has_value:
            if name not in _PLAYWRIGHT_TEST_VALUE_OPTIONS:
                return argument, _playwright_rejection_category(name)
            if not value:
                return argument, "empty-value"
            if name == "--reporter" and not all(
                entry in _PLAYWRIGHT_BUILTIN_REPORTERS for entry in value.split(",")
            ):
                return argument, "code-loading"
        elif argument not in _PLAYWRIGHT_TEST_FLAGS:
            if argument in _PLAYWRIGHT_TEST_VALUE_OPTIONS:
                return argument, "separate-value"
            return argument, _playwright_rejection_category(argument)
    return None


def _playwright_rejection_category(name: str) -> str:
    if name in _PLAYWRIGHT_SHORT_ALIASES or name in _PLAYWRIGHT_SHORT_FLAG_ALIASES:
        return "short-alias"
    if name in _PLAYWRIGHT_CODE_LOADING_OPTIONS:
        return "code-loading"
    if name in _PLAYWRIGHT_ZERO_TEST_OPTIONS:
        return "zero-test"
    return "unknown-option"


def _is_playwright_test_runner(arguments: Sequence[str]) -> bool:
    """Return whether ``playwright`` argv provably runs the test subcommand.

    ``test`` must be the first argument and every other option must be on the
    allow-list, so no enumerate/print-and-exit or code-loading option can turn
    a zero exit into citable evidence.
    """
    return _first_rejected_playwright_argument(arguments) is None


def _recognized_inner_probe_tokens(
    tokens: tuple[str, ...], *, cwd: Path, environment: Mapping[str, str]
) -> tuple[str, ...] | None:
    if not tokens:
        return None
    values = environment
    first = Path(tokens[0]).name
    if first in {"pytest", "py.test"}:
        return (_direct_launcher_executable(tokens[0], cwd=cwd, environment=values), "--version")
    if (
        first in {"node", "nodejs"}
        and _is_node_test_runner(tokens[1:])
        # ``NODE_OPTIONS`` can inject the same preloads the allow-list refuses.
        and not values.get("NODE_OPTIONS", "").strip()
    ):
        # Node's built-in test runner has the same safe bootstrap shape as
        # pytest: ``node --version`` proves the runtime starts without running
        # any test file.
        return (_direct_launcher_executable(tokens[0], cwd=cwd, environment=values), "--version")
    if (
        first == "playwright"
        and _is_playwright_test_runner(tokens[1:])
        # Both can load arbitrary modules into the runner process.
        and not values.get("NODE_OPTIONS", "").strip()
        and not values.get("PW_TEST_REPORTER", "").strip()
    ):
        return (_direct_launcher_executable(tokens[0], cwd=cwd, environment=values), "--version")
    if len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] == "pytest":
        interpreter = _python_interpreter_path(tokens[0], cwd=cwd, environment=values)
        if interpreter is not None:
            # Preserve the operator's current-interpreter spelling (including
            # a symlink such as ``python3``) while still using the resolved
            # identity for all other interpreters.
            current = Path(sys.executable).resolve(strict=False)
            executable = tokens[0] if interpreter == current else str(interpreter)
            return (executable, "-m", "pytest", "--version")
    return None


# Issue #1659: the one plain-text list of launchers whose receipts can be
# cited, shared by the run-tests notice, the coder prompts and the post-auth
# diagnostic.  It names exactly the families ``_recognized_inner_probe_tokens``
# and package-script resolution accept; a test pins that they stay in step.
CITABLE_TEST_RUNNERS_SUMMARY = (
    "`pytest` or `py.test`, `<python> -m pytest`, `node --test <file>` (or `nodejs`, "
    "with an empty NODE_OPTIONS), `playwright test` (including the local "
    "`npx playwright test`), and `npm`/`pnpm`/`yarn run <script>` whose package.json "
    "body is a single such command with no pre/post scripts. For `node --test` and "
    "`playwright test` every option must be on the runner's allow-list, with value options "
    "in `--name=value` form (for example `--grep=<pattern>`, not `-g <pattern>`); "
    "`--config` and other code-loading options are never citable"
)


# Issue #2036: what to do instead, shared by every argument-rejection reason.
_REPORT_IN_TESTS_RUN = "report this run in tests_run"


def _option_value_after(arguments: Sequence[str], argument: str) -> str | None:
    """The detached value that follows ``argument``, when it looks like one."""
    try:
        index = list(arguments).index(argument)
    except ValueError:
        return None
    if index + 1 < len(arguments) and not arguments[index + 1].startswith("-"):
        return arguments[index + 1]
    return None


def _playwright_rejection_text(argument: str, category: str, arguments: Sequence[str]) -> str:
    name, has_value, value = argument.partition("=")
    if category == "missing-test":
        return "its first argument must be the `test` subcommand; run `playwright test ...`"
    if category == "separator":
        return (
            "the `--` separator is not accepted after `playwright test`; pass test files and "
            "`--name=value` options directly"
        )
    if category == "short-alias":
        if name in _PLAYWRIGHT_SHORT_FLAG_ALIASES:
            return (
                f"`{argument}` is a short alias, which the citable allow-list does not accept; "
                f"spell it `{_PLAYWRIGHT_SHORT_FLAG_ALIASES[name]}`"
            )
        long_name = _PLAYWRIGHT_SHORT_ALIASES[name]
        detached = value if has_value and value else _option_value_after(arguments, argument)
        spelled = f"{long_name}={detached if detached is not None else '<value>'}"
        return (
            f"`{name}` is a short alias, which the citable allow-list does not accept; "
            f"spell it `{spelled}` (value options are citable only in `--name=value` form)"
        )
    if category == "separate-value":
        detached = _option_value_after(arguments, argument)
        spelled = f"{argument}={detached if detached is not None else '<value>'}"
        return (
            f"`{argument}` is given its value as a separate argument; spell it `{spelled}` "
            "(value options are citable only in `--name=value` form, so a detached value can "
            "never hide another option)"
        )
    if category == "empty-value":
        return f"`{argument}` has an empty value; give it a value or drop it"
    if category == "code-loading":
        return (
            f"`{name}` loads code into the runner (a config file, tsconfig, global setup or "
            "custom reporter module), so it is never citable, including a config file outside "
            "the checkout; use the checkout's own default configuration and "
            f"{_REPORT_IN_TESTS_RUN}"
        )
    if category == "zero-test":
        return (
            f"`{name}` can exit 0 without running a test (an enumerate, zero-test, interactive "
            f"or print-and-exit option), so it is never citable; drop it"
        )
    return (
        f"`{name}` is not on the citable `playwright test` option allow-list; drop it or use an "
        "allow-listed option"
    )


def _node_rejection_text(argument: str, category: str, arguments: Sequence[str]) -> str:
    name = argument.partition("=")[0]
    if category == "missing-test":
        return "`--test` is missing; run `node --test <file>`"
    if category == "separator":
        return "the `--` separator is not accepted; pass test files directly"
    if category == "test-after-positional":
        return "`--test` must come before the first test file or script argument"
    if category == "separate-value":
        detached = _option_value_after(arguments, argument)
        spelled = f"{argument}={detached if detached is not None else '<value>'}"
        return (
            f"`{argument}` is given its value as a separate argument; spell it `{spelled}` "
            "(value options are citable only in `--name=value` form)"
        )
    if category == "empty-value":
        return f"`{argument}` has an empty value; give it a value or drop it"
    if category == "code-loading":
        return (
            f"`{argument}` names a custom reporter module, which loads code into the runner, so "
            "it is never citable; use a built-in reporter (spec, tap, dot, junit or lcov)"
        )
    return (
        f"`{name}` is not on the citable `node --test` option allow-list; drop it or use an "
        "allow-listed option"
    )


def _explain_direct_launcher(
    tokens: tuple[str, ...], *, cwd: Path, environment: Mapping[str, str]
) -> tuple[str, str] | None:
    """``(family, reason)`` for a rejected direct launcher, or None (accepted or unknown)."""
    split = _split_env_prefix(tokens, environment=environment)
    if split is None:
        return None
    assignments, target, _env_path = split
    values = {**environment, **assignments} if assignments else environment
    if target and Path(target[0]).name == "npx":
        rewritten = _npx_local_playwright_target(target, cwd=cwd)
        if rewritten is None:
            index = 1
            while index < len(target) and target[index] in _NPX_PLAYWRIGHT_SAFE_OPTIONS:
                index += 1
            if index < len(target) and target[index] == "playwright":
                return "`npx playwright test`", (
                    "`node_modules/.bin/playwright` is not a regular file in this checkout, and "
                    "npx is never allowed to resolve or download a package; restore the "
                    "checkout's dependencies or report the problem"
                )
            return None
        target = rewritten
    if not target:
        return None
    head = Path(target[0]).name
    node_options = values.get("NODE_OPTIONS", "").strip()
    if head in {"node", "nodejs"}:
        rejected = _first_rejected_node_argument(target[1:])
        if rejected is not None:
            return "`node --test`", _node_rejection_text(*rejected, target[1:])
        if node_options:
            return "`node --test`", (
                "NODE_OPTIONS is set, which can preload code into the runner; run it with an "
                "empty NODE_OPTIONS"
            )
        return None
    if head == "playwright":
        rejected = _first_rejected_playwright_argument(target[1:])
        if rejected is not None:
            return "`playwright test`", _playwright_rejection_text(*rejected, target[1:])
        for name in ("NODE_OPTIONS", "PW_TEST_REPORTER"):
            if values.get(name, "").strip():
                return "`playwright test`", (
                    f"{name} is set, which can load code into the runner; run it with an "
                    f"empty {name}"
                )
        return None
    return None


def _explain_unresolved_package_script(
    tokens: tuple[str, ...], *, cwd: Path, environment: Mapping[str, str]
) -> tuple[str, str] | None:
    """Name a known package-script refusal; None for an unreadable or missing script."""
    split = _split_env_prefix(tokens, environment=environment)
    if split is None:
        return None
    parsed = _package_script_request(split[1])
    if parsed is None:
        return None
    manager, name, _appended = parsed
    scripts = _read_package_scripts(cwd)
    if scripts is None or not isinstance(scripts.get(name), str):
        return None
    family = f"`{manager} run {name}`"
    for hook in (f"pre{name}", f"post{name}"):
        if hook in scripts:
            return family, (
                f"package.json also defines `{hook}`, which would run code outside the "
                "resolved command; run the underlying test command directly or remove the hook"
            )
    if any(char in _PACKAGE_BODY_FORBIDDEN_CHARS for char in str(scripts[name])):
        return family, (
            "its package.json body contains shell syntax (operators, substitutions, globs or "
            "redirections), so it is not a single test command; make the script body one "
            "plain test command"
        )
    return None


def explain_uncitable_launcher(
    argv: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None = None
) -> str | None:
    """Why a citable launcher family's receipt was refused for its arguments (issue #2036).

    Static and side-effect free: reads only ``<cwd>/package.json`` and stats
    the local Playwright binary; spawns nothing.  Returns ``None`` for an
    accepted command and for an unknown or unresolvable command (the caller
    keeps the generic unrecognized-launcher text).  Advisory only: it never
    influences classification, citability, exit code or launcher health.
    """
    try:
        values: Mapping[str, str] = environment if environment is not None else os.environ
        tokens = tuple(str(item) for item in argv)
        resolution = resolve_package_script(tokens, cwd=cwd, environment=values)
        if resolution is None:
            explained = _explain_unresolved_package_script(tokens, cwd=cwd, environment=values)
        elif isinstance(resolution, PackageScriptResolution):
            if _recognized_inner_probe_with_environment(
                resolution.executed_argv, cwd=cwd, environment=values
            ) is not None:
                return None
            explained = _explain_direct_launcher(
                resolution.executed_argv, cwd=cwd, environment=values
            )
            if explained is None:
                return None
            script = f"`{resolution.manager} run {resolution.script_name}`"
            appended = resolution.appended_args
            body_only = resolution.executed_argv[: len(resolution.executed_argv) - len(appended)]
            if appended and _recognized_inner_probe_with_environment(
                body_only, cwd=cwd, environment=values
            ) is not None:
                explained = (explained[0], (
                    f"an argument appended to {script} is rejected: {explained[1]}. Cite the "
                    f"unfiltered {script} run instead and {_REPORT_IN_TESTS_RUN}"
                ))
            else:
                explained = (explained[0], f"the body of {script} is rejected: {explained[1]}")
        else:
            explained = _explain_direct_launcher(tokens, cwd=cwd, environment=values)
    except Exception:  # noqa: BLE001 - advisory text only; never fail run-tests
        return None
    if explained is None:
        return None
    family, reason = explained
    return f"{family} is a citable runner, but {reason}"


PROBE_DEADLINE_DIAGNOSTIC = "inner probe truncated at the request deadline"
# ``_terminate_probe_tree`` waits up to 2 × 0.5 s after the watchdog; with an
# absolute deadline (#1326) that cleanup must also end by the deadline.
PROBE_CLEANUP_ALLOWANCE_SECONDS = 1.25


def _inner_probe_identity(
    argv: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None,
    environment_is_complete: bool, package_script: "PackageScriptResolution | None",
) -> tuple[dict[str, str], tuple[str, ...], tuple[str, ...], Any, str | None]:
    """Shared identity derivation for the probe and the pre-spawn re-check."""
    values = (
        dict(environment)
        if environment is not None and environment_is_complete
        else ({**os.environ, **environment} if environment is not None else dict(os.environ))
    )
    original = tuple(str(item) for item in argv)
    reported = package_script.requested_argv if package_script is not None else original
    recognized = _recognized_inner_probe_with_environment(original, cwd=cwd, environment=values)
    if recognized is None:
        return values, original, reported, None, None
    probe, target, env_assignments, launch_argv, env_prefix = recognized
    if env_assignments:
        values = {**values, **env_assignments}
    identity = launcher_candidate_identity(target, cwd=cwd, environment=values, kind="inner")
    if env_prefix:
        # Distinguish ``env A=1 python -m pytest`` from ``env A=2 ...`` and
        # from the unprefixed spelling in the per-invocation probe cache.
        identity["env_prefix_sha256"] = hashlib.sha256(
            json.dumps([launch_argv[0], *env_prefix[1:]]).encode("utf-8")
        ).hexdigest()
    if package_script is not None:
        identity["package_script_sha256"] = hashlib.sha256(
            json.dumps([
                package_script.manager,
                package_script.script_name,
                package_script.body,
                list(package_script.appended_args),
            ]).encode("utf-8")
        ).hexdigest()
    return values, original, reported, recognized, _identity_key(identity)


def inner_launcher_identity_key(
    argv: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None = None,
    environment_is_complete: bool = False,
    package_script: "PackageScriptResolution | None" = None,
) -> str | None:
    """Re-read the inner launcher identity the probe authenticated (#1326).

    ``None`` for an unrecognized launcher.  A fixture run compares this with
    the post-setup probe's identity immediately before the guarded spawn.
    """
    try:
        return _inner_probe_identity(
            argv, cwd=cwd, environment=environment,
            environment_is_complete=environment_is_complete, package_script=package_script,
        )[4]
    except Exception:
        return "unreadable"


def probe_inner_launcher(
    argv: Sequence[str], *, cwd: Path, environment: Mapping[str, str] | None = None,
    environment_is_complete: bool = False,
    cancel: "threading.Event | None" = None,
    package_script: "PackageScriptResolution | None" = None,
    deadline: float | None = None,
    use_cache: bool = True,
) -> LauncherProbeResult:
    """Run only a recognized, identity-cached five-second bootstrap probe.

    ``package_script`` (issue #1294) marks ``argv`` as the post-policy resolved
    body of an adopted package script: the probe is bound to that exact argv,
    the identity covers the script, the result's ``candidate`` is the frozen
    requested spelling, and a verified result always carries a full
    ``launch_argv`` so the package manager is never spawned.

    ``cancel`` (issue #1108) aborts the probe: the owner kills its probe group
    and nothing is published to the cache, so a cancelled probe is never
    treated as authentication of the launcher.

    ``deadline`` (issue #1326) is an absolute monotonic bound: the probe
    watchdog and the follower wait never run past it, and a probe truncated by
    it returns ``unknown`` with ``PROBE_DEADLINE_DIAGNOSTIC`` and is never
    cached.  ``use_cache=False`` neither reads nor writes the per-invocation
    cache, so a fixture run always authenticates its post-setup context.
    """
    values, original, reported, recognized, identity_key = _inner_probe_identity(
        argv, cwd=cwd, environment=environment,
        environment_is_complete=environment_is_complete, package_script=package_script,
    )
    if recognized is None or identity_key is None:
        return LauncherProbeResult(reported, "unknown", UNRECOGNIZED_INNER_LAUNCHER_DIAGNOSTIC)
    probe, target, env_assignments, launch_argv, env_prefix = recognized
    rebound = launch_argv if package_script is not None or launch_argv != original else ()

    def bind(result: LauncherProbeResult) -> LauncherProbeResult:
        # The cache holds only launcher authentication keyed by identity,
        # which ignores pytest's trailing arguments.  Always bind the returned
        # result to *this* command so a cache hit never launches or reports an
        # earlier command's argv.
        return replace(
            result,
            candidate=reported,
            launch_argv=rebound if result.state == "verified" else (),
        )

    invocation = values.get("AGENT_LOOP_INVOCATION_ID")
    cache_key = (invocation, identity_key) if invocation and use_cache else None
    probe_timeout = LAUNCHER_PROBE_TIMEOUT_SECONDS
    if deadline is not None:
        probe_timeout = min(
            probe_timeout, deadline - time.monotonic() - PROBE_CLEANUP_ALLOWANCE_SECONDS,
        )
        if probe_timeout <= 0:
            return LauncherProbeResult(reported, "unknown", PROBE_DEADLINE_DIAGNOSTIC, identity_key)
    flight: threading.Event | None = None
    owner = True
    if cache_key is not None:
        with _INNER_PREFLIGHT_LOCK:
            assert invocation is not None
            _touch_invocation_locked(invocation)
            cached = _INNER_PREFLIGHT_CACHE.get(cache_key)
            if cached is not None:
                return bind(cached)
            flight = _INNER_PREFLIGHT_INFLIGHT.get(cache_key)
            if flight is not None:
                owner = False
            else:
                seen = _INNER_PREFLIGHT_CANDIDATES.setdefault(invocation, set())
                if identity_key not in seen and len(seen) >= MAX_INNER_PROBE_CANDIDATES:
                    return LauncherProbeResult(
                        reported,
                        "unknown",
                        f"inner probe candidate limit reached ({MAX_INNER_PROBE_CANDIDATES})",
                        identity_key,
                    )
                seen.add(identity_key)
                flight = threading.Event()
                _INNER_PREFLIGHT_INFLIGHT[cache_key] = flight
    if not owner:
        assert flight is not None
        # The owner has a five-second subprocess watchdog.  A small amount of
        # headroom lets waiters receive its published result without ever
        # starting a duplicate probe if the owner is slow to publish.
        flight_deadline = time.monotonic() + LAUNCHER_PROBE_TIMEOUT_SECONDS + 1.0
        if deadline is not None:
            flight_deadline = min(flight_deadline, deadline)
        while True:
            remaining = flight_deadline - time.monotonic()
            if cancel is not None and cancel.is_set():
                return LauncherProbeResult(reported, "unknown", "inner probe cancelled", identity_key)
            if remaining <= 0:
                break
            slice_seconds = remaining if cancel is None else min(PROBE_CANCEL_POLL_SECONDS, remaining)
            if flight.wait(slice_seconds):
                with _INNER_PREFLIGHT_LOCK:
                    cached = _INNER_PREFLIGHT_CACHE.get(cache_key)  # type: ignore[arg-type]
                if cached is not None:
                    return bind(cached)
                break
        return LauncherProbeResult(
            reported,
            "unknown",
            "inner probe result was not published by its owner",
            identity_key,
        )
    result: LauncherProbeResult | None = None
    try:
        try:
            completed = _run_bounded_probe(
                probe,
                cwd=cwd,
                env=(
                    values
                    if environment_is_complete or environment is not None or env_assignments
                    else None
                ),
                timeout_seconds=probe_timeout,
                cancel=cancel,
            )
        except ProbeCancelled:
            # Never published: the next request probes afresh.
            return LauncherProbeResult(reported, "unknown", "inner probe cancelled", identity_key)
        except subprocess.TimeoutExpired:
            if probe_timeout < LAUNCHER_PROBE_TIMEOUT_SECONDS:
                # Truncated by the request deadline, not a launcher verdict:
                # never published, and the probe group is already torn down.
                return LauncherProbeResult(reported, "unknown", PROBE_DEADLINE_DIAGNOSTIC, identity_key)
            result = LauncherProbeResult(reported, "failed", "inner bootstrap probe timed out after 5s", identity_key)
        except _ProbeContainmentUnavailable as exc:
            result = LauncherProbeResult(reported, "unknown", str(exc), identity_key)
        except OSError as exc:
            result = LauncherProbeResult(reported, "failed", f"inner launcher did not start: {type(exc).__name__}", identity_key)
        else:
            output = _collapsed_diagnostic((completed.stdout or "") + " " + (completed.stderr or ""))
            if completed.returncode == 0:
                result = LauncherProbeResult(reported, "verified", output, identity_key)
            else:
                result = LauncherProbeResult(reported, "failed", output or f"bootstrap exited {completed.returncode}", identity_key)
        return bind(result)
    finally:
        if cache_key is not None:
            assert flight is not None
            with _INNER_PREFLIGHT_LOCK:
                if result is not None:
                    _INNER_PREFLIGHT_CACHE[cache_key] = result
                _INNER_PREFLIGHT_INFLIGHT.pop(cache_key, None)
                assert invocation is not None
                _PREFLIGHT_INVOCATIONS[invocation] = time.monotonic()
                _PREFLIGHT_INVOCATIONS.move_to_end(invocation)
                flight.set()
                _prune_invocations_locked()


def _git_commit(cwd: Path) -> str | None:
    try:
        from .secure_git import local_command

        command, env, pass_fds = local_command(("rev-parse", "HEAD"), checkout=cwd)
        result = subprocess.run(command, cwd=cwd, env=env, pass_fds=pass_fds,
                                text=True, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, check=False, timeout=2)
    except OSError:
        return None
    value = result.stdout.strip()
    return value or None


def _nearest_rank(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _next_minute(value: float) -> int:
    return max(60, int(math.ceil(value / 60.0) * 60))


def recommend_timeout(
    memory_dir: Path | None,
    *,
    argv: Sequence[str],
    cwd: Path,
    policy_ceiling_seconds: int,
    now: datetime | None = None,
    normalized_command_override: str | None = None,
    fingerprint_override: str | None = None,
    workers: str | None = None,
    fixture: Mapping[str, object] | None = None,
) -> RuntimeRecommendation:
    """Recommend a watchdog from the (command, fingerprint, workers) cohort.

    Fixture runs (issue #1326) form their own cohort: rows recorded with a
    fixture match only the same fixture identity, never fixture-less lookups.

    ``workers`` defaults to the proven-serial argv label.  Unknown rows only
    feed an unknown-cohort lookup, never serial or explicit-count ones.
    """
    from .test_workers import argv_only_workers_label, row_workers_label

    ceiling = validate_timeout_ceiling(policy_ceiling_seconds, name="policy ceiling")
    cohort = workers or argv_only_workers_label(argv)
    normalized = (
        normalized_command_override
        if normalized_command_override is not None
        else normalize_test_command(argv, cwd=cwd)
    )
    fingerprint = (
        fingerprint_override
        if fingerprint_override is not None
        else environment_fingerprint(argv, cwd)
    )
    rows = load_runtime_memory(memory_dir) if memory_dir is not None else []
    current_manifest = build_input_manifest(argv, cwd)
    cutoff = (now or _utc_now()).astimezone(timezone.utc) - STALE_AFTER
    matching: list[dict] = []
    for row in rows:
        if row.get("normalized_command") != normalized or row.get("environment_fingerprint") != fingerprint:
            continue
        if row_workers_label(row) != cohort:
            continue
        if _fixture_identity(row.get("fixture")) != _fixture_identity(fixture):
            continue
        stamp = _timestamp(row.get("timestamp"))
        if stamp is None or stamp < cutoff:
            continue
        if row.get("input_manifest") != current_manifest:
            continue
        if not runtime_row_is_evidence(row):
            # A run refused as evidence (or a legacy row with no launch
            # state) is not trustworthy timing either (#989).
            continue
        matching.append(row)
    timestamped: list[tuple[datetime, int, dict]] = []
    for index, row in enumerate(matching):
        stamp = _timestamp(row.get("timestamp"))
        if stamp is not None:
            timestamped.append((stamp, index, row))
    timestamped.sort(key=lambda item: (item[0], item[1]))
    ordered = [row for _stamp, _index, row in timestamped]
    # MemoryHigh/PSI pressure can make a successful run unusually slow.  Keep
    # the gate operationally successful but do not let that sample inflate the
    # learned timeout recommendation.
    successes = [
        row for row in ordered
        if row.get("outcome") == "passed"
        and not bool(isinstance(row.get("containment"), dict) and row["containment"].get("pressure"))
        and isinstance(row.get("elapsed_seconds"), (int, float))
    ]
    success_values = [float(row["elapsed_seconds"]) for row in successes]
    latest_success = next(
        (
            float(row["elapsed_seconds"])
            for row in reversed(ordered)
            if row.get("outcome") == "passed"
            and not bool(isinstance(row.get("containment"), dict) and row["containment"].get("pressure"))
            and isinstance(row.get("elapsed_seconds"), (int, float))
        ),
        None,
    )
    unresolved: float | None = None
    for row in ordered:
        if row.get("outcome") == "timed_out" and isinstance(row.get("attempted_timeout_seconds"), (int, float)):
            unresolved = float(row["attempted_timeout_seconds"])
        elif row.get("outcome") == "passed":
            unresolved = None
    candidate = ceiling
    if success_values:
        candidate = max(0, _next_minute(max(1.25 * _nearest_rank(success_values, 0.95), latest_success + 60)))
    if unresolved is not None:
        candidate = max(candidate, _next_minute(max(1.5 * unresolved, unresolved + 300)))
    clamped = min(ceiling, candidate)
    freshness = "fresh" if matching else "unknown"
    confidence = "high" if len(success_values) >= 3 else ("sparse/low-confidence" if success_values else "unknown")
    insufficient = unresolved is not None and candidate > ceiling
    return RuntimeRecommendation(
        normalized, fingerprint, len(success_values),
        (float(median(success_values)) if success_values else None),
        (_nearest_rank(success_values, 0.95) if success_values else None),
        latest_success, unresolved, int(clamped), confidence, freshness, insufficient,
    )


def render_runtime_context(
    memory_dir: Path | None,
    *,
    commands: Iterable[Sequence[str]],
    cwd: Path,
    policy_ceiling_seconds: int,
    recommendations: Mapping[tuple[str, ...], RuntimeRecommendation] | None = None,
) -> str:
    lines: list[str] = []
    for command in list(commands)[:6]:
        key = tuple(str(item) for item in command)
        recommendation = recommendations.get(key) if recommendations is not None else None
        if recommendation is None:
            recommendation = recommend_timeout(
                memory_dir, argv=command, cwd=cwd,
                policy_ceiling_seconds=policy_ceiling_seconds,
            )
        lines.append(f"- Command: {recommendation.command}")
        if recommendation.successful_samples:
            lines.append(
                f"  Successful samples: {recommendation.successful_samples}; "
                f"median: {recommendation.median_seconds:.0f}s; upper estimate: {recommendation.p95_seconds:.0f}s; "
                f"freshness: {recommendation.freshness}; confidence: {recommendation.confidence}"
            )
        if recommendation.unresolved_timeout_seconds is not None:
            lines.append(f"  Last {recommendation.unresolved_timeout_seconds:.0f}s attempt timed out")
        lines.append(f"  Recommended whole-command timeout: {recommendation.recommended_timeout_seconds}s")
        if recommendation.ceiling_insufficient:
            lines.append("  Warning: ceiling insufficient for the unresolved timeout lower bound")
    return "\n".join(lines)


# Friendly aliases used by integrations and tests.
parse_test_invocation = parse_managed_test_invocation
record_observation = record_test_observation
recommend_test_timeout = recommend_timeout


# ---------------------------------------------------------------------------
# Pre-collection launch-failure classification (issue #1182)
# ---------------------------------------------------------------------------

PRE_COLLECTION_USAGE_REASON = (
    "pytest rejected its arguments before collecting any test (usage error)"
)
PRE_COLLECTION_NO_PYTEST_REASON = "the interpreter has no pytest module"


def _probe_args_clean(records: Sequence[Mapping[str, object]]) -> bool:
    """Whether a probe report positively shows a pre-parse, pre-test-code exit."""
    kinds = [record.get("kind") for record in records]
    if not kinds or kinds[0] != "loaded" or kinds.count("loaded") != 1:
        return False
    if kinds.count("args-seen") != 1 or kinds.count("final") != 1 or kinds[-1] != "final":
        return False
    if set(kinds) - {"loaded", "args-seen", "final"}:
        return False
    seen = next(record for record in records if record.get("kind") == "args-seen")
    for flag in ("doctest_requested", "early_plugin", "probe_blocked_later", "explicit_targets_unprovable"):
        if seen.get(flag) is not False:
            return False
    final = records[-1]
    return (
        final.get("invalid") is False
        and final.get("write_failures") == 0
        and final.get("vetoed") is False
        and final.get("parsed") is False
    )


def classify_pre_collection_launch_failure(
    argv: Sequence[str],
    returncode: int | None,
    scan: object | None,
    probe: object | None,
    independent_import_check: str | None,
    *,
    launch_eligibility: object | None,
    worker_sessions_observed: bool,
) -> str | None:
    """Return a reason when a direct-pytest run provably ran no test, else ``None``.

    The decision rests on positive, parent-observed provenance: a validated
    ``launch_eligibility`` for every route, plus the lifecycle probe report
    (usage errors) or an independent importability check (no pytest).  The
    whole-stream ``scan`` and the worker-session report are vetoes only; the
    absence of a marker is never proof.  Anything missing fails closed.
    """
    from .lifecycle_probe import PROBE_DISABLE_TOKENS, SCAN_MAX_LINES
    from .test_workers import classify_command

    if returncode is None or scan is None or launch_eligibility is None or worker_sessions_observed:
        return None
    tokens = [str(item) for item in argv]
    shape = classify_command(tokens)
    if shape.command_class != "direct-pytest" or shape.pytest_args_start is None:
        return None
    if getattr(scan, "collection_marker_seen", True) or getattr(scan, "lines", SCAN_MAX_LINES + 1) > SCAN_MAX_LINES:
        return None
    records = getattr(probe, "records", None) if probe is not None else None
    if records is None:
        return None
    # Route (a): usage error, proven by the probe.
    if returncode == 4:
        for index, token in enumerate(tokens):
            if token in {f"-pno:{PROBE_MODULE_NAME}", f"-p=no:{PROBE_MODULE_NAME}"} or (
                token == "-p" and index + 1 < len(tokens) and tokens[index + 1] in PROBE_DISABLE_TOKENS
            ):
                return None
        if (
            getattr(scan, "usage_error", False)
            and getattr(scan, "usage_line", False)
            and _probe_args_clean(records)
        ):
            return PRE_COLLECTION_USAGE_REASON
        return None
    # Route (c): no pytest.  Only a validated `-m pytest` launch with an empty
    # report and an independent importability check qualifies.
    if (
        returncode == 1
        and getattr(launch_eligibility, "shape", None) == "module"
        and len(records) == 0
        and getattr(scan, "no_module_pytest", False)
        and independent_import_check == "pytest-absent"
    ):
        return PRE_COLLECTION_NO_PYTEST_REASON
    return None


PROBE_MODULE_NAME = "_agent_loop_lifecycle_probe"


def classify_missing_pytest_bootstrap(
    diagnostic: str,
    independent_import_check: str | None,
    *,
    launch_eligibility: object | None,
) -> str | None:
    """Classify a failed inner bootstrap probe as a missing pytest (issue #1182).

    The launcher bootstrap probe already runs ``<python> -m pytest`` before the
    target and stops the run when pytest cannot be imported, so route (c) must
    also hold there.  It requires the same positive provenance: a parent-
    validated ``-m pytest`` launch eligibility, the probe's own
    ``No module named pytest`` diagnostic and the independent importability
    check reporting ``pytest-absent``.  Anything else is not classified.
    """
    if (
        launch_eligibility is not None
        and getattr(launch_eligibility, "shape", None) == "module"
        and independent_import_check == "pytest-absent"
        and re.search(r"No module named '?pytest'?\s*$", diagnostic.strip())
    ):
        return PRE_COLLECTION_NO_PYTEST_REASON
    return None
