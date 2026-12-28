"""Subprocess execution helpers for the agent loop."""

from __future__ import annotations

import contextlib
import errno
import os
import re
import select
import secrets
import signal
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

from .agent_executable import agent_executable_environment
from .containment import (
    ContainmentEvidence,
    ContainmentPolicy,
    InvocationHandle,
    cgroup_path_for_pid,
    evidence_for,
    sample_cgroup,
)
from .errors import AgentLoopError
from .worker_telemetry import ATTRIBUTION_ENV, ReservationTelemetry, attribution_environment
from .test_runtime import (
    INNER_EXEC_STATES,
    OVERLAP_REJECTED_EXIT_CODE,
    OVERLAP_REJECTED_MESSAGE,
    SUITE_START_REASONS,
    SUITE_START_STATES,
    WRAPPER_BOOTSTRAP_STATES,
    PROBE_DEADLINE_DIAGNOSTIC,
    acquire_command_lane,
    argv_is_transportable,
    command_lane_key,
    inner_launcher_identity_key,
    probe_inner_launcher,
    resolve_adopted_package_script,
    suite_start_reason_for_probe,
)
from .environment_addition import TestOutcomes, read_test_outcomes
from .test_workers import (
    CAVEAT_DESCENDANTS,
    WORKER_BUDGET_BUSY_EXIT_CODE,
    WORKER_BUDGET_REFUSED_EXIT_CODE,
    WorkerBudget,
    WorkerBudgetLock,
    WorkerDecision,
    analyze_worker_report,
    apply_worker_budget,
    HostWaitCancelled,
    host_sharing_enabled,
    host_wait_seconds,
    ENV_WORKER_RESERVATION,
    host_capacity,
    process_group_alive,
    terminate_process_group_descendants,
    worker_budget_busy_message,
    worker_lane_identity,
)
from .local_test_evidence import (
    EvidenceScope,
    ExecutionReferenceRegistry,
    TestBrokerServer,
    LocalTestEvidence,
    LocalTestObservation,
    EnvironmentIdentityRegistry,
    reconcile_test_observations,
    TreeAttribution,
)


@dataclass(frozen=True)
class ExecutableIdentity:
    path: str | None
    target: str | None
    entry_identity: tuple[int, int, int] | None
    target_identity: tuple[int, int, int] | None


@dataclass(frozen=True)
class ExecutionObservation:
    spawn_wall_time: float
    spawn_monotonic: float
    exit_monotonic: float
    elapsed_seconds: float
    before: ExecutableIdentity
    after: ExecutableIdentity
    interrupted: bool


@dataclass(frozen=True)
class CommandResult:
    args: list[str]
    cwd: Path
    stdout: str
    stderr: str
    returncode: int | None
    observation: ExecutionObservation | None = None
    capture_diagnostics: tuple[str, ...] = ()
    # The target command remains in ``args``.  When containment is active this
    # records the launcher separately so diagnostics never mistake systemd-run
    # for the provider executable.
    launcher_args: list[str] | None = None
    containment: ContainmentEvidence | None = None


@dataclass(frozen=True)
class BinaryCommandResult:
    """Small binary subprocess result used for immutable Git object reads."""

    args: list[str]
    cwd: Path
    stdout: bytes
    stderr: bytes = b""
    returncode: int | None = None


def _is_git_launch(cmd: Sequence[str]) -> bool:
    """Route any Git launch, bare or by path (including ``git.exe``), to the boundary."""
    return bool(cmd) and os.path.basename(cmd[0].replace("\\", "/")).lower() in {"git", "git.exe"}


def run_binary_capture(
    args: Sequence[str],
    *,
    cwd: Path,
    max_bytes: int | None = None,
    env: Mapping[str, str] | None = None,
    check: bool = True,
    timeout_seconds: float = 30.0,
) -> BinaryCommandResult:
    """Capture bytes without decoding them or following text-file semantics.

    ``max_bytes`` is enforced while reading from the child, rather than after
    an unbounded ``communicate()`` call.  stdout and stderr are drained by
    separate readers so a noisy Git diagnostic cannot deadlock a bounded
    object read.
    """
    if timeout_seconds <= 0:
        raise AgentLoopError("Binary command timeout must be positive.")
    cmd = [str(value) for value in args]
    pass_fds: tuple[int, ...] = ()
    protected_git = _is_git_launch(cmd)
    if protected_git:
        from .secure_git import local_command

        cmd, env, pass_fds = local_command(cmd[1:], environ=env, checkout=cwd)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=(env if protected_git else ({**os.environ, **env} if env is not None else None)),
        pass_fds=pass_fds,
    )
    assert proc.stdout is not None
    assert proc.stderr is not None
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def _read(stream, target: list[bytes], limit: int | None = None) -> None:
        remaining = None if limit is None else limit + 1
        while remaining is None or remaining > 0:
            chunk = stream.read(65536 if remaining is None else min(65536, remaining))
            if not chunk:
                break
            target.append(chunk)
            if remaining is not None:
                remaining -= len(chunk)
                if remaining <= 0:
                    proc.terminate()

    stdout_thread = threading.Thread(
        target=_read, args=(proc.stdout, stdout_chunks, max_bytes), daemon=True
    )
    stderr_thread = threading.Thread(target=_read, args=(proc.stderr, stderr_chunks), daemon=True)
    stdout_thread.start()
    stderr_thread.start()
    deadline = time.monotonic() + timeout_seconds
    timed_out = False
    while stdout_thread.is_alive() or stderr_thread.is_alive():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = True
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            break
        stdout_thread.join(timeout=min(0.05, remaining))
        stderr_thread.join(timeout=0)
    stdout_thread.join(timeout=1)
    stderr_thread.join(timeout=1)
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    stdout = b"".join(stdout_chunks)
    stderr = b"".join(stderr_chunks)
    result = BinaryCommandResult(cmd, cwd, stdout, stderr, proc.returncode)
    if timed_out:
        message = f"Command timed out after {timeout_seconds:g} seconds: {' '.join(cmd)}"
        if check:
            raise AgentLoopError(message)
        # Immutable-object reads use check=False so a hung Git process degrades
        # to an unavailable snapshot instead of aborting the agent turn.
        stderr = stderr + (message + "\n").encode("utf-8", "replace")
        return BinaryCommandResult(cmd, cwd, stdout, stderr, proc.returncode)
    if check and result.returncode != 0:
        raise AgentLoopError(
            f"Command failed with exit {result.returncode}: {' '.join(cmd)}\n"
            f"stderr: {stderr.decode('utf-8', 'replace')}"
        )
    return result


@dataclass(frozen=True)
class ForegroundTestResult:
    """Result of one visible, bounded foreground test command."""

    args: list[str]
    cwd: Path
    outcome: str
    returncode: int | None
    elapsed_seconds: float
    attempted_timeout_seconds: float | None
    output_tail: str = ""
    containment: ContainmentEvidence | None = None
    overlap_rejected: bool = False
    wrapper_bootstrap: str = "unknown"
    inner_exec: str = "not-attempted"
    suite_start: str = "not-started"
    diagnostic: str = ""
    health_provenance: str = "parent-runner"
    # Worker-budget evidence (issue #848).  ``args`` is the executed argv;
    # ``workers_cohort`` and ``worker_enforcement`` describe the top-level
    # runner only.
    workers_cohort: str | None = None
    worker_enforcement: str | None = None
    worker_caveats: tuple[str, ...] = ()
    worker_notices: tuple[str, ...] = ()
    descendants_terminated: int = 0
    # Issue #1182: a non-empty reason means the parent positively observed
    # that pytest exited before any test could run (see lifecycle_probe).
    # Only set when the caller asked for classification; the outcome and
    # returncode keep their ordinary values.
    pre_collection_launch_failure: str | None = None
    # Issue #1661: why a launched run's suite start stayed ``unknown``
    # (``unrecognized-launcher`` or ``probe-unavailable``).  Diagnostic only;
    # ``None`` whenever no probe decided it or the suite start is not unknown.
    suite_start_reason: str | None = None
    # Issue #2268: private per-test digests of a direct pytest run, ``None``
    # whenever they are missing or in doubt.  Never shown, logged or persisted.
    test_outcomes: TestOutcomes | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.wrapper_bootstrap not in WRAPPER_BOOTSTRAP_STATES:
            raise ValueError(f"unknown wrapper bootstrap state: {self.wrapper_bootstrap}")
        if self.inner_exec not in INNER_EXEC_STATES:
            raise ValueError(f"unknown inner exec state: {self.inner_exec}")
        if self.suite_start not in SUITE_START_STATES:
            raise ValueError(f"unknown suite start state: {self.suite_start}")
        if self.suite_start_reason is not None and (
            self.suite_start_reason not in SUITE_START_REASONS or self.suite_start != "unknown"
        ):
            raise ValueError(f"invalid suite start reason: {self.suite_start_reason}")

    @property
    def passed(self) -> bool:
        return self.outcome == "passed"


TEST_OUTPUT_DRAIN_GRACE_SECONDS = 0.25
# ``_terminate_process_group`` waits this long after SIGTERM before SIGKILL.
TERMINATION_GRACE_SECONDS = 2.0
# With an absolute deadline (#1326) the watchdog fires early enough that the
# SIGTERM grace, SIGKILL and the output drain all end by the deadline.
DEADLINE_TERMINATION_ALLOWANCE_SECONDS = TERMINATION_GRACE_SECONDS + TEST_OUTPUT_DRAIN_GRACE_SECONDS + 0.25


def _drain_nonblocking_test_output(
    stream,
    consume: Callable[[bytes], None],
    *,
    grace_seconds: float = TEST_OUTPUT_DRAIN_GRACE_SECONDS,
) -> None:
    """Drain currently available output without waiting for pipe EOF."""
    try:
        fd = stream.fileno()
        os.set_blocking(fd, False)
    except (AttributeError, OSError):
        return

    import select

    deadline = time.monotonic() + grace_seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        try:
            readable, _writable, _exceptional = select.select(
                [fd], [], [], min(remaining, 0.05)
            )
        except (OSError, ValueError):
            return
        if not readable:
            continue
        try:
            chunk = os.read(fd, 64 * 1024)
        except (BlockingIOError, InterruptedError):
            continue
        except OSError:
            return
        if not chunk:
            return
        consume(chunk)


def _close_held_fds(held_fds: tuple[int, int, int, int] | None) -> None:
    """Close broker handshake descriptors on every pre-exec failure path."""
    if held_fds is None:
        return
    for fd in held_fds:
        try:
            os.close(fd)
        except OSError:
            pass


class _ObservedLock:
    """A lock whose ownership is reported to a broker observer (issue #1653).

    The observer learns the exact moment this command holds or releases the
    command lane or the worker-budget lock, so a refusal can name the request
    that really holds it.  Every other attribute is delegated.
    """

    def __init__(
        self, lock: Any, kind: str, observer: Callable[[str, bool, str | None], None],
        key: str | None,
    ) -> None:
        self._lock = lock
        self._kind = kind
        self._observer = observer
        self._key = key
        self._released = False
        self._notify(True)

    def _notify(self, held: bool) -> None:
        try:
            self._observer(self._kind, held, self._key)
        except Exception:  # noqa: BLE001 - a diagnostic never changes locking
            pass

    def close(self) -> None:
        try:
            self._lock.close()
        finally:
            if not self._released:
                self._released = True
                self._notify(False)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lock, name)


def _observed(
    lock: Any, kind: str, observer: Callable[[str, bool, str | None], None] | None,
    key: str | None = None,
) -> Any:
    return lock if lock is None or observer is None else _ObservedLock(lock, kind, observer, key)


class _HeldTestLocks:
    """The command lane plus the optional worker-budget lock for one command.

    ``pre_release`` callbacks (issue #1653: a fixture's teardown and sweep)
    run before either lock is released, so an identical retry can never start
    while the old command's cleanup still runs.
    """

    def __init__(self, lane, worker_lock: WorkerBudgetLock | None, decision: WorkerDecision | None):
        self._lane = lane
        self._worker_lock = worker_lock
        self._decision = decision
        self.extra_cleanups: list[Callable[[], None]] = []
        self.pre_release: list[Callable[[], None]] = []

    def record_process_group(self, pgid: int) -> None:
        if self._worker_lock is not None:
            self._worker_lock.record_process_group(pgid)

    def _run_pre_release(self) -> None:
        """Run the pre-release cleanups once, before any lock leaves this holder."""
        pre_release, self.pre_release = self.pre_release, []
        for callback in pre_release:
            try:
                callback()
            except Exception:  # noqa: BLE001 - cleanup failure never strands a lock
                pass

    def retain_worker_lock_until_group_exits(self, pgid: int) -> None:
        # A retained lock is released by a watcher once the group is gone,
        # which may be before a fixture's teardown ends: finish the cleanup
        # first so no lock can be handed to a watcher mid-teardown (#1653).
        self._run_pre_release()
        if self._worker_lock is not None:
            self._worker_lock.hold_until_group_exits(pgid)
            self._worker_lock = None

    def retain_until_group_exits(self, pgid: int) -> None:
        """Keep both locks until no member of ``pgid`` survives (issue #1653)."""
        self.retain_worker_lock_until_group_exits(pgid)
        lane, self._lane = self._lane, None
        if lane is None:
            return

        def release_when_gone() -> None:
            try:
                while process_group_alive(pgid):
                    time.sleep(0.2)
            finally:
                lane.close()

        threading.Thread(
            target=release_when_gone, name=f"agent-loop-lane-hold-{pgid}", daemon=True,
        ).start()

    def close(self) -> None:
        try:
            self._run_pre_release()
            if self._worker_lock is not None:
                self._worker_lock.close()
        finally:
            try:
                if self._lane is not None:
                    self._lane.close()
            finally:
                try:
                    if self._decision is not None:
                        self._decision.cleanup()
                finally:
                    for cleanup in self.extra_cleanups:
                        cleanup()
                    self.extra_cleanups.clear()


def _cancelled_result(cmd, cwd, timeout_seconds, wrapper_bootstrap, health_provenance):
    return ForegroundTestResult(
        cmd, cwd, "cancelled", None, 0.0, timeout_seconds,
        "test command cancelled before launch (the owning turn ended)", None, False,
        wrapper_bootstrap, "not-attempted", "not-started",
        "test command cancelled before launch (the owning turn ended)", health_provenance,
    )


_UNRESOLVED_PACKAGE_SCRIPT: Any = object()


_SERIAL_WORKER_VALUES = frozenset({"0"})
_NO_XDIST_PLUGIN_VALUES = frozenset({"no:xdist", "no:xdist.plugin"})


def _argv_requests_serial_or_no_xdist(argv: Sequence[str]) -> bool:
    """True when a direct-pytest argv explicitly asks for no workers or no xdist.

    Scans only the pytest arguments (up to ``--``).  Used only to skip the
    xdist advisory (#1343); cohort labels keep their own semantics.
    """
    from .test_workers import classify_command

    tokens = [str(item) for item in argv]
    shape = classify_command(tokens)
    if shape.command_class != "direct-pytest" or shape.pytest_args_start is None:
        return False
    index = shape.pytest_args_start
    while index < len(tokens):
        token = tokens[index]
        if token == "--":
            break
        following = tokens[index + 1] if index + 1 < len(tokens) else None
        if token in {"-n", "--numprocesses"} and following in _SERIAL_WORKER_VALUES:
            return True
        if token.startswith("--numprocesses=") and token.split("=", 1)[1] in _SERIAL_WORKER_VALUES:
            return True
        if token.startswith("-n") and not token.startswith("--") and len(token) > 2 and token[2:].lstrip("=") in _SERIAL_WORKER_VALUES:
            return True
        if token == "-p" and following in _NO_XDIST_PLUGIN_VALUES:
            return True
        if token.startswith("-p") and not token.startswith("--") and len(token) > 2 and token[2:].lstrip("=") in _NO_XDIST_PLUGIN_VALUES:
            return True
        if token == "--dist" and following == "no":
            return True
        if token == "--dist=no":
            return True
        index += 1
    return False


def xdist_advisory_text(interpreter: str, timeout_seconds: float, env: Mapping[str, str]) -> str:
    """The non-authoritative missing-xdist advisory (#1343); predicts no single outcome."""
    from .test_runtime import ENV_TEST_PYTHON

    remedy = (
        "Use $AGENT_LOOP_TEST_PYTHON or ask the operator to configure --test-python"
        if str(env.get(ENV_TEST_PYTHON) or "").strip()
        else "Ask the operator to configure --test-python"
    )
    return (
        f"agent-loop: advisory: pytest-xdist could not be imported by {interpreter} in this "
        "command's launch context although the repository declares it. Depending on this "
        "command's arguments and its pytest configuration (argv, PYTEST_ADDOPTS, ini addopts), "
        f"pytest may run serially and exceed your shell limit or the {timeout_seconds:g}s "
        "watchdog, reject worker options such as -n, --dist or --tx with a usage error, or fail "
        f"while loading the xdist plugin. {remedy}; do not install into a system interpreter. "
        "This advisory is not test evidence."
    )


def _xdist_advisory(
    cmd: Sequence[str],
    spawn_environment: Mapping[str, str] | None,
    cwd: Path,
    timeout_seconds: float,
    *,
    worker_budget: WorkerBudget | None,
) -> str | None:
    """Return the advisory for a module launch whose context cannot import xdist.

    Only ``<python> [validated flags] -m pytest`` in an xdist-declaring
    repository is checked, and never an argv that explicitly asks for serial
    execution or disables xdist.  Never mutates its inputs; any doubt or
    exception means no advisory.
    """
    from .lifecycle_probe import XDIST_MISSING, launch_eligibility_for, module_launch_xdist_check
    from .test_workers import COHORT_SERIAL, detect_parallel_support, expected_workers_label, repository_root

    try:
        if _argv_requests_serial_or_no_xdist(cmd):
            return None
        eligibility = launch_eligibility_for(cmd, spawn_environment, cwd)
        if eligibility is None or eligibility.shape != "module":
            return None
        if not detect_parallel_support(repository_root(cwd)):
            return None
        label = expected_workers_label(
            cmd,
            budget=worker_budget.workers if worker_budget is not None else None,
            mode=worker_budget.enforcement if worker_budget is not None else None,
            parallel_default=True,
        )
        if label == COHORT_SERIAL:
            return None
        if module_launch_xdist_check(eligibility, cmd, spawn_environment, cwd) != XDIST_MISSING:
            return None
        values = spawn_environment if spawn_environment is not None else os.environ
        return xdist_advisory_text(" ".join(eligibility.invocation), timeout_seconds, values)
    except Exception:
        return None


def run_foreground_test(
    args: Sequence[str],
    *,
    reservation_telemetry: ReservationTelemetry | None = None,
    **kwargs: Any,
) -> ForegroundTestResult:
    """Run a foreground test command; see ``_run_foreground_test_body``.

    ``reservation_telemetry`` (#1107) records one attempt line for every
    command that obtained its command lane.  ``None`` changes nothing.
    """
    telemetry = reservation_telemetry if reservation_telemetry is not None else ReservationTelemetry.disabled()
    try:
        result = _run_foreground_test_body(args, reservation_telemetry=telemetry, **kwargs)
        telemetry.finish(result.outcome)
        return result
    except BaseException:
        if telemetry.begun:
            telemetry.set_outcome("error")
        raise
    finally:
        telemetry.emit()


def _run_foreground_test_body(
    args: Sequence[str],
    *,
    reservation_telemetry: ReservationTelemetry,
    cwd: Path,
    timeout_seconds: float,
    env: Mapping[str, str] | None = None,
    dry_run: bool = False,
    containment_policy: ContainmentPolicy | None = None,
    containment_role: str = "test-gate",
    environment_is_complete: bool = False,
    output_callback: Callable[[str], None] | None = None,
    echo_output: bool = True,
    cwd_fd: int | None = None,
    parent_cgroup_path: Path | None = None,
    process_started: Callable[[subprocess.Popen], None] | None = None,
    process_finished: Callable[[subprocess.Popen], None] | None = None,
    wrapper_bootstrap: str = "unknown",
    health_provenance: str = "parent-runner",
    worker_budget: WorkerBudget | None = None,
    worker_budget_resizer: Callable[[InvocationHandle], WorkerBudget] | None = None,
    worker_lock_root: Path | None = None,
    host_wait_cancel: Any = None,
    host_wait_heartbeat: Callable[[], None] | None = None,
    host_wait_notify: Callable[[str], None] | None = None,
    host_launch_guard: Callable[[], Any] | None = None,
    lock_holder_describer: Callable[[str, str | None], str | None] | None = None,
    lock_observer: Callable[[str, bool, str | None], None] | None = None,
    before_lock_release: Callable[[], None] | None = None,
    package_script: Any = _UNRESOLVED_PACKAGE_SCRIPT,
    classify_pre_collection: bool = False,
    absolute_deadline: float | None = None,
    post_admission_setup: Callable[[float], Any] | None = None,
) -> ForegroundTestResult:
    """Run a command in the foreground, teeing output and bounding its process group.

    ``package_script`` (issue #1294) is the one-per-request static resolution of
    an ``npm|pnpm|yarn run`` argv, adopted only when its resolved body is a
    recognized launcher; ``None`` means discarded/not a package script, and the
    default resolves here for direct callers.  An adopted resolution is the only
    input to worker policy, the probe and the launch: the package manager is
    never spawned and ``ForegroundTestResult.args`` is the exact spawned target
    (after launcher rebinding, excluding containment wrappers).  For every other
    run ``args`` stays the post-worker-policy argv in the caller's spelling,
    which can differ from the spawned process by launcher rebinding.

    ``classify_pre_collection`` (issue #1182) injects the lifecycle probe into a
    validated direct-pytest launcher and sets
    ``ForegroundTestResult.pre_collection_launch_failure`` when the run provably
    exited before any test could run.  Callers that do not consume the field
    (the configured gate) leave it off and see no argv or environment change.

    ``worker_budget`` enables the test-worker budget.  It is never read from
    ``env``: ``None`` means no injection, no plugin report and no worker-budget
    lock.  With a budget, the effective argv/env are resolved before the
    command lane and launcher probe; in clamp and refuse the per-invocation
    worker-budget lock is held until the target's process group is gone.

    ``absolute_deadline`` and ``post_admission_setup`` (issue #1326) default to
    ``None``, which leaves every fixture-less call unchanged.  The deadline is
    an absolute monotonic bound on host admission, the probes, the target
    watchdog and the drain.  The hook runs once host admission and the worker
    environment are settled and before the lifecycle and launcher probes; it
    returns a decision whose ``proceed`` is false to skip the target.  With a
    hook the launcher probe bypasses the per-invocation cache and the launcher
    identity is re-read immediately before the guarded spawn.

    ``lock_holder_describer`` (issue #1653) names the live holder of the lock
    (``"lane"`` or ``"worker-budget"``) this command was refused for;
    ``lock_observer`` reports when this command holds or releases each lock;
    ``before_lock_release`` runs (once) before either lock is released, after
    the post-admission hook was reached.  The broker passes all three.  Every refusal goes
    through ``notify`` so a broker client sees it in its own output.  When
    ``host_wait_cancel`` is set after launch, the target's whole process group
    is confirmed gone before the command lane is released.
    """
    requested_cmd = [str(value) for value in args]
    cmd = list(requested_cmd)
    started = time.monotonic()
    if dry_run:
        print(f"[dry-run] ({cwd}) {' '.join(cmd)}")
        return ForegroundTestResult(
            cmd, cwd, "passed", 0, 0.0, timeout_seconds,
            wrapper_bootstrap=wrapper_bootstrap, inner_exec="started", suite_start="unknown",
            health_provenance=health_provenance,
        )
    if not cmd:
        raise AgentLoopError("Test command is empty.")
    if package_script is _UNRESOLVED_PACKAGE_SCRIPT:
        package_script = resolve_adopted_package_script(
            requested_cmd,
            cwd=cwd,
            environment=(
                dict(env) if env is not None and environment_is_complete
                else ({**os.environ, **env} if env is not None else None)
            ),
        )
    # Frozen once: the resolved body (or the original argv) is what worker
    # policy, the probe, the launch and worker-report classification all use.
    policy_input = list(package_script.executed_argv) if package_script is not None else list(requested_cmd)
    cmd = list(policy_input)
    adopted_spawn: list[str] | None = None

    def notify(text: str) -> None:
        if output_callback is not None:
            output_callback(text + "\n")
        if echo_output or output_callback is None:
            print(text, file=sys.stderr, flush=True)

    tel = reservation_telemetry
    invocation_values = env if env is not None else os.environ
    handle: InvocationHandle | None = None
    decision: WorkerDecision | None = None
    worker_lock: WorkerBudgetLock | None = None
    spawn_environment = (
        dict(env)
        if env is not None and environment_is_complete
        else ({**os.environ, **env} if env is not None else None)
    )
    standalone_managed = (
        parent_cgroup_path is None
        and containment_policy is not None
        and containment_policy.mode != "off"
        and not invocation_values.get("AGENT_LOOP_INVOCATION_ID")
    )
    if worker_budget is not None:
        if standalone_managed:
            # Admit first so a standalone managed run is sized from the
            # admitted test-gate limits; the launcher binds to the effective
            # argv later under the same lease.
            handle = InvocationHandle.admit(
                containment_policy, role=containment_role, env=env
            )
            if worker_budget_resizer is not None:
                try:
                    worker_budget = worker_budget_resizer(handle)
                except BaseException:
                    handle.close()
                    raise
        base_environment = spawn_environment if spawn_environment is not None else dict(os.environ)
        try:
            decision = apply_worker_budget(
                cmd,
                base_environment,
                cwd,
                worker_budget,
            )
        except BaseException:
            if handle is not None:
                handle.close()
            raise
        if decision.refused:
            if handle is not None:
                handle.close()
            decision.cleanup()
            notify(decision.refused)
            return ForegroundTestResult(
                cmd, cwd, "worker-budget-refused", WORKER_BUDGET_REFUSED_EXIT_CODE,
                0.0, timeout_seconds, decision.refused, None, False,
                wrapper_bootstrap, "not-attempted", "not-started", decision.refused,
                health_provenance, worker_enforcement="refused",
            )
        for notice in decision.notices:
            notify(notice)
        cmd = list(decision.argv)
        spawn_environment = decision.env
    lane_identity = worker_lane_identity(requested_cmd, cwd=cwd) if worker_budget is not None else None
    lane_lock = acquire_command_lane(requested_cmd, cwd=cwd, env=env, identity=lane_identity)
    # The exact lane key (cwd, lane identity, invocation) lets the broker name
    # the request that really holds a refused lane (#1653).
    lane_key = command_lane_key(requested_cmd, cwd=cwd, env=env, identity=lane_identity)
    lane_lock = _observed(lane_lock, "lane", lock_observer, lane_key)
    if lane_lock is None:
        if handle is not None:
            handle.close()
        if decision is not None:
            decision.cleanup()
        message = refusal_with_holder(
            OVERLAP_REJECTED_MESSAGE, lock_holder_describer, "lane", lane_key,
        )
        notify(message)
        return ForegroundTestResult(
            cmd, cwd, "overlap-rejected", OVERLAP_REJECTED_EXIT_CODE,
            0.0, timeout_seconds, message, None, True,
            wrapper_bootstrap, "not-attempted", "not-started", message,
            health_provenance,
        )
    if classify_pre_collection and package_script is None:
        # Issue #1343: a non-authoritative xdist advisory, delivered before
        # host admission.  Its time never consumes the target's watchdog.
        check_started = time.monotonic()
        advisory = _xdist_advisory(
            cmd, spawn_environment, cwd, timeout_seconds, worker_budget=worker_budget,
        )
        started += time.monotonic() - check_started
        if advisory is not None:
            (host_wait_notify or notify)(advisory)
    tel.begin(worker_budget.workers if worker_budget is not None else None)
    if worker_budget is not None and worker_budget.enforcing:
        worker_lock, lock_problem = WorkerBudgetLock.acquire(
            invocation_id=invocation_values.get("AGENT_LOOP_INVOCATION_ID"),
            cwd=cwd,
            root=worker_lock_root,
        )
        worker_lock = _observed(worker_lock, "worker-budget", lock_observer)
        if worker_lock is None:
            tel.set_outcome("invocation-busy")
            lane_lock.close()
            if handle is not None:
                handle.close()
            if decision is not None:
                decision.cleanup()
            message = refusal_with_holder(
                worker_budget_busy_message(worker_budget, lock_problem), lock_holder_describer,
                "worker-budget",
            )
            notify(message)
            return ForegroundTestResult(
                cmd, cwd, "worker-budget-busy", WORKER_BUDGET_BUSY_EXIT_CODE,
                0.0, timeout_seconds, message, None, True,
                wrapper_bootstrap, "not-attempted", "not-started", message,
                health_provenance,
            )
        if host_wait_cancel is not None and host_wait_cancel.is_set():
            # Issue #1653: the client was lost (or the broker stopped) while
            # this command took its locks; nothing launches.
            tel.set_outcome("cancelled")
            worker_lock.close()
            lane_lock.close()
            if handle is not None:
                handle.close()
            if decision is not None:
                decision.cleanup()
            return _cancelled_result(cmd, cwd, timeout_seconds, wrapper_bootstrap, health_provenance)
        if host_sharing_enabled(invocation_values):
            # Issue #987/#1108: other loops on this host share one worker pool.
            # The run asks for its full budget and waits (bounded) for it; on
            # timeout it degrades to the free workers.  Host capacity never
            # reaches the coder as a refusal.
            capacity = host_capacity(worker_budget)
            # Admission notices use the bounded notice callback so a client
            # that stopped reading cannot delay admission or shutdown.
            admission_notify = host_wait_notify or notify
            bound, bound_notice = host_wait_seconds(invocation_values)
            if bound_notice:
                admission_notify(bound_notice)
            if absolute_deadline is not None:
                # Admission can never consume the time reserved after it.
                bound = max(0.0, min(bound, absolute_deadline - time.monotonic()))
            try:
                wait = worker_lock.wait_for_host_workers(
                    worker_budget.workers,
                    capacity,
                    wait_seconds=bound,
                    notify=notify,
                    wait_notify=admission_notify,
                    heartbeat=host_wait_heartbeat,
                    cancel=host_wait_cancel,
                    on_wait_start=tel.wait_started,
                )
            except HostWaitCancelled:
                tel.set_outcome("cancelled")
                worker_lock.close()
                lane_lock.close()
                if handle is not None:
                    handle.close()
                if decision is not None:
                    decision.cleanup()
                return _cancelled_result(
                    cmd, cwd, timeout_seconds, wrapper_bootstrap, health_provenance,
                )
            except BaseException:
                worker_lock.close()
                lane_lock.close()
                if handle is not None:
                    handle.close()
                if decision is not None:
                    decision.cleanup()
                raise
            granted = wait.granted
            tel.waited(
                wait.waited_seconds, bound, wait.timed_out, wait.oversubscribed,
                wait.accounting_unavailable,
            )
            tel.decision(capacity=capacity.describe(), others=worker_lock.last_others)
            tel.reserved(granted, worker_lock.reservation)
            if wait.oversubscribed:
                tel.set_outcome("oversubscribed")
            elif granted < worker_budget.workers:
                tel.set_outcome("degraded")
            else:
                tel.set_outcome("granted")
            if granted < worker_budget.workers:
                admission_notify(
                    f"agent-loop worker budget: waited {wait.waited_seconds:.0f} s (limit {bound:g} s) "
                    f"for the shared test-worker pool ({capacity.describe()}); this command runs "
                    f"with {granted} worker(s) instead of {worker_budget.workers}"
                    + (" (oversubscribed)" if wait.oversubscribed else "")
                )
            elif wait.timed_out:
                admission_notify(
                    f"agent-loop worker budget: waited {wait.waited_seconds:.0f} s (limit {bound:g} s) "
                    f"for the shared test-worker pool ({capacity.describe()}); proceeding alongside "
                    f"the other run with the full {granted} worker(s)"
                )
            if granted < worker_budget.workers:
                assert decision is not None
                decision.cleanup()
                try:
                    decision = apply_worker_budget(
                        policy_input,
                        base_environment,
                        cwd,
                        worker_budget,
                        host_cap=granted,
                    )
                except BaseException:
                    worker_lock.close()
                    lane_lock.close()
                    if handle is not None:
                        handle.close()
                    raise
                if decision.refused:
                    # Only a configured-budget refusal (e.g. -n above the budget).
                    worker_lock.close()
                    lane_lock.close()
                    if handle is not None:
                        handle.close()
                    decision.cleanup()
                    notify(decision.refused)
                    return ForegroundTestResult(
                        cmd, cwd, "worker-budget-refused", WORKER_BUDGET_REFUSED_EXIT_CODE,
                        0.0, timeout_seconds, decision.refused, None, False,
                        wrapper_bootstrap, "not-attempted", "not-started", decision.refused,
                        health_provenance, worker_enforcement="refused",
                    )
                cmd = list(decision.argv)
                spawn_environment = decision.env
            if worker_lock.reservation_token is not None and spawn_environment is not None:
                spawn_environment = {
                    **spawn_environment, ENV_WORKER_RESERVATION: worker_lock.reservation_token,
                }
            # The command's own timeout bounds only the target, not the wait.
            started = time.monotonic()
    # Command lane first, worker-budget lock second; every later release
    # path closes both in reverse order.
    lane_lock = _HeldTestLocks(lane_lock, worker_lock, decision)
    if before_lock_release is not None:
        lane_lock.pre_release.append(before_lock_release)
    selector = None
    inherited_scope = False
    inherited_cgroup: Path | None = None
    before_cgroup: dict[str, object] = {}
    last_cgroup: dict[str, object] = {}
    target_exec_error = False
    proc: subprocess.Popen[bytes] | None = None
    inner_probe_state = "unknown"
    inner_probe_reason: str | None = None
    held_fds: tuple[int, int, int, int] | None = None
    probe_setup = None
    launch_source = cmd
    try:
        if host_wait_cancel is not None and host_wait_cancel.is_set():
            if handle is not None:
                handle.close()
            lane_lock.close()
            tel.set_outcome("cancelled")
            return _cancelled_result(cmd, cwd, timeout_seconds, wrapper_bootstrap, health_provenance)
        if post_admission_setup is not None:
            setup_decision = post_admission_setup(
                absolute_deadline if absolute_deadline is not None else started + timeout_seconds
            )
            if not setup_decision.proceed:
                if handle is not None:
                    handle.close()
                lane_lock.close()
                if setup_decision.action == "cancel":
                    tel.set_outcome("cancelled")
                    return _cancelled_result(
                        cmd, cwd, timeout_seconds, wrapper_bootstrap, health_provenance,
                    )
                reason = str(setup_decision.reason or "fixture setup did not succeed")
                return ForegroundTestResult(
                    cmd, cwd, "timed_out" if setup_decision.action == "timed_out" else "failed",
                    None, time.monotonic() - started, timeout_seconds, reason, None, False,
                    wrapper_bootstrap, "not-attempted", "not-started", reason, health_provenance,
                )
        if classify_pre_collection and package_script is None:
            from .lifecycle_probe import prepare_lifecycle_probe

            probe_setup = prepare_lifecycle_probe(
                cmd, spawn_environment, cwd, deadline=absolute_deadline,
            )
            if probe_setup is not None:
                lane_lock.extra_cleanups.append(probe_setup.cleanup)
                launch_source = list(probe_setup.argv)
                spawn_environment = probe_setup.env
        # Probe before allocating containment leases or broker handshake pipes.
        # The probe receives exactly the environment that the real target will
        # receive, including the ambient environment for partial overlays.
        inner_probe = probe_inner_launcher(
            launch_source,
            cwd=cwd,
            environment=spawn_environment,
            environment_is_complete=spawn_environment is not None,
            cancel=host_wait_cancel,
            package_script=package_script,
            deadline=absolute_deadline,
            use_cache=post_admission_setup is None,
        )
        if host_wait_cancel is not None and host_wait_cancel.is_set():
            if handle is not None:
                handle.close()
            lane_lock.close()
            tel.set_outcome("cancelled")
            return _cancelled_result(
                cmd, cwd, timeout_seconds, wrapper_bootstrap, health_provenance,
            )
        inner_probe_state = inner_probe.state
        inner_probe_reason = suite_start_reason_for_probe(inner_probe)
        if absolute_deadline is not None and (
            inner_probe.diagnostic == PROBE_DEADLINE_DIAGNOSTIC
            or time.monotonic() >= absolute_deadline
        ):
            # Issue #1326: a truncated probe is not authentication; the target
            # is never spawned and the caller keeps its teardown reserve.
            if handle is not None:
                handle.close()
            lane_lock.close()
            return ForegroundTestResult(
                cmd, cwd, "timed_out", None, time.monotonic() - started,
                timeout_seconds, PROBE_DEADLINE_DIAGNOSTIC, None, False,
                wrapper_bootstrap, "not-attempted", "not-started", PROBE_DEADLINE_DIAGNOSTIC,
                health_provenance,
            )
        if post_admission_setup is not None and inner_probe.state != "verified" and inner_probe.state != "failed":
            # Issue #1326: a fixture target runs only after the post-setup
            # context was authenticated; any unknown verdict (unrecognized
            # launcher, unavailable probe containment, a cancelled follower)
            # skips the target and leaves teardown to the caller.
            if handle is not None:
                handle.close()
            lane_lock.close()
            reason = f"fixture inner launcher not authenticated after setup: {inner_probe.diagnostic}"
            return ForegroundTestResult(
                cmd, cwd, "launch-failed", None, time.monotonic() - started,
                timeout_seconds, reason, None, False,
                wrapper_bootstrap, "not-attempted", "not-started", reason, health_provenance,
            )
        if inner_probe.state == "failed":
            missing_pytest = None
            if probe_setup is not None:
                # Issue #1326: the optional diagnostic stays inside the
                # fixture allocation (None for fixture-less runs).
                missing_pytest = _classify_missing_pytest_bootstrap(
                    cmd, probe_setup, inner_probe.diagnostic, cwd, absolute_deadline,
                )
            if handle is not None:
                handle.close()
            lane_lock.close()
            if missing_pytest is not None:
                # The target never ran, but the parent proved pytest is absent
                # from a validated interpreter: non-evidence, failing exit code.
                return ForegroundTestResult(
                    cmd, cwd, "failed", 1, time.monotonic() - started,
                    timeout_seconds, inner_probe.diagnostic, None, False,
                    wrapper_bootstrap, "started", "not-started", inner_probe.diagnostic,
                    health_provenance, pre_collection_launch_failure=missing_pytest,
                )
            return ForegroundTestResult(
                cmd, cwd, "launch-failed", None, time.monotonic() - started,
                timeout_seconds, inner_probe.diagnostic, None, False,
                wrapper_bootstrap, "failed", "not-started", inner_probe.diagnostic,
                health_provenance,
            )
        suite_start = "verified" if inner_probe.state == "verified" else "unknown"
        # A verified probe only vouches for the argv it authenticated; spawn
        # that exact argv (e.g. the canonical system ``env``) instead of
        # re-resolving a mutable spelling.  ``cmd`` stays the reported command.
        launch_cmd = (
            list(inner_probe.launch_argv)
            if inner_probe.state == "verified" and inner_probe.launch_argv
            else launch_source
        )
        if probe_setup is not None and list(launch_cmd) != list(launch_source):
            # Launcher rebinding changed the argv the probe was validated for.
            probe_setup = None
        if package_script is not None:
            # An adopted resolution never spawns the package manager.
            assert launch_cmd, "adopted package script has no launch argv"
            if not argv_is_transportable(launch_cmd):
                # Worker policy or launcher rebinding grew the argv past what the
                # bounded executed-argv transport can carry losslessly: refuse
                # before spawning rather than record a truncated executed argv.
                reason = "resolved package-script argv exceeds the executed-argv transport bounds"
                if handle is not None:
                    handle.close()
                lane_lock.close()
                return ForegroundTestResult(
                    cmd, cwd, "launch-failed", None, time.monotonic() - started,
                    timeout_seconds, reason, None, False,
                    wrapper_bootstrap, "failed", "not-started", reason,
                    health_provenance,
                )
            adopted_spawn = list(launch_cmd)
        pass_fds: tuple[int, ...] = ()
        if parent_cgroup_path is not None:
            ready_read, ready_write = os.pipe()
            release_read, release_write = os.pipe()
            held_fds = (ready_read, ready_write, release_read, release_write)
            pass_fds = (ready_write, release_read)
            spawn_cmd = [
                sys.executable,
                "-m",
                "coding_review_agent_loop.containment",
                "--held-exec",
                "--ready-fd",
                str(ready_write),
                "--release-fd",
                str(release_read),
                "--",
                *launch_cmd,
            ]
        elif containment_policy is not None and containment_policy.mode != "off":
            # An explicit caller environment takes precedence; when it is
            # omitted, the wrapper's actual ambient environment determines
            # whether this is already inside an orchestrated invocation.
            if invocation_values.get("AGENT_LOOP_INVOCATION_ID"):
                # A test wrapper launched from an already-contained agent is a
                # descendant of that scope.  Keep it in the inherited cgroup
                # instead of creating a sibling scope which could escape the
                # parent's aggregate ceiling.
                inherited_scope = True
                inherited_cgroup = cgroup_path_for_pid(os.getpid())
                spawn_cmd = launch_cmd
            else:
                try:
                    if handle is None:
                        handle = InvocationHandle.prepare(
                            containment_policy, role=containment_role, target_argv=launch_cmd, env=env
                        )
                    else:
                        handle.bind_target(launch_cmd)
                except BaseException:
                    if handle is not None:
                        handle.close()
                    lane_lock.close()
                    raise
                spawn_cmd = list(handle.launcher_argv)
                # The scope shim must inherit the supervisor pipe (#1092).
                pass_fds = (*pass_fds, *getattr(handle, "pass_fds", ()))
        else:
            spawn_cmd = launch_cmd
        spawn_cwd: str | Path = cwd
        spawn_preexec: Callable[[], None] | None = None
        if cwd_fd is not None:
            # Python's subprocess cwd parameter does not accept an fd on all
            # supported versions. fchdir runs before exec while the validated
            # directory handle is still private to this parent process.
            spawn_cwd = "/"
            spawn_preexec = lambda fd=cwd_fd: os.fchdir(fd)
        if post_admission_setup is not None and inner_probe.identity:
            # Issue #1326: a fixture process may change the launcher context
            # after the post-setup probe authenticated it.
            current_identity = inner_launcher_identity_key(
                launch_source, cwd=cwd, environment=spawn_environment,
                environment_is_complete=spawn_environment is not None,
                package_script=package_script,
            )
            if current_identity != inner_probe.identity:
                if handle is not None:
                    handle.close()
                _close_held_fds(held_fds)
                lane_lock.close()
                reason = "launcher changed after authentication"
                return ForegroundTestResult(
                    cmd, cwd, "launch-failed", None, time.monotonic() - started,
                    timeout_seconds, reason, None, False,
                    wrapper_bootstrap, "not-attempted", "not-started", reason, health_provenance,
                )
        anchor = worker_lock.launch_anchor() if worker_lock is not None else None
        if anchor is not None:
            # Issue #987: the child keeps the reservation live from fork
            # until it has recorded its own process group.
            anchor_fd, anchor_preexec = anchor
            pass_fds = (*pass_fds, anchor_fd)
            chdir_preexec = spawn_preexec

            def spawn_preexec(chdir=chdir_preexec, anchor=anchor_preexec) -> None:
                if chdir is not None:
                    chdir()
                anchor()
        try:
            # Issue #1108: a broker stop must either see the registered
            # process or stop this launch; the guard covers exactly the final
            # cancel check, Popen and process registration (nothing blocking).
            with (host_launch_guard() if host_launch_guard is not None else contextlib.nullcontext()):
                launch_expired = (
                    absolute_deadline is not None
                    and time.monotonic() >= absolute_deadline - DEADLINE_TERMINATION_ALLOWANCE_SECONDS
                )
                if host_wait_cancel is not None and host_wait_cancel.is_set():
                    cancelled_before_launch = True
                    proc = None
                elif launch_expired:
                    # Issue #1326: the target's termination allocation no
                    # longer fits before the deadline; never launch it.
                    cancelled_before_launch = False
                    proc = None
                else:
                    cancelled_before_launch = False
                    proc = subprocess.Popen(
                        spawn_cmd,
                        cwd=spawn_cwd,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=False,
                        bufsize=0,
                        start_new_session=True,
                        env=spawn_environment,
                        preexec_fn=spawn_preexec,
                        pass_fds=pass_fds,
                    )
                    if process_started is not None:
                        process_started(proc)
            if proc is None and not cancelled_before_launch:
                if handle is not None:
                    handle.close()
                _close_held_fds(held_fds)
                lane_lock.close()
                reason = "test target not launched: its termination allowance no longer fits before the deadline"
                return ForegroundTestResult(
                    cmd, cwd, "timed_out", None, time.monotonic() - started,
                    timeout_seconds, reason, None, False,
                    wrapper_bootstrap, "not-attempted", "not-started", reason, health_provenance,
                )
            if cancelled_before_launch:
                if handle is not None:
                    handle.close()
                _close_held_fds(held_fds)
                lane_lock.close()
                tel.set_outcome("cancelled")
                return _cancelled_result(
                    cmd, cwd, timeout_seconds, wrapper_bootstrap, health_provenance,
                )
        except OSError as exc:
            if handle is not None:
                handle.close()
            _close_held_fds(held_fds)
            lane_lock.close()
            return ForegroundTestResult(
                cmd, cwd, "launch-failed", None, time.monotonic() - started,
                timeout_seconds, str(exc), None, False,
                wrapper_bootstrap, "failed", "not-started", str(exc), health_provenance,
            )
        tel.target_started()
        lane_lock.record_process_group(proc.pid)
        if held_fds is not None:
            ready_read, ready_write, release_read, release_write = held_fds
            os.close(ready_write)
            os.close(release_read)
            handshake_cancelled = False
            handshake_expired = False
            launcher_changed = False
            # Issue #1326: with an absolute deadline the held target may only be
            # released while its termination allowance still fits before it.
            release_by = (
                absolute_deadline - DEADLINE_TERMINATION_ALLOWANCE_SECONDS
                if absolute_deadline is not None else None
            )
            try:
                ready = []
                handshake_deadline = time.monotonic() + 5.0
                if release_by is not None:
                    handshake_deadline = min(handshake_deadline, release_by)
                while not ready and time.monotonic() < handshake_deadline:
                    if host_wait_cancel is not None and host_wait_cancel.is_set():
                        break
                    ready, _, _ = select.select(
                        [ready_read], [], [], max(0.0, min(0.05, handshake_deadline - time.monotonic())),
                    )
                if not ready and release_by is not None and time.monotonic() >= release_by:
                    raise _HandshakeExpired("held child was not ready before the request deadline")
                if not ready or os.read(ready_read, 1) != b"1":
                    raise AgentLoopError("broker test child did not reach the containment handshake")
                (parent_cgroup_path / "cgroup.procs").write_text(str(proc.pid), encoding="ascii")
                attached = cgroup_path_for_pid(proc.pid)
                if attached is None or attached.resolve() != parent_cgroup_path.resolve():
                    raise AgentLoopError("broker test child could not be verified in the coder cgroup")
                # Issue #1108: release is the moment the target starts, so it
                # is synchronised with stop() through the same launch guard.
                # Either stop() already set the event (nothing is released) or
                # the release lands first and stop() then terminates the child.
                with (host_launch_guard() if host_launch_guard is not None else contextlib.nullcontext()):
                    if host_wait_cancel is not None and host_wait_cancel.is_set():
                        raise AgentLoopError("broker shutdown before the held child was released")
                    if release_by is not None and time.monotonic() >= release_by:
                        raise _HandshakeExpired("held child release would pass the request deadline")
                    if post_admission_setup is not None and inner_probe.identity:
                        # Issue #1326: a fixture process may retarget the
                        # launcher while the held child waits for readiness.
                        if inner_launcher_identity_key(
                            launch_source, cwd=cwd, environment=spawn_environment,
                            environment_is_complete=spawn_environment is not None,
                            package_script=package_script,
                        ) != inner_probe.identity:
                            raise _LauncherChangedBeforeRelease("launcher changed after authentication")
                    os.write(release_write, b"1")
            except BaseException as handshake_error:
                _terminate_process_group(proc)
                # A broker stop that ended the held child before its release
                # means the target never executed: complete as cancelled.
                if isinstance(handshake_error, _HandshakeExpired):
                    handshake_expired = True
                elif isinstance(handshake_error, _LauncherChangedBeforeRelease):
                    launcher_changed = True
                elif (
                    isinstance(handshake_error, (OSError, AgentLoopError))
                    and host_wait_cancel is not None
                    and host_wait_cancel.is_set()
                ):
                    handshake_cancelled = True
                else:
                    raise
            finally:
                os.close(ready_read)
                os.close(release_write)
            if launcher_changed:
                # The held target was never released into a changed launcher.
                if handle is not None:
                    handle.close()
                if process_finished is not None:
                    process_finished(proc)
                lane_lock.close()
                reason = "launcher changed after authentication"
                return ForegroundTestResult(
                    cmd, cwd, "launch-failed", None, time.monotonic() - started,
                    timeout_seconds, reason, None, False,
                    wrapper_bootstrap, "not-attempted", "not-started", reason, health_provenance,
                )
            if handshake_expired:
                # The target was never released: no execution, no evidence.
                if handle is not None:
                    handle.close()
                if process_finished is not None:
                    process_finished(proc)
                lane_lock.close()
                reason = "held test child not released before the request deadline"
                return ForegroundTestResult(
                    cmd, cwd, "timed_out", None, time.monotonic() - started,
                    timeout_seconds, reason, None, False,
                    wrapper_bootstrap, "not-attempted", "not-started", reason, health_provenance,
                )
            if handshake_cancelled:
                if handle is not None:
                    handle.close()
                if process_finished is not None:
                    process_finished(proc)
                lane_lock.close()
                tel.set_outcome("cancelled")
                return _cancelled_result(
                    cmd, cwd, timeout_seconds, wrapper_bootstrap, health_provenance,
                )
        if handle is not None and handle.managed:
            handle.refresh_report()
            before_cgroup = sample_cgroup(handle.cgroup_path, handle.capabilities)
            last_cgroup = dict(before_cgroup)
    except BaseException as exc:
        if handle is not None:
            handle.close()
        if not isinstance(exc, (OSError, AgentLoopError)):
            _close_held_fds(held_fds)
            if proc is not None and process_finished is not None:
                process_finished(proc)
            lane_lock.close()
            raise
        if held_fds is not None:
            for fd in held_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if proc is not None and process_finished is not None:
            process_finished(proc)
        lane_lock.close()
        raise AgentLoopError(f"Could not start test command: {exc}") from exc

    tail: deque[str] = deque(maxlen=80)
    pending = ""
    pre_collection_scan = None
    if classify_pre_collection:
        from .lifecycle_probe import PreCollectionScan

        pre_collection_scan = PreCollectionScan()

    def consume(data: bytes, *, final: bool = False) -> None:
        nonlocal pending
        text = pending + data.decode("utf-8", errors="replace")
        lines = text.splitlines(keepends=True)
        if not final and lines and not lines[-1].endswith(("\n", "\r")):
            pending = lines.pop()
        else:
            pending = ""
        for line in lines:
            if echo_output:
                print(line, end="", flush=True)
            if output_callback is not None:
                output_callback(line)
            if pre_collection_scan is not None:
                pre_collection_scan.feed(line)
            tail.extend(line.splitlines())
        if final and pending:
            if echo_output:
                print(pending, end="", flush=True)
            if output_callback is not None:
                output_callback(pending)
            if pre_collection_scan is not None:
                pre_collection_scan.feed(pending)
            tail.extend(pending.splitlines())
            pending = ""

    timed_out = False
    interrupted = False
    watchdog_deadline = started + timeout_seconds
    if absolute_deadline is not None:
        watchdog_deadline = min(
            watchdog_deadline, absolute_deadline - DEADLINE_TERMINATION_ALLOWANCE_SECONDS,
        )
    post_termination_deadline: float | None = None
    cancelled_while_running = False
    try:
        # A selector keeps output flowing to the terminal while allowing the
        # monotonic watchdog to fire even when the child is quiet.
        import selectors

        selector = selectors.DefaultSelector()
        assert proc.stdout is not None
        selector.register(proc.stdout, selectors.EVENT_READ)
        while True:
            if handle is not None and handle.managed:
                handle.refresh_report()
                last_cgroup.update(sample_cgroup(handle.cgroup_path, handle.capabilities))
            now = time.monotonic()
            if (
                not cancelled_while_running
                and host_wait_cancel is not None
                and host_wait_cancel.is_set()
                and proc.poll() is None
            ):
                # Issue #1653: the broker lost this request's client (or is
                # stopping).  Stop the whole group as the watchdog would; the
                # broker never reports the run as evidence.
                cancelled_while_running = True
                if handle is not None:
                    handle.terminate()
                terminate_process_group_fully(proc.pid, proc=proc)
                post_termination_deadline = time.monotonic() + TEST_OUTPUT_DRAIN_GRACE_SECONDS
            elif proc.poll() is None and now >= watchdog_deadline:
                timed_out = True
                # Once the watchdog fires, output draining must not extend the
                # command beyond this absolute deadline.  This also covers a
                # reaped direct child whose descendants retain the pipe and
                # continue producing readable output.
                post_termination_deadline = (
                    watchdog_deadline + TEST_OUTPUT_DRAIN_GRACE_SECONDS
                )
                if handle is not None:
                    handle.terminate()
                _terminate_process_group(proc)
            elif proc.poll() is not None and post_termination_deadline is None:
                # A normally exiting child can also leave a descendant with a
                # live pipe.  Allow a short drain, but never past the command's
                # watchdog-plus-grace absolute bound.
                post_termination_deadline = min(
                    watchdog_deadline + TEST_OUTPUT_DRAIN_GRACE_SECONDS,
                    now + TEST_OUTPUT_DRAIN_GRACE_SECONDS,
                )
            if (
                post_termination_deadline is not None
                and now >= post_termination_deadline
            ):
                break
            wait_seconds = 0.1
            if post_termination_deadline is not None:
                wait_seconds = min(
                    wait_seconds,
                    max(0.0, post_termination_deadline - time.monotonic()),
                )
            events = selector.select(wait_seconds)
            for key, _mask in events:
                chunk = os.read(key.fileobj.fileno(), 64 * 1024)
                if chunk:
                    consume(chunk)
                else:
                    try:
                        selector.unregister(key.fileobj)
                    except Exception:  # pragma: no cover - selector cleanup varies by platform
                        pass
            if proc.poll() is not None and not selector.get_map():
                break
            if proc.poll() is not None and not events:
                # Give a closed pipe one final non-blocking drain opportunity.
                break
        if proc.poll() is None:
            if handle is not None:
                handle.terminate()
            _terminate_process_group(proc)
        returncode = proc.wait()
    except KeyboardInterrupt:
        interrupted = True
        if handle is not None:
            handle.terminate()
        _terminate_process_group(proc)
        returncode = proc.wait()
    finally:
        tel.target_finished()
        if process_finished is not None:
            process_finished(proc)
        if selector is not None:
            selector.close()
        if proc.stdout is not None:
            # A descendant may retain the inherited write end after the direct
            # child is reaped. Never use read-to-EOF here: it would defeat the
            # watchdog. Drain only what becomes available during a short grace.
            remaining_drain_grace = TEST_OUTPUT_DRAIN_GRACE_SECONDS
            if post_termination_deadline is not None:
                remaining_drain_grace = max(
                    0.0, post_termination_deadline - time.monotonic()
                )
            _drain_nonblocking_test_output(
                proc.stdout, consume, grace_seconds=remaining_drain_grace
            )
            consume(b"", final=True)
            proc.stdout.close()
        elapsed = time.monotonic() - started
    evidence = None
    if handle is not None:
        report = handle.refresh_report()
        if handle.managed and report is None:
            handle.diagnostics += ("no authoritative target shim report; launcher failure",)
        if handle.managed and report is not None and report.state == "target-exec-error":
            target_exec_error = True
            handle.target_exec_errno = report.errno_value
            handle.diagnostics += (
                f"target exec failed ({report.errno_value}): {report.error or 'unknown error'}",
            )
        handle.refresh_resource_status()
        final_cgroup = {
            **last_cgroup,
            **sample_cgroup(handle.cgroup_path, handle.capabilities),
        }
        cleanup_confirmed = _confirm_containment_empty(handle)
        # A scope may disappear during confirm_empty after systemd has recorded
        # its terminal result. Keep the pre-cleanup cgroup sample and refresh
        # the unit result once more for OOM/resource diagnostics.
        handle.refresh_resource_status()
        evidence = evidence_for(
            handle, before_cgroup, {
                **final_cgroup,
            },
            cleanup_confirmed=cleanup_confirmed,
        )
        handle.close()
        if handle.managed and report is None and returncode == 0:
            returncode = 1
    elif inherited_scope:
        inherited_after = sample_cgroup(inherited_cgroup)
        evidence = ContainmentEvidence(
            backend=("systemd-cgroup-v2-inherited" if inherited_cgroup is not None else "process-group-inherited"),
            cgroup_path=str(inherited_cgroup) if inherited_cgroup is not None else None,
            aggregate_limits=containment_policy.aggregate if containment_policy is not None else None,
            child_limits=(containment_policy.role_limits(containment_role) if containment_policy is not None else None),
            supported_counters=tuple(sorted(inherited_after)),
            before=before_cgroup,
            after={**last_cgroup, **inherited_after},
            cleanup_confirmed=True,
            diagnostics=("test wrapper inherited the active agent invocation scope",),
        )
    descendants_terminated = 0
    descendants_unconfirmed = False
    worker_caveats: tuple[str, ...] = ()
    analysis = None
    test_outcomes: TestOutcomes | None = None
    try:
        if host_wait_cancel is not None and host_wait_cancel.is_set():
            # Issue #1653: a cancelled run's lane is released only once no
            # member of its group survives (a descendant may ignore SIGTERM
            # after its leader exited), so a retried identical command can
            # never overlap the old one.
            if not terminate_process_group_fully(proc.pid, proc=proc):
                # Unconfirmed: neither the lane nor the worker budget may be
                # released while a member of the cancelled group survives.
                lane_lock.retain_until_group_exits(proc.pid)
        if worker_budget is not None and worker_budget.enforcing:
            # Descendants count against the worker ceiling until they are gone:
            # terminate the target's process group before releasing the lock.
            # Processes that escaped into a new session are outside it.
            # The group is signalled even where /proc cannot enumerate it,
            # and the lock is released only after termination is confirmed.
            # Issue #1326: a fixture run keeps this cleanup inside its
            # absolute deadline (None leaves fixture-less runs unchanged).
            termination = (
                terminate_process_group_descendants(proc.pid)
                if absolute_deadline is None
                else terminate_process_group_descendants(proc.pid, deadline=absolute_deadline)
            )
            descendants_terminated = termination.count
            descendants_unconfirmed = not termination.confirmed
            if descendants_unconfirmed:
                # A survivor still counts against the ceiling: the lock stays
                # held (by a watcher) until the group is really gone.
                lane_lock.retain_worker_lock_until_group_exits(proc.pid)
        if decision is not None:
            analysis = analyze_worker_report(
                decision.report_path,
                command_class=decision.command_class,
                mode=decision.mode,
                argv=policy_input,
            )
            if not timed_out and not interrupted:
                # Issue #2268: read before the lock release removes the report.
                test_outcomes = read_test_outcomes(
                    decision.report_path, command_class=decision.command_class,
                    returncode=returncode,
                )
        pre_collection_reason = None
        if (
            probe_setup is not None
            and not timed_out
            and not interrupted
            and not target_exec_error
            and returncode is not None
        ):
            pre_collection_reason = _classify_pre_collection_run(
                requested=cmd, probe_setup=probe_setup, returncode=returncode,
                scan=pre_collection_scan, analysis=analysis, cwd=cwd,
                deadline=absolute_deadline,
            )
    finally:
        lane_lock.close()
        tel.released()
    outcome = "interrupted" if interrupted else ("timed_out" if timed_out else ("passed" if returncode == 0 else "failed"))
    inner_exec = "started"
    suite_start = "verified" if inner_probe_state == "verified" else "unknown"
    if target_exec_error and not timed_out and not interrupted:
        returncode = None
        outcome = "launch-failed"
        inner_exec = "failed"
        suite_start = "not-started"
    final_returncode = 124 if timed_out else 130 if interrupted else returncode
    workers_cohort = None
    worker_enforcement = None
    worker_notices: tuple[str, ...] = ()
    analysis_direct_refusal = bool(analysis is not None and analysis.direct_refusal)
    if analysis is not None:
        workers_cohort = analysis.workers_cohort
        worker_enforcement = analysis.enforcement
        worker_caveats = analysis.caveats
        worker_notices = analysis.notices
        if analysis.direct_refusal and not timed_out and not interrupted and not target_exec_error:
            # A single direct-pytest session that refused before any test ran:
            # the configuration status, and nothing is recorded.
            outcome = "worker-budget-refused"
            final_returncode = WORKER_BUDGET_REFUSED_EXIT_CODE
            suite_start = "not-started"
    if descendants_terminated:
        worker_caveats = (*worker_caveats, CAVEAT_DESCENDANTS)
        worker_notices = (
            *worker_notices,
            f"agent-loop worker budget: terminated {descendants_terminated} lingering process(es) "
            "left in the test command's process group",
        )
    if descendants_unconfirmed:
        worker_notices = (
            *worker_notices,
            "agent-loop worker budget: WARNING a process in the test command's process group "
            "was still alive after SIGKILL; the worker budget stays held until it exits",
        )
    for notice in worker_notices:
        notify(notice)
    return ForegroundTestResult(
        adopted_spawn if adopted_spawn is not None else cmd, cwd, outcome, final_returncode,
        elapsed, timeout_seconds, "\n".join(tail), evidence, False,
        wrapper_bootstrap, inner_exec, suite_start,
        "\n".join(handle.diagnostics) if handle is not None else "",
        health_provenance,
        workers_cohort, worker_enforcement, worker_caveats, worker_notices,
        descendants_terminated,
        pre_collection_launch_failure=(
            pre_collection_reason
            if outcome == "failed" and not analysis_direct_refusal
            else None
        ),
        suite_start_reason=inner_probe_reason if suite_start == "unknown" else None,
        test_outcomes=test_outcomes,
    )


def _classify_missing_pytest_bootstrap(requested, probe_setup, diagnostic, cwd, deadline=None) -> str | None:
    """Classify a failed launcher bootstrap as a missing pytest; errors mean no."""
    try:
        from .lifecycle_probe import run_independent_import_check
        from .test_runtime import classify_missing_pytest_bootstrap

        check = run_independent_import_check(
            probe_setup.eligibility, requested, probe_setup.env, cwd, deadline=deadline,
        )
        return classify_missing_pytest_bootstrap(
            diagnostic, check, launch_eligibility=probe_setup.eligibility,
        )
    except Exception:
        return None


def _classify_pre_collection_run(
    *, requested, probe_setup, returncode, scan, analysis, cwd, deadline=None,
) -> str | None:
    """Classify one finished injected run; any error means not classified."""
    try:
        from .lifecycle_probe import read_probe_report, run_independent_import_check
        from .test_runtime import classify_pre_collection_launch_failure

        report = read_probe_report(probe_setup.report_path, probe_setup.nonce)
        sessions = bool(analysis is not None and analysis.sessions)
        check = "unavailable"
        if (
            returncode == 1
            and scan is not None
            and scan.no_module_pytest
            and report is not None
            and not report.records
        ):
            check = run_independent_import_check(
                probe_setup.eligibility, requested, probe_setup.env, cwd, deadline=deadline,
            )
        return classify_pre_collection_launch_failure(
            requested, returncode, scan, report, check,
            launch_eligibility=probe_setup.eligibility,
            worker_sessions_observed=sessions,
        )
    except Exception:
        return None


class _HandshakeExpired(AgentLoopError):
    """The held child could not be released inside the absolute deadline."""


class _LauncherChangedBeforeRelease(AgentLoopError):
    """The authenticated launcher identity changed before the held release."""


def refusal_with_holder(
    message: str, describer: Callable[[str, str | None], str | None] | None, kind: str,
    key: str | None = None,
) -> str:
    """A no-test refusal with its next step and, when known, its holder (#1653).

    ``key`` is the refused lock's exact key (the command lane's), so only the
    request holding that very lock can be named.
    """
    holder = None
    if describer is not None:
        try:
            holder = describer(kind, key)
        except Exception:  # noqa: BLE001 - a diagnostic never changes the refusal
            holder = None
    text = message
    if holder:
        text += f" Held by: {holder}."
    return text + " Retrying immediately will be refused again while the holder runs."


def terminate_process_group_fully(
    pgid: int,
    *,
    proc: subprocess.Popen | None = None,
    grace: float = TERMINATION_GRACE_SECONDS,
    kill_wait: float = 10.0,
) -> bool:
    """SIGTERM the whole group, SIGKILL it after ``grace``; True once it is empty.

    Unlike a leader-based sequence, the group is signalled and escalated even
    when its leader already exited, since the group persists while any member
    lives (issue #1653).  ``proc`` is only polled (never waited), so a broker
    stop and a client-loss cancel may run this concurrently.
    """

    def gone() -> bool:
        if proc is not None:
            try:
                proc.poll()
            except Exception:  # noqa: BLE001 - polling only reaps a zombie leader
                pass
        return not process_group_alive(pgid)

    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return True
    except OSError:
        pass
    deadline = time.monotonic() + max(0.0, grace)
    while time.monotonic() < deadline:
        if gone():
            return True
        time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        return True
    except OSError:
        pass
    deadline = time.monotonic() + max(0.05, kill_wait)
    while True:
        if gone():
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def _terminate_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, 15)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=TERMINATION_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass
        proc.wait()


def _confirm_containment_empty(handle: InvocationHandle, *, timeout: float = 2.0) -> bool:
    """Confirm scope cleanup, escalating once if descendants ignore TERM."""
    if handle.confirm_empty(timeout=timeout):
        return True
    handle.terminate(signal_name="KILL")
    return handle.confirm_empty(timeout=timeout)


# Matches ANSI/VT100 control sequences (CSI, OSC, charset selection) that a
# program emits when it believes it is talking to a terminal. We run some agents
# under a pseudo-terminal (see run_with_log use_pty), so we strip these from the
# captured output before parsing it.
_ANSI_RE = re.compile(r"\x1B\[[0-9;?]*[ -/]*[@-~]|\x1B\][^\x07\x1B]*(?:\x07|\x1B\\)|\x1B[()][AB0-2]")
_SPAWN_ATTEMPTS = 3
_SPAWN_RETRY_BACKOFF_SECONDS = 2
# Exec errnos a mid-run agent CLI self-update can produce for a preflighted
# command (#1226).
_SELF_UPDATE_EXEC_ERRNOS = frozenset({errno.ENOENT, errno.ETXTBSY, errno.ENOEXEC})
_SpawnResult = TypeVar("_SpawnResult")


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text).replace("\r", "")


def tail_text(text: str, *, max_lines: int = 80) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-max_lines:])


def executable_identity(command: str) -> ExecutableIdentity:
    """Capture an attempt-local identity for a bare command without caching it."""
    path = shutil.which(command) if not os.path.isabs(command) else command
    if path is None:
        return ExecutableIdentity(None, None, None, None)
    target = os.path.realpath(path)
    def identity(stat_result: os.stat_result) -> tuple[int, int, int]:
        return (stat_result.st_dev, stat_result.st_ino, stat_result.st_mtime_ns)
    try:
        entry = identity(os.lstat(path))
    except OSError:
        entry = None
    try:
        resolved = identity(os.stat(path))
    except OSError:
        resolved = None
    return ExecutableIdentity(path, target, entry, resolved)


def executable_identity_changed(
    before: ExecutableIdentity,
    after: ExecutableIdentity,
    *,
    command: str | None = None,
    spawn_wall_time: float,
    exit_wall_time: float,
) -> bool:
    """Return whether executable replacement is evidenced during an invocation.

    Identity changes outside the invocation window are not enough: a command can
    legitimately be updated between turns.  Missing post-exit identity is direct
    disappearance evidence and remains eligible, while mtime-bearing changes are
    bounded to the same small window used by the Claude recovery path.
    """
    if command is not None and os.path.isabs(command):
        # An absolute override has no PATH entry to compare. Its exact target
        # and entry metadata must change or disappear directly.
        before_values = (before.target, before.entry_identity, before.target_identity)
        after_values = (after.target, after.entry_identity, after.target_identity)
    else:
        # Bare commands include the resolved PATH entry itself, plus symlink and
        # target identities, so PATH retargeting is observable.
        before_values = (
            before.path,
            before.target,
            before.entry_identity,
            before.target_identity,
        )
        after_values = (
            after.path,
            after.target,
            after.entry_identity,
            after.target_identity,
        )
    changed = before_values != after_values
    if not changed:
        return False
    mtimes = [
        identity[2] / 1_000_000_000
        for identity in (after.entry_identity, after.target_identity)
        if identity
    ]
    return not mtimes or any(
        spawn_wall_time - 5 <= mtime <= exit_wall_time + 2 for mtime in mtimes
    )


def ensure_log_dir_ignored(log_dir: Path) -> None:
    gitignore = log_dir / ".gitignore"
    if not gitignore.exists():
        gitignore.write_text("*\n!.gitignore\n", encoding="utf-8")



def _broker_dependency_remedy(env: Mapping[str, str] | None) -> str | None:
    """Parent-selected advisory remedy for broker launch-failure frames (#1651)."""
    from .worktree_hints import WORKTREE_DEPENDENCY_REMEDY, dependency_hint_requested

    return WORKTREE_DEPENDENCY_REMEDY if env is not None and dependency_hint_requested(env) else None

class Runner:
    def __init__(self, *, dry_run: bool = False, containment_policy: ContainmentPolicy | None = None):
        self.dry_run = dry_run
        self._resolved_commands: dict[str, str] = {}
        self._command_override_flags: dict[str, str] = {}
        self._preflighted_commands: set[str] = set()
        # Parallel discuss debaters call run_with_log from worker threads (#475):
        # guard the command caches and keep a registry of live agent processes so
        # the main thread can kill them on KeyboardInterrupt.
        self._commands_lock = threading.Lock()
        self._active_procs_lock = threading.Lock()
        self._active_procs: dict[int, subprocess.Popen] = {}
        self._interrupted = False
        self.containment_policy = containment_policy
        # Issue #1995: operator-declared foreign scopes for the fixture census.
        self.fixture_foreign_scopes: tuple[str, ...] = ()
        self._containment_manifest = None
        self._active_handles: dict[str, InvocationHandle] = {}
        self._active_test_brokers: dict[str, TestBrokerServer] = {}
        self._local_test_observations: list[LocalTestObservation] = []
        # Selector namespaces are retained for the lifetime of this runner so
        # an invocation-local handle can never collide with a prior live turn.
        self._execution_reference_registry = ExecutionReferenceRegistry()
        self._latest_test_turn_id: str | None = None
        # The unbounded reconciliation behind the latest rendered round
        # evidence (#1626).  Only the unchanged-head gate reads it; the
        # bounded string stays the display and persistence projection.
        self.last_reconciled_local_test_evidence: LocalTestEvidence | None = None
        self._environment_registry = EnvironmentIdentityRegistry()
        # Issue #2280: (receipt, earlier receipt) pairs already in the run log.
        self._environment_differences_logged: set[tuple[str, str]] = set()
        # Issue #1999: one private rerun catalog per invocation, shared by
        # every per-turn broker so a failure recorded in one coder turn can
        # be replayed exactly in the next.  Memory only; never persisted.
        from .local_test_rerun import RerunCatalog

        self.rerun_catalog = RerunCatalog()
        self._containment_role = "coder"
        # Operator worker-budget options (issue #848); None means derive.
        self.test_workers: int | None = None
        self.test_worker_memory: int | None = None
        self.test_worker_enforcement: str = "clamp"
        self.latest_worker_budget: WorkerBudget | None = None
        # Run attribution for reservation telemetry (#1107); set by owning run loops.
        self.telemetry_attribution: dict | None = None

    def set_containment_role(self, role: str | None) -> None:
        if role in {"coder", "reviewer", "test-gate"}:
            self._containment_role = role

    def configure_from_config(self, config: object) -> None:
        """Attach an immutable containment policy without importing config here."""
        from .containment import policy_from_values

        values = dict(getattr(config, "__dict__", {}))
        self.containment_policy = policy_from_values(values)
        from .test_workers import budget_from_values

        workers, memory, mode = budget_from_values(values)
        self.test_workers = workers
        self.test_worker_memory = memory
        self.test_worker_enforcement = mode or "clamp"
        self.fixture_foreign_scopes = tuple(values.get("fixture_foreign_scopes") or ())
        self._containment_manifest = None

    def preflight_containment(self):
        if self.containment_policy is None:
            return None
        if self._containment_manifest is None:
            from .containment import preflight_containment

            self._containment_manifest = preflight_containment(self.containment_policy)
        return self._containment_manifest

    def _prepare_containment(self, cmd: Sequence[str], *, role: str, env: Mapping[str, str] | None) -> InvocationHandle | None:
        if self.containment_policy is None or self.containment_policy.mode == "off":
            return None
        manifest = self.preflight_containment()
        # auto mode explicitly accepts a process-group-only fallback. required
        # mode has already failed closed in preflight_containment.
        if manifest is None:
            return None
        handle = InvocationHandle.prepare(
            self.containment_policy,
            role=role,
            target_argv=cmd,
            env=env,
            manifest=manifest,
        )
        with self._active_procs_lock:
            if self._interrupted:
                handle.close()
                raise AgentLoopError("Runner is shutting down after an interrupt; refusing to start new commands.")
            self._active_handles[handle.invocation_id] = handle
        return handle

    def derive_worker_budget(self, handle: InvocationHandle | None) -> WorkerBudget:
        """Derive the post-admission budget for a coder/repair turn.

        Managed handle limits (already restricted by the live aggregate
        lease) count only for the managed systemd backend; otherwise the
        process-group rules size from host memory and cgroup ancestry.
        """
        from .test_workers import derive_worker_budget, resolve_worker_budget

        from .test_workers import MANAGED_BACKEND

        policy = self.containment_policy
        managed = handle is not None and bool(getattr(handle, "managed", False))
        derived = derive_worker_budget(
            backend=(getattr(handle, "backend", MANAGED_BACKEND) if managed else "process-group"),
            child_limits=(getattr(handle, "child_limits", None) if managed else None),
            aggregate_limits=(getattr(handle, "aggregate_limits", None) if managed else None),
            os_headroom_percent=(policy.os_headroom_percent if policy is not None else None),
            per_worker_bytes=self.test_worker_memory,
            enforcement=self.test_worker_enforcement,
        )
        return resolve_worker_budget(
            derived,
            operator_workers=self.test_workers,
            operator_enforcement=self.test_worker_enforcement,
            env={},
            has_parent=False,
        ).budget

    def _apply_worker_budget_env(
        self, role: str, handle: InvocationHandle | None, launch_env: dict[str, str]
    ) -> WorkerBudget | None:
        # Run attribution (#1107) applies to every launch role: a reviewer or
        # test-gate turn can call standalone run-tests too.  Absent fields
        # are cleared so a stale inherited value never mislabels a run.
        for name in ATTRIBUTION_ENV.values():
            launch_env.pop(name, None)
        launch_env.update(attribution_environment(self.telemetry_attribution))
        if role != "coder":
            return None
        budget = self.derive_worker_budget(handle)
        # launch_env is consumed only at Popen, after admission.
        launch_env.update(budget.environment())
        self.latest_worker_budget = budget
        return budget

    def _close_containment(self, handle: InvocationHandle | None) -> None:
        if handle is None:
            return
        with self._active_procs_lock:
            self._active_handles.pop(handle.invocation_id, None)
        handle.close()

    def _cleanup_new_containment_handles(self, existing: set[str]) -> None:
        """Terminate and close handles leaked by an exceptional run path."""
        with self._active_procs_lock:
            handles = [
                handle for invocation_id, handle in self._active_handles.items()
                if invocation_id not in existing
            ]
        for handle in handles:
            try:
                handle.terminate()
                _confirm_containment_empty(handle)
            finally:
                self._close_containment(handle)

    def _start_test_broker(
        self,
        *,
        cwd: Path,
        role: str,
        env: Mapping[str, str] | None,
    ) -> tuple[TestBrokerServer | None, str | None]:
        if os.name == "nt" or role != "coder":
            return None, None
        values = dict(os.environ)
        if env is not None:
            values.update({str(key): str(value) for key, value in env.items()})
        turn_id = secrets.token_hex(32)
        self._latest_test_turn_id = turn_id
        try:
            ceiling = float(values.get("AGENT_LOOP_CODER_TEST_TIMEOUT_CEILING_SECONDS", "1800"))
            broker = TestBrokerServer(
                root=cwd,
                turn_id=turn_id,
                execution_reference_registry=self._execution_reference_registry,
                timeout_ceiling=ceiling,
                containment_policy=self.containment_policy,
                environment_registry=self._environment_registry,
                telemetry_attribution=(
                    {**self.telemetry_attribution, "attribution_source": "runner", "lane": "broker"}
                    if self.telemetry_attribution
                    else None
                ),
                # Issue #1651: the backend override env is built in this
                # process from parent config, never from the agent's process.
                dependency_remedy=_broker_dependency_remedy(env),
                # Issue #1995: parent config only, never the agent's request.
                fixture_foreign_scopes=getattr(self, "fixture_foreign_scopes", ()),
                # Issue #1999: the runner-owned catalog, never client input.
                rerun_catalog=getattr(self, "rerun_catalog", None),
                # Issue #2280: a run can differ from one in an earlier turn.
                prior_observations=self.local_test_observations(),
            ).start()
        except (OSError, ValueError, AgentLoopError) as exc:
            # Broker setup is infrastructure telemetry. A coder can still use
            # the standalone wrapper, which is explicitly telemetry-unverified.
            observation = LocalTestObservation(
                command=(),
                outcome="incomplete",
                provenance="telemetry-unverified",
                scope=EvidenceScope(),
                receipt_id=None,
                turn_id=turn_id,
                timestamp=datetime.now().astimezone().isoformat(),
                attribution=TreeAttribution(
                    state="unknown", caveats=("test broker startup failed",)
                ),
                environment_state="identity-unknown",
                caveats=(f"local test capture incomplete: broker startup {type(exc).__name__}",),
            )
            with self._active_procs_lock:
                self._local_test_observations.append(observation)
                self._local_test_observations[:] = self._local_test_observations[-64:]
            return None, turn_id
        with self._active_procs_lock:
            self._active_test_brokers[turn_id] = broker
        return broker, turn_id

    def _finish_test_broker(self, broker: TestBrokerServer | None, turn_id: str | None) -> None:
        if broker is None:
            return
        try:
            broker.stop()
            observations = broker.snapshot_journal()
        except BaseException as exc:
            observations = (
                LocalTestObservation(
                    command=(),
                    outcome="incomplete",
                    provenance="telemetry-unverified",
                    scope=EvidenceScope(),
                    receipt_id=None,
                    turn_id=turn_id,
                    timestamp=datetime.now().astimezone().isoformat(),
                    attribution=TreeAttribution(
                        state="unknown", caveats=("broker journal snapshot failed",)
                    ),
                    environment_state="identity-unknown",
                    caveats=(f"broker journal snapshot failed: {type(exc).__name__}",),
                ),
            )
        with self._active_procs_lock:
            self._local_test_observations.extend(observations)
            self._local_test_observations[:] = self._local_test_observations[-64:]
            if turn_id is not None:
                self._active_test_brokers.pop(turn_id, None)

    def _cleanup_new_test_brokers(self, existing: set[str]) -> None:
        with self._active_procs_lock:
            candidates = [
                (turn_id, broker)
                for turn_id, broker in self._active_test_brokers.items()
                if turn_id not in existing
            ]
        for turn_id, broker in candidates:
            self._finish_test_broker(broker, turn_id)

    def local_test_observations(self) -> tuple[LocalTestObservation, ...]:
        with self._active_procs_lock:
            return tuple(self._local_test_observations)

    def current_test_turn_observations(self) -> tuple[LocalTestObservation, ...]:
        """Return only the closed catalog for the latest coder/repair turn."""
        turn_id = self._latest_test_turn_id
        if turn_id is None:
            return ()
        return tuple(
            observation
            for observation in self.local_test_observations()
            if observation.turn_id == turn_id
        )

    @property
    def latest_test_turn_id(self) -> str | None:
        """Authenticated identity of the most recent coder/repair turn."""
        return self._latest_test_turn_id

    def render_local_test_evidence(
        self,
        *,
        current_head: str | None = None,
        legacy_tests_run: Sequence[str] | None = None,
        cwd: Path | None = None,
        prior_local_test_evidence: str | None = None,
        acquisition_test_turn_id: str | None = None,
        acquisition_test_observations: Sequence[object] = (),
        accepted_test_citations: Sequence[object] = (),
    ) -> str | None:
        from .local_test_evidence import bounded_evidence_for_round

        self.last_reconciled_local_test_evidence = None
        observations = list(self.local_test_observations())
        cited = {getattr(item, "receipt_id", None) for item in accepted_test_citations}
        frozen = [item for item in acquisition_test_observations if (
            isinstance(item, LocalTestObservation)
            and item.receipt_id in cited
            and acquisition_test_turn_id is not None
            and item.turn_id == acquisition_test_turn_id
            and item.provenance == "parent-observed"
            and not item.restored
        )]
        # The frozen catalog outlives the runner's mutable rolling buffer and
        # repair turns. Live rows still win so genuine conflicts are rejected.
        live_ids = {item.receipt_id for item in observations}
        observations.extend(item for item in frozen if item.receipt_id not in live_ids)
        observations = self._merge_prior_observations(observations, cwd, prior_local_test_evidence)
        if not observations and not legacy_tests_run:
            return None
        evidence = self._reconcile_cumulative(observations, current_head, cwd, legacy_tests_run)
        self.last_reconciled_local_test_evidence = evidence
        self._log_environment_differences(evidence)
        protected = {
            item.receipt_id for item in frozen
            if any(row.receipt_id == item.receipt_id
                   and row.turn_id == acquisition_test_turn_id
                   and row.provenance == "parent-observed" for row in evidence.observations)
        }
        return bounded_evidence_for_round(evidence, protected_receipt_ids=protected)

    def _log_environment_differences(self, evidence: LocalTestEvidence) -> None:
        """Name differing variables on the orchestrator's stderr, once per pair (#2280)."""
        for receipt, earlier, line in evidence.environment_differences:
            if (receipt, earlier) in self._environment_differences_logged:
                continue
            self._environment_differences_logged.add((receipt, earlier))
            print(f"agent-loop: test run {receipt}: {line}", file=sys.stderr, flush=True)

    @staticmethod
    def _merge_prior_observations(
        observations: Sequence[object], cwd: Path | None, prior_local_test_evidence: str | None,
    ) -> list:
        """Live observations (confined to ``cwd``) after the restored prior rows they do not repeat."""
        from .local_test_evidence import decode_bounded_evidence, mark_out_of_checkout_context

        merged = list(observations)
        if cwd is not None:
            merged = list(mark_out_of_checkout_context(merged, assigned_workdir=cwd))
        prior = decode_bounded_evidence(prior_local_test_evidence)
        if prior is not None:
            live_receipts = {item.receipt_id for item in merged if item.receipt_id is not None}
            merged = [
                *(item for item in prior.observations if item.receipt_id not in live_receipts),
                *merged,
            ]
        return merged

    def _reconcile_cumulative(
        self, observations: Sequence[object], current_head: str | None, cwd: Path | None,
        legacy_tests_run: Sequence[str] | None = None,
    ) -> LocalTestEvidence:
        from .local_test_evidence import stable_tracked_tree_snapshot

        return reconcile_test_observations(
            observations,
            current_head=current_head,
            current_snapshot=stable_tracked_tree_snapshot(cwd) if cwd is not None else None,
            registry=self._environment_registry,
            legacy_tests_run=legacy_tests_run,
            cwd=cwd,
        )

    def cumulative_reconciled_observations(
        self, *, current_head: str | None, cwd: Path | None, prior_local_test_evidence: str | None,
    ) -> tuple[LocalTestObservation, ...]:
        """The cumulative reconciled journal used for same-head carry-forward (issue #2229).

        The same merge and reconcile as :meth:`render_local_test_evidence`: every
        live observation of this process plus the prior record's restored rows.
        """
        merged = self._merge_prior_observations(
            self.local_test_observations(), cwd, prior_local_test_evidence,
        )
        return self._reconcile_cumulative(merged, current_head, cwd).observations

    def remember_agent_command(
        self,
        command: str,
        resolved_path: str,
        override_flag: str,
    ) -> None:
        """Retain preflight evidence for a later spawn-time PATH race."""
        with self._commands_lock:
            self._resolved_commands[command] = resolved_path
            self._command_override_flags[command] = override_flag
            self._preflighted_commands.add(command)

    def _register_active_process(self, proc: subprocess.Popen) -> None:
        with self._active_procs_lock:
            self._active_procs[proc.pid] = proc

    def _unregister_active_process(self, proc: subprocess.Popen) -> None:
        with self._active_procs_lock:
            self._active_procs.pop(proc.pid, None)

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen) -> None:
        """Terminate one process group, tolerating an already exited group."""
        _terminate_process_group(proc)

    def terminate_active_processes(self) -> None:
        """Kill every registered agent process group and refuse new spawns.

        Called from the main thread on KeyboardInterrupt while parallel discuss
        debaters run in worker threads: killing the process groups unblocks the
        workers' wait loops so executor shutdown returns promptly, and the
        interrupted flag stops in-flight retry logic from spawning replacements.
        """
        with self._active_procs_lock:
            self._interrupted = True
            procs = list(self._active_procs.values())
            handles = list(self._active_handles.values())
            brokers = list(self._active_test_brokers.items())
        for handle in handles:
            handle.terminate()
        for proc in procs:
            if proc.poll() is None:
                self._terminate_process_group(proc)
        for turn_id, broker in brokers:
            self._finish_test_broker(broker, turn_id)
        # Do not let an interrupt return while a scope still owns descendants.
        # Escalate once after the bounded TERM confirmation window; ordinary
        # invocation cleanup will finish unregistering the handle.
        for handle in handles:
            _confirm_containment_empty(handle, timeout=2.0)

    def _override_flag_for(self, command: str) -> str:
        override_flag = self._command_override_flags.get(command)
        if override_flag is None:
            command_name = Path(command).name
            override_flag = f"--{command_name}-cmd"
        return override_flag

    def _missing_command_error(self, command: str) -> AgentLoopError:
        override_flag = self._override_flag_for(command)
        if os.path.isabs(command):
            return AgentLoopError(
                f"{command} not found or not executable; "
                f"pass a valid executable path to {override_flag}."
            )
        return AgentLoopError(
            f"{command} CLI not found on PATH; install it or pass "
            f"{override_flag} <path>."
        )

    def _command_disappeared_after_preflight_error(self, command: str) -> AgentLoopError:
        override_flag = self._override_flag_for(command)
        return AgentLoopError(
            f"{command} CLI disappeared after successful preflight and may be updating; "
            f"it did not return on PATH after {_SPAWN_ATTEMPTS} spawn attempts. "
            f"Retry shortly or pass {override_flag} <path>."
        )

    def _command_non_executable_after_preflight_error(
        self, command: str, errno_value: int | None = errno.ENOEXEC
    ) -> AgentLoopError:
        override_flag = self._override_flag_for(command)
        state = (
            "temporarily busy (being replaced)"
            if errno_value == errno.ETXTBSY
            else "temporarily non-executable"
        )
        return AgentLoopError(
            f"{command} CLI remained {state} after "
            f"{_SPAWN_ATTEMPTS} spawn attempts and may be updating; "
            f"retry shortly or pass {override_flag} <path>."
        )

    def _command_replaced_after_preflight_error(
        self, command: str, errno_value: int | None
    ) -> AgentLoopError:
        override_flag = self._override_flag_for(command)
        name = errno.errorcode.get(errno_value or 0, str(errno_value))
        return AgentLoopError(
            f"{command} CLI was temporarily unavailable/being replaced after "
            f"successful preflight (possible self-update; exec errno {name}). "
            f"Retry shortly or pass {override_flag} <path>."
        )

    def target_exec_retry_decision(
        self, command: str, errno_value: int | None
    ) -> tuple[bool, str]:
        """Apply the bounded preflight-evidence policy to a contained shim error.

        Retryability depends only on durable preflight evidence from this run,
        never on the racy PATH state at decision time: a self-update can
        re-create the binary between the failed exec and this decision (#1226).
        """
        with self._commands_lock:
            preflighted = command in self._preflighted_commands
        if errno_value in _SELF_UPDATE_EXEC_ERRNOS and preflighted:
            if errno_value == errno.ENOENT and not os.path.isabs(command):
                if shutil.which(command) is None:
                    return True, str(self._command_disappeared_after_preflight_error(command))
            elif errno_value == errno.ENOENT and not os.path.exists(command):
                return True, str(self._command_disappeared_after_preflight_error(command))
            return True, str(self._command_replaced_after_preflight_error(command, errno_value))
        if errno_value == errno.ENOENT:
            return False, str(self._missing_command_error(command))
        return False, f"{command} target execution failed (errno={errno_value})"

    @staticmethod
    def _is_dangling_symlink(path: str | None) -> bool:
        return bool(path and os.path.islink(path) and not os.path.exists(path))

    def _spawn_with_retry(
        self,
        cmd: list[str],
        spawn_attempt: Callable[[], _SpawnResult],
    ) -> tuple[_SpawnResult, float, float, ExecutableIdentity]:
        command = cmd[0]
        resolved = shutil.which(command)
        if resolved is not None:
            with self._commands_lock:
                self._resolved_commands[command] = resolved

        saw_preflight_disappearance = False
        for attempt in range(1, _SPAWN_ATTEMPTS + 1):
            # Capture the identity for the attempt that actually succeeds.  In
            # particular, do not resolve an absolute path or replace cmd[0]: a
            # bare command must continue to resolve through PATH at exec time.
            spawn_wall_time = time.time()
            spawn_monotonic = time.monotonic()
            before_identity = executable_identity(command)
            try:
                return spawn_attempt(), spawn_wall_time, spawn_monotonic, before_identity
            except FileNotFoundError as exc:
                # Retry only on durable preflight evidence from this run. A
                # dangling cached candidate may choose the message but is never
                # retry evidence on its own (#1226).
                if os.path.isabs(command):
                    current = command if os.path.exists(command) else None
                    candidate = command
                    with self._commands_lock:
                        preflighted = command in self._preflighted_commands
                else:
                    current = shutil.which(command)
                    with self._commands_lock:
                        if current is not None:
                            self._resolved_commands[command] = current
                        candidate = current or self._resolved_commands.get(command)
                        preflighted = command in self._preflighted_commands
                if not preflighted:
                    raise self._missing_command_error(command) from exc
                dangling_symlink = self._is_dangling_symlink(candidate)
                saw_preflight_disappearance |= current is None
                if attempt == _SPAWN_ATTEMPTS:
                    if saw_preflight_disappearance and not dangling_symlink:
                        raise self._command_disappeared_after_preflight_error(command) from exc
                    raise self._missing_command_error(command) from exc
                time.sleep(_SPAWN_RETRY_BACKOFF_SECONDS)
            except OSError as exc:
                # An agent CLI self-update can briefly leave a preflighted
                # command (bare or absolute) pointing at an incomplete install
                # (ENOEXEC) or at a file still open for writing (ETXTBSY).
                # Permission errors and unpreflighted commands stay fail-closed.
                if exc.errno not in (errno.ENOEXEC, errno.ETXTBSY):
                    raise
                with self._commands_lock:
                    preflighted = command in self._preflighted_commands
                if not preflighted:
                    raise
                if attempt == _SPAWN_ATTEMPTS:
                    raise self._command_non_executable_after_preflight_error(
                        command, exc.errno
                    ) from exc
                time.sleep(_SPAWN_RETRY_BACKOFF_SECONDS)

        raise AssertionError("spawn retry loop exited unexpectedly")

    def wait_for_executable_stability(self, command: str, *, deadline: float | None = None) -> bool:
        """Observe two matching command identities a second apart, for at most six seconds."""
        if self._interrupted:
            return False
        end = min(deadline, time.monotonic() + 6) if deadline is not None else time.monotonic() + 6
        previous: ExecutableIdentity | None = None
        while time.monotonic() < end and not self._interrupted:
            current = executable_identity(command)
            if current.path and current.entry_identity and current.target_identity and current == previous:
                return True
            previous = current
            remaining = end - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(1.0, remaining))
        return False

    def run(
        self,
        args: Sequence[str],
        *,
        cwd: Path,
        input_text: str | None = None,
        check: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> CommandResult:
        cmd = [str(a) for a in args]
        if self.dry_run:
            print(f"[dry-run] ({cwd}) {' '.join(cmd)}")
            if input_text:
                print(input_text)
            return CommandResult(cmd, cwd, "", "", 0)
        if self._interrupted:
            raise AgentLoopError(
                "Runner is shutting down after an interrupt; refusing to start new commands."
            )

        pass_fds: tuple[int, ...] = ()
        protected_git = _is_git_launch(cmd)
        if protected_git:
            from .secure_git import local_command

            cmd, env, pass_fds = local_command(cmd[1:], environ=env, checkout=cwd)
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            input=input_text,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            env=(env if protected_git else ({**os.environ, **env} if env is not None else None)),
            pass_fds=pass_fds,
        )
        result = CommandResult(cmd, cwd, proc.stdout, proc.stderr, proc.returncode)
        if check and proc.returncode != 0:
            raise AgentLoopError(
                f"Command failed with exit {proc.returncode}: {' '.join(cmd)}\n"
                f"stdout:\n{proc.stdout}\n\nstderr:\n{proc.stderr}"
            )
        return result

    def run_binary(
        self,
        args: Sequence[str],
        *,
        cwd: Path,
        max_bytes: int | None = None,
        check: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> BinaryCommandResult:
        """Run a bounded byte-preserving command for Git/object inspection."""
        if self.dry_run:
            print(f"[dry-run] ({cwd}) {' '.join(map(str, args))}")
            return BinaryCommandResult([str(value) for value in args], cwd, b"", b"", 0)
        return run_binary_capture(
            args, cwd=cwd, max_bytes=max_bytes, env=env, check=check,
            timeout_seconds=30.0,
        )

    def run_test_command(
        self,
        args: Sequence[str],
        *,
        cwd: Path,
        timeout_seconds: float,
        env: Mapping[str, str] | None = None,
    ) -> ForegroundTestResult:
        """Run a local test gate through the shared foreground primitive.

        Scripted runners used by the repository's orchestration tests override
        ``run_with_log``.  Preserve that deterministic simulation while real
        ``Runner`` instances use the visible process-group implementation.
        """
        if type(self).run_with_log is not Runner.run_with_log:
            result = self.run(args, cwd=cwd, check=False, env=env)
            outcome = "passed" if result.returncode == 0 else ("failed" if result.returncode is not None else "launch-failed")
            return ForegroundTestResult(
                list(map(str, args)), cwd, outcome, result.returncode, 0.0,
                timeout_seconds, tail_text(result.stdout or result.stderr),
                wrapper_bootstrap="unknown",
                inner_exec="started" if result.returncode is not None else "failed",
                suite_start="unknown" if result.returncode is not None else "not-started",
                diagnostic=tail_text(result.stdout or result.stderr),
            )
        return run_foreground_test(
            args,
            cwd=cwd,
            timeout_seconds=timeout_seconds,
            env=env,
            dry_run=self.dry_run,
            containment_policy=self.containment_policy,
            containment_role="test-gate",
        )

    def run_with_log(
        self,
        args: Sequence[str],
        *,
        cwd: Path,
        log_path: Path,
        label: str,
        progress_interval_seconds: int,
        check: bool = True,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
        stdin_log_summary: str | None = None,
        use_pty: bool = False,
        timeout_seconds: float | None = None,
        containment_role: str | None = None,
    ) -> CommandResult:
        """Run a command and clean any newly admitted scope on all exceptions."""
        with self._active_procs_lock:
            existing = set(self._active_handles)
            existing_brokers = set(self._active_test_brokers)
        try:
            return self._run_with_log_impl(
                args,
                cwd=cwd,
                log_path=log_path,
                label=label,
                progress_interval_seconds=progress_interval_seconds,
                check=check,
                env=env,
                input_text=input_text,
                stdin_log_summary=stdin_log_summary,
                use_pty=use_pty,
                timeout_seconds=timeout_seconds,
                containment_role=containment_role,
            )
        except BaseException:
            self._cleanup_new_test_brokers(existing_brokers)
            self._cleanup_new_containment_handles(existing)
            raise

    def _run_with_log_impl(
        self,
        args: Sequence[str],
        *,
        cwd: Path,
        log_path: Path,
        label: str,
        progress_interval_seconds: int,
        check: bool = True,
        env: Mapping[str, str] | None = None,
        input_text: str | None = None,
        stdin_log_summary: str | None = None,
        use_pty: bool = False,
        timeout_seconds: float | None = None,
        containment_role: str | None = None,
    ) -> CommandResult:
        cmd = [str(a) for a in args]
        if self.dry_run:
            print(f"[dry-run] ({cwd}) {' '.join(cmd)}")
            return CommandResult(cmd, cwd, "", "", 0)
        if self._interrupted:
            raise AgentLoopError(
                "Runner is shutting down after an interrupt; refusing to start new commands."
            )

        log_path.parent.mkdir(parents=True, exist_ok=True)
        ensure_log_dir_ignored(log_path.parent)
        inferred_role = containment_role or self._containment_role or self._role_from_label(label)
        broker, turn_id = self._start_test_broker(cwd=cwd, role=inferred_role, env=env)
        if use_pty and stdin_log_summary is not None:
            raise ValueError("redacted stdin logging requires a non-PTY invocation")
        if use_pty:
            return self._run_with_log_pty(
                cmd,
                cwd=cwd,
                log_path=log_path,
                label=label,
                progress_interval_seconds=progress_interval_seconds,
                check=check,
                env=env,
                input_text=input_text,
                timeout_seconds=timeout_seconds,
                containment_role=containment_role,
                broker=broker,
                turn_id=turn_id,
            )
        started = time.monotonic()
        deadline = started + timeout_seconds if timeout_seconds is not None else None
        next_progress = started + progress_interval_seconds
        header = f"$ {' '.join(cmd)}\n"
        if input_text is not None:
            # Preserve stdin-routed prompts in the log just as argv-routed
            # prompts are preserved in the command header.
            header += f"\n# stdin\n{stdin_log_summary if stdin_log_summary is not None else input_text}\n"
        header += "\n"
        capture_diagnostics: list[str] = []
        last_cgroup: dict[str, object] = {}
        with log_path.open("w+", encoding="utf-8") as log_file:
            log_file.write(header)
            log_file.flush()
            # stderr=subprocess.STDOUT merges stderr into the log file.
            # All agent backends (Claude, Codex, Gemini) use run_with_log,
            # so stderr capture is uniform across them (issue #266).
            # start_new_session isolates the child's process group so timeout
            # and interrupt handling can killpg the whole tree (#475).
            # A regular file keeps large prompts out of argv and avoids blocking
            # on a pipe before a child has started consuming stdin.
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as input_file:
                if input_text is not None:
                    input_file.write(input_text)
                    input_file.seek(0)

                launch_env = {**os.environ, **env} if env is not None else dict(os.environ)
                # Issue #1632: pin the agent's agent-loop after the backend env
                # merge, so it composes with the coder CI-dispatch guard.
                launch_env.update(agent_executable_environment(launch_env))
                if turn_id is not None:
                    launch_env["AGENT_LOOP_INVOCATION_ID"] = turn_id
                if broker is not None:
                    launch_env.update(broker.environment)
                handle = self._prepare_containment(cmd, role=inferred_role, env=launch_env)
                launch_cmd = list(handle.launcher_argv) if handle is not None and handle.managed else cmd
                # A managed scope shim inherits the supervisor pipe so it can
                # kill the target if this process dies (#1092).
                launch_pass_fds = tuple(getattr(handle, "pass_fds", ())) if handle is not None and handle.managed else ()
                worker_budget = self._apply_worker_budget_env(inferred_role, handle, launch_env)
                if broker is not None:
                    broker.set_execution_context(
                        containment_handle=handle,
                        process_started=self._register_active_process,
                        process_finished=self._unregister_active_process,
                        worker_budget=worker_budget,
                    )

                def spawn() -> subprocess.Popen[str]:
                    if input_text is not None:
                        input_file.seek(0)
                    return subprocess.Popen(
                        launch_cmd,
                        cwd=cwd,
                        stdin=input_file if input_text is not None else subprocess.DEVNULL,
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                        text=True,
                        start_new_session=True,
                        env=launch_env,
                        pass_fds=launch_pass_fds,
                    )

                if handle is None or not handle.managed:
                    proc, spawn_wall_time, spawn_monotonic, before_identity = self._spawn_with_retry(cmd, spawn)
                else:
                    spawn_wall_time = time.time()
                    spawn_monotonic = time.monotonic()
                    before_identity = executable_identity(cmd[0])
                    try:
                        proc, spawn_wall_time, spawn_monotonic, before_identity = self._spawn_with_retry(cmd, spawn)
                    except OSError:
                        self._close_containment(handle)
                        raise
                if handle is not None and handle.managed:
                    handle.refresh_report()
                    last_cgroup.update(sample_cgroup(handle.cgroup_path, handle.capabilities))
                self._register_active_process(proc)
                try:
                    while True:
                        if handle is not None and handle.managed:
                            handle.refresh_report()
                            last_cgroup.update(sample_cgroup(handle.cgroup_path, handle.capabilities))
                        returncode = proc.poll()
                        if returncode is not None:
                            break
                        now = time.monotonic()
                        if deadline is not None and now >= deadline:
                            # returncode=None marks the timeout for callers, matching
                            # the pty branch.
                            if handle is not None:
                                handle.terminate()
                            self._terminate_process_group(proc)
                            returncode = None
                            break
                        if now >= next_progress:
                            elapsed = int(now - started)
                            print(
                                f"[agent-loop {datetime.now().strftime('%H:%M:%S')}] "
                                f"{label} still running ({elapsed}s); log: {log_path}",
                                file=sys.stderr,
                                flush=True,
                            )
                            next_progress = now + progress_interval_seconds
                        if deadline is not None:
                            time.sleep(min(1.0, max(0.05, deadline - now)))
                        else:
                            time.sleep(1)
                except KeyboardInterrupt:
                    # The child runs in its own session and no longer receives the
                    # terminal SIGINT; kill its whole process group instead.
                    if handle is not None:
                        handle.terminate()
                    self._terminate_process_group(proc)
                    if handle is not None:
                        _confirm_containment_empty(handle)
                        self._close_containment(handle)
                    raise
                finally:
                    self._unregister_active_process(proc)

            # Read through the retained descriptor. A concurrent cleanup may
            # unlink the pathname while the child still owns this open file.
            containment_evidence = None
            if handle is not None:
                report = handle.refresh_report()
                if handle.managed and report is None:
                    capture_diagnostics.append(
                        "no authoritative target shim report; launcher/unit failure"
                    )
                elif handle.managed and report is not None and report.state == "target-exec-error":
                    handle.target_exec_errno = report.errno_value
                    detail = f"target exec failed ({report.errno_value}): {report.error or 'unknown error'}"
                    capture_diagnostics.append(detail)
                    handle.diagnostics += (detail,)
                if handle.managed and report is not None and report.state == "target-exited" and returncode is not None:
                    # The shim report is authoritative, including ordinary
                    # target exits 1 and 203.  A missing report is never
                    # interpreted from systemd-run's numeric status.
                    returncode = report.returncode
                handle.refresh_resource_status()
                final_cgroup = {
                    **last_cgroup,
                    **sample_cgroup(handle.cgroup_path, handle.capabilities),
                }
                cleanup_confirmed = _confirm_containment_empty(handle)
                handle.refresh_resource_status()
                containment_evidence = evidence_for(
                    handle,
                    {},
                    final_cgroup,
                    cleanup_confirmed=cleanup_confirmed,
                )
                self._close_containment(handle)
                if handle.managed and report is None and returncode == 0:
                    returncode = 1
            try:
                log_file.flush()
                log_file.seek(0)
                full_output = log_file.read()
            except (OSError, UnicodeError) as exc:
                capture_diagnostics.append(f"capture_read_failed:{type(exc).__name__}:{exc}")
                full_output = ""
        output = full_output[len(header):] if full_output.startswith(header) else full_output
        exited = time.monotonic()
        result = CommandResult(
            cmd,
            cwd,
            output,
            "",
            returncode,
            ExecutionObservation(
                spawn_wall_time,
                spawn_monotonic,
                exited,
                exited - spawn_monotonic,
                before_identity,
                executable_identity(cmd[0]),
                self._interrupted,
            ),
            tuple(capture_diagnostics),
            list(handle.launcher_argv) if handle is not None and handle.managed else None,
            containment_evidence,
        )
        if check and returncode != 0:
            self._finish_test_broker(broker, turn_id)
            raise AgentLoopError(
                f"Command failed with exit {returncode}: {' '.join(cmd)}\n"
                f"log: {log_path if not capture_diagnostics else '(capture pathname unavailable)'}\n\nlast output:\n{tail_text(full_output or output)}"
            )
        self._finish_test_broker(broker, turn_id)
        return result

    @staticmethod
    def _role_from_label(label: str) -> str:
        lowered = label.lower()
        if "test" in lowered or "gate" in lowered:
            return "test-gate"
        if "review" in lowered:
            return "reviewer"
        return "coder"

    def _run_with_log_pty(
        self,
        cmd: list[str],
        *,
        cwd: Path,
        log_path: Path,
        label: str,
        progress_interval_seconds: int,
        check: bool,
        env: Mapping[str, str] | None,
        input_text: str | None,
        timeout_seconds: float | None = None,
        containment_role: str | None = None,
        broker: TestBrokerServer | None = None,
        turn_id: str | None = None,
    ) -> CommandResult:
        """Run a command attached to a pseudo-terminal, logging and capturing output.

        Some agents (notably Antigravity's `agy`) detect whether stdout is a TTY
        and silently drop their final response when it is not (a pipe / file /
        subprocess), see upstream antigravity-cli issue #76. Allocating a PTY makes
        the agent emit normally; we strip the resulting ANSI control sequences from
        the captured text before returning it. stdin/stdout/stderr all share the
        PTY slave, so returned stderr is always empty and stdout is the merged stream.
        """
        import pty
        import select

        if input_text is not None:
            raise ValueError("stdin text is not supported for PTY-backed commands")

        started = time.monotonic()
        deadline = started + timeout_seconds if timeout_seconds is not None else None
        next_progress = started + progress_interval_seconds
        header = f"$ {' '.join(cmd)}\n\n"
        chunks: list[bytes] = []
        capture_diagnostics: list[str] = []
        handle: InvocationHandle | None = None
        containment_evidence = None
        last_cgroup: dict[str, object] = {}
        with log_path.open("wb") as log_file:
            log_file.write(header.encode("utf-8"))
            log_file.flush()
            allocated_fds: tuple[int, int] | None = None
            launch_env = {**os.environ, **env} if env is not None else dict(os.environ)
            launch_env.update(agent_executable_environment(launch_env))
            if turn_id is not None:
                launch_env["AGENT_LOOP_INVOCATION_ID"] = turn_id
            if broker is not None:
                launch_env.update(broker.environment)

            def spawn_pty() -> subprocess.Popen[bytes]:
                nonlocal allocated_fds
                master_fd, slave_fd = pty.openpty()
                allocated_fds = (master_fd, slave_fd)
                try:
                    return subprocess.Popen(
                        list(handle.launcher_argv) if handle is not None and handle.managed else cmd,
                        cwd=cwd,
                        stdin=slave_fd,
                        stdout=slave_fd,
                        stderr=slave_fd,
                        close_fds=True,
                        start_new_session=True,
                        env=launch_env,
                        pass_fds=(
                            tuple(getattr(handle, "pass_fds", ()))
                            if handle is not None and handle.managed
                            else ()
                        ),
                    )
                except BaseException:
                    os.close(master_fd)
                    os.close(slave_fd)
                    allocated_fds = None
                    raise

            pty_role = containment_role or self._containment_role or self._role_from_label(label)
            handle = self._prepare_containment(
                cmd,
                role=pty_role,
                env=launch_env,
            )
            worker_budget = self._apply_worker_budget_env(pty_role, handle, launch_env)
            if broker is not None:
                broker.set_execution_context(
                    containment_handle=handle,
                    process_started=self._register_active_process,
                    process_finished=self._unregister_active_process,
                    worker_budget=worker_budget,
                )
            if handle is not None and handle.managed:
                # The closure reads this merged environment when the launcher
                # is spawned.  Keep the PTY slave and regular descriptors
                # inherited exactly as in the uncontained path.
                def spawn_pty_contained() -> subprocess.Popen[bytes]:
                    nonlocal allocated_fds
                    master_fd, slave_fd = pty.openpty()
                    allocated_fds = (master_fd, slave_fd)
                    try:
                        return subprocess.Popen(
                            list(handle.launcher_argv),
                            cwd=cwd,
                            stdin=slave_fd,
                            stdout=slave_fd,
                            stderr=slave_fd,
                            close_fds=True,
                            start_new_session=True,
                            env=launch_env,
                            pass_fds=tuple(getattr(handle, "pass_fds", ())),
                        )
                    except BaseException:
                        os.close(master_fd)
                        os.close(slave_fd)
                        allocated_fds = None
                        raise
                spawn_fn = spawn_pty_contained
                spawn_wall_time = time.time()
                spawn_monotonic = time.monotonic()
                before_identity = executable_identity(cmd[0])
                try:
                    proc, spawn_wall_time, spawn_monotonic, before_identity = self._spawn_with_retry(cmd, spawn_fn)
                except OSError:
                    self._close_containment(handle)
                    raise
            else:
                proc, spawn_wall_time, spawn_monotonic, before_identity = self._spawn_with_retry(cmd, spawn_pty)
            assert allocated_fds is not None
            master_fd, slave_fd = allocated_fds
            os.close(slave_fd)
            if handle is not None and handle.managed:
                handle.refresh_report()
                last_cgroup.update(sample_cgroup(handle.cgroup_path, handle.capabilities))
            self._register_active_process(proc)
            try:
                timed_out = False
                while True:
                    if handle is not None and handle.managed:
                        handle.refresh_report()
                        last_cgroup.update(sample_cgroup(handle.cgroup_path, handle.capabilities))
                    now = time.monotonic()
                    if deadline is not None and now >= deadline and proc.poll() is None:
                        timed_out = True
                        if handle is not None:
                            handle.terminate()
                        self._terminate_process_group(proc)
                    if timed_out:
                        wait_seconds = 0.1
                    elif deadline is not None:
                        wait_seconds = min(1.0, max(0.0, deadline - now))
                    else:
                        wait_seconds = 1.0
                    try:
                        ready, _, _ = select.select([master_fd], [], [], wait_seconds)
                    except OSError as exc:
                        capture_diagnostics.append(
                            f"capture_select_failed:{type(exc).__name__}:{exc}"
                        )
                        if proc.poll() is None:
                            self._terminate_process_group(proc)
                        break
                    if master_fd in ready:
                        try:
                            data = os.read(master_fd, 65536)
                        except OSError as exc:
                            # Linux reports EIO when the PTY slave closes. That is
                            # the normal equivalent of EOF; every other read
                            # failure is observable capture loss and must remain
                            # fail-closed for callers that classify quiet output.
                            if exc.errno == errno.EIO:
                                data = b""
                            else:
                                capture_diagnostics.append(
                                    f"capture_read_failed:{type(exc).__name__}:{exc}"
                                )
                                if proc.poll() is None:
                                    self._terminate_process_group(proc)
                                break
                        if data:
                            log_file.write(data)
                            log_file.flush()
                            chunks.append(data)
                        elif proc.poll() is not None:
                            break
                    elif proc.poll() is not None:
                        break
                    now = time.monotonic()
                    if now >= next_progress:
                        elapsed = int(now - started)
                        print(
                            f"[agent-loop {datetime.now().strftime('%H:%M:%S')}] "
                            f"{label} still running ({elapsed}s); log: {log_path}",
                            file=sys.stderr,
                            flush=True,
                        )
                        next_progress = now + progress_interval_seconds
            except KeyboardInterrupt:
                # The child runs in its own session and does not receive the
                # terminal SIGINT; kill its whole process group instead.
                if handle is not None:
                    handle.terminate()
                self._terminate_process_group(proc)
                if handle is not None:
                    _confirm_containment_empty(handle)
                    self._close_containment(handle)
                raise
            finally:
                self._unregister_active_process(proc)
                os.close(master_fd)
            returncode = None if timed_out else proc.wait()

            if handle is not None:
                report = handle.refresh_report()
                if handle.managed and report is None:
                    capture_diagnostics.append(
                        "no authoritative target shim report; launcher/unit failure"
                    )
                elif handle.managed and report is not None and report.state == "target-exec-error":
                    handle.target_exec_errno = report.errno_value
                    detail = f"target exec failed ({report.errno_value}): {report.error or 'unknown error'}"
                    capture_diagnostics.append(detail)
                    handle.diagnostics += (detail,)
                if handle.managed and report is not None and report.state == "target-exited" and returncode is not None:
                    returncode = report.returncode
                handle.refresh_resource_status()
                final_cgroup = {
                    **last_cgroup,
                    **sample_cgroup(handle.cgroup_path, handle.capabilities),
                }
                cleanup_confirmed = _confirm_containment_empty(handle)
                handle.refresh_resource_status()
                containment_evidence = evidence_for(
                    handle,
                    {},
                    final_cgroup,
                    cleanup_confirmed=cleanup_confirmed,
                )
                self._close_containment(handle)
                if handle.managed and report is None and returncode == 0:
                    returncode = 1

        raw = b"".join(chunks).decode("utf-8", errors="replace")
        output = strip_ansi(raw)
        exited = time.monotonic()
        result = CommandResult(
            cmd,
            cwd,
            output,
            "",
            returncode,
            ExecutionObservation(
                spawn_wall_time,
                spawn_monotonic,
                exited,
                exited - spawn_monotonic,
                before_identity,
                executable_identity(cmd[0]),
                self._interrupted,
            ),
            tuple(capture_diagnostics),
            list(handle.launcher_argv) if handle is not None and handle.managed else None,
            containment_evidence,
        )
        if check and returncode != 0:
            self._finish_test_broker(broker, turn_id)
            raise AgentLoopError(
                f"Command failed with exit {returncode}: {' '.join(cmd)}\n"
                f"log: {log_path}\n\nlast output:\n{tail_text(output)}"
            )
        self._finish_test_broker(broker, turn_id)
        return result
