"""Clearing a failure that a missing environment variable caused (issue #2268).

A later pass may supersede a live failure although its environment differs, but
only when it adds variables and changes or removes none, and only when every
test that failed is proven to have run and passed.  The proof is a pair of
per-test digest sets that the injected worker-cap plugin writes to the private
``run-tests`` report; nothing here parses test output or model-written text.

This is a leaf module.  Per-test facts and environment bytes stay in process
memory: only the names of the added variables ever leave it.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence


# Mirrors ``_MAX_OUTCOME_DIGESTS`` in ``pytest_plugin/_agent_loop_worker_cap.py``.
MAX_OUTCOME_DIGESTS = 50_000
MAX_OUTCOME_REPORT_BYTES = 8 * 1024 * 1024
_SESSION_KINDS = frozenset({"decision", "confirmed", "refused", "executed", "outcomes"})
_OUTCOME_KEYS = frozenset({"session", "seq", "pid", "budget", "mode", "kind", "exit_code"})
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")

REASON_ENVIRONMENT_DIFFERENT = "environment identity is different"
REASON_FAILED_TESTS_NOT_PROVEN = (
    "variables were added and the failed tests did not all run and pass in the later run"
)
REASON_TEST_RESULTS_UNAVAILABLE = (
    "variables were added and per-test results are unavailable for one of the runs"
)
ADDITION_REASONS = frozenset({REASON_FAILED_TESTS_NOT_PROVEN, REASON_TEST_RESULTS_UNAVAILABLE})

# Attached only to the cleared failure, never to the pass.
ADDED_ENVIRONMENT_CAVEAT_PREFIX = "superseded by a run with added environment variable(s): "
_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(_NAME)
_CAVEAT_RE = re.compile(re.escape(ADDED_ENVIRONMENT_CAVEAT_PREFIX) + rf"(?P<names>{_NAME}(?:, {_NAME})*)")

# Issue #2280: bounds of the names-only line about two differing environments.
MAX_DIFFERENCE_NAMES = 16
MAX_DIFFERENCE_LINE_BYTES = 1024
# Optional field of the broker's result frame that carries the line.
BROKER_ENVIRONMENT_DIFFERENCE_FIELD = "environment_difference"

MISSING_VARIABLE_RULE = (
    "An exact rerun replays the recorded environment, so it cannot clear a failure caused by a "
    "missing environment variable. In that case set the variable on the run-tests process and "
    "repeat the same command (`NAME=... agent-loop run-tests -- <same command>`), not inside the "
    "inner command, which would change the command identity."
)


@dataclass(frozen=True)
class TestOutcomes:
    """Per-test digests of one direct pytest session; live process memory only."""

    __test__ = False  # not a pytest class

    exit_code: int
    failed: frozenset[str] = field(default=frozenset(), repr=False)
    passed: frozenset[str] = field(default=frozenset(), repr=False)


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate key")
    return value


def read_test_outcomes(
    report_path: Path | None, *, command_class: str, returncode: int | None
) -> TestOutcomes | None:
    """The run's per-test digests, or ``None`` when anything about them is in doubt.

    Requires a direct pytest command, a fully parseable report, exactly one
    claimed session with exactly one well-formed ``outcomes`` record, and a
    recorded exit code equal to the final return code of the process.
    """
    if report_path is None or command_class != "direct-pytest":
        return None
    try:
        with open(report_path, "rb") as stream:
            raw = stream.read(MAX_OUTCOME_REPORT_BYTES + 1)
        if len(raw) > MAX_OUTCOME_REPORT_BYTES:
            return None
        rows = [
            json.loads(line, object_pairs_hook=_unique_keys)
            for line in raw.decode("utf-8").split("\n") if line.strip()
        ]
    except (OSError, ValueError, RecursionError):
        return None
    if not all(isinstance(row, dict) and isinstance(row.get("kind"), str) for row in rows):
        return None
    claimed = [row for row in rows if row["kind"] in _SESSION_KINDS]
    sessions = [row.get("session") for row in claimed]
    if not sessions or not isinstance(sessions[0], str) or any(item != sessions[0] for item in sessions):
        return None
    records = [row for row in claimed if row["kind"] == "outcomes"]
    if len(records) != 1:
        return None
    (record,) = records
    exit_code = record.get("exit_code")
    if type(exit_code) is not int or type(returncode) is not int or exit_code != returncode:
        return None
    key = {0: "passed", 1: "failed"}.get(exit_code)
    # A record without its digest list says the plugin could not vouch for them.
    if key is None or record.keys() != _OUTCOME_KEYS | {key}:
        return None
    digests = record[key]
    if (
        not isinstance(digests, list)
        or len(digests) > MAX_OUTCOME_DIGESTS
        or not all(isinstance(item, str) and _DIGEST_RE.fullmatch(item) for item in digests)
    ):
        return None
    unique = frozenset(digests)
    if len(unique) != len(digests):
        return None
    return TestOutcomes(exit_code, **{key: unique})


def parse_canonical_environment(raw: bytes) -> dict[str, bytes]:
    """Decode ``canonical_environment_bytes``; raises on malformed input."""
    result: dict[str, bytes] = {}
    offset = 0
    while offset < len(raw):
        parts = []
        for _ in range(2):
            size = struct.unpack_from(">I", raw, offset)[0]
            offset += 4
            if size > len(raw) - offset:
                raise ValueError("invalid canonical entry length")
            parts.append(raw[offset:offset + size])
            offset += size
        name = parts[0].decode("utf-8")
        parts[1].decode("utf-8")
        if name in result:
            raise ValueError("duplicate canonical entry")
        result[name] = parts[1]
    return result


def describe_environment_difference(
    current: bytes, earlier: bytes, earlier_receipt: str | None, *, safe_text: Callable[[str], str]
) -> str:
    """One bounded, names-only line for two differing environments (issue #2280).

    A diagnostic for local stderr only; never input to a verdict, never raises
    on malformed bytes, and never carries a value.  A name that is not a plain
    identifier, or that would not survive ``safe_text``, is only counted.
    """
    head = (
        f"environment differs from earlier run {safe_text(earlier_receipt or 'without a receipt')} "
        "of the same command; "
    )
    tail = "; values are never shown"
    try:
        before, after = parse_canonical_environment(earlier), parse_canonical_environment(current)
    except (ValueError, struct.error):
        return f"{head}the variable names are unavailable"
    differing = [
        name for name in sorted(before.keys() | after.keys()) if before.get(name) != after.get(name)
    ]

    def render(names: list[str]) -> str:
        hidden = len(differing) - len(names)
        listed = ", ".join(names) or "none can be shown"
        return f"{head}variable name(s): {listed}{f' (+{hidden} more not shown)' if hidden else ''}{tail}"

    shown: list[str] = []
    for name in differing:
        if len(shown) == MAX_DIFFERENCE_NAMES:
            break
        if (
            _NAME_RE.fullmatch(name) and safe_text(name) == name
            and len(render([*shown, name]).encode("utf-8")) <= MAX_DIFFERENCE_LINE_BYTES
        ):
            shown.append(name)
    return render(shown)


def environment_difference_records(
    rows: Sequence[Any], partners: Mapping[int, int], *, safe_text: Callable[[str], str]
) -> tuple[tuple[str, str, str], ...]:
    """``(receipt, earlier receipt, line)`` per row still labelled ``different``.

    ``partners`` maps a row index to the earlier row whose comparison set its
    label, so the names always explain that label.
    """
    return tuple(
        (rows[index].receipt_id or "", rows[earlier].receipt_id or "", describe_environment_difference(
            rows[index].environment_identity.canonical_bytes,
            rows[earlier].environment_identity.canonical_bytes,
            rows[earlier].receipt_id, safe_text=safe_text,
        ))
        for index, earlier in sorted(partners.items())
        if rows[index].environment_state == "different"
    )


def decode_environment_difference(
    response: Mapping[str, object], *, safe_text: Callable[[str, int], str]
) -> str:
    """The client's view of the broker's optional line; empty from an older broker."""
    value = response.get(BROKER_ENVIRONMENT_DIFFERENCE_FIELD)
    return safe_text(value, MAX_DIFFERENCE_LINE_BYTES) if isinstance(value, str) else ""


def added_variable_names(failure: bytes, passing: bytes) -> tuple[str, ...] | None:
    """Every variable ``passing`` adds, or ``None`` unless it only adds some."""
    try:
        before, after = parse_canonical_environment(failure), parse_canonical_environment(passing)
    except (ValueError, struct.error):
        return None
    if any(after.get(name) != value for name, value in before.items()):
        return None
    return tuple(sorted(after.keys() - before.keys())) or None


def added_environment_caveat(names: Iterable[str], *, safe_text: Callable[[str], str]) -> str | None:
    """The caveat naming every added variable, or ``None`` if it cannot name them all."""
    items = tuple(names)
    if not items or not all(_NAME_RE.fullmatch(name) for name in items):
        return None
    caveat = ADDED_ENVIRONMENT_CAVEAT_PREFIX + ", ".join(items)
    return caveat if safe_text(caveat) == caveat else None


def names_from_caveats(caveats: Iterable[object]) -> tuple[str, ...]:
    """The variable names a cleared failure's caveat records; display only."""
    for item in caveats:
        match = _CAVEAT_RE.fullmatch(item) if isinstance(item, str) else None
        if match is not None:
            return tuple(match.group("names").split(", "))
    return ()


def judge_different_environment(
    failure: Any, passing: Any, *, safe_text: Callable[[str], str]
) -> tuple[str | None, str | None]:
    """``(rejection reason, None)`` or ``(None, caveat for the failure)``.

    Called only for two live observations whose environments were compared as
    ``different``, after every other supersession check has passed.
    """
    names = added_variable_names(
        failure.environment_identity.canonical_bytes, passing.environment_identity.canonical_bytes
    )
    if names is None:
        return REASON_ENVIRONMENT_DIFFERENT, None
    failed, passed = failure.test_outcomes, passing.test_outcomes
    if (
        failed is None or passed is None
        or failure.outcome != "failed" or failure.returncode != 1 or failed.exit_code != 1
        or passing.returncode != 0 or passed.exit_code != 0
        or not failed.failed
    ):
        return REASON_TEST_RESULTS_UNAVAILABLE, None
    if not failed.failed <= passed.passed:
        return REASON_FAILED_TESTS_NOT_PROVEN, None
    caveat = added_environment_caveat(names, safe_text=safe_text)
    return (REASON_ENVIRONMENT_DIFFERENT, None) if caveat is None else (None, caveat)


def refused_on_environment_or_tests(reason: str | None) -> bool:
    """Whether a rejection came from the environment or per-test checks."""
    return reason is not None and (
        reason in ADDITION_REASONS or reason.startswith("environment identity is ")
    )


def refused_on_observed_difference(reason: str | None) -> bool:
    """Whether a rejection proves that the two environments differ (#2269).

    An unknown comparison is excluded: it observed no difference.
    """
    return reason == REASON_ENVIRONMENT_DIFFERENT or reason in ADDITION_REASONS
