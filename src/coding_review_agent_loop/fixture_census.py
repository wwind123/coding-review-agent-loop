"""Census-only fixture escapes (issue #2229).

A fixture run whose inner command, setup and teardown all exited 0, whose run
cgroup was readable, and whose every escaped process is listed and positively
external (readable unified cgroup outside the run cgroup, complete
time-ordered ancestry to init with no run root) is *census-limited*: its
outcome stays ``passed``, but its fixture record stays unclean, so it is never
cited as evidence and never supersedes a failure.  Everything short of that
proof still fails exactly as before.

This module owns the predicate, the bounded persisted census fact, the
outcome fold, the shared authoritative-pass guard and the operator-facing
naming.  It is a leaf at import time: ``local_test_evidence`` imports it, and
the few functions that decode round evidence import that module lazily.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from .fixture_supervisor import (
    ATTRIBUTION_UNDETERMINED,
    CUT_NOTICE,
    OWNERSHIP_ANCESTRY_INCOMPLETE,
    OWNERSHIP_CGROUP_UNREADABLE,
    OWNERSHIP_EXTERNAL,
    OWNERSHIP_RUN,
    PROOF_IDENTITY_CHANGED,
    PROOF_NO_ANCHOR,
    PROOF_PARENT_CGROUP,
    PROOF_PID1_PARENT,
    PROOF_RECYCLED,
    PROOF_SCOPE_DISCARDED,
    unified_cgroup_path,
)

FIXTURE_CLEANUP_CENSUS_ONLY_CAVEAT = (
    "fixture census limited: only external undetermined processes escaped"
)
CENSUS_LIMITED_DIAGNOSTIC = "census-limited-execution"
MAX_CENSUS_ENTRIES = 3
MAX_CENSUS_RECEIPTS = 3
MAX_CENSUS_CGROUP_BYTES = 512
MAX_CENSUS_COMM_BYTES = 64
MAX_CENSUS_TOTAL = 1_000_000
OWNERSHIPS = frozenset({
    OWNERSHIP_RUN, OWNERSHIP_EXTERNAL, OWNERSHIP_CGROUP_UNREADABLE, OWNERSHIP_ANCESTRY_INCOMPLETE,
})
PROOF_FAILURES = frozenset({
    PROOF_PID1_PARENT, PROOF_PARENT_CGROUP, PROOF_NO_ANCHOR, PROOF_RECYCLED,
    PROOF_IDENTITY_CHANGED, PROOF_SCOPE_DISCARDED,
    OWNERSHIP_RUN, OWNERSHIP_CGROUP_UNREADABLE, OWNERSHIP_ANCESTRY_INCOMPLETE,
})
CENSUS_ENTRY_FIELDS = frozenset({
    "comm", "pid", "ppid", "unified_cgroup", "cgroup_truncated", "ownership",
    "glob_clearable", "proof_failure", "suggested_scope",
})
CENSUS_FIELDS = frozenset({"census_limited", "foreign_scopes_declared", "entries_total", "entries"})
INCOMPLETE_REMEDY = "census details incomplete; no --fixture-foreign-scope glob can be suggested"
# Issue #2292: why a flagged process could not be proved unrelated.
REASON_TEXT = {
    OWNERSHIP_RUN: "it belongs to this run",
    OWNERSHIP_EXTERNAL: "no declared foreign scope covers it",
    OWNERSHIP_CGROUP_UNREADABLE: "the cgroup of this process or of the run is unknown",
    OWNERSHIP_ANCESTRY_INCOMPLETE: "its parent chain is incomplete",
    PROOF_PID1_PARENT: "its parent chain leads to init, so its origin is unknown",
    PROOF_PARENT_CGROUP: "an ancestor is in another cgroup",
    PROOF_NO_ANCHOR: "no ancestor from before the run was found",
    PROOF_RECYCLED: "a parent pid was reused",
    PROOF_IDENTITY_CHANGED: "a process changed during the check",
    PROOF_SCOPE_DISCARDED: "a scope for its cgroup would be discarded",
}
# The processes the fixture record lists; the live lines cover the same ones.
MAX_LISTED_ESCAPES = 8
ESCAPED_LINE_PREFIX = "escaped process pid="
CENSUS_LIMITED_RECEIPT_TEXT = (
    "this receipt is census-limited: the tests passed, but some processes could not be proved "
    "unrelated to the run, so it cannot be cited as evidence"
)
_UNBOUNDED = 1 << 20
_COMM_RE = re.compile(r"^[^\x00-\x1f\x7f`]*$")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# Predicate --------------------------------------------------------------------


def census_only_escape(event: object, *, forced: bool = False) -> bool:
    """Whether a supervisor cleanup event is a positively external census-only escape.

    True only for an ``escaped`` cleanup of an unforced supervisor with a
    known run cgroup, a complete (untruncated) escaped list, and every item
    ``undetermined`` with ``external-unscoped`` ownership.  Any absent,
    unknown or malformed field returns ``False`` (fail closed).
    """
    if forced or not isinstance(event, Mapping):
        return False
    if event.get("cleanup") != "escaped" or event.get("run_cgroup_known") is not True:
        return False
    items = event.get("escaped")
    count = event.get("escaped_count")
    if not isinstance(items, list) or not items or not _is_int(count) or count != len(items):
        return False
    return all(
        isinstance(item, Mapping)
        and item.get("attribution") == ATTRIBUTION_UNDETERMINED
        and item.get("ownership") == OWNERSHIP_EXTERNAL
        for item in items
    )


# Persisted fact -----------------------------------------------------------------


def _bounded_text(value: str, limit: int) -> tuple[str, bool]:
    encoded = value.encode("utf-8", errors="replace")
    if len(encoded) <= limit:
        return value, False
    return encoded[:limit].decode("utf-8", errors="ignore"), True


@dataclass(frozen=True)
class CensusEntry:
    comm: str
    pid: int
    ppid: int | None
    unified_cgroup: str
    cgroup_truncated: bool
    ownership: str
    glob_clearable: bool
    proof_failure: str | None
    suggested_scope: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "comm": self.comm, "pid": self.pid, "ppid": self.ppid,
            "unified_cgroup": self.unified_cgroup, "cgroup_truncated": self.cgroup_truncated,
            "ownership": self.ownership, "glob_clearable": self.glob_clearable,
            "proof_failure": self.proof_failure, "suggested_scope": self.suggested_scope,
        }

    @classmethod
    def from_mapping(cls, value: object) -> "CensusEntry":
        if not isinstance(value, Mapping) or set(value) != CENSUS_ENTRY_FIELDS:
            raise ValueError("census entry has unknown or missing fields")
        comm, pid, ppid = value["comm"], value["pid"], value["ppid"]
        cgroup, suggested = value["unified_cgroup"], value["suggested_scope"]
        if (
            not isinstance(comm, str) or len(comm.encode("utf-8")) > MAX_CENSUS_COMM_BYTES
            or not _COMM_RE.match(comm)
        ):
            raise ValueError("census comm is malformed")
        if not _is_int(pid) or not 0 < pid <= 2**31 or not (ppid is None or (_is_int(ppid) and 0 <= ppid <= 2**31)):
            raise ValueError("census pid is malformed")
        if not isinstance(cgroup, str) or len(cgroup.encode("utf-8")) > MAX_CENSUS_CGROUP_BYTES or "\x00" in cgroup:
            raise ValueError("census cgroup is malformed")
        for flag in ("cgroup_truncated", "glob_clearable"):
            if not isinstance(value[flag], bool):
                raise ValueError(f"census {flag} is not a boolean")
        if value["ownership"] not in OWNERSHIPS:
            raise ValueError("census ownership is unknown")
        if value["proof_failure"] is not None and value["proof_failure"] not in PROOF_FAILURES:
            raise ValueError("census proof failure is unknown")
        if suggested is not None and (
            not isinstance(suggested, str) or not suggested.startswith("/")
            or len(suggested.encode("utf-8")) > MAX_CENSUS_CGROUP_BYTES
            or any(char in suggested for char in ("\x00", "\n", "\r", "'"))
            or ".." in suggested.split("/")
        ):
            raise ValueError("census suggested scope is malformed")
        return cls(
            comm=comm, pid=pid, ppid=ppid, unified_cgroup=cgroup,
            cgroup_truncated=value["cgroup_truncated"], ownership=str(value["ownership"]),
            glob_clearable=value["glob_clearable"], proof_failure=value["proof_failure"],
            suggested_scope=suggested,
        )


@dataclass(frozen=True)
class CensusFact:
    """The bounded census fact of one fixture record (issue #2229)."""

    census_limited: bool = False
    foreign_scopes_declared: bool = False
    entries_total: int = 0
    entries: tuple[CensusEntry, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "census_limited": self.census_limited,
            "foreign_scopes_declared": self.foreign_scopes_declared,
            "entries_total": self.entries_total,
            "entries": [entry.to_dict() for entry in self.entries[:MAX_CENSUS_ENTRIES]],
        }

    @classmethod
    def from_mapping(cls, value: object) -> "CensusFact":
        """Strictly decode; any deviation raises ``ValueError``."""
        if not isinstance(value, Mapping) or set(value) != CENSUS_FIELDS:
            raise ValueError("census fact has unknown or missing fields")
        if not isinstance(value["census_limited"], bool) or not isinstance(value["foreign_scopes_declared"], bool):
            raise ValueError("census flags are not booleans")
        total, entries = value["entries_total"], value["entries"]
        if not _is_int(total) or not 0 <= total <= MAX_CENSUS_TOTAL:
            raise ValueError("census total is out of range")
        if not isinstance(entries, list) or len(entries) > MAX_CENSUS_ENTRIES or len(entries) > total:
            raise ValueError("census entries are malformed")
        return cls(
            census_limited=value["census_limited"],
            foreign_scopes_declared=value["foreign_scopes_declared"],
            entries_total=total,
            entries=tuple(CensusEntry.from_mapping(entry) for entry in entries),
        )


def _suggested_pattern(item: Mapping[str, object]) -> str | None:
    """The supervisor's suggested scope, when it is a valid operator option value."""
    suggested = item.get("suggested_scope")
    if not isinstance(suggested, str) or item.get("glob_clearable") is not True:
        return None
    from .config import validate_fixture_foreign_scopes

    try:
        validate_fixture_foreign_scopes((suggested,))
    except Exception:
        return None
    return suggested


def _entry_from_event(item: Mapping[str, object]) -> CensusEntry | None:
    pid, ppid = item.get("pid"), item.get("ppid")
    if not _is_int(pid) or pid <= 0:
        return None
    raw_cgroup = item.get("unified_cgroup")
    cgroup, truncated = _bounded_text(raw_cgroup, MAX_CENSUS_CGROUP_BYTES) if isinstance(raw_cgroup, str) else ("", True)
    comm = "".join(char for char in str(item.get("comm") or "") if char.isprintable() and char != "`")
    comm, _ = _bounded_text(comm, MAX_CENSUS_COMM_BYTES)
    ownership = item.get("ownership") if item.get("ownership") in OWNERSHIPS else OWNERSHIP_ANCESTRY_INCOMPLETE
    clearable = item.get("glob_clearable") is True
    failure = item.get("proof_failure") if item.get("proof_failure") in PROOF_FAILURES else None
    suggested = _suggested_pattern(item)
    if suggested is not None and (
        "'" in suggested or len(suggested.encode("utf-8")) > MAX_CENSUS_CGROUP_BYTES
    ):
        suggested = None
    return CensusEntry(
        comm=comm, pid=pid, ppid=ppid if _is_int(ppid) and ppid >= 0 else None,
        unified_cgroup=cgroup, cgroup_truncated=truncated, ownership=str(ownership),
        glob_clearable=clearable, proof_failure=failure, suggested_scope=suggested,
    )


def census_fact_from_event(event: object, *, forced: bool = False) -> CensusFact | None:
    """The census fact for a census-only escape event, else ``None``.

    ``census_limited`` stays ``False`` here; only the fold step sets it once
    the inner command, setup and teardown are all known to have exited 0.
    """
    if not census_only_escape(event, forced=forced):
        return None
    assert isinstance(event, Mapping)
    items = [item for item in event["escaped"] if isinstance(item, Mapping)]
    entries = tuple(entry for item in items[:MAX_CENSUS_ENTRIES] if (entry := _entry_from_event(item)) is not None)
    return CensusFact(
        census_limited=False,
        foreign_scopes_declared=event.get("foreign_scopes_declared") is True,
        entries_total=min(len(items), MAX_CENSUS_TOTAL),
        entries=entries,
    )


# Fold and guards ------------------------------------------------------------------


def fold_fixture_outcome(
    outcome: str, record: Any, *, inner_rc: object = 0,
) -> tuple[str, Any, tuple[str, ...]]:
    """``(folded outcome, record, added caveats)`` for a completed fixture run.

    A passed run whose only defect is a census-only escape keeps ``passed``
    with ``census.census_limited`` set; every other unclean record fails.
    """
    if outcome != "passed" or record.clean:
        return outcome, record, ()
    census = getattr(record, "census", None)
    if (
        census is not None
        and _is_int(record.setup_status) and record.setup_status == 0
        and _is_int(record.teardown_status) and record.teardown_status == 0
        and record.cleanup == "escaped"
        and (inner_rc is None or (_is_int(inner_rc) and inner_rc == 0))
    ):
        return "passed", replace(record, census=replace(census, census_limited=True)), (
            FIXTURE_CLEANUP_CENSUS_ONLY_CAVEAT,
        )
    return "failed", record, ()


def record_is_census_limited(record: object) -> bool:
    census = getattr(record, "census", None)
    return bool(census is not None and census.census_limited is True and getattr(record, "cleanup", None) == "escaped")


def _decoded_record(fixture: object) -> tuple[object | None, bool]:
    from .local_test_evidence import FixtureRecord, decode_fixture_record

    if fixture is None:
        return None, True
    if isinstance(fixture, FixtureRecord):
        return fixture, True
    record, problems = decode_fixture_record(fixture)
    return record, not problems


def authoritative_fixture_pass(fixture: object) -> bool:
    """Whether a passed row's fixture record lets it count as authoritative.

    True for a fixture-less row, or for a decodable clean record that is not
    census-limited.  A census-limited pass is never authoritative.
    """
    record, readable = _decoded_record(fixture)
    if record is None:
        return True
    return readable and bool(getattr(record, "clean", False)) and not record_is_census_limited(record)


def observation_is_census_limited(observation: object) -> bool:
    """A passed observation whose decoded fixture record is census-limited."""
    if isinstance(observation, Mapping):
        outcome, fixture = observation.get("outcome"), observation.get("fixture")
    else:
        outcome, fixture = getattr(observation, "outcome", None), getattr(observation, "fixture", None)
    if outcome != "passed" or fixture is None:
        return False
    record, readable = _decoded_record(fixture)
    return readable and record_is_census_limited(record)


# Live diagnostics (issue #2292) ------------------------------------------------------
#
# Rendered from the cleanup event into the broker response, never persisted.
# ``safe_text(value, limit)`` is the caller's sanitizer; ``limit`` is in bytes.

SafeText = Callable[[object, int], str]


def _size(text: str) -> int:
    return len(text.encode("utf-8", errors="replace"))


def fit_line(text: str, limit: int, safe_text: SafeText, *, notice: str = CUT_NOTICE, cut: bool = False) -> str:
    """Sanitize one line and end it with ``notice`` when any of it is missing."""
    safe = safe_text(text, _UNBOUNDED)
    if not cut and _size(safe) <= limit:
        return safe
    return _bounded_text(safe, max(0, limit - _size(notice)))[0] + notice


def _process_line(
    kind: str, item: Mapping[str, object], cgroup: str | None, limit: int, safe_text: SafeText, *, facts: str = "",
) -> str:
    """One process, with its cgroup last so that a cut never hides anything else."""
    pid = item.get("pid")
    raw = item.get("cgroup_text")
    raw = raw if isinstance(raw, str) else ""
    if cgroup is None:
        # Without a ``0::`` path (cgroup v1) keep the lines visibly apart:
        # sanitizing deletes newlines.
        cgroup = unified_cgroup_path(raw) or "; ".join(raw.splitlines())
    comm = safe_text(item.get("comm"), MAX_CENSUS_COMM_BYTES)
    return fit_line(
        f"{kind} pid={pid} uid={item.get('uid')} comm={comm} {facts}cgroup={cgroup or 'unreadable'}",
        limit, safe_text, notice=f" [cgroup cut short; read /proc/{pid}/cgroup]",
        cut=item.get("cgroup_cut") is True or safe_text(cgroup, _UNBOUNDED) != cgroup,
    )


def foreign_process_line(item: Mapping[str, object], *, limit: int, safe_text: SafeText) -> str:
    return _process_line("foreign process (declared foreign scope)", item, None, limit, safe_text)


def _reason(item: Mapping[str, object]) -> str:
    if item.get("glob_clearable") is True:
        code: object = OWNERSHIP_EXTERNAL
    else:
        code = item.get("proof_failure") or item.get("ownership")
    if not isinstance(code, str) or code not in REASON_TEXT:
        return "unknown"
    return f"{code} ({REASON_TEXT[code]})"


def escaped_process_lines(event: Mapping[str, object], *, limit: int, safe_text: SafeText) -> list[str]:
    """Each listed escape with its cgroup, reason and suggested scope; at most 17 lines."""
    raw = event.get("escaped")
    items = [item for item in raw if isinstance(item, Mapping)] if isinstance(raw, list) else []
    lines: list[str] = []
    for item in items[:MAX_LISTED_ESCAPES]:
        attribution = item.get("attribution")
        attribution = attribution if attribution in {OWNERSHIP_RUN, ATTRIBUTION_UNDETERMINED} else "unknown"
        unified = item.get("unified_cgroup")
        lines.append(_process_line(
            "escaped process", item, unified if isinstance(unified, str) else None, limit, safe_text,
            facts=f"attribution={attribution} reason={_reason(item)} ",
        ))
        pattern = _suggested_pattern(item)
        if pattern is None:
            continue
        line = (
            f"suggested scope for pid {item.get('pid')}: --fixture-foreign-scope '{pattern}' "
            "(operator option on the orchestrator command)"
        )
        if "'" in pattern or safe_text(line, limit) != line:
            line = f"a suggested scope for pid {item.get('pid')} exists but cannot be shown in full"
        lines.append(line)
    count = event.get("escaped_count")
    omitted = max(count if _is_int(count) else 0, len(items)) - min(len(items), MAX_LISTED_ESCAPES)
    if omitted > 0:
        lines.append(f"{omitted} more escaped process(es) not listed")
    return lines


def unmatched_scope_line(event: Mapping[str, object], *, limit: int, safe_text: SafeText) -> str:
    """Name the declared scopes that matched nothing in this run, or ``""``."""
    raw, count = event.get("unmatched_scopes"), event.get("unmatched_scopes_count")
    patterns = [item for item in raw if isinstance(item, str)] if isinstance(raw, list) else []
    total = max(count if _is_int(count) else 0, len(patterns))
    if not total:
        return ""

    def render(shown: list[str]) -> str:
        hidden = total - len(shown)
        return (
            "for information: declared foreign scope(s) that matched no flagged or foreign process "
            "in this run: " + (", ".join(shown) or "none can be shown in full")
            + (f" (+{hidden} more not shown)" if hidden else "")
        )

    shown: list[str] = []
    for pattern in patterns:
        line = render([*shown, f"'{pattern}'"])
        if safe_text(line, limit) == line:
            shown.append(f"'{pattern}'")
    return render(shown)


# Naming -------------------------------------------------------------------------------


def _remedy(entry: CensusEntry, *, declared: bool) -> str:
    if entry.cgroup_truncated or (entry.glob_clearable and not entry.suggested_scope):
        return INCOMPLETE_REMEDY
    if entry.glob_clearable and entry.suggested_scope:
        text = f"operator remedy: --fixture-foreign-scope '{entry.suggested_scope}'"
    elif entry.ppid is None:
        text = "no --fixture-foreign-scope glob can be determined: parent pid unknown"
    else:
        text = "no --fixture-foreign-scope glob can clear it: " + (entry.proof_failure or "unknown-reason")
    if declared:
        text += " (the declared foreign scopes did not cover this process)"
    return text


def census_receipt_lines(observation: object) -> list[str]:
    """Bounded lines naming one receipt's escaped processes and their remedy."""
    if isinstance(observation, Mapping):
        receipt, fixture = observation.get("receipt_id"), observation.get("fixture")
    else:
        receipt, fixture = getattr(observation, "receipt_id", None), getattr(observation, "fixture", None)
    label = f"receipt {str(receipt)[:16]}" if receipt else "receipt"
    record, readable = _decoded_record(fixture)
    census = getattr(record, "census", None) if readable else None
    if census is None or not census.entries:
        return [f"- {label}: {INCOMPLETE_REMEDY}"]
    lines = [f"- {label}: {census.entries_total} escaped process(es) outside the run's cgroup and ancestry"]
    for entry in census.entries:
        ppid = "unknown" if entry.ppid is None else str(entry.ppid)
        lines.append(
            f"  - comm={entry.comm or '?'} pid={entry.pid} ppid={ppid} cgroup={entry.unified_cgroup or '?'}"
            + ("..." if entry.cgroup_truncated else "")
            + f"; {_remedy(entry, declared=census.foreign_scopes_declared)}"
        )
    omitted = census.entries_total - len(census.entries)
    if omitted > 0:
        lines.append(f"  - and {omitted} more escaped process(es) not listed")
    return lines


def census_limited_observations(evidence: object) -> list[object]:
    """Census-limited receipts of a bounded round evidence string or decoded evidence."""
    from .local_test_evidence import decode_bounded_evidence

    decoded = decode_bounded_evidence(evidence) if isinstance(evidence, str) else evidence
    observations: Iterable[object] = getattr(decoded, "observations", ()) or ()
    return [item for item in observations if observation_is_census_limited(item)]


def census_limitation_lines(evidence: object) -> list[str]:
    """Bounded naming for every census-limited receipt, or ``[]``."""
    receipts = census_limited_observations(evidence)
    if not receipts:
        return []
    lines: list[str] = []
    for observation in receipts[:MAX_CENSUS_RECEIPTS]:
        lines.extend(census_receipt_lines(observation))
    if len(receipts) > MAX_CENSUS_RECEIPTS:
        lines.append(f"- and {len(receipts) - MAX_CENSUS_RECEIPTS} more census-limited receipt(s) not listed")
    return lines


def census_cause_clause(evidence: object) -> str:
    """The evidence-only cause clause when census-limited receipts exist, else ``""``."""
    try:
        lines = census_limitation_lines(evidence) if evidence else []
    except Exception:  # noqa: BLE001 - naming is advisory
        return ""
    if not lines:
        return ""
    return (
        "census-limited fixture receipts: the tests passed, but the fixture census found "
        "processes it could not prove foreign, so the receipts cannot be cited. "
        "--fixture-foreign-scope is an operator-only remedy on the orchestrator command:\n"
        + "\n".join(lines)
    )


def census_stall_text(evidence: object) -> str:
    """Census naming for the evidence-stall stop text, newline-terminated, or ``""``."""
    clause = census_cause_clause(evidence)
    return f"Census cause: {clause}\n" if clause else ""


def census_section(lines: Iterable[str]) -> str:
    """The coder prompt's own census section; never inside the failure/--rerun block."""
    body = "\n".join(lines)
    if not body:
        return ""
    return (
        "Census-limited local evidence:\n"
        "These run-tests receipts passed, but the fixture census found escaped processes it "
        "could not prove foreign, so they are not citable. Rerunning the same command does "
        "not change that. Only the operator can clear them with --fixture-foreign-scope on "
        "the orchestrator command, a waiver, or human evidence:\n" + body
    )
