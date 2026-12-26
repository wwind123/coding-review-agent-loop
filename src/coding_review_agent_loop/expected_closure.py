"""Construction and reconciliation of the expected issue-closing contract."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from collections.abc import Iterable

from .errors import AgentLoopError


def normalize_issue_ids(
    value: Iterable[object] | None,
    *,
    field_name: str = "expected_closing_issue_ids",
) -> tuple[int, ...] | None:
    """Normalize an optional issue-id declaration without treating bool as int."""
    if value is None:
        return None
    try:
        iterator = iter(value)
    except TypeError as exc:
        raise AgentLoopError(f"{field_name} must be an iterable of issue IDs.") from exc
    result: set[int] = set()
    for index, raw in enumerate(iterator):
        if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
            raise AgentLoopError(
                f"{field_name} item at index {index} must be a positive integer (not a bool)."
            )
        result.add(raw)
    return tuple(sorted(result))


def contract_hash(issue_ids: Iterable[int]) -> str:
    normalized = normalize_issue_ids(issue_ids, field_name="contract") or ()
    return hashlib.sha256(
        json.dumps(list(normalized), separators=(",", ":")).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class ExpectedClosingContract:
    issue_ids: tuple[int, ...]
    hash: str
    supersedes_hash: str | None = None
    # True when the primary issue is deliberately left out of ``issue_ids``
    # because its PR only refers to it (#2271).  ``issue_ids`` may then be
    # empty, which is a resolved contract and not a missing one.
    keep_open: bool = False


def make_contract(
    issue_ids: Iterable[object],
    *,
    supersedes_hash: str | None = None,
    keep_open: bool = False,
) -> ExpectedClosingContract:
    normalized = normalize_issue_ids(issue_ids, field_name="expected_closing_issue_ids")
    assert normalized is not None
    return ExpectedClosingContract(
        normalized, contract_hash(normalized), supersedes_hash, keep_open
    )


def keep_open_after_closing_error(issue_number: int) -> AgentLoopError:
    """The recorded contract closes the issue, but this run asks to keep it open."""
    return AgentLoopError(
        f"--keep-issue-open cannot be applied: the recorded expected closing contract "
        f"already closes issue #{issue_number}, and a recorded contract cannot be narrowed "
        "(not even with --supersede-expected-closing-contract). No durable metadata changed. "
        "Either close that PR unmerged and start a fresh attempt with --keep-issue-open where "
        "the flow allows one (`agent-loop issue` without --plan-first), or rerun without the "
        f"flag, merge the PR, and reopen issue #{issue_number} by hand."
    )


def closing_after_keep_open_error(issue_number: int) -> AgentLoopError:
    """The issue is kept open, but a declaration asks to close it."""
    return AgentLoopError(
        f"Issue #{issue_number} is kept open by this PR (--keep-issue-open), so it cannot also "
        "be an expected closing issue. That choice cannot be changed once recorded, not even "
        "with --supersede-expected-closing-contract. No durable metadata changed. Remove "
        f"#{issue_number} from --expected-closing-issue or from the plan's "
        "additional_closing_issue_ids; if the PR turns out to finish the issue, close "
        f"issue #{issue_number} by hand after the merge."
    )


def _contract_conflict(
    *,
    recovered: tuple[int, ...],
    current: tuple[int, ...],
    supersede: bool,
) -> AgentLoopError:
    recovered_text = "{" + ", ".join(f"#{item}" for item in recovered) + "}"
    current_text = "{" + ", ".join(f"#{item}" for item in current) + "}"
    if supersede:
        detail = (
            "--supersede-expected-closing-contract only permits a proper superset; "
            "narrowing, replacement, and equality require canonical-metadata correction "
            "before resume."
        )
    else:
        detail = (
            "omit the explicit declaration to reuse the recovered contract, or use "
            "--supersede-expected-closing-contract for a proper-superset widening."
        )
    return AgentLoopError(
        "Expected closing contract conflict: recovered "
        f"{recovered_text}, current {current_text}. No durable metadata changed; {detail}"
    )


def reconcile_contracts(
    recovered: Iterable[object],
    current: Iterable[object],
    *,
    supersede: bool = False,
    keep_open: bool = False,
) -> ExpectedClosingContract:
    """Reconcile a durable contract with a current explicit declaration."""
    recovered_ids = normalize_issue_ids(recovered, field_name="recovered contract") or ()
    current_ids = normalize_issue_ids(current, field_name="current contract") or ()
    if recovered_ids == current_ids:
        if supersede:
            raise _contract_conflict(
                recovered=recovered_ids, current=current_ids, supersede=True
            )
        return make_contract(current_ids, keep_open=keep_open)
    if supersede and set(recovered_ids) < set(current_ids):
        return make_contract(
            current_ids, supersedes_hash=contract_hash(recovered_ids), keep_open=keep_open
        )
    raise _contract_conflict(
        recovered=recovered_ids, current=current_ids, supersede=supersede
    )


def resolve_issue_contract(
    *,
    primary_issue: int,
    cli_additions: Iterable[object] | None,
    plan_additions: Iterable[object] | None,
    recovered: Iterable[object] | None = None,
    supersede: bool = False,
    keep_open: bool = False,
    recovered_keep_open: bool = False,
) -> ExpectedClosingContract:
    """Resolve issue-mode additions while retaining the primary issue.

    ``keep_open`` is this run's declaration that the primary issue stays open
    (#2271); ``recovered_keep_open`` is the recorded choice.  A recorded choice
    always wins over an absent declaration and never changes direction.
    """
    primary = normalize_issue_ids((primary_issue,), field_name="primary issue") or ()
    cli = normalize_issue_ids(cli_additions, field_name="--expected-closing-issue")
    plan = normalize_issue_ids(
        plan_additions, field_name="additional_closing_issue_ids"
    )
    explicit = cli is not None or plan is not None
    additions = set(cli or ()) | set(plan or ())
    if recovered is not None and keep_open and not recovered_keep_open:
        raise keep_open_after_closing_error(primary_issue)
    kept_open = keep_open if recovered is None else recovered_keep_open
    if kept_open and primary_issue in additions:
        raise closing_after_keep_open_error(primary_issue)
    current = tuple(sorted(additions if kept_open else set(primary) | additions))
    if recovered is None:
        if supersede:
            raise AgentLoopError(
                "--supersede-expected-closing-contract requires an existing recovered "
                "expected closing contract; no durable metadata changed."
            )
        return make_contract(current, keep_open=kept_open)
    recovered_ids = normalize_issue_ids(recovered, field_name="recovered contract") or ()
    if kept_open and primary_issue in recovered_ids:
        raise AgentLoopError(
            f"Recovered expected closing contract {recovered_ids!r} closes issue "
            f"#{primary_issue} although it is recorded as kept open. No durable metadata changed."
        )
    if not kept_open and primary_issue not in recovered_ids:
        raise AgentLoopError(
            f"Recovered expected closing contract {recovered_ids!r} does not retain "
            f"the actual primary issue #{primary_issue}. No durable metadata changed."
        )
    if not explicit:
        if supersede:
            raise AgentLoopError(
                "--supersede-expected-closing-contract requires an explicit full "
                "expected-closing declaration; no durable metadata changed."
            )
        return make_contract(recovered_ids, keep_open=kept_open)
    return reconcile_contracts(
        recovered_ids, current, supersede=supersede, keep_open=kept_open
    )


def resolve_direct_contract(
    *,
    explicit: Iterable[object] | None,
    recovered: Iterable[object] | None = None,
    supersede: bool = False,
    keep_open_issue: int | None = None,
) -> ExpectedClosingContract | None:
    """Resolve direct/managed PR mode without inferring from PR prose.

    ``keep_open_issue`` names the issue that the recorded contract keeps open.
    """
    kept_open = keep_open_issue is not None
    if keep_open_issue is not None and explicit is not None:
        explicit = normalize_issue_ids(explicit, field_name="--expected-closing-issue") or ()
        if keep_open_issue in explicit:
            raise closing_after_keep_open_error(keep_open_issue)
    if recovered is None:
        if supersede:
            raise AgentLoopError(
                "--supersede-expected-closing-contract requires an existing recovered "
                "expected closing contract; no durable metadata changed."
            )
        return make_contract(explicit, keep_open=kept_open) if explicit is not None else None
    recovered_ids = normalize_issue_ids(recovered, field_name="recovered contract") or ()
    if explicit is None:
        if supersede:
            raise AgentLoopError(
                "--supersede-expected-closing-contract requires an explicit full "
                "expected-closing declaration; no durable metadata changed."
            )
        return make_contract(recovered_ids, keep_open=kept_open)
    return reconcile_contracts(
        recovered_ids, explicit, supersede=supersede, keep_open=kept_open
    )


def adopt_recorded_keep_open(
    declared: int | None, *, recorded_primary: int | None, recorded_keep_open: bool
) -> int | None:
    """Return the issue a PR keeps open, given its recorded PR-side contract.

    The caller passes a record; without one the declaration simply stands.
    """
    if declared is not None and not recorded_keep_open:
        raise keep_open_after_closing_error(declared)
    if declared is not None and declared != recorded_primary:
        raise AgentLoopError(
            f"This run keeps issue #{declared} open, but the recorded expected closing contract "
            f"keeps issue #{recorded_primary} open. No durable metadata changed."
        )
    return recorded_primary if recorded_keep_open else None


def reject_parent_from_contract(
    contract: ExpectedClosingContract,
    *,
    parent_issue: int | None,
) -> None:
    if parent_issue is not None and parent_issue in contract.issue_ids:
        raise AgentLoopError(
            f"Expected closing contract includes staged parent issue #{parent_issue}. "
            "Use a child-scoped contract containing the child and its additions only; "
            "the parent must remain a non-closing `Refs` reference."
        )
