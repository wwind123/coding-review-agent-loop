"""Requirement-change planner-first round for staged planning (#2239).

When the surfaced planning-requirement set changes on an otherwise unchanged
candidate plan (the candidate key differs from the latest scheduler checkpoint
only in ``surfaced_requirement_id_digest``) and the canonical plan lacks
complete dispositions for the new set, reviewing the identical plan first is
wasted work: every reviewer would approve and the orchestrator would then
inject its acknowledgement blocker anyway.  The planning loop instead runs a
reviewer-less round that carries that blocker straight into a planner
revision.  These pure helpers decide that round and find a reusable blocker,
so the decision is re-derived identically on resume and posts no new record.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from .plan_review_scheduling import PLAN_HISTORY_INTACT, PlanCandidateKey

# The existing post-review acknowledgement reason; the planner-first round
# reuses it verbatim so an open carried blocker is recognised and reused.
REQUIREMENT_DISPOSITION_BLOCKER_REASON = (
    "The current canonical coder plan lacks complete structured dispositions "
    "for the signed human requirements. Coder must provide one valid "
    "disposition with evidence for every surfaced requirement before a "
    "reviewer approval marker can be accepted."
)

REQUIREMENT_DISPOSITION_FIRST_LOG = (
    "the surfaced requirement set changed and the unchanged plan lacks its "
    "dispositions; skipping review of the identical plan and starting a "
    "planner revision"
)


def requirement_change_budget_message(*, issue_number: int, budget_label: str) -> str:
    """The round-limit stop for a planner-first round on the last budgeted round."""
    return (
        f"Reached max planning rounds ({budget_label}) for issue #{issue_number} while "
        "the surfaced planning-requirement set had changed and the unchanged plan still "
        "lacked dispositions for it: a planner revision must add them before any "
        "reviewer can approve the plan. No reviewer reported blocking plan issues. "
        "Raise --max-rounds and rerun."
    )


def requirement_digest_only_change(
    key: PlanCandidateKey | None, current_key: PlanCandidateKey
) -> bool:
    """Whether ``key`` differs from ``current_key`` only in the requirement digest."""
    return bool(
        key is not None
        and key.plan_identity_matches(current_key)
        and not key.matches(current_key)
    )


@dataclass(frozen=True)
class RoundWorkState:
    """Current-round state that must keep the existing settlement/review path."""

    reconciled: bool = False
    spool_records: bool = False
    failed_seat_retry: bool = False
    completed_reviews_allow_skip: bool = True


def completed_reviews_allow_skip(
    completed_reviews: Iterable[object],
    *,
    current_key: PlanCandidateKey,
    key_of: Callable[[object], PlanCandidateKey | None],
    approval_binding: Callable[[object], str],
) -> bool:
    """Whether every same-round review is strictly stale-digest-only work.

    A review counts only when its bound key is present and differs from the
    current key solely in the requirement digest; every such approval must
    also bind as ``stale`` (the stale-approval loop then drops it).  A review
    with no key, an exact-key review, a plan-component mismatch, or an
    approval whose binding is ``bound``/``unproven`` keeps the existing path.
    """
    for record in completed_reviews:
        if not requirement_digest_only_change(key_of(record), current_key):
            return False
        state = getattr(getattr(record, "metadata", None), "state", None)
        if state == "approved" and approval_binding(record) != "stale":
            return False
    return True


def current_round_work_state(
    current_resume: object | None,
    *,
    round_number: int,
    spool_records: bool,
    failed_seat_retry: bool,
    current_key: PlanCandidateKey,
    key_of: Callable[[object], PlanCandidateKey | None],
    approval_binding: Callable[[object], str],
) -> RoundWorkState:
    """Collect condition (f): work in the current round that must be preserved.

    A coder-only or empty phase-advance resume anchor is not work: only a
    reconciliation, withheld spool outcomes, failed-seat retry state, or a
    same-round review that is not strictly stale-digest-only counts.
    """
    same_round = (
        current_resume is not None
        and getattr(current_resume, "round_number", None) == round_number
    )
    return RoundWorkState(
        reconciled=bool(same_round and getattr(current_resume, "reconciled", False)),
        spool_records=spool_records,
        failed_seat_retry=failed_seat_retry,
        completed_reviews_allow_skip=(
            not same_round
            or completed_reviews_allow_skip(
                getattr(current_resume, "completed_reviews", ()),
                current_key=current_key,
                key_of=key_of,
                approval_binding=approval_binding,
            )
        ),
    )


def requirement_change_needs_planner_first(
    *,
    staged_planning: bool,
    history_class: str | None,
    previous_key: PlanCandidateKey | None,
    current_key: PlanCandidateKey,
    surfaced_requirement_ids: Sequence[str],
    dispositions_complete: bool,
    round_work: RoundWorkState,
    approved_shortcut: bool,
    ownership_review_failure: object | None,
    premature_secondary_stop: bool,
) -> bool:
    """The planner-first decision rule, conditions (a)-(h) of the #2239 plan."""
    return bool(
        staged_planning  # (a)
        and history_class == PLAN_HISTORY_INTACT  # (b)
        and requirement_digest_only_change(previous_key, current_key)  # (c)
        and surfaced_requirement_ids  # (d)
        and not dispositions_complete  # (e)
        and not round_work.reconciled  # (f)(1)
        and not round_work.spool_records  # (f)(2)
        and not round_work.failed_seat_retry  # (f)(3)
        and round_work.completed_reviews_allow_skip  # (f)(4)
        and not approved_shortcut  # (g)
        and ownership_review_failure is None  # (g)
        and not premature_secondary_stop  # (h)
    )


def open_disposition_blocker(items: Iterable[object]) -> object | None:
    """An open orchestrator disposition blocker already in the ledger, if any."""
    for item in items:
        if (
            getattr(item, "reviewer", None) == "Orchestrator"
            and getattr(item, "status", None) == "blocking"
            and getattr(item, "text", None) == REQUIREMENT_DISPOSITION_BLOCKER_REASON
        ):
            return item
    return None
