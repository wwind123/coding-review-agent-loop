"""Pure reviewer, ledger and CI plumbing decisions for the PR loop."""
from __future__ import annotations

from collections.abc import Callable, Collection, Sequence

from .ci_health import WatchFailureClass
from .github import observation_is_stale
from .protocol import ReviewItemDisposition, UnresolvedReviewItem, human_requirements_resolved
from .response_validation import _reviewer_requirement_coverage_matches
from .round_metadata import (
    PostedRoundRecord,
)
from .unresolved_items import _apply_unresolved_item_dispositions


def _classify_pr_reviewer_prelaunch(
    reviewer_name: str,
    *,
    unavailable: bool,
    resumed: bool,
    selective_policy: bool,
    selected_reviewer_names: Collection[str],
    prior_approval: PostedRoundRecord | None,
    full_board_pass: bool,
    round_number: int,
    human_requirements: Sequence[object],
) -> str:
    """Pure pre-launch classification: ``skip``, ``resumed``, ``carried`` or ``turn``.

    Shared by the launch path and the closed-round gate (#1553) so the two
    can never disagree about whether a reviewer needs a fresh turn.
    """
    if unavailable:
        return "skip"
    if resumed:
        return "resumed"
    if selective_policy and reviewer_name not in selected_reviewer_names:
        return "skip"
    if (
        not full_board_pass
        and prior_approval is not None
        and prior_approval.metadata.round_number < round_number
        and (
            not human_requirements
            or (
                human_requirements_resolved(prior_approval.body)
                and _reviewer_requirement_coverage_matches(
                    human_requirements,
                    prior_approval.metadata.surfaced_reviewer_requirement_ids,
                )
            )
        )
    ):
        return "carried"
    return "turn"


def _settle_pr_round_ledger(
    prior_items: Sequence[UnresolvedReviewItem],
    dispositions_by_item: dict[str, list[ReviewItemDisposition]],
    round_new_items: Sequence[UnresolvedReviewItem],
    *,
    compact: bool,
    reconciliation_mode: str,
    ledger_view: Callable[[Sequence[UnresolvedReviewItem]], Sequence[UnresolvedReviewItem]],
    **evidence_kwargs: object,
) -> tuple[list[UnresolvedReviewItem], list[UnresolvedReviewItem]]:
    """The PR round-end ledger settlement, shared with closed-round rollover (#1553).

    Returns the settled ledger and the carried items that left it as future
    follow-ups (only in compact context, where they are publication-only).
    Inert converted findings and tombstones keep their identities.
    """
    if compact:
        settled, future_from_prior_items = _apply_unresolved_item_dispositions(
            ledger_view(prior_items),
            dispositions_by_item,
            retain_future=False,
            reconciliation_mode=reconciliation_mode,
            **evidence_kwargs,
        )
    else:
        settled, _future_items = _apply_unresolved_item_dispositions(
            ledger_view(prior_items),
            dispositions_by_item,
            reconciliation_mode=reconciliation_mode,
            **evidence_kwargs,
        )
        future_from_prior_items = []
    return list(ledger_view([*settled, *round_new_items])), future_from_prior_items


def _route_post_approval_ci_failure(
    classification: WatchFailureClass | None, *, rerun_used: bool
) -> str:
    """Route one classified post-approval failure.

    Returns ``coder`` (existing obligation path), ``rerun_and_watch`` (the
    single plumbing rerun for this head), ``hold`` (keep watching) or
    ``infra_stop`` (no coder obligation, no merge).
    """
    if classification == "plumbing-only":
        return "infra_stop" if rerun_used else "rerun_and_watch"
    if classification == "stuck-infrastructure":
        return "infra_stop"
    if classification == "plumbing-awaiting-tests":
        return "hold"
    return "coder"


def _plumbing_rerun_decision(
    observations, rerun_state, *, filter_stale: bool, budget_left: bool
) -> str:
    """Decide whether one plumbing-only failure may spend the head's single rerun.

    Every rerun request, from the watcher or the approval snapshot, passes
    through here (#1477).  A spent budget never issues another rerun: evidence
    from before that rerun keeps watching, fresh evidence stops on
    infrastructure.  An unspent budget reruns only while the shared watch
    budget can still observe the result.
    """
    if rerun_state is not None:
        fresh = [
            check for check in observations
            if not (filter_stale and observation_is_stale(check, rerun_state, None))
        ]
        return "watch" if not fresh else "infra_stop"
    return "rerun" if budget_left else "budget_exhausted"


def _plumbing_observation_lines(failed, stuck) -> list[str]:
    lines = [
        f"{check.name} ({check.status.lower()})"
        + (f" — {check.url.strip()}" if check.url and check.url.strip() else "")
        for check in failed
    ]
    lines.extend(
        f"{check.name} (stuck pending after its producing run completed)"
        + (f" — {check.url.strip()}" if check.url and check.url.strip() else "")
        for check in stuck
    )
    return lines


def release_revalidation(evidence_boundary, resumed_round):
    """Whether a resumed release boundary needs same-head revalidation, and its baseline.

    Only a release resumed at its own head revalidates; a head that moved past
    the boundary without a record (including a current-head review that replaced
    coder routing, #2059, #2087) does not.  The baseline is the signed-requirement ID set the
    releasing reviewers saw, ``None`` when unverifiable.
    """
    from .round_metadata import EVIDENCE_RELEASE_PHASE
    if (
        evidence_boundary is None
        or evidence_boundary.phase != EVIDENCE_RELEASE_PHASE
        or resumed_round is None
        or resumed_round.broken_evidence_freeze_head is not None
        or resumed_round.head_advanced_without_record
    ):
        return False, None
    payload = evidence_boundary.evidence_release
    return True, (
        payload.signed_requirement_ids_surfaced if payload is not None and payload.valid else None
    )


def missing_acknowledgement_reviewers(
    records: Sequence[PostedRoundRecord], round_number: int
) -> tuple[int, tuple[str, ...]] | None:
    """The round and reviewers whose approvals lacked the marker (#2281), or ``None``.

    Read from posted records only, so a live next round and a restart agree:
    the latest acknowledgement-failure summary of this or the previous round,
    and the reviewers whose latest review before it in that round is an
    unmarked approval.  A later marked or blocking review drops the reviewer.
    """
    from .review_scope import is_complete_code_review
    from .round_state import _is_acknowledgement_failure_boundary

    boundary = next((
        record for record in reversed(records)
        if _is_acknowledgement_failure_boundary(record.metadata)
        and record.metadata.round_number in {round_number - 1, round_number}
    ), None)
    if boundary is None:
        return None
    failed_round = boundary.metadata.round_number
    unmarked: dict[str, bool] = {}
    for record in records:
        metadata = record.metadata
        if not is_complete_code_review(metadata):
            continue
        missing = metadata.state == "approved" and not human_requirements_resolved(record.body)
        if record.index < boundary.index:
            if metadata.round_number == failed_round:
                unmarked[metadata.agent] = missing
        elif not missing:
            unmarked.pop(metadata.agent, None)
    names = tuple(name for name, missing in unmarked.items() if missing)
    return (failed_round, names) if names else None


def recovery_skips_reviewers(current_resume, broken_freeze_head, checkpoint):
    """Re-evaluate recovery after checkpoint identity validation, before launch."""
    from .unresolved_items import _is_evidence_obligation
    return bool(current_resume is not None and (
        (current_resume.unrecorded_head_advance and broken_freeze_head is None
         and any(not _is_evidence_obligation(item) for item in current_resume.prior_items))
        or (checkpoint is not None and checkpoint.valid
            and checkpoint.lifecycle in {"repair_required", "qualification_ready", "qualifying"})))
