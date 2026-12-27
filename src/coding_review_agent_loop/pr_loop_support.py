"""PR-loop helpers: exact-head merge proof, finalization, evidence freeze,
qualification snapshot and transition observation.

Extracted from ``orchestrator.py`` as a pure move (#1181, #1199); the
orchestrator re-exports every name defined here.
"""

from __future__ import annotations

from .post_merge_runtime import scheduling_guidance

from .pr_head_sync import get_observed_pr_review_context, observe_pr_head

from .managed_ci_result import VerifiedManagedResult
from .agent_failure import ValidatedAgentResponse

import hashlib
import json
import re
import unicodedata
from collections.abc import (
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from dataclasses import (
    dataclass,
    field,
    replace as dataclasses_replace,
)
from pathlib import Path
from typing import Literal, NoReturn
from .local_test_evidence import tool_identity_clause, unsuperseded_receipts_sentence
from .fixture_census import census_cause_clause, census_stall_text
from .agents.base import AgentName
from .agents.registry import agent_display_name
from .review_scope import is_complete_code_review, is_visual_item, is_visual_review, visual_candidate, authority_records
from .reviewer_seats import reviewer_seat_binding
from .config import (
    AgentLoopConfig,
    reviewers,
)
from .board_amendment import (
    collect_reviewer_board_amendments,
    reject_misplaced_pr_amendments,
)
from .decomposition import approved_plan_hash
from .pr_round_errors import PrRoundHistoryError
from .errors import (
    AgentLoopError,
    HumanDecisionRequiredError,
    parse_human_decision,
    render_human_decision,
    reraise_human_decision,
)
from .github_retry import describe_gh_failure
from .github import (
    validate_pr_expected_closing_issues,
    _classify_check_status,
    IssueContext,
    PullRequestMetadata,
    PullRequestCheck,
    PullRequestChecks,
    PullRequestMergeability,
    PullRequestReviewContext,
    reconciled_pr_ready,
    board_protection_is_reliable,
    protection_awaits_readiness,
    get_pr_head_sha,
    get_pr_review_context,
    get_issue_context,
    get_pr_mergeability,
    parse_linked_issue_numbers,
    merge_pr,
    merge_pr_comment_transport_identity,
    post_pr_comment,
    resolve_authenticated_github_actor,
    strip_bot_login_suffix,
)
from .issue_pr_handoff import find_latest_issue_pr_handoff
from .logging import log
from . import evidence_stall as _evidence_stall
from . import evidence_conversion as _evidence_conversion
from .evidence_conversion import (
    ConversionAuditRow,
    EvidenceConversionAudit,
)
from .managed_ci_types import (
    AuthenticatedIssueCreatedHandoff,
    ManagedCiContract,
    ManagedCiOutcome,
    OrdinaryRecoveryCapability,
)
from .managed_ci_status import (
    FINAL_CONTEXT,
)
from .managed_ci import (
    refresh_ordinary_recovery_capability,
    require_recorded_base,
    validate_ordinary_recovery_capability,
    verify_managed_pr_plan_binding,
    wait_for_ordinary_recovery,
)
from .managed_ci_recovery_commands import (
    render_managed_ci_resume_command,
)
from .protocol import (
    ReviewItemDisposition,
    ApprovedFollowup,
    ParsedReview,
    StructuredCoderFollowup,
    StructuredIssueImplementation,
    UnresolvedReviewItem,
    CI_MACHINE_OBLIGATION_KINDS,
    MACHINE_OBLIGATION_KINDS,
    parse_historical_structured_coder_followup,
    parse_historical_structured_issue_implementation,
)
from .protocol_risk import (
    CITATION_DROPPED_OUTCOME,
    TEST_OBSERVATIONS_NOT_ARRAY_AFTER_REPAIR_RULE,
    TEST_OBSERVATIONS_NOT_ARRAY_RULES,
    EVIDENCE_SOURCE_OPERATOR_SIGNED,
    SignedEvidenceReference,
    apply_signed_evidence_references,
    parse_risk_test_matrix_evidence,
)
from .runner import Runner
from . import review_step_back as _step_back
from .no_progress import (
    NoProgressDecision,
    NoProgressObservation,
    blocking_item_ids,
    authoritative_clean_check_board,
    citation_diagnosis_sentence,
    defers_to_evidence_stall,
    evidence_only_blockers,
    evidence_only_ledger,
    no_progress_decision,
    pr_no_progress_observations,
    render_evidence_only_section,
    render_no_progress_item_lines,
    render_no_progress_message,
)
from .usage import RunUsageContext
from .evidence_waiver import OPERATOR_WAIVED_RELEASE_MESSAGE, categories_from_record, hint_for_items, project_observations, render_waiver_hint, waived_item_ids, waived_rows_at, without_waived
from .workdirs import active_workdir
from .workdir_guard import (
    read_workdir_head,
    partition_reported_tests_by_workdir,
)
from .checks import (
    _ci_plumbing_stop_message,
    final_context_state_line,
    _pending_ci_stop_message,
    _pr_check_details,
    _unreadable_protection_stop_message,
)
from .comment_rendering import (
    render_sub_item_progress_comment,
    sub_item_progress_digest,
    sub_item_progress_record_keys,
)
from .followups import (
    _publish_approved_followups,
    FollowupSourceContext,
)
from .round_metadata import (
    ApprovedPlanContext,
    EVIDENCE_FREEZE_PHASE,
    EVIDENCE_CONVERSION_PHASE,
    EVIDENCE_RELEASE_PHASE,
    EvidenceFreezeRecord,
    EvidenceReleaseRecord,
    PostedRoundMetadata,
    followup_head_unchanged_sha,
    rebuild_resumed_coder_carrier,
    PostedRoundRecord,
    _attach_round_metadata,
    _is_followup_dispatch_head,
    scope_approved_plan_matrix,
    HEAD_REVIEW_RECOVERY_PHASE,
    ResumedReviewRound,
)
from .round_state import (
    admit_evidence_authority_records,
    record_carries_evidence_authority,
    _extract_round_metadata_records,
    _prior_item_ledger_signature,
    _scheduler_item_ledger_signature,
    _resume_plan_round,
    recover_approved_plan_context,
    _resume_pr_round,
    pr_resume_needs_author_admission,
    unauthenticated_recovery_record_indexes,
)
from .qualification_checkpoint import (
    QualificationCheckpoint,
)
from .protocol_markers import (
    TrustedBody,
    sanitize_historical_text,
)
from .review_scheduling import (
    GitChange,
    ReviewObligation,
    ReviewSchedulingContract,
    TransitionClassification,
    classify_transition,
)
from .unresolved_items import (
    ClearedItemProgress, split_acknowledgement_obligations,
    newly_stalled_items,
    render_sub_item_progress_summary,
    sub_item_progress,
    CODER_DISPUTE_NOTE_PREFIX,
    _is_machine_obligation,
    _machine_obligation_is_revalidation_candidate,
    _machine_obligation_requires_repair,
    coder_followup_is_ci_repair,
    _frozen_evidence_obligations,
    _is_evidence_obligation,
    _pending_evidence_obligations,
    freeze_evidence_obligations,
    _is_row_converted_obligation,
    _upsert_converted_evidence_obligation,
    apply_residual_row_conversion,
    converted_evidence_obligation_identity,
    converted_row_owners,
    release_evidence_freeze,
)
from .architecture_contract import (
    _architecture_metadata_fields,
    _latest_pr_approval_architecture_identity,
    _latest_pr_architecture_observation,
    _revalidate_pr_architecture_identity,
)
from .response_validation import _build_requirements_context
from .panel_evidence import (
    _board_amendment_route_clause,
    _board_amendment_template,
    _stale_amendment_repost_clause,
    _require_complete_canonical_plan_approval,
)
from .child_plan_binding import (
    _PlanningChildBinding,
    verify_child_plan_rebind,
    _reject_pending_child_plan_supersession,
)


@dataclass(frozen=True)
class ExactHeadCiProof:
    """Non-empty current-head CI evidence required by automated merge paths."""

    head_sha: str
    source: str
    # Qualification is bound to the base it was granted for (#1285); empty for
    # sources that predate the recorded-base guard.
    base_ref: str | None = None
    repository: str | None = None
    managed_result: VerifiedManagedResult | None = None


def _render_ci_rerun_command(config: AgentLoopConfig, *, pr_number: int) -> str:
    """Render local CI recovery guidance through the shared token builder."""
    return render_managed_ci_resume_command(
        config,
        pr_number=pr_number,
        managed_ci=config.managed_ci,
        preserve_managed_options=(
            config.managed_ci
            or config.managed_ci_trusted_actor is not None
            or config.allow_unprotected_managed_ci
            or config.allow_unreadable_protection
            or config.managed_ci_adopt_existing_pr
        ),
        include_context=False,
    )


def _print_unprotected_managed_ci_warning(protection_mode: str) -> None:
    message = (
        "WARNING: --allow-unprotected-managed-ci is active for this invocation. GitHub cannot "
        "prevent a manual merge, other automation, a compromised credential, or an agent-loop "
        "defect from bypassing the voluntary final-ci/exact-head gate."
    )
    if protection_mode == "unreadable":
        message += (
            " --allow-unreadable-protection is also active: classic branch protection could not "
            "be read by this token, so the exact-head gate is treated as voluntary for this "
            "invocation."
        )
    print(message)


def _ready_failure_suffix(result) -> str:
    detail = describe_gh_failure(result)
    return f"\n{detail}" if detail else ""


def _merge_with_exact_head_proof(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    proof: ExactHeadCiProof,
) -> None:
    """Make the live-head read the final remote operation before merging."""
    # Fetch a fresh, minimal head as the final normal remote read. If GitHub
    # serves an inconsistent GraphQL projection while it is converging, fetch
    # the full live PR tuple and require that authoritative view to agree with
    # the proof too; neither cached review metadata nor an old check board is
    # accepted.
    if proof.managed_result is not None:
        try:
            proof.managed_result.require_binding(repository=config.repo, pr_number=pr_number,
                                                head_sha=proof.head_sha, base_ref=proof.base_ref)
        except ValueError as exc:
            raise AgentLoopError(str(exc)) from exc
    if (expected := config.expected_closing_issue_ids) is not None or config.keep_open_issue_number is not None:  # #2275
        validate_pr_expected_closing_issues(runner, config=config, pr_number=pr_number, expected_issue_ids=expected or ())
    live_head = get_pr_head_sha(runner, config, pr_number)
    if live_head != proof.head_sha:
        live_head = get_observed_pr_review_context(
            runner, config=config, pr_number=pr_number
        ).metadata.head_sha
    if live_head != proof.head_sha:
        raise AgentLoopError(
            f"PR #{pr_number} head changed after {proof.source} CI proof; no merge attempted."
        )
    require_recorded_base(
        runner, config=config, pr_number=pr_number, base_ref=proof.base_ref,
        repository=proof.repository, head_sha=proof.head_sha, action="merge",
    )
    merge_pr(runner, config, pr_number, expected_head_sha=proof.head_sha)


def _read_assigned_workdir_head(runner: Runner, config: AgentLoopConfig) -> str | None:
    # The PR handoff guard intentionally keeps strict exception behavior: a
    # runner/tooling exception must not be silently converted into evidence
    # that the coder advanced the assigned checkout. Ordinary Git failures
    # and blank HEAD output remain an unavailable (None) observation.
    probe = read_workdir_head(runner, active_workdir(config))
    return probe.value if probe.available else None


@dataclass(frozen=True)
class FollowupCitationDiagnosis:
    """What happened to one accepted follow-up's test_observations (#1626).

    ``uncited_receipts`` counts the distinct receipts in the coder
    acquisition's frozen catalog that no surviving citation cites; it never
    reads the bounded round evidence or the runner's mutable latest turn.
    """

    non_array_drop: bool
    repair_attempted: bool
    # ``None`` when a historical record carries no persisted count.
    uncited_receipts: int | None


def render_followup_local_test_evidence(
    runner: Runner, response: ValidatedAgentResponse,
    metadata: PostedRoundMetadata | None, *, head: str | None, cwd: Path,
) -> str | None:
    """Project accepted citations using the frozen original acquisition."""
    parsed = response.marker_value
    return runner.render_local_test_evidence(
        current_head=head, cwd=cwd,
        legacy_tests_run=parsed.tests_run if isinstance(parsed, StructuredCoderFollowup) else None,
        prior_local_test_evidence=metadata.local_test_evidence if metadata else None,
        acquisition_test_turn_id=response.acquisition_test_turn_id,
        acquisition_test_observations=response.acquisition_test_observations,
        accepted_test_citations=parsed.test_observations if isinstance(parsed, StructuredCoderFollowup) else (),
    )


def _coder_followup_head_log(
    round_number: int,
    coder_name: str,
    dispatch_head: str | None,
    observed_head: str | None,
) -> str:
    """Describe a PR coder follow-up by its observed head change (#1034).

    The refetch cannot prove who moved the head, so an advance is reported
    actor-neutrally, and an unknown head makes no push or unchanged claim.
    """
    if not dispatch_head or not observed_head:
        return (
            f"Round {round_number}: {coder_name} follow-up complete; "
            "PR head change could not be determined"
        )
    if dispatch_head != observed_head:
        return (
            f"Round {round_number}: PR head advanced {dispatch_head[:12]}..{observed_head[:12]} "
            f"during {coder_name} follow-up; re-reviewing"
        )
    return (
        f"Round {round_number}: {coder_name} follow-up left PR head {observed_head[:12]} "
        "unchanged; re-reviewing"
    )


def _coder_followup_review_context(
    text: str | None,
    metadata: PostedRoundMetadata | None,
    *,
    head_sha: str | None,
    assigned_workdir: Path | None = None,
    coverage_map: str | None = None,
    signed_evidence_references: Sequence[SignedEvidenceReference] = (),
) -> str:
    if not text or metadata is None:
        return ""
    if not head_sha or metadata.subject != head_sha:
        return (
            "Latest coder explanation omitted: its recorded head does not match "
            "the current PR head. Do not treat earlier fix claims as current evidence.\n"
        )
    summary = _extract_structured_coder_summary(text)
    tests = _extract_structured_coder_tests_run(text)
    out_of_checkout_tests: tuple[str, ...] = ()
    if tests and assigned_workdir is not None:
        # The persisted response keeps the coder's raw list; reapply the same
        # classification the public comment used so the reviewer never sees
        # an out-of-checkout baseline as an ordinary test run (#991).
        try:
            partition = partition_reported_tests_by_workdir(
                tests, assigned_workdir=assigned_workdir
            )
        except AgentLoopError:
            tests, out_of_checkout_tests = (), tuple(tests)
        else:
            tests, out_of_checkout_tests = partition.in_checkout, partition.out_of_checkout
    # Dropped-citation records are restored from the round metadata (#927).
    parsed = rebuild_resumed_coder_carrier(text, metadata)
    payload: dict[str, object] = {
        "summary": summary,
        "tests_run": tests,
        "local_test_evidence": metadata.local_test_evidence,
    }
    if out_of_checkout_tests:
        payload["out_of_checkout_context_runs_not_evidence"] = out_of_checkout_tests
    # Reviewers receive the orchestrator-derived authority carried by the
    # same round metadata as the public comment. Do not reconstruct it from
    # the coder's fresh response or from the cumulative local journal.
    if metadata.risk_test_matrix_evidence is not None:
        payload["risk_test_matrix_evidence"] = _overlay_signed_evidence_payload(
            metadata.risk_test_matrix_evidence, signed_evidence_references, head_sha=head_sha
        )
    if metadata.risk_test_matrix_diagnostics:
        payload["risk_test_matrix_diagnostics"] = [
            dict(item) for item in metadata.risk_test_matrix_diagnostics
        ]
    if coverage_map:
        # Orchestrator-authored completeness map (#1290); display-only context.
        payload["risk_matrix_coverage_map"] = coverage_map
    if isinstance(parsed, StructuredCoderFollowup):
        payload.update(
            addressed_items=parsed.addressed_items,
            addressed_item_notes=parsed.addressed_item_notes,
            remaining_items=parsed.remaining_items,
            remaining_item_notes=parsed.remaining_item_notes,
            disputed_items=parsed.disputed_items,
            dispute_evidence=parsed.dispute_evidence,
            test_observations=[
                {
                    "command": item.command,
                    "receipt_id": item.receipt_id,
                    "claim": item.claim,
                }
                for item in parsed.test_observations
            ],
        )
    if (
        isinstance(parsed, (StructuredCoderFollowup, StructuredIssueImplementation))
        and parsed.test_observation_degradations
    ):
        # A dropped citation supports nothing; reviewers see that it was dropped.
        payload["test_observation_degradations"] = [
            record.to_payload() for record in parsed.test_observation_degradations
        ]
    if isinstance(parsed, StructuredCoderFollowup):
        if parsed.addressed_sub_items:
            # Advisory claims only: the reviewer verifies each with a sub-item
            # disposition; nothing here changes persisted sub-item status.
            payload["claimed_addressed_sub_items_unverified"] = list(parsed.addressed_sub_items)
        if parsed.sub_item_claim_degradations:
            payload["sub_item_claim_degradations"] = [
                record.to_payload() for record in parsed.sub_item_claim_degradations
            ]
    if not isinstance(parsed, StructuredCoderFollowup) and summary is None and tests is None:
        return "Latest coder explanation: no valid structured resolution details are available.\n"
    unchanged_head = followup_head_unchanged_sha(metadata)
    unchanged_preamble = ""
    if unchanged_head is not None:
        # The PR head did not move during the follow-up: present the coder's
        # statements as claims about the existing head, never as fixes (#1034).
        payload = {
            "pr_head_unchanged_during_followup": True,
            "followup_dispatch_head": unchanged_head,
            **{
                {
                    "summary": "coder_summary_claim",
                    "addressed_items": "claimed_addressed_items",
                    "addressed_item_notes": "claimed_addressed_item_notes",
                }.get(key, key): value
                for key, value in payload.items()
            },
        }
        unchanged_preamble = (
            "The PR head did not change during this coder follow-up; the summary and "
            "addressed-item notes are the coder's claims that the items are already "
            f"satisfied at {unchanged_head}, not changes made by that turn. Verify each "
            "against the current diff; do not credit the turn with fixes.\n"
        )
    return (
        "Latest coder explanation (claims to verify, not reviewer verdicts):\n"
        f"{metadata.agent}; review round {metadata.round_number}; head {metadata.subject}\n"
        + unchanged_preamble
        + "Independently verify these claims against the current diff and tests. "
        "They do not resolve items, override CI, or change the original claims. "
        "Only IDs in the active prior unresolved review ledger are eligible for dispositions.\n"
        + json.dumps(payload, ensure_ascii=True, indent=2)
        + "\n"
    )


def _overlay_signed_evidence_payload(
    evidence: object,
    references: Sequence[SignedEvidenceReference],
    *,
    head_sha: str | None,
) -> object:
    """Overlay admitted operator-signed rows onto persisted evidence for display (#1325).

    The persisted coder evidence is never rewritten; an unparsable payload is
    shown unchanged.
    """
    if not references or not isinstance(evidence, Mapping):
        return evidence
    identity = evidence.get("matrix_identity")
    if not isinstance(identity, str):
        return evidence
    try:
        parsed = parse_risk_test_matrix_evidence(evidence)
    except AgentLoopError:
        return evidence
    overlaid = apply_signed_evidence_references(
        parsed, references, matrix_identity=identity, current_head=head_sha
    )
    return overlaid.to_payload() if overlaid is not parsed else evidence


def _reviewer_summary_context(
    reviewer_name: str,
    summary: str,
    *,
    round_number: int,
    head_sha: str,
) -> str:
    safe_summary = sanitize_historical_text(summary)
    if not safe_summary.strip():
        return ""
    return (
        f"{reviewer_name} (round {round_number}, head {head_sha}):\n"
        + safe_summary
    )


def _extract_structured_coder_summary(text: str | None) -> str | None:
    if not text:
        return None
    try:
        try:
            implementation = parse_historical_structured_issue_implementation(text)
        except AgentLoopError:
            implementation = None
        if isinstance(implementation, StructuredIssueImplementation):
            return implementation.summary
        parsed = parse_historical_structured_coder_followup(text)
        return parsed.summary if parsed else None
    except AgentLoopError:
        return None


def _extract_structured_coder_tests_run(text: str | None) -> tuple[str, ...] | None:
    if not text:
        return None
    try:
        try:
            implementation = parse_historical_structured_issue_implementation(text)
        except AgentLoopError:
            implementation = None
        if isinstance(implementation, StructuredIssueImplementation):
            return implementation.tests_run
        parsed = parse_historical_structured_coder_followup(text)
        return parsed.tests_run if parsed else None
    except AgentLoopError:
        return None


def _finalize_ordinary_recovery_merge(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    capability: OrdinaryRecoveryCapability,
    hold: Callable[[], bool] | None = None,
) -> bool:
    """Qualify, ready, and merge only the draft released by this invocation.

    ``hold`` (#2063) runs only after recovery CI passed with an authoritative
    success-only board; True leaves the PR unmerged for advisory human checks.
    """
    refreshed = refresh_ordinary_recovery_capability(
        runner, config=config, capability=capability,
    )
    if refreshed is None:
        raise AgentLoopError(
            f"PR #{pr_number} ordinary recovery provenance changed before finalization; no merge attempted."
        )
    capability = refreshed
    outcome = wait_for_ordinary_recovery(
        runner, config=config, capability=capability,
        metadata=get_observed_pr_review_context(runner, config=config, pr_number=pr_number).metadata,
    )
    if outcome.status != "passed":
        if outcome.status == "not_started":
            command = render_managed_ci_resume_command(
                config, pr_number=pr_number, managed_ci=False,
            )
            log(
                config,
                f"PR #{pr_number}: ordinary recovery CI did not start within the bounded startup window; "
                "leaving the PR draft and unmerged",
            )
            print(
                f"PR #{pr_number} remains draft and unmerged because ordinary recovery CI did not "
                f"materialize for the current head. Resume with `{command}`."
            )
            return False
        if outcome.status == "protection_unreadable":
            merge_state = (
                outcome.mergeability.merge_state_raw
                if outcome.mergeability is not None
                else None
            )
            log(
                config,
                f"PR #{pr_number}: ordinary recovery board is green but branch protection is "
                f"unreadable and the merge state is {merge_state or 'unavailable'}; "
                "leaving the PR draft and unmerged",
            )
            print(
                f"PR #{pr_number} remains draft and unmerged: ordinary recovery CI passed for "
                f"{capability.expected_head_sha}, but the current GitHub token cannot read branch "
                "protection (HTTP 403) and GitHub reports merge state "
                f"{merge_state or 'unavailable'} (DRAFT or CLEAN for the same head is required). "
                "Grant the token administration read access or resolve the merge state, then "
                "rerun agent-loop."
            )
            raise AgentLoopError(
                f"PR #{pr_number} ordinary recovery could not confirm merge readiness: branch "
                "protection is unreadable and GitHub's merge state is neither DRAFT nor CLEAN "
                "for the exact head; the draft was left unmerged."
            )
        raise AgentLoopError(
            f"PR #{pr_number} ordinary recovery did not qualify the exact head "
            f"({outcome.status}); the draft was left unmerged."
        )
    clean_required_after_ready = outcome.checks is not None and protection_awaits_readiness(
        outcome.checks, outcome.mergeability, head_sha=outcome.head_sha,
    )
    if not _ordinary_checks_snapshot_is_authoritative(
        outcome.checks,
        outcome.mergeability,
        head_sha=outcome.head_sha,
        defer_unreadable_protection=clean_required_after_ready,
    ):
        details = (
            _pr_check_details(outcome.checks)
            if outcome.checks is not None
            else ["No authoritative current-head check snapshot was available."]
        )
        log(
            config,
            f"PR #{pr_number}: ordinary recovery reported aggregate passing status "
            "without an authoritative success-only current-head check snapshot; "
            "leaving the PR draft and unmerged",
        )
        print(
            f"PR #{pr_number} remains draft and unmerged because ordinary recovery "
            "did not produce an authoritative success-only current-head check board "
            f"({'; '.join(details)})."
        )
        return False
    if hold is not None and hold():
        return False
    if not validate_ordinary_recovery_capability(runner, config=config, capability=capability):
        raise AgentLoopError(
            f"PR #{pr_number} ordinary recovery provenance changed before readiness; no merge attempted."
        )
    ready = reconciled_pr_ready(
        runner, config=config, pr_number=pr_number,
        expected_head_sha=capability.expected_head_sha,
    )
    if ready.returncode != 0:
        raise AgentLoopError(
            f"Unable to mark recovered PR #{pr_number} ready for review."
            f"{_ready_failure_suffix(ready)}"
        )
    if not validate_ordinary_recovery_capability(
        runner, config=config, capability=capability, require_draft=None,
    ):
        raise AgentLoopError(
            f"PR #{pr_number} head or provenance changed after `gh pr ready`; "
            "the PR remains ready and was not merged."
        )
    if clean_required_after_ready:
        assert outcome.checks is not None
        _require_clean_merge_state_after_ready(
            runner,
            config=config,
            pr_number=pr_number,
            checks=outcome.checks,
            head_sha=capability.expected_head_sha,
        )
    try:
        _merge_with_exact_head_proof(
            runner,
            config=config,
            pr_number=pr_number,
            proof=ExactHeadCiProof(
                head_sha=capability.expected_head_sha,
                source="ordinary recovery",
            ),
        )
    except Exception:
        # Do not convert a successfully readied PR back into a draft. A safe
        # rerun can now inspect the ready exact head and retry the merge gate.
        log(config, f"PR #{pr_number}: merge failed after ordinary recovery readiness; PR remains ready")
        raise
    return True


def _require_clean_merge_state_after_ready(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    checks: PullRequestChecks,
    head_sha: str,
) -> None:
    """Require GitHub's CLEAN merge state after a draft recovery is readied.

    Under unreadable (403) classic protection, the draft could only report
    ``DRAFT``.  Once ready, GitHub recomputes the merge state from the real
    protection; poll it for the bounded startup window and refuse to merge
    unless it is ``CLEAN`` for the same exact head.
    """
    attempts = max(
        1,
        (config.ci_startup_timeout_seconds + config.ci_poll_interval_seconds - 1)
        // config.ci_poll_interval_seconds,
    )
    mergeability: PullRequestMergeability | None = None
    for attempt in range(attempts):
        mergeability = get_pr_mergeability(runner, config=config, pr_number=pr_number)
        if board_protection_is_reliable(checks, mergeability, head_sha=head_sha):
            return
        if mergeability.state == "conflicted" or (
            mergeability.head_sha is not None and mergeability.head_sha != head_sha
        ):
            break
        if attempt < attempts - 1:
            runner.run(["sleep", str(config.ci_poll_interval_seconds)], cwd=active_workdir(config))
    merge_state = mergeability.merge_state_raw if mergeability is not None else None
    log(
        config,
        f"PR #{pr_number}: branch protection is unreadable and the readied PR's merge state "
        f"is {merge_state or 'unavailable'}, not CLEAN; PR remains ready and unmerged",
    )
    print(
        f"PR #{pr_number} was marked ready after ordinary recovery CI passed, but the current "
        "GitHub token cannot read branch protection (HTTP 403) and GitHub reports merge state "
        f"{merge_state or 'unavailable'} (CLEAN is required) for {head_sha}. Satisfy the remaining "
        "protection rules or grant the token administration read access, then merge manually "
        f"with `--match-head-commit {head_sha}` or rerun agent-loop."
    )
    raise AgentLoopError(
        f"PR #{pr_number} branch protection is unreadable and GitHub's merge state is not CLEAN "
        "after readiness; the PR remains ready and was not merged."
    )


def _stop_on_terminal_without_status(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    round_number: int,
    outcome: ManagedCiOutcome,
) -> int:
    conclusion = outcome.workflow_conclusion or "unknown"
    attempt_text = (
        f"run `{outcome.run_id}` attempt `{outcome.run_attempt}`"
        if outcome.run_id is not None
        else "the correlated managed-CI attempt"
    )
    body = (
        f"PR #{pr_number} managed exact-head CI stopped because {attempt_text} "
        f"reached terminal workflow state `{conclusion}` without publishing a "
        f"correlated `{FINAL_CONTEXT}` status. No terminal status was synthesized "
        "and no merge was attempted.\n\n"
        "The round is resumable: for the unchanged head, rerun the command after "
        "a legitimate GitHub rerun creates a higher attempt, or rerun it to dispatch "
        "a fresh eligible same-nonce run. If the head was corrected, restart exact-head "
        "review so a new ledger is created/used."
    )
    post_pr_comment(runner, config=config, pr_number=pr_number, body=body)
    log(
        config,
        f"Round {round_number}: managed CI reached terminal state without "
        "publishing the correlated exact-head status; no merge attempted",
    )
    print(
        f"PR #{pr_number} managed exact-head CI reached terminal workflow state "
        f"`{conclusion}` without publishing its correlated status. No merge was "
        "attempted; rerun after a legitimate GitHub rerun or fresh same-nonce "
        "dispatch (or restart review if the head changed)."
    )
    return 0


def _stop_on_ci_plumbing_failure(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    round_number: int,
    reason: str,
    run_urls: Sequence[str],
    plumbing: Sequence[str],
    final_line: str | None,
    recovery: str | None = None,
    watch_hint: bool = False,
) -> int:
    """Stop on a plumbing-only CI failure without a coder obligation (#1477).

    Exit semantics match the infrastructure-stall stop: a clean, resumable
    stop with no coder round and no merge.
    """
    post_pr_comment(
        runner,
        config=config,
        pr_number=pr_number,
        body=_ci_plumbing_stop_message(
            pr_number,
            reason=reason,
            run_urls=run_urls,
            plumbing=plumbing,
            final_line=final_line,
            recovery=recovery,
            watch_hint=watch_hint,
        ),
    )
    log(
        config,
        f"Round {round_number}: PR #{pr_number} CI failed only in plumbing jobs ({reason}); "
        "stopping on infrastructure without a coder round or merge",
    )
    print(
        f"PR #{pr_number} CI stopped on infrastructure: {reason} "
        f"Run: {', '.join(run_urls) or 'unavailable'}."
        + (f" {final_line}." if final_line else "")
        + " No coder round was started and no merge was attempted."
        + (f" {recovery}" if recovery else "")
    )
    return 0


def _pr_followup_source_context(
    *,
    config: AgentLoopConfig,
    pr_number: int,
    pr_metadata: PullRequestMetadata,
    issue_context: IssueContext | None,
) -> FollowupSourceContext:
    linked = parse_linked_issue_numbers(pr_metadata.body, repo=config.repo)
    parent_numbers = (issue_context.number,) if issue_context is not None else ()
    related = tuple(number for number in linked if number not in parent_numbers)
    if issue_context is None and len(linked) > 1:
        log(
            config,
            f"PR #{pr_number} has multiple linked issue references; preserving them as related context instead of inventing a parent",
        )
    if issue_context is None and not linked:
        log(config, f"Unable to resolve a parent issue for PR #{pr_number} follow-up lookup; using PR and topic context")
    return FollowupSourceContext(
        repo=config.repo,
        source_kind="pr",
        source_number=pr_number,
        source_identity=pr_metadata.head_sha,
        parent_issue_numbers=parent_numbers,
        related_issue_numbers=related,
        related_pr_numbers=(pr_number,),
    )


def _stop_after_ci_watch_timeout(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    round_number: int,
    head_sha: str | None,
    pr_comments: Sequence[object],
    followups: list[ApprovedFollowup],
    details: list[str],
    reason: Literal["budget_exhausted", "timeout", "non_authoritative", "protection_unreadable"],
    source_context: FollowupSourceContext,
    usage_context: RunUsageContext | None = None,
    checks_board: PullRequestChecks | None = None,
    stuck_checks: Sequence[PullRequestCheck] = (),
) -> int:
    """Publish resumable guidance for a watch that cannot continue or finish.

    Every watch-ending stop names the observed final-ci/exact-head state here
    (#1477), so no caller can drop known final-state evidence.
    """
    final_line = final_context_state_line(checks_board, stuck=stuck_checks)
    if final_line and final_line not in details:
        details = [*details, final_line]
    # Printed and raised reports carry the same state as the comment.
    final_suffix = f" {final_line}." if final_line else ""
    _publish_approved_followups(
        runner,
        config=config,
        pr_number=pr_number,
        head_sha=head_sha,
        pr_comments=pr_comments,
        followups=followups,
        source_context=source_context,
        usage_context=usage_context,
    )
    post_pr_comment(
        runner,
        config=config,
        pr_number=pr_number,
        body=(
            _unreadable_protection_stop_message(pr_number, details)
            if reason == "protection_unreadable"
            else _pending_ci_stop_message(pr_number, "pending", details)
        ),
    )
    rerun = _render_ci_rerun_command(config, pr_number=pr_number)
    note = (
        ""
        if config.invocation_argv
        else " (deterministic fallback; original invocation unavailable)"
    )
    if reason == "budget_exhausted":
        log(
            config,
            f"Round {round_number}: PR #{pr_number} shared CI watch budget was "
            "exhausted before a fresh poll; no merge attempted",
        )
        print(
            f"PR #{pr_number} CI watch budget was exhausted by earlier rounds; "
            f"no fresh poll was performed and no merge was attempted.{final_suffix} "
            f"Rerun: {rerun}{note}"
        )
        if config.auto_merge:
            raise AgentLoopError(
                f"PR #{pr_number} full-board CI watch budget was exhausted before "
                "a fresh poll; no merge attempted."
                + final_suffix
            )
    elif reason == "timeout":
        print(
            f"PR #{pr_number} CI watch timed out: {'; '.join(details)}. "
            f"Rerun: {rerun}{note}"
        )
        if config.auto_merge:
            raise AgentLoopError(
                f"PR #{pr_number} full-board CI watch did not pass within "
                f"{config.ci_timeout_seconds}s; no merge attempted."
                + final_suffix
            )
    elif reason == "protection_unreadable":
        log(
            config,
            f"Round {round_number}: PR #{pr_number} branch protection is unreadable and "
            "GitHub did not report a CLEAN merge state for the green board; no merge attempted",
        )
        print(
            f"PR #{pr_number} CI watch stopped: every observed check passed, but the current "
            "GitHub token cannot read branch protection (HTTP 403) and GitHub did not report "
            f"a CLEAN merge state for the current head: {'; '.join(details)}. "
            "Grant the token administration read access, or satisfy the remaining protection "
            f"rules (for example required reviews), then rerun: {rerun}{note}"
        )
        if config.auto_merge:
            raise AgentLoopError(
                f"PR #{pr_number} branch protection is unreadable and GitHub's merge state "
                "is not CLEAN; no merge attempted."
                + final_suffix
            )
    else:
        log(
            config,
            f"Round {round_number}: ordinary CI watcher returned a non-authoritative "
            "passing-looking board; no merge attempted",
        )
        print(
            f"PR #{pr_number} CI watch did not produce an authoritative success for the "
            f"current head: {'; '.join(details)}. No merge was attempted; rerun: {rerun}{note}"
        )
        if config.auto_merge:
            raise AgentLoopError(
                f"PR #{pr_number} full-board CI watch returned a non-authoritative "
                "passing-looking result; no merge attempted."
                + final_suffix
            )
    return 0


def _scheduler_obligations(
    items: Sequence[UnresolvedReviewItem],
    *,
    required_reviewers: Sequence[str] = (),
    active_statuses: frozenset[str] = frozenset({"blocking", "same-pr"}),
) -> tuple[ReviewObligation, ...]:
    """Build scheduler obligations from the canonical finding ledger.

    ``active_statuses`` defaults to the PR statuses.  The planning flow retains
    its follow-up findings as ``same-plan`` (#905, from #841), so it passes that
    status instead; otherwise a post-panel narrow revision for a ``same-plan``
    finding would lose its durable owner and the scheduler would fall through to
    a final sweep instead of invoking that owner plus the primary.
    """
    obligations: list[ReviewObligation] = []
    required = set(required_reviewers)
    for item in items:
        if item.status not in active_statuses:
            continue
        if _is_evidence_obligation(item) or is_visual_item(item):
            # Image-less code turns cannot settle visual obligations.
            # No coder round can resolve human-only evidence, and its
            # unscoped owner would otherwise make every later code transition
            # broad (#1068).  Evidence passes run the full board by design.
            continue
        owners = item.resolution_owners or (item.reviewer,)
        raw_states = item.owner_states
        states = dict(raw_states or ((owner, "pending") for owner in owners))
        reconstructible = (
            bool(owners)
            and len(set(owners)) == len(owners)
            and all(isinstance(owner, str) and owner for owner in owners)
            and (not raw_states or (len(raw_states) == len(owners) and set(states) == set(owners)))
            and all(state in {"pending", "cleared"} for state in states.values())
            and item.reviewer in required
            and not any(note.startswith(CODER_DISPUTE_NOTE_PREFIX) for note in item.notes)
        )
        # A synthetic or orchestrator-owned item has no reviewer-authored
        # objective scope, so it must conservatively force a full board.
        scope = item.fix_scope if reconstructible else None
        if item.reviewer == "Orchestrator" or item.reviewer not in required:
            scope = None
        obligations.append(
            ReviewObligation(
                item_id=item.item_id,
                status=item.status,
                scope=scope,
                resolution_owners=tuple(owners),
                pending_owners=tuple(owner for owner in owners if states.get(owner) != "cleared"),
            )
        )
    return tuple(obligations)


def _partition_unresolved_items(
    items: Sequence[UnresolvedReviewItem],
    *,
    current_head_sha: str | None,
) -> dict[str, tuple[UnresolvedReviewItem, ...]]:
    """Separate human review work from machine qualification work.

    ``must_fix_items`` historically mixed these categories and made a
    synthetic CI reviewer look like a human owner.  The partitions are kept
    explicit so a reviewed repair head may qualify while every machine gate
    remains pending and visible until its own authority clears it.
    """
    reviewer_blockers: list[UnresolvedReviewItem] = []
    repair_required: list[UnresolvedReviewItem] = []
    revalidation_candidates: list[UnresolvedReviewItem] = []
    finalization_blockers: list[UnresolvedReviewItem] = []
    evidence_obligations: list[UnresolvedReviewItem] = []
    for item in without_waived(items, current_head_sha):  # operator-waived rows (#2217)
        if item.status not in {"blocking", "same-pr"}:
            continue
        finalization_blockers.append(item)
        if _is_evidence_obligation(item):
            # Human-only exact-head evidence is a final barrier (#1068): it
            # blocks finalization but is never coder or repair work.
            evidence_obligations.append(item)
        elif not _is_machine_obligation(item):
            reviewer_blockers.append(item)
        elif _machine_obligation_requires_repair(item, current_head_sha=current_head_sha):
            repair_required.append(item)
        elif _machine_obligation_is_revalidation_candidate(
            item, current_head_sha=current_head_sha
        ):
            revalidation_candidates.append(item)
        else:
            repair_required.append(item)
    coder_blockers = [*reviewer_blockers, *repair_required]
    return {
        "reviewer_blockers": tuple(reviewer_blockers),
        "repair_required_machine_obligations": tuple(repair_required),
        "revalidation_candidates": tuple(revalidation_candidates),
        "finalization_blockers": tuple(finalization_blockers),
        "coder_blockers": tuple(coder_blockers),
        "evidence_obligations": tuple(evidence_obligations),
    }


def _log_coder_followup_dispatch(
    config: AgentLoopConfig,
    round_number: int,
    coder_name: str,
    coder_followup_items: Sequence[UnresolvedReviewItem],
) -> None:
    """Announce a coder round by what actually routed it (#1024)."""
    if coder_followup_is_ci_repair(coder_followup_items):
        log(config, f"Round {round_number}: {coder_name} repairing failed CI")
    else:
        log(config, f"Round {round_number}: {coder_name} addressing reviewer feedback")


def _machine_obligation_checkpoint(
    items: Sequence[UnresolvedReviewItem],
    *,
    current_head_sha: str | None,
    base_branch: str | None,
    allowed_rounds: int,
    watch_failure_extension_used: bool,
    watch_head_extension_used: bool,
    lifecycle: str | None = None,
    qualification_attempt_id: str | None = None,
    approval_digest: str | None = None,
    plan_digest: str | None = None,
    requirements_digest: str | None = None,
    acquisition_digest: str | None = None,
    scheduler_digest: str | None = None,
    previous_checkpoint: QualificationCheckpoint | None = None,
    managed_contract: ManagedCiContract | None = None,
) -> QualificationCheckpoint | None:
    """Create a bounded checkpoint from the active source-specific obligation."""
    candidates = [
        item for item in items
        if _is_machine_obligation(item)
        and item.status in {"blocking", "same-pr"}
        and item.obligation_kind in CI_MACHINE_OBLIGATION_KINDS
    ]
    item = next(
        (
            candidate for candidate in candidates
            if _machine_obligation_is_revalidation_candidate(
                candidate, current_head_sha=current_head_sha
            )
        ),
        None,
    ) or (candidates[0] if candidates else None)
    if item is None:
        return None
    effective_lifecycle = lifecycle or item.lifecycle or "repair_required"
    # Head advancement is deliberately fail-closed.  A force-push revert to a
    # previously failed head leaves the obligation in ``repair_required`` with
    # no candidate.  Several callers request the normal awaiting-review state
    # after a head change, but that request is invalid for this transition and
    # must not leak QualificationCheckpoint's ValueError out of the loop.
    if (
        not item.candidate_head_sha
        or item.candidate_head_sha == item.failed_head_sha
        or item.lifecycle == "repair_required"
    ):
        effective_lifecycle = "repair_required"
    from .managed_ci_reconciliation import capture_failed_run
    reference = None
    if (previous_checkpoint is not None and previous_checkpoint.valid
        and previous_checkpoint.obligation_identity == (item.obligation_identity or item.item_id)
        and previous_checkpoint.failed_head_sha == item.failed_head_sha
        and previous_checkpoint.base_branch == base_branch):
        reference = previous_checkpoint.failed_managed_run
    if reference is not None and previous_checkpoint is not None and current_head_sha == previous_checkpoint.failed_head_sha:
        approval_digest = approval_digest or previous_checkpoint.approval_digest
        plan_digest = plan_digest or previous_checkpoint.plan_digest
        requirements_digest = requirements_digest or previous_checkpoint.requirements_digest
        acquisition_digest = acquisition_digest or previous_checkpoint.acquisition_digest
        scheduler_digest = scheduler_digest or _qualification_digest(_scheduler_item_ledger_signature(items))
    checkpoint = QualificationCheckpoint(
        obligation_kind=item.obligation_kind or "unknown",
        obligation_identity=item.obligation_identity or item.item_id,
        lifecycle=effective_lifecycle,
        failed_head_sha=item.failed_head_sha,
        candidate_head_sha=item.candidate_head_sha,
        base_branch=base_branch,
        approval_digest=approval_digest,
        plan_digest=plan_digest,
        requirements_digest=requirements_digest,
        acquisition_digest=acquisition_digest,
        scheduler_digest=scheduler_digest,
        qualification_attempt_id=qualification_attempt_id,
        watch_failure_extension_used=watch_failure_extension_used,
        watch_head_extension_used=watch_head_extension_used,
        allowed_rounds=allowed_rounds,
        failed_managed_run=reference,
    )
    if reference is None:
        reference = capture_failed_run(managed_contract, checkpoint, item.source_round)
    return dataclasses_replace(checkpoint, failed_managed_run=reference)


def _qualification_digest(value: object) -> str:
    return hashlib.sha256(repr(value).encode("utf-8")).hexdigest()[:16]


def _managed_checkpoint_needs_fresh_attempt(
    checkpoint: QualificationCheckpoint | None,
    contract: ManagedCiContract | None,
    head_sha: str | None,
) -> bool:
    """True when a fresh process must re-dispatch a ``qualifying`` managed attempt (#1177).

    Real activation mints a new intent generation that never adopts an
    earlier generation's attempt, so a persisted ``qualifying`` managed
    checkpoint cannot name an attempt this invocation owns.  Such a
    checkpoint may resume as ``qualification_ready`` only when the contract
    is a managed v2 contract that owns no attempt at all (no attachment,
    nonce or issued dispatch) and is not bound to another head.  Every other
    combination keeps the strict attempt-ID comparison authoritative.
    """
    return bool(
        checkpoint is not None
        and checkpoint.valid
        and checkpoint.lifecycle == "qualifying"
        and checkpoint.obligation_kind == "managed-exact-head-ci"
        and head_sha
        and checkpoint.candidate_head_sha == head_sha
        and contract is not None
        and contract.protocol_version == 2
        and contract.activation_path == "managed"
        and (contract.expected_head_sha is None or contract.expected_head_sha == head_sha)
        and contract.attached_run_id is None
        and contract.run_attempt is None
        and contract.nonce is None
        and not contract.dispatch_issued
    )


def _qualification_checkpoint_review_identity_matches(
    checkpoint: QualificationCheckpoint,
    *,
    configured_reviewers: Sequence[AgentName],
    current_approvals: Mapping[str, object],
    unresolved_items: Sequence[UnresolvedReviewItem],
    expected_plan_digest: str | None,
    expected_requirements_digest: str,
    expected_acquisition_digest: str,
    expected_qualification_attempt_id: str | None = None,
    historical_result: bool = False,
) -> bool:
    """Check the durable proof needed to skip a resumed reviewer board.

    Repair handoffs do not claim that the candidate has been reviewed.  Once a
    checkpoint says that the candidate is ready for, or is already in, final
    qualification, however, it may suppress reviewer execution only when the
    persisted identities still describe the live transcript.  In particular,
    a summary-only checkpoint or a checkpoint with a changed ledger must force
    the normal full-board recovery path.
    """
    if not historical_result and checkpoint.lifecycle not in {"qualification_ready", "qualifying"}:
        return True
    expected_reviewers = {
        agent_display_name(reviewer) for reviewer in configured_reviewers
    }
    observed_reviewers = set(current_approvals)
    if observed_reviewers != expected_reviewers:
        return False
    if (
        not checkpoint.approval_digest
        or not checkpoint.requirements_digest
        or not checkpoint.acquisition_digest
        or not checkpoint.scheduler_digest
    ):
        return False
    current_approval_digest = _qualification_digest(tuple(sorted(observed_reviewers)))
    current_scheduler_digest = _qualification_digest(
        _scheduler_item_ledger_signature(unresolved_items)
    )
    return (
        checkpoint.approval_digest == current_approval_digest
        and checkpoint.plan_digest == expected_plan_digest
        and checkpoint.requirements_digest == expected_requirements_digest
        and checkpoint.acquisition_digest == expected_acquisition_digest
        and checkpoint.scheduler_digest == current_scheduler_digest
        and (
            checkpoint.lifecycle != "qualifying"
            or (
                expected_qualification_attempt_id is not None
                and checkpoint.qualification_attempt_id == expected_qualification_attempt_id
            )
        )
    )


def approved_pr_reopen_hint(pr_number: int) -> str:
    """Name the operator path for new instructions on an approved PR (#1020).

    An ordinary PR comment is not a requirement, so an approved head exits
    without dispatching an agent. A signed human requirement invalidates the
    carried approvals and re-invokes reviewers against it at the same head.
    """
    return (
        f" To add instructions this PR must still satisfy, post a PR comment that ends "
        f"with a line containing exactly `-- Human Reviewer`, then rerun `agent-loop pr "
        f"{pr_number}`. Unsigned comments are not read as requirements. Only a human may "
        "sign; an agent relaying an operator decision must disclose the relay in the body."
    )


def _sub_item_progress_already_posted(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    round_number: int,
    digest: str,
) -> bool:
    """Whether a trusted orchestrator comment already carries this round's record.

    Only comments written by the authenticated actor count; the same record in
    anyone else's comment is ordinary text and grants nothing (#958).
    """
    try:
        actor_login, actor_id = resolve_authenticated_github_actor(runner, config=config)
    except AgentLoopError:
        return False
    comments = get_observed_pr_review_context(runner, config=config, pr_number=pr_number).comments
    for comment in comments:
        body = getattr(comment, "body", None)
        if not isinstance(body, str):
            continue
        author_id = getattr(comment, "author_id", None)
        if author_id is not None:
            if author_id != actor_id:
                continue
        elif getattr(comment, "author", None) != actor_login:
            continue
        if (pr_number, round_number, digest) in sub_item_progress_record_keys(body):
            return True
    return False


def _publish_sub_item_progress(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    round_number: int,
    items: Sequence[UnresolvedReviewItem],
    cleared: Sequence[ClearedItemProgress],
    notes: Sequence[str] = (),
) -> None:
    """Log the sub-item signal and post the once-per-round confirmed outcome (#958).

    Advisory only: nothing here changes the round budget.  The comment is a
    pure function of the reconciled ledger, so a resumed round recomputes the
    same digest and the trusted-record check keeps the post exactly-once.
    """
    for note in notes:
        log(config, f"Round {round_number}: sub-item note: {note}")
    window = config.no_progress_rounds
    for entry in sub_item_progress(items, (), current_round=round_number, window=window):
        if entry.classification == "stalled":
            log(
                config,
                f"Round {round_number}: WARNING: {entry.item_id} has "
                f"{entry.resolved}/{entry.total} sub-items resolved and none closed in the "
                f"last {entry.window} rounds (stalled; advisory, the round budget is unchanged).",
            )
    stalled = newly_stalled_items(items, current_round=round_number, window=window)
    if not cleared and not stalled:
        return
    digest = sub_item_progress_digest(cleared, stalled)
    if _sub_item_progress_already_posted(
        runner, config=config, pr_number=pr_number, round_number=round_number, digest=digest
    ):
        return
    body = render_sub_item_progress_comment(
        pr_number=pr_number, round_number=round_number, cleared=cleared, stalled=stalled
    )
    post_pr_comment(
        runner,
        config=config,
        pr_number=pr_number,
        body=TrustedBody.canonical(body, expected_tokens=("AGENT_SUB_ITEM_PROGRESS",)),
    )


def _sub_item_progress_block(
    items: Sequence[UnresolvedReviewItem], *, round_number: int, window: int
) -> str:
    """Per-item converging/stalled summary for a budget-exit message (#958).

    Empty when no carried item has sub-items, so every diagnostic stays
    byte-identical for findings without them.
    """
    lines = render_sub_item_progress_summary(
        sub_item_progress(items, (), current_round=round_number, window=window)
    )
    if not lines:
        return ""
    return "\nSub-item progress:\n" + "\n".join(f"- {line}" for line in lines)


def _round_limit_diagnostic(
    *,
    pr_number: int,
    round_number: int,
    items: Sequence[UnresolvedReviewItem],
    current_head_sha: str | None,
    sub_item_stall_rounds: int | None = None,
) -> str:
    """Describe the blocker plus, when items have sub-items, their progress (#958)."""
    message = _round_limit_blocker_message(
        pr_number=pr_number,
        round_number=round_number,
        items=items,
        current_head_sha=current_head_sha,
    )
    if sub_item_stall_rounds is None:
        return message
    return message + _sub_item_progress_block(
        items, round_number=round_number, window=sub_item_stall_rounds
    )


def _round_limit_blocker_message(
    *,
    pr_number: int,
    round_number: int,
    items: Sequence[UnresolvedReviewItem],
    current_head_sha: str | None,
) -> str:
    """Describe the actual terminal/resumable blocker, not its display owner."""
    partitions = _partition_unresolved_items(items, current_head_sha=current_head_sha)
    reviewer_blockers = partitions["reviewer_blockers"]
    repair = partitions["repair_required_machine_obligations"]
    candidates = partitions["revalidation_candidates"]
    evidence = partitions["evidence_obligations"]
    # Code and machine blockers are named first; deferred human-only evidence
    # is described as the remaining final barrier, never as the blocker.
    evidence_suffix = _evidence_barrier_note(evidence)
    if reviewer_blockers:
        names = ", ".join(
            f"{item.reviewer} ({item.item_id})" for item in reviewer_blockers
        )
        return (
            f"PR #{pr_number} still reported blocking issues after round {round_number}: "
            f"reviewer-owned findings: {names}. "
            "The named reviewer/owner must provide actionable resolution evidence."
            + evidence_suffix
        )
    repair, acknowledgement_note = split_acknowledgement_obligations(repair)  # #2083
    if repair:
        details = ", ".join(
            f"{item.obligation_kind or 'unknown'} ({item.item_id})"
            for item in repair
        )
        return (
            f"PR #{pr_number} has blocking issues after round {round_number}: machine obligation(s) "
            "awaiting a new repair head: "
            f"{details}. Reviewer approval cannot clear them; push a strictly "
            "different corrected head."
            + acknowledgement_note + evidence_suffix
        )
    if acknowledgement_note:
        return f"PR #{pr_number} has blocking issues after round {round_number}:{acknowledgement_note}{evidence_suffix}"
    if candidates:
        details = ", ".join(
            f"{item.obligation_kind or 'unknown'} ({item.item_id})"
            for item in candidates
        )
        return (
            f"PR #{pr_number} has a unanimously reviewed correction awaiting authoritative "
            f"qualification after round {round_number}: {details}."
            + evidence_suffix
        )
    if evidence and len(evidence) == len(
        [item for item in items if item.status in {"blocking", "same-pr"}]
    ):
        return (
            f"PR #{pr_number} has no open code or machine findings after round {round_number}; "
            "the remaining barrier is human-only exact-head evidence: "
            + ", ".join(f"{item.reviewer} ({item.item_id})" for item in evidence)
            + ". It is requested only at the clean head through an evidence freeze."
        )
    active = [item for item in items if item.status in {"blocking", "same-pr"}]
    if active:
        return (
            f"PR #{pr_number} has an unknown or unreconstructible persisted obligation after "
            f"round {round_number}; no qualification or merge is permitted."
        )
    return f"Reached the review budget after round {round_number} for PR #{pr_number}; human review required."


def _single_line_diagnostic(value: object) -> str:
    """Escape every control character so a value renders on exactly one line."""
    out: list[str] = []
    for ch in str(value):
        if unicodedata.category(ch)[0] == "C" or unicodedata.category(ch) in {"Zl", "Zp"}:
            code = ord(ch)
            out.append(f"\\x{code:02x}" if code <= 0xFF else f"\\u{code:04x}")
        else:
            out.append(ch)
    return "".join(out)


def _finalization_obligation_predicate(
    item: UnresolvedReviewItem, *, current_head_sha: str | None
) -> str:
    """Describe, from ledger fields only, what keeps one obligation unsatisfied.

    Never claims success that was not observed: no wording here says a source
    passed or succeeded, and ``failed at`` appears only where a failed head is
    recorded.
    """
    kind = item.obligation_kind
    lifecycle = item.lifecycle
    cur = current_head_sha or "none"
    candidate = item.candidate_head_sha
    failed = item.failed_head_sha
    if kind not in MACHINE_OBLIGATION_KINDS or kind == "unknown":
        return "unknown or unreconstructible obligation; no qualification or merge is permitted"
    if _is_evidence_obligation(item):
        frozen = f" at {candidate}" if candidate else ""
        return f"human-only exact-head evidence pending{frozen}"
    if kind == "human-requirements-acknowledgement":
        return (
            "signed human requirements have not been validly acknowledged; "
            "acknowledge them through the `human_requirements` and "
            "`human_requirement_dispositions` fields, not by listing this record as an item"
        )
    if kind == "merge-conflict":
        head = (
            f"merge conflict with the base branch confirmed at {failed}"
            if failed
            else "merge conflict with the base branch reported; head not confirmed"
        )
        return f"{head}; resolve the conflict on a new head"
    if kind == "alembic-migration":
        head = (
            f"migration validation failed at {failed}"
            if failed
            else "migration validation has no recorded clearance"
        )
        return (
            f"{head}; it is re-probed each round and clears only when "
            f"validation of the current head {cur} succeeds"
        )
    if kind in CI_MACHINE_OBLIGATION_KINDS:
        if lifecycle == "repair_required":
            if failed and failed == current_head_sha:
                return (
                    f"authoritative source failed at {failed}, which is the current head; "
                    "a strictly different head is required"
                )
            if failed:
                return (
                    f"authoritative source failed at {failed}; current head {cur} "
                    "has not been bound as a revalidation candidate"
                )
            return (
                "authoritative source reported a failure at an unrecorded head; "
                "a corrected head is required"
            )
        if lifecycle in {"awaiting_current_head_review", "qualification_ready", "qualifying"}:
            if not candidate:
                return f"lifecycle {lifecycle} has no recorded candidate head; failing closed"
            if failed and failed == current_head_sha:
                return (
                    f"lifecycle {lifecycle}, but the current head {cur} is the recorded "
                    "failed head; a strictly different head is required"
                )
            if candidate != current_head_sha:
                return (
                    f"lifecycle {lifecycle} is bound to candidate head {candidate}, "
                    f"not the current head {cur}; the current head must be reviewed "
                    "before qualification"
                )
            if lifecycle == "awaiting_current_head_review":
                return f"awaiting unanimous reviewer approval at candidate head {candidate}"
            if lifecycle == "qualification_ready":
                return f"approved at {candidate}; authoritative qualification not yet dispatched"
            return (
                f"qualification in progress at {candidate}; "
                "no authoritative success recorded for this source in this run"
            )
    return f"{kind} in lifecycle {lifecycle or 'none'}; no clearance recorded; failing closed"


def _finalization_obligation_detail(
    items: Sequence[UnresolvedReviewItem],
    *,
    current_head_sha: str | None,
    observations: Mapping[str, str] | None,
) -> str:
    """Render one escaped line per machine-obligation blocker (#1119)."""
    lines = _finalization_obligation_lines(
        items, current_head_sha=current_head_sha, observations=observations
    )
    if not lines:
        return ""
    return "\nBlocking obligations:\n" + "\n".join(f"- {line}" for line in lines)


def _finalization_obligation_lines(
    items: Sequence[UnresolvedReviewItem],
    *,
    current_head_sha: str | None,
    observations: Mapping[str, str] | None,
) -> list[str]:
    partitions = _partition_unresolved_items(items, current_head_sha=current_head_sha)
    ordered = (
        *partitions["repair_required_machine_obligations"],
        *partitions["revalidation_candidates"],
        *partitions["evidence_obligations"],
    )
    esc = _single_line_diagnostic
    lines: list[str] = []
    for item in ordered:
        if item.item_id in (observations or {}):
            predicate = f"observed in this run: {esc(observations[item.item_id])}"
        else:
            predicate = esc(
                _finalization_obligation_predicate(item, current_head_sha=current_head_sha)
            )
        lines.append(
            f"{esc(item.obligation_kind or 'unknown')} ({esc(item.item_id)}): "
            f"lifecycle={esc(item.lifecycle or 'none')}, "
            f"candidate_head={esc(item.candidate_head_sha or 'none')}, "
            f"failed_head={esc(item.failed_head_sha or 'none')}; {predicate}"
        )
    return lines


def _ensure_finalization_ready(
    *,
    pr_number: int,
    round_number: int,
    items: Sequence[UnresolvedReviewItem],
    current_head_sha: str | None,
    ignored_machine_kinds: frozenset[str] = frozenset(),
    sub_item_stall_rounds: int | None = None,
    observations: Mapping[str, str] | None = None,
    config: AgentLoopConfig | None = None,
) -> None:
    """Fail closed unless every non-ignored obligation is actually cleared.

    A coder-blocker-free partition is sufficient to start source-specific
    qualification, but it is never sufficient to approve or merge.  The
    authoritative success path may explicitly ignore the one source it is
    about to validate (ordinary recovery); all other ledger obligations must
    be gone before a finalization side effect.
    """
    blockers = tuple(
        item
        for item in _partition_unresolved_items(
            items, current_head_sha=current_head_sha
        )["finalization_blockers"]
        if not (
            _is_machine_obligation(item)
            and item.obligation_kind in ignored_machine_kinds
        )
    )
    if blockers:
        diagnostic = _round_limit_diagnostic(
            pr_number=pr_number,
            round_number=round_number,
            items=blockers,
            current_head_sha=current_head_sha,
            sub_item_stall_rounds=sub_item_stall_rounds,
        )
        detail = _finalization_obligation_detail(
            blockers, current_head_sha=current_head_sha, observations=observations
        )
        if config is not None:
            # Operator diagnostics only: logged, never posted (#1119).
            for item in blockers:
                if _is_machine_obligation(item):
                    continue
                log(
                    config,
                    f"{_single_line_diagnostic(item.reviewer)} "
                    f"({_single_line_diagnostic(item.item_id)}): reviewer-owned finding",
                )
            for line in _finalization_obligation_lines(
                blockers, current_head_sha=current_head_sha, observations=observations
            ):
                log(config, f"PR #{pr_number} blocking obligation {line}")
        raise AgentLoopError(
            f"PR #{pr_number} cannot finalize: {diagnostic} No approval or merge was attempted."
            + detail
        )


class _RepeatableRoundSequence:
    """Round numbers for the PR loop; the current round may run again (#1068).

    Evidence-response and same-head refresh passes re-run the review board
    inside the current round, so they never advance ``round_number`` and the
    pre-round budget guard cannot reject them.  Each repeat is triggered only
    by a signed requirement ID no reviewer has seen, and a hard cap backs that
    bound so a misbehaving source cannot spin the loop.
    """

    MAX_REPEATS_PER_ROUND = 8

    def __init__(self, start: int, stop: int) -> None:
        self._next = start
        self._stop = stop
        self._current: int | None = None
        self._repeat = False
        self._repeats = 0

    def __iter__(self) -> "_RepeatableRoundSequence":
        return self

    def __next__(self) -> int:
        if self._repeat and self._current is not None:
            self._repeat = False
            return self._current
        if self._next >= self._stop:
            raise StopIteration
        self._current = self._next
        self._next += 1
        self._repeats = 0
        return self._current

    def repeat_current(self) -> None:
        self._repeats += 1
        if self._repeats > self.MAX_REPEATS_PER_ROUND:
            raise HumanDecisionRequiredError.decision(
                what=f"Round {self._current} was re-run {self.MAX_REPEATS_PER_ROUND} times for "
                "new signed human input without settling; human review required.",
                clear="Stop posting new signed comments for this round, review the signed input "
                "already posted, then rerun the same command.",
                safe_to_automate=False,
                automation_note="the unsettled input is signed human input that needs review.",
            )
        self._repeat = True


def _evidence_barrier_note(items: Sequence[UnresolvedReviewItem]) -> str:
    """Name pending human-only evidence as the remaining final barrier."""
    evidence = _pending_evidence_obligations(items)
    if not evidence:
        return ""
    return (
        " Human-only exact-head evidence remains the final barrier ("
        + ", ".join(f"{item.item_id} from {item.reviewer}" for item in evidence)
        + "); it is requested only once every code finding and machine gate is clean."
    )


def _append_evidence_barrier_note(body: str, items: Sequence[UnresolvedReviewItem]) -> str:
    """Add the evidence note to a clean-stop comment, before its signature."""
    note = _evidence_barrier_note(items).strip()
    if not note:
        return body
    text = str(body)
    if "\n-- " in text:
        prefix, signature = text.rsplit("\n-- ", 1)
        return f"{prefix.rstrip()}\n\n{note}\n\n-- {signature}"
    return f"{text.rstrip()}\n\n{note}"


def _evidence_requester(item: UnresolvedReviewItem) -> str:
    if item.converted_row_id is not None:
        owners = ", ".join(item.resolution_owners) or item.reviewer
        return f"converted row `{item.converted_row_id}`, owned by {owners}"
    return f"requested by {item.reviewer}"


def _evidence_item_lines(items: Sequence[UnresolvedReviewItem]) -> list[str]:
    return [
        f"- [{item.item_id}] {_evidence_requester(item)}: {item.text}"
        for item in items
    ]


def _evidence_freeze_diagnostic(
    *, pr_number: int, head_sha: str | None, items: Sequence[UnresolvedReviewItem]
) -> str:
    evidence = _pending_evidence_obligations(items)
    what = (
        f"PR #{pr_number} is frozen at head {head_sha or 'unknown'} awaiting human-only "
        "exact-head evidence: "
        + "; ".join(
            f"{item.item_id} for converted row {item.converted_row_id}"
            if item.converted_row_id is not None
            else f"{item.item_id} from {item.reviewer}"
            for item in evidence
        )
        + ". No coder, CI qualification, or merge was started. Supply the evidence for "
        "exactly this head, or withdraw the request, in a PR comment whose last line is "
        f"exactly `-- Human Reviewer`, then rerun `agent-loop pr {pr_number}`. Pushing a new "
        "commit breaks the freeze and the new head needs full review and fresh evidence."
        + "\n" + scheduling_guidance(evidence)
    )
    return render_human_decision(
        what=what,
        clear="Post the exact-head evidence (or withdraw the request) in a PR comment whose "
        f"last line is exactly `-- Human Reviewer`, then rerun `agent-loop pr {pr_number}`.",
        safe_to_automate=False,
        automation_note="the evidence must come from a human; an automation must not author it.",
    )


def _render_evidence_freeze_notice(
    *,
    pr_number: int,
    head_sha: str,
    items: Sequence[UnresolvedReviewItem],
    still_frozen: bool,
) -> str:
    evidence = _pending_evidence_obligations(items)
    heading = (
        "## Exact-head evidence freeze (still in effect)"
        if still_frozen
        else "## Exact-head evidence freeze"
    )
    return "\n".join(
        [
            heading,
            "",
            f"Every reviewer reports no code findings at head `{head_sha}` and every machine "
            "gate is clean. The remaining barrier is evidence that an agent session cannot "
            "produce:",
            "",
            *_evidence_item_lines(evidence),
            "",
            f"Evidence requested at `{head_sha}`. No further code changes will be accepted "
            "until the authenticated live evidence for this head is supplied or the request "
            "is withdrawn.",
            "",
            "To respond, post a PR comment that supplies the evidence for exactly this head "
            "(or withdraws the request) and ends with a line containing exactly "
            f"`-- Human Reviewer`, then rerun `agent-loop pr {pr_number}`. The requesting "
            "reviewer re-reviews this same head. Pushing a new commit breaks the freeze; the "
            "new head then needs full review and fresh evidence.",
            "",
            scheduling_guidance(evidence),
            "-- coding-review-agent-loop",
        ]
    )


_EVIDENCE_RELEASE_MESSAGES = {
    "post-merge-scheduled": "the admitted source is scheduled as required post-merge work. Its evidence remains unverified; all other gates remain active.",
    "operator-waived": OPERATOR_WAIVED_RELEASE_MESSAGE,
    "screenshot-coverage": "the requesting reviewers explicitly accepted current-head screenshot coverage. The PR proceeds to final validation at the same head.",
    "machine-gate": ("a machine gate failed at the frozen head ({detail}). The requested evidence returns "
                     "to deferred; the failure is repaired first and the evidence is requested again at the next clean head."),
    "findings": ("a reviewer raised new findings at the frozen head. The requested evidence returns to deferred "
                 "and is requested again at the next clean head; evidence for this head does not carry forward."),
    "evidence-cleared": ("the requesting reviewer(s) accepted the supplied evidence or its withdrawal. The PR "
                         "proceeds to final validation at the same head."),
    "refresh-clean": ("a same-head refresh for new signed input found no findings. The PR proceeds to "
                      "final validation at the same head."),
    "advisory-mode": (
        "this run uses `--pr-human-evidence advisory` (or `off`). The human evidence requests "
        "moved to the non-blocking 'Human checks requested' list (dropped under `off`); the "
        "PR proceeds to final validation at the same head without re-running reviewers."
    ),
}


def _publish_evidence_freeze(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    round_number: int,
    head_sha: str,
    items: Sequence[UnresolvedReviewItem],
    signed_requirement_ids: Sequence[str],
    allowed_rounds: int,
    watch_failure_extension_used: bool,
    watch_head_extension_used: bool,
    clearances: Sequence[tuple[str, str]] = (),
    still_frozen: bool = False,
    signed_evidence_references: Sequence[SignedEvidenceReference] = (),
) -> list[UnresolvedReviewItem]:
    """Publish and persist a freeze with exactly one comment (#1068).

    The frozen ledger exists only in memory until this single write; the
    comment body is the human notice and its round metadata is the only
    persistence.  A failed write therefore leaves no freeze behind.
    """
    post_merge = getattr(runner, "_post_merge_run", None)
    frozen = freeze_evidence_obligations(items, head_sha=head_sha)
    identities = tuple(
        item.obligation_identity or item.item_id for item in _frozen_evidence_obligations(frozen)
    )
    post_pr_comment(
        runner,
        config=config,
        pr_number=pr_number,
        body=_attach_round_metadata(
            _render_evidence_freeze_notice(
                pr_number=pr_number,
                head_sha=head_sha,
                items=frozen,
                still_frozen=still_frozen,
            ) + (post_merge.context() if post_merge else ""),
            PostedRoundMetadata(
                flow="pr",
                role="summary",
                agent="Orchestrator",
                seat_binding=reviewer_seat_binding(config),
                round_number=round_number,
                subject=head_sha,
                prior_items=tuple(frozen),
                state="blocking",
                phase=EVIDENCE_FREEZE_PHASE,
                post_merge_registry=post_merge.registry if post_merge else (),
                post_merge_diagnostics=post_merge.diagnostics if post_merge else (),
                evidence_freeze=EvidenceFreezeRecord(
                    frozen_head=head_sha,
                    evidence_identities=identities,
                    signed_requirement_ids_at_freeze=tuple(sorted(set(signed_requirement_ids))),
                    allowed_rounds=allowed_rounds,
                    watch_failure_extension_used=watch_failure_extension_used,
                    watch_head_extension_used=watch_head_extension_used,
                ),
                evidence_clearances=tuple(clearances),
                signed_evidence_references=_cumulative_references(signed_evidence_references),
                **_architecture_metadata_fields(config),
            ),
        ),
    )
    return frozen


def _publish_evidence_release(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    round_number: int,
    head_sha: str,
    items: Sequence[UnresolvedReviewItem],
    reason: str,
    surfaced_requirement_ids: Sequence[str],
    allowed_rounds: int,
    watch_failure_extension_used: bool,
    watch_head_extension_used: bool,
    clearances: Sequence[tuple[str, str]] = (),
    detail: str = "",
    screenshot_receipt_refs: tuple[int, ...] = (),
    signed_evidence_references: Sequence[SignedEvidenceReference] = (),
) -> list[UnresolvedReviewItem]:
    """Post the single terminal release comment carrying the released ledger.

    The cumulative signed-evidence references (#1325) ride on every terminal
    record, so neither a partial clearance nor a release for findings loses
    a reference minted in this pass.
    """
    from .review_images_coverage_run import terminal_fields
    reason, screenshot_receipt_refs = terminal_fields(runner, config=config, pr=pr_number, head=head_sha,
        items=items, reason=reason, refs=screenshot_receipt_refs)
    released = release_evidence_freeze(items)
    message = _EVIDENCE_RELEASE_MESSAGES[reason].format(detail=detail or "see the checks comment")
    heading = {
        "evidence-cleared": "## Exact-head evidence accepted",
        "refresh-clean": "## Same-head refresh complete",
        "advisory-mode": "## Exact-head evidence freeze released (advisory mode)",
    }.get(reason, "## Exact-head evidence freeze released")
    publisher = post_pr_comment
    if reason == 'screenshot-coverage':
        from functools import partial
        from .github import resolve_authenticated_github_actor, post_verified_trusted_pr_round_comment
        actor = resolve_authenticated_github_actor(runner, config=config)
        publisher = partial(post_verified_trusted_pr_round_comment,
            expected_author_login=actor[0], expected_author_id=actor[1])
    publisher(
        runner,
        config=config,
        pr_number=pr_number,
        body=_attach_round_metadata(
            f"{heading}\n\nAt head `{head_sha}`: {message}"
            + _operator_signed_rows_note(signed_evidence_references, head_sha=head_sha)
            + _evidence_barrier_note(released)
            + "\n\n-- coding-review-agent-loop",
            PostedRoundMetadata(
                flow="pr",
                role="summary",
                agent="Orchestrator",
                seat_binding=reviewer_seat_binding(config),
                round_number=round_number,
                subject=head_sha,
                prior_items=tuple(released),
                state="blocking",
                phase=EVIDENCE_RELEASE_PHASE,
                evidence_release=EvidenceReleaseRecord(
                    released_head=head_sha,
                    reason=reason,
                    signed_requirement_ids_surfaced=tuple(sorted(set(surfaced_requirement_ids))),
                    allowed_rounds=allowed_rounds,
                    watch_failure_extension_used=watch_failure_extension_used,
                    watch_head_extension_used=watch_head_extension_used,
                ),
                evidence_clearances=tuple(clearances),
                screenshot_receipt_refs=screenshot_receipt_refs,
                signed_evidence_references=_cumulative_references(signed_evidence_references),
                **_architecture_metadata_fields(config),
            ),
        ),
    )
    return released


def _cumulative_references(
    references: Sequence[SignedEvidenceReference],
) -> tuple[SignedEvidenceReference, ...]:
    """Deduplicated references in first-seen order (#1325)."""
    seen: dict[str, SignedEvidenceReference] = {}
    for reference in references:
        seen.setdefault(reference.reference_id, reference)
    return tuple(seen.values())


def _operator_signed_rows_note(
    references: Sequence[SignedEvidenceReference], *, head_sha: str
) -> str:
    """Public labels for rows verified by operator-signed evidence at this head."""
    rows = sorted(
        {reference.row_id for reference in references if reference.head == head_sha}
    )
    if not rows:
        return ""
    return "\n\nRisk-matrix rows verified by operator-signed evidence:\n" + "\n".join(
        f"- `{row_id}`: verified ({EVIDENCE_SOURCE_OPERATOR_SIGNED} at `{head_sha}`)"
        for row_id in rows
    )


@dataclass(frozen=True)
class _EvidenceGateOutcome:
    """What the finalization-point evidence gate decided (#1068)."""

    action: str  # "proceed" | "head_changed" | "refresh"
    context: PullRequestReviewContext | None = None


def _evidence_freeze_gate(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    round_number: int,
    head_sha: str | None,
    items: list[UnresolvedReviewItem],
    surfaced_requirement_ids: Sequence[str] | None,
    collect_requirement_ids: Callable[[PullRequestReviewContext], Sequence[str]],
    allowed_rounds: int,
    watch_failure_extension_used: bool,
    watch_head_extension_used: bool,
    clearances: Sequence[tuple[str, str]] = (),
    signed_evidence_references: Sequence[SignedEvidenceReference] = (),
    approved_plan_context: ApprovedPlanContext | None = None,
    in_process_audits: Sequence[EvidenceConversionAudit] = (),
    live_requirements: Sequence = (),
    configured_reviewers: Sequence[str] = (),
    carried_reviews: Sequence[PostedRoundRecord] = (),
) -> _EvidenceGateOutcome:
    """Final revalidation and, when evidence is pending, the single freeze write.

    Runs immediately before ``_ensure_finalization_ready`` and any merge, after
    every machine gate.  The two reads are the last before the write:

    * a live head other than ``head_sha`` returns ``head_changed`` without
      posting anything about evidence;
    * a live signed requirement ID outside the set surfaced to this round's
      reviewers returns ``refresh`` so the board re-runs at the same head
      before any freeze or approval (a missing baseline counts as empty).

    With both matching and evidence pending, the freeze is published and the
    run stops at the human decision boundary.  With nothing pending the
    caller proceeds to finalization.
    """
    fresh = get_observed_pr_review_context(runner, config=config, pr_number=pr_number)
    if not head_sha or fresh.metadata.head_sha != head_sha:
        return _EvidenceGateOutcome("head_changed", fresh)
    live_ids = tuple(collect_requirement_ids(fresh))
    if set(live_ids) - set(surfaced_requirement_ids or ()):
        return _EvidenceGateOutcome("refresh", fresh)
    from .human_evidence_mode import freeze_mode
    if freeze_mode(config) and any(_is_row_converted_obligation(item) for item in items):
        # Defense in depth (#1325): a stale converted tombstone that survived
        # into finalization reopens here and freezes instead of proceeding.
        # Coverage and finalization must share this caller-owned ledger.
        # Freeze only (#2063): elsewhere a reopened row would recreate a
        # human evidence freeze the non-freeze modes never publish.
        items[:] = _reconcile_converted_evidence(
            runner,
            config,
            pr_number=pr_number,
            ledger=items,
            head_sha=head_sha,
            approved_plan_context=approved_plan_context,
            comments=fresh.comments,
            in_process_references=signed_evidence_references,
            in_process_audits=in_process_audits,
        )
    from .review_images_coverage_run import final_gate
    transition = final_gate(runner, config=config, pr=pr_number, head=head_sha, items=items,
        round_number=round_number, live_ids=live_ids, allowed_rounds=allowed_rounds,
        failure_extension=watch_failure_extension_used, head_extension=watch_head_extension_used,
        clearances=clearances, references=signed_evidence_references, collect_requirement_ids=collect_requirement_ids)
    fresh = transition.context or fresh
    if transition.action in {'head_changed', 'refresh'}:
        return _EvidenceGateOutcome(transition.action, fresh)
    from .native_evidence import provisional_clearances, consolidate_ledger, known_pr_heads, native_history
    records = native_history(runner, config, pr_number, fresh.comments)
    items[:] = consolidate_ledger(items, known_pr_heads(records, head_sha))
    kept, early_clearances = provisional_clearances(
        items, records, live_requirements,
        head=head_sha, round_number=round_number, board=configured_reviewers, carried=carried_reviews)
    clearances = tuple(dict.fromkeys((*clearances, *early_clearances)))
    if early_clearances:
        items[:] = kept
        if not _pending_evidence_obligations(items):
            items[:] = _publish_evidence_release(
                runner, config=config, pr_number=pr_number, round_number=round_number,
                head_sha=head_sha, items=items, reason="evidence-cleared",
                surfaced_requirement_ids=live_ids, allowed_rounds=allowed_rounds,
                watch_failure_extension_used=watch_failure_extension_used,
                watch_head_extension_used=watch_head_extension_used, clearances=clearances,
                signed_evidence_references=signed_evidence_references)
    if not _pending_evidence_obligations(items):
        return _EvidenceGateOutcome("coverage_satisfied" if transition.action == "coverage_satisfied" else "proceed", fresh)
    if not freeze_mode(config) and any(not item.screenshot_request for item in _pending_evidence_obligations(items)):
        raise AgentLoopError(f"PR #{pr_number}: native human evidence reached the freeze write outside "
                             "--pr-human-evidence freeze; no freeze, approval or merge was attempted.")
    still_frozen = bool(_frozen_evidence_obligations(items))
    frozen = _publish_evidence_freeze(
        runner,
        config=config,
        pr_number=pr_number,
        round_number=round_number,
        head_sha=head_sha,
        items=items,
        signed_requirement_ids=live_ids,
        allowed_rounds=allowed_rounds,
        watch_failure_extension_used=watch_failure_extension_used,
        watch_head_extension_used=watch_head_extension_used,
        clearances=clearances,
        still_frozen=still_frozen,
        signed_evidence_references=signed_evidence_references,
    )
    raise HumanDecisionRequiredError(
        _evidence_freeze_diagnostic(pr_number=pr_number, head_sha=head_sha, items=frozen)
    )


def _evidence_gate_needed(items: Sequence[UnresolvedReviewItem]) -> bool:
    """Pending evidence, or a converted row whose tombstone must be rebound (#1325)."""
    return any(item.screenshot_request for item in items) or bool(_pending_evidence_obligations(items)) or any(
        _is_row_converted_obligation(item) for item in without_waived(items))


def _refuse_dispatch_while_evidence_frozen(
    items: Sequence[UnresolvedReviewItem], *, pr_number: int, operation: str
) -> None:
    """Choke point before any head-changing dispatch (#1068).

    Every legitimate path releases a freeze before dispatching, so this only
    catches bugs: a frozen head must never move under a human evidence run.
    """
    frozen = _frozen_evidence_obligations(items)
    if not frozen:
        return
    raise AgentLoopError(
        f"Refusing to dispatch {operation} while exact-head evidence is frozen. "
        + _evidence_freeze_diagnostic(
            pr_number=pr_number, head_sha=frozen[0].candidate_head_sha, items=frozen
        )
    )


def _is_evidence_only_blocking_review(
    parsed: ParsedReview, prior_items: Sequence[UnresolvedReviewItem]
) -> bool:
    """A blocking review whose only open items are evidence requests.

    Missing human evidence is not a code blocker, so such a review approves
    the code while the evidence obligations stay in the ledger.
    """
    if parsed.state != "blocking" or parsed.blocking_items or parsed.followups.same_pr:
        return False
    evidence_ids = {key for item in prior_items if _is_evidence_obligation(item)
                    for key in (item.item_id, *getattr(item, "alias_item_ids", ()))}
    active = [
        disposition
        for disposition in parsed.dispositions
        if disposition.disposition in {"blocking", "same-pr"}
    ]
    if any(disposition.item_id not in evidence_ids for disposition in active):
        return False
    return bool(active) or bool(parsed.exact_head_evidence_requests or parsed.screenshot_requests)


def _evidence_review_context(
    items: Sequence[UnresolvedReviewItem], *, response_head: str | None
) -> str:
    """Reviewer context for carried evidence obligations and response passes."""
    evidence = _pending_evidence_obligations(items)
    if not evidence:
        return ""
    lines = ["", "Human-only exact-head evidence obligations (not code findings):"]
    for item in evidence:
        state = (
            f"frozen at head `{item.candidate_head_sha}`"
            if item.lifecycle == "evidence_frozen"
            else "deferred until every code finding and machine gate is clean"
        )
        lines.append(f"- [{item.item_id}] {_evidence_requester(item)}; {state}: {item.text}")
    lines.append(
        "These are machine-owned records. Disposition each one: `blocking` with a short "
        "note keeps a request that is still needed. For a native request you own, "
        "`resolved` with `evidence_requirement_ids` citing the surfaced signed input "
        "attests that it supplies adequate acceptance for this reviewed head. The input "
        "must explicitly name this head (an unambiguous 7-40 character commit reference); "
        "the final gate revalidates it live. Bare resolved votes remain notes unless the "
        "frozen response rule below applies. A review whose only open items are kept evidence "
        "requests uses `state: blocking` with empty `blocking_items` and is treated as "
        "approving the code. Never list missing human evidence in `blocking_items`."
    )
    if response_head:
        lines.append(
            f"This is an evidence-response re-review at frozen head `{response_head}` after "
            "new signed human input. If you requested an item, dispose it `resolved` only "
            "when the signed input supplies adequate evidence for exactly this head or "
            "withdraws the request; otherwise keep it `blocking` with a note. Other "
            "reviewers' dispositions on your item are notes only. Do not re-emit a request "
            "you just resolved. Report any code defect the evidence reveals in "
            "`blocking_items`."
        )
    if any(item.converted_row_id is not None for item in evidence):
        lines.append(
            "A converted-row obligation stands for an approved risk-matrix row whose evidence "
            "could not be tool-captured. Every listed owner still on the board must dispose it "
            "`resolved` at the frozen head for the row to be verified as operator-signed. Do "
            "not re-tag a converted row in `evidence_row_ids`; a new finding naming it is an "
            "ordinary code finding."
        )
    return "\n".join(lines) + "\n"


def _finalize_ordinary_recovery_checked(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    round_number: int,
    items: Sequence[UnresolvedReviewItem],
    current_head_sha: str | None,
    capability: OrdinaryRecoveryCapability,
    hold: Callable[[], bool] | None = None,
) -> bool:
    """Run ordinary recovery only after every unrelated obligation is clear.

    ``hold`` (#2063) is forwarded to the merge step, which runs it only after
    the authoritative recovery CI validation.
    """
    _ensure_finalization_ready(
        pr_number=pr_number,
        round_number=round_number,
        items=items,
        current_head_sha=current_head_sha,
        ignored_machine_kinds=frozenset({"github-pr-checks"}),
        config=config,
    )
    return _finalize_ordinary_recovery_merge(
        runner,
        config=config,
        pr_number=pr_number,
        capability=capability,
        hold=hold,
    )


def _mergeability_for_unreadable_protection(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    checks: PullRequestChecks | None,
) -> PullRequestMergeability | None:
    """Fetch GitHub's merge state only when classic protection returned 403."""
    if checks is None or checks.branch_protection_status != "forbidden":
        return None
    return get_pr_mergeability(runner, config=config, pr_number=pr_number)


def _ordinary_snapshot_nonauthority_reason(
    checks: PullRequestChecks | None,
    mergeability: PullRequestMergeability | None = None,
    *,
    head_sha: str | None = None,
    defer_unreadable_protection: bool = False,
) -> str:
    """Name the first unmet conjunct of ``_ordinary_checks_snapshot_is_authoritative``.

    Empty exactly when that predicate is True. Edit both functions together.
    """
    if checks is None:
        return "the check board is unavailable"
    if checks.state != "passing":
        return f"the aggregate state is {checks.state}"
    if checks.check_query_status != "ok":
        return f"the check query status is {checks.check_query_status}"
    if not (
        board_protection_is_reliable(checks, mergeability, head_sha=head_sha)
        or (defer_unreadable_protection and checks.branch_protection_status == "forbidden")
    ):
        merge_state = mergeability.merge_state_raw if mergeability is not None else None
        return (
            f"branch protection is not reliable for the head (protection status "
            f"{checks.branch_protection_status}, merge state {merge_state or 'unknown'})"
        )
    if checks.pending:
        return "checks are still pending: " + ", ".join(c.name for c in checks.pending)
    if checks.missing_required:
        return "required checks are missing: " + ", ".join(checks.missing_required)
    successful = [c for c in checks.passing if c.status.strip().lower() == "success"]
    if not successful:
        return "no check has a real success conclusion (only skipped or neutral)"
    required = set(checks.required_checks)
    success_names = {c.name for c in successful if c.name in required}
    if success_names != required:
        return "required checks without a success conclusion: " + ", ".join(
            sorted(required - success_names)
        )
    for check in checks.passing:
        if check.name in required and check.status.strip().lower() != "success":
            return (
                f"required check {check.name} has a non-success {check.kind} "
                f"observation ({check.status})"
            )
    return ""


def _ordinary_checks_snapshot_is_authoritative(
    checks: PullRequestChecks | None,
    mergeability: PullRequestMergeability | None = None,
    *,
    head_sha: str | None = None,
    defer_unreadable_protection: bool = False,
) -> bool:
    """Return whether a fresh ordinary-check snapshot can clear its ledger.

    ``get_pr_checks`` is queried against the current PR head immediately before
    this decision. Requiring both API surfaces and a known branch-protection
    result keeps a passing-looking partial, absent, or unavailable snapshot
    from becoming a final gate. An unreadable (403) classic protection is
    accepted only with GitHub's ``CLEAN`` merge state for ``head_sha``, unless
    ``defer_unreadable_protection`` says the caller checks ``CLEAN`` itself
    after readiness and before merging (a draft reports ``DRAFT``).

    Keep ``_ordinary_snapshot_nonauthority_reason`` in step with this predicate.
    """
    # ``PullRequestChecks.state`` deliberately treats neutral and skipped
    # conclusions as passing for ordinary status reporting.  That aggregate is
    # useful for display, but it is not evidence that a final gate actually
    # ran.  A clearing snapshot must contain a real success conclusion; when
    # branch protection names required checks, each of those checks must also
    # have that conclusion.
    successful_checks = tuple(
        check for check in (checks.passing if checks is not None else ())
        if check.status.strip().lower() == "success"
    )
    required_names = set(checks.required_checks) if checks is not None else set()
    required_success_names = {
        check.name for check in successful_checks if check.name in required_names
    }
    required_observations = (
        check for check in (checks.passing if checks is not None else ())
        if check.name in required_names
    )
    return bool(
        checks is not None
        and checks.state == "passing"
        and checks.check_query_status == "ok"
        and (
            board_protection_is_reliable(checks, mergeability, head_sha=head_sha)
            or (
                defer_unreadable_protection
                and checks.branch_protection_status == "forbidden"
            )
        )
        and not checks.pending
        and not checks.missing_required
        and successful_checks
        and required_success_names == required_names
        and all(
            check.status.strip().lower() == "success"
            for check in required_observations
        )
    )


def _managed_success_supersedes_ordinary_checks(
    items: Sequence[UnresolvedReviewItem],
    *,
    outcome: ManagedCiOutcome,
    current_head_sha: str | None,
    mergeability: PullRequestMergeability | None,
) -> tuple[str, str]:
    """Decide whether a correlated managed success retires carried ordinary checks (#1117).

    Returns ``(verdict, predicate)`` with verdict ``not_applicable``, ``cleared``
    or ``unqualified``. Only a ``github-pr-checks`` revalidation candidate at the
    qualified head is considered; the judgement is made from the full counted
    exact-head board and never from obligation text.
    """
    candidates = [
        item
        for item in items
        if item.obligation_kind == "github-pr-checks"
        and _machine_obligation_is_revalidation_candidate(item, current_head_sha=current_head_sha)
    ]
    if not candidates:
        return "not_applicable", ""
    checks = outcome.checks
    if checks is None or not current_head_sha or outcome.head_sha != current_head_sha:
        return "unqualified", "the qualified exact-head check board is unavailable or not for the current head"
    if checks.check_query_status != "ok" or checks.check_query_errors:
        errors = "; ".join(checks.check_query_errors) or checks.check_query_status
        return "unqualified", f"the exact-head check board had query errors ({errors})"
    if not checks.listing_complete:
        return "unqualified", "the exact-head check listing is incomplete (total_count mismatch or unparsed entries)"
    final = [check for check in (*checks.passing, *checks.pending, *checks.failing) if check.name == FINAL_CONTEXT]
    if not any(check.status.strip().lower() == "success" for check in final):
        return "unqualified", f"`{FINAL_CONTEXT}` has no success observation"
    if checks.failing or checks.pending or checks.missing_required:
        names = [
            check.name for check in (*checks.failing, *checks.pending)
        ] + list(checks.missing_required)
        return "unqualified", f"checks are failing, pending or missing at the qualified head: {', '.join(names)}"
    required = set(checks.required_checks)
    for check in checks.shadowed:
        state = _classify_check_status(check.status)
        if state in {"failing", "pending"}:
            return "unqualified", f"a same-name observation of `{check.name}` is {check.status.lower()}"
        if check.name in required and check.status.strip().lower() != "success":
            return "unqualified", (
                f"required check `{check.name}` has a same-name observation that is {check.status.lower()}"
            )
    if not _ordinary_checks_snapshot_is_authoritative(checks, mergeability, head_sha=current_head_sha):
        if protection_awaits_readiness(checks, mergeability, head_sha=current_head_sha):
            return "unqualified", (
                f"branch protection is unreadable (HTTP 403) and GitHub reports DRAFT for draft PR at "
                f"{current_head_sha}, so required contexts cannot be verified before readiness; grant the "
                "token read access to branch protection (administration: read), then resume. Do not mark "
                "the PR ready manually: a ready PR that still carries the managed label is a mixed "
                "lifecycle that managed resume refuses"
            )
        if checks.branch_protection_status == "forbidden":
            state = mergeability.merge_state_raw if mergeability is not None else None
            return "unqualified", (
                "branch protection is unreadable (HTTP 403) and GitHub's merge state is "
                f"{state or 'unavailable'} rather than CLEAN for {current_head_sha}"
            )
        for observed in checks.passing:
            if observed.name in required and observed.status.strip().lower() != "success":
                return "unqualified", (
                    f"required check `{observed.name}` is {observed.status.lower()} rather than a "
                    "real success"
                )
        for name in sorted(required):
            if not any(
                observed.name == name and observed.status.strip().lower() == "success"
                for observed in checks.passing
            ):
                return "unqualified", f"required check `{name}` has no real success at the qualified head"
        return "unqualified", "the exact-head board is not an authoritative success-only snapshot"
    return "cleared", ""


def _persist_qualification_checkpoint(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    round_number: int,
    head_sha: str | None,
    unresolved_items: Sequence[UnresolvedReviewItem],
    checkpoint: QualificationCheckpoint | None,
    message: str,
) -> None:
    """Write a resumable round-metadata checkpoint before risky continuation."""
    if checkpoint is None:
        return
    post_pr_comment(
        runner,
        config=config,
        pr_number=pr_number,
        body=_attach_round_metadata(
            message,
            PostedRoundMetadata(
                flow="pr",
                role="summary",
                agent="Orchestrator",
                seat_binding=reviewer_seat_binding(config),
                round_number=round_number,
                subject=str(head_sha or "unknown"),
                prior_items=tuple(unresolved_items),
                state="blocking",
                phase="qualification-checkpoint",
                qualification_checkpoint=checkpoint,
                **_architecture_metadata_fields(config),
            ),
        ),
    )


def _resume_pr_round_admitted(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    comments: Sequence[object],
    head_sha: str | None,
    configured_reviewers: Sequence[AgentName],
    reconciliation_mode: str = "aggregate",
) -> ResumedReviewRound | None:
    """Resume a PR round, admitting recovery records only from the authenticated actor.

    Candidate anchors and sidecars require complete REST provenance before
    transport parsing, even in dry-run; an incomplete read stops before agents.
    """
    from .pr_round_ingestion import admit_pr_comments
    comments, trusted_actor = admit_pr_comments(runner, config, pr_number=pr_number, comments=comments)
    return _resume_pr_round(
        comments,
        head_sha=head_sha,
        configured_reviewers=configured_reviewers,
        reconciliation_mode=reconciliation_mode,
        trusted_actor=trusted_actor,
    )


def _cached_trusted_actor(runner: Runner) -> tuple[str, int] | None:
    cached = getattr(runner, "_agent_loop_authenticated_actor", None)
    if isinstance(cached, tuple) and len(cached) == 2:
        return cached
    return None


def _visibility_snapshot(
    *,
    fresh_records: Sequence[PostedRoundRecord] | None,
    base_records: Sequence[PostedRoundRecord],
    base_length: int,
    checkpoint: PostedRoundMetadata | None,
    own_conversion: PostedRoundMetadata | None = None,
) -> tuple[tuple[PostedRoundRecord, ...], bool]:
    """History as visible once this invocation's own scheduler checkpoint is posted (#1156).

    Prefers the refreshed history when it holds the checkpoint; otherwise the
    pre-post history plus a synthetic record for it, never the stale evidence
    alone.  Returns the records and whether the checkpoint is present.

    ``own_conversion`` is a conversion record this invocation itself posted
    and the base history lacks (#1664).  When the refreshed history is
    unreadable it is added as a synthetic record before the checkpoint, so
    the fallback keeps the conversion's visibility boundary.  Only a record
    this process wrote may be passed; nothing read from history is ever
    synthesized.
    """
    if checkpoint is None:
        return tuple(base_records), False
    base_top = max((record.index for record in base_records), default=-1)
    if fresh_records is None:
        history: tuple[PostedRoundRecord, ...] = tuple(base_records)
    else:
        history = tuple(fresh_records)
        if any(
            record.index > base_top
            and record.metadata.flow == checkpoint.flow
            and record.metadata.role == "summary"
            and record.metadata.phase == "scheduler-prelaunch"
            and record.metadata.round_number == checkpoint.round_number
            and record.metadata.subject == checkpoint.subject
            for record in history
        ):
            return history, True
    # The refreshed history (when readable) keeps every publication it
    # exposed; only the checkpoint this invocation just posted is added.
    top = max((record.index for record in history), default=-1)
    next_index = max(base_length, base_top + 1, top + 1)
    added: list[PostedRoundRecord] = []
    if own_conversion is not None and fresh_records is None:
        added.append(PostedRoundRecord(index=next_index, metadata=own_conversion, body=""))
        next_index += 1
    added.append(PostedRoundRecord(index=next_index, metadata=checkpoint, body=""))
    return (*history, *added), True


def _latest_pr_reviewer_records(
    records: Sequence[PostedRoundRecord],
    configured_reviewers: Sequence[AgentName],
) -> dict[str, PostedRoundRecord]:
    """Return the latest persisted review for every configured reviewer.

    This intentionally searches all candidate subjects.  The exact-head
    approval helper cannot be used here because a stale-head record is the
    evidence needed to decide whether a returning reviewer needs a fresh
    context and session.
    """
    configured_names = {agent_display_name(reviewer) for reviewer in configured_reviewers}
    latest: dict[str, PostedRoundRecord] = {}
    for record in reversed(records):
        if not is_complete_code_review(record.metadata) or record.metadata.agent not in configured_names:
            continue
        latest.setdefault(record.metadata.agent, record)
    return latest


def _reviewer_needs_fresh_context(
    reviewer: AgentName,
    *,
    selective_policy: bool,
    current_head_sha: str,
    current_round: int,
    latest_reviewer_records: Mapping[str, PostedRoundRecord],
) -> bool:
    """Identify a reviewer that must receive a new full-context turn.

    A reviewer with no persisted review, a review of an older head, or a
    review that missed an intervening round cannot safely reuse a compact
    session.  In particular, the lookup must not be limited to exact-head
    approvals: those records intentionally exclude the stale record we need
    to inspect.
    """
    if not selective_policy:
        return False
    record = latest_reviewer_records.get(agent_display_name(reviewer))
    if record is None:
        return True
    return (
        record.metadata.subject != current_head_sha
        or record.metadata.round_number < current_round - 1
    )


def _reviewer_diff_summary(
    runner: Runner,
    *,
    checkout: Path,
    last_reviewed_sha: str | None,
    current_head_sha: str,
) -> str:
    """Render a bounded, orchestrator-observed diff summary for a returner."""
    if not last_reviewed_sha:
        return "No prior reviewer SHA was recorded; inspect the complete base-to-head diff."
    if last_reviewed_sha == current_head_sha:
        return "The last reviewed SHA is the current head; inspect the complete base-to-head diff for any missed context."
    try:
        result = runner.run(
            ["git", "diff", "--name-status", "--find-renames", "--find-copies", last_reviewed_sha, current_head_sha],
            cwd=checkout,
            check=False,
        )
        if result.returncode != 0:
            return (
                f"The diff from {last_reviewed_sha} to {current_head_sha} was unavailable; "
                "inspect the complete base-to-head diff independently."
            )
        paths = tuple(line.strip() for line in result.stdout.splitlines() if line.strip())
        if not paths:
            return (
                f"The diff from {last_reviewed_sha} to {current_head_sha} had no name-status output; "
                "inspect the complete base-to-head diff independently."
            )
        displayed = paths[:32]
        suffix = "; ..." if len(paths) > len(displayed) else ""
        return (
            f"Observed diff from {last_reviewed_sha} to {current_head_sha}: "
            + "; ".join(displayed)
            + suffix
            + ". Inspect the complete base-to-head diff independently."
        )
    except (OSError, AttributeError, TypeError):
        return (
            f"The diff from {last_reviewed_sha} to {current_head_sha} could not be observed; "
            "inspect the complete base-to-head diff independently."
        )


def _reviewer_history_is_reconstructible(
    runner: Runner,
    *,
    checkout: Path,
    record: PostedRoundRecord | None,
    current_head_sha: str,
) -> bool:
    """Check that a returning reviewer's own history can be reconstructed.

    A reviewer may legitimately miss several narrow coder rounds. Their older
    reviewed SHA is still sufficient when Git can observe that SHA as an
    ancestor and can produce the complete span diff. This check is intentionally
    independent of the scheduler's previous transition SHA: trusting that SHA
    here would turn normal selective pauses into alternating full-board rounds.
    """
    if record is None:
        return False
    last_sha = record.metadata.subject
    if not last_sha or last_sha == current_head_sha:
        return bool(last_sha)
    try:
        ancestry = runner.run(
            ["git", "merge-base", "--is-ancestor", last_sha, current_head_sha],
            cwd=checkout,
            check=False,
        )
        if ancestry.returncode != 0:
            return False
        diff = runner.run(
            [
                "git", "diff", "--name-status", "--find-renames", "--find-copies",
                last_sha, current_head_sha,
            ],
            cwd=checkout,
            check=False,
        )
        return diff.returncode == 0
    except (OSError, AttributeError, TypeError):
        return False


def _returning_reviewer_context(
    runner: Runner,
    *,
    reviewer: AgentName,
    checkout: Path,
    current_head_sha: str,
    current_round: int,
    latest_reviewer_records: Mapping[str, PostedRoundRecord],
) -> str:
    record = latest_reviewer_records.get(agent_display_name(reviewer))
    last_sha = record.metadata.subject if record is not None else None
    if record is None:
        history = "No prior review record is available for this reviewer."
    else:
        missed_rounds = max(0, current_round - record.metadata.round_number - 1)
        history = (
            f"Last reviewed SHA: {record.metadata.subject}; "
            f"last attended round: {record.metadata.round_number}."
            + (
                f" Missed {missed_rounds} intervening review round(s); reconstruct context from the current history."
                if missed_rounds else ""
            )
        )
    return (
        "\nReturning reviewer handoff context (orchestrator-derived):\n"
        f"{history}\n"
        + _reviewer_diff_summary(
            runner,
            checkout=checkout,
            last_reviewed_sha=last_sha,
            current_head_sha=current_head_sha,
        )
        + "\nYour review must inspect the complete current base-to-head diff; the coder's summary is not a substitute.\n"
    )


def _all_pending_resolution_owners_unavailable(
    item: UnresolvedReviewItem,
    unavailable_names: set[str],
) -> bool:
    """Return true only when a non-empty pending owner set is unavailable."""
    owners = item.resolution_owners or (item.reviewer,)
    states = dict(item.owner_states or ((owner, "pending") for owner in owners))
    pending = [owner for owner in owners if states.get(owner) != "cleared"]
    return bool(pending) and all(owner in unavailable_names for owner in pending)


def _observe_pr_transition(
    runner: Runner,
    *,
    checkout: Path,
    previous_sha: str | None,
    current_sha: str | None,
    scopes: Sequence[str],
    broad_rules: Sequence[str],
    obligations: Sequence[ReviewObligation] = (),
) -> TransitionClassification:
    """Collect repository-observed ancestry and exact diff facts."""
    if not previous_sha or not current_sha or previous_sha == current_sha:
        return TransitionClassification("broad", "missing or unchanged review SHA")
    try:
        ancestry = runner.run(
            ["git", "merge-base", "--is-ancestor", previous_sha, current_sha],
            cwd=checkout,
            check=False,
        )
        if ancestry.returncode != 0:
            return TransitionClassification("broad", "candidate history is not an available ancestor")
        names = runner.run(
            [
                "git", "diff", "--name-status", "-z", "--find-renames", "--find-copies",
                previous_sha, current_sha,
            ],
            cwd=checkout,
            check=False,
        )
        if names.returncode != 0:
            return TransitionClassification("broad", "complete exact Git diff was unavailable")
        raw = names.stdout
        if not raw:
            return TransitionClassification("broad", "transition contained no observable diff")
        tokens = raw.split("\0")
        changes: list[GitChange] = []
        index = 0
        while index < len(tokens):
            status = tokens[index]
            index += 1
            if not status:
                continue
            code = status[:1].upper()
            if code in {"R", "C"}:
                # NUL-formatted rename/copy entries carry old and new paths.
                if index + 1 >= len(tokens):
                    return TransitionClassification("broad", "diff contained an incomplete rename/copy record")
                old_path, new_path = tokens[index], tokens[index + 1]
                index += 2
                changes.append(GitChange(old_path, status=status))
                changes.append(GitChange(new_path, status=status))
            else:
                if index >= len(tokens):
                    return TransitionClassification("broad", "diff contained an incomplete name-status record")
                changes.append(GitChange(tokens[index], status=status))
                index += 1
        # A binary check is separate from name-status because a binary file can
        # otherwise look exactly like an ordinary modification.
        numstat = runner.run(
            ["git", "diff", "--numstat", previous_sha, current_sha],
            cwd=checkout,
            check=False,
        )
        if numstat.returncode != 0:
            return TransitionClassification("broad", "binary/text diff classification was unavailable")
        binary_paths = {
            line.rsplit("\t", 1)[-1]
            for line in numstat.stdout.splitlines()
            if line.startswith("-\t-\t")
        }
        mode = runner.run(
            ["git", "diff", "--summary", previous_sha, current_sha],
            cwd=checkout,
            check=False,
        )
        if mode.returncode != 0:
            return TransitionClassification("broad", "diff mode-change classification was unavailable")
        added_paths = {
            change.path
            for change in changes
            if change.status[:1].upper() == "A"
        }
        unsafe_summary = False
        for summary_line in mode.stdout.splitlines():
            lowered = summary_line.lower()
            create_marker = "create mode 100644 "
            create_index = lowered.find(create_marker)
            if create_index >= 0:
                # Git reports the mode of an ordinary newly-added text file in
                # the summary.  The name-status record is authoritative for
                # distinguishing that safe A entry from an executable,
                # symlink, or other mode/type change.
                created_path = summary_line[create_index + len(create_marker):].strip()
                if created_path in added_paths:
                    continue
            if any(
                token in lowered
                for token in ("mode change", "create mode", "delete mode", "submodule", "rename", "copy")
            ):
                unsafe_summary = True
                break
        if binary_paths or unsafe_summary:
            return TransitionClassification("broad", "diff contained binary or mode changes")
        return classify_transition(
            previous_sha,
            current_sha,
            changes,
            scopes=scopes,
            broad_rules=broad_rules,
            obligations=obligations,
        )
    except (OSError, AttributeError, TypeError):
        return TransitionClassification("broad", "repository history or diff observation failed")


def _scheduler_contract_from_metadata(
    metadata: PostedRoundMetadata,
) -> ReviewSchedulingContract | None:
    if metadata.scheduler_contract is None:
        return None
    from .review_scheduling import ReviewSchedulingContract as _Contract

    return _Contract.from_mapping(metadata.scheduler_contract)


def _pr_contract_drift_error(
    persisted: ReviewSchedulingContract,
    detail: str,
    *,
    pr_number: int,
    configured: ReviewSchedulingContract | None,
    start_round_number: Callable[[], int | None],
    during: str = "resume",
    amendments_recognized: bool = False,
) -> AgentLoopError:
    """The fail-closed PR contract-drift error, with the amendment route (#943)."""
    return AgentLoopError(
        f"PR review scheduler contract changed during {during}; "
        + ("no qualification or merge is permitted; " if during == "qualification" else "")
        + "required reviewers, policy, and broad-path rules must remain immutable. PR "
        f"#{pr_number} carries a scheduler contract for policy {persisted.policy} with "
        f"primary {persisted.primary_reviewer or '(none)'} and reviewer board "
        f"{', '.join(persisted.required_reviewers)} ({detail})."
        + (
            ""
            if during == "qualification"
            else _stale_amendment_repost_clause(detail, start_round_number, pr_flow=True)
            + _board_amendment_route_clause(
                flow="pr",
                issue_number=None,
                pr_number=pr_number,
                persisted=persisted,
                configured=configured,
                start_round_number=start_round_number,
                amendments_recognized=amendments_recognized,
            )
        )
    )


REDUCED_BOARD_COMPLETION_HEADING = "Review completed on a reduced reviewer board."


def _post_reduced_board_completion_note(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    digest: str,
    note: str,
) -> None:
    """Post one plain completion note per amendment digest (no round metadata)."""
    try:
        comments = get_pr_review_context(runner, config=config, pr_number=pr_number).comments
    except PrRoundHistoryError:
        raise
    except AgentLoopError:
        comments = ()
    if any(
        REDUCED_BOARD_COMPLETION_HEADING in (getattr(comment, "body", "") or "")
        and digest in (getattr(comment, "body", "") or "")
        for comment in comments
    ):
        return
    post_pr_comment(
        runner,
        config=config,
        pr_number=pr_number,
        body=(
            f"{REDUCED_BOARD_COMPLETION_HEADING}\n\n- {note}\n"
            f"- Signed amendment digest: `{digest}`\n\n-- Orchestrator"
        ),
    )


def _pr_reviewer_acquisition_contract(config: AgentLoopConfig) -> dict[str, tuple[object, ...]]:
    """The configured reviewers' acquisition identities, as the PR loop computes them."""
    from .config import resolve_invocation
    from .reviewer_seats import SeatAgent, seat_backend

    contract: dict[str, tuple[object, ...]] = {}
    for reviewer in reviewers(config):
        invocation = resolve_invocation(config, provider=reviewer, role="reviewer")
        contract[agent_display_name(reviewer)] = (
            reviewer.model_chain if isinstance(reviewer, SeatAgent) else invocation.configured_model,
            invocation.resolved_effort,
            seat_backend(reviewer),
        )
    return contract


def _pr_panel_qualification(
    comments: Sequence[object], config: AgentLoopConfig | None
) -> Callable[[PostedRoundRecord], bool]:
    """The staged-policy panel-qualification test the PR loop applies to resumed reviews.

    Mirrors ``_pr_record_is_panel_qualified`` over the comment-ordered panel
    evidence.  Without a config, under recorded board-change links (whose
    primary epoch this check does not model) or when the history cannot be
    derived, nothing counts as qualified (#1981).
    """
    from .board_change import comments_bear_board_change_links
    from .panel_evidence import _derive_pr_panel_evidence, _pr_record_is_panel_qualified
    from .review_scheduling import policy_capabilities
    from .round_state import drop_inert_post_reconciliation_checkpoints

    if config is None:
        return lambda _record: False
    try:
        if not policy_capabilities(config.pr_review_policy).requires_primary:
            return lambda _record: True
        if comments_bear_board_change_links(comments):
            return lambda _record: False
        primary = (
            agent_display_name(config.primary_reviewer)
            if config.primary_reviewer is not None else None
        )
        evidence = _derive_pr_panel_evidence(
            drop_inert_post_reconciliation_checkpoints(
                _extract_round_metadata_records(comments, flow="pr")
            ),
            primary_reviewer=primary,
            required_reviewers=tuple(agent_display_name(agent) for agent in reviewers(config)),
        )
    except Exception:  # noqa: BLE001 - unverifiable counts as unqualified
        return lambda _record: False
    return lambda record: _pr_record_is_panel_qualified(
        record, evidence, primary_reviewer=primary,
        operator_force_full=bool(config.pr_review_force_full),
    )


def _pr_open_round_facts(
    comments: Sequence[object],
    *,
    head_sha: str | None,
    round_number: int,
    resumed: ResumedReviewRound | None,
    candidates: Sequence[str],
    config: AgentLoopConfig | None = None,
    human_requirements: Sequence[object] = (),
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(published peers, seats needing a fresh turn)`` of the re-entered round (#1981).

    A reconciled round has neither: its re-entry settles it and opens the next
    round.  Otherwise the peers are the reviewers with a published verdict in
    the round after any head-review, conversion or acknowledgement boundary.
    Every check below is conservative: when reuse or carry cannot be
    established here, the seat counts as needing a fresh turn, so an unsafe
    round is never offered.

    A candidate needs no fresh turn when either holds:

    - **Verified reuse.** Its record is in the resumed round's completed
      reviews, was published after the round's recorded scheduler decision
      selected it, and passes the PR loop's resume checks: a resumable
      review, the current signed requirements, the configured acquisition
      identity and seat binding.  A record bound to an approved plan cannot
      be checked against the current plan here, so it is never counted.
    - **Verified carry.** The recorded decision did not select it, nothing
      forces a full board (no recorded or operator force-full), it already
      approved this exact head in an earlier round with a record passing the
      same checks, and it owns no pending finding.  A panel seat the round
      never selected is then not missing from it.
    """
    from .capture_dispatch import is_resumable_capture_review
    from .response_validation import _resumed_pr_reviewer_matches_requirements
    from .round_state import _is_acknowledgement_failure_boundary

    same_round = resumed is not None and resumed.round_number == round_number
    if same_round and resumed.reconciled:
        return (), ()
    head_records = [
        record
        for record in _extract_round_metadata_records(comments, flow="pr")
        if record.metadata.subject == head_sha
    ]
    records = [r for r in head_records if r.metadata.round_number == round_number]
    boundary = max(
        (
            record.index
            for record in records
            if record.metadata.phase == HEAD_REVIEW_RECOVERY_PHASE
            or (
                record.metadata.phase == EVIDENCE_CONVERSION_PHASE
                and record.metadata.evidence_conversion is not None
            )
            or _is_acknowledgement_failure_boundary(record.metadata)
        ),
        default=-1,
    )
    peers = tuple(sorted({
        record.metadata.agent
        for record in records
        if record.index > boundary and is_complete_code_review(record.metadata)
    }))
    if not peers:
        return (), ()
    acquisition = _pr_reviewer_acquisition_contract(config) if config is not None else None
    binding = reviewer_seat_binding(config) if config is not None else None
    panel_qualified = _pr_panel_qualification(comments, config)

    def verified(record: PostedRoundRecord) -> bool:
        metadata = record.metadata
        if acquisition is None or metadata.approved_plan_hash is not None:
            return False
        try:
            return bool(
                is_resumable_capture_review(metadata)
                and _resumed_pr_reviewer_matches_requirements(
                    record, tuple(human_requirements), None,
                    reviewer_acquisition_contract=acquisition,
                )
                and (binding is None or metadata.seat_binding == binding)
                and panel_qualified(record)
            )
        except Exception:  # noqa: BLE001 - unverifiable counts as not reusable
            return False

    decision_record = next(
        (
            record
            for record in reversed(records)
            if record.metadata.phase == "scheduler-prelaunch"
            and record.metadata.scheduler_metadata_status == "valid"
            and record.metadata.scheduler_selected_reviewers
        ),
        None,
    )
    selected = (
        set(decision_record.metadata.scheduler_selected_reviewers)
        if decision_record is not None else set()
    )
    reused = {
        record.metadata.agent
        for record in (resumed.completed_reviews if same_round else ())
        if decision_record is not None
        and record.index > max(boundary, decision_record.index)
        and record.metadata.agent in selected
        and verified(record)
    }
    forced = (
        decision_record is None
        or bool(decision_record.metadata.scheduler_force_full)
        or bool(config is not None and config.pr_review_force_full)
    )

    def owns_pending_finding(name: str) -> bool:
        for item in (resumed.prior_items if resumed is not None else ()):
            if item.status not in {"blocking", "same-pr"}:
                continue
            owners = tuple(item.resolution_owners or (item.reviewer,))
            states = dict(item.owner_states or ())
            if name in owners and states.get(name, "pending") == "pending":
                return True
        return False

    # Carry eligibility comes from the PR loop's own carried-approval reader
    # (latest complete review per seat, verdict, acquisition identity, signed
    # requirements and architecture contract), then the same resume checks as
    # reuse.  Any failure to compute it carries nothing.
    try:
        from .code_approval import _latest_pr_approved_reviews_for_head

        carry_approvals = (
            _latest_pr_approved_reviews_for_head(
                comments,
                head_sha=head_sha,
                configured_reviewers=reviewers(config),
                human_requirements=tuple(human_requirements),
                reviewer_acquisition_contract=acquisition,
                require_architecture_contract=bool(
                    getattr(config, "architecture_context_enabled", True)
                ),
            )
            if config is not None and acquisition is not None else {}
        )
    except Exception:  # noqa: BLE001 - unverifiable carries nothing
        carry_approvals = {}

    def carried(name: str) -> bool:
        if forced or name in selected or owns_pending_finding(name):
            return False
        record = carry_approvals.get(name)
        return bool(
            record is not None
            and record.metadata.round_number < round_number
            and not record.metadata.new_items
            and verified(record)
        )

    fresh = tuple(name for name in candidates if name not in reused and not carried(name))
    return peers, fresh


def _pr_amendment_comments(
    pr_context: PullRequestReviewContext,
    *,
    runner: Runner | None,
    config: AgentLoopConfig | None,
) -> Sequence[object]:
    """The one record set every PR amendment emitter evaluates (#1986).

    With a runner and config this is the authenticated ``admit_pr_comments``
    output the resume reader uses (idempotent on an already-admitted context);
    without them it is the context's comments, as the no-runner resume reads.
    An admission error propagates: callers decide whether it is fatal.
    """
    if runner is None or config is None:
        return pr_context.comments
    from .pr_round_ingestion import admit_pr_comments

    comments, _actor = admit_pr_comments(
        runner, config, pr_number=pr_context.metadata.number, comments=pr_context.comments
    )
    return comments


def _pr_amendment_start_round(
    pr_context: PullRequestReviewContext,
    configured_reviewers: Sequence[AgentName],
    scheduler_capabilities: object,
    *,
    runner: Runner | None = None,
    config: AgentLoopConfig | None = None,
) -> int:
    """The round a PR resume re-enters, for amendment templates only (#1981).

    Uses the admitted reader the real resume and the board-entry
    ``resume_round`` use, with no silent round-1 fallback: a reader error
    propagates, and an unexplained no-resume result while reviewer verdicts or
    a reconciliation exist on the head raises.  The result carries the
    re-entered round's open-round facts; every PR emitter judges it against
    its own removal set through ``pr_amendment_template_round``.
    """
    from .board_change import board_reentry_round, comments_bear_board_change_links
    from .panel_evidence import PrAmendmentRound

    head_sha = pr_context.metadata.head_sha
    reconciliation_mode = (
        "owner-scoped"
        if getattr(scheduler_capabilities, "owner_scoped_reconciliation", False)
        else "aggregate"
    )
    # The scans below read the same authenticated admission the resume reader
    # uses, through the helper the activation template shares (#1986).
    comments = _pr_amendment_comments(pr_context, runner=runner, config=config)
    if runner is not None and config is not None:
        resumed = _resume_pr_round_admitted(
            runner,
            config=config,
            pr_number=pr_context.metadata.number,
            comments=comments,
            head_sha=head_sha,
            configured_reviewers=configured_reviewers,
            reconciliation_mode=reconciliation_mode,
        )
    else:
        resumed = _resume_pr_round(
            pr_context.comments,
            head_sha=head_sha,
            configured_reviewers=configured_reviewers,
            reconciliation_mode=reconciliation_mode,
            trusted_actor=None,
        )
    if resumed is None and not comments_bear_board_change_links(comments):
        # Checkpoint-only first-round startup, or no current-head records:
        # round 1, as the real resume.  Anything else is unexplained.
        unexplained = [
            record
            for record in _extract_round_metadata_records(comments, flow="pr")
            if record.metadata.subject == head_sha
            and (
                is_complete_code_review(record.metadata)
                or (
                    record.metadata.role == "summary"
                    and record.metadata.phase == "reconciliation"
                )
            )
        ]
        if unexplained:
            raise AgentLoopError(
                "the PR resume found no round to re-enter although reviewer verdicts or a "
                "reconciliation exist on the current head"
            )
    round_number = board_reentry_round(
        comments, resumed.round_number if resumed is not None else None,
        signed_amendment=True,
    )
    peers, fresh = _pr_open_round_facts(
        comments,
        head_sha=head_sha,
        round_number=round_number,
        resumed=resumed,
        candidates=tuple(agent_display_name(agent) for agent in configured_reviewers),
        config=config,
        human_requirements=getattr(pr_context, "human_requirements", ()),
    )
    return PrAmendmentRound(round_number, peers=peers, fresh=fresh)


def _pr_amendment_activation_template(
    amendment: object,
    round_number: int,
    *,
    lineage: object,
    pr_number: int,
    resumed: ResumedReviewRound | None,
    pr_context: PullRequestReviewContext,
    config: AgentLoopConfig | None = None,
    runner: Runner | None = None,
) -> str | None:
    """Replacement template for a stale PR amendment, or None when unsafe (#1981).

    The open-round facts come from the same admitted record set
    ``_pr_amendment_start_round`` reads (#1986); an admission failure yields no
    template, never facts from unadmitted records.
    """
    persisted = getattr(lineage, "contract_before")(amendment)
    removed = tuple(getattr(amendment, "removed_reviewers", ()))
    restored = tuple(getattr(amendment, "restored_reviewers", ()))
    remaining = tuple(
        name for name in getattr(persisted, "required_reviewers") if name not in removed
    ) + tuple(name for name in restored if name not in getattr(persisted, "required_reviewers"))
    try:
        comments = _pr_amendment_comments(pr_context, runner=runner, config=config)
        peers, fresh = _pr_open_round_facts(
            comments,
            head_sha=pr_context.metadata.head_sha,
            round_number=round_number,
            resumed=resumed,
            candidates=remaining,
            config=config,
            human_requirements=getattr(pr_context, "human_requirements", ()),
        )
    except Exception:  # noqa: BLE001 - advisory text only; the stop stays authoritative
        return None
    from .panel_evidence import PrAmendmentRound

    # The same peer-aware predicate every other PR emitter uses (#1981).
    if PrAmendmentRound(round_number, peers=peers, fresh=fresh).blocked_seats():
        return None
    return _board_amendment_template(
        flow="pr",
        issue_number=None,
        pr_number=pr_number,
        persisted=persisted,
        removed=removed,
        restored=restored,
        start_round_number=round_number,
    )


def _is_completed_full_board_scheduler_record(
    record: PostedRoundRecord,
    *,
    scheduler_contract: ReviewSchedulingContract,
) -> bool:
    """Return whether ``record`` is a completed conservative recovery point.

    Invalid scheduler metadata must force the next scheduling decision to the
    full board.  Once that decision has completed, however, the invalid record
    is historical state and must not permanently veto qualification on every
    resume.  The reconciliation checkpoint is the durable completion marker;
    a prelaunch checkpoint or an individual reviewer record is not sufficient.
    """
    metadata = record.metadata
    if (
        metadata.scheduler_metadata_status != "valid"
        or metadata.role != "summary"
        or metadata.phase != "reconciliation"
        or metadata.scheduler_current_sha != metadata.subject
        or set(metadata.scheduler_selected_reviewers)
        != set(scheduler_contract.required_reviewers)
        or metadata.scheduler_paused_reviewers
    ):
        return False
    try:
        return _scheduler_contract_from_metadata(metadata) == scheduler_contract
    except AgentLoopError:
        return False


def _managed_binding_retired_plan_hashes(
    handoff: AuthenticatedIssueCreatedHandoff | None,
) -> frozenset[str]:
    """Plans a verified signed rebind retired for this managed handoff (#993)."""
    return handoff.retired_plan_hashes if handoff is not None else frozenset()


def _managed_binding_protection_mode(
    handoff: AuthenticatedIssueCreatedHandoff | None,
) -> str | None:
    """Return ``strict`` only for a handoff that publishes no PR-side record.

    Authorization records are skipped exactly when the authenticated handoff
    carries no override nonce; any other handoff must bind through them.
    """
    if handoff is not None and handoff.protection_mode == "strict" and handoff.override_nonce is None:
        return "strict"
    return None


_PR_AMENDMENT_PLAN_BOARD_HINT = (
    " Rerun with the original reviewer board configured; the signed PR amendment still "
    "removes the reviewer from PR review."
)


def _pr_amendment_plan_board_hint(
    pr_comments: Sequence[object],
    *,
    pr_number: int,
    supplied_reviewers: Sequence[AgentName],
) -> str:
    """Rerun hint when a PR-only amendment explains a reduced supplied board (#1133)."""
    try:
        amendments = collect_reviewer_board_amendments(
            pr_comments, flow="pr", pr_number=pr_number
        )
    except AgentLoopError:
        return ""
    supplied = {agent_display_name(reviewer) for reviewer in supplied_reviewers}
    for amendment in amendments:
        original = set(amendment.original_required_reviewers)
        if any(name not in supplied for name in amendment.removed_reviewers) and supplied <= original:
            return _PR_AMENDMENT_PLAN_BOARD_HINT
    return ""


def _verify_strict_managed_plan_binding(
    *,
    config: AgentLoopConfig,
    pr_number: int,
    issue_context: IssueContext,
    metadata: PullRequestMetadata,
    expected_plan_hash: str,
    pr_comments: Sequence[object] = (),
    runner: Runner | None = None,
) -> None:
    """Bind a strict-protection managed PR to the issue's canonical plan.

    A strictly protected base never publishes a PR-side authorization record,
    and managed recovery never synthesizes the issue-side handoff.  The durable
    binding is therefore the one the managed resume itself used: the reserved
    managed branch for this issue and the issue's canonical, completely
    approved plan, whose hash must still be the plan the reviewers were bound
    to.  GitHub's exact-head protection independently gates the merge.
    """

    def fail(reason: str) -> AgentLoopError:
        return AgentLoopError(
            "Approved-plan/handoff identity changed or disappeared during PR qualification; "
            f"the strict managed-CI binding does not tie PR #{pr_number} to approved plan "
            f"{expected_plan_hash} ({reason}). Stale approvals cannot be used for this head."
            + _pr_amendment_plan_board_hint(
                pr_comments, pr_number=pr_number, supplied_reviewers=reviewers(config)
            )
        )

    if metadata.head_branch != f"agent-loop/managed-{issue_context.number}" or not metadata.head_sha:
        raise fail(f"the PR is not the reserved managed branch for issue #{issue_context.number}")
    # The approving plan board comes from the issue's own history, never the
    # PR board (#1373).  Without plan records there is nothing to derive.
    from .plan_board_state import admitted_issue_comments
    from .plan_verification import plan_verification_inputs

    try:
        # The plan's own lineage, admitted on the same fresh fetch (#1377).
        issue_comments, trusted_actor = admitted_issue_comments(
            runner, config=config, issue_number=issue_context.number,
            comments=issue_context.comments,
        )
        plan_config, plan_comments = plan_verification_inputs(
            config, issue_comments, issue_number=issue_context.number,
            trusted_actor=trusted_actor,
        )
    except AgentLoopError as exc:
        reraise_human_decision(exc, "Found while verifying the approving plan board for qualification.")
        raise fail(f"the approving plan board cannot be verified: {exc}") from exc
    resumed_plan = _resume_plan_round(
        plan_comments,
        configured_reviewers=reviewers(plan_config),
    )
    if resumed_plan is None:
        raise fail("the issue carries no canonical approved plan")
    plan_text, plan_round = resumed_plan
    _require_complete_canonical_plan_approval(
        plan_comments,
        config=plan_config,
        plan_text=plan_text,
        plan_round=plan_round,
        human_requirements=issue_context.human_requirements,
        error_message=str(fail("the canonical plan is not completely approved")),
    )
    from .plan_verification import require_recoverable_plan_approval

    try:
        require_recoverable_plan_approval(
            runner, config=config, issue_context=issue_context, comments=issue_comments,
            trusted_actor=trusted_actor, error_message="the canonical plan is not completely approved",
        )
    except AgentLoopError as exc:
        reraise_human_decision(exc, "Found while verifying the canonical plan approval for qualification.")
        raise fail(str(exc)) from exc
    if approved_plan_hash(plan_text) != expected_plan_hash:
        raise fail("the issue's canonical approved plan changed")


def _fresh_pr_qualification_snapshot(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    issue_context: IssueContext | None,
    parent_issue_context: IssueContext | None,
    approved_plan_context: ApprovedPlanContext | None = None,
    scheduler_contract: ReviewSchedulingContract | None = None,
    allow_plan_handoff_change: bool = False,
    planning_child_binding: _PlanningChildBinding | None = None,
    managed_protection_mode: str | None = None,
    managed_retired_plan_hashes: frozenset[str] = frozenset(),
    plan_binding_reviewers: Sequence[AgentName] | None = None,
    board_check: Callable[[Sequence[object]], None] | None = None,
) -> tuple[PullRequestReviewContext, tuple[str, ...], ApprovedPlanContext | None, AgentLoopConfig]:
    """Refetch the PR-side qualification inputs immediately before a gate.

    ``plan_binding_reviewers`` is the operator-supplied board the issue plan is
    re-verified against; it differs from ``config.reviewer`` when a signed PR
    amendment reduced the effective PR board (#1133).
    """
    staged_owner = (
        approved_plan_context.risk_test_matrix_execution_owner
        if approved_plan_context is not None
        else None
    )
    context = get_observed_pr_review_context(runner, config=config, pr_number=pr_number)
    approved_identity = _latest_pr_approval_architecture_identity(
        context.comments, head_sha=context.metadata.head_sha
    )
    stored_identity = _latest_pr_architecture_observation(
        context.comments, head_sha=context.metadata.head_sha
    )
    if stored_identity is None:
        # A reviewer approval is the durable resume authority when no
        # qualification checkpoint has recorded a newer observation. Never
        # invent an identity for legacy records.
        stored_identity = approved_identity
    if stored_identity is None:
        stored_identity = _latest_pr_architecture_observation(context.comments)
    fresh_architecture, architecture_changed = _revalidate_pr_architecture_identity(
        runner, config=config, metadata=context.metadata, stored_identity=stored_identity
    )
    if fresh_architecture is not None:
        # AgentLoopConfig is frozen and hashable.  Rebind a replacement config
        # instead of mutating the captured instance during a qualification gate.
        config = dataclasses_replace(config, architecture_context=fresh_architecture)
    if architecture_changed and fresh_architecture is not None:
        from .architecture_contract import _pr_architecture_observation_record, _architecture_identity_differences
        source = _pr_architecture_observation_record(context.comments, head_sha=context.metadata.head_sha)
        source = source or _pr_architecture_observation_record(context.comments)
        provenance = (
            f"{source.metadata.role} round {source.metadata.round_number} subject {source.metadata.subject}"
            if source is not None else "in-memory acquisition"
        )
        differences = _architecture_identity_differences(stored_identity, fresh_architecture.identity())
        log(config, f"Architecture identity changed from {provenance}; differing fields: {', '.join(differences)}")
        context = dataclasses_replace(context, architecture_identity_changed=True)
    if scheduler_contract is not None:
        # Scheduler metadata is an optimization over the immutable required
        # reviewer contract. A fresh qualification read must never silently
        # accept malformed or conflicting audit state, including a record
        # posted while managed CI was running.
        fresh_scheduler_records = authority_records(_extract_round_metadata_records(
            context.comments, flow="pr"
        ))
        superseded_invalid_indexes: set[int] = set()
        for record_position, record in enumerate(fresh_scheduler_records):
            status = record.metadata.scheduler_metadata_status
            if status == "invalid":
                if any(
                    candidate.index > record.index
                    and _is_completed_full_board_scheduler_record(
                        candidate,
                        scheduler_contract=scheduler_contract,
                    )
                    for candidate in fresh_scheduler_records[record_position + 1 :]
                ):
                    # Resume recovery deliberately selected the full board.
                    # A later completed reconciliation checkpoint supersedes
                    # this historical malformed optimization record.
                    superseded_invalid_indexes.add(record.index)
                    continue
                raise AgentLoopError(
                    "Malformed or contradictory PR review scheduler metadata was observed "
                    "during qualification; no qualification or merge is permitted."
                )
            if status != "valid":
                continue
            try:
                _scheduler_contract_from_metadata(record.metadata)
            except AgentLoopError as exc:
                raise AgentLoopError(
                    "Malformed PR review scheduler contract was observed during qualification; "
                    "no qualification or merge is permitted."
                ) from exc
            if record.metadata.scheduler_current_sha != record.metadata.subject:
                raise AgentLoopError(
                    "Contradictory PR review scheduler head metadata was observed during "
                    "qualification; no qualification or merge is permitted."
                )
    # Signed amendments and board-change links are re-read from this same
    # fresh PR comment fetch (#943, #1376), so the gate never relies on a stale
    # or separately refreshed source.  The unified lineage is re-resolved for
    # every policy and the floor is rechecked.
    if board_check is None:
        from .board_change import identity_from_config
        from .pr_board_state import qualification_board_check

        board_check = qualification_board_check(
            runner, config=config, pr_number=pr_number, expected=identity_from_config(config),
        )
    board_check(context.comments)
    fresh_issue = issue_context
    fresh_parent = parent_issue_context
    fresh_approved_plan_context = approved_plan_context
    if issue_context is not None:
        fresh_issue = get_issue_context(runner, config=config, issue_number=issue_context.number)
        if scheduler_contract is not None:
            try:
                reject_misplaced_pr_amendments(
                    fresh_issue.comments, issue_number=fresh_issue.number
                )
            except AgentLoopError as exc:
                reraise_human_decision(exc, "No qualification or merge is permitted.")
                raise AgentLoopError(f"{exc} No qualification or merge is permitted.") from exc
    if parent_issue_context is not None:
        fresh_parent = get_issue_context(
            runner, config=config, issue_number=parent_issue_context.number
        )
    if approved_plan_context is not None:
        if fresh_issue is None or not approved_plan_context.plan_hash:
            raise AgentLoopError(
                "Approved-plan/handoff identity is missing during PR qualification; "
                "stale approvals cannot be used for this head."
            )
        fresh_handoff = find_latest_issue_pr_handoff(
            fresh_issue.comments,
            issue_number=fresh_issue.number,
            repo=config.repo,
        )
        if fresh_handoff is None and config.managed_ci:
            # Managed-CI recovery deliberately does not synthesize the
            # issue-side handoff (#966).  A voluntary or plan-limited base binds
            # through the trusted PR-side authorization chain; a strictly
            # protected base publishes no such record, so it is bound the way
            # its resume was: reserved branch plus the issue's canonical plan.
            if managed_protection_mode == "strict":
                _verify_strict_managed_plan_binding(
                    config=(
                        config
                        if plan_binding_reviewers is None
                        else dataclasses_replace(
                            config, reviewer=tuple(plan_binding_reviewers)
                        )
                    ),
                    pr_number=pr_number,
                    issue_context=fresh_issue,
                    metadata=context.metadata,
                    expected_plan_hash=approved_plan_context.plan_hash,
                    pr_comments=context.comments,
                    runner=runner,
                )
            else:
                verify_managed_pr_plan_binding(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    issue_number=fresh_issue.number,
                    live_head=context.metadata.head_sha,
                    approved_plan_hash=approved_plan_context.plan_hash,
                    retired_plan_hashes=managed_retired_plan_hashes,
                )
        elif (
            fresh_handoff is None
            or fresh_handoff.pr_number != pr_number
            or fresh_handoff.flow != "approved-plan-implementation"
        ):
            raise AgentLoopError(
                "Approved-plan/handoff identity changed or disappeared during PR qualification; "
                "stale approvals cannot be used for this head."
            )
        if fresh_handoff is not None and fresh_handoff.plan_hash != approved_plan_context.plan_hash:
            if not allow_plan_handoff_change:
                raise AgentLoopError(
                    "Approved-plan/handoff identity changed or disappeared during PR qualification; "
                    "stale approvals cannot be used for this head."
                )
            replacement_plan: ApprovedPlanContext | None = None
            plan_candidates = [fresh_issue.comments]
            if fresh_parent is not None:
                plan_candidates.append(fresh_parent.comments)
            for comments in plan_candidates:
                candidate = recover_approved_plan_context(
                    comments,
                    expected_hash=fresh_handoff.plan_hash,
                )
                if candidate.is_available:
                    replacement_plan = candidate
                    break
            if replacement_plan is None:
                raise AgentLoopError(
                    "Approved-plan/handoff identity changed during PR qualification, but the "
                    "replacement approved plan could not be recovered; stale approvals cannot "
                    "be used for this head."
                )
            if planning_child_binding is not None:
                # Mid-run adoption (#936): a planning child's replacement
                # plan passes the same rebind verifier and admissibility rule
                # as the entry paths before it can reach a final sweep, merge,
                # or managed-CI gate.  Non-child PRs keep today's behavior.
                verified_replacement = verify_child_plan_rebind(
                    fresh_issue.comments,
                    repo=config.repo,
                    parent_plan_context=planning_child_binding.parent_plan_context,
                    child_issue=planning_child_binding.child_issue,
                    parent_issue=planning_child_binding.parent_issue,
                    stage_id=planning_child_binding.stage_id,
                    pr_number=pr_number,
                )
                if (
                    verified_replacement is None
                    or verified_replacement.plan_hash != fresh_handoff.plan_hash
                ):
                    raise AgentLoopError(
                        f"Human repair required: the approved-plan handoff for child issue "
                        f"#{planning_child_binding.child_issue} changed to plan "
                        f"{fresh_handoff.plan_hash} while PR #{pr_number} was under review, but "
                        "it is not a verified same-PR plan replacement with a rebind audit "
                        "record; no final sweep, merge, or managed-CI gate ran."
                    )
            from .plan_implementation_notes import attach_plan_implementation_notes as _notes
            fresh_approved_plan_context = _notes(
                replacement_plan, runner=runner, config=config, sources=(fresh_issue, fresh_parent))
        # The handoff hash alone is not enough: recover the canonical plan
        # again from the freshly fetched issue/parent comments and require the
        # same hash and subject that the reviewers were bound to.
        plan_candidates = [fresh_issue.comments]
        if fresh_parent is not None:
            plan_candidates.append(fresh_parent.comments)
        recovered_plan = next(
            (
                candidate
                for comments in plan_candidates
                if (
                    candidate := recover_approved_plan_context(
                        comments,
                        expected_hash=fresh_approved_plan_context.plan_hash,
                        expected_subject=(
                            fresh_approved_plan_context.plan_subject
                            if fresh_approved_plan_context.plan_hash == approved_plan_context.plan_hash
                            else None
                        ),
                    )
                ).is_available
            ),
            None,
        )
        if (
            recovered_plan is None
            or recovered_plan.plan_hash != fresh_approved_plan_context.plan_hash
            or (
                fresh_approved_plan_context.plan_hash == approved_plan_context.plan_hash
                and recovered_plan.plan_subject != approved_plan_context.plan_subject
            )
        ):
            raise AgentLoopError(
                "Approved plan identity changed or disappeared during PR qualification; "
                "stale approvals cannot be used for this head."
            )
        if planning_child_binding is not None:
            # A signed supersession posted while reviewers ran must not be
            # bypassed by qualifying the plan it authorizes replacing (#985).
            _reject_pending_child_plan_supersession(
                fresh_issue.comments,
                binding=planning_child_binding,
                plan_hash=fresh_approved_plan_context.plan_hash,
                pr_number=pr_number,
                stopped="no final sweep, merge, or managed-CI gate ran",
            )
    if (
        staged_owner
        and fresh_approved_plan_context is not None
        and fresh_approved_plan_context.matrix_available
    ):
        fresh_approved_plan_context = scope_approved_plan_matrix(
            fresh_approved_plan_context,
            execution_owner=staged_owner,
        )
    requirements = _build_requirements_context(
        target_issue_context=fresh_issue,
        pr_context=context,
        parent_issue_context=fresh_parent,
    )
    result = (
        requirement.requirement_id
        for requirement in requirements.effective_requirements
    )
    requirement_ids = tuple(result)
    from .converted_capture_state import evidence_review_boundary
    records, complete = admitted_capture_history(
        runner, config, pr_number=pr_number, comments=context.comments,
    )
    boundary = evidence_review_boundary(
        records, head=context.metadata.head_sha,
        matrix_identity=(fresh_approved_plan_context.risk_test_matrix_identity
                         if fresh_approved_plan_context is not None else None),
    )
    if not complete and evidence_review_boundary(
        _extract_round_metadata_records(context.comments, flow="pr"), head=context.metadata.head_sha,
    ) >= 0:
        raise AgentLoopError("Converted capture history is incomplete; semantic approval cannot be qualified.")
    if boundary >= 0:
        from .capture_dispatch import qualification_capture_pending
        if not complete or qualification_capture_pending(records, config=config,
            comments=context.comments, head=context.metadata.head_sha,
            plan=fresh_approved_plan_context, requirements=requirements.effective_requirements):
            context = dataclasses_replace(context, converted_capture_review_pending=True)
    from .review_images import validate_boundary, visual_review_requested
    if visual_review_requested(config):  # No option: no visual boundary read (#2070).
        validate_boundary(runner, config=config, metadata=context.metadata, comments=context.comments,
                          diagnostic=lambda message: log(config, message))
    return context, requirement_ids, fresh_approved_plan_context, config


def _preserve_issue_created_managed_suppression(
    contract: ManagedCiContract | None,
    *,
    active_exception: BaseException | None,
) -> bool:
    """Keep tool-created PRs suppressed when orchestration is interrupted."""

    return bool(
        active_exception is not None
        and contract is not None
        and (
            contract.issue_created_pr
            or contract.origin in {"issue-created", "source-managed"}
        )
    )


def _recover_managed_ci_approved_plan(
    child_comments: Sequence[object],
    *,
    expected_hash: str,
    parent_comments: Sequence[object] | None = None,
) -> ApprovedPlanContext:
    """Recover the canonical approved plan for a managed-CI resume.

    A staged decomposition child carries only its issue-to-PR handoff record;
    the approved plan round lives on the authoritative parent issue named by
    the child's authenticated fresh-phase identity.  The fallback predicate is
    exactly what the recovery model reports: the child recovery is unavailable
    *and* ``has_matching_candidate`` is False, i.e. no candidate survived.
    Only then are the in-process parent comments consulted, as the ordinary
    PR-mode recovery path does.

    That predicate is deliberately broader than "the child carries no record
    with ``expected_hash``".  No ``expected_subject`` is passed here, but
    ``recover_approved_plan_context`` still derives a required subject for a
    legacy free-form record from its own metadata, so such a record can carry
    the handoff hash, be rejected on that derived subject, and still leave
    ``has_matching_candidate`` False.  The fallback is permitted in that case:
    the subject-rejected record is never adopted, and the canonical handoff
    plan hash remains the sole binding on whatever the parent yields.

    Only divergent accepted candidates — several records matching the hash
    that disagree on the plan text — set ``has_matching_candidate`` True, and
    those keep failing closed: the parent is never consulted.  The parent
    identity is only ever the in-process context supplied by the staged-child
    dispatch or, in PR mode, the parent authenticated from the child's own
    fresh-phase identity (``_derive_managed_ci_parent_context``, #1662);
    nothing is inferred from PR body text or from the handoff record's own
    fields.
    """

    candidate = recover_approved_plan_context(
        child_comments,
        expected_hash=expected_hash,
    )
    if candidate.is_available or candidate.has_matching_candidate:
        return candidate
    if parent_comments is None:
        return candidate
    parent_candidate = recover_approved_plan_context(
        parent_comments,
        expected_hash=expected_hash,
    )
    if parent_candidate.is_available:
        return parent_candidate
    return candidate


# ---------------------------------------------------------------------------
# PR fix-loop step-back (#1251, stage 2): runner-facing glue around the pure
# helpers in ``review_step_back``.
# ---------------------------------------------------------------------------


# Step-back stays a prompt technique only (#2097): its repeat-cluster trigger
# uses these internal constants (the retired flags' old defaults).
PR_STEP_BACK_ROUNDS = 3
PR_STEP_BACK_LINE_WINDOW = 40


@dataclass(frozen=True)
class PrStepBackDecision:
    """Clusters that open a step-back turn at this coder dispatch."""

    triggers: tuple[_step_back.PrClusterTrigger, ...] = ()
    # A no-progress stop held back so the evidence-stall stop can decide
    # first at this dispatch (#1372, #2097); raised before any coder
    # invocation.  Built from the registered renderer and carried (#2069).
    deferred_stop: HumanDecisionRequiredError | None = None
    # Re-renders the deferred stop against the reconciled ledger and the
    # then-current check board when it is raised (#2215).
    deferred_render: Callable[..., HumanDecisionRequiredError] | None = field(default=None, compare=False)

    def raise_deferred_stop(
        self, open_items: Sequence[UnresolvedReviewItem], pr_checks: PullRequestChecks | None,
        *, may_read_checks: bool,
    ) -> HumanDecisionRequiredError:
        assert self.deferred_stop is not None
        if self.deferred_render is None:
            return self.deferred_stop
        return self.deferred_render(open_items, pr_checks, may_read_checks)

    def coder_guidance(self) -> str:
        if not self.triggers:
            return ""
        return _step_back.render_pr_step_back_coder_guidance(self.triggers)

    def entry_payloads(self) -> tuple[Mapping[str, object], ...]:
        """Audit-only entries for the coder record; no decision reads them back."""
        return tuple(_step_back.pr_step_back_entry_payload(t) for t in self.triggers)


def _pr_step_back_tracked_reviewers(
    config: AgentLoopConfig, configured_reviewers: Sequence[AgentName]
) -> tuple[str, ...]:
    """The reviewers tracked independently, in configured-reviewer order."""
    if config.pr_review_policy == "primary-then-panel" and config.primary_reviewer is not None:
        return (agent_display_name(config.primary_reviewer),)
    return tuple(agent_display_name(reviewer) for reviewer in configured_reviewers)


def _git_anchor_mapper(
    runner: Runner, config: AgentLoopConfig, *, checkout: Path, window: int
) -> _step_back.AnchorMapper:
    """Map anchors between heads through ``git diff`` hunks.

    Rename pairs come from ``--name-status -M`` with no pathspec so both sides
    are visible; hunks then come from ``-U0`` restricted to the old and new
    paths.  A failed diff is UNMAPPABLE, never an error.
    """
    name_status_cache: dict[tuple[str, str], str | None] = {}
    results: dict[tuple[str, str, str, int, int], _step_back.AnchorMapping] = {}

    def run_git(args: Sequence[str]) -> str | None:
        try:
            result = runner.run(["git", *args], cwd=checkout, check=False)
        except (OSError, AttributeError, TypeError, AgentLoopError):
            return None
        return result.stdout if result.returncode == 0 else None

    def mapper(
        from_head: str, to_head: str, path: str, start: int, end: int
    ) -> _step_back.AnchorMapping:
        key = (from_head, to_head, path, start, end)
        if key in results:
            return results[key]
        pair = (from_head, to_head)
        if pair not in name_status_cache:
            name_status_cache[pair] = run_git(
                ["-c", "core.quotePath=false", "diff", "--name-status", "-z", "-M", from_head, to_head]
            )
        name_status = name_status_cache[pair]
        diff_text: str | None = None
        if name_status is not None:
            renames, _deleted = _step_back.parse_name_status(name_status)
            new_path = renames.get(path, path)
            pathspec = list(dict.fromkeys((path, new_path)))
            diff_text = run_git(
                ["-c", "core.quotePath=false", "diff", "-M", "-U0", from_head, to_head, "--", *pathspec]
            )
        mapping = _step_back.map_anchor(
            path, start, end, window, name_status=name_status, diff_text=diff_text
        )
        if not mapping.mappable:
            log(
                config,
                f"PR step-back: anchor {path}:{start}-{end} is UNMAPPABLE between "
                f"{from_head[:12]} and {to_head[:12]} ({mapping.reason}); membership falls "
                "back to any finding on the same path",
            )
        results[key] = mapping
        return mapping

    return mapper


def _pr_step_back_records_may_matter(
    records: Sequence[PostedRoundRecord],
    tracked: Sequence[str],
    *,
    k: int,
    round_number: int,
) -> bool:
    """Cheap pre-check on the round-start snapshot: could this dispatch step back?

    The snapshot lacks at most the current round's review, so a trigger needs
    the previous K-1 reviews to already be consecutive new findings.
    """
    if k <= 0:
        return False
    for reviewer in tracked:
        if k <= 1:
            return True
        # The snapshot may or may not already hold the current round's review (a
        # resume restores it), so the preceding K-1 reviews are taken before it.
        recent = [
            review
            for review in _step_back.pr_reviews_for(records, reviewer)
            if review.round_number < round_number
        ][-(k - 1):]
        if (
            len(recent) == k - 1
            and recent[-1].round_number == round_number - 1
            and all(r.classification == _step_back.CLASS_NEW_FINDING for r in recent)
        ):
            return True
    return False


def _no_progress_records_may_matter(
    records: Sequence[PostedRoundRecord], *, k: int, round_number: int
) -> bool:
    """Snapshot pre-check: each of the previous K-1 rounds has a complete review.

    The live snapshot predates the newest coder record, so the coder ledgers
    are read only on the fresh history.
    """
    if k <= 1:
        return True
    reviewed = {
        record.metadata.round_number
        for record in records
        if record.metadata.flow == "pr" and is_complete_code_review(record.metadata)
    }
    return all(number in reviewed for number in range(round_number - k + 1, round_number))


_SHORTSTAT_RE = re.compile(r"^\s*\d+ files? changed")


def _pr_size_measurement(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    current_head: str,
    base_branch: str | None,
) -> str | None:
    """Total PR size from the merge base, or ``None`` when unavailable.

    Each Git call is wrapped like the anchor mapper's: a non-zero exit,
    unparseable output or a runner error makes the measurement unavailable and
    never raises.
    """
    if not base_branch or not current_head:
        return None
    checkout = active_workdir(config)

    def run_git(args: Sequence[str]) -> str | None:
        try:
            result = runner.run(["git", *args], cwd=checkout, check=False)
        except (OSError, AttributeError, TypeError, AgentLoopError):
            return None
        if getattr(result, "returncode", 1) != 0 or not isinstance(result.stdout, str):
            return None
        return result.stdout

    for base_ref in (f"origin/{base_branch}", base_branch):
        merge_base = (run_git(["merge-base", base_ref, current_head]) or "").strip()
        if merge_base and _is_followup_dispatch_head(merge_base):
            output = run_git(["diff", "--shortstat", merge_base, current_head])
            if output is None:
                return None
            text = output.strip()
            if not text:
                return "no change"
            return text if _SHORTSTAT_RE.match(text) else None
    return None


def _latest_pr_coder_metadata(records: Sequence[PostedRoundRecord]) -> PostedRoundMetadata | None:
    coders = [
        record for record in records
        if record.metadata.flow == "pr" and record.metadata.role == "coder"
    ]
    return max(coders, key=lambda record: record.index).metadata if coders else None


def _pr_no_progress_inputs(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    decision: NoProgressDecision,
    records: Sequence[PostedRoundRecord],
    items: Sequence[UnresolvedReviewItem],
    route: str = "",
    base_branch: str | None = None,
) -> dict[str, object]:
    """Today's PR no-progress message inputs, computed once per decision.

    The child-plan supersession route (#985), the newest coder record's
    unsuperseded receipts and tool identity (#1182, #1632), the non-array
    citation diagnosis (#1626), the newest approach-alternative proposal at
    the head (#1628) and the total PR size each appear only when available.
    """
    texts = {item.item_id: str(item.text) for item in items}
    latest = _latest_pr_coder_metadata(records)
    evidence_value = latest.local_test_evidence if latest is not None else None
    evidence = (
        unsuperseded_receipts_sentence(evidence_value) + tool_identity_clause(evidence_value)
        if evidence_value
        else ""
    )
    return dict(
        lead=f"PR #{pr_number}: ",
        subject_label="head",
        subject=decision.subject,
        k=decision.k,
        rounds=decision.rounds,
        item_lines=render_no_progress_item_lines(decision.blocking_ids, texts),
        route=route,
        evidence=evidence,
        citation_diagnosis=citation_diagnosis_sentence(durable_citation_diagnosis(records)),
        approach_alternative=_step_back.pr_approach_alternative_at_head(
            records, head_sha=decision.subject
        ),
        pr_size=_pr_size_measurement(
            runner, config, current_head=decision.subject, base_branch=base_branch
        ),
    )


def _pr_no_progress_error(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    decision: NoProgressDecision,
    records: Sequence[PostedRoundRecord],
    items: Sequence[UnresolvedReviewItem],
    route: str = "",
    base_branch: str | None = None,
    evidence_only: str | None = None,
    inputs: Mapping[str, object] | None = None,
) -> HumanDecisionRequiredError:
    """The single PR no-progress stop, carrying every retired stop's diagnostics.

    ``evidence_only`` is the optional evidence-only section (#2215); without
    it the message is exactly today's.
    """
    if inputs is None:
        inputs = _pr_no_progress_inputs(
            runner, config, pr_number=pr_number, decision=decision, records=records,
            items=items, route=route, base_branch=base_branch,
        )
    if evidence_only:  # the shared operator evidence waiver hint (#2217)
        evidence_only += hint_for_items(pr_number, decision.subject, items, decision.blocking_ids,
                                        categories_from_record(_head_bound_coder_record(records, decision.subject)))
    message = render_no_progress_message(**inputs, evidence_only=evidence_only)  # type: ignore[arg-type]
    return HumanDecisionRequiredError(message)


StopCheckReader = Callable[[str], "PullRequestChecks | None"]


def _pr_evidence_only_section(
    config: AgentLoopConfig,
    records: Sequence[PostedRoundRecord],
    head_sha: str,
    approved_plan_context: ApprovedPlanContext | None,
    open_items: Sequence[UnresolvedReviewItem],
    *,
    pr_checks: PullRequestChecks | None = None,
    read_checks: StopCheckReader | None = None,
    signed_references: Sequence[SignedEvidenceReference] = (),
    base_evidence: object = "",
) -> str | None:
    """The evidence-only stop section (#2215), or ``None`` to keep today's text.

    Present only when every mandatory finding's residual tags are unsatisfied
    at ``head_sha`` (read as the evidence stall reads them), no other
    obligation is open, and an authoritative current-head board is clean.
    The board is read through ``read_checks`` only after the ledger qualifies
    and only when no board was supplied.  Every failure omits the section and
    never suppresses or delays the stop.
    """
    try:
        if not _matrix_applies(approved_plan_context):
            return None
        assert approved_plan_context is not None
        identity = approved_plan_context.risk_test_matrix_identity
        history_references, _audits = evidence_authority_from_records(records)
        unsatisfied = _head_bound_unsatisfied_rows(
            records, head_sha, approved_plan_context,
            excluded_row_ids=_evidence_conversion.converted_rows(open_items, matrix_identity=identity),
            signed_references=_cumulative_references((*history_references, *signed_references)),
        )
        if unsatisfied is None or unsatisfied.reason is not None or not unsatisfied.rows:
            return None
        waived = waived_rows_at(head_sha)
        if not evidence_only_ledger(open_items, unsatisfied.rows, waived):
            return None
        if pr_checks is None and read_checks is not None:
            pr_checks = read_checks(head_sha)
        if not evidence_only_blockers(open_items, unsatisfied.rows, authoritative_clean_check_board(pr_checks), waived):
            return None
        bound = _head_bound_coder_record(records, head_sha)
        assert bound is not None
        local = bound.metadata.local_test_evidence
        cause = (census_cause_clause(local) or (unsuperseded_receipts_sentence(local) + tool_identity_clause(local))) if local else ""
        if cause and cause == base_evidence:
            cause = "the failed or flagged receipts listed under 'Latest coder turn evidence' below."
        return render_evidence_only_section(
            unsatisfied.rows, bound.metadata.risk_test_matrix_diagnostics, environment_cause=cause,
        )
    except Exception as exc:  # the section is advisory; the stop always proceeds
        log(config, f"No-progress evidence-only section omitted ({type(exc).__name__}: {exc})")
        return None


def _no_progress_defers_to_evidence_stall(
    config: AgentLoopConfig,
    *,
    records: Sequence[PostedRoundRecord],
    head_sha: str,
    approved_plan_context: ApprovedPlanContext | None,
    items: Sequence[UnresolvedReviewItem],
    decision: NoProgressDecision,
) -> bool:
    """The one evidence-ownership predicate both no-progress sites apply.

    True only when the evidence stall is enabled, a usable approved matrix
    yields unsatisfied rows at ``head_sha`` (read from the head-bound coder
    record as the stall reads them), and every repeated item is tagged with
    rows that are all among them.
    """
    if config.pr_evidence_stall_rounds <= 0:
        return False
    unsatisfied_rows = _evidence_owned_rows(records, head_sha, approved_plan_context)
    item_rows = {
        item.item_id: tuple(item.evidence_row_ids or ())
        for item in items
        if item.item_id in decision.blocking_ids
    }
    return defers_to_evidence_stall(item_rows, unsatisfied_rows, waived_rows_at(head_sha))


def _non_array_citation_drops(degradations: Iterable[object]) -> list:
    return [
        record
        for record in degradations
        if getattr(record, "outcome", None) == CITATION_DROPPED_OUTCOME
        and getattr(record, "rule", None) in TEST_OBSERVATIONS_NOT_ARRAY_RULES
        and getattr(record, "element_path", None) == "coder_followup.test_observations"
    ]


def acquisition_uncited_receipts(
    parsed: object, acquisition_receipt_ids: Iterable[str]
) -> int | None:
    """Uncited receipts of the frozen original coder acquisition, for persistence.

    Only an accepted follow-up whose ``test_observations`` were dropped as a
    non-array carries a count (#1626).  It is computed from the acquisition's
    own closed catalog before evidence bounding, so a repair turn's receipts
    never count and an acquisition larger than the bounded evidence cap is
    never undercounted.  ``None`` means no diagnosis applies.
    """
    if not isinstance(parsed, StructuredCoderFollowup):
        return None
    if not _non_array_citation_drops(parsed.test_observation_degradations):
        return None
    cited = {citation.receipt_id for citation in parsed.test_observations}
    return len(frozenset(acquisition_receipt_ids) - cited)


def durable_citation_diagnosis(
    records: Sequence[PostedRoundRecord],
) -> FollowupCitationDiagnosis | None:
    """The newest PR coder record's non-array citation diagnosis (#1626), from records.

    The drop and its re-ask come from the record's persisted
    ``test_observation_degradations``; the uncited count is the tool-owned
    ``uncited_acquisition_receipts`` the loop persisted from the frozen
    original acquisition catalog (``None`` on a historical record, rendered
    without a number).  A live stop and a resumed stop read the same record,
    so they render the same section.
    """
    coders = sorted(
        (
            record for record in records
            if record.metadata.flow == "pr" and record.metadata.role == "coder"
        ),
        key=lambda record: record.index,
    )
    if not coders:
        return None
    latest = coders[-1].metadata
    non_array = _non_array_citation_drops(latest.test_observation_degradations)
    if not non_array:
        return None
    return FollowupCitationDiagnosis(
        non_array_drop=True,
        repair_attempted=any(
            record.rule == TEST_OBSERVATIONS_NOT_ARRAY_AFTER_REPAIR_RULE for record in non_array
        ),
        uncited_receipts=latest.uncited_acquisition_receipts,
    )


def _log_no_progress(config: AgentLoopConfig, round_number: int, decision: NoProgressDecision) -> None:
    log(
        config,
        f"Round {round_number}: blocking item(s) {', '.join(sorted(decision.blocking_ids))} and "
        f"head {decision.subject[:12]} were unchanged across {decision.k} completed round(s); "
        "stopping for a human decision",
    )


def _pr_dispatch_convergence(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    round_number: int,
    snapshot_comments: Sequence[object],
    tracked: Sequence[str],
    head_sha: str | None,
    base_branch: str | None = None,
    approved_plan_context: ApprovedPlanContext | None = None,
    open_items: Sequence[UnresolvedReviewItem] = (),
    route: str = "",
    read_checks: StopCheckReader | None = None,
    signed_references: Sequence[SignedEvidenceReference] = (),
) -> PrStepBackDecision:
    """The no-progress stop, else the step-back clusters, at a coder dispatch.

    Evaluated from freshly read history so a live run and a resumed run agree.
    Raises ``HumanDecisionRequiredError`` (exit 4) before any coder invocation
    when the K most recent completed rounds, the just-settled one included,
    share the live head and the same non-empty blocking IDs.  When every
    repeated item is evidence the evidence stall may own, the stop is
    deferred so the evidence-stall stop decides first (#1372).  Step-back
    never stops the run (#2097).
    """
    if not head_sha:
        return PrStepBackDecision()
    k = config.no_progress_rounds
    current_ids = blocking_item_ids(open_items) - waived_item_ids(open_items)
    try:
        snapshot = _extract_round_metadata_records(snapshot_comments, flow="pr")
    except PrRoundHistoryError:
        raise
    except AgentLoopError:
        log(config, "PR convergence checks suppressed: round history could not be decoded")
        return PrStepBackDecision()
    check_no_progress = bool(current_ids) and _no_progress_records_may_matter(
        snapshot, k=k, round_number=round_number
    )
    check_step_back = bool(tracked) and _pr_step_back_records_may_matter(
        snapshot, tracked, k=PR_STEP_BACK_ROUNDS, round_number=round_number
    )
    if not (check_no_progress or check_step_back):
        return PrStepBackDecision()
    try:
        fresh_context = get_pr_review_context(runner, config=config, pr_number=pr_number)
    except PrRoundHistoryError:
        raise
    except AgentLoopError as exc:
        log(config, f"PR convergence checks suppressed: fresh round history is unavailable ({exc})")
        return PrStepBackDecision()
    fresh_context = observe_pr_head(runner, config=config, pr_number=pr_number, context=fresh_context)
    try:
        fresh = _extract_round_metadata_records(fresh_context.comments, flow="pr")
    except PrRoundHistoryError:
        raise
    except AgentLoopError as exc:
        log(config, f"PR convergence checks suppressed: fresh round history is unavailable ({exc})")
        return PrStepBackDecision()
    if check_no_progress:
        decision = no_progress_decision(
            project_observations(pr_no_progress_observations(
                fresh, current=NoProgressObservation(round_number, head_sha, current_ids)), open_items, head_sha),
            live_subject=fresh_context.metadata.head_sha,
            live_blocking_ids=current_ids,
            k=k,
            through_round=round_number,
        )
        if decision is not None:
            _log_no_progress(config, round_number, decision)
            inputs = _pr_no_progress_inputs(
                runner, config, pr_number=pr_number, decision=decision, records=fresh,
                items=open_items, route=route, base_branch=base_branch,
            )

            def render(
                items: Sequence[UnresolvedReviewItem], pr_checks: PullRequestChecks | None,
                may_read_checks: bool,
            ) -> HumanDecisionRequiredError:
                section = _pr_evidence_only_section(
                    config, fresh, decision.subject, approved_plan_context, items,
                    pr_checks=pr_checks, read_checks=read_checks if may_read_checks else None,
                    signed_references=signed_references, base_evidence=inputs["evidence"],
                )
                return _pr_no_progress_error(
                    runner, config, pr_number=pr_number, decision=decision, records=fresh,
                    items=items, evidence_only=section, inputs=inputs,
                )

            error = _pr_no_progress_error(
                runner, config, pr_number=pr_number, decision=decision, records=fresh,
                items=open_items, inputs=inputs,
            )
            if _no_progress_defers_to_evidence_stall(
                config, records=fresh, head_sha=head_sha,
                approved_plan_context=approved_plan_context, items=open_items,
                decision=decision,
            ):
                log(
                    config,
                    f"Round {round_number}: the unchanged items are all evidence the "
                    "evidence-stall stop may own; it decides first at this dispatch",
                )
                return PrStepBackDecision(deferred_stop=error, deferred_render=render)
            raise render(open_items, None, True)
    if not check_step_back:
        return PrStepBackDecision()
    mapper = _git_anchor_mapper(
        runner, config, checkout=active_workdir(config), window=PR_STEP_BACK_LINE_WINDOW
    )
    triggers: list[_step_back.PrClusterTrigger] = []
    for reviewer in tracked:
        trigger = _step_back.find_pr_cluster_trigger(
            fresh, reviewer, k=PR_STEP_BACK_ROUNDS, window=PR_STEP_BACK_LINE_WINDOW,
            current_round=round_number, mapper=mapper, current_head=head_sha,
            head_ok=_is_followup_dispatch_head,
        )
        if trigger is not None:
            triggers.append(trigger)
            log(
                config,
                f"Round {round_number}: {reviewer} blocked {PR_STEP_BACK_ROUNDS} consecutive "
                f"rounds with new findings clustered in {trigger.cluster.path}:"
                f"{trigger.cluster.start}-{trigger.cluster.end}; the coder follow-up is a "
                "step-back turn",
            )
    return PrStepBackDecision(tuple(triggers))


def _pr_round_start_no_progress(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    round_number: int,
    comments: Sequence[object],
    head_sha: str | None,
    open_items: Sequence[UnresolvedReviewItem],
    route: str = "",
    base_branch: str | None = None,
    approved_plan_context: ApprovedPlanContext | None = None,
    read_checks: StopCheckReader | None = None,
    signed_references: Sequence[SignedEvidenceReference] = (),
) -> None:
    """The no-progress stop at round start, before any reviewer is prompted.

    Uses durable observations only, through the previous round, against the
    observed head: it catches a resume after K completed rounds, while a moved
    head never matches, so a new head is always reviewed first.  Windows the
    evidence stall may own are left to the dispatch site.
    """
    current_ids = blocking_item_ids(open_items) - waived_item_ids(open_items)  # waived at this head (#2217)
    if not head_sha or not current_ids or round_number < 2:
        return
    try:
        records = _extract_round_metadata_records(comments, flow="pr")
    except PrRoundHistoryError:
        raise
    except AgentLoopError:
        return
    decision = no_progress_decision(
        project_observations(pr_no_progress_observations(records), open_items, head_sha),
        live_subject=head_sha,
        live_blocking_ids=current_ids,
        k=config.no_progress_rounds,
        through_round=round_number - 1,
    )
    if decision is None:
        return
    if _no_progress_defers_to_evidence_stall(
        config, records=records, head_sha=head_sha,
        approved_plan_context=approved_plan_context, items=open_items, decision=decision,
    ):
        log(
            config,
            f"Round {round_number}: the unchanged items are all evidence the evidence "
            "stall may own; the dispatch decides between it and the no-progress stop",
        )
        return
    _log_no_progress(config, round_number, decision)
    inputs = _pr_no_progress_inputs(
        runner, config, pr_number=pr_number, decision=decision, records=records,
        items=open_items, route=route, base_branch=base_branch,
    )
    raise _pr_no_progress_error(
        runner, config, pr_number=pr_number, decision=decision, records=records,
        items=open_items, inputs=inputs,
        evidence_only=_pr_evidence_only_section(
            config, records, decision.subject, approved_plan_context, open_items,
            read_checks=read_checks, signed_references=signed_references,
            base_evidence=inputs["evidence"],
        ),
    )


def _pr_step_back_sweep_contexts(
    runner: Runner,
    config: AgentLoopConfig,
    comments: Sequence[object],
    *,
    round_number: int,
    head_sha: str | None,
    tracked: Sequence[str],
    dispatch_head: str | None = None,
) -> dict[str, str]:
    """Sweep prompt text per reviewer owed one on this round's review.

    A reviewer is owed a sweep when its review history derives a step-back
    trigger at the previous round and the head under review differs from that
    trigger's head.  Derived from review records only, never from recorded
    step-back entries, so a live run and a resumed run route identically.
    The previous round's trigger maps to the head its coder follow-up was
    dispatched from: the recorded dispatch head, or ``dispatch_head`` (this
    process's own last dispatch) when the snapshot predates that coder record.
    """
    if not head_sha or round_number < 2 or not tracked:
        return {}
    try:
        records = _extract_round_metadata_records(comments, flow="pr")
    except PrRoundHistoryError:
        raise
    except AgentLoopError:
        return {}
    previous = round_number - 1
    mapper: _step_back.AnchorMapper | None = None
    contexts: dict[str, str] = {}
    for reviewer in tracked:
        streak = [
            review for review in _step_back.pr_reviews_for(records, reviewer)
            if previous - PR_STEP_BACK_ROUNDS < review.round_number <= previous
        ]
        if len(streak) != PR_STEP_BACK_ROUNDS or any(
            review.classification != _step_back.CLASS_NEW_FINDING for review in streak
        ):
            continue
        if mapper is None:
            mapper = _git_anchor_mapper(
                runner, config, checkout=active_workdir(config), window=PR_STEP_BACK_LINE_WINDOW
            )
        trigger = _step_back.derived_pr_trigger_rounds(
            records, reviewer, k=PR_STEP_BACK_ROUNDS, window=PR_STEP_BACK_LINE_WINDOW,
            mapper=mapper, current_round=previous,
            current_head=_step_back.pr_dispatch_heads(records).get(previous) or dispatch_head,
            head_ok=_is_followup_dispatch_head,
        ).get(previous)
        if trigger is None or trigger.trigger_head == head_sha:
            continue
        contexts[reviewer] = _step_back.render_pr_sweep_guidance(
            _step_back.pr_trigger_sweep_entry(
                trigger, coder_round=round_number, resulting_head=head_sha
            )
        )
    return contexts


_EVIDENCE_STALL_EXPLANATION_LIMIT = 240


def _evidence_stall_check_board(pr_checks: PullRequestChecks | None) -> _evidence_stall.CheckBoardSummary | None:
    """Summarize the dispatch-path check snapshot; ``None`` when none was fetched."""
    if pr_checks is None:
        return None
    return _evidence_stall.CheckBoardSummary(
        failing=tuple(sorted(f"{check.kind}:{check.name}" for check in pr_checks.failing)),
        infrastructure_stalls=tuple(
            sorted(f"{check.kind}:{check.name}" for check in pr_checks.infrastructure_stalls)
        ),
    )


def render_evidence_stall_decision(
    pr_number: int,
    head_sha: str,
    matrix_identity: str,
    rows: Mapping[str, str],
    k: int,
    evidence: object = None,
    waiver_categories: Mapping[str, str] | None = None,
) -> str:
    """Human-decision text for an evidence-only stall (#1324).

    Names the PR, the exact head, the approved matrix identity prefix, K, and
    each unsatisfied row with its orchestrator-derived explanation.
    ``evidence`` (the bound coder record's bounded local test evidence) adds
    the run-tests tool identity clause when a receipt was flagged (#1632).
    """
    def clean(text: str) -> str:
        text = " ".join(str(text).split()).replace("`", "'")
        return text[:_EVIDENCE_STALL_EXPLANATION_LIMIT]

    row_lines = "\n".join(
        f"- `{clean(row_id)}`: {clean(explanation)}" for row_id, explanation in sorted(rows.items())
    )
    what = (
        f"PR #{pr_number} is stalled on evidence only at head `{head_sha}` "
        f"(approved matrix `{matrix_identity[:12]}`): for {k} consecutive reviews every open "
        "blocker has asked only for admissible citation evidence, no code finding, failing "
        "check or other machine obligation was open, and the unsatisfied risk-matrix rows did "
        "not change. Unsatisfied rows and why their capture failed:\n"
        f"{row_lines}\n"
        f"{_tool_identity_line(evidence)}"
        "Decide how to proceed:\n"
        "1. Continue so the coder retries capture: rerun with `--pr-evidence-stall-rounds 0` "
        "(or a larger K).\n"
        "2. Convert the named rows to the operator evidence freeze: rerun with "
        f"`--pr-convert-evidence-rows {','.join(clean(row_id) for row_id in sorted(rows))}` "
        "(only rows listed above are accepted); the rows are then answered by signed "
        "operator evidence at the final exact-head freeze.\n"
        "3. Override with a signed human decision through the existing signed-requirement "
        "path, then rerun the same command."
    ) + ("\n" + hint if (hint := render_waiver_hint(pr_number=pr_number, head=head_sha, blocking_row_ids=rows, categories=waiver_categories)) else "")
    return render_human_decision(
        what=what,
        clear="Rerun the same command with `--pr-convert-evidence-rows` naming the rows listed "
        "above (option 2); the other options are listed above.",
        safe_to_automate=False,
        automation_note="converting rows to operator evidence commits a human to supply it.",
    )


def _tool_identity_line(evidence: object) -> str:
    from .local_test_evidence import tool_identity_clause

    clause = tool_identity_clause(evidence).strip() if evidence else ""
    return (f"{clause}\n" if clause else "") + census_stall_text(evidence)


def _head_bound_coder_record(
    records: Sequence[PostedRoundRecord], head_sha: str
) -> PostedRoundRecord | None:
    """The newest PR coder record whose subject is ``head_sha``."""
    return next(
        (
            record
            for record in reversed(records)
            if record.metadata.flow == "pr"
            and record.metadata.role == "coder"
            and record.metadata.subject == head_sha
        ),
        None,
    )


def _head_bound_unsatisfied_rows(
    records: Sequence[PostedRoundRecord],
    head_sha: str,
    approved_plan_context: ApprovedPlanContext,
    *,
    excluded_row_ids: Iterable[str] = (),
    signed_references: Sequence[SignedEvidenceReference] = (),
) -> "_evidence_stall.UnsatisfiedRows | None":
    """Unsatisfied rows from the newest coder record bound to ``head_sha``.

    ``None`` when no coder record produced that head.  Rows already converted
    to the operator evidence freeze are excluded and admitted signed
    references for ``head_sha`` overlay the evidence (#1325).
    """
    bound = _head_bound_coder_record(records, head_sha)
    if bound is None:
        return None
    from .post_merge_obligations import scheduled_rows
    timing_rows = set(excluded_row_ids) | waived_rows_at(head_sha)  # operator-waived rows (#2217)
    for record in records:
        if record.metadata.post_merge_authenticated:
            timing_rows.update(scheduled_rows(record.metadata.post_merge_registry, approved_plan_context.risk_test_matrix_identity))
    return _evidence_stall.unsatisfied_rows(
        bound.metadata.risk_test_matrix_evidence,
        bound.metadata.risk_test_matrix_diagnostics,
        approved_plan_context.risk_test_matrix_expected_row_ids or (),
        approved_plan_context.risk_test_matrix_identity,
        excluded_row_ids=timing_rows,
        signed_references=signed_references,
        head_sha=head_sha,
    )


def _evidence_owned_rows(
    records: Sequence[PostedRoundRecord],
    head_sha: str,
    approved_plan_context: ApprovedPlanContext | None,
) -> frozenset[str] | None:
    """Unsatisfied rows at the dispatch head, read as the evidence stall reads them.

    ``None`` for absent or mismatched evidence, or no applicable matrix: the
    evidence stall can then never qualify, so non-convergence never defers to it.
    """
    if (
        approved_plan_context is None
        or not approved_plan_context.matrix_available
        or not approved_plan_context.risk_test_matrix_identity
    ):
        return None
    unsatisfied = _head_bound_unsatisfied_rows(records, head_sha, approved_plan_context)
    if unsatisfied is None or unsatisfied.reason is not None or not unsatisfied.rows:
        return None
    return frozenset(unsatisfied.rows)


def authenticated_pr_comments(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    comments: Sequence[object] | None = None,
    resume: bool = False,
) -> tuple[tuple[object, ...], tuple[str, int] | None]:
    """Hydrated comments and the actor; see :func:`_authenticated_pr_comments_status`."""
    hydrated, actor, _complete = _authenticated_pr_comments_status(
        runner, config, pr_number=pr_number, comments=comments, resume=resume
    )
    return hydrated, actor


def _authenticated_pr_comments_status(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    comments: Sequence[object] | None = None,
    resume: bool = False,
) -> tuple[tuple[object, ...], tuple[str, int] | None, bool]:
    """Admit round anchors and sidecars before any payload-dependent probe.

    Every acquisition failure raises, including refreshes: a partial read must
    never erase an established evidence barrier. Dry-run may acquire identities
    through these read-only APIs but still cannot publish or launch agents.
    """
    if comments is None:
        comments = get_observed_pr_review_context(runner, config=config, pr_number=pr_number).comments
    from .pr_round_ingestion import admit_pr_comments
    hydrated, actor = admit_pr_comments(runner, config, pr_number=pr_number, comments=comments)
    return hydrated, actor, True


def admitted_capture_history(runner, config, *, pr_number, comments):
    """Admit the entire capture chain, including freezes without references.

    Shared ingestion masks foreign anchors and sidecars before decoding.
    Every role requires authenticated invocation publication; a reviewer role
    in model output cannot authenticate the GitHub author.
    """
    from .round_state import _extract_round_metadata_records

    hydrated, _actor, complete = _authenticated_pr_comments_status(
        runner, config, pr_number=pr_number, comments=comments,
    )
    records = _extract_round_metadata_records(hydrated, flow="pr")
    return records, complete


def admitted_pr_records(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    comments: Sequence[object] | None = None,
    resume: bool = False,
) -> tuple[PostedRoundRecord, ...]:
    """PR round records with #1325 authority admitted only from the actor."""
    records, _complete = admitted_pr_records_status(
        runner, config, pr_number=pr_number, comments=comments, resume=resume
    )
    return records


def admitted_pr_records_status(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    comments: Sequence[object] | None = None,
    resume: bool = False,
) -> tuple[tuple[PostedRoundRecord, ...], bool]:
    """Admitted records plus whether the authority history was fully available."""
    hydrated, actor, complete = _authenticated_pr_comments_status(
        runner, config, pr_number=pr_number, comments=comments, resume=resume
    )
    return admit_evidence_authority_records(
        _extract_round_metadata_records(hydrated, flow="pr"), hydrated, actor
    ), complete


_EVIDENCE_AUTHORITY_PHASES = frozenset(
    {EVIDENCE_FREEZE_PHASE, EVIDENCE_RELEASE_PHASE, EVIDENCE_CONVERSION_PHASE}
)


def evidence_authority_from_records(
    records: Sequence[PostedRoundRecord],
) -> tuple[tuple[SignedEvidenceReference, ...], tuple[EvidenceConversionAudit, ...]]:
    """Union of admitted references and the admitted audits (#1325).

    Only orchestrator summary records of the freeze, release and conversion
    phases carry either; callers pass records already through
    :func:`admit_evidence_authority_records`.
    """
    references: dict[str, SignedEvidenceReference] = {}
    audits: list[EvidenceConversionAudit] = []
    for record in records:
        metadata = record.metadata
        if metadata.role != "summary" or metadata.phase not in _EVIDENCE_AUTHORITY_PHASES:
            continue
        for reference in metadata.signed_evidence_references:
            references.setdefault(reference.reference_id, reference)
        if metadata.phase == EVIDENCE_CONVERSION_PHASE and metadata.evidence_conversion is not None:
            audits.append(metadata.evidence_conversion)
    return tuple(references.values()), tuple(audits)


def _tool_verified_rows_at_head(
    records: Sequence[PostedRoundRecord],
    head_sha: str,
    approved_plan_context: ApprovedPlanContext,
) -> frozenset[str]:
    """Rows tool-verified by the canonical evidence of the coder record at ``head_sha``."""
    bound = _head_bound_coder_record(records, head_sha)
    if bound is None or bound.metadata.risk_test_matrix_evidence is None:
        return frozenset()
    # A converted capture's canonical evidence is authority only alongside
    # its admitted, head-bound derivation. Legacy or foreign publications keep
    # the converted barrier rather than clearing it without a review boundary.
    if (any(item.converted_row_id for item in bound.metadata.prior_items)
        and bound.metadata.risk_test_matrix_capture_classification is None):
        return frozenset()
    try:
        evidence = parse_risk_test_matrix_evidence(
            bound.metadata.risk_test_matrix_evidence,
            expected_identity=approved_plan_context.risk_test_matrix_identity,
            expected_row_ids=tuple(approved_plan_context.risk_test_matrix_expected_row_ids or ()),
        )
    except AgentLoopError:
        return frozenset()
    return frozenset(row.row_id for row in evidence.rows if row.status == "verified")


def _matrix_applies(approved_plan_context: ApprovedPlanContext | None) -> bool:
    return bool(
        approved_plan_context is not None
        and approved_plan_context.matrix_available
        and approved_plan_context.risk_test_matrix_identity
    )


def _reconcile_converted_evidence(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    ledger: Sequence[UnresolvedReviewItem],
    head_sha: str | None,
    approved_plan_context: ApprovedPlanContext | None,
    comments: Sequence[object] | None = None,
    in_process_references: Sequence[SignedEvidenceReference] = (),
    records: Sequence[PostedRoundRecord] | None = None,
    history_complete: bool = True,
    in_process_audits: Sequence[EvidenceConversionAudit] = (),
) -> list[UnresolvedReviewItem]:
    """Live-head reconciliation of row-converted obligations (#1325).

    Runs at round start after the authoritative ledger assignment and again
    inside the finalization gate.  Without any converted obligation or
    conversion record this is a no-op that performs no extra read.

    Conversions this process posted (``in_process_audits``) are trusted
    directly.  When the authority history is unavailable (a failed or
    uncovered identity read, ``history_complete`` false) nothing is dropped
    as unbacked: an established evidence barrier is kept, never removed for
    want of a reread.  Tombstones still need an admitted reference, so they
    reopen rather than satisfy, which is the fail-closed direction.
    """
    if not head_sha or not _matrix_applies(approved_plan_context):
        return list(ledger)
    assert approved_plan_context is not None
    if records is None:
        if comments is None:
            try:
                fresh_context = get_pr_review_context(runner, config=config, pr_number=pr_number)
            except PrRoundHistoryError:
                raise
            except AgentLoopError:
                visible_comments = None
            else:
                visible_comments = observe_pr_head(
                    runner, config=config, pr_number=pr_number, context=fresh_context
                ).comments
        else:
            visible_comments = comments
        try:
            raw_records = _extract_round_metadata_records(visible_comments or (), flow="pr")
        except PrRoundHistoryError:
            raise
        except AgentLoopError:
            raw_records = ()
        if not any(_is_row_converted_obligation(item) for item in ledger) and not any(
            record.metadata.phase == EVIDENCE_CONVERSION_PHASE for record in raw_records
        ):
            return list(ledger)
        if visible_comments is None:
            records, history_complete = (), False
        else:
            try:
                records, history_complete = admitted_pr_records_status(
                    runner, config, pr_number=pr_number, comments=visible_comments
                )
            except PrRoundHistoryError:
                raise
            except AgentLoopError as exc:
                log(config, f"Converted-evidence reconciliation used no history ({exc})")
                records, history_complete = (), False
    references, audits = evidence_authority_from_records(records)
    if not history_complete:
        log(
            config,
            "Converted-evidence history is unavailable; keeping every converted obligation "
            "already in the ledger",
        )
    result = _evidence_conversion.reconcile_converted_obligations(
        ledger,
        live_head=head_sha,
        matrix_identity=approved_plan_context.risk_test_matrix_identity,
        admitted_audits=(*audits, *in_process_audits),
        drop_unbacked=history_complete,
        admitted_references=_cumulative_references((*references, *in_process_references)),
        tool_verified_rows_at_live_head=_tool_verified_rows_at_head(
            records, head_sha, approved_plan_context
        ),
    )

    post_merge = getattr(runner, "_post_merge_run", None)
    return post_merge.apply(result) if post_merge else result


@dataclass(frozen=True)
class EvidenceConversionOutcome:
    """The ledger after a persisted conversion (#1325)."""

    ledger: tuple[UnresolvedReviewItem, ...]
    next_item_number: int
    audit: EvidenceConversionAudit


@dataclass(frozen=True)
class EvidenceStallOutcome:
    """The dispatch-path stall classification and any automatic conversion."""

    snapshot: dict[str, object] | None
    conversion: EvidenceConversionOutcome | None = None



def _render_evidence_conversion_notice(
    *,
    pr_number: int,
    head_sha: str,
    audit: EvidenceConversionAudit,
    explanations: Mapping[str, str],
) -> str:
    source = (
        "after repeated coder attempts that could only produce capture-limited evidence"
        if audit.source == "auto"
        else "at the operator's request (`--pr-convert-evidence-rows`)"
    )
    lines = [
        "## Risk-matrix evidence converted to the operator evidence freeze",
        "",
        f"At head `{head_sha}`, {source}, these approved risk-matrix rows now need "
        "human-only exact-head evidence instead of tool-captured citations:",
        "",
    ]
    for row in audit.rows:
        detail = " ".join(str(explanations.get(row.row_id, "")).split()).replace("`", "'")[:240]
        lines.append(
            f"- `{row.row_id}` -> {row.obligation_item_id}, owned by {', '.join(row.owners)}"
            + (f"; capture status: {detail}" if detail else "")
        )
    lines.extend(
        [
            "",
            "The approved matrix is unchanged; only the source of these rows' evidence changed. "
            "The evidence is requested once every code finding and machine gate is clean, at "
            "the final barrier; a signed `-- Human Reviewer` answer for exactly the frozen head, "
            "cleared by the owning reviewer(s), verifies each row as operator-signed.",
            "",
            "-- coding-review-agent-loop",
        ]
    )
    return "\n".join(lines)


def _apply_evidence_conversion(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    round_number: int,
    head_sha: str,
    matrix_identity: str,
    ledger: Sequence[UnresolvedReviewItem],
    rows: Mapping[str, Sequence[int]],
    explanations: Mapping[str, str],
    source: str,
    next_item_number: int,
    configured_reviewers: Sequence[str],
    stall_snapshot: Mapping[str, object] | None,
    signed_evidence_references: Sequence[SignedEvidenceReference] = (),
) -> EvidenceConversionOutcome:
    """Mint one obligation per row and persist the conversion in one write.

    The converted ledger exists only in memory until the single summary
    record is posted, so a failed write leaves no conversion behind.
    """
    result = list(ledger)
    owners_by_row = {
        row_id: converted_row_owners(ledger, row_id, configured_reviewers=configured_reviewers)
        for row_id in rows
    }
    obligation_ids: dict[str, str] = {}
    for row_id in sorted(rows):
        result, obligation, consumed = _upsert_converted_evidence_obligation(
            result,
            item_number=next_item_number,
            row_id=row_id,
            matrix_identity=matrix_identity,
            head_sha=head_sha,
            owners=owners_by_row[row_id],
            source_round=round_number,
            explanation=explanations.get(row_id, ""),
        )
        if consumed:
            next_item_number += 1
        obligation_ids[row_id] = obligation.item_id
    result, converted_by_row = apply_residual_row_conversion(result, obligation_ids)
    audit = EvidenceConversionAudit(
        source=source,
        matrix_identity=matrix_identity,
        head=head_sha,
        rows=tuple(
            ConversionAuditRow(
                row_id=row_id,
                obligation_identity=converted_evidence_obligation_identity(row_id, matrix_identity),
                obligation_item_id=obligation_ids[row_id],
                owners=tuple(
                    next(
                        item.resolution_owners
                        for item in result
                        if item.item_id == obligation_ids[row_id]
                    )
                ) or tuple(owners_by_row[row_id]),
                converted_item_ids=converted_by_row.get(row_id, ()),
                attempt_record_rounds=tuple(rows[row_id]),
            )
            for row_id in sorted(rows)
        ),
    )
    post_pr_comment(
        runner,
        config=config,
        pr_number=pr_number,
        body=_attach_round_metadata(
            _render_evidence_conversion_notice(
                pr_number=pr_number, head_sha=head_sha, audit=audit, explanations=explanations
            ),
            PostedRoundMetadata(
                flow="pr",
                role="summary",
                agent="Orchestrator",
                seat_binding=reviewer_seat_binding(config),
                round_number=round_number,
                subject=head_sha,
                prior_items=tuple(result),
                state="blocking",
                phase=EVIDENCE_CONVERSION_PHASE,
                evidence_conversion=audit,
                conversion_stall_snapshot=(dict(stall_snapshot) if stall_snapshot is not None else None),
                conversion_review_round=(round_number if source == "auto" else None),
                signed_evidence_references=_cumulative_references(signed_evidence_references),
                **_architecture_metadata_fields(config),
            ),
        ),
    )
    log(
        config,
        f"Round {round_number}: PR #{pr_number} converted risk-matrix row(s) "
        f"{', '.join(audit.row_ids)} to the operator evidence freeze at {head_sha} ({source})",
    )
    return EvidenceConversionOutcome(
        ledger=tuple(result), next_item_number=next_item_number, audit=audit
    )


def _prior_stall_snapshots(
    records: Sequence[PostedRoundRecord],
) -> dict[int, Mapping[str, object]]:
    """Review-round snapshots from coder and conversion records; the latest wins."""
    prior: dict[int, Mapping[str, object]] = {}
    for record in records:
        metadata = record.metadata
        if metadata.flow != "pr":
            continue
        if metadata.role == "coder" and metadata.evidence_stall is not None:
            prior[metadata.round_number - 1] = metadata.evidence_stall
        elif (
            metadata.phase == EVIDENCE_CONVERSION_PHASE
            and metadata.conversion_stall_snapshot is not None
        ):
            prior[metadata.round_number] = metadata.conversion_stall_snapshot
    return prior


def _capture_classifications_by_round(
    records: Sequence[PostedRoundRecord],
) -> dict[int, Mapping[str, object]]:
    """Admitted per-attempt classifications keyed by coder record round."""
    result: dict[int, Mapping[str, object]] = {}
    for record in records:
        metadata = record.metadata
        if (
            metadata.flow == "pr"
            and metadata.role == "coder"
            and metadata.risk_test_matrix_capture_classification is not None
        ):
            result[metadata.round_number] = metadata.risk_test_matrix_capture_classification
    return result


def _pr_evidence_stall_decision(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    round_number: int,
    head_sha: str | None,
    approved_plan_context: ApprovedPlanContext | None,
    open_items: Sequence[UnresolvedReviewItem],
    pr_checks: PullRequestChecks | None,
    configured_reviewers: Sequence[str] = (),
    next_item_number: int | None = None,
    signed_evidence_references: Sequence[SignedEvidenceReference] = (),
) -> EvidenceStallOutcome | None:
    """Classify this review round, convert eligible rows, then apply the stall stop.

    Evaluated on the ordinary dispatch path after the check-board snapshot and
    CI-failure reconciliation, before any coder invocation.  State comes only
    from orchestrator-owned records, with #1325 authority admitted from the
    authenticated actor alone.  Order (#1325): the current snapshot (with its
    bound attempt) is computed first; automatic conversion is evaluated and
    persisted next; only when nothing converted is the stall window evaluated,
    so an eligible conversion is never pre-empted by the stall stop.  Returns
    ``None`` when no applicable approved matrix exists. Live history failures
    propagate, including acquisition failures wrapped by PR-head observation.
    Raises ``HumanDecisionRequiredError`` (exit 4) when K consecutive
    qualifying rounds share one unsatisfied-row set.
    """
    if not _matrix_applies(approved_plan_context) or not head_sha:
        return None
    assert approved_plan_context is not None
    identity = approved_plan_context.risk_test_matrix_identity
    records = admitted_pr_records(runner, config, pr_number=pr_number)
    history_references, _audits = evidence_authority_from_records(records)
    references = _cumulative_references((*history_references, *signed_evidence_references))
    already = _evidence_conversion.converted_rows(open_items, matrix_identity=identity)
    bound = _head_bound_coder_record(records, head_sha)
    unsatisfied = _head_bound_unsatisfied_rows(
        records,
        head_sha,
        approved_plan_context,
        excluded_row_ids=already,
        signed_references=references,
    )
    snapshot = _evidence_stall.classify_round(
        review_round=round_number,
        review_head=head_sha,
        approved_identity=identity,
        open_items=open_items,
        unsatisfied=unsatisfied,
        checks=_evidence_stall_check_board(pr_checks),
        freeze_active=any(
            item.is_machine_obligation
            and item.obligation_kind == "human-exact-head-evidence"
            and item.lifecycle == "evidence_frozen"
            for item in open_items
        ),
        bound_attempt_round=(bound.metadata.round_number if bound is not None else None),
        waived_row_ids=waived_rows_at(head_sha),
    )
    prior = _prior_stall_snapshots(records)
    if (
        next_item_number is not None
        and config.pr_evidence_capture_attempts > 0
        and unsatisfied is not None
        and unsatisfied.reason is None
    ):
        rows = _evidence_conversion.auto_conversion_rows(
            snapshot,
            prior,
            _capture_classifications_by_round(records),
            config.pr_evidence_capture_attempts,
            identity,
            already,
        )
        if rows:
            conversion = _apply_evidence_conversion(
                runner,
                config,
                pr_number=pr_number,
                round_number=round_number,
                head_sha=head_sha,
                matrix_identity=identity,
                ledger=open_items,
                rows=rows,
                explanations=unsatisfied.rows,
                source="auto",
                next_item_number=next_item_number,
                configured_reviewers=configured_reviewers,
                stall_snapshot=snapshot.to_payload(),
                signed_evidence_references=references,
            )
            return EvidenceStallOutcome(snapshot.to_payload(), conversion)
    window = _evidence_stall.stall_window(snapshot, prior, config.pr_evidence_stall_rounds)
    if window.stop and unsatisfied is not None:
        log(
            config,
            f"Round {round_number}: PR #{pr_number} evidence-only stall for "
            f"{window.length} consecutive reviews; stopping for a human decision",
        )
        raise HumanDecisionRequiredError(
            render_evidence_stall_decision(
                pr_number, head_sha, identity, unsatisfied.rows, config.pr_evidence_stall_rounds,
                evidence=(bound.metadata.local_test_evidence if bound is not None else None),
                waiver_categories=categories_from_record(bound),
            )
        )
    return EvidenceStallOutcome(snapshot.to_payload())


def preflight_operator_evidence_conversion(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    comments: Sequence[object],
    head_sha: str | None,
    approved_plan_context: ApprovedPlanContext | None,
) -> None:
    """Read-only ``--pr-convert-evidence-rows`` validation before any PR write (#1325).

    Runs at entry, before board-change links, plan-handoff audits, recovery
    handoffs or any other startup write, from admitted history alone: the
    unsatisfied set bound to the live head (with admitted signed references
    overlaid), minus every row an admitted conversion audit already converted,
    and refusal while the latest record at the head is an evidence freeze.
    The round-start conversion re-validates against the reconciled ledger.
    """
    requested = tuple(config.pr_convert_evidence_rows)
    if not requested:
        return
    if not _matrix_applies(approved_plan_context):
        _evidence_conversion.validate_operator_conversion_rows(
            requested, unsatisfied_row_ids=None,
            reason="the approved plan has no applicable risk-test matrix",
        )
    assert approved_plan_context is not None
    if not head_sha:
        _evidence_conversion.validate_operator_conversion_rows(
            requested, unsatisfied_row_ids=None, reason="the live PR head is unknown"
        )
    assert head_sha is not None
    records = admitted_pr_records(runner, config, pr_number=pr_number, comments=comments, resume=True)
    identity = approved_plan_context.risk_test_matrix_identity
    from .review_scope import authority_records
    records = authority_records(records)
    at_head = [record for record in records if record.metadata.subject == head_sha]
    if at_head and at_head[-1].metadata.phase == EVIDENCE_FREEZE_PHASE:
        _evidence_conversion.validate_operator_conversion_rows(
            requested, unsatisfied_row_ids=None,
            reason="an exact-head evidence freeze is active; answer or release it first",
        )
    references, audits = evidence_authority_from_records(records)
    already = {
        row_id
        for audit in audits
        if audit.matrix_identity == identity
        for row_id in audit.row_ids
    }
    unsatisfied = _head_bound_unsatisfied_rows(
        records, head_sha, approved_plan_context,
        excluded_row_ids=already, signed_references=references,
    )
    if unsatisfied is None or unsatisfied.reason is not None:
        _evidence_conversion.validate_operator_conversion_rows(
            requested,
            unsatisfied_row_ids=None,
            reason=(
                "no coder record is bound to the live head"
                if unsatisfied is None
                else f"the head-bound evidence is unusable ({unsatisfied.reason})"
            ),
        )
    assert unsatisfied is not None
    _evidence_conversion.validate_operator_conversion_rows(
        requested, unsatisfied_row_ids=unsatisfied.row_ids, already_converted=already
    )


def _pr_operator_evidence_conversion(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    round_number: int,
    head_sha: str | None,
    approved_plan_context: ApprovedPlanContext | None,
    ledger: Sequence[UnresolvedReviewItem],
    next_item_number: int,
    configured_reviewers: Sequence[str],
    signed_evidence_references: Sequence[SignedEvidenceReference] = (),
) -> EvidenceConversionOutcome:
    """Apply ``--pr-convert-evidence-rows`` before any reviewer or coder (#1325).

    The named rows must all be in the unsatisfied set derived from the coder
    record bound to the live head, minus rows already converted.  Anything
    else raises before any agent runs and before anything is posted.
    """
    requested = tuple(config.pr_convert_evidence_rows)
    if not _matrix_applies(approved_plan_context):
        _evidence_conversion.validate_operator_conversion_rows(
            requested, unsatisfied_row_ids=None,
            reason="the approved plan has no applicable risk-test matrix",
        )
    assert approved_plan_context is not None
    identity = approved_plan_context.risk_test_matrix_identity
    if any(
        _is_evidence_obligation(item) and item.lifecycle == "evidence_frozen"
        for item in ledger
    ):
        _evidence_conversion.validate_operator_conversion_rows(
            requested, unsatisfied_row_ids=None,
            reason="an exact-head evidence freeze is active; answer or release it first",
        )
    if not head_sha:
        _evidence_conversion.validate_operator_conversion_rows(
            requested, unsatisfied_row_ids=None, reason="the live PR head is unknown"
        )
    assert head_sha is not None
    records = admitted_pr_records(runner, config, pr_number=pr_number)
    history_references, _audits = evidence_authority_from_records(records)
    references = _cumulative_references((*history_references, *signed_evidence_references))
    already = _evidence_conversion.converted_rows(ledger, matrix_identity=identity)
    unsatisfied = _head_bound_unsatisfied_rows(
        records,
        head_sha,
        approved_plan_context,
        excluded_row_ids=already,
        signed_references=references,
    )
    if unsatisfied is None or unsatisfied.reason is not None:
        _evidence_conversion.validate_operator_conversion_rows(
            requested,
            unsatisfied_row_ids=None,
            reason=(
                "no coder record is bound to the live head"
                if unsatisfied is None
                else f"the head-bound evidence is unusable ({unsatisfied.reason})"
            ),
        )
    assert unsatisfied is not None
    rows = _evidence_conversion.validate_operator_conversion_rows(
        requested, unsatisfied_row_ids=unsatisfied.row_ids, already_converted=already
    )
    return _apply_evidence_conversion(
        runner,
        config,
        pr_number=pr_number,
        round_number=round_number,
        head_sha=head_sha,
        matrix_identity=identity,
        ledger=ledger,
        rows={row_id: () for row_id in rows},
        explanations=unsatisfied.rows,
        source="operator",
        next_item_number=next_item_number,
        configured_reviewers=configured_reviewers,
        stall_snapshot=None,
        signed_evidence_references=references,
    )


def mint_signed_evidence_references(
    *,
    prior_items: Sequence[UnresolvedReviewItem],
    reconciled_items: Sequence[UnresolvedReviewItem],
    clearances: Sequence[tuple[str, str]],
    dispositions_by_item: Mapping[str, Sequence[object]],
    response_head: str | None,
    surfaced_requirement_ids: Sequence[str],
    freeze_signed_requirement_ids: Sequence[str] | None,
    round_number: int,
) -> tuple[SignedEvidenceReference, ...]:
    """Mint references for row-converted obligations cleared in this pass (#1325).

    Built in the same evidence-response pass, before any later freeze moves
    the signed-input baseline.  The signed-requirement set is the one
    surfaced to this pass minus the freeze record's; with nothing newly
    signed, or no freeze baseline, no reference is minted and the row stays
    unverified.
    """
    if response_head is None or freeze_signed_requirement_ids is None:
        return ()
    signed = sorted(set(surfaced_requirement_ids) - set(freeze_signed_requirement_ids))
    if not signed:
        return ()
    cleared = {identity for identity, head in clearances if head == response_head}
    prior_by_identity = {
        item.obligation_identity: item
        for item in prior_items
        if _is_row_converted_obligation(item)
        and item.lifecycle == "evidence_frozen"
        and item.candidate_head_sha == response_head
    }
    minted: list[SignedEvidenceReference] = []
    for item in reconciled_items:
        if (
            not _is_row_converted_obligation(item)
            or item.lifecycle != "cleared"
            or item.candidate_head_sha != response_head
            or item.obligation_identity not in cleared
            or item.obligation_identity not in prior_by_identity
        ):
            continue
        clearing = sorted(
            {
                getattr(disposition, "reviewer", "")
                for disposition in dispositions_by_item.get(item.item_id, ())
                if getattr(disposition, "disposition", None) == "resolved"
            }
            - {""}
        )
        if not clearing:
            continue
        minted.append(
            SignedEvidenceReference.build(
                matrix_identity=str(item.converted_matrix_identity),
                row_id=str(item.converted_row_id),
                head=response_head,
                obligation_identity=str(item.obligation_identity),
                obligation_item_id=item.item_id,
                owners=item.resolution_owners,
                signed_requirement_ids=signed,
                clearing_reviewers=clearing,
                cleared_round=round_number,
            )
        )
    return tuple(minted)


def freeze_signed_baseline(
    records: Sequence[PostedRoundRecord], head_sha: str | None
) -> tuple[str, ...] | None:
    """Signed-requirement IDs recorded by the newest freeze record at ``head_sha``."""
    if not head_sha:
        return None
    for record in reversed(records):
        metadata = record.metadata
        if (
            metadata.phase == EVIDENCE_FREEZE_PHASE
            and metadata.subject == head_sha
            and metadata.evidence_freeze is not None
            and metadata.evidence_freeze.valid
        ):
            return tuple(metadata.evidence_freeze.signed_requirement_ids_at_freeze)
    return None


def _conversion_repeat_round_number(metadata: PostedRoundMetadata) -> int | None:
    """The round an admitted conversion record reopens, if it names one.

    An auto conversion persists ``conversion_review_round``.  An operator
    conversion deliberately leaves it unset; its admitted audit and its own
    ``round_number`` identify the repeat instead (#1664), so the persisted
    encoding is unchanged.
    """
    if metadata.conversion_review_round is not None:
        return metadata.conversion_review_round
    audit = metadata.evidence_conversion
    if audit is not None and audit.source == "operator":
        return metadata.round_number
    return None


def conversion_repeat_round(
    records: Sequence[PostedRoundRecord], *, round_number: int, head_sha: str | None
) -> bool:
    """Whether a resumed round is an unfinished conversion repeat (#1325).

    True when the latest admitted conversion record names this round as its
    repeat round (``conversion_review_round`` for an auto conversion, the
    record's round for an admitted operator conversion, #1664) at the live
    head and no later admitted freeze, release, coder or closure record exists
    at that head (a later reconciliation or closed-incomplete record of the round
    ends the repeat, #2163).
    """
    from .round_closure import is_round_closure_boundary
    if not head_sha:
        return False
    conversion = next(
        (
            record
            for record in reversed(records)
            if record.metadata.phase == EVIDENCE_CONVERSION_PHASE
            and _conversion_repeat_round_number(record.metadata) is not None
        ),
        None,
    )
    if (
        conversion is None
        or _conversion_repeat_round_number(conversion.metadata) != round_number
        or conversion.metadata.subject != head_sha
    ):
        return False
    return not any(
        record.index > conversion.index
        and record.metadata.subject == head_sha
        and (
            record.metadata.phase in {EVIDENCE_FREEZE_PHASE, EVIDENCE_RELEASE_PHASE}
            or record.metadata.role == "coder"
            or (
                # A later reconciliation or closure of the round ends the repeat (#2163).
                (record.metadata.phase == "reconciliation" or is_round_closure_boundary(record.metadata))
                and record.metadata.round_number == round_number
            )
        )
        for record in records
    )


def latest_conversion_index(records: Sequence[PostedRoundRecord], *, head_sha: str | None) -> int:
    """Comment index of the newest admitted conversion record at ``head_sha`` (or -1)."""
    for record in reversed(records):
        if record.metadata.phase == EVIDENCE_CONVERSION_PHASE and record.metadata.subject == head_sha:
            return record.index
    return -1


@dataclass(frozen=True)
class ConversionVisibilityBoundary:
    """A trusted conversion record bounding same-round peer visibility (#1664).

    ``index`` is valid only in the comment history it was resolved from;
    ``key`` (author, creation time, body) locates the same comment in another
    history, which must resolve its own index.
    """

    index: int
    key: tuple[str | None, str | None, str | None]


def conversion_boundary_record(
    records: Sequence[PostedRoundRecord], *, round_number: int, head_sha: str | None
) -> PostedRoundRecord | None:
    """The newest admitted conversion record of ``round_number`` at ``head_sha``.

    ``records`` must already be admitted: a foreign-authored or audit-rejected
    conversion has lost its audit and never qualifies.
    """
    if not head_sha:
        return None
    return next(
        (
            record
            for record in reversed(records)
            if record.metadata.flow == "pr"
            and record.metadata.role == "summary"
            and record.metadata.phase == EVIDENCE_CONVERSION_PHASE
            and record.metadata.round_number == round_number
            and record.metadata.subject == head_sha
            and record.metadata.evidence_conversion is not None
        ),
        None,
    )


def comment_identity_key(comment: object) -> tuple[str | None, str | None, str | None]:
    """Stable identity of a comment across GraphQL and REST histories."""
    author = getattr(comment, "author", None)
    return (
        strip_bot_login_suffix(author) if author is not None else None,
        getattr(comment, "created_at", None),
        getattr(comment, "body", None),
    )


def conversion_boundary_candidate_present(
    comments: Sequence[object], *, round_number: int, head_sha: str | None
) -> bool:
    """Whether ``comments`` hold an unadmitted conversion record of this round and head.

    Pure: no identity read.  Lets the guard tell a conversion boundary that
    could not be admitted from a round with no conversion record (#1676).
    """
    try:
        raw = _extract_round_metadata_records(tuple(comments), flow="pr")
    except PrRoundHistoryError:
        raise
    except AgentLoopError:
        return False
    return any(
        record.metadata.phase == EVIDENCE_CONVERSION_PHASE
        and record.metadata.round_number == round_number
        and record.metadata.subject == head_sha
        for record in raw
    )


def conversion_visibility_boundary(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    comments: Sequence[object],
    round_number: int,
    head_sha: str | None,
) -> ConversionVisibilityBoundary | None:
    """Resolve the trusted conversion boundary in exactly this comment history (#1664).

    Publications at or before the boundary belong to the pre-conversion pass,
    which the conversion repeat reads through the converted ledger, so they
    are not same-round peers.  Admission runs over ``comments`` itself; an
    undecodable history, a failed or incomplete identity read, or a
    foreign-authored or audit-rejected record yields ``None`` and the guard
    keeps its ordinary refusal.
    """
    comments = tuple(comments)
    if not conversion_boundary_candidate_present(
        comments, round_number=round_number, head_sha=head_sha
    ):
        # No candidate: nothing to admit, so no identity read is made.
        return None
    try:
        records, _complete = admitted_pr_records_status(
            runner, config, pr_number=pr_number, comments=comments
        )
    except PrRoundHistoryError:
        raise
    except AgentLoopError:
        return None
    record = conversion_boundary_record(records, round_number=round_number, head_sha=head_sha)
    if record is None or not 0 <= record.index < len(comments):
        return None
    return ConversionVisibilityBoundary(
        index=record.index, key=comment_identity_key(comments[record.index])
    )


def resolve_conversion_closure_boundary(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    comments: Sequence[object],
    round_number: int,
    head_sha: str | None,
    own_conversion: PostedRoundMetadata | None = None,
    own_conversion_refresh_failed: bool = False,
) -> int | None:
    """The one conversion boundary for every closure decision in a repeat (#2163).

    Resolved from exactly ``comments``: an admitted conversion record returns
    its index, and only later publications count.  No candidate (none, or a
    foreign-authored comment whose protocol body admission strips) returns
    ``None``: every same-round publication counts, so no peer is hidden and no
    commenter can hold the run.  A candidate that is present but cannot be
    admitted raises the retryable :class:`RoundStateReadError`.  This
    invocation's own conversion is placed only when the refresh after posting
    it failed, at the position the visibility snapshot gives it (after every
    snapshot record); it cannot be placed without a matching own record.
    """
    from .round_closure_writer import UNRESOLVED_CONVERSION_BOUNDARY_DETAIL, round_state_read_error

    def unresolved(detail: str) -> Exception:
        return round_state_read_error(surface="pr", number=pr_number, round_number=round_number, detail=detail)

    comments = tuple(comments)
    boundary = conversion_visibility_boundary(
        runner, config, pr_number=pr_number, comments=comments, round_number=round_number, head_sha=head_sha,
    )
    if boundary is not None:
        return boundary.index
    if conversion_boundary_candidate_present(comments, round_number=round_number, head_sha=head_sha):
        raise unresolved(UNRESOLVED_CONVERSION_BOUNDARY_DETAIL)
    if not own_conversion_refresh_failed:
        return None
    if own_conversion is None or own_conversion.round_number != round_number or own_conversion.subject != head_sha:
        raise unresolved(
            "this invocation's own evidence-conversion record is missing from the comment snapshot "
            "and could not be placed in it; inspect the conversion record if reads were healthy"
        )
    try:
        top = max((record.index for record in _extract_round_metadata_records(comments, flow="pr")), default=-1)
    except PrRoundHistoryError:
        raise
    except AgentLoopError as exc:
        raise unresolved(f"the comment snapshot could not be decoded ({exc})") from exc
    return max(len(comments), top + 1)


def pre_conversion_only_reviewers(
    records: Sequence[PostedRoundRecord], *, round_number: int, head_sha: str | None,
    boundary: int, names: Sequence[str], spool: object,
) -> set[str]:
    """Reviewers whose round-N publications all precede the conversion boundary (#2163).

    A reviewer with a later record, or whose spool publication began (or may
    have: legacy or malformed), stays a publication; so does one with no
    GitHub record yet, whose publication is unrecorded or in flight.
    """
    from .round_visibility import same_round_public_publications

    indexes: dict[str, list[int]] = {}
    for record in same_round_public_publications(
        records, flow="pr", round_number=round_number, subject=str(head_sha), reviewer_names=names,
    ):
        indexes.setdefault(record.metadata.agent, []).append(record.index)
    return {
        name for name, found in indexes.items()
        if max(found) <= boundary
        and spool.publication_state(name) not in {"began", "legacy", "malformed"}  # type: ignore[attr-defined]
    }


def round_evidence_authority_records(
    runner: Runner,
    config: AgentLoopConfig,
    *,
    pr_number: int,
    comments: Sequence[object],
    ledger: Sequence[UnresolvedReviewItem],
    force: bool = False,
) -> tuple[tuple[PostedRoundRecord, ...], bool]:
    """Admitted records for round-start reconciliation and the review overlay.

    Also returns whether the authority history was fully available.

    Admission precedes the content-dependent authority probe. Without converted
    obligations this helper retains its historical empty-overlay behavior.
    """
    records, complete = admitted_pr_records_status(runner, config, pr_number=pr_number, comments=comments)
    if not (force or any(_is_row_converted_obligation(item) for item in ledger)
            or any(record.metadata.phase == EVIDENCE_CONVERSION_PHASE
                   or record.metadata.signed_evidence_references for record in records)):
        return (), complete
    return records, complete


# Plain PR pre-panel stop diagnostic; history_export recognizes posted stops by it.
PR_SCHEDULING_DIAGNOSTIC_TEMPLATE = "PR review scheduling diagnostic ({label}): {message}"


def render_pr_scheduling_diagnostic(label: str, message: str) -> str:
    """The exact body ``stop_pre_panel`` posts."""
    return PR_SCHEDULING_DIAGNOSTIC_TEMPLATE.format(label=label, message=message)


# Public size bound for a posted PR human-decision diagnostic (#1640): well
# under the transport's plain-body limit, so carrier neutralization and host
# footers cannot push it into RoundCommentOverflowError.
PR_HUMAN_DECISION_DIAGNOSTIC_LIMIT = 40_000


def _pr_human_decision_omission_note(omitted: int) -> str:
    return (
        f"… ({omitted} characters of detail omitted from this diagnostic; the full text is "
        "in the CLI output of this run)"
    )


def render_pr_human_decision_diagnostic(label: str, message: str) -> str:
    """The PR scheduling diagnostic for a human-decision stop, bounded in size.

    Within :data:`PR_HUMAN_DECISION_DIAGNOSTIC_LIMIT` this is exactly
    :func:`render_pr_scheduling_diagnostic`.  Otherwise the template, the first
    line and as many following whole lines as fit are kept verbatim, then an
    omission note.  A three-part message (#2069) is bounded inside its 'what'
    part, so the 'To clear' and 'Safe to automate' lines still end the body.
    The raised exception and the CLI text are never bounded.
    """
    full = render_pr_scheduling_diagnostic(label, message)
    if len(full) <= PR_HUMAN_DECISION_DIAGNOSTIC_LIMIT:
        return full
    prefix = render_pr_scheduling_diagnostic(label, "")
    body, tail = message, ""
    if parse_human_decision(message) is not None:
        what, clear_line, automate_line = message.rsplit("\n", 2)
        if len(clear_line) + len(automate_line) < PR_HUMAN_DECISION_DIAGNOSTIC_LIMIT // 4:
            body, tail = what, f"\n{clear_line}\n{automate_line}"
    # The note's digit count can only shrink from this upper bound.
    reserve = len("\n" + _pr_human_decision_omission_note(len(body))) + len(tail)
    budget = max(PR_HUMAN_DECISION_DIAGNOSTIC_LIMIT - len(prefix) - reserve, 0)
    first, *rest = body.split("\n")
    if len(first) > budget:
        kept = first[:budget]
    else:
        kept = first
        for line in rest:
            if len(kept) + 1 + len(line) > budget:
                break
            kept += "\n" + line
    return prefix + kept + "\n" + _pr_human_decision_omission_note(len(body) - len(kept)) + tail




def _managed_v1_dispatch_records(managed_ci) -> tuple:
    """This process's own managed v1 dispatches, for the coder-turn audit (#1414)."""
    if managed_ci is None or managed_ci.protocol_version != 1:
        return ()
    return tuple(managed_ci.v1_dispatch_records)


def _reconciliation_dispositions_by_item(
    reconciliation: PostedRoundMetadata,
) -> dict[str, list[ReviewItemDisposition]]:
    """Round dispositions keyed by carried item, as the round end built them.

    A disposition naming an item the reconciliation did not carry cannot be
    replayed faithfully, so it refuses instead of silently losing ledger state.
    """
    by_item: dict[str, list[ReviewItemDisposition]] = {
        item.item_id: [] for item in reconciliation.prior_items
    }
    for disposition in reconciliation.dispositions:
        if disposition.item_id not in by_item:
            raise AgentLoopError(
                f"PR round {reconciliation.round_number} reconciliation at "
                f"{reconciliation.subject} records a disposition for {disposition.item_id}, "
                "which its carried ledger does not hold; refusing to settle the closed "
                "round. No agent was invoked."
            )
        by_item[disposition.item_id].append(disposition)
    return by_item


def _stop_for_human_decision(
    runner: Runner, *, config: AgentLoopConfig, pr_number: int,
    exc: HumanDecisionRequiredError, round_number: int, post_comment: Callable,
) -> NoReturn:
    """Post a best-effort PR scheduling diagnostic, then re-raise ``exc`` (#1640).

    Plain audit text only, never state: resume re-derives these stops
    from round records.  A failed post never changes the stop or exit 4.
    """
    message = str(exc)
    log(config, f"Round {round_number}: {message}")
    try:
        post_comment(
            runner,
            config=config,
            pr_number=pr_number,
            body=render_pr_human_decision_diagnostic(f"round {round_number}", message),
        )
    except (AgentLoopError, OSError) as post_error:
        log(
            config,
            "Warning: could not post the human-decision diagnostic to "
            f"PR #{pr_number} ({type(post_error).__name__}: {post_error}); "
            "the stop stands.",
        )
    raise exc


def _record_failed_acknowledgement(
    runner, *, config, pr_number, items, source_round, missing_reviewers,
    subject, bound_metadata, post_comment,
):
    """Upsert and durably publish exhausted PR acknowledgement repair."""
    from .unresolved_items import _upsert_human_requirements_ack_item
    from .round_metadata import (
        _attach_round_metadata,
    )

    items = _upsert_human_requirements_ack_item(
        items, source_round=source_round,
        text=(
            f"Reviewer(s) {', '.join(missing_reviewers)} approved without "
            "acknowledging the signed human requirements. Coder must address the "
            "coder-owned signed human requirements surfaced in its prompt; each "
            "required reviewer must explicitly acknowledge the in-scope signed "
            "requirements at the current head (under --pr-human-evidence freeze, those "
            "not routed to human-only, evidence-only or superseded; otherwise all of them). "
            "Reviewer-owned (evidence-only/human-only/superseded) signed requirements are not "
            "coder work and need no coder disposition."
        ),
    )
    post_comment(
        runner, config=config, pr_number=pr_number,
        body=_attach_round_metadata(
            "Signed human requirements acknowledgement remains pending.",
            bound_metadata(
                flow="pr", role="summary", agent="Orchestrator",
                round_number=source_round, subject=subject, prior_items=tuple(items),
                phase="acknowledgement-repair-failed",
            ),
        ),
    )
    return items


def local_test_failure_context(runner: object, config: object) -> str:
    """Local-only rerun block for the live unsuperseded failures (issue #1999).

    Built from the runner's live reconciliation and its private rerun
    catalog; never posted.  Empty when there is nothing to report.
    """
    from .local_test_evidence import LocalTestEvidence
    from .local_test_rerun import RerunCatalog, unsuperseded_failure_rerun_block
    from .test_runtime import resolve_wrapper_prefix
    from .workdirs import active_workdir

    evidence = getattr(runner, "last_reconciled_local_test_evidence", None)
    if not isinstance(evidence, LocalTestEvidence):
        return ""
    catalog = getattr(runner, "rerun_catalog", None)
    return unsuperseded_failure_rerun_block(
        evidence,
        catalog if isinstance(catalog, RerunCatalog) else None,
        active_workdir(config),
        resolve_wrapper_prefix(),
    )
