"""The PR review loop entry point.

Extracted from ``orchestrator.py`` as a pure move (#1181, #1200); the
orchestrator re-exports every name defined here.
"""

from __future__ import annotations
from .native_evidence import known_pr_heads, restore_for_new_input, publication_dispositions, native_history

from .pr_head_sync import get_observed_pr_review_context, PrHeadObservationError, observe_pr_head, explain_pr_head_recovery, diagnostic_origin

from .review_scope import is_complete_code_review, authority_records, is_visual_item, is_visual_review
from .capture_dispatch import narrow_capture_scopes, scoped_review_items, scoped_validator, select_capture_reviewers, capture_review_recovery, is_resumable_capture_review
from .converted_capture import recovery_capture, capture_feedback, recheck_capture, capture_review_context, admitted_capture_history
from .pr_restart import checkpoint_restart, review_inputs_changed
from .review_rounds import _normalize_evidence_only_approval
from .managed_ci_reconciliation import (
    observe_repair_result, reconcile_repair_checkpoint, historical_outcome,
    historical_qualification_fields, require_repair_handoff_failure, refresh_repair_reference,
)

import datetime
import hashlib
import shlex
import sys
import time
from collections.abc import Callable, Collection, Sequence
from dataclasses import replace as dataclasses_replace
from typing import NoReturn
from .agents.base import AgentName
from .agents.registry import agent_display_name
from .workdir_claims import claimed_run
from .config import (
    AgentLoopConfig,
    ensure_agent_workdirs,
    github_bootstrap_cwd,
    resolve_base_branch,
    reviewers,
    resolve_invocation,
    sync_coder_pr_before_validation,
    sync_reviewer_pr_before_review,
)
from .board_amendment import (
    amendment_audit_already_posted,
    amendment_summary_line,
    apply_board_amendment_to_ledger,
    collect_reviewer_board_amendments,
    predates_restoration,
    reject_misplaced_pr_amendments,
    render_amendment_audit_comment,
    require_amendment_activation,
)
from .plan_verification import (
    board_change_audit_already_posted,
    board_change_digest,
    board_change_payload,
    derive_plan_verification_context,
    plan_verification_inputs,
    render_board_change_audit,
)
from .reviewer_floor import board_floor_enabled
from .board_change import (
    pre_epoch_panel_items,
    board_reentry_round,
    name_agents,
    identity_agents,
    carried_secondary_obligations,
    carry_over_anchor_round,
    board_anchor,
    comments_bear_board_change_links,
    link_already_posted,
    render_board_change_link,
    stamp_for_lineage,
    identity_from_config,
)
from .pr_board_state import (
    authenticate_named_legacy_pr_entry,
    check_lineage_floor,
    qualification_board_check,
    resolve_pr_board_state,
    resolve_pr_owning_issue,
)
from .round_closure import is_round_closed_incomplete, restore_closure_evidence_obligations
from .round_state import (
    canonical_deferred_history_items,
    drop_inert_post_reconciliation_checkpoints,
    startup_force_full_latch,
)
from .round_metadata import reset_pr_board_stamp, set_pr_board_stamp, reset_human_checks_stamp, set_human_checks_stamp
from .failed_seats import describe_failed_seats, failed_seat_continuation_allowed, finalization_wording, force_select_failed_seats, peer_blocked_settlement, pending_failed_seat_retries
from .human_evidence_mode import HUMAN_CHECKS_FLOW, HumanEvidenceRun, known_pending_human_items
from .reviewer_seats import PlanHandoffBoard, resolve_plan_handoff_board
from .decomposition import (
    _decode_json_payload,
    approved_plan_hash,
    find_existing_decomposition,
    find_latest_one_shot_impl_handoff,
    normalize_execution_recommendation,
    risk_matrix_row_ids_for_owner,
    recover_execution_recommendation,
    EXECUTION_TOPOLOGY_SOURCE,
    find_existing_topology_checkpoint,
    find_phase_implementation_handoffs_for_parent,
    PHASE_IDENTITY_MARKER_RE,
    phase_identity,
    collect_child_disposition_overrides,
    reconcile_handoff_disposition,
)
from .protocol import (
    EXECUTION_DISPOSITION_DIRECT,
    EXECUTION_DISPOSITION_PLANNING,
)
from .evidence_stall import approved_matrix_row_ids
from . import evidence_waiver
from .evidence_conversion import capture_classification_payload
from .pr_round_errors import PrRoundHistoryError
from .errors import (
    AgentInvocationError,
    AgentLoopError,
    AgentSettingsLockWaitTimeout,
    AntigravityTurnRegistryUnavailable,
    HumanDecisionRequiredError,
    QuotaResetExceededError,
)
from .expected_closure import (
    reject_parent_from_contract,
    adopt_recorded_keep_open,
    resolve_direct_contract,
    resolve_issue_contract,
)
from .github import (
    coder_turn_dispatch_audit_note,
    publish_rejected_coder_turn_dispatch_audit,
    IssueContext,
    PullRequestMetadata,
    PullRequestChecks,
    PullRequestMergeability,
    PullRequestReviewContext,
    get_issue_context,
    get_pr_mergeability,
    get_pr_review_context,
    parse_linked_issue_numbers,
    get_pr_checks,
    post_pr_comment,
    post_trusted_pr_comment,
    read_rest_issue_comments,
    round_publication,
    reject_forged_protocol_markers,
    validate_open_issue,
    validate_open_pr,
    validate_pr_expected_closing_issues,
    watch_pr_checks,
    PlumbingRerunState,
    observation_is_stale,
    observation_run_urls,
    rerun_ordinary_failed_jobs,
)
from .issue_pr_handoff import (
    find_latest_issue_pr_handoff,
    post_issue_pr_handoff_comment,
    require_pr_metadata_for_handoff,
)
from .pr_contract import (
    find_latest_pr_contract,
    format_pr_contract_comment,
    make_pr_contract,
)
from .split_materialization import (
    SPLIT_CHILD_MARKER_RE,
    find_existing_split_stage_handoff,
)
from .logging import log
from .memory import prepare_agent_memory
from .managed_ci_types import AuthenticatedManagedResume, AuthenticatedIssueCreatedHandoff, OrdinaryRecoveryCapability
from .managed_ci_status import FINAL_CONTEXT
from .managed_ci_tuple import MANAGED_LABEL
from .managed_ci import (
    activate_managed_ci,
    managed_ci_attachment_matches_head,
    release_stale_managed_ci_attachment,
    authenticate_source_managed_resume,
    dispatch_final_qualification,
    intermediate_managed_checks,
    managed_label_present,
    publish_manual_v2_qualification,
    prepare_v2_merge,
    publish_round_readiness,
    release_adopted_managed_ci,
    release_retained_managed_label,
    revalidate_adopted_managed_ci,
    wait_for_final_qualification,
    classify_managed_board,
    classify_managed_jobs,
    format_failed_jobs,
    managed_run_url,
    plumbing_check_names,
    rerun_managed_attempt,
)
from .managed_ci_authorization import (
    authorize_fresh_issue_created_resume,
    find_actor_round_metadata_comment_ids,
    publish_issue_created_continuity_authorization,
    rejected_recovery_correlation_inputs,
    revalidate_issue_created_handoff,
    recover_issue_created_handoff,
)
from .managed_ci_recovery_commands import render_managed_ci_resume_command
from .managed_ci_source_authorization import publish_source_continuity, source_recovery_advice
from .managed_pr import (
    recover_managed_pr_origin,
    validate_managed_pr_body,
)
from .migrations import validate_pr_migration_topology
from .finding_history import (
    PHASE_PR as _HISTORY_PHASE_PR,
    FindingHistoryLedger,
    log_declared_generalization,
)
from .prompt_support import CompactPriorContext, CompactPrReviewTailContext, format_agent_list, render_coder_human_requirements_prompt_context
from .prompts import (
    build_followup_prompt,
    build_merge_conflict_prompt,
    build_review_prompt,
    build_same_pr_followup_prompt,
)
from .protocol import (
    ParsedPlanReview,
    ParsedReview,
    ReviewItemDisposition,
    StructuredCoderFollowup,
    UnresolvedReviewItem,
    human_requirements_resolved,
    parse_agent_state,
    parse_structured_pr_review,
    review_freeform_summary_text,
)
from .protocol_risk import SignedEvidenceReference
from .protocol import parse_review
from .runner import Runner
from .salvage import SalvageContext
from .usage import RunUsageContext
from .workdirs import active_workdir
from .worktree_hints import dependency_remedy
from .workdir_guard import (
    validate_response_tests_within_workdir,
    validate_test_observation_citations_within_workdir,
)
from .checks import (
    _ci_infrastructure_details,
    _format_ci_infrastructure_comment,
    _format_pr_checks_comment,
    _ci_infrastructure_stop_message,
    _pending_ci_status_summary,
    _pending_ci_stop_guidance,
    _pending_ci_stop_message,
    approved_stop_draft_notice,
    ci_watch_passed_summary,
    completed_failure_snapshot,
    conflict_round_ci_failure_context,
    incomplete_review_ci_lines,
    manual_qualification_merge_guidance,
    final_context_state_line,
    _pr_check_blocking_review,
    _pr_check_details,
    run_optional_tests,
    run_pre_review_tests,
)
from .ci_health import (
    CiInfrastructureStall,
    WatchFailureClass,
    classify_watch_failure,
    is_wholly_infrastructure_blocked,
)
from .local_test_evidence import (
    tool_identity_clause,
    unsuperseded_receipts_sentence,
)
from .comment_rendering import (
    add_coder_followup_head_unchanged_notice,
    normalize_freeform_signature,
    same_model_panel_note,
    render_public_agent_comment,
    resolve_matrix_evidence_render,
)
from .coder_comment_budget import admitted_evidence_heads, bounded_coder_round_comment
from .coder_followup_degradation import CoderFollowupRecovery
from .followups import (
    _approved_followup_from_unresolved_item,
    _publish_approved_followups,
)
from .round_metadata import (
    bound_failed_reviewer_seats,
    ApprovedPlanContext,
    EVIDENCE_CONVERSION_PHASE,
    EVIDENCE_FREEZE_PHASE,
    EVIDENCE_RELEASE_PHASE,
    EVIDENCE_RESPONSE_PHASE,
    PostedRoundMetadata,
    _is_followup_dispatch_head,
    PostedRoundRecord,
    ResumedReviewRound,
    _attach_round_metadata,
    scope_approved_plan_matrix,
)
from .qualification_checkpoint import QualificationCheckpoint
from .round_state import (
    _extract_round_metadata_records,
    _prior_item_ledger_signature,
    _scheduler_item_ledger_signature,
    _resume_plan_round,
    make_approved_plan_context,
    recover_approved_plan_context,
    _resume_pr_round,
)
from .code_approval import _latest_pr_approved_reviews_for_head
from .protocol_markers import TrustedBody
from .review_scheduling import (
    PrePanelSafetyError,
    SchedulerSnapshot,
    TransitionClassification,
    make_contract,
    policy_capabilities,
    pre_panel_safety_message,
    select_reviewers,
    undecodable_history_message,
)
from .round_closure_writer import (
    RoundIncompleteSignal, RoundStateReadError, classify_round_reviewers, close_incomplete_round, closure_carried_items, closure_round_limit_note, decide_round_closure,
    excluded_incomplete_round_route, excluded_route_stop, impending_opening_source, mint_pr_review_items, pr_published_review, pr_records_blocking_summary,
)
from .round_visibility import (
    latest_round_checkpoint_index,
    same_round_public_publications,
    visible_peer_names,
)
from .legacy_machine_items import consumed_acknowledgement_disposition
from .dispute_release import carries_dispute, round_dispute_release, stop_for_held_disputes
from .unresolved_items import (
    preserve_failed_seat_items,
    ClearedItemProgress,
    HUMAN_REQUIREMENTS_ACK_ITEM_ID,
    MERGE_CONFLICT_ITEM_ID,
    _apply_dispute_evidence,
    _apply_unresolved_item_dispositions,
    _collect_prior_compact_summaries,
    bound_compact_prior_summaries,
    _clear_human_requirements_ack_item,
    _format_same_pr_unresolved_items,
    format_coder_followup_context,
    _next_unresolved_item,
    _advance_machine_obligations_for_head,
    _clear_machine_obligations,
    _is_machine_obligation,
    _machine_obligation_is_revalidation_candidate,
    _set_machine_obligation_lifecycle,
    _upsert_machine_obligation,
    _reconcile_merge_conflict_item,
    _record_prior_item_disposition,
    _reconcile_human_requirements_ack_item,
    select_coder_followup_items,
    excluded_coder_followup_item_ids,
    _frozen_evidence_obligations,
    _is_evidence_obligation,
    _pending_evidence_obligations,
    _upsert_evidence_obligation,
    release_evidence_freeze,
    _validate_coder_followup_response,
    _validate_review_response,
)
from .agent_failure import (
    PR_FOLLOWUP_SALVAGE_SCOPE,
    ValidatedAgentResponse,
    _metadata_identity_fields,
    _capture_agent_invocation,
)
from .architecture_contract import (
    _freeze_prompt_architecture,
    _architecture_metadata_fields,
    ignored_disposition_metadata_fields,
    _test_observation_degradation_fields,
    _latest_pr_architecture_observation,
    _architecture_and_test_observation_mode_validators,
    _architecture_mode_validators,
    _architecture_document_paths_hook,
    _resumed_review_architecture,
)
from .validated_agent import (
    _new_usage_context,
    _begin_run_telemetry,
    _end_run_telemetry,
    _persist_usage_summary,
    _run_validated_agent,
)
from .risk_coverage_map import (
    coverage_map_applies,
    extract_coverage_map_section,
    render_coverage_map,
)
from .pr_census_stop import census_limitation_context, census_only_stop_decision
from .response_validation import (
    _current_test_turn_observations,
    _derive_authenticated_risk_evidence_for_coder,
    coder_carry_forward_inputs,
    final_risk_coverage_assessment,
    _build_requirements_context,
    _surfaced_reviewer_requirement_ids,
    _reviewer_requirement_identity_ids,
    _reviewer_requirement_coverage_matches,
    _resumed_pr_reviewer_matches_requirements, posted_review_rejection_reason,
    _drop_repeated_carried_future_followups,
    _validate_followup_workdir_report,
)
from .panel_evidence import (
    PrPanelEvidence,
    _derive_pr_panel_evidence,
    _pr_record_is_panel_qualified,
    _describe_superseded_prepanel_review,
    _superseded_prepanel_review,
    _scheduler_recorded_force_full,
    _board_amendment_template,
    _board_amendment_route_clause,
    _require_handoff_plan_growth_verdict,
    _require_complete_canonical_plan_approval,
)
from .review_rounds import (
    _is_pending_ci_only_review,
    _normalize_approval_gated_managed_ci_review,
    _coder_infrastructure_stall_notice,
    _is_infrastructure_ci_only_review,
    _should_record_new_blocking_item,
    _is_incomplete_pr_review,
    _describe_pr_review_outcome,
    _format_incomplete_pr_review_comment,
    _unavailable_reviewer_remedy,
    _unavailable_reviewer_amendment_advisory,
    _round_ledger_may_be_incomplete,
    _round_resolved_history_item_ids,
    _post_round_resolved_history_item_ids,
    _ReviewerTurnResult,
    _review_round_spool,
    _replay_spooled_review,
    _preflight_spooled_publications,
    _incomplete_pr_review_error,
    _refuse_partial_round_before_sequential_turns,
    _same_round_replay_or_invoke,
    _launch_reviewer_turns,
    _ensure_parallel_reviewer_workdirs,
)
from .execution_policy import (
    _extract_current_expected_closing_issue_ids,
    _child_resume_hint,
    _record_staged_parent_completion_after_merge,
    _infer_staged_parent_issue,
)
from .child_plan_binding import (
    _PlanningChildBinding,
    _derive_managed_ci_parent_context,
    _interrupted_managed_resume_hint,
    _managed_ci_plan_recovery_remedy,
    _managed_ci_retired_plan_hashes,
    _require_admissible_pr_child_plan,
    _reject_pending_child_plan_supersession,
)
from .pr_loop_support import (
    _reconciliation_dispositions_by_item,
    PR_SCHEDULING_DIAGNOSTIC_TEMPLATE,
    PR_HUMAN_DECISION_DIAGNOSTIC_LIMIT,
    render_pr_scheduling_diagnostic,
    render_pr_human_decision_diagnostic,
    _pr_human_decision_omission_note,
    _stop_for_human_decision,
    _managed_v1_dispatch_records,
    ExactHeadCiProof,
    _pr_dispatch_convergence,
    _pr_round_start_no_progress,
    _pr_step_back_sweep_contexts,
    _pr_step_back_tracked_reviewers,
    _merge_with_exact_head_proof,
    _read_assigned_workdir_head,
    render_followup_local_test_evidence,
    acquisition_uncited_receipts,
    local_test_failure_context as _local_test_failure_context,
    _coder_followup_head_log,
    _coder_followup_review_context,
    _reviewer_summary_context,
    _stop_on_terminal_without_status,
    _stop_on_ci_plumbing_failure,
    _pr_followup_source_context,
    _stop_after_ci_watch_timeout,
    _scheduler_obligations,
    _partition_unresolved_items,
    _log_coder_followup_dispatch,
    _machine_obligation_checkpoint,
    _record_failed_acknowledgement,
    _qualification_digest,
    _qualification_checkpoint_review_identity_matches,
    _managed_checkpoint_needs_fresh_attempt,
    approved_pr_reopen_hint,
    _publish_sub_item_progress,
    _sub_item_progress_block,
    _round_limit_diagnostic,
    _single_line_diagnostic,
    _ensure_finalization_ready,
    _RepeatableRoundSequence,
    _evidence_barrier_note,
    _append_evidence_barrier_note,
    _evidence_freeze_diagnostic,
    _publish_evidence_freeze,
    _pr_evidence_stall_decision,
    _pr_operator_evidence_conversion,
    _reconcile_converted_evidence,
    _cumulative_references,
    _evidence_gate_needed,
    admitted_pr_records,
    preflight_operator_evidence_conversion,
    round_evidence_authority_records,
    conversion_repeat_round,
    conversion_boundary_candidate_present,
    conversion_visibility_boundary,
    pre_conversion_only_reviewers,
    resolve_conversion_closure_boundary,
    evidence_authority_from_records,
    freeze_signed_baseline,
    latest_conversion_index,
    mint_signed_evidence_references,
    _publish_evidence_release,
    _evidence_freeze_gate,
    _refuse_dispatch_while_evidence_frozen,
    _is_evidence_only_blocking_review,
    _evidence_review_context,
    _finalize_ordinary_recovery_checked,
    _mergeability_for_unreadable_protection,
    _ordinary_snapshot_nonauthority_reason,
    _ordinary_checks_snapshot_is_authoritative,
    _managed_success_supersedes_ordinary_checks,
    _persist_qualification_checkpoint,
    _resume_pr_round_admitted,
    _cached_trusted_actor,
    _visibility_snapshot,
    _latest_pr_reviewer_records,
    _reviewer_needs_fresh_context,
    _reviewer_history_is_reconstructible,
    _returning_reviewer_context,
    _observe_pr_transition,
    _pr_contract_drift_error,
    _post_reduced_board_completion_note,
    _pr_amendment_start_round, _pr_amendment_activation_template,
    _managed_binding_retired_plan_hashes,
    _managed_binding_protection_mode,
    _pr_amendment_plan_board_hint,
    _fresh_pr_qualification_snapshot,
    _preserve_issue_created_managed_suppression,
    _recover_managed_ci_approved_plan,
)


from .pr_loop_decisions import (
    missing_acknowledgement_reviewers,
    release_revalidation,
    _classify_pr_reviewer_prelaunch,
    _settle_pr_round_ledger,
    _route_post_approval_ci_failure,
    _plumbing_rerun_decision,
    _plumbing_observation_lines,
)


from .pr_board_entry import _enforce_pr_board_floor

from .pr_plan_recovery import _admitted_plan_comments, _canonical_plan_without_handoff
from .plan_implementation_notes import attach_plan_implementation_notes


from .requirement_evidence import CLASSIFICATION_INVOKE_OPTIONS, acknowledgement_scope, run_review_with_acknowledgement, historical_projection, historical_superseded_ids, classify_review, project, reviewer_owned_ids, superseded_ids, validate_associations
def _entry_plan_handoff_board(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_context: PullRequestReviewContext,
    pr_number: int,
    issue_context: IssueContext | None,
    parent_issue_context: IssueContext | None,
    approved_plan_context: ApprovedPlanContext | None,
    managed_ci_issue_number: int | None,
) -> PlanHandoffBoard | None:
    """Resolve the exact approved-plan board read-only before any PR write."""
    def recorded_primary_issue_number() -> int | None:
        recorded = find_latest_pr_contract(
            pr_context.comments, repository=config.repo, pr_number=pr_number,
        )
        return recorded.primary_issue_number if recorded is not None else None

    resolved = resolve_pr_owning_issue(
        config,
        caller_issue_number=issue_context.number if issue_context is not None else None,
        managed_ci_issue_number=managed_ci_issue_number,
        head_branch=pr_context.metadata.head_branch,
        recorded_primary_issue_number=recorded_primary_issue_number,
        pr_body=pr_context.metadata.body,
    )
    fresh_scope_number = resolved.fresh_scope_number
    branch_number = resolved.branch_issue_number
    ordinary_managed_recovery = resolved.ordinary_managed_recovery
    owning_number = resolved.owning_issue_number
    if owning_number is None:
        return None
    # Canonical-plan recovery requires managed-CI scope.
    canonical_recovery_scope = (
        config.managed_ci_fresh_authorization and fresh_scope_number == owning_number
    ) or (ordinary_managed_recovery and branch_number == owning_number)
    owning = get_issue_context(runner, config=config, issue_number=owning_number)
    if approved_plan_context is not None:
        plan_hash: str | None = approved_plan_context.plan_hash
        plan_subject = approved_plan_context.plan_subject
    else:
        handoff = find_latest_issue_pr_handoff(
            owning.comments, issue_number=owning.number, repo=config.repo,
        )
        if handoff is None and not canonical_recovery_scope:
            # An ordinary PR binds a plan only through a handoff record that
            # names it; unrelated or unfinished planning is not consulted.
            return None
        if handoff is None:
            # No handoff record: managed-CI fresh authorization and ordinary
            # managed-CI resume bind the issue's completely approved canonical
            # plan, verified the same way here.
            canonical = _canonical_plan_without_handoff(
                config,
                owning,
                runner=runner,
                source_locator=f"issue #{owning.number} canonical approved plan",
                error_message=(
                    f"Issue #{owning.number} has planning state without a complete "
                    "canonical reviewer approval; no PR write was made."
                    + _pr_amendment_plan_board_hint(
                        pr_context.comments,
                        pr_number=pr_number,
                        supplied_reviewers=reviewers(config),
                    )
                ),
            )
            if canonical is None:
                return None
            # That plan was verified on this issue, which therefore owns its board.
            owning_comments, owning_actor = _admitted_plan_comments(runner, config, owning)
            plan = derive_plan_verification_context(
                owning_comments, issue_number=owning.number, trusted_actor=owning_actor,
            )
            return resolve_plan_handoff_board(config, plan) if plan is not None else None
        elif handoff.pr_number != pr_number or handoff.flow != "approved-plan-implementation":
            return None
        elif not handoff.plan_hash:
            raise AgentLoopError(
                f"Approved-plan handoff for issue #{owning.number} has no plan hash."
            )
        else:
            plan_hash, plan_subject = handoff.plan_hash, None
    parent_number = (
        parent_issue_context.number
        if parent_issue_context is not None
        else _infer_staged_parent_issue(owning)
    )
    candidates: list[int] = [owning.number]
    if parent_number is not None and parent_number != owning.number:
        candidates.append(parent_number)
    for number in candidates:
        source = (
            owning if number == owning.number
            else get_issue_context(runner, config=config, issue_number=number)
        )
        recovered = recover_approved_plan_context(
            source.comments, expected_hash=plan_hash, expected_subject=plan_subject,
        )
        if recovered.is_available:
            if (
                approved_plan_context is not None
                and recovered.canonical_text != approved_plan_context.canonical_text
            ):
                raise AgentLoopError("Named issue-to-PR handoff plan identity changed during recovery.")
            source_comments, source_actor = _admitted_plan_comments(runner, config, source)
            plan = derive_plan_verification_context(
                source_comments, issue_number=source.number, trusted_actor=source_actor,
            )
            return resolve_plan_handoff_board(config, plan) if plan is not None else None
        if recovered.has_matching_candidate:
            return None
    return None

@claimed_run("pr", "pr_number")
@evidence_waiver.scoped
def run_pr_loop(
    runner: Runner,
    *,
    pr_number: int,
    config: AgentLoopConfig,
    coder_session_id: str | None = None,
    reviewer_session_id: str | None = None,
    issue_context: IssueContext | None = None,
    approved_plan_context: ApprovedPlanContext | None = None,
    parent_issue_context: IssueContext | None = None,
    workdirs_ready: bool = False,
    usage_context: RunUsageContext | None = None,
    pre_review_test_pending: bool = False,
    managed_pr_origin: tuple[str, str, str, str | None] | None = None,
    managed_ci_handoff: AuthenticatedIssueCreatedHandoff | None = None,
    initial_coverage_map: str | None = None,
    managed_ci_issue_number: int | None = None,
) -> int:
    from .review_images import startup as visual_startup, VisualRun, recover_visual_findings, assigned_items, admitted_visual_history, visual_review_requested, drop_visual_records, drop_visual_items, reserved_visual_item_number
    from .workdirs import active_workdir
    from .post_merge_runtime import ObligationRun, round_start, reviewer_requests, manual_pending, resume_scheduled, complete_merge
    from .post_merge_obligations import parse_request as parse_post_merge_request
    post_merge_run = ObligationRun(runner, config, pr_number)
    runner._post_merge_run = post_merge_run
    visual_startup(config)
    visual_enabled = visual_review_requested(config)  # The one run-time visual gate (#2070).
    visual_run = VisualRun(runner)
    runner._screenshot_coverage_pr = pr_number
    owned_usage_context = usage_context is None
    usage_context = usage_context or _new_usage_context(config)
    runner._screenshot_coverage_usage = usage_context
    from . import review_images_coverage_run as screenshot_coverage
    managed_ci = None
    closing_contract = None
    ordinary_recovery: OrdinaryRecoveryCapability | None = None
    ordinary_recovery_selected = False
    managed_ci_qualified = False
    managed_pr_recovered = False
    authenticated_managed_resume: AuthenticatedManagedResume | None = None
    planning_child_binding: _PlanningChildBinding | None = None

    def recheck_pending_child_plan_supersession() -> None:
        """Refetch the child issue before any approval or merge (#985).

        A signed supersession posted while reviewers ran must stop the run on
        every finalization path, not only those that take a qualification
        snapshot.
        """
        if planning_child_binding is None or approved_plan_context is None:
            return
        fresh_child_issue = get_issue_context(
            runner, config=config, issue_number=planning_child_binding.child_issue
        )
        _reject_pending_child_plan_supersession(
            fresh_child_issue.comments,
            binding=planning_child_binding,
            plan_hash=approved_plan_context.plan_hash,
            pr_number=pr_number,
            stopped="no approval or merge was attempted",
        )

    pr_board_stamp_token = None
    telemetry_token = _begin_run_telemetry(
        runner, config, usage_context, owned_usage_context, pr_number=pr_number
    )
    try:
        bootstrap_cwd = github_bootstrap_cwd(config)
        initial_pr_context = get_observed_pr_review_context(
            runner,
            config=config,
            pr_number=pr_number,
            cwd=bootstrap_cwd,
        )
        # Resolve the live PR base before any managed-CI authentication or
        # workdir setup.  An inherited repository default is provenance, not
        # permission to reinterpret a PR targeting another branch.
        config = resolve_base_branch(
            config,
            runner,
            pr_metadata=initial_pr_context.metadata,
            cwd=bootstrap_cwd,
        )
        # A named board adopting unanchored legacy history (an issue-created
        # PR's initial coder record, #1365) admits only records written by the
        # authenticated actor.  This runs on every entry, independent of the
        # floor and amendment block below, and before any PR write.
        authenticate_named_legacy_pr_entry(
            runner,
            config=config,
            pr_number=pr_number,
            comments=initial_pr_context.comments,
            owning_issue_number=(
                issue_context.number if issue_context is not None else None
            ),
            pr_body=initial_pr_context.metadata.body,
            managed_ci_issue_number=managed_ci_issue_number,
            head_branch=initial_pr_context.metadata.head_branch,
        )
        # The first PR write (the retained-label release, managed-CI fresh
        # authorization, activation, or any post) follows this point.  Whenever
        # signed PR amendments exist or a floor is configured, resolve the
        # authoritative plan board and the complete signed PR lineage read-only
        # first, so malformed history or a below-floor board is refused with
        # nothing written (#1378 review items 3, 6, 7, 9).  The handoff seam
        # repeats the exact check.
        entry_amendments = collect_reviewer_board_amendments(
            initial_pr_context.comments, flow="pr", pr_number=pr_number, ignored_sink=[],
        )
        if (
            entry_amendments
            or board_floor_enabled(config)
            or comments_bear_board_change_links(initial_pr_context.comments)
        ):
            entry_board = _entry_plan_handoff_board(
                runner,
                config=config,
                pr_context=initial_pr_context,
                pr_number=pr_number,
                issue_context=issue_context,
                parent_issue_context=parent_issue_context,
                approved_plan_context=approved_plan_context,
                managed_ci_issue_number=managed_ci_issue_number,
            )
            _enforce_pr_board_floor(
                runner,
                config=entry_board.config if entry_board is not None else config,
                pr_context=initial_pr_context,
                pr_number=pr_number,
                handoff_authorizations=(
                    entry_board.signed_authorizations if entry_board is not None else ()
                ),
            )
        # Operator evidence conversion (#1325) is validated read-only before
        # any PR write, so an invalid row list posts nothing.  A caller-supplied
        # plan is checked here; otherwise the check runs right after the
        # read-only plan recovery below, still before any comment or activation.
        operator_conversion_preflighted = False
        if config.pr_convert_evidence_rows and approved_plan_context is not None:
            preflight_operator_evidence_conversion(
                runner,
                config,
                pr_number=pr_number,
                comments=initial_pr_context.comments,
                head_sha=initial_pr_context.metadata.head_sha,
                approved_plan_context=approved_plan_context,
            )
            operator_conversion_preflighted = True
        # Manual qualification retains the managed label on the ready PR.
        # Release it before lifecycle authentication for every origin.
        if release_retained_managed_label(
            runner, config=config, pr_number=pr_number, cwd=bootstrap_cwd,
        ):
            initial_pr_context = get_observed_pr_review_context(
                runner,
                config=config,
                pr_number=pr_number,
                cwd=bootstrap_cwd,
            )
        recorded_pr_contract = find_latest_pr_contract(
            initial_pr_context.comments,
            repository=config.repo,
            pr_number=pr_number,
        )
        if recorded_pr_contract is not None:
            # Before any managed-CI recovery, which validates the PR body (#2271).
            config = dataclasses_replace(config, keep_open_issue_number=adopt_recorded_keep_open(
                config.keep_open_issue_number,
                recorded_primary=recorded_pr_contract.primary_issue_number,
                recorded_keep_open=recorded_pr_contract.primary_issue_kept_open,
            ))
        issue_context_refreshed = False
        parent_issue_context_refreshed = False
        # A caller-provided issue snapshot may predate plan approval. Refresh
        # both the child and the authoritative in-process parent snapshot
        # before any managed-CI canonical plan recovery reads their comments,
        # so a stale snapshot cannot defeat the guarded parent fallback.  Each
        # issue is fetched at most once per run; the later refresh block is
        # guarded by these flags.
        if issue_context is not None:
            issue_context = get_issue_context(
                runner, config=config, issue_number=issue_context.number
            )
            issue_context_refreshed = True
        if parent_issue_context is not None:
            parent_issue_context = get_issue_context(
                runner, config=config, issue_number=parent_issue_context.number
            )
            parent_issue_context_refreshed = True
        if config.managed_ci_fresh_authorization:
            fresh_issue_number = managed_ci_issue_number or config.managed_ci_issue_number
            if fresh_issue_number is None:
                raise AgentLoopError(
                    "Managed-CI fresh authorization requires an explicit issue scope in PR mode."
                )
            config = dataclasses_replace(
                config,
                managed_ci_issue_number=fresh_issue_number,
            )
            if issue_context is None:
                validate_open_issue(
                    runner, config=config, issue_number=fresh_issue_number
                )
                issue_context = get_issue_context(
                    runner, config=config, issue_number=fresh_issue_number
                )
                issue_context_refreshed = True
            elif issue_context.number != fresh_issue_number:
                raise AgentLoopError(
                    "Managed-CI fresh authorization issue scope does not match the "
                    "authenticated issue context."
                )
            canonical_handoff = find_latest_issue_pr_handoff(
                issue_context.comments,
                issue_number=fresh_issue_number,
                repo=config.repo,
            )
            fresh_retired_plan_hashes: frozenset[str] = frozenset()
            if canonical_handoff is not None:
                if canonical_handoff.pr_number != pr_number:
                    raise AgentLoopError(
                        "Managed-CI fresh authorization issue scope is already bound to "
                        "a different canonical PR."
                    )
                if canonical_handoff.flow == "approved-plan-implementation":
                    if not canonical_handoff.plan_hash:
                        raise AgentLoopError(
                            "Managed-CI fresh authorization found an approved-plan handoff "
                            "without a canonical plan identity."
                        )
                    _require_handoff_plan_growth_verdict(
                        config,
                        canonical_handoff,
                        context="Managed-CI fresh authorization",
                    )
                    # PR mode has no caller parent; authenticate a fresh
                    # child's staged parent from its own identity (#1662).
                    derived_parent = _derive_managed_ci_parent_context(
                        runner,
                        config=config,
                        issue_context=issue_context,
                        parent_issue_context=parent_issue_context,
                    )
                    if derived_parent is not parent_issue_context:
                        parent_issue_context = derived_parent
                        parent_issue_context_refreshed = True
                    recovered = _recover_managed_ci_approved_plan(
                        issue_context.comments,
                        expected_hash=canonical_handoff.plan_hash,
                        parent_comments=(
                            parent_issue_context.comments
                            if parent_issue_context is not None
                            else None
                        ),
                    )
                    if not recovered.is_available:
                        raise AgentLoopError(
                            "Managed-CI fresh authorization could not recover the canonical "
                            "approved plan for the explicit issue scope."
                            + _managed_ci_plan_recovery_remedy(
                                issue_context=issue_context,
                                parent_issue_context=parent_issue_context,
                            )
                        )
                    if (
                        approved_plan_context is not None
                        and approved_plan_context.plan_hash != recovered.plan_hash
                    ):
                        raise AgentLoopError(
                            "Managed-CI fresh authorization approved-plan scope does not "
                            "match the canonical issue plan."
                        )
                    approved_plan_context = attach_plan_implementation_notes(
                        recovered, runner=runner, config=config, sources=(issue_context, parent_issue_context))
                    (
                        fresh_retired_plan_hashes,
                        fetched_parent_issue_context,
                    ) = _managed_ci_retired_plan_hashes(
                        runner,
                        config=config,
                        issue_context=issue_context,
                        parent_issue_context=parent_issue_context,
                        pr_number=pr_number,
                    )
                    if fetched_parent_issue_context is not parent_issue_context:
                        parent_issue_context = fetched_parent_issue_context
                        parent_issue_context_refreshed = True
            else:
                # Plan approval is verified against the approving plan board,
                # never this PR invocation's board (#1373).
                recovered_plan_context = _canonical_plan_without_handoff(
                    config,
                    issue_context,
                    runner=runner,
                    source_locator=f"issue #{fresh_issue_number} canonical approved plan",
                    error_message=(
                        "Managed-CI fresh authorization found planning state without "
                        "a complete canonical reviewer approval."
                        + _pr_amendment_plan_board_hint(
                            initial_pr_context.comments,
                            pr_number=pr_number,
                            supplied_reviewers=reviewers(config),
                        )
                    ),
                )
                if recovered_plan_context is not None:
                    if (
                        approved_plan_context is not None
                        and approved_plan_context.plan_hash
                        != recovered_plan_context.plan_hash
                    ):
                        raise AgentLoopError(
                            "Managed-CI fresh authorization approved-plan scope does not "
                            "match the canonical issue plan."
                        )
                    approved_plan_context = recovered_plan_context
                elif approved_plan_context is not None or _extract_round_metadata_records(
                    issue_context.comments, flow="plan"
                ):
                    raise AgentLoopError(
                        "Managed-CI fresh authorization could not prove a complete canonical "
                        "approved plan for the explicit issue scope."
                    )
            managed_ci_handoff = authorize_fresh_issue_created_resume(
                runner,
                config=config,
                pr_number=pr_number,
                issue_number=fresh_issue_number,
                metadata=initial_pr_context.metadata,
                approved_plan_hash=(
                    approved_plan_context.plan_hash
                    if approved_plan_context is not None else None
                ),
                retired_plan_hashes=fresh_retired_plan_hashes,
            )
            authenticated_managed_resume = AuthenticatedManagedResume(
                origin="issue-created",
                lifecycle=managed_ci_handoff.lifecycle,
                issue_created_handoff=managed_ci_handoff,
                override_nonce=managed_ci_handoff.override_nonce,
            )
        if managed_ci_handoff is not None:
            managed_ci_handoff = revalidate_issue_created_handoff(
                runner,
                config=config,
                handoff=managed_ci_handoff,
                metadata=initial_pr_context.metadata,
            )
            authenticated_managed_resume = AuthenticatedManagedResume(
                origin="issue-created",
                lifecycle=managed_ci_handoff.lifecycle,
                issue_created_handoff=managed_ci_handoff,
                override_nonce=managed_ci_handoff.override_nonce,
            )
        if managed_pr_origin is None:
            recovered_origin = recover_managed_pr_origin(
                initial_pr_context.metadata.body or "",
                fetched_head_branch=initial_pr_context.metadata.head_branch, config=config, pr_number=pr_number, runner=runner,
            )
            if recovered_origin is not None:
                managed_pr_origin = recovered_origin
                managed_pr_recovered = True
            elif managed_ci_handoff is None:
                managed_ci_handoff = recover_issue_created_handoff(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    metadata=initial_pr_context.metadata,
                    issue_number=managed_ci_issue_number,
                )
                if managed_ci_handoff is None:
                    reject_forged_protocol_markers(
                        initial_pr_context.metadata.body or "",
                        surface=f"pull-request #{pr_number} body",
                    )
                else:
                    # Ordinary PR recovery must bind authorization records to
                    # the canonical server-side issue/plan scope just as the
                    # explicit fresh path does.  The record's own plan field
                    # is never allowed to define that scope.
                    if issue_context is None:
                        validate_open_issue(
                            runner,
                            config=config,
                            issue_number=managed_ci_handoff.issue_number,
                        )
                        issue_context = get_issue_context(
                            runner,
                            config=config,
                            issue_number=managed_ci_handoff.issue_number,
                        )
                        issue_context_refreshed = True
                    canonical_handoff = find_latest_issue_pr_handoff(
                        issue_context.comments,
                        issue_number=managed_ci_handoff.issue_number,
                        repo=config.repo,
                    )
                    recovered_scope: ApprovedPlanContext | None = None
                    if (
                        canonical_handoff is not None
                        and canonical_handoff.flow == "approved-plan-implementation"
                        and canonical_handoff.plan_hash
                    ):
                        _require_handoff_plan_growth_verdict(
                            config,
                            canonical_handoff,
                            context="Managed-CI ordinary resume",
                        )
                        # PR mode has no caller parent; authenticate a fresh
                        # child's staged parent from its own identity (#1662).
                        derived_parent = _derive_managed_ci_parent_context(
                            runner,
                            config=config,
                            issue_context=issue_context,
                            parent_issue_context=parent_issue_context,
                        )
                        if derived_parent is not parent_issue_context:
                            parent_issue_context = derived_parent
                            parent_issue_context_refreshed = True
                        candidate_scope = _recover_managed_ci_approved_plan(
                            issue_context.comments,
                            expected_hash=canonical_handoff.plan_hash,
                            parent_comments=(
                                parent_issue_context.comments
                                if parent_issue_context is not None
                                else None
                            ),
                        )
                        if not candidate_scope.is_available:
                            raise AgentLoopError(
                                "Managed-CI ordinary resume could not recover the canonical approved plan."
                                + _managed_ci_plan_recovery_remedy(
                                    issue_context=issue_context,
                                    parent_issue_context=parent_issue_context,
                                )
                            )
                        recovered_scope = candidate_scope
                    elif canonical_handoff is None:
                        recovered_scope = _canonical_plan_without_handoff(
                            config,
                            issue_context,
                            runner=runner,
                            source_locator=(
                                f"issue #{managed_ci_handoff.issue_number} canonical approved plan"
                            ),
                            error_message=(
                                "Managed-CI ordinary resume found incomplete canonical "
                                "plan approval."
                                + _pr_amendment_plan_board_hint(
                                    initial_pr_context.comments,
                                    pr_number=pr_number,
                                    supplied_reviewers=reviewers(config),
                                )
                            ),
                        )
                    if recovered_scope is not None:
                        if (
                            approved_plan_context is not None
                            and approved_plan_context.plan_hash != recovered_scope.plan_hash
                        ):
                            raise AgentLoopError(
                                "Managed-CI ordinary resume approved-plan scope does not match "
                                "the canonical issue plan."
                            )
                        approved_plan_context = attach_plan_implementation_notes(
                            recovered_scope, runner=runner, config=config,
                            sources=(issue_context, parent_issue_context))
                        ordinary_retired: frozenset[str] = frozenset()
                        if canonical_handoff is not None:
                            # A verified signed rebind leaves grants under the
                            # superseded plan on the PR as history (#993).
                            (
                                ordinary_retired,
                                fetched_parent_issue_context,
                            ) = _managed_ci_retired_plan_hashes(
                                runner,
                                config=config,
                                issue_context=issue_context,
                                parent_issue_context=parent_issue_context,
                                pr_number=pr_number,
                            )
                            if fetched_parent_issue_context is not parent_issue_context:
                                parent_issue_context = fetched_parent_issue_context
                                parent_issue_context_refreshed = True
                        managed_ci_handoff = dataclasses_replace(
                            managed_ci_handoff,
                            approved_plan_hash=recovered_scope.plan_hash,
                            retired_plan_hashes=(
                                frozenset()
                                if recovered_scope.plan_hash in ordinary_retired
                                else ordinary_retired
                            ),
                        )
                    managed_ci_handoff = revalidate_issue_created_handoff(
                        runner,
                        config=config,
                        handoff=managed_ci_handoff,
                        metadata=initial_pr_context.metadata,
                    )
                    authenticated_managed_resume = AuthenticatedManagedResume(
                        origin="issue-created",
                        lifecycle=managed_ci_handoff.lifecycle,
                        issue_created_handoff=managed_ci_handoff,
                        override_nonce=managed_ci_handoff.override_nonce,
                    )
        if managed_pr_origin is not None:
            source_branch, source_sha, managed_branch, override_nonce = managed_pr_origin
            validate_managed_pr_body(
                initial_pr_context.metadata.body or "",
                source_branch=source_branch,
                source_sha=source_sha,
                managed_branch=managed_branch,
                override_nonce=override_nonce,
                fetched_head_sha=initial_pr_context.metadata.head_sha,
                fetched_head_branch=initial_pr_context.metadata.head_branch,
                fetched_base_branch=initial_pr_context.metadata.base_branch,
                expected_base_branch=config.base,
                require_creation_head_sha=not managed_pr_recovered,
                config=config, pr_number=pr_number, runner=runner,
            )
            if managed_pr_recovered and authenticated_managed_resume is None and config.effective_managed_ci:
                authenticated_managed_resume = authenticate_source_managed_resume(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    source_branch=source_branch, source_sha=source_sha,
                    managed_branch=managed_branch, override_nonce=override_nonce,
                )
        # A caller-provided issue snapshot may predate plan approval. Refresh
        # it before deriving requirements or handoff provenance.  The managed-CI
        # recovery block above already refreshed whatever it read, so these
        # fetches are flag-guarded to keep each issue fetched once per run.
        if issue_context is not None and not issue_context_refreshed:
            issue_context = get_issue_context(
                runner, config=config, issue_number=issue_context.number
            )
            issue_context_refreshed = True
        if parent_issue_context is not None and not parent_issue_context_refreshed:
            parent_issue_context = get_issue_context(
                runner, config=config, issue_number=parent_issue_context.number
            )
            parent_issue_context_refreshed = True
        # Public PR-mode recovery has no issue-mode configuration bit carrying
        # the immutable closing contract.  Once the issue-created managed
        # tuple has been authenticated, derive that contract from the
        # server-backed issue/approved-plan scope before activation.  PR body
        # references remain validation evidence only and never participate in
        # this resolution.
        if (
            config.managed_ci
            and config.expected_closing_issue_ids is None
            and authenticated_managed_resume is not None
            and authenticated_managed_resume.origin == "issue-created"
            and issue_context is not None
        ):
            issue_scope_handoff = find_latest_issue_pr_handoff(
                issue_context.comments,
                issue_number=issue_context.number,
                repo=config.repo,
            )
            if issue_scope_handoff is not None and issue_scope_handoff.pr_number != pr_number:
                issue_scope_handoff = None
            plan_additions = (
                _extract_current_expected_closing_issue_ids(
                    approved_plan_context.canonical_text
                )
                if approved_plan_context is not None
                and approved_plan_context.canonical_text
                else None
            )
            if (
                recorded_pr_contract is not None
                and issue_scope_handoff is not None
                and (
                    tuple(recorded_pr_contract.expected_closing_issue_ids),
                    recorded_pr_contract.primary_issue_kept_open,
                )
                != (
                    tuple(issue_scope_handoff.expected_closing_issue_ids),
                    issue_scope_handoff.primary_issue_kept_open,
                )
            ):
                raise AgentLoopError(
                    "Authenticated issue-side and PR-side expected closing contracts diverge; "
                    "no managed activation was performed."
                )
            closing_contract = resolve_issue_contract(
                primary_issue=issue_context.number,
                cli_additions=None,
                plan_additions=plan_additions,
                recovered=(
                    issue_scope_handoff.expected_closing_issue_ids
                    if issue_scope_handoff is not None
                    else (
                        recorded_pr_contract.expected_closing_issue_ids
                        if recorded_pr_contract is not None
                        else None
                    )
                ),
                supersede=config.supersede_expected_closing_contract,
                keep_open=config.keep_open_issue_number == issue_context.number,
                recovered_keep_open=(
                    issue_scope_handoff.primary_issue_kept_open
                    if issue_scope_handoff is not None
                    else recorded_pr_contract is not None
                    and recorded_pr_contract.primary_issue_kept_open
                ),
            )
            reject_parent_from_contract(
                closing_contract,
                parent_issue=(
                    parent_issue_context.number
                    if parent_issue_context is not None
                    else None
                ),
            )
            config = dataclasses_replace(
                config,
                expected_closing_issue_ids=closing_contract.issue_ids,
                expected_closing_contract_resolved=True,
                keep_open_issue_number=(
                    issue_context.number if closing_contract.keep_open else None
                ),
            )
        if config.expected_closing_contract_resolved:
            assert config.expected_closing_issue_ids is not None
            closing_contract = make_pr_contract(
                repository=config.repo,
                pr_number=pr_number,
                origin_flow=(
                    recorded_pr_contract.origin_flow
                    if recorded_pr_contract is not None
                    else (
                        config.pr_origin_flow
                        if issue_context is None
                        else "issue-implementation"
                    )
                ),
                primary_issue_number=(
                    recorded_pr_contract.primary_issue_number
                    if recorded_pr_contract is not None
                    else None if issue_context is None else issue_context.number
                ),
                expected_closing_issue_ids=config.expected_closing_issue_ids,
                supersedes_hash=(
                    recorded_pr_contract.supersedes_hash
                    if recorded_pr_contract is not None
                    else None
                ),
                primary_issue_kept_open=config.keep_open_issue_number is not None,
            )
            if recorded_pr_contract is not None and tuple(
                recorded_pr_contract.expected_closing_issue_ids
            ) != tuple(closing_contract.expected_closing_issue_ids):
                closing_contract = resolve_direct_contract(
                    explicit=closing_contract.expected_closing_issue_ids,
                    recovered=recorded_pr_contract.expected_closing_issue_ids,
                    supersede=config.supersede_expected_closing_contract,
                    keep_open_issue=config.keep_open_issue_number,
                )
                assert closing_contract is not None
                closing_contract = make_pr_contract(
                    repository=config.repo,
                    pr_number=pr_number,
                    origin_flow=recorded_pr_contract.origin_flow,
                    primary_issue_number=recorded_pr_contract.primary_issue_number,
                    expected_closing_issue_ids=closing_contract.issue_ids,
                    supersedes_hash=closing_contract.supersedes_hash,
                    primary_issue_kept_open=config.keep_open_issue_number is not None,
                )
        else:
            resolved_contract = resolve_direct_contract(
                explicit=config.expected_closing_issue_ids,
                recovered=(
                    recorded_pr_contract.expected_closing_issue_ids
                    if recorded_pr_contract is not None
                    else None
                ),
                supersede=config.supersede_expected_closing_contract,
                keep_open_issue=config.keep_open_issue_number,
            )
            closing_contract = (
                None
                if resolved_contract is None
                else make_pr_contract(
                    repository=config.repo,
                    pr_number=pr_number,
                    origin_flow=(
                        recorded_pr_contract.origin_flow
                        if recorded_pr_contract is not None
                        else (
                            config.pr_origin_flow
                            if issue_context is None
                            else "issue-implementation"
                        )
                    ),
                    primary_issue_number=(
                        recorded_pr_contract.primary_issue_number
                        if recorded_pr_contract is not None
                        else None if issue_context is None else issue_context.number
                    ),
                    expected_closing_issue_ids=resolved_contract.issue_ids,
                    supersedes_hash=(
                        recorded_pr_contract.supersedes_hash
                        if recorded_pr_contract is not None
                        and tuple(resolved_contract.issue_ids)
                        == tuple(recorded_pr_contract.expected_closing_issue_ids)
                        else resolved_contract.supersedes_hash
                    ),
                    primary_issue_kept_open=config.keep_open_issue_number is not None,
                )
            )
        legacy_closing_validation_only = (
            issue_context is not None
            and recorded_pr_contract is None
            and config.expected_closing_contract_resolved
        )
        if legacy_closing_validation_only:
            if config.managed_ci:
                # A pre-contract canonical handoff is a legacy recovery
                # record. Do not retroactively turn its old Refs-only body
                # into a new durable contract. Keep the resolved contract for
                # closing-reference validation, but do not persist a new
                # PR-side contract solely from the invocation's recovery
                # context.
                log(
                    config,
                    f"PR #{pr_number}: no PR-side expected-closing record found; retaining legacy "
                    "handoff recovery without persisting a contract from prose",
                )
            elif config.keep_open_issue_number is None:
                # Preserve the ordinary legacy issue-resume compatibility
                # path: a pre-contract Refs-only PR is not retroactively
                # upgraded into an affirmative closing contract.
                closing_contract = None
        contract_needs_persisting = (
            closing_contract is not None
            and (recorded_pr_contract is None or recorded_pr_contract != closing_contract)
            and not legacy_closing_validation_only
        )
        issue_handoff_to_update = None
        if issue_context is not None and recorded_pr_contract is not None:
            issue_handoff_to_update = find_latest_issue_pr_handoff(
                issue_context.comments,
                issue_number=issue_context.number,
                repo=config.repo,
            )
            if (
                contract_needs_persisting
                and recorded_pr_contract.origin_flow
                in {"issue-implementation", "approved-plan-implementation"}
                and issue_handoff_to_update is not None
                and tuple(issue_handoff_to_update.expected_closing_issue_ids)
                != tuple(recorded_pr_contract.expected_closing_issue_ids)
            ):
                raise AgentLoopError(
                    "Issue-side and PR-side expected closing contracts disagree before "
                    "supersession; no durable metadata changed."
                )
        if issue_context is None:
            contract_primary_issue = (
                recorded_pr_contract.primary_issue_number
                if recorded_pr_contract is not None
                else None
            )
            linked_issue_numbers = parse_linked_issue_numbers(
                initial_pr_context.metadata.body,
                repo=config.repo,
            )
            if contract_primary_issue is not None:
                linked_issue_number = contract_primary_issue
                log(
                    config,
                    f"PR #{pr_number} contract selects primary issue #{linked_issue_number}; "
                    "using it for approved-plan provenance even if the PR body references other issues",
                )
                issue_context = get_issue_context(
                    runner, config=config, issue_number=linked_issue_number
                )
                issue_context_refreshed = True
            elif len(linked_issue_numbers) == 1:
                linked_issue_number = linked_issue_numbers[0]
                log(
                    config,
                    f"PR #{pr_number} references issue #{linked_issue_number}; "
                    "including linked issue context in review prompts",
                )
                issue_context = get_issue_context(
                    runner, config=config, issue_number=linked_issue_number
                )
                issue_context_refreshed = True
            elif linked_issue_numbers:
                candidates = ", ".join(f"#{number}" for number in linked_issue_numbers)
                log(
                    config,
                    f"PR #{pr_number} references multiple issues ({candidates}); "
                    "linked issue context is ambiguous and will not be included",
                )
            else:
                log(config, f"PR #{pr_number} has no linked issue context to include in review prompts")

        # Recover an approved plan only from the exact issue-side handoff that
        # names this PR.  Newer planning comments cannot replace that binding.
        if issue_context is not None:
            staged_parent_number = _infer_staged_parent_issue(issue_context)
            if staged_parent_number is not None and staged_parent_number != issue_context.number:
                if parent_issue_context is None:
                    parent_issue_context = get_issue_context(
                        runner, config=config, issue_number=staged_parent_number
                    )
                    parent_issue_context_refreshed = True
            issue_handoff = find_latest_issue_pr_handoff(
                issue_context.comments,
                issue_number=issue_context.number,
                repo=config.repo,
            )
            # These values are populated only for a validated decomposition
            # phase marker.  Keep ordinary approved-plan resumes on the normal
            # full-matrix path without relying on branch-local state.
            fresh_phase = False
            phase_handoff = None
            handoff_disposition = None
            stable_stage_id = None
            normalized = None
            planning_child_binding = None
            if issue_handoff is not None and issue_handoff.pr_number != pr_number:
                plan_bound_handoff = (
                    issue_handoff.flow == "approved-plan-implementation"
                    or (
                        recorded_pr_contract is not None
                        and recorded_pr_contract.origin_flow == "approved-plan-implementation"
                    )
                    or approved_plan_context is not None
                )
                if plan_bound_handoff:
                    raise AgentLoopError(
                        f"Issue #{issue_context.number} handoff selects PR #{issue_handoff.pr_number}, "
                        f"not PR #{pr_number}; review the recorded PR directly or repair the handoff."
                    )
                log(
                    config,
                    f"Issue #{issue_context.number} has an older direct implementation handoff "
                    f"for PR #{issue_handoff.pr_number}; it is unrelated to PR #{pr_number} "
                    "and will not gate this ordinary direct review.",
                )
                issue_handoff = None
            if issue_handoff is not None:
                if recorded_pr_contract is not None and (
                    recorded_pr_contract.primary_issue_number != issue_handoff.issue_number
                    or recorded_pr_contract.origin_flow != issue_handoff.flow
                ):
                    raise AgentLoopError(
                        "Issue-side and PR-side handoff provenance disagree on primary issue or flow."
                    )
                if recorded_pr_contract is not None and (
                    recorded_pr_contract.primary_issue_kept_open != issue_handoff.primary_issue_kept_open
                ):
                    raise AgentLoopError(
                        "Issue-side and PR-side records disagree on whether the issue stays open."
                    )
                if recorded_pr_contract is None and issue_handoff.primary_issue_kept_open:
                    # Only the issue-side record is left: enforce its choice (#2271).
                    if contract_needs_persisting:
                        raise AgentLoopError(
                            f"PR #{pr_number} has no PR-side expected-closing record, but its handoff keeps "
                            f"issue #{issue_handoff.issue_number} open. Rerun without --expected-closing-issue."
                        )
                    config = dataclasses_replace(config, keep_open_issue_number=issue_handoff.issue_number)
                    closing_contract = make_pr_contract(
                        repository=config.repo, pr_number=pr_number, origin_flow=issue_handoff.flow,
                        primary_issue_number=issue_handoff.issue_number,
                        expected_closing_issue_ids=issue_handoff.expected_closing_issue_ids,
                        supersedes_hash=issue_handoff.supersedes_hash, primary_issue_kept_open=True,
                    )
                if issue_handoff.flow == "approved-plan-implementation":
                    if not issue_handoff.plan_hash:
                        raise AgentLoopError(
                            f"Approved-plan handoff for issue #{issue_context.number} has no plan hash."
                        )
                    _require_handoff_plan_growth_verdict(
                        config,
                        issue_handoff,
                        context=f"PR #{pr_number} recovery",
                    )
                    if approved_plan_context is not None and approved_plan_context.plan_hash != issue_handoff.plan_hash:
                        raise AgentLoopError(
                            f"PR #{pr_number} received approved plan {approved_plan_context.plan_hash}, "
                            f"but the issue-side handoff requires {issue_handoff.plan_hash}."
                        )
                    if parent_issue_context is not None:
                        child_bodies = [issue_context.body or ""] + [
                            comment.body or "" for comment in issue_context.comments
                        ]
                        split_child = next(
                            (SPLIT_CHILD_MARKER_RE.search(body) for body in child_bodies if SPLIT_CHILD_MARKER_RE.search(body)),
                            None,
                        )
                        if split_child is not None:
                            split_parent = int(split_child.group("parent"))
                            if split_parent != parent_issue_context.number:
                                raise AgentLoopError(
                                    "Validated split-child marker names a different parent issue."
                                )
                            stage_handoff = find_existing_split_stage_handoff(
                                parent_issue_context.comments,
                                parent_issue=parent_issue_context.number,
                                plan_hash=issue_handoff.plan_hash,
                            )
                            if stage_handoff is None or stage_handoff.child_issue_number != issue_context.number:
                                raise AgentLoopError(
                                    "Split child has no matching parent handoff selecting this exact child."
                                )
                        phase_marker = next(
                            (PHASE_IDENTITY_MARKER_RE.search(body) for body in child_bodies if PHASE_IDENTITY_MARKER_RE.search(body)),
                            None,
                        )
                        if phase_marker is not None:
                            phase_payload = _decode_json_payload(
                                phase_marker.group("payload"),
                                marker_name="AGENT_PLAN_PHASE_IDENTITY",
                            )
                            # A separately planned child has its own implementation
                            # hash; phase membership remains bound to the parent plan.
                            phase_plan_hash = phase_payload.get("plan_hash")
                            phase_source = phase_payload.get("source")
                            fresh_phase = phase_source == EXECUTION_TOPOLOGY_SOURCE
                            if fresh_phase:
                                phase_index = phase_payload.get("phase_index")
                                stable_stage_id = phase_payload.get("stage_id")
                                phase_strategy = phase_payload.get("strategy")
                                phase_contract = phase_payload.get(
                                    "execution_strategy_contract_version"
                                )
                                phase_digest = phase_payload.get("recommendation_digest")
                                if (
                                    not isinstance(phase_index, int)
                                    or isinstance(phase_index, bool)
                                    or phase_index < 1
                                    or not isinstance(stable_stage_id, str)
                                    or not stable_stage_id.strip()
                                    or phase_strategy != "staged"
                                    or phase_contract != 1
                                    or not isinstance(phase_digest, str)
                                    or not phase_digest
                                ):
                                    raise AgentLoopError(
                                        "Fresh decomposition child phase identity must include a valid "
                                        "ordinal, stable stage ID, staged strategy, contract version, and digest."
                                    )
                            else:
                                phase_index = phase_payload.get("stage_id")
                                stable_stage_id = None
                            if (
                                phase_payload.get("parent_issue") != parent_issue_context.number
                                or not isinstance(phase_plan_hash, str)
                                or not phase_plan_hash
                                or not isinstance(phase_index, int)
                                or isinstance(phase_index, bool)
                            ):
                                raise AgentLoopError(
                                    "Decomposition child phase identity must name the validated parent issue, "
                                    "a non-empty plan hash, and a valid phase position."
                                )
                            if fresh_phase:
                                parent_plan_context = recover_approved_plan_context(
                                    parent_issue_context.comments,
                                    expected_hash=phase_plan_hash,
                                )
                                if not parent_plan_context.is_available or not parent_plan_context.canonical_text:
                                    raise AgentLoopError(
                                        "Fresh decomposition child phase cannot recover the approved parent plan."
                                    )
                                recommendation = recover_execution_recommendation(
                                    parent_issue_context.comments,
                                    expected_digest=phase_digest,
                                )
                                normalized, _retained = normalize_execution_recommendation(
                                    recommendation,
                                    approved_plan=parent_plan_context.canonical_text,
                                    plan_subject=parent_plan_context.plan_subject or "",
                                )
                                if phase_index > len(normalized.phases):
                                    raise AgentLoopError(
                                        "Fresh decomposition child phase is outside the approved topology."
                                    )
                                phase = normalized.phases[phase_index - 1]
                                if phase.stage_id != stable_stage_id:
                                    raise AgentLoopError(
                                        "Fresh decomposition child phase stable ID disagrees with its ordinal."
                                    )
                                parent_matrix_row_ids = risk_matrix_row_ids_for_owner(
                                    parent_plan_context.risk_test_matrix_payload
                                    if parent_plan_context.matrix_available else None,
                                    stable_stage_id,
                                )
                                marker_row_ids = phase_payload.get(
                                    "inherited_matrix_row_ids", []
                                )
                                if not isinstance(marker_row_ids, list) or any(
                                    not isinstance(item, str) for item in marker_row_ids
                                ) or tuple(marker_row_ids) != parent_matrix_row_ids:
                                    raise AgentLoopError(
                                        "Fresh decomposition child phase inherited matrix rows "
                                        "do not match the approved parent owner allocation."
                                    )
                                expected_identity = phase_identity(
                                    parent_issue=parent_issue_context.number,
                                    plan_hash=phase_plan_hash,
                                    topology_source=EXECUTION_TOPOLOGY_SOURCE,
                                    phase_index=phase_index,
                                    phase=phase,
                                    stage_id=stable_stage_id,
                                    execution_strategy_contract_version=1,
                                )
                                if (
                                    phase_payload.get("identity") != expected_identity
                                    or phase_payload.get("recommendation_digest")
                                    != normalized.recommendation_digest
                                ):
                                    raise AgentLoopError(
                                        "Fresh decomposition child phase identity does not match the approved parent topology."
                                    )
                                summary = find_existing_decomposition(
                                    parent_issue_context.comments,
                                    parent_issue=parent_issue_context.number,
                                    plan_hash=phase_plan_hash,
                                    strategy="staged",
                                    topology_source=EXECUTION_TOPOLOGY_SOURCE,
                                    recommendation_digest=normalized.recommendation_digest,
                                    plan_subject=parent_plan_context.plan_subject,
                                )
                                if summary is None or summary.mode not in {
                                    "decompose-only", "implement-by-phase"
                                }:
                                    raise AgentLoopError(
                                        "Fresh decomposition child phase has no matching canonical parent topology summary."
                                    )
                                if (
                                    len(summary.phase_identities) != len(normalized.phases)
                                    or summary.phase_identities[phase_index - 1] != expected_identity
                                    or summary.stage_ids[phase_index - 1] != stable_stage_id
                                ):
                                    raise AgentLoopError(
                                        "Fresh decomposition child phase disagrees with the parent topology summary."
                                    )
                                # The decomposition summary records how the
                                # topology was first materialized and is
                                # intentionally not rewritten when a later
                                # implement-by-phase invocation dispatches a
                                # child. Inventory parent handoffs by phase
                                # instead of using that immutable mode.
                                phase_handoffs = tuple(
                                    handoff
                                    for handoff in find_phase_implementation_handoffs_for_parent(
                                        parent_issue_context.comments,
                                        parent_issue=parent_issue_context.number,
                                    )
                                    if (
                                        handoff.phase_index == phase_index
                                        or handoff.stage_id == stable_stage_id
                                        or handoff.child_issue_number == issue_context.number
                                    )
                                )
                                if len(phase_handoffs) > 1:
                                    raise AgentLoopError(
                                        "Fresh decomposition child phase has multiple parent "
                                        "implementation handoffs for the same phase."
                                    )
                                phase_handoff = phase_handoffs[0] if phase_handoffs else None
                                if phase_handoff is not None and tuple(
                                    phase_handoff.inherited_matrix_row_ids
                                ) != parent_matrix_row_ids:
                                    raise AgentLoopError(
                                        "Fresh decomposition child implementation handoff has an "
                                        "unbound or incomplete parent matrix assignment."
                                    )
                                if phase_handoff is not None:
                                    # Shared reconciliation rule (#808): the
                                    # PR binds to the reconciled handoff
                                    # disposition, never to the phase alone.
                                    stage_overrides = collect_child_disposition_overrides(
                                        parent_comments=parent_issue_context.comments,
                                        child_comments=issue_context.comments,
                                        parent_issue=parent_issue_context.number,
                                        plan_hash=phase_plan_hash,
                                        topology_stage_ids=tuple(
                                            item.stage_id or "" for item in normalized.phases
                                        ),
                                        routed_stage_id=stable_stage_id,
                                        child_stage_id=stable_stage_id,
                                        child_issue_number=issue_context.number,
                                    )
                                    handoff_disposition = reconcile_handoff_disposition(
                                        phase, phase_handoff, stage_overrides
                                    )
                                if phase_handoff is not None and (
                                    phase_handoff.plan_hash != phase_plan_hash
                                    or phase_handoff.mode != "implement-by-phase"
                                    or phase_handoff.child_issue_number != issue_context.number
                                    or phase_handoff.phase_index != phase_index
                                    or (
                                        handoff_disposition == EXECUTION_DISPOSITION_DIRECT
                                        and issue_handoff is not None
                                        and issue_handoff.plan_hash != phase_plan_hash
                                    )
                                    or phase_handoff.strategy != "staged"
                                    or phase_handoff.topology_source != EXECUTION_TOPOLOGY_SOURCE
                                    or phase_handoff.execution_strategy_contract_version != 1
                                    or phase_handoff.recommendation_digest != normalized.recommendation_digest
                                    or phase_handoff.stage_id != stable_stage_id
                                    or phase_handoff.plan_subject != parent_plan_context.plan_subject
                                    or phase_handoff.phase_title != phase.title
                                    or phase_handoff.automation != phase.automation
                                ):
                                    raise AgentLoopError(
                                        "Fresh decomposition child phase implementation handoff "
                                        "disagrees with the parent topology."
                                    )
                                if summary.mode == "implement-by-phase" and phase_handoff is None:
                                    raise AgentLoopError(
                                        "Fresh decomposition child phase has no matching canonical "
                                        "implementation handoff."
                                    )
                                if handoff_disposition == EXECUTION_DISPOSITION_PLANNING:
                                    # A planning child's PR binds to its
                                    # reviewed child plan hash; the parent
                                    # identity, summary, and inherited rows
                                    # were validated above.
                                    if (
                                        issue_handoff is None
                                        or not issue_handoff.plan_hash
                                        or issue_handoff.plan_hash == phase_plan_hash
                                    ):
                                        raise AgentLoopError(
                                            "Fresh decomposition child phase was routed to child "
                                            "planning, but its issue-to-PR handoff copies the parent "
                                            "phase hash instead of a reviewed child plan hash; a "
                                            "parent-hash copy is never child provenance."
                                        )
                                    child_plan_context = recover_approved_plan_context(
                                        issue_context.comments,
                                        expected_hash=issue_handoff.plan_hash,
                                    )
                                    if (
                                        not child_plan_context.is_available
                                        or not child_plan_context.canonical_text
                                    ):
                                        raise AgentLoopError(
                                            "Fresh decomposition child phase was routed to child "
                                            f"planning, but no reviewed approved child plan "
                                            f"{issue_handoff.plan_hash} is recoverable on the child "
                                            "issue; repair the child plan round or the issue-to-PR "
                                            "provenance."
                                        )
                                    planning_child_binding = _PlanningChildBinding(
                                        child_issue=issue_context.number,
                                        parent_issue=parent_issue_context.number,
                                        stage_id=stable_stage_id,
                                        parent_plan_context=parent_plan_context,
                                    )
                                    _require_admissible_pr_child_plan(
                                        issue_context.comments,
                                        config=config,
                                        binding=planning_child_binding,
                                        child_plan_context=child_plan_context,
                                        pr_number=pr_number,
                                    )
                                    approved_plan_context = attach_plan_implementation_notes(
                                        child_plan_context, runner=runner, config=config, sources=(issue_context,))
                                if phase_handoff is None:
                                    # A fresh child phase without a parent-owned
                                    # implementation handoff is independently
                                    # planned.  Its issue-to-PR handoff must
                                    # therefore bind to an approved plan on the
                                    # child issue itself.  Do not let the later
                                    # parent-plan recovery fallback turn a
                                    # copied parent hash into provenance.
                                    child_plan_context = recover_approved_plan_context(
                                        issue_context.comments,
                                        expected_hash=(
                                            issue_handoff.plan_hash
                                            if issue_handoff is not None
                                            else None
                                        ),
                                    )
                                    if (
                                        not child_plan_context.is_available
                                        or not (
                                            child_plan_context.canonical_text
                                            or child_plan_context.matrix_available
                                        )
                                    ):
                                        raise AgentLoopError(
                                            "Fresh decomposition child phase has no parent "
                                            "implementation handoff and no recoverable approved "
                                            "child plan; repair the child issue-to-PR provenance."
                                        )
                                    planning_child_binding = _PlanningChildBinding(
                                        child_issue=issue_context.number,
                                        parent_issue=parent_issue_context.number,
                                        stage_id=stable_stage_id,
                                        parent_plan_context=parent_plan_context,
                                    )
                                    _require_admissible_pr_child_plan(
                                        issue_context.comments,
                                        config=config,
                                        binding=planning_child_binding,
                                        child_plan_context=child_plan_context,
                                        pr_number=pr_number,
                                    )
                                    # The child has its own approved plan, so
                                    # its matrix owners are authoritative for
                                    # this PR. The parent stage ID is only the
                                    # binding used to validate inherited row
                                    # semantics; using it to scope the child
                                    # payload would make a valid one-shot child
                                    # (whose rows are owned by `one-shot`)
                                    # unenforceable. All applicable rows in
                                    # the separately approved child plan,
                                    # including inherited and child-local rows,
                                    # remain enforceable here.
                                    approved_plan_context = attach_plan_implementation_notes(
                                        child_plan_context, runner=runner, config=config, sources=(issue_context,))
                            else:
                                checkpoint = None
                                for topology_mode in ("decompose-only", "implement-by-phase"):
                                    checkpoint = find_existing_topology_checkpoint(
                                        parent_issue_context.comments,
                                        parent_issue=parent_issue_context.number,
                                        plan_hash=phase_plan_hash,
                                        mode=topology_mode,
                                    )
                                    if checkpoint is not None:
                                        break
                                stage_id = phase_index
                                if checkpoint is None or not 1 <= stage_id <= len(checkpoint.phases):
                                    raise AgentLoopError(
                                        "Decomposition child phase is not covered by a matching parent topology checkpoint."
                                    )
                                expected_identity = phase_identity(
                                    parent_issue=checkpoint.parent_issue,
                                    plan_hash=checkpoint.plan_hash,
                                    topology_source=checkpoint.topology_source,
                                    phase_index=stage_id,
                                    phase=checkpoint.phases[stage_id - 1],
                                )
                                if phase_payload.get("identity") != expected_identity:
                                    raise AgentLoopError(
                                        "Decomposition child phase identity does not match the parent topology checkpoint."
                                    )
                    if approved_plan_context is None or not approved_plan_context.is_available:
                        expected_plan_subject = None
                        one_shot_record = find_latest_one_shot_impl_handoff(
                            issue_context.comments,
                            parent_issue=issue_context.number,
                            mode="implement-one-shot",
                        )
                        if (
                            one_shot_record is not None
                            and one_shot_record.plan_hash == issue_handoff.plan_hash
                        ):
                            expected_plan_subject = one_shot_record.plan_subject or None
                        if approved_plan_context is None or not approved_plan_context.is_available:
                            approved_plan_context = recover_approved_plan_context(
                                issue_context.comments,
                                expected_hash=issue_handoff.plan_hash,
                                expected_subject=expected_plan_subject,
                            )
                            if (
                                not approved_plan_context.is_available
                                and not approved_plan_context.has_matching_candidate
                                and parent_issue_context is not None
                            ):
                                parent_candidate = recover_approved_plan_context(
                                    parent_issue_context.comments,
                                    expected_hash=issue_handoff.plan_hash,
                                    expected_subject=expected_plan_subject,
                                )
                                if parent_candidate.is_available:
                                    approved_plan_context = parent_candidate
                            # Notes of the plan's own scope; a parent source
                            # labels them with the parent-plan origin (#2145).
                            approved_plan_context = attach_plan_implementation_notes(
                                approved_plan_context, runner=runner, config=config,
                                sources=(issue_context, parent_issue_context))
                    if (
                        fresh_phase
                        and phase_handoff is not None
                        and handoff_disposition == EXECUTION_DISPOSITION_DIRECT
                        and approved_plan_context.matrix_available
                    ):
                        approved_plan_context = scope_approved_plan_matrix(
                            approved_plan_context,
                            execution_owner=stable_stage_id,
                            valid_stage_ids=tuple(stage.stage_id for stage in normalized.phases),
                        )
                    if not approved_plan_context.is_available:
                        raise AgentLoopError(
                            f"PR #{pr_number} is bound to approved plan {issue_handoff.plan_hash}, "
                            f"but the canonical plan could not be recovered: "
                            f"{approved_plan_context.diagnostic or 'no diagnostic available'} "
                            "Restore the plan round metadata or resume after repairing the issue handoff."
                        )
                    if (
                        approved_plan_context.is_available
                        and approved_plan_context.plan_hash != issue_handoff.plan_hash
                    ):
                        raise AgentLoopError(
                            "Recovered approved plan hash does not match the issue-side handoff."
                        )
            elif (
                recorded_pr_contract is not None
                and recorded_pr_contract.origin_flow == "approved-plan-implementation"
                and (
                    approved_plan_context is None
                    or not approved_plan_context.is_available
                )
            ):
                raise AgentLoopError(
                    f"PR #{pr_number} declares approved-plan provenance but issue #{issue_context.number} "
                    "has no matching issue-side handoff. Reconcile the handoff before reviewing."
                )
        if (
            closing_contract is not None
            and contract_needs_persisting
            and recorded_pr_contract is not None
            and recorded_pr_contract.origin_flow
            in {"issue-implementation", "approved-plan-implementation"}
            and issue_context is not None
            and issue_handoff_to_update is None
        ):
            issue_handoff_to_update = find_latest_issue_pr_handoff(
                issue_context.comments,
                issue_number=issue_context.number,
                repo=config.repo,
            )
            if (
                issue_handoff_to_update is not None
                and tuple(issue_handoff_to_update.expected_closing_issue_ids)
                != tuple(recorded_pr_contract.expected_closing_issue_ids)
            ):
                raise AgentLoopError(
                    "Issue-side and PR-side expected closing contracts disagree before "
                    "supersession; no durable metadata changed."
                )
        if (
            config.managed_ci
            and authenticated_managed_resume is not None
            and authenticated_managed_resume.origin == "issue-created"
            and closing_contract is not None
        ):
            # Reject an unapproved same-repository closing reference before
            # activation can apply the managed suppression label.  The later
            # per-round check remains necessary because the body can change
            # after this initial authentication boundary.
            validate_pr_expected_closing_issues(
                runner,
                config=config,
                pr_number=pr_number,
                expected_issue_ids=closing_contract.expected_closing_issue_ids,
                body=initial_pr_context.metadata.body,
                reject_unexpected=True,
            )
        # Issue-to-PR handoff board (#1373).  The PR board is this
        # invocation's board; the approved plan stays verified against the
        # board that approved it.  Derived read-only, before any workdir
        # setup, PR-side write or agent invocation, so a below-floor board is
        # refused with nothing posted.
        plan_handoff_board: PlanHandoffBoard | None = None
        if issue_context is not None and approved_plan_context is not None:
            plan_handoff_comments: Sequence[object] = issue_context.comments
            plan_handoff_issue_number: int | None = issue_context.number
            # Select the board from the issue that supplied this exact approved
            # plan. Unrelated child plan rounds must not replace a parent board.
            child_plan = recover_approved_plan_context(
                issue_context.comments,
                expected_hash=approved_plan_context.plan_hash,
                expected_subject=approved_plan_context.plan_subject,
            )
            if child_plan.is_available:
                if child_plan.canonical_text != approved_plan_context.canonical_text:
                    raise AgentLoopError("Named issue-to-PR handoff plan identity changed during recovery.")
            elif not child_plan.has_matching_candidate and parent_issue_context is not None:
                parent_plan = recover_approved_plan_context(
                    parent_issue_context.comments,
                    expected_hash=approved_plan_context.plan_hash,
                    expected_subject=approved_plan_context.plan_subject,
                )
                if parent_plan.is_available and parent_plan.canonical_text == approved_plan_context.canonical_text:
                    plan_handoff_comments = parent_issue_context.comments
                    plan_handoff_issue_number = parent_issue_context.number
                else:
                    plan_handoff_comments = ()
            else:
                plan_handoff_comments = ()
            plan_verification = None
            if plan_handoff_comments:
                from .plan_board_state import admitted_issue_comments

                plan_handoff_comments, plan_handoff_actor = admitted_issue_comments(
                    runner,
                    config=config,
                    issue_number=plan_handoff_issue_number,
                    comments=plan_handoff_comments,
                )
                plan_verification = derive_plan_verification_context(
                    plan_handoff_comments,
                    issue_number=plan_handoff_issue_number,
                    trusted_actor=plan_handoff_actor,
                )
            if plan_verification is not None:
                plan_handoff_board = resolve_plan_handoff_board(config, plan_verification)
                config = plan_handoff_board.config
                if plan_handoff_board.changed:
                    log(
                        config,
                        f"PR #{pr_number}: reviewer board "
                        f"{', '.join(seat.seat_id for seat in plan_handoff_board.pr_seats)} differs from "
                        "the approved plan board "
                        f"{', '.join(plan_verification.effective_reviewers)}; "
                        "recording an operator reconfiguration.",
                    )
        handoff_floor_authorizations = (
            plan_handoff_board.signed_authorizations
            if plan_handoff_board is not None else ()
        )
        # A signed PR amendment can authorize a reduced PR board.  Its lineage
        # is resolved read-only here, so a malformed amendment history or a
        # below-floor board is refused before managed-CI activation, any
        # PR-side write, workdir setup, or agent invocation.  The later
        # startup block resolves the same lineage again for scheduling.
        _enforce_pr_board_floor(
            runner,
            config=config,
            pr_context=initial_pr_context,
            pr_number=pr_number,
            handoff_authorizations=handoff_floor_authorizations,
        )
        if config.pr_convert_evidence_rows and not operator_conversion_preflighted:
            # The PR-bound plan is now recovered read-only (#1325).
            preflight_operator_evidence_conversion(
                runner,
                config,
                pr_number=pr_number,
                comments=initial_pr_context.comments,
                head_sha=initial_pr_context.metadata.head_sha,
                approved_plan_context=approved_plan_context,
            )
            operator_conversion_preflighted = True
        if not workdirs_ready:
            ensure_agent_workdirs(config, runner)
        config = _freeze_prompt_architecture(
            runner,
            config,
            target_revision=initial_pr_context.metadata.base_branch,
            candidate_revision=initial_pr_context.metadata.head_sha,
            pr_pair=True,
        )
        if config.review_parallel:
            _ensure_parallel_reviewer_workdirs(config, flag_name="--review-parallel", role_label="reviewer")
        # Select managed activation before any PR-side contract/comment write.
        # In particular, an authenticated ready/unlabeled re-entry reached by
        # implicit auto-merge must be able to stop with the PR untouched.
        activation = activate_managed_ci(
            runner,
            config=config,
            pr_number=pr_number,
            metadata=initial_pr_context.metadata,
            managed_resume=authenticated_managed_resume,
            resume_origin=(
                "source-managed"
                if managed_pr_origin is not None and authenticated_managed_resume is None
                else None
            ),
        )
        if activation is not None and activation.activation_path == "ordinary_fallback":
            ordinary_recovery_selected = True
            ordinary_recovery = activation.ordinary_recovery
            managed_ci = None
            log(
                config,
                f"PR #{pr_number}: ordinary recovery selected; "
                "the previous managed activation is not being resumed"
                + (f". {activation.state_report}" if activation.state_report else ""),
            )
            if ordinary_recovery is None:
                if activation.state_report:
                    # #1067: after a mutation by this run, print the measured
                    # state instead of asserting that the PR is still draft.
                    print(
                        f"PR #{pr_number} was not merged because managed recovery provenance or "
                        f"an unlabeled CI route is unavailable. {activation.state_report}"
                    )
                    return 0
                if managed_pr_origin is not None:
                    print(source_recovery_advice(config, pr_number))
                else:
                    command = render_managed_ci_resume_command(config, pr_number=pr_number, managed_ci=True)
                    print(f"PR #{pr_number} remains draft and unmerged because managed recovery provenance or "
                          f"an unlabeled CI route is unavailable. Resume with `{command}`.")
                return 0
        else:
            managed_ci = activation
        log(config, f"Validating PR #{pr_number}")
        validate_open_pr(runner, config=config, pr_number=pr_number)
        # The shared merge step re-checks the body against the final contract. It may differ
        # from the incoming config: recorded only, or cleared for a legacy Refs-only PR (#2275).
        config = dataclasses_replace(
            config,
            expected_closing_issue_ids=(
                None if closing_contract is None else closing_contract.expected_closing_issue_ids
            ),
        )
        if closing_contract is not None:
            validate_pr_expected_closing_issues(
                runner,
                config=config,
                pr_number=pr_number,
                expected_issue_ids=closing_contract.expected_closing_issue_ids,
                body=initial_pr_context.metadata.body,
                reject_unexpected=config.managed_ci and issue_context is not None,
            )
            if contract_needs_persisting:
                post_trusted_pr_comment(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    body=TrustedBody.canonical(
                        format_pr_contract_comment(closing_contract),
                        expected_tokens=("AGENT_PR_EXPECTED_CLOSING_ISSUES",),
                    ),
                )
            if (
                contract_needs_persisting
                and recorded_pr_contract is not None
                and recorded_pr_contract.origin_flow
                in {"issue-implementation", "approved-plan-implementation"}
                and issue_context is not None
                and issue_handoff_to_update is not None
            ):
                if issue_context.number != recorded_pr_contract.primary_issue_number:
                    raise AgentLoopError(
                        "The linked issue context does not match the issue-origin PR contract; "
                        "resume with the authoritative issue or PR metadata."
                    )
                pr_url, pr_head_sha = require_pr_metadata_for_handoff(initial_pr_context.metadata)
                post_issue_pr_handoff_comment(
                    runner,
                    config=config,
                    issue_number=issue_context.number,
                    pr_number=pr_number,
                    pr_url=pr_url,
                    pr_head_sha=pr_head_sha,
                    flow=recorded_pr_contract.origin_flow,
                    plan_hash=issue_handoff_to_update.plan_hash,
                    expected_closing_issue_ids=closing_contract.expected_closing_issue_ids,
                    supersedes_hash=closing_contract.supersedes_hash,
                    primary_issue_kept_open=closing_contract.primary_issue_kept_open,
                    # A closing-ID superset keeps the plan, so it keeps the
                    # plan's approval-time verdict (or its legacy absence).
                    plan_growth_verdict=(
                        issue_handoff_to_update.plan_growth_verdict
                        if recorded_pr_contract.origin_flow == "approved-plan-implementation"
                        else None
                    ),
                )
        def managed_ci_active(metadata: PullRequestMetadata) -> bool:
            """Drop adopted filtering immediately when its live handshake changes."""
            nonlocal managed_ci
            if managed_ci is None:
                return False
            if revalidate_adopted_managed_ci(
                runner, config=config, pr_number=pr_number, metadata=metadata, contract=managed_ci
            ):
                if managed_ci.origin in {"issue-created", "source-managed"} or managed_ci.issue_created_pr:
                    label_state = managed_label_present(
                        runner, config=config, pr_number=pr_number,
                    )
                    if label_state is True:
                        return True
                    if config.managed_ci:
                        raise AgentLoopError(
                            f"PR #{pr_number} lost its authenticated `{MANAGED_LABEL}` suppression label; "
                            "managed qualification is cancelled and the head is not qualified."
                        )
                    managed_ci = None
                    return False
                return True
            if managed_ci.adopted_existing_pr:
                if config.managed_ci:
                    raise AgentLoopError(
                        f"PR #{pr_number} managed-CI adoption provenance changed; "
                        "managed qualification is cancelled and the head is not qualified."
                    )
                if not release_adopted_managed_ci(
                    runner, config=config, pr_number=pr_number, contract=managed_ci
                ):
                    log(
                        config,
                        f"PR #{pr_number}: unable to release invocation-owned managed-CI label"
                        + managed_ci.release_diagnostic,
                    )
            log(config, f"PR #{pr_number}: managed-CI adoption provenance changed; using ordinary CI")
            managed_ci = None
            return False
        memory = prepare_agent_memory(runner, config)
        from .reviewer_seats import reviewer_seat_binding
        seat_binding = reviewer_seat_binding(config)

        capture_scopes = {}
        capture_binding = None

        def bound_pr_metadata(**fields: object) -> PostedRoundMetadata:
            if fields.get("role") == "reviewer" and fields.get("agent") in capture_scopes:
                fields["review_scope"] = capture_scopes[fields["agent"]]
            if fields.get("role") == "reviewer" and capture_binding is not None:
                fields["capture_review_binding"] = capture_binding
            if fields.get("role") == "summary" and capture_scopes:
                fields["review_scope"] = {"kind": "capture-reconciliation", "assignments": capture_scopes}
            fields["post_merge_registry"] = post_merge_run.registry
            fields["post_merge_diagnostics"] = post_merge_run.diagnostics
            metadata = PostedRoundMetadata(**fields)
            return (
                dataclasses_replace(metadata, seat_binding=seat_binding)
                if seat_binding is not None and metadata.flow == "pr"
                else metadata
            )
        reviewer_session_ids: dict[AgentName, str | None] = {}
        unavailable_reviewer_failures: dict[AgentName, AgentInvocationError] = {}
        pr_force_reinvoke_seats: set[str] = set()  # failed seats of a continued round (#2129)
        configured_reviewers = reviewers(config)
        scheduler_capabilities = policy_capabilities(config.pr_review_policy)
        # Historical variable name retained for compatibility with helpers and
        # tests; it now means any scheduler-enabled PR policy.
        selective_policy = scheduler_capabilities.scheduler_enabled
        scheduler_contract = make_contract(
            tuple(agent_display_name(reviewer) for reviewer in configured_reviewers),
            config.pr_review_policy,
            config.pr_review_broad_rules,
            (
                agent_display_name(config.primary_reviewer)
                if config.primary_reviewer is not None
                else None
            ),
        )
        reviewer_acquisition_contract: dict[str, tuple[object, ...]] = {}
        from .reviewer_seats import SeatAgent, seat_backend
        for reviewer in configured_reviewers:
            invocation = resolve_invocation(config, provider=reviewer, role="reviewer")
            reviewer_acquisition_contract[agent_display_name(reviewer)] = (
                reviewer.model_chain if isinstance(reviewer, SeatAgent) else invocation.configured_model,
                invocation.resolved_effort,
                seat_backend(reviewer),
            )
        # Two separate full-board latches (#840).  The operator latch is the
        # explicit ``--pr-review-force-full`` authorization (or a persisted
        # operator-sourced record); it is durable for the run and every resume.
        # ``scheduler_force_full`` is the automatic recovery latch.  Under the
        # staged policy it is restored and raised only after a qualified panel
        # opening; before one, automatic fallbacks re-invoke only the primary.
        scheduler_operator_force_full = bool(config.pr_review_force_full)
        scheduler_force_full = False
        # Automatic fallback reasons raised outside the scheduler block.  The
        # staged policy consumes them per decision; other policies latch.
        pending_automatic_fallback_reasons: list[str] = []
        scheduler_calls_avoided = 0
        final_sweep_pending = False
        def stop_pre_panel(message: str, *, round_number: int | None) -> None:
            """Log and post the pre-panel diagnostic, then stop before any reviewer."""
            label = f"round {round_number}" if round_number is not None else "startup"
            log(config, f"{label.capitalize()}: {message}")
            # Plain audit text only: no round metadata that could later be
            # mistaken for a scheduler checkpoint or a panel opening.
            post_pr_comment(
                runner,
                config=config,
                pr_number=pr_number,
                body=render_pr_scheduling_diagnostic(label, message),
            )
            raise PrePanelSafetyError(message)

        def stop_for_human_decision(
            exc: HumanDecisionRequiredError, *, round_number: int
        ) -> NoReturn:
            if post_merge_run.diagnostics:
                exc = exc.with_context(post_merge_run.context())
            if waiver_record := evidence_waiver.render_waiver_summary():  # stop record (#2217)
                exc = exc.with_context(waiver_record)
            _stop_for_human_decision(
                runner, config=config, pr_number=pr_number, exc=exc,
                round_number=round_number, post_comment=post_pr_comment,
            )

        def stop_if_census_only(checks: object, *, round_number: int, head_sha: str | None, items: object) -> None:
            if (census_stop := census_only_stop_decision(
                runner, config, pr_number=pr_number, head_sha=head_sha, approved_plan_context=approved_plan_context,
                open_items=items, pr_checks=checks, signed_references=current_signed_references(),  # type: ignore[arg-type]
            )) is not None:
                stop_for_human_decision(census_stop, round_number=round_number)

        live_evidence_requirements = []
        unchanged_head_approvals = {}
        human_evidence = HumanEvidenceRun(config, pr_number)  # --pr-human-evidence (#2063)

        def evidence_freeze_gate(*args, round_number: int, **kwargs):
            kwargs["items"][:] = human_evidence.normalize(kwargs["items"], round_number=round_number, head_sha=kwargs.get("head_sha"), clearances=kwargs.get("clearances", ()))
            kwargs["live_requirements"] = live_evidence_requirements
            kwargs["configured_reviewers"] = tuple(agent_display_name(r) for r in configured_reviewers)
            kwargs["carried_reviews"] = tuple(unchanged_head_approvals.values())
            try:
                return _evidence_freeze_gate(*args, round_number=round_number, **kwargs)
            except HumanDecisionRequiredError as exc:
                stop_for_human_decision(exc, round_number=round_number)

        # A scheduler contract written by an earlier run is immutable. Missing
        # legacy scheduler fields intentionally mean "use the full board".
        try:
            startup_records = _extract_round_metadata_records(initial_pr_context.comments, flow="pr")
        except AgentLoopError as exc:
            if not scheduler_capabilities.requires_primary:
                raise
            # Staged policy: panel state is unknowable.  Stop through the same
            # no-reviewer diagnostic path as an in-round decode failure.
            stop_pre_panel(undecodable_history_message(exc), round_number=None)
            raise
        reserved_visual_number = reserved_visual_item_number(initial_pr_context.comments, startup_records)
        startup_records = drop_visual_records(startup_records, config)
        human_evidence.seed(startup_records, _extract_round_metadata_records(initial_pr_context.comments, flow=HUMAN_CHECKS_FLOW))
        # Advisory per-run finding history (#1273), seeded once from the records
        # just extracted through the authoritative path above.
        pr_finding_history = FindingHistoryLedger(
            _HISTORY_PHASE_PR, log=lambda message: log(config, message)
        )
        pr_finding_history.seed_from_records(
            startup_records,
            reconciliation_mode=(
                "owner-scoped"
                if scheduler_capabilities.owner_scoped_reconciliation
                else "aggregate"
            ),
            same_status="same-pr",
        )
        # Publication-only pending future follow-ups (#1389): items deferred on
        # a round that did not approve (a `future` disposition in compact
        # context, or a ledger future item lost to recovery) are replayed from
        # the posted round records and published at approval.  They are never
        # coder work, reviewer carried items, or round state.
        pending_future_items: dict[str, UnresolvedReviewItem] = {
            item.item_id: item
            for item in drop_visual_items(canonical_deferred_history_items(
                startup_records,
                reconciliation_mode=(
                    "owner-scoped"
                    if scheduler_capabilities.owner_scoped_reconciliation
                    else "aggregate"
                ),
                same_status="same-pr",
            ), config)
        }
        startup_records = authority_records(startup_records)
        # Signed reviewer-board amendments (#943) live on the PR itself, in
        # the same comment list as the PR scheduler records, for issue-mode
        # and standalone runs alike.  A PR amendment on the owning issue is
        # never ordered against PR comments; it fails closed.
        if issue_context is not None:
            reject_misplaced_pr_amendments(
                issue_context.comments, issue_number=issue_context.number
            )
        pr_amendment_diagnostics: list[str] = []
        pr_board_amendments = collect_reviewer_board_amendments(
            initial_pr_context.comments,
            flow="pr",
            pr_number=pr_number,
            ignored_sink=pr_amendment_diagnostics,
        )
        for diagnostic in pr_amendment_diagnostics:
            log(config, f"PR #{pr_number}: {diagnostic}")
        # The PR board lineage (#1376): the root anchor, orchestrator-authored
        # board-change links and signed amendments (#943) in one ordered chain,
        # resolved read-only from the PR's own comments for every policy.  A
        # configured board that differs from the effective board becomes one
        # board-change link, floor-checked before it is posted; a policy or
        # broad-rule change stays contract drift.
        pr_board_state = resolve_pr_board_state(
            runner,
            config=config,
            pr_number=pr_number,
            comments=initial_pr_context.comments,
            drift_error=lambda persisted, detail: _pr_contract_drift_error(
                persisted,
                detail,
                pr_number=pr_number,
                configured=scheduler_contract,
                start_round_number=lambda: _pr_amendment_start_round(
                    initial_pr_context, configured_reviewers, scheduler_capabilities,
                    runner=runner, config=config,
                ),
                amendments_recognized=bool(pr_board_amendments),
            ),
            handoff_authorizations=(
                plan_handoff_board.signed_authorizations
                if plan_handoff_board is not None else ()
            ),
            floor_refusal_hint=lambda persisted, refused: _board_amendment_route_clause(
                flow="pr",
                issue_number=None,
                pr_number=pr_number,
                persisted=persisted,
                configured=refused,
                start_round_number=lambda: _pr_amendment_start_round(
                    initial_pr_context, configured_reviewers, scheduler_capabilities,
                    runner=runner, config=config,
                ),
                amendments_recognized=bool(pr_board_amendments),
            ),
        )
        pr_contract_lineage = pr_board_state.lineage
        # The operator may keep the original board configured and let the signed
        # amendment do the removing (#1133).  Rebind every later board read to
        # the amended board so scheduling, prompts, and the gate agree.
        operator_reviewers = reviewers(config)
        pr_effective_contract = pr_contract_lineage.current_contract
        if pr_board_state.rebound:
            effective_names = set(pr_effective_contract.required_reviewers)
            log(
                config,
                f"PR #{pr_number}: configured reviewer board "
                f"{', '.join(agent_display_name(r) for r in operator_reviewers)} differs from "
                "the signed amended board "
                f"{', '.join(pr_effective_contract.required_reviewers)}; using the amended board.",
            )
            config = dataclasses_replace(
                pr_board_state.config, pr_seat_binding_override=seat_binding,
            )
            configured_reviewers = reviewers(config)
            reviewer_acquisition_contract = {
                name: value
                for name, value in reviewer_acquisition_contract.items()
                if name in effective_names
            }
        scheduler_contract = pr_effective_contract
        pr_reconciliation_mode = (
            "owner-scoped" if scheduler_capabilities.owner_scoped_reconciliation else "aggregate"
        )
        pr_board_activation = pr_board_state.activation
        pr_board_anchor_round: ResumedReviewRound | None = None
        if (
            pr_board_activation is not None
            and pr_board_activation.link is not None
            and pr_board_activation.link.advance
        ):
            # Collect the anchor round under the predecessor board, never the
            # invocation board, so an outgoing reviewer's records are kept.  A
            # resume that no longer re-enters the link's anchor round fails
            # closed before any post (D4a).
            anchor_round = pr_board_activation.link.anchor_round
            predecessor = pr_board_state.predecessor_board
            assert predecessor is not None
            pr_board_anchor_round = _resume_pr_round_admitted(
                runner,
                config=config,
                pr_number=pr_number,
                comments=initial_pr_context.comments,
                head_sha=initial_pr_context.metadata.head_sha,
                configured_reviewers=identity_agents(predecessor),
                reconciliation_mode=pr_reconciliation_mode,
            )
            if pr_board_anchor_round is None:
                anchor = board_anchor(startup_records)
                pr_board_anchor_round = ResumedReviewRound(
                    round_number=anchor.round_number,
                    prior_items=tuple(anchor.ledger),
                    coder_output=None,
                    completed_reviews=(),
                    next_unresolved_item_number=1,
                )
            if pr_board_anchor_round.round_number != anchor_round:
                raise AgentLoopError(
                    f"PR #{pr_number}: the reviewer-board change is anchored at round "
                    f"{anchor_round}, but the durable resume re-enters round "
                    f"{pr_board_anchor_round.round_number}; refusing to activate it. No agent "
                    "was invoked."
                )
        if pr_board_state.candidate is not None:
            candidate = pr_board_state.candidate
            log(
                config,
                f"PR #{pr_number}: reviewer board changed from {candidate.old_board.label()} "
                f"to {candidate.new_board.label()}; recording the change effective from round "
                f"{candidate.effective_from_round}.",
            )
            if not link_already_posted(pr_board_state.comments, candidate.digest):
                post_pr_comment(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    body=render_board_change_link(candidate.payload),
                )
        # Every PR round record this run posts carries the root anchor, the
        # governing board identity and the governing element's digest.
        pr_board_stamp = stamp_for_lineage(
            pr_contract_lineage, configured=identity_from_config(config)
        )
        pr_board_stamp_token = set_pr_board_stamp(pr_board_stamp)
        human_checks_token = set_human_checks_stamp(human_evidence)
        pr_amendment_digest = pr_contract_lineage.active_digest
        pr_amendment_checkpoint_pending = bool(pr_contract_lineage.pending_amendments)
        pr_qualification_board_check = qualification_board_check(
            runner,
            config=config,
            pr_number=pr_number,
            expected=identity_from_config(config),
            handoff_authorizations=(
                plan_handoff_board.signed_authorizations
                if plan_handoff_board is not None else ()
            ),
        )
        pr_fresh_from_rounds = pr_contract_lineage.fresh_from_rounds
        pr_primary_epoch_round = pr_contract_lineage.primary_epoch_round
        pr_pre_epoch_panel_items = pre_epoch_panel_items(startup_records, pr_contract_lineage)
        # Findings a closed-incomplete record carried forward (#2064): like pre-epoch
        # panel items, they never make a secondary an owner before a qualified opening.
        pr_closure_item_ids = {item.item_id for record in startup_records
                               if is_round_closed_incomplete(record.metadata) for item in record.metadata.new_items}
        if plan_handoff_board is not None and plan_handoff_board.changed:
            # One orchestrator-written audit record per derived board change,
            # before round 1; its digest makes every rerun a no-op.
            board_change = board_change_payload(
                plan_handoff_board,
                repo=config.repo,
                pr_number=pr_number,
                plan_hash=approved_plan_context.plan_hash if approved_plan_context is not None else None,
            )
            board_change_id = board_change_digest(board_change)
            if not board_change_audit_already_posted(initial_pr_context.comments, board_change_id):
                post_pr_comment(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    body=render_board_change_audit(
                        plan_handoff_board, board_change, board_change_id,
                    ),
                )
        # A checkpoint posted into an already reconciled round is inert for
        # every scheduler reader (#1553), except that a lineage-visible
        # amendment activation still carries the monotonic force-full latch
        # (#1559): a run interrupted after an activation-only record keeps it.
        restored_operator, restored_automatic = startup_force_full_latch(
            startup_records, requires_primary=scheduler_capabilities.requires_primary
        )
        scheduler_operator_force_full = scheduler_operator_force_full or restored_operator
        scheduler_force_full = scheduler_force_full or restored_automatic
        for record in drop_inert_post_reconciliation_checkpoints(startup_records):
            if record.metadata.scheduler_calls_avoided is not None:
                scheduler_calls_avoided = max(
                    scheduler_calls_avoided, record.metadata.scheduler_calls_avoided
                )
        def request_automatic_scheduler_fallback(reason: str) -> None:
            """Record an automatic full-board request (#840).

            Non-staged policies keep the historical durable latch.  The staged
            policy defers the decision to the scheduler block, which latches
            only after a qualified panel opening and otherwise re-invokes just
            the primary with full context.
            """
            nonlocal scheduler_force_full
            if scheduler_capabilities.requires_primary:
                if reason not in pending_automatic_fallback_reasons:
                    pending_automatic_fallback_reasons.append(reason)
            else:
                scheduler_force_full = True

        unresolved_items: list[UnresolvedReviewItem] = []
        pr_compact_prior_summaries: list[str] = []
        latest_coder_output: str | None = None
        latest_coder_coverage_map: str | None = None
        latest_coder_metadata: PostedRoundMetadata | None = None
        next_unresolved_item_number = 1
        start_round_number = 1
        resumed_round: ResumedReviewRound | None = None
        qualification_checkpoint: QualificationCheckpoint | None = None
        if reviewer_session_id is not None and configured_reviewers:
            # Backward-compatible single-reviewer resume support: older callers
            # pass one reviewer session, so attach it to the first configured reviewer.
            reviewer_session_ids[configured_reviewers[0]] = reviewer_session_id
        prefetched_pr_context: PullRequestReviewContext | None = None
        # Bounded-progress guard for merge-conflict rounds (#606): if the coder
        # is dispatched to resolve a conflict and the PR head is still exactly
        # the same head the next time a conflict dispatch is about to happen,
        # the coder round made no progress -- stop cleanly instead of looping.
        conflict_dispatch_head_sha: str | None = None
        latest_mergeability: PullRequestMergeability | None = None
        pr_board_carried = False
        pr_board_reentry = (
            pr_board_activation.effective_from_round
            if pr_board_anchor_round is not None and pr_board_activation is not None
            else None
        )
        if pr_board_anchor_round is None:
            resumed_round = _resume_pr_round_admitted(
                runner,
                config=config,
                pr_number=pr_number,
                comments=initial_pr_context.comments,
                head_sha=initial_pr_context.metadata.head_sha,
                configured_reviewers=configured_reviewers,
                reconciliation_mode=pr_reconciliation_mode,
            )
            if (
                (resumed_round is None or pr_contract_lineage.pending_amendments)
                and startup_records
                and comments_bear_board_change_links(initial_pr_context.comments)
            ):
                # With link history, re-enter after the highest recorded round
                # when it holds no record by a current seat (a recorded board
                # change removed them), or when a pending signed amendment takes
                # effect (every element takes effect after the one before it).
                # Its records are collected under every seat the lineage has
                # known, instead of restarting at round 1.
                anchor = board_anchor(startup_records)
                pr_board_anchor_round = _resume_pr_round_admitted(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    comments=initial_pr_context.comments,
                    head_sha=initial_pr_context.metadata.head_sha,
                    configured_reviewers=name_agents(tuple(pr_contract_lineage.last_seen)),
                    reconciliation_mode=pr_reconciliation_mode,
                )
                if (
                    pr_board_anchor_round is None
                    or pr_board_anchor_round.round_number != anchor.round_number
                ):
                    pr_board_anchor_round = ResumedReviewRound(
                        round_number=anchor.round_number,
                        prior_items=tuple(anchor.ledger),
                        coder_output=None,
                        completed_reviews=(),
                        next_unresolved_item_number=1,
                    )
                pr_board_reentry = anchor.round_number + 1
        if pr_board_anchor_round is not None:
            # Board-change carry-over (D4b): reconcile the anchor round's
            # persisted dispositions, merge its new findings and rebuild its
            # evidence requests, then re-enter the link's effective round once
            # with the anchor round's coder output as the artifact.  New-board
            # ownership is applied by the ledger view.
            assert pr_board_reentry is not None
            carry = carry_over_anchor_round(
                prior_items=pr_board_anchor_round.prior_items,
                completed_reviews=pr_board_anchor_round.completed_reviews,
                settled_new_items=pr_board_anchor_round.current_round_new_items,
                records=startup_records,
                round_number=pr_board_anchor_round.round_number,
                reconciliation_mode=pr_reconciliation_mode,
                evidence_clearances=pr_board_anchor_round.evidence_clearances,
                next_item_number=pr_board_anchor_round.next_unresolved_item_number,
            )
            resumed_round = dataclasses_replace(
                pr_board_anchor_round,
                round_number=pr_board_reentry,
                prior_items=tuple(carry.items),
                completed_reviews=(),
                current_round_new_items=(),
                next_unresolved_item_number=carry.next_item_number,
                reconciled=False,
                ledger_may_be_incomplete=False,
                qualification_checkpoint=None,
                # An evidence freeze stays in force across the change: the new
                # board answers new signed input at the frozen head in an
                # evidence-response pass (a removed requester's request then
                # needs every configured reviewer).  A release boundary is
                # dropped, so the new board reviews the head itself.
                evidence_boundary=(
                    pr_board_anchor_round.evidence_boundary
                    if pr_board_anchor_round.evidence_boundary is not None
                    and pr_board_anchor_round.evidence_boundary.phase == EVIDENCE_FREEZE_PHASE
                    else None
                ),
                broken_evidence_freeze_head=None,
                evidence_clearances=tuple(carry.evidence_clearances),
                head_review_recovery=None,
                # The re-entry keeps its own round rule; it is never closed.
                reconciliation_record=None,
            )
            pr_board_carried = True
            log(
                config,
                f"PR #{pr_number}: reviewer-board change carried round "
                f"{pr_board_anchor_round.round_number} findings into round {pr_board_reentry}",
            )
        pr_amendment_start_round = (
            resumed_round.round_number if resumed_round is not None else 1
        )
        require_amendment_activation(
            pr_contract_lineage,
            start_round_number=pr_amendment_start_round,
            template=lambda amendment, round_number: _pr_amendment_activation_template(
                amendment, round_number, lineage=pr_contract_lineage, pr_number=pr_number,
                resumed=resumed_round, pr_context=initial_pr_context, config=config,
                runner=runner,
            ),
        )
        pr_amendment_note: str | None = None
        if pr_contract_lineage.active_amendment is not None:
            pr_amended_contract = pr_contract_lineage.contracts[-1]
            _pr_view, pr_amendment_reassignments = apply_board_amendment_to_ledger(
                (
                    (*resumed_round.prior_items, *resumed_round.current_round_new_items)
                    if resumed_round is not None
                    else ()
                ),
                removed_reviewers=pr_contract_lineage.removed_reviewers,
                remaining_reviewers=pr_amended_contract.required_reviewers,
                primary_reviewer=pr_amended_contract.primary_reviewer,
            )
            pr_amendment_note = amendment_summary_line(
                pr_contract_lineage, pr_amendment_reassignments
            )
            log(config, f"PR #{pr_number}: {pr_amendment_note}")
            if not amendment_audit_already_posted(
                initial_pr_context.comments, pr_contract_lineage.active_amendment.digest
            ):
                post_pr_comment(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    body=render_amendment_audit_comment(
                        pr_contract_lineage,
                        start_round_number=pr_amendment_start_round,
                        reassignments=pr_amendment_reassignments,
                    ),
                )

        def announce_reduced_board_completion() -> str:
            """Durable reduced-board completion note (#943); returns stdout suffix."""
            if (
                pr_amendment_note is None
                or pr_contract_lineage.active_amendment is None
                # A board restored back to C0 is not reduced (#984).
                or not pr_contract_lineage.removed_reviewers
            ):
                return ""
            _post_reduced_board_completion_note(
                runner,
                config=config,
                pr_number=pr_number,
                digest=pr_contract_lineage.active_amendment.digest,
                note=pr_amendment_note,
            )
            return f" {pr_amendment_note}"

        def pr_ledger_view(
            items: Sequence[UnresolvedReviewItem],
        ) -> tuple[UnresolvedReviewItem, ...]:
            """Derived ledger with removed reviewers' ownership reassigned (#943, #1376).

            Seats removed by a signed amendment or a board-change link hand
            their unresolved items to the remaining board; nothing is cleared.
            """
            if not pr_contract_lineage.removed_reviewers:
                return tuple(items)
            amended = pr_contract_lineage.current_contract
            view, _reassignments = apply_board_amendment_to_ledger(
                items,
                removed_reviewers=pr_contract_lineage.removed_reviewers,
                remaining_reviewers=amended.required_reviewers,
                primary_reviewer=amended.primary_reviewer,
            )
            return view

        if resumed_round is not None:
            unresolved_items = list(resumed_round.prior_items)
            # The resumed ledger owns every item it still carries.
            for item in unresolved_items:
                pending_future_items.pop(item.item_id, None)
            pr_compact_prior_summaries = list(
                bound_compact_prior_summaries(resumed_round.compact_prior_summaries)
            )
            latest_coder_output = resumed_round.coder_output
            # A stored comment may predate the rendering boundary, so the map is
            # restored only for an applicable matrix and only when unambiguous.
            latest_coder_coverage_map = (
                initial_coverage_map
                if initial_coverage_map
                and resumed_round.coder_metadata is not None
                and resumed_round.coder_metadata.round_number == 1
                else None
            ) or (
                extract_coverage_map_section(
                    resumed_round.coder_comment_body,
                    expected_revision=(
                        resumed_round.coder_metadata.subject
                        if resumed_round.coder_metadata is not None else None
                    ),
                    # The coder's persisted response must not name the heading:
                    # otherwise the stored section may be coder-authored prose.
                    coder_response=(
                        resumed_round.coder_metadata.raw_structured_coder_response
                        if resumed_round.coder_metadata is not None else None
                    ),
                    require_coder_clean=True,
                )
                if coverage_map_applies(approved_plan_context)
                else None
            )
            latest_coder_metadata = resumed_round.coder_metadata
            qualification_checkpoint = resumed_round.qualification_checkpoint
            next_unresolved_item_number = resumed_round.next_unresolved_item_number
            start_round_number = resumed_round.round_number
            if pr_board_carried:
                # The re-entered round reviews the anchor round's artifact on
                # the new board; every required reviewer must see this head.
                final_sweep_pending = True
            log(config, f"PR #{pr_number}: resuming round {start_round_number}")
            if latest_coder_metadata is not None and any(
                "external/unrecorded head advance" in reason
                for reason in latest_coder_metadata.scheduler_reasons
            ):
                # The first post-recovery review must be full-board even when
                # the recovered coder checkpoint is the only current-head
                # record.  This is an audit decision, not the durable
                # operator force-full latch.
                final_sweep_pending = True
        watch_failure_extension_used = False
        watch_head_extension_used = False
        watch_seconds_remaining = float(config.ci_timeout_seconds)
        watch_attempts_remaining: int | None = None
        # The single plumbing rerun per approved head in this invocation (#1477);
        # deliberately not persisted, so each operator rerun may spend one.
        plumbing_reruns: dict[str, PlumbingRerunState] = {}
        managed_plumbing_reruns: set[str] = set()
        # One extra slot is only activated by a watcher-discovered failure on
        # the configured final round; ordinary review failures retain the cap.
        allowed_rounds = config.max_rounds
        if qualification_checkpoint is not None:
            if qualification_checkpoint.valid:
                if config.max_rounds <= qualification_checkpoint.allowed_rounds <= config.max_rounds + 2:
                    allowed_rounds = qualification_checkpoint.allowed_rounds
                    watch_failure_extension_used = qualification_checkpoint.watch_failure_extension_used
                    watch_head_extension_used = qualification_checkpoint.watch_head_extension_used
                else:
                    # A persisted ceiling outside this invocation's bounded
                    # repair budget is not an authorization to mint rounds.
                    qualification_checkpoint = QualificationCheckpoint.invalid(
                        "checkpoint budget is outside the configured bound"
                    )
                    request_automatic_scheduler_fallback(
                        "qualification checkpoint budget is outside the configured bound"
                    )
                    final_sweep_pending = True
            else:
                request_automatic_scheduler_fallback("qualification checkpoint is invalid")
                final_sweep_pending = True
        if resumed_round is not None and resumed_round.head_review_recovery is not None:
            log(
                config,
                f"PR #{pr_number}: resume from a {resumed_round.head_review_recovery} anchor "
                f"runs an ordinary review round {resumed_round.round_number} of the current head",
            )
        # Exact-head evidence state (#1068).  A freeze or release record is a
        # handoff boundary that carries the round budget; restore it under the
        # same bound as a qualification checkpoint before the pre-round guard.
        evidence_boundary = (
            resumed_round.evidence_boundary if resumed_round is not None else None
        )
        evidence_clearances: list[tuple[str, str]] = list(
            resumed_round.evidence_clearances if resumed_round is not None else ()
        )
        evidence_budget_correction_pending = False
        if evidence_boundary is not None:
            boundary_payload = (
                evidence_boundary.evidence_freeze
                if evidence_boundary.phase == EVIDENCE_FREEZE_PHASE
                else evidence_boundary.evidence_release
            )
            if (
                boundary_payload is not None
                and boundary_payload.valid
                and boundary_payload.budget_valid
                and boundary_payload.allowed_rounds is not None
                and config.max_rounds <= boundary_payload.allowed_rounds <= config.max_rounds + 2
            ):
                allowed_rounds = boundary_payload.allowed_rounds
                watch_failure_extension_used = bool(boundary_payload.watch_failure_extension_used)
                watch_head_extension_used = bool(boundary_payload.watch_head_extension_used)
            else:
                # Invalid-checkpoint defaults: the persisted ceiling is never an
                # authorization to mint rounds.
                allowed_rounds = config.max_rounds
                watch_failure_extension_used = False
                watch_head_extension_used = False
                request_automatic_scheduler_fallback("evidence record budget is invalid or out of bound")
                final_sweep_pending = True
                evidence_budget_correction_pending = bool(
                    evidence_boundary.phase == EVIDENCE_FREEZE_PHASE
                    and boundary_payload is not None
                    and boundary_payload.valid
                    and resumed_round is not None
                    and resumed_round.broken_evidence_freeze_head is None
                )
        # Set by the finalization gate to re-run the board at the same head
        # inside the current round: ``response`` when frozen evidence can be
        # answered, ``refresh`` for signed input that arrived before a freeze.
        pending_evidence_pass: str | None = None
        # Evidence conversion (#1325).  ``pending_conversion_pass`` marks the
        # same-head repeat after a conversion: the complete board re-reviews
        # fresh, without signed-input response semantics.  It is recovered on
        # resume from the latest admitted conversion record.  References
        # minted by this process are kept here and carried cumulatively, with
        # the admitted history, on every terminal evidence record.
        pending_conversion_pass = False
        signed_evidence_references_state: list[SignedEvidenceReference] = []
        # Conversion audits this process posted are trusted across rereads, so
        # a failed identity read never removes a conversion it just made.
        conversion_audits_state: list = []
        # Conversion records this process posted, as (round, record metadata).
        # Only these may be synthesized into a visibility fallback (#1664).
        own_conversion_records: list[tuple[int, PostedRoundMetadata]] = []
        # Rounds whose comment refresh failed right after this process's own
        # operator conversion: only there may the closure place it (#2163).
        own_conversion_refresh_failed: set[int] = set()
        # Per round, pre-conversion-only reviewers a refusal site named as peers:
        # history read through the converted ledger, never peers again (#2163).
        pr_conversion_hidden_peers: dict[int, set[str]] = {}

        def remember_own_conversion(round_number: int, head_sha: str | None, audit) -> None:
            own_conversion_records.append((
                round_number,
                PostedRoundMetadata(
                    flow="pr", role="summary", agent="Orchestrator",
                    round_number=round_number, subject=str(head_sha or "unknown"),
                    prior_items=(), state="blocking", phase=EVIDENCE_CONVERSION_PHASE,
                    evidence_conversion=audit,
                ),
            ))

        def discard_pre_conversion_spool(round_number: int, head_sha: str | None) -> None:
            # A withheld outcome from the pre-conversion pass never saw the
            # converted ledger, so the repeat must never replay it (#1664).
            # Only staging discards: a resumed repeat's spool belongs to the
            # repeat pass and is kept.
            _review_round_spool(
                config, surface="pr", number=pr_number,
                round_number=round_number, subject=str(head_sha or "unknown"),
            ).discard()

        round_history_references: tuple[SignedEvidenceReference, ...] = ()
        operator_conversion_pending = bool(config.pr_convert_evidence_rows)
        matrix_applies = bool(
            approved_plan_context is not None
            and approved_plan_context.matrix_available
            and approved_plan_context.risk_test_matrix_identity
        )
        if resumed_round is not None and matrix_applies:
            # A restart between the conversion record and the repeated reviews
            # resumes the repeat; an incomplete identity read stops here,
            # before any agent runs.
            pending_conversion_pass = conversion_repeat_round(
                admitted_pr_records(
                    runner, config, pr_number=pr_number,
                    comments=initial_pr_context.comments, resume=True,
                ),
                round_number=resumed_round.round_number,
                head_sha=initial_pr_context.metadata.head_sha,
            )

        def current_signed_references() -> tuple[SignedEvidenceReference, ...]:
            return _cumulative_references(
                (*round_history_references, *signed_evidence_references_state)
            )

        def stop_time_checks(head_sha: str | None) -> PullRequestChecks | None:
            """The current-head board for an evidence-only stop (#2215) or a conflict prompt (#2278)."""
            if pr_metadata.head_sha != head_sha:
                return None
            checks = get_pr_checks(runner, config=config, metadata=pr_metadata)
            return intermediate_managed_checks(checks) if managed_ci_active(pr_metadata) else checks
        # The signed-requirement IDs surfaced to the reviewers whose verdict the
        # next finalization relies on; ``None`` is an unverifiable baseline.
        evidence_revalidation_required, evidence_surfaced_baseline = release_revalidation(
            evidence_boundary, resumed_round
        )

        def collect_live_requirement_ids(context: PullRequestReviewContext) -> tuple[str, ...]:
            live_issue = (
                get_issue_context(runner, config=config, issue_number=issue_context.number)
                if issue_context is not None
                else None
            )
            live_parent = (
                get_issue_context(runner, config=config, issue_number=parent_issue_context.number)
                if parent_issue_context is not None
                else None
            )
            live_evidence_requirements[:] = post_merge_run.visible_requirements(
                _build_requirements_context(target_issue_context=live_issue, pr_context=context,
                    parent_issue_context=live_parent).effective_requirements)
            return _reviewer_requirement_identity_ids(live_evidence_requirements)

        # Both one-shot watcher extensions fit; evidence refresh repeats the round.
        round_sequence = _RepeatableRoundSequence(start_round_number, config.max_rounds + 3)

        def stage_same_head_evidence_pass(
            context: PullRequestReviewContext, *, current_round: int
        ) -> None:
            """Re-run the board at the same head inside ``current_round`` (#1068)."""
            nonlocal initial_pr_context, prefetched_pr_context, resumed_round
            nonlocal pending_evidence_pass, issue_context_refreshed
            nonlocal parent_issue_context_refreshed
            pending_evidence_pass = (
                "response"
                if any(
                    item.candidate_head_sha == context.metadata.head_sha
                    for item in _frozen_evidence_obligations(unresolved_items)
                )
                else "refresh"
            )
            resumed_round = None
            issue_context_refreshed = False
            parent_issue_context_refreshed = False
            if current_round == start_round_number:
                initial_pr_context = context
            else:
                prefetched_pr_context = context
            log(
                config,
                f"Round {current_round}: new signed human input reached PR #{pr_number} at "
                f"head {context.metadata.head_sha}; re-running the full review board at the "
                f"same head as an evidence {pending_evidence_pass} pass without advancing the round",
            )
            round_sequence.repeat_current()

        def stage_same_head_conversion_review(*, current_round: int) -> None:
            """Re-run the complete board at the same head after a conversion (#1325).

            An ordinary review pass, not a signed-input response: the round
            number and budget do not advance, and every configured reviewer is
            freshly invoked with the converted obligations in its prompt.
            """
            nonlocal initial_pr_context, prefetched_pr_context, resumed_round
            nonlocal pending_conversion_pass, issue_context_refreshed
            nonlocal parent_issue_context_refreshed
            context = get_observed_pr_review_context(runner, config=config, pr_number=pr_number)
            pending_conversion_pass = True
            discard_pre_conversion_spool(current_round, context.metadata.head_sha)
            resumed_round = None
            issue_context_refreshed = False
            parent_issue_context_refreshed = False
            if current_round == start_round_number:
                initial_pr_context = context
            else:
                prefetched_pr_context = context
            log(
                config,
                f"Round {current_round}: risk-matrix evidence converted at head "
                f"{context.metadata.head_sha}; re-running the full review board at the same "
                "head without advancing the round",
            )
            round_sequence.repeat_current()

        def stage_evidence_head_change(context: PullRequestReviewContext) -> None:
            """Hand a head that moved before the freeze to the new-head path."""
            nonlocal unresolved_items, prefetched_pr_context, resumed_round
            nonlocal final_sweep_pending
            unresolved_items = _advance_machine_obligations_for_head(
                release_evidence_freeze(unresolved_items),
                current_head_sha=context.metadata.head_sha,
            )
            prefetched_pr_context = context
            resumed_round = None
            final_sweep_pending = True
            log(
                config,
                f"PR #{pr_number} head changed to {context.metadata.head_sha} before the evidence "
                "gate; no freeze was published and the new head needs review",
            )

        # The head this process last dispatched a coder follow-up from; the
        # next round's snapshot may predate that coder record.
        last_dispatch_head: str | None = None

        def no_progress_route() -> str:
            # A finding a PR-mode coder turn cannot satisfy (such as a required
            # re-plan) must stop with a route (#985).
            if planning_child_binding is None:
                return ""
            return (
                "If the blocking finding requires re-planning the child plan, post the "
                "signed child-plan supersession record on child issue "
                f"#{planning_child_binding.child_issue} and rerun "
                f"`{_child_resume_hint(planning_child_binding.child_issue, EXECUTION_DISPOSITION_PLANNING)}`."
            )

        if visual_enabled:
            visual_history = admitted_visual_history(runner, config, pr_number, initial_pr_context.comments)
            visual_ledger = recover_visual_findings(visual_history, reconciliation_mode=pr_reconciliation_mode)
            unresolved_items = [item for item in unresolved_items if not is_visual_item(item)] + list(visual_ledger)
        else:  # No option: ignore carried visual findings but never reuse their IDs.
            unresolved_items = drop_visual_items(unresolved_items, config)
            next_unresolved_item_number = max(next_unresolved_item_number, reserved_visual_number + 1)
        if resumed_round is not None and tuple(unresolved_items) != resumed_round.prior_items:
            resumed_round = dataclasses_replace(resumed_round, prior_items=tuple(unresolved_items))
        if visual_enabled:
            next_unresolved_item_number = max(next_unresolved_item_number,
                max((int(item.item_id.split("-")[-1]) + 1 for record in visual_history if is_visual_review(record.metadata)
                     for item in (*record.metadata.prior_items, *record.metadata.new_items)
                     if item.item_id.startswith("item-") and item.item_id[5:].isdigit()), default=1))

        closed_incomplete_round: int | None = None  # set by a closed-incomplete rollover (#2064)
        for round_number in round_sequence:
            # The effective-board floor is checked at every round (pure, no I/O).
            check_lineage_floor(
                config,
                pr_contract_lineage,
                context=f"PR #{pr_number} round {round_number} reviewer board",
                handoff_authorizations=(
                    plan_handoff_board.signed_authorizations
                    if plan_handoff_board is not None else ()
                ),
            )
            evidence_pass = pending_evidence_pass
            pending_evidence_pass = None
            conversion_pass = pending_conversion_pass
            pending_conversion_pass = False
            if round_number > allowed_rounds:
                raise AgentLoopError(
                    _round_limit_diagnostic(
                        pr_number=pr_number,
                        round_number=allowed_rounds,
                        items=unresolved_items,
                        current_head_sha=(
                            prefetched_pr_context.metadata.head_sha
                            if prefetched_pr_context is not None
                            else initial_pr_context.metadata.head_sha
                        ),
                        sub_item_stall_rounds=config.no_progress_rounds,
                    ) + closure_round_limit_note(closed_incomplete_round, round_number)
                )
            coder_name = agent_display_name(config.coder)
            pre_review_tests_passed = False
            if pre_review_test_pending:
                run_pre_review_tests(runner, config)
                pre_review_tests_passed = bool(config.pre_review_tests and config.test_command)
                pre_review_test_pending = False
            if round_number == start_round_number:
                pr_context = initial_pr_context
            elif prefetched_pr_context is not None:
                pr_context = observe_pr_head(runner, config=config, pr_number=pr_number, context=prefetched_pr_context)
                prefetched_pr_context = None
            else:
                pr_context = get_observed_pr_review_context(runner, config=config, pr_number=pr_number)
            initial_pr_context = pr_context
            pr_metadata = pr_context.metadata
            historical_inputs_stale = False
            if qualification_checkpoint is not None and qualification_checkpoint.valid:
                checkpoint_base = pr_metadata.base_branch or config.base
                checkpoint_item = next(
                    (
                        item for item in unresolved_items
                        if _is_machine_obligation(item)
                        and item.obligation_kind == qualification_checkpoint.obligation_kind
                        and (item.obligation_identity or item.item_id)
                        == qualification_checkpoint.obligation_identity
                    ),
                    None,
                )
                checkpoint_head_matches = (
                    (
                        qualification_checkpoint.lifecycle == "repair_required"
                        and qualification_checkpoint.failed_head_sha == pr_metadata.head_sha
                    )
                    or (
                        qualification_checkpoint.lifecycle != "repair_required"
                        and qualification_checkpoint.candidate_head_sha == pr_metadata.head_sha
                        and qualification_checkpoint.failed_head_sha != pr_metadata.head_sha
                    )
                )
                checkpoint_stale = (
                    checkpoint_item is None
                    or not checkpoint_head_matches
                    or qualification_checkpoint.base_branch != checkpoint_base
                )
                if checkpoint_stale:
                    # Readiness is a cache, never authority.  A changed head,
                    # base, or obligation identity forces safe reconstruction
                    # and a full reviewer board before another qualification.
                    qualification_checkpoint = QualificationCheckpoint.invalid(
                        "checkpoint no longer matches the live qualification inputs"
                    )
                    request_automatic_scheduler_fallback(
                        "qualification checkpoint no longer matches the live inputs"
                    )
                    final_sweep_pending = True
            if issue_context is not None and not (
                round_number == start_round_number and issue_context_refreshed
            ):
                issue_context = get_issue_context(
                    runner, config=config, issue_number=issue_context.number
                )
            if issue_context is not None:
                issue_context_refreshed = True
            if parent_issue_context is not None and not (
                round_number == start_round_number and parent_issue_context_refreshed
            ):
                parent_issue_context = get_issue_context(
                    runner, config=config, issue_number=parent_issue_context.number
                )
            if parent_issue_context is not None:
                parent_issue_context_refreshed = True
            pr_comments = pr_context.comments
            # Operator evidence waivers (#2217): re-derived from this admitted
            # context before the round-start no-progress gate; never persisted.
            round_waivers = evidence_waiver.round_projection(
                config=config, pr_number=pr_number, context=pr_context,
                approved_plan_context=approved_plan_context,
            )
            evidence_waiver.activate(round_waivers)
            evidence_waiver.log_outcomes(log, config, round_number, round_waivers)
            if (waiver_audit := evidence_waiver.render_waiver_summary(round_waivers)) and not any(
                waiver_audit in (getattr(comment, "body", "") or "") for comment in pr_comments
            ):
                post_pr_comment(runner, config=config, pr_number=pr_number,
                                body=f"## Operator evidence waivers (round {round_number})\n\n{waiver_audit}\n\n-- coding-review-agent-loop")
            # No progress (#2097): K durable completed rounds at this exact head
            # with the same blocking items stop before any review of it, so a
            # resumed run stops where a live run would.  A moved head is
            # reviewed first.
            try:
                _pr_round_start_no_progress(
                    runner,
                    config,
                    pr_number=pr_number,
                    round_number=round_number,
                    comments=pr_comments,
                    head_sha=pr_metadata.head_sha,
                    open_items=unresolved_items,
                    route=no_progress_route(),
                    base_branch=pr_metadata.base_branch or config.base,
                    approved_plan_context=approved_plan_context,
                    read_checks=stop_time_checks, signed_references=current_signed_references(),
                )
            except HumanDecisionRequiredError as exc:
                stop_for_human_decision(exc, round_number=round_number)
            pr_posted_checkpoint: PostedRoundMetadata | None = None
            # A review round is a fresh acquisition boundary. Rebind the
            # candidate/base pair before constructing any reviewer prompt so
            # a coder push or retarget cannot be reviewed with stale
            # architecture prose. The approved reviewer identity is the
            # invalidation anchor; target-tip movement alone is intentionally
            # ignored by ArchitecturePair.identity().
            if config.architecture_context_enabled:
                stored_architecture_identity = _latest_pr_architecture_observation(
                    pr_comments, head_sha=pr_metadata.head_sha
                )
                round_architecture_config = _freeze_prompt_architecture(
                    runner,
                    config,
                    target_revision=pr_metadata.base_branch,
                    candidate_revision=pr_metadata.head_sha,
                    pr_pair=True,
                )
                round_architecture = round_architecture_config.architecture_context
                round_architecture_identity = (
                    round_architecture.identity()
                    if hasattr(round_architecture, "identity")
                    else None
                )
                if (
                    stored_architecture_identity is not None
                    and round_architecture_identity != stored_architecture_identity
                ):
                    # The scheduler will launch a full current-head review;
                    # persistence of that review makes this transition
                    # exact-once on resume.
                    final_sweep_pending = True
                    request_automatic_scheduler_fallback("architecture identity changed")
                config = round_architecture_config
            followup_source_context = _pr_followup_source_context(
                config=config,
                pr_number=pr_number,
                pr_metadata=pr_metadata,
                issue_context=issue_context,
            )
            if closing_contract is not None:
                validate_pr_expected_closing_issues(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    expected_issue_ids=closing_contract.expected_closing_issue_ids,
                    body=pr_metadata.body,
                    reject_unexpected=config.managed_ci and issue_context is not None,
                )
            if managed_ci_active(pr_metadata) and pre_review_tests_passed and pr_metadata.head_sha:
                publish_round_readiness(
                    runner,
                    config=config,
                    head_sha=pr_metadata.head_sha,
                )
            requirements_context = _build_requirements_context(
                target_issue_context=issue_context,
                pr_context=pr_context,
                parent_issue_context=parent_issue_context,
            )
            unresolved_items, human_requirements = round_start(post_merge_run, pr_context, unresolved_items, requirements_context.effective_requirements, round_number)
            dispute_release = round_dispute_release(pr_comments, unresolved_items, requirements_context.effective_requirements, latest_coder=latest_coder_metadata)
            if qualification_checkpoint is not None and qualification_checkpoint.valid:
                checkpoint_plan = (
                    approved_plan_context.plan_hash
                    if approved_plan_context is not None else None
                )
                checkpoint_inputs_stale = (
                    qualification_checkpoint.plan_digest is not None
                    and qualification_checkpoint.plan_digest != checkpoint_plan
                ) or (
                    qualification_checkpoint.requirements_digest is not None
                    and qualification_checkpoint.requirements_digest != _qualification_digest(
                        tuple(requirement.requirement_id for requirement in human_requirements)
                    )
                ) or (
                    qualification_checkpoint.acquisition_digest is not None
                    and qualification_checkpoint.acquisition_digest != _qualification_digest(
                        reviewer_acquisition_contract
                    )
                )
                if checkpoint_inputs_stale:
                    historical_inputs_stale = (
                        qualification_checkpoint.obligation_kind == "managed-exact-head-ci"
                        and qualification_checkpoint.lifecycle == "repair_required"
                    )
                    if not historical_inputs_stale:
                        qualification_checkpoint = QualificationCheckpoint.invalid(
                            "qualification inputs changed during resume"
                        )
                    request_automatic_scheduler_fallback("qualification inputs changed during resume")
                    final_sweep_pending = True
            current_resume = resumed_round if resumed_round is not None and round_number == resumed_round.round_number else None
            # One historical projection seeds reconciliation and this round's reviewer-owned set (#2020).
            unresolved_items = _reconcile_human_requirements_ack_item(
                current_resume.prior_items if current_resume is not None else unresolved_items,
                coder_output=latest_coder_output,
                human_requirements=(resumed_coder_requirements := historical_projection(human_requirements, (resumed_history := native_history(runner, config, pr_number, pr_comments))) if human_evidence.freeze else human_requirements),
                source_round=round_number, reviewer_owned_requirement_ids=(reviewer_owned_requirement_ids := reviewer_owned_ids(human_requirements, resumed_coder_requirements)),
                human_requirements_degraded=bool(latest_coder_metadata is not None and latest_coder_metadata.human_requirements_degraded),
            )
            superseded_requirement_ids = historical_superseded_ids(human_requirements, resumed_history) if human_evidence.freeze else ()  # Inert prompt rendering (#2101).
            # A CI obligation is bound to the head that failed.  Only a
            # strictly different live head may become a qualification
            # candidate; reviewer dispositions never perform this transition.
            unresolved_items = _advance_machine_obligations_for_head(
                unresolved_items,
                current_head_sha=pr_metadata.head_sha,
            )
            unresolved_items = human_evidence.normalize(unresolved_items, round_number=round_number, head_sha=pr_metadata.head_sha, clearances=evidence_clearances)
            # Live-head reconciliation of converted evidence (#1325): after the
            # authoritative (resume) ledger assignment, so the replacement can
            # never discard what it reopens, and the last assignment before the
            # mergeability gate, the evidence response head, the carried-ledger
            # snapshot, reviewer context and item partitioning.
            if matrix_applies:
                round_authority_records, round_authority_complete = round_evidence_authority_records(
                    runner,
                    config,
                    pr_number=pr_number,
                    comments=pr_comments,
                    ledger=unresolved_items,
                    force=operator_conversion_pending,
                )
                round_history_references, _round_audits = evidence_authority_from_records(
                    round_authority_records
                )
                unresolved_items = _reconcile_converted_evidence(
                    runner,
                    config,
                    pr_number=pr_number,
                    ledger=unresolved_items,
                    head_sha=pr_metadata.head_sha,
                    approved_plan_context=approved_plan_context,
                    in_process_references=signed_evidence_references_state,
                    records=round_authority_records,
                    history_complete=round_authority_complete,
                    in_process_audits=conversion_audits_state,
                ) if human_evidence.freeze else unresolved_items
            if operator_conversion_pending:
                # Operator conversion takes effect before any reviewer or coder;
                # an invalid row list fails closed before anything is posted.
                operator_conversion_pending = False
                operator_conversion = _pr_operator_evidence_conversion(
                    runner,
                    config,
                    pr_number=pr_number,
                    round_number=round_number,
                    head_sha=pr_metadata.head_sha,
                    approved_plan_context=approved_plan_context,
                    ledger=unresolved_items,
                    next_item_number=next_unresolved_item_number,
                    configured_reviewers=tuple(
                        agent_display_name(reviewer) for reviewer in configured_reviewers
                    ),
                    signed_evidence_references=current_signed_references(),
                )
                if operator_conversion is not None:
                    unresolved_items = list(operator_conversion.ledger)
                    next_unresolved_item_number = operator_conversion.next_item_number
                    conversion_audits_state.append(operator_conversion.audit)
                    remember_own_conversion(
                        round_number, pr_metadata.head_sha, operator_conversion.audit
                    )
                    # Earlier same-head approvals and resumed reviews never saw
                    # the converted ledger, so every reviewer reviews fresh.
                    conversion_pass = True
                    if current_resume is not None:
                        # The resumed round becomes a conversion handoff (#2163), as on
                        # resume: the converted ledger and no pre-conversion reviews or
                        # reconciliation, so no re-entry, closure or rollover restores them.
                        # The repeat is unreconciled and drops any freeze/release boundary,
                        # so it reviews and posts its own summary (#2174).
                        current_resume = dataclasses_replace(
                            current_resume, completed_reviews=(), reconciliation_record=None,
                            reconciled=False, evidence_boundary=None,
                            prior_items=tuple(unresolved_items),
                            next_unresolved_item_number=max(current_resume.next_unresolved_item_number,
                                                            next_unresolved_item_number))
                    discard_pre_conversion_spool(round_number, pr_metadata.head_sha)
                    # Re-admit conversion visibility; unsafe history never falls back.
                    try:
                        refreshed_pr_context = get_pr_review_context(runner, config=config, pr_number=pr_number)
                    except PrRoundHistoryError:
                        raise
                    except AgentLoopError as exc:
                        own_conversion_refresh_failed.add(round_number)
                        log(
                            config,
                            f"Round {round_number}: PR #{pr_number} comment refresh after the "
                            f"operator conversion failed ({exc}); keeping the earlier snapshot",
                        )
                    else:
                        refreshed_pr_context = observe_pr_head(
                            runner, config=config, pr_number=pr_number, context=refreshed_pr_context
                        )
                        if refreshed_pr_context.metadata.head_sha == pr_metadata.head_sha:
                            pr_context = refreshed_pr_context
                            initial_pr_context = refreshed_pr_context
                            pr_comments = refreshed_pr_context.comments
            # GitHub mergeability gate (#606): fetch and evaluate before starting
            # a review round so a confirmed conflict routes straight to the coder
            # instead of spending reviewer time (or later a full CI wait) on a
            # branch that cannot merge. `unknown` is left alone here so a
            # transient GitHub mergeability computation window never triggers an
            # unnecessary coder round.
            unresolved_items, next_unresolved_item_number = screenshot_coverage.restore_requests(
                runner, config=config, pr=pr_number, head=pr_metadata.head_sha, items=unresolved_items, number=next_unresolved_item_number, clearances=evidence_clearances, comments=pr_comments)
            unresolved_items = drop_visual_items(unresolved_items, config)
            unresolved_items = post_merge_run.apply(unresolved_items)
            round_start_mergeability = get_pr_mergeability(runner, config=config, pr_number=pr_number)
            latest_mergeability = round_start_mergeability
            unresolved_items = _reconcile_merge_conflict_item(
                unresolved_items,
                mergeability=round_start_mergeability,
                source_round=round_number,
                current_head_sha=pr_metadata.head_sha,
            )
            # A confirmed conflict from this probe is pending; so is a
            # preserved blocker from an earlier confirmed conflict that this
            # probe merely returned `unknown` for on the same head (a probe
            # hiccup, not evidence the conflict resolved) -- checking the
            # ledger, not the raw probe state, is what keeps the coder from
            # being bypassed by a transient GitHub mergeability failure.
            conflict_pending = any(
                item.item_id == MERGE_CONFLICT_ITEM_ID for item in unresolved_items
            )
            if conflict_pending:
                log(
                    config,
                    f"Round {round_number}: PR #{pr_number} has a merge conflict with "
                    f"{round_start_mergeability.base_branch or config.base or 'the base branch'}; "
                    f"skipping reviewers and routing to {agent_display_name(config.coder)}",
                )
            evidence_skip_reviewers = False
            broken_freeze_head = (
                current_resume.broken_evidence_freeze_head
                if current_resume is not None
                else None
            )
            if broken_freeze_head is not None:
                post_pr_comment(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    body=(
                        "## Exact-head evidence freeze broken\n\n"
                        f"The evidence freeze at `{broken_freeze_head}` was broken by an external "
                        f"push: the PR head is now `{pr_metadata.head_sha}`. Evidence recorded for "
                        "the old head does not carry forward. The requested evidence returns to "
                        "deferred and the new head gets a full review."
                        + _evidence_barrier_note(unresolved_items)
                        + "\n\n-- coding-review-agent-loop"
                    ),
                )
                log(
                    config,
                    f"Round {round_number}: evidence freeze at {broken_freeze_head} was broken by "
                    f"an external push to {pr_metadata.head_sha}; reviewing the new head in full",
                )
                final_sweep_pending = True
                request_automatic_scheduler_fallback("an external push broke an evidence freeze")
            live_evidence_boundary = (
                current_resume.evidence_boundary
                if current_resume is not None
                and broken_freeze_head is None
                and not current_resume.head_advanced_without_record
                and current_resume.evidence_boundary is not None
                and current_resume.evidence_boundary.subject == pr_metadata.head_sha
                else None
            )
            if live_evidence_boundary is not None:
                if any(
                    item.obligation_identity == "invalid-evidence-record"
                    for item in unresolved_items
                ):
                    raise AgentLoopError(
                        f"PR #{pr_number} has a malformed or contradictory persisted exact-head "
                        "evidence record at head "
                        f"{pr_metadata.head_sha}; it is kept as a non-bypassable blocker. No "
                        "coder, qualification, or merge was attempted. "
                        + _round_limit_diagnostic(
                            pr_number=pr_number,
                            round_number=round_number,
                            items=unresolved_items,
                            current_head_sha=pr_metadata.head_sha,
                            sub_item_stall_rounds=config.no_progress_rounds,
                        )
                    )
                freeze_payload = live_evidence_boundary.evidence_freeze
                if (
                    live_evidence_boundary.phase == EVIDENCE_FREEZE_PHASE
                    and freeze_payload is not None
                ):
                    # The freeze owns recovery even after receipts clear its ledger.
                    # Frozen rerun: one check snapshot and one mergeability
                    # observation (the round-start probe above) at H, with no
                    # CI wait and no qualification dispatch.
                    rerun_checks = get_pr_checks(runner, config=config, metadata=pr_metadata)
                    if managed_ci_active(pr_metadata):
                        rerun_checks = intermediate_managed_checks(rerun_checks)
                    rerun_stalled = {
                        (check.kind, check.name) for check in rerun_checks.infrastructure_stalls
                    }
                    rerun_failures = tuple(
                        check for check in rerun_checks.failing
                        if (check.kind, check.name) not in rerun_stalled
                    )
                    gate_reasons: list[str] = []
                    if rerun_failures:
                        failure_snapshot = dataclasses_replace(
                            rerun_checks, state="failing", failing=rerun_failures,
                            pending=(), missing_required=(), infrastructure_stalls=(),
                            required_checks=(), branch_protection_note=None,
                        )
                        details = _pr_check_details(failure_snapshot)
                        details.append(f"Frozen head: {pr_metadata.head_sha}")
                        had_ordinary_obligation = any(
                            _is_machine_obligation(item)
                            and item.obligation_kind == "github-pr-checks"
                            for item in unresolved_items
                        )
                        unresolved_items = _upsert_machine_obligation(
                            unresolved_items,
                            item_number=next_unresolved_item_number,
                            kind="github-pr-checks",
                            source_round=round_number,
                            text=_pr_check_blocking_review(pr_number, "failing", details),
                            failed_head_sha=pr_metadata.head_sha,
                        )
                        if not had_ordinary_obligation:
                            next_unresolved_item_number += 1
                        post_pr_comment(
                            runner, config=config, pr_number=pr_number,
                            body=_format_pr_checks_comment(pr_number, "failing", details),
                        )
                        gate_reasons.append("failing GitHub checks")
                    if conflict_pending:
                        gate_reasons.append("a merge conflict with the base branch")
                    if gate_reasons:
                        # Release before any budget check or dispatch; the
                        # repair then runs as round R+1 under the ordinary guard.
                        unresolved_items = _publish_evidence_release(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            round_number=round_number,
                            head_sha=str(pr_metadata.head_sha),
                            items=unresolved_items,
                            reason="machine-gate",
                            surfaced_requirement_ids=freeze_payload.signed_requirement_ids_at_freeze,
                            allowed_rounds=allowed_rounds,
                            watch_failure_extension_used=watch_failure_extension_used,
                            watch_head_extension_used=watch_head_extension_used,
                            clearances=evidence_clearances,
                            signed_evidence_references=current_signed_references(),
                            detail="; ".join(gate_reasons),
                        )
                        log(
                            config,
                            f"Round {round_number}: evidence freeze released at "
                            f"{pr_metadata.head_sha}: {'; '.join(gate_reasons)}",
                        )
                        evidence_skip_reviewers = True
                    elif human_evidence.releases_freeze(unresolved_items):
                        # A non-freeze mode (#2063) releases the native freeze; its items
                        # are already on the advisory list (or dropped under off).
                        unresolved_items = _publish_evidence_release(
                            runner, config=config, pr_number=pr_number, round_number=round_number,
                            head_sha=str(pr_metadata.head_sha), items=unresolved_items, reason="advisory-mode",
                            surfaced_requirement_ids=freeze_payload.signed_requirement_ids_at_freeze,
                            allowed_rounds=allowed_rounds, watch_failure_extension_used=watch_failure_extension_used,
                            watch_head_extension_used=watch_head_extension_used, clearances=evidence_clearances,
                            signed_evidence_references=current_signed_references())
                        evidence_skip_reviewers = evidence_revalidation_required = True
                        evidence_surfaced_baseline = freeze_payload.signed_requirement_ids_at_freeze
                    else:
                        if evidence_budget_correction_pending:
                            # Only the budget was invalid: keep the frozen
                            # ledger and re-persist one corrected record.
                            _publish_evidence_freeze(
                                runner,
                                config=config,
                                pr_number=pr_number,
                                round_number=round_number,
                                head_sha=str(pr_metadata.head_sha),
                                items=unresolved_items,
                                signed_requirement_ids=freeze_payload.signed_requirement_ids_at_freeze,
                                allowed_rounds=allowed_rounds,
                                watch_failure_extension_used=watch_failure_extension_used,
                                watch_head_extension_used=watch_head_extension_used,
                                clearances=evidence_clearances,
                                signed_evidence_references=current_signed_references(),
                                still_frozen=True,
                            )
                            evidence_budget_correction_pending = False
                        new_signed_ids = set(
                            _reviewer_requirement_identity_ids(human_requirements)
                        ) - set(freeze_payload.signed_requirement_ids_at_freeze)
                        coverage_released = not new_signed_ids and resume_scheduled(post_merge_run, config=config, head=pr_metadata.head_sha, items=unresolved_items, round_number=round_number, baseline=freeze_payload, collect_requirement_ids=collect_live_requirement_ids, clearances=evidence_clearances, references=current_signed_references())
                        coverage_released = coverage_released or (not new_signed_ids and evidence_waiver.resume_waived(runner, config=config, pr=pr_number, head=pr_metadata.head_sha, items=unresolved_items, round_number=round_number, baseline=freeze_payload, collect_requirement_ids=collect_live_requirement_ids, clearances=evidence_clearances, references=current_signed_references()))
                        coverage_released = coverage_released or (not new_signed_ids and screenshot_coverage.resume_frozen(runner, config=config, pr=pr_number, head=pr_metadata.head_sha, items=unresolved_items, round_number=round_number, baseline=freeze_payload, clearances=evidence_clearances, references=current_signed_references(), collect_requirement_ids=collect_live_requirement_ids))
                        if screenshot_coverage.stage_transition(coverage_released,
                            refresh=lambda context: stage_same_head_evidence_pass(context, current_round=round_number),
                            head_changed=stage_evidence_head_change):
                            continue
                        if not new_signed_ids and not coverage_released:
                            log(
                                config,
                                f"Round {round_number}: PR #{pr_number} remains frozen at "
                                f"{pr_metadata.head_sha}; no new signed human input",
                            )
                            stop_for_human_decision(HumanDecisionRequiredError(
                                _evidence_freeze_diagnostic(
                                    pr_number=pr_number,
                                    head_sha=pr_metadata.head_sha,
                                    items=unresolved_items,
                                )
                            ), round_number=round_number)
                        if coverage_released:
                            round_number = getattr(coverage_released, "round_number", round_number)
                            evidence_skip_reviewers = True
                        else:
                            evidence_pass = "response"
                        log(
                            config,
                            f"Round {round_number}: screenshot coverage release or new signed input at head "
                            f"{pr_metadata.head_sha}; re-invoking the full review board",
                        )
                elif live_evidence_boundary.phase == EVIDENCE_RELEASE_PHASE:
                    # The releasing pass already reviewed this head; resume at
                    # the boundary without re-invoking reviewers.
                    evidence_skip_reviewers = True
            evidence_response_head = (
                pr_metadata.head_sha
                if evidence_pass is not None
                and any(
                    item.candidate_head_sha == pr_metadata.head_sha
                    for item in _frozen_evidence_obligations(unresolved_items)
                )
                else None
            )
            if evidence_pass is not None:
                evidence_skip_reviewers = False
            full_board_pass = evidence_pass is not None or conversion_pass
            from .pr_loop_decisions import recovery_skips_reviewers
            skip_visual_for_recovery = recovery_skips_reviewers(current_resume, broken_freeze_head, qualification_checkpoint)
            visual_outcome = None
            try:
                if not visual_enabled:
                    pass  # No --review-images-* option: no visual attempt, boundary or metadata (#2070).
                elif not evidence_skip_reviewers and evidence_pass is None and not skip_visual_for_recovery:
                    unresolved_items = visual_run.rebind_items(unresolved_items, pr_ledger_view)
                    visual_outcome = visual_run.attempt(runner, config=config, metadata=pr_metadata,
                        checkout=active_workdir(config), items=unresolved_items, round_number=round_number,
                        managed=managed_ci is not None, usage_context=usage_context,
                        current_head=lambda: get_observed_pr_review_context(
                            runner, config=config, pr_number=pr_number).metadata.head_sha,
                        diagnostic=lambda message: log(config, message))
                    visual_run.outcomes[pr_metadata.head_sha] = visual_outcome
                    if visual_outcome.stale:
                        prefetched_pr_context = get_observed_pr_review_context(runner, config=config, pr_number=pr_number)
                        continue
                    from .review_images import publish_assessment
                    visual_outcome, unresolved_items, next_unresolved_item_number = publish_assessment(
                        runner, config=config, metadata=pr_metadata, outcome=visual_outcome,
                        items=unresolved_items, next_number=next_unresolved_item_number,
                        round_number=round_number, seat_binding=seat_binding,
                        reconciliation_mode=pr_reconciliation_mode,
                        current_head=lambda: get_observed_pr_review_context(
                            runner, config=config, pr_number=pr_number).metadata.head_sha,
                        diagnostic=lambda message: log(config, message))
                    visual_run.outcomes[pr_metadata.head_sha] = visual_outcome
                    if visual_outcome.stale:
                        prefetched_pr_context = get_observed_pr_review_context(runner, config=config, pr_number=pr_number)
                        continue
                else:
                    from .review_images import validate_boundary
                    validate_boundary(runner, config=config, metadata=pr_metadata, comments=pr_comments,
                                      diagnostic=lambda message: log(config, message))
            except HumanDecisionRequiredError as exc:
                stop_for_human_decision(exc, round_number=round_number)
            unresolved_items, next_unresolved_item_number = restore_for_new_input(unresolved_items, current_resume, human_requirements, native_history(runner, config, pr_number, pr_comments), next_unresolved_item_number)
            unresolved_items = drop_visual_items(unresolved_items, config)
            unresolved_items = human_evidence.normalize(unresolved_items, round_number=round_number, head_sha=pr_metadata.head_sha, clearances=evidence_clearances)
            prior_unresolved_items = tuple(unresolved_items)
            pr_finding_history.note_carried_ledger(prior_unresolved_items)
            prior_dispositions: dict[str, list[ReviewItemDisposition]] = {
                key: [] for item in prior_unresolved_items for key in (item.item_id, *item.alias_item_ids)
            }
            round_new_unresolved_items: list[UnresolvedReviewItem] = []
            # (reviewer, requests) pairs from this round's reviews (#1068).
            round_evidence_requests: list[tuple[str, tuple[str, ...]]] = []
            round_human_check_withdrawals: list[tuple[str, tuple[str, ...], tuple[str, ...], int | None]] = []  # #2105
            current_pr_subject = str(pr_metadata.head_sha or "unknown")
            round_ledger_incomplete = _round_ledger_may_be_incomplete(
                current_resume=current_resume,
                prior_unresolved_items=prior_unresolved_items,
                comments=pr_comments,
                flow="pr",
                current_subject=current_pr_subject,
            )
            round_resolved_history_item_ids = _round_resolved_history_item_ids(
                prior_unresolved_items=prior_unresolved_items,
                comments=pr_comments,
                flow="pr",
                reconciliation_mode=(
                    "owner-scoped"
                    if scheduler_capabilities.owner_scoped_reconciliation
                    else "aggregate"
                ),
                same_status="same-pr",
            )
            use_compact_pr_context = (
                config.pr_review_context_mode == "compact"
                and round_number >= 2
                and not round_ledger_incomplete
            )
            # The compact review prompt omits retained future follow-ups (they
            # are publication-only), so reviewers are not required to
            # disposition them; an explicit disposition is still accepted (#1389).
            compact_hidden_future_ids = (
                tuple(item.item_id for item in prior_unresolved_items if item.status == "future")
                if use_compact_pr_context
                else ()
            ) + tuple(
                # Converted findings and row tombstones (#1325) are not rendered
                # to reviewers, so their dispositions are optional.
                item.item_id for item in prior_unresolved_items if item.is_inert_ledger_record
            )
            capture_records, _capture_complete = admitted_capture_history(
                runner, config, pr_number=pr_number, comments=pr_comments) if matrix_applies else ((), True)
            coder_followup_context = _coder_followup_review_context(
                latest_coder_output,
                latest_coder_metadata,
                head_sha=pr_metadata.head_sha,
                assigned_workdir=active_workdir(config),
                coverage_map=latest_coder_coverage_map,
                signed_evidence_references=current_signed_references(),
            ) + _evidence_review_context(
                prior_unresolved_items, response_head=evidence_response_head
            ) + capture_review_context(capture_records,
                                       head=pr_metadata.head_sha, plan=approved_plan_context)
            # Step-back sweeps (#1251) bind to the review of the head that follows
            # a derived trigger, this round only; derived from review records.
            pr_step_back_sweeps = _pr_step_back_sweep_contexts(
                runner,
                config,
                pr_comments,
                round_number=round_number,
                head_sha=pr_metadata.head_sha,
                tracked=_pr_step_back_tracked_reviewers(config, configured_reviewers),
                dispatch_head=last_dispatch_head,
            )
            # Persist the same digest identities surfaced in reviewer prompts.
            # An edited signed comment must not inherit the old approval.
            surfaced_reviewer_requirement_ids = _reviewer_requirement_identity_ids(
                human_requirements
            )
            if not evidence_skip_reviewers:
                evidence_surfaced_baseline = surfaced_reviewer_requirement_ids
            approved_review_outputs: list[tuple[str, str]] = []
            round_blocking_reviewer_names: list[str] = []
            # The accepted carrier beside each approved text, keyed by reviewer, so
            # an acknowledgement repair can pin its assessment and records (#925).
            accepted_review_carriers: dict[str, ParsedPlanReview | ParsedReview] = {}
            classified_review_carriers: dict[str, ParsedReview] = {}
            from .converted_capture import evidence_review_boundary, capture_stale_reviewers
            capture_boundary_index = evidence_review_boundary(
                capture_records,
                head=pr_metadata.head_sha,
                matrix_identity=(approved_plan_context.risk_test_matrix_identity
                                 if approved_plan_context is not None else None),
            )
            from .capture_acceptance import full_capture_binding
            capture_binding = full_capture_binding(capture_records,
                head=pr_metadata.head_sha, matrix_identity=(approved_plan_context.risk_test_matrix_identity
                                                          if approved_plan_context else None))
            if capture_boundary_index >= 0:
                log(config, f"Round {round_number}: converted capture publication at comment "
                    f"{capture_boundary_index} bounds semantic approval eligibility; "
                    "scope selection alone does not invalidate approval carry")
            capture_scopes = {}
            completed_by_name = {
                record.metadata.agent: record
                for record in (current_resume.completed_reviews if current_resume is not None else ())
            }
            resumed_by_name = {
                name: record
                for name, record in completed_by_name.items()
                if is_resumable_capture_review(record.metadata)
                and _resumed_pr_reviewer_matches_requirements(
                    record,
                    human_requirements,
                    approved_plan_context,
                    reviewer_acquisition_contract=(
                        reviewer_acquisition_contract if selective_policy or config.reviewer_seats else None
                    ),
                )
                and (seat_binding is None or record.metadata.seat_binding == seat_binding)
            }
            # A posted review resume rejects is unreplayable: its round closes (#2064).
            posted_rejection_reasons = {
                name: posted_review_rejection_reason(
                    record, human_requirements, approved_plan_context,
                    reviewer_acquisition_contract if selective_policy or config.reviewer_seats else None,
                    seat_binding=seat_binding,
                    round_reconciled=current_resume is not None and current_resume.reconciliation_record is not None,
                )
                for name, record in completed_by_name.items() if name not in resumed_by_name
            }
            # Staged-policy panel evidence (#840).  Derived from comment-ordered
            # history before any resume, approval, or scheduling decision uses
            # reviewer records, so premature secondary work cannot count.
            panel_evidence: PrPanelEvidence | None = None
            superseded_prepanel_reviews: dict[str, PostedRoundRecord] = {}
            # Completed reviews of the resumed round recorded before any
            # qualified panel opening (#840); each needs a fresh post-opening
            # turn.  The set blocks the reconciled-round rollover shortcut, and
            # a reconciled round with a blocking or new-item one keeps its
            # pre-panel stop.  In an unreconciled round a published one feeds
            # the round-wide closure, which can close the round incomplete and
            # roll it over (#2064, #2080).
            prepanel_unqualified_reviews: set[str] = set()
            if scheduler_capabilities.requires_primary:
                panel_history_error: AgentLoopError | None = None
                try:
                    panel_history = drop_inert_post_reconciliation_checkpoints(
                        _extract_round_metadata_records(pr_comments, flow="pr")
                    )
                except PrRoundHistoryError:
                    raise
                except AgentLoopError as exc:
                    panel_history = None
                    panel_history_error = exc
                if panel_history is None:
                    # Resume, approval, ledger, and qualification accounting all
                    # need this history, so the operator override cannot make an
                    # undecodable ledger safe either; stop in both flag states.
                    stop_pre_panel(
                        undecodable_history_message(panel_history_error),
                        round_number=round_number,
                    )
                else:
                    if pr_primary_epoch_round is not None:
                        # A board change restarted the primary phase (#1376):
                        # panel openings and approvals before the epoch never
                        # count for the new primary.
                        panel_history = tuple(
                            record for record in panel_history
                            if record.metadata.round_number >= pr_primary_epoch_round
                        )
                    panel_evidence = _derive_pr_panel_evidence(
                        panel_history,
                        primary_reviewer=scheduler_contract.primary_reviewer,
                        required_reviewers=scheduler_contract.required_reviewers,
                    )
                assert panel_evidence is not None
                unqualified_blocking: list[PostedRoundRecord] = []
                # Classify every completed review of the interrupted round, not
                # only the resume-eligible ones: a premature blocking review
                # whose requirement, plan, or acquisition identity is now stale
                # must still reach the audited supersession or the round-wide
                # closure (#2064) rather than being dropped silently.
                for resumed_name, resumed_candidate in completed_by_name.items():
                    if not is_complete_code_review(resumed_candidate.metadata):
                        continue
                    if _pr_record_is_panel_qualified(
                        resumed_candidate,
                        panel_evidence,
                        primary_reviewer=scheduler_contract.primary_reviewer,
                        operator_force_full=scheduler_operator_force_full,
                    ):
                        continue
                    # Not resumed, not a summary, not an approval, never early
                    # published: the reviewer needs a fresh post-opening turn.
                    resumed_by_name.pop(resumed_name, None)
                    prepanel_unqualified_reviews.add(resumed_name)
                    if (
                        resumed_candidate.metadata.state == "approved"
                        and not resumed_candidate.metadata.new_items
                    ):
                        log(
                            config,
                            f"Round {round_number}: ignoring {resumed_name}'s review recorded before "
                            "any qualified panel opening; it gets a fresh post-opening turn",
                        )
                    elif scheduler_operator_force_full:
                        # Superseded, not consumed or discarded: excluded from
                        # the ledger and ownership, listed in the operator
                        # opening record, and replayed only as non-authoritative
                        # context for the reviewer's fresh turn.
                        superseded_prepanel_reviews[resumed_name] = resumed_candidate
                    else:
                        unqualified_blocking.append(resumed_candidate)
                # An unreconciled round closes incomplete under the round-wide rule
                # and its findings carry forward (#2064); a reconciled round keeps
                # its existing pre-panel safety stop.
                if unqualified_blocking and current_resume is not None and current_resume.reconciliation_record is not None:
                    stop_pre_panel(pre_panel_safety_message(
                        "premature panel review(s) " + "; ".join(_describe_superseded_prepanel_review(record) for record in unqualified_blocking)
                        + " were recorded before any qualified panel opening and are blocking or carry new items,"),
                        round_number=round_number)
            # Summaries are review-level context, not new findings or substitutes
            # for an item's immutable claim. Seed from saved reviews for recovery.
            reviewer_summaries = {
                name: context
                for name, record in resumed_by_name.items()
                if (
                    context := _reviewer_summary_context(
                        name,
                        review_freeform_summary_text(record.body),
                        round_number=record.metadata.round_number,
                        head_sha=record.metadata.subject,
                    )
                )
            }
            unchanged_head_approvals = _latest_pr_approved_reviews_for_head(
                pr_comments,
                head_sha=pr_metadata.head_sha,
                configured_reviewers=configured_reviewers,
                approved_plan_context=approved_plan_context,
                human_requirements=human_requirements,
                require_architecture_contract=config.architecture_context_enabled,
                reviewer_acquisition_contract=(
                    reviewer_acquisition_contract if selective_policy or config.reviewer_seats else None
                ),
            )
            unacknowledged = missing_acknowledgement_reviewers(
                _extract_round_metadata_records(pr_comments, flow="pr"), round_number) if human_requirements else None
            unacknowledged_names = unacknowledged[1] if unacknowledged else ()
            if unacknowledged:
                log(config, f"Round {round_number}: {', '.join(unacknowledged_names)} must be asked again; "
                    f"approved round {unacknowledged[0]} without HUMAN_REQUIREMENTS_RESOLVED")
            if seat_binding is not None:
                unchanged_head_approvals = {
                    name: record for name, record in unchanged_head_approvals.items()
                    if record.metadata.seat_binding == seat_binding
                }
            if panel_evidence is not None:
                # Causal approval eligibility: a secondary approval counts only
                # when recorded after the first qualified panel opening, so a
                # premature approval never opens the panel, shrinks the first
                # audit, is carried, or satisfies the exact-head barrier.
                unchanged_head_approvals = {
                    name: record
                    for name, record in unchanged_head_approvals.items()
                    if _pr_record_is_panel_qualified(
                        record,
                        panel_evidence,
                        primary_reviewer=scheduler_contract.primary_reviewer,
                        operator_force_full=scheduler_operator_force_full,
                    )
                }
            # An approval recorded before the latest conversion at this head
            # never saw the converted ledger (#1325), so it is never carried.
            conversion_boundary_index = latest_conversion_index(
                _extract_round_metadata_records(pr_comments, flow="pr"),
                head_sha=pr_metadata.head_sha,
            )
            if conversion_boundary_index >= 0:
                unchanged_head_approvals = {
                    name: record
                    for name, record in unchanged_head_approvals.items()
                    if record.index > conversion_boundary_index
                }
            # A restored (#984), added, rebound or role-changed (#1376) reviewer
            # must re-approve the current head: an approval from before the
            # round its board change took effect is never carried.
            unchanged_head_approvals = {
                name: record
                for name, record in unchanged_head_approvals.items()
                if not predates_restoration(
                    pr_fresh_from_rounds, name, record.metadata.round_number
                )
            }
            capture_scopes = narrow_capture_scopes(
                capture_records, head=pr_metadata.head_sha, plan=approved_plan_context,
                required_reviewers=scheduler_contract.required_reviewers,
                primary=scheduler_contract.primary_reviewer if scheduler_capabilities.requires_primary else None,
                approvals=unchanged_head_approvals, boundary=capture_boundary_index,
                items=prior_unresolved_items,
                eligible=(_capture_complete and not scheduler_operator_force_full
                          and not full_board_pass
                          and not pending_automatic_fallback_reasons
                          and (panel_evidence is None or panel_evidence.opened)),
            )
            capture_resumed_reviews = dict(resumed_by_name)
            def refresh_capture_recovery():
                return capture_review_recovery(capture_records, head=pr_metadata.head_sha,
                    plan=approved_plan_context, required_reviewers=scheduler_contract.required_reviewers,
                    primary=scheduler_contract.primary_reviewer, approvals=unchanged_head_approvals,
                    scopes=capture_scopes, resumed=capture_resumed_reviews, boundary=capture_boundary_index)
            capture_full_review_pending, resumed_by_name = refresh_capture_recovery()
            checkpoint_expected_plan_digest = (
                approved_plan_context.plan_hash
                if approved_plan_context is not None
                else None
            )
            checkpoint_expected_requirements_digest = _qualification_digest(
                tuple(requirement.requirement_id for requirement in human_requirements)
            )
            checkpoint_expected_acquisition_digest = _qualification_digest(
                reviewer_acquisition_contract
            )
            checkpoint_expected_attempt_id: str | None = None
            if (
                qualification_checkpoint is not None
                and qualification_checkpoint.lifecycle == "qualifying"
            ):
                if qualification_checkpoint.obligation_kind == "github-pr-checks":
                    checkpoint_expected_attempt_id = (
                        f"github-checks:{pr_metadata.head_sha}"
                        if pr_metadata.head_sha
                        else None
                    )
                elif (
                    qualification_checkpoint.obligation_kind == "managed-exact-head-ci"
                    and managed_ci is not None
                    and managed_ci_attachment_matches_head(managed_ci, pr_metadata.head_sha)
                ):
                    checkpoint_expected_attempt_id = (
                        f"{managed_ci.attached_run_id}/{managed_ci.run_attempt}"
                    )
            if _managed_checkpoint_needs_fresh_attempt(
                qualification_checkpoint, managed_ci, pr_metadata.head_sha
            ):
                # A fresh process never adopts a prior generation's attempt
                # (#1177).  The review identities are still checked below; the
                # managed final branch then dispatches a fresh exact-head
                # attempt under this invocation's generation.
                assert qualification_checkpoint is not None
                log(
                    config,
                    f"Round {round_number}: resuming qualifying checkpoint for "
                    f"{pr_metadata.head_sha} without its prior attempt "
                    f"{qualification_checkpoint.qualification_attempt_id}; this "
                    "invocation's fresh managed generation will dispatch a new attempt",
                )
                qualification_checkpoint = dataclasses_replace(
                    qualification_checkpoint,
                    lifecycle="qualification_ready",
                    qualification_attempt_id=None,
                )
            if (
                qualification_checkpoint is not None
                and qualification_checkpoint.valid
                and qualification_checkpoint.lifecycle
                in {"qualification_ready", "qualifying"}
                and not _qualification_checkpoint_review_identity_matches(
                    qualification_checkpoint,
                    configured_reviewers=configured_reviewers,
                    current_approvals=unchanged_head_approvals,
                    unresolved_items=unresolved_items,
                    expected_plan_digest=checkpoint_expected_plan_digest,
                    expected_requirements_digest=checkpoint_expected_requirements_digest,
                    expected_acquisition_digest=checkpoint_expected_acquisition_digest,
                    expected_qualification_attempt_id=checkpoint_expected_attempt_id,
                )
            ):
                # A persisted readiness marker is only a cache.  Missing
                # reviewer records, a changed approval set, or a changed
                # authority/ledger signature must never suppress the board.
                stale_reason = "qualification checkpoint review identities are incomplete or stale"
                if absent := [name for name in unacknowledged_names if name not in unchanged_head_approvals]:
                    stale_reason += f": {', '.join(absent)} approved without HUMAN_REQUIREMENTS_RESOLVED"
                qualification_checkpoint = QualificationCheckpoint.invalid(stale_reason)
                request_automatic_scheduler_fallback(stale_reason)
                final_sweep_pending = True
            observed_result = observe_repair_result(
                runner, config=config, pr_number=pr_number, metadata=pr_metadata,
                contract=managed_ci, checkpoint=qualification_checkpoint,
            )
            historical_reviews_current = observed_result is None or _qualification_checkpoint_review_identity_matches(
                qualification_checkpoint, configured_reviewers=configured_reviewers,
                current_approvals=unchanged_head_approvals, unresolved_items=unresolved_items,
                expected_plan_digest=checkpoint_expected_plan_digest,
                expected_requirements_digest=checkpoint_expected_requirements_digest,
                expected_acquisition_digest=checkpoint_expected_acquisition_digest, historical_result=True,
            )
            if historical_inputs_stale or not historical_reviews_current:
                # A green rerun cannot restore approvals invalidated by mutable inputs.
                final_sweep_pending = True
                current_resume = None
                resumed_by_name.clear()
                capture_resumed_reviews.clear()
                capture_scopes.clear()
                unchanged_head_approvals.clear()
                request_automatic_scheduler_fallback("historical result review inputs changed")
            skip_reviewers_for_recovery = recovery_skips_reviewers(current_resume, broken_freeze_head, qualification_checkpoint)
            if skip_reviewers_for_recovery:
                if current_resume is not None and current_resume.unrecorded_head_advance:
                    log(
                        config,
                        f"Round {round_number}: PR head advanced to {current_pr_subject} "
                        "without current-head coder metadata; routing recovered prior items "
                        f"through {coder_name} before review",
                    )
                else:
                    log(
                        config,
                        f"Round {round_number}: resuming the persisted machine-obligation "
                        "checkpoint without redispatching completed reviewer work",
                    )
            scheduler_previous_sha: str | None = None
            scheduler_diff_context = ""
            latest_reviewer_records: dict[str, PostedRoundRecord] = {}
            external_recovery_full_board = (
                skip_reviewers_for_recovery or broken_freeze_head is not None
            )
            if evidence_skip_reviewers and not skip_reviewers_for_recovery:
                log(
                    config,
                    f"Round {round_number}: resuming at the persisted exact-head evidence "
                    "record without redispatching completed reviewer work",
                )
            skip_reviewers_for_recovery = skip_reviewers_for_recovery or evidence_skip_reviewers
            # One private spool per round, shared by the parallel launcher and
            # the sequential resume seam (#1025).
            pr_round_spool = _review_round_spool(
                config, surface="pr", number=pr_number,
                round_number=round_number, subject=current_pr_subject,
            )
            if seat_binding is not None:
                for reviewer in configured_reviewers:
                    name = agent_display_name(reviewer)
                    saved = pr_round_spool.load(name)
                    if saved is None or saved.get("failure") is not None or saved.get("seat_binding") == seat_binding:
                        continue
                    # A began, legacy or malformed record stays: the round-start
                    # closure or the spool preflight closes the round on ordinary
                    # routes, and routes that skip reviewers never read it (#2150, #2064).
                    if pr_round_spool.publication_state(name) == "fresh":
                        pr_round_spool.remove(name)
                        log(config, f"Discarded unpublished {name} response checkpoint after seat reconfiguration")

            def _pr_review_validators(reviewer_name: str) -> dict[str, object]:
                return _architecture_mode_validators(lambda mode: scoped_validator(lambda text, reviewer_name=reviewer_name: (validate_associations if human_evidence.freeze else lambda parsed, *_: parsed)(_validate_review_response(
                    text,
                    reviewer=reviewer_name,
                    unresolved_items=scoped_review_items(prior_unresolved_items, capture_scopes, reviewer_name),
                    optional_item_ids=compact_hidden_future_ids,
                    # Never share the mutable round_new_unresolved_items
                    # list with concurrent workers (#594): it only
                    # enriches the UnknownPriorItemDispositionError
                    # message, so an empty tuple changes no outcome.
                    current_round_items=(), architecture_status_mode=mode,
                    approved_matrix_row_ids=approved_matrix_row_ids(approved_plan_context),
                    parse_requirement_evidence=human_evidence.freeze,
                ), human_requirements, prior_unresolved_items, reviewer_name), scopes=capture_scopes, reviewer=reviewer_name, items=prior_unresolved_items))

            acknowledgement_asked: set[str] = set()  # one question per reviewer and round (#2281)

            def _pr_reviewer_turn(runner: Runner, *, agent: AgentName, **turn: object):
                name = agent_display_name(agent)
                return run_review_with_acknowledgement(
                    _run_validated_agent, runner, agent=agent, reviewer_name=name, asked=acknowledgement_asked,
                    in_scope=lambda parsed: acknowledgement_scope(
                        parsed, human_requirements, items=prior_unresolved_items, reviewer_name=name,
                        owned_ids=reviewer_owned_requirement_ids, settled=dict(classified_review_carriers)),
                    classify_all_sources=human_evidence.freeze, **turn)

            def _pr_publication(reviewer_name: str):
                return round_publication(spool=pr_round_spool, reviewer_name=reviewer_name)

            pr_spool_preflight_done = [False]

            def _pr_reviewer_prelaunch_kind(reviewer: AgentName) -> str:
                # Pure classification, no agent calls: mirrors the resumed/
                # carried-approval branching below so the pre-round parallel
                # launch list matches what the per-reviewer loop would decide.
                # Read at call time, after the board for this round is chosen.
                reviewer_name = agent_display_name(reviewer)
                if reviewer_name in capture_scopes and reviewer_name not in resumed_by_name:
                    return "turn"
                return _classify_pr_reviewer_prelaunch(
                    reviewer_name,
                    unavailable=reviewer in unavailable_reviewer_failures,
                    resumed=resumed_by_name.get(reviewer_name) is not None,
                    selective_policy=selective_policy,
                    selected_reviewer_names=selected_reviewer_names,
                    prior_approval=unchanged_head_approvals.get(reviewer_name),
                    full_board_pass=full_board_pass or capture_full_review_pending,
                    round_number=round_number,
                    human_requirements=human_requirements,
                )

            def _pr_mint_closed(record: PostedRoundRecord, next_number: int) -> list[UnresolvedReviewItem]:
                """Rebuild a published review's items through resume's parser chain and settlement's minting."""
                parsed, _output = pr_published_review(record, reviewer=record.metadata.agent, parse_requirement_evidence=human_evidence.freeze, strict=True)
                return mint_pr_review_items(
                    parsed, reviewer=record.metadata.agent, round_number=record.metadata.round_number,
                    next_item_number=next_number, approved_followups=config.approved_followups,
                    has_blocking_summary=pr_records_blocking_summary(parsed, had_prior_items=bool(prior_unresolved_items)))

            def _pr_closure_base() -> ResumedReviewRound:
                """Round N's state; a round with only public sidecars or carriers has no resumed record."""
                return current_resume if current_resume is not None else ResumedReviewRound(
                    round_number=round_number, prior_items=tuple(prior_unresolved_items), coder_output=None,
                    completed_reviews=(), next_unresolved_item_number=next_unresolved_item_number)

            def _pr_closure_ledger_records(public: dict[str, PostedRoundRecord], *, floor: int = -1) -> dict[str, PostedRoundRecord]:
                """Every completed round-N review (any phase) and any other public publication, in board order.

                ``floor`` is a conversion boundary: records at or before it belong to the pre-conversion pass.
                """
                return {name: record for name in (agent_display_name(r) for r in configured_reviewers)
                        if name not in superseded_prepanel_reviews
                        and (record := completed_by_name.get(name) or public.get(name)) is not None
                        and record.index > floor}

            def _pr_conversion_boundary() -> int | None:
                """The shared conversion boundary of a repeat (#2163); raises retryably when unresolved."""
                return resolve_conversion_closure_boundary(
                    runner, config, pr_number=pr_number, comments=pr_comments, round_number=round_number,
                    head_sha=pr_metadata.head_sha, own_conversion_refresh_failed=round_number in own_conversion_refresh_failed,
                    own_conversion=next((metadata for own_round, metadata in reversed(own_conversion_records)
                                         if own_round == round_number), None))

            def _pr_round_closure() -> object | None:
                """Round-wide closed-incomplete decision and writer (#2064); replaces #2054's call."""
                if skip_reviewers_for_recovery or conflict_pending or evidence_pass is not None:
                    return None
                # A conversion repeat closes too, on post-conversion publications only (#2163).
                # An unresolved boundary never closes: it stops only a round that would close.
                boundary, unresolved_boundary = None, None
                try:
                    boundary = _pr_conversion_boundary() if conversion_pass else None
                except RoundStateReadError as exc:
                    unresolved_boundary = exc
                floor = boundary if boundary is not None else -1
                if current_resume is not None and (current_resume.round_number != round_number
                        or (current_resume.reconciliation_record is not None
                            and current_resume.reconciliation_record.index > floor)
                        or current_resume.evidence_boundary is not None):
                    return None
                order = [agent_display_name(reviewer) for reviewer in configured_reviewers]
                # Public same-round publications by the shared visibility rule (#1156), across
                # scheduler phases, minus the primary review that gates this launch.
                history = drop_inert_post_reconciliation_checkpoints(_extract_round_metadata_records(pr_comments, flow="pr"))
                launch_phase = scheduler_decision.phase if selective_policy and scheduler_decision is not None else None
                visible = visible_peer_names(
                    history, opening_source=impending_opening_source(
                        opened=bool(panel_evidence is not None and panel_evidence.opened),
                        source=panel_evidence.opening_source if panel_evidence is not None else None,
                        launch_phase=launch_phase, operator=scheduler_operator_force_full),
                    flow="pr", round_number=round_number, subject=current_pr_subject, reviewer_names=order,
                    primary_reviewer=scheduler_contract.primary_reviewer if scheduler_capabilities.requires_primary else None,
                    launch_phase=launch_phase, launching=tuple(sorted(selected_reviewer_names)),
                    checkpoint_index=len(pr_comments), reopening_boundary_index=boundary)
                published = {record.metadata.agent: record for record in same_round_public_publications(
                    history, flow="pr", round_number=round_number, subject=current_pr_subject, reviewer_names=order,
                    reopening_boundary_index=boundary)
                    if record.metadata.agent in visible and record.metadata.agent not in superseded_prepanel_reviews}
                # A rejected own withheld-round publication, or a published pre-panel-unqualified
                # review; a sequential (authoritative) record keeps its same-round re-run.
                rejected = {name: record for name, record in completed_by_name.items()
                            if name not in resumed_by_name and name not in superseded_prepanel_reviews and record.index > floor
                            and (record.metadata.phase == "publication" or name in prepanel_unqualified_reviews)}
                found = classify_round_reviewers(
                    runner, config=config, surface="pr", number=pr_number, round_number=round_number,
                    reviewers=configured_reviewers, published_records=published, rejected_records=rejected,
                    turn_names={agent_display_name(r) for r in configured_reviewers if _pr_reviewer_prelaunch_kind(r) == "turn"},
                    rejection_reasons={**posted_rejection_reasons, **{name: "it was recorded before any qualified panel opening"
                                                                      for name in prepanel_unqualified_reviews}}, spool=pr_round_spool,
                    validators_for=_pr_review_validators,
                    comment_id_for=lambda record: getattr(pr_comments[record.index], "comment_id", None) if 0 <= record.index < len(pr_comments) else None,
                    resumed_names=set(resumed_by_name))
                decision = decide_round_closure(round_number=round_number, reviewer_order=order,
                                                publications=found.publications, fresh_turns=found.fresh_turns)
                if decision is None:
                    return None
                if unresolved_boundary is not None:
                    raise unresolved_boundary
                base = _pr_closure_base()
                closed = close_incomplete_round(
                    runner, config=config, decision=decision, flow="pr", subject=current_pr_subject, number=pr_number,
                    comments_length=len(pr_comments), current_resume=base, prior_items=prior_unresolved_items,
                    published_records=_pr_closure_ledger_records(published, floor=floor),
                    next_item_number=max(next_unresolved_item_number, base.next_unresolved_item_number),
                    mint_record=_pr_mint_closed, bound_metadata=bound_pr_metadata,
                    post_comment=lambda body: post_pr_comment(runner, config=config, pr_number=pr_number, body=body))
                pr_round_spool.discard()  # Save before emit: the ledger is durable in the posted record.
                pr_closure_item_ids.update(item.item_id for item in closed.current_round_new_items)
                for state in (completed_by_name, resumed_by_name, posted_rejection_reasons, prepanel_unqualified_reviews):
                    state.clear()
                return closed

            def _pr_reenter_round(resumed: object | None, *, conversion: bool = False) -> None:
                """Every signal re-entry of round N restores the pre-scheduler state first (#2064, #2163)."""
                nonlocal resumed_round, final_sweep_pending, scheduler_calls_avoided, pending_conversion_pass
                resumed_round, pending_conversion_pass = resumed, conversion
                final_sweep_pending, scheduler_calls_avoided, restored = closed_round_pre_scheduler
                pending_automatic_fallback_reasons[:] = list(restored)
                round_sequence.repeat_current()

            def _pr_close_on_signal(signal: RoundIncompleteSignal) -> None:
                """A former refusal site found round N incomplete before any post: close it and re-enter (#2064)."""
                route = excluded_incomplete_round_route(evidence_pass=evidence_pass is not None,
                                                        recovery=skip_reviewers_for_recovery, conflict=conflict_pending)
                if route is not None:
                    raise excluded_route_stop(signal, route=route, pr_number=pr_number) from signal
                if not signal.before_publication:
                    raise signal  # Fail closed without deletion advice; the next resume's decision closes the round.
                # A conversion repeat closes on its post-conversion publications (#2163);
                # an unresolved boundary stops retryably before anything is posted.
                boundary = _pr_conversion_boundary() if conversion_pass else None
                floor = boundary if boundary is not None else -1
                published_names = tuple(signal.published)
                if boundary is not None:
                    hidden = pre_conversion_only_reviewers(
                        _extract_round_metadata_records(pr_comments, flow="pr"), round_number=round_number,
                        head_sha=current_pr_subject, boundary=boundary, spool=pr_round_spool,
                        names=[agent_display_name(r) for r in configured_reviewers])
                    published_names = tuple(name for name in published_names if name not in hidden)
                    if signal.published and not published_names:
                        # Only pre-conversion history was named: nothing to close. Re-enter the
                        # repeat with those reviewers excluded as peers (#2163).
                        hidden_now = pr_conversion_hidden_peers.setdefault(round_number, set())
                        if set(signal.published) <= hidden_now:
                            raise AgentLoopError(
                                f"PR #{pr_number}: conversion-repeat invariant violated: round {round_number} "
                                "named only pre-conversion reviews as peers twice. Nothing was posted; rerun "
                                "after reporting this defect.") from signal
                        hidden_now.update(signal.published)
                        log(config, f"Round {round_number}: {', '.join(signal.published)} published only before "
                            "the conversion; re-entering the repeat without them as peers")
                        _pr_reenter_round(current_resume, conversion=True)
                        return
                if (current_resume is not None and current_resume.reconciliation_record is not None
                        and current_resume.reconciliation_record.index > floor):
                    # A reconciled round is already closed (#1553): re-enter so its own
                    # record rolls it over instead of launching beside public peers.
                    _pr_reenter_round(dataclasses_replace(current_resume, completed_reviews=()))
                    return
                records = _pr_closure_ledger_records({}, floor=floor)
                decision = decide_round_closure(
                    round_number=round_number, reviewer_order=[agent_display_name(r) for r in configured_reviewers],
                    publications={name: (getattr(pr_comments[records[name].index], "comment_id", None) if name in records else None)
                                  for name in published_names}, fresh_turns=dict(signal.unreplayable))
                if decision is None:
                    raise signal
                base = _pr_closure_base()
                closed = close_incomplete_round(
                    runner, config=config, decision=decision, flow="pr", subject=current_pr_subject, number=pr_number,
                    comments_length=len(pr_comments), current_resume=base, prior_items=prior_unresolved_items,
                    published_records=records, next_item_number=max(next_unresolved_item_number, base.next_unresolved_item_number),
                    mint_record=_pr_mint_closed, bound_metadata=bound_pr_metadata,
                    post_comment=lambda body: post_pr_comment(runner, config=config, pr_number=pr_number, body=body))
                pr_round_spool.discard()
                pr_closure_item_ids.update(item.item_id for item in closed.current_round_new_items)
                _pr_reenter_round(closed)

            # A reconciled round is closed (#1553): it never receives another
            # scheduling or reviewer record.  Recovery, qualification,
            # evidence, conflict, evidence-pass and conversion resumes keep
            # their own routes; a board-change re-entry is never closed.
            closed_round_gate = bool(
                current_resume is not None
                and current_resume.reconciliation_record is not None
                and not skip_reviewers_for_recovery
                and not conflict_pending
                and evidence_pass is None
                and not conversion_pass
                and not prepanel_unqualified_reviews
            )
            closed_round_rollover_reason: str | None = None
            closed_round_pre_scheduler = (
                final_sweep_pending,
                scheduler_calls_avoided,
                tuple(pending_automatic_fallback_reasons),
            )

            def _pr_spool_preflight(selected_names: set[str]) -> None:
                """Check every spool record before any checkpoint or reviewer launch (#1258)."""
                if (
                    pr_spool_preflight_done[0]
                    or skip_reviewers_for_recovery
                    or conflict_pending
                    or evidence_pass is not None
                ):
                    return
                pr_spool_preflight_done[0] = True
                published = [
                    agent_display_name(reviewer) for reviewer in configured_reviewers
                    if resumed_by_name.get(agent_display_name(reviewer)) is not None
                    and agent_display_name(reviewer) not in pr_conversion_hidden_peers.get(round_number, ())
                ]
                _preflight_spooled_publications(
                    spool=pr_round_spool, reviewers=configured_reviewers, published_names=published,
                )

            scheduler_metadata_recovery_full_board = False
            metadata_recovery_reasons: list[str] = []
            if selective_policy:
                try:
                    historical_records = drop_inert_post_reconciliation_checkpoints(
                        authority_records(_extract_round_metadata_records(pr_comments, flow="pr"))
                    )
                except PrRoundHistoryError:
                    raise
                except AgentLoopError:
                    historical_records = ()
                    scheduler_metadata_recovery_full_board = True
                    metadata_recovery_reasons.append("scheduler history could not be decoded")
                latest_reviewer_records = _latest_pr_reviewer_records(
                    historical_records, configured_reviewers
                )
                current_head_records = [
                    record for record in historical_records
                    if record.metadata.subject == current_pr_subject
                ]
                scheduler_records = [
                    record
                    for record in historical_records
                    if record.metadata.scheduler_metadata_status != "absent"
                ]
                latest_scheduler_record = scheduler_records[-1] if scheduler_records else None
                if historical_records and (
                    not scheduler_records
                    or latest_scheduler_record.metadata.scheduler_metadata_status != "valid"
                ):
                    # Under selective-intermediate this recovery override
                    # applies to the current decision only; the staged policy
                    # latches it durably below only after a qualified panel
                    # opening (#840).
                    scheduler_metadata_recovery_full_board = True
                    metadata_recovery_reasons.append("latest scheduler metadata is missing or invalid")
                current_scheduler_records = [
                    record
                    for record in current_head_records
                    if record.metadata.scheduler_metadata_status != "absent"
                ]
                if current_head_records and not current_scheduler_records:
                    # Do not infer a same-head selective decision from legacy
                    # reviewer/coder records without a scheduler checkpoint.
                    scheduler_metadata_recovery_full_board = True
                    metadata_recovery_reasons.append("current-head records lack scheduler metadata")
                if any(
                    record.metadata.scheduler_metadata_status == "invalid"
                    for record in current_head_records
                ):
                    scheduler_metadata_recovery_full_board = True
                    metadata_recovery_reasons.append("current-head scheduler metadata is invalid")
                if scheduler_contract.primary_reviewer is not None and any(
                    record.metadata.scheduler_metadata_status == "valid"
                    and (
                        record.metadata.scheduler_phase is None
                        or record.metadata.scheduler_primary_reviewer is None
                    )
                    for record in historical_records
                ):
                    # A pre-staged scheduler payload may decode as valid while
                    # lacking the phase-aware authority introduced with the
                    # primary policy. It remains compatible data, but cannot
                    # authorize a reduced primary/panel selection.
                    scheduler_metadata_recovery_full_board = True
                    metadata_recovery_reasons.append("scheduler metadata lacks phase authority")
                if any(
                    record.metadata.scheduler_metadata_status == "valid"
                    and record.metadata.scheduler_current_sha != record.metadata.subject
                    for record in historical_records
                ):
                    # A decoded checkpoint can still be contradictory with its
                    # enclosing audit record's subject. Never derive a
                    # previous transition from that state.
                    scheduler_metadata_recovery_full_board = True
                    metadata_recovery_reasons.append("a scheduler checkpoint contradicts its record subject")
                automatic_fallback_reasons: list[str] = list(pending_automatic_fallback_reasons)
                if scheduler_metadata_recovery_full_board and scheduler_capabilities.recovery_latches_force_full:
                    automatic_fallback_reasons.extend(
                        f"scheduler metadata recovery: {reason}"
                        for reason in dict.fromkeys(metadata_recovery_reasons)
                    )
                # The durable phase checkpoint is the latest valid scheduler
                # record that carries phase authority.  It only reports whether
                # the secondary panel has been opened; approvals stay exact-head.
                scheduler_checkpoint_phase: str | None = None
                if scheduler_capabilities.phase_aware and not scheduler_metadata_recovery_full_board:
                    scheduler_checkpoint_phase = next(
                        (
                            record.metadata.scheduler_phase
                            for record in reversed(historical_records)
                            if record.metadata.scheduler_metadata_status == "valid"
                            and record.metadata.scheduler_phase is not None
                        ),
                        None,
                    )
                current_coder_record = next(
                    (
                        record for record in reversed(current_head_records)
                        if record.metadata.role == "coder"
                        and record.metadata.scheduler_metadata_status == "valid"
                        and record.metadata.scheduler_current_sha == current_pr_subject
                    ),
                    None,
                )
                coder_checkpoint_is_current = bool(
                    current_coder_record is not None
                    and not any(
                        record.index > current_coder_record.index
                        and record.metadata.role in {"reviewer", "summary"}
                        for record in current_head_records
                    )
                )
                if coder_checkpoint_is_current and current_coder_record is not None:
                    scheduler_previous_sha = current_coder_record.metadata.scheduler_previous_sha
                elif current_head_records:
                    # Reviewer/audit records after a coder checkpoint mean the
                    # candidate is already in a same-head reconciliation
                    # round.  Never reuse the previous coder transition for a
                    # final sweep on this unchanged head.
                    scheduler_previous_sha = current_pr_subject
                else:
                    scheduler_previous_sha = next(
                        (
                            record.metadata.scheduler_current_sha
                            for record in reversed(historical_records)
                            if record.metadata.scheduler_metadata_status == "valid"
                            and record.metadata.scheduler_current_sha
                        ),
                        None,
                    )
                obligations = _scheduler_obligations(
                    pr_ledger_view(prior_unresolved_items),
                    required_reviewers=tuple(
                        agent_display_name(reviewer) for reviewer in configured_reviewers
                    ),
                )
                current_obligation_digest = hashlib.sha256(
                    repr(_scheduler_item_ledger_signature(prior_unresolved_items)).encode("utf-8")
                ).hexdigest()[:16]
                # The coder checkpoint is the conservative recovery latch for
                # every ledger, including reviewer-only ledgers. Qualification
                # and reconciliation summaries may add a newer digest for a
                # machine obligation, but must not narrow the existing
                # reviewer-only safety behavior.
                persisted_obligation_digests: list[str] = []
                if coder_checkpoint_is_current and current_coder_record is not None:
                    coder_digest = current_coder_record.metadata.scheduler_obligation_digest
                    if coder_digest is not None:
                        persisted_obligation_digests.append(coder_digest)
                if any(_is_machine_obligation(item) for item in prior_unresolved_items):
                    current_head_digest_records = tuple(
                        record
                        for record in current_head_records
                        if (
                            record.metadata.scheduler_metadata_status == "valid"
                            and record.metadata.scheduler_obligation_digest is not None
                        )
                    )
                    if current_head_digest_records:
                        persisted_obligation_digests.append(
                            current_head_digest_records[-1].metadata.scheduler_obligation_digest
                        )
                if any(
                    persisted_digest != current_obligation_digest
                    for persisted_digest in persisted_obligation_digests
                ):
                    if scheduler_capabilities.requires_primary:
                        automatic_fallback_reasons.append(
                            "scheduler obligation digest changed during recovery"
                        )
                    else:
                        scheduler_force_full = True
                    log(
                        config,
                        f"Round {round_number}: scheduler obligation digest changed during recovery; "
                        + (
                            "requesting an automatic full-board fallback"
                            if scheduler_capabilities.requires_primary
                            else "forcing the full reviewer board"
                        ),
                    )
                active_scopes = tuple(
                    sorted({path for obligation in obligations for path in (obligation.scope or ())})
                )
                if external_recovery_full_board:
                    classification = TransitionClassification(
                        "broad",
                        "external/unrecorded head advance requires full board",
                    )
                elif scheduler_metadata_recovery_full_board:
                    classification = TransitionClassification(
                        "broad",
                        (
                            "scheduler metadata is missing or invalid"
                            if scheduler_capabilities.requires_primary
                            else "scheduler metadata is missing or invalid; full board required"
                        ),
                    )
                elif scheduler_previous_sha is None:
                    classification = TransitionClassification("broad", "initial candidate requires the full board")
                elif scheduler_previous_sha == current_pr_subject:
                    if any(obligation.scope is None for obligation in obligations):
                        classification = TransitionClassification(
                            "broad", "the active obligation ledger is not reconstructible"
                        )
                    else:
                        classification = TransitionClassification(
                            "narrow", "same exact candidate head; recover missing reviewer work"
                        )
                else:
                    classification = _observe_pr_transition(
                        runner,
                        checkout=active_workdir(config),
                        previous_sha=scheduler_previous_sha,
                        current_sha=current_pr_subject,
                        scopes=active_scopes,
                        broad_rules=scheduler_contract.broad_rules,
                        obligations=obligations,
                    )
                final_sweep = final_sweep_pending or (
                    scheduler_previous_sha is not None
                    and not obligations
                ) or external_recovery_full_board
                if classification.narrow and scheduler_previous_sha != current_pr_subject:
                    # A reviewer may miss several narrow turns. Keep that
                    # transition narrow when the reviewer's own older span is
                    # observable; only missing/unavailable history is broad.
                    unreconstructible_history = [
                        name
                        for name in scheduler_contract.required_reviewers
                        # Under the staged policy a secondary that has never
                        # reviewed is not "returning": its first invocation
                        # always receives the complete base-to-head diff, so
                        # only reviewers with a prior record need span history.
                        if not (
                            scheduler_capabilities.phase_aware
                            and latest_reviewer_records.get(name) is None
                        )
                        and not _reviewer_history_is_reconstructible(
                            runner,
                            checkout=active_workdir(config),
                            record=latest_reviewer_records.get(name),
                            current_head_sha=current_pr_subject,
                        )
                    ]
                    if unreconstructible_history:
                        classification = TransitionClassification(
                            "broad",
                            "a returning reviewer's history could not be reconstructed",
                            tuple(sorted(unreconstructible_history)),
                        )
                if capture_scopes and (scheduler_operator_force_full or not classification.narrow):
                    capture_scopes = {}
                capture_full_review_pending, resumed_by_name = refresh_capture_recovery()
                if capture_full_review_pending:
                    automatic_fallback_reasons.append("converted capture evidence requires semantic review")
                    if not scheduler_capabilities.requires_primary:
                        scheduler_force_full = True
                scheduler_fallback_notes: tuple[str, ...] = ()
                if scheduler_capabilities.requires_primary:
                    assert panel_evidence is not None
                    if panel_evidence.opened:
                        # Post-panel: keep the conservative monotonic latch,
                        # restored only from automatic/legacy records after the
                        # qualified opening and raised by any automatic reason.
                        if panel_evidence.post_opening_automatic_latch:
                            scheduler_force_full = True
                        if automatic_fallback_reasons and not scheduler_force_full:
                            scheduler_force_full = True
                            log(
                                config,
                                f"Round {round_number}: post-panel automatic fallback raised the durable "
                                "force-full latch (source: automatic); the complete board is selected "
                                "for the rest of the run: " + "; ".join(automatic_fallback_reasons),
                            )
                        scheduler_fallback_notes = tuple(automatic_fallback_reasons)
                        snapshot_force_full = scheduler_force_full
                    else:
                        # Strict pre-panel: automatic reasons apply to this
                        # decision only and re-invoke just the primary with full
                        # context; nothing is latched.
                        notes = list(automatic_fallback_reasons)
                        if panel_evidence.prepanel_latch and not scheduler_operator_force_full:
                            notes.append(
                                "an unattributed or automatic force-full latch recorded before any "
                                "qualified panel opening was not honored; rerun with "
                                "--pr-review-force-full to restore the complete board"
                            )
                        if panel_evidence.unqualified_artifacts and not scheduler_operator_force_full:
                            notes.append(
                                "unqualified pre-approval panel history was ignored: "
                                + ", ".join(panel_evidence.unqualified_artifacts[:6])
                                + (" ..." if len(panel_evidence.unqualified_artifacts) > 6 else "")
                            )
                        scheduler_fallback_notes = tuple(notes)
                        snapshot_force_full = bool(automatic_fallback_reasons)
                        if automatic_fallback_reasons:
                            log(
                                config,
                                f"Round {round_number}: automatic fallback before any qualified panel "
                                "opening applies to this decision only (no latch): "
                                + "; ".join(automatic_fallback_reasons),
                            )
                else:
                    snapshot_force_full = (
                        scheduler_force_full
                        or scheduler_operator_force_full
                        or scheduler_metadata_recovery_full_board
                    )
                scheduler_snapshot = SchedulerSnapshot(
                    previous_sha=scheduler_previous_sha,
                    current_sha=current_pr_subject,
                    contract=scheduler_contract,
                    obligations=obligations,
                    force_full=snapshot_force_full,
                    phase=scheduler_checkpoint_phase,
                    operator_force_full=scheduler_operator_force_full,
                    panel_evidence=bool(panel_evidence is not None and panel_evidence.opened),
                    fallback_reasons=scheduler_fallback_notes,
                    carried_obligations=carried_secondary_obligations(
                        pr_ledger_view(prior_unresolved_items),
                        epoch_round=pr_primary_epoch_round,
                        primary=scheduler_contract.primary_reviewer,
                        eligible=pr_pre_epoch_panel_items,
                    ) + closure_carried_items(pr_ledger_view(prior_unresolved_items), pr_closure_item_ids,
                                              primary=scheduler_contract.primary_reviewer),
                )
                try:
                    scheduler_decision = select_reviewers(
                        scheduler_snapshot,
                        classification,
                        qualifying_approvals=tuple(unchanged_head_approvals),
                        unavailable_reviewers=tuple(
                            agent_display_name(reviewer) for reviewer in unavailable_reviewer_failures
                        ),
                        final_sweep=final_sweep,
                        phase=scheduler_checkpoint_phase,
                    )
                except PrePanelSafetyError as exc:
                    stop_pre_panel(str(exc), round_number=round_number)
                    raise
                if not (skip_reviewers_for_recovery or conflict_pending):
                    pending_automatic_fallback_reasons.clear()
                if (
                    scheduler_capabilities.requires_primary
                    and panel_evidence is not None
                    and panel_evidence.opened
                    and scheduler_decision.phase == "full-board"
                    and not scheduler_operator_force_full
                    and not scheduler_force_full
                ):
                    # Post-panel fallback is monotonic: once an unsafe broad or
                    # ambiguous transition reactivates the complete board after a
                    # qualified opening, later heads keep it (source automatic)
                    # instead of dropping back to owner-scoped remediation.
                    scheduler_force_full = True
                    log(
                        config,
                        f"Round {round_number}: post-panel full-board fallback raised the durable "
                        "force-full latch (source: automatic): " + scheduler_decision.reason,
                    )
                scheduler_recorded_force_full, scheduler_recorded_force_full_source = (
                    _scheduler_recorded_force_full(
                        operator=scheduler_operator_force_full,
                        automatic=scheduler_force_full,
                    )
                )
                superseded_audit_text = ""
                if superseded_prepanel_reviews:
                    superseded_audit_text = (
                        " Superseded premature panel reviews (not resumed, not approvals, not "
                        "ledger items; replayed only as non-authoritative context): "
                        + "; ".join(
                            _describe_superseded_prepanel_review(record)
                            for record in superseded_prepanel_reviews.values()
                        )
                        + "."
                    )
                scheduler_diff_context = (
                    "\nScheduler audit record: the orchestrator classified the transition as "
                    f"{classification.kind} ({classification.reason}). Previous reviewed SHA: "
                    f"{scheduler_previous_sha or '(none)'}; current SHA: {current_pr_subject}. "
                    "Changed paths observed since that review: "
                    f"{', '.join(classification.changed_paths) or '(unavailable)'}. "
                    f"Selected phase: {scheduler_decision.phase}; primary: "
                    f"{scheduler_contract.primary_reviewer or '(none)'}; active owners: "
                    f"{', '.join(scheduler_decision.active_owners) or '(none)'}. "
                    f"Scheduling reason: {scheduler_decision.reason}. "
                    "Inspect the complete base-to-head diff independently; this summary is not a substitute.\n"
                )
                scheduler_calls_avoided += scheduler_decision.calls_avoided
                final_sweep_pending = False
                selected_reviewer_names = set(scheduler_decision.selected_reviewers)
                if full_board_pass:
                    # Evidence-response and refresh passes (#1068) and the
                    # conversion repeat (#1325) always run the complete board
                    # at the same head.
                    selected_reviewer_names = {
                        agent_display_name(reviewer) for reviewer in configured_reviewers
                    }
                    # Record the board that actually runs, so the checkpoint,
                    # reviewer and reconciliation records never list a
                    # reviewer as both selected and paused (#1664).
                    scheduler_decision = dataclasses_replace(
                        scheduler_decision,
                        selected_reviewers=tuple(
                            name for name in scheduler_contract.required_reviewers
                            if name in selected_reviewer_names
                        ),
                        paused_reviewers=tuple(
                            (name, reason) for name, reason in scheduler_decision.paused_reviewers
                            if name not in selected_reviewer_names
                        ),
                    )
                elif pr_force_reinvoke_seats := pr_force_reinvoke_seats | pending_failed_seat_retries(historical_records):
                    scheduler_decision = force_select_failed_seats(
                        scheduler_decision, pr_force_reinvoke_seats, scheduler_contract.required_reviewers)
                    selected_reviewer_names = set(scheduler_decision.selected_reviewers)
                    log(config, f"Round {round_number}: re-invoking failed seat(s) {', '.join(sorted(pr_force_reinvoke_seats))}")
                pr_force_reinvoke_seats = set()
                if capture_scopes:
                    final_sweep = False
                    selected_reviewer_names = set(capture_scopes)
                    scheduler_decision = select_capture_reviewers(
                        scheduler_decision, capture_scopes, scheduler_contract.required_reviewers)
                log(
                    config,
                    f"Round {round_number}: {scheduler_contract.policy} scheduler phase="
                    f"{scheduler_decision.phase} {scheduler_decision.reason}; "
                    f"selected={', '.join(scheduler_decision.selected_reviewers) or 'none'}; "
                    f"paused={', '.join(name for name, _reason in scheduler_decision.paused_reviewers) or 'none'}; "
                    f"force_full={scheduler_recorded_force_full} "
                    f"(source: {scheduler_recorded_force_full_source or 'none'}); "
                    f"panel_evidence={bool(panel_evidence is not None and panel_evidence.opened)}; "
                    f"checkpoint_phase={scheduler_checkpoint_phase or 'none'}; head={current_pr_subject}; "
                    f"primary={scheduler_contract.primary_reviewer or 'none'}; active_owners="
                    f"{', '.join(scheduler_decision.active_owners) or 'none'}"
                    + (f"; {pr_amendment_note}" if pr_amendment_note else ""),
                )
                amendment_checkpoint_due = bool(
                    pr_amendment_checkpoint_pending
                    and pr_contract_lineage.active_amendment is not None
                    and round_number == pr_contract_lineage.active_amendment.effective_from_round
                )
                if (pr_closed := _pr_round_closure()) is not None:
                    current_resume, closed_round_gate = pr_closed, True
                if closed_round_gate and any(
                    _pr_reviewer_prelaunch_kind(reviewer) == "turn"
                    for reviewer in configured_reviewers
                ) or pr_closed is not None:
                    closed_round_rollover_reason = scheduler_decision.reason

                def post_scheduler_checkpoint(
                    *,
                    selected: tuple[str, ...],
                    paused: tuple[tuple[str, str], ...],
                    reason: str,
                ) -> PostedRoundMetadata:
                    checkpoint = bound_pr_metadata(
                        flow="pr", role="summary", agent="Orchestrator",
                        round_number=round_number, subject=current_pr_subject,
                        prior_items=prior_unresolved_items, phase="scheduler-prelaunch",
                        scheduler_contract=scheduler_contract.as_dict(),
                        reviewer_board_amendment_digest=pr_amendment_digest,
                        scheduler_previous_sha=scheduler_previous_sha,
                        scheduler_current_sha=current_pr_subject,
                        scheduler_obligation_digest=hashlib.sha256(
                            repr(_scheduler_item_ledger_signature(prior_unresolved_items)).encode("utf-8")
                        ).hexdigest()[:16],
                        scheduler_selected_reviewers=selected,
                        scheduler_paused_reviewers=paused,
                        scheduler_reasons=(reason, classification.reason),
                        scheduler_final_sweep=final_sweep,
                        scheduler_force_full=scheduler_recorded_force_full,
                        scheduler_force_full_source=scheduler_recorded_force_full_source,
                        scheduler_calls_avoided=scheduler_calls_avoided,
                        scheduler_phase=scheduler_decision.phase,
                        scheduler_primary_reviewer=scheduler_contract.primary_reviewer,
                        scheduler_approved_reviewers=tuple(sorted(unchanged_head_approvals)),
                        scheduler_active_owners=scheduler_decision.active_owners,
                        scheduler_scope_digest=hashlib.sha256(
                            repr(classification.changed_paths).encode("utf-8")
                        ).hexdigest()[:16],
                        **_architecture_metadata_fields(config),
                    )
                    post_pr_comment(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        body=_attach_round_metadata(
                            f"PR review scheduling audit: selected {', '.join(selected) or 'none'}; "
                            f"paused {', '.join(name for name, _reason in paused) or 'none'}; "
                            f"reason: {reason}; phase: {scheduler_decision.phase}; "
                            f"head: {current_pr_subject}; primary: "
                            f"{scheduler_contract.primary_reviewer or '(none)'}; active owners: "
                            f"{', '.join(scheduler_decision.active_owners) or '(none)'}; "
                            f"force-full: {scheduler_recorded_force_full} "
                            f"(source: {scheduler_recorded_force_full_source or 'none'}); "
                            "scheduler-policy calls avoided cumulatively: "
                            f"{scheduler_calls_avoided}.{superseded_audit_text}"
                            + (f" {pr_amendment_note}" if pr_amendment_note else ""),
                            checkpoint,
                        ),
                    )
                    return checkpoint

                if closed_round_rollover_reason is not None:
                    if amendment_checkpoint_due:
                        # The amendment is used at its effective round by a
                        # digest-bound activation-only record that selects
                        # nobody; the fresh turns open the next round (#1553).
                        pr_amendment_checkpoint_pending = False
                        activation_reason = (
                            "amendment activation only; reconciled round closed, fresh "
                            f"reviewer turns open round {round_number + 1}"
                        )
                        post_scheduler_checkpoint(
                            selected=(),
                            paused=tuple(
                                (name, activation_reason)
                                for name in scheduler_contract.required_reviewers
                            ),
                            reason=activation_reason,
                        )
                else:
                    # The amendment's activation round always persists a fresh
                    # digest-bound scheduler decision (#943), even when every
                    # remaining reviewer's review is reused and nobody is
                    # invoked.  That activation is the only record a closed
                    # round may still receive (#1553).
                    try:
                        _pr_spool_preflight(selected_reviewer_names)
                    except RoundIncompleteSignal as signal:
                        _pr_close_on_signal(signal)
                        continue
                    if (
                        (scheduler_decision.selected_reviewers or amendment_checkpoint_due)
                        and not skip_reviewers_for_recovery
                        and not conflict_pending
                        # An evidence pass writes only its reviewer records and
                        # one terminal record, so an interrupted pass is ignorable.
                        and evidence_pass is None
                        and (not closed_round_gate or amendment_checkpoint_due)
                    ):
                        pr_amendment_checkpoint_pending = False
                        pr_posted_checkpoint = post_scheduler_checkpoint(
                            selected=scheduler_decision.selected_reviewers,
                            paused=scheduler_decision.paused_reviewers,
                            reason=scheduler_decision.reason,
                        )
            else:
                scheduler_previous_sha = None
                scheduler_decision = None
                scheduler_diff_context = ""
                selected_reviewer_names = {agent_display_name(reviewer) for reviewer in configured_reviewers}
                final_sweep = False
                scheduler_recorded_force_full, scheduler_recorded_force_full_source = False, None
                superseded_audit_text = ""
                if (pr_closed := _pr_round_closure()) is not None:
                    current_resume, closed_round_gate = pr_closed, True
                if closed_round_gate and any(
                    _pr_reviewer_prelaunch_kind(reviewer) == "turn"
                    for reviewer in configured_reviewers
                ) or pr_closed is not None:
                    closed_round_rollover_reason = "fresh full-board reviewer turns are needed"
                else:
                    try:
                        _pr_spool_preflight(selected_reviewer_names)
                    except RoundIncompleteSignal as signal:
                        _pr_close_on_signal(signal)
                        continue
            if closed_round_rollover_reason is not None:
                # Closed-round rollover (#1553): settle round N's ledger from its
                # own reconciliation record through the ordinary round-end
                # settlement, then let round N+1 schedule the fresh turns.
                assert current_resume is not None
                assert current_resume.reconciliation_record is not None
                closed_reconciliation = current_resume.reconciliation_record.metadata
                closed_clearances: list[tuple[str, str]] = []
                unresolved_items, closed_future_items = _settle_pr_round_ledger(
                    closed_reconciliation.prior_items,  # A closed-incomplete round settles no prior item (#2064).
                    {} if is_round_closed_incomplete(closed_reconciliation) else _reconciliation_dispositions_by_item(closed_reconciliation),
                    closed_reconciliation.new_items,
                    compact=use_compact_pr_context,
                    reconciliation_mode=pr_reconciliation_mode,
                    ledger_view=pr_ledger_view,
                    evidence_response_head=None,
                    configured_reviewers=tuple(
                        agent_display_name(reviewer) for reviewer in configured_reviewers
                    ),
                    evidence_clearances=closed_clearances,
                    round_number=round_number,
                    cleared_items_progress=[],
                    sub_item_degradations=[],
                )
                unresolved_items, closed_future_items = drop_visual_items(unresolved_items, config), drop_visual_items(closed_future_items, config)
                for item in closed_reconciliation.prior_items:
                    pending_future_items.pop(item.item_id, None)
                for item in closed_future_items:
                    pending_future_items[item.item_id] = item
                for item in unresolved_items:
                    pending_future_items.pop(item.item_id, None)
                evidence_clearances.extend(
                    clearance for clearance in closed_clearances
                    if clearance not in evidence_clearances
                )
                # Item IDs are never reused: the walk's global high-water mark.
                next_unresolved_item_number = max(
                    next_unresolved_item_number,
                    current_resume.next_unresolved_item_number,
                )
                if is_round_closed_incomplete(closed_reconciliation):  # Its record carries the round's evidence obligations (#2064).
                    unresolved_items, next_unresolved_item_number = restore_closure_evidence_obligations(
                        unresolved_items, closed_reconciliation, next_item_number=next_unresolved_item_number, clearances=evidence_clearances, pre_clearance_items=closed_reconciliation.prior_items, known_heads=known_pr_heads(native_history(runner, config, pr_number, pr_comments), current_pr_subject))
                for review in current_resume.completed_reviews:
                    for request_text in review.metadata.evidence_requests:
                        unresolved_items, consumed_item_number = _upsert_evidence_obligation(
                            unresolved_items,
                            item_number=next_unresolved_item_number,
                            reviewer=review.metadata.agent,
                            text=request_text,
                            source_round=review.metadata.round_number,
                            current_head_sha=review.metadata.subject,
                            clearances=evidence_clearances,
                            pre_clearance_items=closed_reconciliation.prior_items,
                            known_heads=known_pr_heads(native_history(runner, config, pr_number, pr_comments), review.metadata.subject),
                        )
                        if consumed_item_number:
                            next_unresolved_item_number += 1
                # Round N+1 schedules from the same inputs: undo this
                # decision's consumption of the one-shot scheduler state.
                (
                    final_sweep_pending,
                    scheduler_calls_avoided,
                    restored_fallback_reasons,
                ) = closed_round_pre_scheduler
                pending_automatic_fallback_reasons[:] = list(restored_fallback_reasons)
                closed_incomplete_round = round_number if is_round_closed_incomplete(closed_reconciliation) else None
                resumed_round = None
                current_resume = None
                log(
                    config,
                    f"PR #{pr_number}: round {round_number} is reconciled; scheduling "
                    f"decision {closed_round_rollover_reason} opens round {round_number + 1}",
                )
                continue
            skip_reviewers_this_round = skip_reviewers_for_recovery or conflict_pending
            pr_fatal_errors: list[tuple[str, AgentLoopError]] = []
            pr_prep_failures: dict[AgentName, AgentLoopError] = {}
            pr_turn_results: dict[AgentName, _ReviewerTurnResult] = {}
            early_published_pr_reviewers: set[AgentName] = {
                reviewer
                for reviewer in configured_reviewers
                if (
                    (record := resumed_by_name.get(agent_display_name(reviewer))) is not None
                    and record.metadata.phase == "publication"
                )
            }
            shared_reviewer_pr_checks: PullRequestChecks | None = None
            reviewer_agents_by_name = {
                agent_display_name(reviewer): reviewer for reviewer in configured_reviewers
            }
            def _post_pr_reviewer_comment(
                reviewer_name: str,
                parsed: ParsedReview,
                *,
                review_output: str,
                model_used: str | None,
                identity: ValidatedAgentResponse | None = None,
                acquisition_outcome: str = "success",
                acquisition_returncode: int | None = None,
                new_items: tuple[UnresolvedReviewItem, ...] = (),
                phase: str | None = None,
            ) -> None:
                if phase is None:
                    phase = (
                        EVIDENCE_RESPONSE_PHASE if evidence_pass is not None else "authoritative"
                    )
                # Mark a spooled publication as begun before its first post (#1258, #2064).
                publication_hook = (
                    {"publication": _pr_publication(reviewer_name)}
                    if phase == "publication" and identity is not None
                    else {}
                )
                post_pr_comment(
                    runner, config=config, pr_number=pr_number, **publication_hook,
                    body=_attach_round_metadata(
                        render_public_agent_comment(
                            kind="pr_review", parsed=parsed,
                            agent=reviewer_agents_by_name[reviewer_name],
                            human_requirements_resolved_flag=human_requirements_resolved(review_output),
                            prior_items=prior_unresolved_items, dispositions=parsed.dispositions,
                            config=config, model_used=model_used,
                        ),
                        bound_pr_metadata(
                            flow="pr", role="reviewer", agent=reviewer_name,
                            round_number=round_number, subject=current_pr_subject,
                            prior_items=prior_unresolved_items, dispositions=publication_dispositions(parsed, review_output, reviewer_name, prior_unresolved_items, parse_requirement_evidence=human_evidence.freeze),
                            new_items=new_items, state=parsed.state, model_used=model_used,
                            sub_item_degradations=tuple(parsed.sub_item_degradations),
                            **ignored_disposition_metadata_fields(parsed),
                            **(_metadata_identity_fields(identity) if identity is not None else {}),
                            acquisition_outcome=acquisition_outcome,
                            acquisition_returncode=acquisition_returncode,
                            surfaced_reviewer_requirement_ids=surfaced_reviewer_requirement_ids,
                            **_architecture_metadata_fields(config, result=parsed),
                            approved_plan_hash=(
                                approved_plan_context.plan_hash
                                if approved_plan_context is not None
                                else None
                            ),
                            approved_plan_subject=(
                                approved_plan_context.plan_subject
                                if approved_plan_context is not None
                                else None
                            ),
                            phase=phase,
                            evidence_requests=parsed.exact_head_evidence_requests,
                            withdrawn_human_checks=parsed.withdrawn_human_checks if human_evidence.advisory else (),  # #2105
                            requirement_evidence=parsed.requirement_evidence,
                            screenshot_requests=parsed.screenshot_requests, screenshot_coverage_acceptances=parsed.screenshot_coverage_acceptances, post_merge_requests=tuple(r.payload() for r in parsed.post_merge_obligations),
                            canonical_reviewer_response=(review_output if phase == "publication" else None),
                            scheduler_contract=(scheduler_contract.as_dict() if selective_policy else None),
                            reviewer_board_amendment_digest=(pr_amendment_digest if selective_policy else None),
                            scheduler_previous_sha=(scheduler_previous_sha if selective_policy else None),
                            scheduler_current_sha=(current_pr_subject if selective_policy else None),
                            scheduler_obligation_digest=(
                                hashlib.sha256(
                                    repr(_scheduler_item_ledger_signature(prior_unresolved_items)).encode("utf-8")
                                ).hexdigest()[:16]
                                if selective_policy else None
                            ),
                            scheduler_selected_reviewers=(
                                tuple(sorted(selected_reviewer_names)) if selective_policy else ()
                            ),
                            scheduler_paused_reviewers=(
                                scheduler_decision.paused_reviewers
                                if selective_policy and scheduler_decision is not None else ()
                            ),
                            scheduler_reasons=(
                                (scheduler_decision.reason, classification.reason)
                                if selective_policy and scheduler_decision is not None else ()
                            ),
                            scheduler_final_sweep=(final_sweep if selective_policy else None),
                            scheduler_force_full=(scheduler_recorded_force_full if selective_policy else None),
                            scheduler_force_full_source=(
                                scheduler_recorded_force_full_source if selective_policy else None
                            ),
                            scheduler_calls_avoided=(scheduler_calls_avoided if selective_policy else None),
                            scheduler_phase=(scheduler_decision.phase if selective_policy and scheduler_decision is not None else None),
                            scheduler_primary_reviewer=(scheduler_contract.primary_reviewer if selective_policy else None),
                            scheduler_approved_reviewers=(tuple(sorted(unchanged_head_approvals)) if selective_policy else ()),
                            scheduler_active_owners=(scheduler_decision.active_owners if selective_policy and scheduler_decision is not None else ()),
                            scheduler_scope_digest=(hashlib.sha256(repr(classification.changed_paths).encode("utf-8")).hexdigest()[:16] if selective_policy else None),
                        ),
                    ),
                )

            reviewer_fresh_contexts = {
                reviewer: _returning_reviewer_context(
                    runner,
                    reviewer=reviewer,
                    checkout=active_workdir(config),
                    current_head_sha=current_pr_subject,
                    current_round=round_number,
                    latest_reviewer_records=latest_reviewer_records,
                )
                if _reviewer_needs_fresh_context(
                    reviewer,
                    selective_policy=selective_policy,
                    current_head_sha=current_pr_subject,
                    current_round=round_number,
                    latest_reviewer_records=latest_reviewer_records,
                )
                else ""
                for reviewer in configured_reviewers
            }

            pr_launch_phase = (
                scheduler_decision.phase if selective_policy and scheduler_decision is not None else None
            )
            # A conversion repeat reads the pre-conversion pass through the
            # converted ledger: a trusted conversion record bounds same-round
            # peer visibility, resolved separately in every analysed history
            # (#1664).  Publications after it are still peers.
            pr_own_conversion = next(
                (
                    metadata for own_round, metadata in reversed(own_conversion_records)
                    if own_round == round_number and metadata.subject == current_pr_subject
                ),
                None,
            )
            pr_base_conversion_boundary = (
                conversion_visibility_boundary(
                    runner, config, pr_number=pr_number, comments=pr_comments,
                    round_number=round_number, head_sha=pr_metadata.head_sha,
                )
                if conversion_pass and evidence_pass is None
                else None
            )
            pr_conversion_boundary_key = (
                pr_base_conversion_boundary.key
                if pr_base_conversion_boundary is not None else None
            )
            # A conversion record that exists but could not be admitted leaves
            # the pre-conversion publications in the peer set; the guard then
            # names that unresolved boundary instead of a withheld outcome
            # (#1676).  Only the wording depends on it.
            pr_conversion_boundary_unresolved = (
                conversion_pass and evidence_pass is None
                and pr_base_conversion_boundary is None
                and conversion_boundary_candidate_present(
                    pr_comments, round_number=round_number, head_sha=pr_metadata.head_sha
                )
            )
            # Today's peer set, built from every posted same-round record
            # including records resume rejected: their bodies are just as
            # public.  It is only ever widened below, never narrowed.
            pr_today_peers = tuple(
                reviewer for reviewer in configured_reviewers
                if (record := completed_by_name.get(agent_display_name(reviewer))) is not None
                and record.metadata.phase == "publication"
                and record.metadata.scheduler_phase == pr_launch_phase
                and (
                    pr_base_conversion_boundary is None
                    or record.index > pr_base_conversion_boundary.index
                )
            )
            pr_round_public_peers = pr_today_peers
            # (primary reviewer, launching names) for the visibility guard.
            pr_recovery_context: tuple[str | None, tuple[str, ...]] | None = None
            if selective_policy and scheduler_decision is not None:
                def _derive_pr_visibility_evidence(records: Sequence[PostedRoundRecord]) -> PrPanelEvidence:
                    return _derive_pr_panel_evidence(
                        drop_inert_post_reconciliation_checkpoints(records),
                        primary_reviewer=scheduler_contract.primary_reviewer,
                        required_reviewers=scheduler_contract.required_reviewers,
                    )

                pr_recovery_context = (
                    scheduler_contract.primary_reviewer
                    if scheduler_capabilities.requires_primary else None,
                    tuple(sorted(selected_reviewer_names)),
                )
            if (
                pr_recovery_context is not None
                and evidence_pass is None
                and pr_posted_checkpoint is not None
            ):
                # Read complete current visibility, including our checkpoint,
                # before any peer launches. Unsafe history forbids fallback.
                pr_fresh_records: tuple[PostedRoundRecord, ...] | None = None
                try:
                    pr_fresh_context = get_pr_review_context(runner, config=config, pr_number=pr_number)
                except PrRoundHistoryError:
                    raise
                except AgentLoopError:
                    pr_fresh_comments = None
                else:
                    pr_fresh_comments = observe_pr_head(
                        runner, config=config, pr_number=pr_number, context=pr_fresh_context
                    ).comments
                try:
                    if pr_fresh_comments is not None:
                        pr_fresh_records = _extract_round_metadata_records(
                            pr_fresh_comments, flow="pr"
                        )
                    pr_base_records = _extract_round_metadata_records(pr_comments, flow="pr")
                except AgentLoopError as exc:
                    if scheduler_capabilities.requires_primary:
                        stop_pre_panel(
                            undecodable_history_message(exc), round_number=round_number
                        )
                    raise
                pr_visibility_boundary_index: int | None = None
                pr_visibility_own_conversion: PostedRoundMetadata | None = None
                if conversion_pass:
                    # Resolve the boundary in the exact history the peer set
                    # is read from; an index never crosses histories.
                    if pr_fresh_records is not None:
                        pr_visibility_boundary = conversion_visibility_boundary(
                            runner, config, pr_number=pr_number,
                            comments=pr_fresh_comments, round_number=round_number,
                            head_sha=pr_metadata.head_sha,
                        )
                    else:
                        pr_visibility_boundary = pr_base_conversion_boundary
                        if pr_visibility_boundary is None:
                            pr_visibility_own_conversion = pr_own_conversion
                    if pr_visibility_boundary is not None:
                        pr_visibility_boundary_index = pr_visibility_boundary.index
                        pr_conversion_boundary_key = pr_visibility_boundary.key
                pr_visibility_records, _pr_checkpoint_present = _visibility_snapshot(
                    fresh_records=pr_fresh_records,
                    base_records=pr_base_records,
                    base_length=len(pr_comments),
                    checkpoint=pr_posted_checkpoint,
                    own_conversion=pr_visibility_own_conversion,
                )
                if pr_visibility_own_conversion is not None:
                    pr_visibility_boundary_index = next(
                        (
                            record.index for record in pr_visibility_records
                            if record.metadata is pr_visibility_own_conversion
                        ),
                        None,
                    )
                if conversion_pass:
                    # Re-derived from the history the peer set is read from:
                    # a boundary resolved here clears the flag.
                    pr_conversion_boundary_unresolved = (
                        pr_visibility_boundary_index is None
                        and conversion_boundary_candidate_present(
                            pr_fresh_comments if pr_fresh_records is not None else pr_comments,
                            round_number=round_number, head_sha=pr_metadata.head_sha,
                        )
                    )
                pr_visibility_records = drop_inert_post_reconciliation_checkpoints(
                    pr_visibility_records
                )
                pr_visibility_evidence = (
                    _derive_pr_visibility_evidence(pr_visibility_records)
                    if scheduler_capabilities.requires_primary else None
                )
                pr_visible_names = visible_peer_names(
                    pr_visibility_records,
                    opening_source=(
                        pr_visibility_evidence.opening_source
                        if pr_visibility_evidence is not None else None
                    ),
                    flow="pr", round_number=round_number, subject=current_pr_subject,
                    reviewer_names=[agent_display_name(r) for r in configured_reviewers],
                    primary_reviewer=pr_recovery_context[0],
                    launch_phase=pr_launch_phase,
                    launching=pr_recovery_context[1],
                    checkpoint_index=latest_round_checkpoint_index(
                        pr_visibility_records, flow="pr",
                        round_number=round_number, subject=current_pr_subject,
                    ),
                    reopening_boundary_index=pr_visibility_boundary_index,
                )
                pr_round_public_peers = tuple(
                    reviewer for reviewer in configured_reviewers
                    if reviewer in pr_today_peers
                    or agent_display_name(reviewer) in pr_visible_names
                )
            pr_round_public_peers = tuple(r for r in pr_round_public_peers
                                          if agent_display_name(r) not in pr_conversion_hidden_peers.get(round_number, ()))
            # A round that holds withheld outcomes began as a parallel round;
            # finish it through the same withhold-then-publish launcher even
            # when this run is sequential (#1025).
            pr_round_parallel = (
                config.review_parallel or pr_round_spool.has_records()
            ) and evidence_pass is None
            if closed_round_gate and any(
                _pr_reviewer_prelaunch_kind(reviewer) == "turn" for reviewer in configured_reviewers
            ):
                raise AgentLoopError(
                    f"PR #{pr_number}: closed-round invariant violated: reconciled round "
                    f"{round_number} would launch a fresh reviewer turn. Nothing was posted "
                    "into the closed round; rerun after reporting this defect."
                )
            if not pr_round_parallel and not skip_reviewers_this_round and evidence_pass is None:
                try:
                    _refuse_partial_round_before_sequential_turns(
                        spool=pr_round_spool,
                        fresh_turn_reviewers=[
                            reviewer for reviewer in configured_reviewers
                            if _pr_reviewer_prelaunch_kind(reviewer) == "turn"
                        ],
                        public_peers=pr_round_public_peers,
                        already_posted=tuple(
                            reviewer for reviewer in configured_reviewers
                            if agent_display_name(reviewer) in completed_by_name
                        ),
                        unresolved_conversion_boundary=pr_conversion_boundary_unresolved, posted_rejection_reasons=posted_rejection_reasons,
                    )
                except RoundIncompleteSignal as signal:
                    _pr_close_on_signal(signal)
                    continue
            if pr_round_parallel and not skip_reviewers_this_round:
                pending_pr_reviewers = [
                    reviewer for reviewer in configured_reviewers
                    if _pr_reviewer_prelaunch_kind(reviewer) == "turn"
                ]
                if pending_pr_reviewers:
                    launchable_pr_reviewers: list[AgentName] = []
                    for reviewer in pending_pr_reviewers:
                        reviewer_name = agent_display_name(reviewer)
                        if (
                            reviewer_name not in completed_by_name
                            and pr_round_spool.load(reviewer_name) is not None
                        ):
                            # A withheld same-round outcome is replayed, not re-run.
                            launchable_pr_reviewers.append(reviewer)
                            continue
                        try:
                            sync_reviewer_pr_before_review(config, runner, reviewer, pr_number, pr_metadata)
                        except AgentLoopError as exc:
                            log(
                                config,
                                f"Round {round_number}: {reviewer_name} failed pre-review PR sync "
                                f"({getattr(exc, 'failure_category', None) or 'error'}); skipping its "
                                "launch while the remaining reviewers still run",
                            )
                            pr_prep_failures[reviewer] = exc
                            continue
                        launchable_pr_reviewers.append(reviewer)
                    if launchable_pr_reviewers:
                        # One shared checks snapshot for the whole round (#594),
                        # instead of one fetch per reviewer as sequential mode
                        # does, so every concurrently launched prompt and the
                        # post-turn pending-CI-only downgrade agree.
                        shared_reviewer_pr_checks = get_pr_checks(
                            runner, config=config, metadata=pr_metadata
                        )
                        if managed_ci_active(pr_metadata):
                            shared_reviewer_pr_checks = intermediate_managed_checks(
                                shared_reviewer_pr_checks
                            )
                        pr_parallel_compact_tail = (
                            CompactPrReviewTailContext(
                                head_sha=pr_metadata.head_sha,
                                round_number=round_number,
                            )
                            if use_compact_pr_context
                            else None
                        )
                        pr_prompts = {
                            reviewer: build_review_prompt(
                                pr_number,
                                round_number,
                                config,
                                reviewer=reviewer,
                                evidence_scope=capture_scopes.get(agent_display_name(reviewer)),
                                screenshot_context=post_merge_run.context() + screenshot_coverage.prompt_context(runner, config=config, pr=pr_number, head=pr_metadata.head_sha, requester=agent_display_name(reviewer), items=prior_unresolved_items) if not capture_scopes else post_merge_run.context(),
                                human_checks_context=human_evidence.prompt_context() + evidence_waiver.prompt_context(),  # #2105, #2217
                                pr_metadata=pr_metadata,
                                pr_checks=shared_reviewer_pr_checks,
                                memory=memory,
                                issue_context=issue_context,
                                human_requirements=human_requirements, reviewer_owned_requirement_ids=reviewer_owned_requirement_ids, superseded_requirement_ids=superseded_requirement_ids, released_disputes=dispute_release.released,
                                unresolved_items=scoped_review_items(prior_unresolved_items, capture_scopes, agent_display_name(reviewer)),
                                compact_context=(
                                    use_compact_pr_context
                                    and not reviewer_fresh_contexts[reviewer]
                                ),
                                compact_prior=(
                                    CompactPriorContext(tuple(pr_compact_prior_summaries))
                                    if use_compact_pr_context
                                    else None
                                ),
                                compact_tail=pr_parallel_compact_tail,
                                coder_followup_context=(
                                    coder_followup_context
                                    + scheduler_diff_context
                                    + reviewer_fresh_contexts[reviewer]
                                ),
                                approved_plan_context=approved_plan_context,
                                parent_issue_context=parent_issue_context,
                                superseded_prepanel_review_context=_superseded_prepanel_review(
                                    superseded_prepanel_reviews.get(agent_display_name(reviewer)), parse_requirement_evidence=human_evidence.freeze
                                ),
                                sweep_context=pr_step_back_sweeps.get(
                                    agent_display_name(reviewer), ""
                                ),
                            )
                            for reviewer in launchable_pr_reviewers
                        }
                        launchable_pr_names = [
                            agent_display_name(reviewer) for reviewer in launchable_pr_reviewers
                        ]
                        log(
                            config,
                            f"Round {round_number}: invoking {', '.join(launchable_pr_names)} "
                            f"in parallel on PR #{pr_number}",
                        )

                        def _pr_reviewer_worker(reviewer: AgentName) -> _ReviewerTurnResult:
                            reviewer_name = agent_display_name(reviewer)
                            try:
                                response = _pr_reviewer_turn(
                                    runner,
                                    agent=reviewer,
                                    config=config,
                                    prompt=pr_prompts[reviewer],
                                    session_id=(
                                        None
                                        if use_compact_pr_context or reviewer_fresh_contexts[reviewer]
                                        else reviewer_session_ids.get(reviewer)
                                    ),
                                    marker_description="<!-- AGENT_STATE: approved|blocking -->",
                                    **_pr_review_validators(reviewer_name),
                                    usage_context=usage_context,
                                    repair_expected_kind="pr_review",
                                    repair_reviewer_requirement_ids=_surfaced_reviewer_requirement_ids(
                                        human_requirements,
                                        requirement_scope="PR requirements",
                                    ),
                                    ledger_incomplete=round_ledger_incomplete,
                                    repair_resolved_history_item_ids=round_resolved_history_item_ids,
                                    role="reviewer",
                                    operation_description="PR review",
                                )
                            except AgentLoopError as exc:
                                # Includes QuotaResetExceededError: captured here
                                # and re-raised on the main thread with priority.
                                return _ReviewerTurnResult(reviewer_name=reviewer_name, error=exc)
                            return _ReviewerTurnResult(reviewer_name=reviewer_name, response=response)

                        def _pr_publication_parsed(turn: _ReviewerTurnResult) -> ParsedReview | None:
                            if turn.error is not None or turn.response is None:
                                return None
                            parsed = turn.response.marker_value
                            assert isinstance(parsed, ParsedReview)
                            parsed = dataclasses_replace(
                                parsed,
                                followups=_drop_repeated_carried_future_followups(
                                    parsed.followups, prior_items=prior_unresolved_items,
                                    dispositions=parsed.dispositions,
                                ),
                            )
                            if parsed.state == "blocking" and _is_pending_ci_only_review(parsed, shared_reviewer_pr_checks):
                                parsed = dataclasses_replace(parsed, state="approved", blocking_items=())
                            if parsed.state == "blocking" and _is_infrastructure_ci_only_review(parsed, shared_reviewer_pr_checks):
                                parsed = dataclasses_replace(parsed, state="approved", blocking_items=())
                            if parsed.state == "blocking":
                                parsed = _normalize_approval_gated_managed_ci_review(
                                    parsed,
                                    prior_items=prior_unresolved_items,
                                    pr_checks=shared_reviewer_pr_checks,
                                    current_head_sha=current_pr_subject,
                                )
                            if _is_evidence_only_blocking_review(parsed, prior_unresolved_items):
                                parsed = _normalize_evidence_only_approval(parsed, prior_unresolved_items)
                            return parsed

                        def _pr_failure_is_fatal(error: AgentLoopError) -> bool:
                            # Mirrors the settlement below: fatal failures stop the
                            # round and are re-invoked by a rerun; others settle
                            # the reviewer as unavailable for this round.
                            return len(configured_reviewers) == 1 or getattr(
                                error, "failure_category", None
                            ) in {None, "deterministic"}

                        def _pr_retry_bound(reviewer: AgentName, turn: _ReviewerTurnResult) -> AgentLoopError | None:
                            if turn.error is not None:
                                # Settings-lock contention is transient and seat-local,
                                # but the seat only needs the lock to clear: keep the
                                # healthy peers' outcomes withheld in the spool so a
                                # rerun completes the round independently (#1400).
                                if _pr_failure_is_fatal(turn.error) or isinstance(
                                    turn.error, (AgentSettingsLockWaitTimeout, AntigravityTurnRegistryUnavailable)
                                ):
                                    return turn.error
                                return None
                            parsed = _pr_publication_parsed(turn)
                            if (
                                parsed is not None
                                and _is_incomplete_pr_review(parsed)
                                and len(configured_reviewers) == 1
                            ):
                                return _incomplete_pr_review_error(agent_display_name(reviewer))
                            return None

                        def _publish_pr_completion(reviewer: AgentName, turn: _ReviewerTurnResult) -> bool:
                            """Publish a PR review after the round's workers return; settlement remains below."""
                            parsed = _pr_publication_parsed(turn)
                            if parsed is None or _is_incomplete_pr_review(parsed):
                                return False
                            assert turn.response is not None
                            reviewer_name = agent_display_name(reviewer)
                            _post_pr_reviewer_comment(
                                reviewer_name, parsed, review_output=turn.response.text,
                                model_used=turn.response.model_used,
                                identity=turn.response,
                                acquisition_outcome=turn.response.acquisition_outcome,
                                acquisition_returncode=turn.response.acquisition_returncode,
                                phase="publication",
                            )
                            early_published_pr_reviewers.add(reviewer)
                            return True

                        try:
                            pr_turn_results = _launch_reviewer_turns(
                                runner,
                                launchable_pr_reviewers,
                                thread_name_prefix=f"pr-review-r{round_number}",
                                run_turn=_pr_reviewer_worker,
                                on_completion=_publish_pr_completion,
                                spool=pr_round_spool,
                                replay_turn=lambda reviewer, fields: _replay_spooled_review(
                                    runner, config=config, reviewer=reviewer, fields=fields,
                                    validators=_pr_review_validators(agent_display_name(reviewer)),
                                ),
                                public_peers=pr_round_public_peers,
                                        retry_bound=_pr_retry_bound,
                                settle_failures=peer_blocked_settlement(
                                    parse=_pr_publication_parsed, name=agent_display_name, retry_types=(AgentSettingsLockWaitTimeout, AntigravityTurnRegistryUnavailable),
                                    blocks=lambda p: p.state == "blocking" and not _is_incomplete_pr_review(p),
                                    configured_reviewer_count=len(configured_reviewers), round_number=round_number,
                                    allowed_rounds=allowed_rounds, evidence_pass=evidence_pass),
                                unresolved_conversion_boundary=pr_conversion_boundary_unresolved, posted_rejection_reasons=posted_rejection_reasons,
                                max_workers=None if config.review_parallel else 1,
                                # A spooled reviewer skipped the pre-review sync
                                # above; sync it if its replay falls back to a turn.
                                prepare_fallback=lambda reviewer: sync_reviewer_pr_before_review(
                                    config, runner, reviewer, pr_number, pr_metadata
                                ),
                                already_posted=tuple(
                                    reviewer for reviewer in configured_reviewers
                                    if agent_display_name(reviewer) in completed_by_name
                                ),
                                prelaunch_failures={
                                    reviewer: _ReviewerTurnResult(
                                        reviewer_name=agent_display_name(reviewer), error=error
                                    )
                                    for reviewer, error in pr_prep_failures.items()
                                },
                                configured_order=configured_reviewers,
                                config=config,
                            )
                        except RoundIncompleteSignal as signal:
                            _pr_close_on_signal(signal)
                            continue
                    else:
                        log(
                            config,
                            f"Round {round_number}: every pending reviewer failed pre-review "
                            "PR sync; nothing to launch in parallel this round",
                        )

            # Actual models of reviewers that reviewed in THIS round (fresh or
            # same-round resumed); carried prior-round approvals are excluded (#1236).
            round_review_models: dict[str, str | None] = {}
            for reviewer in (() if skip_reviewers_this_round else configured_reviewers):
                reviewer_name = agent_display_name(reviewer)
                reviewer_pr_checks = shared_reviewer_pr_checks
                if (
                    selective_policy
                    and reviewer_name not in selected_reviewer_names
                    and reviewer_name not in resumed_by_name
                ):
                    log(
                        config,
                        f"Round {round_number}: pausing {reviewer_name}; "
                        "its prior approval is historical for this candidate",
                    )
                    continue
                if reviewer in unavailable_reviewer_failures:
                    log(
                        config,
                        f"Round {round_number}: skipping unavailable reviewer {reviewer_name}; "
                        "it already exhausted its retry budget in this run",
                    )
                    continue
                resumed_record = resumed_by_name.get(reviewer_name)
                carried_approval_record: PostedRoundRecord | None = None
                if resumed_record is not None:
                    # The same parser chain the closed-incomplete writer uses (#2064).
                    parsed_review, review_output = pr_published_review(
                        resumed_record, reviewer=reviewer_name, parse_requirement_evidence=human_evidence.freeze)
                    review_model_used = resumed_record.metadata.model_used
                    review_acquisition_outcome = resumed_record.metadata.acquisition_outcome
                    review_acquisition_returncode = resumed_record.metadata.acquisition_returncode
                    review_state = parsed_review.state
                    reviewer_new_unresolved_items = list(resumed_record.metadata.new_items)
                    log(config, f"Round {round_number}: resuming {reviewer_name}'s completed review")
                elif (
                    not full_board_pass and not capture_full_review_pending
                    and reviewer_name not in capture_scopes
                    and (prior_approval := unchanged_head_approvals.get(reviewer_name)) is not None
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
                    carried_approval_record = prior_approval
                    review_output = prior_approval.body
                    review_model_used = prior_approval.metadata.model_used
                    review_acquisition_outcome = prior_approval.metadata.acquisition_outcome
                    review_acquisition_returncode = prior_approval.metadata.acquisition_returncode
                    reparsed_review = parse_review(review_output, reviewer=reviewer_name)
                    parsed_review = ParsedReview(
                        state="approved",
                        summary=review_freeform_summary_text(review_output),
                        blocking_items=reparsed_review.blocking_items,
                        followups=reparsed_review.followups,
                        dispositions=(),
                    )
                    review_state = parsed_review.state
                    reviewer_new_unresolved_items = []
                    log(
                        config,
                        f"Round {round_number}: skipping {reviewer_name}; it approved unchanged "
                        f"PR head {current_pr_subject} in round {prior_approval.metadata.round_number}",
                    )
                elif pr_round_parallel:
                    review_failure: AgentInvocationError | AgentLoopError | None = (
                        pr_prep_failures.get(reviewer)
                    )
                    turn = pr_turn_results.get(reviewer) if review_failure is None else None
                    if turn is not None and turn.error is not None:
                        review_failure = turn.error
                    if review_failure is not None:
                        if (
                            len(configured_reviewers) == 1
                            or getattr(review_failure, "failure_category", None) in {None, "deterministic"}
                        ):
                            pr_fatal_errors.append((reviewer_name, review_failure))
                            continue
                        unavailable_reviewer_failures[reviewer] = review_failure
                        category = getattr(review_failure, "failure_category", None) or "unknown"
                        log(
                            config,
                            f"Round {round_number}: {reviewer_name} became unavailable "
                            f"({category}); finishing this round's remaining reviews, then stopping",
                        )
                        continue
                    assert turn is not None and turn.response is not None
                    review_response = turn.response
                    reviewer_pr_checks = shared_reviewer_pr_checks
                    review_output = review_response.text
                    review_model_used = review_response.model_used
                    review_acquisition_outcome = review_response.acquisition_outcome
                    review_acquisition_returncode = review_response.acquisition_returncode
                    reviewer_session_ids[reviewer] = review_response.session_id
                    parsed_review = review_response.marker_value
                    assert isinstance(parsed_review, ParsedReview)
                    parsed_review = dataclasses_replace(
                        parsed_review,
                        followups=_drop_repeated_carried_future_followups(
                            parsed_review.followups,
                            prior_items=prior_unresolved_items,
                            dispositions=parsed_review.dispositions,
                        ),
                    )
                    review_state = parsed_review.state
                    reviewer_new_unresolved_items = []
                else:
                    reviewer_fresh_context = bool(reviewer_fresh_contexts[reviewer])
                    reviewer_compact_context = use_compact_pr_context and not reviewer_fresh_context
                    context_mode = "compact" if reviewer_compact_context else "full"
                    log(
                        config,
                        f"Round {round_number}: {reviewer_name} reviewing PR #{pr_number} "
                        f"(context mode: {context_mode})",
                    )
                    sync_reviewer_pr_before_review(config, runner, reviewer, pr_number, pr_metadata)
                    reviewer_pr_checks = get_pr_checks(
                        runner, config=config, metadata=pr_metadata
                    )
                    if managed_ci_active(pr_metadata):
                        reviewer_pr_checks = intermediate_managed_checks(reviewer_pr_checks)
                    compact_tail = (
                        CompactPrReviewTailContext(
                            head_sha=pr_metadata.head_sha,
                            round_number=round_number,
                        )
                        if use_compact_pr_context
                        else None
                    )
                    sequential_pr_validators = _pr_review_validators(reviewer_name)
                    review_response, review_failure = _capture_agent_invocation(
                        lambda: _same_round_replay_or_invoke(
                            runner,
                            config=config,
                            reviewer=reviewer,
                            spool=pr_round_spool,
                            public_peers=pr_round_public_peers,
                                    validators=sequential_pr_validators,
                            unresolved_conversion_boundary=pr_conversion_boundary_unresolved,
                            already_posted=reviewer_name in completed_by_name, posted_rejection_reasons=posted_rejection_reasons,
                            invoke=lambda: _pr_reviewer_turn(
                            runner,
                            agent=reviewer,
                            config=config,
                            prompt=build_review_prompt(
                                pr_number,
                                round_number,
                                config,
                                reviewer=reviewer,
                                evidence_scope=capture_scopes.get(agent_display_name(reviewer)),
                                screenshot_context=post_merge_run.context() + screenshot_coverage.prompt_context(runner, config=config, pr=pr_number, head=pr_metadata.head_sha, requester=agent_display_name(reviewer), items=prior_unresolved_items) if not capture_scopes else post_merge_run.context(),
                                human_checks_context=human_evidence.prompt_context() + evidence_waiver.prompt_context(),  # #2105, #2217
                                pr_metadata=pr_metadata,
                                pr_checks=reviewer_pr_checks,
                                memory=memory,
                                issue_context=issue_context,
                                human_requirements=human_requirements, reviewer_owned_requirement_ids=reviewer_owned_requirement_ids, superseded_requirement_ids=superseded_requirement_ids, released_disputes=dispute_release.released,
                                unresolved_items=scoped_review_items(prior_unresolved_items, capture_scopes, reviewer_name),
                                compact_context=reviewer_compact_context,
                                compact_prior=(
                                    CompactPriorContext(tuple(pr_compact_prior_summaries))
                                    if use_compact_pr_context
                                    else None
                                ),
                                compact_tail=compact_tail,
                                coder_followup_context=(
                                    coder_followup_context
                                    + scheduler_diff_context
                                    + reviewer_fresh_contexts[reviewer]
                                ),
                                approved_plan_context=approved_plan_context,
                                parent_issue_context=parent_issue_context,
                                superseded_prepanel_review_context=_superseded_prepanel_review(
                                    superseded_prepanel_reviews.get(reviewer_name), parse_requirement_evidence=human_evidence.freeze
                                ),
                                sweep_context=pr_step_back_sweeps.get(reviewer_name, ""),
                            ),
                            session_id=(
                                None
                                if reviewer_compact_context or reviewer_fresh_context
                                else reviewer_session_ids.get(reviewer)
                            ),
                            marker_description="<!-- AGENT_STATE: approved|blocking -->",
                            **sequential_pr_validators,
                            usage_context=usage_context,
                            repair_expected_kind="pr_review",
                            repair_reviewer_requirement_ids=_surfaced_reviewer_requirement_ids(
                                human_requirements,
                                requirement_scope="PR requirements",
                            ),
                            ledger_incomplete=round_ledger_incomplete,
                            repair_resolved_history_item_ids=round_resolved_history_item_ids,
                            role="reviewer",
                            operation_description="PR review",
                            ),
                        )
                    )
                    if review_failure is not None:
                        if len(configured_reviewers) == 1:
                            raise review_failure
                        if review_failure.failure_category in {None, "deterministic"}:
                            # The remaining seats still run (#2129); decided after the round.
                            pr_fatal_errors.append((reviewer_name, review_failure))
                            continue
                        unavailable_reviewer_failures[reviewer] = review_failure
                        category = review_failure.failure_category or "unknown"
                        log(
                            config,
                            f"Round {round_number}: {reviewer_name} became unavailable "
                            f"({category}); finishing this round's remaining reviews, then stopping",
                        )
                        continue
                    assert review_response is not None
                    review_output = review_response.text
                    review_model_used = review_response.model_used
                    review_acquisition_outcome = review_response.acquisition_outcome
                    review_acquisition_returncode = review_response.acquisition_returncode
                    reviewer_session_ids[reviewer] = review_response.session_id
                    parsed_review = review_response.marker_value
                    assert isinstance(parsed_review, ParsedReview)
                    parsed_review = dataclasses_replace(
                        parsed_review,
                        followups=_drop_repeated_carried_future_followups(
                            parsed_review.followups,
                            prior_items=prior_unresolved_items,
                            dispositions=parsed_review.dispositions,
                        ),
                    )
                    review_state = parsed_review.state
                    reviewer_new_unresolved_items = []

                classification_input = review_output
                # Signed-source classification is freeze-only (#2063): elsewhere every
                # signed requirement stays an ordinary coder-owned requirement.
                classify = classify_review if human_evidence.freeze else (lambda parsed, text, **_: (dataclasses_replace(parsed, requirement_evidence=()), text))
                parsed_review, review_output = classify(parsed_review, review_output,
                    requirements=human_requirements, items=prior_unresolved_items, reviewer_name=reviewer_name, previous=classified_review_carriers,
                    invoke=lambda prompt: _pr_reviewer_turn(runner, agent=reviewer, config=config, prompt=prompt,
                        **_pr_review_validators(reviewer_name), usage_context=usage_context, **CLASSIFICATION_INVOKE_OPTIONS))
                review_state = parsed_review.state
                if review_output != classification_input: early_published_pr_reviewers.discard(reviewer)
                classified_review_carriers[reviewer_name] = parsed_review
                if carried_approval_record is None:
                    round_review_models[reviewer_name] = review_model_used

                if (
                    resumed_record is None
                    and review_state == "blocking"
                    and _is_pending_ci_only_review(parsed_review, reviewer_pr_checks)
                ):
                    log(
                        config,
                        f"Round {round_number}: {reviewer_name} blocking review only restates "
                        f"GitHub check status ({reviewer_pr_checks.state}); treating as approved instead "
                        "of starting a new coder follow-up round",
                    )
                    parsed_review = dataclasses_replace(parsed_review, state="approved", blocking_items=())
                    review_state = parsed_review.state

                if (
                    resumed_record is None
                    and review_state == "blocking"
                    and _is_infrastructure_ci_only_review(parsed_review, reviewer_pr_checks)
                ):
                    log(
                        config,
                        f"Round {round_number}: {reviewer_name} blocking review only restates "
                        "an external CI infrastructure stall; treating as approved instead of "
                        "starting a new coder follow-up round",
                    )
                    parsed_review = dataclasses_replace(parsed_review, state="approved", blocking_items=())
                    review_state = parsed_review.state

                # Intentionally include resumed records: their durable blocking
                # state can represent only the approval-gated managed-CI wait.
                # Normalizing that state in memory lets settlement continue to
                # qualification without re-posting a duplicate reviewer comment.
                if review_state == "blocking":
                    if reviewer_pr_checks is None:
                        reviewer_pr_checks = get_pr_checks(
                            runner, config=config, metadata=pr_metadata
                        )
                        if managed_ci_active(pr_metadata):
                            reviewer_pr_checks = intermediate_managed_checks(
                                reviewer_pr_checks
                            )
                    normalized_review = _normalize_approval_gated_managed_ci_review(
                        parsed_review,
                        prior_items=prior_unresolved_items,
                        pr_checks=reviewer_pr_checks,
                        current_head_sha=current_pr_subject,
                    )
                    if normalized_review.state == "approved":
                        log(
                            config,
                            f"Round {round_number}: {reviewer_name} blocking review only restates "
                            "an approval-gated managed exact-head wait; treating the code review "
                            "as approved so the orchestrator can dispatch qualification",
                        )
                        parsed_review = normalized_review
                        review_state = parsed_review.state

                evidence_dispositions = parsed_review.dispositions
                if review_state == "blocking" and _is_evidence_only_blocking_review(
                    parsed_review, prior_unresolved_items
                ):
                    # Missing human evidence is not a code blocker (#1068): the
                    # code review approves and the evidence stays in the ledger.
                    log(
                        config,
                        f"Round {round_number}: {reviewer_name} blocks only on human-only "
                        "exact-head evidence; treating the code review as approved and keeping "
                        "the evidence as a deferred final barrier",
                    )
                    parsed_review = _normalize_evidence_only_approval(parsed_review, prior_unresolved_items)
                    review_state = parsed_review.state

                if _is_incomplete_pr_review(parsed_review):
                    if len(configured_reviewers) == 1:
                        incomplete_pr_review_error = _incomplete_pr_review_error(reviewer_name)
                        if pr_round_parallel:
                            pr_fatal_errors.append((reviewer_name, incomplete_pr_review_error))
                            continue
                        raise incomplete_pr_review_error
                    unavailable_reviewer_failures[reviewer] = AgentInvocationError(
                        f"{reviewer_name} reported an incomplete PR review without actionable "
                        "blocking items or Same-PR follow-ups.",
                        failure_category="agent-unavailable",
                    )
                    log(
                        config,
                        f"Round {round_number}: {reviewer_name} did not complete its PR review "
                        "and reported no actionable blocking items or Same-PR follow-ups; "
                        "finishing this round's remaining reviews, then stopping",
                    )
                    continue

                if parsed_review.summary.strip():
                    summary_record = resumed_record or carried_approval_record
                    summary_round = summary_record.metadata.round_number if summary_record else round_number
                    summary_head = summary_record.metadata.subject if summary_record else current_pr_subject
                    reviewer_summaries[reviewer_name] = _reviewer_summary_context(
                        reviewer_name,
                        parsed_review.summary,
                        round_number=summary_round,
                        head_sha=summary_head,
                    )
                for disposition in evidence_dispositions:
                    if consumed_acknowledgement_disposition(disposition, resumed_record, prior_unresolved_items):
                        continue
                    _record_prior_item_disposition(
                        prior_dispositions,
                        disposition,
                        flow="pr",
                        round_number=round_number,
                        subject=current_pr_subject,
                        reviewer_name=reviewer_name,
                    )
                if carried_approval_record is None and (parsed_review.withdrawn_human_checks or parsed_review.exact_head_evidence_requests):
                    round_human_check_withdrawals.append((reviewer_name, parsed_review.withdrawn_human_checks, parsed_review.exact_head_evidence_requests, resumed_record.index if resumed_record is not None else None))
                if carried_approval_record is None and parsed_review.exact_head_evidence_requests:
                    round_evidence_requests.append(
                        (reviewer_name, parsed_review.exact_head_evidence_requests)
                    )
                has_blocking_summary = pr_records_blocking_summary(parsed_review, had_prior_items=bool(prior_unresolved_items))
                log(
                    config,
                    f"Round {round_number}: {reviewer_name} outcome is "
                    f"{_describe_pr_review_outcome(parsed_review, has_blocking_summary=has_blocking_summary)}",
                )
                if review_state == "blocking":
                    round_blocking_reviewer_names.append(reviewer_name)
                    if (
                        (resumed_record is None or resumed_record.metadata.phase == "publication")
                        and carried_approval_record is None
                    ):
                        # Settlement's minting, shared with the closed-incomplete writer (#2064).
                        minted = mint_pr_review_items(
                            parsed_review, reviewer=reviewer_name, round_number=round_number,
                            next_item_number=next_unresolved_item_number, has_blocking_summary=has_blocking_summary,
                            approved_followups=config.approved_followups)
                        round_new_unresolved_items.extend(minted)
                        reviewer_new_unresolved_items.extend(minted)
                        next_unresolved_item_number += len(minted)
                        if reviewer not in early_published_pr_reviewers:
                            _post_pr_reviewer_comment(
                                reviewer_name, parsed_review, review_output=review_output,
                                model_used=review_model_used,
                                identity=(review_response if resumed_record is None else resumed_record.metadata),
                                acquisition_outcome=review_acquisition_outcome,
                                acquisition_returncode=review_acquisition_returncode,
                                new_items=tuple(reviewer_new_unresolved_items),
                            )
                    else:
                        if resumed_record is not None:
                            round_new_unresolved_items.extend(reviewer_new_unresolved_items)
                    continue

                approved_review_outputs.append((reviewer_name, review_output))
                accepted_review_carriers[reviewer_name] = parsed_review
                if (
                    (resumed_record is None or resumed_record.metadata.phase == "publication")
                    and carried_approval_record is None
                ):
                    minted = mint_pr_review_items(
                        parsed_review, reviewer=reviewer_name, round_number=round_number,
                        next_item_number=next_unresolved_item_number, has_blocking_summary=False,
                        approved_followups=config.approved_followups)
                    round_new_unresolved_items.extend(minted)
                    reviewer_new_unresolved_items.extend(minted)
                    next_unresolved_item_number += len(minted)
                    if reviewer not in early_published_pr_reviewers:
                        _post_pr_reviewer_comment(
                            reviewer_name, parsed_review, review_output=review_output,
                            model_used=review_model_used,
                            identity=(review_response if resumed_record is None else resumed_record.metadata),
                            acquisition_outcome=review_acquisition_outcome,
                            acquisition_returncode=review_acquisition_returncode,
                            new_items=tuple(reviewer_new_unresolved_items),
                        )
                else:
                    if resumed_record is not None:
                        round_new_unresolved_items.extend(reviewer_new_unresolved_items)

            if not pr_fatal_errors and not skip_reviewers_this_round:
                # Every same-round outcome is now published; a sequential
                # resume that replayed withheld reviews no longer needs them.
                pr_round_spool.discard()
            same_model_note = same_model_panel_note(round_review_models)
            if same_model_note is not None:
                log(config, f"Round {round_number}: {same_model_note}")
            # Failed seats (#2129): their carried items are frozen against every
            # healthy seat's disposition, live and (via the record) on resume.
            round_failed_seats = {name: error for name, error in pr_fatal_errors} | {
                agent_display_name(reviewer): error for reviewer, error in unavailable_reviewer_failures.items()}
            prior_dispositions, frozen_failed_item_ids = preserve_failed_seat_items(
                prior_unresolved_items, prior_dispositions, tuple(round_failed_seats))
            pr_continuation_allowed = failed_seat_continuation_allowed(
                configured_reviewer_count=len(configured_reviewers), blocking_seats=round_blocking_reviewer_names,
                failed_seats=round_failed_seats, failures=round_failed_seats.values(),
                round_number=round_number, allowed_rounds=allowed_rounds, evidence_pass=evidence_pass)
            if pr_fatal_errors and not pr_round_parallel and not pr_continuation_allowed:
                # A sequential stop keeps today's shape: no reconciliation record.
                raise next((e for _n, e in pr_fatal_errors if isinstance(e, QuotaResetExceededError)), pr_fatal_errors[0][1])
            for withdrawing_reviewer, withdrawn_ids, _requests, position in round_human_check_withdrawals:  # before the reconciliation record (#2105)
                human_evidence.withdraw(withdrawing_reviewer, withdrawn_ids, round_number=round_number, position=position)
            for requesting_reviewer, _ids, requests, position in round_human_check_withdrawals:  # only a later request re-admits
                human_evidence.requested(requesting_reviewer, requests, position=position)
            if (
                (
                    pr_round_parallel
                    or selective_policy
                    or unavailable_reviewer_failures
                    or pr_continuation_allowed
                    or same_model_note is not None
                )
                and not skip_reviewers_this_round
                and not (current_resume is not None and current_resume.reconciled)
                and evidence_pass is None
            ):
                settled_reviewers = (
                    tuple(sorted(selected_reviewer_names))
                    if selective_policy
                    else tuple(agent_display_name(reviewer) for reviewer in configured_reviewers)
                )
                settled = ", ".join(settled_reviewers)
                post_pr_comment(
                    runner, config=config, pr_number=pr_number,
                    body=_attach_round_metadata(
                        f"PR review round {round_number} reconciliation: settled reviewers: {settled or 'none'}. "
                        "Finalization " + finalization_wording(stops=bool(round_failed_seats), continuation_allowed=pr_continuation_allowed,
                                                               failed=tuple(round_failed_seats)) + " after reconciliation. "
                        f"Historical approvals remain exact-head-bound; scheduler-policy calls avoided "
                        f"cumulatively: {scheduler_calls_avoided}. Phase: "
                        f"{scheduler_decision.phase if scheduler_decision is not None else 'full-board'}; "
                        f"force-full: {scheduler_recorded_force_full} "
                        f"(source: {scheduler_recorded_force_full_source or 'none'})."
                        + (f" {same_model_note}." if same_model_note else "")
                        + (" " + describe_failed_seats(round_failed_seats, prior_items=prior_unresolved_items,
                                                       frozen_item_ids=frozen_failed_item_ids) if round_failed_seats else "")
                        + ("\n\n" + evidence_waiver.render_waiver_summary() if evidence_waiver.active_projection().waivers else ""),
                        bound_pr_metadata(
                            failed_reviewer_seats=bound_failed_reviewer_seats(tuple(round_failed_seats)),
                            flow="pr", role="summary", agent="Orchestrator", round_number=round_number,
                            subject=current_pr_subject, prior_items=prior_unresolved_items,
                            dispositions=tuple(
                                disposition for values in prior_dispositions.values() for disposition in values
                            ), new_items=tuple(round_new_unresolved_items), phase="reconciliation",
                            scheduler_contract=(scheduler_contract.as_dict() if selective_policy else None),
                            reviewer_board_amendment_digest=(pr_amendment_digest if selective_policy else None),
                            scheduler_previous_sha=(scheduler_previous_sha if selective_policy else None),
                            scheduler_current_sha=(current_pr_subject if selective_policy else None),
                            scheduler_obligation_digest=(
                                hashlib.sha256(
                                    repr(_scheduler_item_ledger_signature(prior_unresolved_items)).encode("utf-8")
                                ).hexdigest()[:16]
                                if selective_policy else None
                            ),
                            scheduler_selected_reviewers=settled_reviewers if selective_policy else (),
                            scheduler_paused_reviewers=(
                                scheduler_decision.paused_reviewers
                                if selective_policy and scheduler_decision is not None else ()
                            ),
                            scheduler_reasons=(
                                (scheduler_decision.reason, classification.reason)
                                if selective_policy and scheduler_decision is not None else ()
                            ),
                            scheduler_final_sweep=(final_sweep if selective_policy else None),
                            scheduler_force_full=(scheduler_recorded_force_full if selective_policy else None),
                            scheduler_force_full_source=(
                                scheduler_recorded_force_full_source if selective_policy else None
                            ),
                            scheduler_calls_avoided=(scheduler_calls_avoided if selective_policy else None),
                            scheduler_phase=(scheduler_decision.phase if selective_policy and scheduler_decision is not None else None),
                            scheduler_primary_reviewer=(scheduler_contract.primary_reviewer if selective_policy else None),
                            scheduler_approved_reviewers=(
                                tuple(sorted({
                                    *unchanged_head_approvals,
                                    *(name for name, _output in approved_review_outputs),
                                })) if selective_policy else ()
                            ),
                            scheduler_active_owners=(scheduler_decision.active_owners if selective_policy and scheduler_decision is not None else ()),
                            scheduler_scope_digest=(hashlib.sha256(repr(classification.changed_paths).encode("utf-8")).hexdigest()[:16] if selective_policy else None),
                        ),
                    ),
                )

            if pr_fatal_errors and pr_continuation_allowed:
                log(config, f"Round {round_number}: deferring the stop for failed seat(s) "
                    f"{', '.join(round_failed_seats)}; another seat blocked this round")
            elif pr_fatal_errors:
                # Every healthy reviewer above was already applied (comment
                # posted, items numbered, unavailable failures recorded) in
                # configured order, so a rerun resumes them instead of
                # re-invoking (#594). Raise only now: quota resets take
                # priority, otherwise the first configured-order failure.
                for _reviewer_name, error in pr_fatal_errors:
                    if isinstance(error, QuotaResetExceededError):
                        raise error
                raise pr_fatal_errors[0][1]

            round_evidence_clearances: list[tuple[str, str]] = []
            round_cleared_sub_items: list[ClearedItemProgress] = []
            round_sub_item_notes: list[str] = []
            evidence_reconciliation_kwargs = {
                "evidence_response_head": evidence_response_head,
                "configured_reviewers": tuple(
                    agent_display_name(reviewer) for reviewer in configured_reviewers
                ),
                "evidence_clearances": round_evidence_clearances,
                "round_number": round_number,
                "cleared_items_progress": round_cleared_sub_items,
                "sub_item_degradations": round_sub_item_notes,
            }
            unresolved_items, future_from_prior_items = _settle_pr_round_ledger(
                prior_unresolved_items,
                prior_dispositions,
                round_new_unresolved_items,
                compact=use_compact_pr_context,
                reconciliation_mode=pr_reconciliation_mode,
                ledger_view=pr_ledger_view,
                **evidence_reconciliation_kwargs,
            )
            visual_blockers = [item for item in unresolved_items if visual_enabled and is_visual_item(item)
                               and item.status in {"blocking", "same-pr"}]
            reason = visual_run.blocker_stop_reason(visual_blockers, pr_metadata.head_sha, visual_outcome)
            if visual_blockers and reason is not None:
                stop_for_human_decision(HumanDecisionRequiredError.decision(
                    what=(
                        f"Unresolved visual findings {', '.join(item.item_id for item in visual_blockers)} "
                        f"at head {pr_metadata.head_sha}: {reason}. A new head with changed images and explicit visual dispositions "
                        "or an explicit human decision is required."
                    ),
                    clear=(
                        "Push a new head with changed images and explicit visual dispositions, "
                        f"then rerun `agent-loop pr {pr_number}`."
                    ),
                    safe_to_automate=False,
                    automation_note="visual findings need a human or reviewer judgement on the images.",
                ), round_number=round_number)

            if use_compact_pr_context:
                pr_compact_prior_summaries = list(
                    bound_compact_prior_summaries(
                        [
                            *pr_compact_prior_summaries,
                            *_collect_prior_compact_summaries(
                                prior_unresolved_items,
                                unresolved_items,
                                prior_dispositions,
                            ),
                        ]
                    )
                )
            for item in prior_unresolved_items:
                pending_future_items.pop(item.item_id, None)
            for item in future_from_prior_items:
                pending_future_items[item.item_id] = item
            for item in unresolved_items:
                pending_future_items.pop(item.item_id, None)
            pr_finding_history.observe_reconciled(unresolved_items, future_from_prior_items)
            _publish_sub_item_progress(
                runner,
                config=config,
                pr_number=pr_number,
                round_number=round_number,
                items=unresolved_items,
                cleared=round_cleared_sub_items,
                notes=round_sub_item_notes,
            )
            evidence_clearances.extend(
                clearance
                for clearance in round_evidence_clearances
                if clearance not in evidence_clearances
            )
            if round_evidence_clearances and evidence_response_head is not None:
                # Signed-evidence references for cleared converted rows (#1325),
                # minted in this pass before any later freeze moves the
                # signed-input baseline, and carried on its terminal record.
                freeze_baseline = (
                    live_evidence_boundary.evidence_freeze.signed_requirement_ids_at_freeze
                    if live_evidence_boundary is not None
                    and live_evidence_boundary.phase == EVIDENCE_FREEZE_PHASE
                    and live_evidence_boundary.evidence_freeze is not None
                    and live_evidence_boundary.evidence_freeze.valid
                    else freeze_signed_baseline(
                        _extract_round_metadata_records(pr_comments, flow="pr"),
                        evidence_response_head,
                    )
                )
                signed_evidence_references_state.extend(
                    mint_signed_evidence_references(
                        prior_items=prior_unresolved_items,
                        reconciled_items=unresolved_items,
                        clearances=round_evidence_clearances,
                        dispositions_by_item=prior_dispositions,
                        response_head=evidence_response_head,
                        surfaced_requirement_ids=surfaced_reviewer_requirement_ids,
                        freeze_signed_requirement_ids=freeze_baseline,
                        round_number=round_number,
                    )
                )
            for requesting_reviewer, requests in round_evidence_requests:
                for request_text in requests:
                    unresolved_items, consumed_item_number = _upsert_evidence_obligation(
                        unresolved_items,
                        item_number=next_unresolved_item_number,
                        reviewer=requesting_reviewer,
                        text=request_text,
                        source_round=round_number,
                        current_head_sha=pr_metadata.head_sha,
                        clearances=evidence_clearances,
                        pre_clearance_items=prior_unresolved_items,
                        known_heads=known_pr_heads(native_history(runner, config, pr_number, pr_comments), pr_metadata.head_sha),
                    )
                    if consumed_item_number:
                        next_unresolved_item_number += 1
            unresolved_items, next_unresolved_item_number = screenshot_coverage.restore_requests(
                runner, config=config, pr=pr_number, head=pr_metadata.head_sha, items=unresolved_items, number=next_unresolved_item_number, clearances=evidence_clearances, comments=pr_comments)
            unresolved_items = drop_visual_items(unresolved_items, config)
            unresolved_items, post_merge_next = reviewer_requests(post_merge_run, accepted_review_carriers, items=unresolved_items, metadata=pr_metadata, round_number=round_number, board=tuple(agent_display_name(r) for r in configured_reviewers), next_number=next_unresolved_item_number)
            next_unresolved_item_number = max(next_unresolved_item_number, post_merge_next)
            unresolved_items = human_evidence.normalize(unresolved_items, round_number=round_number, head_sha=pr_metadata.head_sha)
            if round_evidence_clearances:
                evidence_revalidation_required = True
                log(
                    config,
                    f"Round {round_number}: exact-head evidence cleared at "
                    f"{pr_metadata.head_sha} by its requesting reviewer(s): "
                    + ", ".join(identity for identity, _head in round_evidence_clearances),
                )
            reviewer_owned_requirement_ids = reviewer_owned_ids(human_requirements, coder_requirements := project(human_requirements, classified_review_carriers, prior_unresolved_items))
            superseded_requirement_ids = superseded_ids(human_requirements, classified_review_carriers, prior_unresolved_items)
            if human_requirements and any(
                item.item_id == HUMAN_REQUIREMENTS_ACK_ITEM_ID
                for item in unresolved_items
            ):
                required_reviewer_names = {
                    agent_display_name(reviewer) for reviewer in configured_reviewers
                }
                acknowledged_reviewer_names = {
                    reviewer_name
                    for reviewer_name, review_output in approved_review_outputs
                    if human_requirements_resolved(review_output)
                }
                if not coder_requirements or required_reviewer_names <= acknowledged_reviewer_names:
                    unresolved_items = _clear_human_requirements_ack_item(unresolved_items)
            future_followup_items: dict[str, UnresolvedReviewItem] = {}
            for item in [
                *unresolved_items,
                *future_from_prior_items,
                *pending_future_items.values(),
            ]:
                if item.status == "future":
                    future_followup_items.setdefault(item.item_id, item)
            future_followups = [
                _approved_followup_from_unresolved_item(item)
                for item in future_followup_items.values()
            ]
            migration_validation = None
            if not round_failed_seats and any(
                _is_machine_obligation(item)
                and item.obligation_kind == "alembic-migration"
                for item in unresolved_items
            ):
                # A carried migration obligation must be re-probed by its own
                # authority before it can continue to the coder/finalization
                # partition. This is deliberately independent of reviewer
                # dispositions and permits a fresh successful validation to
                # clear the obligation on the current candidate head.
                sync_coder_pr_before_validation(config, runner, pr_number, pr_metadata)
                migration_validation = validate_pr_migration_topology(
                    runner,
                    config=config,
                    checkout=active_workdir(config),
                    pr_metadata=pr_metadata,
                )
                if migration_validation.ok:
                    unresolved_items = _clear_machine_obligations(
                        unresolved_items, kind="alembic-migration"
                    )
            observed_result, qualification_checkpoint, unresolved_items = reconcile_repair_checkpoint(
                runner, config=config, pr_number=pr_number, metadata=pr_metadata,
                contract=managed_ci if managed_ci_active(pr_metadata) else None,
                checkpoint=qualification_checkpoint, items=unresolved_items,
            )
            if observed_result is not None:
                qualification_checkpoint = dataclasses_replace(
                    qualification_checkpoint,
                    approval_digest=_qualification_digest(tuple(sorted({
                        *unchanged_head_approvals, *(name for name, _ in approved_review_outputs),
                    }))),
                    plan_digest=checkpoint_expected_plan_digest,
                    requirements_digest=checkpoint_expected_requirements_digest,
                    acquisition_digest=checkpoint_expected_acquisition_digest,
                    scheduler_digest=_qualification_digest(_scheduler_item_ledger_signature(unresolved_items)),
                )
                _persist_qualification_checkpoint(
                    runner, config=config, pr_number=pr_number, round_number=round_number,
                    head_sha=pr_metadata.head_sha, unresolved_items=unresolved_items,
                    checkpoint=qualification_checkpoint,
                    message="Managed repair settled by live later-attempt success: "
                            + historical_qualification_fields(observed_result),
                )
            item_partitions = _partition_unresolved_items(
                unresolved_items,
                current_head_sha=pr_metadata.head_sha,
            )
            reviewer_blockers = list(item_partitions["reviewer_blockers"])
            repair_required_machine_obligations = list(
                item_partitions["repair_required_machine_obligations"]
            )
            revalidation_candidates = list(item_partitions["revalidation_candidates"])
            finalization_blockers = list(item_partitions["finalization_blockers"])
            # Converted recovery capture can accompany ordinary coder blockers;
            # deferred native evidence remains a finalization barrier.
            recovery_capture_items = recovery_capture(
                runner, config, pr_number=pr_number, items=unresolved_items,
                head=pr_metadata.head_sha, plan=approved_plan_context,
            ) if round_number < allowed_rounds else ()
            must_fix_items = list(item_partitions["coder_blockers"]) + list(recovery_capture_items)
            carried_panel_ids = (
                set(carried_secondary_obligations(
                    pr_ledger_view(unresolved_items),
                    epoch_round=pr_primary_epoch_round,
                    primary=scheduler_contract.primary_reviewer,
                    eligible=pr_pre_epoch_panel_items,
                )) | set(closure_carried_items(pr_ledger_view(unresolved_items), pr_closure_item_ids,
                                               primary=scheduler_contract.primary_reviewer))
                if scheduler_capabilities.requires_primary else set()
            )
            if (
                carried_panel_ids
                and must_fix_items
                and not round_failed_seats
                and evidence_pass is None
                and all(item.item_id in carried_panel_ids for item in must_fix_items)
                and scheduler_decision is not None
                and scheduler_decision.phase == "primary"
                and scheduler_contract.primary_reviewer in {
                    *unchanged_head_approvals,
                    *(name for name, _output in approved_review_outputs),
                }
            ):
                # A board change restarted the primary phase (#1376) and the new
                # primary approved this head.  The only open items are carried
                # secondary obligations: their owners recheck them when the panel
                # reopens at this head, so no coder turn is dispatched.
                log(
                    config,
                    f"Round {round_number}: restarted primary approved; reopening the panel for "
                    f"carried obligation(s) {', '.join(sorted(carried_panel_ids))}; no coder dispatch",
                )
                if round_number == allowed_rounds:
                    raise AgentLoopError(
                        f"PR #{pr_number} carried panel obligation(s) "
                        f"{', '.join(sorted(carried_panel_ids))} still need their owners after the "
                        "restarted primary approved. No coder follow-up or merge was attempted."
                    )
                continue
            if round_failed_seats and pr_continuation_allowed and must_fix_items:
                log(config, f"Round {round_number}: continuing to the coder with failed seat(s) "
                    f"{', '.join(round_failed_seats)}; their carried items stay unchanged and they are invoked again next round")
                unavailable_reviewer_failures.clear()
                pr_force_reinvoke_seats = set(round_failed_seats)
                pr_round_spool.discard()
            elif pr_fatal_errors:
                raise next((e for _n, e in pr_fatal_errors if isinstance(e, QuotaResetExceededError)), pr_fatal_errors[0][1])
            if unavailable_reviewer_failures:
                # Decide at the point of detection (#1129): a required reviewer
                # that cannot be reached can never be satisfied by continuing.
                approved_reviewer_names = [
                    reviewer_name for reviewer_name, _review_output in approved_review_outputs
                ]
                unavailable_names = [
                    agent_display_name(reviewer) for reviewer in unavailable_reviewer_failures
                ]
                # A host/account outage affects every seat of that backend.
                # Model access, one seat's fallback exhaustion and shared agy
                # settings-lock contention (#1400) remain local to the seat.
                outage_backends = {
                    seat_backend(reviewer)
                    for reviewer, failure in unavailable_reviewer_failures.items()
                    if any(phrase in str(failure).lower() for phrase in (
                        "backend outage", "provider outage", "cli not found"
                    ))
                }
                if outage_backends:
                    unavailable_names = [
                        agent_display_name(reviewer) for reviewer in configured_reviewers
                        if reviewer in unavailable_reviewer_failures
                        or seat_backend(reviewer) in outage_backends
                    ]
                pr_surface = f"PR #{pr_number}"
                advisory_template: str | None = None
                advisory_round: int | None = None
                if selective_policy:
                    advisory_outcome, advisory_round, advisory_template = (
                        _unavailable_reviewer_amendment_advisory(
                            pr_number=pr_number,
                            contract=pr_effective_contract,
                            lineage=pr_contract_lineage,
                            removed=unavailable_names,
                            seat_local_failure=any(
                                seat_backend(reviewer) not in outage_backends
                                for reviewer in unavailable_reviewer_failures
                            ),
                            shared_outage_backends=frozenset(outage_backends),
                            seat_binding_config=config,
                            fetch_start_round=lambda: _pr_amendment_start_round(
                                get_observed_pr_review_context(runner, config=config, pr_number=pr_number),
                                configured_reviewers,
                                scheduler_capabilities,
                                runner=runner, config=config,
                            ),
                        )
                    )
                    remedy_route = {
                        "validated": "amendment",
                        "rejected": "rejected",
                    }.get(advisory_outcome, "amendment-lookup-failed")
                elif _managed_binding_protection_mode(managed_ci_handoff) == "strict":
                    remedy_route = "restore-only"
                else:
                    remedy_route = "flags"
                remedy_lines = _unavailable_reviewer_remedy(
                    route=remedy_route,
                    surface=pr_surface,
                    round_number=advisory_round,
                    in_evidence_pass=evidence_pass is not None,
                )
                ci_lines = incomplete_review_ci_lines(
                    config, round_number=round_number, head_sha=pr_metadata.head_sha, managed=managed_ci is not None,
                    read_checks=lambda: get_pr_checks(runner, config=config, metadata=pr_metadata),
                )
                post_pr_comment(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    body=_format_incomplete_pr_review_comment(
                        pr_number=pr_number,
                        unavailable_reviewers=unavailable_reviewer_failures,
                        approved_reviewer_names=approved_reviewer_names,
                        detection_round=round_number,
                        blocking_reviewer_names=round_blocking_reviewer_names,
                        open_must_fix_count=len(must_fix_items),
                        remedy_lines=remedy_lines,
                        ci_lines=ci_lines,
                    ),
                )
                categories = "; ".join(
                    f"{agent_display_name(reviewer)}: {failure.failure_category or 'unknown'}"
                    for reviewer, failure in unavailable_reviewer_failures.items()
                )
                healthy = ", ".join(approved_reviewer_names) or "(none)"
                blockers = ", ".join(round_blocking_reviewer_names) or "(none)"
                raise AgentLoopError(
                    f"PR #{pr_number} review incomplete: missing required input from "
                    f"{', '.join(unavailable_names)} ({categories}). Detected in round "
                    f"{round_number}. Healthy reviewers approved: {healthy}. Blocking reviewers "
                    f"this round: {blockers}. Open must-fix items (including carried): "
                    f"{len(must_fix_items)}. After detection in round {round_number}, no coder "
                    "follow-up, CI wait, qualification, or merge was started.\n"
                    + "\n".join((*ci_lines, *remedy_lines))
                    + (
                        "\n\nSigned amendment template (replace the rationale placeholder):\n\n"
                        + advisory_template
                        if advisory_template
                        else ""
                    )
                )
            if evidence_pass is not None:
                # Every evidence-response or refresh pass ends with exactly one
                # terminal record at this round and head (#1068).
                pass_head = str(pr_metadata.head_sha)
                if must_fix_items:
                    unresolved_items = _publish_evidence_release(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        round_number=round_number,
                        head_sha=pass_head,
                        items=unresolved_items,
                        reason="findings",
                        surfaced_requirement_ids=surfaced_reviewer_requirement_ids,
                        allowed_rounds=allowed_rounds,
                        watch_failure_extension_used=watch_failure_extension_used,
                        watch_head_extension_used=watch_head_extension_used,
                        clearances=evidence_clearances,
                        signed_evidence_references=current_signed_references(),
                    )
                    log(
                        config,
                        f"Round {round_number}: evidence {evidence_pass} pass at {pass_head} "
                        "raised findings; the freeze is released and the coder repairs them",
                    )
                elif not _pending_evidence_obligations(unresolved_items):
                    unresolved_items = _publish_evidence_release(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        round_number=round_number,
                        head_sha=pass_head,
                        items=unresolved_items,
                        reason=("evidence-cleared" if round_evidence_clearances else "refresh-clean"),
                        surfaced_requirement_ids=surfaced_reviewer_requirement_ids,
                        allowed_rounds=allowed_rounds,
                        watch_failure_extension_used=watch_failure_extension_used,
                        watch_head_extension_used=watch_head_extension_used,
                        clearances=evidence_clearances,
                        signed_evidence_references=current_signed_references(),
                    )
                    evidence_revalidation_required = True
                elif evidence_response_head is not None:
                    # Evidence kept at the frozen head: no CI wait or
                    # qualification; revalidate and re-persist the freeze.
                    recheck_pending_child_plan_supersession()
                    gate_outcome = evidence_freeze_gate(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        round_number=round_number,
                        head_sha=pr_metadata.head_sha,
                        items=unresolved_items,
                        surfaced_requirement_ids=surfaced_reviewer_requirement_ids,
                        collect_requirement_ids=collect_live_requirement_ids,
                        allowed_rounds=allowed_rounds,
                        watch_failure_extension_used=watch_failure_extension_used,
                        watch_head_extension_used=watch_head_extension_used,
                        clearances=evidence_clearances,
                        signed_evidence_references=current_signed_references(),
                        approved_plan_context=approved_plan_context,
                        in_process_audits=conversion_audits_state,
                    )
                    assert gate_outcome.context is not None
                    if gate_outcome.action == "head_changed":
                        stage_evidence_head_change(gate_outcome.context)
                        continue
                    if gate_outcome.action == "refresh":
                        stage_same_head_evidence_pass(
                            gate_outcome.context, current_round=round_number
                        )
                        continue
                    if gate_outcome.action != 'coverage_satisfied':
                        raise AgentLoopError(
                            f"PR #{pr_number} evidence gate proceeded while evidence is pending; "
                            "no approval or merge was attempted."
                        )
                    evidence_revalidation_required = True
                else:
                    # A pre-freeze refresh pass with the evidence still
                    # deferred also ends with one terminal record, so a clean
                    # stop for pending checks afterwards keeps the pass (its
                    # reviews, requests and refreshed signed baseline) instead
                    # of leaving it as an interrupted transcript.
                    unresolved_items = _publish_evidence_release(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        round_number=round_number,
                        head_sha=pass_head,
                        items=unresolved_items,
                        reason="refresh-clean",
                        surfaced_requirement_ids=surfaced_reviewer_requirement_ids,
                        allowed_rounds=allowed_rounds,
                        watch_failure_extension_used=watch_failure_extension_used,
                        watch_head_extension_used=watch_head_extension_used,
                        clearances=evidence_clearances,
                        signed_evidence_references=current_signed_references(),
                    )
                    evidence_revalidation_required = True

            if must_fix_items:
                # Released disputes (#2025) skip this stop; the notice is best-effort.
                stop_for_held_disputes(
                    must_fix_items, prior_items=prior_unresolved_items, release=dispute_release,
                    post_notice=lambda body: post_pr_comment(runner, config=config, pr_number=pr_number, body=body),
                    log_failure=lambda message: log(config, f"Round {round_number}: {message}"),
                )

            pr_checks: PullRequestChecks | None = None
            if not must_fix_items:
                # Acknowledgement scope (#2083) is the projected set: under freeze it
                # excludes agreed human-only/evidence-only sources, so an approval
                # (including one normalized from an evidence-only block) without the
                # marker mints nothing when only those remain; the clearing check
                # above already dropped any carried item. Advisory/off keep the
                # whole signed set because classification is discarded there.
                if coder_requirements:
                    # No repair backend reformats the acknowledgement (#2066) and the
                    # reviewer's one same-turn question (#2281) is spent: the missing
                    # marker is re-injected as a blocking item.
                    still_missing = [
                        reviewer_name
                        for reviewer_name, review_output in approved_review_outputs
                        if not human_requirements_resolved(review_output)
                    ]
                    for reviewer_name in still_missing:
                        log(
                            config,
                            f"Round {round_number}: {reviewer_name} approved without "
                            "HUMAN_REQUIREMENTS_RESOLVED",
                        )
                    if still_missing:
                        log(
                            config,
                            f"Round {round_number}: reviewer(s) {', '.join(still_missing)} "
                            "approved without acknowledging signed human requirements; "
                            "re-injecting as blocking item",
                        )
                        unresolved_items = _record_failed_acknowledgement(
                            runner, config=config, pr_number=pr_number,
                            items=unresolved_items, source_round=round_number,
                            missing_reviewers=still_missing, subject=current_pr_subject,
                            bound_metadata=bound_pr_metadata, post_comment=post_pr_comment,
                        )
                        must_fix_items = [
                            item for item in unresolved_items if item.status in {"blocking", "same-pr"}
                        ]
                if not must_fix_items and selective_policy:
                    fresh_context, fresh_requirement_ids, fresh_plan_context, config = _fresh_pr_qualification_snapshot(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        issue_context=issue_context,
                        parent_issue_context=parent_issue_context,
                        approved_plan_context=approved_plan_context,
                        scheduler_contract=scheduler_contract if selective_policy else None,
                        allow_plan_handoff_change=True,
                        planning_child_binding=planning_child_binding,
                        managed_protection_mode=_managed_binding_protection_mode(managed_ci_handoff),
                        managed_retired_plan_hashes=_managed_binding_retired_plan_hashes(managed_ci_handoff),
                        plan_binding_reviewers=operator_reviewers,
                        board_check=pr_qualification_board_check,
                    )
                    if review_inputs_changed(pr_metadata.head_sha, fresh_context):
                        unresolved_items, qualification_checkpoint = checkpoint_restart(
                            runner, config=config, pr_number=pr_number, round_number=round_number,
                            previous_head=pr_metadata.head_sha, context=fresh_context,
                            items=unresolved_items, checkpoint=qualification_checkpoint,
                            managed_contract=managed_ci, allowed_rounds=allowed_rounds,
                            watch_failure_extension_used=watch_failure_extension_used,
                            watch_head_extension_used=watch_head_extension_used,
                            phase="during reviewer reconciliation",
                        )
                        prefetched_pr_context = fresh_context
                        final_sweep_pending = False
                        continue
                    plan_identity_changed = fresh_plan_context != approved_plan_context
                    if plan_identity_changed:
                        approved_plan_context = fresh_plan_context
                        log(
                            config,
                            f"Round {round_number}: approved-plan/handoff identity changed; "
                            "invalidating prior approvals for a fresh final sweep",
                        )
                    if plan_identity_changed or set(fresh_requirement_ids) != {
                        requirement.requirement_id for requirement in human_requirements
                    }:
                        # Signed input that reaches a PR carrying exact-head evidence is
                        # answered at the same head inside this round (#1068).
                        if not plan_identity_changed and (
                            evidence_revalidation_required
                            or _pending_evidence_obligations(unresolved_items)
                        ):
                            stage_same_head_evidence_pass(fresh_context, current_round=round_number)
                            continue
                        log(
                            config,
                            f"Round {round_number}: signed human-requirement identity changed; "
                            "invalidating prior approvals for a fresh final sweep",
                        )
                        final_sweep_pending = True
                        prefetched_pr_context = fresh_context
                        continue
                    qualifying_names = set(unchanged_head_approvals)
                    qualifying_names.update(
                        reviewer_name for reviewer_name, _output in approved_review_outputs
                    )
                    missing_names = [
                        agent_display_name(reviewer)
                        for reviewer in configured_reviewers
                        if agent_display_name(reviewer) not in qualifying_names
                    ]
                    if missing_names:
                        final_sweep_pending = True
                        log(
                            config,
                            f"Round {round_number}: exact-head gate requires final sweep for "
                            f"{', '.join(missing_names)}; no coder dispatch",
                        )
                        if round_number == allowed_rounds:
                            raise AgentLoopError(
                                f"PR #{pr_number} exact-head final sweep is missing reviewer approval "
                                f"from {', '.join(missing_names)}. No coder follow-up or merge was attempted."
                            )
                        continue

                for obligation_kind in {
                    item.obligation_kind
                    for item in revalidation_candidates
                    if item.obligation_kind is not None
                }:
                    unresolved_items = _set_machine_obligation_lifecycle(
                        unresolved_items,
                        kind=obligation_kind,
                        lifecycle="qualification_ready",
                    )
                sync_coder_pr_before_validation(config, runner, pr_number, pr_metadata)
                if migration_validation is None:
                    migration_validation = validate_pr_migration_topology(
                        runner,
                        config=config,
                        checkout=active_workdir(config),
                        pr_metadata=pr_metadata,
                    )
                if not migration_validation.ok:
                    log(config, f"Round {round_number}: Alembic migration validation blocked approval")
                    had_migration_obligation = any(
                        _is_machine_obligation(item)
                        and item.obligation_kind == "alembic-migration"
                        for item in unresolved_items
                    )
                    unresolved_items = _upsert_machine_obligation(
                        unresolved_items,
                        item_number=next_unresolved_item_number,
                        kind="alembic-migration",
                        source_round=round_number,
                        text=(
                            "Alembic migration validation failed: "
                            + (migration_validation.message or "Migration validation failed.")
                        ),
                        failed_head_sha=pr_metadata.head_sha,
                    )
                    if not had_migration_obligation:
                        next_unresolved_item_number += 1
                else:
                    unresolved_items = _clear_machine_obligations(
                        unresolved_items, kind="alembic-migration"
                    )
                must_fix_items = list(
                    _partition_unresolved_items(
                        unresolved_items,
                        current_head_sha=pr_metadata.head_sha,
                    )["coder_blockers"]
                )

                # Re-evaluate mergeability before CI checks / merge (#606): reviews
                # can take a while, so the branch may have gone conflicted since
                # the round-start probe. A confirmed conflict here skips the checks
                # fetch entirely and blocks the merge branch below via must_fix_items.
                merge_gate_mergeability = get_pr_mergeability(runner, config=config, pr_number=pr_number)
                latest_mergeability = merge_gate_mergeability
                unresolved_items = _reconcile_merge_conflict_item(
                    unresolved_items,
                    mergeability=merge_gate_mergeability,
                    source_round=round_number,
                    current_head_sha=pr_metadata.head_sha,
                )
                must_fix_items = list(
                    _partition_unresolved_items(
                        unresolved_items,
                        current_head_sha=pr_metadata.head_sha,
                    )["coder_blockers"]
                )
                finalization_observations: dict[str, str] = {}
                merge_gate_conflict_pending = any(
                    item.item_id == MERGE_CONFLICT_ITEM_ID for item in unresolved_items
                )
                if merge_gate_conflict_pending:
                    log(
                        config,
                        f"Round {round_number}: PR #{pr_number} became conflicted with "
                        f"{merge_gate_mergeability.base_branch or config.base or 'the base branch'} "
                        "before merge; skipping CI checks and merge this round",
                    )
                    pr_checks = None
                else:
                    pr_checks = get_pr_checks(runner, config=config, metadata=pr_metadata)
                    if managed_ci_active(pr_metadata):
                        pr_checks = intermediate_managed_checks(pr_checks)
                if pr_checks is not None and not must_fix_items and is_wholly_infrastructure_blocked(pr_checks):
                    # Every remaining blocking/pending signal is external GitHub
                    # Actions infrastructure (a queued check that never started a
                    # job, or one cancelled before execution because a hosted
                    # runner was unavailable): stop cleanly and resumably instead
                    # of a synthetic blocking item, a coder round, or a merge.
                    stall = CiInfrastructureStall(checks=pr_checks.infrastructure_stalls)
                    stall_final = final_context_state_line(pr_checks)
                    _publish_approved_followups(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        head_sha=pr_metadata.head_sha,
                        pr_comments=pr_comments,
                        followups=future_followups,
                        source_context=followup_source_context,
                        usage_context=usage_context,
                    )
                    post_pr_comment(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        body=_format_ci_infrastructure_comment(pr_number, stall, final_line=stall_final),
                    )
                    post_pr_comment(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        body=_append_evidence_barrier_note(
                            _ci_infrastructure_stop_message(pr_number, stall, [], final_line=stall_final),
                            unresolved_items,
                        ),
                    )
                    log(
                        config,
                        f"Round {round_number}: reviewers approved PR #{pr_number}; GitHub checks "
                        "are wholly blocked by external CI infrastructure; stopping without a "
                        "coder follow-up round or merge",
                    )
                    print(
                        f"PR #{pr_number} was approved by {format_agent_list(configured_reviewers)}, "
                        "but external GitHub Actions infrastructure is blocking CI "
                        f"({'; '.join(_ci_infrastructure_details(stall))}). No code change is "
                        "required and no merge was attempted; rerun the same command once GitHub "
                        "Actions runners recover."
                        + (f" {stall_final}." if stall_final else "")
                    )
                    return 0
                if not must_fix_items and ordinary_recovery_selected and not managed_ci_active(pr_metadata):
                    if ordinary_recovery is None:
                        raise AgentLoopError(
                            f"PR #{pr_number} was released to ordinary CI, but recovery provenance "
                            "could not be correlated; no merge attempted."
                        )
                    # A signed child-plan supersession stops the run before any freeze
                    # can ask a human for evidence under a plan authorized for replacement.
                    recheck_pending_child_plan_supersession()
                    # Exact-head evidence gate (#1068): the last reads before any
                    # finalization side effect; publishes the single freeze when evidence
                    # is pending, and otherwise revalidates head and signed input.
                    if evidence_revalidation_required or human_evidence.gate_needed(unresolved_items):
                        gate_outcome = evidence_freeze_gate(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            round_number=round_number,
                            head_sha=pr_metadata.head_sha,
                            items=unresolved_items,
                            surfaced_requirement_ids=evidence_surfaced_baseline,
                            collect_requirement_ids=collect_live_requirement_ids,
                            allowed_rounds=allowed_rounds,
                            watch_failure_extension_used=watch_failure_extension_used,
                            watch_head_extension_used=watch_head_extension_used,
                            clearances=evidence_clearances,
                            signed_evidence_references=current_signed_references(),
                            approved_plan_context=approved_plan_context,
                            in_process_audits=conversion_audits_state,
                        )
                        assert gate_outcome.context is not None
                        if gate_outcome.action == "head_changed":
                            stage_evidence_head_change(gate_outcome.context)
                            continue
                        if gate_outcome.action == "refresh":
                            stage_same_head_evidence_pass(gate_outcome.context, current_round=round_number)
                            continue
                    merged = _finalize_ordinary_recovery_checked(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        round_number=round_number,
                        items=unresolved_items,
                        current_head_sha=pr_metadata.head_sha,
                        capability=ordinary_recovery,
                        hold=lambda: human_evidence.hold(runner, head_sha=pr_metadata.head_sha, round_number=round_number, merging=True, draft=True),
                    )
                    if merged:
                        print(f"PR #{pr_number} merged after deliberate ordinary recovery.")
                        unresolved_items = _clear_machine_obligations(unresolved_items, kind="github-pr-checks")
                        _record_staged_parent_completion_after_merge(
                            runner, config=config, issue_context=issue_context,
                            pr_number=pr_number,
                        )
                        complete_merge(runner, config, pr_number)
                    return 0
                ordinary_watch_active = (
                    (config.auto_merge or config.watch_pending_ci)
                    and not managed_ci_active(pr_metadata)
                )
                # A failure already visible in the approval snapshot is
                # classified before any coder routing (#1477): only a
                # plumbing-only (or plumbing-awaiting-tests) failure on a
                # complete board leaves the existing coder path.
                snapshot_plumbing_class: WatchFailureClass | None = (
                    classify_watch_failure(pr_checks, plumbing_check_names(config))
                    if (
                        pr_checks is not None
                        and not must_fix_items
                        and pr_checks.state == "failing"
                        and not managed_ci_active(pr_metadata)
                    )
                    else None
                )
                if snapshot_plumbing_class not in {"plumbing-only", "plumbing-awaiting-tests"}:
                    snapshot_plumbing_class = None

                def stop_on_ordinary_plumbing(
                    reason: str,
                    *,
                    run_urls: Sequence[str],
                    checks_board,
                    failed=(),
                    stuck=(),
                    watch_hint: bool = False,
                ) -> int:
                    _publish_approved_followups(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        head_sha=pr_metadata.head_sha,
                        pr_comments=pr_comments,
                        followups=future_followups,
                        source_context=followup_source_context,
                        usage_context=usage_context,
                    )
                    return _stop_on_ci_plumbing_failure(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        round_number=round_number,
                        reason=reason,
                        run_urls=tuple(url for url in run_urls if url),
                        plumbing=_plumbing_observation_lines(failed, stuck),
                        final_line=final_context_state_line(checks_board, stuck=stuck),
                        watch_hint=watch_hint,
                    )

                if (
                    not must_fix_items
                    and ordinary_watch_active
                    # A non-plumbing failure already visible in the approval
                    # snapshot is existing actionable reviewer feedback;
                    # preserve the normal coder-routing path. The watcher
                    # handles failures discovered by a fresh poll after an
                    # otherwise clean approval snapshot.
                    and (
                        pr_checks is None
                        or pr_checks.state != "failing"
                        or snapshot_plumbing_class is not None
                    )
                ):
                    unresolved_items = _set_machine_obligation_lifecycle(
                        unresolved_items,
                        kind="github-pr-checks",
                        lifecycle="qualifying",
                    )
                    qualification_checkpoint = _machine_obligation_checkpoint(
                        unresolved_items,
                        previous_checkpoint=qualification_checkpoint, managed_contract=managed_ci,
                        current_head_sha=pr_metadata.head_sha,
                        base_branch=pr_metadata.base_branch or config.base,
                        allowed_rounds=allowed_rounds,
                        watch_failure_extension_used=watch_failure_extension_used,
                        watch_head_extension_used=watch_head_extension_used,
                        approval_digest=_qualification_digest(
                            tuple(sorted({
                                *unchanged_head_approvals,
                                *(name for name, _output in approved_review_outputs),
                            }))
                        ),
                        plan_digest=(
                            approved_plan_context.plan_hash
                            if approved_plan_context is not None else None
                        ),
                        requirements_digest=_qualification_digest(
                            tuple(requirement.requirement_id for requirement in human_requirements)
                        ),
                        acquisition_digest=_qualification_digest(reviewer_acquisition_contract),
                        scheduler_digest=_qualification_digest(
                            _scheduler_item_ledger_signature(unresolved_items)
                        ),
                        qualification_attempt_id=(
                            f"github-checks:{pr_metadata.head_sha}"
                            if pr_metadata.head_sha else None
                        ),
                    )
                    if qualification_checkpoint is not None:
                        post_pr_comment(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            body=_attach_round_metadata(
                                f"PR #{pr_number} qualification checkpoint: full-board checks are being watched.",
                                bound_pr_metadata(
                                    flow="pr",
                                    role="summary",
                                    agent="Orchestrator",
                                    round_number=round_number,
                                    subject=pr_metadata.head_sha,
                                    prior_items=tuple(unresolved_items),
                                    phase="qualification-checkpoint",
                                    qualification_checkpoint=qualification_checkpoint,
                                    **_architecture_metadata_fields(config),
                                ),
                            ),
                        )
                    if watch_attempts_remaining is None:
                        watch_attempts_remaining = max(
                            1,
                            config.ci_timeout_seconds // config.ci_poll_interval_seconds,
                        )
                    watch_deadline = time.monotonic() + watch_seconds_remaining
                    assert watch_attempts_remaining is not None
                    if watch_attempts_remaining <= 0:
                        return _stop_after_ci_watch_timeout(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            round_number=round_number,
                            head_sha=pr_metadata.head_sha,
                            pr_comments=pr_comments,
                            followups=future_followups,
                            source_context=followup_source_context,
                            usage_context=usage_context,
                            checks_board=pr_checks,
                            details=[
                                "The shared CI watch budget was exhausted by earlier watcher rounds; "
                                "no fresh CI poll was performed."
                            ],
                            reason="budget_exhausted",
                        )
                    watching_message = (
                        f"Reviewers approved PR #{pr_number}; watching GitHub checks "
                        "in the foreground. "
                        "No coder or reviewer agents will run while checks remain pending."
                    )
                    log(config, f"Round {round_number}: {watching_message}")
                    post_pr_comment(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        body=watching_message + "\n\n-- coding-review-agent-loop",
                    )
                    pending_rerun: tuple = (
                        tuple(pr_checks.failing)
                        if pr_checks is not None and snapshot_plumbing_class == "plumbing-only"
                        else ()
                    )
                    # Snapshot evidence may predate an earlier rerun of this head;
                    # watcher outcomes are already filtered for stale evidence.
                    rerun_from_snapshot = bool(pending_rerun)
                    rerun_board = pr_checks
                    plumbing_stop: int | None = None
                    while True:
                        if pending_rerun and not config.dry_run:
                            head_key = pr_metadata.head_sha or ""
                            decision = _plumbing_rerun_decision(
                                pending_rerun,
                                plumbing_reruns.get(head_key),
                                filter_stale=rerun_from_snapshot,
                                budget_left=(
                                    watch_attempts_remaining > 0
                                    and time.monotonic() < watch_deadline
                                ),
                            )
                            pending_failed = tuple(
                                c for c in pending_rerun if c.kind == "check_run" or c.status != "pending"
                            )
                            pending_stuck = tuple(
                                c for c in pending_rerun if c.kind == "status_context" and c.status == "pending"
                            )
                            prior = plumbing_reruns.get(head_key)
                            if decision == "infra_stop":
                                plumbing_stop = stop_on_ordinary_plumbing(
                                    "Plumbing failed again after the single automatic rerun"
                                    + (f" of {prior.run_url}." if prior is not None and prior.run_url else "."),
                                    run_urls=observation_run_urls(pending_rerun)
                                    or ((prior.run_url,) if prior is not None and prior.run_url else ()),
                                    checks_board=rerun_board,
                                    failed=pending_failed,
                                    stuck=pending_stuck,
                                )
                                break
                            rerun = None
                            if decision == "rerun":
                                rerun = rerun_ordinary_failed_jobs(
                                    runner, config, pending_rerun, pr_metadata.head_sha,
                                    plumbing_names=plumbing_check_names(config),
                                    deadline=watch_deadline,
                                )
                                if rerun.status == "expired":
                                    decision = "budget_exhausted"
                            if decision == "budget_exhausted":
                                # Never issue a rerun nothing will observe.
                                exhausted_details = [
                                    "Plumbing-only CI failure found, but the shared CI watch budget "
                                    "was exhausted before the single automatic rerun could be issued "
                                    "and observed; no rerun was issued and no coder round was started.",
                                    *_plumbing_observation_lines(pending_failed, pending_stuck),
                                    *(f"Run: {url}" for url in observation_run_urls(pending_rerun)),
                                ]
                                plumbing_stop = _stop_after_ci_watch_timeout(
                                    runner,
                                    config=config,
                                    pr_number=pr_number,
                                    round_number=round_number,
                                    head_sha=pr_metadata.head_sha,
                                    pr_comments=pr_comments,
                                    followups=future_followups,
                                    source_context=followup_source_context,
                                    usage_context=usage_context,
                                    checks_board=rerun_board,
                                    stuck_checks=pending_stuck,
                                    details=exhausted_details,
                                    reason="timeout",
                                )
                                break
                            if decision == "rerun":
                                assert rerun is not None
                                rerun_state = rerun.state(head_key)
                                if rerun_state is None:
                                    plumbing_stop = stop_on_ordinary_plumbing(
                                        f"The single automatic rerun of the failed plumbing jobs could "
                                        f"not be performed: {rerun.reason}.",
                                        run_urls=(rerun.run_url,) if rerun.run_url else observation_run_urls(pending_rerun),
                                        checks_board=rerun_board,
                                        failed=pending_failed,
                                        stuck=pending_stuck,
                                    )
                                    break
                                plumbing_reruns[rerun_state.head_sha] = rerun_state
                                rerun_message = (
                                    f"PR #{pr_number}: plumbing-only CI failure in "
                                    f"{', '.join(check.name for check in pending_rerun)}; re-ran the "
                                    f"failed jobs of {rerun_state.run_url or f'run {rerun_state.run_id}'} "
                                    "once; no coder round. The watch continues under the same budget."
                                )
                                log(config, f"Round {round_number}: {rerun_message}")
                                post_pr_comment(
                                    runner,
                                    config=config,
                                    pr_number=pr_number,
                                    body=rerun_message + "\n\n-- coding-review-agent-loop",
                                )
                        pending_rerun = ()
                        if watch_attempts_remaining <= 0:
                            budget_details = [
                                "The shared CI watch budget was exhausted before the "
                                "plumbing rerun could be observed."
                            ]
                            plumbing_stop = _stop_after_ci_watch_timeout(
                                runner,
                                config=config,
                                pr_number=pr_number,
                                round_number=round_number,
                                head_sha=pr_metadata.head_sha,
                                pr_comments=pr_comments,
                                followups=future_followups,
                                source_context=followup_source_context,
                                usage_context=usage_context,
                                checks_board=rerun_board,
                                details=budget_details,
                                reason="budget_exhausted",
                            )
                            break
                        watch_outcome = watch_pr_checks(
                            runner,
                            config,
                            pr_number,
                            metadata=pr_metadata,
                            deadline=watch_deadline,
                            attempts=watch_attempts_remaining,
                            plumbing_names=plumbing_check_names(config),
                            rerun_state=plumbing_reruns.get(pr_metadata.head_sha or ""),
                        )
                        watch_attempts_remaining -= watch_outcome.attempts_used
                        if watch_outcome.status != "plumbing_failure":
                            break
                        route = _route_post_approval_ci_failure(
                            watch_outcome.classification,
                            rerun_used=(pr_metadata.head_sha or "") in plumbing_reruns,
                        )
                        if route == "rerun_and_watch":
                            pending_rerun = (*watch_outcome.failed_checks, *watch_outcome.stuck_checks)
                            rerun_from_snapshot = False
                            rerun_board = watch_outcome.pr_checks
                            continue
                        prior = plumbing_reruns.get(pr_metadata.head_sha or "")
                        plumbing_stop = stop_on_ordinary_plumbing(
                            (
                                "A required status stayed pending after its producing run "
                                "completed, and that run has no failed job to re-run."
                                if watch_outcome.classification == "stuck-infrastructure"
                                else "Plumbing failed again after the single automatic rerun"
                                + (f" of {prior.run_url}." if prior is not None and prior.run_url else ".")
                            ),
                            run_urls=watch_outcome.run_urls
                            or ((prior.run_url,) if prior is not None and prior.run_url else ()),
                            checks_board=watch_outcome.pr_checks,
                            failed=watch_outcome.failed_checks,
                            stuck=watch_outcome.stuck_checks,
                        )
                        break
                    # Coder and reviewer time until the next watch is not charged (#2286).
                    watch_seconds_remaining = watch_deadline - time.monotonic()
                    if plumbing_stop is not None:
                        return plumbing_stop
                    if watch_outcome.status == "dry_run":
                        print(f"PR #{pr_number} approval found; dry-run preview did not perform live CI watching.")
                        return 0
                    if watch_outcome.status == "passed":
                        _publish_approved_followups(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            head_sha=pr_metadata.head_sha,
                            pr_comments=pr_comments,
                            followups=future_followups,
                            source_context=followup_source_context,
                            usage_context=usage_context,
                        )
                        run_optional_tests(runner, config)
                        if selective_policy:
                            fresh_context, fresh_requirement_ids, fresh_plan_context, config = _fresh_pr_qualification_snapshot(
                                runner,
                                config=config,
                                pr_number=pr_number,
                                issue_context=issue_context,
                                parent_issue_context=parent_issue_context,
                                approved_plan_context=approved_plan_context,
                                scheduler_contract=scheduler_contract if selective_policy else None,
                                allow_plan_handoff_change=True,
                                planning_child_binding=planning_child_binding,
                                managed_protection_mode=_managed_binding_protection_mode(managed_ci_handoff),
                                managed_retired_plan_hashes=_managed_binding_retired_plan_hashes(managed_ci_handoff),
                                plan_binding_reviewers=operator_reviewers,
                                board_check=pr_qualification_board_check,
                            )
                            if review_inputs_changed(pr_metadata.head_sha, fresh_context):
                                unresolved_items, qualification_checkpoint = checkpoint_restart(
                                    runner, config=config, pr_number=pr_number, round_number=round_number,
                                    previous_head=pr_metadata.head_sha, context=fresh_context,
                                    items=unresolved_items, checkpoint=qualification_checkpoint,
                                    managed_contract=managed_ci, allowed_rounds=allowed_rounds,
                                    watch_failure_extension_used=watch_failure_extension_used,
                                    watch_head_extension_used=watch_head_extension_used,
                                    phase="during qualification",
                                )
                                prefetched_pr_context = fresh_context
                                final_sweep_pending = False
                                continue
                            plan_identity_changed = fresh_plan_context != approved_plan_context
                            if plan_identity_changed:
                                approved_plan_context = fresh_plan_context
                            if plan_identity_changed or set(fresh_requirement_ids) != {
                                requirement.requirement_id for requirement in human_requirements
                            }:
                                # Signed input that reaches a PR carrying exact-head evidence is
                                # answered at the same head inside this round (#1068).
                                if not plan_identity_changed and (
                                    evidence_revalidation_required
                                    or _pending_evidence_obligations(unresolved_items)
                                ):
                                    stage_same_head_evidence_pass(fresh_context, current_round=round_number)
                                    continue
                                final_sweep_pending = True
                                prefetched_pr_context = fresh_context
                                continue
                        if watch_outcome.head_sha != pr_metadata.head_sha:
                            raise AgentLoopError(
                                f"PR #{pr_number} full-board CI passed for a stale head; no merge attempted."
                            )
                        # The watcher status is only an aggregate. Apply the same
                        # source-specific proof predicate used by the review-only
                        # snapshot path before clearing or merging.
                        if not _ordinary_checks_snapshot_is_authoritative(
                            watch_outcome.pr_checks,
                            watch_outcome.mergeability,
                            head_sha=watch_outcome.head_sha,
                        ):
                            details = (
                                _pr_check_details(watch_outcome.pr_checks)
                                if watch_outcome.pr_checks is not None
                                else ["No authoritative current-head check snapshot was available."]
                            )
                            return _stop_after_ci_watch_timeout(
                                runner,
                                config=config,
                                pr_number=pr_number,
                                round_number=round_number,
                                head_sha=pr_metadata.head_sha,
                                pr_comments=pr_comments,
                                followups=future_followups,
                                source_context=followup_source_context,
                                usage_context=usage_context,
                                checks_board=watch_outcome.pr_checks,
                                details=details,
                                reason="non_authoritative",
                            )
                        unresolved_items = _clear_machine_obligations(
                            unresolved_items, kind="github-pr-checks"
                        )
                        # A signed child-plan supersession stops the run before any freeze
                        # can ask a human for evidence under a plan authorized for replacement.
                        recheck_pending_child_plan_supersession()
                        # Exact-head evidence gate (#1068): the last reads before any
                        # finalization side effect; publishes the single freeze when evidence
                        # is pending, and otherwise revalidates head and signed input.
                        if evidence_revalidation_required or human_evidence.gate_needed(unresolved_items):
                            gate_outcome = evidence_freeze_gate(
                                runner,
                                config=config,
                                pr_number=pr_number,
                                round_number=round_number,
                                head_sha=pr_metadata.head_sha,
                                items=unresolved_items,
                                surfaced_requirement_ids=evidence_surfaced_baseline,
                                collect_requirement_ids=collect_live_requirement_ids,
                                allowed_rounds=allowed_rounds,
                                watch_failure_extension_used=watch_failure_extension_used,
                                watch_head_extension_used=watch_head_extension_used,
                                clearances=evidence_clearances,
                                signed_evidence_references=current_signed_references(),
                                approved_plan_context=approved_plan_context,
                                in_process_audits=conversion_audits_state,
                            )
                            assert gate_outcome.context is not None
                            if gate_outcome.action == "head_changed":
                                stage_evidence_head_change(gate_outcome.context)
                                continue
                            if gate_outcome.action == "refresh":
                                stage_same_head_evidence_pass(gate_outcome.context, current_round=round_number)
                                continue
                        _ensure_finalization_ready(
                            pr_number=pr_number,
                            round_number=round_number,
                            items=unresolved_items,
                            current_head_sha=pr_metadata.head_sha,
                            sub_item_stall_rounds=config.no_progress_rounds,
                            config=config,
                        )
                        if human_evidence.hold(runner, head_sha=pr_metadata.head_sha, round_number=round_number, merging=config.auto_merge):
                            return 0
                        if config.auto_merge:
                            if not watch_outcome.head_sha:
                                raise AgentLoopError(
                                    f"PR #{pr_number} full-board CI passed without a current-head "
                                    "proof; no merge attempted."
                                )
                            _merge_with_exact_head_proof(
                                runner,
                                config=config,
                                pr_number=pr_number,
                                proof=ExactHeadCiProof(
                                    head_sha=watch_outcome.head_sha,
                                    source="full-board",
                                ),
                            )
                            merged_final = final_context_state_line(watch_outcome.pr_checks)
                            print(
                                f"PR #{pr_number} merged after CI watch completed."
                                + (f" {merged_final}." if merged_final else "")
                                + announce_reduced_board_completion()
                            )
                            _record_staged_parent_completion_after_merge(
                                runner, config=config, issue_context=issue_context,
                                pr_number=pr_number,
                            )
                            complete_merge(runner, config, pr_number)
                        else:
                            manual_pending(post_merge_run)
                            final_line = final_context_state_line(watch_outcome.pr_checks)
                            draft_notice = approved_stop_draft_notice(runner, config=config, pr_number=pr_number, unresolved_items=unresolved_items, human_evidence=human_evidence, head_sha=pr_metadata.head_sha)
                            print(ci_watch_passed_summary(
                                pr_number, draft_notice=draft_notice,
                                details=(f" {final_line}." if final_line else "") + announce_reduced_board_completion(),
                            ))
                        return 0
                    if watch_outcome.status == "not_started":
                        command = render_managed_ci_resume_command(
                            config, pr_number=pr_number, managed_ci=False,
                        )
                        log(
                            config,
                            f"Round {round_number}: PR #{pr_number} has no materialized CI board within "
                            "the startup window; no merge attempted",
                        )
                        print(
                            f"PR #{pr_number} has no materialized current-head CI board. No merge was "
                            f"attempted; resume with `{command}`."
                        )
                        if config.auto_merge:
                            raise AgentLoopError(
                                f"PR #{pr_number} full-board CI did not start within the bounded "
                                "startup window; no merge attempted."
                            )
                        return 0
                    if watch_outcome.status == "infrastructure_stall":
                        _publish_approved_followups(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            head_sha=pr_metadata.head_sha,
                            pr_comments=pr_comments,
                            followups=future_followups,
                            source_context=followup_source_context,
                            usage_context=usage_context,
                        )
                        assert watch_outcome.stall is not None
                        watch_stall_final = final_context_state_line(watch_outcome.pr_checks)
                        post_pr_comment(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            body=_format_ci_infrastructure_comment(
                                pr_number, watch_outcome.stall, final_line=watch_stall_final
                            ),
                        )
                        post_pr_comment(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            body=_append_evidence_barrier_note(
                                _ci_infrastructure_stop_message(
                                    pr_number, watch_outcome.stall, [], final_line=watch_stall_final
                                ),
                                unresolved_items,
                            ),
                        )
                        print(
                            f"PR #{pr_number} CI watch stopped: external CI infrastructure is stalled."
                            + (f" {watch_stall_final}." if watch_stall_final else "")
                        )
                        return 0
                    if watch_outcome.status == "timeout":
                        details = (
                            _pr_check_details(watch_outcome.pr_checks)
                            if watch_outcome.pr_checks
                            else ["No reliable check snapshot was available."]
                        )
                        if watch_outcome.hold_reason == "plumbing-awaiting-tests":
                            details.append(
                                "Plumbing failure or stuck required status awaiting tests: only "
                                "plumbing checks failed, or a required status stayed pending with "
                                "no failed job to re-run, while other checks were still running; "
                                "no coder round was started."
                            )
                        elif watch_outcome.hold_reason == "stale-after-rerun":
                            details.append(
                                "The single plumbing rerun had not reported a fresh result yet."
                            )
                        details.extend(
                            f"Run: {url}" for url in watch_outcome.run_urls
                        )
                        details.extend(
                            f"Stuck pending after its producing run completed (plumbing): {check.name}"
                            for check in watch_outcome.stuck_checks
                        )
                        return _stop_after_ci_watch_timeout(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            round_number=round_number,
                            head_sha=pr_metadata.head_sha,
                            pr_comments=pr_comments,
                            followups=future_followups,
                            source_context=followup_source_context,
                            usage_context=usage_context,
                            checks_board=watch_outcome.pr_checks,
                            stuck_checks=watch_outcome.stuck_checks,
                            details=details,
                            reason="timeout",
                        )
                    if watch_outcome.status == "protection_unreadable":
                        details = (
                            _pr_check_details(watch_outcome.pr_checks)
                            if watch_outcome.pr_checks
                            else ["No reliable check snapshot was available."]
                        )
                        merge_state = (
                            watch_outcome.mergeability.merge_state_raw
                            if watch_outcome.mergeability is not None
                            else None
                        )
                        details.append(
                            f"GitHub merge state for the current head: {merge_state or 'unavailable'} "
                            "(CLEAN is required when branch protection is unreadable)."
                        )
                        return _stop_after_ci_watch_timeout(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            round_number=round_number,
                            head_sha=pr_metadata.head_sha,
                            pr_comments=pr_comments,
                            followups=future_followups,
                            source_context=followup_source_context,
                            usage_context=usage_context,
                            checks_board=watch_outcome.pr_checks,
                            details=details,
                            reason="protection_unreadable",
                        )
                    if watch_outcome.status == "head_changed":
                        log(config, f"PR #{pr_number} head changed while watching; re-review is required")
                        # Consume a fresh review round without dispatching the
                        # coder: prior-head approvals and resume state are stale.
                        if round_number == allowed_rounds and not watch_head_extension_used:
                            allowed_rounds += 1
                            watch_head_extension_used = True
                        resumed_round = None
                        current_resume = None
                        prefetched_pr_context = get_observed_pr_review_context(
                            runner, config=config, pr_number=pr_number
                        )
                        unresolved_items = _advance_machine_obligations_for_head(
                            unresolved_items,
                            current_head_sha=prefetched_pr_context.metadata.head_sha,
                        )
                        qualification_checkpoint = _machine_obligation_checkpoint(
                            unresolved_items,
                            previous_checkpoint=qualification_checkpoint, managed_contract=managed_ci,
                            current_head_sha=prefetched_pr_context.metadata.head_sha,
                            base_branch=prefetched_pr_context.metadata.base_branch or config.base,
                            allowed_rounds=allowed_rounds,
                            watch_failure_extension_used=watch_failure_extension_used,
                            watch_head_extension_used=watch_head_extension_used,
                            lifecycle="awaiting_current_head_review",
                        )
                        _persist_qualification_checkpoint(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            round_number=round_number + 1,
                            head_sha=prefetched_pr_context.metadata.head_sha,
                            unresolved_items=unresolved_items,
                            checkpoint=qualification_checkpoint,
                            message=(
                                f"PR #{pr_number} qualification checkpoint: head changed; "
                                "current-head review is required before revalidation."
                            ),
                        )
                        continue
                    elif watch_outcome.status == "merge_conflict":
                        unresolved_items = _reconcile_merge_conflict_item(
                            unresolved_items,
                            mergeability=watch_outcome.mergeability,
                            source_round=round_number,
                            current_head_sha=pr_metadata.head_sha,
                        )
                    elif watch_outcome.status == "failed":
                        details = (
                            _pr_check_details(watch_outcome.pr_checks)
                            if watch_outcome.pr_checks
                            else ["GitHub checks failed."]
                        )
                        failed_final = final_context_state_line(
                            watch_outcome.pr_checks, stuck=watch_outcome.stuck_checks
                        )
                        if failed_final:
                            details.append(failed_final)
                        log(config, f"Round {round_number}: CI watch failed; resuming coder")
                        post_pr_comment(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            body=_format_pr_checks_comment(pr_number, "failing", details),
                        )
                        had_ordinary_obligation = any(
                            _is_machine_obligation(item)
                            and item.obligation_kind == "github-pr-checks"
                            for item in unresolved_items
                        )
                        unresolved_items = _upsert_machine_obligation(
                            unresolved_items,
                            item_number=next_unresolved_item_number,
                            kind="github-pr-checks",
                            source_round=round_number,
                            text=_pr_check_blocking_review(
                                pr_number, "failing", details
                            ),
                            failed_head_sha=watch_outcome.head_sha or pr_metadata.head_sha,
                        )
                        if not had_ordinary_obligation:
                            next_unresolved_item_number += 1
                        if round_number == allowed_rounds and not watch_failure_extension_used:
                            allowed_rounds += 1
                            watch_failure_extension_used = True
                    must_fix_items = list(
                        _partition_unresolved_items(
                            unresolved_items,
                            current_head_sha=pr_metadata.head_sha,
                        )["coder_blockers"]
                    )
                if not must_fix_items:
                    # Without a watch nothing will observe held tests settle,
                    # so a plumbing-awaiting-tests snapshot is a pending stop.
                    snapshot_hold = (
                        snapshot_plumbing_class == "plumbing-awaiting-tests"
                        and not ordinary_watch_active
                        and not config.effective_managed_ci
                    )
                    if pr_checks.state in {"pending", "unavailable"} or snapshot_hold:
                        stop_state = "pending" if snapshot_hold else pr_checks.state
                        details = _pr_check_details(pr_checks)
                        watch_hint = not config.auto_merge and not config.watch_pending_ci
                        if not config.effective_managed_ci and not managed_ci_active(pr_metadata):
                            # Pending/unavailable checks are an external wait, not
                            # actionable coder feedback: stop cleanly instead of
                            # erroring or spending another coder/reviewer round.
                            _publish_approved_followups(
                                runner,
                                config=config,
                                pr_number=pr_number,
                                head_sha=pr_metadata.head_sha,
                                pr_comments=pr_comments,
                                followups=future_followups,
                                source_context=followup_source_context,
                                usage_context=usage_context,
                            )
                            post_pr_comment(
                                runner,
                                config=config,
                                pr_number=pr_number,
                                body=_format_pr_checks_comment(pr_number, stop_state, details),
                            )
                            draft_notice = approved_stop_draft_notice(runner, config=config, pr_number=pr_number, unresolved_items=unresolved_items, human_evidence=human_evidence, head_sha=pr_metadata.head_sha)
                            post_pr_comment(
                                runner,
                                config=config,
                                pr_number=pr_number,
                                body=_append_evidence_barrier_note(
                                    _pending_ci_stop_message(
                                        pr_number, stop_state, details, watch_hint=watch_hint, draft_notice=draft_notice
                                    ),
                                    unresolved_items,
                                ),
                            )
                            log(
                                config,
                                f"Round {round_number}: reviewers approved PR #{pr_number}; "
                                f"GitHub checks are {stop_state}; stopping without a "
                                "coder follow-up round",
                            )
                            print(
                                f"PR #{pr_number} was approved by "
                                f"{format_agent_list(configured_reviewers)}, but "
                                f"{_pending_ci_status_summary(stop_state)}. "
                                f"{_pending_ci_stop_guidance(stop_state, watch_hint=watch_hint, draft_notice=draft_notice)}"
                                + _evidence_barrier_note(unresolved_items)
                            )
                            return 0
                        # Managed qualification and --auto-merge: post the
                        # informational comment, then fall through to wait for
                        # the final gate before merging or publishing a manual
                        # result.
                        post_pr_comment(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            body=_format_pr_checks_comment(pr_number, pr_checks.state, details),
                        )
                    elif pr_checks.state == "failing":
                        if snapshot_plumbing_class == "plumbing-only" and not ordinary_watch_active:
                            # Nothing would watch a rerun: stop on infrastructure
                            # and name the flag that re-runs it (#1477).
                            return stop_on_ordinary_plumbing(
                                "Only plumbing jobs failed in the approval snapshot while every "
                                "test check passed; without --watch-pending-ci no automatic "
                                "rerun is performed.",
                                run_urls=observation_run_urls(pr_checks.failing),
                                checks_board=pr_checks,
                                failed=pr_checks.failing,
                                watch_hint=True,
                            )
                        details = _pr_check_details(pr_checks)
                        post_pr_comment(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            body=_format_pr_checks_comment(pr_number, pr_checks.state, details),
                        )
                        log(
                            config,
                            f"Round {round_number}: GitHub PR checks blocked approval ({pr_checks.state})",
                        )
                        had_ordinary_obligation = any(
                            _is_machine_obligation(item)
                            and item.obligation_kind == "github-pr-checks"
                            for item in unresolved_items
                        )
                        unresolved_items = _upsert_machine_obligation(
                            unresolved_items,
                            item_number=next_unresolved_item_number,
                            kind="github-pr-checks",
                            source_round=round_number,
                            text=_pr_check_blocking_review(pr_number, pr_checks.state, details),
                            failed_head_sha=pr_metadata.head_sha,
                        )
                        if not had_ordinary_obligation:
                            next_unresolved_item_number += 1
                    elif (
                        not managed_ci_active(pr_metadata)
                        and not ordinary_recovery_selected
                        and any(
                            _is_machine_obligation(item)
                            and item.obligation_kind == "github-pr-checks"
                            for item in unresolved_items
                        )
                    ):
                        snapshot_mergeability = _mergeability_for_unreadable_protection(
                            runner, config=config, pr_number=pr_number, checks=pr_checks,
                        )
                        if _ordinary_checks_snapshot_is_authoritative(
                            pr_checks,
                            snapshot_mergeability,
                            head_sha=pr_metadata.head_sha,
                        ):
                            # In review-only mode the foreground watcher is
                            # intentionally disabled. A fresh, correlated,
                            # full-board passing snapshot is still the ordinary CI
                            # authority named by the lifecycle contract and must
                            # clear the carried obligation here.
                            unresolved_items = _clear_machine_obligations(
                                unresolved_items, kind="github-pr-checks"
                            )
                        elif pr_checks.state == "passing":
                            reason = _single_line_diagnostic(
                                _ordinary_snapshot_nonauthority_reason(
                                    pr_checks,
                                    snapshot_mergeability,
                                    head_sha=pr_metadata.head_sha,
                                )
                            )
                            for item in unresolved_items:
                                if (
                                    _is_machine_obligation(item)
                                    and item.obligation_kind == "github-pr-checks"
                                ):
                                    finalization_observations[item.item_id] = (
                                        f"GitHub checks read passing at {pr_metadata.head_sha} "
                                        f"in this run, but the snapshot was not authoritative "
                                        f"({reason}), so this obligation was not cleared"
                                    )
                    must_fix_items = list(
                        _partition_unresolved_items(
                            unresolved_items,
                            current_head_sha=pr_metadata.head_sha,
                        )["coder_blockers"]
                    )
                if not must_fix_items:
                    _publish_approved_followups(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        head_sha=pr_metadata.head_sha,
                        pr_comments=pr_comments,
                        followups=future_followups,
                        source_context=followup_source_context,
                        usage_context=usage_context,
                    )
                    run_optional_tests(runner, config)
                    if selective_policy:
                        fresh_context, fresh_requirement_ids, fresh_plan_context, config = _fresh_pr_qualification_snapshot(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            issue_context=issue_context,
                            parent_issue_context=parent_issue_context,
                            approved_plan_context=approved_plan_context,
                            scheduler_contract=scheduler_contract if selective_policy else None,
                            allow_plan_handoff_change=True,
                            planning_child_binding=planning_child_binding,
                            managed_protection_mode=_managed_binding_protection_mode(managed_ci_handoff),
                            managed_retired_plan_hashes=_managed_binding_retired_plan_hashes(managed_ci_handoff),
                            plan_binding_reviewers=operator_reviewers,
                            board_check=pr_qualification_board_check,
                        )
                        if review_inputs_changed(pr_metadata.head_sha, fresh_context):
                            unresolved_items, qualification_checkpoint = checkpoint_restart(
                                runner, config=config, pr_number=pr_number, round_number=round_number,
                                previous_head=pr_metadata.head_sha, context=fresh_context,
                                items=unresolved_items, checkpoint=qualification_checkpoint,
                                managed_contract=managed_ci, allowed_rounds=allowed_rounds,
                                watch_failure_extension_used=watch_failure_extension_used,
                                watch_head_extension_used=watch_head_extension_used,
                                phase="during qualification",
                            )
                            prefetched_pr_context = fresh_context
                            final_sweep_pending = False
                            continue
                        plan_identity_changed = fresh_plan_context != approved_plan_context
                        if plan_identity_changed:
                            approved_plan_context = fresh_plan_context
                        if plan_identity_changed or set(fresh_requirement_ids) != {
                            requirement.requirement_id for requirement in human_requirements
                        }:
                            # Signed input that reaches a PR carrying exact-head evidence is
                            # answered at the same head inside this round (#1068).
                            if not plan_identity_changed and (
                                evidence_revalidation_required
                                or _pending_evidence_obligations(unresolved_items)
                            ):
                                stage_same_head_evidence_pass(fresh_context, current_round=round_number)
                                continue
                            final_sweep_pending = True
                            prefetched_pr_context = fresh_context
                            continue
                    if config.auto_merge or managed_ci_active(pr_metadata):
                        fresh_context, fresh_requirement_ids, fresh_plan_context, config = _fresh_pr_qualification_snapshot(
                            runner,
                            config=config,
                            pr_number=pr_number,
                            issue_context=issue_context,
                            parent_issue_context=parent_issue_context,
                            approved_plan_context=approved_plan_context,
                            scheduler_contract=scheduler_contract if selective_policy else None,
                            allow_plan_handoff_change=True,
                            planning_child_binding=planning_child_binding,
                            managed_protection_mode=_managed_binding_protection_mode(managed_ci_handoff),
                            managed_retired_plan_hashes=_managed_binding_retired_plan_hashes(managed_ci_handoff),
                            plan_binding_reviewers=operator_reviewers,
                            board_check=pr_qualification_board_check,
                        )
                        if review_inputs_changed(pr_metadata.head_sha, fresh_context):
                            unresolved_items, qualification_checkpoint = checkpoint_restart(
                                runner, config=config, pr_number=pr_number, round_number=round_number,
                                previous_head=pr_metadata.head_sha, context=fresh_context,
                                items=unresolved_items, checkpoint=qualification_checkpoint,
                                managed_contract=managed_ci, allowed_rounds=allowed_rounds,
                                watch_failure_extension_used=watch_failure_extension_used,
                                watch_head_extension_used=watch_head_extension_used,
                                phase="during qualification",
                            )
                            prefetched_pr_context = fresh_context
                            final_sweep_pending = False
                            continue
                        plan_identity_changed = fresh_plan_context != approved_plan_context
                        if plan_identity_changed:
                            approved_plan_context = fresh_plan_context
                        if plan_identity_changed or set(fresh_requirement_ids) != {
                            requirement.requirement_id for requirement in human_requirements
                        }:
                            # Signed input that reaches a PR carrying exact-head evidence is
                            # answered at the same head inside this round (#1068).
                            if not plan_identity_changed and (
                                evidence_revalidation_required
                                or _pending_evidence_obligations(unresolved_items)
                            ):
                                stage_same_head_evidence_pass(fresh_context, current_round=round_number)
                                continue
                            log(
                                config,
                                f"Round {round_number}: qualification contract changed before managed CI; "
                                "restarting final sweep",
                            )
                            prefetched_pr_context = fresh_context
                            final_sweep_pending = True
                            continue
                        if managed_ci_active(pr_metadata):
                            assert pr_metadata.head_sha is not None
                            assert pr_metadata.head_branch is not None
                            if observed_result is None:
                                unresolved_items = _set_machine_obligation_lifecycle(
                                    unresolved_items,
                                    kind="managed-exact-head-ci",
                                    lifecycle="qualifying",
                                )
                                qualification_checkpoint = _machine_obligation_checkpoint(
                                    unresolved_items,
                                    previous_checkpoint=qualification_checkpoint, managed_contract=managed_ci,
                                    current_head_sha=pr_metadata.head_sha,
                                    base_branch=pr_metadata.base_branch or config.base,
                                    allowed_rounds=allowed_rounds,
                                    watch_failure_extension_used=watch_failure_extension_used,
                                    watch_head_extension_used=watch_head_extension_used,
                                    approval_digest=_qualification_digest(
                                        tuple(sorted({
                                            *unchanged_head_approvals,
                                            *(name for name, _output in approved_review_outputs),
                                        }))
                                    ),
                                    plan_digest=(
                                        approved_plan_context.plan_hash
                                        if approved_plan_context is not None else None
                                    ),
                                    requirements_digest=_qualification_digest(
                                        tuple(requirement.requirement_id for requirement in human_requirements)
                                    ),
                                    acquisition_digest=_qualification_digest(reviewer_acquisition_contract),
                                    scheduler_digest=_qualification_digest(
                                        _scheduler_item_ledger_signature(unresolved_items)
                                    ),
                                )
                                if qualification_checkpoint is not None:
                                    post_pr_comment(
                                        runner,
                                        config=config,
                                        pr_number=pr_number,
                                        body=_attach_round_metadata(
                                            (
                                                f"PR #{pr_number} qualification checkpoint: "
                                                "authoritative exact-head validation is in progress."
                                            ),
                                            bound_pr_metadata(
                                                flow="pr",
                                                role="summary",
                                                agent="Orchestrator",
                                                round_number=round_number,
                                                subject=pr_metadata.head_sha,
                                                prior_items=tuple(unresolved_items),
                                                phase="qualification-checkpoint",
                                                qualification_checkpoint=qualification_checkpoint,
                                                **_architecture_metadata_fields(config),
                                            ),
                                        ),
                                    )
                                release_stale_managed_ci_attachment(
                                    managed_ci,
                                    head_sha=pr_metadata.head_sha,
                                    config=config,
                                    pr_number=pr_number,
                                )
                                attached_attempt = (
                                    qualification_checkpoint is not None
                                    and qualification_checkpoint.valid
                                    and qualification_checkpoint.lifecycle == "qualifying"
                                    and qualification_checkpoint.candidate_head_sha == pr_metadata.head_sha
                                    and managed_ci_attachment_matches_head(
                                        managed_ci, pr_metadata.head_sha
                                    )
                                )
                                if attached_attempt:
                                    log(
                                        config,
                                        f"PR #{pr_number}: resuming attached qualification attempt "
                                        f"{managed_ci.attached_run_id}/{managed_ci.run_attempt}",
                                    )
                                else:
                                    dispatch_final_qualification(
                                        runner,
                                        config=config,
                                        pr_number=pr_number,
                                        expected_head_sha=pr_metadata.head_sha,
                                        head_ref=pr_metadata.head_branch,
                                        contract=managed_ci,
                                    )
                                if (
                                    qualification_checkpoint is not None
                                    and qualification_checkpoint.valid
                                    and managed_ci.attached_run_id is not None
                                    and managed_ci.run_attempt is not None
                                ):
                                    qualification_checkpoint = dataclasses_replace(
                                        qualification_checkpoint,
                                        qualification_attempt_id=(
                                            f"{managed_ci.attached_run_id}/{managed_ci.run_attempt}"
                                        ),
                                    )
                                    post_pr_comment(
                                        runner,
                                        config=config,
                                        pr_number=pr_number,
                                        body=_attach_round_metadata(
                                            f"PR #{pr_number} qualification checkpoint: attached attempt "
                                            f"{qualification_checkpoint.qualification_attempt_id}.",
                                            bound_pr_metadata(
                                                flow="pr",
                                                role="summary",
                                                agent="Orchestrator",
                                                round_number=round_number,
                                                subject=pr_metadata.head_sha,
                                                prior_items=tuple(unresolved_items),
                                                phase="qualification-checkpoint",
                                                qualification_checkpoint=qualification_checkpoint,
                                            ),
                                        ),
                                    )
                            if managed_ci.activation_path == "ordinary_fallback":
                                ordinary_recovery_selected = True
                                ordinary_recovery = managed_ci.ordinary_recovery
                                managed_ci = None
                                if ordinary_recovery is None:
                                    raise AgentLoopError(
                                        f"PR #{pr_number} managed resume could not be correlated to ordinary "
                                        "recovery CI; no merge attempted."
                                    )
                                # A signed child-plan supersession stops the run before any freeze
                                # can ask a human for evidence under a plan authorized for replacement.
                                recheck_pending_child_plan_supersession()
                                # Exact-head evidence gate (#1068): the last reads before any
                                # finalization side effect; publishes the single freeze when evidence
                                # is pending, and otherwise revalidates head and signed input.
                                if evidence_revalidation_required or human_evidence.gate_needed(unresolved_items):
                                    gate_outcome = evidence_freeze_gate(
                                        runner,
                                        config=config,
                                        pr_number=pr_number,
                                        round_number=round_number,
                                        head_sha=pr_metadata.head_sha,
                                        items=unresolved_items,
                                        surfaced_requirement_ids=evidence_surfaced_baseline,
                                        collect_requirement_ids=collect_live_requirement_ids,
                                        allowed_rounds=allowed_rounds,
                                        watch_failure_extension_used=watch_failure_extension_used,
                                        watch_head_extension_used=watch_head_extension_used,
                                        clearances=evidence_clearances,
                                        signed_evidence_references=current_signed_references(),
                                        approved_plan_context=approved_plan_context,
                                        in_process_audits=conversion_audits_state,
                                    )
                                    assert gate_outcome.context is not None
                                    if gate_outcome.action == "head_changed":
                                        stage_evidence_head_change(gate_outcome.context)
                                        continue
                                    if gate_outcome.action == "refresh":
                                        stage_same_head_evidence_pass(gate_outcome.context, current_round=round_number)
                                        continue
                                merged = _finalize_ordinary_recovery_checked(
                                    runner,
                                    config=config,
                                    pr_number=pr_number,
                                    round_number=round_number,
                                    items=unresolved_items,
                                    current_head_sha=pr_metadata.head_sha,
                                    capability=ordinary_recovery,
                                    hold=lambda: human_evidence.hold(runner, head_sha=pr_metadata.head_sha, round_number=round_number, merging=True, draft=True),
                                )
                                if merged:
                                    print(f"PR #{pr_number} merged after deliberate ordinary recovery.")
                                    unresolved_items = _clear_machine_obligations(
                                        unresolved_items, kind="github-pr-checks"
                                    )
                                    _record_staged_parent_completion_after_merge(
                                        runner, config=config, issue_context=issue_context,
                                        pr_number=pr_number,
                                    )
                                    complete_merge(runner, config, pr_number)
                                return 0
                            managed_attempts_left = max(
                                1, config.ci_timeout_seconds // config.ci_poll_interval_seconds
                            )
                            managed_deadline = time.monotonic() + config.ci_timeout_seconds
                            managed_min_attempt: int | None = None
                            managed_plumbing_stop: int | None = None
                            while True:
                                if observed_result is not None:
                                    managed_outcome = historical_outcome(
                                        runner, config=config, pr_number=pr_number, metadata=pr_metadata,
                                        contract=managed_ci, result=observed_result,
                                    )
                                else:
                                    managed_outcome = wait_for_final_qualification(
                                        runner,
                                        config=config,
                                        pr_number=pr_number,
                                        metadata=pr_metadata,
                                        contract=managed_ci,
                                        attempts=managed_attempts_left,
                                        min_run_attempt=managed_min_attempt,
                                        deadline=managed_deadline,
                                    )
                                managed_attempts_left -= managed_outcome.attempts_used
                                managed_plumbing_stop = _route_managed_plumbing_outcome(
                                    runner,
                                    config=config,
                                    pr_number=pr_number,
                                    round_number=round_number,
                                    head_sha=pr_metadata.head_sha,
                                    outcome=managed_outcome,
                                    contract=managed_ci,
                                    reruns_used=managed_plumbing_reruns,
                                    budget_left=(
                                        managed_attempts_left > 0
                                        and time.monotonic() < managed_deadline
                                    ),
                                    deadline=managed_deadline,
                                )
                                if managed_plumbing_stop == "coder":
                                    # A classified test failure resumes the coder through
                                    # the managed CI obligation, also when the run ended
                                    # without publishing its status.
                                    managed_plumbing_stop = None
                                    if managed_outcome.status == "terminal_without_status":
                                        managed_outcome = dataclasses_replace(
                                            managed_outcome,
                                            status="failed",
                                            failure_details=(
                                                *format_failed_jobs(managed_outcome.run_id, managed_outcome.jobs),
                                                f"Managed run {managed_outcome.run_id} attempt "
                                                f"{managed_outcome.run_attempt} completed without "
                                                f"publishing a correlated `{FINAL_CONTEXT}` status.",
                                            ),
                                            final_status="absent",
                                        )
                                    break
                                if isinstance(managed_plumbing_stop, int):
                                    break
                                if managed_plumbing_stop is None:
                                    break
                                managed_min_attempt = managed_plumbing_stop.min_attempt
                                managed_plumbing_stop = None
                            if managed_plumbing_stop is not None:
                                return managed_plumbing_stop
                            if managed_outcome.status == "passed":
                                if managed_outcome.head_sha != pr_metadata.head_sha:
                                    log(
                                        config,
                                        f"PR #{pr_number} managed CI reported success for a stale or "
                                        "unidentified head; requiring re-review",
                                    )
                                    resumed_round = None
                                    current_resume = None
                                    prefetched_pr_context = get_observed_pr_review_context(
                                        runner, config=config, pr_number=pr_number
                                    )
                                    unresolved_items = _advance_machine_obligations_for_head(
                                        unresolved_items,
                                        current_head_sha=prefetched_pr_context.metadata.head_sha,
                                    )
                                    qualification_checkpoint = _machine_obligation_checkpoint(
                                        unresolved_items,
                                        previous_checkpoint=qualification_checkpoint, managed_contract=managed_ci,
                                        current_head_sha=prefetched_pr_context.metadata.head_sha,
                                        base_branch=prefetched_pr_context.metadata.base_branch or config.base,
                                        allowed_rounds=allowed_rounds,
                                        watch_failure_extension_used=watch_failure_extension_used,
                                        watch_head_extension_used=watch_head_extension_used,
                                        lifecycle="awaiting_current_head_review",
                                    )
                                    _persist_qualification_checkpoint(
                                        runner,
                                        config=config,
                                        pr_number=pr_number,
                                        round_number=round_number + 1,
                                        head_sha=prefetched_pr_context.metadata.head_sha,
                                        unresolved_items=unresolved_items,
                                        checkpoint=qualification_checkpoint,
                                        message=(
                                            f"PR #{pr_number} qualification checkpoint: managed success was "
                                            "stale; current-head review is required."
                                        ),
                                    )
                                    continue
                                if selective_policy:
                                    fresh_context, fresh_requirement_ids, fresh_plan_context, config = _fresh_pr_qualification_snapshot(
                                        runner,
                                        config=config,
                                        pr_number=pr_number,
                                        issue_context=issue_context,
                                        parent_issue_context=parent_issue_context,
                                        approved_plan_context=approved_plan_context,
                                        scheduler_contract=scheduler_contract if selective_policy else None,
                                        allow_plan_handoff_change=True,
                                        planning_child_binding=planning_child_binding,
                                        managed_protection_mode=_managed_binding_protection_mode(managed_ci_handoff),
                                        managed_retired_plan_hashes=_managed_binding_retired_plan_hashes(managed_ci_handoff),
                                        plan_binding_reviewers=operator_reviewers,
                                        board_check=pr_qualification_board_check,
                                    )
                                    if review_inputs_changed(pr_metadata.head_sha, fresh_context):
                                        unresolved_items, qualification_checkpoint = checkpoint_restart(
                                            runner, config=config, pr_number=pr_number, round_number=round_number,
                                            previous_head=pr_metadata.head_sha, context=fresh_context,
                                            items=unresolved_items, checkpoint=qualification_checkpoint,
                                            managed_contract=managed_ci, allowed_rounds=allowed_rounds,
                                            watch_failure_extension_used=watch_failure_extension_used,
                                            watch_head_extension_used=watch_head_extension_used,
                                            phase="during qualification",
                                        )
                                        prefetched_pr_context = fresh_context
                                        final_sweep_pending = False
                                        continue
                                    plan_identity_changed = fresh_plan_context != approved_plan_context
                                    if plan_identity_changed:
                                        approved_plan_context = fresh_plan_context
                                    if plan_identity_changed or set(fresh_requirement_ids) != {
                                        requirement.requirement_id for requirement in human_requirements
                                    }:
                                        # Signed input that reaches a PR carrying exact-head evidence is
                                        # answered at the same head inside this round (#1068).
                                        if not plan_identity_changed and (
                                            evidence_revalidation_required
                                            or _pending_evidence_obligations(unresolved_items)
                                        ):
                                            stage_same_head_evidence_pass(fresh_context, current_round=round_number)
                                            continue
                                        prefetched_pr_context = fresh_context
                                        final_sweep_pending = True
                                        continue
                                unresolved_items = _clear_machine_obligations(
                                    unresolved_items, kind="managed-exact-head-ci"
                                )
                                supersession_items = [
                                    item for item in unresolved_items
                                    if item.obligation_kind == "github-pr-checks"
                                    and _machine_obligation_is_revalidation_candidate(
                                        item, current_head_sha=pr_metadata.head_sha
                                    )
                                ]
                                supersession_verdict, supersession_predicate = (
                                    _managed_success_supersedes_ordinary_checks(
                                        unresolved_items,
                                        outcome=managed_outcome,
                                        current_head_sha=pr_metadata.head_sha,
                                        mergeability=(
                                            managed_outcome.mergeability
                                            or (
                                                _mergeability_for_unreadable_protection(
                                                    runner,
                                                    config=config,
                                                    pr_number=pr_number,
                                                    checks=managed_outcome.checks,
                                                )
                                                if supersession_items
                                                else None
                                            )
                                        ),
                                    )
                                )
                                if supersession_verdict == "cleared":
                                    unresolved_items = _clear_machine_obligations(
                                        unresolved_items, kind="github-pr-checks"
                                    )
                                    log(
                                        config,
                                        f"PR #{pr_number}: exact-head qualification at "
                                        f"{pr_metadata.head_sha} superseded carried github-pr-checks "
                                        f"({', '.join(item.item_id for item in supersession_items)})",
                                    )
                                elif supersession_verdict == "unqualified":
                                    raise AgentLoopError(
                                        f"PR #{pr_number} cannot finalize: carried github-pr-checks "
                                        f"({', '.join(item.item_id for item in supersession_items)}) "
                                        "was not superseded by exact-head qualification at "
                                        f"{pr_metadata.head_sha}: {supersession_predicate}. "
                                        "No approval or merge was attempted."
                                    )
                                # A signed child-plan supersession stops the run before any freeze
                                # can ask a human for evidence under a plan authorized for replacement.
                                recheck_pending_child_plan_supersession()
                                # Exact-head evidence gate (#1068): the last reads before any
                                # finalization side effect; publishes the single freeze when evidence
                                # is pending, and otherwise revalidates head and signed input.
                                if evidence_revalidation_required or human_evidence.gate_needed(unresolved_items):
                                    gate_outcome = evidence_freeze_gate(
                                        runner,
                                        config=config,
                                        pr_number=pr_number,
                                        round_number=round_number,
                                        head_sha=pr_metadata.head_sha,
                                        items=unresolved_items,
                                        surfaced_requirement_ids=evidence_surfaced_baseline,
                                        collect_requirement_ids=collect_live_requirement_ids,
                                        allowed_rounds=allowed_rounds,
                                        watch_failure_extension_used=watch_failure_extension_used,
                                        watch_head_extension_used=watch_head_extension_used,
                                        clearances=evidence_clearances,
                                        signed_evidence_references=current_signed_references(),
                                        approved_plan_context=approved_plan_context,
                                        in_process_audits=conversion_audits_state,
                                    )
                                    assert gate_outcome.context is not None
                                    if gate_outcome.action == "head_changed":
                                        stage_evidence_head_change(gate_outcome.context)
                                        continue
                                    if gate_outcome.action == "refresh":
                                        stage_same_head_evidence_pass(gate_outcome.context, current_round=round_number)
                                        continue
                                _ensure_finalization_ready(
                                    pr_number=pr_number,
                                    round_number=round_number,
                                    items=unresolved_items,
                                    current_head_sha=pr_metadata.head_sha,
                                    sub_item_stall_rounds=config.no_progress_rounds,
                                    config=config,
                                )
                                # #2247: manual qualification keeps an issue-created draft while advisory checks remain.
                                keep_draft = not config.auto_merge and not managed_ci.adopted_existing_pr and human_evidence.keeps_draft(pr_metadata.head_sha)
                                if human_evidence.hold(runner, head_sha=pr_metadata.head_sha, round_number=round_number, merging=config.auto_merge, draft=keep_draft):
                                    return 0
                                if config.auto_merge:
                                    managed_ci_qualified = True
                                    prepare_v2_merge(
                                        runner,
                                        config=config,
                                        pr_number=pr_number,
                                        expected_head_sha=pr_metadata.head_sha,
                                        contract=managed_ci,
                                        **({"verified_result": observed_result} if observed_result else {}),
                                    )
                                    _merge_with_exact_head_proof(
                                        runner,
                                        config=config,
                                        pr_number=pr_number,
                                        proof=ExactHeadCiProof(
                                            head_sha=pr_metadata.head_sha or "",
                                            source="managed exact-head",
                                            base_ref=managed_ci.base_ref,
                                            repository=managed_ci.repository or config.repo,
                                            managed_result=observed_result,
                                        ),
                                    )
                                    print(
                                        f"PR #{pr_number} approved by "
                                        f"{format_agent_list(configured_reviewers)}."
                                        + f" {FINAL_CONTEXT}: success."
                                        + announce_reduced_board_completion()
                                    )
                                    _record_staged_parent_completion_after_merge(
                                        runner, config=config, issue_context=issue_context,
                                        pr_number=pr_number,
                                    )
                                    complete_merge(runner, config, pr_number)
                                else:
                                    manual_pending(post_merge_run)
                                    pending_human = known_pending_human_items(unresolved_items, human_evidence, pr_metadata.head_sha)
                                    qualified_head = publish_manual_v2_qualification(
                                        runner,
                                        config=config,
                                        pr_number=pr_number,
                                        expected_head_sha=pr_metadata.head_sha,
                                        contract=managed_ci,
                                        **({"verified_result": observed_result} if observed_result else {}),
                                        reviewers=tuple(str(reviewer) for reviewer in configured_reviewers),
                                        keep_draft=keep_draft,
                                    )
                                    managed_ci_qualified = True
                                    merge_command = (
                                        f"gh pr merge {pr_number} --repo {shlex.quote(config.repo)} --merge "
                                        f"--match-head-commit {shlex.quote(qualified_head)}"
                                    )
                                    risk = (
                                        " GitHub cannot force a human or other automation to use that SHA."
                                        if managed_ci.protection_mode != "strict"
                                        else ""
                                    )
                                    print(
                                        manual_qualification_merge_guidance(pr_number, qualified_head=qualified_head, merge_command=merge_command, risk=risk, pending_items=pending_human, kept_draft=keep_draft, repo=config.repo)
                                        + f" {FINAL_CONTEXT}: success."
                                        + announce_reduced_board_completion()
                                        + approved_pr_reopen_hint(pr_number)
                                    )
                                return 0
                            if managed_outcome.status == "head_changed":
                                log(
                                    config,
                                    f"PR #{pr_number} head changed during managed CI; re-review is required",
                                )
                                if round_number == allowed_rounds and not watch_head_extension_used:
                                    allowed_rounds += 1
                                    watch_head_extension_used = True
                                resumed_round = None
                                current_resume = None
                                prefetched_pr_context = get_observed_pr_review_context(
                                    runner, config=config, pr_number=pr_number
                                )
                                unresolved_items = _advance_machine_obligations_for_head(
                                    unresolved_items,
                                    current_head_sha=prefetched_pr_context.metadata.head_sha,
                                )
                                qualification_checkpoint = _machine_obligation_checkpoint(
                                    unresolved_items,
                                    previous_checkpoint=qualification_checkpoint, managed_contract=managed_ci,
                                    current_head_sha=prefetched_pr_context.metadata.head_sha,
                                    base_branch=prefetched_pr_context.metadata.base_branch or config.base,
                                    allowed_rounds=allowed_rounds,
                                    watch_failure_extension_used=watch_failure_extension_used,
                                    watch_head_extension_used=watch_head_extension_used,
                                    lifecycle="awaiting_current_head_review",
                                )
                                _persist_qualification_checkpoint(
                                    runner,
                                    config=config,
                                    pr_number=pr_number,
                                    round_number=round_number + 1,
                                    head_sha=prefetched_pr_context.metadata.head_sha,
                                    unresolved_items=unresolved_items,
                                    checkpoint=qualification_checkpoint,
                                    message=(
                                        f"PR #{pr_number} qualification checkpoint: head changed during "
                                        "managed validation; current-head review is required."
                                    ),
                                )
                                continue
                            if managed_outcome.status == "merge_conflict":
                                assert managed_outcome.mergeability is not None
                                latest_mergeability = managed_outcome.mergeability
                                unresolved_items = _reconcile_merge_conflict_item(
                                    unresolved_items,
                                    mergeability=managed_outcome.mergeability,
                                    source_round=round_number,
                                    current_head_sha=pr_metadata.head_sha,
                                )
                            elif managed_outcome.status == "infrastructure_stall":
                                assert managed_outcome.stall is not None
                                managed_stall_final = final_context_state_line(
                                    managed_outcome.checks,
                                    managed_status=managed_outcome.final_status or "absent",
                                )
                                post_pr_comment(
                                    runner,
                                    config=config,
                                    pr_number=pr_number,
                                    body=_format_ci_infrastructure_comment(
                                        pr_number, managed_outcome.stall,
                                        final_line=managed_stall_final,
                                    ),
                                )
                                post_pr_comment(
                                    runner,
                                    config=config,
                                    pr_number=pr_number,
                                    body=_append_evidence_barrier_note(
                                        _ci_infrastructure_stop_message(
                                            pr_number, managed_outcome.stall, [],
                                            final_line=managed_stall_final,
                                        ),
                                        unresolved_items,
                                    ),
                                )
                                log(
                                    config,
                                    f"Round {round_number}: PR #{pr_number} managed CI wait "
                                    "stopped on external infrastructure blocking; no merge attempted",
                                )
                                print(
                                    f"PR #{pr_number} was approved by "
                                    f"{format_agent_list(configured_reviewers)}, but external GitHub "
                                    "Actions infrastructure is blocking managed exact-head CI "
                                    f"({'; '.join(_ci_infrastructure_details(managed_outcome.stall))}). "
                                    "No merge was attempted; rerun the same command once GitHub Actions "
                                    "runners recover."
                                    + f" {managed_stall_final}."
                                )
                                return 0
                            elif managed_outcome.status == "terminal_without_status":
                                return _stop_on_terminal_without_status(
                                    runner,
                                    config=config,
                                    pr_number=pr_number,
                                    round_number=round_number,
                                    outcome=managed_outcome,
                                )
                            elif managed_outcome.status == "failed":
                                details = (
                                    list(managed_outcome.failure_details)
                                    if managed_outcome.failure_details
                                    else _pr_check_details(managed_outcome.checks)
                                    if managed_outcome.checks
                                    else ["Managed exact-head CI failed."]
                                )
                                details.append(f"{FINAL_CONTEXT}: {managed_outcome.final_status or 'failure'}")
                                post_pr_comment(
                                    runner,
                                    config=config,
                                    pr_number=pr_number,
                                    body=_format_pr_checks_comment(pr_number, "failing", details),
                                )
                                had_managed_obligation = any(
                                    _is_machine_obligation(item)
                                    and item.obligation_kind == "managed-exact-head-ci"
                                    for item in unresolved_items
                                )
                                unresolved_items = _upsert_machine_obligation(
                                    unresolved_items,
                                    item_number=next_unresolved_item_number,
                                    kind="managed-exact-head-ci",
                                    source_round=round_number,
                                    text=_pr_check_blocking_review(
                                        pr_number, "failing", details
                                    ),
                                    failed_head_sha=managed_outcome.head_sha or pr_metadata.head_sha,
                                )
                                if not had_managed_obligation:
                                    next_unresolved_item_number += 1
                                if round_number == allowed_rounds and not watch_failure_extension_used:
                                    allowed_rounds += 1
                                    watch_failure_extension_used = True
                            else:
                                base_timeout_message = (
                                    f"Managed exact-head CI for PR #{pr_number} did not pass within "
                                    f"{config.ci_timeout_seconds}s."
                                )
                                timeout_board = managed_outcome.checks
                                if (
                                    timeout_board is None
                                    or not pr_metadata.head_sha
                                    or managed_outcome.head_sha != pr_metadata.head_sha
                                    or timeout_board.check_query_status != "ok"
                                    or timeout_board.check_query_errors
                                ):
                                    # A non-authoritative observation (partial query or
                                    # another head) is not final-state evidence for the
                                    # approved head: keep the exact legacy refusal.
                                    raise AgentLoopError(base_timeout_message)
                                legacy_timeout_message = (
                                    f"{base_timeout_message} "
                                    + final_context_state_line(
                                        managed_outcome.checks,
                                        managed_status=managed_outcome.final_status or "absent",
                                    )
                                    + "."
                                )
                                stalled_names = {
                                    stalled.name for stalled in timeout_board.infrastructure_stalls
                                }
                                repairable = tuple(
                                    check for check in timeout_board.failing
                                    if check.name != FINAL_CONTEXT and check.name not in stalled_names
                                )
                                if not repairable:
                                    final_observed = [
                                        check for check in (
                                            *timeout_board.passing, *timeout_board.pending, *timeout_board.failing
                                        )
                                        if check.name == FINAL_CONTEXT
                                    ]
                                    pending_names = [
                                        check.name for check in timeout_board.pending
                                        if check.name != FINAL_CONTEXT
                                    ]
                                    if not pending_names and not timeout_board.missing_required:
                                        raise AgentLoopError(legacy_timeout_message)
                                    raise AgentLoopError(
                                        f"{legacy_timeout_message} Exact-head board at "
                                        f"{pr_metadata.head_sha}: final context "
                                        f"{final_observed[0].status.lower() if final_observed else 'not reporting'}; "
                                        f"pending: {', '.join(pending_names) or 'none'}; "
                                        "required not reporting: "
                                        f"{', '.join(timeout_board.missing_required) or 'none'}."
                                    )
                                details = _pr_check_details(
                                    dataclasses_replace(timeout_board, failing=repairable)
                                )
                                post_pr_comment(
                                    runner,
                                    config=config,
                                    pr_number=pr_number,
                                    body=_format_pr_checks_comment(pr_number, "failing", details),
                                )
                                had_checks_obligation = any(
                                    _is_machine_obligation(item)
                                    and item.obligation_kind == "github-pr-checks"
                                    for item in unresolved_items
                                )
                                unresolved_items = _upsert_machine_obligation(
                                    unresolved_items,
                                    item_number=next_unresolved_item_number,
                                    kind="github-pr-checks",
                                    source_round=round_number,
                                    text=_pr_check_blocking_review(pr_number, "failing", details),
                                    failed_head_sha=pr_metadata.head_sha,
                                )
                                if not had_checks_obligation:
                                    next_unresolved_item_number += 1
                                if round_number == allowed_rounds and not watch_failure_extension_used:
                                    allowed_rounds += 1
                                    watch_failure_extension_used = True
                        elif ordinary_recovery_selected:
                            if ordinary_recovery is None:
                                raise AgentLoopError(
                                    f"PR #{pr_number} ordinary recovery provenance is unavailable; "
                                    "no merge attempted."
                                )
                            # A signed child-plan supersession stops the run before any freeze
                            # can ask a human for evidence under a plan authorized for replacement.
                            recheck_pending_child_plan_supersession()
                            # Exact-head evidence gate (#1068): the last reads before any
                            # finalization side effect; publishes the single freeze when evidence
                            # is pending, and otherwise revalidates head and signed input.
                            if evidence_revalidation_required or human_evidence.gate_needed(unresolved_items):
                                gate_outcome = evidence_freeze_gate(
                                    runner,
                                    config=config,
                                    pr_number=pr_number,
                                    round_number=round_number,
                                    head_sha=pr_metadata.head_sha,
                                    items=unresolved_items,
                                    surfaced_requirement_ids=evidence_surfaced_baseline,
                                    collect_requirement_ids=collect_live_requirement_ids,
                                    allowed_rounds=allowed_rounds,
                                    watch_failure_extension_used=watch_failure_extension_used,
                                    watch_head_extension_used=watch_head_extension_used,
                                    clearances=evidence_clearances,
                                    signed_evidence_references=current_signed_references(),
                                    approved_plan_context=approved_plan_context,
                                    in_process_audits=conversion_audits_state,
                                )
                                assert gate_outcome.context is not None
                                if gate_outcome.action == "head_changed":
                                    stage_evidence_head_change(gate_outcome.context)
                                    continue
                                if gate_outcome.action == "refresh":
                                    stage_same_head_evidence_pass(gate_outcome.context, current_round=round_number)
                                    continue
                            merged = _finalize_ordinary_recovery_checked(
                                runner,
                                config=config,
                                pr_number=pr_number,
                                round_number=round_number,
                                items=unresolved_items,
                                current_head_sha=pr_metadata.head_sha,
                                capability=ordinary_recovery,
                                hold=lambda: human_evidence.hold(runner, head_sha=pr_metadata.head_sha, round_number=round_number, merging=True, draft=True),
                            )
                            if merged:
                                print(f"PR #{pr_number} merged after deliberate ordinary recovery.")
                            if merged:
                                unresolved_items = _clear_machine_obligations(
                                    unresolved_items, kind="github-pr-checks"
                                )
                                _record_staged_parent_completion_after_merge(
                                    runner, config=config, issue_context=issue_context,
                                    pr_number=pr_number,
                                )
                                complete_merge(runner, config, pr_number)
                            return 0
                        elif config.auto_merge:
                            raise AgentLoopError(
                                f"PR #{pr_number} reached the ordinary auto-merge path without "
                                "consuming a full-board CI watcher result; no merge attempted."
                            )
                        must_fix_items = list(
                            _partition_unresolved_items(
                                unresolved_items,
                                current_head_sha=pr_metadata.head_sha,
                            )["coder_blockers"]
                        )
                    if not must_fix_items:
                        # A signed child-plan supersession stops the run before any freeze
                        # can ask a human for evidence under a plan authorized for replacement.
                        recheck_pending_child_plan_supersession()
                        # Exact-head evidence gate (#1068): the last reads before any
                        # finalization side effect; publishes the single freeze when evidence
                        # is pending, and otherwise revalidates head and signed input.
                        if evidence_revalidation_required or human_evidence.gate_needed(unresolved_items):
                            gate_outcome = evidence_freeze_gate(
                                runner,
                                config=config,
                                pr_number=pr_number,
                                round_number=round_number,
                                head_sha=pr_metadata.head_sha,
                                items=unresolved_items,
                                surfaced_requirement_ids=evidence_surfaced_baseline,
                                collect_requirement_ids=collect_live_requirement_ids,
                                allowed_rounds=allowed_rounds,
                                watch_failure_extension_used=watch_failure_extension_used,
                                watch_head_extension_used=watch_head_extension_used,
                                clearances=evidence_clearances,
                                signed_evidence_references=current_signed_references(),
                                approved_plan_context=approved_plan_context,
                                in_process_audits=conversion_audits_state,
                            )
                            assert gate_outcome.context is not None
                            if gate_outcome.action == "head_changed":
                                stage_evidence_head_change(gate_outcome.context)
                                continue
                            if gate_outcome.action == "refresh":
                                stage_same_head_evidence_pass(gate_outcome.context, current_round=round_number)
                                continue
                        _ensure_finalization_ready(
                            pr_number=pr_number,
                            round_number=round_number,
                            items=unresolved_items,
                            current_head_sha=pr_metadata.head_sha,
                            sub_item_stall_rounds=config.no_progress_rounds,
                            observations=finalization_observations,
                            config=config,
                        )
                        if human_evidence.hold(runner, head_sha=pr_metadata.head_sha, round_number=round_number, merging=config.auto_merge):
                            return 0
                        manual_pending(post_merge_run)
                        draft_notice = approved_stop_draft_notice(runner, config=config, pr_number=pr_number, unresolved_items=unresolved_items, human_evidence=human_evidence, head_sha=pr_metadata.head_sha)
                        print(
                            f"PR #{pr_number} approved by {format_agent_list(configured_reviewers)}."
                            + (f" {draft_notice}" if draft_notice else "")
                            + announce_reduced_board_completion()
                            + approved_pr_reopen_hint(pr_number)
                        )
                        return 0
            # No progress (#2097): the same blocking items at the same head for K
            # completed rounds, this one included, stop for a human decision here,
            # before the round-limit exit and any coder invocation; K clustered
            # blocks otherwise turn this follow-up into one step-back turn, which
            # never stops the run by itself.
            try:
                step_back_decision = _pr_dispatch_convergence(
                    runner,
                    config,
                    pr_number=pr_number,
                    round_number=round_number,
                    snapshot_comments=pr_comments,
                    tracked=_pr_step_back_tracked_reviewers(config, configured_reviewers),
                    head_sha=pr_metadata.head_sha,
                    base_branch=pr_metadata.base_branch or config.base,
                    approved_plan_context=approved_plan_context,
                    open_items=unresolved_items,
                    route=no_progress_route(),
                    read_checks=stop_time_checks, signed_references=current_signed_references(),
                )
            except HumanDecisionRequiredError as exc:
                stop_for_human_decision(exc, round_number=round_number)
            # A deferred no-progress stop waits for the evidence-stall decision
            # below; on paths where that decision is not evaluated (the final
            # allowed round, a merge-conflict round) it stops here instead.
            # Re-rendered at raise time against the then-current ledger and board
            # (#2215); this stop reads no checks while conflicted (#606).
            deferred_non_convergence = step_back_decision.deferred_stop
            conflicted = any(item.item_id == MERGE_CONFLICT_ITEM_ID for item in unresolved_items)
            if deferred_non_convergence is not None and (round_number == allowed_rounds or conflicted):
                stop_for_human_decision(
                    step_back_decision.raise_deferred_stop(
                        unresolved_items, None if conflicted else pr_checks, may_read_checks=not conflicted,
                    ),
                    round_number=round_number,
                )
            if round_number == allowed_rounds and not conflicted:
                # Census-only stop (#2229) before the generic round-limit error.
                if pr_checks is None:
                    pr_checks = get_pr_checks(runner, config=config, metadata=pr_metadata)
                    pr_checks = intermediate_managed_checks(pr_checks) if managed_ci_active(pr_metadata) else pr_checks
                stop_if_census_only(pr_checks, round_number=round_number, head_sha=pr_metadata.head_sha, items=unresolved_items)
            if round_number == allowed_rounds:
                raise AgentLoopError(
                    _round_limit_diagnostic(
                        pr_number=pr_number,
                        round_number=round_number,
                        items=unresolved_items,
                        current_head_sha=pr_metadata.head_sha,
                        sub_item_stall_rounds=config.no_progress_rounds,
                    )
                )

            has_merge_conflict_item = any(
                item.item_id == MERGE_CONFLICT_ITEM_ID for item in unresolved_items
            )

            if has_merge_conflict_item:
                if (
                    conflict_dispatch_head_sha is not None
                    and conflict_dispatch_head_sha == (pr_metadata.head_sha or "")
                ):
                    # The previous conflict-resolution round was dispatched from
                    # this exact head and the head still has not moved: another
                    # coder round would just repeat the same conflict. Stop
                    # cleanly and resumably instead of looping (#606).
                    conflict_base = (
                        (latest_mergeability.base_branch if latest_mergeability else None)
                        or pr_metadata.base_branch
                        or config.base
                        or "its base branch"
                    )
                    post_pr_comment(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        body=(
                            f"PR #{pr_number} is still conflicted with `{conflict_base}` and the head "
                            f"did not change after the last conflict-resolution round. Push a resolved "
                            "head to continue, then rerun the same command.\n\n"
                            f"<!-- AGENT_STATE: blocking -->\n-- Orchestrator"
                        ),
                    )
                    log(
                        config,
                        f"Round {round_number}: PR #{pr_number} is still conflicted with "
                        f"`{conflict_base}` and the head did not advance; stopping cleanly",
                    )
                    print(
                        f"PR #{pr_number} is still conflicted with `{conflict_base}` and the head "
                        "did not change after the last conflict-resolution round. Push a resolved "
                        "head to continue, then rerun the same command."
                    )
                    return 0
                conflict_dispatch_head_sha = pr_metadata.head_sha or ""

            # Structural backstop (#602): even when the reviewer downgrade above
            # correctly declines (a mixed item, a genuine defect alongside a
            # stalled check), a coder round must never be able to wait
            # indefinitely on external CI infrastructure. Always confirm the
            # freshest check board before starting the round and, when it is
            # wholly infrastructure-blocked, prepend the stall context so the
            # coder fixes only the genuine items and returns a bounded terminal
            # response instead of chasing the stalled check. Skipped while
            # conflicted (#606): neither this block nor the decisions below read
            # checks then. The conflict prompt takes its own context-only
            # snapshot (#2278), which must never be assigned to ``pr_checks``.
            if pr_checks is None and not has_merge_conflict_item:
                pr_checks = get_pr_checks(runner, config=config, metadata=pr_metadata)
                if managed_ci_active(pr_metadata):
                    pr_checks = intermediate_managed_checks(pr_checks)
            if pr_checks is not None and not has_merge_conflict_item:
                # This is a single post-review snapshot, not a CI wait. Only
                # observed failures become work; missing/pending checks do not.
                failure_snapshot = completed_failure_snapshot(pr_checks)
                if failure_snapshot is not None:
                    details = _pr_check_details(failure_snapshot)
                    details.append(f"Reviewed head: {pr_metadata.head_sha}")
                    text = _pr_check_blocking_review(pr_number, "failing", details) + (
                        "\nInspect the linked failure logs and address these failures alongside "
                        "the reviewer findings. Run relevant local regression tests. Do not wait "
                        "for queued or running CI checks before returning your follow-up."
                    )
                    had_ordinary_obligation = any(
                        _is_machine_obligation(item)
                        and item.obligation_kind == "github-pr-checks"
                        for item in unresolved_items
                    )
                    unresolved_items = _upsert_machine_obligation(
                        unresolved_items,
                        item_number=next_unresolved_item_number,
                        kind="github-pr-checks",
                        source_round=round_number,
                        text=text,
                        failed_head_sha=pr_metadata.head_sha,
                    )
                    if not had_ordinary_obligation:
                        next_unresolved_item_number += 1
                    log(config, f"Round {round_number}: including available CI failures in coder follow-up")
                    post_pr_comment(
                        runner, config=config, pr_number=pr_number,
                        body=_format_pr_checks_comment(pr_number, "failing", details),
                    )
            if not has_merge_conflict_item:  # census-only stop (#2229), independent of freeze
                stop_if_census_only(pr_checks, round_number=round_number, head_sha=pr_metadata.head_sha, items=unresolved_items)
            # Evidence-only stall (#1324): decided after the check snapshot and
            # CI reconciliation above, before any coder invocation.  Not
            # evaluated on the merge-conflict path, whose only check read is the
            # later context-only prompt snapshot (#2278).
            try:
                evidence_stall_outcome = (
                    None
                    if has_merge_conflict_item or not human_evidence.freeze
                    else _pr_evidence_stall_decision(
                        runner,
                        config,
                        pr_number=pr_number,
                        round_number=round_number,
                        head_sha=pr_metadata.head_sha,
                        approved_plan_context=approved_plan_context,
                        open_items=unresolved_items,
                        pr_checks=pr_checks,
                        configured_reviewers=tuple(
                            agent_display_name(reviewer) for reviewer in configured_reviewers
                        ),
                        next_item_number=next_unresolved_item_number,
                        signed_evidence_references=current_signed_references(),
                    )
                )
            except HumanDecisionRequiredError as exc:
                stop_for_human_decision(exc, round_number=round_number)
            evidence_stall_snapshot = (
                evidence_stall_outcome.snapshot if evidence_stall_outcome is not None else None
            )
            if evidence_stall_outcome is not None and evidence_stall_outcome.conversion is not None:
                # Conversion was persisted before the stall check (#1325).  No
                # coder turn, stall stop, or coder record follows: the complete
                # board re-reviews this head with the converted ledger.
                unresolved_items = list(evidence_stall_outcome.conversion.ledger)
                next_unresolved_item_number = evidence_stall_outcome.conversion.next_item_number
                conversion_audits_state.append(evidence_stall_outcome.conversion.audit)
                remember_own_conversion(
                    round_number, pr_metadata.head_sha, evidence_stall_outcome.conversion.audit
                )
                stage_same_head_conversion_review(current_round=round_number)
                continue
            if deferred_non_convergence is not None:
                # The evidence stall did not stop at this dispatch, so it cannot own
                # the window: the no-progress stop fires before any coder turn.
                stop_for_human_decision(
                    step_back_decision.raise_deferred_stop(unresolved_items, pr_checks, may_read_checks=False),
                    round_number=round_number,
                )
            stall_context = (
                _coder_infrastructure_stall_notice(pr_checks.infrastructure_stalls)
                if pr_checks is not None and is_wholly_infrastructure_blocked(pr_checks)
                else ""
            )

            # Items an operator waived at this head are not coder work (#2217).
            dispatch_items = evidence_waiver.without_waived(unresolved_items, pr_metadata.head_sha)
            same_pr_items = [item for item in dispatch_items if item.status == "same-pr"]
            blocking_items = [item for item in dispatch_items if item.status == "blocking"]
            summary_context = (
                "Latest reviewer summaries (review-level context):\n"
                "These summaries supplement the item ledger; they do not create new item IDs "
                "or replace Original claims. Do not treat one reviewer's summary as another's "
                "item-specific evidence.\n\n"
                + "\n\n".join(reviewer_summaries.values()) + "\n\n"
                if reviewer_summaries else ""
            )
            if current_resume is not None and current_resume.unrecorded_head_advance:
                # The external head may or may not contain the fixes; the
                # coder must check each recovered item against it (#1034).
                summary_context = (
                    f"Recovery context: the PR head `{pr_metadata.head_sha or 'unknown'}` was "
                    "advanced by a commit that carries no coder metadata (for example a manual "
                    "push). That commit may or may not satisfy the recovered items below. Check "
                    "each recovered item against the current head. List an item in "
                    "addressed_items only after confirming the current head satisfies it; keep "
                    "any unsatisfied item in remaining_items and fix it with a commit if "
                    "possible. Your notes must describe what the current head actually "
                    "contains, not restate the reviewer's suggestion or assume the external "
                    "commit's intent.\n\n"
                    + summary_context
                )
            # Machine obligations inserted since reconciliation (CI failures).
            pr_finding_history.observe_reconciled(unresolved_items)
            finding_history_view = pr_finding_history.view(round_number)
            step_back_guidance = (
                step_back_decision.coder_guidance() if not has_merge_conflict_item else ""
            )
            step_back_entries = (
                step_back_decision.entry_payloads() if step_back_guidance else ()
            )
            # One invocation-scoped decision drives this turn's coder prompt
            # guidance and its gh CI-dispatch guard (#1366).  Only the coder
            # call receives this config, so retries and format repair inherit
            # it and reviewer launches stay unguarded.
            coder_ci_guarded = managed_ci_active(pr_metadata)
            if recovery_capture_items:
                recheck_capture(
                    runner, config, pr_number=pr_number, items=unresolved_items,
                    head=pr_metadata.head_sha, plan=approved_plan_context, expected=recovery_capture_items,
                )
            summary_context = capture_feedback(recovery_capture_items) + summary_context
            coder_config = dataclasses_replace(config, coder_ci_dispatch_guard=coder_ci_guarded)
            if has_merge_conflict_item:
                other_items = [
                    item for item in unresolved_items if item.item_id != MERGE_CONFLICT_ITEM_ID
                ]
                coder_followup_items = select_coder_followup_items(other_items)
                combined_review = summary_context + format_coder_followup_context(other_items, dispute_release.released) + evidence_waiver.prompt_context(role="coder")
                coder_human_requirements_context = render_coder_human_requirements_prompt_context(
                    coder_requirements
                )
                resolved_base_branch = (
                    (latest_mergeability.base_branch if latest_mergeability else None)
                    or pr_metadata.base_branch
                    or config.base
                    or "the base branch"
                )
                resolved_head_sha = (
                    (latest_mergeability.head_sha if latest_mergeability else None) or pr_metadata.head_sha
                )
                merge_state_detail = (
                    f"mergeable={latest_mergeability.mergeable_raw or 'unknown'}, "
                    f"mergeStateStatus={latest_mergeability.merge_state_raw or 'unknown'}"
                    if latest_mergeability is not None
                    else "mergeable=unknown, mergeStateStatus=unknown"
                )
                conflict_ci_context = conflict_round_ci_failure_context(
                    config, round_number=round_number, head_sha=pr_metadata.head_sha, read_checks=stop_time_checks,
                )
                followup_prompt = build_merge_conflict_prompt(
                    pr_number,
                    round_number,
                    combined_review,
                    coder_config,
                    memory,
                    issue_context=issue_context,
                    human_requirements=coder_requirements, reviewer_owned_requirement_ids=reviewer_owned_requirement_ids, superseded_requirement_ids=superseded_requirement_ids,
                    base_branch=resolved_base_branch,
                    head_sha=resolved_head_sha,
                    merge_state_detail=merge_state_detail,
                    human_requirements_context=coder_human_requirements_context,
                    approved_plan_context=approved_plan_context,
                    parent_issue_context=parent_issue_context,
                    classifiable_item_ids=tuple(item.item_id for item in coder_followup_items),
                    ci_failure_context=conflict_ci_context,
                )
                log(config, f"Round {round_number}: {coder_name} resolving merge conflict")
            elif same_pr_items and not blocking_items:
                # This dispatch intentionally omits retained future work. Keep
                # the validator and repair pass on the exact same visible
                # classifiable item set as the same-PR prompt.
                coder_followup_items = select_coder_followup_items(same_pr_items)
                combined_review = stall_context + summary_context + _format_same_pr_unresolved_items(same_pr_items, dispute_release.released) + evidence_waiver.prompt_context(role="coder")
                coder_human_requirements_context = render_coder_human_requirements_prompt_context(
                    coder_requirements
                )
                followup_prompt = build_same_pr_followup_prompt(
                    pr_number,
                    round_number,
                    combined_review,
                    coder_config,
                    memory,
                    issue_context=issue_context,
                    human_requirements=coder_requirements, reviewer_owned_requirement_ids=reviewer_owned_requirement_ids, superseded_requirement_ids=superseded_requirement_ids,
                    human_requirements_context=coder_human_requirements_context,
                    approved_plan_context=approved_plan_context,
                    parent_issue_context=parent_issue_context,
                    step_back_context=step_back_guidance,
                    generalization_guidance=True,
                    finding_history=finding_history_view,
                    classifiable_item_ids=tuple(item.item_id for item in coder_followup_items),
                    local_test_failure_context=_local_test_failure_context(runner, config),
                    census_limitation_context=census_limitation_context(latest_coder_metadata, head_sha=pr_metadata.head_sha),
                )
                _log_coder_followup_dispatch(config, round_number, coder_name, coder_followup_items)
            else:
                # Prompt and validator share the selected work (#1389).
                coder_followup_items = select_coder_followup_items(unresolved_items)
                combined_review = stall_context + summary_context + format_coder_followup_context(unresolved_items, dispute_release.released) + evidence_waiver.prompt_context(role="coder")
                coder_human_requirements_context = render_coder_human_requirements_prompt_context(
                    coder_requirements
                )
                followup_prompt = build_followup_prompt(
                    pr_number,
                    round_number,
                    combined_review,
                    coder_config,
                    memory,
                    issue_context=issue_context,
                    human_requirements=coder_requirements, reviewer_owned_requirement_ids=reviewer_owned_requirement_ids, superseded_requirement_ids=superseded_requirement_ids,
                    human_requirements_context=coder_human_requirements_context,
                    approved_plan_context=approved_plan_context,
                    parent_issue_context=parent_issue_context,
                    step_back_context=step_back_guidance,
                    generalization_guidance=True,
                    finding_history=finding_history_view,
                    classifiable_item_ids=tuple(item.item_id for item in coder_followup_items),
                    local_test_failure_context=_local_test_failure_context(runner, config),
                    census_limitation_context=census_limitation_context(latest_coder_metadata, head_sha=pr_metadata.head_sha),
                )
                _log_coder_followup_dispatch(config, round_number, coder_name, coder_followup_items)
            repair_unresolved_item_ids = tuple(
                item.item_id for item in coder_followup_items
            )
            coder_excluded_item_ids = excluded_coder_followup_item_ids(unresolved_items)
            coder_optional_item_ids = tuple(
                item.item_id
                for item in unresolved_items
                if item.status == "future"
                and item.item_id not in set(coder_excluded_item_ids)
                and item.item_id not in set(repair_unresolved_item_ids)
            )
            # Resolved-history proof excludes current ledger and machine items (#1388).
            current_ledger_ids = {item.item_id for item in unresolved_items}
            coder_resolved_item_ids = tuple(
                item_id
                for item_id in _post_round_resolved_history_item_ids(
                    prior_unresolved_items=prior_unresolved_items,
                    dispositions_by_item=prior_dispositions,
                    carried_items=unresolved_items,
                    comments=pr_comments,
                    flow="pr",
                    reconciliation_mode=(
                        "owner-scoped"
                        if scheduler_capabilities.owner_scoped_reconciliation
                        else "aggregate"
                    ),
                    same_status="same-pr",
                )
                if item_id not in current_ledger_ids
            )
            if (
                evidence_pass is not None
                and _frozen_evidence_obligations(unresolved_items)
            ):
                # A machine gate failed after the pass settled: the pass still
                # ends with exactly one terminal record, released before any
                # head-changing dispatch (#1068).
                unresolved_items = _publish_evidence_release(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    round_number=round_number,
                    head_sha=str(pr_metadata.head_sha),
                    items=unresolved_items,
                    reason="machine-gate",
                    surfaced_requirement_ids=surfaced_reviewer_requirement_ids,
                    allowed_rounds=allowed_rounds,
                    watch_failure_extension_used=watch_failure_extension_used,
                    watch_head_extension_used=watch_head_extension_used,
                    clearances=evidence_clearances,
                    signed_evidence_references=current_signed_references(),
                )
            _refuse_dispatch_while_evidence_frozen(
                unresolved_items,
                pr_number=pr_number,
                operation=(
                    "a merge-conflict resolution"
                    if has_merge_conflict_item
                    else "a coder follow-up or CI repair"
                ),
            )
            # Persist the exact machine state and any consumed watcher budget
            # before invoking the coder. Keep recorded managed repair on this
            # round until dispatch: a handoff timeout must not spend a round.
            # Resume must retain the failed head and the spent extension.
            qualification_checkpoint = _machine_obligation_checkpoint(
                unresolved_items,
                previous_checkpoint=qualification_checkpoint, managed_contract=managed_ci,
                current_head_sha=pr_metadata.head_sha,
                base_branch=pr_metadata.base_branch or config.base,
                allowed_rounds=allowed_rounds,
                watch_failure_extension_used=watch_failure_extension_used,
                watch_head_extension_used=watch_head_extension_used,
                approval_digest=_qualification_digest(
                    tuple(sorted({
                        *unchanged_head_approvals,
                        *(name for name, _output in approved_review_outputs),
                    }))
                ),
                plan_digest=(
                    approved_plan_context.plan_hash
                    if approved_plan_context is not None else None
                ),
                requirements_digest=_qualification_digest(
                    tuple(requirement.requirement_id for requirement in human_requirements)
                ),
                acquisition_digest=_qualification_digest(reviewer_acquisition_contract),
                scheduler_digest=_qualification_digest(
                    _scheduler_item_ledger_signature(unresolved_items)
                ),
            )
            qualification_checkpoint = refresh_repair_reference(runner, config=config, pr_number=pr_number, metadata=pr_metadata, contract=managed_ci, checkpoint=qualification_checkpoint)
            if observe_repair_result(
                runner, config=config, pr_number=pr_number, metadata=pr_metadata,
                contract=managed_ci, checkpoint=qualification_checkpoint,
            ) is not None:
                # A rerun may have finished since the repair partition was built.
                # Re-enter all review/input/finalization gates without a coder turn.
                round_sequence.repeat_current()
                prefetched_pr_context = pr_context
                continue
            _persist_qualification_checkpoint(
                runner,
                config=config,
                pr_number=pr_number,
                round_number=round_number + (0 if qualification_checkpoint and qualification_checkpoint.failed_managed_run else 1),
                head_sha=pr_metadata.head_sha,
                unresolved_items=unresolved_items,
                checkpoint=qualification_checkpoint,
                message=(
                    f"PR #{pr_number} qualification checkpoint: machine obligation state "
                    "persisted before coder handoff."
                ),
            )
            require_repair_handoff_failure(
                runner, config=config, pr_number=pr_number, metadata=pr_metadata,
                contract=managed_ci, checkpoint=qualification_checkpoint,
            )
            # The pre-turn ledger and head bind the coder record that every
            # head-moving turn posts, accepted, degraded or synthesized (#2087).
            pre_turn_ledger = tuple(unresolved_items)
            pre_turn_head = str(pr_metadata.head_sha or "")
            if not pre_turn_head or pre_turn_head == "unknown":
                raise AgentLoopError(
                    f"PR #{pr_number}: the PR head is unknown, so the coder follow-up cannot "
                    "be bound to a head; no coder was dispatched."
                )
            coder_turn_started_at = datetime.datetime.now(datetime.timezone.utc)
            # Frozen at the coder acquisition (#1626); a repair launch cannot
            # repoint it, and evidence bounding never trims it.
            coder_turn_receipt_ids: frozenset[str] = frozenset()
            _followup_derived_risk_evidence = None
            _validate_coder_followup_response_by_mode = lambda mode, observations_mode, degraded_unacknowledged=False: lambda text, items=tuple(coder_followup_items), human_requirements=coder_requirements, owned_ids=reviewer_owned_requirement_ids, optional_ids=coder_optional_item_ids, resolved_ids=coder_resolved_item_ids, excluded_ids=coder_excluded_item_ids: _validate_followup_workdir_report(_validate_coder_followup_response(
                        text,
                        unresolved_items=items,
                        optional_item_ids=optional_ids,
                        resolved_item_ids=resolved_ids,
                        excluded_item_ids=excluded_ids,
                        human_requirements=coder_requirements, reviewer_owned_requirement_ids=owned_ids,
                        # New follow-ups require the v1 architecture contract.
                        required_architecture_impact_contract=1,
                        delivered_risk_test_matrix=(
                            approved_plan_context.risk_test_matrix_payload
                            if approved_plan_context is not None and approved_plan_context.matrix_available
                            else None
                        ),
                        delivered_risk_test_matrix_identity=(
                            approved_plan_context.risk_test_matrix_identity
                            if approved_plan_context is not None and approved_plan_context.matrix_available
                            else None
                        ),
                        required_risk_test_matrix_contract=(
                            1 if approved_plan_context is not None and approved_plan_context.matrix_available
                            else 0
                        ),
                        authoritative_test_observations=_current_test_turn_observations(runner),
                        execution_catalog=_current_test_turn_observations(runner),
                        delivered_risk_test_matrix_row_ids=(
                            approved_plan_context.risk_test_matrix_expected_row_ids
                            if approved_plan_context is not None and approved_plan_context.matrix_available
                            else None
                        ), architecture_status_mode=mode,
                        test_observations_mode=observations_mode, degraded_unacknowledged=degraded_unacknowledged,
                    ), config=config)
            coder_recovery = CoderFollowupRecovery(runner, config=config, pr_number=pr_number, pre_turn_head=pre_turn_head, ledger=pre_turn_ledger, coder_name=coder_name, record_round=round_number + 1, validator_factory=_validate_coder_followup_response_by_mode, human_requirements_context=coder_human_requirements_context,
                reviewer_owned_requirement_ids=reviewer_owned_requirement_ids, allowed_item_ids=(*repair_unresolved_item_ids, *coder_optional_item_ids, *coder_resolved_item_ids, *coder_excluded_item_ids), workdir=active_workdir(config), metadata_factory=bound_pr_metadata, qualification_checkpoint=qualification_checkpoint,
                observe_head=lambda: get_observed_pr_review_context(runner, config=config, pr_number=pr_number).metadata.head_sha, post_body=lambda body: post_pr_comment(runner, config=config, pr_number=pr_number, body=body))
            try:
                visual_run.coder_heads.add(pr_metadata.head_sha)
                coder_response = coder_recovery.run(lambda: _run_validated_agent(
                    runner,
                    agent=config.coder,
                    config=coder_config,
                    prompt=followup_prompt,
                    session_id=coder_session_id,
                    marker_description="<!-- AGENT_STATE: approved|blocking -->",
                    require_architecture_impact_contract=True,
                    architecture_document_paths=_architecture_document_paths_hook(runner, coder_config),
                    **_architecture_and_test_observation_mode_validators(_validate_coder_followup_response_by_mode),
                    usage_context=usage_context,
                    role="coder",
                    repair_expected_kind="coder_followup",
                    repair_surfaced_requirement_ids=coder_human_requirements_context.surfaced_requirement_ids,
                    repair_requires_direct_discussion_ack=coder_human_requirements_context.requires_direct_discussion_ack,
                    salvage_context=SalvageContext(
                        repo=config.repo,
                        issue_number=None if issue_context is None else issue_context.number,
                        scope=PR_FOLLOWUP_SALVAGE_SCOPE,
                        agent=config.coder,
                        run_id=usage_context.run_id,
                    ),
                    operation_description="PR feedback follow-up",
                ))
                coder_output = coder_response.text
                coder_session_id = coder_response.session_id
                coder_turn_receipt_ids = frozenset(
                    observation.receipt_id
                    for observation in coder_response.acquisition_test_observations
                    if isinstance(getattr(observation, "receipt_id", None), str)
                    and observation.receipt_id
                )
                latest_coder_output = coder_output
                public_comment, coder_render_kwargs = coder_output, None
                raw_structured_coder_response: str | None = None
                if isinstance(coder_response.marker_value, StructuredCoderFollowup):
                    raw_structured_coder_response = coder_output
                    if coder_response.marker_value.dropped_excluded_items:
                        log(config, f"Round {round_number}: {coder_name} listed excluded ledger item(s) "
                            + ", ".join(coder_response.marker_value.dropped_excluded_items) + "; dropped classifications")
                    if coder_response.marker_value.dropped_unknown_items:
                        log(config, f"Round {round_number}: {coder_name} listed unknown item ID(s) "
                            + ", ".join(coder_response.marker_value.dropped_unknown_items)
                            + "; dropped them and their notes from the follow-up")
                    if coder_response.marker_value.dropped_resolved_addressed_items:
                        dropped_names = ", ".join(
                            coder_response.marker_value.dropped_resolved_addressed_items
                        )
                        log(
                            config,
                            f"Round {round_number}: {coder_name} listed already-resolved item(s) "
                            f"{dropped_names} in addressed_items; dropped them from the follow-up",
                        )
                    if coder_response.marker_value.disputed_items:
                        unresolved_items = _apply_dispute_evidence(
                            unresolved_items,
                            disputed_items=coder_response.marker_value.disputed_items,
                            dispute_evidence=coder_response.marker_value.dispute_evidence,
                        )
                        disputed_names = ", ".join(coder_response.marker_value.disputed_items)
                        log(
                            config,
                            f"Round {round_number}: {coder_name} disputed item(s) {disputed_names} "
                            "with counter-evidence; will surface to human if reviewer still blocks",
                        )
                    public_comment = render_public_agent_comment(
                        kind="coder_followup",
                        parsed=coder_response.marker_value,
                        agent=config.coder,
                        prior_items=tuple(unresolved_items),
                        config=config,
                        model_used=coder_response.model_used,
                    )
                else:
                    validate_response_tests_within_workdir(
                        coder_output,
                        assigned_workdir=active_workdir(config),
                        dependency_hint=dependency_remedy(config, active_workdir(config)),
                    )
                    public_comment = normalize_freeform_signature(
                        coder_output, agent=config.coder, config=config, model_used=coder_response.model_used
                    )

                unresolved_items = _reconcile_human_requirements_ack_item(
                    unresolved_items,
                    coder_output=coder_output,
                    human_requirements=coder_requirements, human_requirements_degraded=coder_recovery.human_requirements_degraded,
                    source_round=round_number, reviewer_owned_requirement_ids=reviewer_owned_requirement_ids,
                )
                updated_pr_context = get_observed_pr_review_context(runner, config=config, pr_number=pr_number,
                    origin=diagnostic_origin(managed_ci),
                    issue_number=managed_ci_handoff.issue_number if managed_ci_handoff else None)
                unresolved_items = _advance_machine_obligations_for_head(
                    unresolved_items,
                    current_head_sha=updated_pr_context.metadata.head_sha,
                )
                # Reconcile the coder's assigned checkout with the freshly fetched
                # PR head before deriving any canonical evidence. The builder also
                # takes an independent stable snapshot, so a mismatch is retained
                # as non-verified evidence rather than discarding the PR handoff.
                assigned_worktree_head_after_followup = _read_assigned_workdir_head(
                    runner, config
                )
                if isinstance(coder_response.marker_value, StructuredCoderFollowup):
                    derived_followup, _followup_derived_risk_evidence = (
                        _derive_authenticated_risk_evidence_for_coder(
                            coder_response.marker_value,
                            approved_plan_context=approved_plan_context,
                            runner=runner,
                            assigned_workdir=active_workdir(config),
                            head_sha=updated_pr_context.metadata.head_sha,
                            # A semantic correction resumes this coder turn,
                            # so it carries the same guard (#1366).
                            config=dataclasses_replace(
                                config, coder_ci_dispatch_guard=coder_ci_guarded
                            ),
                            session_id=coder_response.session_id,
                            invocation_id=coder_response.acquisition_test_turn_id,
                            _closed_execution_catalog=coder_response.acquisition_test_observations,
                            _journal_observations=coder_response.acquisition_test_observations,
                            carry_forward=coder_carry_forward_inputs(  # same-head carry (#2229)
                                runner, latest_coder_metadata, head_sha=updated_pr_context.metadata.head_sha,
                                cwd=active_workdir(config)),
                            assigned_worktree_head=assigned_worktree_head_after_followup,
                            reauthenticate_head=lambda: get_observed_pr_review_context(
                                runner, config=config, pr_number=pr_number
                            ).metadata.head_sha,
                        )
                    )
                    coder_response = dataclasses_replace(
                        coder_response,
                        marker_value=derived_followup,
                    )
                local_test_evidence = render_followup_local_test_evidence(
                    runner, coder_response, latest_coder_metadata,
                    head=updated_pr_context.metadata.head_sha, cwd=active_workdir(config),
                )
                # The coder metadata record posted below is numbered one past the
                # loop round; the matrix-evidence anchor must use that number.
                coder_record_round = round_number + 1
                if isinstance(coder_response.marker_value, StructuredCoderFollowup):
                    log_declared_generalization(
                        coder_response.marker_value,
                        log=lambda message: log(config, message),
                        round_number=round_number,
                        agent=coder_name,
                        step_back_directed=bool(step_back_guidance),
                    )
                matrix_evidence_render_decision = None
                if (
                    isinstance(coder_response.marker_value, StructuredCoderFollowup)
                    and coder_response.marker_value.risk_test_matrix_evidence is not None
                ):
                    matrix_evidence_render_decision = resolve_matrix_evidence_render(
                        coder_response.marker_value.risk_test_matrix_evidence,
                        latest_coder_metadata,
                        coder_record_round,
                    )
                # The head this follow-up was dispatched against; persisted so the
                # head-unchanged framing below survives resume (#1034).
                followup_dispatch_head = (
                    pr_metadata.head_sha
                    if _is_followup_dispatch_head(pr_metadata.head_sha)
                    else None
                )
                head_unchanged_sha = (
                    followup_dispatch_head
                    if followup_dispatch_head is not None
                    and updated_pr_context.metadata.head_sha == followup_dispatch_head
                    else None
                )
                followup_bound_head = (
                    _followup_derived_risk_evidence.bound_head_sha
                    if isinstance(coder_response.marker_value, StructuredCoderFollowup)
                    and _followup_derived_risk_evidence is not None
                    else None
                )
                followup_coverage_assessment = (
                    final_risk_coverage_assessment(
                        coder_response.marker_value,
                        approved_plan_context=approved_plan_context,
                        workdir=active_workdir(config),
                        initial_head_sha=updated_pr_context.metadata.head_sha,
                        derived=_followup_derived_risk_evidence,
                    )
                    if isinstance(coder_response.marker_value, StructuredCoderFollowup)
                    else None
                )
                if isinstance(coder_response.marker_value, StructuredCoderFollowup):
                    # Kept so an oversized comment re-renders bounded from the same inputs (#2059).
                    coder_render_kwargs = dict(
                        kind="coder_followup",
                        parsed=coder_response.marker_value,
                        agent=config.coder,
                        prior_items=tuple(unresolved_items),
                        config=config,
                        model_used=coder_response.model_used,
                        local_test_evidence=local_test_evidence,
                        current_test_turn_id=coder_response.acquisition_test_turn_id,
                        matrix_evidence_render_decision=matrix_evidence_render_decision,
                        head_unchanged_sha=head_unchanged_sha,
                        coverage_assessment=followup_coverage_assessment,
                        evidence_bound_head=followup_bound_head,  # waived-row display (#2217)
                    )
                    public_comment = render_public_agent_comment(**coder_render_kwargs)
                elif head_unchanged_sha is not None:
                    public_comment = add_coder_followup_head_unchanged_notice(
                        public_comment, head_unchanged_sha
                    )
                # Carry the orchestrator's own rendering, never text re-parsed from a
                # comment that also holds coder prose (#1290).
                latest_coder_coverage_map = (
                    render_coverage_map(followup_coverage_assessment) or None
                )

                qualification_checkpoint = _machine_obligation_checkpoint(
                    unresolved_items,
                    previous_checkpoint=qualification_checkpoint, managed_contract=managed_ci,
                    current_head_sha=updated_pr_context.metadata.head_sha,
                    base_branch=updated_pr_context.metadata.base_branch or config.base,
                    allowed_rounds=allowed_rounds,
                    watch_failure_extension_used=watch_failure_extension_used,
                    watch_head_extension_used=watch_head_extension_used,
                    plan_digest=(
                        approved_plan_context.plan_hash
                        if approved_plan_context is not None else None
                    ),
                    requirements_digest=_qualification_digest(
                        tuple(requirement.requirement_id for requirement in human_requirements)
                    ),
                    acquisition_digest=_qualification_digest(reviewer_acquisition_contract),
                    scheduler_digest=_qualification_digest(
                        _scheduler_item_ledger_signature(unresolved_items)
                    ),
                )
                latest_coder_metadata = bound_pr_metadata(
                    flow="pr",
                    role="coder",
                    agent=coder_name,
                    round_number=coder_record_round,
                    subject=str(
                        followup_bound_head
                        or updated_pr_context.metadata.head_sha
                        or "unknown"
                    ),
                    prior_items=tuple(unresolved_items),
                    raw_structured_coder_response=raw_structured_coder_response,
                    local_test_evidence=local_test_evidence,
                    risk_test_matrix_evidence=(
                        coder_response.marker_value.risk_test_matrix_evidence.to_payload()
                        if isinstance(coder_response.marker_value, StructuredCoderFollowup)
                        and coder_response.marker_value.risk_test_matrix_evidence is not None
                        else None
                    ),
                    evidence_stall=evidence_stall_snapshot,
                    risk_test_matrix_capture_classification=(
                        capture_classification_payload(
                            _followup_derived_risk_evidence,
                            head_sha=str(
                                followup_bound_head
                                or updated_pr_context.metadata.head_sha
                                or "unknown"
                            ),
                        )
                        if isinstance(coder_response.marker_value, StructuredCoderFollowup)
                        and coder_response.marker_value.risk_test_matrix_evidence is not None
                        and _followup_derived_risk_evidence is not None
                        else None
                    ),
                    risk_test_matrix_evidence_full_round=(
                        matrix_evidence_render_decision.anchor_round
                        if matrix_evidence_render_decision is not None
                        else None
                    ),
                    risk_test_matrix_diagnostics=(
                        tuple(
                            diagnostic.to_payload()
                            for diagnostic in coder_response.marker_value.risk_test_matrix_diagnostics
                        )
                        if isinstance(coder_response.marker_value, StructuredCoderFollowup)
                        else ()
                    ),
                    compact_prior_summaries=tuple(pr_compact_prior_summaries),
                    model_used=coder_response.model_used,
                    acquisition_outcome=coder_response.acquisition_outcome,
                    acquisition_returncode=coder_response.acquisition_returncode,
                    scheduler_contract=(scheduler_contract.as_dict() if selective_policy else None),
                    reviewer_board_amendment_digest=(pr_amendment_digest if selective_policy else None),
                    scheduler_previous_sha=(pr_metadata.head_sha if selective_policy else None),
                    scheduler_current_sha=(
                        str(updated_pr_context.metadata.head_sha or "unknown")
                        if selective_policy else None
                    ),
                    scheduler_obligation_digest=(
                        hashlib.sha256(
                            repr(_scheduler_item_ledger_signature(unresolved_items)).encode("utf-8")
                        ).hexdigest()[:16]
                        if selective_policy else None
                    ),
                    scheduler_selected_reviewers=(
                        tuple(sorted(selected_reviewer_names))
                        if selective_policy else ()
                    ),
                    scheduler_paused_reviewers=(
                        scheduler_decision.paused_reviewers
                        if selective_policy and scheduler_decision is not None else ()
                    ),
                    scheduler_reasons=(
                        (
                            (scheduler_decision.reason, classification.reason)
                            if scheduler_decision is not None else ()
                        )
                        + (
                            ("external/unrecorded head advance requires full board",)
                            if external_recovery_full_board else ()
                        )
                    ) if selective_policy else (),
                    scheduler_final_sweep=(final_sweep if selective_policy else None),
                    scheduler_force_full=(scheduler_recorded_force_full if selective_policy else None),
                    scheduler_force_full_source=(
                        scheduler_recorded_force_full_source if selective_policy else None
                    ),
                    scheduler_calls_avoided=(scheduler_calls_avoided if selective_policy else None),
                    scheduler_phase=(scheduler_decision.phase if selective_policy and scheduler_decision is not None else None),
                    scheduler_primary_reviewer=(scheduler_contract.primary_reviewer if selective_policy else None),
                    scheduler_approved_reviewers=(
                        tuple(sorted(unchanged_head_approvals)) if selective_policy else ()
                    ),
                    scheduler_active_owners=(scheduler_decision.active_owners if selective_policy and scheduler_decision is not None else ()),
                    scheduler_scope_digest=(hashlib.sha256(repr(classification.changed_paths).encode("utf-8")).hexdigest()[:16] if selective_policy else None),
                    qualification_checkpoint=qualification_checkpoint,
                    followup_dispatch_head=followup_dispatch_head,
                    uncited_acquisition_receipts=acquisition_uncited_receipts(
                        coder_response.marker_value, coder_turn_receipt_ids
                    ),
                    step_back_entries=step_back_entries, **coder_recovery.metadata_fields(),
                    **_test_observation_degradation_fields(coder_response.marker_value),
                    **_architecture_metadata_fields(
                        config, result=coder_response.marker_value
                    ),
                )
            except PrHeadObservationError:
                raise
            except AgentLoopError as coder_followup_error:
                if coder_ci_guarded:
                    # A rejected guarded turn never reaches the normal coder
                    # comment's audit note, so its dispatch backstop publishes
                    # here on its own (#1366); a head-moving rejection's
                    # degraded or synthesized coder record is separate (#2087).
                    publish_rejected_coder_turn_dispatch_audit(
                        runner,
                        config,
                        pr_number=pr_number,
                        branch=pr_metadata.head_branch,
                        head_shas=(pre_turn_head,),
                        turn_started_at=coder_turn_started_at,
                        orchestrator_dispatches=_managed_v1_dispatch_records(managed_ci),
                    )
                # A head-moving rejection already posted its degraded or
                # synthesized coder record, and a failure after an accepted turn
                # that pushed gets a synthesized one here; an unchanged head
                # writes nothing.  The original error always surfaces (#2087).
                coder_recovery.record_failed_push(coder_followup_error)
                raise
            coder_dispatch_audit_note = ""
            if coder_ci_guarded:
                # Backstop for a dispatch that bypassed the gh guard, run after
                # the turn's last coder continuation (semantic correction)
                # so its dispatches are covered too: a visible,
                # non-authoritative diagnostic, never qualification, and never
                # a round blocker (#1366).
                coder_dispatch_audit_note = coder_turn_dispatch_audit_note(
                    runner,
                    config,
                    branch=updated_pr_context.metadata.head_branch or pr_metadata.head_branch,
                    head_shas=(pre_turn_head, updated_pr_context.metadata.head_sha),
                    turn_started_at=coder_turn_started_at,
                    orchestrator_dispatches=_managed_v1_dispatch_records(managed_ci),
                )
            # An untransportable record gets a metadata-free notice and stops (#2153).
            bounded_coder_comment = coder_recovery.bound(lambda: bounded_coder_round_comment(
                public_comment, latest_coder_metadata, pr_number=pr_number,
                head_sha=updated_pr_context.metadata.head_sha, audit_note=coder_dispatch_audit_note,
                render_kwargs=coder_render_kwargs, freeform_text=coder_output, **coder_recovery.budget_kwargs(),
                evidence_heads=lambda: admitted_evidence_heads(runner, config, pr_number, pr_comments,
                                                               pre_turn_head, updated_pr_context.metadata.head_sha),
            ))
            coder_recovery.post(lambda: post_pr_comment(runner, config=config, pr_number=pr_number, body=bounded_coder_comment.posted_body))
            latest_coder_metadata, latest_coder_output, unresolved_items, coder_response_discarded = coder_recovery.adopt(bounded_coder_comment, latest_coder_metadata, latest_coder_output, unresolved_items)
            if coder_response_discarded:  # a claim-free synthesized record: none of its claims count (#2086)
                latest_coder_coverage_map = None
            elif isinstance(coder_response.marker_value, StructuredCoderFollowup):  # fix history only for the posted record
                pr_finding_history.record_fix(coder_response.marker_value, published_round=coder_record_round, agent=coder_name)
            if managed_ci is not None and managed_ci.origin == "source-managed" and managed_ci.protection_mode != "strict":
                predecessor, successor = pr_metadata.head_sha, updated_pr_context.metadata.head_sha
                if predecessor and successor and predecessor != successor:
                    publish_source_continuity(runner, config=config, pr_number=pr_number,
                        predecessor_head=predecessor, new_head=successor, round_number=round_number)
            if managed_ci_handoff is not None and managed_ci is not None and managed_ci.issue_created_pr:
                predecessor_head = pr_metadata.head_sha
                new_head = updated_pr_context.metadata.head_sha
                if predecessor_head and new_head and predecessor_head != new_head:
                    round_comment_ids = find_actor_round_metadata_comment_ids(
                        runner,
                        config=config,
                        pr_number=pr_number,
                        actor_login=managed_ci_handoff.trusted_actor_login,
                        actor_id=managed_ci_handoff.trusted_actor_id,
                        predecessor_head=predecessor_head,
                        new_head=new_head,
                        round_number=round_number,
                        after_comment_id=(
                            managed_ci_handoff.authorization_comment_id or 0
                        ),
                        # A fresh grant may sit on the stranded head of a
                        # rejected coder follow-up; let correlation verify
                        # that exact recovery chain (#1367).
                        **rejected_recovery_correlation_inputs(
                            runner, config=config, handoff=managed_ci_handoff
                        ),
                    )
                    managed_ci_handoff = publish_issue_created_continuity_authorization(
                        runner, config=config, handoff=managed_ci_handoff, predecessor_head=predecessor_head,
                        new_head=new_head, round_comment_ids=round_comment_ids,
                    )
                    authenticated_managed_resume = AuthenticatedManagedResume(
                        origin="issue-created",
                        lifecycle=managed_ci_handoff.lifecycle,
                        issue_created_handoff=managed_ci_handoff,
                        override_nonce=managed_ci_handoff.override_nonce,
                    )
            previous_head = pr_metadata.head_sha
            last_dispatch_head = previous_head
            log(
                config,
                _coder_followup_head_log(
                    round_number,
                    coder_name,
                    previous_head,
                    updated_pr_context.metadata.head_sha,
                ),
            )
            pre_review_test_pending = True
            if external_recovery_full_board:
                # The recovered external head was not reviewed by this run;
                # keep the next candidate's full-board review requirement
                # across an interruption without latching normal broad paths.
                final_sweep_pending = True
            resumed_round = None
            # The result snapshot predates the coder publication. Capture
            # eligibility must see that publication on the very next pass.
            prefetched_pr_context = (
                get_observed_pr_review_context(runner, config=config, pr_number=pr_number)
                if any(item.converted_row_id for item in latest_coder_metadata.prior_items)
                # A carried dispute's release reads requirements and dispute
                # times from one fresh admitted snapshot per round (#2025).
                or carries_dispute(unresolved_items)
                else updated_pr_context
            )

        raise AgentLoopError(
            f"Reached max rounds ({config.max_rounds}) for PR #{pr_number}; human review required."
            + _sub_item_progress_block(
                unresolved_items,
                round_number=config.max_rounds,
                window=config.no_progress_rounds,
            )
        )
    finally:
        cleanup_failure: AgentLoopError | None = None
        active_exception = sys.exc_info()[1]
        explain_pr_head_recovery(active_exception, config, origin=diagnostic_origin(managed_ci), issue_number=getattr(managed_ci_handoff, "issue_number", None))
        preserve_issue_created_suppression = _preserve_issue_created_managed_suppression(
            managed_ci,
            active_exception=active_exception,
        )
        if preserve_issue_created_suppression:
            log(
                config,
                f"PR #{pr_number}: retaining `{MANAGED_LABEL}` after interrupted managed run; "
                + _interrupted_managed_resume_hint(
                    pr_number=pr_number,
                    # Only authenticated or explicit issue scopes; a linked
                    # issue inferred from PR body text never names a command.
                    issue_number=(
                        managed_ci_handoff.issue_number
                        if managed_ci_handoff is not None
                        else config.managed_ci_issue_number or managed_ci_issue_number
                    ),
                    issue_context=issue_context,
                    parent_issue_context=parent_issue_context,
                ),
            )
        try:
            if (
                managed_ci is not None
                and not managed_ci_qualified
                and not preserve_issue_created_suppression
            ):
                should_release = (
                    managed_ci.adopted_existing_pr
                    or managed_ci.origin in {"issue-created", "source-managed"}
                    or config.managed_ci
                )
                if should_release and not release_adopted_managed_ci(
                    runner,
                    config=config,
                    pr_number=pr_number,
                    contract=managed_ci,
                    force=config.managed_ci,
                ):
                    message = f"PR #{pr_number}: unable to release invocation-owned managed-CI label"
                    diagnostic = managed_ci.release_diagnostic
                    if config.managed_ci:
                        cleanup_failure = AgentLoopError(
                            message + "; the PR remains suppressed and requires manual label removal."
                            + diagnostic
                        )
                    log(config, message + diagnostic)
        finally:
            if pr_board_stamp_token is not None:
                reset_human_checks_stamp(human_checks_token)
                reset_pr_board_stamp(pr_board_stamp_token)
            _end_run_telemetry(runner, telemetry_token)
        if owned_usage_context:
            _persist_usage_summary(config, usage_context)
        if cleanup_failure is not None:
            if active_exception is not None:
                # Preserve the original failure while making cleanup failure
                # visible in its traceback. Usage accounting above must run
                # even when label cleanup also fails.
                active_exception.add_note(str(cleanup_failure))
            else:
                raise cleanup_failure
        elif active_exception is None and closing_contract is not None and config.keep_open_issue_number is not None:
            print(f"Issue #{config.keep_open_issue_number} stays open: PR #{pr_number} only refers to it.")


from .pr_loop_plumbing import _ManagedRerunContinue, MANAGED_PUBLISHED_FAILURE_RECOVERY
from .pr_loop_plumbing import _route_managed_plumbing_outcome as _route_plumbing


def _route_managed_plumbing_outcome(runner, **kwargs):
    return _route_plumbing(runner, sys.modules[__name__], **kwargs)
