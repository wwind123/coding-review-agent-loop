"""Coder/plan response validators and human-requirement checks.

Extracted from ``orchestrator.py`` as a pure move (#1181, #1193); the
orchestrator re-exports every name defined here.
"""

from __future__ import annotations

from .terminal_diagnostics import terminal_response_diagnostic

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, is_dataclass, replace as dataclasses_replace
from pathlib import Path
from typing import TypeVar
from .agents.registry import run_agent_result
from .config import AgentLoopConfig
from .errors import (
    CheckoutVerificationError,
    AgentLoopError,
    IncompleteHumanRequirementDispositionsError,
    ReportWorkdirRefusal,
    NonRepairableEvidenceRejection,
    TESTS_RUN_WORKDIR_REASON,
    SemanticPatchPayloadRejection,
    SemanticPatchUnknownPriorItemDispositionError,
    UnknownPriorItemDispositionError,
    prior_item_disposition_guidance,
)
from .human_requirement_dispositions import complete_human_requirement_disposition_error
from .github import (
    IssueContext,
    PullRequestReviewContext,
    HumanReviewRequirement,
    deduplicate_human_requirements,
    post_issue_comment,
    validate_open_pr,
)
from .logging import log
from .prompt_support import (
    _coder_managed_ci_dispatch_guidance,
    render_coder_human_requirements_prompt_context,
)
from .protocol import (
    ApprovedFollowups,
    ExecutionStrategyRecommendation,
    PlanReviewItems,
    ReviewItemDisposition,
    StructuredCoderFollowup,
    StructuredIssueImplementation,
    StructuredPlanState,
    StructuredPlanRevision,
    PlanRevisionPatch,
    parse_plan_revision_patch,
    StructuredTaskResult,
    UnresolvedReviewItem,
    human_requirements_resolved,
    is_clarification_request,
    parse_agent_state,
    parse_pr_number,
    validate_human_requirements_acknowledgement,
    validate_human_requirement_dispositions,
    validate_structured_coder_followup,
    validate_structured_human_requirements_acknowledgement,
    validate_structured_issue_implementation,
    validate_structured_plan_state,
    validate_structured_plan_revision,
    validate_structured_plan_revision_patch,
    validate_structured_task_result,
)
from .protocol_risk import (
    DerivedRiskEvidenceResult,
    PostAuthClaimDiagnostic,
    SemanticRiskCoverageClaims,
    DEGRADED_ROW_CLAIM_DIAGNOSTIC,
    UNAPPROVED_ROW_CLAIM_DIAGNOSTIC,
    derive_risk_test_matrix_evidence,
    semantic_risk_claim_schema_text,
)
from .runner import Runner
from .risk_coverage_map import (
    CommittedTree,
    CoverageAssessment,
    check_coverage_map,
    coverage_map_applies,
)
from .local_test_evidence import (
    apply_clearing_verdicts, reconcile_test_observations, stable_tracked_tree_snapshot,
)
from .workdirs import active_workdir
from .worktree_hints import dependency_remedy
from .workdir_guard import (
    validate_response_tests_within_workdir,
    command_is_admissible_evidence,
    command_targets_outside_workdir,
    partition_reported_tests_by_workdir,
    validate_test_observation_citations_within_workdir,
)
from .comment_rendering import normalize_freeform_signature, render_public_agent_comment
from .followups import _approved_followup_from_unresolved_item, _dedupe_approved_followups
from .round_metadata import (
    ApprovedPlanContext,
    PostedRoundRecord,
    RequirementsContext,
)
from .agent_failure import ValidatedAgentResponse
from .architecture_contract import (
    _VALIDATION_TEST_TURN_CONTEXT,
    _TerminalNoPrImplementation,
    architecture_impact_contract_unsatisfied,
)


@dataclass(frozen=True)
class ResolvedExecution:
    """The single post-approval routing decision.

    ``requested_policy`` records the caller's intent, while ``action`` is the
    canonical downstream action.  In particular, ``auto`` is never itself a
    topology or dispatch mode after this boundary.
    """

    requested_policy: str
    action: str
    strategy: str | None
    recommendation: ExecutionStrategyRecommendation | None

    @property
    def is_automatic(self) -> bool:
        return self.requested_policy == "auto"


def _validate_issue_implementation_contract(
    parsed: StructuredIssueImplementation,
    *,
    human_requirements,
) -> None:
    prompt_context = render_coder_human_requirements_prompt_context(
        human_requirements,
        requirement_scope="implementation requirements",
        full_omission_fallback="Fetch the issue discussion directly before implementing.",
    )
    try:
        validate_human_requirement_dispositions(
            parsed.human_requirement_dispositions,
            surfaced_requirement_ids=prompt_context.surfaced_requirement_ids,
            context="issue_implementation.human_requirement_dispositions",
        )
    except IncompleteHumanRequirementDispositionsError as exc:
        raise complete_human_requirement_disposition_error(
            exc, surfaced_requirement_ids=prompt_context.surfaced_requirement_ids,
            human_requirements=human_requirements,
        ) from exc
    validate_structured_human_requirements_acknowledgement(
        parsed.human_requirements.addressed_ids,
        dispositions=parsed.human_requirement_dispositions,
        checked_discussion_directly=parsed.human_requirements.checked_discussion_directly,
        surfaced_requirement_ids=prompt_context.surfaced_requirement_ids,
        requires_direct_discussion_ack=prompt_context.requires_direct_discussion_ack,
    )


def _implementation_terminal_diagnostic(result, text: str, *, repo: str) -> str:
    """Describe an already-selected terminal result without authenticating a PR."""
    parsed = result.parsed if isinstance(result, _TerminalNoPrImplementation) else result
    return terminal_response_diagnostic(text, repo=repo, parsed=parsed, terminal=True)


def _validate_issue_implementation_response(
    text: str,
    *,
    human_requirements,
    require_architecture_impact: bool = False,
    delivered_risk_test_matrix: object = None,
    delivered_risk_test_matrix_identity: str | None = None,
    require_risk_test_matrix_contract: bool = False,
    authoritative_test_observations=None,
    delivered_risk_test_matrix_row_ids=None,
    execution_catalog=None,
    architecture_status_mode: str,
    test_observations_mode: str = "degrade",
) -> StructuredIssueImplementation | _TerminalNoPrImplementation:
    """Validate an implementation result and isolate the terminal no-PR path."""
    if is_clarification_request(text):
        return _TerminalNoPrImplementation("clarification")
    surfaced_requirement_ids = render_coder_human_requirements_prompt_context(
        human_requirements,
        requirement_scope="implementation requirements",
        full_omission_fallback="Fetch the issue discussion directly before implementing.",
    ).surfaced_requirement_ids
    try:
        parsed = validate_structured_issue_implementation(
            text,
            # Unsurfaced dispositions are dropped before any decision (#2114).
            surfaced_requirement_ids=surfaced_requirement_ids,
            required_architecture_impact_contract=(1 if require_architecture_impact else 0),
            delivered_risk_test_matrix=delivered_risk_test_matrix,
            delivered_risk_test_matrix_identity=delivered_risk_test_matrix_identity,
            required_risk_test_matrix_contract=(1 if require_risk_test_matrix_contract else 0),
            authoritative_test_observations=authoritative_test_observations,
            delivered_risk_test_matrix_row_ids=delivered_risk_test_matrix_row_ids,
            execution_catalog=execution_catalog,
            architecture_status_mode=architecture_status_mode,
            test_observations_mode=test_observations_mode,
        )
    except IncompleteHumanRequirementDispositionsError as exc:
        # One re-ask names every missing ID with its text (#2257).
        raise complete_human_requirement_disposition_error(
            exc, surfaced_requirement_ids=surfaced_requirement_ids,
            human_requirements=human_requirements,
        ) from exc
    if parsed is None:
        raise AgentLoopError(
            "Issue implementation response must use the required structured `issue_implementation` format."
        )
    _validate_issue_implementation_contract(parsed, human_requirements=human_requirements)
    return parsed


def _current_test_turn_observations(runner: Runner) -> tuple[object, ...]:
    """Return the closed invocation-local catalog, never the cumulative journal."""
    validation_context = _VALIDATION_TEST_TURN_CONTEXT.get()
    if validation_context is not None and validation_context[0] is runner:
        return validation_context[2]
    turn_id = getattr(runner, "latest_test_turn_id", None)
    if not isinstance(turn_id, str) or not turn_id:
        return ()
    current = getattr(runner, "current_test_turn_observations", None)
    if callable(current):
        observations = tuple(current())
    else:
        observations = tuple(runner.local_test_observations())

    def observation_turn_id(observation: object) -> object:
        if isinstance(observation, Mapping):
            return observation.get("turn_id")
        return getattr(observation, "turn_id", None)

    return tuple(
        observation for observation in observations
        if observation_turn_id(observation) == turn_id
    )


def _other_turn_observations(runner: Runner, invocation_id: str | None) -> tuple[object, ...]:
    """Live rows of this process that belong to another turn (#2268)."""
    observations = getattr(runner, "local_test_observations", None)
    if invocation_id is None or not callable(observations):
        return ()
    return tuple(
        observation for observation in observations()
        if (
            observation.get("turn_id") if isinstance(observation, Mapping)
            else getattr(observation, "turn_id", None)
        ) != invocation_id
    )


def _admissible_evidence_observations(
    observations: Sequence[object],
    *,
    assigned_workdir: Path,
    selectable: bool = True,
) -> tuple[object, ...]:
    """Drop broker runs that targeted paths outside the assigned checkout.

    The broker confines ``cwd`` but not test operands, so a run of a clean
    base-branch baseline can carry a valid selector. It stays visible as
    context, but can never back a risk-matrix citation (#991).

    ``selectable=True`` filters the execution catalog: anything the guard
    cannot prove in-checkout is dropped.  ``selectable=False`` filters the
    failure journal: only runs proven to target another location are dropped,
    so an unvalidatable failure still degrades the rows it would affect.
    """

    def keep(command: str | tuple[str, ...], executed: tuple[str, ...]) -> bool:
        if selectable:
            return command_is_admissible_evidence(
                command, assigned_workdir=assigned_workdir, executed_argv=executed or None
            )
        return not command_targets_outside_workdir(
            command, assigned_workdir=assigned_workdir, executed_argv=executed or None
        )

    def argv(observation: object) -> object:
        if isinstance(observation, Mapping):
            return observation.get("argv", observation.get("command", ()))
        return getattr(observation, "command", ())

    def executed_argv(observation: object) -> tuple[str, ...]:
        # The exact spawned target the runner froze (#1294); live-only.
        raw = (
            observation.get("executed_command")
            if isinstance(observation, Mapping)
            else getattr(observation, "executed_command", ())
        )
        if isinstance(raw, Sequence) and not isinstance(raw, str):
            return tuple(str(item) for item in raw)
        return ()

    kept: list[object] = []
    for observation in observations:
        command = argv(observation)
        executed = executed_argv(observation)
        if isinstance(command, str):
            admissible = keep(command, executed)
        elif isinstance(command, Sequence):
            admissible = keep(tuple(str(item) for item in command), executed)
        else:
            admissible = not selectable
        if admissible:
            kept.append(observation)
    return tuple(kept)


def _safe_execution_handle_catalog(observations: Sequence[object]) -> tuple[dict[str, object], ...]:
    """Project correction context without exposing receipt authority."""
    catalog: list[dict[str, object]] = []
    for observation in observations:
        execution_ref = getattr(observation, "execution_ref", None)
        if not isinstance(execution_ref, str) or not execution_ref:
            continue
        attribution = getattr(observation, "attribution", None)
        if isinstance(attribution, Mapping):
            attribution_state = attribution.get("state")
        else:
            attribution_state = getattr(attribution, "state", None)
        caveats = getattr(observation, "caveats", ())
        catalog.append({
            "execution_ref": execution_ref,
            "outcome": getattr(observation, "outcome", "unknown"),
            "provenance": getattr(observation, "provenance", "unknown"),
            "attribution_state": attribution_state or "unknown",
            "caveats": [str(item) for item in tuple(caveats)[:4]],
        })
    return tuple(catalog)


def _post_auth_correction_prompt(
    parsed: StructuredIssueImplementation | StructuredCoderFollowup,
    *,
    matrix_row_ids: Sequence[str],
    diagnostics: Sequence[PostAuthClaimDiagnostic],
    execution_catalog: Sequence[Mapping[str, object]],
    include_coverage_map: bool = False,
    managed_ci_dispatch_guard: bool = False,
) -> str:
    return (
        "The orchestrator authenticated the PR, then found a bounded semantic "
        "coverage defect. This is a claims-only correction in the same coder "
        "session; do not change code, PR identity, reviewer-item classifications, "
        "human-requirement fields, summary, or any other coder-owned fact. Return "
        "the same structured response kind and correct only "
        "`risk_test_matrix_claims`. Do not emit canonical evidence, matrix "
        "identities, canonical rows, receipt IDs, citations, mappings, statuses, "
        "or envelope bookkeeping. Use only approved row IDs and handles in the "
        "closed catalog below; a missing claim is allowed when no admissible "
        "execution exists. Command strings and handles outside this catalog "
        "are dropped and leave the row unverified, so omit a claim that has no "
        "admissible handle instead of inventing one. "
        + semantic_risk_claim_schema_text(include_coverage_map=include_coverage_map)
        + (
            " You may correct only `risk_test_matrix_claims` (selectors and "
            "facts, including `test_level`); do not add, remove, or alter "
            "`risk_test_matrix_coverage_gaps` or any other coder field."
            if include_coverage_map
            else ""
        )
        + " If you cannot truthfully state a fact, leave it empty rather than "
        "inventing it; the row then stays unverified.\n\n"
        # The correction resumes the guarded coder session (#1366).
        + _coder_managed_ci_dispatch_guidance(managed_ci_dispatch_guard)
        + f"Response kind: {parsed.kind}\n"
        f"Approved enforceable row IDs: {json.dumps(list(matrix_row_ids))}\n"
        f"Post-authentication diagnostics: {json.dumps([item.to_payload() for item in diagnostics])}\n"
        f"Closed execution-handle catalog: {json.dumps(list(execution_catalog))}\n"
    )


def _parse_fresh_correction_claims(
    text: str,
    original: StructuredIssueImplementation | StructuredCoderFollowup,
    *,
    row_ids: Sequence[str],
    execution_catalog: Sequence[object],
) -> StructuredIssueImplementation | StructuredCoderFollowup | None:
    # Only the claim set is taken from the candidate; the authenticated
    # response already passed the live, context-dependent checks.  So this
    # reader is context-free and never re-applies them (#2114): an approved
    # follow-up or a PR beside an unsurfaced blocked disposition still yields
    # its corrected claims.
    if isinstance(original, StructuredIssueImplementation):
        candidate = validate_structured_issue_implementation(
            text,
            architecture_status_mode="legacy",
            delivered_risk_test_matrix_row_ids=row_ids,
            execution_catalog=execution_catalog,
            historical_decode=True,
        )
    else:
        candidate = validate_structured_coder_followup(
            text,
            architecture_status_mode="legacy",
            delivered_risk_test_matrix_row_ids=row_ids,
            execution_catalog=execution_catalog,
            historical_decode=True,
        )
    if candidate is None or candidate.kind != original.kind:
        return None
    # The correction continuation is not a second coder handoff. Preserve all
    # coder-owned facts from the authenticated response and accept only its
    # newly validated semantic claim set.  Claims the original response lost
    # to an unapproved row (#920) or any other row-ID defect (#926) stay on
    # the audit record even when the correction omits them.
    claims = candidate.risk_test_matrix_claims
    original_claims = original.risk_test_matrix_claims
    original_dropped = original_claims.dropped_row_ids if original_claims is not None else ()
    original_degradations = original_claims.degradations if original_claims is not None else ()
    original_exact_ids = (
        original_claims.unapproved_claim_row_ids if original_claims is not None else ()
    )
    if original_dropped or original_degradations:
        claims = claims or SemanticRiskCoverageClaims()
        # Each drop is its own audit record, so records are concatenated, not
        # deduplicated; the correction's records are relabeled so a drop at
        # the same index in both responses keeps a distinct position.
        relabeled = {
            record: dataclasses_replace(
                record, element_path=f"correction.{record.element_path}"
            )
            for record in claims.degradations
        }
        claims = dataclasses_replace(
            claims,
            dropped_row_ids=tuple(dict.fromkeys((*original_dropped, *claims.dropped_row_ids))),
            degradations=(
                *original_degradations,
                *(relabeled[record] for record in claims.degradations),
            ),
            unapproved_claim_row_ids=(
                *original_exact_ids,
                *(
                    (relabeled.get(record, record), row_id)
                    for record, row_id in claims.unapproved_claim_row_ids
                ),
            ),
        )
    # A re-claim the parser dropped from the original response (#2229) stays
    # barred from carry-forward even when the correction omits that row, and
    # an unattributed dropped original claim still carries nothing.  A claim
    # that survived parsing is the correction's to replace or withdraw.
    original_attempted = (
        tuple(
            row_id for row_id in original_claims.attempted_row_ids
            if row_id not in {claim.row_id for claim in original_claims.claims}
        )
        if original_claims is not None else ()
    )
    original_unattributed = (
        original_claims.unattributed_claim_attempt if original_claims is not None else False
    )
    if original_attempted or original_unattributed:
        claims = claims or SemanticRiskCoverageClaims()
        claims = dataclasses_replace(
            claims,
            attempted_row_ids=tuple(dict.fromkeys((*original_attempted, *claims.attempted_row_ids))),
            unattributed_claim_attempt=original_unattributed or claims.unattributed_claim_attempt,
        )
    return dataclasses_replace(
        original,
        risk_test_matrix_claims=claims,
        risk_test_matrix_evidence=None,
        risk_test_matrix_diagnostics=(),
    )


_NON_ACTIONABLE_RISK_DIAGNOSTICS = frozenset({
    "missing-claim",
    "unsuperseded-journal-failure",
    # Issue #2229: re-selecting a census-limited receipt cannot make it
    # admissible, and a carried row needs no new claim.
    "census-limited-execution",
    "carried-forward-claim",
    UNAPPROVED_ROW_CLAIM_DIAGNOSTIC,
    DEGRADED_ROW_CLAIM_DIAGNOSTIC,
})


def coder_carry_forward_inputs(
    runner: Runner, metadata: object, *, head_sha: str | None, cwd: Path,
) -> dict[str, object] | None:
    """Carry-forward inputs from the previous coder record bound to ``head_sha`` (#2229).

    ``None`` (carry nothing) when the record is absent, bound to another head,
    has no derived evidence, or the cumulative journal cannot be built.
    """
    try:
        if (
            metadata is None or not head_sha or getattr(metadata, "role", None) != "coder"
            or getattr(metadata, "subject", None) != head_sha
            or not isinstance(getattr(metadata, "risk_test_matrix_evidence", None), Mapping)
        ):
            return None
        journal = runner.cumulative_reconciled_observations(
            current_head=head_sha, cwd=cwd,
            prior_local_test_evidence=getattr(metadata, "local_test_evidence", None),
        )
    except Exception:  # noqa: BLE001 - carry-forward fails closed
        return None
    return {
        "prior_risk_evidence": metadata.risk_test_matrix_evidence,  # type: ignore[attr-defined]
        "prior_risk_diagnostics": tuple(getattr(metadata, "risk_test_matrix_diagnostics", ()) or ()),
        "prior_head": head_sha,
        "prior_round": getattr(metadata, "round_number", None),
        "carry_forward_journal": journal,
        # Kept (outside ``_CARRY_FORWARD_KEYS``) so the journal can be rebuilt
        # after a correction turn that captured new receipts.
        "prior_local_test_evidence": getattr(metadata, "local_test_evidence", None),
    }


def _refreshed_carry_forward(
    carry_forward: Mapping[str, object] | None, runner: Runner, *, head_sha: str | None, cwd: Path,
) -> Mapping[str, object] | None:
    """Rebuild the carry journal after any correction invocation (#2229).

    A receipt the correction turn captured (for example a new failure) must
    veto carrying, so the cumulative journal is rebuilt from every live
    observation.  The closed selector catalog is untouched.  A rebuild that
    fails carries nothing.
    """
    if carry_forward is None:
        return None
    try:
        journal = runner.cumulative_reconciled_observations(
            current_head=head_sha, cwd=cwd,
            prior_local_test_evidence=carry_forward.get("prior_local_test_evidence"),  # type: ignore[arg-type]
        )
    except Exception:  # noqa: BLE001 - carry-forward fails closed
        return None
    return {**carry_forward, "carry_forward_journal": tuple(journal)}


_CARRY_FORWARD_KEYS = frozenset({
    "prior_risk_evidence", "prior_risk_diagnostics", "prior_head", "prior_round", "carry_forward_journal",
})


def assess_risk_coverage_map(
    parsed: StructuredIssueImplementation | StructuredCoderFollowup,
    *,
    approved_plan_context: ApprovedPlanContext | None,
    workdir: Path,
    head_sha: str | None,
) -> CoverageAssessment | None:
    """Run the deterministic coverage-map check for one pinned PR head (#1290).

    Returns ``None`` when the plan has no applicable delivered matrix, so those
    plans are unaffected.  The tree is pinned to ``head_sha`` (the authenticated
    PR head, never local HEAD); an unavailable commit yields an ``unverified``
    assessment rather than a vacuous pass.
    """
    if not coverage_map_applies(approved_plan_context):
        return None
    claims = parsed.risk_test_matrix_claims
    gaps = parsed.risk_test_matrix_coverage_gaps
    return check_coverage_map(
        approved_plan_context.risk_test_matrix_payload,
        enforceable_row_ids=approved_plan_context.risk_test_matrix_expected_row_ids,
        claims=claims.claims if claims is not None else (),
        gaps=gaps.gaps if gaps is not None else (),
        tree=CommittedTree.resolve(workdir, head_sha),
    )


def final_risk_coverage_assessment(
    parsed: StructuredIssueImplementation | StructuredCoderFollowup,
    *,
    approved_plan_context: ApprovedPlanContext | None,
    workdir: Path,
    initial_head_sha: str | None,
    derived: DerivedRiskEvidenceResult | None = None,
) -> CoverageAssessment | None:
    """Assess the final post-correction claims at the head derivation bound to.

    The head is carried explicitly from derivation (``bound_head_sha``), never
    re-read from the remote, so a later push cannot silently rebind the map.
    """
    if not coverage_map_applies(approved_plan_context):
        return None
    head = (
        derived.bound_head_sha
        if derived is not None and derived.bound_head_sha is not None
        else initial_head_sha
    )
    return assess_risk_coverage_map(
        parsed,
        approved_plan_context=approved_plan_context,
        workdir=workdir,
        head_sha=head,
    )


def _derive_authenticated_risk_evidence_for_coder(
    parsed: StructuredIssueImplementation | StructuredCoderFollowup,
    *,
    approved_plan_context: ApprovedPlanContext | None,
    runner: Runner,
    assigned_workdir: Path,
    head_sha: str | None,
    config: AgentLoopConfig | None = None,
    session_id: str | None = None,
    reauthenticate_head: Callable[[], str | None] | None = None,
    invocation_id: str | None = None,
    assigned_worktree_head: str | None = None,
    _closed_execution_catalog: Sequence[object] | None = None,
    _journal_observations: Sequence[object] | None = None,
    _earlier_turn_observations: Sequence[object] | None = None,
    _correction_attempted: bool = False,
    carry_forward: Mapping[str, object] | None = None,
) -> tuple[StructuredIssueImplementation | StructuredCoderFollowup, DerivedRiskEvidenceResult | None]:
    """Attach canonical evidence only after the PR head is authenticated.

    The broker catalog and the evidence journal have different trust roles.
    The journal can retain bounded history for aggregate failure handling, but
    semantic selectors must resolve only through the closed catalog belonging
    to the response being acquired.  The private correction arguments make
    that boundary stable across the one permitted post-authentication repair
    continuation, whose own broker observations must not silently become
    selectors for the original response.

    ``carry_forward`` (issue #2229) holds the previous same-head coder
    record's ``prior_risk_evidence``, ``prior_risk_diagnostics``,
    ``prior_head`` and ``prior_round`` plus the cumulative reconciled
    ``carry_forward_journal``; after every correction invocation, including
    one that raises, returns an invalid response or loses the head, the
    journal is rebuilt so receipts that turn captured can veto carrying.
    """
    if approved_plan_context is None or not approved_plan_context.matrix_available:
        return parsed, None
    matrix_payload = approved_plan_context.risk_test_matrix_payload
    identity = approved_plan_context.risk_test_matrix_identity
    if matrix_payload is None or identity is None:
        return parsed, None
    bound_invocation_id = invocation_id or runner.latest_test_turn_id
    closed_catalog = (
        tuple(_closed_execution_catalog)
        if _closed_execution_catalog is not None
        else _current_test_turn_observations(runner)
    )
    journal_observations = (
        tuple(_journal_observations)
        if _journal_observations is not None
        else tuple(
            observation
            for observation in runner.local_test_observations()
            if bound_invocation_id is None
            or (
                observation.get("turn_id")
                if isinstance(observation, Mapping)
                else getattr(observation, "turn_id", None)
            ) == bound_invocation_id
        )
    )
    closed_catalog = _admissible_evidence_observations(
        closed_catalog, assigned_workdir=assigned_workdir
    )
    journal_observations = _admissible_evidence_observations(
        journal_observations, assigned_workdir=assigned_workdir, selectable=False
    )
    # Issues #2268, #2290: rows of other turns only judge the divergence label
    # of a current pass; they are never selectable and never enter the journal.
    # Frozen before any correction, whose own runs must not add authority.
    earlier_observations = (
        tuple(_earlier_turn_observations)
        if _earlier_turn_observations is not None
        else _admissible_evidence_observations(
            _other_turn_observations(runner, bound_invocation_id),
            assigned_workdir=assigned_workdir, selectable=False,
        )
    )
    try:
        snapshot = stable_tracked_tree_snapshot(assigned_workdir)
    except Exception:
        snapshot = None
    reconciled = reconcile_test_observations(
        journal_observations,
        current_head=head_sha,
        current_snapshot=snapshot,
        cwd=assigned_workdir,
    )
    reconciled_catalog = reconcile_test_observations(
        closed_catalog,
        current_head=head_sha,
        current_snapshot=snapshot,
        cwd=assigned_workdir,
    )
    if earlier_observations:
        cumulative = reconcile_test_observations(
            (*earlier_observations, *journal_observations),
            current_head=head_sha,
            current_snapshot=snapshot,
            cwd=assigned_workdir,
        )
        reconciled = apply_clearing_verdicts(reconciled, cumulative)
        reconciled_catalog = apply_clearing_verdicts(reconciled_catalog, cumulative)
    # Authentication is conjunctive: the remote PR metadata and the assigned
    # checkout must identify the same clean, stable tree.  In particular, a
    # checkout that is merely newer than the pre-turn snapshot is not enough.
    authenticated_checkout_head = snapshot.head if snapshot is not None else None
    authenticated_tree_clean = bool(
        snapshot is not None
        and snapshot.complete
        and snapshot.stable is True
        and snapshot.status_clean is True
        and authenticated_checkout_head is not None
        and authenticated_checkout_head == head_sha
        and (
            assigned_worktree_head is None
            or assigned_worktree_head == authenticated_checkout_head
        )
    )
    result = derive_risk_test_matrix_evidence(
        matrix=matrix_payload,
        claims=parsed.risk_test_matrix_claims,
        observations=reconciled.observations,
        execution_catalog=reconciled_catalog.observations,
        invocation_id=bound_invocation_id,
        current_head=head_sha,
        current_tree_digest=(snapshot.tracked_digest if snapshot is not None else None),
        authenticated_checkout_head=authenticated_checkout_head,
        authenticated_tree_clean=authenticated_tree_clean,
        expected_identity=identity,
        execution_owner=approved_plan_context.risk_test_matrix_execution_owner,
        **{key: value for key, value in (carry_forward or {}).items() if key in _CARRY_FORWARD_KEYS},
    )
    # A dropped unapproved-row claim (#920) is an audit record, not something
    # a correction may relabel onto another row, so it never triggers or
    # fails the bounded correction.
    actionable = tuple(
        diagnostic for diagnostic in result.diagnostics
        if diagnostic.code not in _NON_ACTIONABLE_RISK_DIAGNOSTICS
    )
    if (
        actionable
        and not _correction_attempted
        and config is not None
        and session_id
        and reauthenticate_head is not None
    ):
        # Keep the original response's closed catalog even though the
        # correction invocation itself gets a fresh broker turn.  A repair
        # response may correct selectors, but it cannot mint new execution
        # authority or turn an unrelated correction observation into evidence.
        catalog = closed_catalog
        prompt = _post_auth_correction_prompt(
            parsed,
            matrix_row_ids=approved_plan_context.risk_test_matrix_expected_row_ids,
            diagnostics=actionable,
            execution_catalog=_safe_execution_handle_catalog(catalog),
            include_coverage_map=coverage_map_applies(approved_plan_context),
            managed_ci_dispatch_guard=getattr(config, "coder_ci_dispatch_guard", False),
        )
        try:
            correction_result = run_agent_result(
                runner,
                agent=config.coder,
                config=config,
                prompt=prompt,
                session_id=session_id,
                role="coder",
                label="semantic-evidence-correction",
                timeout_seconds=config.coder_test_command_timeout_seconds,
            )
            corrected = _parse_fresh_correction_claims(
                correction_result.text,
                parsed,
                row_ids=approved_plan_context.risk_test_matrix_expected_row_ids,
                execution_catalog=catalog,
            )
        except CheckoutVerificationError:
            # A corrupted assigned checkout is a fail-closed run failure, never
            # a recoverable "correction unavailable" (#1130).
            raise
        except Exception as exc:
            corrected = None
            correction_error = f"semantic correction unavailable: {type(exc).__name__}"
        else:
            correction_error = None
        # Every correction invocation may have captured receipts, whether or
        # not it produced a usable claim set, so the carry journal is always
        # rebuilt before anything is derived again (#2229).
        original_carry = carry_forward
        if corrected is not None:
            corrected_head = reauthenticate_head()
            carry_forward = _refreshed_carry_forward(
                carry_forward, runner, head_sha=corrected_head or head_sha, cwd=assigned_workdir,
            )
            if corrected_head == head_sha:
                corrected_parsed, corrected_result = _derive_authenticated_risk_evidence_for_coder(
                    corrected,
                    approved_plan_context=approved_plan_context,
                    runner=runner,
                    assigned_workdir=assigned_workdir,
                    head_sha=head_sha,
                    invocation_id=bound_invocation_id,
                    _closed_execution_catalog=closed_catalog,
                    _journal_observations=journal_observations,
                    _earlier_turn_observations=earlier_observations,
                    _correction_attempted=True,
                    carry_forward=carry_forward,
                )
                if corrected_result is not None and any(
                    diagnostic.code not in _NON_ACTIONABLE_RISK_DIAGNOSTICS
                    for diagnostic in corrected_result.diagnostics
                ):
                    exhausted = PostAuthClaimDiagnostic(
                        actionable[0].row_id if actionable else "risk-test-matrix",
                        "semantic-correction-exhausted",
                        "The bounded semantic correction did not produce fully admissible post-authentication claims.",
                    )
                    corrected_result = dataclasses_replace(
                        corrected_result,
                        diagnostics=tuple((*corrected_result.diagnostics, exhausted)),
                    )
                    corrected_parsed = dataclasses_replace(
                        corrected_parsed,
                        risk_test_matrix_evidence=corrected_result.evidence,
                        risk_test_matrix_diagnostics=corrected_result.diagnostics,
                    )
                if corrected_result is not None:
                    corrected_result = dataclasses_replace(corrected_result, bound_head_sha=head_sha)
                return corrected_parsed, corrected_result
            if corrected_head is not None:
                raced_parsed, raced_result = _derive_authenticated_risk_evidence_for_coder(
                    corrected,
                    approved_plan_context=approved_plan_context,
                    runner=runner,
                    assigned_workdir=assigned_workdir,
                    head_sha=corrected_head,
                    invocation_id=bound_invocation_id,
                    _closed_execution_catalog=closed_catalog,
                    _journal_observations=journal_observations,
                    _earlier_turn_observations=earlier_observations,
                    _correction_attempted=True,
                    carry_forward=carry_forward,
                )
                if raced_result is not None:
                    # A remote-head race terminates correction.  Even if the
                    # assigned checkout happened to move with the remote
                    # between the two reads, claims acquired before the race
                    # cannot be promoted to verified evidence for that new
                    # head in this handoff.
                    raced_rows = tuple(
                        dataclasses_replace(
                            row,
                            status=("stale/unverified" if row.status == "verified" else row.status),
                            evidence_citations=(),
                            caveats=tuple((*row.caveats, "head changed during bounded semantic correction")),
                        )
                        for row in raced_result.evidence.rows
                    )
                    raced_evidence = dataclasses_replace(
                        raced_result.evidence,
                        rows=raced_rows,
                    )
                    raced_result = dataclasses_replace(
                        raced_result,
                        evidence=raced_evidence,
                        diagnostics=tuple((*raced_result.diagnostics, PostAuthClaimDiagnostic(
                            actionable[0].row_id if actionable else "risk-test-matrix",
                            "head-changed-during-correction",
                            "The authenticated PR head changed during semantic correction; evidence was rebuilt for the new head.",
                        ))),
                    )
                    raced_parsed = dataclasses_replace(
                        raced_parsed,
                        risk_test_matrix_evidence=raced_result.evidence,
                        risk_test_matrix_diagnostics=raced_result.diagnostics,
                    )
                if raced_result is not None:
                    from .protocol_risk import (
                        disqualify_capture_classification,
                    )

                    # Evidence rebuilt after a head race never counts as a
                    # capture-limited conversion attempt (#1325).
                    raced_result = disqualify_capture_classification(
                        dataclasses_replace(raced_result, bound_head_sha=corrected_head),
                        "head-changed-during-correction",
                    )
                return raced_parsed, raced_result
            correction_error = "semantic correction was discarded because the authenticated PR head changed"
            # The head could not be re-authenticated, so nothing is carried.
            carry_forward = None
        else:
            carry_forward = _refreshed_carry_forward(
                carry_forward, runner, head_sha=head_sha, cwd=assigned_workdir,
            )
        if original_carry is not None:
            # The original result carried rows against the pre-correction
            # journal; rebuild it so a receipt the failed correction captured
            # still vetoes carrying.  The closed catalog is unchanged.
            _, rederived = _derive_authenticated_risk_evidence_for_coder(
                parsed,
                approved_plan_context=approved_plan_context,
                runner=runner,
                assigned_workdir=assigned_workdir,
                head_sha=head_sha,
                invocation_id=bound_invocation_id,
                assigned_worktree_head=assigned_worktree_head,
                _closed_execution_catalog=closed_catalog,
                _journal_observations=journal_observations,
                _earlier_turn_observations=earlier_observations,
                _correction_attempted=True,
                carry_forward=carry_forward,
            )
            if rederived is not None:
                result = rederived
        diagnostic = PostAuthClaimDiagnostic(
            actionable[0].row_id if actionable else "risk-test-matrix",
            "semantic-correction-exhausted",
            correction_error or "The bounded semantic correction did not produce a valid claim set.",
        )
        result = dataclasses_replace(
            result,
            diagnostics=tuple((*result.diagnostics, diagnostic)),
        )
    result = dataclasses_replace(result, bound_head_sha=head_sha)
    return dataclasses_replace(
        parsed,
        risk_test_matrix_evidence=result.evidence,
        risk_test_matrix_diagnostics=result.diagnostics,
    ), result


def _post_no_pr_implementation_terminal_comment(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    issue_number: int,
    coder_response: ValidatedAgentResponse,
) -> None:
    """Post a genuine coder-declared no-PR blocking/clarify result to GitHub (#588).

    Matches how a PR-success implementation result is already posted
    (post_pr_comment / post_issue_pr_handoff_comment): the coder's own text
    is the actionable public record, whether or not a PR was created.
    """
    post_issue_comment(
        runner,
        config=config,
        issue_number=issue_number,
        body=normalize_freeform_signature(
            coder_response.text,
            agent=config.coder,
            config=config,
            model_used=coder_response.model_used,
        ),
    )


def _post_structured_issue_implementation_terminal_comment(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    issue_number: int,
    parsed: StructuredIssueImplementation,
    model_used: str | None,
) -> None:
    """Publish a typed no-PR or rejected-conflict implementation result."""
    post_issue_comment(
        runner,
        config=config,
        issue_number=issue_number,
        body=render_public_agent_comment(
            kind="issue_implementation",
            parsed=parsed,
            agent=config.coder,
            config=config,
            model_used=model_used,
        ),
    )


def _require_pr_number(text: str) -> int:
    pr_number = parse_pr_number(text)
    if pr_number is None:
        raise AgentLoopError("Agent response did not include a valid positive PR marker or PR URL.")
    return pr_number


def _require_pr_number_or_clarification(text: str) -> int | str:
    pr_number = parse_pr_number(text)
    if pr_number is not None:
        return pr_number
    if is_clarification_request(text):
        return "clarification"
    raise AgentLoopError(
        "Agent response did not include a PR marker, PR URL, or clarification marker."
    )


def _require_task_implementation_result(
    text: str,
    *,
    required_architecture_impact_contract: int = 0,
    architecture_status_mode: str,
) -> int | str | StructuredTaskResult | _TerminalNoPrImplementation:
    """Validate the fresh structured task envelope, with legacy recovery opt-in."""
    structured = validate_structured_task_result(
        text,
        required_architecture_impact_contract=required_architecture_impact_contract,
        architecture_status_mode=architecture_status_mode,
    )
    if structured is not None:
        if structured.outcome == "opened_pr":
            return structured
        if structured.outcome == "clarification":
            return structured
        if architecture_impact_contract_unsatisfied(structured):
            # A blocking wrapper must never hide an unsatisfied contract;
            # return the parsed result so the seam refuses it.
            return structured
        # Keep the satisfied payload inside the terminal wrapper so its
        # assessment and degradation records still reach round metadata.
        return _TerminalNoPrImplementation("blocking", parsed=structured)
    if required_architecture_impact_contract == 1:
        raise AgentLoopError(
            "Fresh task implementation responses must use the structured "
            "task_result contract with architecture_impact."
        )
    pr_number = parse_pr_number(text)
    if pr_number is not None:
        return pr_number
    if is_clarification_request(text):
        return "clarification"
    try:
        state = parse_agent_state(text)
    except AgentLoopError:
        state = None
    if state == "blocking":
        return _TerminalNoPrImplementation("blocking")
    raise AgentLoopError(
        "Agent response did not include a PR marker, PR URL, clarification marker, "
        "or a terminal blocking marker."
    )


def _require_plan_state_or_clarification(
    text: str, *, required_architecture_impact_contract: int = 0,
    require_execution_strategy_contract: int = 0,
    require_risk_test_matrix_contract: int = 0,
    architecture_status_mode: str,
) -> StructuredPlanState | str:
    if is_clarification_request(text):
        return "clarification"
    structured_plan = validate_structured_plan_state(
        text,
        required_architecture_impact_contract=required_architecture_impact_contract,
        require_execution_strategy_contract=require_execution_strategy_contract,
        require_risk_test_matrix_contract=require_risk_test_matrix_contract,
        # Fresh planner turns must declare every child's execution
        # disposition (#808); recovery parsing elsewhere tolerates absence.
        require_child_dispositions=require_execution_strategy_contract == 1,
        architecture_status_mode=architecture_status_mode,
    )
    if structured_plan is None:
        raise AgentLoopError(
            "Initial planning response must include a structured `plan_state` JSON object."
        )
    return structured_plan
def _validate_response_with_human_requirements(
    text: str,
    *,
    marker_validator: Callable[[str], object],
    human_requirements,
    requirement_scope: str,
    full_omission_fallback: str,
) -> object:
    # Computed first (pure) so a parse-time disposition defect can be
    # completed with every missing surfaced ID and its text (#2257).
    prompt_context = render_coder_human_requirements_prompt_context(
        human_requirements,
        requirement_scope=requirement_scope,
        full_omission_fallback=full_omission_fallback,
    )
    try:
        marker_value = marker_validator(text)
        # Disposition coverage runs before the acknowledgement check so the
        # combined typed error takes precedence.
        if hasattr(marker_value, "human_requirement_dispositions"):
            kept = validate_human_requirement_dispositions(
                marker_value.human_requirement_dispositions,
                surfaced_requirement_ids=prompt_context.surfaced_requirement_ids,
                context=f"{getattr(marker_value, 'kind', 'structured')}.human_requirement_dispositions",
            )
            if is_dataclass(marker_value) and kept != tuple(marker_value.human_requirement_dispositions):
                # Unsurfaced dispositions were dropped with a warning (#2114).
                marker_value = dataclasses_replace(marker_value, human_requirement_dispositions=kept)
    except IncompleteHumanRequirementDispositionsError as exc:
        raise complete_human_requirement_disposition_error(
            exc, surfaced_requirement_ids=prompt_context.surfaced_requirement_ids,
            human_requirements=human_requirements,
        ) from exc
    validate_human_requirements_acknowledgement(
        text,
        surfaced_requirement_ids=prompt_context.surfaced_requirement_ids,
        requires_direct_discussion_ack=prompt_context.requires_direct_discussion_ack,
    )
    return marker_value


def _current_plan_has_complete_human_requirement_dispositions(
    coder_output: str | None,
    *,
    surfaced_requirement_ids: Sequence[str],
    inherited_dispositions: Sequence[object] | None = None,
) -> bool:
    """Return whether the current coder plan has the required attestation.

    The raw structured coder response is retained in round metadata specifically
    so resume can apply this same gate to a canonical markdown revision.
    """
    if coder_output is None:
        return False
    try:
        try:
            parsed = validate_structured_plan_state(coder_output, architecture_status_mode="legacy")
        except AgentLoopError:
            try:
                parsed = validate_structured_plan_revision(coder_output, architecture_status_mode="legacy")
            except AgentLoopError:
                patch = validate_structured_plan_revision_patch(coder_output)
                if patch is None:
                    return False
                dispositions = _effective_plan_revision_patch_dispositions(
                    patch,
                    inherited_dispositions,
                )
                if dispositions is None:
                    return False
                validate_human_requirement_dispositions(
                    dispositions,
                    surfaced_requirement_ids=surfaced_requirement_ids,
                    context="plan_revision_patch.human_requirement_dispositions",
                )
                return True
        if parsed is None:
            return False
        validate_human_requirement_dispositions(
            parsed.human_requirement_dispositions,
            surfaced_requirement_ids=surfaced_requirement_ids,
            context=f"{parsed.kind}.human_requirement_dispositions",
        )
    except AgentLoopError:
        return False
    return True


def _effective_plan_revision_patch_dispositions(
    patch: PlanRevisionPatch,
    inherited_dispositions: Sequence[object] | None,
) -> object | None:
    """Return the dispositions that semantic assembly will publish.

    Omission means preserve the authenticated base. Treating omission as an
    empty list would reject an unrelated edit and encourage a payload-identical
    no-op replacement of a field the patch does not own.
    """
    for operation in patch.operations:
        if operation.op == "replace" and operation.field == "human_requirement_dispositions":
            return operation.value
    return inherited_dispositions


def _merge_human_requirements(
    issue_context: IssueContext | None,
    pr_context: PullRequestReviewContext,
    *,
    parent_issue_context: IssueContext | None = None,
    primary_issue_context: IssueContext | None = None,
) -> tuple[HumanReviewRequirement, ...]:
    """Merge only signed requirements from explicitly labeled sources."""
    target = primary_issue_context or issue_context
    combined: list[HumanReviewRequirement] = []
    if parent_issue_context is not None:
        combined.extend(parent_issue_context.human_requirements)
    if target is not None:
        combined.extend(target.human_requirements)
    combined.extend(pr_context.human_requirements)
    return deduplicate_human_requirements(combined)


def _build_requirements_context(
    *,
    target_issue_context: IssueContext | None,
    pr_context: PullRequestReviewContext,
    parent_issue_context: IssueContext | None = None,
) -> RequirementsContext:
    from .evidence_waiver import project_signed_requirements

    # Every consumer of the effective set sees one projection (#2217): waiver
    # blocks are stripped by body shape after author verification.
    effective = project_signed_requirements(_merge_human_requirements(
        target_issue_context,
        pr_context,
        parent_issue_context=parent_issue_context,
    ))
    return RequirementsContext(
        target_child=target_issue_context,
        primary_issue=target_issue_context,
        authoritative_parent=parent_issue_context,
        pr_sources=tuple(pr_context.human_requirements),
        effective_requirements=tuple(effective),
    )


def _describe_requirement_set_change(
    previous_ids: set[str], refreshed_ids: set[str]
) -> str:
    """Name the added and withdrawn signed requirement IDs for a stop message."""
    added = sorted(refreshed_ids - previous_ids)
    withdrawn = sorted(previous_ids - refreshed_ids)
    parts: list[str] = []
    if added:
        parts.append(f"added {', '.join(added)}")
    if withdrawn:
        parts.append(f"withdrawn {', '.join(withdrawn)}")
    return "; ".join(parts) if parts else "the surfaced requirement set changed"


def _surfaced_reviewer_requirement_ids(
    human_requirements: Sequence,
    *,
    requirement_scope: str,
) -> tuple[str, ...]:
    return render_coder_human_requirements_prompt_context(
        human_requirements,
        requirement_scope=requirement_scope,
    ).surfaced_requirement_ids


# Native evidence citations use these same content-bound IDs, per review carrier;
# only the live finalization gate can authorize early clearance from a citation.
def _reviewer_requirement_identity_ids(
    human_requirements: Sequence[HumanReviewRequirement],
) -> tuple[str, ...]:
    """Return the stable IDs used by prompts, responses, and coverage metadata."""
    return tuple(requirement.requirement_id for requirement in human_requirements)


def _reviewer_requirement_coverage_matches(
    human_requirements: Sequence[HumanReviewRequirement],
    persisted_ids: Sequence[str],
) -> bool:
    """Return whether persisted reviewer coverage applies to these requirements.

    Metadata written before digest-backed identities were introduced contains
    positional labels. It is intentionally treated as legacy and never carries
    approval across a non-empty signed-requirement set; the reviewer must run
    again once current identities are available.
    """
    expected_ids = set(_reviewer_requirement_identity_ids(human_requirements))
    if not expected_ids:
        return True
    persisted = {str(item) for item in persisted_ids}
    if any(not re.fullmatch(r"hr-[0-9a-f]{64}", item) for item in persisted):
        return False
    return expected_ids.issubset(persisted)


def _resumed_pr_reviewer_identity_matches(
    record: PostedRoundRecord,
    approved_plan_context: ApprovedPlanContext | None = None,
    reviewer_acquisition_contract: Mapping[str, tuple[object, ...]] | None = None,
) -> bool:
    """The non-classification resume predicates, shared so they cannot drift (#2035)."""
    return _resumed_pr_reviewer_identity_rejection(
        record, approved_plan_context, reviewer_acquisition_contract
    ) is None


def _resumed_pr_reviewer_identity_rejection(
    record: PostedRoundRecord,
    approved_plan_context: ApprovedPlanContext | None = None,
    reviewer_acquisition_contract: Mapping[str, tuple[object, ...]] | None = None,
) -> str | None:
    """Name the first failing non-classification resume predicate, or ``None``."""
    from .review_approval import (
        _contradictory_evidence_approval,
    )
    if _contradictory_evidence_approval(record.metadata):
        return "its approval contradicts its own pending exact-head evidence request"
    if approved_plan_context is not None and not (
        record.metadata.approved_plan_hash == approved_plan_context.plan_hash
        and record.metadata.approved_plan_subject == approved_plan_context.plan_subject
    ):
        return "the approved plan changed since publication"
    if reviewer_acquisition_contract is not None:
        expected = reviewer_acquisition_contract.get(record.metadata.agent)
        acquisition_matches = (
            expected is not None
            and len(expected) >= 2
            and record.metadata.acquisition_outcome == "success"
            and (record.metadata.configured_model in expected[0]
                 if isinstance(expected[0], tuple) else record.metadata.configured_model == expected[0])
            and record.metadata.configured_effort == expected[1]
            and (len(expected) < 3 or record.metadata.provider == expected[2])
        )
        if not acquisition_matches:
            return "the reviewer acquisition contract no longer matches"
    return None


def _resumed_pr_reviewer_matches_requirements(
    record: PostedRoundRecord,
    human_requirements: Sequence[HumanReviewRequirement],
    approved_plan_context: ApprovedPlanContext | None = None,
    reviewer_acquisition_contract: Mapping[str, tuple[object, ...]] | None = None,
) -> bool:
    """Return whether a same-head resumed review still covers current requirements.

    A reviewer comment can be posted before the process is interrupted and then
    resumed after signed requirements are added or edited.  Apply the same
    explicit legacy policy as carried approvals: empty requirements remain
    resumable, while a non-empty current set requires both the resolution marker
    and digest-backed identities from the persisted metadata.
    """
    return _resumed_pr_reviewer_identity_matches(
        record, approved_plan_context, reviewer_acquisition_contract
    ) and (
        not human_requirements
        or (
            human_requirements_resolved(record.body)
            and _reviewer_requirement_coverage_matches(
                human_requirements,
                record.metadata.surfaced_reviewer_requirement_ids,
            )
        )
    )


def _requirement_identity_set_equal(
    human_requirements: Sequence[HumanReviewRequirement],
    persisted_ids: Sequence[str],
) -> bool:
    """Exact digest-identity equality; stricter than approval coverage (#2035).

    Names a signed requirement added, edited or withdrawn after publication in
    a posted review's rejection reason, so a superset never matches.  Legacy
    positional labels never match.
    """
    persisted = {str(item) for item in persisted_ids}
    if any(not re.fullmatch(r"hr-[0-9a-f]{64}", item) for item in persisted):
        return False
    return set(_reviewer_requirement_identity_ids(human_requirements)) == persisted


def posted_review_rejection_reason(
    record: PostedRoundRecord,
    human_requirements: Sequence[HumanReviewRequirement],
    approved_plan_context: ApprovedPlanContext | None = None,
    reviewer_acquisition_contract: Mapping[str, tuple[object, ...]] | None = None,
    *,
    seat_binding: object = None,
    round_reconciled: bool = False,
) -> str:
    """Name why resume rejected a posted review, for the round's closed-incomplete record (#2035, #2064)."""
    if round_reconciled:
        return "the round is already reconciled"
    if seat_binding is not None and record.metadata.seat_binding != seat_binding:
        return "the reviewer seat binding changed"
    identity = _resumed_pr_reviewer_identity_rejection(
        record, approved_plan_context, reviewer_acquisition_contract
    )
    if identity is not None:
        return identity
    if human_requirements and not _requirement_identity_set_equal(
        human_requirements, record.metadata.surfaced_reviewer_requirement_ids
    ):
        persisted = {str(item) for item in record.metadata.surfaced_reviewer_requirement_ids}
        if any(not re.fullmatch(r"hr-[0-9a-f]{64}", item) for item in persisted):
            return "its signed requirement coverage uses legacy identities"
        return (
            "the signed requirement set changed since publication ("
            + _describe_requirement_set_change(
                persisted, set(_reviewer_requirement_identity_ids(human_requirements))
            )
            + ")"
        )
    if human_requirements:
        return "its recorded signed-source classification is invalid for the current sources"
    return "it no longer matches this run's review contract"


def _validate_plan_revision_response(
    text: str,
    *,
    unresolved_items: Sequence[UnresolvedReviewItem] = (),
    require_architecture_impact: bool = False,
    require_execution_strategy_contract: bool = False,
    require_risk_test_matrix_contract: bool = False,
    reject_unsolicited_risk_test_matrix_contract: bool = False,
    architecture_status_mode: str,
) -> StructuredPlanRevision | str:
    parsed = validate_structured_plan_revision(
        text,
        architecture_status_mode=architecture_status_mode,
        required_architecture_impact_contract=(1 if require_architecture_impact else 0),
        require_execution_strategy_contract=(1 if require_execution_strategy_contract else 0),
        require_risk_test_matrix_contract=(1 if require_risk_test_matrix_contract else 0),
        reject_unsolicited_risk_test_matrix_contract=reject_unsolicited_risk_test_matrix_contract,
        require_child_dispositions=bool(require_execution_strategy_contract),
        # Non-carried dispositions are dropped and recorded, never rejected (#2100).
        carried_item_ids=_plan_carried_item_ids(unresolved_items),
    )
    if parsed is not None:
        _reject_duplicate_carried_dispositions(
            parsed.prior_plan_item_dispositions,
            context="plan_revision.prior_plan_item_dispositions",
        )
        return parsed
    raise AgentLoopError("Plan revision did not use the required structured format.")


def _validate_plan_revision_patch_response(
    text: str,
    *,
    unresolved_items: Sequence[UnresolvedReviewItem] = (),
    human_requirements=(),
    inherited_human_requirement_dispositions: Sequence[object] | None = None,
) -> object:
    """Validate a semantic patch and its carried review-item ledger."""
    parsed = validate_structured_plan_revision_patch(
        text, carried_item_ids=_plan_carried_item_ids(unresolved_items)
    )
    if parsed is None:
        raise AgentLoopError("Semantic plan revision did not use the required structured patch format.")
    _check_plan_revision_patch_ledger(parsed, unresolved_items=unresolved_items)
    requirements_context = render_coder_human_requirements_prompt_context(
        human_requirements,
        requirement_scope="planning requirements",
        full_omission_fallback="Fetch the issue discussion directly before revising the plan.",
    )
    validate_human_requirements_acknowledgement(
        text,
        surfaced_requirement_ids=requirements_context.surfaced_requirement_ids,
        requires_direct_discussion_ack=requirements_context.requires_direct_discussion_ack,
    )
    _check_plan_revision_patch_human_requirement_dispositions(
        parsed,
        surfaced_requirement_ids=requirements_context.surfaced_requirement_ids,
        inherited_human_requirement_dispositions=inherited_human_requirement_dispositions,
    )
    return parsed


def _validate_plan_revision_patch_payload(
    payload: dict,
    *,
    unresolved_items: Sequence[UnresolvedReviewItem] = (),
    human_requirements=(),
    inherited_human_requirement_dispositions: Sequence[object] | None = None,
) -> object:
    """Run every semantic-patch check that depends only on the JSON payload.

    Repair preservation pins this payload exactly, so any failure here is
    unsatisfiable by an envelope-only repair, whatever envelope error the full
    validator happened to report first (#979).  Every failure is raised as a
    ``SemanticPatchPayloadRejection``.
    """
    if payload.get("kind") != "plan_revision_patch":
        # Repair never runs on a non-patch payload (the integrity gate refuses
        # it), so a missing or wrong kind is a replan diagnostic too.
        raise SemanticPatchPayloadRejection(
            "Structured response kind mismatch: expected `plan_revision_patch`."
        )
    try:
        parsed = parse_plan_revision_patch(
            payload, carried_item_ids=_plan_carried_item_ids(unresolved_items)
        )
    except AgentLoopError as exc:
        raise SemanticPatchPayloadRejection(str(exc)) from exc
    _check_plan_revision_patch_ledger(parsed, unresolved_items=unresolved_items)
    requirements_context = render_coder_human_requirements_prompt_context(
        human_requirements,
        requirement_scope="planning requirements",
        full_omission_fallback="Fetch the issue discussion directly before revising the plan.",
    )
    _check_plan_revision_patch_human_requirement_dispositions(
        parsed,
        surfaced_requirement_ids=requirements_context.surfaced_requirement_ids,
        inherited_human_requirement_dispositions=inherited_human_requirement_dispositions,
    )
    return parsed


def _check_plan_revision_patch_ledger(
    parsed: PlanRevisionPatch,
    *,
    unresolved_items: Sequence[UnresolvedReviewItem],
) -> None:
    """Internal invariant: a live-parsed patch holds only carried dispositions.

    Since #2100 the parser drops non-carried dispositions before parsing, so
    this never rejects agent output; a surviving non-carried ID is an
    orchestrator defect, not a replan diagnostic.
    """
    # Fully equal repeats already collapsed at parse time (#2114).  A carried
    # ID disposed twice with conflicting entries is ambiguous; repair must keep
    # the payload, so this is a payload rejection (bounded replan), never a
    # re-ask (#2100, #2117).
    _reject_duplicate_carried_dispositions(
        parsed.prior_plan_item_dispositions,
        context="plan_revision_patch.prior_plan_item_dispositions",
        error=SemanticPatchPayloadRejection,
    )
    carried, aliases = _plan_carried_item_ids(unresolved_items)
    surviving = sorted(
        {item.item_id for item in parsed.prior_plan_item_dispositions} - carried - aliases
    )
    if surviving:
        raise AgentLoopError(
            "Internal error: a live semantic patch kept dispositions for non-carried IDs: "
            + ", ".join(surviving)
        )


def _reject_duplicate_carried_dispositions(
    dispositions: Sequence[ReviewItemDisposition],
    *,
    context: str,
    error: type[AgentLoopError] = AgentLoopError,
) -> None:
    """Reject conflicting repeated dispositions of a carried ID (#2100, #2117).

    Runs on the kept (carried) dispositions after the pre-parse partition, so
    a repeated non-carried ID has already been dropped and never rejects.
    Repeats that are equal on every parsed field were already collapsed to one
    entry at parse time (#2114), so any carried ID still present more than
    once here has entries that differ in some field: a contradiction with no
    principled tie-break.  The reviewer validators apply the same rule.
    """
    ids = [item.item_id for item in dispositions]
    duplicates = sorted({item_id for item_id in ids if ids.count(item_id) > 1})
    if duplicates:
        raise error(
            f"{context} lists carried prior items with conflicting dispositions "
            "more than once: " + ", ".join(duplicates)
        )


def _plan_carried_item_ids(
    unresolved_items: Sequence[UnresolvedReviewItem],
) -> tuple[frozenset[str], frozenset[str]]:
    """The live carried set a plan candidate's dispositions are partitioned by (#2100).

    Dispositions for well-formed IDs outside it are dropped before parsing and
    recorded on the result; they never reject the candidate, re-ask the agent
    or trigger a bounded replan.  Plan candidates have no carried-completeness
    check, and none is added.
    """
    return (
        frozenset(item.item_id for item in unresolved_items),
        frozenset(
            alias for item in unresolved_items for alias in getattr(item, "alias_item_ids", ())
        ),
    )


def _check_plan_revision_patch_human_requirement_dispositions(
    parsed: PlanRevisionPatch,
    *,
    surfaced_requirement_ids: Sequence[str],
    inherited_human_requirement_dispositions: Sequence[object] | None,
) -> None:
    dispositions = _effective_plan_revision_patch_dispositions(
        parsed,
        inherited_human_requirement_dispositions,
    )
    if dispositions is None:
        dispositions = ()
    try:
        kept = validate_human_requirement_dispositions(
            dispositions,
            surfaced_requirement_ids=surfaced_requirement_ids,
            context="plan_revision_patch.human_requirement_dispositions",
        )
        # Semantic-patch operations stay strict (#2114): assembly publishes
        # these dispositions verbatim, so an unsurfaced entry or a repeated ID
        # cannot be dropped or collapsed here without diverging from the
        # published state.
        ids = [item.requirement_id for item in dispositions]
        repeated = sorted({item for item in ids if ids.count(item) > 1})
        if repeated:
            raise SemanticPatchPayloadRejection(
                "plan_revision_patch.human_requirement_dispositions contains duplicate requirement ID(s): "
                + ", ".join(repeated)
            )
        unknown = sorted(
            {item.requirement_id for item in dispositions} - {item.requirement_id for item in kept}
        )
        if unknown:
            raise SemanticPatchPayloadRejection(
                "plan_revision_patch.human_requirement_dispositions contains unknown requirement ID(s): "
                + ", ".join(unknown)
            )
    except SemanticPatchPayloadRejection:
        raise
    except AgentLoopError as exc:
        raise SemanticPatchPayloadRejection(str(exc)) from exc


def _drop_repeated_carried_future_followups(
    followups: ApprovedFollowups,
    *,
    prior_items: Sequence[UnresolvedReviewItem],
    dispositions: Sequence[ReviewItemDisposition],
) -> ApprovedFollowups:
    """Keep carried future work in its original ledger item.

    A reviewer records a carried item's status through `prior_item_dispositions`.
    Repeating that same concern in `future_followups` used to allocate another
    item ID, even though final follow-up publishing later grouped the two.
    """
    future_ids = {
        disposition.item_id
        for disposition in dispositions
        if disposition.disposition == "future"
    }
    carried = [
        _approved_followup_from_unresolved_item(item)
        for item in prior_items
        if item.item_id in future_ids
    ]
    if not carried or not followups.future:
        return followups

    carried_group_count = len(_dedupe_approved_followups(carried))
    retained = tuple(
        followup
        for followup in followups.future
        if len(_dedupe_approved_followups([*carried, followup])) > carried_group_count
    )
    if retained == followups.future:
        return followups
    return ApprovedFollowups(same_pr=followups.same_pr, future=retained)


def _drop_repeated_carried_plan_future_followups(
    items: PlanReviewItems,
    *,
    prior_items: Sequence[UnresolvedReviewItem],
    dispositions: Sequence[ReviewItemDisposition],
) -> PlanReviewItems:
    """Keep repeated carried plan follow-ups in their original ledger items."""
    followups = _drop_repeated_carried_future_followups(
        ApprovedFollowups(same_pr=items.same_plan, future=items.future),
        prior_items=prior_items,
        dispositions=dispositions,
    )
    if followups.future == items.future:
        return items
    return PlanReviewItems(
        blocking=items.blocking,
        same_plan=items.same_plan,
        future=followups.future,
    )


def _validate_tests_with_post_pr_context(
    validate_tests: Callable[[], None],
    *,
    runner: Runner,
    config: AgentLoopConfig,
    pr_number: int,
    report_description: str,
) -> None:
    try:
        validate_tests()
    except AgentLoopError as exc:
        try:
            validate_open_pr(runner, config=config, pr_number=pr_number)
        except Exception as pr_exc:
            raise AgentLoopError(
                f"{exc}\n\n"
                f"The coder reported PR #{pr_number}, but the orchestrator could not confirm it is open. "
                f"The handoff/reviewer comments were not posted because the {report_description} was invalid. "
                "Inspect the PR state on GitHub before deciding whether to resume the existing PR or rerun "
                "implementation."
            ) from pr_exc
        raise AgentLoopError(
            f"{exc}\n\n"
            f"PR #{pr_number} was confirmed open, but the handoff/reviewer comments were not posted because "
            f"the {report_description} was invalid. The managed-CI authorization checkpoint, when required, "
            "was persisted before this report was rejected. Correct the PR/comment if needed, then continue safely with "
            f"`agent-loop pr {pr_number}` instead of rerunning implementation and creating a duplicate PR."
        ) from exc


def _validate_response_tests_with_post_pr_context(
    text: str,
    *,
    runner: Runner,
    config: AgentLoopConfig,
    pr_number: int,
) -> None:
    _validate_tests_with_post_pr_context(
        lambda: validate_response_tests_within_workdir(
            text,
            assigned_workdir=active_workdir(config),
            dependency_hint=dependency_remedy(config, active_workdir(config)),
        ),
        runner=runner,
        config=config,
        pr_number=pr_number,
        report_description="test report",
    )


_StructuredTestReport = TypeVar(
    "_StructuredTestReport", StructuredIssueImplementation, StructuredCoderFollowup
)


def _validate_followup_workdir_report(
    parsed: object, *, config: AgentLoopConfig,
) -> object:
    """Compose structured report guards inside every validated candidate path."""
    if not isinstance(parsed, (StructuredCoderFollowup, StructuredIssueImplementation)):
        return parsed
    # The two guards keep separate reasons so the single coder re-ask can say
    # which part of the report to correct (#2052).
    try:
        partitioned = _degrade_out_of_checkout_tests(parsed, config=config)
    except ReportWorkdirRefusal as exc:
        raise NonRepairableEvidenceRejection(
            str(exc), reason=TESTS_RUN_WORKDIR_REASON
        ) from exc
    try:
        validate_test_observation_citations_within_workdir(
            partitioned.test_observations,
            assigned_workdir=active_workdir(config),
            dependency_hint=dependency_remedy(config, active_workdir(config)),
        )
    except ReportWorkdirRefusal as exc:
        raise NonRepairableEvidenceRejection(str(exc), reason="report-workdir") from exc
    return partitioned


def _degrade_out_of_checkout_tests(
    parsed: _StructuredTestReport, *, config: AgentLoopConfig
) -> _StructuredTestReport:
    """Move reported out-of-checkout runs to non-evidence context (#991).

    A baseline run on a clean base-branch copy is honest context, not a reason
    to reject the whole hand-off. It is removed from ``tests_run`` so it never
    becomes a self-reported evidence row, and rendered separately. Live remote
    targets and other unvalidatable reports still raise.
    """
    partition = partition_reported_tests_by_workdir(
        parsed.tests_run,
        assigned_workdir=active_workdir(config),
        dependency_hint=dependency_remedy(config, active_workdir(config)),
    )
    if not partition.out_of_checkout:
        return parsed
    log(
        config,
        f"Recorded {len(partition.out_of_checkout)} reported test run(s) outside the "
        "assigned checkout as non-evidence context",
    )
    return dataclasses_replace(
        parsed,
        tests_run=partition.in_checkout,
        out_of_checkout_tests_run=partition.out_of_checkout,
    )


def _validate_structured_response_tests_with_post_pr_context(
    parsed: _StructuredTestReport,
    *,
    runner: Runner,
    config: AgentLoopConfig,
    pr_number: int,
) -> _StructuredTestReport:
    """Validate structured test commands with the same confirmed-PR diagnostic."""
    result: list[_StructuredTestReport] = []
    _validate_tests_with_post_pr_context(
        lambda: result.append(_degrade_out_of_checkout_tests(parsed, config=config)),
        runner=runner,
        config=config,
        pr_number=pr_number,
        report_description="structured test report",
    )
    return result[0]


def _validate_structured_response_observations_with_post_pr_context(
    test_observations: Sequence[object] | None,
    *,
    runner: Runner,
    config: AgentLoopConfig,
    pr_number: int,
) -> None:
    """Validate structured receipt citations with the same confirmed-PR diagnostic."""
    _validate_tests_with_post_pr_context(
        lambda: validate_test_observation_citations_within_workdir(
            test_observations,
            assigned_workdir=active_workdir(config),
            dependency_hint=dependency_remedy(config, active_workdir(config)),
        ),
        runner=runner,
        config=config,
        pr_number=pr_number,
        report_description="structured test-observation report",
    )


# ---------------------------------------------------------------------------
# Advisory issue triage response (#1434)
# ---------------------------------------------------------------------------

TRIAGE_ROUTES = ("discuss-first", "plan-first", "direct")
TRIAGE_FALLBACK_ROUTE = "plan-first"
TRIAGE_MAX_REASONS = 8
TRIAGE_MAX_REASON_CHARS = 600
# The only text allowed after the JSON object: one standalone signature line.
_TRIAGE_SIGNATURE_RE = re.compile(r"-- [^\r\n{}\[\]]+")


@dataclass(frozen=True)
class TriageReason:
    signal: str
    explanation: str


@dataclass(frozen=True)
class TriageAnswer:
    """A validated triage answer; ``route`` is always a recognized route.

    ``model_route`` keeps what the model wrote.  An ``unsure`` answer, or a
    route outside :data:`TRIAGE_ROUTES`, is reported as plan-first.
    """

    route: str
    model_route: str
    unsure: bool
    unsure_reason: str | None
    reasons: tuple[TriageReason, ...]


def _triage_json_object(text: str) -> dict:
    stripped = text.strip()
    if not stripped.startswith("{"):
        raise AgentLoopError("Triage response must start with one JSON object.")
    try:
        payload, end = json.JSONDecoder().raw_decode(stripped)
    except json.JSONDecodeError as exc:
        raise AgentLoopError(f"Triage response is not valid JSON: {exc.msg}.") from exc
    if not isinstance(payload, dict):
        raise AgentLoopError("Triage response must be a JSON object.")
    suffix = stripped[end:].strip()
    if suffix and not _TRIAGE_SIGNATURE_RE.fullmatch(suffix):
        raise AgentLoopError(
            "Triage response may contain only one JSON object followed by a signature line."
        )
    return payload


def parse_triage_response(text: str, *, allowed_signals: Sequence[str]) -> TriageAnswer:
    """Strictly validate one ``issue_triage`` answer and map unsure to plan-first."""
    payload = _triage_json_object(text)
    required = {"schema_version", "kind", "route", "unsure", "reasons"}
    if set(payload) != required:
        missing = sorted(required - set(payload))
        unknown = sorted(set(payload) - required)
        raise AgentLoopError(
            f"Triage response fields differ from the contract (missing {missing}, unknown {unknown})."
        )
    if payload["schema_version"] != 1 or isinstance(payload["schema_version"], bool):
        raise AgentLoopError("Triage response schema_version must be 1.")
    if payload["kind"] != "issue_triage":
        raise AgentLoopError("Triage response kind must be `issue_triage`.")
    model_route = payload["route"]
    if not isinstance(model_route, str) or not model_route.strip():
        raise AgentLoopError("Triage response route must be a non-empty string.")
    model_route = model_route.strip()
    if not isinstance(payload["unsure"], bool):
        raise AgentLoopError("Triage response unsure must be a boolean.")
    reasons_payload = payload["reasons"]
    if not isinstance(reasons_payload, list) or not reasons_payload:
        raise AgentLoopError("Triage response reasons must be a non-empty list.")
    if len(reasons_payload) > TRIAGE_MAX_REASONS:
        raise AgentLoopError(f"Triage response has more than {TRIAGE_MAX_REASONS} reasons.")
    allowed = set(allowed_signals)
    reasons: list[TriageReason] = []
    for index, item in enumerate(reasons_payload):
        if not isinstance(item, dict) or set(item) != {"signal", "explanation"}:
            raise AgentLoopError(f"Triage reason {index} must have exactly `signal` and `explanation`.")
        signal, explanation = item["signal"], item["explanation"]
        if not isinstance(signal, str) or signal not in allowed:
            raise AgentLoopError(
                f"Triage reason {index} must name one of the listed signals, got {signal!r}."
            )
        if not isinstance(explanation, str) or not explanation.strip():
            raise AgentLoopError(f"Triage reason {index} needs a non-empty explanation.")
        if len(explanation) > TRIAGE_MAX_REASON_CHARS:
            raise AgentLoopError(
                f"Triage reason {index} explanation exceeds {TRIAGE_MAX_REASON_CHARS} characters."
            )
        reasons.append(TriageReason(signal=signal, explanation=explanation.strip()))
    unsure_reason = None
    if payload["unsure"]:
        unsure_reason = "the triage model answered unsure"
    elif model_route not in TRIAGE_ROUTES:
        unsure_reason = f"the triage model named an unrecognized route {model_route[:40]!r}"
    route = TRIAGE_FALLBACK_ROUTE if unsure_reason is not None else model_route
    return TriageAnswer(
        route=route,
        model_route=model_route,
        unsure=unsure_reason is not None,
        unsure_reason=unsure_reason,
        reasons=tuple(reasons),
    )
