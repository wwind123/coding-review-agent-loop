"""Pure scheduling decisions for staged issue plan review (#904, from #841).

This is the planning counterpart of :mod:`review_scheduling`.  It contains no
GitHub, agent, orchestrator, or persistence calls so every decision can be unit
tested and replayed from the small amount of planning scheduler metadata the
orchestrator persists.

The planning flow has no diff, so the PR module's broad-path rules and exact fix
scopes have no planning counterpart.  Instead the decision is bound to one
canonical *exact-plan candidate key* and to the authenticated cross-cutting
contract identities of the revision that produced it.

At the end of stage 1 nothing in the package imports this module: it is the
reviewed decision interface that the plan-first loop consumes in stage 2.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Sequence

from .errors import AgentLoopError, HumanDecisionRequiredError
from .protocol_common import normalize_staging_feasibility
from .review_scheduling import (
    POST_PANEL_PREFIX,
    STRICT_PRE_PANEL_PREFIX,
    ReviewObligation,
    ReviewPolicyCapabilities,
)

# Planning has no ``selective-intermediate`` counterpart: there is no diff to
# scope a selective intermediate round against.
PLAN_REVIEW_POLICIES = frozenset({"all-reviewers", "primary-then-panel"})

# Deliberately the same phase vocabulary as the PR flow so logs, comments, and
# resume records read alike across both flows.
PLAN_SCHEDULER_PHASES = frozenset(
    {
        "full-board",
        "primary",
        "secondary-audit",
        "remediation",
        "final-secondary-sweep",
    }
)

PLAN_FORCE_FULL_SOURCES = frozenset({"operator", "automatic"})

# The generation of plan state that can form a complete candidate key.  A legacy
# unversioned plan has no execution-strategy or risk-matrix identity, so staged
# planning is refused rather than degraded.
PLAN_KEY_GENERATION = 1

OPERATOR_PLAN_FORCE_FULL_REASON = (
    "operator force-full: the complete plan board is authorized by "
    "--plan-review-force-full"
)

PLAN_PRE_PANEL_SAFETY_MESSAGE = (
    "plan pre-panel safety cannot be established: {detail} but no qualified panel "
    "opening exists; no reviewer and no planner turn were invoked. Rerun with "
    "--plan-review-force-full to authorize the complete plan board."
)

PLAN_UNDECODABLE_HISTORY_MESSAGE = (
    "plan pre-panel safety cannot be established: the planning round-metadata record "
    "set could not be extracted ({error}), so panel state, finding ownership, and "
    "exact-plan approvals are unknowable; no reviewer and no planner turn were "
    "invoked. Restore the missing planning round-metadata records (or remove the "
    "incomplete record) and rerun. --plan-review-force-full cannot authorize the "
    "complete plan board over an unreadable record set, because approval, ownership, "
    "and qualification accounting all depend on that history."
)

# The four disjoint classes of degraded planning history.  Exactly one outcome
# each: ``absent``, ``invalid``, and ``contradictory-key`` always fall back and
# continue; only ``transport-failure`` stops the run.
PLAN_HISTORY_INTACT = "intact"
PLAN_HISTORY_ABSENT = "absent"
PLAN_HISTORY_INVALID = "invalid"
PLAN_HISTORY_CONTRADICTORY_KEY = "contradictory-key"
PLAN_HISTORY_TRANSPORT_FAILURE = "transport-failure"

PLAN_HISTORY_CLASSES = frozenset(
    {
        PLAN_HISTORY_INTACT,
        PLAN_HISTORY_ABSENT,
        PLAN_HISTORY_INVALID,
        PLAN_HISTORY_CONTRADICTORY_KEY,
        PLAN_HISTORY_TRANSPORT_FAILURE,
    }
)

# Classes that always continue under a conservative fallback.
PLAN_DEGRADED_CONTINUE_CLASSES = frozenset(
    {PLAN_HISTORY_ABSENT, PLAN_HISTORY_INVALID, PLAN_HISTORY_CONTRADICTORY_KEY}
)

_PLAN_HISTORY_FALLBACK_REASONS = {
    PLAN_HISTORY_ABSENT: (
        "planning scheduler metadata is absent from the round history, so phase, "
        "ownership, and exact-plan approvals cannot be replayed"
    ),
    PLAN_HISTORY_INVALID: (
        "planning scheduler metadata decoded as invalid, so phase, ownership, and "
        "exact-plan approvals cannot be replayed"
    ),
    PLAN_HISTORY_CONTRADICTORY_KEY: (
        "persisted planning candidate-key components contradict the canonical plan, "
        "so no stored approval or panel opening can be trusted"
    ),
}

# Patch fields a narrow planning remediation may touch.  Everything else is a
# cross-cutting contract and latches the complete board.
NARROW_PLAN_PATCH_FIELDS = frozenset(
    {"summary", "plan_steps", "deferred_work", "plan_actions", "external_dependencies"}
)

# Patch fields admitted as narrow only because a cross-cutting contract identity
# already binds their executable content (#1103).  The contract check runs
# before the field check, so a replace of ``execution_recommendation`` is narrow
# only when its contract identity is unchanged: a narrative-only edit.
NARROW_PLAN_CONTRACT_BOUND_PATCH_FIELDS = frozenset({"execution_recommendation"})

# Risk-matrix row operations a narrow planning remediation may carry.
NARROW_PLAN_MATRIX_OPERATIONS = frozenset({"matrix_add", "matrix_edit"})

# Domain tag of the execution-recommendation contract identity, so it can never
# equal the historical whole-object digest.
EXECUTION_RECOMMENDATION_CONTRACT_DOMAIN = "er-contract-v1"

# ``architecture_impact_status`` carries the status itself, not a digest, so its
# domain is the same two values the architecture-impact contract accepts.
ARCHITECTURE_IMPACT_STATUSES = frozenset({"changed", "unchanged"})


class PlanPrePanelSafetyError(AgentLoopError):
    """Staged planning cannot stay primary-only without guessing.

    Raised instead of silently spending the secondary panel early, or of
    continuing over a record set that cannot be read at all.
    """


class PlanPrePanelHumanDecisionError(PlanPrePanelSafetyError, HumanDecisionRequiredError):
    """A pre-panel planning stop that is a human decision boundary (#2069).

    The plan no-progress stop (#2098) keeps the pre-panel safety semantics
    (``except PlanPrePanelSafetyError`` still matches) and exits 4 like every
    other human-decision stop.
    """


def plan_pre_panel_safety_message(detail: str) -> str:
    return PLAN_PRE_PANEL_SAFETY_MESSAGE.format(detail=detail)


def plan_undecodable_history_message(error: object) -> str:
    detail = " ".join(str(error).split())
    if len(detail) > 300:
        detail = detail[:297].rstrip() + "..."
    return PLAN_UNDECODABLE_HISTORY_MESSAGE.format(
        error=detail or "unknown extraction error"
    )


def plan_policy_capabilities(policy: str) -> ReviewPolicyCapabilities:
    """Named planning scheduler capabilities, mirroring the PR vocabulary."""
    if policy == "all-reviewers":
        return ReviewPolicyCapabilities(
            scheduler_enabled=False,
            owner_scoped_reconciliation=False,
            selective_pausing=False,
            phase_aware=False,
            counts_avoided_calls=False,
        )
    if policy == "primary-then-panel":
        return ReviewPolicyCapabilities(
            scheduler_enabled=True,
            owner_scoped_reconciliation=True,
            selective_pausing=True,
            phase_aware=True,
            counts_avoided_calls=True,
            requires_primary=True,
            recovery_latches_force_full=True,
        )
    raise AgentLoopError(f"Unsupported plan review policy: {policy!r}.")


def classify_plan_history(
    scheduler_metadata_status: str | None,
    *,
    key_contradiction: bool = False,
    transport_failure: bool = False,
) -> str:
    """Assign one degraded-history class to authenticated planning history.

    The four classes are disjoint and ordered by authority: a record set that
    cannot be extracted at all outranks any per-record observation, and a
    contradictory key is only observable on a record that decoded cleanly.
    """
    if transport_failure:
        return PLAN_HISTORY_TRANSPORT_FAILURE
    if scheduler_metadata_status is None:
        status = "absent"
    elif not isinstance(scheduler_metadata_status, str):
        raise AgentLoopError("Planning scheduler metadata status must be a string.")
    else:
        status = scheduler_metadata_status
    if status == "absent":
        return PLAN_HISTORY_ABSENT
    if status == "invalid":
        return PLAN_HISTORY_INVALID
    if status != "valid":
        raise AgentLoopError(
            f"Unsupported planning scheduler metadata status: {status!r}."
        )
    if key_contradiction:
        return PLAN_HISTORY_CONTRADICTORY_KEY
    return PLAN_HISTORY_INTACT


def plan_history_fallback_reason(history_class: str) -> str | None:
    """The audit reason for a degraded class, or ``None`` for intact history."""
    if history_class not in PLAN_HISTORY_CLASSES:
        raise AgentLoopError(f"Unsupported planning history class: {history_class!r}.")
    return _PLAN_HISTORY_FALLBACK_REASONS.get(history_class)


def plan_history_continues(history_class: str) -> bool:
    """True when the class is a conservative fallback rather than a stop."""
    if history_class not in PLAN_HISTORY_CLASSES:
        raise AgentLoopError(f"Unsupported planning history class: {history_class!r}.")
    return history_class != PLAN_HISTORY_TRANSPORT_FAILURE


def surfaced_requirement_id_digest(requirement_ids: Sequence[str] | None) -> str:
    """Deterministic digest of the surfaced planning-requirement ID set.

    Sorted and deduplicated so the digest depends on the set in force for the
    round and not on the order the orchestrator happened to collect it in.
    """
    if isinstance(requirement_ids, (str, bytes)):
        raise AgentLoopError(
            "Surfaced planning-requirement IDs must be a sequence of strings."
        )
    values = () if requirement_ids is None else tuple(requirement_ids)
    cleaned: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise AgentLoopError(
                "Surfaced planning-requirement IDs must be non-empty strings."
            )
        cleaned.add(value.strip())
    payload = json.dumps(sorted(cleaned), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def execution_recommendation_contract_projection(value: object) -> dict | None:
    """The execution recommendation minus its non-executable narrative.

    Removes only the top-level ``rationale``, the top-level ``caveats``, and
    ``rationale`` inside each coupling-constraint entry that is a dict.  Every
    other field, including scope-item requirements and acceptance criteria,
    one-shot delivery, every child-stage field, allocations, and any unknown
    key, stays: those are copied into execution and child-issue data, so they
    are executable contract.  ``None`` for a missing or non-dict value.
    """
    if not isinstance(value, dict):
        return None
    projection = copy.deepcopy(value)
    projection.pop("rationale", None)
    projection.pop("caveats", None)
    # #2009: an accepted alias is the same contract as its canonical token.
    feasibility, feasibility_matched = normalize_staging_feasibility(
        projection.get("staging_feasibility")
    )
    if feasibility_matched:
        projection["staging_feasibility"] = feasibility
    constraints = projection.get("coupling_constraints")
    if isinstance(constraints, list):
        for entry in constraints:
            if isinstance(entry, dict):
                entry.pop("rationale", None)
    return projection


def execution_recommendation_contract_identity(value: object) -> str | None:
    """Digest of the executable execution-recommendation contract (#1103).

    ``None`` (unobserved) for a missing or non-dict recommendation, so the
    classifier keeps the transition broad instead of comparing two defaults.
    """
    projection = execution_recommendation_contract_projection(value)
    if projection is None:
        return None
    payload = json.dumps(
        {"domain": EXECUTION_RECOMMENDATION_CONTRACT_DOMAIN, "contract": projection},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _entries_by_id(value: object, id_field: str) -> dict[str, str] | None:
    """Canonical entries keyed by their string ID, or ``None`` if not keyable."""
    if not isinstance(value, list):
        return None
    keyed: dict[str, str] = {}
    for entry in value:
        if not isinstance(entry, dict):
            return None
        entry_id = entry.get(id_field)
        if not isinstance(entry_id, str) or not entry_id or entry_id in keyed:
            return None
        keyed[entry_id] = _canonical(entry)
    return keyed


_EXECUTION_RECOMMENDATION_ID_FIELDS = {
    "scope_items": "scope_item_id",
    "child_stages": "stage_id",
}


def execution_recommendation_changed_components(
    previous: object, current: object
) -> tuple[str, ...]:
    """Diagnostic names of the changed executable recommendation components.

    Compares narrative-stripped projections.  Returns the sorted top-level keys
    whose values differ; for ``scope_items`` and ``child_stages`` it adds
    ``scope_items[<id>]`` / ``child_stages[<id>]`` for each added, removed, or
    modified entry when every entry is a dict with a unique string ID.
    Diagnostics only: never used to decide a classification.
    """
    before = previous if isinstance(previous, dict) else {}
    after = current if isinstance(current, dict) else {}
    names: list[str] = []
    for key in sorted(set(before) | set(after), key=str):
        if key in before and key in after and _canonical(before[key]) == _canonical(
            after[key]
        ):
            continue
        names.append(str(key))
        id_field = _EXECUTION_RECOMMENDATION_ID_FIELDS.get(key)
        if id_field is None:
            continue
        before_entries = _entries_by_id(before.get(key, []), id_field)
        after_entries = _entries_by_id(after.get(key, []), id_field)
        if before_entries is None or after_entries is None:
            continue
        for entry_id in sorted(set(before_entries) | set(after_entries)):
            if before_entries.get(entry_id) != after_entries.get(entry_id):
                names.append(f"{key}[{entry_id}]")
    return tuple(names)


@dataclass(frozen=True)
class PlanCandidateKey:
    """The one canonical exact-plan candidate key.

    Used identically by scheduler records, carried approvals, panel-opening
    evidence, and resume.  ``complete`` is the generation-1 gate: a key missing
    any component, or carrying a non-1 execution-strategy contract version,
    cannot supply an approval or a panel opening.
    """

    subject: str | None
    aggregate_plan_identity: str | None
    execution_strategy_identity: str | None
    risk_test_matrix_identity: str | None
    surfaced_requirement_id_digest: str | None
    execution_strategy_contract_version: int | None = PLAN_KEY_GENERATION

    def __post_init__(self) -> None:
        for name in (
            "subject",
            "aggregate_plan_identity",
            "execution_strategy_identity",
            "risk_test_matrix_identity",
            "surfaced_requirement_id_digest",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise AgentLoopError(
                    f"Planning candidate key component {name!r} must be a non-empty string."
                )
            object.__setattr__(self, name, value.strip())
        version = self.execution_strategy_contract_version
        if version is not None and (
            isinstance(version, bool) or not isinstance(version, int)
        ):
            raise AgentLoopError(
                "Planning candidate key execution_strategy_contract_version must be an integer."
            )

    @property
    def components(self) -> tuple[object, ...]:
        """The ordered tuple that defines key identity."""
        return (
            self.subject,
            self.aggregate_plan_identity,
            self.execution_strategy_identity,
            self.risk_test_matrix_identity,
            self.surfaced_requirement_id_digest,
        )

    @property
    def missing_components(self) -> tuple[str, ...]:
        names = (
            "subject",
            "aggregate_plan_identity",
            "execution_strategy_identity",
            "risk_test_matrix_identity",
            "surfaced_requirement_id_digest",
        )
        return tuple(name for name in names if getattr(self, name) is None)

    @property
    def complete(self) -> bool:
        return (
            not self.missing_components
            and self.execution_strategy_contract_version == PLAN_KEY_GENERATION
        )

    def incompleteness_reason(self) -> str | None:
        missing = self.missing_components
        if missing:
            return (
                "the candidate plan key is missing component(s) "
                f"{', '.join(missing)}"
            )
        if self.execution_strategy_contract_version != PLAN_KEY_GENERATION:
            return (
                "the candidate plan key carries execution-strategy contract version "
                f"{self.execution_strategy_contract_version!r}, not generation "
                f"{PLAN_KEY_GENERATION}"
            )
        return None

    def matches(self, other: "PlanCandidateKey | None") -> bool:
        """Component-for-component equality between two complete keys."""
        if other is None:
            return False
        if not self.complete or not other.complete:
            return False
        return self.components == other.components

    def plan_identity_matches(self, other: "PlanCandidateKey | None") -> bool:
        """Key equality that ignores only ``surfaced_requirement_id_digest``.

        Not to be confused with the plan-identity digest helper: this compares
        two candidate keys component by component, skipping the surfaced
        requirement digest.  Both keys must be ``complete``.  A difference in
        the requirement digest alone is a requirement change, not a plan
        change (#2234); approval binding still uses the exact :meth:`matches`.
        """
        if other is None:
            return False
        if not self.complete or not other.complete:
            return False
        return self._plan_components == other._plan_components

    @property
    def _plan_components(self) -> tuple[object, ...]:
        """Every identity component except the surfaced requirement digest."""
        return (
            self.subject,
            self.aggregate_plan_identity,
            self.execution_strategy_identity,
            self.risk_test_matrix_identity,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "subject": self.subject,
            "aggregate_plan_identity": self.aggregate_plan_identity,
            "execution_strategy_identity": self.execution_strategy_identity,
            "risk_test_matrix_identity": self.risk_test_matrix_identity,
            "surfaced_requirement_id_digest": self.surfaced_requirement_id_digest,
            "execution_strategy_contract_version": (
                self.execution_strategy_contract_version
            ),
        }

    @classmethod
    def from_mapping(cls, value: object) -> "PlanCandidateKey":
        if not isinstance(value, dict):
            raise AgentLoopError("Malformed planning candidate key.")
        version = value.get("execution_strategy_contract_version")
        if version is not None and (
            isinstance(version, bool) or not isinstance(version, int)
        ):
            raise AgentLoopError(
                "Malformed planning candidate key execution-strategy contract version."
            )
        components: dict[str, object] = {}
        for name in (
            "subject",
            "aggregate_plan_identity",
            "execution_strategy_identity",
            "risk_test_matrix_identity",
            "surfaced_requirement_id_digest",
        ):
            raw = value.get(name)
            if raw is not None and not isinstance(raw, str):
                raise AgentLoopError(
                    f"Malformed planning candidate key component {name!r}."
                )
            components[name] = raw
        return cls(
            subject=components["subject"],
            aggregate_plan_identity=components["aggregate_plan_identity"],
            execution_strategy_identity=components["execution_strategy_identity"],
            risk_test_matrix_identity=components["risk_test_matrix_identity"],
            surfaced_requirement_id_digest=components[
                "surfaced_requirement_id_digest"
            ],
            execution_strategy_contract_version=version,
        )


@dataclass(frozen=True)
class PlanCrossCuttingContracts:
    """The authenticated cross-cutting contracts a narrow revision preserves.

    These are identities and digests, never prose: the classifier compares them
    for equality and never attempts to attribute a patch operation to a finding
    or an owner, because the authenticated patch carries no such linkage.
    """

    execution_recommendation_identity: str | None = None
    human_requirement_disposition_digest: str | None = None
    additional_closing_issue_ids: tuple[str, ...] = ()
    architecture_impact_status: str | None = None
    # Diagnostics only (#1103): the narrative-stripped recommendation used to
    # name changed components in a broad reason.  Never compared, never
    # required, never persisted.
    execution_recommendation_projection: dict | None = field(
        default=None, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        ids = tuple(self.additional_closing_issue_ids)
        if any(not isinstance(item, str) or not item for item in ids):
            raise AgentLoopError(
                "additional_closing_issue_ids entries must be non-empty strings."
            )
        object.__setattr__(self, "additional_closing_issue_ids", tuple(sorted(set(ids))))
        # Normalize every required identity so that only an observed, non-blank
        # string counts.  A non-string is a contract violation and raises; a
        # blank or whitespace-only string becomes ``None`` so it is reported
        # unobserved, never silently compared equal to another blank.
        for name in self.REQUIRED_IDENTITY_FIELDS:
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, str):
                raise AgentLoopError(
                    f"Cross-cutting plan contract {name!r} must be a string or None."
                )
            cleaned = value.strip()
            object.__setattr__(self, name, cleaned or None)
        status = self.architecture_impact_status
        if status is not None and status not in ARCHITECTURE_IMPACT_STATUSES:
            raise AgentLoopError(
                "Cross-cutting plan contract 'architecture_impact_status' must be one "
                f"of {', '.join(sorted(ARCHITECTURE_IMPACT_STATUSES))}, not {status!r}."
            )

    # ``additional_closing_issue_ids`` is deliberately excluded: an empty
    # closing-issue set is a real, complete declaration.  The other three are
    # identities that must be observed, never defaulted, or two incomplete
    # objects would compare equal and pass an unauthenticated revision as
    # narrow.
    REQUIRED_IDENTITY_FIELDS = (
        "execution_recommendation_identity",
        "human_requirement_disposition_digest",
        "architecture_impact_status",
    )

    @property
    def missing_identities(self) -> tuple[str, ...]:
        """Required identities that were not observed as a non-blank string."""
        return tuple(
            name
            for name in self.REQUIRED_IDENTITY_FIELDS
            if not isinstance(getattr(self, name), str)
            or not getattr(self, name).strip()
        )

    @property
    def complete(self) -> bool:
        return not self.missing_identities

    def differences(self, other: "PlanCrossCuttingContracts") -> tuple[str, ...]:
        names = (
            "execution_recommendation_identity",
            "human_requirement_disposition_digest",
            "additional_closing_issue_ids",
            "architecture_impact_status",
        )
        return tuple(
            name for name in names if getattr(self, name) != getattr(other, name)
        )


@dataclass(frozen=True)
class PlanRevisionDescriptor:
    """Authenticated facts about the revision that produced the current key."""

    response_form: str | None = None
    semantic_patch_contract_version: int | None = None
    base_state_identity: str | None = None
    sidecar_bound: bool = True
    operation_fields: tuple[str, ...] = ()
    matrix_operations: tuple[str, ...] = ()
    # True only when the caller observed the authenticated patch's operation
    # set, so an empty set is a real dispositions-only hold (#2156) rather
    # than a defaulted value.
    operations_observed: bool = False
    # True only when the caller observed that the current sidecar was
    # published for the round being scheduled, i.e. a planner turn produced
    # it.  A reviewer-only phase advance re-reviews an earlier sidecar.
    newly_published: bool = False

    def __post_init__(self) -> None:
        for name in ("operation_fields", "matrix_operations"):
            values = tuple(getattr(self, name))
            if any(not isinstance(item, str) or not item for item in values):
                raise AgentLoopError(
                    f"Planning revision {name} entries must be non-empty strings."
                )
            object.__setattr__(self, name, values)

    @property
    def is_hold(self) -> bool:
        """An observed, authenticated zero-operation semantic patch (#2156)."""
        return (
            self.authenticated_semantic_patch
            and self.operations_observed
            and not self.operation_fields
            and not self.matrix_operations
        )

    @property
    def authenticated_semantic_patch(self) -> bool:
        return (
            self.response_form == "semantic-patch-v1"
            and self.semantic_patch_contract_version == 1
            and self.sidecar_bound
            and isinstance(self.base_state_identity, str)
            and bool(self.base_state_identity)
        )


@dataclass(frozen=True)
class PlanTransitionClassification:
    """``recheck``, ``narrow``, or ``broad`` for one planning transition."""

    kind: str
    reason: str

    def __post_init__(self) -> None:
        if self.kind not in {"recheck", "narrow", "broad"}:
            raise AgentLoopError(
                f"Unsupported plan transition classification: {self.kind!r}."
            )

    @property
    def recheck(self) -> bool:
        return self.kind == "recheck"

    @property
    def narrow(self) -> bool:
        return self.kind == "narrow"

    @property
    def broad(self) -> bool:
        return self.kind == "broad"

    @property
    def owner_scoped(self) -> bool:
        """Narrow and recheck transitions both keep owner-scoped remediation."""
        return self.kind in {"recheck", "narrow"}


@dataclass(frozen=True)
class PlanReviewSchedulingContract:
    """Immutable in-flight planning scheduler contract.

    Carries no PR-only broad-rule or scope-digest state, because the planning
    flow has no diff to classify.
    """

    required_reviewers: tuple[str, ...]
    policy: str = "all-reviewers"
    primary_reviewer: str | None = None

    def __post_init__(self) -> None:
        reviewers = tuple(self.required_reviewers)
        if (
            not reviewers
            or any(not isinstance(item, str) or not item for item in reviewers)
            or len(set(reviewers)) != len(reviewers)
        ):
            raise AgentLoopError(
                "Plan scheduler contract requires a unique reviewer set."
            )
        capabilities = plan_policy_capabilities(self.policy)
        primary = self.primary_reviewer
        if primary is not None and (not isinstance(primary, str) or not primary):
            raise AgentLoopError(
                "Plan scheduler primary reviewer must be a non-empty string."
            )
        if capabilities.requires_primary:
            if len(reviewers) < 2:
                raise AgentLoopError(
                    "primary-then-panel plan review requires one primary and at least "
                    "one secondary reviewer."
                )
            if primary not in reviewers:
                raise AgentLoopError(
                    "primary-then-panel plan review primary reviewer must be a member "
                    "of the reviewer board."
                )
        elif primary is not None:
            raise AgentLoopError(
                "A primary plan reviewer may only be configured with "
                "primary-then-panel plan review."
            )
        object.__setattr__(self, "required_reviewers", reviewers)
        object.__setattr__(self, "primary_reviewer", primary)

    @property
    def secondary_reviewers(self) -> tuple[str, ...]:
        return tuple(
            name for name in self.required_reviewers if name != self.primary_reviewer
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "required_reviewers": list(self.required_reviewers),
            "policy": self.policy,
            "primary_reviewer": self.primary_reviewer,
        }

    @classmethod
    def from_mapping(cls, value: object) -> "PlanReviewSchedulingContract":
        if not isinstance(value, dict):
            raise AgentLoopError("Malformed plan scheduler contract.")
        reviewers = value.get("required_reviewers")
        policy = value.get("policy")
        primary = value.get("primary_reviewer")
        if (
            not isinstance(reviewers, list)
            or any(not isinstance(item, str) or not item for item in reviewers)
            or not isinstance(policy, str)
            or (primary is not None and not isinstance(primary, str))
        ):
            raise AgentLoopError("Incomplete plan scheduler contract.")
        return cls(
            required_reviewers=tuple(reviewers),
            policy=policy,
            primary_reviewer=primary,
        )


@dataclass(frozen=True)
class PlanSchedulerSnapshot:
    """Everything the planning decision depends on, reconstructed by the caller."""

    contract: PlanReviewSchedulingContract
    previous_key: PlanCandidateKey | None = None
    current_key: PlanCandidateKey | None = None
    obligations: tuple[ReviewObligation, ...] = ()
    # Automatic full-board request.  Honored only after a qualified panel
    # opening; before one it degrades to a strict primary-only full-context turn.
    force_full: bool = False
    force_full_source: str | None = None
    # Explicit operator authorization (``--plan-review-force-full`` or a
    # persisted operator-sourced latch).  It always selects the complete board,
    # except over an unreadable record set.
    operator_force_full: bool = False
    # True only when comment-ordered history holds a qualified panel opening.
    panel_evidence: bool = False
    phase: str | None = None
    fallback_reasons: tuple[str, ...] = ()
    degraded_history_class: str = PLAN_HISTORY_INTACT
    # Blocking secondary plan reviews recorded before any qualified opening.
    # They are unqualified artifacts: never approvals, never ownership.
    premature_secondary_reviews: tuple[str, ...] = ()
    transport_error: object | None = None
    # Pre-epoch secondary obligations carried across a recorded plan primary
    # change (#1377).  They keep their owners and block approval, but are
    # exempt from the pre-panel safety stop; the panel reopens for them once
    # the new primary approves the exact plan.
    carried_obligations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        source = self.force_full_source
        if source is not None and source not in PLAN_FORCE_FULL_SOURCES:
            raise AgentLoopError(f"Unsupported plan force-full source: {source!r}.")
        if self.degraded_history_class not in PLAN_HISTORY_CLASSES:
            raise AgentLoopError(
                f"Unsupported planning history class: {self.degraded_history_class!r}."
            )
        if self.phase is not None and self.phase not in PLAN_SCHEDULER_PHASES:
            raise AgentLoopError(
                f"Unsupported plan scheduler phase checkpoint: {self.phase!r}."
            )
        object.__setattr__(
            self,
            "premature_secondary_reviews",
            tuple(sorted(set(self.premature_secondary_reviews))),
        )
        object.__setattr__(self, "obligations", tuple(self.obligations))
        object.__setattr__(self, "fallback_reasons", tuple(self.fallback_reasons))

    @property
    def active_obligations(self) -> tuple[ReviewObligation, ...]:
        return tuple(item for item in self.obligations if item.active)

    @property
    def pending_owners(self) -> frozenset[str]:
        return frozenset(
            owner
            for obligation in self.active_obligations
            for owner in obligation.pending_owners
        )


@dataclass(frozen=True)
class PlanSchedulingDecision:
    selected_reviewers: tuple[str, ...]
    paused_reviewers: tuple[tuple[str, str], ...]
    reason: str
    classification: PlanTransitionClassification
    phase: str = "full-board"
    primary_reviewer: str | None = None
    active_owners: tuple[str, ...] = ()
    calls_avoided: int = 0
    final_sweep: bool = False
    degraded_history_class: str = PLAN_HISTORY_INTACT
    # True when the decision raises the durable ``automatic`` post-panel latch.
    latches_force_full: bool = False
    # True when this decision itself records a qualified panel opening.
    records_panel_opening: bool = False


_HOLD_REASON = (
    "the revision is a dispositions-only hold with no patch operations; "
    "a hold gets a full re-review of the planner's notes"
)


REQUIREMENT_ONLY_RECHECK_REASON = (
    "only the surfaced planning-requirement set changed; every plan component is unchanged"
)


def classify_plan_transition(
    previous_key: PlanCandidateKey | None,
    current_key: PlanCandidateKey | None,
    revision: PlanRevisionDescriptor | None = None,
    *,
    previous_contracts: PlanCrossCuttingContracts | None = None,
    current_contracts: PlanCrossCuttingContracts | None = None,
    ledger_reconstructible: bool = True,
) -> PlanTransitionClassification:
    """Classify one planning transition from authenticated data only.

    ``recheck`` when the candidate key is unchanged, ``narrow`` for an
    authenticated ``semantic-patch-v1`` revision bound to the immediately
    preceding base identity that touches only plan prose, plan steps, deferred
    allocations, risk-matrix row add/edit operations, and the narrative of the
    execution recommendation while every cross-cutting contract is unchanged,
    and ``broad`` for everything else.
    """
    if not ledger_reconstructible:
        return PlanTransitionClassification(
            "broad", "the active plan finding ledger is not reconstructible"
        )
    if current_key is None:
        return PlanTransitionClassification(
            "broad", "no candidate plan key is available for this round"
        )
    incomplete = current_key.incompleteness_reason()
    if incomplete is not None:
        return PlanTransitionClassification("broad", incomplete)
    if previous_key is None:
        return PlanTransitionClassification(
            "broad", "no previous candidate plan key is available for comparison"
        )
    previous_incomplete = previous_key.incompleteness_reason()
    if previous_incomplete is not None:
        return PlanTransitionClassification(
            "broad", f"the previous candidate plan key is unusable: {previous_incomplete}"
        )
    if revision is not None and revision.is_hold and revision.newly_published:
        # Checked before the unchanged-key recheck: a repeated identical hold
        # republishes the same candidate key, but it is a new planner turn
        # whose dispute notes every reviewer re-reads (#2156).
        return PlanTransitionClassification("broad", _HOLD_REASON)
    if current_key.matches(previous_key):
        return PlanTransitionClassification(
            "recheck", "the candidate plan key is unchanged"
        )
    if current_key.plan_identity_matches(previous_key):
        # Only the surfaced planning-requirement digest moved (#2234).  Every
        # approval stays exact-key bound, so reviewers still re-approve the
        # identical plan, but this is not a broad plan change and must not
        # latch the post-panel full board.
        return PlanTransitionClassification("recheck", REQUIREMENT_ONLY_RECHECK_REASON)
    if revision is None:
        return PlanTransitionClassification(
            "broad", "the candidate plan key changed with no authenticated revision"
        )
    if not revision.authenticated_semantic_patch:
        return PlanTransitionClassification(
            "broad",
            "the revision is not an authenticated semantic-patch-v1 with a bound sidecar",
        )
    if revision.base_state_identity != previous_key.aggregate_plan_identity:
        return PlanTransitionClassification(
            "broad",
            "the revision patch is not bound to the immediately preceding plan identity",
        )
    if previous_contracts is None or current_contracts is None:
        return PlanTransitionClassification(
            "broad", "the cross-cutting plan contract identities are unavailable"
        )
    unobserved = tuple(
        sorted(
            set(previous_contracts.missing_identities)
            | set(current_contracts.missing_identities)
        )
    )
    if unobserved:
        # Never compare two defaulted objects for equality: an unobserved
        # identity is not evidence that the contract is unchanged.
        return PlanTransitionClassification(
            "broad",
            "the cross-cutting plan contract identity/identities "
            f"{', '.join(unobserved)} could not be observed on both sides",
        )
    changed = previous_contracts.differences(current_contracts)
    if changed:
        rendered: list[str] = []
        for name in changed:
            if (
                name == "execution_recommendation_identity"
                and previous_contracts.execution_recommendation_projection is not None
                and current_contracts.execution_recommendation_projection is not None
            ):
                components = execution_recommendation_changed_components(
                    previous_contracts.execution_recommendation_projection,
                    current_contracts.execution_recommendation_projection,
                )
                if components:
                    name = f"{name} ({', '.join(components)})"
            rendered.append(name)
        return PlanTransitionClassification(
            "broad", f"cross-cutting plan contract(s) changed: {', '.join(rendered)}"
        )
    if not revision.operation_fields and not revision.matrix_operations:
        if revision.operations_observed:
            # A dispositions-only hold (#2156) changes no plan content, but it
            # carries the planner's dispute notes, so reviewers re-read it in
            # full rather than taking a narrow shortcut.
            return PlanTransitionClassification("broad", _HOLD_REASON)
        # Without an observed operation set, an empty set is a defaulted
        # value, not evidence: there is nothing to check against the narrow
        # field and matrix-operation allowances.
        return PlanTransitionClassification(
            "broad",
            "the candidate plan key changed but the revision reports no "
            "authenticated patch operations to classify",
        )
    outside = tuple(
        sorted(
            {
                field_name
                for field_name in revision.operation_fields
                if field_name not in NARROW_PLAN_PATCH_FIELDS
                # Reached only after every cross-cutting contract, including
                # the execution-recommendation contract identity, compared
                # unchanged above.
                and field_name not in NARROW_PLAN_CONTRACT_BOUND_PATCH_FIELDS
            }
        )
    )
    if outside:
        return PlanTransitionClassification(
            "broad",
            f"the revision replaces field(s) outside narrow remediation: {', '.join(outside)}",
        )
    matrix_outside = tuple(
        sorted(
            {
                operation
                for operation in revision.matrix_operations
                if operation not in NARROW_PLAN_MATRIX_OPERATIONS
            }
        )
    )
    if matrix_outside:
        return PlanTransitionClassification(
            "broad",
            "the revision carries risk-matrix operation(s) beyond row add/edit: "
            f"{', '.join(matrix_outside)}",
        )
    return PlanTransitionClassification(
        "narrow",
        "the revision edits plan prose, plan steps, deferred allocations, and "
        "risk-matrix rows while every cross-cutting contract is unchanged",
    )


def _degraded_fallback(snapshot: PlanSchedulerSnapshot) -> tuple[bool, str | None]:
    """Whether degraded history forces a fallback, and its audit reason."""
    history_class = snapshot.degraded_history_class
    if history_class not in PLAN_DEGRADED_CONTINUE_CLASSES:
        return False, None
    return True, plan_history_fallback_reason(history_class)


def select_plan_reviewers(
    snapshot: PlanSchedulerSnapshot,
    classification: PlanTransitionClassification,
    *,
    qualifying_approvals: Sequence[str] = (),
    unavailable_reviewers: Sequence[str] = (),
    phase: str | None = None,
) -> PlanSchedulingDecision:
    """Choose the plan reviewer board for one round.

    Unavailable reviewers stay required: nothing here waives an approval.  A
    transport extraction failure is the only history class that stops the run,
    and the operator override cannot recover it.
    """
    contract = snapshot.contract
    required = contract.required_reviewers
    unavailable = set(unavailable_reviewers)
    available_required = tuple(name for name in required if name not in unavailable)
    approvals = set(qualifying_approvals)
    capabilities = plan_policy_capabilities(contract.policy)
    primary = contract.primary_reviewer
    required_names = set(required)
    history_class = snapshot.degraded_history_class

    if history_class == PLAN_HISTORY_TRANSPORT_FAILURE:
        # Checked before the operator override on purpose: approval, ownership,
        # and qualification accounting all depend on a readable record set.
        raise PlanPrePanelSafetyError(
            plan_undecodable_history_message(
                snapshot.transport_error
                if snapshot.transport_error is not None
                else "the planning round-metadata record set could not be extracted"
            )
        )

    checkpoint_phase = phase if phase is not None else snapshot.phase
    if checkpoint_phase is not None and checkpoint_phase not in PLAN_SCHEDULER_PHASES:
        raise AgentLoopError(
            f"Unsupported plan scheduler phase checkpoint: {checkpoint_phase!r}."
        )

    # A secondary approval recorded before any qualified panel opening is an
    # unqualified artifact by the policy's own rule: the panel has not yet run,
    # so that reviewer never performed the independent audit the panel exists
    # for.  Dropping it here keeps it out of selection, the pause reasons, and
    # the calls-avoided accounting alike, so it can never shrink the first
    # `secondary-audit` board.
    premature_approvals: tuple[str, ...] = ()
    if capabilities.requires_primary and not snapshot.panel_evidence:
        premature_approvals = tuple(
            sorted(name for name in approvals if name != primary)
        )
        approvals -= set(premature_approvals)

    degraded, degraded_reason = _degraded_fallback(snapshot)
    fallback_reasons = tuple(
        dict.fromkeys(
            tuple(snapshot.fallback_reasons)
            + ((degraded_reason,) if degraded_reason else ())
        )
    )
    fallback_detail = "; ".join(fallback_reasons)
    force_full = snapshot.force_full or degraded

    latches_force_full = False
    records_panel_opening = False
    active_obligations = snapshot.active_obligations
    pending_owner_set = set(snapshot.pending_owners)

    if contract.policy == "all-reviewers":
        selected = available_required
        selected_phase = "full-board"
        reason = "compatibility policy"
    elif snapshot.operator_force_full:
        selected = available_required
        selected_phase = "full-board"
        records_panel_opening = True
        reason = OPERATOR_PLAN_FORCE_FULL_REASON
        superseded = tuple(
            name for name in snapshot.premature_secondary_reviews if name in required_names
        )
        if superseded:
            reason += (
                "; superseded premature secondary plan review(s) from "
                f"{', '.join(superseded)} are excluded from approval and ownership "
                "accounting and supplied only as non-authoritative context"
            )
    else:
        panel_opened = snapshot.panel_evidence
        primary_approved = primary is not None and primary in approvals
        if degraded and not panel_opened:
            # Degraded history cannot establish an exact-plan approval, so it can
            # never open the panel; it degrades to the strict primary-only turn.
            primary_approved = False
        if not panel_opened:
            secondaries = required_names - {primary}
            premature = tuple(
                name for name in snapshot.premature_secondary_reviews if name in secondaries
            )
            # A readable degraded class always continues under the conservative
            # fallback, so it takes deterministic precedence over both
            # ownership-ambiguity diagnostics: the same durable history must
            # never both continue and stop.  The strict primary-only turn below
            # is already the safest board, and the ownership claims that would
            # otherwise raise come from exactly the history that decoded as
            # absent, invalid, or contradictory.
            if premature and not degraded:
                raise PlanPrePanelSafetyError(
                    plan_pre_panel_safety_message(
                        "an interrupted round holds a premature blocking plan review "
                        f"from configured secondary reviewer(s) {', '.join(premature)}"
                    )
                )
            carried = set(snapshot.carried_obligations)
            secondary_pending = {
                owner
                for obligation in active_obligations
                if obligation.item_id not in carried
                for owner in obligation.pending_owners
            } & secondaries
            if secondary_pending and not degraded:
                # Secondaries are never plan-finding owners before their first
                # legitimate panel invocation; do not guess ownership and do not
                # spend the panel silently.
                item_ids = sorted(
                    obligation.item_id
                    for obligation in active_obligations
                    if obligation.item_id not in carried
                    and set(obligation.pending_owners) & secondary_pending
                )
                raise PlanPrePanelSafetyError(
                    plan_pre_panel_safety_message(
                        f"plan finding(s) {', '.join(item_ids)} are pending on "
                        "configured secondary reviewer(s) "
                        f"{', '.join(sorted(secondary_pending))}"
                    )
                )
            if not primary_approved:
                selected = (primary,) if primary in available_required else ()
                selected_phase = "primary"
                strict_reasons: list[str] = []
                if force_full or fallback_detail:
                    strict_reasons.append(
                        fallback_detail or "automatic full-board fallback requested"
                    )
                if not classification.owner_scoped and (
                    active_obligations or snapshot.previous_key is not None
                ):
                    strict_reasons.append(classification.reason)
                if degraded and premature:
                    strict_reasons.append(
                        "premature blocking plan review(s) from "
                        f"{', '.join(premature)} are unqualified artifacts of the "
                        "degraded history and establish no finding, ownership, or "
                        "approval"
                    )
                if degraded and secondary_pending:
                    strict_reasons.append(
                        "secondary-owned plan finding claims from "
                        f"{', '.join(sorted(secondary_pending))} come from the same "
                        "degraded history and are not authoritative ownership"
                    )
                if strict_reasons:
                    reason = (
                        STRICT_PRE_PANEL_PREFIX
                        + "; ".join(dict.fromkeys(strict_reasons))
                        + "; primary re-invoked with full context"
                    )
                elif active_obligations:
                    # Primary blocking loop: the primary rechecks its own plan
                    # findings on each candidate key until it approves.
                    reason = (
                        "primary phase: primary rechecks its plan findings before the "
                        "secondary panel"
                    )
                else:
                    reason = (
                        "primary phase: an exact-plan primary approval is required "
                        "before the secondary panel"
                    )
            else:
                # An exact-key primary approval opens the panel: every available
                # secondary lacking a qualified exact-plan approval receives its
                # first independent audit against the complete issue context and
                # the byte-identical candidate plan.
                selected = tuple(
                    name
                    for name in available_required
                    if name != primary and name not in approvals
                )
                selected_phase = "secondary-audit"
                records_panel_opening = True
                reason = (
                    "independent secondary audit after an exact-plan primary approval"
                )
                if premature_approvals:
                    reason += (
                        "; premature plan approval(s) from "
                        f"{', '.join(premature_approvals)} predate any qualified "
                        "opening, are not carried, and do not shrink this audit"
                    )
                remaining = sorted(
                    obligation.item_id for obligation in active_obligations
                )
                if remaining:
                    reason += (
                        f"; non-reviewer plan obligations remain: {', '.join(remaining)}; "
                        "planner repair follows under post-panel rules"
                    )
        elif force_full:
            selected = available_required
            selected_phase = "full-board"
            latches_force_full = degraded or snapshot.force_full_source == "automatic"
            reason = POST_PANEL_PREFIX + "force-full latch" + (
                f" ({fallback_detail})" if fallback_detail else ""
            )
        elif classification.broad:
            # Any cross-cutting contract change, full-state rewrite, unbindable
            # sidecar, or unreconstructible ledger reactivates the complete
            # board once the panel has opened, and raises the durable automatic
            # latch so the run cannot narrow back to owner-scoped remediation on
            # the next transition.
            selected = available_required
            selected_phase = "full-board"
            latches_force_full = True
            reason = (
                f"{POST_PANEL_PREFIX}full plan board required after panel evidence: "
                f"{classification.reason}"
            )
        elif active_obligations:
            owners = set(pending_owner_set)
            owners.add(primary)
            selected = tuple(
                name
                for name in available_required
                if name in owners and name not in approvals
            )
            selected_phase = "remediation"
            reason = (
                f"{POST_PANEL_PREFIX}narrow plan remediation: finding owners from the "
                "canonical ledger and the primary must recheck"
            )
        elif not primary_approved:
            selected = (primary,) if primary in available_required else ()
            selected_phase = "remediation"
            reason = (
                "remediation: an exact-plan primary approval is outstanding before the "
                "final secondary sweep"
            )
        else:
            selected = tuple(
                name for name in available_required if name not in approvals
            )
            selected_phase = "final-secondary-sweep"
            reason = "final exact-plan sweep for every required reviewer still missing an approval"

    selected_set = set(selected)
    paused: list[tuple[str, str]] = []
    for name in required:
        if name in selected_set:
            continue
        if name in unavailable:
            pause_reason = "reviewer unavailable; required plan approval remains outstanding"
        elif name in approvals:
            pause_reason = "qualifying exact-plan approval carried; no new turn needed"
        elif contract.policy == "all-reviewers":
            pause_reason = "compatibility scheduling did not select this reviewer"
        elif selected_phase == "primary":
            pause_reason = (
                "primary phase; the secondary panel waits for an exact-plan primary approval"
            )
        elif selected_phase == "secondary-audit":
            pause_reason = (
                "secondary audit has not selected this already qualifying reviewer"
            )
        elif selected_phase == "remediation":
            pause_reason = (
                "remediation did not identify this reviewer as a ledger owner or the "
                "primary; a final exact-plan sweep follows clearance"
            )
        elif selected_phase == "final-secondary-sweep":
            pause_reason = "final exact-plan sweep did not select this reviewer"
        else:
            pause_reason = "reviewer was not selected by the full plan board transition"
        paused.append((name, pause_reason))

    eligible = len(
        tuple(
            name
            for name in required
            if name not in approvals and name not in unavailable
        )
    )
    avoided = (
        max(0, eligible - len(selected)) if capabilities.counts_avoided_calls else 0
    )
    active_owners = tuple(sorted(pending_owner_set))
    return PlanSchedulingDecision(
        selected_reviewers=tuple(selected),
        paused_reviewers=tuple(paused),
        reason=reason,
        classification=classification,
        phase=selected_phase,
        primary_reviewer=primary,
        active_owners=active_owners,
        calls_avoided=avoided,
        final_sweep=selected_phase == "final-secondary-sweep",
        degraded_history_class=history_class,
        latches_force_full=latches_force_full,
        records_panel_opening=records_panel_opening,
    )


def make_plan_contract(
    required_reviewers: Sequence[str],
    policy: str,
    primary_reviewer: str | None = None,
) -> PlanReviewSchedulingContract:
    return PlanReviewSchedulingContract(
        required_reviewers=tuple(required_reviewers),
        policy=policy,
        primary_reviewer=primary_reviewer,
    )
