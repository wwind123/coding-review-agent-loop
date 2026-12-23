"""Shared exceptions for the agent loop."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .containment import ContainmentEvidence


class AgentLoopError(RuntimeError):
    """Raised for expected orchestration failures."""


class CheckoutVerificationError(AgentLoopError):
    """An assigned checkout no longer matches what agent-loop last left in it.

    Fail-closed and non-retryable: the checkout was changed outside agent-loop
    (or could not be inspected), so no agent turn may start in it.
    """


TO_CLEAR_LABEL = "To clear: "
SAFE_TO_AUTOMATE_LABEL = "Safe to automate: "
_SAFE_TO_AUTOMATE_RE = re.compile(r"Safe to automate: (yes|no) - (\S.*)")


@dataclass(frozen=True)
class HumanDecisionParts:
    """The three parts of a human-decision stop message (#2069)."""

    what: str
    clear: str
    safe_to_automate: bool
    automation_note: str


def _single_line(label: str, value: str) -> str:
    text = " ".join(str(value).split())
    if not text:
        raise ValueError(f"human-decision {label} must be non-blank")
    return text


def render_human_decision(
    *, what: str, clear: str, safe_to_automate: bool, automation_note: str
) -> str:
    """Render the uniform three-part human-decision stop message (#2069).

    ``what`` (what happened) is kept verbatim and may span lines; it is
    followed by exactly two final labelled lines: ``To clear: <the one
    command or action that clears the stop>`` and ``Safe to automate:
    yes|no - <reason>``.  Nothing ever follows the ``Safe to automate`` line.
    """
    body = str(what).rstrip()
    if not body.strip():
        raise ValueError("human-decision what must be non-blank")
    verdict = "yes" if safe_to_automate else "no"
    return (
        f"{body}\n{TO_CLEAR_LABEL}{_single_line('clear', clear)}\n"
        f"{SAFE_TO_AUTOMATE_LABEL}{verdict} - {_single_line('automation note', automation_note)}"
    )


def parse_human_decision(text: str) -> HumanDecisionParts | None:
    """Inverse of :func:`render_human_decision`; ``None`` for any other shape."""
    lines = str(text).split("\n")
    if len(lines) < 3:
        return None
    match = _SAFE_TO_AUTOMATE_RE.fullmatch(lines[-1])
    clear_line = lines[-2]
    if match is None or not clear_line.startswith(TO_CLEAR_LABEL):
        return None
    clear = clear_line[len(TO_CLEAR_LABEL):]
    what = "\n".join(lines[:-2])
    if not clear.strip() or not what.strip():
        return None
    return HumanDecisionParts(
        what=what,
        clear=clear,
        safe_to_automate=match.group(1) == "yes",
        automation_note=match.group(2),
    )


class HumanDecisionRequiredError(AgentLoopError):
    """The run reached a deliberate operator decision boundary.

    Every human-decision stop raises this class (exit code 4) with the
    three-part message from :func:`render_human_decision` (#2069).  Build it
    with :meth:`decision`, or from a registered renderer's output (see
    ``HUMAN_DECISION_RENDERERS``); a message that must cross functions
    travels as an already-built error object.
    """

    EXIT_CODE = 4

    @classmethod
    def decision(
        cls, *, what: str, clear: str, safe_to_automate: bool, automation_note: str
    ):
        return cls(
            render_human_decision(
                what=what,
                clear=clear,
                safe_to_automate=safe_to_automate,
                automation_note=automation_note,
            )
        )

    def with_context(self, extra: str):
        """The same stop with ``extra`` appended inside the 'what' part.

        Context therefore never trails the ``Safe to automate`` line, and the
        result keeps this error's class.
        """
        text = str(self)
        parts = parse_human_decision(text)
        if parts is None:
            parts = HumanDecisionParts(
                what=text,
                clear="Resolve the condition described above, then rerun the same command.",
                safe_to_automate=False,
                automation_note="the stop message did not name a clearing action.",
            )
        extra_text = str(extra).strip()
        what = f"{parts.what}\n{extra_text}" if extra_text else parts.what
        rebuilt = type(self)(
            render_human_decision(
                what=what,
                clear=parts.clear,
                safe_to_automate=parts.safe_to_automate,
                automation_note=parts.automation_note,
            )
        )
        rebuilt.__cause__ = self.__cause__
        return rebuilt


def reraise_human_decision(exc: BaseException, context: str) -> None:
    """Re-raise a caught human-decision stop with ``context`` inside 'what' (#2069).

    Call it first in an ``except AgentLoopError`` handler that would otherwise
    rebuild the caught error into a plain ``AgentLoopError``: a
    ``HumanDecisionRequiredError`` keeps its class, exit code 4 and three-part
    shape.  Any other error returns so the handler can re-wrap it as before.
    """
    if isinstance(exc, HumanDecisionRequiredError):
        if context.strip() and context.strip() in str(exc):
            raise exc
        raise exc.with_context(context) from exc


# Full-message renderers whose output a HumanDecisionRequiredError may be
# built from directly (#2069).  Each returns ``render_human_decision`` output
# whose leading bytes are the prefix history export and triage recognize.
# tests/test_human_decision_stops.py enforces both the provenance rule and the
# shape of every renderer listed here.
HUMAN_DECISION_RENDERERS: tuple[tuple[str, str], ...] = (
    ("no_progress", "render_no_progress_message"),
    ("pr_loop_support", "render_evidence_stall_decision"),
    ("pr_loop_support", "_evidence_freeze_diagnostic"),
    ("requirement_evidence", "_role_conflict_message"),
    ("pr_census_stop", "render_census_only_stop"),
)


@dataclass(frozen=True)
class UnmetDependency:
    """One earlier staged phase that is not delivered (#1331)."""

    issue_number: int | None
    stage_id: str
    phase_index: int
    declared: bool
    status: str
    child_state: str | None
    pr_number: int | None
    pr_state: str | None
    recovery: str


class DependencyNotMergedError(AgentLoopError):
    """A decomposition child's earlier stage is not delivered yet (#1331).

    Raised by direct child entry before any handoff, planner or coder turn.
    Exit code 5 distinguishes "wait for (or finish) the earlier stage" from a
    generic failure (exit code 1).
    """

    EXIT_CODE = 5

    def __init__(
        self,
        *,
        child_issue: int,
        stage_id: str,
        relaunch_command: str,
        prerequisites: tuple[UnmetDependency, ...],
    ) -> None:
        if not prerequisites:
            raise ValueError("DependencyNotMergedError needs at least one prerequisite")
        self.child_issue = child_issue
        self.stage_id = stage_id
        self.relaunch_command = relaunch_command
        self.prerequisites = tuple(prerequisites)
        first = self.prerequisites[0]
        lines = [
            f"Issue #{child_issue} (stage {stage_id}) cannot start: dependency "
            f"#{_issue_label(first.issue_number)} (stage {first.stage_id}) is not merged.",
            "Unmet prerequisites:",
        ]
        for item in self.prerequisites:
            edge = (
                "declared dependency"
                if item.declared
                else "earlier stage in the recorded order (staged phases are delivered in order)"
            )
            lines.append(
                f"- #{_issue_label(item.issue_number)} (stage {item.stage_id}, phase "
                f"{item.phase_index}; {edge}): {item.recovery}"
            )
        lines.append(f"Then rerun: {relaunch_command}")
        super().__init__("\n".join(lines))


def _issue_label(number: int | None) -> str:
    return str(number) if number is not None else "?"


class WorkflowTransactionError(AgentLoopError):
    """A cross-surface workflow transaction is missing, partial, or contradictory (#827).

    The message always names the transaction(s), the expected record set, each
    offending record, and the one supported recovery action, so an operator can
    act without reading protocol payloads.
    """

    def __init__(
        self,
        summary: str,
        *,
        transaction_ids: tuple[str, ...] = (),
        successor_kind: str | None = None,
        expected_record_set: tuple[str, ...] = (),
        problems: tuple[str, ...] = (),
        recovery_action: str = "rerun to finish the transaction",
        code: str | None = None,
    ) -> None:
        self.summary = summary
        self.transaction_ids = tuple(transaction_ids)
        self.successor_kind = successor_kind
        self.expected_record_set = tuple(expected_record_set)
        self.problems = tuple(problems)
        self.recovery_action = recovery_action
        self.code = code
        parts = [summary.rstrip(".") + "."]
        if code:
            parts.append(f"Code: {code}.")
        parts.append(
            "Transaction(s): " + (", ".join(self.transaction_ids) or "(none)") + "."
        )
        if successor_kind:
            parts.append(f"Successor kind: {successor_kind}.")
        parts.append(
            "Expected record set: " + (", ".join(self.expected_record_set) or "(none)") + "."
        )
        if self.problems:
            parts.append("Records: " + "; ".join(self.problems) + ".")
        parts.append(f"Recovery: {recovery_action}.")
        super().__init__(" ".join(parts))


class FreshContractIntegrityError(AgentLoopError):
    """A fresh plan cannot be format-repaired without recoverable v1 data."""


class ReviewSubstanceIntegrityError(AgentLoopError):
    """A reviewer turn carries no recoverable review payload to repair.

    Repair is lossless format recovery.  When a reviewer response is narration,
    diagnostics, or a bare protocol state footer, there is no verdict or finding
    for a repair model to recover, and synthesizing one would post a fabricated
    review on the reviewer's behalf.  Refuse instead, fail-closed.
    """


def prior_item_disposition_guidance(
    unknown_ids: tuple[str, ...] | list[str],
    allowed_ids: tuple[str, ...] | list[str],
    field: str = "prior_plan_item_dispositions",
) -> str:
    """Name the fix for an unknown prior-item disposition (#2009).

    The text becomes the bounded-replan diagnostic word for word, so it says
    which IDs to remove, which carried IDs may take a disposition, and that
    same-round findings take no disposition.
    """
    unknown = ", ".join(sorted(unknown_ids)) or "(none)"
    allowed = sorted(allowed_ids)
    carried = (
        "Only these carried prior IDs may take a disposition: " + ", ".join(allowed) + "."
        if allowed
        else f"No prior items are carried, so {field} must be empty."
    )
    return (
        "Same-round findings are informational only and take no disposition; "
        "they must not be dispositioned as prior carried items. "
        f"Remove ID(s) {unknown} from {field}. {carried}"
    )


class UnknownPriorItemDispositionError(AgentLoopError):
    """Raised when an agent dispositions a non-carried prior item ID."""

    def __init__(
        self,
        *,
        unknown_ids: tuple[str, ...],
        allowed_ids: tuple[str, ...],
        same_round_description: str,
    ) -> None:
        self.unknown_ids = tuple(unknown_ids)
        self.allowed_ids = tuple(allowed_ids)
        self.same_round_description = same_round_description
        message = (
            f"Unknown prior-item disposition ID(s) {sorted(unknown_ids)!r}; "
            f"allowed carried prior IDs: {sorted(allowed_ids) or '(none)'}; "
            f"{same_round_description}"
        )
        super().__init__(message)


class MissingPriorItemDispositionError(AgentLoopError):
    """A review left one or more carried prior items without a disposition.

    This is a missing judgement, not a formatting defect: only the reviewer
    can supply it, so it is re-asked of the reviewer rather than repaired.
    """

    def __init__(self, missing_ids: tuple[str, ...]) -> None:
        self.missing_ids = tuple(missing_ids)
        super().__init__(
            "Review did not evaluate all prior unresolved items: " + ", ".join(self.missing_ids)
        )


class MissingJudgementFieldError(AgentLoopError):
    """A review left a required judgement field missing or invalid (#1185).

    The value is a reviewer decision, not a formatting detail, so only the
    reviewer can supply it: it is re-asked of the reviewer, never repaired.
    ``str(exc)`` is exactly the caller-supplied message.
    """

    def __init__(
        self,
        message: str,
        *,
        field_path: str,
        allowed_values: tuple[str, ...],
        observed_preview: str | None = None,
    ) -> None:
        self.field_path = field_path
        self.allowed_values = tuple(allowed_values)
        self.observed_preview = observed_preview
        super().__init__(message)


HUMAN_REQUIREMENT_DISPOSITIONS_FIELD_NAME = "human_requirement_dispositions"


@dataclass(frozen=True)
class DispositionEntryDefect:
    """One defective ``human_requirement_dispositions`` entry (#2257).

    ``requirement_id`` is the entry's normalized ID when it was readable.
    ``missing_fields`` lists required keys the entry lacks; ``invalid_fields``
    lists present keys whose value was rejected, with ``details`` holding the
    rejection messages in the same order.
    """

    index: int
    requirement_id: str | None
    missing_fields: tuple[str, ...] = ()
    invalid_fields: tuple[str, ...] = ()
    details: tuple[str, ...] = ()


class IncompleteHumanRequirementDispositionsError(AgentLoopError):
    """Every human-requirement disposition defect found in one pass (#2257).

    ``context`` is the dispositions field path, for example
    ``issue_implementation.human_requirement_dispositions``.  ``str(exc)`` is
    one combined message, joined with ``; ``, that keeps the substrings the
    single-defect errors used (``is missing requirement ID(s): ...`` and
    ``[i] is missing required field(s): ...``).  The instance is immutable:
    :meth:`completed` returns an enriched copy.
    """

    def __init__(
        self,
        *,
        context: str,
        missing_ids: tuple[str, ...] = (),
        present_ids: tuple[str, ...] = (),
        entry_defects: tuple[DispositionEntryDefect, ...] = (),
        field_absent: bool = False,
        other_missing_fields: tuple[str, ...] = (),
        requirement_texts: "dict[str, str] | None" = None,
    ) -> None:
        self.context = context
        self.missing_ids = tuple(missing_ids)
        self.present_ids = tuple(present_ids)
        self.entry_defects = tuple(entry_defects)
        self.field_absent = bool(field_absent)
        self.other_missing_fields = tuple(other_missing_fields)
        self.requirement_texts = dict(requirement_texts or {})
        super().__init__(self._render())

    @property
    def response_kind(self) -> str:
        """The response kind that owns the field, e.g. ``coder_followup``."""
        return self.context.split(".", 1)[0].split("[", 1)[0]

    def _render(self) -> str:
        parts: list[str] = []
        if self.field_absent:
            names = sorted({*self.other_missing_fields, HUMAN_REQUIREMENT_DISPOSITIONS_FIELD_NAME})
            parent = self.context.rsplit(".", 1)[0] if "." in self.context else self.context
            parts.append(f"{parent} is missing required field(s): {', '.join(names)}")
        for defect in self.entry_defects:
            if defect.missing_fields:
                parts.append(
                    f"{self.context}[{defect.index}] is missing required field(s): "
                    + ", ".join(defect.missing_fields)
                )
            parts.extend(defect.details)
        if self.missing_ids:
            parts.append(f"{self.context} is missing requirement ID(s): {', '.join(self.missing_ids)}")
        return "; ".join(parts) or f"{self.context} is incomplete"

    def completed(
        self,
        *,
        surfaced_requirement_ids: "tuple[str, ...] | list[str]",
        requirement_texts: "dict[str, str] | None" = None,
    ) -> "IncompleteHumanRequirementDispositionsError":
        """Return a copy whose missing IDs are the surfaced IDs not present.

        A present unsurfaced ID never covers a surfaced one.  Texts are kept
        only for missing IDs.  The receiver is never mutated.
        """
        present = set(self.present_ids)
        missing = sorted({item for item in surfaced_requirement_ids if item not in present})
        texts = {**self.requirement_texts, **dict(requirement_texts or {})}
        return IncompleteHumanRequirementDispositionsError(
            context=self.context,
            missing_ids=tuple(missing),
            present_ids=self.present_ids,
            entry_defects=self.entry_defects,
            field_absent=self.field_absent,
            other_missing_fields=self.other_missing_fields,
            requirement_texts={key: value for key, value in texts.items() if key in missing},
        )


class SemanticPatchPayloadRejection(AgentLoopError):
    """A semantic-patch rejection that names content inside the patch payload.

    Repair preserves a ``plan_revision_patch`` payload exactly and may change
    only its envelope/footer, so no repair output can satisfy this rejection.
    It is routed to the planner's bounded replan instead (#979).
    """


class SemanticPatchUnknownPriorItemDispositionError(
    UnknownPriorItemDispositionError, SemanticPatchPayloadRejection
):
    """An unknown prior-item disposition inside a semantic patch payload."""


class NonRepairableEvidenceRejection(AgentLoopError):
    """A semantic evidence rejection that no structured repair can satisfy.

    Selecting an in-catalog broker handle that is not an admissible,
    authoritatively launched passing observation is an authority decision,
    not a formatting defect: repair may only reshape the envelope around the
    coder's own claims, so it is never invoked for this class (#990).

    ``reason`` classifies the rejection: only selector rejections and
    workdir-guard refusals of the coder's own report
    (``CITATION_REASKABLE_REASONS``) may be re-asked of the coder; anything
    unclassified defaults to the terminal ``catalog-collision`` (#1240).
    ``tests-run-workdir`` marks a refused ``tests_run`` display partition and
    selects a ``tests_run``-specific re-ask prompt; ``report-workdir`` stays
    the receipt-citation refusal (#2052).
    """

    def __init__(self, message: str = "", *, reason: str = "catalog-collision") -> None:
        super().__init__(message)
        self.reason = reason


class ReportWorkdirRefusal(AgentLoopError):
    """A structured display partition or receipt workdir guard refused a report."""


# A ``tests_run`` entry the display partition refused (#2052). It shares the
# single per-invocation re-ask budget with the citation reasons (#1738).
TESTS_RUN_WORKDIR_REASON = "tests-run-workdir"

CITATION_REASKABLE_REASONS = frozenset({
    "non-passing-selector", "launch-integrity", "report-workdir",
    TESTS_RUN_WORKDIR_REASON,
})


class TestObservationsShapeError(AgentLoopError):
    """A coder's ``test_observations`` field has a shape repair can fix (#1626).

    Raised only by a fresh coder follow-up or issue implementation parse in
    ``repair-first`` mode, so the structured repair pass runs before any
    citation is dropped.  It carries the field path and a JSON type label,
    never the raw value.  ``fallback_degradable`` says whether today's #927
    drop may accept the original response once repair fails: true for a
    non-array value, false for the over-bound malformed-item case, which
    stays fatal.
    """

    __test__ = False  # Not a pytest test class despite the name.

    def __init__(
        self, message: str, *, field_path: str, type_label: str, fallback_degradable: bool
    ) -> None:
        super().__init__(message)
        self.field_path = field_path
        self.type_label = type_label
        self.fallback_degradable = fallback_degradable


@dataclass(frozen=True)
class DeterministicPlanValidationExhaustion:
    """The final rejected structured planning candidate after retry exhaustion.

    The candidate is retained only in memory so the orchestrator can compute
    provenance.  Durable recovery stores the digest and bounded validator
    diagnostic, never this raw candidate.
    """

    candidate_kind: str
    candidate_text: str
    diagnostic: str
    candidate_digest: str


@dataclass(frozen=True)
class PreservedUnsatisfiedResponse:
    """The last parsed response refused for an unsatisfied architecture contract.

    The response is retained, not discarded: its text, the field-naming
    diagnostic, and any parser-derived degradation records travel on the
    final invocation error so the operator sees the attempt (#925).
    """

    text: str
    diagnostic: str
    architecture_impact_degradations: tuple = ()


@dataclass(frozen=True)
class RejectedCandidate:
    """The final rejected candidate of a validated turn, frozen at rejection (#2086).

    ``test_turn_id`` and ``test_turn_observations`` are the candidate's own
    acquisition and its closed catalog, never the runner's latest test turn,
    which a repair launch may replace.
    """

    text: str
    test_turn_id: str | None = None
    test_turn_observations: tuple[object, ...] = ()
    session_id: str | None = None
    model_used: str | None = None


class AgentInvocationError(AgentLoopError):
    """Raised when an agent invocation fails after retries/repair.

    Carries the failure category (`transient`, `non-retryable`,
    `unsupported_model`, `deterministic`, `timeout`, ...) so callers such as
    the discuss debater failure policy can surface it in summaries and metadata
    without re-parsing the message.
    """

    def __init__(
        self,
        message: str,
        *,
        failure_category: str | None = None,
        terminal_public_response: str | None = None,
        containment: "ContainmentEvidence | None" = None,
        plan_validation_exhaustion: DeterministicPlanValidationExhaustion | None = None,
        preserved_unsatisfied_response: PreservedUnsatisfiedResponse | None = None,
        bounded_replan_rejection: DeterministicPlanValidationExhaustion | None = None,
        rejected_candidate: "RejectedCandidate | None" = None,
    ) -> None:
        super().__init__(message)
        self.failure_category = failure_category
        # The final rejected candidate and its frozen acquisition (#2086).
        self.rejected_candidate = rejected_candidate
        # Protocol-valid text (agent-declared AGENT_UNAVAILABLE text verbatim,
        # or an orchestrator-synthesized rendering) already persisted/posted by
        # a bounded completion-recovery attempt (#588). None for every other
        # failure path, which is unchanged.
        self.terminal_public_response = terminal_public_response
        self.containment = containment
        self.plan_validation_exhaustion = plan_validation_exhaustion
        self.preserved_unsatisfied_response = preserved_unsatisfied_response
        # A semantic-patch payload rejection that repair could never satisfy
        # (#979). The planner's bounded replan consumes it as a diagnostic.
        self.bounded_replan_rejection = bounded_replan_rejection



class AgentSettingsLockWaitTimeout(AgentInvocationError):
    """The host-wide agy settings lock stayed held past its wait allowance (#1400).

    Lock contention is transient and local to the waiting seat: the holder is
    another agent-loop turn on this host, not a provider or account outage.
    Raised before settings.json is read or written and before any holder
    record is published, so nothing needs restoring.
    """

    def __init__(
        self,
        message: str,
        *,
        holder_pid: int | None = None,
        holder_run_id: str | None = None,
        holder_seat: str | None = None,
        holder_role: str | None = None,
        holder_turn_bound_seconds: float | None = None,
        waited_seconds: float = 0.0,
    ) -> None:
        super().__init__(message, failure_category="transient")
        self.holder_pid = holder_pid
        self.holder_run_id = holder_run_id
        self.holder_seat = holder_seat
        self.holder_role = holder_role
        self.holder_turn_bound_seconds = holder_turn_bound_seconds
        self.waited_seconds = waited_seconds

class AntigravityTurnRegistryUnavailable(AgentInvocationError):
    """An agy turn could not join the host-wide turn registry (#2220).

    Raised before agy is spawned, so no turn ran.  Like settings-lock
    contention this is a transient, host-local coordination failure: the
    validated turn retries it in place once before failing the seat.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, failure_category="antigravity_turn_registry_unavailable")


class AntigravityReviewerSetupError(AgentInvocationError):
    """A restricted agy reviewer turn could not be set up (#2220).

    Raised before agy is spawned, for example when the read-only git wrapper
    cannot be installed: the reviewer policy would otherwise be built without
    its only git route, so the turn is refused instead of launched.  A
    host-local filesystem fault, not a model or provider failure, so it is
    not retried.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message, failure_category="antigravity_reviewer_setup_failed")


class QuotaResetExceededError(AgentLoopError):
    """Raised when a rate-limit reset time exceeds the auto-retry threshold.

    Exit code 3 distinguishes "quota exhausted, retry later" from
    "something is broken, fix it first" (exit code 1).
    """

    EXIT_CODE = 3
