"""Census-only evidence stop and coder-prompt census context (issue #2229).

When every unsatisfied risk-matrix row's only substantive diagnostic is
``census-limited-execution`` and the evidence-only ledger qualifies, no coder
turn can clear the blocker: the receipts passed but are not citable, and only
the operator can act.  This module stops for that human decision at the first
qualifying review instead of after ``--no-progress-rounds``, independently
of ``--pr-human-evidence``.

It sits outside the frozen orchestrator split registry, is imported only by
``pr_loop`` and never imports ``pr_loop`` or ``pr_loop_decisions``.
"""

from __future__ import annotations

from collections.abc import Sequence

from .errors import HumanDecisionRequiredError, render_human_decision
from .fixture_census import census_limitation_lines, census_section
from .logging import log
from .no_progress import authoritative_clean_check_board, evidence_only_blockers, evidence_only_ledger
from .protocol_risk import sole_census_receipt
from .pr_loop_support import (
    _cumulative_references,
    _evidence_conversion,
    _head_bound_coder_record,
    _head_bound_unsatisfied_rows,
    _matrix_applies,
    admitted_pr_records,
    evidence_authority_from_records,
    waived_rows_at,
)


def census_limitation_context(metadata: object, *, head_sha: str | None) -> str:
    """The coder prompt's census section from the head-bound coder record, or ``""``.

    Reads the persisted record (restored on resume), never the in-memory
    reconciled evidence, so the section survives a process restart.
    """
    try:
        if (
            metadata is None or not head_sha
            or getattr(metadata, "role", None) != "coder"
            or getattr(metadata, "subject", None) != head_sha
        ):
            return ""
        return census_section(census_limitation_lines(getattr(metadata, "local_test_evidence", None)))
    except Exception:  # noqa: BLE001 - prompt context is advisory
        return ""


def census_only_rows(records: Sequence[object], head_sha: str, approved_plan_context: object, open_items: Sequence[object],
                     pr_checks: object, signed_references: Sequence[object] = ()) -> tuple[object, dict[str, str], list[str]] | None:
    """``(bound record, unsatisfied rows, naming lines)`` when the stop applies, else ``None``."""
    if not _matrix_applies(approved_plan_context):
        return None
    identity = approved_plan_context.risk_test_matrix_identity  # type: ignore[attr-defined]
    history_references, _audits = evidence_authority_from_records(records)
    unsatisfied = _head_bound_unsatisfied_rows(
        records, head_sha, approved_plan_context,  # type: ignore[arg-type]
        excluded_row_ids=_evidence_conversion.converted_rows(open_items, matrix_identity=identity),
        signed_references=_cumulative_references((*history_references, *signed_references)),
    )
    if unsatisfied is None or unsatisfied.reason is not None or not unsatisfied.rows:
        return None
    waived = waived_rows_at(head_sha)
    if not evidence_only_ledger(open_items, unsatisfied.rows, waived):
        return None
    if not evidence_only_blockers(open_items, unsatisfied.rows, authoritative_clean_check_board(pr_checks), waived):
        return None
    bound = _head_bound_coder_record(records, head_sha)
    if bound is None:
        return None
    diagnostics = bound.metadata.risk_test_matrix_diagnostics
    if any(sole_census_receipt(diagnostics, row_id) is None for row_id in unsatisfied.rows):
        return None
    lines = census_limitation_lines(bound.metadata.local_test_evidence)
    if not lines:
        return None
    return bound, dict(unsatisfied.rows), lines


def render_census_only_stop(pr_number: int, head_sha: str, rows: dict[str, str], lines: Sequence[str]) -> str:
    row_list = ", ".join(f"`{row_id}`" for row_id in sorted(rows)[:12]) + (
        f" and {len(rows) - 12} more" if len(rows) > 12 else ""
    )
    what = (
        f"PR #{pr_number} is blocked only by census-limited fixture evidence at head `{head_sha}`. "
        f"The unsatisfied risk-matrix rows ({row_list}) each select a run-tests receipt that passed, "
        "but whose fixture census found escaped processes it could not prove foreign, so the receipt "
        "cannot be cited. No coder turn can change that, so the loop stops at this review instead of "
        "waiting for --no-progress-rounds. Escaped processes and remedies:\n"
        + "\n".join(lines)
        + "\nDecide how to proceed:\n"
        "1. If the named processes belong to other sessions, rerun the same orchestrator command with "
        "each suggested --fixture-foreign-scope (an operator-only declaration); the coder then reruns "
        "the fixture suite.\n"
        "2. Waive the rows or answer them with signed human evidence through the existing waiver or "
        "human-evidence path.\n"
        "3. Stop the other processes and rerun the same command so the coder captures a clean run."
    )
    return render_human_decision(
        what=what,
        clear="Rerun the same command after one of the operator actions above.",
        safe_to_automate=False,
        automation_note="declaring a foreign scope or waiving evidence is an operator decision.",
    )


def census_only_stop_decision(
    runner: object,
    config: object,
    *,
    pr_number: int,
    head_sha: str | None,
    approved_plan_context: object,
    open_items: Sequence[object],
    pr_checks: object,
    signed_references: Sequence[object] = (),
) -> HumanDecisionRequiredError | None:
    """The census-only stop for this review, or ``None`` to keep today's path.

    A predicate failure is logged and returns ``None``; it never suppresses a
    later stop.
    """
    if not head_sha or not _matrix_applies(approved_plan_context):
        return None
    try:
        records = admitted_pr_records(runner, config, pr_number=pr_number)  # type: ignore[arg-type]
        found = census_only_rows(records, head_sha, approved_plan_context, open_items, pr_checks, signed_references)
    except Exception as exc:  # noqa: BLE001 - fall back to today's behaviour
        log(config, f"Census-only stop check skipped ({type(exc).__name__}: {exc})")  # type: ignore[arg-type]
        return None
    if found is None:
        return None
    _bound, rows, lines = found
    log(config, f"PR #{pr_number}: only census-limited evidence remains at {head_sha[:12]}; stopping")  # type: ignore[arg-type]
    return HumanDecisionRequiredError(render_census_only_stop(pr_number, head_sha, rows, lines))
