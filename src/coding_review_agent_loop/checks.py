"""Local test and GitHub PR check gate helpers."""

from __future__ import annotations

from .checkout_verification import gate_window
from collections.abc import Callable, Sequence
from dataclasses import replace as dataclasses_replace
import shlex

from .ci_health import CiInfrastructureStall, PullRequestCheck, partition_exclusion_notes
from .config import AgentLoopConfig
from .github import PullRequestChecks
from .logging import log
from .managed_ci_status import (
    FINAL_CONTEXT,
)
from .errors import AgentLoopError
from .protocol_markers import named_reserved_marker_tokens, sanitize_untrusted_prose
from .runner import Runner
from .test_runtime import launch_integrity_state, launch_state_fields, record_launcher_health, record_test_observation
from .workdirs import active_workdir


def run_optional_tests(runner: Runner, config: AgentLoopConfig) -> None:
    if not config.test_command:
        return
    runner.configure_from_config(config)
    runner.set_containment_role("test-gate")
    log(config, f"Running local test command: {' '.join(config.test_command)}")
    workdir = active_workdir(config)
    with gate_window(config, runner, path=workdir):
        result = runner.run_test_command(
            config.test_command,
            cwd=workdir,
            timeout_seconds=config.coder_test_command_timeout_seconds,
        )
    _record_gate_observation(config, result)
    _raise_for_gate_result(result, config)
    log(config, "Local test command passed")


def run_pre_review_tests(runner: Runner, config: AgentLoopConfig) -> None:
    if not config.pre_review_tests or not config.test_command:
        return
    runner.configure_from_config(config)
    runner.set_containment_role("test-gate")
    log(config, f"Running pre-review test command: {' '.join(config.test_command)}")
    workdir = active_workdir(config)
    with gate_window(config, runner, path=workdir):
        result = runner.run_test_command(
            config.test_command,
            cwd=workdir,
            timeout_seconds=config.coder_test_command_timeout_seconds,
        )
    _record_gate_observation(config, result)
    _raise_for_gate_result(result, config)
    log(config, "Pre-review test command passed")


def _record_gate_observation(config: AgentLoopConfig, result) -> None:
    if config.dry_run or not config.agent_memory:
        return
    if getattr(result, "overlap_rejected", False) or getattr(result, "outcome", "") == "overlap-rejected":
        return
    if getattr(result, "inner_exec", "not-attempted") == "failed":
        record_launcher_health(
            config.agent_memory_dir,
            cwd=result.cwd,
            candidate=result.args,
            state="failed",
            provenance=getattr(result, "health_provenance", "parent-runner"),
            repository=config.repo,
            diagnostic=getattr(result, "diagnostic", "") or getattr(result, "output_tail", ""),
        )
        return
    if getattr(result, "suite_start", "unknown") == "verified":
        record_launcher_health(
            config.agent_memory_dir,
            cwd=result.cwd,
            candidate=result.args,
            state="verified",
            provenance=getattr(result, "health_provenance", "parent-runner"),
            repository=config.repo,
            diagnostic=getattr(result, "diagnostic", ""),
        )
    if getattr(result, "suite_start", "unknown") == "not-started":
        return
    record_test_observation(
        config.agent_memory_dir,
        argv=result.args,
        cwd=result.cwd,
        outcome=result.outcome,
        elapsed_seconds=result.elapsed_seconds,
        attempted_timeout_seconds=int(config.coder_test_command_timeout_seconds),
        policy_ceiling_seconds=int(config.coder_test_command_timeout_seconds),
        returncode=result.returncode,
        containment=(result.containment.to_dict() if result.containment is not None else None),
        # A gate run whose suite start was not verified (e.g. a shell
        # wrapper) is recorded only as non-evidence (#989).
        launch_integrity=launch_integrity_state(result, wrapper_boundary=False),
        launch_state=launch_state_fields(result),
    )


def _dependency_remedy_suffix(config: AgentLoopConfig, cwd) -> str:
    """Advisory remedy for an unlinked per-run worktree (#1651); text only."""
    from .worktree_hints import dependency_remedy

    remedy = dependency_remedy(config, cwd)
    return f"\n{remedy}" if remedy else ""


def _raise_for_gate_result(result, config: AgentLoopConfig) -> None:
    if getattr(result, "overlap_rejected", False):
        raise AgentLoopError(
            "Local test command was not started because an identical managed command "
            "is already running in this invocation lane; wait for it to exit before retrying."
        )
    if getattr(result, "outcome", "") == "launch-failed" or getattr(result, "inner_exec", "started") == "failed":
        detail = getattr(result, "diagnostic", "") or getattr(result, "output_tail", "") or "no launcher diagnostic"
        raise AgentLoopError(
            "Local test command could not start; this is a launcher/bootstrap failure, "
            f"not a test-suite result: {' '.join(result.args)}\n{detail}\n"
            "Repair the configured executable or interpreter and retry the configured command."
            + _dependency_remedy_suffix(config, getattr(result, "cwd", None))
        )
    evidence = getattr(result, "containment", None)
    if evidence is not None and evidence.resource_exhausted and result.outcome != "passed":
        raise AgentLoopError(
            "Local test command failed with resource-exhausted: "
            f"limit={evidence.applicable_limit or 'cgroup resource limit'}; "
            f"diagnostics={'; '.join(evidence.diagnostics) or 'see containment evidence'}\n"
            f"last output:\n{result.output_tail}"
        )
    if evidence is not None and evidence.backend == "systemd-cgroup-v2" and not evidence.cleanup_confirmed:
        raise AgentLoopError(
            "Local test command cleanup-failed: managed scope emptiness was not confirmed; "
            "do not retry until the scope is gone."
        )
    if result.outcome == "timed_out":
        raise AgentLoopError(
            f"Local test command timed out after {int(config.coder_test_command_timeout_seconds)}s: "
            f"{' '.join(result.args)}\nlast output:\n{result.output_tail}"
        )
    if result.outcome == "interrupted":
        raise AgentLoopError(
            f"Local test command was interrupted: {' '.join(result.args)}\n"
            f"last output:\n{result.output_tail}"
        )
    if result.outcome != "passed":
        raise AgentLoopError(
            f"Local test command failed with exit {result.returncode}: {' '.join(result.args)}\n"
            f"last output:\n{result.output_tail}"
        )


def _format_pr_checks_comment(pr_number: int, state: str, details: list[str]) -> str:
    headline = {
        "failing": f"GitHub PR checks are failing for PR #{pr_number}.",
        "pending": f"GitHub PR checks are still pending for PR #{pr_number}.",
        "unavailable": f"GitHub PR check status is unavailable for PR #{pr_number}.",
    }[state]
    lines = [
        headline,
        "",
        "Reviewer approvals do not make this PR merge-ready until GitHub PR checks are green, or the PR explicitly states that only a local subset passed.",
        "",
    ]
    lines.extend(f"- {detail}" for detail in details)
    lines.extend(["", "-- coding-review-agent-loop"])
    return "\n".join(lines)


def _pr_check_blocking_review(pr_number: int, state: str, details: list[str]) -> str:
    headline = {
        "failing": "GitHub PR checks are failing and must be resolved before approval.",
        "pending": "GitHub PR checks are still pending, so this PR cannot be treated as merge-ready yet.",
        "unavailable": "GitHub PR check status is unavailable, so merge readiness cannot be confirmed yet.",
    }[state]
    lines = [headline, ""]
    lines.extend(f"- {detail}" for detail in details)
    lines.extend(
        [
            "",
            "Do not claim global test success unless GitHub PR checks are green. If only local tests passed, say that explicitly.",
        ]
    )
    return "\n".join(lines)


def _pending_ci_stop_message(
    pr_number: int,
    state: str,
    details: list[str],
    *,
    watch_hint: bool = False,
    draft_notice: str = "",
) -> str:
    headline = {
        "pending": f"Reviewers approved PR #{pr_number}, but GitHub checks are still pending.",
        "unavailable": (
            f"Reviewers approved PR #{pr_number}, but GitHub check status is unavailable."
        ),
    }[state]
    lines = [
        headline,
        "",
        _pending_ci_stop_guidance(state, watch_hint=watch_hint, draft_notice=draft_notice),
        "",
    ]
    lines.extend(f"- {detail}" for detail in details)
    lines.extend(["", "-- coding-review-agent-loop"])
    return "\n".join(lines)


def _unreadable_protection_stop_message(pr_number: int, details: list[str]) -> str:
    lines = [
        f"Reviewers approved PR #{pr_number}, and every observed GitHub check passed, "
        "but merge readiness cannot be confirmed.",
        "",
        "The current GitHub token cannot read branch protection (HTTP 403), so the "
        "required checks are unknown, and GitHub did not report a `CLEAN` merge state "
        "for the current head. An unmet protection rule, such as a required review or "
        "a required check that has not reported, may remain. Satisfy it, or grant the "
        "token administration read access, then merge manually or rerun agent-loop.",
        "",
    ]
    lines.extend(f"- {detail}" for detail in details)
    lines.extend(["", "-- coding-review-agent-loop"])
    return "\n".join(lines)


def _pending_ci_status_summary(state: str) -> str:
    return {
        "pending": "GitHub checks are still pending",
        "unavailable": "GitHub check status is unavailable",
    }[state]


WATCH_PENDING_CI_HINT = (
    "Rerun with --watch-pending-ci to watch CI (bounded by --ci-timeout-seconds) and "
    "re-run plumbing-only failures automatically."
)


_DRAFT_UNKNOWN_PREFIX = "Note: the draft state"


def draft_awaiting_human_notice(
    pr_number: int, *, is_draft: bool | None, pending_items: Sequence[object] = ()
) -> str:
    """Draft-aware approved-stop wording (#2237); empty for a confirmed non-draft PR.

    ``pending_items`` are the human-only evidence requests the loop knows the
    draft waits on.  The wording never tells the operator to merge.
    """
    if is_draft is False:
        return ""
    if is_draft is None:
        return (
            f"{_DRAFT_UNKNOWN_PREFIX} of PR #{pr_number} could not be confirmed; "
            "check that it is not a draft awaiting human action before merging."
        )
    notice = f"PR #{pr_number} is still a draft awaiting human action, so it is not ready to merge."
    waiting = _pending_items_text(pending_items)
    if waiting:
        return f"{notice} Waiting on: {waiting}."
    return (
        f"{notice} This run does not know what the draft is waiting for; "
        "see the PR body and comments, and mark it ready only when that action is done."
    )


def _pending_items_text(pending_items: Sequence[object]) -> str:
    """Shared ``[id] requester: text; ...`` rendering of known pending human items."""
    from .pr_loop_support import _evidence_requester

    return "; ".join(
        f"[{item.item_id}] {_evidence_requester(item)}: {item.text}"  # type: ignore[arg-type,attr-defined]
        for item in pending_items
    )


def manual_qualification_merge_guidance(
    pr_number: int,
    *,
    qualified_head: str,
    merge_command: str,
    risk: str,
    pending_items: Sequence[object] = (),
    kept_draft: bool = False,
    repo: str = "",
) -> str:
    """Managed-CI manual-qualification stop wording (#2243).

    With no known pending human-only requests the legacy sentence is returned
    unchanged.  Otherwise the PR (already readied by publication) is reported
    as awaiting human action and the head-guarded merge command is given only
    for after that action is done.  ``kept_draft`` (#2247) reports a PR that
    publication left as a draft and says how to make it ready afterwards.
    """
    waiting = _pending_items_text(pending_items)
    if kept_draft:
        ready = f"gh pr ready {pr_number}" + (f" --repo {shlex.quote(repo)}" if repo else "")
        return (
            f"PR #{pr_number} approved and qualified, but it is left as a draft because it still "
            f"awaits human action, so it is not ready to merge. Waiting on: {waiting or 'human checks'}. "
            f"Qualified head: {qualified_head}. After that action is done, mark it ready "
            f"(`{ready}`) or rerun agent-loop, confirm the live head, and run `{merge_command}`.{risk}"
        )
    if not waiting:
        return (
            f"PR #{pr_number} approved and qualified; manual merge required. "
            f"Qualified head: {qualified_head}. Run `{merge_command}` after "
            f"confirming the live head.{risk}"
        )
    return (
        f"PR #{pr_number} approved and qualified, but it still awaits human action, "
        f"so it is not ready to merge. Waiting on: {waiting}. "
        f"Qualified head: {qualified_head}. Run `{merge_command}` only after that action "
        f"is done and you have confirmed the live head.{risk}"
    )


def approved_stop_draft_notice(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    pr_number: int,
    unresolved_items: Sequence[object],
    human_evidence: object,
    head_sha: str | None,
) -> str:
    """Read the live draft state once and render the approved-stop notice (#2237).

    Read-only: it never marks the PR ready, merges, or changes the hold.
    """
    from .github import read_pr_is_draft
    from .human_evidence_mode import known_pending_human_items

    is_draft = read_pr_is_draft(runner, config=config, pr_number=pr_number)
    pending = (
        known_pending_human_items(unresolved_items, human_evidence, head_sha)  # type: ignore[arg-type]
        if is_draft
        else ()
    )
    return draft_awaiting_human_notice(pr_number, is_draft=is_draft, pending_items=pending)


def ci_watch_passed_summary(pr_number: int, *, draft_notice: str, details: str = "") -> str:
    """Summary for the non-auto-merge watch-passed stop (#2245).

    A confirmed draft never reads ``merge-ready``; the unknown-state caveat
    keeps the legacy sentence and is appended after ``details``, mirroring
    ``_pending_ci_stop_guidance``.
    """
    caveat = draft_notice.startswith(_DRAFT_UNKNOWN_PREFIX)
    if not draft_notice or caveat:
        headline = f"PR #{pr_number} is merge-ready after CI watch completed."
    else:
        headline = f"PR #{pr_number} CI watch completed with passing checks. {draft_notice}"
    return headline + details + (f" {draft_notice}" if caveat else "")


def _pending_ci_stop_guidance(state: str, *, watch_hint: bool = False, draft_notice: str = "") -> str:
    wait = {
        "pending": "Wait for CI.",
        "unavailable": "Wait for GitHub check status to become available.",
    }[state]
    # A confirmed draft replaces the merge sentence; the unknown-state caveat
    # keeps it and is appended (#2237).
    caveat = draft_notice.startswith(_DRAFT_UNKNOWN_PREFIX)
    merge = (
        "If checks pass, you can merge manually; no rerun is required."
        if not draft_notice or caveat
        else draft_notice
    )
    return (
        "This run cannot confirm the PR is merge-ready yet. "
        f"{wait} {merge} "
        "Rerun only if you want agent-loop to re-check or automate the final step. "
        "If checks fail, inspect/fix the failure or rerun so the loop can drive a fix."
        + (f" {WATCH_PENDING_CI_HINT}" if watch_hint else "")
        + (f" {draft_notice}" if caveat else "")
    )


def final_context_state_line(
    checks: PullRequestChecks | None,
    *,
    stuck: Sequence[PullRequestCheck] = (),
    managed_status: str | None = None,
    expected: bool = False,
) -> str | None:
    """Render the observed final-ci/exact-head state for a terminal report.

    ``None`` when the context is neither on the board, required, nor expected
    (the managed route always expects it).
    """
    if managed_status is not None:
        return f"{FINAL_CONTEXT}: {managed_status}"
    if any(check.name == FINAL_CONTEXT for check in stuck):
        return f"{FINAL_CONTEXT}: stuck-pending"
    if checks is not None:
        for bucket, label in ((checks.failing, "failure"), (checks.pending, "pending"), (checks.passing, "success")):
            if any(check.name == FINAL_CONTEXT for check in bucket):
                return f"{FINAL_CONTEXT}: {label}"
        if FINAL_CONTEXT in checks.required_checks or FINAL_CONTEXT in checks.missing_required:
            return f"{FINAL_CONTEXT}: absent"
    return f"{FINAL_CONTEXT}: absent" if expected else None


CI_PLUMBING_STOP_HEADLINE = (
    "PR #{pr_number} CI failed only in plumbing jobs, not in tests; stopping on infrastructure."
)


def _ci_plumbing_stop_message(
    pr_number: int,
    *,
    reason: str,
    run_urls: Sequence[str],
    plumbing: Sequence[str],
    final_line: str | None,
    recovery: str | None = None,
    watch_hint: bool = False,
) -> str:
    lines = [
        CI_PLUMBING_STOP_HEADLINE.format(pr_number=pr_number),
        "",
        f"{reason} No coder round was started, no code change is required by this "
        "failure, and no merge was attempted.",
        "",
    ]
    lines.extend(f"- Run: {url}" for url in run_urls)
    if not run_urls:
        lines.append("- Run: unavailable")
    lines.extend(f"- Plumbing: {item}" for item in plumbing)
    if final_line:
        lines.append(f"- {final_line}")
    if recovery:
        lines.extend(["", recovery])
    if watch_hint:
        lines.extend(["", WATCH_PENDING_CI_HINT])
    lines.extend(["", "-- coding-review-agent-loop"])
    return "\n".join(lines)


def _pr_check_details(pr_checks: PullRequestChecks) -> list[str]:
    details: list[str] = []
    if pr_checks.required_checks:
        details.append(f"Required checks: {', '.join(pr_checks.required_checks)}")
    if pr_checks.failing:
        details.append(
            "Failing checks: "
            + ", ".join(
                f"{check.name} ({check.status.lower()})"
                + (f" — {check.url.strip()}" if check.url and check.url.strip() else "")
                for check in pr_checks.failing
            )
        )
    if pr_checks.pending:
        details.append(
            "Pending checks: "
            + ", ".join(f"{check.name} ({check.status})" for check in pr_checks.pending)
        )
    if pr_checks.missing_required:
        details.append(
            "Required checks not yet reporting: " + ", ".join(pr_checks.missing_required)
        )
    if pr_checks.branch_protection_note:
        details.append(pr_checks.branch_protection_note)
    exclusions, diagnostics = partition_exclusion_notes(pr_checks)
    if exclusions:
        details.append(
            "Excluded ad hoc workflow_dispatch checks (operator diagnostics, not PR checks): "
            + "; ".join(exclusions)
        )
    details.extend(diagnostics)
    if pr_checks.infrastructure_stalls:
        # Not code defects, and not necessarily the sole reason the state is
        # failing/pending: annotate them so a coder round does not chase a
        # check that is stalled on external GitHub Actions infrastructure.
        details.append(
            "External CI infrastructure stalls (not code defects): "
            + "; ".join(stall.describe() for stall in pr_checks.infrastructure_stalls)
        )
    if not details:
        details.append("No individual check names were available from the GitHub API.")
    return details


def completed_failure_snapshot(checks: PullRequestChecks) -> PullRequestChecks | None:
    """The board narrowed to completed, non-stalled failures; ``None`` when there are none.

    Pending, missing and infrastructure-stalled checks are never coder work.
    """
    stalled = {(check.kind, check.name) for check in checks.infrastructure_stalls}
    failures = tuple(check for check in checks.failing if (check.kind, check.name) not in stalled)
    if not failures:
        return None
    return dataclasses_replace(
        checks, state="failing", failing=failures,
        pending=(), missing_required=(), infrastructure_stalls=(),
        required_checks=(), branch_protection_note=None,
    )


def conflict_round_ci_failure_context(
    config: AgentLoopConfig,
    *,
    round_number: int,
    head_sha: str | None,
    read_checks: Callable[[str | None], PullRequestChecks | None],
) -> str:
    """Already-completed failures on a conflicted head, as prompt context only (#2278).

    One read, never a wait. The caller must not feed the result into the ledger
    or any stop decision. A failed read is logged and yields no context.
    """
    prefix = f"Round {round_number}: merge-conflict CI snapshot"
    try:
        checks = read_checks(head_sha)
    except Exception as exc:  # The conflict round must go on without the context.
        log(config, f"{prefix} failed; continuing without CI context: {exc}")
        return ""
    if checks is None:
        log(config, f"{prefix} has no board for the current head; continuing without CI context")
        return ""
    if checks.check_query_status != "ok":
        reasons = "; ".join(checks.check_query_errors) or "no reason reported"
        log(config, f"{prefix} was {checks.check_query_status}: {reasons}")
    failures = completed_failure_snapshot(checks)
    if failures is None:
        return ""
    log(config, f"Round {round_number}: including available CI failures as context in the merge-conflict round")
    details = "\n".join(f"- {detail}" for detail in _pr_check_details(failures))
    return (
        f"CI failures already reported on the pre-merge head `{head_sha}` (context only):\n\n"
        f"{details}\n\n"
        "These failures were observed before the base branch was merged, so they may be out of "
        "date: the merge may fix or change them. After resolving the conflict, look at them and "
        "fix those that still apply in the same push. This section is not a reviewer item: do "
        "not list it in `addressed_items`, `remaining_items` or `disputed_items`."
    )


_STOP_FAILED_CHECK_LIMIT = 10
_STOP_CHECK_NAME_LIMIT = 120
_STOP_CHECK_REASON_LIMIT = 200
_STOP_CHECK_URL_LIMIT = 300


def _safe_check_text(text: str, limit: int) -> str:
    """Untrusted check text as one bounded line that names no reserved record."""
    safe = sanitize_untrusted_prose(" ".join(text.split()))
    return safe if len(safe) <= limit else safe[: limit - 3].rstrip() + "..."


def _printable_check_url(url: str | None) -> str | None:
    """The original link, or ``None``; never a rewritten link, which would point elsewhere."""
    if (
        not url
        or len(url) > _STOP_CHECK_URL_LIMIT
        or any(char.isspace() for char in url)
        or named_reserved_marker_tokens(url)
    ):
        return None
    return url


def incomplete_review_ci_lines(
    config: AgentLoopConfig,
    *,
    round_number: int,
    head_sha: str | None,
    managed: bool,
    read_checks: Callable[[], PullRequestChecks],
) -> list[str]:
    """What CI already shows on the head of an unavailable-reviewer stop (#2282).

    One read, never a wait, and it never raises: the result is report text
    only and must not feed the ledger or a stop decision. ``read_checks``
    returns the raw board, so a failed managed final status stays visible.
    Empty means a fully read board without failed or pending checks.
    """
    prefix = f"Round {round_number}: review-incomplete CI snapshot"
    head = f"`{head_sha or 'unknown'}`"
    try:
        checks = read_checks()
        unread = checks.check_query_status == "unavailable"
        reason = "; ".join(checks.check_query_errors)
    except Exception as exc:  # The stop must be reported even without the snapshot.
        unread, reason = True, str(exc) or type(exc).__name__
    if unread:
        log(config, f"{prefix} failed; stopping without CI results: {reason}")
        shown = _safe_check_text(reason, _STOP_CHECK_REASON_LIMIT) or "no reason reported"
        return [f"- The CI checks on head {head} could not be read: {shown}"]

    lines: list[str] = []
    if checks.failing:
        lines.append(f"- CI has already failed on head {head}. Failed checks:")
        for check in checks.failing[:_STOP_FAILED_CHECK_LIMIT]:
            url = _printable_check_url(check.url)
            lines.append(
                f"  - {_safe_check_text(check.name, _STOP_CHECK_NAME_LIMIT)} "
                f"({check.status.strip().lower()})" + (f" — {url}" if url else "")
            )
        remaining = len(checks.failing) - _STOP_FAILED_CHECK_LIMIT
        if remaining > 0:
            lines.append(f"  - ... and {remaining} more")
    # On a managed head these only mean that no qualification run was dispatched.
    pending = sum(not (managed and check.name == FINAL_CONTEXT) for check in checks.pending)
    if not managed:
        pending += len(checks.missing_required)
    if pending:
        lines.append(
            f"- Checks still pending on head {head}: {pending}. This run did not wait for them."
        )
    if checks.check_query_status != "ok" or checks.check_query_errors or not checks.listing_complete:
        log(config, f"{prefix} is incomplete: {'; '.join(checks.check_query_errors) or 'partial listing'}")
        lines.append(
            f"- Not every check on head {head} could be read, so a failed or pending check "
            "may be missing from this report."
        )
    return lines


# Render-side headline templates, shared with history_export's recognizer.
CI_INFRASTRUCTURE_COMMENT_HEADLINE = (
    "External GitHub Actions infrastructure is blocking PR #{pr_number}."
)
CI_INFRASTRUCTURE_STOP_HEADLINE = (
    "PR #{pr_number} is blocked on external GitHub Actions infrastructure, not a code defect."
)


def _ci_infrastructure_details(stall: CiInfrastructureStall) -> list[str]:
    return [check.describe() for check in stall.checks]


def _format_ci_infrastructure_comment(
    pr_number: int, stall: CiInfrastructureStall, *, final_line: str | None = None
) -> str:
    lines = [
        CI_INFRASTRUCTURE_COMMENT_HEADLINE.format(pr_number=pr_number),
        "",
        "This is not a repository defect: no code change is required, and no merge was attempted.",
        "",
    ]
    lines.extend(f"- {detail}" for detail in _ci_infrastructure_details(stall))
    if final_line:
        lines.append(f"- {final_line}")
    lines.extend(["", "-- coding-review-agent-loop"])
    return "\n".join(lines)


def _ci_infrastructure_stop_message(
    pr_number: int,
    stall: CiInfrastructureStall,
    carried_items: list[str],
    *,
    final_line: str | None = None,
) -> str:
    lines = [
        CI_INFRASTRUCTURE_STOP_HEADLINE.format(pr_number=pr_number),
        "",
        "No code change is required and no merge was attempted. Rerun the same command once "
        "GitHub Actions runners recover; the stalled check(s) should simply be rerun at that point.",
        "",
    ]
    lines.extend(f"- {detail}" for detail in _ci_infrastructure_details(stall))
    if final_line:
        lines.append(f"- {final_line}")
    if carried_items:
        lines.extend(["", "Reviewer items carried forward, still unresolved:"])
        lines.extend(f"- {item}" for item in carried_items)
    lines.extend(["", "-- coding-review-agent-loop"])
    return "\n".join(lines)
