"""Shared test helpers for the agent-loop test suite.

This module is NOT a test file — it contains FakeRunner, builder functions,
and utility helpers shared across test_agent_loop.py, test_protocol.py,
test_backends.py, and test_comment_rendering.py.
"""
import base64
import hashlib
import datetime
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from coding_review_agent_loop.agents.base import with_public_response_file_instruction
from coding_review_agent_loop.agents.claude import (
    BACKEND as CLAUDE_BACKEND,
    _normalize_claude_usage,
    _parse_claude_output,
)
from coding_review_agent_loop.agents.codex import (
    BACKEND as CODEX_BACKEND,
    _extract_codex_usage,
    _normalize_codex_usage,
)
from coding_review_agent_loop.agents.gemini import (
    BACKEND as GEMINI_BACKEND,
    PUBLIC_RESPONSE_MARKER,
    _normalize_gemini_usage,
    _parse_gemini_payload,
)
from coding_review_agent_loop.cli import (
    AgentLoopConfig,
    AgentLoopError,
    CommandResult,
    Runner,
    build_parser,
    config_from_args,
    ensure_log_dir_ignored,
    is_clarification_request,
    parse_agent_state,
    parse_pr_number,
    run_issue_loop,
    run_pr_loop,
    run_task_loop,
)
from coding_review_agent_loop.errors import (
    AgentInvocationError,
    QuotaResetExceededError,
    UnknownPriorItemDispositionError,
)
from coding_review_agent_loop.agent_failure import (
    _decode_public_response_json_prefix,
    _format_reset_duration,
    _failure_category,
    _HumanRequirementsRecoveryContext,
    _is_transient_agent_output,
    _is_transient_public_response,
    _parse_rate_limit_reset_seconds,
    _recover_plan_revision_human_requirements_acknowledgement,
    _split_reconstructable_plan_revision_response,
)
from coding_review_agent_loop.validated_agent import _run_validated_agent
from coding_review_agent_loop.response_reask import REASK_PROMPT_HEADER
from coding_review_agent_loop.config import (
    default_agent_memory_dir,
    default_agent_workdir,
    default_cache_root,
    resolve_base_branch,
)
from coding_review_agent_loop.comment_rendering import (
    _render_public_coder_followup_comment,
    _render_public_plan_review_comment,
    _render_public_plan_revision_comment,
    _render_public_pr_review_comment,
    _render_public_issue_implementation_comment,
    normalize_freeform_signature,
)
from coding_review_agent_loop.decomposition import (
    CreatedPhaseIssue,
    PlanPhase,
    RecordedPhase,
    RetainedParentScope,
    approved_plan_hash,
    find_existing_phase_implementation_handoff,
    format_decomposition_parent_summary,
    format_one_shot_impl_handoff_comment,
    format_phase_implementation_handoff_comment,
    parse_plan_decomposition,
)
from coding_review_agent_loop.github import (
    HumanReviewRequirement,
    IssueComment,
    IssueContext,
    PullRequestReviewContext,
    PullRequestMetadata,
    get_issue_context,
    get_pr_checks,
)
from coding_review_agent_loop.followups import (
    MAX_APPROVED_FOLLOWUP_ISSUES,
    reconcile_approved_followups,
)
from coding_review_agent_loop.memory import AgentMemoryContext
from coding_review_agent_loop.migrations import MigrationValidationResult, validate_pr_migration_topology
from coding_review_agent_loop.comment_rendering import (
    ITEM_SUMMARY_LIMIT,
    _format_unresolved_item_label,
    _render_public_review_comment,
    _review_freeform_summary_text,
    render_public_agent_comment,
    render_canonical_plan_revision,
    render_canonical_plan_steps,
)
from coding_review_agent_loop.unresolved_items import (
    HUMAN_REQUIREMENTS_ACK_ITEM_ID,
    _apply_unresolved_item_dispositions,
    _collect_prior_compact_summaries,
    _reconcile_human_requirements_ack_item,
    _validate_coder_followup_response,
    _validate_review_response,
    _validate_plan_review_response,
)
from coding_review_agent_loop.round_metadata import (
    PostedRoundMetadata,
    _attach_round_metadata,
    _decode_round_metadata,
    _encode_round_metadata,
    _plan_subject,
    _strip_round_metadata,
)
from coding_review_agent_loop.round_state import (
    _resume_pr_round,
    _resume_plan_round,
)
from coding_review_agent_loop.agent_failure import ValidatedAgentResponse
from coding_review_agent_loop.response_validation import _validate_plan_revision_response
from coding_review_agent_loop.prompt_support import (
    COMPACT_PLANNING_VOLATILE_TAIL_MARKER,
    COMPACT_PR_REVIEW_VOLATILE_TAIL_MARKER,
    CompactPlanTailContext,
    CompactPrReviewTailContext,
    CompactPriorContext,
    render_coder_human_requirements_prompt_context,
)
from coding_review_agent_loop.protocol_common import (
    HUMAN_REQUIREMENTS_ADDRESSED_MARKER,
)
from coding_review_agent_loop.protocol import (
    HUMAN_REQUIREMENTS_DIRECT_DISCUSSION_ACK,
)
from coding_review_agent_loop.prompts import (
    _build_followup_guidance,
    _build_unresolved_items_guidance,
    _phased_plan_guard,
    build_completion_recovery_prompt,
    build_followup_prompt,
    build_issue_implementation_prompt,
    build_issue_plan_prompt,
    build_issue_prompt,
    build_merge_conflict_prompt,
    build_task_prompt,
    build_same_pr_followup_prompt,
    build_plan_review_prompt,
    build_plan_revision_prompt,
    build_review_prompt,
    format_human_requirements,
    format_issue_context,
)
from coding_review_agent_loop.protocol import (
    ApprovedFollowup,
    ExecutionAllocation,
    _extract_structured_coder_followup_payload,
    _extract_structured_plan_review_payload,
    _extract_structured_plan_revision_payload,
    _extract_structured_pr_review_payload,
    parse_approved_followups,
    parse_pr_review,
    parse_plan_item_dispositions,
    parse_plan_review,
    parse_plan_review_items,
    parse_plan_state,
    parse_structured_plan_review,
    parse_structured_pr_review,
    parse_review,
    parse_non_blocking_followups,
    parse_signed_human_requirement_body,
    parse_unresolved_item_dispositions,
    ReviewItemDisposition,
    UnresolvedReviewItem,
    validate_human_requirements_acknowledgement,
    validate_structured_coder_followup,
    validate_structured_issue_implementation,
    validate_structured_human_requirements_acknowledgement,
    validate_structured_plan_state,
    validate_structured_plan_revision,
)
from coding_review_agent_loop.protocol_discuss_types import (
    DiscussEvidenceClaim,
)
from coding_review_agent_loop.protocol_common import (
    _expect_string_list,
    normalize_response_file_structured_text,
    parse_human_requirements_acknowledgement,
)
from coding_review_agent_loop.issue_pr_handoff import format_issue_pr_handoff_comment
from coding_review_agent_loop.workdir_guard import (
    extract_reported_tests_from_response,
    validate_checkout_inspected_evidence,
    validate_response_tests_within_workdir,
    validate_test_commands_within_workdir,
)

from unittest.mock import MagicMock, patch


class FakeRunner(Runner):
    def __init__(
        self,
        *,
        claude_outputs=None,
        codex_outputs=None,
        gemini_outputs=None,
        antigravity_outputs=None,
        antigravity_catalog_outputs=None,
        issue_payload=None,
        issue_comments=None,
        pr_payload=None,
        pr_check_runs_payload=None,
        pr_status_payload=None,
        pr_branch_protection_payload=None,
        pr_branch_protection_returncode=0,
        pr_branch_protection_stderr="",
        pr_enforce_admins_payload=None,
        pr_effective_rules_payload=None,
        pr_effective_rules_returncode=0,
        pr_effective_rules_stderr="",
        pr_rulesets_payload=None,
        repo_payload=None,
        pr_check_runs_returncode=0,
        pr_check_runs_stderr="",
        pr_status_returncode=0,
        pr_status_stderr="",
        repo_default_branch="main",
        repo_default_branch_returncode=0,
        git_status="",
        git_remote="git@github.com:OWNER/REPO.git",
        git_inside=True,
        git_head="6367c48dd193d56ea7b0baad25b19455e529f5ee",
        tracked_files=None,
        changed_files=None,
        diff_returncode=0,
        diff_stderr="",
        git_diff="",
        git_diff_stat=None,
        git_diff_check="",
        git_diff_check_returncode=0,
        git_diff_check_stderr="",
        post_agent_git_status=None,
        post_agent_git_diff=None,
        post_agent_git_diff_stat=None,
        post_agent_git_diff_check=None,
        post_agent_git_diff_check_returncode=None,
        post_agent_git_diff_check_stderr=None,
        git_probe_results=None,
        git_probe_exceptions=None,
        issue_urls=None,
        public_response_outputs=None,
        advance_git_head_on_pr=True,
        advance_pr_head_on_coder_followup=True,
        search_issues_payload=None,
        open_prs_payload=None,
        mergeability_payloads=None,
        pr_commit_pages=None,
        pr_commit_metadata_payloads=None,
        pr_commit_query_failures=None,
        issue_payloads_by_number=None,
        issue_comments_by_number=None,
        pr_payloads_by_number=None,
        malformed_issue_view_numbers=None,
        malformed_pr_view_numbers=None,
        authenticated_actor=None,
        serve_rest_issue_comments=None,
    ):
        super().__init__(dry_run=False)
        # Complete REST issue-comment history: the paginated
        # `issues/N/comments` endpoint answers with the same comments the
        # `gh issue view` projection shows, in REST shape (`user`, numeric
        # `id`, `created_at`), so only REST carries the immutable author ID.
        self.serve_rest_issue_comments = (
            True if serve_rest_issue_comments is None else serve_rest_issue_comments
        )
        # Opt-in `gh api user` identity (#1018): a (login, id) pair.  When set,
        # issue comments this runner posts carry that immutable author ID, so
        # author-authenticated records can be recovered.  Unset keeps the
        # default loop identity.
        self.authenticated_actor = authenticated_actor
        # PR recovery admission (#1292) resolves the authenticated actor on head
        # advances; fixtures answer with a default identity unless a test
        # supplies its own.
        self.default_pr_actor = True
        self.claude_outputs = list(claude_outputs or [])
        self.codex_outputs = list(codex_outputs or [])
        self.gemini_outputs = list(gemini_outputs or [])
        self.antigravity_outputs = list(antigravity_outputs or [])
        self.antigravity_catalog_outputs = list(antigravity_catalog_outputs or [])
        self.issue_payload = {
            "number": 56,
            "state": "open",
            "is_pr": False,
            "url": "https://github.com/OWNER/REPO/issues/56",
            "title": "Fix issue-mode context",
            "body": "Original issue body.",
        }
        if issue_payload:
            self.issue_payload.update(issue_payload)
        self.issue_comments = list(issue_comments or [])
        self.branch_tip = None
        self.head_repository = "OWNER/REPO"
        self.compare_status = "ahead"
        self.pr_payload = {
            "number": 77,
            "state": "OPEN",
            "url": "https://github.com/OWNER/REPO/pull/77",
            "title": "Improve review prompt context",
            "body": "PR description.",
            "headRefName": "feature/review-context",
            "baseRefName": "main",
            "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
            "comments": [],
            "reviews": [],
        }
        if pr_payload:
            self.pr_payload.update(pr_payload)
        # Per-number overrides (#918): a staged parent and its children must be
        # able to present distinct issue states, comment sets and PR states in
        # one run.  Absent an entry the single-payload behavior is unchanged.
        self.issue_payloads_by_number = {
            int(number): dict(payload)
            for number, payload in (issue_payloads_by_number or {}).items()
        }
        self.issue_comments_by_number = {
            int(number): list(comments)
            for number, comments in (issue_comments_by_number or {}).items()
        }
        self.pr_payloads_by_number = {
            int(number): dict(payload)
            for number, payload in (pr_payloads_by_number or {}).items()
        }
        # Unreadable `gh ... view --json` output for a specific number, so a
        # caller's fail-closed boundary can be exercised (#918).
        self.malformed_issue_view_numbers = {
            int(number) for number in (malformed_issue_view_numbers or ())
        }
        self.malformed_pr_view_numbers = {
            int(number) for number in (malformed_pr_view_numbers or ())
        }
        self.pr_check_runs_payload = pr_check_runs_payload or {
            "check_runs": [{"name": "test", "status": "completed", "conclusion": "success"}]
        }
        self.pr_status_payload = pr_status_payload or {"state": "success", "statuses": []}
        self.pr_branch_protection_payload = pr_branch_protection_payload or {"contexts": ["test"]}
        self.pr_branch_protection_returncode = pr_branch_protection_returncode
        self.pr_branch_protection_stderr = pr_branch_protection_stderr
        self.pr_enforce_admins_payload = (
            {"enabled": True} if pr_enforce_admins_payload is None else pr_enforce_admins_payload
        )
        self.pr_effective_rules_payload = list(pr_effective_rules_payload or [])
        self.pr_effective_rules_returncode = pr_effective_rules_returncode
        self.pr_effective_rules_stderr = pr_effective_rules_stderr
        self.pr_rulesets_payload = dict(pr_rulesets_payload or {})
        self.repo_payload = {"default_branch": repo_default_branch, "private": False}
        if repo_payload:
            self.repo_payload.update(repo_payload)
        self.pr_check_runs_returncode = pr_check_runs_returncode
        self.pr_check_runs_stderr = pr_check_runs_stderr
        self.pr_status_returncode = pr_status_returncode
        self.pr_status_stderr = pr_status_stderr
        self.repo_default_branch = repo_default_branch
        self.repo_default_branch_returncode = repo_default_branch_returncode
        self.commands = []
        self.argv_commands = []
        self.comments = []
        self.issues = []
        self.git_status = git_status
        self.git_remote = git_remote
        self.git_inside = git_inside
        self.git_head = git_head
        self._checkout_state_by_cwd = {}
        # A new fake world is a new process: its checkouts have no recorded
        # baseline yet (the ledger is process-global and keyed by real path).
        from coding_review_agent_loop.checkout_verification import reset_checkout_baselines

        reset_checkout_baselines()
        self._checkout_refresh_pending = set()
        self._checkout_branch = {}
        self._last_agent_cwd = None
        self.checkout_staged = {}
        self.binary_probe_results = []
        self.binary_probe_exceptions = []
        self.tracked_files = tracked_files or [
            "pyproject.toml",
            "README.md",
            "src/coding_review_agent_loop/cli.py",
            "tests/test_agent_loop.py",
        ]
        self.changed_files = changed_files or ["src/coding_review_agent_loop/cli.py"]
        self.diff_returncode = diff_returncode
        self.diff_stderr = diff_stderr
        self.git_diff = git_diff
        self.git_diff_stat = (
            git_diff_stat
            if git_diff_stat is not None
            else (" src/coding_review_agent_loop/cli.py | 1 +\n" if git_diff else "")
        )
        self.git_diff_check = git_diff_check
        self.git_diff_check_returncode = git_diff_check_returncode
        self.git_diff_check_stderr = git_diff_check_stderr
        self.post_agent_git_status = post_agent_git_status
        self.post_agent_git_diff = post_agent_git_diff
        self.post_agent_git_diff_stat = post_agent_git_diff_stat
        self.post_agent_git_diff_check = post_agent_git_diff_check
        self.post_agent_git_diff_check_returncode = post_agent_git_diff_check_returncode
        self.post_agent_git_diff_check_stderr = post_agent_git_diff_check_stderr
        self.git_probe_results = list(git_probe_results or [])
        self.git_probe_exceptions = list(git_probe_exceptions or [])
        self.git_probe_calls = []
        self.issue_urls = list(issue_urls) if issue_urls is not None else None
        self.public_response_outputs = list(public_response_outputs or [])
        # Same-agent re-ask replay state (#2066); see _next_agent_output.
        self._last_agent_outputs = {}
        self._serving_reask = False
        self.reask_replays = 0
        self.advance_git_head_on_pr = advance_git_head_on_pr
        self.advance_pr_head_on_coder_followup = advance_pr_head_on_coder_followup
        self._coder_followup_counter = 0
        # Results returned by the next `gh issue list --search` call (#476).
        # A list of dicts with number/title/url/body keys; consumed one call
        # at a time when a list of lists is provided, otherwise reused as-is.
        self.search_issues_payload = search_issues_payload
        self.search_issues_calls = []
        # Results returned by `gh pr list --state open` calls, used to fake
        # `find_open_pr_closing_issue` (#495). A list of dicts with
        # number/body keys; defaults to no open PRs found.
        self.open_prs_payload = open_prs_payload if open_prs_payload is not None else []
        self.open_prs_calls = 0
        # Scripted responses for `get_pr_mergeability`'s dedicated `gh pr view
        # --json mergeable,mergeStateStatus,headRefOid,baseRefName` probe
        # (#606), consumed one call at a time. Each entry is a dict with any of
        # mergeable/mergeStateStatus/headRefOid/baseRefName; missing keys are
        # None. When exhausted (or unset), falls back to those same keys read
        # from `pr_payload`, which is None/None by default -- unknown, no-op
        # for tests that never set mergeability -- so existing suites are
        # unaffected.
        self.mergeability_payloads = (
            list(mergeability_payloads) if mergeability_payloads is not None else None
        )
        self.mergeability_calls = 0
        self.pr_commit_pages = list(
            pr_commit_pages if pr_commit_pages is not None else pr_commit_metadata_payloads or []
        )
        self.pr_commit_query_failures = list(pr_commit_query_failures or [])
        self.pr_commit_calls = 0
        self._provenance_issue_number = self.issue_payload.get("number", 56)
        self._agent_pr_counter = 0
        self._agent_command_seen = False
        # Parallel discuss debaters (#475) call run_with_log from worker
        # threads; scripted outputs stay keyed per agent, but the shared
        # bookkeeping (commands, comments, response files) needs a lock.
        self._scripted_lock = threading.RLock()

    def _normalize_legacy_agent_output(self, output: str, prompt: str) -> str:
        # Most orchestration fixtures predate content-derived signed-requirement
        # IDs. Translate their positional shorthand to the exact IDs surfaced by
        # the prompt so the fake agent models a current response. Direct protocol
        # migration tests deliberately bypass this compatibility fixture.
        surfaced_requirement_ids = re.findall(
            r"(?m)^Requirement (hr-[0-9a-f]{64}):$", prompt, re.I
        )
        if surfaced_requirement_ids:
            def replace_legacy_requirement(match: re.Match[str]) -> str:
                position = int(match.group(1)) - 1
                if 0 <= position < len(surfaced_requirement_ids):
                    return f"Requirement {surfaced_requirement_ids[position].lower()}"
                return match.group(0)

            output = re.sub(
                r"\bRequirement\s+(\d+)\b",
                replace_legacy_requirement,
                output,
                flags=re.I,
            )
            # Structured ledgers carry the bare stable ID; only the surrounding
            # human-readable markdown label retains the ``Requirement`` prefix.
            output = re.sub(
                r'"Requirement (hr-[0-9a-f]{64})"',
                lambda match: f'"{match.group(1).lower()}"',
                output,
                flags=re.I,
            )
        stripped = output.lstrip()
        if stripped.startswith("{"):
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError:
                payload = None
            if isinstance(payload, dict):
                for key in ("response", "result"):
                    value = payload.get(key)
                    if isinstance(value, str):
                        normalized_value = self._normalize_legacy_agent_output(value, prompt)
                        if normalized_value != value:
                            payload[key] = normalized_value
                            return json.dumps(payload)
            return output
        signature_matches = re.findall(r"-- (OpenAI Codex|Google Gemini|Anthropic Claude)", prompt)
        signature = signature_matches[-1] if signature_matches else "OpenAI Codex"
        if (
            '"kind": "pr_review"' in prompt
            and '"kind": "coder_followup"' not in prompt
            and "<!-- AGENT_STATE:" in output
        ):
            parsed = parse_review(output, reviewer="OpenAI Codex")
            return structured_pr_review(
                state=parsed.state,
                summary=parsed.summary or "Review complete.",
                blocking_items=[item.text for item in parsed.blocking_items],
                same_pr_followups=[item.text for item in parsed.followups.same_pr],
                future_followups=[item.text for item in parsed.followups.future],
                prior_item_dispositions=[
                    {
                        key: value
                        for key, value in {
                            "item_id": item.item_id,
                            "disposition": item.disposition,
                            "note": item.note,
                        }.items()
                        if value is not None
                    }
                    for item in parsed.dispositions
                ],
                reviewer=signature,
                human_requirements_resolved="<!-- HUMAN_REQUIREMENTS_RESOLVED -->" in output,
            )
        if (
            '"kind": "plan_review"' in prompt
            and '"kind": "plan_revision"' not in prompt
            and "<!-- AGENT_PLAN_STATE:" in output
        ):
            state = parse_plan_state(output)
            items = parse_plan_review_items(output, reviewer="OpenAI Codex")
            future = [item.text for item in items.future] if state == "approved" else []
            blocking = [item.text for item in items.blocking]
            return structured_plan_review(
                state=state,
                summary=_review_freeform_summary_text(output) or "Plan review complete.",
                blocking_plan_issues=blocking,
                same_plan_followups=[item.text for item in items.same_plan],
                future_followups=future,
                prior_plan_item_dispositions=[
                    {
                        key: value
                        for key, value in {
                            "item_id": item.item_id,
                            "disposition": item.disposition,
                            "note": item.note,
                        }.items()
                        if value is not None
                    }
                    for item in parse_plan_item_dispositions(output, reviewer="OpenAI Codex")
                ],
                reviewer=signature,
                human_requirements_resolved="<!-- HUMAN_REQUIREMENTS_RESOLVED -->" in output,
            )
        if '"kind": "plan_revision"' in prompt and "<!-- AGENT_PLAN_STATE:" in output:
            return structured_plan_revision(
                summary=_review_freeform_summary_text(output) or "Revised the plan.",
                plan_steps=[
                    line.strip("- ").strip()
                    for line in output.splitlines()
                    if line.strip().startswith("- ")
                    and "Requirement " not in line
                    and not line.strip().startswith("--")
                ]
                or [_review_freeform_summary_text(output) or "Revised the plan."],
                human_requirements=(
                    "\n" + HUMAN_REQUIREMENTS_ADDRESSED_MARKER
                    if HUMAN_REQUIREMENTS_ADDRESSED_MARKER in output
                    else ""
                ),
                )
        if (
            ('"kind": "task_result"' in prompt or '"kind":"task_result"' in prompt)
            and ("<!-- AGENT_STATE:" in output or "<!-- AGENT_CLARIFY -->" in output)
        ):
            pr_number = parse_pr_number(output)
            signature_matches = re.findall(
                r"-- (OpenAI Codex|Google Gemini|Anthropic Claude)", output
            )
            signature = signature_matches[-1] if signature_matches else "Anthropic Claude"
            if "AGENT_CLARIFY" in output:
                outcome = "clarification"
                clarification = [
                    line.strip() for line in output.splitlines()
                    if line.strip() and "AGENT_" not in line and not line.strip().startswith("--")
                ] or ["Please clarify the requested behavior."]
            elif pr_number is not None:
                outcome, clarification = "opened_pr", []
            else:
                outcome, clarification = "blocking", []
            payload = {
                "schema_version": 1,
                "kind": "task_result",
                "state": "blocking",
                "outcome": outcome,
                "summary": _review_freeform_summary_text(output) or "Task result.",
                "architecture_impact": {
                    "status": "unchanged",
                    "rationale": "No architectural contract changed.",
                    "affected_components": [], "dependencies": [],
                    "execution_data_flows": [], "persistence": [],
                    "public_contracts": [], "security_boundaries": [],
                    "canonical_document_action": "no-change",
                    "canonical_document_path": None,
                    "canonical_document_rationale": "",
                },
            }
            if pr_number is not None:
                payload["pr_number"] = pr_number
            if clarification:
                payload["clarification"] = clarification
            return json.dumps(payload) + f"\n<!-- AGENT_STATE: blocking -->\n-- {signature}"
        if '"kind": "issue_implementation"' in prompt and (
            "<!-- AGENT_STATE:" in output or parse_pr_number(output) is not None
        ):
            pr_number = parse_pr_number(output)
            summary = _review_freeform_summary_text(output) or "Implementation completed."
            labels = sorted(set(re.findall(r"hr-[0-9a-f]{64}", output, re.I)))
            blocked = {
                label
                for label in labels
                if re.search(
                    rf"{re.escape(label)}.{{0,160}}(?:blocked|cannot|unavailable|impossible)",
                    output,
                    re.I | re.S,
                )
            }
            dispositions = [
                {
                    "requirement_id": label,
                    "disposition": "blocked" if label in blocked else "addressed",
                    "evidence": (
                        f"{label} is blocked according to the legacy implementation response."
                        if label in blocked
                        else f"{label} is covered by the legacy implementation response."
                    ),
                }
                for label in labels
            ]
            return structured_issue_implementation(
                state="blocking",
                summary=summary,
                pr_number=pr_number,
                human_requirement_dispositions=dispositions,
                human_requirement_ids=[label for label in labels if label not in blocked],
                checked_discussion_directly=HUMAN_REQUIREMENTS_DIRECT_DISCUSSION_ACK in output,
                tests_run=list(extract_reported_tests_from_response(output)) or None,
                reviewer=signature,
            )
        if '"kind": "coder_followup"' in prompt and "<!-- AGENT_STATE:" in output:
            item_ids = sorted(set(re.findall(r"\[(item-[A-Za-z0-9._-]+)\]", prompt)))
            item_ids = [item_id for item_id in item_ids if item_id != HUMAN_REQUIREMENTS_ACK_ITEM_ID]
            flattened_human_ids = sorted(set(re.findall(r"hr-[0-9a-f]{64}", output, re.I)))
            return structured_coder_followup(
                state=parse_agent_state(output),
                summary=_review_freeform_summary_text(output) or "Updated the PR.",
                addressed_items=item_ids,
                remaining_items=[],
                human_requirement_ids=flattened_human_ids,
            )
        return output

    def _next_agent_output(self, outputs, *, prompt=None):
        # A same-agent re-ask (#2066) with nothing scripted for it resends the
        # agent's previous answer, as an agent that cannot correct itself
        # would; it never touches the checkout.  An explicitly scripted re-ask
        # answer is served normally.
        is_reask = isinstance(prompt, str) and REASK_PROMPT_HEADER in prompt
        self._serving_reask = is_reask
        if not outputs:
            last = self._last_agent_outputs.get(id(outputs))
            if is_reask and last is not None:
                self.reask_replays += 1
                return last
            raise AgentInvocationError(
                "scripted agent output exhausted",
                failure_category="deterministic",
            )
        output = outputs.pop(0)
        self._last_agent_outputs[id(outputs)] = (
            output if isinstance(output, (dict, tuple)) else (output, 0)
        )
        if isinstance(output, dict):
            return output
        if isinstance(output, tuple):
            return output
        return output, 0

    def _record_command(self, args, cwd, *, input_text=None):
        argv = [str(arg) for arg in args]
        cwd_path = Path(cwd)
        if not cwd_path.is_dir():
            raise FileNotFoundError(cwd_path)
        # ``argv_commands`` is the exact exec argv. Claude and Codex receive
        # their prompt on stdin (#870), so ``commands`` appends that stdin
        # prompt as a trailing element: tests can keep reading ``cmd[-1]`` as
        # the delivered prompt while argv-leak checks use ``argv_commands``.
        self.argv_commands.append((argv, cwd_path))
        if argv[:1] in (["claude"], ["codex"], ["gemini"], ["agy"]) or argv[:2] in (
            ["git", "checkout"], ["git", "switch"], ["git", "pull"], ["git", "reset"], ["git", "clean"],
        ):
            self._note_checkout_event(cwd_path)
            if argv[:1] in (["claude"], ["codex"], ["gemini"], ["agy"]):
                self._last_agent_cwd = cwd_path
        cmd = list(argv)
        if input_text is not None and (argv[:1] == ["claude"] or argv[:2] == ["codex", "exec"]):
            cmd.append(input_text)
        self.commands.append((cmd, cwd_path))
        return cmd, cwd_path

    def _agy_stdout_public_response(self, cmd, stdout):
        """A restricted agy reviewer answers after the marker on stdout (#2220).

        Its prompt names no response file (its policy refuses file writes), so
        a scripted public response becomes the marker answer instead.
        """
        if not self.public_response_outputs:
            return stdout
        from coding_review_agent_loop.protocol_common import PUBLIC_RESPONSE_MARKER

        prompt = "\n".join(cmd)
        if "Do not use any tools and do not write any files" in prompt:
            # A no-tool classification turn ignores files and answers itself.
            return stdout
        response = self.public_response_outputs.pop(0)
        if isinstance(response, dict):
            response = response.get("text", "")
        elif isinstance(response, str):
            response = self._normalize_legacy_agent_output(response, prompt)
        if not response:
            return stdout
        return f"{stdout}\n{PUBLIC_RESPONSE_MARKER}\n{response}"

    def _maybe_write_public_response_file(self, cmd, *, prompt=None):
        if not self.public_response_outputs:
            return False
        prompt = prompt or "\n".join(cmd)
        match = re.search(r"Write the final public response.*?\n\n([^\n]+/responses/[^\n]+\.md)", prompt, re.S)
        if not match:
            return False
        response_path = Path(match.group(1))
        response_path.parent.mkdir(parents=True, exist_ok=True)
        response = self.public_response_outputs.pop(0)
        if isinstance(response, dict):
            response = response.get("text", "")
        elif isinstance(response, str):
            response = self._normalize_legacy_agent_output(response, prompt)
        response_path.write_text(response, encoding="utf-8")
        return True

    def _maybe_advance_git_head_for_agent_pr(self, text: str) -> None:
        if not self.advance_git_head_on_pr or self._serving_reask:
            return
        has_pr_identity = "<!-- AGENT_PR:" in text or "github.com/OWNER/REPO/pull/" in text
        if not has_pr_identity and text.lstrip().startswith("{"):
            try:
                payload, _ = json.JSONDecoder().raw_decode(text.lstrip())
            except json.JSONDecodeError:
                payload = None
            has_pr_identity = (
                isinstance(payload, dict)
                and payload.get("kind") == "issue_implementation"
                and isinstance(payload.get("pr_number"), int)
                and not isinstance(payload.get("pr_number"), bool)
                and payload["pr_number"] > 0
            )
            if not has_pr_identity and isinstance(payload, dict):
                has_pr_identity = (
                    payload.get("kind") == "task_result"
                    and payload.get("outcome") == "opened_pr"
                    and isinstance(payload.get("pr_number"), int)
                    and not isinstance(payload.get("pr_number"), bool)
                    and payload["pr_number"] > 0
                )
            if not has_pr_identity and isinstance(payload, dict):
                for key in ("response", "result"):
                    value = payload.get(key)
                    if isinstance(value, str):
                        has_pr_identity = (
                            "<!-- AGENT_PR:" in value
                            or "github.com/OWNER/REPO/pull/" in value
                        )
                        if not has_pr_identity and value.lstrip().startswith("{"):
                            try:
                                nested, _ = json.JSONDecoder().raw_decode(value.lstrip())
                            except json.JSONDecodeError:
                                nested = None
                            has_pr_identity = (
                                isinstance(nested, dict)
                                and nested.get("kind") == "issue_implementation"
                                and isinstance(nested.get("pr_number"), int)
                                and not isinstance(nested.get("pr_number"), bool)
                                and nested["pr_number"] > 0
                            )
                        if has_pr_identity:
                            break
        if not has_pr_identity:
            return
        self._agent_pr_counter += 1
        self._move_head(f"{self.git_head}-agent-{self._agent_pr_counter}", cwd=self._last_agent_cwd)

    def _maybe_advance_pr_head_for_coder_followup(self, cmd) -> None:
        if not self.advance_pr_head_on_coder_followup or self._serving_reask:
            return
        if '"kind": "coder_followup"' not in "\n".join(cmd):
            return
        self._coder_followup_counter += 1
        head_sha = self.pr_payload.get("headRefOid", self.git_head)
        new_head_sha = hashlib.sha1(f"{head_sha}-coder-{self._coder_followup_counter}".encode()).hexdigest()
        self.pr_payload["headRefOid"] = new_head_sha
        self._move_head(new_head_sha, cwd=self._last_agent_cwd)

    def _mark_agent_command_seen(self) -> None:
        self._agent_command_seen = True

    def _current_git_status(self) -> str:
        if self._agent_command_seen and self.post_agent_git_status is not None:
            return self.post_agent_git_status
        return self.git_status

    def _current_git_diff(self) -> str:
        if self._agent_command_seen and self.post_agent_git_diff is not None:
            return self.post_agent_git_diff
        return self.git_diff

    def _current_git_diff_stat(self) -> str:
        if self._agent_command_seen and self.post_agent_git_diff_stat is not None:
            return self.post_agent_git_diff_stat
        return self.git_diff_stat

    def _current_git_diff_check(self) -> str:
        if self._agent_command_seen and self.post_agent_git_diff_check is not None:
            return self.post_agent_git_diff_check
        return self.git_diff_check

    def _current_git_diff_check_returncode(self) -> int:
        if (
            self._agent_command_seen
            and self.post_agent_git_diff_check_returncode is not None
        ):
            return self.post_agent_git_diff_check_returncode
        return self.git_diff_check_returncode

    def _current_git_diff_check_stderr(self) -> str:
        if (
            self._agent_command_seen
            and self.post_agent_git_diff_check_stderr is not None
        ):
            return self.post_agent_git_diff_check_stderr
        return self.git_diff_check_stderr

    def run_with_log(
        self,
        args,
        *,
        cwd,
        log_path,
        label,
        progress_interval_seconds,
        check=True,
        env=None,
        input_text=None,
        use_pty=False,
        timeout_seconds=None,
    ):
        with self._scripted_lock:
            self.last_input_text = input_text
            return self._run_with_log_locked(
                args,
                cwd=cwd,
                log_path=log_path,
                check=check,
                input_text=input_text,
            )

    def _run_with_log_locked(self, args, *, cwd, log_path, check, input_text=None):
        cmd, cwd_path = self._record_command(args, cwd, input_text=input_text)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        ensure_log_dir_ignored(log_path.parent)

        if cmd[:1] == ["claude"]:
            output, returncode = self._next_agent_output(self.claude_outputs, prompt=input_text or "\n".join(cmd))
            if isinstance(output, str):
                output = self._normalize_legacy_agent_output(output, input_text or "\n".join(cmd))
            self._maybe_write_public_response_file(cmd, prompt=input_text)
            self._maybe_advance_git_head_for_agent_pr(output)
            self._maybe_advance_pr_head_for_coder_followup(cmd)
            self._mark_agent_command_seen()
            log_path.write_text(f"$ {' '.join(cmd)}\n\n{output}", encoding="utf-8")
            return CommandResult(cmd, cwd_path, output, "", returncode)

        if cmd[:2] == ["codex", "exec"]:
            output = self._next_agent_output(self.codex_outputs, prompt=input_text or "\n".join(cmd))
            if isinstance(output, dict):
                public_response = output.get("public_response", "")
                stdout = output.get("stdout", "")
                returncode = output.get("returncode", 0)
            else:
                public_response, returncode = output
                stdout = public_response
            if isinstance(public_response, str):
                normalized = self._normalize_legacy_agent_output(public_response, "\n".join(cmd))
                if normalized != public_response:
                    public_response = normalized
            self._maybe_write_public_response_file(cmd, prompt=input_text)
            if "--output-last-message" in cmd:
                out_path = Path(cmd[cmd.index("--output-last-message") + 1])
                out_path.write_text(public_response, encoding="utf-8")
            self._maybe_advance_git_head_for_agent_pr(public_response)
            self._maybe_advance_pr_head_for_coder_followup(cmd)
            self._mark_agent_command_seen()
            log_path.write_text(f"$ {' '.join(cmd)}\n\ncodex completed", encoding="utf-8")
            return CommandResult(cmd, cwd_path, stdout, "", returncode)

        if cmd[:1] == ["gemini"]:
            output = self._next_agent_output(self.gemini_outputs, prompt=input_text or "\n".join(cmd))
            explicit_stdout = False
            if isinstance(output, dict):
                stdout = output.get("stdout", "")
                returncode = output.get("returncode", 0)
                explicit_stdout = True
            else:
                stdout, returncode = output
            output = stdout
            if isinstance(output, str) and not explicit_stdout:
                output = self._normalize_legacy_agent_output(output, input_text or "\n".join(cmd))
            self._maybe_write_public_response_file(cmd, prompt=input_text)
            self._maybe_advance_git_head_for_agent_pr(output)
            self._maybe_advance_pr_head_for_coder_followup(cmd)
            self._mark_agent_command_seen()
            log_path.write_text(f"$ {' '.join(cmd)}\n\n{output}", encoding="utf-8")
            return CommandResult(cmd, cwd_path, output, "", returncode)

        if cmd[:1] == ["agy"]:
            output = self._next_agent_output(
                self.antigravity_catalog_outputs if "models" in cmd else self.antigravity_outputs,
                prompt=input_text or "\n".join(cmd),
            )
            stderr = ""
            if isinstance(output, dict):
                stdout = output.get("stdout", "")
                stderr = output.get("stderr", "")
                returncode = output.get("returncode", 0)
            else:
                stdout, returncode = output
            if "models" not in cmd and not self._maybe_write_public_response_file(cmd):
                stdout = self._agy_stdout_public_response(cmd, stdout)
            self._maybe_advance_git_head_for_agent_pr(stdout)
            self._maybe_advance_pr_head_for_coder_followup(cmd)
            self._mark_agent_command_seen()
            log_path.write_text(f"$ {' '.join(cmd)}\n\n{stdout}", encoding="utf-8")
            return CommandResult(cmd, cwd_path, stdout, stderr, returncode)

        return self.run(args, cwd=cwd, check=check)

    @staticmethod
    def _requested_number(raw):
        try:
            return int(raw)
        except (TypeError, ValueError):
            return None

    def _issue_payload_for(self, number):
        """Return the issue projection for `number`, defaulting to today's payload.

        The default payload's own number is rewritten to the requested issue so
        the shared fail-closed reader sees a faithful response.
        """
        payload = dict(self.issue_payload)
        if number is not None and number in self.issue_payloads_by_number:
            payload.update(self.issue_payloads_by_number[number])
        if number is not None:
            payload.setdefault("url", f"https://github.com/OWNER/REPO/issues/{number}")
            payload["number"] = number
        return payload

    def _issue_comments_for(self, number):
        if number is not None and number in self.issue_comments_by_number:
            return self.issue_comments_by_number[number]
        return self.issue_comments

    def _ensure_fixture_comment_ids(self, comments, number):
        """Simulate immutable server IDs, including deletion followed by append."""
        counters = getattr(self, '_fixture_comment_high_water', {})
        high = max([counters.get(number, 10_000), *(c.get('id', c.get('databaseId', 0))
                   for c in comments if isinstance(c.get('id', c.get('databaseId')), int))])
        for comment in comments:
            # Legacy body-only fixtures represent loop publications on either
            # surface. Explicit identities remain untouched for admission tests.
            comment.setdefault("author", {"login": "bot"})
            if isinstance(comment["author"], str):
                comment["author"] = {"login": comment["author"]}
            if ("_rest_author_id" not in comment
                and isinstance(comment["author"], dict)
                and comment["author"].get("login") == "bot" and "id" not in comment["author"]):
                comment["author"] = {"login": (self.authenticated_actor or ("coding-review-agent-loop", 424242))[0]}
            comment.setdefault("createdAt", "2026-01-01T00:00:00Z")
            if isinstance(comment.get('id', comment.get('databaseId')), int):
                continue
            locator = re.search(r'#issuecomment-(\d+)$', comment.get('url') or '')
            high = max(high + 1, int(locator.group(1))) if locator else high + 1
            comment['databaseId'] = int(locator.group(1)) if locator else high
        counters[number] = high
        self._fixture_comment_high_water = counters

    def _pr_payload_for(self, raw):
        number = self._requested_number(raw)
        if number is not None and number in self.pr_payloads_by_number:
            payload = dict(self.pr_payload)
            payload.update(self.pr_payloads_by_number[number])
            payload["number"] = number
            return payload
        return self.pr_payload

    # ---- checkout-verification probes (#1130) ---------------------------
    # The fake scripts ONE head/status for the whole run, but real checkouts are
    # separate directories.  Each checkout therefore keeps its own
    # (head, branch, status) snapshot, shared by the text probes AND the binary
    # probes so both forms always agree.  The snapshot is (re)taken from the
    # scripted values at the first probe of a checkout and again after an event
    # that really changes that checkout: an agent command run in it or a
    # mutating git command (checkout/switch/pull/reset/clean) run in it.
    # Scripted dirty paths are materialized on disk only when the snapshot is
    # taken, so a later foreign deletion stays visible as "present but missing"
    # and fails closed under the unchanged production rule.
    # ``checkout_staged`` maps a checkout to scripted `diff --cached --raw -z`
    # bytes; ``binary_probe_results`` / ``binary_probe_exceptions`` script
    # failures of the verification probes only (the text probe scripts
    # ``git_probe_results`` / ``git_probe_exceptions`` are left to the text probes).

    @property
    def git_head(self) -> str:
        return self._git_head

    @git_head.setter
    def git_head(self, value: str) -> None:
        """A scripted head move belongs to the checkout the agent just worked in.

        Tests (and the fake's own PR-report handling) move the scripted head to
        simulate a coder commit.  With no agent run yet, every checkout whose
        snapshot shows the old head is affected.
        """
        previous = getattr(self, "_git_head", None)
        self._git_head = value
        if getattr(self, "_internal_head_move", False):
            return
        snapshots = getattr(self, "_checkout_state_by_cwd", None)
        if not snapshots or previous is None or previous == value:
            return
        if getattr(self, "_last_agent_cwd", None) is not None:
            moved = {self._last_agent_cwd}
        else:
            moved = {key for key, (head, _status) in snapshots.items() if head == previous}
        # The snapshot is retaken, but the production baseline is KEPT: an
        # external head move between turns is exactly what the gate must refuse.
        # A test modelling a fresh process calls ``simulate_new_process``.
        self._checkout_refresh_pending.update(moved)

    def simulate_agent_turn(self, config, cwd, *, head=None) -> None:
        """Stand in for a turn that bypassed run_agent_result.

        Tests that fake the orchestrator's agent callable move the scripted head
        themselves; the real boundary would have recorded the checkout's new
        state afterwards, so do exactly that for ``cwd``.
        """
        from coding_review_agent_loop.checkout_verification import record_checkout_baseline

        cwd = Path(cwd)
        self._last_agent_cwd = cwd
        if head is not None:
            self._move_head(head, cwd=cwd)
        else:
            self._note_checkout_event(cwd)
        record_checkout_baseline(config, self, cwd, source="simulated agent turn")

    def simulate_new_process(self) -> None:
        """Model a fresh agent-loop process: no baselines, snapshots retaken."""
        from coding_review_agent_loop.checkout_verification import reset_checkout_baselines

        reset_checkout_baselines()
        self._checkout_state_by_cwd.clear()
        self._checkout_refresh_pending.clear()

    def _move_head(self, value: str, *, cwd) -> None:
        """The fake's own head move, attributed to exactly one checkout."""
        self._internal_head_move = True
        try:
            self.git_head = value
        finally:
            self._internal_head_move = False
        if cwd is not None:
            self._note_checkout_event(cwd)

    def _note_agent_head_moved(self) -> None:
        """The fake advances its scripted head while parsing an agent's reply."""
        if self._last_agent_cwd is not None:
            self._note_checkout_event(self._last_agent_cwd)

    def _note_checkout_event(self, cwd) -> None:
        self._checkout_refresh_pending.add(Path(cwd))

    def _checkout_state(self, cwd) -> tuple[str, str]:
        key = Path(cwd)
        if key not in self._checkout_state_by_cwd or key in self._checkout_refresh_pending:
            self._checkout_refresh_pending.discard(key)
            status_text = self._current_git_status()
            self._materialize_status(key, status_text)
            self._checkout_state_by_cwd[key] = (self.git_head, status_text)
        return self._checkout_state_by_cwd[key]

    @staticmethod
    def _scripted_text_result(cmd, cwd_path, scripted):
        if isinstance(scripted, CommandResult):
            return CommandResult(cmd, cwd_path, scripted.stdout, scripted.stderr, scripted.returncode)
        if isinstance(scripted, dict):
            return CommandResult(
                cmd, cwd_path, scripted.get("stdout", ""), scripted.get("stderr", ""),
                scripted.get("returncode", 0),
            )
        return None

    def _adopt_scripted_text(self, cwd_path, *, head=None, status=None) -> None:
        """A successful scripted text probe defines that checkout's state for the
        binary probes too, so both forms agree."""
        current_head, current_status = self._checkout_state(cwd_path)
        if status is not None:
            self._materialize_status(Path(cwd_path), status)
        self._checkout_state_by_cwd[Path(cwd_path)] = (
            head if head is not None else current_head,
            status if status is not None else current_status,
        )

    def _materialize_status(self, cwd: Path, status_text: str) -> None:
        # Only ever write under the system temp dir: some suites hand the fake a
        # relative or real working directory, and a fake must not litter it.
        import tempfile

        resolved = cwd.resolve()
        if resolved == Path.cwd().resolve() or Path.cwd().resolve() in resolved.parents:
            return  # never write into the working tree the tests run from
        try:
            resolved.relative_to(Path(tempfile.gettempdir()).resolve())
        except ValueError:
            return
        for line in status_text.splitlines():
            if len(line) < 4 or line[2] != " ":
                continue
            xy, name = line[:2], line[3:]
            target = cwd / name
            if "D" in xy:
                if target.is_file():
                    target.unlink()
            elif not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"fake content for {name}\n", encoding="utf-8")

    @staticmethod
    def _status_records(status_text: str) -> bytes:
        records = [
            f"{line[:2]} {line[3:]}".encode()
            for line in status_text.splitlines()
            if len(line) >= 4 and line[2] == " "
        ]
        return b"\0".join(records) + (b"\0" if records else b"")

    def run_binary(self, args, *, cwd, max_bytes=None, check=True, env=None):
        """Answer checkout-verification probes from per-checkout scripted state."""
        cmd = [str(arg) for arg in args]
        if cmd[:1] == ["git"] and cmd[1:3] in (
            ["rev-parse", "--abbrev-ref"], ["rev-parse", "HEAD"], ["status", "--porcelain"],
            ["diff", "--cached"], ["ls-files", "-z"],
        ):
            from coding_review_agent_loop.runner import BinaryCommandResult

            if self.binary_probe_exceptions:
                raise self.binary_probe_exceptions.pop(0)
            if self.binary_probe_results:
                scripted = self.binary_probe_results.pop(0)
                return BinaryCommandResult(
                    cmd, Path(cwd), scripted.get("stdout", b""), scripted.get("stderr", b""),
                    scripted.get("returncode", 0),
                )
            head, status_text = self._checkout_state(cwd)
            if cmd[1:3] == ["rev-parse", "--abbrev-ref"]:
                stdout = f"{self._checkout_branch.get(Path(cwd), 'main')}\n".encode()
            elif cmd[1:3] == ["rev-parse", "HEAD"]:
                stdout = f"{head}\n".encode()
            elif cmd[1:3] == ["status", "--porcelain"]:
                stdout = self._status_records(status_text)
            elif cmd[1:3] == ["diff", "--cached"]:
                stdout = self.checkout_staged.get(Path(cwd), b"")
            else:
                stdout = b""
            return BinaryCommandResult(cmd, Path(cwd), stdout, b"", 0)
        return super().run_binary(args, cwd=cwd, max_bytes=max_bytes, check=check, env=env)

    def run(self, args, *, cwd, input_text=None, check=True, env=None):
        with self._scripted_lock:
            cmd = [str(arg) for arg in args]
            error = self._gh_argv_error(cmd)
            if error is not None:
                cmd, cwd_path = self._record_command(cmd, cwd)
                if check:
                    raise AgentLoopError(
                        f"Command failed with exit 1: {' '.join(cmd)}\n"
                        f"stdout:\n\n\nstderr:\n{error}"
                    )
                return CommandResult(cmd, cwd_path, "", error, 1)
            return self._run_locked(args, cwd=cwd, check=check, input_text=input_text)

    @staticmethod
    def _gh_argv_error(cmd):
        """Model the pinned gh 2.45 parser so tests catch unsupported flags.

        It also models the gh 2.102 rule that ``view`` refuses ``--comments``
        combined with ``--json``.
        """
        if len(cmd) < 2 or cmd[0] != "gh":
            return None
        if cmd[1] == "api":
            value_flags = {"--method", "-H", "-f", "-F", "--input", "--hostname", "--jq"}
            flags = {"--paginate", "--silent", "--verbose"}
            index = 2
            saw_endpoint = False
            while index < len(cmd):
                token = cmd[index]
                if token == "--slurp":
                    return "unknown flag: --slurp (unsupported by gh 2.45.0)"
                if token in value_flags:
                    if index + 1 >= len(cmd):
                        return f"flag {token} requires a value"
                    index += 2
                    continue
                if token in flags:
                    index += 1
                    continue
                if token.startswith("-"):
                    return f"unknown flag: {token}"
                if saw_endpoint:
                    return "gh api accepts one endpoint"
                saw_endpoint = True
                index += 1
            if not saw_endpoint:
                return "gh api requires an endpoint"
            return None
        allowed = {
            "ready": {"--repo"},
            "view": {"--repo", "--json", "--jq", "--comments"},
            "list": {"--repo", "--state", "--search", "--json", "--limit"},
            "comment": {"--repo", "--body", "--body-file"},
            "checks": {"--repo", "--required", "--watch", "--fail-fast"},
            "create": {"--repo", "--title", "--body", "--body-file", "--label"},
            "clone": {"--", "--depth"},
            "repo": {"--json", "--jq", "--repo"},
            "issue": {"--repo", "--body", "--body-file", "--title", "--search", "--json"},
        }
        if len(cmd) < 3 or cmd[2] not in allowed:
            return None
        accepted = allowed[cmd[2]]
        for token in cmd[3:]:
            if token.startswith("-") and token not in accepted and not token.startswith("--inputs"):
                return f"unknown flag: {token}"
        if cmd[2] == "view" and "--comments" in cmd[3:] and "--json" in cmd[3:]:
            return "specify only one of --comments or --json"
        return None

    def _run_locked(self, args, *, cwd, check, input_text=None):
        cmd, cwd_path = self._record_command(args, cwd, input_text=input_text)

        if cmd[:1] == ["claude"]:
            output, returncode = self._next_agent_output(self.claude_outputs, prompt=input_text or "\n".join(cmd))
            if isinstance(output, str):
                output = self._normalize_legacy_agent_output(
                    output, input_text or "\n".join(cmd)
                )
            self._maybe_advance_git_head_for_agent_pr(output)
            self._maybe_advance_pr_head_for_coder_followup(cmd)
            self._mark_agent_command_seen()
            return CommandResult(cmd, cwd_path, output, "", returncode)

        if cmd[:2] == ["codex", "exec"]:
            output = self._next_agent_output(self.codex_outputs, prompt=input_text or "\n".join(cmd))
            if isinstance(output, dict):
                public_response = output.get("public_response", "")
                stdout = output.get("stdout", "")
                returncode = output.get("returncode", 0)
            else:
                public_response, returncode = output
                stdout = public_response
            if isinstance(public_response, str):
                normalized = self._normalize_legacy_agent_output(
                    public_response, input_text or "\n".join(cmd)
                )
                if normalized != public_response:
                    public_response = normalized
            if "--output-last-message" in cmd:
                out_path = Path(cmd[cmd.index("--output-last-message") + 1])
                out_path.write_text(public_response, encoding="utf-8")
            self._maybe_advance_git_head_for_agent_pr(public_response)
            self._maybe_advance_pr_head_for_coder_followup(cmd)
            self._mark_agent_command_seen()
            return CommandResult(cmd, cwd_path, stdout, "", returncode)

        if cmd[:3] == ["gh", "pr", "comment"]:
            if "--body-file" in cmd:
                body_path = Path(cmd[cmd.index("--body-file") + 1])
                raw_body = body_path.read_text(encoding="utf-8")
            elif "--body" in cmd:
                raw_body = cmd[cmd.index("--body") + 1]
            else:
                raw_body = ""
            self.comments.append(_strip_round_metadata(raw_body))
            posted_pr = {
                "author": {"login": "coding-review-agent-loop"},
                "createdAt": f"2026-05-23T00:00:{len(self.pr_payload.get('comments', [])):02d}Z",
                "body": raw_body,
            }
            if self.authenticated_actor is not None:
                # Opt-in REST identity (#1258): the comment is attributable to the
                # actor and created now, so reconciliation windows apply.
                posted_pr["author"] = {"login": self.authenticated_actor[0]}
                posted_pr["_rest_author_id"] = self.authenticated_actor[1]
                posted_pr["createdAt"] = datetime.datetime.now(datetime.timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
            else:
                # The default PR actor (#1292): REST attributes the comment to it.
                posted_pr["_rest_author_id"] = 424242
            self.pr_payload.setdefault("comments", []).append(posted_pr)
            return CommandResult(cmd, cwd_path, "", "", 0)

        if cmd[:3] == ["gh", "issue", "comment"]:
            if "--body-file" in cmd:
                body_path = Path(cmd[cmd.index("--body-file") + 1])
                raw_body = body_path.read_text(encoding="utf-8")
            elif "--body" in cmd:
                raw_body = cmd[cmd.index("--body") + 1]
            else:
                raw_body = ""
            self.comments.append(_strip_round_metadata(raw_body))
            posted = {
                "author": {"login": "coding-review-agent-loop"},
                "createdAt": f"2026-05-23T00:00:{len(self.issue_comments):02d}Z",
                "body": raw_body,
            }
            if self.authenticated_actor is not None:
                # Like GitHub, the `gh issue view` projection shows only the
                # login; the immutable user ID is visible through REST alone.
                posted["author"] = {"login": self.authenticated_actor[0]}
                posted["_rest_author_id"] = self.authenticated_actor[1]
                # Created now, so reconciliation windows apply (#1258).
                posted["createdAt"] = datetime.datetime.now(datetime.timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                )
            self.issue_comments.append(posted)
            return CommandResult(cmd, cwd_path, "", "", 0)

        if cmd[:4] == ["gh", "api", "--method", "POST"] and cmd[4].endswith('/comments'):
            number = int(cmd[4].split('/')[-2])
            body = next(part[5:] for part in cmd if part.startswith('body='))
            login, actor_id = self.authenticated_actor or ('coding-review-agent-loop', 424242)
            comments = self.pr_payload.setdefault('comments', []) if number == self.pr_payload['number'] else self._issue_comments_for(number)
            posted = {'author': {'login': login}, '_rest_author_id': actor_id,
                      'createdAt': f"2026-05-23T00:00:{len(comments):02d}Z", 'body': body}
            if self.authenticated_actor is not None:
                posted['createdAt'] = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
            comments.append(posted)
            self._ensure_fixture_comment_ids(comments, number)
            return CommandResult(cmd, cwd_path, json_dumps({'id': posted['databaseId'], 'body': body,
                'user': {'login': login, 'id': actor_id}, 'created_at': posted['createdAt']}), '', 0)

        if cmd[:3] == ["gh", "api", "user"] and (
            self.authenticated_actor is not None or self.default_pr_actor
        ):
            login, actor_id = self.authenticated_actor or ("coding-review-agent-loop", 424242)
            return CommandResult(
                cmd, cwd_path, json_dumps({"login": login, "id": actor_id}), "", 0
            )

        if cmd[:3] == ["gh", "issue", "create"]:
            title = cmd[cmd.index("--title") + 1]
            if "--body-file" in cmd:
                body_path = Path(cmd[cmd.index("--body-file") + 1])
                body = body_path.read_text(encoding="utf-8")
            else:
                body = cmd[cmd.index("--body") + 1]
            self.issues.append({"title": title, "body": body})
            if self.issue_urls is None:
                issue_url = "https://github.com/OWNER/REPO/issues/99"
            else:
                issue_url = self.issue_urls.pop(0)
            return CommandResult(cmd, cwd_path, f"{issue_url or ''}\n", "", 0)

        if cmd[:3] == ["gh", "issue", "list"]:
            search = cmd[cmd.index("--search") + 1] if "--search" in cmd else ""
            self.search_issues_calls.append(search)
            payload = self.search_issues_payload
            if payload and isinstance(payload, list) and payload and isinstance(payload[0], list):
                results = payload.pop(0) if payload else []
            else:
                results = payload or []
            return CommandResult(cmd, cwd_path, json_dumps(results), "", 0)

        if cmd[:3] == ["gh", "pr", "list"]:
            self.open_prs_calls += 1
            for item in self.open_prs_payload:
                if not isinstance(item, dict):
                    continue
                body = str(item.get("body") or "")
                issue_match = re.search(
                    r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?)\s+#([1-9]\d*)",
                    body,
                    re.I,
                )
                if issue_match:
                    self._provenance_issue_number = int(issue_match.group(1))
                    break
            return CommandResult(cmd, cwd_path, json_dumps(self.open_prs_payload), "", 0)

        if (
            cmd[:3] == ["gh", "pr", "view"]
            and "--json" in cmd
            and cmd[cmd.index("--json") + 1] == "mergeable,mergeStateStatus,headRefOid,baseRefName"
        ):
            self.mergeability_calls += 1
            if self.mergeability_payloads:
                payload = self.mergeability_payloads.pop(0)
            else:
                payload = {
                    "mergeable": self.pr_payload.get("mergeable"),
                    "mergeStateStatus": self.pr_payload.get("mergeStateStatus"),
                    "headRefOid": self.pr_payload.get("headRefOid"),
                    "baseRefName": self.pr_payload.get("baseRefName"),
                }
            return CommandResult(cmd, cwd_path, json_dumps(payload), "", 0)

        if cmd[:3] == ["gh", "pr", "view"]:
            requested_pr = self._requested_number(cmd[3] if len(cmd) > 3 else None)
            if requested_pr in self.malformed_pr_view_numbers:
                return CommandResult(cmd, cwd_path, "not json at all", "", 0)
            payload = self._pr_payload_for(cmd[3] if len(cmd) > 3 else None)
            if "--json" in cmd and cmd[cmd.index("--json") + 1] == "isDraft":
                # Fixtures model a non-draft PR unless they set isDraft (#2237).
                return CommandResult(cmd, cwd_path, json_dumps({"isDraft": payload.get("isDraft", False)}), "", 0)
            # Legacy body-only fixtures now model real GraphQL/REST envelopes.
            # Tests of unavailable provenance override the REST response itself.
            self._ensure_fixture_comment_ids(payload.get("comments", []), payload.get("number"))
            if "--jq" in cmd and ".headRefOid" in cmd:
                return CommandResult(
                    cmd,
                    cwd_path,
                    f"{payload.get('headRefOid', '6367c48dd193d56ea7b0baad25b19455e529f5ee')}\n",
                    "",
                    0,
                )
            return CommandResult(cmd, cwd_path, json_dumps(payload), "", 0)

        if cmd[:3] == ["gh", "repo", "view"] and "defaultBranchRef" in cmd:
            stdout = (
                f"{self.repo_default_branch}\n"
                if self.repo_default_branch_returncode == 0 and self.repo_default_branch
                else ""
            )
            return CommandResult(
                cmd,
                cwd_path,
                stdout,
                "",
                self.repo_default_branch_returncode,
            )

        if cmd[:3] == ["gh", "issue", "view"]:
            number = self._requested_number(cmd[3] if len(cmd) > 3 else None)
            if number in self.malformed_issue_view_numbers:
                return CommandResult(cmd, cwd_path, "not json at all", "", 0)
            source = self._issue_payload_for(number)
            self._ensure_fixture_comment_ids(self._issue_comments_for(number), number)
            payload = {
                "number": source.get("number", 56),
                "title": source.get("title"),
                "body": source.get("body"),
                "url": source.get("url"),
                "author": source.get("author"),
                "createdAt": source.get("createdAt"),
                # `_rest_only` models an older comment the capped `gh issue
                # view` projection drops but the REST history still returns.
                "comments": [
                    comment
                    for comment in self._issue_comments_for(number)
                    if not comment.get("_rest_only")
                ],
            }
            return CommandResult(cmd, cwd_path, json_dumps(payload), "", 0)

        if cmd[:2] == ["gh", "api"]:
            endpoint = cmd[2]
            if re.fullmatch(r"repos/[^/]+/[^/]+/pulls/\d+", endpoint):
                payload = self.pr_payload
                data = {"state": "open" if payload.get("state") == "OPEN" else "closed",
                        "merged": payload.get("state") == "MERGED",
                        "head": {"repo": {"full_name": self.head_repository},
                                  "ref": payload.get("headRefName"), "sha": payload.get("headRefOid")},
                        "base": {"ref": payload.get("baseRefName"), "repo": {"full_name": "OWNER/REPO"}}}
                return CommandResult(cmd, cwd_path, json_dumps(data), "", 0)
            if "/git/ref/heads/" in endpoint:
                from urllib.parse import unquote
                ref = unquote(endpoint.split("/git/ref/heads/", 1)[1])
                data = {"ref": f"refs/heads/{ref}", "object": {"sha": self.branch_tip if self.branch_tip is not None else self.pr_payload.get("headRefOid")}}
                return CommandResult(cmd, cwd_path, json_dumps(data), "", 0)
            if "/compare/" in endpoint:
                head, tip = endpoint.split("/compare/", 1)[1].split("...")
                data = {"status": self.compare_status, "base_commit": {"sha": head},
                        "merge_base_commit": {"sha": tip if self.compare_status == "behind" else "d" * 40 if self.compare_status == "diverged" else head}}
                return CommandResult(cmd, cwd_path, json_dumps(data), "", 0)

        paginated_comments = (
            re.fullmatch(r"repos/[^/]+/[^/]+/issues/(\d+)/comments\?per_page=100", cmd[3])
            if cmd[:3] == ["gh", "api", "--paginate"] and len(cmd) == 4
            else None
        )
        if paginated_comments is not None and paginated_comments.group(1) == str(self.pr_payload.get("number", 77)):
            # Managed-CI continuity (#2054 tests) reads the PR's REST comment
            # history as one flat paginated array; serve the same REST shape.
            rows, page = [], 1
            while True:
                result = self._run_locked(["gh", "api", f"{cmd[3]}&page={page}"], cwd=cwd, check=check,
                                          input_text=input_text)
                if result.returncode != 0:
                    return result
                batch = json.loads(result.stdout or "[]")
                rows.extend(batch)
                if len(batch) < 100:
                    return CommandResult(cmd, cwd_path, json_dumps(rows), "", 0)
                page += 1

        rest_comments = (
            re.fullmatch(r"repos/[^/]+/[^/]+/issues/(\d+)/comments\?per_page=(\d+)&page=(\d+)(?:&since=[^&]+)?", cmd[2])
            if cmd[:2] == ["gh", "api"] and len(cmd) > 2
            else None
        )
        if rest_comments is not None and not self.serve_rest_issue_comments:
            # PR recovery admission (#1292) reads the PR's REST comment history by
            # default (unless a test explicitly disables REST with ``False``);
            # every other issue's REST history stays opt-in.
            if self.serve_rest_issue_comments is False or int(
                rest_comments.group(1)
            ) != self.pr_payload.get("number", 77):
                rest_comments = None
        if rest_comments is not None:
            number, per_page, page = (int(value) for value in rest_comments.groups())
            # A PR's conversation comments are issue comments on GitHub.  The
            # default issue's comments belong to that issue's own number, so a
            # PR with a different number serves its own thread (#1325).
            rest_source = (
                self.pr_payload.get("comments", [])
                if number == self.pr_payload.get("number")
                and number not in self.issue_comments_by_number
                and (
                    not self.issue_comments
                    or self.issue_payload.get("number") != number
                )
                else self._issue_comments_for(number)
            )
            self._ensure_fixture_comment_ids(rest_source, number)
            rest_page = [
                {
                    "id": comment.get("id", comment.get("databaseId", 10_000 + index)),
                    "html_url": f"https://github.com/OWNER/REPO/issues/{number}#issuecomment-{10_000 + index}",
                    "user": (
                        {**(comment.get("author") or {}), "id": comment["_rest_author_id"]}
                        if "_rest_author_id" in comment
                        else {**(comment.get("author") or {"login": "bot"}),
                              "id": (comment.get("author") or {}).get("id", (self.authenticated_actor or ("coding-review-agent-loop", 424242))[1]
                                     if (comment.get("author") or {}).get("login", "bot") == (self.authenticated_actor or ("coding-review-agent-loop", 424242))[0]
                                     else 987654)}
                    ),
                    "created_at": comment.get("createdAt") or "2026-01-01T00:00:00Z",
                    "body": comment.get("body"),
                }
                for index, comment in enumerate(rest_source, start=1)
            ][(page - 1) * per_page:page * per_page]
            return CommandResult(cmd, cwd_path, json_dumps(rest_page), "", 0)

        if cmd[:2] == ["gh", "api"] and "/issues/" in cmd[2]:
            match = re.search(r"/issues/(\d+)", cmd[2])
            number = int(match.group(1)) if match else None
            return CommandResult(
                cmd, cwd_path, json_dumps(self._issue_payload_for(number)), "", 0
            )

        if cmd[:3] == ["gh", "api", "graphql"] and any(
            "SignedInputEditHistory" in part for part in cmd[3:]
        ):
            # PR comment edit history (#2054).  A comment may set
            # ``_edit_history`` to a node override, or ``None`` for an
            # unreadable history; the default is a never-edited comment.
            self.edit_history_calls = getattr(self, "edit_history_calls", 0) + 1
            number = self.pr_payload.get("number", 77)
            comments = self.pr_payload.get("comments", [])
            self._ensure_fixture_comment_ids(comments, number)
            nodes = []
            for comment in comments:
                node = {"databaseId": comment.get("id", comment.get("databaseId")),
                        "lastEditedAt": None, "includesCreatedEdit": False,
                        "userContentEdits": {"totalCount": 0, "nodes": []}}
                if "_edit_history" in comment:
                    override = comment["_edit_history"]
                    node = {"databaseId": node["databaseId"]} if override is None else {**node, **override}
                nodes.append(node)
            payload = {"data": {"repository": {"pullRequest": {"comments": {
                "pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": nodes}}}}}
            return CommandResult(cmd, cwd_path, json_dumps(payload), "", 0)

        if cmd[:3] == ["gh", "api", "graphql"]:
            self.pr_commit_calls += 1
            if self.pr_commit_query_failures:
                failure = self.pr_commit_query_failures.pop(0)
                return CommandResult(cmd, cwd_path, "", str(failure), 1)
            if self.pr_commit_pages:
                payload = self.pr_commit_pages.pop(0)
            else:
                head_sha = self.pr_payload.get("headRefOid") or "6367c48dd193d56ea7b0baad25b19455e529f5ee"
                issue_number = self._provenance_issue_number
                payload = {
                    "data": {
                        "repository": {
                            "pullRequest": {
                                "headRefOid": head_sha,
                                "commits": {
                                    "totalCount": 1,
                                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                                    "nodes": [
                                        {
                                            "commit": {
                                                "oid": "commit-1",
                                                "message": (
                                                    "Implement issue.\n\n"
                                                    "Agent-Issue-Provenance: v1 "
                                                    f"repo=owner/repo issue={issue_number} flow=direct"
                                                ),
                                            }
                                        }
                                    ],
                                },
                            }
                        }
                    }
                }
            if isinstance(payload, list):
                head_sha = self.pr_payload.get("headRefOid") or "6367c48dd193d56ea7b0baad25b19455e529f5ee"
                payload = {
                    "data": {
                        "repository": {
                            "pullRequest": {
                                "headRefOid": head_sha,
                                "commits": {
                                    "totalCount": len(payload),
                                    "pageInfo": {"hasNextPage": False, "endCursor": None},
                                    "nodes": payload,
                                },
                            }
                        }
                    }
                }
            return CommandResult(cmd, cwd_path, json_dumps(payload), "", 0)

        if cmd[:2] == ["gh", "api"] and cmd[2].endswith("/check-runs"):
            if "--jq" in cmd:
                return CommandResult(cmd, cwd_path, "success\n", "", 0)
            stdout = (
                json_dumps(self.pr_check_runs_payload) if self.pr_check_runs_returncode == 0 else ""
            )
            return CommandResult(
                cmd,
                cwd_path,
                stdout,
                self.pr_check_runs_stderr,
                self.pr_check_runs_returncode,
            )

        if cmd[:2] == ["gh", "api"] and cmd[2].endswith("/status"):
            stdout = json_dumps(self.pr_status_payload) if self.pr_status_returncode == 0 else ""
            return CommandResult(
                cmd,
                cwd_path,
                stdout,
                self.pr_status_stderr,
                self.pr_status_returncode,
            )

        if cmd[:2] == ["gh", "api"] and any(
            "/statuses?per_page=100" in part for part in cmd[2:]
        ):
            payload = self.pr_status_payload
            pages = payload.get("pages") if isinstance(payload, dict) else None
            stdout = (
                "\n".join(json_dumps(page) for page in pages)
                if isinstance(pages, list)
                else json_dumps(payload.get("statuses", []))
            )
            return CommandResult(cmd, cwd_path, stdout, self.pr_status_stderr, self.pr_status_returncode)

        if cmd[:2] == ["gh", "api"] and "/protection/required_status_checks" in cmd[2]:
            stdout = (
                json_dumps(self.pr_branch_protection_payload)
                if self.pr_branch_protection_returncode == 0
                else ""
            )
            return CommandResult(
                cmd,
                cwd_path,
                stdout,
                self.pr_branch_protection_stderr,
                self.pr_branch_protection_returncode,
            )

        if cmd[:2] == ["gh", "api"] and cmd[2].endswith("/protection/enforce_admins"):
            return CommandResult(cmd, cwd_path, json_dumps(self.pr_enforce_admins_payload), "", 0)

        if cmd[:2] == ["gh", "api"] and "/rules/branches/" in cmd[2]:
            return CommandResult(
                cmd,
                cwd_path,
                json_dumps(self.pr_effective_rules_payload)
                if self.pr_effective_rules_returncode == 0
                else "",
                self.pr_effective_rules_stderr,
                self.pr_effective_rules_returncode,
            )

        if cmd[:2] == ["gh", "api"] and "/rulesets/" in cmd[2]:
            ruleset_id = cmd[2].rsplit("/", 1)[-1]
            payload = self.pr_rulesets_payload.get(ruleset_id, self.pr_rulesets_payload.get(int(ruleset_id), {}))
            return CommandResult(cmd, cwd_path, json_dumps(payload), "", 0)

        if cmd[:2] == ["gh", "api"] and cmd[2] == "repos/OWNER/REPO":
            return CommandResult(cmd, cwd_path, json_dumps(self.repo_payload), "", 0)

        if cmd[:1] == ["sleep"]:
            return CommandResult(cmd, cwd_path, "", "", 0)

        if cmd[:3] == ["git", "rev-parse", "--is-inside-work-tree"]:
            if self.git_inside:
                return CommandResult(cmd, cwd_path, "true\n", "", 0)
            return CommandResult(cmd, cwd_path, "false\n", "", 1)

        if cmd[:3] == ["git", "rev-parse", "HEAD"]:
            self.git_probe_calls.append(tuple(cmd))
            if self.git_probe_exceptions:
                raise self.git_probe_exceptions.pop(0)
            if self.git_probe_results:
                scripted = self.git_probe_results.pop(0)
                result = self._scripted_text_result(cmd, cwd_path, scripted)
                if result is not None:
                    if result.returncode == 0:
                        self._adopt_scripted_text(cwd_path, head=result.stdout.strip())
                    return result
            return CommandResult(cmd, cwd_path, f"{self._checkout_state(cwd_path)[0]}\n", "", 0)

        if cmd[:4] == ["git", "rev-parse", "--abbrev-ref", "HEAD"]:
            return CommandResult(
                cmd, cwd_path, f"{self._checkout_branch.get(cwd_path, 'main')}\n", "", 0
            )
        if cmd[:2] == ["git", "switch"] and len(cmd) > 2:
            # `switch X`, `switch -c X [start]`, `switch -C X [start]`: the branch
            # is X, never the start point.
            flags = {"-c", "-C", "--create", "--force-create"}
            targets = [
                cmd[index + 1] for index, token in enumerate(cmd) if token in flags and index + 1 < len(cmd)
            ]
            positional = [token for token in cmd[2:] if not token.startswith("-")]
            branch = targets[0] if targets else (positional[0] if positional else None)
            if branch:
                self._checkout_branch[cwd_path] = branch
        if cmd[:3] == ["git", "checkout", "--detach"]:
            self._checkout_branch[cwd_path] = "HEAD"
            if len(cmd) > 3:
                target = cmd[3]
                self._move_head(
                    self.pr_payload.get("headRefOid", self.git_head)
                    if target.startswith("refs/remotes/origin/pr/") else target,
                    cwd=cwd_path,
                )
            return CommandResult(cmd, cwd_path, "", "", 0)

        if cmd[:2] == ["git", "ls-files"]:
            return CommandResult(cmd, cwd_path, "\n".join(self.tracked_files) + "\n", "", 0)

        if cmd == ["git", "diff", "HEAD", "--binary"]:
            stdout = self._current_git_diff() if self.diff_returncode == 0 else ""
            return CommandResult(cmd, cwd_path, stdout, self.diff_stderr, self.diff_returncode)

        if cmd == ["git", "diff", "--stat", "HEAD"]:
            stdout = self._current_git_diff_stat() if self.diff_returncode == 0 else ""
            return CommandResult(cmd, cwd_path, stdout, self.diff_stderr, self.diff_returncode)

        if cmd == ["git", "diff", "--check"]:
            return CommandResult(
                cmd,
                cwd_path,
                self._current_git_diff_check(),
                self._current_git_diff_check_stderr(),
                self._current_git_diff_check_returncode(),
            )

        if cmd[:3] == ["git", "diff", "--name-only"]:
            stdout = "\n".join(self.changed_files) + "\n" if self.diff_returncode == 0 else ""
            return CommandResult(cmd, cwd_path, stdout, self.diff_stderr, self.diff_returncode)

        if cmd[:4] == ["git", "remote", "get-url", "origin"]:
            return CommandResult(cmd, cwd_path, f"{self.git_remote}\n", "", 0)

        if cmd[:4] == ["git", "config", "--local", "--no-includes"] and cmd[-1] == "remote.origin.url":
            return CommandResult(cmd, cwd_path, f"{self.git_remote}\n", "", 0)

        if cmd[:3] == ["git", "status", "--porcelain"]:
            self.git_probe_calls.append(tuple(cmd))
            if self.git_probe_exceptions:
                raise self.git_probe_exceptions.pop(0)
            if self.git_probe_results:
                scripted = self.git_probe_results.pop(0)
                result = self._scripted_text_result(cmd, cwd_path, scripted)
                if result is not None:
                    if result.returncode == 0:
                        self._adopt_scripted_text(cwd_path, status=result.stdout)
                    return result
            return CommandResult(cmd, cwd_path, self._checkout_state(cwd_path)[1], "", 0)

        if cmd[:3] == ["git", "status", "--short"]:
            return CommandResult(cmd, cwd_path, self._checkout_state(cwd_path)[1], "", 0)

        if cmd[:3] == ["gh", "repo", "clone"]:
            Path(cmd[4]).mkdir(parents=True, exist_ok=True)
            return CommandResult(cmd, cwd_path, "", "", 0)

        return CommandResult(cmd, cwd_path, "", "", 0)


def json_dumps(value):
    import json

    return json.dumps(value) + "\n"


def command_index(commands, prefix, *, start=0):
    for index in range(start, len(commands)):
        cmd = commands[index][0]
        if cmd[: len(prefix)] == prefix:
            return index
    raise AssertionError(f"Command with prefix {prefix!r} not found.")


def read_usage_summary(log_dir: Path) -> dict:
    summary_paths = list(log_dir.glob("*-usage-summary.json"))
    assert len(summary_paths) == 1
    return json.loads(summary_paths[0].read_text(encoding="utf-8"))


def prior_item_dispositions(*lines: str) -> str:
    if not lines:
        return ""
    return "\n\n### Prior unresolved item dispositions\n" + "\n".join(f"- {line}" for line in lines)


def blocking_issues(*lines: str) -> str:
    if not lines:
        return ""
    return "\n\n### Blocking issues\n" + "\n".join(f"- {line}" for line in lines)


def prior_plan_item_dispositions(*lines: str) -> str:
    if not lines:
        return ""
    return "\n\n### Prior unresolved plan item dispositions\n" + "\n".join(
        f"- {line}" for line in lines
    )


def structured_pr_review(
    *,
    state: str = "approved",
    summary: str = "Review complete.",
    blocking_items: list[str] | None = None,
    same_pr_followups: list[str] | None = None,
    future_followups: list[str] | None = None,
    prior_item_dispositions: list[dict[str, str]] | None = None,
    reviewer: str = "OpenAI Codex",
    human_requirements_resolved: bool = False,
) -> str:
    return (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": state,
                "summary": summary,
                "blocking_items": blocking_items or [],
                "same_pr_followups": same_pr_followups or [],
                "future_followups": future_followups or [],
                "prior_item_dispositions": prior_item_dispositions or [],
            }
        )
        + ("\n<!-- HUMAN_REQUIREMENTS_RESOLVED -->" if human_requirements_resolved else "")
        + f"\n<!-- AGENT_STATE: {state} -->\n-- {reviewer}"
    )


def malformed_pr_review_source(**kwargs) -> str:
    """A PR review with real substance in a schema-invalid envelope.

    Repair recovers a malformed envelope; it may never invent review content,
    so a repair fixture must carry the reviewer's own findings and verdict.
    """
    rendered = structured_pr_review(**kwargs)
    split = rendered.index("}\n") + 1
    payload = json.loads(rendered[:split])
    payload.pop("schema_version", None)
    return json.dumps(payload) + rendered[split:]


def malformed_plan_review_source(**kwargs) -> str:
    """A plan review with real substance in a schema-invalid envelope."""
    rendered = structured_plan_review(**kwargs)
    split = rendered.index("}\n") + 1
    payload = json.loads(rendered[:split])
    payload.pop("schema_version", None)
    return json.dumps(payload) + rendered[split:]


def structured_plan_review(
    *,
    state: str = "approved",
    summary: str = "Plan review complete.",
    blocking_plan_issues: list[str] | None = None,
    same_plan_followups: list[str] | None = None,
    future_followups: list[str] | None = None,
    prior_plan_item_dispositions: list[dict[str, str]] | None = None,
    reviewer: str = "OpenAI Codex",
    human_requirements_resolved: bool = False,
    human_requirement_dispositions: list[dict[str, str]] | None = None,
) -> str:
    return (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plan_review",
                "state": state,
                "summary": summary,
                "blocking_plan_issues": blocking_plan_issues or [],
                "same_plan_followups": same_plan_followups or [],
                "future_followups": future_followups or [],
                "prior_plan_item_dispositions": prior_plan_item_dispositions or [],
                "human_requirement_dispositions": human_requirement_dispositions or [],
            }
        )
        + ("\n<!-- HUMAN_REQUIREMENTS_RESOLVED -->" if human_requirements_resolved else "")
        + f"\n<!-- AGENT_PLAN_STATE: {state} -->\n-- {reviewer}"
    )


def structured_plan_revision(
    *,
    summary: str = "Revised the plan.",
    prior_plan_item_dispositions: list[dict[str, str]] | None = None,
    plan_steps: list[str] | None = None,
    reviewer: str = "Anthropic Claude",
    human_requirements: str = "",
    human_requirement_dispositions: list[dict[str, str]] | None = None,
    deferred_stages: list[dict[str, str]] | None = None,
    child_stages: list[dict[str, str]] | None = None,
    external_dependencies: list[dict[str, str]] | None = None,
    deferred_work: list[dict[str, str]] | None = None,
    plan_actions: list[dict[str, str]] | None = None,
) -> str:
    payload = {
        "schema_version": 1,
        "kind": "plan_revision",
        "state": "blocking",
        "summary": summary,
        "prior_plan_item_dispositions": prior_plan_item_dispositions or [],
        "plan_steps": plan_steps or ["Update the plan.", "Run the relevant tests."],
        "human_requirement_dispositions": human_requirement_dispositions or (
            [{"requirement_id": "Requirement 1", "disposition": "addressed", "evidence": "The plan covers the signed requirement."}]
            if human_requirements else []
        ),
        "architecture_impact": dict(_DEFAULT_ARCHITECTURE_IMPACT),
    }
    if deferred_stages is not None:
        payload["deferred_stages"] = deferred_stages
    if child_stages is not None:
        payload["child_stages"] = child_stages
    for name, value in (
        ("external_dependencies", external_dependencies),
        ("deferred_work", deferred_work),
        ("plan_actions", plan_actions),
    ):
        if value is not None:
            payload[name] = value
    return (
        json.dumps(payload)
        + human_requirements
        + "\n<!-- AGENT_PLAN_STATE: blocking -->\n"
        + f"-- {reviewer}"
    )


def structured_plan_state(
    *,
    state: str = "blocking",
    summary: str = "Implementation plan.",
    plan_steps: list[str] | None = None,
    reviewer: str = "Anthropic Claude",
    deferred_stages: list[dict[str, str]] | None = None,
    child_stages: list[dict[str, str]] | None = None,
    external_dependencies: list[dict[str, str]] | None = None,
    deferred_work: list[dict[str, str]] | None = None,
    plan_actions: list[dict[str, str]] | None = None,
    human_requirement_dispositions: list[dict[str, str]] | None = None,
) -> str:
    payload = {
        "schema_version": 1,
        "kind": "plan_state",
        "state": state,
        "summary": summary,
        "plan_steps": plan_steps or ["Update the code.", "Run the relevant tests."],
        "human_requirement_dispositions": human_requirement_dispositions or [],
        "architecture_impact": dict(_DEFAULT_ARCHITECTURE_IMPACT),
    }
    if deferred_stages is not None:
        payload["deferred_stages"] = deferred_stages
    if child_stages is not None:
        payload["child_stages"] = child_stages
    for name, value in (
        ("external_dependencies", external_dependencies),
        ("deferred_work", deferred_work),
        ("plan_actions", plan_actions),
    ):
        if value is not None:
            payload[name] = value
    return (
        json.dumps(payload)
        + f"\n<!-- AGENT_PLAN_STATE: {state} -->\n"
        + f"-- {reviewer}"
    )


def structured_v1_plan_state(
    *,
    reviewer: str = "Anthropic Claude",
    legacy_child_stages: list[dict[str, str]] | None = None,
) -> str:
    """Return the smallest fresh generation-1 plan fixture for integration tests."""
    payload = {
        "schema_version": 1,
        "kind": "plan_state",
        "state": "blocking",
        "summary": "Fresh execution strategy plan.",
        "plan_steps": ["Implement the reviewed scope."],
        "execution_strategy_contract_version": 1,
        "risk_test_matrix_contract_version": 1,
        "risk_test_matrix": {
            "applicability": "not-applicable",
            "rows": [],
            "important_exclusions": [],
            "not_applicable_rationale": "The fixture has no multi-mode or state-transition surface.",
        },
        "risk_test_matrix_changes": [],
        "execution_recommendation": {
            "strategy": "one-shot",
            "rationale": "The reviewed scope is one coherent delivery.",
            "staging_feasibility": "inseparable",
            "scope_items": [{
                "scope_item_id": "scope-1",
                "requirement": "Implement the reviewed scope.",
                "acceptance_criteria": ["The reviewed scope is complete."],
            }],
            "coupling_constraints": [],
            "one_shot_delivery": {
                "deliverables": ["The reviewed implementation."],
                "acceptance_criteria": ["The reviewed scope is complete."],
                "covered_scope_item_ids": ["scope-1"],
            },
            "child_stages": [],
            "retained_parent_work": {
                "status": "none", "deliverables": [], "acceptance_criteria": [],
                "covered_scope_item_ids": [],
            },
            "final_integration_work": {
                "status": "none", "deliverables": [], "acceptance_criteria": [],
                "covered_scope_item_ids": [],
            },
            "caveats": [],
        },
        "human_requirement_dispositions": [],
        "architecture_impact": dict(_DEFAULT_ARCHITECTURE_IMPACT),
    }
    if legacy_child_stages is not None:
        payload["child_stages"] = legacy_child_stages
    return json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- " + reviewer


_DEFAULT_ARCHITECTURE_IMPACT = {
    "status": "unchanged",
    "rationale": "No architectural contract changed.",
    "affected_components": [],
    "dependencies": [],
    "execution_data_flows": [],
    "persistence": [],
    "public_contracts": [],
    "security_boundaries": [],
    "canonical_document_action": "no-change",
    "canonical_document_path": None,
    "canonical_document_rationale": "",
}


def structured_coder_followup(
    *,
    state: str = "blocking",
    summary: str = "Updated the PR.",
    addressed_items: list[str] | None = None,
    remaining_items: list[str] | None = None,
    addressed_item_notes: dict[str, str] | None = None,
    remaining_item_notes: dict[str, str] | None = None,
    human_requirement_ids: list[str] | None = None,
    human_requirement_dispositions: list[dict[str, str]] | None = None,
    checked_discussion_directly: bool = False,
    tests_run: list[str] | None = None,
    disputed_items: list[str] | None = None,
    dispute_evidence: dict[str, str] | None = None,
    reviewer: str = "Anthropic Claude",
) -> str:
    payload: dict = {
        "schema_version": 1,
        "kind": "coder_followup",
        "state": state,
        "summary": summary,
        "addressed_items": addressed_items or [],
        "remaining_items": remaining_items or [],
        "addressed_item_notes": addressed_item_notes or {},
        "remaining_item_notes": remaining_item_notes or {},
        "human_requirements": {
            "addressed_ids": human_requirement_ids or [],
            "checked_discussion_directly": checked_discussion_directly,
        },
        "human_requirement_dispositions": (
            human_requirement_dispositions
            if human_requirement_dispositions is not None
            else [
                {
                    "requirement_id": requirement_id,
                    "disposition": "addressed",
                    "evidence": "The follow-up addresses the surfaced requirement.",
                }
                for requirement_id in (human_requirement_ids or [])
            ]
        ),
        "architecture_impact": dict(_DEFAULT_ARCHITECTURE_IMPACT),
    }
    if tests_run is not None:
        payload["tests_run"] = tests_run
    if disputed_items is not None:
        payload["disputed_items"] = disputed_items
    if dispute_evidence is not None:
        payload["dispute_evidence"] = dispute_evidence
    return json.dumps(payload) + f"\n<!-- AGENT_STATE: {state} -->\n-- {reviewer}"


def structured_issue_implementation(
    *,
    state: str = "blocking",
    summary: str = "Implemented the requested change.",
    pr_number: int | None = 77,
    human_requirement_ids: list[str] | None = None,
    human_requirement_dispositions: list[dict[str, str]] | None = None,
    checked_discussion_directly: bool = False,
    tests_run: list[str] | None = None,
    test_observations: list[dict[str, str]] | None = None,
    reviewer: str = "Anthropic Claude",
) -> str:
    ids = human_requirement_ids or []
    payload: dict = {
        "schema_version": 1,
        "kind": "issue_implementation",
        "state": state,
        "summary": summary,
        "pr_number": pr_number,
        "human_requirements": {
            "addressed_ids": ids,
            "checked_discussion_directly": checked_discussion_directly,
        },
        "human_requirement_dispositions": (
            human_requirement_dispositions
            if human_requirement_dispositions is not None
            else [
                {
                    "requirement_id": requirement_id,
                    "disposition": "addressed",
                    "evidence": "The implementation covers the surfaced requirement.",
                }
                for requirement_id in ids
            ]
        ),
        "architecture_impact": dict(_DEFAULT_ARCHITECTURE_IMPACT),
    }
    if tests_run is not None:
        payload["tests_run"] = tests_run
    if test_observations is not None:
        payload["test_observations"] = test_observations
    return json.dumps(payload) + f"\n<!-- AGENT_STATE: {state} -->\n-- {reviewer}"


def make_config(tmp_path, *, create_dirs=True, **overrides):
    config = {
        "repo": "OWNER/REPO",
        "claude_dir": tmp_path / "claude",
        "codex_dir": tmp_path / "codex",
        "gemini_dir": tmp_path / "gemini",
        # Never the cwd-relative default: parallel workers would share one
        # ./antigravity checkout and its GEMINI lock.
        "antigravity_dir": tmp_path / "antigravity",
        "coder": "claude",
        "reviewer": "codex",
        "base": "main",
        "max_rounds": 5,
        "auto_merge": False,
        "dry_run": False,
        "allow_shared_dir": False,
        "claude_cmd": "claude",
        "codex_cmd": "codex",
        "gemini_cmd": "gemini",
        "gh_cmd": "gh",
        "claude_args": (),
        "codex_args": (),
        "gemini_args": (),
        "test_command": None,
        "pre_review_tests": True,
        "ci_timeout_seconds": 2400,
        "ci_poll_interval_seconds": 30,
        "quiet": True,
        "log_dir": tmp_path / "logs",
        "progress_interval_seconds": 30,
        "agent_max_retries": 2,
        "agent_retry_backoff_seconds": (1, 1),
        "agent_memory": True,
        "refresh_agent_memory": False,
        "agent_memory_dir": tmp_path / "agent-cache" / "memory",
        "refresh_test_profile": False,
        # These fixtures exercise historical unversioned plans.  Production
        # CLI configurations retain the generation-1 default.
        "execution_strategy_contract_required": False,
        # Existing PR-loop fixtures exercise the blocking exact-head evidence
        # freeze; production defaults to advisory (#2063), which its own tests
        # select explicitly.
        "pr_human_evidence": "freeze",
    }
    config.update(overrides)
    if create_dirs:
        config["claude_dir"].mkdir(parents=True, exist_ok=True)
        config["codex_dir"].mkdir(parents=True, exist_ok=True)
        config["gemini_dir"].mkdir(parents=True, exist_ok=True)
        config["antigravity_dir"].mkdir(parents=True, exist_ok=True)
    return AgentLoopConfig(**config)


def plan_decomposition_json(*phases):
    if not phases:
        phases = (
            {
                "title": "Internal schema utilities",
                "scope": "Add internal helpers only.",
                "non_goals": "No live orchestrator behavior changes.",
                "dependency_notes": "First phase; no dependencies.",
                "rollout_risk": "low - internal only.",
                "validation": "Run parser and orchestrator tests before the next phase.",
                "parent_context": "Approved plan slice: add helpers and tests while preserving existing behavior.",
                "automation": "agent-pr",
                "depends_on": [],
            },
        )
    return json.dumps(
        {
            "schema_version": 1,
            "kind": "plan_decomposition",
            "architecture_impact": dict(_DEFAULT_ARCHITECTURE_IMPACT),
            "phases": list(phases),
        }
    )


# --- Patching a name on every module that owns it (#1186) --------------------

def _require_owning_modules(modules, name):
    """Return ``modules`` as a tuple after checking each one binds ``name``.

    A typo or a stale owner fails loudly instead of creating a new attribute
    that no production code reads.
    """
    modules = tuple(modules)
    if not modules:
        raise ValueError(f"no owning modules given for {name!r}")
    strays = [module.__name__ for module in modules if name not in vars(module)]
    if strays:
        raise AttributeError(f"{', '.join(strays)} does not bind {name!r}")
    return modules


def patch_attr_in(monkeypatch, modules, name, value):
    """Set ``name`` to ``value`` on each listed owning module for this test."""
    for module in _require_owning_modules(modules, name):
        monkeypatch.setattr(module, name, value)


def patch_object_in(modules, name, *args, **kwargs):
    """``patch.object`` one replacement onto each listed owning module.

    The first module gets ``patch.object(module, name, *args, **kwargs)``; every
    other module receives that same replacement object, which the context
    manager yields.  Each module is restored on exit.
    """
    import contextlib
    from unittest import mock

    modules = _require_owning_modules(modules, name)

    @contextlib.contextmanager
    def patched():
        with contextlib.ExitStack() as stack:
            replacement = stack.enter_context(mock.patch.object(modules[0], name, *args, **kwargs))
            for module in modules[1:]:
                stack.enter_context(mock.patch.object(module, name, replacement))
            yield replacement

    return patched()


_CAPACITY = "Selected model is at capacity. Please try a different model."


AGY_SILENT_WARNING = "warning: run ended with no output and no recorded error"
AGY_LOG_429_LINE = (
    "E1022 02:03:52.215232 12345 executor.go:88] agent executor error: generating and "
    "executing: RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota)."
)
AGY_LOG_STARTUP_LINES = (
    "E1022 02:03:50.100000 12345 auth.go:12] error getting token source: "
    "You are not logged into Antigravity.\n"
    "W1022 02:03:50.200000 12345 credits.go:40] failed to refresh G1 credits\n"
    "I1022 02:03:50.300000 12345 auth.go:90] applyAuthResult: ok authMethod=consumer\n"
)


def agy_log_name(wall_time: float) -> str:
    """agy's local-time CLI log name for a wall-clock instant."""
    return datetime.datetime.fromtimestamp(wall_time).strftime("cli-%Y%m%d_%H%M%S.log")


class AgyLogRunner(FakeRunner):
    """FakeRunner whose agy calls carry a spawn observation and may write an agy log.

    ``agy_logs`` holds one entry per agy invocation: the log text to write, or
    None for an attempt that writes no log.  ``spawn_wall_time`` pins the
    reported spawn instant (default: the real call time).
    """

    def __init__(self, *args, log_dir, agy_logs=(), spawn_wall_time=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.agy_log_dir = Path(log_dir)
        self.agy_logs = list(agy_logs)
        self.agy_spawn_wall_time = spawn_wall_time
        self.written_agy_logs: list[Path] = []
        self.agy_homes: list[str | None] = []

    def run_with_log(self, args, **kwargs):
        from dataclasses import replace as dc_replace
        import time as time_module
        from coding_review_agent_loop.runner import ExecutableIdentity, ExecutionObservation

        spawn = self.agy_spawn_wall_time or time_module.time()
        result = super().run_with_log(args, **kwargs)
        if list(args[:1]) != ["agy"] or "models" in args:
            return result
        content = self.agy_logs.pop(0) if self.agy_logs else None
        env = kwargs.get("env") or {}
        # Real agy logs under its HOME: a per-run turn's private HOME (#2220)
        # gets the log, otherwise the (patched) shared log directory.
        self.agy_homes.append(env.get("HOME"))
        log_dir = (
            Path(env["HOME"]) / ".gemini" / "antigravity-cli" / "log"
            if env.get("HOME") else self.agy_log_dir
        )
        if content is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            # A distinct start-up stamp per attempt, as separate agy runs have.
            offset = 0
            while (path := log_dir / agy_log_name(spawn + offset)).exists():
                offset += 1
            path.write_text(content, encoding="utf-8")
            os.utime(path, (spawn + 0.5, spawn + 0.5))
            self.written_agy_logs.append(path)
        identity = ExecutableIdentity(None, None, None, None)
        observation = ExecutionObservation(
            spawn_wall_time=spawn,
            spawn_monotonic=0.0,
            exit_monotonic=1.0,
            elapsed_seconds=1.0,
            before=identity,
            after=identity,
            interrupted=False,
        )
        return dc_replace(result, observation=observation)


__all__ = [name for name in globals() if not name.startswith("__")]


# --- Staged (implement-by-phase) parent fixtures (#918) --------------------

def staged_legacy_plan_records(*, stage_count=3, automations=None):
    """A legacy (non-v1) implement-by-phase topology with `stage_count` children."""
    plan = structured_plan_state(summary="Deliver the staged contracts.")
    automations = automations or ("agent-pr",) * stage_count
    created = tuple(
        CreatedPhaseIssue(
            phase=RecordedPhase(title=f"Stage {index}", automation=automations[index - 1]),
            issue_url=f"https://github.com/OWNER/REPO/issues/{98 + index}",
            issue_number=98 + index,
        )
        for index in range(1, stage_count + 1)
    )
    summary = format_decomposition_parent_summary(
        parent_issue=56,
        mode="implement-by-phase",
        plan_hash=approved_plan_hash(plan),
        created=created,
    )
    return plan, created, summary


def staged_v1_recorded_plan_records(*, stage_count=2, automations=None):
    """A recorded `approved-plan-v1` summary consumed on the legacy path.

    The summary records stage ids and parent obligations (which only the v1
    source serializes), while the run itself carries no live v1 recommendation,
    so the dispatcher takes the legacy branch over recorded identities.
    """
    plan = structured_plan_state(summary="Deliver the recorded staged contracts.")
    automations = automations or ("agent-pr",) * stage_count
    created = tuple(
        CreatedPhaseIssue(
            phase=PlanPhase(
                title=f"Stage {index}",
                scope="Deliver the contract.",
                non_goals="None.",
                dependency_notes="None.",
                rollout_risk="low",
                validation="Tests pass.",
                parent_context="Parent context.",
                automation=automations[index - 1],
                stage_id=f"recorded-stage-{index}",
                position=index,
                deliverables=("A deliverable.",),
                non_goals_items=("No unrelated change.",),
                acceptance_criteria=("It passes.",),
                compatibility_constraints=("Preserve callers.",),
                covered_scope_item_ids=(f"scope-{index}",),
                execution_disposition="direct-implementation",
                disposition_rationale="Reviewed route.",
            ),
            issue_url=f"https://github.com/OWNER/REPO/issues/{98 + index}",
            issue_number=98 + index,
        )
        for index in range(1, stage_count + 1)
    )
    plan_hash = approved_plan_hash(plan)
    summary = format_decomposition_parent_summary(
        parent_issue=56,
        mode="implement-by-phase",
        plan_hash=plan_hash,
        created=created,
        topology_source="approved-plan-v1",
        retained_parent_scope=RetainedParentScope(
            plan_subject="recorded-subject",
            plan_hash=plan_hash,
            excerpt="Keep the rollout note on the parent.",
            status="required",
            deliverables=("The recorded rollout note.",),
            acceptance_criteria=("The recorded rollout note is published.",),
        ),
        final_integration_work=ExecutionAllocation(
            status="required",
            deliverables=("Wire the recorded stages together.",),
            acceptance_criteria=("The recorded end-to-end behavior passes.",),
            covered_scope_item_ids=("scope-final",),
        ),
        strategy="staged",
        execution_strategy_contract_version=1,
        recommendation_digest="d" * 64,
        plan_subject="recorded-subject",
    )
    return plan, created, summary


def approved_plan_comments(plan):
    return [
        {
            "author": {"login": "bot"},
            "createdAt": "2026-09-20T00:00:00Z",
            "body": _attach_round_metadata(
                plan,
                PostedRoundMetadata(
                    flow="plan", role="coder", agent="Claude", round_number=1,
                    subject=_plan_subject(plan),
                ),
            ),
        },
        {
            "author": {"login": "bot"},
            "createdAt": "2026-09-20T00:00:01Z",
            "body": _attach_round_metadata(
                "Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex",
                PostedRoundMetadata(
                    flow="plan", role="reviewer", agent="Codex", round_number=1,
                    subject=_plan_subject(plan), state="approved",
                ),
            ),
        },
    ]


def phase_handoff_comment(plan, created, phase_index):
    return {
        "author": {"login": "bot"},
        "createdAt": f"2026-09-20T00:01:0{phase_index}Z",
        "body": format_phase_implementation_handoff_comment(
            parent_issue=56,
            mode="implement-by-phase",
            plan_hash=approved_plan_hash(plan),
            phase_index=phase_index,
            created=created[phase_index - 1],
        ),
    }


def child_pr_handoff_comment(issue_number, pr_number):
    return {
        "author": {"login": "bot"},
        "createdAt": "2026-09-20T00:02:00Z",
        "body": format_issue_pr_handoff_comment(
            issue_number=issue_number,
            pr_number=pr_number,
            pr_url=f"https://github.com/OWNER/REPO/pull/{pr_number}",
            pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            flow="issue-implementation",
            plan_hash=None,
        ),
    }


def pr_payload_for_state(pr_number, state):
    return {
        "number": pr_number,
        "state": state,
        "url": f"https://github.com/OWNER/REPO/pull/{pr_number}",
        "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
        "comments": [],
        "reviews": [],
    }




def long_plan_revision_pair(*, seed: int = 1516, changed_lines: int = 60) -> tuple[str, str]:
    """A #1590-shaped canonical plan pair (#1516): long lines, one-word edits.

    About 170 lines and 70-80k characters: a short median line, every ninth
    line about 800 characters, and four lines of 5k-18k characters.  The
    revision replaces one word in ``changed_lines`` lines, every long line
    included, so the unified line diff is over 100k characters.
    """
    import random

    rng = random.Random(seed)
    words = (
        "the reviewer plan step test record round baseline diff form budget prompt "
        "config resume history export selector"
    ).split()
    long_targets = {10: 18000, 50: 9000, 90: 6000, 130: 5000}
    lines = []
    for index in range(170):
        target = long_targets.get(index, 800 if index % 9 == 0 else 90)
        parts: list[str] = []
        size = 0
        while size < target:
            sentence = " ".join(rng.choice(words) for _ in range(rng.randint(8, 20)))
            parts.append(sentence.capitalize() + ".")
            size += len(parts[-1]) + 1
        lines.append(f"{index}. " + " ".join(parts))
    revised = list(lines)
    long_lines = [index for index, line in enumerate(lines) if len(line) > 500]
    others = [index for index in range(len(lines)) if index not in long_lines]
    for index in long_lines + rng.sample(others, changed_lines - len(long_lines)):
        tokens = revised[index].split(" ")
        tokens[rng.randrange(1, len(tokens))] = "REVISED"
        revised[index] = " ".join(tokens)
    return "\n".join(lines), "\n".join(revised)


def serve_authenticated_issue_context(runner, config, context):
    """Back a mocked issue snapshot with the same complete REST observation.

    Body-only legacy fixtures are invocation publications. Explicit author
    identities stay explicit so admission regressions cannot gain authority.
    """
    from dataclasses import replace
    from coding_review_agent_loop.github import _parse_issue_comments
    from coding_review_agent_loop.pr_round_ingestion import admit_issue_board_comments

    login, actor_id = runner.authenticated_actor or ('coding-review-agent-loop', 424242)
    rows = []
    for index, comment in enumerate(context.comments, 1):
        legacy = comment.author == 'bot' and comment.author_id is None
        author = login if legacy else comment.author
        user_id = actor_id if legacy else comment.author_id
        rows.append({'body': comment.body, 'author': {'login': author},
                     '_rest_author_id': user_id, 'id': comment.comment_id or 10000 + index,
                     'createdAt': comment.created_at or '2026-05-01T00:00:00Z', 'url': comment.url})
    runner.issue_comments_by_number[context.number] = rows
    comments, _ = admit_issue_board_comments(
        runner, config, issue_number=context.number, comments=_parse_issue_comments(rows))
    return replace(context, comments=comments)
