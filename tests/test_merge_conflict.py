"""Orchestrator-level tests for GitHub merge-conflict detection and routing (#606)."""
import re
from unittest.mock import patch

import pytest

from coding_review_agent_loop.checks import conflict_round_ci_failure_context
from coding_review_agent_loop.cli import run_pr_loop
from coding_review_agent_loop.github import HumanReviewRequirement, get_pr_review_context
from coding_review_agent_loop.prompts import build_merge_conflict_prompt
from coding_review_agent_loop.round_state import _extract_round_metadata_records

from agent_loop_helpers import FakeRunner, command_index, make_config
import coding_review_agent_loop.pr_loop as pr_loop

_HEAD = "6367c48dd193d56ea7b0baad25b19455e529f5ee"
_CONFLICT = {
    "mergeable": "CONFLICTING", "mergeStateStatus": "DIRTY", "headRefOid": _HEAD, "baseRefName": "main",
}
_FAILURE_SECTION = "CI failures already reported on the pre-merge head"
_FAILED_URL = "https://github.com/OWNER/REPO/actions/runs/1/job/1"
_FAILED_RUN = {"id": 1, "name": "unit-tests", "status": "completed", "conclusion": "failure", "html_url": _FAILED_URL}
_PENDING_RUN = {"id": 2, "name": "slow-lint", "status": "in_progress", "conclusion": None}


def _codex_exec_commands(runner):
    return [cmd for cmd, _cwd in runner.commands if cmd[:2] == ["codex", "exec"]]


def _claude_commands(runner):
    return [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["claude"]]


def _check_runs_commands(runner):
    return [
        cmd
        for cmd, _cwd in runner.commands
        if cmd[:2] == ["gh", "api"] and cmd[2].endswith("/check-runs")
    ]


def _merge_commands(runner):
    return [cmd for cmd, _cwd in runner.commands if cmd[:3] == ["gh", "pr", "merge"]]


def test_conflict_followup_keeps_human_ack_out_of_reviewer_item_fields(tmp_path):
    requirement = HumanReviewRequirement(
        source_type="PR comment",
        author="reviewer",
        created_at="2026-05-18T10:00:00Z",
        url="https://github.com/OWNER/REPO/pull/77#issuecomment-1",
        body="Please use the absolute URL.",
    )
    prompt = build_merge_conflict_prompt(
        77,
        2,
        "Human-requirements acknowledgement is still pending.",
        make_config(tmp_path),
        human_requirements=(requirement,),
        base_branch="main",
        head_sha="deadbeef",
        merge_state_detail="mergeable=CONFLICTING",
    )

    assert "merge conflict" in prompt.lower()
    assert "human_requirement_dispositions" in prompt
    assert re.search(r"(?m)^<!-- HUMAN_REQUIREMENTS_ADDRESSED -->$", prompt) is None
    assert re.search(r"(?m)^### Human requirements$", prompt) is None


def test_conflict_at_round_start_skips_reviewers_and_routes_to_coder(tmp_path):
    runner = FakeRunner(
        claude_outputs=["Resolved the conflict.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude"],
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
        mergeability_payloads=[
            {
                "mergeable": "CONFLICTING",
                "mergeStateStatus": "DIRTY",
                "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
                "baseRefName": "main",
            },
        ],
    )
    config = make_config(tmp_path)

    result = run_pr_loop(runner, pr_number=77, config=config)

    assert result == 0
    # No reviewer invocation happened before the coder resolved the conflict: only one codex call (round 2's review, after the
    # conflict was resolved) and it comes after the single claude call.
    assert len(_codex_exec_commands(runner)) == 1
    assert len(_claude_commands(runner)) == 1
    claude_index = command_index(runner.commands, ["claude"])
    codex_index = command_index(runner.commands, ["codex", "exec"])
    assert claude_index < codex_index
    # Exactly one context-only check snapshot (#2278) happened before the coder
    # was dispatched to resolve the conflict.
    check_runs_index_before_claude = [
        cmd for cmd, _cwd in runner.commands[:claude_index]
        if cmd[:2] == ["gh", "api"] and cmd[2].endswith("/check-runs")
    ]
    assert len(check_runs_index_before_claude) == 1


def test_conflict_after_review_before_merge_blocks_watcher_and_merge(tmp_path):
    runner = FakeRunner(
        claude_outputs=["Resolved the conflict.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude"],
        codex_outputs=[
            "LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex",
            "LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex",
        ],
        mergeability_payloads=[
            {
                "mergeable": "MERGEABLE",
                "mergeStateStatus": "CLEAN",
                "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
                "baseRefName": "main",
            },
            {
                "mergeable": "CONFLICTING",
                "mergeStateStatus": "DIRTY",
                "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
                "baseRefName": "main",
            },
        ],
    )
    config = make_config(tmp_path, auto_merge=True)

    with patch(
        "coding_review_agent_loop.pr_loop.watch_pr_checks",
        wraps=pr_loop.watch_pr_checks,
    ) as watch_spy, patch("coding_review_agent_loop.pr_loop_support.merge_pr") as merge_spy:
        result = run_pr_loop(runner, pr_number=77, config=config)

    assert result == 0
    # The merge-gate probe (right before CI checks) caught the conflict, so
    # CI was never polled and the merge was never attempted in round 1;
    # both only happen after the coder resolves and round 2 re-approves.
    assert watch_spy.call_count == 1
    assert merge_spy.call_count == 1
    assert len(_codex_exec_commands(runner)) == 2
    assert len(_claude_commands(runner)) == 1


def test_unknown_mergeability_does_not_block_normal_flow(tmp_path):
    runner = FakeRunner(
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
        pr_payload={"mergeable": "UNKNOWN", "mergeStateStatus": "UNKNOWN"},
    )
    config = make_config(tmp_path, auto_merge=True, mergeability_poll_attempts=1)

    result = run_pr_loop(runner, pr_number=77, config=config)

    assert result == 0
    assert len(_merge_commands(runner)) == 1
    assert not any("conflict" in comment.lower() for comment in runner.comments)


def test_persistent_conflict_with_unchanged_head_stops_cleanly(tmp_path):
    runner = FakeRunner(
        claude_outputs=["Tried to resolve.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude"],
        mergeability_payloads=[
            {
                "mergeable": "CONFLICTING",
                "mergeStateStatus": "DIRTY",
                "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
                "baseRefName": "main",
            },
            {
                "mergeable": "CONFLICTING",
                "mergeStateStatus": "DIRTY",
                "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
                "baseRefName": "main",
            },
        ],
        advance_pr_head_on_coder_followup=False,
    )
    config = make_config(tmp_path)

    result = run_pr_loop(runner, pr_number=77, config=config)

    assert result == 0
    # Only one coder round was dispatched; the second round detected the
    # unchanged head and stopped cleanly instead of dispatching again.
    assert len(_claude_commands(runner)) == 1
    assert len(_check_runs_commands(runner)) == 1  # the clean stop precedes a second snapshot
    assert _codex_exec_commands(runner) == []
    assert any("still conflicted" in comment for comment in runner.comments)


def test_confirmed_conflict_survives_transient_unknown_reprobe_on_same_head(tmp_path):
    """Regression (#609 review): DIRTY at round start, the coder is
    dispatched but does not push (head unchanged), and the next round's probe
    comes back `UNKNOWN` (a transient GitHub failure) for that same head. The
    confirmed conflict must be preserved rather than silently cleared -- which
    would otherwise let reviewers run, GitHub checks be fetched, and (with
    auto-merge) a merge be attempted against a branch GitHub last told us was
    still conflicted. Instead, the unchanged-head bounded-progress guard
    should fire: no second coder round, no reviewer, no second check
    snapshot (#2278), no merge."""
    runner = FakeRunner(
        claude_outputs=["Tried to resolve.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude"],
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
        mergeability_payloads=[
            {
                "mergeable": "CONFLICTING",
                "mergeStateStatus": "DIRTY",
                "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
                "baseRefName": "main",
            },
            {"mergeable": "UNKNOWN", "mergeStateStatus": "UNKNOWN"},
        ],
        advance_pr_head_on_coder_followup=False,
    )
    config = make_config(tmp_path, auto_merge=True, mergeability_poll_attempts=1)

    result = run_pr_loop(runner, pr_number=77, config=config)

    assert result == 0
    assert len(_claude_commands(runner)) == 1
    assert _codex_exec_commands(runner) == []
    assert len(_check_runs_commands(runner)) == 1
    assert command_index(runner.commands, _check_runs_commands(runner)[0]) < command_index(
        runner.commands, ["claude"]
    )
    assert _merge_commands(runner) == []
    assert any("still conflicted" in comment for comment in runner.comments)


def test_conflict_resolution_requires_fresh_ci_and_review(tmp_path):
    """A resolution push is treated as code-changing: stale approvals/checks
    are not reused, and the new head goes through a full reviewer + CI cycle
    before merge."""
    runner = FakeRunner(
        claude_outputs=["Resolved the conflict.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude"],
        codex_outputs=[
            "LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex",
        ],
        mergeability_payloads=[
            {
                "mergeable": "CONFLICTING",
                "mergeStateStatus": "DIRTY",
                "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
                "baseRefName": "main",
            },
        ],
    )
    config = make_config(tmp_path, auto_merge=True)

    result = run_pr_loop(runner, pr_number=77, config=config)

    assert result == 0
    assert len(_codex_exec_commands(runner)) == 1
    assert len(_merge_commands(runner)) == 1
    merge_index = command_index(runner.commands, ["gh", "pr", "merge"])
    codex_index = command_index(runner.commands, ["codex", "exec"])
    claude_index = command_index(runner.commands, ["claude"])
    assert claude_index < codex_index < merge_index


class _ResolvingRunner(FakeRunner):
    """The scripted check board belongs to the conflicted head; the pushed head is green."""

    def _maybe_advance_pr_head_for_coder_followup(self, cmd):
        before = self.pr_payload.get("headRefOid", self.git_head)
        super()._maybe_advance_pr_head_for_coder_followup(cmd)
        if self.pr_payload.get("headRefOid", self.git_head) != before:
            self.pr_check_runs_payload = {
                "check_runs": [{"name": "test", "status": "completed", "conclusion": "success"}]
            }
            self.pr_branch_protection_payload = {"contexts": ["test"]}
            self.pr_check_runs_returncode = self.pr_status_returncode = 0


def _run_conflict_round(tmp_path, **overrides):
    """One conflicted round, then a mergeable green head that the reviewer approves."""
    runner = _ResolvingRunner(
        claude_outputs=["Resolved the conflict.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude"],
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
        mergeability_payloads=[_CONFLICT],
        **overrides,
    )
    config = make_config(tmp_path, quiet=False)
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    [coder] = _claude_commands(runner)
    assert len(_codex_exec_commands(runner)) == 1
    before = [cmd for cmd, _cwd in runner.commands[:command_index(runner.commands, ["claude"])]]
    assert not any(cmd[:2] == ["codex", "exec"] or cmd[:3] == ["gh", "pr", "merge"] for cmd in before)
    prompt = "\n".join(coder)
    assert "has a merge conflict with its base branch `main`" in prompt
    return runner, config, prompt, [
        cmd[2] for cmd in before if cmd[:2] == ["gh", "api"] and cmd[2].endswith("/check-runs")
    ]


def test_conflict_round_gives_coder_completed_failures_as_context_only(tmp_path, capsys):
    """`conflict-with-failure` and `next-round-new-head` (#2278)."""
    runner, config, prompt, reads = _run_conflict_round(
        tmp_path,
        pr_check_runs_payload={"check_runs": [_FAILED_RUN, _PENDING_RUN]},
        pr_branch_protection_payload={"contexts": ["unit-tests", "slow-lint"]},
    )

    assert reads == [f"repos/OWNER/REPO/commits/{_HEAD}/check-runs"]
    assert f"{_FAILURE_SECTION} `{_HEAD}`" in prompt
    assert f"unit-tests (failure) — {_FAILED_URL}" in prompt
    assert "may be out of date" in prompt
    assert "slow-lint" not in prompt
    assert "including available CI failures as context in the merge-conflict round" in capsys.readouterr().err

    # Context only: no obligation in any round record and no failing-checks comment.
    context = get_pr_review_context(runner, config=config, pr_number=77)
    records = repr(_extract_round_metadata_records(context.comments, flow="pr"))
    assert "merge-conflict" in records
    assert "github-pr-checks" not in records
    assert not any("GitHub PR checks are failing" in comment for comment in runner.comments)

    # Later rounds read the pushed head only, and the old failure never returns.
    new_head = runner.pr_payload["headRefOid"]
    assert new_head != _HEAD
    later = [cmd[2] for cmd in _check_runs_commands(runner)][1:]
    assert later and set(later) == {f"repos/OWNER/REPO/commits/{new_head}/check-runs"}
    assert "unit-tests" not in "\n".join(_codex_exec_commands(runner)[0])


@pytest.mark.parametrize(
    ("check_runs", "required"),
    [
        ([{"name": "test", "status": "completed", "conclusion": "success"}], ["test"]),
        ([_PENDING_RUN], ["slow-lint"]),
        ([], ["never-reported"]),
        (
            # Cancelled before any runner picked it up: an infrastructure stall.
            [{
                "id": 3, "name": "stalled-job", "status": "completed", "conclusion": "cancelled",
                "html_url": "https://github.com/OWNER/REPO/actions/runs/3/job/1",
                "created_at": "2020-01-01T00:00:00Z", "started_at": None,
                "completed_at": "2020-01-01T00:05:00Z",
            }],
            ["stalled-job"],
        ),
    ],
    ids=["passing", "pending", "missing-required", "infrastructure-stalled"],
)
def test_conflict_round_without_completed_failure_has_no_failure_section(
    tmp_path, capsys, check_runs, required
):
    """`conflict-without-failure` (#2278)."""
    _runner, _config, prompt, reads = _run_conflict_round(
        tmp_path,
        pr_check_runs_payload={"check_runs": check_runs},
        pr_branch_protection_payload={"contexts": required},
    )

    assert len(reads) == 1  # one read, no poll
    assert _FAILURE_SECTION not in prompt
    for name in ("slow-lint", "never-reported", "stalled-job"):
        assert name not in prompt
    assert "including available CI failures" not in capsys.readouterr().err


def test_conflict_round_continues_when_the_check_read_raises(tmp_path, capsys, monkeypatch):
    """`conflict-read-failure`, raising variant (#2278)."""
    real = pr_loop.get_pr_checks
    attempts = []

    def get_pr_checks(runner, *, config, metadata, **kwargs):
        if metadata.head_sha == _HEAD:
            attempts.append(metadata.head_sha)
            raise RuntimeError("check API exploded")
        return real(runner, config=config, metadata=metadata, **kwargs)

    monkeypatch.setattr(pr_loop, "get_pr_checks", get_pr_checks)
    _runner, _config, prompt, _reads = _run_conflict_round(tmp_path)

    assert attempts == [_HEAD]
    assert _FAILURE_SECTION not in prompt
    assert "check API exploded" not in prompt
    assert "merge-conflict CI snapshot failed; continuing without CI context: check API exploded" in (
        capsys.readouterr().err
    )


def test_conflict_round_continues_when_both_check_queries_fail(tmp_path, capsys):
    """`conflict-read-failure`, both-queries variant (#2278)."""
    _runner, _config, prompt, reads = _run_conflict_round(
        tmp_path,
        pr_check_runs_returncode=1, pr_check_runs_stderr="gh: forbidden",
        pr_status_returncode=1, pr_status_stderr="gh: forbidden",
    )

    assert reads
    assert _FAILURE_SECTION not in prompt
    assert "merge-conflict CI snapshot was unavailable: check-runs query failed" in capsys.readouterr().err


def test_conflict_round_uses_a_failure_seen_on_a_partial_board(tmp_path, capsys):
    _runner, _config, prompt, _reads = _run_conflict_round(
        tmp_path,
        pr_check_runs_payload={"check_runs": [_FAILED_RUN]},
        pr_status_returncode=1, pr_status_stderr="gh: forbidden",
    )

    assert f"unit-tests (failure) — {_FAILED_URL}" in prompt
    assert "merge-conflict CI snapshot was partial" in capsys.readouterr().err


def test_conflict_ci_context_treats_a_missing_board_as_a_logged_missing_read(tmp_path, capsys):
    assert conflict_round_ci_failure_context(
        make_config(tmp_path, quiet=False), round_number=2, head_sha=_HEAD, read_checks=lambda _sha: None,
    ) == ""
    assert "has no board for the current head" in capsys.readouterr().err
