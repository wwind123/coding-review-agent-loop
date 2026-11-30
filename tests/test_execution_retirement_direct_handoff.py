"""Plan-first execution retirement recognizes direct-mode handoff retirements (#2213).

A direct-mode rerun (#2212) retires a closed-unmerged canonical handoff with
an invocation-actor retirement record.  A later plan-first restart, whose
retirement boundary is the last retiring execution decision, must treat that
retired hash-less handoff as explained history instead of refusing on
topology ownership, while every other fail-closed check stays intact.
"""
import pytest

from coding_review_agent_loop.errors import AgentLoopError
from coding_review_agent_loop.execution_policy import _approved_one_shot_split_keys
from coding_review_agent_loop.execution_retirement import assess_execution_history
from coding_review_agent_loop.github import IssueContext
from coding_review_agent_loop.issue_pr_handoff import (
    IssuePrHandoffRetirement,
    contract_hash,
    find_issue_pr_handoff_retirements,
    format_issue_pr_handoff_comment,
    format_issue_pr_handoff_retirement_comment,
)
from test_execution_decision_retirement import RetirementRunner, comment, pr, run
from test_plan_first_loop_execution_strategy import (
    _M1087_STALE_HASH, _m1087_config, _m1087_posted_decisions, _m1087_stale_decision_comment,
)

HEAD = "6367c48dd193d56ea7b0baad25b19455e529f5ee"
URL = "https://github.com/OWNER/REPO/pull/82"
CURRENT_HASH = "0123456789abcdef"
OWNERSHIP = "Cannot verify historical topology ownership for the approved plan: PR #82"


def direct_handoff(pr_number=82):
    return format_issue_pr_handoff_comment(
        issue_number=56, pr_number=pr_number,
        pr_url=f"https://github.com/OWNER/REPO/pull/{pr_number}", pr_head_sha=HEAD,
        flow="issue-implementation", plan_hash=None,
    )


def retirement(pr_number=82, url=URL, contract=None):
    return format_issue_pr_handoff_retirement_comment(IssuePrHandoffRetirement(
        issue_number=56, pr_number=pr_number, pr_url=url,
        contract_hash=contract_hash((56,)) if contract is None else contract,
    ))


def pr_payload(state="CLOSED"):
    return dict(pr(82, state), url=URL, headRefOid=HEAD, comments=[])


def restart_runner(bodies, *, state="CLOSED", foreign=()):
    """A restart thread: the retiring decision, then ``bodies`` in order."""
    decision = _m1087_stale_decision_comment(CURRENT_HASH, retires=[_M1087_STALE_HASH])
    comments = [_m1087_stale_decision_comment(), decision]
    for offset, body in enumerate(bodies, 2):
        item = comment(body, offset)
        if offset - 2 in foreign:
            item.update(author={"login": "outsider"}, _rest_author_id=99)
        comments.append(item)
    return RetirementRunner(
        issue_comments=comments, prs=[pr_payload(state)],
        pr_payloads_by_number={82: pr_payload(state)},
    )


def assess(runner, tmp_path):
    """Assess the admitted (invocation-actor) projection the loop itself reads."""
    from coding_review_agent_loop.github import get_issue_context
    config = _m1087_config(tmp_path)
    comments = get_issue_context(runner, config=config, issue_number=56).comments
    return assess_execution_history(
        runner, config=config, issue_number=56, comments=comments,
        plan_hash=CURRENT_HASH, newly_retired=(),
        approved_split_keys=_approved_one_shot_split_keys,
    ), comments


def no_writes(runner):
    assert not runner.comments
    assert not runner.issues
    assert not any(cmd[:3] == ["gh", "api", "--method"] for cmd, _ in runner.commands)


def test_restart_retired_direct_closed_handoff_becomes_history(tmp_path):
    runner = restart_runner([direct_handoff(), retirement()])
    history, comments = assess(runner, tmp_path)
    assert history is not None
    assert 82 in history.pr_numbers
    handoff_comment = comments[2]
    identity = (handoff_comment.comment_id, handoff_comment.created_at, handoff_comment.body)
    assert any(owner == identity for owner, _, _ in history.removed_records)
    no_writes(runner)


def test_view_hides_retired_handoff_but_keeps_retirement_record(tmp_path):
    runner = restart_runner([direct_handoff(), retirement()])
    history, comments = assess(runner, tmp_path)
    viewed = history.view(IssueContext(56, "OWNER/REPO", None, None, None, tuple(comments)))
    assert "AGENT_ISSUE_PR_HANDOFF" not in (viewed.comments[2].body or "")
    found = find_issue_pr_handoff_retirements(viewed.comments, issue_number=56, repo="OWNER/REPO")
    assert [record.pr_number for _, record in found] == [82]


def test_restart_plan_first_run_proceeds_past_retired_direct_pr(tmp_path):
    """Workflow: a full plan-first restart dispatches instead of refusing."""
    runner = RetirementRunner(issue_comments=[_m1087_stale_decision_comment()])
    assert run(runner, tmp_path) == 0
    decision_index = max(i for i, c in enumerate(runner.issue_comments)
                         if "AGENT_PLAN_EXECUTION_DECISION" in c["body"])
    assert decision_index > 0
    # Simulate death right after the decision, then a direct-mode attempt
    # whose PR was closed unmerged and retired.
    # Comments are ordered by creation time: post both after the decision.
    later = [dict(comment(body), createdAt=f"2026-12-01T00:00:0{n}Z")
             for n, body in enumerate((direct_handoff(), retirement()))]
    runner.issue_comments = runner.issue_comments[:decision_index + 1] + later
    runner.comments.clear()
    runner.prs = [pr_payload()]
    runner.pr_payloads_by_number[82] = pr_payload()
    runner.claude_outputs = ["Implemented.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude"]
    runner.codex_outputs = ["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"]
    assert run(runner, tmp_path) == 0
    assert _m1087_posted_decisions(runner) == []
    assert not runner.claude_outputs
    assert any("AGENT_ISSUE_PR_RETIREMENT" in c["body"] for c in runner.issue_comments)


def test_retired_direct_pr_reopened_blocks_with_clear_message(tmp_path):
    runner = restart_runner([direct_handoff(), retirement()], state="OPEN")
    with pytest.raises(AgentLoopError) as error:
        assess(runner, tmp_path)
    message = str(error.value)
    assert "PR #82 is OPEN again after its direct-mode handoff was retired" in message
    assert "`agent-loop pr 82`" in message
    no_writes(runner)


def test_unretired_open_pr_keeps_plain_blocker_text(tmp_path):
    runner = restart_runner([direct_handoff(), retirement()])
    runner.prs.append(dict(pr(83, "OPEN"), body="No parent closing reference."))
    with pytest.raises(AgentLoopError) as error:
        assess(runner, tmp_path)
    message = str(error.value)
    assert "live or unverifiable work: PR #83 is OPEN." in message
    assert "OPEN again" not in message
    no_writes(runner)


def test_unretired_direct_handoff_after_boundary_still_refuses(tmp_path):
    runner = restart_runner([direct_handoff()])
    with pytest.raises(AgentLoopError, match=OWNERSHIP):
        assess(runner, tmp_path)
    no_writes(runner)


@pytest.mark.parametrize("mismatch", ["before-handoff", "contract", "url", "foreign-author"])
def test_mismatched_retirement_record_is_ignored(tmp_path, mismatch):
    foreign = ()
    if mismatch == "before-handoff":
        bodies = [retirement(), direct_handoff()]
    elif mismatch == "contract":
        bodies = [direct_handoff(), retirement(contract=contract_hash((56, 57)))]
    elif mismatch == "url":
        bodies = [direct_handoff(), retirement(url="https://github.com/OWNER/REPO/pull/0082")]
    else:
        bodies = [direct_handoff(), retirement()]
        foreign = (1,)
    runner = restart_runner(bodies, foreign=foreign)
    with pytest.raises(AgentLoopError, match=OWNERSHIP):
        assess(runner, tmp_path)
    no_writes(runner)


def test_retirement_never_overrides_current_plan_ownership(tmp_path):
    from coding_review_agent_loop import decomposition as d
    current_claim = d.format_one_shot_impl_handoff_comment(
        parent_issue=56, mode="implement-one-shot", plan_hash=CURRENT_HASH,
        plan_subject="current", pr_number=82, pr_head_sha=HEAD,
    )
    runner = restart_runner([direct_handoff(), retirement(), current_claim])
    with pytest.raises(AgentLoopError, match="Ambiguous ownership"):
        assess(runner, tmp_path)
    no_writes(runner)


def test_retirement_only_explains_the_retired_pr(tmp_path):
    runner = restart_runner([direct_handoff(), retirement(), direct_handoff(83)])
    runner.pr_payloads_by_number[83] = dict(pr(83, "CLOSED"), url="https://github.com/OWNER/REPO/pull/83",
                                            headRefOid=HEAD, comments=[])
    with pytest.raises(AgentLoopError, match="topology ownership for the approved plan: PR #83"):
        assess(runner, tmp_path)
    no_writes(runner)
