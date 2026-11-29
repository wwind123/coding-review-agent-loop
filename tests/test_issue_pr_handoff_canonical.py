"""Issue-PR handoff tests: canonical handoff recovery through the issue loop (#1543)."""

from coding_review_agent_loop.github import get_issue_context
from coding_review_agent_loop.issue_pr_handoff import (
    format_issue_pr_handoff_comment,
    resolve_canonical_pr_for_issue,
)
from issue_loop_test_helpers import FakeRunner
from agent_loop_helpers import make_config


def test_removed_canonical_handoff_does_not_recreate_from_incidental_pr(tmp_path):
    canonical_comment = {
        "author": {"login": "bot"},
        "createdAt": "2026-05-23T00:00:00Z",
        "body": format_issue_pr_handoff_comment(
            issue_number=56,
            pr_number=77,
            pr_url="https://github.com/OWNER/REPO/pull/77",
            pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            flow="issue-implementation",
            plan_hash=None,
        ),
    }
    runner = FakeRunner(
        issue_comments=[canonical_comment],
        open_prs_payload=[
            {"number": 492, "body": "#56's loop is running; this is only a sequencing note."}
        ],
    )
    config = make_config(tmp_path)

    first_context = get_issue_context(runner, config=config, issue_number=56)
    first = resolve_canonical_pr_for_issue(
        runner, config=config, issue_number=56, issue_context=first_context
    )
    assert first is not None
    assert first.source == "canonical"
    assert first.pr_number == 77

    runner.issue_comments.clear()
    second_context = get_issue_context(runner, config=config, issue_number=56)
    assert (
        resolve_canonical_pr_for_issue(
            runner, config=config, issue_number=56, issue_context=second_context
        )
        is None
    )


# ---------------------------------------------------------------------------
# Direct-mode retirement of a closed-unmerged handoff PR (#2212).
# ---------------------------------------------------------------------------

import pytest

from coding_review_agent_loop.errors import AgentLoopError
from coding_review_agent_loop.expected_closure import contract_hash
from coding_review_agent_loop.issue_pr_handoff import (
    IssuePrHandoffRetirement,
    decode_issue_pr_handoff_retirement,
    encode_issue_pr_handoff_retirement,
    find_issue_pr_handoff_retirements,
    format_issue_pr_handoff_retirement_comment,
    resolve_direct_canonical_pr_for_issue,
)

_HEAD = "6367c48dd193d56ea7b0baad25b19455e529f5ee"


def _handoff(pr_number, *, login="bot", stamp="2026-05-23T00:00:00Z"):
    return {
        "author": {"login": login},
        "createdAt": stamp,
        "body": format_issue_pr_handoff_comment(
            issue_number=56,
            pr_number=pr_number,
            pr_url=f"https://github.com/OWNER/REPO/pull/{pr_number}",
            pr_head_sha=_HEAD,
            flow="issue-implementation",
            plan_hash=None,
        ),
    }


def _retirement(pr_number, *, login="bot", stamp="2026-05-23T00:01:00Z", issue=56,
                url=None, contract=None):
    record = IssuePrHandoffRetirement(
        issue_number=issue,
        pr_number=pr_number,
        pr_url=url or f"https://github.com/OWNER/REPO/pull/{pr_number}",
        contract_hash=contract or contract_hash((56,)),
    )
    return {
        "author": {"login": login},
        "createdAt": stamp,
        "body": format_issue_pr_handoff_retirement_comment(record),
    }


def _pr(number, state, body="Fixes #56"):
    return {"number": number, "state": state,
            "url": f"https://github.com/OWNER/REPO/pull/{number}", "body": body}


def _resolve(runner, tmp_path):
    config = make_config(tmp_path)
    context = get_issue_context(runner, config=config, issue_number=56)
    return resolve_direct_canonical_pr_for_issue(
        runner, config=config, issue_number=56, issue_context=context
    )


def test_retirement_record_round_trips_canonically():
    record = IssuePrHandoffRetirement(
        issue_number=56, pr_number=77,
        pr_url="https://github.com/OWNER/REPO/pull/77", contract_hash=contract_hash((56,)),
    )
    encoded = encode_issue_pr_handoff_retirement(record)
    assert decode_issue_pr_handoff_retirement(encoded) == record
    body = format_issue_pr_handoff_retirement_comment(record)
    assert "PR #77" in body and "closed without merging" in body
    with pytest.raises(AgentLoopError):
        decode_issue_pr_handoff_retirement(encoded.rstrip("=") + "A")


def test_direct_closed_handoff_reports_needed_retirement(tmp_path):
    runner = FakeRunner(issue_comments=[_handoff(77)], pr_payload=_pr(77, "CLOSED"))
    resolution = _resolve(runner, tmp_path)
    assert resolution.resolved is None
    assert resolution.retired is not None and resolution.retired.pr_number == 77
    assert resolution.retirement_needed is True
    assert not any("AGENT_ISSUE_PR_RETIREMENT" in c["body"] for c in runner.issue_comments[1:])


def test_direct_merged_handoff_still_refuses(tmp_path):
    runner = FakeRunner(issue_comments=[_handoff(77)], pr_payload=_pr(77, "MERGED"))
    with pytest.raises(AgentLoopError, match=r"PR #77, which is MERGED, not OPEN"):
        _resolve(runner, tmp_path)
    assert len(runner.issue_comments) == 1


def test_direct_reopened_retired_pr_before_new_handoff_refuses(tmp_path):
    runner = FakeRunner(
        issue_comments=[_handoff(77), _retirement(77)], pr_payload=_pr(77, "OPEN")
    )
    with pytest.raises(AgentLoopError, match=r"retired.*OPEN again.*agent-loop pr 77"):
        _resolve(runner, tmp_path)


def test_direct_newer_handoff_wins_over_reopened_retired_pr(tmp_path):
    runner = FakeRunner(
        issue_comments=[
            _handoff(77),
            _retirement(77),
            _handoff(78, stamp="2026-05-23T00:02:00Z"),
        ],
        pr_payload=_pr(78, "OPEN"),
        pr_payloads_by_number={77: _pr(77, "OPEN")},
    )
    resolution = _resolve(runner, tmp_path)
    assert resolution.resolved is not None
    assert resolution.resolved.source == "canonical"
    assert resolution.resolved.pr_number == 78
    assert resolution.retired is None


def test_direct_closed_handoff_with_recorded_retirement_is_not_reposted(tmp_path):
    runner = FakeRunner(
        issue_comments=[_handoff(77), _retirement(77)], pr_payload=_pr(77, "CLOSED")
    )
    resolution = _resolve(runner, tmp_path)
    assert resolution.resolved is None
    assert resolution.retired is not None and resolution.retired.pr_number == 77
    assert resolution.retirement_needed is False


@pytest.mark.parametrize("variant", ["untrusted", "before-handoff", "other-pr", "other-url",
                                     "other-contract", "other-issue"])
def test_direct_spoofed_or_misplaced_retirement_is_ignored(tmp_path, variant):
    if variant == "untrusted":
        retirement = _retirement(77, login="outsider")
    elif variant == "before-handoff":
        retirement = _retirement(77, stamp="2026-05-22T00:00:00Z")
    elif variant == "other-pr":
        retirement = _retirement(79)
    elif variant == "other-url":
        retirement = _retirement(77, url="https://github.com/OTHER/REPO/pull/77")
    elif variant == "other-contract":
        retirement = _retirement(77, contract=contract_hash((56, 57)))
    else:
        retirement = _retirement(77, issue=57)
    runner = FakeRunner(issue_comments=[_handoff(77), retirement], pr_payload=_pr(77, "OPEN"))
    resolution = _resolve(runner, tmp_path)
    assert resolution.resolved is not None
    assert resolution.resolved.source == "canonical"
    assert resolution.resolved.pr_number == 77


@pytest.mark.parametrize("login,expected", [("outsider", 0), ("bot", 1)])
def test_only_invocation_actor_retirement_records_are_read(tmp_path, login, expected):
    runner = FakeRunner(issue_comments=[_handoff(77), _retirement(77, login=login)])
    config = make_config(tmp_path)
    context = get_issue_context(runner, config=config, issue_number=56)
    found = find_issue_pr_handoff_retirements(
        context.comments, issue_number=56, repo=config.repo
    )
    assert len(found) == expected


def test_direct_legacy_fallback_never_adopts_a_retired_pr(tmp_path):
    """Retire #77, hand off #78, reopen #77, close #78: #77 is not adopted."""
    runner = FakeRunner(
        issue_comments=[
            _handoff(77),
            _retirement(77),
            _handoff(78, stamp="2026-05-23T00:02:00Z"),
        ],
        pr_payload=_pr(78, "CLOSED"),
        pr_payloads_by_number={77: _pr(77, "OPEN")},
        open_prs_payload=[{"number": 77, "body": "Fixes #56"}],
    )
    with pytest.raises(AgentLoopError, match=r"Open PR #77.*retired.*will\s+not adopt"):
        _resolve(runner, tmp_path)


def test_direct_unreadable_canonical_state_still_raises(tmp_path):
    runner = FakeRunner(issue_comments=[_handoff(77)], malformed_pr_view_numbers=[77])
    with pytest.raises(AgentLoopError, match=r"state could not be determined"):
        _resolve(runner, tmp_path)
    assert len(runner.issue_comments) == 1


@pytest.mark.parametrize("state", ["CLOSED", "MERGED"])
def test_plan_first_terminal_handoff_still_defers_without_retirement(tmp_path, state):
    runner = FakeRunner(issue_comments=[_handoff(77)], pr_payload=_pr(77, state))
    config = make_config(tmp_path)
    context = get_issue_context(runner, config=config, issue_number=56)
    assert resolve_canonical_pr_for_issue(
        runner, config=config, issue_number=56, issue_context=context, defer_terminal=True
    ) is None
    assert len(runner.issue_comments) == 1
