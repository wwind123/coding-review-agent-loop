"""Issue-loop tests: direct issue mode without a plan (#1543)."""

import pytest
from coding_review_agent_loop.cli import AgentLoopError, run_issue_loop
from coding_review_agent_loop.protocol_common import (
    HUMAN_REQUIREMENTS_ADDRESSED_MARKER,
)
from issue_loop_test_helpers import FakeRunner
from agent_loop_helpers import command_index, make_config, prior_item_dispositions


def test_issue_loop_creates_pr_then_alternates_until_codex_approval(tmp_path):
    runner = FakeRunner(
        claude_outputs=[
            "Created PR.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->",
            "Fixed review.\n<!-- AGENT_STATE: blocking -->",
        ],
        codex_outputs=[
            "Finding: bug remains.\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex",
            "LGTM."
            + prior_item_dispositions("[item-1] resolved")
            + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex",
        ],
    )
    config = make_config(tmp_path)

    assert run_issue_loop(runner, issue_number=56, config=config) == 0

    command_names = [cmd[:2] for cmd, _cwd in runner.commands]
    assert ["claude", "--print"] in command_names
    assert ["codex", "exec"] in command_names
    assert len(runner.comments) == 5
    assert runner.comments[-1].startswith("**Review verdict:** Approved\n\nLGTM.")
    assert list((tmp_path / "logs").glob("*-claude-attempt1.log"))
    assert list((tmp_path / "logs").glob("*-codex.log"))
    assert (tmp_path / "logs" / ".gitignore").read_text(encoding="utf-8") == "*\n!.gitignore\n"


def test_issue_loop_refuses_a_corrupted_checkout_at_the_next_turn_1127(tmp_path, monkeypatch):
    """The #1127 incident: another writer left the coder checkout on main with edited files."""
    from coding_review_agent_loop import checkout_verification as cv
    from coding_review_agent_loop.errors import CheckoutVerificationError
    from coding_review_agent_loop.runner import BinaryCommandResult

    class CorruptibleRunner(FakeRunner):
        corrupted = False
        coder_dir = None

        def run_binary(self, args, *, cwd, **kwargs):
            cmd = [str(arg) for arg in args]
            hit = self.corrupted and cwd == self.coder_dir
            if hit and cmd[1:3] == ["rev-parse", "--abbrev-ref"]:
                return BinaryCommandResult(cmd, cwd, b"main\n", b"", 0)
            if hit and cmd[1:2] == ["status"]:
                return BinaryCommandResult(
                    cmd, cwd, b" M orchestrator.py\0 M protocol.py\0", b"", 0
                )
            if cmd[1:3] == ["rev-parse", "--abbrev-ref"]:
                return BinaryCommandResult(cmd, cwd, b"agent-loop/managed-1112\n", b"", 0)
            return super().run_binary(args, cwd=cwd, **kwargs)

    runner = CorruptibleRunner(
        claude_outputs=[
            "Created PR.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->",
            "Fixed review.\n<!-- AGENT_STATE: blocking -->",
        ],
        codex_outputs=[
            "Finding: bug remains.\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex",
        ],
    )
    config = make_config(tmp_path)
    runner.coder_dir = config.claude_dir
    (config.claude_dir / "orchestrator.py").write_text("edited by someone else\n")
    (config.claude_dir / "protocol.py").write_text("edited by someone else\n")
    real_record = cv.record_checkout_baseline

    def record(cfg, run, path, *, source):
        real_record(cfg, run, path, source=source)
        if "coder turn" in source and path == run.coder_dir:
            run.corrupted = True

    monkeypatch.setattr(cv, "record_checkout_baseline", record)

    with pytest.raises(CheckoutVerificationError) as info:
        run_issue_loop(runner, issue_number=56, config=config)

    assert "observed main" in str(info.value)
    assert "orchestrator.py" in str(info.value) and "protocol.py" in str(info.value)
    claude_turns = [cmd for cmd, _cwd in runner.commands if cmd[:2] == ["claude", "--print"]]
    assert len(claude_turns) == 1  # the corrupted checkout was never given a second turn
    assert not runner.comments or "Fixed review" not in runner.comments[-1]


def test_issue_loop_syncs_coder_base_after_memory_before_coder(tmp_path):
    runner = FakeRunner(
        claude_outputs=[
            "Created PR.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->",
        ],
        codex_outputs=[
            "LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex",
        ],
    )
    config = make_config(tmp_path)
    config.agent_memory_dir.mkdir(parents=True)
    (config.agent_memory_dir / "last-analyzed-commit").write_text("base123\n", encoding="utf-8")

    assert run_issue_loop(runner, issue_number=56, config=config) == 0

    commands = runner.commands
    issue_context_index = command_index(commands, ["gh", "issue", "view"])
    memory_index = command_index(commands, ["git", "diff", "--name-only"])
    fetch_index = command_index(commands, ["git", "fetch", "origin"])
    switch_index = command_index(commands, ["git", "switch", "main"])
    reset_index = command_index(commands, ["git", "reset", "--hard", runner.git_head])
    coder_index = command_index(commands, ["claude", "--print"])

    assert issue_context_index < memory_index < fetch_index < switch_index < reset_index < coder_index


def test_issue_loop_can_use_codex_as_coder_and_claude_as_reviewer(tmp_path):
    runner = FakeRunner(
        codex_outputs=[
            "Created PR.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->",
            "Fixed review.\n<!-- AGENT_STATE: blocking -->",
        ],
        claude_outputs=[
            "Finding: bug remains.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
            "LGTM."
            + prior_item_dispositions("[item-1] resolved")
            + "\n<!-- AGENT_STATE: approved -->\n-- Anthropic Claude",
        ],
    )
    config = make_config(tmp_path, coder="codex", reviewer="claude")

    assert run_issue_loop(runner, issue_number=56, config=config) == 0

    agent_commands = [cmd[:2] for cmd, _cwd in runner.commands if cmd[:1] in (["claude"], ["codex"])]
    assert agent_commands == [
        ["codex", "exec"],
        ["claude", "--print"],
        ["codex", "exec"],
        ["claude", "--print"],
    ]
    assert len(runner.comments) == 5
    assert runner.comments[-1].startswith("**Review verdict:** Approved\n\nLGTM.")


def test_issue_loop_runs_pre_review_tests_after_coder_changes(tmp_path):
    runner = FakeRunner(
        claude_outputs=[
            "Created PR.\nTests: pytest passed.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->",
            "Fixed review.\nTests: pytest passed.\n<!-- AGENT_STATE: blocking -->",
        ],
        codex_outputs=[
            "Finding: bug remains.\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex",
            "LGTM."
            + prior_item_dispositions("[item-1] resolved")
            + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex",
        ],
    )
    config = make_config(tmp_path, test_command=("pytest", "tests/test_agent_loop.py"))

    assert run_issue_loop(runner, issue_number=56, config=config) == 0

    commands = [cmd for cmd, _cwd in runner.commands]
    first_coder = command_index(runner.commands, ["claude", "--print"])
    first_test = commands.index(["pytest", "tests/test_agent_loop.py"])
    first_review = command_index(runner.commands, ["codex", "exec"])
    assert first_coder < first_test < first_review
    assert commands.count(["pytest", "tests/test_agent_loop.py"]) == 3


def test_issue_loop_requires_claude_to_report_pr_number(tmp_path):
    runner = FakeRunner(claude_outputs=["Created something.\n<!-- AGENT_STATE: blocking -->"])
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError, match="valid PR"):
        run_issue_loop(runner, issue_number=56, config=config)


def test_issue_loop_rejects_missing_initial_issue_human_requirements_acknowledgement(tmp_path):
    runner = FakeRunner(
        issue_payload={
            "author": {"login": "maintainer"},
            "createdAt": "2026-05-17T08:00:00Z",
            "body": "Keep the legacy flag.\n\n-- Human Reviewer",
        },
        claude_outputs=[
            "Created PR.\nTests: python -m pytest passed.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->"
        ],
    )
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError, match="missing requirement ID"):
        run_issue_loop(runner, issue_number=56, config=config)


def test_issue_loop_accepts_initial_issue_human_requirements_acknowledgement(tmp_path):
    runner = FakeRunner(
        issue_payload={
            "author": {"login": "maintainer"},
            "createdAt": "2026-05-17T08:00:00Z",
            "body": "Keep the legacy flag.\n\n-- Human Reviewer",
        },
        claude_outputs=[
            "Created PR.\nTests: python3 -m pytest passed.\n"
            f"{HUMAN_REQUIREMENTS_ADDRESSED_MARKER}\n"
            "### Human requirements\n"
            "- Requirement 1: kept the legacy flag path.\n"
            "<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->"
        ],
        codex_outputs=[
            "LGTM.\n<!-- HUMAN_REQUIREMENTS_RESOLVED -->\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
        ],
    )
    config = make_config(tmp_path)

    assert run_issue_loop(runner, issue_number=56, config=config) == 0


def test_issue_loop_rejects_pr_number_before_running_claude(tmp_path):
    runner = FakeRunner(issue_payload={
        "number": 62,
        "state": "closed",
        "is_pr": True,
        "url": "https://github.com/OWNER/REPO/pull/62",
    })
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError, match="pull request, not an issue"):
        run_issue_loop(runner, issue_number=62, config=config)

    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)


@pytest.mark.parametrize('invalid', [False, True])
def test_new_issue_pr_observation_precedes_head_bound_publication(tmp_path, invalid):
    from coding_review_agent_loop.pr_head_sync import PrHeadObservationError
    runner = FakeRunner(claude_outputs=['Created PR.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->'])
    runner.branch_tip = 'b' * 40
    if invalid: runner.pr_payload['headRefOid'] = 'invalid'
    with pytest.raises(PrHeadObservationError):
        run_issue_loop(runner, issue_number=56, config=make_config(tmp_path))
    assert not runner.pr_payload.get('comments')
    assert not any(cmd[:3] == ['gh', 'pr', 'merge'] for cmd, _ in runner.commands)


def test_new_issue_pr_transient_convergence_binds_latest_context(tmp_path, monkeypatch):
    import coding_review_agent_loop.issue_loop as issue_loop
    runner = FakeRunner(claude_outputs=['Created PR.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->'])
    before = runner.pr_payload['headRefOid']
    runner.branch_tip = 'b' * 40
    original = runner.run

    def run(args, **kwargs):
        if args == ['sleep', '2']:
            runner.pr_payload.update(headRefOid='b' * 40, url='https://example.test/latest', title='Latest context')
        return original(args, **kwargs)

    runner.run = run
    metadata = []
    attach = issue_loop._attach_round_metadata

    def capture(body, record):
        metadata.append(record)
        return attach(body, record)

    monkeypatch.setattr(issue_loop, '_attach_round_metadata', capture)
    delegated = []
    monkeypatch.setattr(issue_loop, 'run_pr_loop', lambda *a, **k: delegated.append(k) or 0)
    assert run_issue_loop(runner, issue_number=56, config=make_config(tmp_path)) == 0
    assert delegated
    handoffs = [body for body in runner.comments if 'AGENT_ISSUE_PR_HANDOFF' in body]
    assert len(handoffs) == 1
    assert 'b' * 40 in handoffs[0] and 'https://example.test/latest' in handoffs[0]
    assert before not in handoffs[0]
    coder = [body for body in runner.comments if body.startswith('## Issue implementation')]
    assert len(coder) == 1
    assert metadata and all(record.subject == 'b' * 40 for record in metadata)


# ---------------------------------------------------------------------------
# Direct-mode retirement of a closed-unmerged handoff PR (#2212).
# ---------------------------------------------------------------------------

from coding_review_agent_loop.expected_closure import contract_hash
from coding_review_agent_loop.issue_pr_handoff import (
    IssuePrHandoffRetirement,
    format_issue_pr_handoff_comment,
    format_issue_pr_handoff_retirement_comment,
)
from coding_review_agent_loop.runner import CommandResult
from issue_loop_test_helpers import _provenance_pages

_RETIREMENT_TOKEN = "AGENT_ISSUE_PR_RETIREMENT"
_RESERVED_BRANCH_API = "repos/OWNER/REPO/branches/agent-loop%2Fmanaged-56"


def _handoff_comment(pr_number, stamp="2026-05-23T00:00:00Z"):
    return {
        "author": {"login": "bot"},
        "createdAt": stamp,
        "body": format_issue_pr_handoff_comment(
            issue_number=56,
            pr_number=pr_number,
            pr_url=f"https://github.com/OWNER/REPO/pull/{pr_number}",
            pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            flow="issue-implementation",
            plan_hash=None,
        ),
    }


def _retirement_comment(pr_number, stamp="2026-05-23T00:01:00Z"):
    return {
        "author": {"login": "bot"},
        "createdAt": stamp,
        "body": format_issue_pr_handoff_retirement_comment(
            IssuePrHandoffRetirement(
                issue_number=56,
                pr_number=pr_number,
                pr_url=f"https://github.com/OWNER/REPO/pull/{pr_number}",
                contract_hash=contract_hash((56,)),
            )
        ),
    }


def _pr_state(number, state):
    return {"state": state, "url": f"https://github.com/OWNER/REPO/pull/{number}",
            "body": "Fixes #56"}


def _retirements(runner):
    return [c["body"] for c in runner.issue_comments if _RETIREMENT_TOKEN in c["body"]]


def _handoffs_for(runner, pr_number):
    return [
        c["body"] for c in runner.issue_comments
        if "<!-- AGENT_ISSUE_PR_HANDOFF:" in c["body"]
        and f"handed off to PR #{pr_number}." in c["body"]
    ]


def _coder_turns(runner):
    return [i for i, (cmd, _cwd) in enumerate(runner.commands) if cmd[:2] == ["claude", "--print"]]


def _record_retirements_at_first_coder_turn(runner):
    """Snapshot posted retirement records when the coder is first invoked."""
    seen = []
    original = runner._record_command

    def record(args, cwd, **kwargs):
        if not seen and [str(a) for a in args[:2]] == ["claude", "--print"]:
            seen.append(len(_retirements(runner)))
        return original(args, cwd, **kwargs)

    runner._record_command = record
    return seen


def test_direct_rerun_retires_closed_handoff_then_starts_fresh_attempt(tmp_path):
    """Closed-unmerged #70: post its retirement, run the coder, hand off #77."""
    runner = FakeRunner(
        issue_comments=[_handoff_comment(70)],
        pr_payloads_by_number={70: _pr_state(70, "CLOSED")},
        claude_outputs=["Created PR.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->"],
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
    )
    at_coder = _record_retirements_at_first_coder_turn(runner)

    assert run_issue_loop(runner, issue_number=56, config=make_config(tmp_path)) == 0

    retirements = _retirements(runner)
    assert len(retirements) == 1
    assert "handoff to PR #70 retired" in retirements[0]
    assert "closed without merging" in retirements[0]
    assert _coder_turns(runner)
    assert at_coder == [1]
    assert len(_handoffs_for(runner, 77)) == 1
    assert not any(cmd[:3] == ["gh", "pr", "reopen"] for cmd, _cwd in runner.commands)
    assert not any(cmd[:3] == ["gh", "pr", "review"] and "70" in cmd for cmd, _cwd in runner.commands)


def test_direct_rerun_with_merged_handoff_refuses_without_retirement(tmp_path):
    runner = FakeRunner(
        issue_comments=[_handoff_comment(70)],
        pr_payloads_by_number={70: _pr_state(70, "MERGED")},
    )

    with pytest.raises(AgentLoopError, match=r"PR #70, which is MERGED, not OPEN"):
        run_issue_loop(runner, issue_number=56, config=make_config(tmp_path))

    assert not _retirements(runner)
    assert not _coder_turns(runner)


def test_direct_rerun_after_fresh_attempt_resumes_the_new_pr(tmp_path):
    runner = FakeRunner(
        issue_comments=[
            _handoff_comment(70),
            _retirement_comment(70),
            _handoff_comment(77, stamp="2026-05-23T00:02:00Z"),
        ],
        pr_payload={"body": "Fixes #56"},
        pr_payloads_by_number={70: _pr_state(70, "CLOSED")},
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
    )

    assert run_issue_loop(runner, issue_number=56, config=make_config(tmp_path)) == 0

    assert len(_retirements(runner)) == 1
    assert not _coder_turns(runner)
    assert any(cmd[:2] == ["codex", "exec"] for cmd, _cwd in runner.commands)


def test_direct_rerun_never_adopts_reopened_retired_pr_from_legacy_fallback(tmp_path):
    """Retire #70, hand off #77, reopen #70, close #77, rerun: #70 is refused."""
    runner = FakeRunner(
        issue_comments=[
            _handoff_comment(70),
            _retirement_comment(70),
            _handoff_comment(77, stamp="2026-05-23T00:02:00Z"),
        ],
        pr_payload={"state": "CLOSED", "body": "Fixes #56"},
        pr_payloads_by_number={70: _pr_state(70, "OPEN")},
        open_prs_payload=[{"number": 70, "body": "Fixes #56"}],
        pr_commit_pages=_provenance_pages(
            "Implement issue.\n\nAgent-Issue-Provenance: v1 repo=owner/repo issue=56 flow=direct"
        ),
    )
    before = len(runner.issue_comments)

    with pytest.raises(AgentLoopError, match=r"Open PR #70.*retired.*will\s+not adopt"):
        run_issue_loop(runner, issue_number=56, config=make_config(tmp_path))

    assert len(runner.issue_comments) == before
    assert not _handoffs_for(runner, 70)[1:]
    assert not any(
        "AGENT_PR_EXPECTED_CLOSING_ISSUES" in c.get("body", "")
        for c in runner.pr_payload.get("comments", [])
    )
    assert not _coder_turns(runner)
    assert not any(cmd[:2] == ["codex", "exec"] for cmd, _cwd in runner.commands)


def test_direct_rerun_after_interrupted_fresh_attempt_does_not_repost_retirement(tmp_path):
    runner = FakeRunner(
        issue_comments=[_handoff_comment(70), _retirement_comment(70)],
        pr_payloads_by_number={70: _pr_state(70, "CLOSED")},
        claude_outputs=["Created PR.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->"],
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
    )

    assert run_issue_loop(runner, issue_number=56, config=make_config(tmp_path)) == 0

    assert len(_retirements(runner)) == 1
    assert _coder_turns(runner)
    assert len(_handoffs_for(runner, 77)) == 1


def test_direct_rerun_after_interrupted_fresh_attempt_resumes_orphan_pr(tmp_path):
    """A fresh PR created before its handoff was posted is resumed, not duplicated."""
    runner = FakeRunner(
        issue_comments=[_handoff_comment(70), _retirement_comment(70)],
        pr_payload={"body": "Fixes #56"},
        pr_payloads_by_number={70: _pr_state(70, "CLOSED")},
        open_prs_payload=[{"number": 77, "body": "Fixes #56"}],
        pr_commit_pages=_provenance_pages(
            "Implement issue.\n\nAgent-Issue-Provenance: v1 repo=owner/repo issue=56 flow=direct"
        ),
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
    )

    assert run_issue_loop(runner, issue_number=56, config=make_config(tmp_path)) == 0

    assert len(_retirements(runner)) == 1
    assert not _coder_turns(runner)
    assert len(_handoffs_for(runner, 77)) == 1


class _ReservedBranchRunner(FakeRunner):
    """Answers the reserved managed-CI branch read with a scripted result."""

    branch_result = "exists"

    def run(self, args, **kwargs):
        cmd = [str(arg) for arg in args]
        if cmd[:3] == ["gh", "api", _RESERVED_BRANCH_API]:
            self.commands.append((cmd, kwargs.get("cwd")))
            if self.branch_result == "exists":
                return CommandResult(cmd, kwargs.get("cwd"), '{"name": "agent-loop/managed-56"}', "", 0)
            if self.branch_result == "absent":
                return CommandResult(
                    cmd, kwargs.get("cwd"), "", "gh: Branch not found (HTTP 404)", 1
                )
            return CommandResult(cmd, kwargs.get("cwd"), "", "gh: Server Error (HTTP 502)", 1)
        if any(_RESERVED_BRANCH_API in part for part in cmd):
            raise AssertionError(f"unexpected reserved-branch command {cmd}")
        return super().run(args, **kwargs)


def _managed_config(tmp_path):
    return make_config(
        tmp_path, managed_ci=True, managed_ci_pr_mode=True,
        managed_ci_trusted_actor="agent-loop", allow_unprotected_managed_ci=True,
    )


@pytest.mark.parametrize("branch_result,problem", [
    ("exists", "still exists"),
    ("unreadable", "could not be checked"),
])
def test_managed_fresh_attempt_refuses_while_reserved_branch_is_occupied(
    tmp_path, branch_result, problem
):
    runner = _ReservedBranchRunner(
        issue_comments=[_handoff_comment(70)],
        pr_payloads_by_number={70: _pr_state(70, "CLOSED")},
    )
    runner.branch_result = branch_result

    with pytest.raises(
        AgentLoopError, match=rf"`agent-loop/managed-56` {problem}.*PR #70.*delete the branch"
    ):
        run_issue_loop(runner, issue_number=56, config=_managed_config(tmp_path))

    assert not _retirements(runner)
    assert not _coder_turns(runner)
    assert not any(
        cmd[:2] == ["git", "push"] or (cmd[:2] == ["gh", "api"] and "DELETE" in cmd)
        for cmd, _cwd in runner.commands
    )


def test_managed_fresh_attempt_proceeds_once_reserved_branch_is_deleted(tmp_path, monkeypatch):
    import coding_review_agent_loop.issue_loop as issue_loop

    monkeypatch.setattr(issue_loop, "preflight_managed_ci_creation", lambda *a, **k: None)
    runner = _ReservedBranchRunner(
        issue_comments=[_handoff_comment(70)],
        pr_payloads_by_number={70: _pr_state(70, "CLOSED")},
        claude_outputs=["Created something.\n<!-- AGENT_STATE: blocking -->"],
    )
    runner.branch_result = "absent"
    at_coder = _record_retirements_at_first_coder_turn(runner)
    at_branch_read = []
    original = runner.run

    def run(args, **kwargs):
        if [str(a) for a in args[:3]] == ["gh", "api", _RESERVED_BRANCH_API]:
            at_branch_read.append(len(_retirements(runner)))
        return original(args, **kwargs)

    runner.run = run

    # The coder reports no PR, so the run stops after the coder turn.
    with pytest.raises(AgentLoopError, match="valid PR"):
        run_issue_loop(runner, issue_number=56, config=_managed_config(tmp_path))

    assert len(_retirements(runner)) == 1
    assert _coder_turns(runner)
    assert at_branch_read == [0]
    assert at_coder == [1]


# --- --keep-issue-open (#2271) ---------------------------------------------------------


def _pr_contracts(runner):
    from coding_review_agent_loop.pr_contract import PR_EXPECTED_CLOSING_MARKER_RE, decode_pr_contract

    return [
        decode_pr_contract(match.group(1))
        for comment in runner.pr_payload["comments"]
        for match in PR_EXPECTED_CLOSING_MARKER_RE.finditer(comment["body"])
    ]


def _latest_handoff(runner):
    from types import SimpleNamespace

    from coding_review_agent_loop.issue_pr_handoff import find_latest_issue_pr_handoff

    return find_latest_issue_pr_handoff(
        [SimpleNamespace(body=c["body"]) for c in runner.issue_comments],
        issue_number=56, repo="OWNER/REPO",
    )


def _keep_open_direct_runner(body):
    return FakeRunner(
        claude_outputs=["Created PR.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->"],
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
        pr_payload={"body": body},
    )


@pytest.mark.parametrize("body,additions", [("Refs #56", None), ("Refs #56\n\nCloses #90", (90,))])
def test_direct_keep_open_run_accepts_refs_and_records_the_choice(tmp_path, capsys, body, additions):
    runner = _keep_open_direct_runner(body)
    config = make_config(
        tmp_path, keep_open_issue_number=56, expected_closing_issue_ids=additions
    )

    assert run_issue_loop(runner, issue_number=56, config=config) == 0

    expected = additions or ()
    contracts, handoff = _pr_contracts(runner), _latest_handoff(runner)
    assert [(c.expected_closing_issue_ids, c.primary_issue_kept_open) for c in contracts] == [
        (expected, True)
    ]
    assert (handoff.expected_closing_issue_ids, handoff.primary_issue_kept_open) == (expected, True)
    coder = next(cmd[-1] for cmd, _cwd in runner.commands if cmd[:2] == ["claude", "--print"])
    assert "Issue #56 must stay open" in coder and "`Refs #56`" in coder
    assert "closing phrase targeting issue #56" not in coder
    reviewer = next(cmd[-1] for cmd, _cwd in runner.commands if cmd[:2] == ["codex", "exec"])
    assert "intentionally leaves issue #56 open" in reviewer
    assert not any(cmd[:3] == ["gh", "issue", "close"] for cmd, _cwd in runner.commands)
    assert "Issue #56 stays open: PR #77 only refers to it." in capsys.readouterr().out


@pytest.mark.parametrize("body", ["Fixes #56", "Refs #56\n\nresolves #56", "Part of the work."])
def test_direct_keep_open_run_refuses_a_closing_or_missing_reference(tmp_path, body):
    runner = _keep_open_direct_runner(body)

    with pytest.raises(AgentLoopError, match=r"`Refs #56`.*do not create another PR"):
        run_issue_loop(
            runner, issue_number=56, config=make_config(tmp_path, keep_open_issue_number=56)
        )

    assert len(_coder_turns(runner)) == 1
    assert _pr_contracts(runner) == [] and _latest_handoff(runner) is None
    assert not any(cmd[:2] == ["codex", "exec"] for cmd, _cwd in runner.commands)


@pytest.mark.parametrize("argv,problem", [
    (["--expected-closing-issue", "56"], "contradict each other"),
    (["--plan-first"], "no effect on a plan-only run"),
    (["--plan-first", "--plan-execution-mode", "decompose-only"], "decompose-only"),
    (["--plan-first", "--plan-execution-mode", "implement-by-phase"], "implement-by-phase"),
    (["--plan-first", "--implement-after-approval", "--materialize-split-issues"],
     "--materialize-split-issues"),
    (["--plan-first", "--implement-after-approval", "--split-stage", "1"], "--split-stage"),
])
def test_keep_open_refuses_unsupported_cli_combinations(monkeypatch, capsys, tmp_path, argv, problem):
    import coding_review_agent_loop.cli as cli

    monkeypatch.setattr(
        cli, "run_issue_loop", lambda *a, **k: pytest.fail("the run must not start")
    )
    status = cli.main([
        "issue", "56", "--repo", "OWNER/REPO", "--claude-dir", str(tmp_path),
        "--codex-dir", str(tmp_path), "--keep-issue-open", *argv,
    ])
    assert status != 0
    error = capsys.readouterr().err
    assert problem in error and "--keep-issue-open" in error


def test_keep_open_flag_maps_to_the_issue_number_and_exists_only_for_issue_runs():
    from coding_review_agent_loop.cli import build_parser

    parser = build_parser()
    assert parser.parse_args(["issue", "56", "--keep-issue-open"]).keep_issue_open is True
    assert parser.parse_args(["issue", "56"]).keep_issue_open is False
    with pytest.raises(SystemExit):
        parser.parse_args(["pr", "77", "--keep-issue-open"])


def test_keep_open_refuses_a_staged_child_before_any_agent(tmp_path):
    runner = FakeRunner(
        issue_payload={"body": "Child phase issue for parent #55: staged implementation."}
    )
    with pytest.raises(AgentLoopError, match="staged child of issue #55"):
        run_issue_loop(
            runner, issue_number=56, config=make_config(tmp_path, keep_open_issue_number=56)
        )
    assert runner.comments == [] and not _coder_turns(runner)


def test_keep_open_refuses_a_plan_resolved_as_staged_and_creates_no_child(tmp_path):
    from agent_loop_helpers import structured_plan_state

    runner = FakeRunner(
        claude_outputs=[structured_plan_state(summary="Add schema helpers.")],
        codex_outputs=["Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"],
    )
    config = make_config(
        tmp_path, plan_execution_mode="implement-by-phase", keep_open_issue_number=56
    )
    with pytest.raises(AgentLoopError, match="resolves to staged delivery.*No child issue was created"):
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    assert runner.issues == []
    assert len(_coder_turns(runner)) == 1


def test_recovery_commands_keep_the_flag_for_issue_reruns_only(tmp_path):
    import shlex

    from coding_review_agent_loop.cli import build_parser
    from coding_review_agent_loop.managed_ci_recovery_commands import _render_recovery_command

    config = make_config(tmp_path, invocation_argv=(
        "agent-loop", "issue", "56", "--repo", "OWNER/REPO", "--keep-issue-open",
    ))
    issue = _render_recovery_command(config, target="issue", identifier=56, managed_ci=False)
    assert build_parser().parse_args(shlex.split(issue)[1:]).keep_issue_open is True
    pr = _render_recovery_command(config, target="pr", identifier=77, managed_ci=False)
    assert "--keep-issue-open" not in pr
    build_parser().parse_args(shlex.split(pr)[1:])
