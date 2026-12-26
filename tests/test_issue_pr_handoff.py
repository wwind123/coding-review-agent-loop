import base64

import pytest

from coding_review_agent_loop.errors import AgentLoopError
from coding_review_agent_loop.github import (
    IssueComment,
    IssueContext,
    PullRequestMetadata,
    find_open_pr_closing_issue,
    read_pull_request_commit_metadata,
)
from coding_review_agent_loop.issue_pr_provenance import (
    IssuePrProvenanceScope,
    compare_issue_pr_provenance,
    format_issue_pr_provenance,
    parse_issue_pr_provenance_messages,
)
from coding_review_agent_loop.issue_pr_handoff import (
    _decode_issue_pr_handoff_metadata,
    _encode_issue_pr_handoff_metadata,
    _validate_issue_pr_handoff_url,
    IssuePrHandoffMetadata,
    find_latest_issue_pr_handoff,
    format_issue_pr_handoff_comment,
    require_pr_metadata_for_handoff,
)
from agent_loop_helpers import FakeRunner, make_config, structured_plan_state
import coding_review_agent_loop.panel_evidence as panel_evidence
import coding_review_agent_loop.pr_loop as pr_loop_module
import coding_review_agent_loop.pr_loop_support as pr_loop_support_module
from agent_loop_helpers import patch_attr_in


def _staged_plan_checkpoint(binding, names, primary, round_number=1):
    """A primary-then-panel planning checkpoint with complete scheduler metadata."""
    from coding_review_agent_loop.plan_review_scheduling import PlanCandidateKey, make_plan_contract
    from coding_review_agent_loop.round_metadata import (
        PostedRoundMetadata,
        _attach_round_metadata,
    )

    return _attach_round_metadata("Plan scheduling checkpoint.", PostedRoundMetadata(
        flow="plan", role="summary", agent="Orchestrator", round_number=round_number,
        subject="plan", seat_binding=binding, phase="scheduler-prelaunch",
        scheduler_contract=make_plan_contract(names, "primary-then-panel", primary).as_dict(),
        scheduler_obligation_digest="0" * 16,
        scheduler_selected_reviewers=(primary,),
        scheduler_paused_reviewers=tuple((name, "panel") for name in names if name != primary),
        scheduler_reasons=("primary gate",),
        scheduler_final_sweep=False,
        scheduler_force_full=False,
        scheduler_calls_avoided=0,
        scheduler_phase="primary",
        scheduler_primary_reviewer=primary,
        plan_candidate_key=PlanCandidateKey(
            subject="plan", aggregate_plan_identity="aggregate",
            execution_strategy_identity="strategy", risk_test_matrix_identity="matrix",
            surfaced_requirement_id_digest="requirements",
        ).as_dict(),
    ))


def test_named_plan_handoff_board_rule_records_changes_instead_of_refusing(tmp_path):
    """#1373: a changed model or seat set is an operator reconfiguration."""
    from dataclasses import replace
    from types import SimpleNamespace
    from coding_review_agent_loop.plan_verification import derive_plan_verification_context
    from coding_review_agent_loop.reviewer_seats import (
        ReviewerSeat, SeatAgent, resolve_plan_handoff_board, reviewer_seat_binding,
    )
    from coding_review_agent_loop.round_metadata import (
        PostedRoundMetadata,
        _attach_round_metadata,
    )

    flash = SeatAgent(ReviewerSeat("flash", "antigravity", ("Model A",)), tmp_path / "flash")
    opus = SeatAgent(ReviewerSeat("opus", "antigravity", ("Model B",)), tmp_path / "opus")
    config = make_config(
        tmp_path, reviewer=(flash, opus), reviewer_seats=(flash, opus),
        plan_review_policy="primary-then-panel", primary_plan_reviewer=opus,
    )
    binding = reviewer_seat_binding(config)
    comments = [
        SimpleNamespace(body=_attach_round_metadata("Plan.", PostedRoundMetadata(
            flow="plan", role="coder", agent="Claude", round_number=1,
            subject="plan", canonical_plan="Plan.", seat_binding=binding,
        ))),
        SimpleNamespace(body=_staged_plan_checkpoint(binding, ("flash", "opus"), "opus")),
    ]
    plan = derive_plan_verification_context(comments, issue_number=56)
    assert plan.effective_reviewers == ("flash", "opus")
    assert plan.policy == "primary-then-panel" and plan.primary_reviewer == "opus"
    assert plan.signed_authorization is None

    unchanged = resolve_plan_handoff_board(config, plan)
    assert unchanged.inherited and not unchanged.changed

    changed_opus = SeatAgent(ReviewerSeat("opus", "antigravity", ("Model C",)), tmp_path / "opus")
    changed_model = resolve_plan_handoff_board(replace(
        config, reviewer=(flash, changed_opus), reviewer_seats=(flash, changed_opus),
        primary_plan_reviewer=changed_opus,
    ), plan)
    assert changed_model.inherited
    assert (changed_model.added, changed_model.removed) == ((), ())
    ((before, after),) = changed_model.binding_changes
    assert (before.seat_id, before.model_chain, after.model_chain) == (
        "opus", ("Model B",), ("Model C",),
    )

    other = SeatAgent(ReviewerSeat("other", "codex", ("gpt-6-sol",)), tmp_path / "other")
    added = resolve_plan_handoff_board(replace(
        config, reviewer=(flash, opus, other), reviewer_seats=(flash, opus, other),
    ), plan)
    assert not added.inherited
    assert added.added == ("other",) and added.removed == ()
    assert tuple(added.config.reviewer) == (flash, opus, other)

    plain = resolve_plan_handoff_board(replace(
        config, reviewer=("codex",), reviewer_seats=(), plan_review_policy="all-reviewers",
        primary_plan_reviewer=None,
    ), plan)
    assert not plain.inherited
    assert plain.added == ("Codex",) and plain.removed == ("flash", "opus")


def test_named_plan_handoff_applies_signed_outage_and_restoration(tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from coding_review_agent_loop.board_amendment import (
        collect_reviewer_board_amendments, format_reviewer_board_amendment_comment,
    )
    from coding_review_agent_loop.plan_review_scheduling import PlanCandidateKey, make_plan_contract
    from coding_review_agent_loop.reviewer_seats import (
        ReviewerSeat, SeatAgent, reconcile_plan_handoff_board, reviewer_seat_binding,
    )
    from coding_review_agent_loop.round_metadata import (
        PostedRoundMetadata,
        _attach_round_metadata,
    )

    seats = tuple(
        SeatAgent(ReviewerSeat(name, backend, (model,)), tmp_path / name)
        for name, backend, model in (
            ("primary", "codex", "gpt-6-sol"),
            ("flash", "antigravity", "Model A"),
            ("opus", "antigravity", "Model B"),
            ("other", "claude", "claude-sonnet"),
        )
    )
    config = make_config(
        tmp_path, reviewer=seats, reviewer_seats=seats,
        plan_review_policy="primary-then-panel", primary_plan_reviewer=seats[0],
    )
    board = tuple(str(seat) for seat in seats)
    binding = reviewer_seat_binding(config)

    def checkpoint(round_number, names, digest=None):
        return _attach_round_metadata("Plan scheduling checkpoint.", PostedRoundMetadata(
            flow="plan", role="summary", agent="Orchestrator", round_number=round_number,
            subject="plan", seat_binding=binding, phase="scheduler-prelaunch",
            scheduler_contract=make_plan_contract(
                names, "primary-then-panel", "primary",
            ).as_dict(),
            scheduler_obligation_digest="0" * 16,
            scheduler_selected_reviewers=("primary",),
            scheduler_paused_reviewers=tuple((name, "panel") for name in names if name != "primary"),
            scheduler_reasons=("primary gate",),
            scheduler_final_sweep=False,
            scheduler_force_full=False,
            scheduler_calls_avoided=0,
            scheduler_phase="primary",
            scheduler_primary_reviewer="primary",
            plan_candidate_key=PlanCandidateKey(
                subject="plan", aggregate_plan_identity="aggregate",
                execution_strategy_identity="strategy", risk_test_matrix_identity="matrix",
                surfaced_requirement_id_digest="requirements",
            ).as_dict(),
            reviewer_board_amendment_digest=digest,
        ))

    removal = format_reviewer_board_amendment_comment(
        flow="plan", issue=56, pr_number=None,
        original_required_reviewers=board, policy="primary-then-panel",
        primary_reviewer="primary", removed_reviewers=("flash", "opus"),
        effective_from_round=2, rationale="Shared account outage.",
    )
    (removed,) = collect_reviewer_board_amendments(
        [SimpleNamespace(body=removal)], flow="plan", issue_number=56,
    )
    comments = [
        SimpleNamespace(body=checkpoint(1, board)),
        SimpleNamespace(body=removal),
        SimpleNamespace(body=checkpoint(2, ("primary", "other"), removed.digest)),
    ]
    reduced = reconcile_plan_handoff_board(config, comments, 56)
    assert tuple(str(seat) for seat in reduced.reviewer) == ("primary", "other")
    assert reviewer_seat_binding(reduced) == binding
    # A direct PR invocation uses its default plan flags, even when the
    # approved issue plan selected a named primary.
    direct_pr = replace(config, plan_review_policy="all-reviewers", primary_plan_reviewer=None)
    reduced_from_pr = reconcile_plan_handoff_board(direct_pr, comments, 56)
    assert tuple(str(seat) for seat in reduced_from_pr.reviewer) == ("primary", "other")
    assert reviewer_seat_binding(reduced_from_pr) == binding

    restoration = format_reviewer_board_amendment_comment(
        flow="plan", issue=56, pr_number=None,
        original_required_reviewers=("primary", "other"),
        policy="primary-then-panel", primary_reviewer="primary",
        removed_reviewers=(), restored_reviewers=("flash", "opus"),
        effective_from_round=3, rationale="Shared account recovered.",
    )
    (restored,) = collect_reviewer_board_amendments(
        [SimpleNamespace(body=restoration)], flow="plan", issue_number=56,
    )
    comments.extend([
        SimpleNamespace(body=restoration),
        SimpleNamespace(body=checkpoint(3, board, restored.digest)),
    ])
    full = reconcile_plan_handoff_board(config, comments, 56)
    assert tuple(str(seat) for seat in full.reviewer) == board


def test_named_staged_handoff_uses_parent_board_when_child_has_unrelated_plan(tmp_path):
    from agent_loop_helpers import structured_pr_review
    from coding_review_agent_loop.cli import run_pr_loop
    from coding_review_agent_loop.plan_review_scheduling import make_plan_contract
    from coding_review_agent_loop.reviewer_seats import ReviewerSeat, SeatAgent, reviewer_seat_binding
    from coding_review_agent_loop.round_metadata import (
        PostedRoundMetadata,
        _attach_round_metadata,
    )
    from coding_review_agent_loop.round_state import (
        make_approved_plan_context,
    )

    seats = tuple(
        SeatAgent(ReviewerSeat(name, "antigravity", (model,)), tmp_path / name)
        for name, model in (("flash", "Model A"), ("opus", "Model B"))
    )
    config = make_config(
        tmp_path, reviewer=seats, reviewer_seats=seats, pre_review_tests=False,
    )
    approved = make_approved_plan_context("Parent approved plan.")
    binding = reviewer_seat_binding(config)

    def plan_comments(plan, board, record_binding):
        candidate = _attach_round_metadata(plan, PostedRoundMetadata(
            flow="plan", role="coder", agent="Claude", round_number=1,
            subject="plan", canonical_plan=plan, seat_binding=record_binding,
        ))
        checkpoint = _attach_round_metadata("Plan scheduling checkpoint.", PostedRoundMetadata(
            flow="plan", role="summary", agent="Orchestrator", round_number=1,
            subject="plan", seat_binding=record_binding,
            scheduler_contract=make_plan_contract(board, "all-reviewers", None).as_dict(),
        ))
        return [
            {"body": body, "author": {"login": "bot"},
             "createdAt": f"2026-05-23T00:00:0{index}Z", "id": index}
            for index, body in enumerate((candidate, checkpoint), start=1)
        ]

    parent_comments = plan_comments(approved.canonical_text, ("flash", "opus"), binding)
    child_comments = plan_comments("Unrelated child plan.", ("other",), {
        "version": 1, "seats": [{"id": "other", "backend": "codex",
                                "model_chain": ["gpt-6-sol"], "effort": None}],
    })
    runner = FakeRunner(
        issue_payloads_by_number={55: {"number": 55}, 56: {"number": 56}},
        issue_comments_by_number={55: parent_comments, 56: child_comments},
        antigravity_outputs=[
            structured_pr_review(reviewer=f"{name} (Google Antigravity: {model})")
            for name, model in (("flash", "Model A"), ("opus", "Model B"))
        ],
    )
    child = IssueContext(56, config.repo, "Child", "Child body", None, ())
    parent = IssueContext(55, config.repo, "Parent", "Parent body", None, ())
    assert run_pr_loop(
        runner, pr_number=77, config=config, issue_context=child,
        parent_issue_context=parent, approved_plan_context=approved,
    ) == 0
    assert len([command for command, _ in runner.commands if command[0] == "agy"]) == 2
    reviews = [comment for comment in runner.comments if "**Review verdict:**" in comment]
    assert len(reviews) == 2
    assert any("flash" in comment for comment in reviews)
    assert any("opus" in comment for comment in reviews)

    assert run_pr_loop(
        runner, pr_number=77, config=config, issue_context=child,
        parent_issue_context=parent, approved_plan_context=approved,
    ) == 0
    assert len([command for command, _ in runner.commands if command[0] == "agy"]) == 2
    assert len([comment for comment in runner.comments if "**Review verdict:**" in comment]) == 2


# --- Per-invocation PR boards at issue-to-PR handoff (#1373) ----------------

_AGENT_COMMANDS = {"codex", "claude", "agy"}


def _seat(tmp_path, name, backend, model, effort=None):
    from coding_review_agent_loop.reviewer_seats import ReviewerSeat, SeatAgent

    return SeatAgent(ReviewerSeat(name, backend, (model,), effort), tmp_path / name)


def _named_config(tmp_path, seats, **overrides):
    overrides.setdefault("pre_review_tests", False)
    return make_config(tmp_path, reviewer=tuple(seats), reviewer_seats=tuple(seats), **overrides)


def _named_plan_comments(approved, plan_config, *, removed=(), restored=False, issue=56):
    """An approved named plan: candidate, round-1 checkpoint, signed board links."""
    from types import SimpleNamespace
    from coding_review_agent_loop.agents.registry import agent_display_name
    from coding_review_agent_loop.board_amendment import (
        collect_reviewer_board_amendments, format_reviewer_board_amendment_comment,
    )
    from coding_review_agent_loop.plan_review_scheduling import make_plan_contract
    from coding_review_agent_loop.reviewer_seats import reviewer_seat_binding
    from coding_review_agent_loop.round_metadata import (
        PostedRoundMetadata,
        _attach_round_metadata,
    )

    binding = reviewer_seat_binding(plan_config)
    board = tuple(agent_display_name(seat) for seat in plan_config.reviewer)

    def checkpoint(round_number, names, digest=None):
        return _attach_round_metadata("Plan scheduling checkpoint.", PostedRoundMetadata(
            flow="plan", role="summary", agent="Orchestrator", round_number=round_number,
            subject="plan", seat_binding=binding,
            scheduler_contract=make_plan_contract(names, "all-reviewers", None).as_dict(),
            reviewer_board_amendment_digest=digest,
        ))

    def signed(text):
        (amendment,) = collect_reviewer_board_amendments(
            [SimpleNamespace(body=text)], flow="plan", issue_number=issue,
        )
        return amendment.digest

    bodies = [
        _attach_round_metadata(approved.canonical_text, PostedRoundMetadata(
            flow="plan", role="coder", agent="Claude", round_number=1,
            subject="plan", canonical_plan=approved.canonical_text, seat_binding=binding,
            # Versioned dispositions (empty): a keyless approval needs them (#1377).
            raw_structured_coder_response=structured_plan_state(),
        )),
        checkpoint(1, board),
    ]
    if removed:
        reduced = tuple(name for name in board if name not in removed)
        removal = format_reviewer_board_amendment_comment(
            flow="plan", issue=issue, pr_number=None, original_required_reviewers=board,
            policy="all-reviewers", primary_reviewer=None, removed_reviewers=tuple(removed),
            effective_from_round=2, rationale="Backend quota exhausted.",
        )
        bodies += [removal, checkpoint(2, reduced, signed(removal))]
        if restored:
            restoration = format_reviewer_board_amendment_comment(
                flow="plan", issue=issue, pr_number=None, original_required_reviewers=reduced,
                policy="all-reviewers", primary_reviewer=None, removed_reviewers=(),
                restored_reviewers=tuple(removed), effective_from_round=3,
                rationale="Backend quota recovered.",
            )
            bodies += [restoration, checkpoint(3, board, signed(restoration))]
    return [
        {"body": body, "author": {"login": "bot"},
         "createdAt": f"2026-05-23T00:00:{index:02d}Z", "id": index}
        for index, body in enumerate(bodies, start=1)
    ]


def _review(agent, config, **kwargs):
    from agent_loop_helpers import structured_pr_review
    from coding_review_agent_loop.agents.registry import agent_signature

    return structured_pr_review(reviewer=agent_signature(agent, config), **kwargs)


def _handoff_run(pr_config, approved, issue_comments, runner=None, **outputs):
    from coding_review_agent_loop.cli import run_pr_loop

    runner = runner or FakeRunner(
        issue_payloads_by_number={56: {"number": 56}},
        issue_comments_by_number={56: issue_comments},
        **outputs,
    )
    issue = IssueContext(56, pr_config.repo, "Issue", "Body", None, ())
    result = run_pr_loop(
        runner, pr_number=77, config=pr_config, issue_context=issue,
        approved_plan_context=approved,
    )
    return result, runner


def _audits(runner):
    from coding_review_agent_loop.plan_verification import BOARD_CHANGE_AUDIT_HEADING

    return [comment for comment in runner.comments if BOARD_CHANGE_AUDIT_HEADING in comment]


def _agent_commands(runner):
    return [command for command, _cwd in runner.commands if command[0] in _AGENT_COMMANDS]


def _opus_plan(tmp_path):
    from coding_review_agent_loop.round_state import make_approved_plan_context

    seats = (
        _seat(tmp_path, "sol", "codex", "gpt-6.1-sol", "medium"),
        _seat(tmp_path, "flash", "gemini", "gemini-3.5-flash"),
        _seat(tmp_path, "opus-low", "antigravity", "Claude Opus 5.5 (Low)"),
    )
    approved = make_approved_plan_context("Approved named plan for #1373.")
    return seats, approved


def test_named_plan_hands_off_to_plain_board_with_one_audit_record(tmp_path):
    """handoff-named-to-plain and handoff-resume-idempotent."""
    seats, approved = _opus_plan(tmp_path)
    plan_comments = _named_plan_comments(approved, _named_config(tmp_path, seats))
    pr_config = make_config(
        tmp_path, reviewer=("codex", "claude", "antigravity"), pre_review_tests=False,
    )
    runner = FakeRunner(
        issue_payloads_by_number={56: {"number": 56}},
        issue_comments_by_number={56: plan_comments},
        codex_outputs=[_review("codex", pr_config)],
    )
    # The first attempt runs out of scripted reviewers after Codex: round 1 is
    # partially run with the audit record already posted.
    with pytest.raises(AgentLoopError):
        _handoff_run(pr_config, approved, plan_comments, runner=runner)
    (audit,) = _audits(runner)
    assert "- Reason: operator-reconfigured" in audit
    assert "- Effective round: 1" in audit
    assert "sol (codex: gpt-6.1-sol, effort medium)" in audit
    assert "opus-low (antigravity: Claude Opus 5.5 (Low))" in audit
    assert "- Added reviewer(s): Codex, Claude, Antigravity" in audit
    assert "- Removed reviewer(s): sol, flash, opus-low" in audit
    # The record is orchestrator text, not a signed amendment or requirement.
    from types import SimpleNamespace
    from coding_review_agent_loop.board_amendment import collect_reviewer_board_amendments
    assert collect_reviewer_board_amendments(
        [SimpleNamespace(body=audit)], flow="pr", pr_number=77,
    ) == ()
    assert "<!--" not in audit
    # Round 1 went to the new board; nothing was refused.
    assert [command[0] for command in _agent_commands(runner)][:1] == ["codex"]

    runner.claude_outputs = [_review("claude", pr_config)]
    runner.antigravity_outputs = [_review("antigravity", pr_config)]
    result, _ = _handoff_run(pr_config, approved, plan_comments, runner=runner)
    assert result == 0
    assert len(_audits(runner)) == 1
    # Every PR reviewer approved the PR itself; no plan approval stood in.
    reviews = [comment for comment in runner.comments if "**Review verdict:**" in comment]
    assert len(reviews) == 3
    assert {command[0] for command in _agent_commands(runner)} == _AGENT_COMMANDS

    result, _ = _handoff_run(pr_config, approved, plan_comments, runner=runner)
    assert result == 0
    assert len(_audits(runner)) == 1


def test_named_plan_handoff_with_changed_seat_model_lists_only_the_binding_change(tmp_path):
    """handoff-model-change."""
    seats, approved = _opus_plan(tmp_path)
    plan_comments = _named_plan_comments(approved, _named_config(tmp_path, seats))
    remodeled = _seat(tmp_path, "opus-low", "antigravity", "Claude Opus 5.5 (High)")
    pr_config = _named_config(tmp_path, (seats[0], seats[1], remodeled))
    result, runner = _handoff_run(
        pr_config, approved, plan_comments,
        codex_outputs=[_review(seats[0], pr_config)],
        gemini_outputs=[_review(seats[1], pr_config)],
        antigravity_outputs=[_review(remodeled, pr_config)],
    )
    assert result == 0
    (audit,) = _audits(runner)
    assert (
        "- Binding change(s): opus-low (antigravity: Claude Opus 5.5 (Low)) -> "
        "opus-low (antigravity: Claude Opus 5.5 (High))"
    ) in audit
    assert "- Added reviewer(s): none" in audit and "- Removed reviewer(s): none" in audit
    # The re-modeled seat reviewed the PR head on its new model.
    agy = [command for command in _agent_commands(runner) if command[0] == "agy"]
    assert any("Claude Opus 5.5 (High)" in " ".join(command) for command in agy)
    assert not any("Claude Opus 5.5 (Low)" in " ".join(command) for command in agy)


def test_unchanged_handoff_board_posts_no_audit_record(tmp_path):
    """handoff-unchanged, for a named and a plain plan board."""
    from agent_loop_helpers import approved_plan_comments
    from coding_review_agent_loop.round_state import make_approved_plan_context

    seats, approved = _opus_plan(tmp_path)
    pr_config = _named_config(tmp_path, seats)
    result, runner = _handoff_run(
        pr_config, approved, _named_plan_comments(approved, pr_config),
        codex_outputs=[_review(seats[0], pr_config)],
        gemini_outputs=[_review(seats[1], pr_config)],
        antigravity_outputs=[_review(seats[2], pr_config)],
    )
    assert result == 0
    assert _audits(runner) == []

    plain_plan = "Approved plain plan."
    plain_config = make_config(tmp_path, reviewer=("codex",), pre_review_tests=False)
    result, runner = _handoff_run(
        plain_config, make_approved_plan_context(plain_plan),
        approved_plan_comments(plain_plan),
        codex_outputs=[_review("codex", plain_config)],
    )
    assert result == 0
    assert _audits(runner) == []


def test_plain_plan_hands_off_to_a_named_pr_board(tmp_path):
    from agent_loop_helpers import approved_plan_comments
    from coding_review_agent_loop.round_state import make_approved_plan_context

    plan = "Approved plain plan."
    seat = _seat(tmp_path, "sol", "codex", "gpt-6.1-sol", "medium")
    pr_config = _named_config(tmp_path, (seat,))
    result, runner = _handoff_run(
        pr_config, make_approved_plan_context(plan), approved_plan_comments(plan),
        codex_outputs=[_review(seat, pr_config)],
    )
    assert result == 0
    (audit,) = _audits(runner)
    assert "- Plan board: Codex (codex)" in audit
    assert "- Added reviewer(s): sol" in audit


@pytest.mark.parametrize("restored", [False, True])
def test_signed_plan_removal_carries_over_under_the_floor(tmp_path, restored):
    """handoff-signed-plan-carryover with --min-reviewers 2."""
    seats, approved = _opus_plan(tmp_path)
    plan_comments = _named_plan_comments(
        approved, _named_config(tmp_path, seats), removed=("opus-low",), restored=restored,
    )
    pr_config = _named_config(tmp_path, seats, min_reviewers=2)
    expected = seats if restored else seats[:2]
    result, runner = _handoff_run(
        pr_config, approved, plan_comments,
        codex_outputs=[_review(seats[0], pr_config)],
        gemini_outputs=[_review(seats[1], pr_config)],
        antigravity_outputs=[_review(seat, pr_config) for seat in expected[2:]],
    )
    assert result == 0
    assert _audits(runner) == []
    agy = " ".join(" ".join(command) for command in _agent_commands(runner) if command[0] == "agy")
    assert ("Claude Opus 5.5 (Low)" in agy) is restored
    reviews = [comment for comment in runner.comments if "**Review verdict:**" in comment]
    assert len(reviews) == len(expected)

    # A different one-reviewer board is the operator's choice, not the signed
    # board: the floor refuses it before any post or agent.
    one = make_config(tmp_path, reviewer=("codex",), pre_review_tests=False, min_reviewers=2)
    runner = FakeRunner(
        issue_payloads_by_number={56: {"number": 56}},
        issue_comments_by_number={56: plan_comments},
    )
    with pytest.raises(AgentLoopError, match="1 reviewer\\(s\\) is below the floor of 2"):
        _handoff_run(one, approved, plan_comments, runner=runner)
    assert runner.comments == []
    assert _agent_commands(runner) == []


def _three_provider_plan(tmp_path):
    from coding_review_agent_loop.round_state import make_approved_plan_context

    seats = (
        _seat(tmp_path, "a", "codex", "gpt-6.1-sol", "medium"),
        _seat(tmp_path, "b", "claude", "claude-opus-5-5", "medium"),
        _seat(tmp_path, "c", "antigravity", "Gemini 3.5 Pro"),
    )
    return seats, make_approved_plan_context("Approved three-provider plan.")


@pytest.mark.parametrize("repeat_original", [True, False])
def test_signed_plan_reduction_excuses_only_the_measures_it_lowered(tmp_path, repeat_original):
    """handoff-signed-exception-binding-swap."""
    seats, approved = _three_provider_plan(tmp_path)
    plan_comments = _named_plan_comments(
        approved, _named_config(tmp_path, seats), removed=("c",),
    )
    floor = {"min_reviewers": 3, "min_distinct_providers": 2}
    configured = seats if repeat_original else seats[:2]
    pr_config = _named_config(tmp_path, configured, **floor)
    result, runner = _handoff_run(
        pr_config, approved, plan_comments,
        codex_outputs=[_review(seats[0], pr_config)],
        claude_outputs=[_review(seats[1], pr_config)],
    )
    assert result == 0
    assert _audits(runner) == []
    assert {command[0] for command in _agent_commands(runner)} == {"codex", "claude"}

    swapped_b = _seat(tmp_path, "b", "codex", "gpt-6.1-flash", "medium")
    swapped = (seats[0], swapped_b, seats[2]) if repeat_original else (seats[0], swapped_b)
    runner = FakeRunner(
        issue_payloads_by_number={56: {"number": 56}},
        issue_comments_by_number={56: plan_comments},
    )
    with pytest.raises(AgentLoopError, match="1 distinct provider\\(s\\) is below the floor of 2"):
        _handoff_run(_named_config(tmp_path, swapped, **floor), approved, plan_comments, runner=runner)
    assert runner.comments == []
    assert _agent_commands(runner) == []


@pytest.mark.parametrize(
    ("floor", "message"),
    [
        ({"min_reviewers": 3}, "2 reviewer\\(s\\) is below the floor of 3"),
        ({"min_distinct_providers": 3}, "2 distinct provider\\(s\\) is below the floor of 3"),
    ],
)
def test_unamended_plan_board_gets_no_floor_exception(tmp_path, floor, message):
    """handoff-unamended-floor-no-exception."""
    seats, approved = _three_provider_plan(tmp_path)
    plan_comments = _named_plan_comments(approved, _named_config(tmp_path, seats[:2]))
    runner = FakeRunner(
        issue_payloads_by_number={56: {"number": 56}},
        issue_comments_by_number={56: plan_comments},
    )
    with pytest.raises(AgentLoopError, match=message):
        _handoff_run(_named_config(tmp_path, seats[:2], **floor), approved, plan_comments, runner=runner)
    assert runner.comments == []
    assert _agent_commands(runner) == []


def _plain_plan_comments(plan, approvals, *, versioned=True, change_digest=None):
    """A legacy keyless plan history; ``versioned`` keeps the structured coder response.

    ``change_digest`` forges a board-change digest onto every reviewer record
    of the otherwise rootless history.
    """
    from coding_review_agent_loop.round_metadata import (
        PostedRoundMetadata,
        _attach_round_metadata,
        _plan_subject,
    )

    subject = _plan_subject(plan)
    bodies = [_attach_round_metadata(plan, PostedRoundMetadata(
        flow="plan", role="coder", agent="Claude", round_number=1, subject=subject,
        canonical_plan=plan,
        raw_structured_coder_response=structured_plan_state() if versioned else plan,
    ))]
    for agent, state in approvals:
        bodies.append(_attach_round_metadata(f"{state}.", PostedRoundMetadata(
            flow="plan", role="reviewer", agent=agent, round_number=1,
            subject=subject, state=state, reviewer_board_change_digest=change_digest,
        )))
    return [
        {"author": {"login": "coding-review-agent-loop"},
         "createdAt": f"2026-05-01T00:00:{index:02d}Z", "body": body}
        for index, body in enumerate(bodies)
    ]


def _strict_verify(tmp_path, issue_comments, *, pr_reviewers, expected_hash):
    from types import SimpleNamespace
    from coding_review_agent_loop.github import IssueContext as Issue
    from coding_review_agent_loop.pr_loop_support import _verify_strict_managed_plan_binding

    issue = Issue(959, "OWNER/REPO", "t", "b", None, tuple(
        IssueComment(author="bot", created_at=comment["createdAt"], body=comment["body"])
        for comment in issue_comments
    ))
    from agent_loop_helpers import serve_authenticated_issue_context
    runner = FakeRunner(authenticated_actor=("agent-loop", 4242))
    config = make_config(tmp_path, reviewer=pr_reviewers)
    issue = serve_authenticated_issue_context(runner, config, issue)
    _verify_strict_managed_plan_binding(
        runner=runner,
        config=config,
        pr_number=7,
        issue_context=issue,
        metadata=SimpleNamespace(head_branch="agent-loop/managed-959", head_sha="head-1"),
        expected_plan_hash=expected_hash,
    )


def test_strict_qualification_verifies_the_plan_against_its_own_board(tmp_path):
    """handoff-plan-binding-preserved: plan board A, PR board B."""
    from coding_review_agent_loop.decomposition import approved_plan_hash

    plan = "Approved plan.\n\n### Plan steps\n1. Keep plan identity bound."
    approved_by_a = _plain_plan_comments(plan, (("Codex", "approved"), ("Gemini", "approved")))
    # PR board B differs completely from A; the plan still verifies.
    _strict_verify(
        tmp_path, approved_by_a, pr_reviewers=("claude",),
        expected_hash=approved_plan_hash(plan),
    )
    # Board B's own verdicts never stand in for board A's.
    incomplete = _plain_plan_comments(plan, (("Codex", "approved"), ("Gemini", "blocking")))
    with pytest.raises(AgentLoopError, match="not completely approved"):
        _strict_verify(
            tmp_path, incomplete, pr_reviewers=("codex",),
            expected_hash=approved_plan_hash(plan),
        )
    with pytest.raises(AgentLoopError, match="canonical approved plan changed"):
        _strict_verify(
            tmp_path, approved_by_a, pr_reviewers=("claude",), expected_hash="0" * 16,
        )


def test_unversioned_keyless_plan_is_never_recovered_even_without_requirements(tmp_path):
    """Item-10: an empty requirement set still needs a versioned disposition set."""
    from coding_review_agent_loop.decomposition import approved_plan_hash
    from coding_review_agent_loop.github import IssueContext as Issue
    from coding_review_agent_loop.plan_verification import classify_plan_approval

    plan = "Approved plan.\n\n### Plan steps\n1. Keep plan identity bound."
    approvals = (("Codex", "approved"), ("Gemini", "approved"))

    def classify(comments):
        issue = Issue(959, "OWNER/REPO", "t", "b", None, tuple(
            IssueComment(author="agent-loop", created_at=c["createdAt"], body=c["body"])
            for c in comments
        ))
        return classify_plan_approval(
            issue.comments, config=make_config(tmp_path, reviewer=("claude",)),
            issue_number=959, human_requirements=(), poster_completion_proven=True,
            execution_mode_guard=False,
        )

    versioned = _plain_plan_comments(plan, approvals)
    assert classify(versioned).state == "approved"
    _strict_verify(tmp_path, versioned, pr_reviewers=("claude",), expected_hash=approved_plan_hash(plan))
    unversioned = _plain_plan_comments(plan, approvals, versioned=False)
    result = classify(unversioned)
    assert result.state == "undetermined"
    assert "requirement binding is unproven" in result.reason
    with pytest.raises(AgentLoopError, match="requirement binding is unproven"):
        _strict_verify(
            tmp_path, unversioned, pr_reviewers=("claude",), expected_hash=approved_plan_hash(plan),
        )
    # Managed-CI fresh authorization without a handoff refuses before any agent.
    from coding_review_agent_loop.cli import run_pr_loop

    runner = FakeRunner(
        issue_comments=_plain_plan_comments(plan, (("Codex", "approved"),), versioned=False),
        pr_payload={
            "headRefName": "agent-loop/managed-56", "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
            "baseRefName": "main", "body": "Fixes #56",
        },
    )
    with pytest.raises(AgentLoopError, match="requirement binding is unproven"):
        run_pr_loop(runner, pr_number=77, config=make_config(
            tmp_path, managed_ci=True, managed_ci_pr_mode=True,
            managed_ci_trusted_actor="agent-loop", allow_unprotected_managed_ci=True,
            reviewer=("claude", "gemini"), managed_ci_fresh_authorization=True,
            managed_ci_issue_number=56,
        ))
    assert _agent_commands(runner) == []


@pytest.mark.parametrize("entry", ["fresh", "ordinary", "strict"])
def test_rootless_plan_change_digest_never_verifies_on_legacy_paths(tmp_path, monkeypatch, entry):
    """Item-15: a board-change digest without a plan root or link fails closed at
    managed-CI fresh authorization, ordinary recovery and strict qualification."""
    from coding_review_agent_loop.cli import run_pr_loop
    from coding_review_agent_loop.decomposition import approved_plan_hash

    plan = "Approved plan.\n\n### Plan steps\n1. Keep plan identity bound."
    forged = _plain_plan_comments(
        plan, (("Codex", "approved"), ("Gemini", "approved")), change_digest="ab" * 32,
    )
    refusal = "board-change digest, but the issue has neither a plan board root"
    if entry == "strict":
        # Without the forged digest the same history verifies.
        _strict_verify(
            tmp_path, _plain_plan_comments(plan, (("Codex", "approved"), ("Gemini", "approved"))),
            pr_reviewers=("claude",), expected_hash=approved_plan_hash(plan),
        )
        with pytest.raises(AgentLoopError, match=refusal):
            _strict_verify(
                tmp_path, forged, pr_reviewers=("claude",), expected_hash=approved_plan_hash(plan),
            )
        return
    managed = dict(
        managed_ci=True, managed_ci_pr_mode=True, managed_ci_trusted_actor="agent-loop",
        allow_unprotected_managed_ci=True, reviewer=("claude", "gemini"),
    )
    reached = []
    monkeypatch.setattr(
        pr_loop_module, "authorize_fresh_issue_created_resume",
        lambda *_a, **_k: reached.append("fresh") or (_ for _ in ()).throw(_ScopeCaptured()),
    )
    if entry == "fresh":
        managed.update(managed_ci_fresh_authorization=True, managed_ci_issue_number=56)
    else:
        handoff = pr_loop_support_module.AuthenticatedIssueCreatedHandoff(
            pr_number=77, issue_number=56, repository="OWNER/REPO", base_ref="main",
            head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee", branch="agent-loop/managed-56",
            trusted_actor_login="agent-loop", trusted_actor_id=1,
            protection_mode="voluntary", override_nonce="opening-nonce",
        )
        monkeypatch.setattr(pr_loop_module, "recover_issue_created_handoff", lambda *_a, **_k: handoff)
        monkeypatch.setattr(
            pr_loop_module, "revalidate_issue_created_handoff",
            lambda *_a, **_k: reached.append("ordinary") or (_ for _ in ()).throw(_ScopeCaptured()),
        )
    runner = FakeRunner(
        issue_comments=forged,
        pr_payload={
            "headRefName": "agent-loop/managed-56", "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
            "baseRefName": "main", "body": "Fixes #56",
        },
    )
    with pytest.raises(AgentLoopError, match=refusal):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, **managed))
    assert reached == []
    assert _agent_commands(runner) == []


def test_plan_verification_context_keeps_a_primary_then_panel_plan_policy(tmp_path):
    """handoff-plan-verification-recovery: the plan's own policy and primary."""
    from types import SimpleNamespace
    from coding_review_agent_loop.plan_verification import plan_verification_inputs
    from coding_review_agent_loop.reviewer_seats import reviewer_seat_binding
    from coding_review_agent_loop.round_metadata import (
        PostedRoundMetadata,
        _attach_round_metadata,
    )

    seats = (
        _seat(tmp_path, "primary", "codex", "gpt-6.1-sol", "medium"),
        _seat(tmp_path, "panel", "antigravity", "Gemini 3.5 Pro"),
    )
    plan_config = _named_config(
        tmp_path, seats, plan_review_policy="primary-then-panel",
        primary_plan_reviewer=seats[0],
    )
    binding = reviewer_seat_binding(plan_config)
    comments = [
        SimpleNamespace(body=_attach_round_metadata("Plan.", PostedRoundMetadata(
            flow="plan", role="coder", agent="Claude", round_number=1, subject="plan",
            canonical_plan="Plan.", seat_binding=binding,
        ))),
        SimpleNamespace(body=_staged_plan_checkpoint(binding, ("primary", "panel"), "primary")),
    ]
    pr_config = make_config(
        tmp_path, reviewer=("claude", "gemini"), pr_review_policy="primary-then-panel",
        primary_reviewer="claude",
    )
    verified, _ = plan_verification_inputs(pr_config, comments, issue_number=56)
    assert tuple(str(reviewer) for reviewer in verified.reviewer) == ("primary", "panel")
    assert verified.plan_review_policy == "primary-then-panel"
    assert str(verified.primary_plan_reviewer) == "primary"
    assert verified.primary_reviewer is None
    # The PR config itself keeps its own board and policy.
    assert pr_config.reviewer == ("claude", "gemini")


def _managed_plan_issue_runner(plan, approvals):
    return FakeRunner(
        issue_comments=_plain_plan_comments(plan, approvals),
        pr_payload={
            "headRefName": "agent-loop/managed-56", "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
            "baseRefName": "main", "body": "Fixes #56",
        },
    )


class _ScopeCaptured(Exception):
    pass


def test_managed_ci_recovery_verifies_plan_board_not_pr_board(tmp_path, monkeypatch):
    """handoff-plan-verification-recovery: fresh authorization and ordinary resume."""
    from coding_review_agent_loop.cli import run_pr_loop

    plan = "Approved plan.\n\n### Plan steps\n1. Preserve the trust boundary."
    managed = dict(
        managed_ci=True, managed_ci_pr_mode=True, managed_ci_trusted_actor="agent-loop",
        allow_unprotected_managed_ci=True, reviewer=("claude", "gemini"),
    )
    captured = {}

    def capture(*_args, **kwargs):
        captured.update(kwargs)
        raise _ScopeCaptured

    # Fresh authorization: plan approved by Codex; the PR board is different.
    monkeypatch.setattr(pr_loop_module, "authorize_fresh_issue_created_resume", capture)
    runner = _managed_plan_issue_runner(plan, (("Codex", "approved"),))
    with pytest.raises(_ScopeCaptured):
        run_pr_loop(runner, pr_number=77, config=make_config(
            tmp_path, managed_ci_fresh_authorization=True, managed_ci_issue_number=56,
            **managed,
        ))
    assert captured["approved_plan_hash"] == panel_evidence.approved_plan_hash(plan)
    assert _agent_commands(runner) == []

    # Ordinary resume without an issue-side handoff.
    handoff = pr_loop_support_module.AuthenticatedIssueCreatedHandoff(
        pr_number=77, issue_number=56, repository="OWNER/REPO", base_ref="main",
        head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee", branch="agent-loop/managed-56",
        trusted_actor_login="agent-loop", trusted_actor_id=1,
        protection_mode="voluntary", override_nonce="opening-nonce",
    )
    monkeypatch.setattr(pr_loop_module, "recover_issue_created_handoff", lambda *_a, **_k: handoff)
    monkeypatch.setattr(pr_loop_module, "revalidate_issue_created_handoff", capture)
    captured.clear()
    runner = _managed_plan_issue_runner(plan, (("Codex", "approved"),))
    with pytest.raises(_ScopeCaptured):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, **managed))
    assert captured["handoff"].approved_plan_hash == panel_evidence.approved_plan_hash(plan)

    # The plan board's own blocking verdict still fails closed.
    runner = _managed_plan_issue_runner(plan, (("Codex", "blocking"),))
    with pytest.raises(AgentLoopError, match="incomplete canonical plan approval"):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, **managed))


def _comment(body: str) -> IssueComment:
    return IssueComment(author="bot", created_at="2026-05-23T00:00:00Z", body=body)


def _metadata(**overrides) -> IssuePrHandoffMetadata:
    defaults = dict(
        schema_version=1,
        issue_number=56,
        pr_number=77,
        pr_url="https://github.com/OWNER/REPO/pull/77",
        pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
        flow="issue-implementation",
        plan_hash=None,
    )
    defaults.update(overrides)
    return IssuePrHandoffMetadata(**defaults)


def _commit_page(
    messages,
    *,
    head="6367c48dd193d56ea7b0baad25b19455e529f5ee",
    total=None,
    has_next=False,
    cursor=None,
    oid_start=1,
):
    nodes = [
        {"commit": {"oid": f"commit-{index}", "message": message}}
        for index, message in enumerate(messages, start=oid_start)
    ]
    return {
        "data": {
            "repository": {
                "pullRequest": {
                    "headRefOid": head,
                    "commits": {
                        "totalCount": len(nodes) if total is None else total,
                        "pageInfo": {"hasNextPage": has_next, "endCursor": cursor},
                        "nodes": nodes,
                    },
                }
            }
        }
    }


def _provenance_pages(*, issue=56, flow="direct", plan=None):
    scope = IssuePrProvenanceScope("OWNER/REPO", issue, flow, plan)
    page = _commit_page([f"Change\n\n{format_issue_pr_provenance(scope)}"])
    return [page, page]


def test_round_trips_metadata_through_marker():
    metadata = _metadata()
    encoded = _encode_issue_pr_handoff_metadata(metadata)
    assert _decode_issue_pr_handoff_metadata(encoded) == metadata


def test_round_trips_approved_plan_flow_with_plan_hash():
    metadata = _metadata(flow="approved-plan-implementation", plan_hash="deadbeef01234567")
    encoded = _encode_issue_pr_handoff_metadata(metadata)
    assert _decode_issue_pr_handoff_metadata(encoded) == metadata


def test_round_trips_complete_expected_closing_set_and_supersession_lineage():
    metadata = _metadata(
        expected_closing_issue_ids=(56, 57),
        supersedes_hash="a" * 64,
    )

    encoded = _encode_issue_pr_handoff_metadata(metadata)

    assert _decode_issue_pr_handoff_metadata(encoded) == metadata
    rendered = format_issue_pr_handoff_comment(
        issue_number=56,
        pr_number=77,
        pr_url="https://github.com/OWNER/REPO/pull/77",
        pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
        flow="issue-implementation",
        plan_hash=None,
        expected_closing_issue_ids=(56, 57),
        supersedes_hash="a" * 64,
    )
    assert "Expected closing issues: #56, #57." in rendered


def test_find_latest_issue_pr_handoff_returns_newest_when_multiple_markers_present():
    older = format_issue_pr_handoff_comment(
        issue_number=56,
        pr_number=77,
        pr_url="https://github.com/OWNER/REPO/pull/77",
        pr_head_sha="oldsha",
        flow="issue-implementation",
        plan_hash=None,
    )
    newer = format_issue_pr_handoff_comment(
        issue_number=56,
        pr_number=90,
        pr_url="https://github.com/OWNER/REPO/pull/90",
        pr_head_sha="newsha",
        flow="issue-implementation",
        plan_hash=None,
    )
    comments = [_comment(older), _comment(newer)]

    found = find_latest_issue_pr_handoff(comments, issue_number=56, repo="OWNER/REPO")

    assert found is not None
    assert found.pr_number == 90
    assert found.pr_head_sha == "newsha"


def test_find_latest_issue_pr_handoff_ignores_records_for_other_issues():
    comment = format_issue_pr_handoff_comment(
        issue_number=99,
        pr_number=77,
        pr_url="https://github.com/OWNER/REPO/pull/77",
        pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
        flow="issue-implementation",
        plan_hash=None,
    )

    found = find_latest_issue_pr_handoff([_comment(comment)], issue_number=56, repo="OWNER/REPO")

    assert found is None


def test_find_latest_issue_pr_handoff_returns_none_with_no_matching_comments():
    assert find_latest_issue_pr_handoff([_comment("just talk")], issue_number=56, repo="OWNER/REPO") is None


def test_decode_raises_on_malformed_base64_payload():
    with pytest.raises(AgentLoopError, match="Invalid AGENT_ISSUE_PR_HANDOFF payload"):
        _decode_issue_pr_handoff_metadata("!!!not-base64!!!")


def test_decode_raises_on_malformed_json_payload():
    encoded = base64.urlsafe_b64encode(b"not json").decode("ascii")
    with pytest.raises(AgentLoopError, match="Invalid AGENT_ISSUE_PR_HANDOFF payload"):
        _decode_issue_pr_handoff_metadata(encoded)


def test_decode_raises_on_unsupported_schema_version():
    metadata = _metadata(schema_version=2)
    with pytest.raises(AgentLoopError, match="unsupported schema_version"):
        _decode_issue_pr_handoff_metadata(_encode_issue_pr_handoff_metadata(metadata))


def test_decode_raises_on_fractional_schema_version():
    metadata = _metadata(schema_version=1.9)
    with pytest.raises(AgentLoopError, match="`schema_version` must be an integer"):
        _decode_issue_pr_handoff_metadata(_encode_issue_pr_handoff_metadata(metadata))


def test_decode_raises_on_boolean_schema_version():
    # `True` coerces to `1` (== SCHEMA_VERSION) via a naive `int(...)` cast; the decoder
    # must reject bool outright rather than silently accepting it as a valid version.
    metadata = _metadata(schema_version=True)
    with pytest.raises(AgentLoopError, match="`schema_version` must be an integer"):
        _decode_issue_pr_handoff_metadata(_encode_issue_pr_handoff_metadata(metadata))


def test_decode_raises_on_unknown_flow():
    encoded = _encode_issue_pr_handoff_metadata(_metadata())
    payload = base64.urlsafe_b64decode(encoded)
    import json as _json

    data = _json.loads(payload)
    data["flow"] = "something-else"
    bad_encoded = base64.urlsafe_b64encode(_json.dumps(data).encode("utf-8")).decode("ascii")
    with pytest.raises(AgentLoopError, match="unknown flow"):
        _decode_issue_pr_handoff_metadata(bad_encoded)


@pytest.mark.parametrize("field,value", [("issue_number", 0), ("pr_number", -1)])
def test_decode_raises_on_non_positive_identifiers(field, value):
    encoded = _encode_issue_pr_handoff_metadata(_metadata(**{field: value}))
    with pytest.raises(AgentLoopError, match="must be positive"):
        _decode_issue_pr_handoff_metadata(encoded)


@pytest.mark.parametrize("field", ["issue_number", "pr_number"])
def test_decode_raises_on_non_coercible_identifiers(field):
    encoded = _encode_issue_pr_handoff_metadata(_metadata())
    import json as _json

    data = _json.loads(base64.urlsafe_b64decode(encoded))
    data[field] = "not-a-number"
    bad_encoded = base64.urlsafe_b64encode(_json.dumps(data).encode("utf-8")).decode("ascii")
    with pytest.raises(AgentLoopError, match="must be integers"):
        _decode_issue_pr_handoff_metadata(bad_encoded)


@pytest.mark.parametrize("field", ["issue_number", "pr_number"])
def test_decode_raises_on_boolean_identifiers(field):
    encoded = _encode_issue_pr_handoff_metadata(_metadata(**{field: True}))
    with pytest.raises(AgentLoopError, match="must be integers"):
        _decode_issue_pr_handoff_metadata(encoded)


@pytest.mark.parametrize("field", ["issue_number", "pr_number"])
def test_decode_raises_on_fractional_identifiers(field):
    encoded = _encode_issue_pr_handoff_metadata(_metadata(**{field: 56.5}))
    with pytest.raises(AgentLoopError, match="must be integers"):
        _decode_issue_pr_handoff_metadata(encoded)


@pytest.mark.parametrize("pr_url", [None, ""])
def test_decode_raises_on_missing_or_empty_pr_url(pr_url):
    encoded = _encode_issue_pr_handoff_metadata(_metadata(pr_url=pr_url or ""))
    import json as _json

    data = _json.loads(base64.urlsafe_b64decode(encoded))
    data["pr_url"] = pr_url
    bad_encoded = base64.urlsafe_b64encode(_json.dumps(data).encode("utf-8")).decode("ascii")
    with pytest.raises(AgentLoopError, match="`pr_url` must be a non-empty string"):
        _decode_issue_pr_handoff_metadata(bad_encoded)


@pytest.mark.parametrize("pr_head_sha", [None, ""])
def test_decode_raises_on_missing_or_empty_pr_head_sha(pr_head_sha):
    encoded = _encode_issue_pr_handoff_metadata(_metadata())
    import json as _json

    data = _json.loads(base64.urlsafe_b64decode(encoded))
    data["pr_head_sha"] = pr_head_sha
    bad_encoded = base64.urlsafe_b64encode(_json.dumps(data).encode("utf-8")).decode("ascii")
    with pytest.raises(AgentLoopError, match="`pr_head_sha` must be a non-empty string"):
        _decode_issue_pr_handoff_metadata(bad_encoded)


def test_decode_raises_when_plan_hash_present_for_issue_implementation_flow():
    encoded = _encode_issue_pr_handoff_metadata(_metadata())
    import json as _json

    data = _json.loads(base64.urlsafe_b64decode(encoded))
    data["plan_hash"] = "deadbeef01234567"
    bad_encoded = base64.urlsafe_b64encode(_json.dumps(data).encode("utf-8")).decode("ascii")
    with pytest.raises(AgentLoopError, match="`plan_hash` must be absent"):
        _decode_issue_pr_handoff_metadata(bad_encoded)


def test_decode_raises_when_plan_hash_absent_for_approved_plan_flow():
    metadata = _metadata(flow="approved-plan-implementation", plan_hash=None)
    encoded = _encode_issue_pr_handoff_metadata(metadata)
    with pytest.raises(AgentLoopError, match="`plan_hash` is required"):
        _decode_issue_pr_handoff_metadata(encoded)


def test_validate_url_accepts_matching_url():
    _validate_issue_pr_handoff_url(
        "https://github.com/OWNER/REPO/pull/77", repo="OWNER/REPO", pr_number=77
    )


def test_validate_url_rejects_spoofed_host():
    with pytest.raises(AgentLoopError, match="does not match"):
        _validate_issue_pr_handoff_url(
            "https://evil.example.com/OWNER/REPO/pull/77", repo="OWNER/REPO", pr_number=77
        )


def test_validate_url_rejects_prefix_collision():
    with pytest.raises(AgentLoopError, match="does not match"):
        _validate_issue_pr_handoff_url(
            "https://github.com/OWNER/REPO/pull/770", repo="OWNER/REPO", pr_number=77
        )


def test_validate_url_rejects_non_https_scheme():
    with pytest.raises(AgentLoopError, match="does not match"):
        _validate_issue_pr_handoff_url(
            "http://github.com/OWNER/REPO/pull/77", repo="OWNER/REPO", pr_number=77
        )


def test_require_pr_metadata_for_handoff_raises_on_missing_url():
    metadata = PullRequestMetadata(
        number=77,
        repo="OWNER/REPO",
        title="Title",
        head_branch="feature",
        base_branch="main",
        head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
        url=None,
    )
    with pytest.raises(AgentLoopError, match="PR URL is unavailable"):
        require_pr_metadata_for_handoff(metadata)


def test_require_pr_metadata_for_handoff_raises_on_missing_head_sha():
    metadata = PullRequestMetadata(
        number=77,
        repo="OWNER/REPO",
        title="Title",
        head_branch="feature",
        base_branch="main",
        head_sha=None,
        url="https://github.com/OWNER/REPO/pull/77",
    )
    with pytest.raises(AgentLoopError, match="PR head SHA is unavailable"):
        require_pr_metadata_for_handoff(metadata)


def test_require_pr_metadata_for_handoff_returns_tuple_when_present():
    metadata = PullRequestMetadata(
        number=77,
        repo="OWNER/REPO",
        title="Title",
        head_branch="feature",
        base_branch="main",
        head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
        url="https://github.com/OWNER/REPO/pull/77",
    )
    assert require_pr_metadata_for_handoff(metadata) == (
        "https://github.com/OWNER/REPO/pull/77",
        "6367c48dd193d56ea7b0baad25b19455e529f5ee",
    )


def test_provenance_parser_collapses_identical_claims_across_commits():
    scope = IssuePrProvenanceScope("OWNER/REPO", 56, "direct")
    messages = [
        f"first\n\n{format_issue_pr_provenance(scope)}",
        f"second\n\n{format_issue_pr_provenance(scope)}",
    ]

    claims = parse_issue_pr_provenance_messages(messages)

    assert compare_issue_pr_provenance(claims, expected=scope) == scope


def test_legacy_recovery_requires_complete_matching_commit_provenance(tmp_path):
    runner = FakeRunner(
        open_prs_payload=[{"number": 77, "body": "Fixes #56"}],
        pr_commit_pages=_provenance_pages(),
    )
    config = make_config(tmp_path)

    found = find_open_pr_closing_issue(runner, config=config, issue_number=56)

    assert found is not None
    assert found.pr_number == 77


@pytest.mark.parametrize(
    ("pages", "provenance_reason"),
    [
        ([_commit_page([]), _commit_page([])], "is missing"),
        (
            [
                _commit_page(
                    ["Change\n\nAgent-Issue-Provenance: v1 repo=owner/repo issue=56 flow=direct\n"
                     "Agent-Issue-Provenance: malformed"]
                ),
                _commit_page(["ignored"]),
            ],
            "is malformed",
        ),
        (
            [
                _commit_page(
                    [
                        "Change\n\nAgent-Issue-Provenance: v1 repo=owner/repo issue=56 flow=direct",
                        "Other\n\nAgent-Issue-Provenance: v1 repo=owner/repo issue=57 flow=direct",
                    ],
                    total=2,
                ),
                _commit_page(["ignored"], total=2),
            ],
            "contains conflicting claims",
        ),
    ],
)
def test_invalid_single_candidate_recovery_includes_both_safe_remedies(
    tmp_path, pages, provenance_reason
):
    runner = FakeRunner(
        open_prs_payload=[{"number": 77, "body": "Fixes #56"}],
        pr_commit_pages=pages,
    )
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError) as exc_info:
        find_open_pr_closing_issue(runner, config=config, issue_number=56)

    message = str(exc_info.value)
    assert provenance_reason in message
    assert "unavailable" not in message
    assert "Remove the closing reference" in message
    assert "close the unrelated PR" in message
    assert "agent-loop pr 77" in message


@pytest.mark.parametrize(
    ("claimed_scope", "expected_scope"),
    [
        (
            IssuePrProvenanceScope("OTHER/REPO", 56, "direct"),
            IssuePrProvenanceScope("OWNER/REPO", 56, "direct"),
        ),
        (
            IssuePrProvenanceScope("OWNER/REPO", 57, "direct"),
            IssuePrProvenanceScope("OWNER/REPO", 56, "direct"),
        ),
        (
            IssuePrProvenanceScope("OWNER/REPO", 56, "direct"),
            IssuePrProvenanceScope("OWNER/REPO", 56, "approved", "current-plan"),
        ),
        (
            IssuePrProvenanceScope("OWNER/REPO", 56, "approved", "current-plan"),
            IssuePrProvenanceScope("OWNER/REPO", 56, "direct"),
        ),
        (
            IssuePrProvenanceScope("OWNER/REPO", 56, "approved", "old-plan"),
            IssuePrProvenanceScope("OWNER/REPO", 56, "approved", "current-plan"),
        ),
    ],
    ids=["repository", "issue", "direct-to-approved", "approved-to-direct", "plan-hash"],
)
def test_single_candidate_recovery_rejects_one_well_formed_wrong_scope(
    tmp_path, claimed_scope, expected_scope
):
    page = _commit_page([format_issue_pr_provenance(claimed_scope)])
    runner = FakeRunner(
        open_prs_payload=[{"number": 77, "body": "Fixes #56"}],
        pr_commit_pages=[page, page],
    )
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError, match="does not match the expected scope") as exc_info:
        find_open_pr_closing_issue(
            runner,
            config=config,
            issue_number=56,
            expected_scope=expected_scope,
        )

    message = str(exc_info.value)
    assert "unavailable" not in message
    assert "Remove the closing reference" in message
    assert "close the unrelated PR" in message
    assert "agent-loop pr 77" in message


def test_single_candidate_recovery_without_reconstructable_scope_gives_safe_remedies(tmp_path):
    runner = FakeRunner(open_prs_payload=[{"number": 77, "body": "Fixes #56"}])
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError, match="reconstructable approved-plan scope\\. Remove") as exc_info:
        find_open_pr_closing_issue(
            runner,
            config=config,
            issue_number=56,
            expected_scope=None,
        )

    message = str(exc_info.value)
    assert "close the unrelated PR" in message
    assert "agent-loop pr 77" in message
    assert runner.pr_commit_calls == 0


def test_single_candidate_recovery_distinguishes_commit_query_unavailability(tmp_path, monkeypatch):
    # A transient transport failure is retried by the read policy, so the query
    # is unavailable only once the whole retry budget is exhausted.
    monkeypatch.setattr("coding_review_agent_loop.github_retry._sleep", lambda _seconds: None)
    runner = FakeRunner(
        open_prs_payload=[{"number": 77, "body": "Fixes #56"}],
        pr_commit_query_failures=["connection reset"] * 3,
    )
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError, match="commit provenance is unavailable.*query failed") as exc_info:
        find_open_pr_closing_issue(runner, config=config, issue_number=56)

    message = str(exc_info.value)
    assert "Remove the closing reference" in message
    assert "close the unrelated PR" in message
    assert "agent-loop pr 77" in message


@pytest.mark.parametrize(
    "changed_page",
    [
        _commit_page(["second"], head="0b3d8b29493059afd7f9912106279c4643ac4939", total=2, oid_start=2),
        _commit_page(["second"], total=3, oid_start=2),
    ],
    ids=["head", "total"],
)
def test_commit_connection_rejects_history_change_during_pagination(tmp_path, changed_page):
    first_page = _commit_page(["first"], total=2, has_next=True, cursor="cursor-1")
    runner = FakeRunner(pr_commit_pages=[first_page, changed_page])
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError, match="history changed during provenance scan"):
        read_pull_request_commit_metadata(runner, config=config, pr_number=77)


@pytest.mark.parametrize(
    "final_page",
    [
        _commit_page(["first"], head="0b3d8b29493059afd7f9912106279c4643ac4939"),
        _commit_page(["first"], total=2),
    ],
    ids=["head", "total"],
)
def test_commit_connection_rejects_history_change_after_pagination(tmp_path, final_page):
    first_page = _commit_page(["first"])
    runner = FakeRunner(pr_commit_pages=[first_page, final_page])
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError, match="history changed during provenance scan"):
        read_pull_request_commit_metadata(runner, config=config, pr_number=77)


@pytest.mark.parametrize(
    "pages",
    [
        [
            _commit_page(["first"], total=2, has_next=True, cursor="cursor-1"),
            _commit_page(["second"], total=2, has_next=True, cursor="cursor-1", oid_start=2),
        ],
        [
            _commit_page(["first"], total=4, has_next=True, cursor="cursor-1"),
            _commit_page(["second"], total=4, has_next=True, cursor="cursor-2", oid_start=2),
            _commit_page(["third"], total=4, has_next=True, cursor="cursor-1", oid_start=3),
        ],
    ],
    ids=["non-advancing", "repeated"],
)
def test_commit_connection_rejects_non_advancing_or_repeated_cursors(tmp_path, pages):
    runner = FakeRunner(pr_commit_pages=pages)
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError, match="pagination.*did not advance"):
        read_pull_request_commit_metadata(runner, config=config, pr_number=77)


def test_commit_connection_sends_string_graphql_variables_with_raw_fields(tmp_path):
    first_page = _commit_page(["first"], total=2, has_next=True, cursor="cursor-1")
    second_page = _commit_page(["second"], total=2, oid_start=2)
    final_page = _commit_page([], total=2)
    runner = FakeRunner(pr_commit_pages=[first_page, second_page, final_page])
    config = make_config(tmp_path, repo="2048/null")

    read_pull_request_commit_metadata(runner, config=config, pr_number=77)

    graphql_commands = [cmd for cmd, _cwd in runner.commands if cmd[:3] == ["gh", "api", "graphql"]]
    first_command = graphql_commands[0]
    owner_index = first_command.index("owner=2048")
    number_index = first_command.index("number=77")
    assert first_command[owner_index - 1 : number_index + 1] == [
        "-f",
        "owner=2048",
        "-f",
        "name=null",
        "-F",
        "number=77",
    ]
    after_index = graphql_commands[1].index("after=cursor-1")
    assert graphql_commands[1][after_index - 1 : after_index + 1] == ["-f", "after=cursor-1"]


def test_commit_connection_rejects_count_truncation(tmp_path):
    scope = IssuePrProvenanceScope("OWNER/REPO", 56, "direct")
    page = _commit_page([format_issue_pr_provenance(scope)], total=2)
    runner = FakeRunner(pr_commit_pages=[page, page])
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError, match="truncated"):
        read_pull_request_commit_metadata(runner, config=config, pr_number=77)


# ---------------------------------------------------------------------------
# Closing-contract lineage base across same-PR plan replacements (#936)
# ---------------------------------------------------------------------------

from coding_review_agent_loop.expected_closure import contract_hash as _m936_contract_hash  # noqa: E402
from coding_review_agent_loop.github import IssueContext as _M936IssueContext  # noqa: E402
from coding_review_agent_loop.issue_pr_handoff import (  # noqa: E402
    authenticate_canonical_issue_pr,
    resolve_issue_pr_handoff_lineage,
)
from coding_review_agent_loop.pr_contract import (  # noqa: E402
    format_pr_contract_comment,
    make_pr_contract,
)

_M936_URL = "https://github.com/OWNER/REPO/pull/77"


def _m936_handoff(plan_hash, *, ids=(56,), supersedes=None):
    return _comment(format_issue_pr_handoff_comment(
        issue_number=56, pr_number=77, pr_url=_M936_URL, pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
        flow="approved-plan-implementation", plan_hash=plan_hash,
        expected_closing_issue_ids=ids, supersedes_hash=supersedes,
    ))


def _m936_replacement(plan_hash, *, ids=(56,)):
    # Unchanged-ID replacements all carry the same closing-ID digest.
    return _m936_handoff(plan_hash, ids=ids, supersedes=_m936_contract_hash(ids))


def _m936_authenticate(tmp_path, comments, *, pr_ids=(56,), pr_supersedes=None):
    contract = make_pr_contract(
        repository="OWNER/REPO", pr_number=77, origin_flow="approved-plan-implementation",
        primary_issue_number=56, expected_closing_issue_ids=pr_ids,
        supersedes_hash=pr_supersedes,
    )
    runner = FakeRunner(pr_payload={
        "number": 77, "body": "Fixes #56", "url": _M936_URL,
        "comments": [{
            "author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:00Z",
            "body": format_pr_contract_comment(contract),
        }],
    })
    issue = _M936IssueContext(
        number=56, repo="OWNER/REPO", title="Child", body="", url="", comments=tuple(comments)
    )
    return authenticate_canonical_issue_pr(
        runner, config=make_config(tmp_path), issue_number=56, issue_context=issue
    )


@pytest.mark.parametrize("replacements", [1, 2])
def test_m936_pr_contract_authenticates_against_the_lineage_base(tmp_path, replacements):
    comments = [_m936_handoff("plan-a")] + [
        _m936_replacement(f"plan-{index}") for index in range(replacements)
    ]
    lineage = resolve_issue_pr_handoff_lineage(comments, issue_number=56, repo="OWNER/REPO")
    assert lineage.latest.plan_hash == f"plan-{replacements - 1}"
    assert lineage.closing_base.plan_hash == "plan-a"
    assert lineage.closing_base.supersedes_hash is None
    assert lineage.replaced.plan_hash == ("plan-a" if replacements == 1 else "plan-0")
    assert lineage.latest_comment_index == replacements
    # The unchanged PR-side contract (no supersession) still authenticates,
    # and the plan hash comes from the latest record.
    authenticated = _m936_authenticate(tmp_path, comments)
    assert authenticated.record.plan_hash == f"plan-{replacements - 1}"
    assert authenticated.state == "OPEN"


def test_m936_closing_superset_before_a_replacement_keeps_superset_rules(tmp_path):
    comments = [
        _m936_handoff("plan-a"),
        _m936_handoff("plan-a", ids=(56, 60), supersedes=_m936_contract_hash((56,))),
        _m936_replacement("plan-b", ids=(56, 60)),
    ]
    lineage = resolve_issue_pr_handoff_lineage(comments, issue_number=56, repo="OWNER/REPO")
    assert lineage.latest.plan_hash == "plan-b"
    assert lineage.closing_base.expected_closing_issue_ids == (56, 60)
    assert lineage.closing_base.supersedes_hash == _m936_contract_hash((56,))
    authenticated = _m936_authenticate(
        tmp_path, comments, pr_ids=(56, 60), pr_supersedes=_m936_contract_hash((56,))
    )
    assert authenticated.record.plan_hash == "plan-b"
    # The PR-side contract must still match the superset base, not the old one.
    with pytest.raises(AgentLoopError, match="diverge"):
        _m936_authenticate(tmp_path, comments)


def test_m936_closing_superset_after_a_replacement_becomes_the_new_base(tmp_path):
    comments = [
        _m936_handoff("plan-a"),
        _m936_replacement("plan-b"),
        _m936_handoff("plan-b", ids=(56, 60), supersedes=_m936_contract_hash((56,))),
    ]
    lineage = resolve_issue_pr_handoff_lineage(comments, issue_number=56, repo="OWNER/REPO")
    assert lineage.closing_base is lineage.latest
    # The superset moves the closing base but never erases the plan-changing
    # edge, so the rebind stays verifiable.
    assert lineage.replaced.plan_hash == "plan-a"
    assert lineage.replacement.plan_hash == "plan-b"
    assert (lineage.replacement_comment_index, lineage.latest_comment_index) == (1, 2)
    authenticated = _m936_authenticate(
        tmp_path, comments, pr_ids=(56, 60), pr_supersedes=_m936_contract_hash((56,))
    )
    assert authenticated.record.plan_hash == "plan-b"


def test_m936_unannotated_divergent_plan_record_still_raises():
    with pytest.raises(AgentLoopError, match="Divergent AGENT_ISSUE_PR_HANDOFF"):
        resolve_issue_pr_handoff_lineage(
            [_m936_handoff("plan-a"), _m936_handoff("plan-b")],
            issue_number=56, repo="OWNER/REPO",
        )
    # A closing-ID digest that does not name the replaced contract is no annotation.
    with pytest.raises(AgentLoopError, match="Divergent AGENT_ISSUE_PR_HANDOFF"):
        find_latest_issue_pr_handoff(
            [_m936_handoff("plan-a"), _m936_handoff("plan-b", supersedes="0" * 64)],
            issue_number=56, repo="OWNER/REPO",
        )


def test_m936_plan_edge_tracks_the_latest_change_and_resets_for_another_pr():
    superset_with_new_plan = _m936_handoff(
        "plan-c", ids=(56, 60), supersedes=_m936_contract_hash((56,))
    )
    lineage = resolve_issue_pr_handoff_lineage(
        [_m936_handoff("plan-a"), _m936_replacement("plan-b"), superset_with_new_plan],
        issue_number=56, repo="OWNER/REPO",
    )
    # A superset that also changes the plan is itself the latest plan-changing edge.
    assert (lineage.replaced.plan_hash, lineage.replacement.plan_hash) == ("plan-b", "plan-c")
    assert lineage.replacement_comment_index == 2
    plain = resolve_issue_pr_handoff_lineage(
        [_m936_handoff("plan-a")], issue_number=56, repo="OWNER/REPO"
    )
    assert plain.replaced is None and plain.replacement is None
    assert plain.replacement_comment_index == -1


# --- Version 2: transaction-bound handoff records (#827, stage A) -----------


def _v2_handoff(**overrides):
    from coding_review_agent_loop.expected_closure import contract_hash
    from coding_review_agent_loop.issue_pr_handoff import IssuePrHandoffMetadataV2

    fields = dict(
        issue_number=813,
        pr_number=826,
        pr_url="https://github.com/OWNER/REPO/pull/826",
        pr_head_sha="a" * 40,
        flow="issue-implementation",
        plan_hash=None,
        expected_closing_issue_ids=(813,),
        contract_hash=contract_hash((813,)),
        transaction_id="b" * 64,
    )
    fields.update(overrides)
    return IssuePrHandoffMetadataV2(**fields)


def test_v2_handoff_round_trips_and_renders_one_trusted_issue_comment_record():
    from coding_review_agent_loop.issue_pr_handoff import (
        decode_issue_pr_handoff_v2,
        encode_issue_pr_handoff_v2,
        format_issue_pr_handoff_v2_comment,
    )
    from coding_review_agent_loop.protocol_markers import ISSUE_COMMENT_SURFACE, TrustedBody

    metadata = _v2_handoff(flow="approved-plan-implementation", plan_hash="0123456789abcdef")
    assert decode_issue_pr_handoff_v2(encode_issue_pr_handoff_v2(metadata)) == metadata
    body = TrustedBody.canonical(
        format_issue_pr_handoff_v2_comment(metadata, repo="OWNER/REPO"),
        surface=ISSUE_COMMENT_SURFACE,
        expected_tokens=("AGENT_ISSUE_PR_HANDOFF",),
    )
    assert "b" * 64 in body and "Plan hash: 0123456789abcdef" in body


@pytest.mark.parametrize(
    "overrides",
    [
        {"transaction_id": "short"},
        {"transaction_id": None},
        {"flow": "direct-pr"},
        {"plan_hash": "0123456789abcdef"},
        {"flow": "approved-plan-implementation"},
        {"expected_closing_issue_ids": (900,)},
        {"contract_hash": "0" * 64},
        {"issue_number": True},
        {"pr_head_sha": ""},
    ],
)
def test_v2_handoff_codec_is_strict(overrides):
    from coding_review_agent_loop.issue_pr_handoff import (
        decode_issue_pr_handoff_v2,
        encode_issue_pr_handoff_v2,
    )

    with pytest.raises(AgentLoopError):
        decode_issue_pr_handoff_v2(encode_issue_pr_handoff_v2(_v2_handoff(**overrides)))


def test_existing_handoff_entry_point_still_rejects_a_v2_payload():
    from types import SimpleNamespace

    from coding_review_agent_loop.issue_pr_handoff import (
        AGENT_ISSUE_PR_HANDOFF_RE,
        decode_issue_pr_handoff_v2,
        format_issue_pr_handoff_v2_comment,
        resolve_issue_pr_handoff_lineage,
    )

    body = format_issue_pr_handoff_v2_comment(_v2_handoff(), repo="OWNER/REPO")
    with pytest.raises(AgentLoopError, match="unsupported schema_version 2"):
        resolve_issue_pr_handoff_lineage(
            [SimpleNamespace(body=body)], issue_number=813, repo="OWNER/REPO"
        )
    # And the version-2 decoder does not accept a version-1 record either.
    v1_body = format_issue_pr_handoff_comment(
        issue_number=813,
        pr_number=826,
        pr_url="https://github.com/OWNER/REPO/pull/826",
        pr_head_sha="a" * 40,
        flow="issue-implementation",
        plan_hash=None,
    )
    encoded = AGENT_ISSUE_PR_HANDOFF_RE.search(v1_body).group("payload")
    with pytest.raises(AgentLoopError, match="expected exactly"):
        decode_issue_pr_handoff_v2(encoded)


# --- review round 1: strict and canonical v2 handoff wire form ------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"pr_head_sha": "x"},
        {"pr_head_sha": "A" * 40},
        {"pr_head_sha": "a" * 39},
        {"pr_url": "https://example.com/OWNER/REPO/pull/826"},
        {"pr_url": "http://github.com/OWNER/REPO/pull/826"},
        {"pr_url": "https://github.com/OWNER/REPO/pull/827"},
        {"pr_url": "https://github.com/OWNER/REPO/pull/826?x=1"},
        {"pr_url": "https://github.com/OWNER/REPO/pull/826/files"},
        {"flow": "approved-plan-implementation", "plan_hash": "latest"},
        {"flow": "approved-plan-implementation", "plan_hash": "0123456789ABCDEF"},
        {"flow": "approved-plan-implementation", "plan_hash": "0123456789abcde"},
    ],
)
def test_v2_handoff_codec_rejects_semantically_malformed_fields(overrides):
    from coding_review_agent_loop.issue_pr_handoff import (
        decode_issue_pr_handoff_v2,
        encode_issue_pr_handoff_v2,
    )

    with pytest.raises(AgentLoopError):
        decode_issue_pr_handoff_v2(encode_issue_pr_handoff_v2(_v2_handoff(**overrides)))


def test_v2_handoff_decoder_rejects_a_noncanonical_wire_record():
    import json

    from coding_review_agent_loop.issue_pr_handoff import (
        decode_issue_pr_handoff_v2,
        encode_issue_pr_handoff_v2,
    )

    def reencode(encoded, **kwargs):
        value = json.loads(base64.urlsafe_b64decode(encoded.encode()).decode())
        return base64.urlsafe_b64encode(json.dumps(value, **kwargs).encode()).decode()

    canonical = encode_issue_pr_handoff_v2(_v2_handoff())
    assert decode_issue_pr_handoff_v2(canonical) == _v2_handoff()
    for noncanonical in (
        reencode(canonical, sort_keys=True),
        reencode(canonical, separators=(",", ":"), sort_keys=False),
    ):
        if noncanonical == canonical:
            continue
        with pytest.raises(AgentLoopError, match="not canonically encoded"):
            decode_issue_pr_handoff_v2(noncanonical)


# --- Review round 1 of #1378 ----------------------------------------------------


def _real_staged_plan_comments(tmp_path, *, gemini_state="approved"):
    """A real primary-then-panel plan approved by board A (Codex primary, Gemini panel)."""
    from agent_loop_helpers import structured_plan_review
    from coding_review_agent_loop.cli import run_issue_loop
    from test_child_plan_provenance import (
        _ChildPlanningRunner, _child_plan_state, _child_row, _plan_config,
    )

    plan_dir = tmp_path / "plan"
    plan_dir.mkdir()
    runner = _ChildPlanningRunner(
        claude_outputs=[_child_plan_state(_child_row())],
        codex_outputs=[structured_plan_review(state="approved")],
        gemini_outputs=[structured_plan_review(state=gemini_state, reviewer="Google Gemini")],
    )
    config = _plan_config(
        plan_dir, reviewer=("codex", "gemini"), plan_review_policy="primary-then-panel",
        primary_plan_reviewer="codex",
    )
    try:
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    except AgentLoopError:
        if gemini_state == "approved":
            raise
    return list(runner.issue_comments)


def _strict_managed_pr_run(tmp_path, monkeypatch, issue_comments, *, entry, pr_outputs):
    """A strictly protected managed PR resumed by board B, driven to the merge gate."""
    from coding_review_agent_loop.cli import run_pr_loop
    from coding_review_agent_loop.managed_ci_types import (
        AuthenticatedIssueCreatedHandoff,
        ManagedCiContract,
        ManagedCiOutcome,
    )

    # A resumed invocation uses the account that published this plan history.
    first = issue_comments[0]
    author = first["author"]
    actor = (author["login"], first.get("_rest_author_id", author.get("id", 424242)))
    handoff = AuthenticatedIssueCreatedHandoff(
        pr_number=77, issue_number=56, repository="OWNER/REPO", base_ref="main",
        head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee", branch="agent-loop/managed-56", trusted_actor_login=actor[0],
        trusted_actor_id=actor[1], protection_mode="strict", override_nonce=None,
    )
    monkeypatch.setattr(pr_loop_module, "recover_issue_created_handoff", lambda *a, **k: handoff)
    monkeypatch.setattr(pr_loop_module, "authorize_fresh_issue_created_resume", lambda *a, **k: handoff)
    monkeypatch.setattr(pr_loop_module, "revalidate_issue_created_handoff", lambda *a, **k: handoff)
    monkeypatch.setattr(pr_loop_module, "activate_managed_ci", lambda *a, **k: ManagedCiContract())
    monkeypatch.setattr(pr_loop_support_module, "merge_pr", lambda *a, **k: None)
    monkeypatch.setattr(pr_loop_module, "dispatch_final_qualification", lambda *a, **k: None)
    monkeypatch.setattr(
        pr_loop_module, "wait_for_final_qualification",
        lambda *a, **k: ManagedCiOutcome(status="passed", head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee"),
    )
    monkeypatch.setattr(pr_loop_module, "prepare_v2_merge", lambda *a, **k: None)
    merges = []
    patch_attr_in(monkeypatch, (pr_loop_support_module, pr_loop_module), "_merge_with_exact_head_proof", lambda *a, **k: merges.append(k),
    )
    runner = FakeRunner(
        issue_comments=issue_comments, authenticated_actor=actor,
        issue_payload={"number": 56, "title": "Linked issue", "body": "Scope."},
        pr_payload={"body": "Fixes #56", "headRefName": "agent-loop/managed-56"},
        **pr_outputs,
    )
    fresh = (
        {"managed_ci_fresh_authorization": True, "managed_ci_issue_number": 56}
        if entry == "fresh" else {}
    )
    config = make_config(
        tmp_path, reviewer=("claude", "antigravity"), managed_ci=True,
        managed_ci_trusted_actor=actor[0], auto_merge=True, pre_review_tests=False,
        **fresh,
    )
    return runner, config, merges, run_pr_loop


def _board_b_outputs(config=None):
    return {
        "claude_outputs": [structured_board_review("Anthropic Claude")],
        "antigravity_outputs": [structured_board_review("Google Antigravity")],
    }


def structured_board_review(reviewer):
    from agent_loop_helpers import structured_pr_review

    return structured_pr_review(reviewer=reviewer)


@pytest.mark.parametrize("entry", ["ordinary", "fresh"])
def test_staged_plan_by_board_a_qualifies_strict_pr_reviewed_by_board_b(
    tmp_path, monkeypatch, entry
):
    """handoff-plan-verification-recovery and handoff-plan-binding-preserved, to the merge."""

    plan_comments = _real_staged_plan_comments(tmp_path)
    runner, config, merges, run_pr_loop = _strict_managed_pr_run(
        tmp_path, monkeypatch, plan_comments, entry=entry, pr_outputs=_board_b_outputs(),
    )
    real_verify = pr_loop_support_module._verify_strict_managed_plan_binding
    strict_checks = []

    def spy(**kwargs):
        strict_checks.append(tuple(kwargs["config"].reviewer))
        return real_verify(**kwargs)

    monkeypatch.setattr(pr_loop_support_module, "_verify_strict_managed_plan_binding", spy)
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    # The real strict binding ran at qualification with the PR config; the
    # plan board came from issue history, so board B never verified the plan.
    assert strict_checks and set(strict_checks) == {("claude", "antigravity")}
    # Board B reviewed the exact head; the plan board never ran on the PR.
    agents = [command[0] for command, _cwd in runner.commands if command[0] in _AGENT_COMMANDS]
    assert sorted(agents) == ["agy", "claude"]
    reviews = [comment for comment in runner.comments if "**Review verdict:**" in comment]
    assert len(reviews) == 2
    # Strict qualification re-verified the board A plan and merged the exact head once.
    assert [merge["proof"].head_sha for merge in merges] == ["6367c48dd193d56ea7b0baad25b19455e529f5ee"]


@pytest.mark.parametrize("entry", ["ordinary", "fresh"])
def test_strict_pr_without_board_b_exact_head_approval_does_not_merge(
    tmp_path, monkeypatch, entry
):
    plan_comments = _real_staged_plan_comments(tmp_path)
    runner, config, merges, run_pr_loop = _strict_managed_pr_run(
        tmp_path, monkeypatch, plan_comments, entry=entry,
        pr_outputs={"claude_outputs": [structured_board_review("Anthropic Claude")]},
    )
    with pytest.raises(AgentLoopError):
        run_pr_loop(runner, pr_number=77, config=config)
    assert merges == []


@pytest.mark.parametrize("entry", ["ordinary", "fresh"])
def test_strict_recovery_refuses_a_plan_board_a_did_not_fully_approve(
    tmp_path, monkeypatch, entry
):
    plan_comments = _real_staged_plan_comments(tmp_path, gemini_state="blocking")
    runner, config, merges, run_pr_loop = _strict_managed_pr_run(
        tmp_path, monkeypatch, plan_comments, entry=entry, pr_outputs=_board_b_outputs(),
    )
    with pytest.raises(AgentLoopError, match="canonical"):
        run_pr_loop(runner, pr_number=77, config=config)
    assert merges == []
    assert _agent_commands(runner) == []


def test_strict_qualification_refuses_a_changed_plan_identity(tmp_path, monkeypatch):
    """A stale or mismatched plan identity is refused at the final gate."""

    plan_comments = _real_staged_plan_comments(tmp_path)
    runner, config, merges, run_pr_loop = _strict_managed_pr_run(
        tmp_path, monkeypatch, plan_comments, entry="ordinary", pr_outputs=_board_b_outputs(),
    )
    real_verify = pr_loop_support_module._verify_strict_managed_plan_binding

    def stale_identity(**kwargs):
        return real_verify(**{**kwargs, "expected_plan_hash": "0" * 16})

    monkeypatch.setattr(pr_loop_support_module, "_verify_strict_managed_plan_binding", stale_identity)
    with pytest.raises(AgentLoopError, match="canonical approved plan changed"):
        run_pr_loop(runner, pr_number=77, config=config)
    assert merges == []


def _bound_plan_history(tmp_path, *, mutate):
    """A named all-reviewers plan approved in round 1, with one history defect."""
    from types import SimpleNamespace
    from coding_review_agent_loop.plan_review_scheduling import make_plan_contract
    from coding_review_agent_loop.reviewer_seats import reviewer_seat_binding
    from coding_review_agent_loop.round_metadata import (
        PostedRoundMetadata,
        _attach_round_metadata,
        _plan_subject,
    )

    seats = (
        _seat(tmp_path, "a", "codex", "gpt-a", "medium"),
        _seat(tmp_path, "b", "claude", "claude-b", "medium"),
    )
    binding = reviewer_seat_binding(_named_config(tmp_path, seats))
    plan = "Approved bound plan.\n\n### Plan steps\n1. Keep bindings honest."
    subject = _plan_subject(plan)
    records = [
        dict(role="coder", agent="Claude", canonical_plan=plan, raw_structured_coder_response=structured_plan_state()),
        dict(role="summary", agent="Orchestrator", scheduler_contract=make_plan_contract(
            ("a", "b"), "all-reviewers", None).as_dict()),
        dict(role="reviewer", agent="a", state="approved"),
        dict(role="reviewer", agent="b", state="approved"),
    ]
    for record in records:
        record.setdefault("seat_binding", binding)
    mutate(records, binding)
    comments = [
        SimpleNamespace(body=_attach_round_metadata("Round record.", PostedRoundMetadata(
            flow="plan", round_number=1, subject=subject, **fields,
        )))
        for fields in records
    ]
    return plan, comments


def _rebound(binding, seat_id, **changes):
    import copy

    result = copy.deepcopy(binding)
    for entry in result["seats"]:
        if entry["id"] == seat_id:
            entry.update(changes)
    return result


def _no_defect(records, binding):
    pass


def _approval_on_superseded_model(records, binding):
    # b approved on an older model; a later summary binds b to the current one.
    records[3]["seat_binding"] = _rebound(binding, "b", model_chain=["claude-b-old"])
    records.append(dict(role="summary", agent="Orchestrator", seat_binding=binding))


def _backend_changed(records, binding):
    records[2]["seat_binding"] = _rebound(binding, "a", backend="gemini")


def _unbound_record(records, binding):
    records[3]["seat_binding"] = None


def _board_changed(records, binding):
    import copy

    shrunk = copy.deepcopy(binding)
    shrunk["seats"] = [entry for entry in shrunk["seats"] if entry["id"] == "a"]
    records[2]["seat_binding"] = shrunk


def _reviewer_outside_binding(records, binding):
    records[3]["agent"] = "c"


def _model_round_trip(records, binding):
    # Approved on the current model, then rebound away and back with no
    # fresh reviews (A -> B -> A).
    records.append(dict(role="summary", agent="Orchestrator",
                        seat_binding=_rebound(binding, "b", model_chain=["claude-b-new"])))
    records.append(dict(role="summary", agent="Orchestrator", seat_binding=binding))


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (_approval_on_superseded_model, "not completely approved"),
        (_backend_changed, "changed backend in plan history"),
        (_unbound_record, "mixes bound and unbound round records"),
        (_board_changed, "changed its recorded board"),
        (_reviewer_outside_binding, "not represented in its seat binding"),
        (_model_round_trip, "not completely approved"),
    ],
    ids=["superseded-model", "backend", "unbound", "board", "outside-binding", "model-round-trip"],
)
def test_plan_seat_binding_history_is_validated_before_verifying_approval(
    tmp_path, mutate, message
):
    """Generalization of item-2: every plan binding defect fails closed."""
    from coding_review_agent_loop.decomposition import approved_plan_hash
    from coding_review_agent_loop.github import IssueContext as Issue
    from coding_review_agent_loop.pr_loop_support import _verify_strict_managed_plan_binding
    from types import SimpleNamespace

    def verify(comments, plan):
        from agent_loop_helpers import serve_authenticated_issue_context
        runner = FakeRunner(authenticated_actor=("agent-loop", 4242))
        config = make_config(tmp_path, reviewer=("gemini",))
        issue = Issue(959, "OWNER/REPO", "t", "b", None, tuple(
            IssueComment(author="bot", created_at=None, body=c.body) for c in comments
        ))
        issue = serve_authenticated_issue_context(runner, config, issue)
        _verify_strict_managed_plan_binding(
            runner=runner, config=config, pr_number=7, issue_context=issue,
            metadata=SimpleNamespace(head_branch="agent-loop/managed-959", head_sha="h"),
            expected_plan_hash=approved_plan_hash(plan),
        )

    plan, comments = _bound_plan_history(tmp_path, mutate=_no_defect)
    verify(comments, plan)
    plan, comments = _bound_plan_history(tmp_path, mutate=mutate)
    with pytest.raises(AgentLoopError, match=message):
        verify(comments, plan)


def test_malformed_staged_plan_history_is_never_downgraded_to_all_reviewers(tmp_path):
    """item-1: an invalid staged checkpoint with full-board approvals fails closed."""
    from types import SimpleNamespace
    from coding_review_agent_loop.decomposition import approved_plan_hash
    from coding_review_agent_loop.github import IssueContext as Issue
    from coding_review_agent_loop.plan_verification import plan_verification_inputs
    from coding_review_agent_loop.pr_loop_support import _verify_strict_managed_plan_binding
    from coding_review_agent_loop.reviewer_seats import reviewer_seat_binding
    from coding_review_agent_loop.round_metadata import (
        PostedRoundMetadata,
        _attach_round_metadata,
        _plan_subject,
    )
    from coding_review_agent_loop.round_state import (
        _extract_round_metadata_records,
    )

    seats = (
        _seat(tmp_path, "primary", "codex", "gpt-a", "medium"),
        _seat(tmp_path, "panel", "claude", "claude-b", "medium"),
    )
    binding = reviewer_seat_binding(_named_config(
        tmp_path, seats, plan_review_policy="primary-then-panel", primary_plan_reviewer=seats[0],
    ))
    plan = "Staged plan.\n\n### Plan steps\n1. Verify the staged gate."
    subject = _plan_subject(plan)
    from coding_review_agent_loop.plan_review_scheduling import make_plan_contract

    # A staged checkpoint without its candidate key does not decode as a valid
    # scheduler record, so its persisted policy is hidden.
    invalid = _attach_round_metadata("Plan scheduling checkpoint.", PostedRoundMetadata(
        flow="plan", role="summary", agent="Orchestrator", round_number=1,
        subject=subject, seat_binding=binding, phase="scheduler-prelaunch",
        scheduler_contract=make_plan_contract(
            ("primary", "panel"), "primary-then-panel", "primary",
        ).as_dict(),
        scheduler_obligation_digest="0" * 16,
        scheduler_selected_reviewers=("primary",),
        scheduler_paused_reviewers=(("panel", "panel"),),
        scheduler_reasons=("primary gate",),
        scheduler_final_sweep=False,
        scheduler_force_full=False,
        scheduler_calls_avoided=0,
        scheduler_phase="primary",
        scheduler_primary_reviewer="primary",
    ))
    bodies = [
        _attach_round_metadata(plan, PostedRoundMetadata(
            flow="plan", role="coder", agent="Claude", round_number=1, subject=subject,
            canonical_plan=plan, raw_structured_coder_response=plan, seat_binding=binding,
        )),
        invalid,
        *(
            _attach_round_metadata("Approved.", PostedRoundMetadata(
                flow="plan", role="reviewer", agent=name, round_number=1, subject=subject,
                state="approved", seat_binding=binding,
            ))
            for name in ("primary", "panel")
        ),
    ]
    comments = [SimpleNamespace(body=body) for body in bodies]
    statuses = [r.metadata.scheduler_metadata_status
                for r in _extract_round_metadata_records(comments, flow="plan")]
    assert "invalid" in statuses
    with pytest.raises(AgentLoopError, match="planning policy cannot be verified"):
        plan_verification_inputs(make_config(tmp_path), comments, issue_number=959)
    with pytest.raises(AgentLoopError, match="approving plan board cannot be verified"):
        _verify_strict_managed_plan_binding(
            config=make_config(tmp_path, reviewer=("gemini",)),
            pr_number=7,
            issue_context=Issue(959, "OWNER/REPO", "t", "b", None, tuple(
                IssueComment(author="agent-loop", created_at=None, body=body) for body in bodies
            )),
            metadata=SimpleNamespace(head_branch="agent-loop/managed-959", head_sha="h"),
            expected_plan_hash=approved_plan_hash(plan),
        )


# --- Review round 2 of #1378: binding transitions supersede earlier approvals ---


def _bound_staged_plan(tmp_path):
    """A real seat-bound primary-then-panel plan approved on model A."""
    from agent_loop_helpers import structured_plan_review
    from coding_review_agent_loop.agents.registry import agent_signature
    from coding_review_agent_loop.cli import run_issue_loop
    from test_child_plan_provenance import (
        _ChildPlanningRunner, _child_plan_state, _child_row, _plan_config,
    )

    plan_dir = tmp_path / "bound-plan"
    plan_dir.mkdir()
    seats = (
        _seat(plan_dir, "primary", "codex", "gpt-a", "medium"),
        _seat(plan_dir, "panel", "gemini", "gem-b"),
    )
    for seat in seats:
        seat.workdir.mkdir()
    runner = _ChildPlanningRunner(
        claude_outputs=[_child_plan_state(_child_row())],
        codex_outputs=[structured_plan_review(state="approved", reviewer=agent_signature(seats[0]))],
        gemini_outputs=[structured_plan_review(state="approved", reviewer=agent_signature(seats[1]))],
    )
    config = _plan_config(
        plan_dir, reviewer=seats, reviewer_seats=seats,
        plan_review_policy="primary-then-panel", primary_plan_reviewer=seats[0],
    )
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    return list(runner.issue_comments)


def _with_checkpoint_rebinds(comments, *models):
    """Append prelaunch checkpoints rebinding the primary seat to each model."""
    import copy
    from dataclasses import replace
    from types import SimpleNamespace
    from coding_review_agent_loop.round_metadata import (
        _attach_round_metadata,
    )
    from coding_review_agent_loop.round_state import (
        _extract_round_metadata_records,
    )

    records = _extract_round_metadata_records(
        [SimpleNamespace(body=comment["body"]) for comment in comments], flow="plan",
    )
    checkpoint = [r for r in records if r.metadata.phase == "scheduler-prelaunch"][-1].metadata
    result = list(comments)
    for offset, model in enumerate(models):
        binding = copy.deepcopy(checkpoint.seat_binding)
        for entry in binding["seats"]:
            if entry["id"] == "primary":
                entry["model_chain"] = [model]
        result.append({
            "author": {"login": "bot"}, "createdAt": f"2026-09-30T00:00:{offset:02d}Z",
            "body": _attach_round_metadata(
                "Plan scheduling checkpoint.", replace(checkpoint, seat_binding=binding),
            ),
        })
    return result


def _strict_verify_comments(tmp_path, comments):
    from types import SimpleNamespace
    from coding_review_agent_loop.decomposition import approved_plan_hash
    from coding_review_agent_loop.github import IssueContext as Issue
    from coding_review_agent_loop.pr_loop_support import _verify_strict_managed_plan_binding
    from coding_review_agent_loop.round_state import (
        _extract_round_metadata_records, _resume_plan_round,
    )

    issue = Issue(959, "OWNER/REPO", "t", "b", None, tuple(
        IssueComment(author="bot", created_at=c["createdAt"], body=c["body"])
        for c in comments
    ))
    plan_text, _round = _resume_plan_round(issue.comments, configured_reviewers=())
    from agent_loop_helpers import serve_authenticated_issue_context
    runner = FakeRunner(authenticated_actor=("agent-loop", 4242))
    config = make_config(tmp_path, reviewer=("claude",))
    issue = serve_authenticated_issue_context(runner, config, issue)
    _verify_strict_managed_plan_binding(
        runner=runner,
        config=config,
        pr_number=7,
        issue_context=issue,
        metadata=SimpleNamespace(head_branch="agent-loop/managed-959", head_sha="h"),
        expected_plan_hash=approved_plan_hash(plan_text),
    )


@pytest.mark.parametrize(
    "models",
    [("gpt-b",), ("gpt-b", "gpt-a")],
    ids=["a-to-b", "a-to-b-to-a"],
)
def test_staged_approvals_before_a_model_transition_never_qualify(tmp_path, models):
    """item-2: an interrupted A -> B (-> A) history needs fresh approvals."""
    approved = _bound_staged_plan(tmp_path)
    _strict_verify_comments(tmp_path, approved)
    # Stamped plan history (#1377) records a model change only as a plan board
    # link, so an unrecorded rebind is a malformed lineage: still fail closed.
    with pytest.raises(AgentLoopError, match="not completely approved|lineage is inconsistent"):
        _strict_verify_comments(tmp_path, _with_checkpoint_rebinds(approved, *models))


def test_recovery_refuses_approvals_superseded_by_a_model_round_trip(tmp_path, monkeypatch):
    """item-2 on managed-CI fresh authorization: A -> B -> A without fresh reviews."""
    from coding_review_agent_loop.cli import run_pr_loop

    history = _with_checkpoint_rebinds(_bound_staged_plan(tmp_path), "gpt-b", "gpt-a")
    monkeypatch.setattr(
        pr_loop_module, "authorize_fresh_issue_created_resume",
        lambda *a, **k: pytest.fail("authorization must not run on superseded approvals"),
    )
    runner = FakeRunner(
        issue_comments=history,
        pr_payload={"headRefName": "agent-loop/managed-56", "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
                    "baseRefName": "main", "body": "Fixes #56"},
    )
    with pytest.raises(AgentLoopError, match="complete canonical|lineage is inconsistent"):
        run_pr_loop(runner, pr_number=77, config=make_config(
            tmp_path, managed_ci=True, managed_ci_pr_mode=True,
            managed_ci_trusted_actor="agent-loop", allow_unprotected_managed_ci=True,
            managed_ci_fresh_authorization=True, managed_ci_issue_number=56,
            reviewer=("claude", "antigravity"),
        ))
    assert _agent_commands(runner) == []


# --- Recorded plan board changes verified at handoff, recovery and qualification (#1377)

_PLAN_ACTOR = ("agent-loop", 4242)


def _lineage_plan_comments(tmp_path):
    """A plan whose board changed A -> B mid-plan, with an interleaved signed amendment.

    A = (Codex, Gemini) reviews round 1; a recorded link adds Antigravity for
    round 2; a signed plan amendment then removes Gemini; B = (Codex,
    Antigravity) approves the unchanged plan in round 3.
    """
    import datetime

    from agent_loop_helpers import structured_plan_review, structured_v1_plan_state
    from coding_review_agent_loop.board_amendment import format_reviewer_board_amendment_comment
    from coding_review_agent_loop.cli import run_issue_loop

    plan_dir = tmp_path / "lineage-plan"
    plan_dir.mkdir()
    blocking = dict(state="blocking", summary="Missing owner.", blocking_plan_issues=["Name the owner."])
    runner = FakeRunner(
        authenticated_actor=_PLAN_ACTOR, serve_rest_issue_comments=True,
        claude_outputs=[structured_v1_plan_state()],
        codex_outputs=[structured_plan_review(state="approved")],
        gemini_outputs=[structured_plan_review(reviewer="Google Gemini", **blocking)],
    )

    def plan_config(*reviewers):
        return make_config(
            plan_dir, reviewer=reviewers, max_rounds=6, plan_execution_mode="plan-only",
            agent_max_retries=0,
        )

    with pytest.raises(AgentLoopError, match="scripted agent output exhausted"):
        run_issue_loop(runner, issue_number=56, config=plan_config("codex", "gemini"), plan_first=True)
    still_open = [{"item_id": "item-1", "disposition": "blocking"}]
    runner.codex_outputs.append(structured_plan_review(
        prior_plan_item_dispositions=still_open, **blocking,
    ))
    runner.gemini_outputs.append(structured_plan_review(
        reviewer="Google Gemini", prior_plan_item_dispositions=still_open, **blocking,
    ))
    runner.antigravity_outputs.append(structured_plan_review(
        reviewer="Google Antigravity", prior_plan_item_dispositions=still_open, **blocking,
    ))
    with pytest.raises(AgentLoopError, match="scripted agent output exhausted"):
        run_issue_loop(
            runner, issue_number=56, config=plan_config("codex", "gemini", "antigravity"),
            plan_first=True,
        )
    runner.issue_comments.append({
        "body": format_reviewer_board_amendment_comment(
            flow="plan", issue=56, pr_number=None,
            original_required_reviewers=("Codex", "Gemini", "Antigravity"),
            policy="all-reviewers", primary_reviewer=None,
            removed_reviewers=("Gemini",), effective_from_round=3,
            rationale="Gemini quota exhausted.",
        ),
        "author": {"login": _PLAN_ACTOR[0]}, "_rest_author_id": _PLAN_ACTOR[1],
        "createdAt": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    resolved = [{"item_id": "item-1", "disposition": "resolved"}, {"item_id": "item-2", "disposition": "resolved"}, {"item_id": "item-3", "disposition": "resolved"}, {"item_id": "item-4", "disposition": "resolved"}]
    runner.codex_outputs.append(structured_plan_review(prior_plan_item_dispositions=resolved))
    runner.antigravity_outputs.append(structured_plan_review(
        reviewer="Google Antigravity", prior_plan_item_dispositions=resolved,
    ))
    assert run_issue_loop(
        runner, issue_number=56, config=plan_config("codex", "antigravity"), plan_first=True,
    ) == 0
    return list(runner.issue_comments)


def _lineage_strict_run(tmp_path, monkeypatch, comments, *, entry):
    runner, config, merges, run_pr_loop = _strict_managed_pr_run(
        tmp_path, monkeypatch, comments, entry=entry, pr_outputs=_board_b_outputs(),
    )
    runner.authenticated_actor = _PLAN_ACTOR
    runner.serve_rest_issue_comments = True
    return runner, config, merges, run_pr_loop


@pytest.mark.parametrize("entry", ["ordinary", "fresh"])
def test_board_changed_plan_verifies_against_b_and_qualifies_a_pr_board_c(
    tmp_path, monkeypatch, entry
):
    """Row plan-lineage-to-pr-verification: A -> B (+ signed amendment), approved by B, PR board C."""
    from coding_review_agent_loop.board_change import PLAN_BOARD_CHANGE_LINK_MARKER
    from coding_review_agent_loop.plan_verification import derive_plan_verification_context

    comments = _lineage_plan_comments(tmp_path)
    assert any(PLAN_BOARD_CHANGE_LINK_MARKER in c["body"] for c in comments)
    context = derive_plan_verification_context(
        [IssueComment(author=c["author"]["login"], created_at=c["createdAt"], body=c["body"],
                      author_id=c.get("_rest_author_id")) for c in comments],
        issue_number=56, trusted_actor=_PLAN_ACTOR,
    )
    # The approving board is B, never A or the PR board C.
    assert context.derivation == "lineage"
    assert context.effective_reviewers == ("Codex", "Antigravity")
    runner, config, merges, run_pr_loop = _lineage_strict_run(
        tmp_path, monkeypatch, comments, entry=entry,
    )
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    # Board C reviewed the exact head; planning was never reopened.
    agents = [command[0] for command, _cwd in runner.commands if command[0] in _AGENT_COMMANDS]
    assert sorted(agents) == ["agy", "claude"]
    assert [merge["proof"].head_sha for merge in merges] == ["6367c48dd193d56ea7b0baad25b19455e529f5ee"]
    # The PR handoff audit record compares board C against the approving board B.
    (audit,) = _audits(runner)
    assert "- Added reviewer(s): Claude" in audit
    assert "- Removed reviewer(s): Codex" in audit


@pytest.mark.parametrize("entry", ["ordinary", "fresh"])
def test_malformed_plan_lineage_never_qualifies(tmp_path, monkeypatch, entry):
    """Row plan-link-forged at recovery and qualification: a forged link fails closed."""
    from coding_review_agent_loop.board_change import PLAN_BOARD_CHANGE_LINK_MARKER

    comments = _lineage_plan_comments(tmp_path)
    for comment in comments:
        if PLAN_BOARD_CHANGE_LINK_MARKER in comment["body"]:
            comment["_rest_author_id"] = 99
            comment["author"] = {"login": "intruder"}
    runner, config, merges, run_pr_loop = _lineage_strict_run(
        tmp_path, monkeypatch, comments, entry=entry,
    )
    with pytest.raises(AgentLoopError, match="lineage is inconsistent|not authored"):
        run_pr_loop(runner, pr_number=77, config=config)
    assert merges == []
    assert _agent_commands(runner) == []


def _forge_lost_plan_obligation(comments):
    """Publish item-9 on the first Gemini review; no ledger ever carries or clears it."""
    import dataclasses
    import re

    from coding_review_agent_loop.protocol import UnresolvedReviewItem
    from coding_review_agent_loop.round_metadata import (
        _attach_round_metadata,
        _decode_round_metadata,
    )

    lost = UnresolvedReviewItem(
        item_id="item-9", reviewer="Gemini", source_round=1, text="Lost finding.",
        status="blocking",
    )
    for comment in comments:
        match = re.search(r"<!-- AGENT_LOOP_META: (?P<payload>\S+) -->", comment["body"])
        if match is None:
            continue
        metadata = _decode_round_metadata(match.group("payload"))
        if metadata.flow == "plan" and metadata.role == "reviewer" and metadata.agent == "Gemini":
            body = comment["body"][: match.start()].rstrip("\n")
            comment["body"] = _attach_round_metadata(
                body, dataclasses.replace(metadata, new_items=(*metadata.new_items, lost)),
            )
            return
    raise AssertionError("no Gemini plan review")


@pytest.mark.parametrize("entry", ["ordinary", "fresh"])
@pytest.mark.parametrize("defect", ["added-requirement", "lost-obligation"])
def test_managed_ci_recovery_refuses_an_unbound_requirement_and_a_lost_obligation(
    tmp_path, monkeypatch, entry, defect
):
    """Row plan-approval-gate-live-inputs through managed-CI recovery and strict
    qualification: the shared predicate refuses before any reviewer or merge."""
    import dataclasses

    import coding_review_agent_loop.pr_loop as pr_loop
    import coding_review_agent_loop.pr_loop_support as pr_loop_support
    from coding_review_agent_loop.github import HumanReviewRequirement

    comments = _lineage_plan_comments(tmp_path)
    if defect == "added-requirement":
        added = HumanReviewRequirement(
            source_type="issue_comment", author="operator", created_at="2026-05-23T01:00:00Z",
            url=None, body="Keep the rollout reversible.",
        )
        for module in (pr_loop, pr_loop_support):
            real = module.get_issue_context

            def with_requirement(*args, _real=real, **kwargs):
                context = _real(*args, **kwargs)
                if context.number != 56:
                    return context
                return dataclasses.replace(context, human_requirements=(added,))

            monkeypatch.setattr(module, "get_issue_context", with_requirement)
    else:
        _forge_lost_plan_obligation(comments)
    runner, config, merges, run_pr_loop = _lineage_strict_run(
        tmp_path, monkeypatch, comments, entry=entry,
    )
    reason = {
        # The plan never dispositioned the new requirement (the coder gate).
        "added-requirement": "lacks complete requirement dispositions",
        "lost-obligation": "unreconstructible plan obligation\\(s\\) item-9",
    }[defect]
    with pytest.raises(AgentLoopError, match=reason):
        run_pr_loop(runner, pr_number=77, config=config)
    assert merges == []
    assert _agent_commands(runner) == []


# --- `issue N --keep-issue-open` (#2271) -----------------------------------------------


def _kept_open_metadata(**overrides):
    return _metadata(primary_issue_kept_open=True, expected_closing_issue_ids=(), **overrides)


def _handoff_payload(metadata):
    import json

    encoded = _encode_issue_pr_handoff_metadata(metadata)
    return json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))


def _encode_handoff_payload(payload):
    import json

    return base64.urlsafe_b64encode(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).decode()


def test_kept_open_handoff_round_trips_with_empty_and_other_closing_ids():
    for metadata in (
        _kept_open_metadata(),
        _metadata(primary_issue_kept_open=True, expected_closing_issue_ids=(90,)),
    ):
        encoded = _encode_issue_pr_handoff_metadata(metadata)
        assert _decode_issue_pr_handoff_metadata(encoded) == metadata
    assert "primary_issue_kept_open" not in _handoff_payload(_metadata())
    rendered = format_issue_pr_handoff_comment(
        issue_number=56, pr_number=77, pr_url="https://github.com/OWNER/REPO/pull/77",
        pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee", flow="issue-implementation",
        plan_hash=None, expected_closing_issue_ids=(), primary_issue_kept_open=True,
    )
    assert "Expected closing issues: (none)." in rendered
    assert "Issue #56 stays open." in rendered


@pytest.mark.parametrize("tamper,problem", [
    (lambda p: p.update(primary_issue_kept_open=False), "must be true"),
    (lambda p: p.update(primary_issue_kept_open="yes"), "must be true"),
    (lambda p: p.pop("primary_issue_kept_open"), "must retain"),
    (lambda p: p.update(expected_closing_issue_ids=[56]), "contradicts"),
    (lambda p: (p.pop("expected_closing_issue_ids"), p.pop("contract_hash")), "requires"),
])
def test_tampered_kept_open_handoff_is_rejected(tamper, problem):
    payload = _handoff_payload(_kept_open_metadata())
    tamper(payload)
    with pytest.raises(AgentLoopError, match=problem):
        _decode_issue_pr_handoff_metadata(_encode_handoff_payload(payload))


def _choice_handoff(kept_open, *, ids=None, supersedes=None):
    return _comment(format_issue_pr_handoff_comment(
        issue_number=56, pr_number=77, pr_url=_M936_URL,
        pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee", flow="issue-implementation",
        plan_hash=None, expected_closing_issue_ids=(
            ids if ids is not None else (() if kept_open else (56,))
        ),
        supersedes_hash=supersedes, primary_issue_kept_open=kept_open,
    ))


@pytest.mark.parametrize("kept_first", [False, True])
def test_a_record_that_changes_the_kept_open_choice_never_supersedes(kept_first):
    # Going from open to closing even looks like a proper superset: () < (56,).
    first = _choice_handoff(kept_first)
    second = _choice_handoff(
        not kept_first, supersedes=_m936_contract_hash(() if kept_first else (56,))
    )
    with pytest.raises(AgentLoopError, match="disagree on whether it stays open"):
        resolve_issue_pr_handoff_lineage([first, second], issue_number=56, repo="OWNER/REPO")


def test_a_kept_open_record_widened_by_another_issue_is_the_latest():
    lineage = resolve_issue_pr_handoff_lineage(
        [_choice_handoff(True),
         _choice_handoff(True, ids=(90,), supersedes=_m936_contract_hash(()))],
        issue_number=56, repo="OWNER/REPO",
    )
    assert lineage.latest.expected_closing_issue_ids == (90,)
    assert lineage.latest.primary_issue_kept_open is True


def _authenticate_choice(tmp_path, *, handoff_kept, pr_kept):
    contract = make_pr_contract(
        repository="OWNER/REPO", pr_number=77, origin_flow="issue-implementation",
        primary_issue_number=56, expected_closing_issue_ids=(90,) if pr_kept else (56, 90),
        primary_issue_kept_open=pr_kept,
    )
    runner = FakeRunner(pr_payload={
        "number": 77, "body": "Refs #56\n\nCloses #90", "url": _M936_URL, "comments": [{
            "author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:00Z",
            "body": format_pr_contract_comment(contract),
        }],
    })
    issue = IssueContext(
        number=56, repo="OWNER/REPO", title="Issue", body="", url="",
        comments=(_choice_handoff(handoff_kept, ids=(90,) if handoff_kept else (56, 90)),),
    )
    return authenticate_canonical_issue_pr(
        runner, config=make_config(tmp_path), issue_number=56, issue_context=issue
    )


def test_kept_open_records_authenticate_only_when_both_sides_agree(tmp_path):
    record = _authenticate_choice(tmp_path, handoff_kept=True, pr_kept=True).record
    assert record.primary_issue_kept_open is True
    for handoff_kept in (False, True):
        with pytest.raises(AgentLoopError, match="diverge"):
            _authenticate_choice(tmp_path, handoff_kept=handoff_kept, pr_kept=not handoff_kept)


def _keep_open_candidates(tmp_path, prs, histories, **runner_kwargs):
    from coding_review_agent_loop.issue_pr_handoff import find_open_pr_keeping_issue_open

    runner = FakeRunner(
        open_prs_payload=prs,
        pr_commit_pages=[_commit_page(history) for history in histories for _read in range(2)],
        **runner_kwargs,
    )
    return find_open_pr_keeping_issue_open(
        runner, config=make_config(tmp_path, keep_open_issue_number=56, quiet=False),
        issue_number=56, expected_scope=IssuePrProvenanceScope("OWNER/REPO", 56, "direct"),
    )


_OURS = "Change\n\nAgent-Issue-Provenance: v1 repo=owner/repo issue=56 flow=direct"
_OTHER_FLOW = "Change\n\nAgent-Issue-Provenance: v1 repo=owner/repo issue=56 flow=approved plan=deadbeef01234567"


def test_keep_open_candidates_are_selected_by_commit_provenance(tmp_path, capsys):
    refs = [{"number": number, "body": "Refs #56"} for number in (71, 72, 73)]
    unrelated = {"number": 70, "body": "Touches the same file as #57."}
    found = _keep_open_candidates(
        tmp_path, [unrelated, *refs], [["Change without a trailer"], [_OTHER_FLOW], [_OURS]]
    )
    assert found.pr_number == 73
    log = capsys.readouterr().err
    assert "#71" in log and "#72" in log and "skipping it" in log
    assert _keep_open_candidates(tmp_path, refs[:1], [["No trailer"]]) is None


def test_several_matching_keep_open_candidates_stop_the_run(tmp_path):
    refs = [{"number": number, "body": "Refs #56"} for number in (71, 72)]
    with pytest.raises(AgentLoopError, match=r"Multiple open PRs \(#71, #72\)"):
        _keep_open_candidates(tmp_path, refs, [[_OURS], [_OURS]])


def test_unreadable_keep_open_candidates_never_read_as_no_match(tmp_path):
    refs = [{"number": 71, "body": "Refs #56"}]
    with pytest.raises(AgentLoopError, match="commit provenance could not be read"):
        _keep_open_candidates(tmp_path, refs, [], pr_commit_query_failures=["HTTP 502"] * 10)
    with pytest.raises(AgentLoopError, match="malformed"):
        _keep_open_candidates(tmp_path, [{"number": 71, "body": 5}], [])


@pytest.mark.parametrize("kept_open", [False, True])
def test_integration_merge_leaves_a_kept_open_issue_alone(tmp_path, monkeypatch, capsys, kept_open):
    from types import SimpleNamespace

    import coding_review_agent_loop.integration_close as integration_close
    import coding_review_agent_loop.issue_pr_handoff as handoff_module

    closes = []

    def close(*_args, **kwargs):
        closes.append(kwargs["pr_number"])
        return "closed"

    monkeypatch.setattr(integration_close, "close_child_after_integration_merge", close)
    issue = IssueContext(
        number=56, repo="OWNER/REPO", title="Issue", body="", url="", comments=()
    )
    config = make_config(
        tmp_path, base="integration/work", keep_open_issue_number=56 if kept_open else None
    )
    if kept_open:
        assert integration_close.require_child_closed_or_report(
            FakeRunner(), config=config, issue_context=issue, pr_number=77
        ) is True
        monkeypatch.setattr(
            handoff_module, "authenticate_canonical_issue_pr",
            lambda *_a, **_k: SimpleNamespace(
                pr_number=77, state="MERGED", record=_kept_open_metadata()
            ),
        )
        assert integration_close.reconcile_merged_integration_child(
            FakeRunner(), config=config, issue_number=56, issue_context=issue
        ) is False
        assert closes == []
    else:
        integration_close.require_child_closed_or_report(
            FakeRunner(), config=config, issue_context=issue, pr_number=77
        )
        assert closes == [77]
