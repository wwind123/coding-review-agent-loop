"""Signed reviewer-board amendment records (#943): parser, chain, lineage, ledger."""

from coding_review_agent_loop import round_metadata

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from coding_review_agent_loop.board_amendment import (
    ContractLineage,
    amend_contract,
    apply_board_amendment_to_ledger,
    collect_reviewer_board_amendments,
    format_reviewer_board_amendment_comment,
    parse_reviewer_board_amendment_records,
    reject_misplaced_pr_amendments,
    require_amendment_activation,
    resolve_contract_lineage,
    reviewer_board_amendment_payload,
)
from coding_review_agent_loop.errors import AgentLoopError
from coding_review_agent_loop.github import TrustedHumanActor
from coding_review_agent_loop.plan_review_scheduling import (
    PlanReviewSchedulingContract,
    make_plan_contract,
)
from coding_review_agent_loop.protocol import UnresolvedReviewItem
from coding_review_agent_loop.review_scheduling import make_contract
from coding_review_agent_loop.round_metadata import (
    PostedRoundMetadata,
    PostedRoundRecord,
)
import coding_review_agent_loop.discuss_loop as discuss_loop
import coding_review_agent_loop.issue_loop as issue_loop
import coding_review_agent_loop.panel_evidence as panel_evidence
import coding_review_agent_loop.pr_loop as pr_loop
import coding_review_agent_loop.pr_loop_support as pr_loop_support
import coding_review_agent_loop.round_state as round_state
from agent_loop_helpers import patch_attr_in

BOARD = ("Codex", "Claude", "Antigravity")
C0 = make_plan_contract(BOARD, "primary-then-panel", "Codex")
C1 = make_plan_contract(("Codex", "Claude"), "primary-then-panel", "Codex")


def _comment(body):
    return SimpleNamespace(body=body)


def _amendment_body(**overrides):
    values = {
        "flow": "plan",
        "issue": 942,
        "pr_number": None,
        "original_required_reviewers": BOARD,
        "policy": "primary-then-panel",
        "primary_reviewer": "Codex",
        "removed_reviewers": ("Antigravity",),
        "effective_from_round": 3,
        "rationale": "Antigravity weekly quota exhausted.",
    }
    values.update(overrides)
    return format_reviewer_board_amendment_comment(**values)


def _plan_amendments(comments, issue=942):
    return collect_reviewer_board_amendments(comments, flow="plan", issue_number=issue)


def _checkpoint(index, round_number, contract, digest=None):
    return PostedRoundRecord(
        index=index,
        body="",
        metadata=PostedRoundMetadata(
            flow="plan",
            role="summary",
            agent="Orchestrator",
            round_number=round_number,
            subject="plan",
            phase="scheduler-prelaunch",
            scheduler_contract=contract.as_dict(),
            scheduler_obligation_digest="0" * 16,
            scheduler_selected_reviewers=("Codex",),
            scheduler_reasons=("primary phase",),
            scheduler_final_sweep=False,
            scheduler_force_full=False,
            scheduler_calls_avoided=0,
            reviewer_board_amendment_digest=digest,
        ),
    )


def _neutral(index, round_number, role="reviewer", digest=None):
    return PostedRoundRecord(
        index=index,
        body="",
        metadata=PostedRoundMetadata(
            flow="plan",
            role=role,
            agent="Claude" if role == "reviewer" else "Anthropic Claude",
            round_number=round_number,
            subject="plan",
            reviewer_board_amendment_digest=digest,
        ),
    )


def _plan_contract(metadata):
    if metadata.scheduler_contract is None:
        return None
    return PlanReviewSchedulingContract.from_mapping(metadata.scheduler_contract)


def _drift(persisted, detail):
    return AgentLoopError(f"scheduler contract changed during resume: {detail}")


def _resolve(records, amendments, configured):
    return resolve_contract_lineage(
        records,
        amendments,
        configured,
        contract_from_metadata=_plan_contract,
        drift_error=_drift,
    )


# --- parser, digest, discovery (row record-invalid) -----------------------


def test_signed_record_parses_with_canonical_digest():
    body = _amendment_body()
    records, ignored = parse_reviewer_board_amendment_records(body, comment_locator="c1")
    assert ignored == ()
    (record,) = records
    assert record.removed_reviewers == ("Antigravity",)
    assert record.amended_board(BOARD) == ("Codex", "Claude")
    assert len(record.digest) == 64
    # The digest is canonical: key order and whitespace do not matter.
    payload = json.loads(body.split("```json\n", 1)[1].split("\n```", 1)[0])
    reordered = json.dumps(dict(reversed(list(payload.items()))))
    again, _ = parse_reviewer_board_amendment_records(
        f"```json\n{reordered}\n```\n-- Human Reviewer", comment_locator="c2"
    )
    assert again[0].digest == record.digest


def test_unsigned_record_is_ignored_and_malformed_is_reported():
    unsigned = _amendment_body().replace("-- Human Reviewer", "-- Someone")
    assert parse_reviewer_board_amendment_records(unsigned, comment_locator="c") == ((), ())
    payload = reviewer_board_amendment_payload(
        flow="plan",
        issue=942,
        pr_number=None,
        original_required_reviewers=BOARD,
        policy="primary-then-panel",
        primary_reviewer="Codex",
        removed_reviewers=("Antigravity",),
        effective_from_round=0,
        rationale="quota",
    )
    malformed = f"```json\n{json.dumps(payload)}\n```\n-- Human Reviewer"
    records, ignored = parse_reviewer_board_amendment_records(malformed, comment_locator="c")
    assert records == ()
    assert "effective_from_round must be a positive integer" in ignored[0]
    diagnostics = []
    assert collect_reviewer_board_amendments(
        [_comment(malformed)], flow="plan", issue_number=942, ignored_sink=diagnostics
    ) == ()
    assert diagnostics


def test_unknown_reason_and_flow_scoping_fields_are_malformed():
    for overrides in (
        {"reason": "operator-preference"},
        {"pr_number": 7},
    ):
        body = _amendment_body(**overrides)
        records, ignored = parse_reviewer_board_amendment_records(body, comment_locator="c")
        assert records == () and ignored


def test_identical_duplicates_collapse_and_conflicts_fail_closed():
    body = _amendment_body()
    amendments = _plan_amendments([_comment(body), _comment(body)])
    assert len(amendments) == 1
    conflicting = _plan_amendments(
        [_comment(body), _comment(_amendment_body(removed_reviewers=("Claude",)))]
    )
    with pytest.raises(AgentLoopError, match="never chooses"):
        _resolve([_checkpoint(0, 1, C0)], conflicting, C1)


def test_wrong_issue_wrong_flow_and_wrong_pr_fail_closed():
    with pytest.raises(AgentLoopError, match="names issue #941"):
        _plan_amendments([_comment(_amendment_body(issue=941))])
    pr_body = _amendment_body(flow="pr", issue=None, pr_number=17)
    with pytest.raises(AgentLoopError, match="Post this record on PR #17"):
        _plan_amendments([_comment(pr_body)])
    with pytest.raises(AgentLoopError, match="names PR #17"):
        collect_reviewer_board_amendments([_comment(pr_body)], flow="pr", pr_number=18)
    with pytest.raises(AgentLoopError, match="Post this record on issue #942"):
        collect_reviewer_board_amendments([_comment(_amendment_body())], flow="pr", pr_number=18)
    with pytest.raises(AgentLoopError, match="posted on the owning issue"):
        reject_misplaced_pr_amendments([_comment(pr_body)], issue_number=942)
    # A plan amendment on the issue is not a misplaced PR amendment.
    reject_misplaced_pr_amendments([_comment(_amendment_body())], issue_number=942)


def test_removing_primary_or_leaving_no_secondary_fails_closed():
    (removes_primary,) = _plan_amendments(
        [_comment(_amendment_body(removed_reviewers=("Codex",)))]
    )
    with pytest.raises(AgentLoopError, match="primary is immutable"):
        amend_contract(C0, removes_primary)
    (no_secondary,) = _plan_amendments(
        [_comment(_amendment_body(removed_reviewers=("Claude", "Antigravity")))]
    )
    with pytest.raises(AgentLoopError, match="at least one secondary"):
        amend_contract(C0, no_secondary)
    (wrong_policy,) = _plan_amendments([_comment(_amendment_body(policy="all-reviewers"))])
    with pytest.raises(AgentLoopError, match="persisted policy"):
        amend_contract(C0, wrong_policy)
    (unknown,) = _plan_amendments([_comment(_amendment_body(removed_reviewers=("Gemini",)))])
    with pytest.raises(AgentLoopError, match="not on the persisted board"):
        amend_contract(C0, unknown)


def test_pr_contract_amendment_keeps_policy_primary_and_broad_rules():
    original = make_contract(BOARD, "primary-then-panel", None, "Codex")
    (amendment,) = collect_reviewer_board_amendments(
        [_comment(_amendment_body(flow="pr", issue=None, pr_number=17))],
        flow="pr",
        pr_number=17,
    )
    amended = amend_contract(original, amendment)
    assert amended.required_reviewers == ("Codex", "Claude")
    assert amended.broad_rules == original.broad_rules
    assert amended.broad_rules_digest == original.broad_rules_digest
    assert amended.primary_reviewer == "Codex"


def test_named_pr_backend_outage_requires_one_complete_removal():
    from coding_review_agent_loop.reviewer_seats import (
        ReviewerSeat,
        SeatAgent,
        reviewer_seat_binding,
        validate_pr_backend_outage_amendments,
    )

    def seat(name, backend, model):
        from pathlib import Path
        return SeatAgent(ReviewerSeat(name, backend, (model,)), Path("/tmp") / name)

    config = SimpleNamespace(
        reviewer_seats=("named",),
        reviewer=(
            seat("primary", "codex", "gpt-6-sol"),
            seat("flash", "antigravity", "gemini-flash"),
            seat("opus", "antigravity", "claude-opus"),
        ),
    )
    board = ("primary", "flash", "opus")
    def amendment(removed, reason="backend-unavailable"):
        return SimpleNamespace(
            original_required_reviewers=board,
            removed_reviewers=removed,
            reason=reason,
        )

    with pytest.raises(AgentLoopError, match="must remove every active seat"):
        validate_pr_backend_outage_amendments((amendment(("flash",)),), config)
    validate_pr_backend_outage_amendments((amendment(("flash", "opus")),), config)
    validate_pr_backend_outage_amendments((amendment(("flash",), "seat-unavailable"),), config)
    original_binding = reviewer_seat_binding(config)
    amended_view = SimpleNamespace(
        reviewer_seats=config.reviewer_seats,
        reviewer=config.reviewer[:1],
        pr_seat_binding_override=original_binding,
    )
    assert reviewer_seat_binding(amended_view) == original_binding
    with pytest.raises(AgentLoopError, match="no verified backend binding"):
        validate_pr_backend_outage_amendments((amendment(("unbound",)),), config)


@pytest.mark.parametrize("policy", ["primary-then-panel", "all-reviewers"])
def test_named_plan_signed_outage_requires_complete_removal_and_explicit_restore(tmp_path, policy):
    from coding_review_agent_loop.reviewer_seats import (
        ReviewerSeat, SeatAgent, validate_pr_backend_outage_amendments,
    )

    board = ("primary", "flash", "opus", "other")
    config = SimpleNamespace(
        reviewer_seats=("named",),
        reviewer=tuple(
            SeatAgent(ReviewerSeat(name, backend, (model,)), tmp_path / name)
            for name, backend, model in (
                ("primary", "codex", "gpt-6-sol"),
                ("flash", "antigravity", "gemini-flash"),
                ("opus", "antigravity", "claude-opus"),
                ("other", "claude", "claude-sonnet"),
            )
        ),
    )
    primary = "primary" if policy == "primary-then-panel" else None
    original = make_plan_contract(board, policy, primary)

    def signed(original_board, removed, restored, round_number):
        return format_reviewer_board_amendment_comment(
            flow="plan", issue=942, pr_number=None,
            original_required_reviewers=original_board,
            policy=policy, primary_reviewer=primary,
            removed_reviewers=removed, restored_reviewers=restored,
            effective_from_round=round_number,
            rationale="Shared backend outage or recovery.",
        )

    comments = [
        _comment(signed(board, ("flash", "opus"), (), 2)),
        _comment(signed(("primary", "other"), (), ("flash", "opus"), 3)),
    ]
    amendments = _plan_amendments(comments)
    validate_pr_backend_outage_amendments(amendments, config)
    lineage = resolve_contract_lineage(
        [_checkpoint(0, 1, original)], amendments, original,
        accept_base_configured=True,
        contract_from_metadata=_plan_contract, drift_error=_drift,
    )
    assert lineage.contracts[1].required_reviewers == ("primary", "other")
    assert lineage.contracts[-1].required_reviewers == board
    partial = _plan_amendments([_comment(signed(board, ("flash",), (), 2))])
    with pytest.raises(AgentLoopError, match="must remove every active seat"):
        validate_pr_backend_outage_amendments(partial, config)
    if primary is not None:
        removes_primary = _plan_amendments([_comment(signed(board, ("primary",), (), 2))])
        with pytest.raises(AgentLoopError, match="primary reviewer"):
            amend_contract(original, removes_primary[0], base_board=board)


@pytest.mark.parametrize("policy", ["primary-then-panel", "all-reviewers"])
def test_named_plan_resume_applies_signed_shared_outage_before_panel(tmp_path, policy):
    from agent_loop_helpers import FakeRunner, make_config, structured_plan_review, structured_v1_plan_state
    from coding_review_agent_loop.cli import run_issue_loop
    from coding_review_agent_loop.reviewer_seats import ReviewerSeat, SeatAgent

    flash = SeatAgent(ReviewerSeat("flash", "antigravity", ("Model A",)), tmp_path / "flash")
    opus = SeatAgent(ReviewerSeat("opus", "antigravity", ("Model B",)), tmp_path / "opus")
    unavailable = json.dumps({
        "schema_version": 1, "kind": "agent_unavailable", "retryable": False,
        "category": "provider", "summary": "Shared account unavailable.",
        "suggested_action": "Restore the account.",
    }) + "\n<!-- AGENT_UNAVAILABLE -->\n-- Google Antigravity"
    runner = FakeRunner(
        claude_outputs=[structured_v1_plan_state()],
        codex_outputs=[structured_plan_review()],
        gemini_outputs=[structured_plan_review(reviewer="Google Gemini")],
        antigravity_outputs=[unavailable, unavailable],
        serve_rest_issue_comments=True,
    )
    config = make_config(
        tmp_path, reviewer=("codex", "gemini", flash, opus),
        reviewer_seats=(flash, opus), review_parallel=True,
        plan_review_policy=policy,
        primary_plan_reviewer="codex" if policy == "primary-then-panel" else None,
        human_reviewer_trusted_actors=(TrustedHumanActor("operator", 81),),
        plan_execution_mode="plan-only", agent_max_retries=0, max_rounds=4,
    )
    with pytest.raises(AgentLoopError) as initial_error:
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    assert runner.issue_comments, str(initial_error.value)
    from coding_review_agent_loop.round_state import _extract_round_metadata_records
    initial_records = _extract_round_metadata_records(
        [_comment(entry["body"]) for entry in runner.issue_comments], flow="plan"
    )
    assert any(record.metadata.scheduler_contract for record in initial_records), str(
        initial_error.value
    )
    before = len([cmd for cmd, _ in runner.commands if cmd[0] == "agy"])
    body = format_reviewer_board_amendment_comment(
        flow="plan", issue=56, pr_number=None,
        original_required_reviewers=("Codex", "Gemini", "flash", "opus"),
        policy=policy, primary_reviewer="Codex" if policy == "primary-then-panel" else None,
        removed_reviewers=("flash", "opus"),
        effective_from_round=2 if policy == "primary-then-panel" else 1,
        rationale="The shared Antigravity account is unavailable.",
    )
    runner.issue_comments.append({
        "body": body, "author": {"login": "operator", "id": 81},
        "createdAt": f"2026-05-23T00:00:{len(runner.issue_comments):02d}Z", "id": 995,
    })
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    assert len([cmd for cmd, _ in runner.commands if cmd[0] == "agy"]) == before

    restore_round = 3 if policy == "primary-then-panel" else 2
    from dataclasses import replace
    revised_flash = SeatAgent(ReviewerSeat("flash", "antigravity", ("Model C",)), tmp_path / "flash")
    rebound_config = replace(
        config, reviewer=("codex", "gemini", revised_flash, opus),
        reviewer_seats=(revised_flash, opus), review_parallel=False,
    )
    restored_config = replace(config, review_parallel=False)
    restoration = format_reviewer_board_amendment_comment(
        flow="plan", issue=56, pr_number=None,
        original_required_reviewers=("Codex", "Gemini"),
        policy=policy, primary_reviewer="Codex" if policy == "primary-then-panel" else None,
        removed_reviewers=(), restored_reviewers=("flash", "opus"),
        effective_from_round=restore_round,
        rationale="The shared Antigravity account has recovered.",
    )
    runner.issue_comments.append({
        "body": restoration, "author": {"login": "operator", "id": 81},
        "createdAt": f"2026-05-23T00:00:{len(runner.issue_comments):02d}Z", "id": 996,
    })
    # #1377: the plan is already completely approved by its effective board, so
    # neither the later signed restoration nor a rebound seat model reopens
    # planning: no plan reviewer is invoked and no plan board change is posted.
    agent_clis = {"claude", "codex", "gemini", "agy"}
    agents_before = [cmd for cmd, _ in runner.commands if cmd[0] in agent_clis]
    for rerun in (rebound_config, restored_config):
        assert run_issue_loop(runner, issue_number=56, config=rerun, plan_first=True) == 0
    assert [cmd for cmd, _ in runner.commands if cmd[0] in agent_clis] == agents_before
    assert not any(
        "AGENT_PLAN_BOARD_CHANGE" in entry["body"] for entry in runner.issue_comments
    )


def test_named_pr_seat_local_amendment_reason_is_signed_and_recoverable():
    from coding_review_agent_loop.reviewer_seats import (
        ReviewerSeat, SeatAgent, validate_pr_backend_outage_amendments,
    )

    config = SimpleNamespace(
        reviewer_seats=("named",),
        reviewer=tuple(
            SeatAgent(ReviewerSeat(name, backend, (model,)), Path("/tmp") / name)
            for name, backend, model in (
                ("primary", "codex", "gpt-6-sol"),
                ("flash", "antigravity", "gemini-flash"),
                ("opus", "antigravity", "claude-opus"),
            )
        ),
    )
    board = ("primary", "flash", "opus")
    body = format_reviewer_board_amendment_comment(
        flow="pr", issue=None, pr_number=77, original_required_reviewers=board,
        policy="primary-then-panel", primary_reviewer="primary",
        removed_reviewers=("flash",), effective_from_round=2,
        reason="seat-unavailable", rationale="Only the flash model is unavailable.",
    )
    (record,) = collect_reviewer_board_amendments([_comment(body)], flow="pr", pr_number=77)
    validate_pr_backend_outage_amendments((record,), config)
    reduced = amend_contract(make_contract(board, "primary-then-panel", None, "primary"), record, base_board=board)
    assert reduced.required_reviewers == ("primary", "opus")
    shared_body = format_reviewer_board_amendment_comment(
        flow="pr", issue=None, pr_number=77, original_required_reviewers=board,
        policy="primary-then-panel", primary_reviewer="primary",
        removed_reviewers=("flash",), effective_from_round=2,
        rationale="The Antigravity account is unavailable.",
    )
    (shared,) = collect_reviewer_board_amendments([_comment(shared_body)], flow="pr", pr_number=77)
    with pytest.raises(AgentLoopError, match="must remove every active seat"):
        validate_pr_backend_outage_amendments((shared,), config)

    from coding_review_agent_loop.review_rounds import _unavailable_reviewer_amendment_advisory
    original = make_contract(board, "primary-then-panel", None, "primary")
    lineage = SimpleNamespace(contracts=(original,), removed_reviewers=())
    outcome, round_number, template = _unavailable_reviewer_amendment_advisory(
        pr_number=77, contract=original, lineage=lineage, removed=("flash",),
        fetch_start_round=lambda: 2, seat_local_failure=True,
    )
    assert (outcome, round_number) == ("validated", 2)
    assert template is not None
    (suggested,) = collect_reviewer_board_amendments([_comment(template)], flow="pr", pr_number=77)
    assert suggested.reason == "seat-unavailable"
    validate_pr_backend_outage_amendments((suggested,), config)


def test_named_pr_two_local_failures_advisory_parses_and_resumes():
    from coding_review_agent_loop.review_rounds import _unavailable_reviewer_amendment_advisory
    from coding_review_agent_loop.reviewer_seats import (
        ReviewerSeat, SeatAgent, validate_pr_backend_outage_amendments,
    )

    board = ("primary", "flash", "opus", "other")
    config = SimpleNamespace(
        reviewer_seats=("named",),
        reviewer=tuple(
            SeatAgent(ReviewerSeat(name, backend, (model,)), Path("/tmp") / name)
            for name, backend, model in (
                ("primary", "codex", "gpt-6-sol"),
                ("flash", "antigravity", "gemini-flash"),
                ("opus", "antigravity", "claude-opus"),
                ("other", "antigravity", "gemini-pro"),
            )
        ),
    )
    original = make_contract(board, "primary-then-panel", None, "primary")
    lineage = SimpleNamespace(contracts=(original,), removed_reviewers=())
    outcome, round_number, template = _unavailable_reviewer_amendment_advisory(
        pr_number=77, contract=original, lineage=lineage,
        removed=("flash", "opus"), fetch_start_round=lambda: 2,
        seat_local_failure=True,
    )
    assert (outcome, round_number) == ("validated", 2)
    assert template is not None
    (suggested,) = collect_reviewer_board_amendments(
        [_comment(template)], flow="pr", pr_number=77,
    )
    assert suggested.reason == "seat-unavailable"
    assert suggested.removed_reviewers == ("flash", "opus")
    validate_pr_backend_outage_amendments((suggested,), config)
    reduced = amend_contract(original, suggested, base_board=board)
    assert reduced.required_reviewers == ("primary", "other")


def test_named_pr_mixed_failure_advice_parses_and_validates_on_resume():
    from coding_review_agent_loop.review_rounds import _unavailable_reviewer_amendment_advisory
    from coding_review_agent_loop.reviewer_seats import (
        ReviewerSeat, SeatAgent, validate_pr_backend_outage_amendments,
    )

    board = ("primary", "flash", "opus", "local-gemini", "healthy-gemini")
    config = SimpleNamespace(
        reviewer_seats=("named",),
        reviewer=tuple(
            SeatAgent(ReviewerSeat(name, backend, (model,)), Path("/tmp") / name)
            for name, backend, model in (
                ("primary", "codex", "gpt-6-sol"),
                ("flash", "antigravity", "gemini-flash"),
                ("opus", "antigravity", "claude-opus"),
                ("local-gemini", "gemini", "gemini-pro"),
                ("healthy-gemini", "gemini", "gemini-flash"),
            )
        ),
    )
    original = make_contract(board, "primary-then-panel", None, "primary")
    lineage = SimpleNamespace(contracts=(original,), removed_reviewers=())
    outcome, round_number, template = _unavailable_reviewer_amendment_advisory(
        pr_number=77, contract=original, lineage=lineage,
        removed=("flash", "opus", "local-gemini"), fetch_start_round=lambda: 2,
        seat_local_failure=True, shared_outage_backends=frozenset({"antigravity"}),
        seat_binding_config=config,
    )
    assert (outcome, round_number) == ("validated", 2)
    assert template is not None
    signed = template.replace(
        "<why these backends and seats cannot be reached>",
        "Antigravity account outage; one Gemini model unavailable.",
    )
    (record,) = collect_reviewer_board_amendments(
        [_comment(signed)], flow="pr", pr_number=77,
    )
    assert record.reason == "mixed-unavailable"
    validate_pr_backend_outage_amendments((record,), config)
    assert amend_contract(original, record, base_board=board).required_reviewers == (
        "primary", "healthy-gemini",
    )
    with pytest.raises(AgentLoopError, match="must remove every active seat"):
        validate_pr_backend_outage_amendments(
            (SimpleNamespace(**{**record.__dict__, "removed_reviewers": ("flash", "local-gemini")}),),
            config,
        )


def test_named_pr_two_local_failures_template_recovers_on_original_board(tmp_path):
    from agent_loop_helpers import FakeRunner, make_config, structured_pr_review
    from coding_review_agent_loop.cli import run_pr_loop
    from coding_review_agent_loop.reviewer_seats import ReviewerSeat, SeatAgent

    flash = SeatAgent(ReviewerSeat("flash", "antigravity", ("Model A",)), tmp_path / "flash")
    opus = SeatAgent(ReviewerSeat("opus", "antigravity", ("Model B",)), tmp_path / "opus")
    flash.workdir.mkdir()
    opus.workdir.mkdir()
    unavailable = json.dumps({
        "schema_version": 1, "kind": "agent_unavailable", "retryable": False,
        "category": "environment", "summary": "This model is unavailable.",
        "suggested_action": "Restore this model.",
    }) + "\n<!-- AGENT_UNAVAILABLE -->\n-- Google Antigravity"
    runner = FakeRunner(
        codex_outputs=[structured_pr_review() for _ in range(3)],
        gemini_outputs=[structured_pr_review(reviewer="Google Gemini") for _ in range(3)],
        antigravity_outputs=[
            (structured_pr_review(reviewer="flash (Google Antigravity: Model A)"), 0),
            (structured_pr_review(reviewer="opus (Google Antigravity: Model B)"), 0),
            (unavailable, 0), (unavailable, 0),
        ],
    )
    config = make_config(
        tmp_path, reviewer=("codex", "gemini", flash, opus),
        reviewer_seats=(flash, opus), pr_review_policy="selective-intermediate",
        pre_review_tests=False, agent_max_retries=0,
    )
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    runner.pr_payload["headRefOid"] = "0b3d8b29493059afd7f9912106279c4643ac4939"
    with pytest.raises(AgentLoopError, match="missing required input") as excinfo:
        run_pr_loop(runner, pr_number=77, config=config)
    message = str(excinfo.value)
    assert "flash" in message and "opus" in message
    template = message[message.index("Reviewer board amendment:"):].replace(
        "<why the removed reviewer cannot be reached>",
        "Both named seats exhausted their own model chains.",
    )
    (record,) = collect_reviewer_board_amendments(
        [_comment(template)], flow="pr", pr_number=77,
    )
    assert record.removed_reviewers == ("flash", "opus")
    comment_index = len(runner.pr_payload["comments"])
    runner.pr_payload["comments"].append({
        "body": template, "author": {"login": "coding-review-agent-loop", "id": 424242},
        "createdAt": f"2026-05-23T00:00:{comment_index:02d}Z", "id": 991,
    })
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    assert len(runner.antigravity_outputs) == 0


def test_named_pr_mixed_stop_template_recovers_on_original_board(tmp_path):
    from agent_loop_helpers import FakeRunner, make_config, structured_pr_review
    from coding_review_agent_loop.cli import run_pr_loop
    from coding_review_agent_loop.reviewer_seats import ReviewerSeat, SeatAgent

    flash = SeatAgent(ReviewerSeat("flash", "antigravity", ("Model A",)), tmp_path / "flash")
    opus = SeatAgent(ReviewerSeat("opus", "antigravity", ("Model B",)), tmp_path / "opus")
    flash.workdir.mkdir()
    opus.workdir.mkdir()

    def unavailable(summary, signature):
        return json.dumps({
            "schema_version": 1, "kind": "agent_unavailable", "retryable": False,
            "category": "environment", "summary": summary,
            "suggested_action": "Restore access.",
        }) + "\n<!-- AGENT_UNAVAILABLE -->\n-- " + signature

    runner = FakeRunner(
        codex_outputs=[structured_pr_review() for _ in range(3)],
        gemini_outputs=[
            structured_pr_review(reviewer="Google Gemini") for _ in range(3)
        ] + [unavailable("Model access exhausted.", "Google Gemini")],
        antigravity_outputs=[
            (structured_pr_review(reviewer="flash (Google Antigravity: Model A)"), 0),
            (structured_pr_review(reviewer="opus (Google Antigravity: Model B)"), 0),
            (unavailable("Backend outage on the shared account.", "Google Antigravity"), 0),
            (unavailable("Backend outage on the shared account.", "Google Antigravity"), 0),
        ],
    )
    config = make_config(
        tmp_path, reviewer=("codex", "gemini", flash, opus),
        reviewer_seats=(flash, opus), pr_review_policy="selective-intermediate",
        pre_review_tests=False, agent_max_retries=0,
    )
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    runner.gemini_outputs = [unavailable("Model access exhausted.", "Google Gemini")]
    runner.pr_payload["headRefOid"] = "0b3d8b29493059afd7f9912106279c4643ac4939"
    with pytest.raises(AgentLoopError, match="missing required input") as excinfo:
        run_pr_loop(runner, pr_number=77, config=config)
    message = str(excinfo.value)
    assert "mixed-unavailable" in message
    template = message[message.index("Reviewer board amendment:"):].replace(
        "<why these backends and seats cannot be reached>",
        "Shared account outage and independent Gemini model failure.",
    )
    (record,) = collect_reviewer_board_amendments(
        [_comment(template)], flow="pr", pr_number=77,
    )
    assert set(record.removed_reviewers) == {"Gemini", "flash", "opus"}
    comment_index = len(runner.pr_payload["comments"])
    runner.pr_payload["comments"].append({
        "body": template, "author": {"login": "coding-review-agent-loop", "id": 424242},
        "createdAt": f"2026-05-23T00:00:{comment_index:02d}Z", "id": 991,
    })
    assert run_pr_loop(runner, pr_number=77, config=config) == 0


def test_named_pr_signed_outage_removal_and_explicit_restoration():
    from coding_review_agent_loop.reviewer_seats import (
        ReviewerSeat, SeatAgent, validate_pr_backend_outage_amendments,
    )

    board = ("primary", "flash", "opus", "other")
    config = SimpleNamespace(
        reviewer_seats=("named",),
        reviewer=tuple(
            SeatAgent(ReviewerSeat(name, backend, (model,)), Path("/tmp") / name)
            for name, backend, model in (
                ("primary", "codex", "gpt-6-sol"),
                ("flash", "antigravity", "gemini-flash"),
                ("opus", "antigravity", "claude-opus"),
                ("other", "claude", "claude-sonnet"),
            )
        ),
    )
    original = make_contract(board, "primary-then-panel", None, "primary")

    def signed(original_board, removed, restored, round_number):
        return format_reviewer_board_amendment_comment(
            flow="pr", issue=None, pr_number=17,
            original_required_reviewers=original_board,
            policy="primary-then-panel", primary_reviewer="primary",
            removed_reviewers=removed, restored_reviewers=restored,
            effective_from_round=round_number,
            rationale="Shared backend outage or recovery.",
        )

    comments = [
        _comment(signed(board, ("flash", "opus"), (), 2)),
        _comment(signed(("primary", "other"), (), ("flash", "opus"), 3)),
    ]
    amendments = collect_reviewer_board_amendments(comments, flow="pr", pr_number=17)
    validate_pr_backend_outage_amendments(amendments, config)
    reduced = amend_contract(original, amendments[0], base_board=board)
    assert reduced.required_reviewers == ("primary", "other")
    restored = amend_contract(
        reduced, amendments[1], base_board=board,
        previously_removed=("flash", "opus"),
    )
    assert restored.required_reviewers == board
    with pytest.raises(AgentLoopError, match="primary reviewer"):
        (bad,) = collect_reviewer_board_amendments(
            [_comment(signed(board, ("primary",), (), 2))],
            flow="pr", pr_number=17,
        )
        amend_contract(original, bad, base_board=board)


@pytest.mark.parametrize("seat_local", [False, True])
def test_named_pr_signed_outage_resumes_with_removed_then_restored_seats(tmp_path, monkeypatch, seat_local):

    from agent_loop_helpers import FakeRunner, make_config, structured_coder_followup, structured_pr_review
    from coding_review_agent_loop.cli import run_pr_loop
    from coding_review_agent_loop.reviewer_seats import ReviewerSeat, SeatAgent

    flash = SeatAgent(ReviewerSeat("flash", "antigravity", ("Model A",)), tmp_path / "flash")
    opus = SeatAgent(ReviewerSeat("opus", "antigravity", ("Model B",)), tmp_path / "opus")
    flash.workdir.mkdir()
    opus.workdir.mkdir()
    board = ("Codex", "Gemini", "flash", "opus")
    runner = FakeRunner(
        codex_outputs=[
            structured_pr_review(),
            structured_pr_review(state="blocking", blocking_items=["Fix worker."], summary="Codex blocks."),
            *[structured_pr_review(
                prior_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
            ) for _ in range(4)],
        ],
        gemini_outputs=[
            structured_pr_review(reviewer="Google Gemini") for _ in range(2)
        ] + [structured_pr_review(
            reviewer="Google Gemini",
            prior_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
        ) for _ in range(4)],
        claude_outputs=[structured_coder_followup(addressed_items=["item-1"])],
        antigravity_outputs=[
            (structured_pr_review(reviewer="flash (Google Antigravity: Model A)"), 0),
            (structured_pr_review(reviewer="opus (Google Antigravity: Model B)"), 0),
        ],
    )
    config = make_config(
        tmp_path, reviewer=("codex", "gemini", flash, opus), reviewer_seats=(flash, opus),
        human_reviewer_trusted_actors=(TrustedHumanActor("human-reviewer", 81),),
        pr_review_policy="selective-intermediate", max_rounds=4,
        pre_review_tests=False, agent_max_retries=0,
    )
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    runner.pr_payload["headRefOid"] = "0b3d8b29493059afd7f9912106279c4643ac4939"
    if seat_local:
        runner.antigravity_outputs.append((
            structured_pr_review(reviewer="opus (Google Antigravity: Model B)"), 0,
        ))

    def append_amendment(original_board, removed, restored, round_number):
        comment_index = len(runner.pr_payload["comments"])
        body = format_reviewer_board_amendment_comment(
            flow="pr", issue=None, pr_number=77,
            original_required_reviewers=original_board,
            policy="selective-intermediate", primary_reviewer=None,
            removed_reviewers=removed, restored_reviewers=restored,
            effective_from_round=round_number,
            reason="seat-unavailable" if seat_local and removed else None,
            rationale="Shared backend outage or recovery.",
        )
        runner.pr_payload["comments"].append({
            "body": body,
            "author": {"login": "human-reviewer", "id": 81},
            "createdAt": f"2026-05-23T00:00:{comment_index:02d}Z",
            "id": 900 + round_number,
        })

    removed_seats = ("flash",) if seat_local else ("flash", "opus")
    append_amendment(board, removed_seats, (), 1)
    before = len(runner.commands)
    original_post = pr_loop_support.post_pr_comment

    def interrupt_after_coder(*args, **kwargs):
        result = original_post(*args, **kwargs)
        match = discuss_loop.ROUND_RESUME_MARKER_RE.search(kwargs["body"])
        if match and round_metadata._decode_round_metadata(match["payload"]).role == "coder":
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as patch:
        patch_attr_in(patch, (pr_loop_support, pr_loop, issue_loop), "post_pr_comment", interrupt_after_coder)
        with pytest.raises(KeyboardInterrupt):
            run_pr_loop(runner, pr_number=77, config=config)
    assert not any(cmd[0] == "agy" and "Model A" in cmd for cmd, _ in runner.commands[before:])

    append_amendment(tuple(name for name in board if name not in removed_seats), (), removed_seats, 2)
    runner.antigravity_outputs.extend([
        (structured_pr_review(
            reviewer="flash (Google Antigravity: Model A)",
            prior_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
        ), 0),
        (structured_pr_review(
            reviewer="opus (Google Antigravity: Model B)",
            prior_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
        ), 0),
    ])
    before = len(runner.commands)
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    models = [cmd[cmd.index("--model") + 1] for cmd, _ in runner.commands[before:]
              if cmd[0] == "agy" and "--model" in cmd]
    assert models == ["Model A", "Model B"] if not seat_local else ["Model A"]
    from coding_review_agent_loop.round_state import _extract_round_metadata_records
    checkpoints = [
        record.metadata for record in _extract_round_metadata_records(
            [_comment(comment["body"]) for comment in runner.pr_payload["comments"]], flow="pr"
        ) if record.metadata.phase == "scheduler-prelaunch"
    ]
    assert any(checkpoint.scheduler_contract["required_reviewers"] == [
        name for name in board if name not in removed_seats
    ]
               and checkpoint.reviewer_board_amendment_digest for checkpoint in checkpoints)
    assert any(checkpoint.scheduler_contract["required_reviewers"] == list(board)
               and checkpoint.reviewer_board_amendment_digest for checkpoint in checkpoints)


# --- lineage (rows digest-binding, chain-link-interval, post-amend-old-board)


def test_no_amendment_is_the_historical_immutability_rule():
    lineage = _resolve([_checkpoint(0, 1, C0)], (), C0)
    assert lineage.active_amendment is None
    with pytest.raises(AgentLoopError, match="configured contract does not match"):
        _resolve([_checkpoint(0, 1, C0)], (), C1)


def test_contract_neutral_records_never_drift_and_amendment_rescues_legacy_history():
    comments = [_comment("x")] * 5 + [_comment(_amendment_body(effective_from_round=2))]
    amendments = _plan_amendments(comments)
    records = [
        _neutral(0, 1, role="coder"),
        _checkpoint(1, 1, C0),
        _neutral(2, 1),
        _checkpoint(3, 2, C0),  # the old checkpoint of round N, pre-amendment
        _neutral(4, 2),
        _checkpoint(6, 2, C1, digest=amendments[0].digest),
        _neutral(7, 2, role="coder"),
    ]
    lineage = _resolve(records, amendments, C1)
    assert lineage.contracts == (C0, C1)
    assert lineage.pending_amendments == ()
    assert lineage.removed_reviewers == ("Antigravity",)


def test_post_amendment_record_needs_amended_contract_and_exact_digest():
    comments = [_comment("x")] * 3 + [_comment(_amendment_body(effective_from_round=2))]
    amendments = _plan_amendments(comments)
    digest = amendments[0].digest
    base = [_checkpoint(0, 1, C0), _checkpoint(1, 2, C0)]
    # Old board after the amendment comment.
    with pytest.raises(AgentLoopError, match="does not carry its amended contract"):
        _resolve([*base, _checkpoint(5, 2, C0)], amendments, C1)
    # Amended board without a digest.
    with pytest.raises(AgentLoopError, match="does not carry its amended contract"):
        _resolve([*base, _checkpoint(5, 2, C1)], amendments, C1)
    # A wrong digest.
    with pytest.raises(AgentLoopError, match="unknown reviewer-board amendment digest"):
        _resolve([*base, _checkpoint(5, 2, C1, digest="f" * 64)], amendments, C1)
    # A digest on a contract-neutral record.
    with pytest.raises(AgentLoopError, match="contract-neutral"):
        _resolve([*base, _neutral(5, 2, digest=digest)], amendments, C1)
    # A pre-amendment record may not already carry the digest.
    with pytest.raises(AgentLoopError, match="original contract"):
        _resolve([_checkpoint(0, 1, C0), _checkpoint(1, 2, C1, digest=digest)], amendments, C1)


def test_chain_link_intervals_judge_each_record_by_one_link():
    c2 = make_plan_contract(("Codex", "Claude"), "primary-then-panel", "Codex")
    board3 = ("Codex", "Claude", "Antigravity", "Gemini")
    base = make_plan_contract(board3, "primary-then-panel", "Codex")
    first_mid = make_plan_contract(BOARD, "primary-then-panel", "Codex")
    comments = [_comment("x")] * 10
    comments[2] = _comment(
        _amendment_body(
            original_required_reviewers=board3,
            removed_reviewers=("Gemini",),
            effective_from_round=2,
        )
    )
    comments[5] = _comment(_amendment_body(effective_from_round=3))
    amendments = _plan_amendments(comments)
    d1, d2 = (record.digest for record in amendments)
    history = [_checkpoint(0, 1, base), _checkpoint(3, 2, first_mid, digest=d1)]
    lineage = _resolve([*history, _checkpoint(6, 3, c2, digest=d2)], amendments, c2)
    assert lineage.contracts == (base, first_mid, c2)
    assert lineage.removed_reviewers == ("Gemini", "Antigravity")
    # A stale link-1 checkpoint after the second amendment fails closed.
    with pytest.raises(AgentLoopError, match="does not carry its amended contract"):
        _resolve([*history, _checkpoint(6, 3, first_mid, digest=d1)], amendments, c2)


def test_chain_gaps_order_and_unmatched_records_fail_closed():
    comments = [_comment("x")] * 6
    comments[2] = _comment(_amendment_body(effective_from_round=3))
    comments[4] = _comment(
        _amendment_body(
            original_required_reviewers=("Codex", "Claude"),
            removed_reviewers=("Claude",),
            effective_from_round=3,
        )
    )
    with pytest.raises(AgentLoopError):
        _resolve([_checkpoint(0, 1, C0)], _plan_amendments(comments), C1)
    unmatched = _plan_amendments(
        [_comment(_amendment_body(original_required_reviewers=("Codex", "Gemini", "Claude")))]
    )
    with pytest.raises(AgentLoopError, match="match no persisted scheduler contract"):
        _resolve([_checkpoint(0, 1, C0)], unmatched, C1)
    with pytest.raises(AgentLoopError, match="unmatched"):
        _resolve([_neutral(0, 1)], _plan_amendments([_comment(_amendment_body())]), None)


def test_re_adding_a_removed_reviewer_is_drift():
    comments = [_comment("x")] * 2 + [_comment(_amendment_body(effective_from_round=2))]
    amendments = _plan_amendments(comments)
    records = [_checkpoint(0, 1, C0), _checkpoint(4, 2, C1, digest=amendments[0].digest)]
    with pytest.raises(AgentLoopError, match="configured contract does not match"):
        _resolve(records, amendments, C0)


# --- activation (row activation-mismatch) ---------------------------------


def test_activation_requires_the_resume_start_round():
    comments = [_comment("x")] * 2 + [_comment(_amendment_body(effective_from_round=3))]
    amendments = _plan_amendments(comments)
    lineage = _resolve([_checkpoint(0, 1, C0), _checkpoint(1, 2, C0)], amendments, C1)
    assert lineage.pending_amendments == amendments
    require_amendment_activation(
        lineage, start_round_number=3, template=lambda amendment, n: "unused"
    )
    for wrong in (2, 4):
        with pytest.raises(AgentLoopError, match=f"re-enters round {wrong}") as excinfo:
            require_amendment_activation(
                lineage,
                start_round_number=wrong,
                template=lambda amendment, n: f"TEMPLATE effective {n}",
            )
        assert f"TEMPLATE effective {wrong}" in str(excinfo.value)
    # Once a digest-bound record exists the lineage rules govern instead.
    bound = _resolve(
        [
            _checkpoint(0, 1, C0),
            _checkpoint(1, 2, C0),
            _checkpoint(4, 3, C1, digest=amendments[0].digest),
        ],
        amendments,
        C1,
    )
    require_amendment_activation(bound, start_round_number=5, template=lambda a, n: "")


# --- ledger view (row sole-owner-reassign) --------------------------------


def _item(item_id, reviewer, *, owners=(), states=(), status="blocking"):
    return UnresolvedReviewItem(
        item_id=item_id,
        reviewer=reviewer,
        source_round=1,
        text=f"{item_id} text",
        status=status,
        resolution_owners=owners,
        owner_states=states,
    )


def test_ledger_view_reassigns_sole_owner_and_legacy_implicit_owner():
    items = (
        _item("item-1", "Codex", owners=("Antigravity",), states=(("Antigravity", "pending"),)),
        _item("item-2", "Antigravity", status="same-plan"),  # pre-change implicit ownership
        _item("item-3", "Claude"),  # implicit owner that remains on the board
        _item(
            "item-4",
            "Claude",
            owners=("Claude", "Antigravity"),
            states=(("Claude", "pending"), ("Antigravity", "pending")),
        ),
        _item("item-5", "Antigravity", status="resolved"),
    )
    view, reassignments = apply_board_amendment_to_ledger(
        items,
        removed_reviewers=("Antigravity",),
        remaining_reviewers=("Codex", "Claude"),
        primary_reviewer="Codex",
    )
    by_id = {item.item_id: item for item in view}
    assert by_id["item-1"].resolution_owners == ("Codex",)
    assert by_id["item-1"].owner_states == (("Codex", "pending"),)
    assert by_id["item-2"].resolution_owners == ("Codex",)
    assert by_id["item-2"].reviewer == "Antigravity"  # author is history
    assert by_id["item-2"].status == "same-plan"  # never auto-cleared
    assert by_id["item-3"] == items[2]  # untouched, including empty ownership
    assert by_id["item-4"].resolution_owners == ("Claude",)
    assert by_id["item-4"].owner_states == (("Claude", "pending"),)
    assert by_id["item-5"] == items[4]
    assert [entry.item_id for entry in reassignments] == ["item-1", "item-2", "item-4"]
    # Idempotent: applying the view again changes nothing.
    again, second = apply_board_amendment_to_ledger(
        view,
        removed_reviewers=("Antigravity",),
        remaining_reviewers=("Codex", "Claude"),
        primary_reviewer="Codex",
    )
    assert again == view and second == ()


def test_ledger_view_without_primary_reassigns_to_every_remaining_reviewer():
    view, _ = apply_board_amendment_to_ledger(
        (_item("item-1", "Antigravity"),),
        removed_reviewers=("Antigravity",),
        remaining_reviewers=("Codex", "Claude"),
        primary_reviewer=None,
    )
    assert view[0].resolution_owners == ("Codex", "Claude")
    assert dict(view[0].owner_states) == {"Codex": "pending", "Claude": "pending"}


def test_lineage_dataclass_reports_active_amendment():
    assert ContractLineage(contracts=(C0,), amendments=(), pending_amendments=()).active_digest is None


def test_amendment_only_comment_is_not_a_signed_human_requirement():
    from coding_review_agent_loop.board_amendment import is_reviewer_board_amendment_only
    from coding_review_agent_loop.github import _parse_issue_human_requirements
    from coding_review_agent_loop.protocol import parse_signed_human_requirement_body

    body = _amendment_body()
    assert is_reviewer_board_amendment_only(parse_signed_human_requirement_body(body))
    mixed = body.replace("Reviewer board amendment:", "Also please add a CLI flag.")
    assert not is_reviewer_board_amendment_only(parse_signed_human_requirement_body(mixed))
    parsed = _parse_issue_human_requirements(
        {"comments": [{"body": body}, {"body": mixed}, {"body": "Plain ask.\n-- Human Reviewer"}]}
    )
    assert [item.body.startswith("Also please") for item in parsed].count(True) == 1
    assert len(parsed) == 2


def test_signed_amendment_with_invalid_json_is_reported():
    body = _amendment_body().replace('"flow": "plan",', '"flow": "plan"')  # drop a comma
    records, ignored = parse_reviewer_board_amendment_records(body, comment_locator="issue #942 comment 4")
    assert records == ()
    assert len(ignored) == 1
    assert "issue #942 comment 4" in ignored[0] and "invalid JSON" in ignored[0]
    diagnostics = []
    assert collect_reviewer_board_amendments(
        [_comment(body)], flow="plan", issue_number=942, ignored_sink=diagnostics
    ) == ()
    assert diagnostics == [ignored[0].replace("issue #942 comment 4", "issue #942 comment 1")]
    # An unrelated signed fence with invalid JSON is not an amendment diagnostic.
    unrelated = "```json\n{not json\n```\n-- Human Reviewer"
    assert parse_reviewer_board_amendment_records(unrelated, comment_locator="c") == ((), ())


def test_malformed_amendment_comment_is_not_a_signed_requirement_on_issue_or_pr():
    from coding_review_agent_loop.board_amendment import is_reviewer_board_amendment_only
    from coding_review_agent_loop.github import (
        _parse_issue_human_requirements,
        _parse_pr_human_requirements,
    )
    from coding_review_agent_loop.protocol import parse_signed_human_requirement_body

    valid = _amendment_body()
    malformed = valid.replace('"flow": "plan",', '"flow": "plan"')  # invalid JSON
    # Discovery still reports it as an ignored malformed record.
    _records, ignored = parse_reviewer_board_amendment_records(malformed, comment_locator="c")
    assert ignored and "invalid JSON" in ignored[0]
    assert is_reviewer_board_amendment_only(parse_signed_human_requirement_body(malformed))
    ordinary = "Please keep the CLI flag stable.\n-- Human Reviewer"
    comments = [{"body": malformed}, {"body": valid}, {"body": ordinary}]
    for parse in (_parse_issue_human_requirements, _parse_pr_human_requirements):
        parsed = parse({"comments": comments})
        assert [item.body for item in parsed] == ["Please keep the CLI flag stable."]
    # Malformed JSON mixed with other text stays a signed requirement.
    mixed = malformed.replace("Reviewer board amendment:", "Also rename the flag.")
    assert not is_reviewer_board_amendment_only(parse_signed_human_requirement_body(mixed))


# --- restoration (#984) ---------------------------------------------------


def _restore_body(**overrides):
    values = {
        "original_required_reviewers": ("Codex", "Claude"),
        "removed_reviewers": (),
        "restored_reviewers": ("Antigravity",),
        "effective_from_round": 4,
        "rationale": "Antigravity quota returned; probe answered in 6.6 s.",
    }
    values.update(overrides)
    return _amendment_body(**values)


def _remove_restore_comments():
    comments = [_comment("x")] * 8
    comments[1] = _comment(_amendment_body(effective_from_round=2))
    comments[4] = _comment(_restore_body(effective_from_round=4))
    return comments


def test_removal_only_digest_is_unchanged_by_the_optional_restore_key():
    import hashlib

    (record,) = _plan_amendments([_comment(_amendment_body())])
    payload = json.loads(_amendment_body().split("```json\n", 1)[1].split("\n```", 1)[0])
    assert "restored_reviewers" not in payload
    legacy = hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    assert record.digest == legacy
    assert record.restored_reviewers == ()


def test_restoration_record_parses_and_malformed_restorations_are_reported():
    records, ignored = parse_reviewer_board_amendment_records(_restore_body(), comment_locator="c")
    assert ignored == ()
    (record,) = records
    assert record.reason == "backend-recovered"
    assert record.removed_reviewers == ()
    assert record.restored_reviewers == ("Antigravity",)
    for overrides, problem in (
        ({"restored_reviewers": ()}, "removed_reviewers must be non-empty"),
        (
            {"removed_reviewers": ("Claude",), "restored_reviewers": ("Claude",)},
            "both removed and restored",
        ),
        ({"reason": "backend-unavailable"}, "restoration-only record"),
    ):
        found, problems = parse_reviewer_board_amendment_records(
            _restore_body(**overrides), comment_locator="c"
        )
        assert found == () and problem in problems[0]
    found, problems = parse_reviewer_board_amendment_records(
        _amendment_body(reason="backend-recovered"), comment_locator="c"
    )
    assert found == () and "removal-only record" in problems[0]


def test_restore_of_removed_reviewer_is_required_from_its_effective_round():
    amendments = _plan_amendments(_remove_restore_comments())
    d1, d2 = (record.digest for record in amendments)
    records = [
        _checkpoint(0, 1, C0),
        _checkpoint(2, 2, C1, digest=d1),
        _checkpoint(3, 3, C1, digest=d1),
        _checkpoint(5, 4, C0, digest=d2),
    ]
    lineage = _resolve(records, amendments, C0)
    assert lineage.contracts == (C0, C1, C0)
    # C0 order is preserved, and nothing is removed any more.
    assert lineage.current_board == BOARD
    assert lineage.removed_reviewers == ()
    assert lineage.restoration_rounds == {"Antigravity": 4}
    # A round-4 record still on the reduced board fails closed.
    with pytest.raises(AgentLoopError, match="does not carry its amended contract"):
        _resolve([*records[:3], _checkpoint(5, 4, C1, digest=d1)], amendments, C0)
    # Pending restoration: activation must be the round the resume re-enters.
    pending = _resolve(records[:3], amendments, C0)
    assert pending.pending_amendments == (amendments[1],)
    require_amendment_activation(pending, start_round_number=4, template=lambda a, n: "")
    with pytest.raises(AgentLoopError, match="re-enters round 5"):
        require_amendment_activation(pending, start_round_number=5, template=lambda a, n: "")


def test_restoring_a_mid_board_reviewer_keeps_c0_order():
    middle = ("Codex", "Antigravity", "Claude")
    base = make_plan_contract(middle, "primary-then-panel", "Codex")
    reduced = make_plan_contract(("Codex", "Claude"), "primary-then-panel", "Codex")
    comments = [_comment("x")] * 6
    comments[1] = _comment(
        _amendment_body(original_required_reviewers=middle, effective_from_round=2)
    )
    comments[4] = _comment(_restore_body(effective_from_round=4))
    amendments = _plan_amendments(comments)
    d1, d2 = (record.digest for record in amendments)
    assert amendments[1].amended_board(middle) == middle
    lineage = _resolve(
        [
            _checkpoint(0, 1, base),
            _checkpoint(2, 2, reduced, digest=d1),
            _checkpoint(5, 4, base, digest=d2),
        ],
        amendments,
        base,
    )
    assert lineage.contracts == (base, reduced, base)
    assert lineage.current_board == middle
    # The appended order would be drift, not the restored C0 board.
    appended = make_plan_contract(("Codex", "Claude", "Antigravity"), "primary-then-panel", "Codex")
    with pytest.raises(AgentLoopError, match="configured contract does not match"):
        _resolve(
            [
                _checkpoint(0, 1, base),
                _checkpoint(2, 2, reduced, digest=d1),
                _checkpoint(5, 4, base, digest=d2),
            ],
            amendments,
            appended,
        )


def test_restore_naming_a_reviewer_never_removed_fails_closed():
    # The run started on the reduced board: Antigravity was never on it.
    with pytest.raises(AgentLoopError, match="never removed by an earlier amendment"):
        _resolve(
            [_checkpoint(0, 1, C1)],
            _plan_amendments([_comment("x"), _comment(_restore_body(effective_from_round=2))]),
            C0,
        )
    # A reviewer already on the board cannot be restored.
    (already,) = _plan_amendments(
        [_comment(_restore_body(original_required_reviewers=BOARD, restored_reviewers=("Claude",)))]
    )
    with pytest.raises(AgentLoopError, match="already on the persisted board"):
        amend_contract(C0, already)
    # Without the chain context a restoration never applies.
    (restore,) = _plan_amendments([_comment(_restore_body())])
    with pytest.raises(AgentLoopError, match="never removed"):
        amend_contract(C1, restore)


def test_remove_restore_remove_chain_resolves_each_round():
    comments = _remove_restore_comments()
    comments[6] = _comment(_amendment_body(effective_from_round=6))
    amendments = _plan_amendments(comments)
    d1, d2, d3 = (record.digest for record in amendments)
    records = [
        _checkpoint(0, 1, C0),
        _checkpoint(2, 2, C1, digest=d1),
        _checkpoint(3, 3, C1, digest=d1),
        _checkpoint(5, 4, C0, digest=d2),
        _checkpoint(7, 6, C1, digest=d3),
    ]
    lineage = _resolve(records, amendments, C1)
    assert lineage.contracts == (C0, C1, C0, C1)
    assert lineage.amendments == amendments
    assert lineage.removed_reviewers == ("Antigravity",)
    assert lineage.restoration_rounds == {}
    # Round 4 must carry the restored board, not the removal link's.
    with pytest.raises(AgentLoopError, match="does not carry its amended contract"):
        _resolve(
            [*records[:3], _checkpoint(5, 4, C1, digest=d1), records[4]], amendments, C1
        )
    # Two distinct records amending one board are still a conflict.
    comments[6] = _comment(_amendment_body(removed_reviewers=("Claude",), effective_from_round=6))
    comments[7] = _comment(_amendment_body(effective_from_round=7))
    with pytest.raises(AgentLoopError, match="never chooses"):
        _resolve(records[:4], _plan_amendments(comments), C1)


def test_restoration_does_not_reopen_reassigned_and_cleared_items():
    amendments = _plan_amendments(_remove_restore_comments())
    d1, d2 = (record.digest for record in amendments)
    lineage = _resolve(
        [_checkpoint(0, 1, C0), _checkpoint(2, 2, C1, digest=d1), _checkpoint(5, 4, C0, digest=d2)],
        amendments,
        C0,
    )
    # The ledger persisted after the removal round: Antigravity's findings were
    # reassigned to the primary, which cleared one of them.
    persisted = (
        _item(
            "item-1",
            "Antigravity",
            owners=("Codex",),
            states=(("Codex", "cleared"),),
            status="resolved",
        ),
        _item("item-2", "Antigravity", owners=("Codex",), states=(("Codex", "pending"),)),
    )
    view, reassignments = apply_board_amendment_to_ledger(
        persisted,
        removed_reviewers=lineage.removed_reviewers,
        remaining_reviewers=lineage.current_board,
        primary_reviewer="Codex",
    )
    assert view == persisted and reassignments == ()


def test_restored_reviewer_must_reapprove_and_summary_names_it():
    from coding_review_agent_loop.board_amendment import (
        amendment_summary_line,
        predates_restoration,
        render_amendment_audit_comment,
        restoration_rounds_from_comments,
    )
    from coding_review_agent_loop.plan_review_scheduling import (
        PlanCandidateKey,
        surfaced_requirement_id_digest,
    )

    comments = _remove_restore_comments()
    amendments = _plan_amendments(comments)
    d1, d2 = (record.digest for record in amendments)
    lineage = _resolve(
        [_checkpoint(0, 1, C0), _checkpoint(2, 2, C1, digest=d1), _checkpoint(5, 4, C0, digest=d2)],
        amendments,
        C0,
    )
    assert restoration_rounds_from_comments(comments, flow="plan") == {"Antigravity": 4}
    assert restoration_rounds_from_comments(comments, flow="pr") == {}
    assert predates_restoration(lineage.restoration_rounds, "Antigravity", 1)
    assert not predates_restoration(lineage.restoration_rounds, "Antigravity", 4)
    assert not predates_restoration(lineage.restoration_rounds, "Claude", 1)

    key = PlanCandidateKey(
        subject="a" * 64,
        aggregate_plan_identity="b" * 64,
        execution_strategy_identity="c" * 32,
        risk_test_matrix_identity="d" * 32,
        surfaced_requirement_id_digest=surfaced_requirement_id_digest(()),
    )

    def approval(agent, round_number, index):
        return PostedRoundRecord(
            index=index,
            body="",
            metadata=PostedRoundMetadata(
                flow="plan",
                role="reviewer",
                agent=agent,
                round_number=round_number,
                subject=key.subject,
                state="approved",
                plan_candidate_key=key.as_dict(),
            ),
        )

    def carried(records):
        return panel_evidence._carried_plan_approvals(
            records,
            current_key=key,
            required_reviewers=BOARD,
            surfaced_requirement_ids=(),
            panel_evidence=panel_evidence.PlanPanelEvidence(
                opening_index=0, opening_source="operator"
            ),
            primary_reviewer="Codex",
            restoration_rounds=lineage.restoration_rounds,
        )

    # A pre-removal approval of the very same plan does not carry.
    stale = (approval("Codex", 1, 1), approval("Claude", 1, 2), approval("Antigravity", 1, 3))
    assert carried(stale) == ("Claude", "Codex")
    assert carried((*stale, approval("Antigravity", 4, 9))) == ("Antigravity", "Claude", "Codex")

    note = amendment_summary_line(lineage)
    assert "restored Antigravity (from round 4, must re-approve)" in note
    assert "required board now Codex, Claude, Antigravity" in note
    audit = render_amendment_audit_comment(lineage, start_round_number=4, reassignments=())
    assert "- Removed reviewer(s): none (backend-recovered)" in audit
    assert "Restored reviewer(s): Antigravity" in audit and "not re-opened" in audit


def test_drift_error_offers_a_restore_template_when_config_adds_a_reviewer():
    from coding_review_agent_loop.board_amendment import added_in_config

    assert added_in_config(C1, C0) == ("Antigravity",)
    assert added_in_config(C0, C1) is None
    clause = panel_evidence._board_amendment_route_clause(
        flow="plan",
        issue_number=942,
        pr_number=None,
        persisted=C1,
        configured=C0,
        start_round_number=lambda: 4,
    )
    assert "restore it with a signed reviewer-board amendment" in clause
    (record,) = _plan_amendments([_comment(clause.split("\n\n", 1)[1])])
    assert record.restored_reviewers == ("Antigravity",)
    assert record.removed_reviewers == ()
    assert record.effective_from_round == 4


# --- CRLF, unreadable records, base-board acceptance, repost hints (#1133) ------


def _crlf(body):
    return body.replace("\n", "\r\n")


def test_crlf_signed_amendment_parses_with_the_lf_digest_and_is_not_a_requirement():
    from coding_review_agent_loop.github import _parse_pr_human_requirements

    lf = _amendment_body(flow="pr", issue=None, pr_number=77)
    (lf_record,) = collect_reviewer_board_amendments(
        [_comment(lf)], flow="pr", pr_number=77
    )
    (crlf_record,) = collect_reviewer_board_amendments(
        [_comment(_crlf(lf))], flow="pr", pr_number=77
    )
    assert crlf_record.digest == lf_record.digest
    ordinary = "Please keep the CLI flag stable.\n-- Human Reviewer"
    parsed = _parse_pr_human_requirements(
        {"comments": [{"body": _crlf(lf)}, {"body": ordinary}]}
    )
    assert [item.body for item in parsed] == ["Please keep the CLI flag stable."]


def _tilde_body():
    return _amendment_body().replace("```json", "~~~json").replace("\n```", "\n~~~")


def test_amendment_shaped_unreadable_block_is_reported_and_not_a_requirement():
    from coding_review_agent_loop.board_amendment import is_reviewer_board_amendment_only
    from coding_review_agent_loop.github import _parse_pr_human_requirements
    from coding_review_agent_loop.protocol import parse_signed_human_requirement_body

    body = _tilde_body()
    records, ignored = parse_reviewer_board_amendment_records(body, comment_locator="c1")
    assert records == ()
    assert len(ignored) == 1 and "fence could not be read" in ignored[0]
    assert is_reviewer_board_amendment_only(parse_signed_human_requirement_body(body))
    assert not _parse_pr_human_requirements({"comments": [{"body": body}]})


def test_prose_mentioning_the_kind_stays_a_requirement_without_amendment_diagnostic():
    from coding_review_agent_loop.board_amendment import is_reviewer_board_amendment_only
    from coding_review_agent_loop.protocol import parse_signed_human_requirement_body

    prose = "Do not use a reviewer-board-amendment here.\n-- Human Reviewer"
    with_tilde = _tilde_body().replace(
        "Reviewer board amendment:", "Please also rename the flag."
    )
    malformed_strict = _amendment_body().replace('"flow": "plan",', '"flow": "plan"').replace(
        "Reviewer board amendment:", "Please also rename the flag."
    )
    for body, expected in ((prose, 0), (with_tilde, 0), (malformed_strict, 1)):
        _records, ignored = parse_reviewer_board_amendment_records(body, comment_locator="c")
        assert len(ignored) == expected
        assert not is_reviewer_board_amendment_only(parse_signed_human_requirement_body(body))
    assert "invalid JSON" in parse_reviewer_board_amendment_records(
        malformed_strict, comment_locator="c"
    )[1][0]


def test_resolver_accepts_the_base_board_only_when_asked_and_never_other_boards():
    (amendment,) = _plan_amendments([_comment(_amendment_body(effective_from_round=2))])
    base = [_checkpoint(0, 1, C0)]
    kwargs = dict(
        contract_from_metadata=_plan_contract, drift_error=_drift, accept_base_configured=True
    )
    for configured in (C0, C1):
        lineage = resolve_contract_lineage(base, [amendment], configured, **kwargs)
        assert lineage.contracts[-1] == C1
    reordered = make_plan_contract(("Claude", "Codex"), "primary-then-panel", "Codex")
    with pytest.raises(AgentLoopError, match="does not match it"):
        resolve_contract_lineage(base, [amendment], reordered, **kwargs)
    with pytest.raises(AgentLoopError, match="does not match it"):
        _resolve(base, [amendment], C0)


def test_stale_record_detail_is_tagged_and_drift_builders_print_the_repost_round():
    from coding_review_agent_loop.board_amendment import (
        STALE_UNREAD_AMENDMENT_HINT,
        stale_unread_amendment_locator,
    )

    comments = [_comment("x")] * 3 + [_comment(_amendment_body(effective_from_round=2))]
    amendments = _plan_amendments(comments)
    base = [_checkpoint(0, 1, C0), _checkpoint(5, 2, C0)]
    with pytest.raises(AgentLoopError) as excinfo:
        _resolve(base, amendments, C1)
    assert STALE_UNREAD_AMENDMENT_HINT in str(excinfo.value)
    locator = stale_unread_amendment_locator(str(excinfo.value))
    assert locator == "issue #942 comment 4"
    detail = str(excinfo.value)
    text = panel_evidence._stale_amendment_repost_clause(detail, lambda: 2)
    assert f"Delete the amendment comment at {locator}" in text
    assert "effective_from_round 2" in text
    assert "the round the next resume re-enters" in panel_evidence._stale_amendment_repost_clause(
        detail, lambda: None
    )
    assert panel_evidence._stale_amendment_repost_clause("no tag", lambda: 2) == ""


def test_route_clause_names_rerun_rules_and_the_not_recognized_hint():

    def clause(flow, recognized):
        return panel_evidence._board_amendment_route_clause(
            flow=flow,
            issue_number=942 if flow == "plan" else None,
            pr_number=77 if flow == "pr" else None,
            persisted=C0,
            configured=C1,
            start_round_number=lambda: 2,
            amendments_recognized=recognized,
        )

    pr = clause("pr", False)
    assert "Posting the record is what removes the reviewer" in pr
    assert "original reviewer board still configured (recommended)" in pr
    assert "issue-created strict managed-CI PR" in pr
    assert "it was not recognized" in pr
    assert "it was not recognized" not in clause("pr", True)
    plan = clause("plan", False)
    assert "planning rerun then uses the reduced reviewer board" in plan
    assert '"effective_from_round": 2' in pr


def test_plan_board_hint_only_when_a_pr_amendment_explains_the_reduced_flags():

    body = _amendment_body(flow="pr", issue=None, pr_number=77)
    comments = [_comment(body)]
    hint = pr_loop_support._pr_amendment_plan_board_hint
    assert "original reviewer board" in hint(
        comments, pr_number=77, supplied_reviewers=("codex", "claude")
    )
    assert hint(comments, pr_number=77, supplied_reviewers=("codex", "claude", "antigravity")) == ""
    assert hint([], pr_number=77, supplied_reviewers=("codex", "claude")) == ""
    # A record naming another PR is undecodable for this surface: no hint.
    assert hint(comments, pr_number=78, supplied_reviewers=("codex", "claude")) == ""


# --- Historical chains keep their digests, audit text and lineage (#1376) ----------


def test_historical_signed_chain_digests_and_audit_text_are_pinned():
    """Row signed-amendment-regression: recorded board changes change nothing here."""
    from coding_review_agent_loop.board_amendment import (
        amendment_summary_line,
        render_amendment_audit_comment,
    )

    comments = _remove_restore_comments()
    amendments = _plan_amendments(comments)
    assert [record.digest for record in amendments] == [
        "da8ce775cd5aac3b05a903e88bf5bbc7bb61a32342c449a09614c50768740774",
        "df286cfcc8624ea87771e658176bb1689dafdb3feb98c8ab5de0e75ba83edccc",
    ]
    d1, d2 = (record.digest for record in amendments)
    lineage = _resolve(
        [_checkpoint(0, 1, C0), _checkpoint(2, 2, C1, digest=d1), _checkpoint(5, 4, C0, digest=d2)],
        amendments,
        C0,
    )
    assert render_amendment_audit_comment(lineage, start_round_number=4, reassignments=()) == (
        "Reviewer board amendment applied.\n\n"
        "- Signed record: issue #942 comment 5 (digest "
        "`df286cfcc8624ea87771e658176bb1689dafdb3feb98c8ab5de0e75ba83edccc`)\n"
        "- Activation round: 4\n"
        "- Removed reviewer(s): none (backend-recovered)\n"
        "- Restored reviewer(s): Antigravity; required again from the restoration round and "
        "must re-approve the current artifact (earlier approvals do not count). Findings "
        "reassigned while removed stay reassigned and are not re-opened.\n"
        "- Original board: Codex, Claude, Antigravity\n"
        "- Required board now: Codex, Claude, Antigravity\n"
        "- Reassigned findings: none\n\n"
        "-- Orchestrator"
    )
    assert amendment_summary_line(lineage) == (
        "Reviewer board amended from round 4 by signed record df286cfcc8624ea8: restored "
        "Antigravity (from round 4, must re-approve) (backend-recovered); required board now "
        "Codex, Claude, Antigravity; reassigned findings none."
    )
    pr_body = format_reviewer_board_amendment_comment(
        flow="pr", issue=None, pr_number=77,
        original_required_reviewers=("Codex", "Gemini", "Antigravity"),
        policy="primary-then-panel", primary_reviewer="Codex",
        removed_reviewers=("Antigravity",), effective_from_round=2,
        rationale="Antigravity quota exhausted.",
    )
    (pr_record,) = collect_reviewer_board_amendments(
        [_comment(pr_body)], flow="pr", pr_number=77
    )
    assert pr_record.digest == "f556ffd35ccd6fbbcdfea2ebb09f24789c0ae4c890b2bd8567724c05ef846cea"


def test_pr_board_lineage_resolves_signed_only_history_exactly_as_before():
    """Row signed-amendment-regression: the unified PR resolver over legacy history."""
    from coding_review_agent_loop.board_change import resolve_board_lineage
    from coding_review_agent_loop.pr_loop_support import _scheduler_contract_from_metadata
    from coding_review_agent_loop.review_scheduling import make_contract as make_pr_contract

    original = make_pr_contract(BOARD, "primary-then-panel", None, "Codex")
    reduced = make_pr_contract(("Codex", "Claude"), "primary-then-panel", None, "Codex")

    def pr_checkpoint(index, round_number, contract, digest=None):
        record = _checkpoint(index, round_number, original, digest)
        return PostedRoundRecord(
            index=index, body="",
            metadata=PostedRoundMetadata(
                **{**record.metadata.__dict__, "flow": "pr",
                   "scheduler_contract": contract.as_dict()},
            ),
        )

    body = format_reviewer_board_amendment_comment(
        flow="pr", issue=None, pr_number=77, original_required_reviewers=BOARD,
        policy="primary-then-panel", primary_reviewer="Codex",
        removed_reviewers=("Antigravity",), effective_from_round=2,
        rationale="Antigravity quota exhausted.",
    )
    comments = [_comment("x"), _comment(body), _comment("x"), _comment("x")]
    amendments = collect_reviewer_board_amendments(comments, flow="pr", pr_number=77)
    (digest,) = (record.digest for record in amendments)
    records = [pr_checkpoint(0, 1, original), pr_checkpoint(3, 2, reduced, digest)]
    old = resolve_contract_lineage(
        records, amendments, original, accept_base_configured=True,
        contract_from_metadata=_scheduler_contract_from_metadata, drift_error=_drift,
    )
    new = resolve_board_lineage(
        records, comments, amendments=amendments,
        configured=_pr_identity(original), pr_number=77, trusted_actor=None,
        contract_from_metadata=_scheduler_contract_from_metadata, drift_error=_drift,
    )
    assert new.contracts == old.contracts
    assert new.amendments == old.amendments
    assert new.pending_amendments == old.pending_amendments == ()
    assert new.current_board == old.current_board == ("Codex", "Claude")
    assert new.restoration_rounds == old.restoration_rounds
    assert new.removed_reviewers == old.removed_reviewers == ("Antigravity",)


def _pr_identity(contract):
    from coding_review_agent_loop.board_change import BoardIdentity
    from coding_review_agent_loop.reviewer_floor import BoardSeat

    backends = {"Codex": "codex", "Claude": "claude", "Antigravity": "antigravity"}
    return BoardIdentity(
        policy=contract.policy, primary=contract.primary_reviewer,
        broad_rules=contract.broad_rules,
        seats=tuple(BoardSeat(name, backends[name]) for name in contract.required_reviewers),
    )


# --- PR amendment-round safety and lookup (#1981) ---------------------------

from coding_review_agent_loop.panel_evidence import (  # noqa: E402
    PrAmendmentRound,
    pr_amendment_template_round,
)
import coding_review_agent_loop.review_rounds as review_rounds  # noqa: E402

PR_C0 = make_contract(BOARD, "primary-then-panel", None, "Codex")
PR_C1 = make_contract(("Codex", "Claude"), "primary-then-panel", None, "Codex")
_HEAD_1981 = "6367c48dd193d56ea7b0baad25b19455e529f5ee"
_STALE_DETAIL_1981 = "stale record [stale-unread-amendment-record at PR #77 comment 9]"


def _fail_lookup():
    raise AgentLoopError("Incomplete round metadata: sidecars are unavailable")


def _unsafe_lookup():
    # Open round: Codex published; Claude would need a fresh turn beside it.
    return PrAmendmentRound(2, peers=("Codex",), fresh=("Claude",))


def _pr_route(lookup, **overrides):
    values = dict(
        flow="pr", issue_number=None, pr_number=77, persisted=PR_C0, configured=PR_C1,
        start_round_number=lookup, amendments_recognized=True,
    )
    values.update(overrides)
    return panel_evidence._board_amendment_route_clause(**values)


def _assert_no_round(text):
    assert "effective_from_round" not in text
    assert "effective from round" not in text
    assert "<N:" not in text
    assert "Reviewer board amendment:" not in text
    assert "```" not in text


def test_1981_template_round_outcomes():
    """The shared PR safety helper classifies and never raises."""
    assert pr_amendment_template_round(lambda: 3).status == "ok"
    assert pr_amendment_template_round(lambda: PrAmendmentRound(3)).round_number == 3
    failed = pr_amendment_template_round(_fail_lookup)
    assert (failed.status, failed.round_number) == ("lookup-failed", None)
    assert pr_amendment_template_round(lambda: None).status == "lookup-failed"
    unsafe = pr_amendment_template_round(_unsafe_lookup)
    assert (unsafe.status, unsafe.round_number) == ("unsafe", None)
    assert "Claude would need a fresh turn" in unsafe.reason
    assert "2" not in unsafe.reason
    # Removing every seat that would need a fresh turn makes the round resumable.
    safe = pr_amendment_template_round(_unsafe_lookup, removed=("Claude",))
    assert (safe.status, safe.round_number) == ("ok", 2)
    # A restored seat would need a fresh turn beside the public peer.
    assert pr_amendment_template_round(
        _unsafe_lookup, removed=("Claude",), restored=("Gemini",)
    ).status == "unsafe"


@pytest.mark.parametrize("lookup", [_fail_lookup, lambda: None, _unsafe_lookup])
def test_1981_pr_route_and_repost_clauses_print_no_round(lookup):
    """Rows template-lookup-failure and template-unsafe-open-round (shared PR emitters)."""
    route = _pr_route(lookup)
    _assert_no_round(route)
    assert "No safe reviewer-board amendment round can be determined yet for PR #77" in route
    repost = panel_evidence._stale_amendment_repost_clause(
        _STALE_DETAIL_1981, lookup, pr_flow=True
    )
    assert "Delete the amendment comment at PR #77 comment 9" in repost
    _assert_no_round(repost)
    assert "only once a safe effective round can be determined" in repost
    error = str(pr_loop_support._pr_contract_drift_error(
        PR_C0, _STALE_DETAIL_1981, pr_number=77, configured=PR_C1,
        start_round_number=lookup, amendments_recognized=True,
    ))
    # The authoritative drift stop is unchanged; only the advice differs.
    assert error.startswith("PR review scheduler contract changed during resume;")
    _assert_no_round(error)


def test_1981_pr_route_prints_the_template_when_the_removal_makes_the_round_safe():
    # The route removes Antigravity, the only seat needing a fresh turn.
    clause = _pr_route(lambda: PrAmendmentRound(2, peers=("Claude",), fresh=("Antigravity",)))
    assert '"effective_from_round": 2' in clause
    assert '"effective_from_round": 3' in _pr_route(lambda: 3)


@pytest.mark.parametrize("lookup", [_fail_lookup, _unsafe_lookup])
def test_1981_unavailable_advisory_reports_lookup_failed_without_a_template(lookup):
    """Rows template-lookup-failure and template-unsafe-open-round (advisory)."""
    outcome = review_rounds._unavailable_reviewer_amendment_advisory(
        pr_number=77, contract=PR_C0, lineage=SimpleNamespace(contracts=(PR_C0,)),
        removed=("Antigravity",), fetch_start_round=lookup,
    )
    assert outcome == ("lookup-failed", None, None)
    remedy = "\n".join(review_rounds._unavailable_reviewer_remedy(
        route="amendment-lookup-failed", surface="PR #77",
    ))
    _assert_no_round(remedy)
    assert "No safe reviewer-board amendment round can be determined yet for PR #77" in remedy


def test_1981_unavailable_advisory_accepts_an_open_round_when_the_removal_covers_it():
    outcome, round_number, template = review_rounds._unavailable_reviewer_amendment_advisory(
        pr_number=77, contract=PR_C0, lineage=SimpleNamespace(contracts=(PR_C0,)),
        removed=("Claude",), fetch_start_round=_unsafe_lookup,
    )
    assert (outcome, round_number) == ("validated", 2)
    assert '"effective_from_round": 2' in template


def test_1981_plan_flow_route_and_repost_clauses_are_unchanged():
    """Row plan-flow-templates-unchanged: placeholder and unchecked rounds stay."""
    plan = _pr_route(
        _fail_lookup, flow="plan", issue_number=942, pr_number=None,
        persisted=C0, configured=C1,
    )
    assert plan.startswith(
        " If a reviewer backend is unavailable, a human operator may instead remove it "
        "with a signed reviewer-board amendment posted on issue #942; replace the "
        "rationale placeholder and keep the effective round printed here. Posting the "
        "record is what removes the reviewer; a planning rerun then uses the reduced "
        "reviewer board with the same policy and primary.\n\n"
    )
    assert plan.endswith(_amendment_body(
        removed_reviewers=("Antigravity",),
        effective_from_round="<N: the round this resume re-enters>",
        rationale=None,
    ))
    # A plan lookup is never safety-checked, even with a PR-shaped value.
    assert '"effective_from_round": 2' in _pr_route(
        _unsafe_lookup, flow="plan", issue_number=942, pr_number=None,
        persisted=C0, configured=C1,
    )
    detail = "stale record [stale-unread-amendment-record at issue #942 comment 4]"
    assert panel_evidence._stale_amendment_repost_clause(detail, lambda: None) == (
        " Delete the amendment comment at issue #942 comment 4 and post a fresh signed "
        "record with effective_from_round the round the next resume re-enters; the fresh "
        "record is read from the start of the next run."
    )


def _pending_lineage_1981(effective_from_round=1):
    amendment = SimpleNamespace(
        effective_from_round=effective_from_round, comment_locator="PR #77 comment 9",
        removed_reviewers=("Antigravity",), restored_reviewers=(),
    )
    return SimpleNamespace(
        pending_amendments=(amendment,), contract_before=lambda _amendment: PR_C0,
    )


def _resumed_1981(round_number, *, reconciled, completed=()):
    return round_metadata.ResumedReviewRound(
        round_number=round_number, prior_items=(), coder_output=None,
        completed_reviews=tuple(completed), next_unresolved_item_number=1,
        reconciled=reconciled,
    )


def _pr_context_1981(comments=()):
    return SimpleNamespace(
        comments=list(comments), metadata=SimpleNamespace(number=77, head_sha=_HEAD_1981),
    )


def test_1981_stale_amendment_round_fails_closed_with_the_reconciled_round():
    """Row stale-amendment-round-mismatch: replacement names reconciled round 3."""
    lineage = _pending_lineage_1981(effective_from_round=1)
    resumed = _resumed_1981(3, reconciled=True)
    with pytest.raises(AgentLoopError) as excinfo:
        require_amendment_activation(
            lineage, start_round_number=3,
            template=lambda amendment, n: pr_loop_support._pr_amendment_activation_template(
                amendment, n, lineage=lineage, pr_number=77, resumed=resumed,
                pr_context=_pr_context_1981(),
            ),
        )
    message = str(excinfo.value)
    assert "this resume re-enters round 3" in message
    assert '"effective_from_round": 3' in message


def _record_1981(index, round_number, role, agent, phase, **extra):
    if role == "reviewer":
        extra.setdefault("acquisition_outcome", "success")
    return PostedRoundRecord(
        index=index, body="",
        metadata=PostedRoundMetadata(
            flow="pr", role=role, agent=agent, round_number=round_number,
            subject=_HEAD_1981, prior_items=(), phase=phase, **extra,
        ),
    )


def _open_round_records_1981(
    *, decision=True, earlier_codex=True, force_full=False, claude=None, newer_codex=None,
):
    records = [_record_1981(0, 1, "summary", "Orchestrator", "scheduler-prelaunch")]
    if earlier_codex:
        records.append(_record_1981(1, 1, "reviewer", "Codex", "publication", state="approved"))
    if newer_codex is not None:
        # A later complete Codex review of the same head supersedes the approval.
        records.append(_record_1981(
            len(records), 1, "reviewer", "Codex", "publication", **newer_codex,
        ))
    base = len(records)
    records += [
        _record_1981(base, 1, "summary", "Orchestrator", "reconciliation"),
        _record_1981(
            base + 1, 2, "summary", "Orchestrator", "scheduler-prelaunch",
            **({"scheduler_selected_reviewers": ("Claude", "Antigravity"),
                "scheduler_force_full": force_full} if decision else {}),
        ),
        _record_1981(
            base + 2, 2, "reviewer", "Claude", "publication", state="approved", **(claude or {}),
        ),
    ]
    return records


def _facts_1981(
    monkeypatch, records, *, config=None, invalid=(), prior_items=(), resumed=None, unqualified=(),
):
    """Open-round facts with the PR loop's resume checks stubbed to ``invalid`` names."""
    import coding_review_agent_loop.response_validation as response_validation

    monkeypatch.setattr(pr_loop_support, "_extract_round_metadata_records", lambda *a, **k: records)
    # The real carried-approval reader runs over the same stub records.
    monkeypatch.setattr(round_state, "_extract_round_metadata_records", lambda *a, **k: records)
    monkeypatch.setattr(pr_loop_support, "reviewers", lambda config: ("codex", "claude", "antigravity"))
    monkeypatch.setattr(
        pr_loop_support, "_pr_reviewer_acquisition_contract",
        lambda config: {name: (None, None) for name in BOARD},
    )
    monkeypatch.setattr(pr_loop_support, "reviewer_seat_binding", lambda config: None)
    monkeypatch.setattr(
        pr_loop_support, "_pr_panel_qualification",
        lambda comments, config: (lambda record: record.metadata.agent not in unqualified),
    )
    monkeypatch.setattr(
        response_validation, "_resumed_pr_reviewer_matches_requirements",
        lambda record, *a, **k: (
            record.metadata.agent not in invalid and record.metadata.configured_model != "stale"
        ),
    )
    if resumed is None:
        claude = next(r for r in records if r.metadata.agent == "Claude")
        resumed = dataclasses.replace(
            _resumed_1981(2, reconciled=False, completed=(claude,)), prior_items=tuple(prior_items),
        )
    return pr_loop_support._pr_open_round_facts(
        (), head_sha=_HEAD_1981, round_number=2, resumed=resumed, candidates=BOARD,
        config=(_config_1981() if config is None else config),
    )


def _config_1981(**overrides):
    values = {"pr_review_force_full": False, "architecture_context_enabled": False}
    values.update(overrides)
    return SimpleNamespace(**values)


import dataclasses  # noqa: E402


def test_1981_open_round_facts_carry_only_an_unselected_exact_head_approval(monkeypatch):
    """Safety helper: an unselected seat with a verified exact-head approval is not missing."""
    # Codex (round-1 primary) approved this head and was not selected in round 2.
    assert _facts_1981(monkeypatch, _open_round_records_1981()) == (("Claude",), ("Antigravity",))
    # Without that approval Codex would need a fresh turn beside Claude.
    assert _facts_1981(monkeypatch, _open_round_records_1981(earlier_codex=False))[1] == (
        "Codex", "Antigravity",
    )
    # A reconciled round, or a round nobody published in, is always safe.
    records = _open_round_records_1981()
    assert _facts_1981(
        monkeypatch, records, resumed=_resumed_1981(2, reconciled=True)
    ) == ((), ())
    assert _facts_1981(monkeypatch, records[:4], resumed=_resumed_1981(2, reconciled=False)) == ((), ())


@pytest.mark.parametrize("case", [
    "operator-force-full", "recorded-force-full", "no-decision-record", "pending-owner",
    "stale-published-review", "plan-bound-published-review", "stale-carried-approval",
    "newer-ineligible-review", "newer-blocking-review", "unqualified-carried-approval",
    "unqualified-published-review", "versionless-carried-approval", "unverifiable-config",
])
def test_1981_open_round_facts_count_every_unverifiable_seat_as_fresh(monkeypatch, case):
    """Items 1 and 2 (#1985): selection and reuse are honoured only when verified."""
    kwargs, records = {}, None
    if case == "operator-force-full":
        kwargs["config"] = _config_1981(pr_review_force_full=True)
    elif case == "versionless-carried-approval":
        # Item 6: with architecture context enabled the carried-approval
        # reader excludes an approval without the architecture contract.
        kwargs["config"] = _config_1981(architecture_context_enabled=True)
    elif case == "recorded-force-full":
        records = _open_round_records_1981(force_full=True)
    elif case == "no-decision-record":
        records = _open_round_records_1981(decision=False)
    elif case == "pending-owner":
        kwargs["prior_items"] = (UnresolvedReviewItem(
            item_id="item-1", reviewer="Codex", source_round=1, text="Fix the retry.",
            status="blocking", source_status="blocking",
        ),)
    elif case == "stale-published-review":
        kwargs["invalid"] = ("Claude",)
    elif case == "plan-bound-published-review":
        records = _open_round_records_1981(claude={"approved_plan_hash": "abc123"})
    elif case == "stale-carried-approval":
        kwargs["invalid"] = ("Codex",)
    elif case == "newer-ineligible-review":
        # Item 4: an older matching approval never carries past a newer review
        # whose acquisition identity no longer matches.
        records = _open_round_records_1981(
            newer_codex={"state": "approved", "configured_model": "stale"},
        )
    elif case == "newer-blocking-review":
        records = _open_round_records_1981(newer_codex={"state": "blocking"})
    elif case == "unqualified-carried-approval":
        kwargs["unqualified"] = ("Codex",)
    elif case == "unqualified-published-review":
        kwargs["unqualified"] = ("Claude",)
    else:
        monkeypatch.setattr(pr_loop_support, "_extract_round_metadata_records",
                            lambda *a, **k: _open_round_records_1981())
        records = _open_round_records_1981()
        claude = records[-1]
        peers, fresh = pr_loop_support._pr_open_round_facts(
            (), head_sha=_HEAD_1981, round_number=2,
            resumed=_resumed_1981(2, reconciled=False, completed=(claude,)),
            candidates=BOARD, config=None,
        )
        assert (peers, fresh) == (("Claude",), BOARD)
        return
    peers, fresh = _facts_1981(monkeypatch, records or _open_round_records_1981(), **kwargs)
    assert peers == ("Claude",)
    expected = {
        "operator-force-full": ("Codex", "Antigravity"),
        "recorded-force-full": ("Codex", "Antigravity"),
        "no-decision-record": BOARD,
        "pending-owner": ("Codex", "Antigravity"),
        "stale-published-review": ("Claude", "Antigravity"),
        "plan-bound-published-review": ("Claude", "Antigravity"),
        "stale-carried-approval": ("Codex", "Antigravity"),
        "newer-ineligible-review": ("Codex", "Antigravity"),
        "newer-blocking-review": ("Codex", "Antigravity"),
        "unqualified-carried-approval": ("Codex", "Antigravity"),
        "unqualified-published-review": ("Claude", "Antigravity"),
        "versionless-carried-approval": ("Codex", "Antigravity"),
    }[case]
    assert fresh == expected
    lookup = lambda: PrAmendmentRound(2, peers=peers, fresh=fresh)  # noqa: E731
    if "Codex" in fresh:
        # Removing only Antigravity leaves Codex needing a turn beside Claude.
        assert pr_amendment_template_round(lookup, removed=("Antigravity",)).status == "unsafe"
    else:
        # Claude's own stale publication is not its peer; Antigravity still is
        # unless the amendment removes it.
        assert pr_amendment_template_round(lookup).status == "unsafe"
        assert pr_amendment_template_round(lookup, removed=("Antigravity",)).status == "ok"


def test_1981_activation_replacement_for_an_unsafe_open_round_names_no_round(monkeypatch):
    """Row template-unsafe-open-round: require_amendment_activation PR replacement."""
    records = _open_round_records_1981()
    _facts_1981(monkeypatch, records)  # install the record and resume-check stubs
    lineage = _pending_lineage_1981(effective_from_round=1)
    # The amendment removes Codex, so Antigravity still needs a fresh turn.
    lineage.pending_amendments[0].removed_reviewers = ("Codex",)
    resumed = _resumed_1981(2, reconciled=False, completed=(records[-1],))
    template = lambda amendment, n: pr_loop_support._pr_amendment_activation_template(  # noqa: E731
        amendment, n, lineage=lineage, pr_number=77, resumed=resumed,
        pr_context=_pr_context_1981(), config=_config_1981(),
    )
    assert template(lineage.pending_amendments[0], 2) is None
    with pytest.raises(AgentLoopError) as excinfo:
        require_amendment_activation(lineage, start_round_number=2, template=template)
    message = str(excinfo.value)
    assert "No safe replacement amendment round can be determined yet" in message
    assert "re-enters round 2" not in message
    assert "Replace the record" not in message
    assert "effective_from_round" not in message and "Reviewer board amendment:" not in message
    assert "Delete these" not in message
    # Removing the seat that would need a fresh turn is resumable.
    lineage.pending_amendments[0].removed_reviewers = ("Antigravity",)
    assert '"effective_from_round": 2' in template(lineage.pending_amendments[0], 2)


def _start_round_1981(comments, monkeypatch, resumed, *, admitted=True):
    calls = []

    def fake_reader(*args, **kwargs):
        calls.append(kwargs)
        if isinstance(resumed, Exception):
            raise resumed
        return resumed

    admissions = []
    monkeypatch.setattr(
        "coding_review_agent_loop.pr_round_ingestion.admit_pr_comments",
        lambda runner, config, *, pr_number, comments: (
            admissions.append(pr_number), (comments, None)
        )[1],
    )
    patch_attr_in(monkeypatch, (pr_loop_support,), "_resume_pr_round_admitted", fake_reader)
    patch_attr_in(monkeypatch, (pr_loop_support,), "_resume_pr_round", fake_reader)
    value = pr_loop_support._pr_amendment_start_round(
        _pr_context_1981(comments), ("codex", "claude"), SimpleNamespace(),
        runner=object() if admitted else None,
        config=SimpleNamespace() if admitted else None,
    )
    assert admissions == ([77] if admitted else [])
    return value, calls


def _bodies_1981(*records):
    return [
        _comment(round_metadata._attach_round_metadata(f"r{i}", record.metadata))
        for i, record in enumerate(records)
    ]


def test_1981_start_round_uses_the_admitted_reader_without_a_round_one_fallback(monkeypatch):
    """Row template-lookup-failure: the lookup propagates and never defaults to 1."""
    reconciliation = _record_1981(0, 3, "summary", "Orchestrator", "reconciliation")
    resumed = _resumed_1981(3, reconciled=True)
    value, calls = _start_round_1981(_bodies_1981(reconciliation), monkeypatch, resumed)
    assert value == 3 and calls and calls[0]["pr_number"] == 77
    with pytest.raises(AgentLoopError, match="sidecars are unavailable"):
        _start_round_1981((), monkeypatch, AgentLoopError("sidecars are unavailable"))
    # No resume while a reconciliation (or verdict) exists on the head is unexplained.
    with pytest.raises(AgentLoopError, match="no round to re-enter"):
        _start_round_1981(_bodies_1981(reconciliation), monkeypatch, None)
    reviewer = _record_1981(0, 1, "reviewer", "Codex", "publication", state="approved")
    with pytest.raises(AgentLoopError, match="no round to re-enter"):
        _start_round_1981(_bodies_1981(reviewer), monkeypatch, None, admitted=False)
    # Classified through the shared helper: lookup-failed, no template.
    assert pr_amendment_template_round(
        lambda: _start_round_1981(_bodies_1981(reconciliation), monkeypatch, None)[0]
    ).status == "lookup-failed"


def test_1981_start_round_keeps_checkpoint_only_round_one_and_link_history(monkeypatch):
    """Row template-checkpoint-only-round1 (lookup level)."""
    prelaunch = _record_1981(0, 1, "summary", "Orchestrator", "scheduler-prelaunch")
    assert _start_round_1981(_bodies_1981(prelaunch), monkeypatch, None)[0] == 1
    assert _start_round_1981((), monkeypatch, None)[0] == 1
    seen = []
    monkeypatch.setattr(
        "coding_review_agent_loop.board_change.comments_bear_board_change_links",
        lambda comments, **kwargs: True,
    )

    def reentry(comments, resumed_round, **kwargs):
        seen.append((resumed_round, kwargs))
        return 5

    monkeypatch.setattr("coding_review_agent_loop.board_change.board_reentry_round", reentry)
    reconciliation = _record_1981(0, 3, "summary", "Orchestrator", "reconciliation")
    # With link history a None resume defers to board_reentry_round, unchanged.
    assert _start_round_1981(_bodies_1981(reconciliation), monkeypatch, None)[0] == 5
    assert seen == [(None, {"signed_amendment": True})]


def test_1981_activation_replacement_uses_the_peer_aware_predicate(monkeypatch):
    """Item 5 (#1985): a fresh seat whose own publication is the only peer is resumable."""
    records = _open_round_records_1981()
    # Claude's published review is stale, so Claude needs a fresh turn, but it
    # is the round's only publication: no other reviewer's verdict is visible.
    _facts_1981(monkeypatch, records, invalid=("Claude",))
    lineage = _pending_lineage_1981(effective_from_round=1)
    lineage.pending_amendments[0].removed_reviewers = ("Antigravity",)
    resumed = _resumed_1981(2, reconciled=False, completed=(records[-1],))
    template = lambda amendment, n: pr_loop_support._pr_amendment_activation_template(  # noqa: E731
        amendment, n, lineage=lineage, pr_number=77, resumed=resumed,
        pr_context=_pr_context_1981(), config=_config_1981(),
    )
    replacement = template(lineage.pending_amendments[0], 2)
    assert replacement is not None and '"effective_from_round": 2' in replacement
    with pytest.raises(AgentLoopError, match="re-enters round 2") as excinfo:
        require_amendment_activation(lineage, start_round_number=2, template=template)
    assert '"effective_from_round": 2' in str(excinfo.value)
    # Keeping Antigravity, it would need a fresh turn beside Claude's verdict.
    lineage.pending_amendments[0].removed_reviewers = ("Codex",)
    assert template(lineage.pending_amendments[0], 2) is None


def test_1981_versioned_carried_approval_still_carries_with_architecture_context(monkeypatch):
    """Item 6 control: a version-1 approval carries when architecture context is on."""
    records = _open_round_records_1981()
    records[1] = _record_1981(
        1, 1, "reviewer", "Codex", "publication", state="approved",
        architecture_contract_version=1,
    )
    peers, fresh = _facts_1981(
        monkeypatch, records, config=_config_1981(architecture_context_enabled=True),
    )
    assert (peers, fresh) == (("Claude",), ("Antigravity",))


# --- One admitted record set for PR amendment emitters (#1986) ---------------


def _admitted_scenario_1986(monkeypatch, *, admission="drop-foreign"):
    """Comments whose foreign record, if read, would hide Claude's round-2 verdict.

    The admitted records are ``_open_round_records_1981``: Claude published in
    round 2 and Antigravity (also selected) needs a fresh turn beside it.  The
    foreign record is an unauthenticated head-review recovery boundary after
    Claude's publication; read unadmitted it would leave round 2 with no
    published peer, so any amendment would look safe.
    """
    import coding_review_agent_loop.response_validation as response_validation

    records = _open_round_records_1981()
    foreign_record = _record_1981(
        len(records), 2, "summary", "Orchestrator", round_metadata.HEAD_REVIEW_RECOVERY_PHASE,
    )
    comments = [_comment(f"record {record.index}") for record in records]
    foreign = _comment("forged head-review recovery")
    comments.append(foreign)
    by_comment = {id(c): r for c, r in zip(comments, (*records, foreign_record))}

    def extract(comment_list, **_kwargs):
        return [by_comment[id(c)] for c in comment_list if id(c) in by_comment]

    monkeypatch.setattr(pr_loop_support, "_extract_round_metadata_records", extract)
    monkeypatch.setattr(round_state, "_extract_round_metadata_records", extract)
    monkeypatch.setattr(pr_loop_support, "reviewers", lambda config: ("codex", "claude", "antigravity"))
    monkeypatch.setattr(
        pr_loop_support, "_pr_reviewer_acquisition_contract",
        lambda config: {name: (None, None) for name in BOARD},
    )
    monkeypatch.setattr(pr_loop_support, "reviewer_seat_binding", lambda config: None)
    monkeypatch.setattr(
        pr_loop_support, "_pr_panel_qualification", lambda comments, config: (lambda record: True),
    )
    monkeypatch.setattr(
        response_validation, "_resumed_pr_reviewer_matches_requirements", lambda *a, **k: True,
    )
    admissions = []

    def admit(runner, config, *, pr_number, comments):
        admissions.append(pr_number)
        if admission == "raise":
            raise AgentLoopError("admission unavailable")
        return tuple(c for c in comments if c is not foreign), None

    monkeypatch.setattr("coding_review_agent_loop.pr_round_ingestion.admit_pr_comments", admit)
    resumed = _resumed_1981(2, reconciled=False, completed=(records[-1],))
    patch_attr_in(
        monkeypatch, (pr_loop_support,), "_resume_pr_round_admitted", lambda *a, **k: resumed,
    )
    patch_attr_in(monkeypatch, (pr_loop_support,), "_resume_pr_round", lambda *a, **k: resumed)
    seen = []
    real_facts = pr_loop_support._pr_open_round_facts

    def spy(comment_list, **kwargs):
        seen.append(tuple(comment_list))
        return real_facts(comment_list, **kwargs)

    monkeypatch.setattr(pr_loop_support, "_pr_open_round_facts", spy)
    return SimpleNamespace(
        comments=comments, foreign=foreign, resumed=resumed, seen=seen,
        admissions=admissions, real_facts=real_facts,
    )


def _emitters_1986(scenario, removed, *, runner):
    """(start round, template) from the two emitters for one amendment."""
    config = _config_1981()
    lineage = _pending_lineage_1981(effective_from_round=1)
    lineage.pending_amendments[0].removed_reviewers = tuple(removed)
    context = _pr_context_1981(scenario.comments)
    start = pr_loop_support._pr_amendment_start_round(
        context, ("codex", "claude", "antigravity"), SimpleNamespace(),
        runner=runner, config=config if runner is not None else None,
    )
    template = pr_loop_support._pr_amendment_activation_template(
        lineage.pending_amendments[0], int(start), lineage=lineage, pr_number=77,
        resumed=scenario.resumed, pr_context=context, config=config, runner=runner,
    )
    return start, template


@pytest.mark.parametrize("removed", [("Codex",), ("Antigravity",)])
def test_1986_template_and_start_round_read_the_same_admitted_records(monkeypatch, removed):
    """Row template-foreign-record: identical admitted input, agreeing adjusted safety."""
    scenario = _admitted_scenario_1986(monkeypatch)
    start, template = _emitters_1986(scenario, removed, runner=object())
    assert scenario.admissions == [77, 77]
    assert len(scenario.seen) == 2 and scenario.seen[0] == scenario.seen[1]
    assert scenario.foreign not in scenario.seen[0]
    assert len(scenario.seen[0]) == len(scenario.comments) - 1
    assert int(start) == 2
    assert (start.peers, start.fresh) == (("Claude",), ("Antigravity",))
    # Agreement is judged with the amendment-adjusted predicate.
    assert (template is not None) == (not start.blocked_seats(removed, ()))
    # Unadjusted, Antigravity always blocks beside Claude's verdict.
    assert start.blocked_seats() == ("Antigravity",)
    if removed == ("Antigravity",):
        # Removing the only fresh seat makes the otherwise-unsafe round safe.
        assert template is not None and '"effective_from_round": 2' in template
    else:
        assert template is None
        # The foreign record, read unadmitted, would have offered this round:
        # exactly the #1981-class disagreement admission prevents.
        raw = scenario.real_facts(
            scenario.comments, head_sha=_HEAD_1981, round_number=2, resumed=scenario.resumed,
            candidates=("Claude", "Antigravity"), config=_config_1981(),
        )
        assert raw == ((), ())


def test_1986_without_a_runner_both_emitters_read_the_same_raw_records(monkeypatch):
    """No admission available: both emitters still evaluate one identical set."""
    scenario = _admitted_scenario_1986(monkeypatch)
    start, template = _emitters_1986(scenario, ("Codex",), runner=None)
    assert scenario.admissions == []
    assert len(scenario.seen) == 2 and scenario.seen[0] == scenario.seen[1]
    assert scenario.seen[0] == tuple(scenario.comments)
    assert (template is not None) == (not start.blocked_seats(("Codex",), ()))


def test_1986_admission_failure_yields_no_template_and_start_round_propagates(monkeypatch):
    """Row template-admission-failure: never facts from unadmitted records."""
    scenario = _admitted_scenario_1986(monkeypatch, admission="raise")
    lineage = _pending_lineage_1981(effective_from_round=1)
    lineage.pending_amendments[0].removed_reviewers = ("Codex",)
    context = _pr_context_1981(scenario.comments)
    config = _config_1981()
    template = pr_loop_support._pr_amendment_activation_template(
        lineage.pending_amendments[0], 2, lineage=lineage, pr_number=77,
        resumed=scenario.resumed, pr_context=context, config=config, runner=object(),
    )
    assert template is None
    # The raw comments (which would make round 2 look safe) were never read.
    assert scenario.seen == []
    with pytest.raises(AgentLoopError, match="admission unavailable"):
        pr_loop_support._pr_amendment_start_round(
            context, ("codex", "claude", "antigravity"), SimpleNamespace(),
            runner=object(), config=config,
        )
    assert scenario.seen == []
    assert pr_amendment_template_round(
        lambda: pr_loop_support._pr_amendment_start_round(
            context, ("codex", "claude", "antigravity"), SimpleNamespace(),
            runner=object(), config=config,
        )
    ).status == "lookup-failed"


# --- last-line signature rule (#2028) ---------------------------------------


@pytest.mark.parametrize(
    "trailer",
    [
        "\n\n-- coding-review-agent-loop",
        "\n\n<!-- AGENT_STATE: blocking -->",
        "\n\nThanks, applying this now.",
    ],
    ids=["tool-signature", "marker", "trailing-text"],
)
def test_board_amendment_followed_by_tool_text_is_ignored(trailer):
    """`fenced-records-trailing`: a valid amendment stops counting when anything follows it."""
    body = _amendment_body()
    assert parse_reviewer_board_amendment_records(body, comment_locator="c1")[0]
    records, ignored = parse_reviewer_board_amendment_records(body + trailer, comment_locator="c1")
    assert records == ()
    (diagnostic,) = ignored
    assert diagnostic.startswith("c1: signed reviewer-board-amendment record ignored (")
    # CRLF bodies are normalized before the shape check, so a valid one still parses.
    crlf, _ = parse_reviewer_board_amendment_records(body.replace("\n", "\r\n"), comment_locator="c2")
    assert crlf


def _shape_warnings(caplog):
    return [r.getMessage() for r in caplog.records
            if "no longer counts as a signed human requirement" in r.getMessage()]


@pytest.mark.parametrize("crlf", [False, True], ids=["lf", "crlf"])
def test_loader_and_record_collection_report_a_rejected_amendment_once(caplog, crlf):
    """#2028 item-1: the loader log and the record diagnostic share one per-comment report."""
    from coding_review_agent_loop.github import _parse_issue_human_requirements

    caplog.set_level("WARNING")
    url = "https://github.com/OWNER/REPO/issues/942#issuecomment-5"

    def observe(body):
        raw = body.replace("\n", "\r\n") if crlf else body
        issue = {"body": "", "url": "https://github.com/OWNER/REPO/issues/942",
                 "comments": [{"author": {"login": "maintainer"}, "url": url,
                               "createdAt": "2026-09-01T00:00:00Z", "body": raw}]}
        diagnostics: list[str] = []
        for _ in range(2):
            assert _parse_issue_human_requirements(issue) == ()
            assert collect_reviewer_board_amendments(
                [SimpleNamespace(body=raw)], flow="plan", issue_number=942, ignored_sink=diagnostics
            ) == ()
        return [d for d in diagnostics if "signed reviewer-board-amendment record ignored" in d]

    assert observe(_amendment_body() + "\n\nThanks, applying this now.") == []
    assert len(_shape_warnings(caplog)) == 1
    # An edited, differently invalid body is one new comment report, not two.
    assert observe(_amendment_body() + "\n\n-- coding-review-agent-loop") == []
    warnings = _shape_warnings(caplog)
    assert len(warnings) == 2 and url in warnings[1]


def test_record_collection_alone_reports_a_rejected_amendment_once():
    """#2028 item-1: without a loader, repeated collection yields one diagnostic."""
    body = _amendment_body() + "\n\n<!-- AGENT_STATE: blocking -->"
    diagnostics: list[str] = []
    for _ in range(3):
        collect_reviewer_board_amendments(
            [SimpleNamespace(body=body)], flow="plan", issue_number=942, ignored_sink=diagnostics
        )
    assert len([d for d in diagnostics if "record ignored" in d]) == 1


# --- known host footer at signed ingestion (#2226) ----------------------------


@pytest.mark.parametrize("flow", ["plan", "pr"])
def test_footered_amendment_applies_and_the_loader_logs_no_warning(tmp_path, caplog, flow):
    """`footered-records-no-warning`: records and requirement loaders agree on the footer."""
    from agent_loop_helpers import FakeRunner, make_config
    from coding_review_agent_loop import github
    from coding_review_agent_loop.protocol_markers import KNOWN_HOST_COMMENT_FOOTER

    caplog.set_level("WARNING")
    body = _amendment_body(
        flow=flow, issue=56 if flow == "plan" else None, pr_number=77 if flow == "pr" else None,
        effective_from_round=1,
    ) + KNOWN_HOST_COMMENT_FOOTER
    url = "https://github.com/OWNER/REPO/issues/56#issuecomment-100"
    rows = [dict(body=body, author={"login": "operator"}, _rest_author_id=81, url=url,
                 createdAt="2026-01-01T00:00:00Z", id=100)]
    runner = FakeRunner(authenticated_actor=("loop", 42), serve_rest_issue_comments=True,
                        issue_comments=rows, pr_payload={"comments": rows})
    config = make_config(tmp_path, reviewer=("codex", "claude", "antigravity"),
                         human_reviewer_trusted_actors=(TrustedHumanActor("operator", 81),))
    if flow == "plan":
        comments = github.get_issue_context(runner, config=config, issue_number=56).comments
        kwargs = {"issue_number": 56}
    else:
        comments = github.get_pr_review_context(runner, config=config, pr_number=77).comments
        kwargs = {"pr_number": 77}
    (record,) = collect_reviewer_board_amendments(comments, flow=flow, **kwargs)
    assert record.removed_reviewers == ("Antigravity",)
    # The requirement loader sees the same footered comment and stays silent:
    # the amendment is an orchestration record, never a requirement.
    projection = {"author": {"login": "operator"}, "url": url,
                  "createdAt": "2026-01-01T00:00:00Z", "body": body}
    assert github._parse_pr_human_requirements({"comments": [projection], "reviews": []}) == ()
    assert github._parse_issue_human_requirements({"body": "", "comments": [projection]}) == ()
    assert _shape_warnings(caplog) == []
