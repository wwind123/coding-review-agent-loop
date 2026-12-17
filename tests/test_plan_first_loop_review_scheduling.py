"""Plan-first loop tests: staged plan-review scheduling and finding provenance (#1543)."""

import coding_review_agent_loop.plan_execution as plan_execution
import coding_review_agent_loop.plan_verification as split_owner_plan_verification
import json
import re
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import ExitStack

import pytest

pytestmark = pytest.mark.usefixtures("private_response_tempdir")

import coding_review_agent_loop.plan_first_loop as plan_first_loop_module
from coding_review_agent_loop.cli import AgentLoopError, run_issue_loop
from coding_review_agent_loop.comment_rendering import render_canonical_plan_state
from coding_review_agent_loop.github import (
    HumanReviewRequirement,
    IssueComment,
    IssueContext,
)
from coding_review_agent_loop.panel_evidence import PostedRoundMetadata, _plan_subject
from coding_review_agent_loop.discuss_loop import _attach_round_metadata
from coding_review_agent_loop.round_metadata import (
    _decode_round_metadata,
)
from coding_review_agent_loop.prompt_support import (
    COMPACT_PLANNING_VOLATILE_TAIL_MARKER,
)
from coding_review_agent_loop.protocol_common import (
    HUMAN_REQUIREMENTS_ADDRESSED_MARKER,
)
from coding_review_agent_loop.protocol import (
    UnresolvedReviewItem,
    validate_structured_plan_state,
)
from coding_review_agent_loop.protocol_risk import (
    risk_test_matrix_identity,
)
import coding_review_agent_loop.architecture_contract as architecture_contract
import coding_review_agent_loop.child_plan_binding as child_plan_binding
import coding_review_agent_loop.discuss_loop as discuss_loop
import coding_review_agent_loop.execution_policy as execution_policy
import coding_review_agent_loop.issue_loop as issue_loop
import coding_review_agent_loop.panel_evidence as panel_evidence
import coding_review_agent_loop.pr_loop as pr_loop
import coding_review_agent_loop.pr_loop_support as pr_loop_support
import coding_review_agent_loop.response_validation as response_validation
from agent_loop_helpers import patch_attr_in, patch_object_in
from issue_loop_test_helpers import (
    _STEP_BACK_MARKER,
    _invalid_plan_scheduler_comment,
    _m1103_agent_calls,
    _m1103_blocking_chain,
    _m1103_fresh_base,
    _m1251_prompts,
    _plan_round_records,
    _remediation_plan_fixtures,
    _staged_plan_config,
)
from coding_review_agent_loop.plan_assembly import AuthenticatedPlanState
from agent_loop_helpers import (
    FakeRunner as _FakeRunner,
    make_config,
    structured_plan_review,
    structured_v1_plan_state,
)
from coding_review_agent_loop.plan_assembly import assemble_plan_revision  # noqa: E402
from coding_review_agent_loop.round_metadata import (
    PostedRoundRecord,
)  # noqa: E402
import coding_review_agent_loop.validated_agent as validated_agent_module


def _plan_audit_body(runner, *, round_number):
    """The posted planning scheduler audit body for one round."""
    for comment in runner.issue_comments:
        body = comment["body"]
        if not body.startswith("Plan review scheduling audit."):
            continue
        match = re.search(r"<!-- AGENT_LOOP_META: (?P<payload>\S+) -->", body)
        if match is None:
            continue
        metadata = _decode_round_metadata(match.group("payload"))
        if (
            metadata.flow == "plan"
            and metadata.phase == "scheduler-prelaunch"
            and metadata.round_number == round_number
        ):
            return body
    raise AssertionError(f"no planning scheduler audit posted for round {round_number}")


def _staged_plan_history(
    tmp_path, *, reviewer_records=(), scheduler_record=True, reconciliation_record=False
):
    """A generation-1 planning round-1 coder record plus reviewer records.

    ``scheduler_record`` writes the round-1 planning scheduler checkpoint, so
    the history decodes as intact rather than as the ``absent`` degraded class.
    """
    config = _staged_plan_config(tmp_path)
    structured = validate_structured_plan_state(structured_v1_plan_state())
    canonical = render_canonical_plan_state(structured, config)
    sidecar = plan_first_loop_module.make_assembled_plan_sidecar(
        structured, round_number=1, response_form="fresh-plan-state", rendered_plan=canonical
    )
    subject = _plan_subject(canonical)
    comments = [
        {
            "author": {"login": "bot"},
            "createdAt": "2026-01-01T00:00:00Z",
            "body": _attach_round_metadata(
                canonical + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- Anthropic Claude",
                PostedRoundMetadata(
                    flow="plan",
                    role="coder",
                    agent="Anthropic Claude",
                    round_number=1,
                    subject=subject,
                    canonical_plan=canonical,
                    raw_structured_coder_response=structured_v1_plan_state(),
                    state="blocking",
                    execution_strategy_contract_version=1,
                    execution_strategy_identity=structured.execution_recommendation.identity(),
                    risk_test_matrix_contract_version=1,
                    risk_test_matrix_payload=structured.risk_test_matrix.to_payload(),
                    risk_test_matrix_changes_payload=(),
                    risk_test_matrix_identity=risk_test_matrix_identity(
                        structured.risk_test_matrix, structured.risk_test_matrix_changes
                    ),
                    risk_test_matrix_boundary_digest=risk_test_matrix_identity(
                        structured.risk_test_matrix, structured.risk_test_matrix_changes
                    ),
                    response_form="fresh-plan-state",
                    aggregate_plan_identity=sidecar.aggregate_identity,
                    assembled_plan_sidecar=sidecar.to_payload(),
                ),
            ),
        }
    ]
    if scheduler_record:
        contract = panel_evidence.make_plan_contract(
            ("Codex", "Gemini"), "primary-then-panel", "Codex"
        )
        key = panel_evidence._plan_candidate_key_for(
            plan_subject=subject, sidecar=sidecar, surfaced_requirement_ids=()
        )
        comments.append(
            {
                "author": {"login": "bot"},
                "createdAt": "2026-01-01T00:00:00Z",
                "body": _attach_round_metadata(
                    "Plan review scheduling audit.\n\n-- Orchestrator",
                    PostedRoundMetadata(
                        flow="plan",
                        role="summary",
                        agent="Orchestrator",
                        round_number=1,
                        subject=subject,
                        phase="scheduler-prelaunch",
                        scheduler_contract=contract.as_dict(),
                        scheduler_obligation_digest="0" * 16,
                        scheduler_selected_reviewers=("Codex",),
                        scheduler_paused_reviewers=(("Gemini", "primary phase"),),
                        scheduler_reasons=("primary phase",),
                        scheduler_final_sweep=False,
                        scheduler_force_full=False,
                        scheduler_calls_avoided=1,
                        scheduler_phase="primary",
                        scheduler_primary_reviewer="Codex",
                        plan_candidate_key=key.as_dict(),
                    ),
                ),
            }
        )
    for index, (agent, state, items) in enumerate(reviewer_records, start=1):
        comments.append(
            {
                "author": {"login": "bot"},
                "createdAt": f"2026-01-01T00:00:{index:02d}Z",
                "body": _attach_round_metadata(
                    f"{agent} plan review.\n<!-- AGENT_PLAN_STATE: {state} -->\n-- {agent}",
                    PostedRoundMetadata(
                        flow="plan",
                        role="reviewer",
                        agent=agent,
                        round_number=1,
                        subject=subject,
                        state=state,
                        new_items=items,
                    ),
                ),
            }
        )
    if reconciliation_record:
        # A reconciled round: the summary checkpoint repeats the round's items,
        # so a resume rehydrates them into the current-round ledger.
        reconciled_items = tuple(
            item for _agent, _state, items in reviewer_records for item in items
        )
        comments.append(
            {
                "author": {"login": "bot"},
                "createdAt": "2026-01-01T00:01:00Z",
                "body": _attach_round_metadata(
                    "Plan round reconciliation.\n\n-- Orchestrator",
                    PostedRoundMetadata(
                        flow="plan",
                        role="summary",
                        agent="Orchestrator",
                        round_number=1,
                        subject=subject,
                        phase="reconciliation",
                        new_items=reconciled_items,
                    ),
                ),
            }
        )
    return comments, canonical


def test_default_full_board_planning_writes_no_scheduler_metadata(tmp_path):
    """`default-full-board-planning`: the compatibility path is unchanged."""
    runner = _FakeRunner(
        claude_outputs=[structured_v1_plan_state()],
        codex_outputs=[structured_plan_review(state="approved")],
        gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")],
    )
    config = make_config(tmp_path, reviewer=("codex", "gemini"), max_rounds=3)

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    records = _plan_round_records(runner)
    assert records, "the planning flow must still post durable round records"
    assert all(record.scheduler_metadata_status == "absent" for record in records)
    # Reviewer records of a generation-1 plan carry the exact-plan key as
    # requirement-binding evidence only (#1377); no other record carries it.
    assert all(
        record.plan_candidate_key is None for record in records if record.role != "reviewer"
    )
    assert all(
        record.plan_candidate_key is not None for record in records if record.role == "reviewer"
    )
    assert all(record.phase != "scheduler-prelaunch" for record in records)
    reviewer_rounds = {
        (record.agent, record.round_number)
        for record in records
        if record.role == "reviewer"
    }
    # Every configured reviewer is invoked in the same planning round.
    assert reviewer_rounds == {("Codex", 1), ("Gemini", 1)}


def test_staged_planning_primary_gate_then_reviewer_only_panel_round(tmp_path):
    """`primary-blocking-revision`, `panel-opens-on-primary-approval`,
    `reviewer-only-phase-advance`, and `final-exact-plan-gate` together."""
    runner = _FakeRunner(
        claude_outputs=[structured_v1_plan_state()],
        codex_outputs=[structured_plan_review(state="approved")],
        gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")],
    )

    assert run_issue_loop(
        runner, issue_number=56, config=_staged_plan_config(tmp_path), plan_first=True
    ) == 0

    records = _plan_round_records(runner)
    prelaunch = [record for record in records if record.phase == "scheduler-prelaunch"]
    assert [record.scheduler_phase for record in prelaunch] == [
        "primary",
        "secondary-audit",
    ]
    # Round 1 is strictly primary-only; the secondary is paused, not dropped.
    assert prelaunch[0].scheduler_selected_reviewers == ("Codex",)
    assert [name for name, _why in prelaunch[0].scheduler_paused_reviewers] == ["Gemini"]
    assert prelaunch[0].scheduler_metadata_status == "valid"
    # The panel opens on the exact-plan primary approval, against the same key.
    assert prelaunch[1].scheduler_selected_reviewers == ("Gemini",)
    assert "Codex" in prelaunch[1].scheduler_approved_reviewers
    assert prelaunch[0].plan_candidate_key == prelaunch[1].plan_candidate_key
    # The panel round is reviewer-only: one planner turn in the whole run.
    advance = [record for record in records if record.phase == "plan-phase-advance"]
    assert [record.round_number for record in advance] == [2]
    # The advance names the phase that is still pending, not the primary round
    # that just finished.
    advance_body = next(
        comment["body"]
        for comment in runner.issue_comments
        if "Plan review phase advance to round 2." in comment["body"]
    )
    assert "Outstanding phase after this advance: `secondary-audit`" in advance_body
    assert "`primary`" not in advance_body
    assert len([record for record in records if record.role == "coder"]) == 1
    assert sum(1 for cmd, _cwd in runner.commands if cmd[0] == "claude") == 1
    # Each reviewer ran exactly once, in its own round.
    assert sum(1 for cmd, _cwd in runner.commands if cmd[0] == "codex") == 1
    assert sum(1 for cmd, _cwd in runner.commands if cmd[0] == "gemini") == 1
    assert [
        record.round_number
        for record in records
        if record.role == "reviewer" and record.agent == "Gemini"
    ] == [2]


def test_staged_planning_withdrawn_requirement_blocks_carried_approvals(
    tmp_path, monkeypatch
):
    """`human-requirements-and-decomposition`, `carried-approval-requires-current-ack`.

    The primary's carried exact-key approval and the panel's fresh approval are
    both bound to the earlier surfaced requirement digest, so withdrawing a
    signed requirement at the live approval boundary must stop the run instead
    of letting those acknowledgements satisfy the gate for a requirement set
    that no longer exists.
    """
    requirement_1 = HumanReviewRequirement(
        source_type="Issue body",
        author="maintainer",
        created_at="2026-05-17T08:00:00Z",
        url="https://github.com/OWNER/REPO/issues/56",
        body="Keep the public API unchanged.",
    )
    requirement_2 = HumanReviewRequirement(
        source_type="Issue comment",
        author="maintainer",
        created_at="2026-05-17T08:10:00Z",
        url="https://github.com/OWNER/REPO/issues/56#issuecomment-2",
        body="Also preserve the audit trail.",
    )
    dispositions = [
        {
            "requirement_id": requirement_1.requirement_id,
            "disposition": "addressed",
            "evidence": "The plan preserves the public API.",
        },
        {
            "requirement_id": requirement_2.requirement_id,
            "disposition": "addressed",
            "evidence": "The plan preserves the audit trail.",
        },
    ]
    plan_output = structured_v1_plan_state().replace(
        '"human_requirement_dispositions": []',
        '"human_requirement_dispositions": ' + json.dumps(dispositions),
        1,
    ).replace(
        "\n<!-- AGENT_PLAN_STATE: blocking -->",
        "\n"
        f"{HUMAN_REQUIREMENTS_ADDRESSED_MARKER}\n"
        "### Human requirements\n"
        f"- {requirement_1.requirement_id}: the plan preserves the public API.\n"
        f"- {requirement_2.requirement_id}: the plan preserves the audit trail.\n"
        "<!-- AGENT_PLAN_STATE: blocking -->",
        1,
    )
    runner = _FakeRunner(
        claude_outputs=[plan_output],
        codex_outputs=[
            structured_plan_review(
                state="approved",
                human_requirements_resolved=True,
                human_requirement_dispositions=dispositions,
            )
        ],
        gemini_outputs=[
            structured_plan_review(
                state="approved",
                reviewer="Google Gemini",
                human_requirements_resolved=True,
                human_requirement_dispositions=dispositions,
            )
        ],
    )
    real_get_issue_context = discuss_loop.get_issue_context

    def _patched(runner_arg, *, config, issue_number):
        context = real_get_issue_context(
            runner_arg, config=config, issue_number=issue_number
        )
        # The withdrawal lands only after the panel round has settled, so the
        # primary already holds a carried approval for the earlier digest.
        panel_ran = any(cmd[0] == "gemini" for cmd, _cwd in runner.commands)
        requirements = (
            (requirement_1,) if panel_ran else (requirement_1, requirement_2)
        )
        return replace(context, human_requirements=requirements)

    patch_attr_in(monkeypatch, (discuss_loop, execution_policy, child_plan_binding, pr_loop_support, pr_loop, plan_first_loop_module, issue_loop, plan_execution), "get_issue_context", _patched)

    with pytest.raises(
        AgentLoopError,
        match=r"Issue #56 signed human requirement\(s\) changed after plan approval: "
        r"withdrawn hr-",
    ):
        run_issue_loop(
            runner, issue_number=56, config=_staged_plan_config(tmp_path), plan_first=True
        )

    # Both reviewers approved, yet the plan is not carried into implementation.
    assert not any(cmd[:3] == ["gh", "pr", "create"] for cmd, _cwd in runner.commands)


def test_staged_planning_round_budget_diagnostic_is_distinct(tmp_path):
    """`round-budget-diagnostic`: exhaustion during a pending phase advance."""
    runner = _FakeRunner(
        claude_outputs=[structured_v1_plan_state()],
        codex_outputs=[structured_plan_review(state="approved")],
        gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")],
    )

    with pytest.raises(AgentLoopError) as excinfo:
        run_issue_loop(
            runner,
            issue_number=56,
            config=_staged_plan_config(tmp_path, max_rounds=1),
            plan_first=True,
        )

    message = str(excinfo.value)
    assert "reviewer-only plan phase advance was still pending" in message
    # The diagnostic names the outstanding phase, not the primary round that ran.
    assert "Outstanding phase: secondary-audit" in message
    assert "Gemini" in message
    assert "--max-rounds" in message
    assert "still reported blocking plan issues" not in message


def test_staged_planning_stops_on_premature_secondary_plan_review(tmp_path):
    """`pre-panel-safety-diagnostic`: no reviewer and no planner turn."""
    comments, _canonical = _staged_plan_history(
        tmp_path,
        reviewer_records=[
            (
                "Gemini",
                "blocking",
                (
                    UnresolvedReviewItem(
                        item_id="item-1",
                        reviewer="Gemini",
                        source_round=1,
                        text="Secondary-owned plan finding.",
                        status="blocking",
                    ),
                ),
            )
        ],
    )
    runner = _FakeRunner(issue_comments=comments)

    with pytest.raises(plan_first_loop_module.PlanPrePanelSafetyError) as excinfo:
        run_issue_loop(
            runner, issue_number=56, config=_staged_plan_config(tmp_path), plan_first=True
        )

    assert "no qualified panel opening exists" in str(excinfo.value)
    assert any(
        "Plan review scheduling diagnostic" in comment["body"]
        for comment in runner.issue_comments
    )
    assert not any(
        cmd[0] in {"claude", "codex", "gemini"} for cmd, _cwd in runner.commands
    )


def test_plan_review_force_full_recovers_the_premature_secondary_review(tmp_path):
    """`operator-force-full-override`: the override authorizes the board."""
    comments, _canonical = _staged_plan_history(
        tmp_path,
        # The interrupted round is reconciled, so a resume rehydrates every
        # current-round item, including the superseded secondary's claim.
        reconciliation_record=True,
        reviewer_records=[
            (
                "Gemini",
                "blocking",
                (
                    UnresolvedReviewItem(
                        item_id="item-1",
                        reviewer="Gemini",
                        source_round=1,
                        text="Secondary-owned plan finding.",
                        status="blocking",
                    ),
                ),
            )
        ],
    )
    runner = _FakeRunner(
        issue_comments=comments,
        codex_outputs=[structured_plan_review(state="approved")],
        gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")],
    )

    # The override selects the complete board rather than stopping with the
    # planning diagnostic, and the superseded review establishes no obligation,
    # so the freshly invoked board settles the round.
    assert run_issue_loop(
        runner,
        issue_number=56,
        config=_staged_plan_config(tmp_path, plan_review_force_full=True, max_rounds=2),
        plan_first=True,
    ) == 0

    prelaunch = [
        record for record in _plan_round_records(runner) if record.phase == "scheduler-prelaunch"
    ]
    # The last checkpoint is this run's decision; the first is seeded history.
    decision = prelaunch[-1]
    assert decision.round_number == 2
    assert decision.scheduler_phase == "full-board"
    assert set(decision.scheduler_selected_reviewers) == {"Codex", "Gemini"}
    assert decision.scheduler_force_full is True
    assert decision.scheduler_force_full_source == "operator"
    assert "superseded premature secondary plan review" in " ".join(
        decision.scheduler_reasons
    )
    # The superseded review establishes no approval and no ownership: the same
    # secondary is freshly invoked, and its earlier blocking claim never
    # becomes a durable obligation that outlives the override.
    assert any(cmd[0] == "gemini" for cmd, _cwd in runner.commands)
    fresh_reviews = [
        record
        for record in _plan_round_records(runner)
        if record.role == "reviewer" and not record.new_items
    ]
    assert {record.agent for record in fresh_reviews} == {"Codex", "Gemini"}
    assert {record.round_number for record in fresh_reviews} == {2}
    # The superseded review reaches its own author as explicitly
    # non-authoritative context, and no other reviewer.
    gemini_prompt = [
        command[-1] for command, _cwd in runner.commands if command[:1] == ["gemini"]
    ][-1]
    flat = " ".join(gemini_prompt.split())
    assert (
        "Superseded pre-panel plan review context (non-authoritative; context only):"
        in gemini_prompt
    )
    assert "not a finding, not a plan-item disposition, not an approval" in flat
    assert (
        "none of its claims entered the unresolved plan-item ledger "
        "(superseded plan item IDs: item-1)"
    ) in flat
    assert "- Earlier claim: Secondary-owned plan finding." in gemini_prompt
    codex_prompt = [
        command[-1] for command, _cwd in runner.commands if command[:1] == ["codex"]
    ][-1]
    assert "Superseded pre-panel plan review context" not in codex_prompt
    # The reconciled resume rehydrates the round's items, but the superseded
    # claim establishes no obligation: no planner turn is needed, and the
    # fresh approvals settle the round with no surviving must-fix item.
    assert not any(cmd[0] == "claude" for cmd, _cwd in runner.commands)
    posted = _plan_round_records(runner)[len(comments):]
    assert posted, "the resumed round must post its own durable records"
    for record in posted:
        assert "item-1" not in {item.item_id for item in record.new_items}
        assert "item-1" not in {item.item_id for item in record.prior_items}


def test_staged_planning_stops_when_planning_history_cannot_be_extracted(tmp_path):
    """`undecodable-planning-history-stop`: only class D stops the run, and the
    operator override cannot recover it."""
    config = _staged_plan_config(tmp_path, plan_review_force_full=True)
    issue_context = IssueContext(
        number=56,
        repo="OWNER/REPO",
        title="Issue",
        body="Body",
        url="https://github.com/OWNER/REPO/issues/56",
        comments=(
            IssueComment(
                author="bot",
                created_at="2026-01-01T00:00:30Z",
                body="Plan round record.\n<!-- AGENT_LOOP_META: not-a-valid-payload -->",
            ),
        ),
    )
    from agent_loop_helpers import serve_authenticated_issue_context
    runner = _FakeRunner()
    issue_context = serve_authenticated_issue_context(runner, config, issue_context)

    with pytest.raises(plan_first_loop_module.PlanPrePanelSafetyError) as excinfo:
        plan_first_loop_module._run_plan_first_loop(
            runner,
            issue_number=56,
            config=config,
            memory=None,
            issue_context=issue_context,
            usage_context=validated_agent_module._new_usage_context(config),
        )

    message = str(excinfo.value)
    assert "could not be extracted" in message
    assert "--plan-review-force-full cannot authorize" in message
    assert not any(
        cmd[0] in {"claude", "codex", "gemini"} for cmd, _cwd in runner.commands
    )
    assert any(
        "Plan review scheduling diagnostic (startup)" in comment["body"]
        for comment in runner.issue_comments
    )


def test_staged_planning_panel_blocker_routes_to_owner_plus_primary(tmp_path):
    """`panel-blocker-remediation`: a `same-plan` panel finding keeps its owner.

    Regression for the planning obligation status set: `same-plan` is the
    planning counterpart of `same-pr`, so it must stay an active obligation or
    the scheduler falls through to a final sweep instead of remediation.
    """
    fresh = structured_v1_plan_state()
    base = plan_first_loop_module.AuthenticatedPlanState.from_plan(
        validate_structured_plan_state(fresh), round_number=1
    )
    patch = {
        "schema_version": 1,
        "kind": "plan_revision_patch",
        "semantic_patch_contract_version": 1,
        "state": "blocking",
        "summary": "Name the rollout owner in the plan steps.",
        "prior_plan_item_dispositions": [
            {
                "item_id": "item-1",
                "disposition": "resolved",
                "rationale": "The revised plan step names the rollout owner.",
            }
        ],
        "base_round_number": 1,
        "base_state_identity": base.state_identity,
        "operations": [
            {
                "op": "replace",
                "field": "plan_steps",
                "value": ["Implement the reviewed scope and name the rollout owner."],
            }
        ],
    }
    patch_text = (
        json.dumps(patch) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- Anthropic Claude"
    )
    resolved = [{"item_id": "item-1", "disposition": "resolved"}]
    runner = _FakeRunner(
        claude_outputs=[fresh, patch_text],
        codex_outputs=[
            structured_plan_review(state="approved"),
            structured_plan_review(
                state="approved", prior_plan_item_dispositions=resolved
            ),
        ],
        gemini_outputs=[
            structured_plan_review(
                state="blocking",
                reviewer="Google Gemini",
                summary="One plan step omits the rollout owner.",
                same_plan_followups=["Name the rollout owner in the plan steps."],
            ),
            structured_plan_review(
                state="approved",
                reviewer="Google Gemini",
                prior_plan_item_dispositions=resolved,
            ),
        ],
        antigravity_outputs=[
            structured_plan_review(state="approved", reviewer="Google Antigravity"),
            structured_plan_review(
                state="approved",
                reviewer="Google Antigravity",
                prior_plan_item_dispositions=resolved,
            ),
        ],
    )
    config = _staged_plan_config(
        tmp_path, reviewer=("codex", "gemini", "antigravity"), max_rounds=8
    )

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    prelaunch = [
        record
        for record in _plan_round_records(runner)
        if record.phase == "scheduler-prelaunch"
    ]
    phases = [record.scheduler_phase for record in prelaunch]
    assert phases[:2] == ["primary", "secondary-audit"]
    assert "remediation" in phases, phases
    remediation = prelaunch[phases.index("remediation")]
    # Owner-scoped: the `same-plan` finding owner plus the primary, never the
    # complete board, and no automatic full-board latch is raised.
    assert set(remediation.scheduler_selected_reviewers) == {"Gemini", "Codex"}
    assert [name for name, _why in remediation.scheduler_paused_reviewers] == [
        "Antigravity"
    ]
    assert remediation.scheduler_active_owners == ("Gemini",)
    assert remediation.scheduler_force_full is False
    assert remediation.scheduler_force_full_source is None
    assert "narrow plan remediation" in " ".join(remediation.scheduler_reasons)
    assert "full-board" not in phases
    # The posted audit must describe the ordinary owner-scoped remediation as
    # what it is, not as the complete-board post-panel fallback, so its decision
    # kind agrees with the phase, board, and force-full fields beside it.
    remediation_body = _plan_audit_body(runner, round_number=remediation.round_number)
    assert (
        "owner-scoped remediation decision (partial board, no automatic latch)"
        in remediation_body
    )
    assert "post-panel fallback (complete board" not in remediation_body
    assert "- Phase: `remediation`" in remediation_body
    assert "- Force-full: False (source: none)" in remediation_body


def _remediation_runner():
    """Primary gate, panel blocker, narrow remediation, then the final sweep."""
    fresh, patch_text = _remediation_plan_fixtures()
    resolved = [{"item_id": "item-1", "disposition": "resolved"}]
    return _FakeRunner(
        claude_outputs=[fresh, patch_text],
        codex_outputs=[
            structured_plan_review(state="approved"),
            structured_plan_review(
                state="approved", prior_plan_item_dispositions=resolved
            ),
        ],
        gemini_outputs=[
            structured_plan_review(
                state="blocking",
                reviewer="Google Gemini",
                summary="One plan step omits the rollout owner.",
                blocking_plan_issues=["Name the rollout owner in the plan steps."],
            ),
            structured_plan_review(
                state="approved",
                reviewer="Google Gemini",
                prior_plan_item_dispositions=resolved,
            ),
        ],
        antigravity_outputs=[
            structured_plan_review(state="approved", reviewer="Google Antigravity"),
            structured_plan_review(
                state="approved",
                reviewer="Google Antigravity",
                prior_plan_item_dispositions=resolved,
            ),
        ],
    )


def test_staged_planning_advance_after_remediation_names_the_final_sweep(tmp_path):
    """`reviewer-only-phase-advance`: the advance names the pending phase.

    After an owner-scoped remediation round the decision in hand still reads
    `remediation`, but the outstanding reviewer-only round is the final
    exact-plan sweep for the secondary that has no approval of the new key.
    """
    runner = _remediation_runner()
    config = _staged_plan_config(
        tmp_path, reviewer=("codex", "gemini", "antigravity"), max_rounds=8
    )

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    prelaunch = [
        record
        for record in _plan_round_records(runner)
        if record.phase == "scheduler-prelaunch"
    ]
    phases = [record.scheduler_phase for record in prelaunch]
    assert phases[:3] == ["primary", "secondary-audit", "remediation"]
    assert "final-secondary-sweep" in phases, phases
    advance_bodies = {
        comment["body"].splitlines()[0]: comment["body"]
        for comment in runner.issue_comments
        if "Plan review phase advance to round" in comment["body"]
    }
    # The panel advance names the audit; the post-remediation advance names the
    # sweep, never the remediation round that just ran.
    assert (
        "Outstanding phase after this advance: `secondary-audit`"
        in advance_bodies["Plan review phase advance to round 2."]
    )
    post_remediation = advance_bodies["Plan review phase advance to round 4."]
    assert (
        "Outstanding phase after this advance: `final-secondary-sweep`"
        in post_remediation
    )
    assert "`remediation`" not in post_remediation
    assert "Antigravity" in post_remediation


def test_staged_planning_resumed_remediation_stays_owner_scoped(tmp_path):
    """`panel-blocker-remediation`: resume keeps the narrow classification.

    The classifier decides `narrow` from the authenticated semantic patch and
    the cross-cutting contracts of the state it was bound to, and the ledger
    stays reconstructible because the run has already accounted for the items
    recorded under the earlier plan subject. An interruption between the
    remediation coder turn and its scheduler checkpoint must therefore resume
    into the same owner-scoped board and the same final sweep an uninterrupted
    run produces, with no complete-board re-invocation and no latch.
    """
    runner = _remediation_runner()
    config = _staged_plan_config(
        tmp_path, reviewer=("codex", "gemini", "antigravity"), max_rounds=8
    )
    real_post = architecture_contract.post_issue_comment
    audits = {"count": 0}

    def interrupt_before_remediation_checkpoint(*args, **kwargs):
        # Rounds 1 and 2 post their own scheduler checkpoints first, so the
        # third one is the remediation round's, posted after the round-3
        # planner turn has already been recorded.
        if kwargs["body"].startswith("Plan review scheduling audit."):
            audits["count"] += 1
            if audits["count"] == 3:
                raise KeyboardInterrupt
        return real_post(*args, **kwargs)

    with patch_object_in((architecture_contract, validated_agent_module, response_validation, discuss_loop, execution_policy, child_plan_binding, plan_first_loop_module), "post_issue_comment",
        side_effect=interrupt_before_remediation_checkpoint,
    ):
        with pytest.raises(KeyboardInterrupt):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)

    interrupted = _plan_round_records(runner)
    # The remediation planner turn is durable; its scheduler checkpoint is not.
    assert any(
        record.round_number == 3 and record.role == "coder" for record in interrupted
    )
    assert not any(
        record.round_number == 3 and record.phase == "scheduler-prelaunch"
        for record in interrupted
    )

    def reviewer_calls():
        return [
            cmd[0]
            for cmd, _cwd in runner.commands
            if cmd[0] in {"codex", "gemini", "agy"}
        ]

    calls_before = reviewer_calls()

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    resumed = _plan_round_records(runner)
    prelaunch = {
        record.round_number: record
        for record in resumed
        if record.phase == "scheduler-prelaunch"
    }
    remediation = prelaunch[3]
    # Owner-scoped: the ledger owner plus the primary, and no latch.
    assert remediation.scheduler_phase == "remediation"
    assert set(remediation.scheduler_selected_reviewers) == {"Gemini", "Codex"}
    assert [name for name, _why in remediation.scheduler_paused_reviewers] == [
        "Antigravity"
    ]
    assert remediation.scheduler_active_owners == ("Gemini",)
    assert remediation.scheduler_force_full is False
    assert remediation.scheduler_force_full_source is None
    assert "narrow plan remediation" in " ".join(remediation.scheduler_reasons)
    # The round-3 approvals are carried: the sweep invokes only the reviewer
    # that still lacks an exact-plan approval, with no post-panel latch.
    sweep = prelaunch[4]
    assert sweep.scheduler_phase == "final-secondary-sweep"
    assert sweep.scheduler_selected_reviewers == ("Antigravity",)
    assert sweep.scheduler_force_full is False
    assert sweep.scheduler_force_full_source is None
    assert not any(
        record.scheduler_phase == "full-board" for record in prelaunch.values()
    )
    reviewer_rounds = [
        (record.agent, record.round_number)
        for record in resumed
        if record.role == "reviewer"
    ]
    assert reviewer_rounds.count(("Antigravity", 4)) == 1
    assert ("Codex", 4) not in reviewer_rounds
    assert ("Gemini", 4) not in reviewer_rounds
    # The resumed run re-invokes nothing already settled: it adds exactly the
    # remediation owner plus primary and the single sweep reviewer.
    assert reviewer_calls() == [*calls_before, "codex", "gemini", "agy"]


def test_staged_planning_resume_on_the_phase_advance_seam_keeps_the_sweep_narrow(tmp_path):
    """`reviewer-only-phase-advance`: the cleared ledger survives a restart.

    A reviewer-only advance carries no unresolved item, so its durable record
    persists an empty ledger. A process that stops on exactly that seam and
    restarts must still read the ledger as reconstructible -- the remediated
    item is cleared by recorded history, not merely by the interrupted run's
    memory -- so the final sweep stays narrow and invokes only the reviewer
    that still lacks an exact-plan approval.
    """
    runner = _remediation_runner()
    config = _staged_plan_config(
        tmp_path, reviewer=("codex", "gemini", "antigravity"), max_rounds=8
    )
    real_post = architecture_contract.post_issue_comment

    def interrupt_after_the_sweep_advance(*args, **kwargs):
        # Post the advance first: the seam under test is a restart with that
        # record durable and nothing after it.
        result = real_post(*args, **kwargs)
        if kwargs["body"].startswith("Plan review phase advance to round 4."):
            raise KeyboardInterrupt
        return result

    with patch_object_in((architecture_contract, validated_agent_module, response_validation, discuss_loop, execution_policy, child_plan_binding, plan_first_loop_module), "post_issue_comment",
        side_effect=interrupt_after_the_sweep_advance,
    ):
        with pytest.raises(KeyboardInterrupt):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)

    interrupted = _plan_round_records(runner)
    advance = [
        record
        for record in interrupted
        if record.phase == "plan-phase-advance" and record.round_number == 4
    ]
    assert len(advance) == 1
    # The seam: the advance record carries no ledger at all, because
    # remediation cleared the only item before it was written.
    assert advance[0].prior_items == ()
    assert not any(
        record.round_number == 4 and record.phase == "scheduler-prelaunch"
        for record in interrupted
    )

    def reviewer_calls():
        return [
            cmd[0]
            for cmd, _cwd in runner.commands
            if cmd[0] in {"codex", "gemini", "agy"}
        ]

    calls_before = reviewer_calls()

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    resumed = _plan_round_records(runner)
    prelaunch = {
        record.round_number: record
        for record in resumed
        if record.phase == "scheduler-prelaunch"
    }
    sweep = prelaunch[4]
    assert sweep.scheduler_phase == "final-secondary-sweep"
    assert sweep.scheduler_selected_reviewers == ("Antigravity",)
    assert sweep.scheduler_force_full is False
    assert sweep.scheduler_force_full_source is None
    assert not any(
        record.scheduler_phase == "full-board" for record in prelaunch.values()
    )
    reviewer_rounds = [
        (record.agent, record.round_number)
        for record in resumed
        if record.role == "reviewer"
    ]
    assert reviewer_rounds.count(("Antigravity", 4)) == 1
    assert ("Codex", 4) not in reviewer_rounds
    assert ("Gemini", 4) not in reviewer_rounds
    assert reviewer_calls() == [*calls_before, "agy"]


def test_staged_planning_round_budget_names_the_outstanding_final_sweep(tmp_path):
    """`round-budget-diagnostic`: exhaustion after remediation names the sweep."""
    runner = _remediation_runner()
    config = _staged_plan_config(
        tmp_path, reviewer=("codex", "gemini", "antigravity"), max_rounds=3
    )

    with pytest.raises(AgentLoopError) as excinfo:
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)

    message = str(excinfo.value)
    assert "reviewer-only plan phase advance was still pending" in message
    assert "Outstanding phase: final-secondary-sweep" in message
    assert "Antigravity" in message
    assert "still reported blocking plan issues" not in message


def test_staged_planning_contract_drift_stops_a_default_policy_restart(tmp_path):
    """A persisted staged planning contract is immutable across a restart.

    Restarting with the compatibility default must stop rather than silently
    continue on a different contract.
    """
    comments, _canonical = _staged_plan_history(tmp_path)
    runner = _FakeRunner(issue_comments=comments)

    with pytest.raises(AgentLoopError, match="scheduler contract changed during resume"):
        run_issue_loop(
            runner,
            issue_number=56,
            config=make_config(tmp_path, reviewer=("codex", "gemini"), max_rounds=3),
            plan_first=True,
        )

    assert not any(
        cmd[0] in {"claude", "codex", "gemini"} for cmd, _cwd in runner.commands
    )

    # A restart that changes only the primary is a recorded plan board change
    # (#1377), not contract drift: exactly one plan board-change link is posted
    # before the new primary's primary-only round.
    drifted = _FakeRunner(issue_comments=comments)
    with pytest.raises(AgentLoopError, match="scripted agent output exhausted"):
        run_issue_loop(
            drifted,
            issue_number=56,
            config=_staged_plan_config(tmp_path, primary_plan_reviewer="gemini"),
            plan_first=True,
        )
    links = [
        comment for comment in drifted.issue_comments
        if "AGENT_PLAN_BOARD_CHANGE" in comment["body"]
    ]
    assert len(links) == 1
    assert [cmd[0] for cmd, _cwd in drifted.commands if cmd[0] in {"claude", "codex", "gemini"}] == [
        "gemini"
    ]


def test_invalid_planning_history_recovers_after_its_fallback_round(tmp_path):
    """`legacy-planning-metadata-fallback`: class B continues and progresses.

    An invalid scheduler record before the current recovery boundary must not
    pin every later round to the strict pre-panel fallback, which would suppress
    each fresh exact-key primary approval until the round budget ran out.
    """
    comments, canonical = _staged_plan_history(tmp_path, scheduler_record=False)
    comments.append(_invalid_plan_scheduler_comment(_plan_subject(canonical)))
    runner = _FakeRunner(
        issue_comments=comments,
        codex_outputs=[structured_plan_review(state="approved")],
        gemini_outputs=[
            structured_plan_review(state="approved", reviewer="Google Gemini")
        ],
    )

    assert run_issue_loop(
        runner,
        issue_number=56,
        config=_staged_plan_config(tmp_path, max_rounds=6),
        plan_first=True,
    ) == 0

    prelaunch = [
        record
        for record in _plan_round_records(runner)
        if record.phase == "scheduler-prelaunch"
        and record.scheduler_metadata_status == "valid"
    ]
    phases = [record.scheduler_phase for record in prelaunch]
    # The invalid record degrades exactly one round, then the valid checkpoint
    # it wrote becomes the recovery boundary and the run advances.
    assert phases == ["primary", "secondary-audit"]
    assert "strict pre-panel fallback:" in " ".join(prelaunch[0].scheduler_reasons)
    assert "strict pre-panel fallback:" not in " ".join(prelaunch[1].scheduler_reasons)
    # No planner turn was fabricated and no reviewer was invoked twice.
    assert not any(cmd[0] == "claude" for cmd, _cwd in runner.commands)
    assert sum(1 for cmd, _cwd in runner.commands if cmd[0] == "codex") == 1
    assert sum(1 for cmd, _cwd in runner.commands if cmd[0] == "gemini") == 1


# --- Plan sweep trigger and finding provenance (#1505) ------------------------

_SWEEP_HEADING = "PRIMARY SWEEP REQUEST"


def _m1505_patch(base, *, resolved_items, summary):
    payload = {
        "schema_version": 1,
        "kind": "plan_revision_patch",
        "semantic_patch_contract_version": 1,
        "state": "blocking",
        "summary": summary,
        "prior_plan_item_dispositions": [
            {"item_id": item_id, "disposition": "resolved"} for item_id in resolved_items
        ],
        "base_round_number": base.round_number,
        "base_state_identity": base.state_identity,
        "operations": [
            {"op": "replace", "field": "plan_steps", "value": [f"{summary} Implement it."]}
        ],
    }
    next_base = AuthenticatedPlanState.from_plan(
        assemble_plan_revision(base, payload), round_number=base.round_number + 1
    )
    return (
        json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- Anthropic Claude",
        next_base,
    )


def _m1505_run(tmp_path, *, claude, codex, expect=AgentLoopError, **overrides):
    values = {"max_rounds": 3}
    values.update(overrides)
    runner = _FakeRunner(claude_outputs=list(claude), codex_outputs=list(codex))
    config = _staged_plan_config(tmp_path, **values)
    with patch_object_in((plan_first_loop_module, plan_execution), "log", wraps=plan_first_loop_module.log) as logged:
        with pytest.raises(expect):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    return runner, [str(call.args[-1]) for call in logged.call_args_list]


def _m1505_primary_records(runner):
    return [
        record for record in _plan_round_records(runner)
        if record.role == "reviewer" and record.agent == "Codex"
    ]


def _m1505_three_blocking_rounds():
    fresh, base = _m1103_fresh_base()
    codex, claude, _base = _m1103_blocking_chain(1, 3, base=base)
    return [fresh, *claude], codex


def test_primary_sweep_fires_after_k_counting_blocks(tmp_path):
    """`sweep-fires-at-k`, `provenance-baseline`: live fake-runner plan loop."""
    claude, codex = _m1505_three_blocking_rounds()
    runner, messages = _m1505_run(tmp_path, claude=claude, codex=codex)

    reviews = _m1251_prompts(runner, "codex")
    assert [_SWEEP_HEADING in prompt for prompt in reviews] == [False, False, True]
    assert "- [item-1] (round 1) Close gap 1." in reviews[2]
    assert "- [item-2] (round 2) Close gap 2." in reviews[2]
    assert "one exhaustive pass over the whole current plan" in reviews[2]
    # The orchestrator-owned marker is on the swept primary record only.
    assert [record.plan_sweep for record in _m1505_primary_records(runner)] == [
        False, False, True,
    ]
    assert any("primary sweep requested (streak 2 >= 2)" in m for m in messages)
    # Never the planner, never a step-back turn, never a stop.
    planner = _m1251_prompts(runner, "claude")
    assert not any(_SWEEP_HEADING in prompt for prompt in planner)
    assert not any(_STEP_BACK_MARKER in prompt for prompt in planner)
    assert all(record.step_back_entries == () for record in _plan_round_records(runner))
    # The durable previous-plan baseline: first-review notice, then a diff.
    assert "this is your first plan review of this issue" in reviews[0]
    assert "you last reviewed the plan of round 1" in reviews[1]
    assert "----- BEGIN BASELINE DIFF -----" in reviews[1]
    assert "you last reviewed the plan of round 2" in reviews[2]
    assert any(
        "Codex new mandatory finding provenance: pre_existing=0 revision_introduced=0 "
        "untagged=1 repeats=0; first_review=True; sweep=False" in m
        for m in messages
    )
    assert any("first_review=False; sweep=True" in m for m in messages)


@pytest.mark.parametrize("compact", [False, True])
def test_resumed_run_reaches_the_same_sweep_decision(tmp_path, compact):
    """`resume-parity`, `provenance-baseline`: durable records only, fresh sessions."""
    claude, codex = _m1505_three_blocking_rounds()
    overrides = {"planning_context_mode": "compact"} if compact else {}
    # The first process dies at the planner revision after round 2's review.
    first, _messages = _m1505_run(tmp_path, claude=claude[:2], codex=codex[:2], **overrides)
    assert len(_m1505_primary_records(first)) == 2
    rerun = _FakeRunner(
        issue_comments=list(first.issue_comments),
        claude_outputs=claude[2:],
        codex_outputs=codex[2:],
    )
    config = _staged_plan_config(tmp_path, max_rounds=3, **overrides)
    with pytest.raises(AgentLoopError):
        run_issue_loop(rerun, issue_number=56, config=config, plan_first=True)

    # Round 2's recorded review is not re-run; round 3 gets the sweep.
    reviews = _m1251_prompts(rerun, "codex")
    assert len(reviews) == 1
    assert _SWEEP_HEADING in reviews[0]
    assert "- [item-2] (round 2) Close gap 2." in reviews[0]
    assert "you last reviewed the plan of round 2" in reviews[0]
    assert "+++ current plan" in reviews[0]
    if compact:
        prefix, tail = reviews[0].split(COMPACT_PLANNING_VOLATILE_TAIL_MARKER, 1)
        assert _SWEEP_HEADING not in prefix and _SWEEP_HEADING in tail
        assert "Finding provenance baseline" in tail
    assert _m1505_primary_records(rerun)[-1].plan_sweep is True

    live, _messages = _m1505_run(tmp_path / "live", claude=claude, codex=codex, **overrides)
    live_sweep = _m1251_prompts(live, "codex")[2]
    assert live_sweep.split(_SWEEP_HEADING, 1)[1].split("Finding provenance baseline")[0] == (
        reviews[0].split(_SWEEP_HEADING, 1)[1].split("Finding provenance baseline")[0]
    )


def test_full_board_planning_never_sweeps(tmp_path):
    """`disabled-and-policy`: the full-board policy keeps today's prompts."""
    claude, codex = _m1505_three_blocking_rounds()
    runner, _messages = _m1505_run(
        tmp_path, claude=claude, codex=codex,
        plan_review_policy="all-reviewers", primary_plan_reviewer=None, reviewer=("codex",),
    )
    reviews = _m1251_prompts(runner, "codex")
    assert len(reviews) == 3
    assert not any(_SWEEP_HEADING in prompt for prompt in reviews)
    assert not any(record.plan_sweep for record in _plan_round_records(runner))
    assert not any("Finding provenance" in prompt for prompt in reviews)


def _m1505_repeat_script(*, mixed):
    fresh, base1 = _m1103_fresh_base()
    round1 = structured_plan_review(
        state="blocking", summary="Gap 1 remains.", blocking_plan_issues=["Close gap 1."],
    )
    patch1, base2 = _m1505_patch(base1, resolved_items=["item-1"], summary="Close gap 1.")
    # Round 2 keeps item-1 and also re-emits its text as a "new" finding.
    round2 = structured_plan_review(
        state="blocking",
        summary="Gap 1 still open.",
        blocking_plan_issues=["Close gap 1.", *(["Close gap 2b."] if mixed else [])],
        prior_plan_item_dispositions=[{"item_id": "item-1", "disposition": "blocking"}],
    )
    resolved = ["item-1", "item-2", *(["item-3"] if mixed else [])]
    patch2, base3 = _m1505_patch(base2, resolved_items=resolved, summary="Close gap 1 again.")
    round3 = structured_plan_review(
        state="blocking",
        summary="Gap 3 remains.",
        blocking_plan_issues=["Close gap 3."],
        prior_plan_item_dispositions=[
            {"item_id": item_id, "disposition": "resolved"} for item_id in resolved
        ],
    )
    patch3, _base = _m1505_patch(base3, resolved_items=[f"item-{len(resolved) + 1}"], summary="Close gap 3.")
    return [fresh, patch1, patch2, patch3], [round1, round2, round3]


@pytest.mark.parametrize("mixed", [False, True])
def test_a_re_emitted_carried_finding_is_marked_and_not_counted(tmp_path, mixed):
    """`repeat-reemission`: minted with repeat_of, kept on the ledger, never counted."""
    claude, codex = _m1505_repeat_script(mixed=mixed)
    runner, messages = _m1505_run(tmp_path, claude=claude, codex=codex)

    round_two = _m1505_primary_records(runner)[1]
    duplicate = next(item for item in round_two.new_items if item.text == "Close gap 1.")
    assert duplicate.item_id == "item-2"
    assert duplicate.repeat_of == "item-1"
    assert duplicate.status == "blocking"
    if mixed:
        fresh_item = next(item for item in round_two.new_items if item.text == "Close gap 2b.")
        assert fresh_item.repeat_of is None
    # The duplicate stays an ordinary finding for the planner.
    assert "[item-2]" in _m1251_prompts(runner, "claude")[2]
    reviews = _m1251_prompts(runner, "codex")
    # The repeat-only review ends the streak; the mixed one counts through item-3.
    assert (_SWEEP_HEADING in reviews[2]) is mixed
    assert any(
        f"repeats=1; first_review=False" in m and "Planning round 2: Codex" in m
        for m in messages
    )


def test_a_revision_introduced_only_review_breaks_the_live_streak(tmp_path):
    """`streak-breakers` (live): later-review revision tags do not count."""
    fresh, base1 = _m1103_fresh_base()
    round1 = structured_plan_review(
        state="blocking", summary="Gap 1.", blocking_plan_issues=["Close gap 1."],
    )
    patch1, base2 = _m1505_patch(base1, resolved_items=["item-1"], summary="Close gap 1.")
    round2 = structured_plan_review(
        state="blocking", summary="The revision broke step 2.",
        blocking_plan_issues=[{"finding": "Step 2 regressed.", "provenance": "revision_introduced"}],
        prior_plan_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
    )
    patch2, base3 = _m1505_patch(base2, resolved_items=["item-2"], summary="Fix step 2.")
    round3 = structured_plan_review(
        state="blocking", summary="Gap 3.",
        blocking_plan_issues=[{"finding": "Close gap 3.", "provenance": "pre_existing"}],
        prior_plan_item_dispositions=[{"item_id": "item-2", "disposition": "resolved"}],
    )
    patch3, _base = _m1505_patch(base3, resolved_items=["item-3"], summary="Close gap 3.")
    runner, messages = _m1505_run(
        tmp_path, claude=[fresh, patch1, patch2, patch3], codex=[round1, round2, round3],
    )
    assert not any(_SWEEP_HEADING in prompt for prompt in _m1251_prompts(runner, "codex"))
    tagged = [item.provenance for record in _m1505_primary_records(runner) for item in record.new_items]
    assert tagged == [None, "revision_introduced", "pre_existing"]
    assert any("pre_existing=0 revision_introduced=1 untagged=0" in m for m in messages)


def _m1505_codex_argv(runner):
    return [argv for argv, _cwd in runner.argv_commands if argv[:1] == ["codex"]]


def test_sweep_effort_applies_to_the_primary_sweep_turn_only(tmp_path):
    """`sweep-effort-turn`: invocation, signature and session of the sweep turn only."""
    claude, codex = _m1505_three_blocking_rounds()
    runner, messages = _m1505_run(
        tmp_path, claude=claude, codex=codex,
        plan_sweep_reasoning_effort="high", codex_model="gpt-test",
    )
    efforts = [
        next(arg for arg in argv if arg.startswith("model_reasoning_effort="))
        for argv in _m1505_codex_argv(runner)
    ]
    assert efforts == [
        'model_reasoning_effort="medium"', 'model_reasoning_effort="medium"',
        'model_reasoning_effort="high"',
    ]
    # The sweep turn starts a fresh provider session.
    assert "resume" not in _m1505_codex_argv(runner)[2]
    assert any("sweep turn at effort high in a fresh session" in m for m in messages)
    primary_comments = [
        comment["body"] for comment in runner.issue_comments
        if "AGENT_PLAN_STATE" in comment["body"]
        and "-- OpenAI Codex: gpt-test" in comment["body"]
    ]
    assert len(primary_comments) == 3
    assert primary_comments[-1].rstrip().endswith("gpt-test (high)")
    assert all(body.rstrip().endswith("gpt-test (medium)") for body in primary_comments[:-1])
    # The planner's effort is untouched.
    assert not any(
        "--effort" in argv and "high" in argv
        for argv, _cwd in runner.argv_commands if argv[:1] == ["claude"]
    )


def test_unsupported_sweep_effort_for_the_primary_backend_fails_before_any_turn(tmp_path):
    """`sweep-effort-turn`: `max` is a Claude effort, not a Codex one."""
    claude, codex = _m1505_three_blocking_rounds()
    runner, _messages = _m1505_run(
        tmp_path, claude=claude, codex=codex, plan_sweep_reasoning_effort="max",
    )
    assert _m1103_agent_calls(runner) == []


def test_sweep_effort_is_ignored_with_a_log_line_for_a_backend_without_effort(tmp_path):
    """`sweep-effort-turn`: a Gemini primary runs unchanged."""
    fresh, base = _m1103_fresh_base()
    review = structured_plan_review(
        state="blocking", summary="Gap 1.", blocking_plan_issues=["Close gap 1."],
        reviewer="Google Gemini",
    )
    runner = _FakeRunner(claude_outputs=[fresh], gemini_outputs=[review])
    config = _staged_plan_config(
        tmp_path, max_rounds=1, primary_plan_reviewer="gemini",
        plan_sweep_reasoning_effort="high",
    )
    with patch_object_in((plan_first_loop_module, plan_execution), "log", wraps=plan_first_loop_module.log) as logged:
        with pytest.raises(AgentLoopError):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    messages = [str(call.args[-1]) for call in logged.call_args_list]
    assert any(
        "--plan-sweep-reasoning-effort high is ignored: the primary plan reviewer's "
        "gemini backend has no effort control" in m
        for m in messages
    )


@pytest.mark.parametrize("backend", ["claude", "codex"])
def test_sweep_turn_inputs_override_bare_and_seat_efforts(tmp_path, backend):
    """`sweep-effort-turn`: bare agents get a turn config, seats a turn-local copy."""
    from coding_review_agent_loop.agents.registry import agent_signature
    from coding_review_agent_loop.config import resolve_invocation
    from coding_review_agent_loop.reviewer_seats import ReviewerSeat, SeatAgent

    config = make_config(tmp_path, claude_model="claude-test", codex_model="gpt-test")
    agent, turn_config = plan_first_loop_module._plan_sweep_turn_inputs(backend, config, "high")
    assert agent == backend
    assert resolve_invocation(turn_config, provider=backend, role="reviewer").resolved_effort == "high"
    assert resolve_invocation(config, provider=backend, role="reviewer").resolved_effort == "medium"
    assert plan_first_loop_module._plan_sweep_turn_inputs(backend, config, None) == (backend, config)

    seat = SeatAgent(ReviewerSeat("primary-seat", backend, ("model-x",), "low"), tmp_path)
    turn_seat, seat_config = plan_first_loop_module._plan_sweep_turn_inputs(seat, config, "high")
    assert seat_config is config
    assert isinstance(turn_seat, SeatAgent) and turn_seat == seat
    assert turn_seat.effort == "high" and seat.effort == "low"
    assert turn_seat.backend == backend and turn_seat.workdir == tmp_path
    assert agent_signature(turn_seat).endswith("model-x (high))")
    assert resolve_invocation(config, provider=turn_seat, role="reviewer").resolved_effort == "high"


def _m1505_effort_arg(argv):
    """The effort a recorded claude or codex invocation ran at."""
    if argv[0] == "claude":
        return argv[argv.index("--effort") + 1]
    value = next(arg for arg in argv if arg.startswith("model_reasoning_effort="))
    return value.split("=", 1)[1].strip('"')


@pytest.mark.parametrize("primary_kind", ["claude", "codex-seat", "claude-seat"])
def test_sweep_effort_workflow_for_claude_and_seat_primaries(tmp_path, primary_kind):
    """`sweep-effort-turn`: bare Claude and named-seat primaries through the plan loop."""
    from coding_review_agent_loop.reviewer_seats import ReviewerSeat, SeatAgent

    primary_backend = "codex" if primary_kind == "codex-seat" else "claude"
    planner_backend = "claude" if primary_backend == "codex" else "codex"
    planner_signature = "Anthropic Claude" if planner_backend == "claude" else "OpenAI Codex"
    claude_plan, _reviews = _m1505_three_blocking_rounds()
    planner = [text.replace("-- Anthropic Claude", f"-- {planner_signature}") for text in claude_plan]
    overrides: dict = {"coder": planner_backend, "plan_sweep_reasoning_effort": "high"}
    if primary_kind == "claude":
        signature = "Anthropic Claude"
        overrides.update(
            reviewer=("claude", "gemini"), primary_plan_reviewer="claude",
            claude_model="claude-test",
        )
        base_effort = "medium"
    else:
        seat_dir, panel_dir = tmp_path / "primary-seat", tmp_path / "panel-seat"
        seat_dir.mkdir()
        panel_dir.mkdir()
        seat = SeatAgent(
            ReviewerSeat("primary-seat", primary_backend, ("seat-model",), "low"), seat_dir
        )
        panel = SeatAgent(ReviewerSeat("panel-seat", "gemini", ("gemini-model",)), panel_dir)
        backend_name = "OpenAI Codex" if primary_backend == "codex" else "Anthropic Claude"
        signature = f"primary-seat ({backend_name}: seat-model (low))"
        overrides.update(
            reviewer=(seat, panel), reviewer_seats=(seat, panel), primary_plan_reviewer=seat,
        )
        base_effort = "low"
    reviews = [
        structured_plan_review(
            state="blocking", summary=f"Gap {n} remains.",
            blocking_plan_issues=[f"Close gap {n}."],
            prior_plan_item_dispositions=(
                [{"item_id": f"item-{n - 1}", "disposition": "resolved"}] if n > 1 else None
            ),
            reviewer=signature,
        )
        for n in (1, 2, 3)
    ]
    outputs = {
        f"{planner_backend}_outputs": planner,
        f"{primary_backend}_outputs": reviews,
    }
    runner = _FakeRunner(**outputs)
    config = _staged_plan_config(tmp_path, max_rounds=3, **overrides)
    with patch_object_in((plan_first_loop_module, plan_execution), "log", wraps=plan_first_loop_module.log) as logged:
        with pytest.raises(AgentLoopError):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    messages = [str(call.args[-1]) for call in logged.call_args_list]

    primary_argv = [argv for argv, _cwd in runner.argv_commands if argv[:1] == [primary_backend]]
    planner_argv = [argv for argv, _cwd in runner.argv_commands if argv[:1] == [planner_backend]]
    assert len(primary_argv) == 3
    assert [_m1505_effort_arg(argv) for argv in primary_argv] == [base_effort, base_effort, "high"]
    # The planner's effort never changes; no gemini panel turn runs.
    planner_efforts = {_m1505_effort_arg(argv) for argv in planner_argv}
    assert planner_efforts == {"medium"}
    assert not any(argv[:1] == ["gemini"] for argv, _cwd in runner.argv_commands)
    # The sweep turn starts a fresh provider session.
    assert "--resume" not in primary_argv[2] and "resume" not in primary_argv[2]
    assert any("sweep turn at effort high in a fresh session" in m for m in messages)
    sweep_prompt = _m1251_prompts(runner, primary_backend)[2]
    assert _SWEEP_HEADING in sweep_prompt
    # Published signatures report the effort that ran.
    primary_bodies = [
        comment["body"].rstrip() for comment in runner.issue_comments
        if "AGENT_PLAN_STATE" in comment["body"]
        and comment["body"].rstrip().splitlines()[-1].startswith(
            "-- primary-seat" if primary_kind != "claude" else "-- Anthropic Claude"
        )
    ]
    if primary_kind == "claude":
        # The planner is Codex here, so every Claude-signed plan comment is a review.
        assert [body.endswith("(high)") for body in primary_bodies] == [False, False, True]
        assert all(body.endswith("claude-test (medium)") for body in primary_bodies[:2])
    else:
        assert [body.endswith("seat-model (high))") for body in primary_bodies] == [
            False, False, True,
        ]
        assert all(body.endswith("seat-model (low))") for body in primary_bodies[:2])
    records = _m1505_primary_records_for(runner, "primary-seat" if primary_kind != "claude" else "Claude")
    assert [record.plan_sweep for record in records] == [False, False, True]


def _m1505_primary_records_for(runner, agent):
    return [
        record for record in _plan_round_records(runner)
        if record.role == "reviewer" and record.agent == agent
    ]


# --- Tiered finding-provenance baseline (#1516) -------------------------------


def _m1516_long_plan_outputs():
    """A fresh #1590-sized plan, then a one-word-edit patch of its long steps."""
    from agent_loop_helpers import long_plan_revision_pair

    previous, current = long_plan_revision_pair()
    fresh_payload = json.loads(structured_v1_plan_state().split("\n<!--", 1)[0])
    fresh_payload["plan_steps"] = previous.splitlines()
    fresh = (
        json.dumps(fresh_payload)
        + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- Anthropic Claude"
    )
    base = AuthenticatedPlanState.from_plan(
        validate_structured_plan_state(fresh), round_number=1
    )
    patch_payload = {
        "schema_version": 1,
        "kind": "plan_revision_patch",
        "semantic_patch_contract_version": 1,
        "state": "blocking",
        "summary": "Close gap 1.",
        "prior_plan_item_dispositions": [{"item_id": "item-1", "disposition": "resolved"}],
        "base_round_number": 1,
        "base_state_identity": base.state_identity,
        "operations": [
            {"op": "replace", "field": "plan_steps", "value": current.splitlines()}
        ],
    }
    revision = (
        json.dumps(patch_payload) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- Anthropic Claude"
    )
    reviews = [
        structured_plan_review(
            state="blocking", summary=f"Gap {n} remains.",
            blocking_plan_issues=[f"Close gap {n}."],
            prior_plan_item_dispositions=(
                [{"item_id": "item-1", "disposition": "resolved"}] if n > 1 else None
            ),
        )
        for n in (1, 2)
    ]
    return [fresh, revision], reviews


def _m1516_baseline_lines(messages):
    return [m for m in messages if "Codex provenance baseline:" in m]


def _m1516_primary_records(runner):
    """The primary's plan reviewer records, hydrating large-plan sidecars."""
    from coding_review_agent_loop.round_state import _extract_round_metadata_records

    records = _extract_round_metadata_records(
        [SimpleNamespace(body=comment["body"]) for comment in runner.issue_comments],
        flow="plan",
    )
    return [
        record.metadata for record in records
        if record.metadata.role == "reviewer" and record.metadata.agent == "Codex"
    ]


def test_resumed_round_renders_and_records_the_same_baseline_form(tmp_path):
    """`resume-same-form`: prompt, log line and record agree, fresh or resumed."""
    claude, codex = _m1516_long_plan_outputs()
    live, live_messages = _m1505_run(
        tmp_path / "live", claude=claude, codex=codex, max_rounds=2
    )
    live_reviews = _m1251_prompts(live, "codex")
    assert len(live_reviews) == 2
    assert "this is your first plan review of this issue" in live_reviews[0]
    assert "+++ current plan (compact: changed sentences only)" in live_reviews[1]
    assert "the comparison baseline is unavailable" not in live_reviews[1]
    live_records = _m1516_primary_records(live)
    assert [record.provenance_baseline_form for record in live_records] == [
        "first-review", "compact-diff",
    ]
    compact_chars = live_records[1].provenance_baseline_chars
    assert compact_chars > 0
    live_lines = _m1516_baseline_lines(live_messages)
    assert len(live_lines) == 2
    assert "form=first-review chars=0" in live_lines[0]
    assert f"form=compact-diff chars={compact_chars} " in live_lines[1]
    assert "from_round=1" in live_lines[1]

    # The first process dies after the planner revision, before round 2's review.
    first, _messages = _m1505_run(
        tmp_path / "resumed", claude=claude, codex=codex[:1], max_rounds=2
    )
    assert len(_m1516_primary_records(first)) == 1
    rerun = _FakeRunner(issue_comments=list(first.issue_comments), codex_outputs=codex[1:])
    config = _staged_plan_config(tmp_path / "resumed", max_rounds=2)
    with patch_object_in((plan_first_loop_module, plan_execution), "log", wraps=plan_first_loop_module.log) as logged:
        with pytest.raises(AgentLoopError):
            run_issue_loop(rerun, issue_number=56, config=config, plan_first=True)
    rerun_messages = [str(call.args[-1]) for call in logged.call_args_list]
    resumed_reviews = _m1251_prompts(rerun, "codex")
    assert len(resumed_reviews) == 1
    baseline_block = live_reviews[1].split("Finding provenance baseline", 1)[1].split(
        "----- END BASELINE DIFF -----", 1
    )[0]
    assert "REVISED" in baseline_block
    assert baseline_block in resumed_reviews[0]
    resumed_record = _m1516_primary_records(rerun)[-1]
    assert (resumed_record.provenance_baseline_form, resumed_record.provenance_baseline_chars) == (
        "compact-diff", compact_chars,
    )
    resumed_lines = _m1516_baseline_lines(rerun_messages)
    assert resumed_lines == [live_lines[1]]


def _closed_rereview_history(tmp_path, *, opened=True, secondary_state="approved"):
    """Generation-1 closed history with a contradictory last scheduling key."""
    comments, canonical = _staged_plan_history(
        tmp_path, reviewer_records=[("Codex", "approved", ()), ("Gemini", secondary_state, ())],
        reconciliation_record=True,
    )
    from coding_review_agent_loop.round_state import _extract_round_metadata_records
    records = _extract_round_metadata_records(
        [SimpleNamespace(body=c["body"]) for c in comments], flow="plan"
    )
    checkpoint = records[1].metadata
    key = {**checkpoint.plan_candidate_key, "surfaced_requirement_id_digest": "old-requirements"}
    comments[3]["body"] = _attach_round_metadata(
        "Old secondary review", replace(records[3].metadata, plan_candidate_key=key)
    )
    primary = replace(records[2].metadata, plan_candidate_key=key)
    comments[2]["body"] = _attach_round_metadata("Old primary approval", primary)
    if opened:
        opening = replace(
            checkpoint, plan_candidate_key=key, scheduler_phase="secondary-audit",
            scheduler_approved_reviewers=("Codex",),
            scheduler_selected_reviewers=("Gemini",),
            scheduler_paused_reviewers=(("Codex", "carried approval"),),
        )
        comments.insert(3, {"author": {"login": "bot"}, "createdAt": "2026-01-01T00:00:02Z",
                            "body": _attach_round_metadata("Qualified opening", opening)})
    # A used contradictory checkpoint precedes the secondary, so it remains
    # historical scheduling evidence rather than an idle post-settlement stray.
    contradictory = replace(checkpoint, plan_candidate_key={**key, "aggregate_plan_identity": "old"})
    comments.insert(-2, {"author": {"login": "bot"}, "createdAt": "2026-01-01T00:00:03Z",
                         "body": _attach_round_metadata("Contradictory key", contradictory)})
    return comments, canonical, checkpoint


@pytest.mark.parametrize("stray_source", [None, "automatic", "operator"])
@pytest.mark.parametrize("ledger_differs", [False, True])
def test_closed_key_rereview_rolls_over_before_publication(tmp_path, stray_source, ledger_differs):
    comments, canonical, checkpoint = _closed_rereview_history(tmp_path)
    if stray_source:
        item = UnresolvedReviewItem(item_id="item-17", reviewer="Codex", source_round=1,
                                    text="Not the settled ledger", status="blocking")
        comments.append({"author": {"login": "bot"}, "createdAt": "2026-01-01T00:02:00Z",
                         "body": _attach_round_metadata("Idle checkpoint", replace(
                             checkpoint, scheduler_force_full=True,
                             scheduler_force_full_source=stray_source,
                             prior_items=(item,) if ledger_differs else (),
                         ))})
    runner = _FakeRunner(issue_comments=comments,
                         codex_outputs=[structured_plan_review(state="approved")],
                         gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")])
    before = len(_plan_round_records(runner))
    assert run_issue_loop(runner, issue_number=56,
                          config=_staged_plan_config(tmp_path, max_rounds=2), plan_first=True) == 0
    fresh = _plan_round_records(runner)[before:]
    assert {record.round_number for record in fresh} == {2}
    assert {record.agent for record in fresh if record.role == "reviewer"} == {"Codex", "Gemini"}
    decision = next(record for record in fresh if record.phase == "scheduler-prelaunch")
    assert decision.scheduler_force_full and decision.scheduler_force_full_source == "automatic"
    assert decision.scheduler_selected_reviewers == ("Codex", "Gemini")
    assert not any(record.role == "coder" for record in fresh)
    assert all(record.subject == _plan_subject(canonical) for record in fresh)
    assert not any(record.prior_items for record in fresh)
    assert not any(command[0] == "claude" for command, _ in runner.commands)


@pytest.mark.parametrize("blocking", [False, True])
@pytest.mark.parametrize("idle_operator", [None, "plain", "first-amendment-use"])
def test_unopened_closed_key_rereview_stays_primary_only_without_latch(tmp_path, blocking, idle_operator):
    comments, canonical, checkpoint = _closed_rereview_history(
        tmp_path, opened=False, secondary_state="blocking" if blocking else "approved"
    )
    runner = _FakeRunner(issue_comments=comments,
                         codex_outputs=[structured_plan_review(state="approved")],
                         gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")])
    digest = None
    if idle_operator == "first-amendment-use":
        from coding_review_agent_loop.board_amendment import collect_reviewer_board_amendments
        from issue_loop_test_helpers import _m943_post_amendment
        contract = panel_evidence.make_plan_contract(
            ("Codex", "Gemini", "Antigravity"), "primary-then-panel", "Codex"
        )
        for comment in runner.issue_comments:
            match = re.search(r"<!-- AGENT_LOOP_META: (\S+) -->", comment["body"])
            metadata = _decode_round_metadata(match.group(1))
            if metadata.scheduler_contract is not None:
                comment["body"] = _attach_round_metadata("Historical scheduling", replace(
                    metadata, scheduler_contract=contract.as_dict(),
                    scheduler_paused_reviewers=metadata.scheduler_paused_reviewers + (("Antigravity", "paused"),),
                ))
        _m943_post_amendment(runner, effective_from_round=1)
        digest = collect_reviewer_board_amendments(
            [SimpleNamespace(body=c["body"], author_login=c["author"]["login"])
             for c in runner.issue_comments], flow="plan", issue_number=56,
        )[0].digest
    if idle_operator:
        runner.issue_comments.append({"author": {"login": "bot"}, "createdAt": "2026-06-01T00:02:00Z",
                         "body": _attach_round_metadata("Idle operator checkpoint", replace(
                             checkpoint, scheduler_force_full=True, scheduler_force_full_source="operator",
                             reviewer_board_amendment_digest=digest))})
    before = len(_plan_round_records(runner))
    config = _staged_plan_config(tmp_path, max_rounds=3)
    if blocking:
        with pytest.raises(plan_first_loop_module.PlanPrePanelSafetyError):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    else:
        assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    fresh = _plan_round_records(runner)[before:]
    checkpoint = next(record for record in fresh if record.phase == "scheduler-prelaunch")
    assert checkpoint.round_number == 2
    assert checkpoint.reviewer_board_amendment_digest == digest
    assert checkpoint.scheduler_selected_reviewers == ("Codex",)
    assert not checkpoint.scheduler_force_full
    assert checkpoint.scheduler_force_full_source is None
    assert all(record.round_number > 1 for record in fresh)
    assert all(record.subject == _plan_subject(canonical) for record in fresh)
    assert not any(record.role == "coder" for record in fresh)
    assert not any(record.agent == "Gemini" for record in fresh if record.round_number == 2)
    if not blocking:
        assert any(record.agent == "Gemini" and record.round_number == 3 for record in fresh)


def test_closed_operator_rollover_respects_round_bound(tmp_path):
    finding = UnresolvedReviewItem(item_id="item-1", reviewer="Gemini", source_round=1,
                                   text="Superseded", status="blocking")
    comments, _ = _staged_plan_history(tmp_path, reconciliation_record=True,
                                      reviewer_records=[("Gemini", "blocking", (finding,))])
    runner = _FakeRunner(issue_comments=comments)
    before = len(runner.issue_comments)
    with pytest.raises(AgentLoopError, match="beyond --max-rounds"):
        run_issue_loop(runner, issue_number=56, config=_staged_plan_config(
            tmp_path, max_rounds=1, plan_review_force_full=True), plan_first=True)
    fresh = runner.issue_comments[before:]
    assert not any("Plan review scheduling audit." in comment["body"] for comment in fresh)
    assert not any(command[0] in {"claude", "codex", "gemini"} for command, _ in runner.commands)


@pytest.mark.parametrize("boundary", ["plan-phase-advance", "scheduler-prelaunch"])
@pytest.mark.parametrize("amended", [False, True])
@pytest.mark.parametrize("idle_checkpoint", [False, True])
def test_closed_rereview_restart_uses_next_round_and_activation_boundary(tmp_path, boundary, amended, idle_checkpoint):
    from coding_review_agent_loop.plan_board_state import plan_resume_round
    from coding_review_agent_loop.github import get_issue_context
    from issue_loop_test_helpers import _m943_post_amendment

    comments, canonical, historical_checkpoint = _closed_rereview_history(tmp_path)
    if idle_checkpoint:
        comments.append({"author": {"login": "bot"}, "createdAt": "2026-01-01T00:02:00Z",
                         "body": _attach_round_metadata("Idle historical checkpoint", historical_checkpoint)})
    runner = _FakeRunner(issue_comments=comments,
                         codex_outputs=[structured_plan_review(state="approved")],
                         gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")])
    config = _staged_plan_config(tmp_path, max_rounds=2)
    if amended:
        contract = panel_evidence.make_plan_contract(
            ("Codex", "Gemini", "Antigravity"), "primary-then-panel", "Codex"
        )
        for comment in runner.issue_comments:
            match = re.search(r"<!-- AGENT_LOOP_META: (\S+) -->", comment["body"])
            metadata = _decode_round_metadata(match.group(1))
            if metadata.scheduler_contract is not None:
                comment["body"] = _attach_round_metadata("Historical scheduling", replace(
                    metadata, scheduler_contract=contract.as_dict(),
                    scheduler_paused_reviewers=metadata.scheduler_paused_reviewers + (("Antigravity", "paused"),),
                ))
        _m943_post_amendment(runner, effective_from_round=1)

    real_post = plan_first_loop_module.post_issue_comment

    def interrupt(*args, **kwargs):
        result = real_post(*args, **kwargs)
        match = re.search(r"<!-- AGENT_LOOP_META: (\S+) -->", kwargs["body"])
        if match:
            metadata = _decode_round_metadata(match.group(1))
            if metadata.phase == boundary and metadata.round_number == 2:
                raise KeyboardInterrupt
        return result

    with patch.object(plan_first_loop_module, "post_issue_comment", side_effect=interrupt):
        with pytest.raises(KeyboardInterrupt):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    records = _plan_round_records(runner)
    advance = next(record for record in records if record.phase == "plan-phase-advance")
    assert advance.round_number == 2
    assert advance.scheduler_contract is None
    assert advance.reviewer_board_amendment_digest is None
    context = get_issue_context(runner, config=config, issue_number=56)
    assert plan_resume_round(context.comments, config) == 2
    before = len(records)
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    fresh = _plan_round_records(runner)[before:]
    assert {record.round_number for record in fresh} == {2}
    assert all(record.subject == _plan_subject(canonical) for record in fresh)
    assert not any(record.role == "coder" for record in fresh)
    assert not any(command[0] == "claude" for command, _ in runner.commands)
    checkpoint = next(record for record in _plan_round_records(runner)
                      if record.round_number == 2 and record.phase == "scheduler-prelaunch")
    assert checkpoint.scheduler_force_full
    assert checkpoint.scheduler_force_full_source == "automatic"
    assert bool(checkpoint.reviewer_board_amendment_digest) == amended
    if amended:
        assert checkpoint.scheduler_contract["required_reviewers"] == ["Codex", "Gemini"]


def _effective_link_history(comments, config):
    """Place the supported historical round under an already carried link."""
    from coding_review_agent_loop.board_change import (
        PLAN_SURFACE, board_change_link_payload, board_change_link_digest,
        render_board_change_link, plan_identity_from_config,
    )
    board = plan_identity_from_config(config)
    root = replace(board, primary="Gemini")
    payload = board_change_link_payload(
        pr_number=56, surface=PLAN_SURFACE, root=root, predecessor=root.digest,
        old_board=root, new_board=board, old_seat_binding=root.seat_binding(),
        binding_init={}, anchor_round=1, advance=False,
    )
    rewritten = [{"author": {"login": "agent-loop"}, "_rest_author_id": 4242,
                  "createdAt": "2026-01-01T00:00:00Z",
                  "body": str(render_board_change_link(payload, surface=PLAN_SURFACE))}]
    for comment in comments:
        match = re.search(r"<!-- AGENT_LOOP_META: (\S+) -->", comment["body"])
        meta = _decode_round_metadata(match.group(1))
        rewritten.append({**comment, "body": _attach_round_metadata("Historical work", replace(
            meta, plan_board_root=root.payload(), plan_board_identity=board.payload(),
            plan_board_binding_init={}, seat_binding=board.seat_binding(),
            reviewer_board_change_digest=board_change_link_digest(payload),
        ))})
    return rewritten


@pytest.mark.parametrize("operator", [False, True])
@pytest.mark.parametrize("blocking", [False, True])
@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("restart", [False, True])
def test_closed_history_preserves_reviewer_backed_post_reconciliation_opening(
    tmp_path, monkeypatch, operator, blocking, linked, restart,
):
    comments, canonical, _ = _closed_rereview_history(tmp_path)
    # Move the used opening and its secondary after reconciliation, as older
    # tool versions sometimes did; reconciliation still owns the settled ledger.
    opening = comments.pop(3)
    secondary = comments.pop(-2)
    match = re.search(r"<!-- AGENT_LOOP_META: (\S+) -->", opening["body"])
    metadata = _decode_round_metadata(match.group(1))
    if operator:
        metadata = replace(metadata, scheduler_force_full=True, scheduler_force_full_source="operator")
    opening["body"] = _attach_round_metadata("Used historical opening", metadata)
    match = re.search(r"<!-- AGENT_LOOP_META: (\S+) -->", secondary["body"])
    review = _decode_round_metadata(match.group(1))
    finding = UnresolvedReviewItem(item_id="item-9", reviewer="Gemini", source_round=1,
                                   text="Qualified finding", status="blocking")
    secondary["body"] = _attach_round_metadata("Qualified secondary", replace(
        review, state="blocking" if blocking else "approved", new_items=(finding,) if blocking else (),
    ))
    comments.extend([opening, secondary])
    config = _staged_plan_config(tmp_path, max_rounds=2)
    requirement_dispositions = []
    if linked:
        from test_board_change import _patch_requirements, _signed_requirement
        from coding_review_agent_loop.plan_verification import classify_plan_approval
        comments = _effective_link_history(comments, config)
        requirement = _signed_requirement()
        _patch_requirements(monkeypatch, [requirement])
        requirement_dispositions = [{"requirement_id": requirement.requirement_id,
            "disposition": "addressed", "evidence": "The public API stays unchanged."}]
        assert classify_plan_approval(
            [SimpleNamespace(body=c["body"], author_id=c.get("_rest_author_id")) for c in comments],
            config=config, issue_number=56, human_requirements=(requirement,),
            trusted_actor=("agent-loop", 4242),
        ).state != "approved"
    resolved = [{"item_id": "item-9", "disposition": "resolved"}] if blocking else []
    runner = _FakeRunner(issue_comments=comments,
                         authenticated_actor=("agent-loop", 4242), serve_rest_issue_comments=True,
                         codex_outputs=[structured_plan_review(state="approved", prior_plan_item_dispositions=resolved,
                             human_requirements_resolved=linked,
                             human_requirement_dispositions=requirement_dispositions)],
                         gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini",
                             prior_plan_item_dispositions=resolved, human_requirements_resolved=linked,
                             human_requirement_dispositions=requirement_dispositions)])
    before = len(_plan_round_records(runner))
    original_comments = list(runner.issue_comments)
    if restart:
        real_post = plan_first_loop_module.post_issue_comment

        def interrupt(*args, **kwargs):
            result = real_post(*args, **kwargs)
            if kwargs["body"].startswith("Closed planning round 1;"):
                raise KeyboardInterrupt
            return result

        with patch.object(plan_first_loop_module, "post_issue_comment", side_effect=interrupt):
            with pytest.raises(KeyboardInterrupt):
                run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
        assert not any(cmd[0] in {"claude", "codex", "gemini"} for cmd, _ in runner.commands)
    if linked:
        # Fresh reviews cannot attest for a canonical coder plan that predates
        # the new requirement. Preserve that existing approval safety gate.
        with pytest.raises(AgentLoopError, match="still reported blocking plan issues"):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
        assert not any("plan approved" in c["body"].lower() for c in runner.issue_comments[len(original_comments):])
    else:
        assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    assert runner.issue_comments[:len(original_comments)] == original_comments
    fresh = _plan_round_records(runner)[before:]
    assert {record.round_number for record in fresh} == {2}
    assert sum(record.phase == "plan-phase-advance" for record in fresh) == 1
    assert {record.agent for record in fresh if record.role == "reviewer"} == {"Codex", "Gemini"}
    assert not any(cmd[0] == "claude" for cmd, _ in runner.commands)
    if blocking:
        assert "Qualified finding" in _m1251_prompts(runner, "codex")[0]
    advance = next(record for record in fresh if record.phase == "plan-phase-advance")
    assert advance.plan_board_root is None
    assert advance.scheduler_metadata_status == "absent"
    assert [item.item_id for item in advance.prior_items] == (["item-9"] if blocking else [])
    assert not any(record.role == "coder" for record in fresh)
    assert all(record.subject == _plan_subject(canonical) for record in fresh)
    if linked:
        from coding_review_agent_loop.board_change import PLAN_BOARD_CHANGE_LINK_HEADING
        assert sum(c["body"].startswith(PLAN_BOARD_CHANGE_LINK_HEADING) for c in runner.issue_comments) == 1
        assert classify_plan_approval(
            [SimpleNamespace(body=c["body"], author_id=c.get("_rest_author_id")) for c in runner.issue_comments],
            config=config, issue_number=56, human_requirements=(requirement,),
            trusted_actor=("agent-loop", 4242),
        ).state != "approved"


@pytest.mark.parametrize("staged", [False, True])
def test_legacy_closed_plan_with_stale_bindings_rolls_over(tmp_path, staged):
    comments, canonical, _ = _closed_rereview_history(tmp_path, opened=False)
    rewritten = []
    for comment in comments:
        match = re.search(r"<!-- AGENT_LOOP_META: (\S+) -->", comment["body"])
        metadata = _decode_round_metadata(match.group(1))
        if not staged and metadata.phase == "scheduler-prelaunch":
            continue
        if metadata.phase == "reconciliation":
            comment["body"] = _attach_round_metadata("Legacy authoritative summary", replace(metadata, phase="authoritative"))
        rewritten.append(comment)
    runner = _FakeRunner(issue_comments=rewritten,
                         codex_outputs=[structured_plan_review(state="approved")],
                         gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")])
    config = (_staged_plan_config(tmp_path, max_rounds=3) if staged else
              make_config(tmp_path, reviewer=("codex", "gemini"), max_rounds=2))
    before = len(_plan_round_records(runner))
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    fresh = _plan_round_records(runner)[before:]
    assert all(record.round_number > 1 for record in fresh)
    assert all(record.subject == _plan_subject(canonical) for record in fresh)
    assert not any(record.role == "coder" for record in fresh)


def test_completed_plan_shortcut_ignores_force_flag(tmp_path):
    runner = _FakeRunner(claude_outputs=[structured_v1_plan_state()],
                         codex_outputs=[structured_plan_review(state="approved")],
                         gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")])
    config = _staged_plan_config(tmp_path, max_rounds=2)
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    calls = [command for command, _ in runner.commands if command[0] in {"claude", "codex", "gemini"}]
    assert run_issue_loop(runner, issue_number=56, config=replace(config, plan_review_force_full=True),
                          plan_first=True) == 0
    assert calls == [command for command, _ in runner.commands if command[0] in {"claude", "codex", "gemini"}]


def _pending_amendment_rereview(tmp_path):
    from issue_loop_test_helpers import _m943_post_amendment

    comments, canonical, _ = _closed_rereview_history(tmp_path)
    runner = _FakeRunner(issue_comments=comments,
                         codex_outputs=[structured_plan_review(state="approved")],
                         gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")])
    contract = panel_evidence.make_plan_contract(
        ("Codex", "Gemini", "Antigravity"), "primary-then-panel", "Codex"
    )
    for comment in runner.issue_comments:
        match = re.search(r"<!-- AGENT_LOOP_META: (\S+) -->", comment["body"])
        metadata = _decode_round_metadata(match.group(1))
        if metadata.scheduler_contract is not None:
            comment["body"] = _attach_round_metadata("Historical scheduling", replace(
                metadata, scheduler_contract=contract.as_dict(),
                scheduler_paused_reviewers=metadata.scheduler_paused_reviewers + (("Antigravity", "paused"),),
            ))
    _m943_post_amendment(runner, effective_from_round=1)
    return runner, canonical, _staged_plan_config(tmp_path, max_rounds=2)


def test_closed_amendment_rollover_schedules_same_run_without_clearing_contradiction(tmp_path):
    runner, canonical, config = _pending_amendment_rereview(tmp_path)
    before = len(_plan_round_records(runner))
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    records = _plan_round_records(runner)[before:]
    advance, checkpoint = records[:2]
    assert advance.phase == "plan-phase-advance" and advance.round_number == 2
    assert advance.scheduler_contract is None and advance.reviewer_board_amendment_digest is None
    assert checkpoint.phase == "scheduler-prelaunch" and checkpoint.round_number == 2
    assert checkpoint.scheduler_selected_reviewers == ("Codex", "Gemini")
    assert checkpoint.scheduler_force_full_source == "automatic"
    assert checkpoint.reviewer_board_amendment_digest
    assert all(record.subject == _plan_subject(canonical) for record in records)
    assert not any(record.role == "coder" for record in records)


@pytest.mark.parametrize("defect", ["absent", "wrong-subject", "wrong-phase", "skipped", "intervening-review", "intervening-scheduler"])
def test_invalid_amendment_rollover_boundary_refused_in_preflight_and_startup(tmp_path, defect):
    from coding_review_agent_loop.github import get_issue_context
    from coding_review_agent_loop.plan_board_state import (
        resolve_plan_board_state, plan_drift_error, plan_resume_round,
    )

    runner, canonical, config = _pending_amendment_rereview(tmp_path)
    for comment in list(runner.issue_comments):
        match = re.search(r"<!-- AGENT_LOOP_META: (\S+) -->", comment["body"])
        if not match:
            continue
        metadata = _decode_round_metadata(match.group(1))
        if metadata.phase == "reconciliation":
            if defect == "absent":
                runner.issue_comments.remove(comment)
            elif defect == "wrong-subject":
                comment["body"] = _attach_round_metadata("Wrong predecessor", replace(metadata, subject="other"))
            elif defect == "wrong-phase":
                comment["body"] = _attach_round_metadata("Not settled", replace(metadata, phase="plan-phase-advance"))
    advance = PostedRoundMetadata(
        flow="plan", role="summary", agent="Orchestrator", subject=_plan_subject(canonical),
        round_number=3 if defect == "skipped" else 2, phase="plan-phase-advance",
    )
    if defect.startswith("intervening"):
        runner.issue_comments.append({"author": {"login": "bot"}, "createdAt": "2026-01-01T00:03:00Z",
                                      "body": _attach_round_metadata("Intervening work", replace(
                                          advance, role="reviewer" if defect.endswith("review") else "summary",
                                          agent="Codex", state="approved",
                                          phase="publication" if defect.endswith("review") else "scheduler-prelaunch"))})
    runner.issue_comments.append({"author": {"login": "bot"}, "createdAt": "2026-01-01T00:04:00Z",
                                  "body": _attach_round_metadata("Reviewer-only advance", advance)})
    context = get_issue_context(runner, config=config, issue_number=56)
    before = len(runner.issue_comments)
    with pytest.raises(AgentLoopError, match="Replace the record with one effective from round"):
        resolve_plan_board_state(
            runner, config=config, issue_number=56, comments=context.comments,
            admitted=(context.comments, None), drift_error=plan_drift_error(56),
            resume_round=lambda effective, _lineage: plan_resume_round(context.comments, effective),
        )
    with pytest.raises(AgentLoopError, match="Replace the record with one effective from round"):
        plan_first_loop_module._run_plan_first_loop(
            runner, issue_number=56, config=config, memory=None, issue_context=context,
            usage_context=validated_agent_module._new_usage_context(config),
        )
    assert len(runner.issue_comments) == before
    assert not any(command[0] in {"claude", "codex", "gemini"} for command, _ in runner.commands)


@pytest.mark.parametrize("gate", ["growth", "narrow-staged"])
def test_resumed_primary_approval_skips_panel_for_required_revision(tmp_path, gate):
    from issue_loop_test_helpers import _m1268_staged_raw

    initial = _FakeRunner(
        claude_outputs=[_m1268_staged_raw() if gate == "narrow-staged" else structured_v1_plan_state()],
        codex_outputs=[structured_plan_review(state="approved")],
    )
    config = _staged_plan_config(tmp_path, max_rounds=1, plan_execution_mode="decompose-only")
    with pytest.raises(AgentLoopError, match="phase advance was still pending"):
        run_issue_loop(initial, issue_number=56, config=config, plan_first=True)
    resumed = _FakeRunner(issue_comments=list(initial.issue_comments))
    before = len(_plan_round_records(resumed))
    config = replace(config, max_rounds=3, plan_execution_mode="plan-only",
                     plan_narrow_staged=gate == "narrow-staged",
                     **({"plan_growth_max_chars": 1000} if gate == "growth" else {}))
    prompts = []

    def revision_boundary(*args, **kwargs):
        assert kwargs["agent"] == config.coder
        prompts.append(kwargs["prompt"])
        raise KeyboardInterrupt

    with patch.object(plan_first_loop_module, "_run_validated_agent", side_effect=revision_boundary):
        with pytest.raises(KeyboardInterrupt):
            run_issue_loop(resumed, issue_number=56, config=config, plan_first=True)
    assert len(prompts) == 1
    assert ("Orchestrator plan-growth notice" if gate == "growth" else "Operator directive (orchestrator") in prompts[0]
    fresh = _plan_round_records(resumed)[before:]
    assert not any(record.role == "reviewer" or record.phase == "scheduler-prelaunch" for record in fresh)
    assert not any(record.phase == "plan-phase-advance" for record in fresh)


@pytest.mark.parametrize("source", [None, "automatic", "operator"])
@pytest.mark.parametrize("ledger_differs", [False, True])
@pytest.mark.parametrize("restart", [None, "plan-phase-advance", "scheduler-prelaunch"])
def test_idle_only_contradiction_requires_fresh_closed_round_review(
    tmp_path, source, ledger_differs, restart
):
    """Idle identity evidence invalidates exact approvals without gaining authority."""
    runner = _FakeRunner(
        claude_outputs=[structured_v1_plan_state()],
        codex_outputs=[structured_plan_review(state="approved")],
        gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")],
    )
    config = _staged_plan_config(tmp_path, max_rounds=3)
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    records = _plan_round_records(runner)
    checkpoint = next(r for r in reversed(records) if r.phase == "scheduler-prelaunch")
    canonical = next(r.canonical_plan for r in records if r.role == "coder")
    closed_round = checkpoint.round_number
    assert closed_round == 2
    # Serial staged approvals need not publish a reconciliation themselves.
    runner.issue_comments.append({"author": {"login": "bot"},
        "createdAt": f"2026-05-23T00:00:{len(runner.issue_comments):02d}Z",
        "body": _attach_round_metadata("Settled planning round", PostedRoundMetadata(
            flow="plan", role="summary", agent="Orchestrator", round_number=closed_round,
            subject=_plan_subject(canonical), phase="reconciliation"))})
    item = UnresolvedReviewItem(item_id="item-17", reviewer="Codex", source_round=closed_round,
                                text="Idle ledger has no authority", status="blocking")
    idle = replace(
        checkpoint,
        plan_candidate_key={**checkpoint.plan_candidate_key, "aggregate_plan_identity": "old"},
        scheduler_force_full=source is not None, scheduler_force_full_source=source,
        prior_items=(item,) if ledger_differs else (),
    )
    for metadata in (idle, replace(idle, plan_candidate_key=checkpoint.plan_candidate_key)):
        # Even a later idle matching key must not erase the negative evidence.
        runner.issue_comments.append({"author": {"login": "bot"},
            "createdAt": f"2026-05-23T00:00:{len(runner.issue_comments):02d}Z",
            "body": _attach_round_metadata("Idle historical checkpoint", metadata)})
    before = len(_plan_round_records(runner))
    calls_before = len(runner.commands)
    runner.codex_outputs.append(structured_plan_review(state="approved"))
    runner.gemini_outputs.append(structured_plan_review(state="approved", reviewer="Google Gemini"))
    real_post = plan_first_loop_module.post_issue_comment

    def interrupt(*args, **kwargs):
        result = real_post(*args, **kwargs)
        match = re.search(r"<!-- AGENT_LOOP_META: (\S+) -->", kwargs["body"])
        if match:
            metadata = _decode_round_metadata(match.group(1))
            if metadata.round_number == closed_round + 1 and metadata.phase == restart:
                raise KeyboardInterrupt
        return result

    if restart:
        with patch.object(plan_first_loop_module, "post_issue_comment", side_effect=interrupt):
            with pytest.raises(KeyboardInterrupt):
                run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    fresh = _plan_round_records(runner)[before:]
    assert {r.round_number for r in fresh} == {closed_round + 1}
    assert {r.agent for r in fresh if r.role == "reviewer"} == {"Codex", "Gemini"}
    decision = next(r for r in fresh if r.phase == "scheduler-prelaunch")
    assert decision.scheduler_selected_reviewers == ("Codex", "Gemini")
    assert decision.scheduler_force_full_source == "automatic"
    assert not any(r.prior_items or r.role == "coder" for r in fresh)
    assert all(r.subject == _plan_subject(canonical) for r in fresh)
    assert sorted(command[0] for command, _ in runner.commands[calls_before:]
                  if command[0] in {"claude", "codex", "gemini"}) == ["codex", "gemini"]
    # The real current-key N+1 prelaunch clears degradation and permits completion.
    calls_after = len(runner.commands)
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    assert not any(command[0] in {"claude", "codex", "gemini"}
                   for command, _ in runner.commands[calls_after:])


@pytest.mark.parametrize("opened,boundary", [
    (False, "scheduler-prelaunch"), (False, "first-review"),
    (True, "scheduler-prelaunch"), (True, "first-review"), (True, "all-reviews"),
])
def test_recovery_prelaunch_retires_only_older_round_approvals(tmp_path, opened, boundary):
    """Recovery retires invalid old approvals but keeps fresh same-round reuse."""
    from coding_review_agent_loop.plan_verification import classify_plan_approval

    if opened:
        comments, canonical, checkpoint = _closed_rereview_history(tmp_path)
    else:
        comments, canonical = _staged_plan_history(
            tmp_path, reviewer_records=[("Codex", "approved", ())], reconciliation_record=True
        )
        records = plan_first_loop_module._extract_round_metadata_records(
            [SimpleNamespace(body=c["body"]) for c in comments], flow="plan"
        )
        checkpoint = records[1].metadata
        comments[2]["body"] = _attach_round_metadata("Exact primary approval", replace(
            records[2].metadata, plan_candidate_key=checkpoint.plan_candidate_key))
        comments.append({"author": {"login": "bot"}, "createdAt": "2026-01-01T00:02:00Z",
            "body": _attach_round_metadata("Idle contradictory checkpoint", replace(
                checkpoint, plan_candidate_key={**checkpoint.plan_candidate_key,
                                                "aggregate_plan_identity": "old"}))})
    runner = _FakeRunner(issue_comments=comments,
        codex_outputs=[structured_plan_review(state="approved")],
        gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")])
    config = _staged_plan_config(tmp_path, max_rounds=3, review_parallel=True)
    before = len(_plan_round_records(runner))
    real_post = plan_first_loop_module.post_issue_comment
    published = 0

    def interrupt(*args, **kwargs):
        nonlocal published
        result = real_post(*args, **kwargs)
        match = re.search(r"<!-- AGENT_LOOP_META: (\S+) -->", kwargs["body"])
        if match:
            metadata = _decode_round_metadata(match.group(1))
            if metadata.round_number == 2:
                published += metadata.role == "reviewer"
                if (metadata.phase == boundary
                    or (boundary == "first-review" and published == 1)
                    or (boundary == "all-reviews" and published == 2)):
                    raise KeyboardInterrupt
        return result

    with patch.object(plan_first_loop_module, "post_issue_comment", side_effect=interrupt):
        with pytest.raises(KeyboardInterrupt):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    fresh = _plan_round_records(runner)[before:]
    decisions = [r for r in fresh if r.phase == "scheduler-prelaunch"]
    assert decisions[0].scheduler_force_full is opened
    assert decisions[0].scheduler_selected_reviewers == (("Codex", "Gemini") if opened else ("Codex",))
    reviews = [r for r in fresh if r.role == "reviewer"]
    assert sorted((r.agent, r.round_number) for r in reviews) == [
        ("Codex", 2), ("Gemini", 3 if not opened and boundary == "scheduler-prelaunch" else 2)
    ]
    if not opened:
        assert reviews[0].agent == "Codex"
    assert all(r.round_number > 1 and r.subject == _plan_subject(canonical) for r in fresh)
    assert not any(r.role == "coder" for r in fresh)
    assert sorted(command[0] for command, _ in runner.commands
                  if command[0] in {"claude", "codex", "gemini"}) == ["codex", "gemini"]
    comments = [SimpleNamespace(body=c["body"]) for c in runner.issue_comments]
    plan_text, plan_round = pr_loop_support._resume_plan_round(
        comments, configured_reviewers=panel_evidence.reviewers(config))
    panel_evidence._require_complete_canonical_plan_approval(
        comments, config=config, plan_text=plan_text, plan_round=plan_round,
        human_requirements=(), error_message="recovery approvals were lost")
    classification = classify_plan_approval(comments, config=config, issue_number=56)
    assert classification.approved, classification
    calls_before = len(runner.commands)
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    assert not any(command[0] in {"claude", "codex", "gemini"}
                   for command, _ in runner.commands[calls_before:])


def _approved_closed_history(tmp_path, *, future=False):
    """Real generation-1 approval across primary/panel rounds, then settlement."""
    runner = _FakeRunner(
        claude_outputs=[structured_v1_plan_state()],
        codex_outputs=[structured_plan_review(state="approved")],
        gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini",
                                              future_followups=["Retain predecessor follow-up."] if future else [])],
    )
    config = _staged_plan_config(tmp_path, max_rounds=2)
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    records = _plan_round_records(runner)
    checkpoint = next(r for r in reversed(records) if r.phase == "scheduler-prelaunch")
    new_items = tuple(item for r in records if r.round_number == 2 for item in r.new_items)
    runner.issue_comments.append({"author": {"login": "bot"}, "createdAt": "2026-01-01T01:00:00Z",
                                 "body": _attach_round_metadata("Settled", PostedRoundMetadata(
                                     flow="plan", role="summary", agent="Orchestrator",
                                     round_number=checkpoint.round_number, subject=checkpoint.subject,
                                     phase="reconciliation", new_items=new_items,
                                     plan_board_root=checkpoint.plan_board_root,
                                     plan_board_identity=checkpoint.plan_board_identity,
                                     reviewer_board_change_digest=checkpoint.reviewer_board_change_digest))})
    return runner, config, checkpoint


@pytest.mark.parametrize("neutral", [False, True])
@pytest.mark.parametrize("mode", ["plan-only", "auto"])
def test_approved_reconciled_resume_reaches_execution_without_scheduling(tmp_path, neutral, mode):
    runner, config, checkpoint = _approved_closed_history(tmp_path, future=True)
    if neutral:
        runner.issue_comments.append({"author": {"login": "bot"}, "createdAt": "2026-01-01T01:00:01Z",
                                     "body": _attach_round_metadata("Unused advance", PostedRoundMetadata(
                                         flow="plan", role="summary", agent="Orchestrator",
                                         round_number=3, subject=checkpoint.subject,
                                         phase="plan-phase-advance"))})
    config = replace(config, plan_execution_mode=mode)
    before = len(_plan_round_records(runner))
    calls = len(runner.commands)
    for _ in range(2):
        with patch.object(plan_first_loop_module, "select_plan_reviewers", side_effect=AssertionError("scheduled")), \
             patch.object(plan_execution, "_implement_approved_issue", return_value=0) as implement:
            assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
            assert implement.call_count == (mode == "auto")
    assert len(_plan_round_records(runner)) == before
    assert not any(command[0] in {"claude", "codex", "gemini"}
                   for command, _ in runner.commands[calls:])
    summaries = [c["body"] for c in runner.issue_comments if "Approved plan future follow-ups:" in c["body"]]
    assert summaries and all("Retain predecessor follow-up." in body for body in summaries)


@pytest.mark.parametrize("exclusion", ["seat", "restoration", "parent"])
@pytest.mark.parametrize("round_limit", [2, 3])
@pytest.mark.parametrize("reconciled", [False, True])
@pytest.mark.parametrize("parallel", [False, True])
def test_approved_shortcut_live_binding_disagreement_refuses_before_advance(tmp_path, round_limit, reconciled, parallel, exclusion):
    runner, config, checkpoint = _approved_closed_history(tmp_path)
    if not reconciled:
        runner.issue_comments.pop()
        if parallel:
            from coding_review_agent_loop.round_state import _extract_round_metadata_records
            records = _extract_round_metadata_records([SimpleNamespace(body=c["body"]) for c in runner.issue_comments], flow="plan")
            secondary = next(r for r in records if r.metadata.role == "reviewer" and r.metadata.agent == "Gemini")
            runner.issue_comments[secondary.index]["body"] = _attach_round_metadata(secondary.body, replace(
                secondary.metadata, phase="publication", canonical_reviewer_response=structured_plan_review(
                    state="approved", reviewer="Google Gemini")))
    records = plan_first_loop_module._extract_round_metadata_records(
        [SimpleNamespace(body=c["body"]) for c in runner.issue_comments], flow="plan")
    primary = next(r for r in records if r.metadata.role == "reviewer" and r.metadata.agent == "Codex")
    if exclusion == "parent":
        primary = replace(primary, metadata=replace(primary.metadata, parent_requirement_ids=("old-parent",)))
    runner.issue_comments[primary.index]["body"] = _attach_round_metadata(primary.body, primary.metadata)
    recorded_binding = primary.metadata.seat_binding
    config = replace(config, review_parallel=parallel)
    before = len(runner.issue_comments)
    calls = len(runner.commands)
    messages = []
    real_lineage = plan_first_loop_module.resolve_plan_lineage
    real_classify = plan_first_loop_module.classify_plan_approval

    def classify_before_parent_refresh(*args, **kwargs):
        # Simulate startup's older parent context, then exercise the real
        # live carried-approval predicate against the current empty parent set.
        kwargs["parent_requirement_ids"] = None
        return real_classify(*args, **kwargs)

    def restored_lineage(*args, **kwargs):
        lineage = real_lineage(*args, **kwargs)
        fields = {name: getattr(lineage, name) for name in dir(lineage) if not name.startswith("_")}
        fields.update(restoration_rounds={"Codex": 2}, fresh_from_rounds={})
        return SimpleNamespace(**fields)

    for _ in range(2):
        with ExitStack() as stack:
            if exclusion == "seat":
                stack.enter_context(patch("coding_review_agent_loop.reviewer_seats.reviewer_seat_binding", return_value={
                    "version": 1, "seats": [{"id": "Codex", "backend": "codex",
                    "model_chain": ["obsolete-seat"], "effort": None}]}))
            elif exclusion == "restoration":
                stack.enter_context(patch.object(plan_first_loop_module, "resolve_plan_lineage", side_effect=restored_lineage))
            else:
                stack.enter_context(patch.object(plan_first_loop_module, "_infer_staged_parent_issue", return_value=99))
                stack.enter_context(patch.object(plan_first_loop_module, "classify_plan_approval", side_effect=classify_before_parent_refresh))
            with pytest.raises(AgentLoopError) as exc:
                run_issue_loop(runner, issue_number=56, config=replace(config, max_rounds=round_limit), plan_first=True)
        messages.append(str(exc.value))
    assert messages[0] == messages[1]
    assert f"Codex: status=approved, approval round=1, seat binding={recorded_binding!r}" in messages[0]
    assert "resumed round 2" in messages[0] and checkpoint.subject.rsplit("-", 1)[-1][:16] in messages[0]
    assert "restore qualifying exact-plan" in messages[0]
    if exclusion == "seat":
        assert "obsolete-seat" in messages[0]
    elif exclusion == "restoration":
        assert "restoration round=2" in messages[0]
    else:
        assert "parent requirement binding=('old-parent',) (required ())" in messages[0]
    assert len(runner.issue_comments) == before
    assert not any(command[0] in {"claude", "codex", "gemini"}
                   for command, _ in runner.commands[calls:])


@pytest.mark.parametrize("tail", ["blocking-review", "changed-candidate", "contradictory-checkpoint", "advance-with-finding"])
def test_approved_resume_preserves_substantive_tail(tmp_path, tail):
    from coding_review_agent_loop.round_state import _resume_plan_round
    from coding_review_agent_loop.approved_plan_resume import approved_plan_resume_view
    runner, config, checkpoint = _approved_closed_history(tmp_path)
    meta = PostedRoundMetadata(flow="plan", role="summary", agent="Orchestrator",
                               round_number=3, subject=checkpoint.subject, phase="plan-phase-advance")
    runner.issue_comments.append({"author": {"login": "coding-review-agent-loop"}, "createdAt": "2026-06-01T00:00:00Z",
                                  "body": _attach_round_metadata("Unused advance", meta)})
    if tail == "advance-with-finding":
        runner.issue_comments.pop()
        later = replace(meta, new_items=(UnresolvedReviewItem(
            item_id="item-99", reviewer="Codex", source_round=3, text="Substantive obligation", status="blocking"),))
    elif tail == "blocking-review":
        later = replace(meta, role="reviewer", agent="Codex", state="blocking", phase="authoritative")
    elif tail == "changed-candidate":
        # A later candidate is never mistaken for a summary-only neutral tail.
        later = PostedRoundMetadata(flow="plan", role="coder", agent="Claude", round_number=3,
                                    subject=_plan_subject("Changed candidate"), canonical_plan="Changed candidate")
    else:
        later = replace(checkpoint, round_number=3, plan_candidate_key={
            **checkpoint.plan_candidate_key, "aggregate_plan_identity": "contradictory",
        })
    runner.issue_comments.append({"author": {"login": "coding-review-agent-loop"}, "createdAt": "2026-06-01T00:00:01Z",
                                  "body": _attach_round_metadata("Substantive later activity", later)})
    comments = [SimpleNamespace(body=c["body"]) for c in runner.issue_comments]
    resumed = _resume_plan_round(comments, configured_reviewers=("codex", "gemini"))
    view = approved_plan_resume_view(comments, resumed, config=config, human_requirements=())
    assert view == resumed
    assert view[1].round_number == 3
    from coding_review_agent_loop.plan_verification import classify_plan_approval
    classification = classify_plan_approval(
        comments, config=config, issue_number=56, trusted_actor=None, human_requirements=(),
    )
    assert not classification.approved
    # Drive the actual entry path too: later substantive round 3 cannot be
    # discarded to recover approval of round 2, even at the old round limit.
    before = len(_plan_round_records(runner))
    calls = len(runner.commands)
    with patch.object(plan_execution, "_implement_approved_issue", side_effect=AssertionError("implemented")), \
         patch.object(plan_execution, "_decompose_approved_plan", side_effect=AssertionError("decomposed")):
        with pytest.raises(AgentLoopError):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    assert not any(r.phase == "plan-phase-advance" for r in _plan_round_records(runner)[before:])
    assert not any(command[0] in {"claude", "codex", "gemini"}
                   for command, _ in runner.commands[calls:])


@pytest.mark.parametrize("neutral", [False, True])
@pytest.mark.parametrize("strategy,mode", [("one-shot", "plan-only"), ("one-shot", "auto"), ("staged", "auto")])
def test_approved_resume_with_historical_board_link_keeps_approving_board(tmp_path, neutral, mode, strategy):
    from issue_loop_test_helpers import _fresh_staged_plan_for_recovery
    from coding_review_agent_loop.phase_progress import StagedTopologyOutcome
    raw = _fresh_staged_plan_for_recovery()[0] if strategy == "staged" else structured_v1_plan_state()
    runner = _FakeRunner(
        serve_rest_issue_comments=True, authenticated_actor=("agent-loop", 4242),
        claude_outputs=[raw],
        codex_outputs=[structured_plan_review(state="approved")],
        gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini")],
    )
    original = _staged_plan_config(tmp_path, reviewer=("codex", "gemini", "antigravity"), max_rounds=1, plan_execution_mode="auto" if strategy == "staged" else "plan-only")
    with pytest.raises(AgentLoopError, match="phase advance was still pending"):
        run_issue_loop(runner, issue_number=56, config=original, plan_first=True)
    reduced = _staged_plan_config(tmp_path, max_rounds=3, plan_execution_mode="auto" if strategy == "staged" else "plan-only")
    with patch.object(plan_execution, "_decompose_approved_plan", return_value=StagedTopologyOutcome(
            created=(), stage_ids=(), automations=(), plan_hash="test-plan",
            mode="implement-by-phase", topology_source="approved-plan-v1")), \
         patch.object(plan_execution, "_dispatch_current_decomposition_phase", return_value=0):
        assert run_issue_loop(runner, issue_number=56, config=reduced, plan_first=True) == 0
    checkpoint = next(r for r in reversed(_plan_round_records(runner)) if r.phase == "scheduler-prelaunch")
    runner.issue_comments.append({"body": _attach_round_metadata("Settled", PostedRoundMetadata(
        flow="plan", role="summary", agent="Orchestrator", round_number=checkpoint.round_number,
        subject=checkpoint.subject, phase="reconciliation", plan_board_root=checkpoint.plan_board_root,
        plan_board_identity=checkpoint.plan_board_identity,
        reviewer_board_change_digest=checkpoint.reviewer_board_change_digest)),
        "author": {"login": "agent-loop"}, "_rest_author_id": 4242,
        "createdAt": runner.issue_comments[-1]["createdAt"]})
    if neutral:
        runner.issue_comments.append({"body": _attach_round_metadata("Unused advance", PostedRoundMetadata(
            flow="plan", role="summary", agent="Orchestrator", round_number=checkpoint.round_number + 1,
            subject=checkpoint.subject, phase="plan-phase-advance",
            plan_board_root=checkpoint.plan_board_root, plan_board_identity=checkpoint.plan_board_identity,
            reviewer_board_change_digest=checkpoint.reviewer_board_change_digest)),
            "author": {"login": "agent-loop"}, "_rest_author_id": 4242,
            "createdAt": runner.issue_comments[-1]["createdAt"]})
    calls = len(runner.commands)
    before = len(_plan_round_records(runner))
    links = [c for c in runner.issue_comments if "AGENT_PLAN_BOARD_CHANGE" in c["body"]]
    assert len(links) == 1
    logs = []
    with patch_object_in((plan_first_loop_module, plan_execution), "log", side_effect=lambda _config, message: logs.append(message)), \
         patch.object(plan_execution, "_implement_approved_issue", return_value=0) as implement, \
         patch.object(plan_first_loop_module, "select_plan_reviewers", side_effect=AssertionError("scheduled")), \
         patch.object(plan_execution, "_decompose_approved_plan", return_value=StagedTopologyOutcome(
             created=(), stage_ids=(), automations=(), plan_hash="test-plan",
             mode="implement-by-phase", topology_source="approved-plan-v1")) as decompose, \
         patch.object(plan_execution, "_dispatch_current_decomposition_phase", return_value=0) as dispatch:
        try:
            result = run_issue_loop(runner, issue_number=56, config=replace(
                original, max_rounds=checkpoint.round_number, plan_execution_mode=mode), plan_first=True)
        except AgentLoopError as exc:
            pytest.fail(f"{exc}; startup logs: {logs}")
        assert result == 0
        assert implement.call_count == (mode == "auto" and strategy == "one-shot")
        assert decompose.call_count == (mode == "auto" and strategy == "staged")
        assert dispatch.call_count == decompose.call_count
        if mode == "auto":
            action = decompose if strategy == "staged" else implement
            assert action.call_args.kwargs["config"].reviewer == original.reviewer
            if strategy == "staged":
                assert action.call_args.kwargs["mode"] == "implement-by-phase"
                assert dispatch.call_args.kwargs["config"].reviewer == original.reviewer
    assert not any(command[0] in {"claude", "codex", "gemini", "antigravity"}
                   for command, _ in runner.commands[calls:])
    assert len(_plan_round_records(runner)) == before
    assert len([c for c in runner.issue_comments if "AGENT_PLAN_BOARD_CHANGE" in c["body"]]) == 1
    assert any("no new plan board-change link is recorded" in message for message in logs)
    assert any("changed by recorded board-change link" in message for message in logs)


@pytest.mark.parametrize("mode,policy", [("auto", "issue"), ("auto", "ignore"), ("plan-only", "issue")])
@pytest.mark.usefixtures("fileable_followups")
def test_approved_neutral_resume_preserves_lifecycle_and_publication_parity(tmp_path, mode, policy):
    from coding_review_agent_loop.protocol import ReviewItemDisposition
    from coding_review_agent_loop.round_state import _extract_round_metadata_records
    seed, config, checkpoint = _approved_closed_history(tmp_path, future=True)
    records = _extract_round_metadata_records([SimpleNamespace(body=c["body"]) for c in seed.issue_comments], flow="plan")
    primary = next(r for r in records if r.metadata.role == "reviewer" and r.metadata.agent == "Codex")
    secondary = next(r for r in records if r.metadata.role == "reviewer" and r.metadata.agent == "Gemini")
    earlier = tuple(UnresolvedReviewItem(item_id=f"item-{number}", reviewer="Codex", source_round=1,
                                        text=text, status="future", source_status="future")
                    for number, text in [(11, "Retain earlier follow-up."), (12, "Resolved earlier follow-up."),
                                         (13, "Promoted then resolved follow-up.")])
    carried = (*earlier[:2], replace(earlier[2], status="same-plan"))
    dispositions = tuple(ReviewItemDisposition(item_id=f"item-{number}", disposition="resolved", reviewer="Gemini") for number in (12, 13))
    # Preserve a real generation-1 plan/approval key and add durable lifecycle
    # records: early deferral, later promotion, and reviewer clearances.
    for record in records:
        meta = record.metadata
        if record.index == primary.index:
            meta = replace(meta, new_items=earlier)
        elif meta.round_number == 2:
            meta = replace(meta, prior_items=carried)
            if record.index == secondary.index:
                meta = replace(meta, dispositions=dispositions)
        seed.issue_comments[record.index]["body"] = _attach_round_metadata(record.body, meta)
    # Remove the previous publication announcement so both paths must derive
    # and publish their sources afresh. Durable planning records stay intact.
    history = [c for c in seed.issue_comments if "Planning complete for issue" not in c["body"]]
    results = []
    for neutral in (False, True):
        comments = list(history)
        if neutral:
            comments.append({"body": _attach_round_metadata("Unused active-only advance", PostedRoundMetadata(
                flow="plan", role="summary", agent="Orchestrator", round_number=3,
                subject=checkpoint.subject, phase="plan-phase-advance")),
                "author": {"login": "bot"}, "createdAt": "2026-01-01T02:00:00Z"})
        runner = _FakeRunner(issue_comments=comments, issue_urls=["https://github.com/OWNER/REPO/issues/99",
                                                                 "https://github.com/OWNER/REPO/issues/100"])
        selected = replace(config, plan_execution_mode=mode, approved_followups=policy)
        before = len(_plan_round_records(runner))
        for _ in range(2):
            with patch.object(plan_execution, "_implement_approved_issue", return_value=0):
                assert run_issue_loop(runner, issue_number=56, config=selected, plan_first=True) == 0
        assert len(_plan_round_records(runner)) == before
        assert not any(command[0] in {"claude", "codex", "gemini"} for command, _ in runner.commands)
        assert len(runner.issues) == (2 if mode == "auto" and policy == "issue" else 0)
        output = "\n".join(issue["body"] for issue in runner.issues) if runner.issues else "\n".join(
            c["body"] for c in runner.issue_comments if c["body"].startswith("Planning complete for issue"))
        assert "Retain earlier follow-up." in output and "Retain predecessor follow-up." in output
        assert "Resolved earlier follow-up." not in output and "Promoted then resolved follow-up." not in output
        if runner.issues:
            assert any("item-11" in issue["body"] and "Codex" in issue["body"] for issue in runner.issues)
        results.append((runner.issues, output))
    assert results[0] == results[1]


@pytest.mark.parametrize("round_limit", [2, 3])
def test_unapproved_reconciled_resume_rolls_over_only_with_budget(tmp_path, round_limit):
    from coding_review_agent_loop.round_state import _extract_round_metadata_records
    runner, config, _ = _approved_closed_history(tmp_path)
    records = _extract_round_metadata_records([SimpleNamespace(body=c["body"]) for c in runner.issue_comments], flow="plan")
    secondary = next(r for r in records if r.metadata.role == "reviewer" and r.metadata.agent == "Gemini")
    runner.issue_comments[secondary.index]["body"] = "Review was never published."
    runner.gemini_outputs.append(structured_plan_review(state="approved", reviewer="Google Gemini"))
    before = len(_plan_round_records(runner))
    selected = replace(config, max_rounds=round_limit)
    if round_limit == 2:
        with pytest.raises(AgentLoopError, match="fresh reviews require round 3, beyond --max-rounds"):
            run_issue_loop(runner, issue_number=56, config=selected, plan_first=True)
        assert len(_plan_round_records(runner)) == before
    else:
        assert run_issue_loop(runner, issue_number=56, config=selected, plan_first=True) == 0
        new = _plan_round_records(runner)[before:]
        assert new[0].phase == "plan-phase-advance" and new[0].round_number == 3
        assert all(r.round_number == 3 for r in new)
        assert [(r.agent, r.round_number) for r in new if r.role == "reviewer"] == [("Gemini", 3)]
        assert not any(r.role == "coder" for r in new)


def test_approved_resume_does_not_activate_pending_post_approval_link(tmp_path):
    from coding_review_agent_loop.board_change import (
        BoardIdentity, PLAN_SURFACE, board_change_link_payload, render_board_change_link,
        plan_identity_from_config,
    )
    runner, config, checkpoint = _approved_closed_history(tmp_path)
    runner.authenticated_actor = ("agent-loop", 4242)
    runner.serve_rest_issue_comments = True
    for comment in runner.issue_comments:
        comment.update(author={"login": "agent-loop"}, _rest_author_id=4242,
                       createdAt="2026-05-23T00:00:00Z")
    root = BoardIdentity.from_payload(checkpoint.plan_board_root)
    wider = plan_identity_from_config(replace(config, reviewer=("codex", "gemini", "antigravity")))
    payload = board_change_link_payload(
        pr_number=56, root=root, predecessor=root.digest, old_board=root, new_board=wider,
        old_seat_binding=root.seat_binding(), binding_init={}, anchor_round=2,
        advance=True, surface=PLAN_SURFACE,
    )
    runner.issue_comments.append({"body": str(render_board_change_link(payload, surface=PLAN_SURFACE)),
                                 "author": {"login": "agent-loop"}, "_rest_author_id": 4242,
                                 "createdAt": "2026-05-23T00:00:00Z"})
    before = len(runner.issue_comments)
    logs = []
    with patch_object_in((plan_first_loop_module, plan_execution), "log", side_effect=lambda _config, message: logs.append(message)):
        assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    assert len(runner.issue_comments) == before
    assert any("does not reopen planning; it is not activated" in message for message in logs)


@pytest.mark.parametrize("policy", ["issue", "ignore"])
@pytest.mark.parametrize("mode", ["plan-only", "auto"])
@pytest.mark.parametrize("review_policy", ["primary-then-panel", "all-reviewers"])
@pytest.mark.usefixtures("fileable_followups")
def test_approved_publication_resume_preserves_followups(tmp_path, policy, mode, review_policy):
    runner, config, _ = _approved_closed_history(tmp_path, future=True)
    if review_policy == "all-reviewers":
        runner = _FakeRunner(claude_outputs=[structured_v1_plan_state()],
            codex_outputs=[structured_plan_review(state="approved")],
            gemini_outputs=[structured_plan_review(state="approved", reviewer="Google Gemini",
                future_followups=["Retain predecessor follow-up."])])
        config = replace(config, plan_review_policy=review_policy, primary_plan_reviewer=None)
        assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    records = plan_first_loop_module._extract_round_metadata_records(
        [SimpleNamespace(body=c["body"]) for c in runner.issue_comments], flow="plan")
    history = []
    for record in records:
        if record.metadata.phase == "reconciliation":
            continue
        meta = record.metadata
        if meta.role == "reviewer" and (review_policy == "all-reviewers" or meta.round_number == 2):
            meta = replace(meta, phase="publication", new_items=(),
                canonical_reviewer_response=structured_plan_review(state="approved", reviewer="Google Gemini" if meta.agent == "Gemini" else "Codex",
                    future_followups=["Retain predecessor follow-up."] if meta.agent == "Gemini" else []))
        history.append({"body": _attach_round_metadata(record.body, meta),
                        "author": {"login": "bot"}, "createdAt": "2026-01-01T01:00:00Z"})
    runner = _FakeRunner(issue_comments=history, issue_urls=["https://github.com/OWNER/REPO/issues/99"])
    selected = replace(config, plan_execution_mode=mode, approved_followups=policy,
                       plan_review_policy=review_policy, primary_plan_reviewer=None if review_policy == "all-reviewers" else "codex", review_parallel=True)
    before = len(_plan_round_records(runner))
    for _ in range(2):
        with patch.object(plan_execution, "_implement_approved_issue", return_value=0):
            assert run_issue_loop(runner, issue_number=56, config=selected, plan_first=True) == 0
    assert len(_plan_round_records(runner)) == before
    assert not any(command[0] in {"claude", "codex", "gemini"} for command, _ in runner.commands)
    assert len(runner.issues) == (1 if mode == "auto" and policy == "issue" else 0)
    output = "\n".join(issue["body"] for issue in runner.issues) if runner.issues else "\n".join(
        c["body"] for c in runner.issue_comments if c["body"].startswith("Planning complete for issue"))
    assert "Retain predecessor follow-up." in output


@pytest.mark.parametrize("failure", ["requirement", "lost-obligation", "must-fix"])
@pytest.mark.parametrize("round_limit", [2, 3])
def test_approved_shortcut_nonbinding_disagreement_refuses_without_writes(tmp_path, failure, round_limit):
    runner, config, checkpoint = _approved_closed_history(tmp_path)
    requirement = HumanReviewRequirement(
        source_type="Issue comment", author="maintainer", created_at="2026-01-01T01:00:00Z",
        url="https://github.com/OWNER/REPO/issues/56#issuecomment-42", body="Preserve the audit trail.")
    obligation = UnresolvedReviewItem(
        item_id="item-42", reviewer="Codex", status="blocking", source_round=1,
        text="Preserve the obligation.")
    real_classify = plan_first_loop_module.classify_plan_approval
    real_context = plan_first_loop_module.get_issue_context
    real_ledger = split_owner_plan_verification.plan_ledger_unreconstructible_items
    real_apply = plan_first_loop_module._apply_unresolved_item_dispositions
    classified = False

    def classify(*args, **kwargs):
        nonlocal classified
        result = real_classify(*args, **kwargs)
        assert result.approved
        classified = True
        return result

    def context(*args, **kwargs):
        result = real_context(*args, **kwargs)
        if classified and failure == "requirement":
            return replace(result, human_requirements=(requirement,))
        return result

    def ledger(records, plan_round, **kwargs):
        # Model a live history change after independently proven startup
        # approval; retain the real obligation reconstruction predicate.
        if classified and failure == "lost-obligation":
            records = (*records, SimpleNamespace(metadata=PostedRoundMetadata(
                flow="plan", role="reviewer", agent="Codex", round_number=1,
                subject=checkpoint.subject, new_items=(obligation,))))
        return real_ledger(records, plan_round, **kwargs)

    def apply(*args, **kwargs):
        items, number = real_apply(*args, **kwargs)
        if classified and failure == "must-fix":
            items = [*items, obligation]
        return items, number

    before = len(runner.issue_comments)
    calls = len(runner.commands)
    messages = []
    for _ in range(2):
        classified = False
        with ExitStack() as stack:
            stack.enter_context(patch.object(plan_first_loop_module, "classify_plan_approval", side_effect=classify))
            stack.enter_context(patch_object_in((plan_first_loop_module, plan_execution), "get_issue_context", side_effect=context))
            stack.enter_context(patch.object(plan_execution, "plan_ledger_unreconstructible_items", side_effect=ledger))
            stack.enter_context(patch.object(plan_first_loop_module, "_apply_unresolved_item_dispositions", side_effect=apply))
            with pytest.raises(AgentLoopError) as exc:
                run_issue_loop(runner, issue_number=56, config=replace(
                    config, max_rounds=round_limit), plan_first=True)
        messages.append(str(exc.value))
    assert messages[0] == messages[1]
    message = messages[0].lower()
    assert checkpoint.subject.rsplit("-", 1)[-1][:16] in message
    assert "round 2" in message
    if failure == "requirement":
        assert requirement.requirement_id in message
        assert "re-run planning" in message
    elif failure == "lost-obligation":
        assert "item-42" in message and "cannot be reconstructed" in message
        assert "inspect" in message and "rerun" in message
    else:
        assert "review verdict or unresolved obligations" in message
        assert "item-42" in message
        assert "restore qualifying exact-plan" in message
    assert len(runner.issue_comments) == before
    assert not any(command[0] in {"claude", "codex", "gemini"}
                   for command, _ in runner.commands[calls:])


@pytest.mark.parametrize("invalid", [None, "reviewer", "scheduler"])
@pytest.mark.parametrize("restart", [False, True])
def test_effective_link_rollover_with_idle_or_invalid_retained_checkpoint(tmp_path, invalid, restart):
    comments, canonical, checkpoint = _closed_rereview_history(tmp_path)
    config = _staged_plan_config(tmp_path, max_rounds=2)
    comments = _effective_link_history(comments, config)
    stamped_checkpoint = _decode_round_metadata(re.search(
        r"<!-- AGENT_LOOP_META: (\S+) -->", comments[2]["body"],
    ).group(1))
    comments.append({"author": {"login": "bot"}, "createdAt": "2026-01-01T00:02:00Z",
        "body": _attach_round_metadata("Post-settlement idle checkpoint", stamped_checkpoint)})
    if invalid:
        # A used checkpoint survives projection. The advance must never exempt
        # that substantive record from its own identity validation.
        comments.append({"author": {"login": "bot"}, "createdAt": "2026-01-01T00:02:01Z",
            "body": _attach_round_metadata("Retained review", replace(
                stamped_checkpoint, role="reviewer", agent="Gemini", phase="publication",
                scheduler_contract=None, scheduler_metadata_status="absent",
                plan_board_root=None if invalid == "reviewer" else stamped_checkpoint.plan_board_root,
                plan_board_identity=None if invalid == "reviewer" else stamped_checkpoint.plan_board_identity,
                plan_board_binding_init=None if invalid == "reviewer" else stamped_checkpoint.plan_board_binding_init,
                reviewer_board_change_digest=None if invalid == "reviewer" else stamped_checkpoint.reviewer_board_change_digest,
            ))})
        if invalid == "scheduler":
            comments[-2]["body"] = _attach_round_metadata("Identity-less retained opening", replace(
                stamped_checkpoint, plan_board_root=None, plan_board_identity=None,
                plan_board_binding_init=None, reviewer_board_change_digest=None,
            ))
    runner = _FakeRunner(issue_comments=comments,
        authenticated_actor=("agent-loop", 4242), serve_rest_issue_comments=True,
        codex_outputs=[structured_plan_review()],
        gemini_outputs=[structured_plan_review(reviewer="Google Gemini")])
    original = list(comments)
    if invalid:
        with pytest.raises(AgentLoopError, match="carries no board identity"):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
        assert not any(cmd[0] in {"claude", "codex", "gemini"} for cmd, _ in runner.commands)
        return
    if restart:
        real_post = plan_first_loop_module.post_issue_comment

        def interrupt(*args, **kwargs):
            result = real_post(*args, **kwargs)
            if kwargs["body"].startswith("Closed planning round 1;"):
                raise KeyboardInterrupt
            return result

        with patch.object(plan_first_loop_module, "post_issue_comment", side_effect=interrupt):
            with pytest.raises(KeyboardInterrupt):
                run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    assert runner.issue_comments[:len(original)] == original
    fresh = _plan_round_records(runner)[len(_plan_round_records(_FakeRunner(issue_comments=original))):]
    assert sum(m.phase == "plan-phase-advance" for m in fresh) == 1
    assert all(m.subject == _plan_subject(canonical) for m in fresh)
    assert {m.agent for m in fresh if m.role == "reviewer"} == {"Codex", "Gemini"}
    assert not any(cmd[0] == "claude" for cmd, _ in runner.commands)


# --- #2064 stage 2: one rollover rule on the plan surface ---------------------------


def _plan_rollover_runner(*, legacy=False, max_rounds=None):
    from test_review_parallel import _PartialPublicationProbeRunner, _initial_plan
    from agent_loop_helpers import structured_plan_review

    markers = ("Codex blocks the plan with a unique note.", "Gemini independent plan approval.")
    first = (
        "### Blocking plan issues\n- Add a migration step.\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex"
        if legacy else structured_plan_review(
            state="blocking", summary=markers[0], blocking_plan_issues=["Add a migration step."])
    )
    if legacy:
        markers = ("Add a migration step.", markers[1])
    resolved = [{"item_id": "item-1", "disposition": "resolved", "note": "The migration step is planned."}]
    runner = _PartialPublicationProbeRunner(
        round_markers=markers,
        slow_reviewer="gemini",
        claude_outputs=[_initial_plan()],
        codex_outputs=[first, structured_plan_review(summary="Codex approves round two.",
                                                     prior_plan_item_dispositions=resolved)],
        gemini_outputs=[
            structured_plan_review(summary=markers[1], reviewer="Google Gemini"),
            structured_plan_review(summary="Gemini approves round two.", reviewer="Google Gemini",
                                   prior_plan_item_dispositions=resolved),
        ],
    )
    runner.serve_rest_issue_comments = True
    return runner, markers


def _plan_records(runner):
    from test_review_parallel import _comment_records

    return _comment_records(runner, surface="issue", flow="plan")


def _plan_closures(runner):
    from coding_review_agent_loop.round_closure import ROUND_CLOSED_INCOMPLETE_PHASE

    return [r for r in _plan_records(runner) if r.phase == ROUND_CLOSED_INCOMPLETE_PHASE]


def _interrupted_plan_round(tmp_path, **kwargs):
    from test_review_parallel import _interrupt_plan_round_between_publications, _published_count, _spool_files
    from agent_loop_helpers import make_config

    runner, markers = _plan_rollover_runner(**{k: v for k, v in kwargs.items() if k in {"legacy"}})
    extra = {"max_rounds": kwargs["max_rounds"]} if kwargs.get("max_rounds") else {}
    config = make_config(tmp_path, reviewer=("codex", "gemini"), review_parallel=True, **extra)
    _interrupt_plan_round_between_publications(runner, config, markers)
    assert [_published_count(runner, m) > 0 for m in markers] == [True, False]
    codex = next(r for r in _plan_records(runner) if r.role == "reviewer" and r.agent == "Codex")
    assert codex.phase == "publication" and codex.new_items == ()  # provisional, unnumbered
    for path in _spool_files(config):
        path.unlink()
    return runner, config


@pytest.mark.parametrize("legacy", [False, True], ids=["structured", "legacy-text"])
def test_plan_round_with_a_published_review_and_an_unreplayable_reviewer_rolls_over(tmp_path, legacy):
    """`plan-partial-rollover`: the provisional finding is re-parsed and minted into the record;
    round 2 runs on the unchanged plan with the full plan board; closed reviews never approve."""
    runner, config = _interrupted_plan_round(tmp_path, legacy=legacy)
    claude_before = sum(1 for cmd, _cwd in runner.commands if cmd[:1] == ["claude"])
    launches_before = len(runner.reviewer_launches)

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    (closure,) = _plan_closures(runner)
    assert closure.round_number == 1
    assert [e["agent"] for e in closure.round_closure["published"]] == ["Codex"]
    assert [e["agent"] for e in closure.round_closure["unreplayable"]] == ["Gemini"]
    assert [(i.item_id, i.text, i.status) for i in closure.new_items] == [("item-1", "Add a migration step.", "blocking")]
    records = _plan_records(runner)
    advance = [r for r in records if r.phase == "plan-phase-advance"]
    assert [r.round_number for r in advance] == [2]
    assert advance[0].subject == closure.subject  # the unchanged canonical plan
    assert "item-1" in {i.item_id for i in advance[0].prior_items}
    assert sorted(r.agent for r in records if r.role == "reviewer" and r.round_number == 2) == ["Codex", "Gemini"]
    assert len(runner.reviewer_launches) - launches_before == 2
    assert sum(1 for cmd, _cwd in runner.commands if cmd[:1] == ["claude"]) == claude_before
    assert not any("Delete these" in body for body in runner.comments)


def test_plan_closure_record_alone_restores_the_ledger_after_an_interruption(tmp_path):
    """`closure-idempotent` (plan): interrupted between the closure and the phase advance."""
    from coding_review_agent_loop import plan_first_loop

    runner, config = _interrupted_plan_round(tmp_path)

    class _Stop(Exception):
        pass

    real = plan_first_loop.post_issue_comment

    def stop_after_closure(*args, **kwargs):
        result = real(*args, **kwargs)
        if "closed, incomplete" in str(kwargs.get("body", "")):
            raise _Stop
        return result

    with patch.object(plan_first_loop, "post_issue_comment", side_effect=stop_after_closure):
        with pytest.raises(_Stop):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    assert not [r for r in _plan_records(runner) if r.phase == "plan-phase-advance"]

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    assert len(_plan_closures(runner)) == 1
    advance = [r for r in _plan_records(runner) if r.phase == "plan-phase-advance"]
    assert [r.round_number for r in advance] == [2]
    assert "item-1" in {i.item_id for i in advance[0].prior_items}


def test_plan_closure_at_max_rounds_posts_the_record_then_the_round_limit_stop(tmp_path):
    """`closure-at-max-rounds` (plan): the record first, then an ordinary stop naming round 2."""
    from dataclasses import replace as _replace

    runner, config = _interrupted_plan_round(tmp_path, max_rounds=1)

    with pytest.raises(AgentLoopError, match="round 2, beyond --max-rounds"):
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)

    assert len(_plan_closures(runner)) == 1
    assert not any("Delete these" in body for body in runner.comments)
    assert run_issue_loop(runner, issue_number=56, config=_replace(config, max_rounds=3), plan_first=True) == 0
    assert len(_plan_closures(runner)) == 1


def _rewrite_plan_payloads(runner, transform):
    from coding_review_agent_loop.round_transport import ROUND_RESUME_MARKER_RE, decode_mapping, encode_mapping

    for comment in runner.issue_comments:
        matches = list(ROUND_RESUME_MARKER_RE.finditer(comment["body"]))
        if not matches:
            continue
        match = matches[-1]
        payload = transform(dict(decode_mapping(match.group("payload"))))
        if payload is not None:
            comment["body"] = (comment["body"][: match.start("payload")] + encode_mapping(payload)
                               + comment["body"][match.end("payload"):])


def test_unusable_plan_publication_is_a_retryable_stop_not_an_empty_closure(tmp_path):
    """Round-1 item-4: a stored response the parser chain cannot read posts nothing."""
    from coding_review_agent_loop.round_closure_writer import RoundStateReadError
    from test_review_parallel import _spool_files

    runner, config = _interrupted_plan_round(tmp_path)
    _rewrite_plan_payloads(runner, lambda payload: (
        {**payload, "canonical_reviewer_response": "not a plan review at all"}
        if payload.get("role") == "reviewer" and payload.get("agent") == "Codex" else None))
    _round_one_plan_spool(runner, config).store("Gemini", {"text": "not a structured plan review"})
    comments_before = len(runner.issue_comments)

    with pytest.raises(RoundStateReadError, match="could not be rebuilt"):
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)

    assert len(runner.issue_comments) == comments_before  # no closure, no phase advance
    assert not _plan_closures(runner)
    assert _spool_files(config)  # the round spool is kept for a rerun


def _round_one_plan_spool(runner, config):
    from coding_review_agent_loop import review_rounds

    codex = next(r for r in _plan_records(runner) if r.role == "reviewer" and r.agent == "Codex")
    return review_rounds._review_round_spool(
        config, surface="issue", number=56, round_number=1, subject=codex.subject)


# --- item-5: plan-loop own-publication workflows ------------------------------------


@pytest.mark.parametrize("review_parallel", [True, False], ids=["parallel", "sequential"])
def test_plan_own_rejected_publication_closes_and_discards_the_replayable_peer(tmp_path, monkeypatch, review_parallel):
    """`own-publication-rollover` (plan): only Codex's own plan review is public and resume
    rejects it; Gemini's valid spooled outcome is discarded and both review fresh in round 2."""
    import dataclasses as _dc
    from coding_review_agent_loop import plan_first_loop
    from test_review_parallel import (
        _PartialPublicationProbeRunner, _initial_plan, _interrupt_plan_round_between_publications,
        _published_count, _spool_files,
    )
    from agent_loop_helpers import make_config, structured_plan_review

    markers = ("Codex approves the plan alone.", "Gemini independent plan approval.")
    runner = _PartialPublicationProbeRunner(
        round_markers=markers, slow_reviewer="gemini", claude_outputs=[_initial_plan()],
        codex_outputs=[structured_plan_review(summary=markers[0]),
                       structured_plan_review(summary="Codex approves round two.")],
        gemini_outputs=[structured_plan_review(summary=markers[1], reviewer="Google Gemini"),
                        structured_plan_review(summary="Gemini approves round two.", reviewer="Google Gemini")],
    )
    runner.serve_rest_issue_comments = True
    config = make_config(tmp_path, reviewer=("codex", "gemini"), review_parallel=True)
    _interrupt_plan_round_between_publications(runner, config, markers)
    assert [_published_count(runner, m) for m in markers] == [1, 0]
    assert len(_spool_files(config)) == 1  # Gemini's withheld outcome is replayable
    real_binding = plan_first_loop.approval_record_binding

    def reject_round_one(record, **kwargs):
        if record.metadata.round_number == 1 and record.metadata.role == "reviewer":
            return "stale"  # e.g. the requirement set changed since publication
        return real_binding(record, **kwargs)

    monkeypatch.setattr(plan_first_loop, "approval_record_binding", reject_round_one)
    launches_before = list(runner.reviewer_launches)

    assert run_issue_loop(runner, issue_number=56, config=_dc.replace(config, review_parallel=review_parallel),
                          plan_first=True) == 0

    (closure,) = _plan_closures(runner)
    assert [e["agent"] for e in closure.round_closure["published"]] == ["Codex"]
    assert [e["agent"] for e in closure.round_closure["unreplayable"]] == ["Codex"]
    assert _published_count(runner, markers[1]) == 0  # Gemini's spooled round-1 review never posts
    assert sorted(runner.reviewer_launches[len(launches_before):]) == ["codex", "gemini"]
    records = _plan_records(runner)
    # Codex never reviews again in round 1; both review in round 2.
    assert sorted((r.agent, r.round_number) for r in records if r.role == "reviewer") == [
        ("Codex", 1), ("Codex", 2), ("Gemini", 2)]
    assert not any("Delete these" in body for body in runner.comments)




def _requirement_change_history(
    tmp_path, monkeypatch, *, gemini_review=None, first_max_rounds=6, all_reviewers=False,
    patch_requirement=True, first_codex_outputs=None, first_gemini_outputs=None,
    first_error=None, **config_overrides
):
    """An approved (or Gemini-blocked) staged plan plus one new signed requirement.

    The first run plans without any surfaced requirement; the requirement is
    patched in afterwards, so the canonical plan is unchanged, the candidate
    key moves only in its requirement digest, and the plan lacks the new
    disposition (#2234, #2239).
    """
    from test_board_change import _patch_requirements

    first = _FakeRunner(
        claude_outputs=[structured_v1_plan_state()],
        codex_outputs=(
            [structured_plan_review(state="approved")]
            if first_codex_outputs is None else first_codex_outputs
        ),
        gemini_outputs=(
            [gemini_review or structured_plan_review(state="approved", reviewer="Google Gemini")]
            if first_gemini_outputs is None else first_gemini_outputs
        ),
    )
    config = (
        make_config(
            tmp_path, reviewer=("codex", "gemini"), max_rounds=first_max_rounds, **config_overrides
        )
        if all_reviewers
        else _staged_plan_config(tmp_path, max_rounds=first_max_rounds, **config_overrides)
    )
    if first_error is not None:
        with pytest.raises(AgentLoopError, match=first_error):
            run_issue_loop(first, issue_number=56, config=config, plan_first=True)
    elif gemini_review is None:
        assert run_issue_loop(first, issue_number=56, config=config, plan_first=True) == 0
    else:
        with pytest.raises(AgentLoopError, match="still reported blocking plan issues"):
            run_issue_loop(first, issue_number=56, config=config, plan_first=True)
    before = _plan_round_records(first)
    approved_key = next(
        (
            record.plan_candidate_key
            for record in reversed(before)
            if record.phase == "scheduler-prelaunch" and record.plan_candidate_key
        ),
        None,
    )
    if not all_reviewers and first_error is None:
        # The first run opened the panel (primary approval, then the audit).
        assert any(record.scheduler_phase == "secondary-audit" for record in before)

    requirement = HumanReviewRequirement(
        source_type="Issue comment",
        author="maintainer",
        created_at="2026-05-18T08:00:00Z",
        url="https://github.com/OWNER/REPO/issues/56#issuecomment-9",
        body="Approve the screenshot digests only.",
    )
    if patch_requirement:
        _patch_requirements(monkeypatch, [requirement])
    dispositions = [
        {
            "requirement_id": requirement.requirement_id,
            "disposition": "addressed",
            "evidence": "The screenshot digests are approved.",
        }
    ]
    base = AuthenticatedPlanState.from_plan(
        validate_structured_plan_state(structured_v1_plan_state()), round_number=1
    )

    def planner_revision(resolved_ids=("item-1",)):
        disposition_patch = {
            "schema_version": 1,
            "kind": "plan_revision_patch",
            "semantic_patch_contract_version": 1,
            "state": "blocking",
            "summary": "Record the disposition for the new signed requirement.",
            "prior_plan_item_dispositions": [
                {
                    "item_id": item_id,
                    "disposition": "resolved",
                    "rationale": "The plan now records the requirement disposition.",
                }
                for item_id in resolved_ids
            ],
            "base_round_number": 1,
            "base_state_identity": base.state_identity,
            "operations": [
                {"op": "replace", "field": "human_requirement_dispositions", "value": dispositions}
            ],
        }
        return (
            json.dumps(disposition_patch)
            + f"\n{HUMAN_REQUIREMENTS_ADDRESSED_MARKER}\n### Human requirements\n"
            f"- {requirement.requirement_id}: the screenshot digests are approved.\n"
            "<!-- AGENT_PLAN_STATE: blocking -->\n-- Anthropic Claude"
        )

    acknowledged = dict(
        state="approved",
        human_requirements_resolved=True,
        human_requirement_dispositions=dispositions,
    )
    return SimpleNamespace(
        history=list(first.issue_comments),
        before=before,
        approved_key=approved_key,
        config=config,
        requirement=requirement,
        planner_revision=planner_revision,
        acknowledged=acknowledged,
    )


def test_resume_after_a_requirement_only_change_keeps_staged_history_intact(
    tmp_path, monkeypatch, capsys
):
    """#2234 / #2238 `digest-only-resume-intact`; #2239 `skip-review-planner-first`.

    An approved staged plan is resumed after one new signed comment that leaves
    the plan text unchanged.  Phase A (the decision round): the history stays
    intact and no force-full latch is raised; because the unchanged plan lacks
    the new disposition, no reviewer reviews it (#2239), no scheduler
    checkpoint is written, and the stale panel approval does not qualify.  The
    planner revision is the first posted record and carries exactly one
    orchestrator disposition blocker.  Phase B: the planner revision that adds
    the new disposition is a genuine cross-cutting change, so its existing
    broad classification (and latch) is permitted, and planning completes only
    after every required reviewer freshly approves the final exact key.
    """
    setup = _requirement_change_history(tmp_path, monkeypatch)
    history, before, approved_key, config = (
        setup.history, setup.before, setup.approved_key, setup.config
    )
    planner_revision = setup.planner_revision()
    acknowledged = setup.acknowledged
    resolved = [{"item_id": "item-1", "disposition": "resolved"}]
    rerun = _FakeRunner(
        issue_comments=history,
        claude_outputs=[planner_revision],
        codex_outputs=[
            structured_plan_review(prior_plan_item_dispositions=resolved, **acknowledged),
        ],
        gemini_outputs=[
            structured_plan_review(
                reviewer="Google Gemini", prior_plan_item_dispositions=resolved, **acknowledged
            )
        ],
    )
    capsys.readouterr()
    assert run_issue_loop(
        rerun, issue_number=56, config=replace(config, quiet=False), plan_first=True
    ) == 0
    messages = capsys.readouterr().err.splitlines()
    assert any("Planning round" in message for message in messages)

    fresh = _plan_round_records(rerun)[len(before):]
    prelaunches = [record for record in fresh if record.phase == "scheduler-prelaunch"]
    # Phase A: no checkpoint, review or settlement record for the unchanged
    # candidate under the new requirement digest; the planner revision is the
    # first record posted, carrying exactly one orchestrator blocker.
    assert not [
        record
        for record in prelaunches
        if record.plan_candidate_key["aggregate_plan_identity"]
        == approved_key["aggregate_plan_identity"]
    ]
    assert fresh[0].role == "coder"
    blockers = [item for item in fresh[0].prior_items if item.reviewer == "Orchestrator"]
    assert len(blockers) == 1 and blockers[0].status == "blocking"
    assert any(
        "skipping review of the identical plan and starting a planner revision" in message
        for message in messages
    )
    assert not any("contradictory-key" in message for message in messages)
    assert not any(
        "no-progress detector skipped: degraded planning history" in message
        for message in messages
    )
    assert any(
        "Gemini's resumed approval is bound to a stale requirement set" in message
        for message in messages
    )
    # Phase B: the disposition revision is a genuine plan change; its existing
    # broad/latch behaviour is permitted and not asserted absent.  Completion
    # still needs every required reviewer's fresh approval of the final key.
    final_key = prelaunches[-1].plan_candidate_key
    assert final_key["aggregate_plan_identity"] != approved_key["aggregate_plan_identity"]
    assert {
        record.agent
        for record in fresh
        if record.role == "reviewer"
        and record.state == "approved"
        and record.plan_candidate_key == final_key
    } == {"Codex", "Gemini"}
    assert _m1103_agent_calls(rerun) == ["claude", "codex", "gemini"]


# --- #2239: requirement-change planner-first round ---------------------------

_SKIP_LOG = "skipping review of the identical plan and starting a planner revision"


def _coder_only_boundary(config, prompts):
    """Capture the first planner prompt and stop; any reviewer turn fails the test."""

    def boundary(*args, **kwargs):
        assert kwargs["agent"] == config.coder, f"unexpected turn for {kwargs['agent']}"
        prompts.append(kwargs["prompt"])
        raise KeyboardInterrupt

    return boundary


def _run_to_planner_boundary(runner, config):
    prompts = []
    with patch.object(
        plan_first_loop_module, "_run_validated_agent",
        side_effect=_coder_only_boundary(config, prompts),
    ):
        with pytest.raises(KeyboardInterrupt):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    assert len(prompts) == 1
    return prompts[0]


def _orchestrator_item_ids(records):
    return {
        item.item_id
        for record in records
        for item in (*record.prior_items, *record.new_items)
        if item.reviewer == "Orchestrator"
    }


@pytest.mark.parametrize("review_parallel", [False, True], ids=["sequential", "parallel"])
def test_interrupted_requirement_change_skip_round_resumes_idempotently(
    tmp_path, monkeypatch, capsys, review_parallel
):
    """#2239 `skip-review-planner-first`, `skip-round-interrupted-before-revision`."""
    from coding_review_agent_loop.plan_requirement_change import (
        REQUIREMENT_DISPOSITION_BLOCKER_REASON,
    )

    setup = _requirement_change_history(tmp_path, monkeypatch)
    config = replace(setup.config, review_parallel=review_parallel, quiet=False)
    interrupted = _FakeRunner(issue_comments=list(setup.history))
    capsys.readouterr()
    prompt = _run_to_planner_boundary(interrupted, config)
    messages = capsys.readouterr().err
    # The failed attempt invoked no reviewer and posted nothing: no
    # scheduler checkpoint, reconciliation, closure, rollover or advance.
    assert _SKIP_LOG in messages
    assert interrupted.issue_comments == setup.history
    assert REQUIREMENT_DISPOSITION_BLOCKER_REASON in prompt
    assert "item-1" in prompt

    resolved = [{"item_id": "item-1", "disposition": "resolved"}]
    rerun = _FakeRunner(
        issue_comments=list(interrupted.issue_comments),
        claude_outputs=[setup.planner_revision()],
        codex_outputs=[
            structured_plan_review(prior_plan_item_dispositions=resolved, **setup.acknowledged)
        ],
        gemini_outputs=[
            structured_plan_review(
                reviewer="Google Gemini", prior_plan_item_dispositions=resolved,
                **setup.acknowledged,
            )
        ],
    )
    assert run_issue_loop(rerun, issue_number=56, config=config, plan_first=True) == 0
    calls = _m1103_agent_calls(rerun)
    assert calls[0] == "claude" and sorted(calls[1:]) == ["codex", "gemini"]
    fresh = _plan_round_records(rerun)[len(setup.before):]
    # Exactly one planner revision, posted first, and one blocker item ID.
    assert fresh[0].role == "coder"
    assert [record.role for record in fresh].count("coder") == 1
    assert _orchestrator_item_ids(fresh) == {"item-1"}
    # The revised plan is then reviewed; completion needs fresh exact-key
    # approvals from every required reviewer.
    final_key = [r for r in fresh if r.phase == "scheduler-prelaunch"][-1].plan_candidate_key
    assert final_key["aggregate_plan_identity"] != setup.approved_key["aggregate_plan_identity"]
    assert {
        record.agent
        for record in fresh
        if record.role == "reviewer" and record.state == "approved"
        and record.plan_candidate_key == final_key
    } == {"Codex", "Gemini"}


def test_requirement_change_skip_replays_a_stale_same_round_blocking_review(
    tmp_path, monkeypatch
):
    """#2239 `skip-round-stale-same-round-publication` (blocking publication)."""
    from coding_review_agent_loop.plan_requirement_change import (
        REQUIREMENT_DISPOSITION_BLOCKER_REASON,
    )

    setup = _requirement_change_history(
        tmp_path, monkeypatch, first_max_rounds=2,
        gemini_review=structured_plan_review(
            state="blocking", reviewer="Google Gemini",
            blocking_plan_issues=["Secondary-owned stale finding."],
        ),
    )
    # Round 2 holds Gemini's unreconciled blocking review under the old digest.
    assert setup.before[-1].role == "reviewer" and setup.before[-1].agent == "Gemini"
    assert not any(record.phase == "reconciliation" for record in setup.before)
    runner = _FakeRunner(issue_comments=list(setup.history))
    prompt = _run_to_planner_boundary(runner, replace(setup.config, max_rounds=6))
    # No reviewer turn (the boundary fails on one), nothing posted before the
    # planner revision, and the stale finding reaches the planner with the
    # orchestrator blocker.
    assert runner.issue_comments == setup.history
    assert "Secondary-owned stale finding." in prompt
    assert REQUIREMENT_DISPOSITION_BLOCKER_REASON in prompt


def test_requirement_change_skip_on_the_last_round_stops_with_a_budget_diagnostic(
    tmp_path, monkeypatch
):
    """#2239 `skip-round-at-budget-limit`."""
    setup = _requirement_change_history(tmp_path, monkeypatch)
    runner = _FakeRunner(issue_comments=list(setup.history))
    with pytest.raises(AgentLoopError) as excinfo:
        run_issue_loop(
            runner, issue_number=56, config=replace(setup.config, max_rounds=2), plan_first=True
        )
    message = str(excinfo.value)
    assert "requirement set had changed" in message and "--max-rounds" in message
    assert "still reported blocking plan issues" not in message
    assert _m1103_agent_calls(runner) == []
    assert runner.issue_comments == setup.history


@pytest.mark.parametrize("gate", ["growth", "narrow-staged"])
def test_requirement_change_skip_keeps_growth_or_narrow_directive(tmp_path, monkeypatch, gate):
    """#2239 `skip-round-with-growth-or-narrow-directive`."""
    from issue_loop_test_helpers import _m1268_staged_raw
    from test_board_change import _patch_requirements, _signed_requirement
    from coding_review_agent_loop.plan_requirement_change import (
        REQUIREMENT_DISPOSITION_BLOCKER_REASON,
    )

    initial = _FakeRunner(
        claude_outputs=[_m1268_staged_raw() if gate == "narrow-staged" else structured_v1_plan_state()],
        codex_outputs=[structured_plan_review(state="approved")],
    )
    config = _staged_plan_config(tmp_path, max_rounds=1, plan_execution_mode="decompose-only")
    with pytest.raises(AgentLoopError, match="phase advance was still pending"):
        run_issue_loop(initial, issue_number=56, config=config, plan_first=True)
    _patch_requirements(monkeypatch, [_signed_requirement()])
    config = replace(config, max_rounds=3, plan_execution_mode="plan-only",
                     plan_narrow_staged=gate == "narrow-staged",
                     **({"plan_growth_max_chars": 1000} if gate == "growth" else {}))
    resumed = _FakeRunner(issue_comments=list(initial.issue_comments))
    prompt = _run_to_planner_boundary(resumed, config)
    # One reviewer-less round; the single planner prompt carries both.
    assert ("Orchestrator plan-growth notice" if gate == "growth" else "Operator directive (orchestrator") in prompt
    assert REQUIREMENT_DISPOSITION_BLOCKER_REASON in prompt
    assert resumed.issue_comments == initial.issue_comments
    if gate == "growth":
        # The growth limit diagnostic still owns a last-round stop.
        last = _FakeRunner(issue_comments=list(initial.issue_comments))
        with pytest.raises(AgentLoopError, match="plan-growth gate still blocked approval"):
            run_issue_loop(last, issue_number=56, config=replace(config, max_rounds=1), plan_first=True)
        assert _m1103_agent_calls(last) == []


def test_requirement_change_with_complete_dispositions_keeps_the_review_path(
    tmp_path, monkeypatch
):
    """#2239 `skip-review-not-triggered`: dispositions already cover the new set."""
    setup = _requirement_change_history(tmp_path, monkeypatch)
    monkeypatch.setattr(
        plan_first_loop_module, "plan_coder_dispositions_complete", lambda *a, **k: True
    )
    runner = _FakeRunner(issue_comments=list(setup.history))
    calls = []

    def boundary(*args, **kwargs):
        calls.append(kwargs["agent"])
        raise KeyboardInterrupt

    with patch.object(plan_first_loop_module, "_run_validated_agent", side_effect=boundary):
        with pytest.raises(KeyboardInterrupt):
            run_issue_loop(runner, issue_number=56, config=setup.config, plan_first=True)
    # A reviewer reviews the unchanged plan first, after the scheduler
    # checkpoint (the stage-1 requirement-only recheck), as today.
    assert calls and calls[0] != setup.config.coder
    fresh = _plan_round_records(runner)[len(setup.before):]
    assert [record.phase for record in fresh] == ["scheduler-prelaunch"]
    assert (
        fresh[0].plan_candidate_key["aggregate_plan_identity"]
        == setup.approved_key["aggregate_plan_identity"]
    )


def test_requirement_change_after_a_reconciled_round_settles_it_first(tmp_path, monkeypatch):
    """#2239 `skip-review-not-triggered`: a reconciled round keeps its settlement path.

    A parallel-origin round 2 is reconciled, so the existing rollover runs
    before anything else; the planner-first round only follows in round 3.
    """
    setup = _requirement_change_history(tmp_path, monkeypatch, review_parallel=True)
    assert any(record.phase == "reconciliation" and record.round_number == 2 for record in setup.before)
    runner = _FakeRunner(issue_comments=list(setup.history))
    _run_to_planner_boundary(runner, setup.config)
    fresh = _plan_round_records(runner)[len(setup.before):]
    assert [record.phase for record in fresh] == ["plan-phase-advance"]
    assert fresh[0].round_number == 3


def _requirement_change_staged_history(tmp_path, monkeypatch, reviewer_records):
    from test_board_change import _patch_requirements, _signed_requirement

    comments, _canonical = _staged_plan_history(tmp_path, reviewer_records=reviewer_records)
    # The seeded checkpoint key carries no requirement; one is surfaced now.
    _patch_requirements(monkeypatch, [_signed_requirement()])
    return comments


def _gemini_finding():
    return (
        UnresolvedReviewItem(
            item_id="item-1", reviewer="Gemini", source_round=1,
            text="Secondary-owned plan finding.", status="blocking",
        ),
    )


def test_requirement_change_keeps_the_premature_secondary_safety_stop(
    tmp_path, monkeypatch
):
    """#2239 `skip-round-guards-and-unsafe-resume-state`: condition (h)."""
    comments = _requirement_change_staged_history(
        tmp_path, monkeypatch, [("Gemini", "blocking", _gemini_finding())]
    )
    runner = _FakeRunner(issue_comments=comments)
    with pytest.raises(plan_first_loop_module.PlanPrePanelSafetyError) as excinfo:
        run_issue_loop(runner, issue_number=56, config=_staged_plan_config(tmp_path), plan_first=True)
    assert "no qualified panel opening exists" in str(excinfo.value)
    assert any(
        "Plan review scheduling diagnostic" in comment["body"]
        for comment in runner.issue_comments
    )
    assert _m1103_agent_calls(runner) == []


def test_requirement_change_keyless_same_round_review_blocks_the_skip(
    tmp_path, monkeypatch, capsys
):
    """#2239 `skip-round-guards-and-unsafe-resume-state`: a review with no key."""
    item = UnresolvedReviewItem(
        item_id="item-1", reviewer="Codex", source_round=1,
        text="Primary-owned plan finding.", status="blocking",
    )
    comments = _requirement_change_staged_history(
        tmp_path, monkeypatch, [("Codex", "blocking", (item,))]
    )
    runner = _FakeRunner(issue_comments=list(comments))
    config = _staged_plan_config(tmp_path, quiet=False)
    capsys.readouterr()
    _run_to_planner_boundary(runner, config)
    assert _SKIP_LOG not in capsys.readouterr().err
    # The existing path writes its scheduler checkpoint before the revision.
    fresh = _plan_round_records(runner)[len(comments):]
    assert any(record.phase == "scheduler-prelaunch" for record in fresh)


def test_requirement_change_skip_never_invokes_a_popped_prepanel_secondary(
    tmp_path, monkeypatch, capsys
):
    """#2239 `skip-round-guards-and-unsafe-resume-state`: popped secondary review.

    Under the operator override the premature-secondary stop does not apply; a
    stale-digest pre-panel secondary review is popped by the removal loop and
    the skip round never invokes it.
    """
    from coding_review_agent_loop.plan_requirement_change import (
        REQUIREMENT_DISPOSITION_BLOCKER_REASON,
    )
    comments = _requirement_change_staged_history(
        tmp_path, monkeypatch, [("Gemini", "blocking", _gemini_finding())]
    )
    runner = _FakeRunner(issue_comments=list(comments))
    checkpoint_key = next(
        record.plan_candidate_key for record in _plan_round_records(runner)
        if record.phase == "scheduler-prelaunch"
    )

    def bind_stale_key(payload):
        if payload.get("role") == "reviewer" and payload.get("agent") == "Gemini":
            payload["plan_candidate_key"] = dict(checkpoint_key)
            return payload
        return None

    _rewrite_plan_payloads(runner, bind_stale_key)
    assert [
        record.plan_candidate_key for record in _plan_round_records(runner)
        if record.role == "reviewer"
    ] == [checkpoint_key]
    config = _staged_plan_config(tmp_path, plan_review_force_full=True, quiet=False)
    capsys.readouterr()
    prompt = _run_to_planner_boundary(runner, config)
    messages = capsys.readouterr().err
    assert _SKIP_LOG in messages
    assert "Gemini's plan review predates any qualified panel opening" in messages
    assert REQUIREMENT_DISPOSITION_BLOCKER_REASON in prompt
    assert len(runner.issue_comments) == len(comments)


# --- #2239 round 1 (item-1): workflow coverage for the remaining guards ------


def _run_to_first_turn(runner, config, capsys):
    """Run until the first agent turn of any role; return (agents, log text)."""
    calls = []

    def boundary(*args, **kwargs):
        calls.append(kwargs["agent"])
        raise KeyboardInterrupt

    capsys.readouterr()
    with patch.object(plan_first_loop_module, "_run_validated_agent", side_effect=boundary):
        with pytest.raises(KeyboardInterrupt):
            run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    return calls, capsys.readouterr().err


def _rewrite_round_records(runner, update, *, role, round_number, agent=None, phase=None):
    def transform(payload):
        if (
            payload.get("flow") == "plan"
            and payload.get("role") == role
            and payload.get("round_number") == round_number
            and (agent is None or payload.get("agent") == agent)
            and (phase is None or payload.get("phase") == phase)
        ):
            update(payload)
            return payload
        return None

    _rewrite_plan_payloads(runner, transform)


def _current_key(setup):
    from coding_review_agent_loop.plan_review_scheduling import surfaced_requirement_id_digest

    return {
        **setup.approved_key,
        "surfaced_requirement_id_digest": surfaced_requirement_id_digest(
            [setup.requirement.requirement_id]
        ),
    }


@pytest.mark.parametrize(
    "case",
    ["plan-component-change", "exact-key-review", "plan-component-review", "spool", "failed-seat"],
)
def test_requirement_change_keeps_the_existing_path_for_preserved_or_changed_state(
    tmp_path, monkeypatch, capsys, case
):
    """#2239 `skip-review-not-triggered` and `skip-round-guards-and-unsafe-resume-state`.

    Each case starts from the same unchanged-plan, digest-only resume that
    otherwise takes the skip, and changes one input the loop reads from
    durable or local state.  The skip is not taken: the existing path writes
    its scheduler checkpoint and no planner turn runs before review.
    """
    from coding_review_agent_loop import review_rounds

    if case == "failed-seat":
        # A parallel panel round whose Gemini seat failed: the round's
        # reconciliation names the failed seat, which is still owed a retry.
        setup = _requirement_change_history(
            tmp_path, monkeypatch, review_parallel=True,
            first_error="scripted agent output exhausted", first_gemini_outputs=[],
        )
        assert any(r.failed_reviewer_seats == ("Gemini",) for r in setup.before)
    else:
        setup = _requirement_change_history(tmp_path, monkeypatch)
    runner = _FakeRunner(issue_comments=list(setup.history))
    config = replace(setup.config, quiet=False)
    if case == "plan-component-change":
        # The latest checkpoint names a different plan: the candidate moved in
        # a plan component as well as in the requirement digest.
        def update(payload):
            payload["plan_candidate_key"] = {
                **payload["plan_candidate_key"], "subject": "0" * 64,
                "aggregate_plan_identity": "1" * 64,
            }
        _rewrite_round_records(runner, update, role="summary", round_number=2, phase="scheduler-prelaunch")
    elif case == "exact-key-review":
        def update(payload):
            payload["plan_candidate_key"] = _current_key(setup)
        _rewrite_round_records(runner, update, role="reviewer", round_number=2, agent="Gemini")
    elif case == "plan-component-review":
        def update(payload):
            payload["plan_candidate_key"] = {
                **payload["plan_candidate_key"], "aggregate_plan_identity": "2" * 64,
            }
        _rewrite_round_records(runner, update, role="reviewer", round_number=2, agent="Gemini")
    elif case == "spool":
        gemini = next(r for r in _plan_round_records(runner) if r.role == "reviewer" and r.agent == "Gemini")
        spool = review_rounds._review_round_spool(
            config, surface="plan", number=56, round_number=2, subject=gemini.subject)
        spool.store("Codex", {"text": structured_plan_review(state="approved"), "model_used": None})
        assert spool.has_records()
    before = len(_plan_round_records(runner))
    calls, messages = _run_to_first_turn(runner, config, capsys)
    assert _SKIP_LOG not in messages
    assert calls and calls[0] != config.coder
    fresh = _plan_round_records(runner)[before:]
    # The existing settlement/review path: a scheduler checkpoint (after the
    # failed-seat round's existing rollover) and no planner record.
    assert "scheduler-prelaunch" in [record.phase for record in fresh]
    assert not any(record.role == "coder" for record in fresh)
    if case != "failed-seat":
        assert fresh[0].phase == "scheduler-prelaunch"
    if case == "failed-seat":
        assert "re-invoking failed seat(s) Gemini" in messages


def test_requirement_change_unproven_parent_binding_blocks_the_skip(tmp_path, monkeypatch, capsys):
    """#2239 `skip-round-guards-and-unsafe-resume-state`: an unproven approval.

    The issue becomes a staged child whose authoritative parent surfaces the
    new signed requirement.  Gemini's same-round approval carries no
    parent-requirement IDs, so ``approval_record_binding`` returns
    ``unproven`` for it (not ``stale``): the approval stays resumed and the
    skip is not taken.
    """
    import dataclasses
    from coding_review_agent_loop import plan_verification

    setup = _requirement_change_history(tmp_path, monkeypatch, patch_requirement=False)
    real = discuss_loop.get_issue_context

    def patched(runner_arg, *, config, issue_number):
        if issue_number == 57:
            context = real(runner_arg, config=config, issue_number=56)
            return dataclasses.replace(context, human_requirements=(setup.requirement,))
        return real(runner_arg, config=config, issue_number=issue_number)

    patch_attr_in(monkeypatch, (discuss_loop, execution_policy, child_plan_binding, pr_loop_support, pr_loop, plan_first_loop_module, issue_loop, plan_execution), "get_issue_context", patched)
    monkeypatch.setattr(plan_first_loop_module, "_infer_staged_parent_issue", lambda _context: 57)
    bindings = []
    real_binding = plan_verification.approval_record_binding

    def recording_binding(record, **kwargs):
        result = real_binding(record, **kwargs)
        bindings.append((record.metadata.agent, record.metadata.round_number, kwargs["parent_ids"], result))
        return result

    monkeypatch.setattr(plan_first_loop_module, "approval_record_binding", recording_binding)
    runner = _FakeRunner(issue_comments=list(setup.history))
    config = replace(setup.config, quiet=False)
    calls, messages = _run_to_first_turn(runner, config, capsys)
    assert ("Gemini", 2, (setup.requirement.requirement_id,), "unproven") in bindings
    assert _SKIP_LOG not in messages
    assert calls and calls[0] != config.coder


def _drop_round_reconciliations(history, round_number):
    kept = []
    for comment in history:
        records = _plan_round_records(_FakeRunner(issue_comments=[comment]))
        if any(r.phase == "reconciliation" and r.round_number == round_number for r in records):
            continue
        kept.append(comment)
    return kept


@pytest.mark.parametrize("gemini_state", ["approved", "blocking"])
def test_requirement_change_skip_replays_parallel_origin_publications(
    tmp_path, monkeypatch, capsys, gemini_state
):
    """#2239 `skip-round-stale-same-round-publication` (parallel-origin publications).

    A parallel round 2 published Gemini's review in the publication phase
    under the old requirement digest; its reconciliation was never posted and
    no spool record remains.  The skip still fires: no reviewer turn, nothing
    posted before the planner revision, the stale approval never qualifies,
    and a stale blocking finding is carried in the posted revision's ledger.
    """
    from coding_review_agent_loop.plan_requirement_change import (
        REQUIREMENT_DISPOSITION_BLOCKER_REASON,
    )

    blocking = gemini_state == "blocking"
    setup = _requirement_change_history(
        tmp_path, monkeypatch, review_parallel=True,
        first_max_rounds=2 if blocking else 6,
        gemini_review=(
            structured_plan_review(
                state="blocking", reviewer="Google Gemini",
                blocking_plan_issues=["Secondary-owned stale finding."],
            ) if blocking else None
        ),
    )
    history = _drop_round_reconciliations(setup.history, 2)
    gemini = [r for r in _plan_round_records(_FakeRunner(issue_comments=history))
              if r.role == "reviewer" and r.agent == "Gemini"]
    assert [(r.round_number, r.phase, r.state) for r in gemini] == [(2, "publication", gemini_state)]
    runner = _FakeRunner(
        issue_comments=list(history),
        claude_outputs=[setup.planner_revision(("item-1", "item-2") if blocking else ("item-1",))],
    )
    config = replace(setup.config, quiet=False, max_rounds=6)
    capsys.readouterr()
    # Reviewer outputs are not scripted: the first reviewer turn after the
    # revision stops the run, so every earlier turn is visible.
    with pytest.raises(AgentLoopError) as excinfo:
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    messages = capsys.readouterr().err
    assert "Reached max planning rounds" not in str(excinfo.value)
    assert _SKIP_LOG in messages
    calls = _m1103_agent_calls(runner)
    assert calls[0] == "claude" and calls.count("claude") == 1
    fresh = _plan_round_records(runner)[len(_plan_round_records(_FakeRunner(issue_comments=history))):]
    assert fresh[0].role == "coder"
    ledger = {item.item_id: item for item in fresh[0].prior_items}
    orchestrator = [item for item in ledger.values() if item.reviewer == "Orchestrator"]
    assert [item.text for item in orchestrator] == [REQUIREMENT_DISPOSITION_BLOCKER_REASON]
    if blocking:
        assert any(
            item.reviewer == "Gemini" and "Secondary-owned stale finding." in item.text
            for item in ledger.values()
        )
    # The stale approval never qualifies: no approved review carries the
    # current requirement digest before the revision.
    assert not any(r.role == "reviewer" for r in fresh[: 1])


@pytest.mark.parametrize("review_parallel", [False, True], ids=["sequential", "parallel"])
@pytest.mark.parametrize("anchor", ["coder-only", "phase-advance"])
def test_requirement_change_skip_from_anchor_only_rounds_resumes_idempotently(
    tmp_path, monkeypatch, capsys, anchor, review_parallel
):
    """#2239 `skip-review-planner-first`, `skip-round-interrupted-before-revision`.

    The current round holds only an anchor and no review: the planner record
    and its checkpoint (coder-only), or a reviewer-only phase-advance record
    and its checkpoint.  The skip still fires; an interrupted planner turn
    posts nothing; the retry posts one revision with one blocker item, and a
    reviewer reviews it next.
    """
    from coding_review_agent_loop.plan_requirement_change import (
        REQUIREMENT_DISPOSITION_BLOCKER_REASON,
    )

    # The anchor history is written sequentially (a parallel failure would
    # record a failed seat, which is preserved work); the rerun uses each
    # configuration.
    setup = _requirement_change_history(
        tmp_path, monkeypatch,
        first_error="scripted agent output exhausted",
        first_codex_outputs=[] if anchor == "coder-only" else None,
        first_gemini_outputs=[] if anchor == "phase-advance" else None,
    )
    records = setup.before
    anchor_round = 1 if anchor == "coder-only" else 2
    assert not any(r.role == "reviewer" and r.round_number == anchor_round for r in records)
    if anchor == "phase-advance":
        assert any(r.phase == "plan-phase-advance" and r.round_number == 2 for r in records)
    config = replace(setup.config, quiet=False, review_parallel=review_parallel)
    interrupted = _FakeRunner(issue_comments=list(setup.history))
    capsys.readouterr()
    prompt = _run_to_planner_boundary(interrupted, config)
    assert _SKIP_LOG in capsys.readouterr().err
    assert interrupted.issue_comments == setup.history
    assert REQUIREMENT_DISPOSITION_BLOCKER_REASON in prompt

    retry = _FakeRunner(
        issue_comments=list(interrupted.issue_comments),
        claude_outputs=[setup.planner_revision()],
    )
    with pytest.raises(AgentLoopError):
        run_issue_loop(retry, issue_number=56, config=config, plan_first=True)
    calls = _m1103_agent_calls(retry)
    assert calls[0] == "claude" and calls.count("claude") == 1 and len(calls) >= 2
    fresh = _plan_round_records(retry)[len(records):]
    assert fresh[0].role == "coder" and fresh[0].round_number == anchor_round + 1
    assert [r.role for r in fresh].count("coder") == 1
    assert _orchestrator_item_ids(fresh) == {"item-1"}


def test_all_reviewers_policy_reviews_then_injects_the_disposition_blocker(tmp_path, monkeypatch):
    """#2239 `all-reviewers-policy-unchanged`: review, then the existing blocker."""
    from coding_review_agent_loop.plan_requirement_change import (
        REQUIREMENT_DISPOSITION_BLOCKER_REASON,
    )

    setup = _requirement_change_history(tmp_path, monkeypatch, all_reviewers=True)
    before = len(setup.before)
    runner = _FakeRunner(
        issue_comments=list(setup.history),
        codex_outputs=[structured_plan_review(**setup.acknowledged)],
        gemini_outputs=[structured_plan_review(reviewer="Google Gemini", **setup.acknowledged)],
        claude_outputs=[setup.planner_revision()],
    )
    with pytest.raises(AgentLoopError):
        run_issue_loop(runner, issue_number=56, config=setup.config, plan_first=True)
    calls = _m1103_agent_calls(runner)
    assert calls[:3] == ["codex", "gemini", "claude"]
    fresh = _plan_round_records(runner)[before:]
    roles = [r.role for r in fresh]
    coder_at = roles.index("coder")
    # Both reviewers finished (records posted) before the planner revision,
    # and the revision carries the post-review acknowledgement blocker.
    assert {r.agent for r in fresh[:coder_at] if r.role == "reviewer"} == {"Codex", "Gemini"}
    assert not any(r.phase == "scheduler-prelaunch" for r in fresh)
    assert [
        item.text for item in fresh[coder_at].prior_items if item.reviewer == "Orchestrator"
    ] == [REQUIREMENT_DISPOSITION_BLOCKER_REASON]
