import coding_review_agent_loop.plan_execution as plan_execution
import coding_review_agent_loop.issue_loop as issue_loop
import coding_review_agent_loop.child_plan_binding as child_plan_binding
import coding_review_agent_loop.pr_loop_support as pr_loop_support
import base64
import dataclasses
import json
import re
import zlib

import unittest.mock

import pytest

from coding_review_agent_loop.cli import AgentLoopError, run_issue_loop
from coding_review_agent_loop.config import DEFAULT_FLAT_CHILD_LIMIT
from coding_review_agent_loop.decomposition import (
    CreatedPhaseIssue,
    DecompositionMetadata,
    ExecutionDecision,
    ExecutionAllocation,
    ExecutionCouplingConstraint,
    ExecutionScopeItem,
    ExecutionStrategyRecommendation,
    PlanDecomposition,
    PlanPhase,
    RecordedPhase,
    RetainedParentScope,
    TopologyCheckpoint,
    PhaseImplementationHandoffMetadata,
    _decode_phase_implementation_handoff_metadata,
    _decode_json_payload,
    _decode_metadata,
    _encode_json_payload,
    _encode_phase_implementation_handoff_metadata,
    _encode_metadata,
    _fresh_phase_payload,
    _phase_from_payload,
    approved_plan_hash,
    child_disposition_override_digest,
    format_phase_issue_body,
    handoff_effective_disposition,
    find_existing_phase_implementation_handoff,
    find_existing_decomposition,
    find_existing_topology_checkpoint,
    format_decomposition_parent_summary,
    retained_parent_excerpt_section,
    retained_parent_scope_matches,
    format_execution_decision,
    format_phase_implementation_handoff_comment,
    format_topology_checkpoint,
    phase_identity,
    parse_plan_decomposition,
    create_decomposition_child_issues,
    adapt_typed_child_stages,
    normalize_execution_recommendation,
    find_existing_execution_decision,
    PHASE_IMPLEMENTATION_MARKER_RE,
)
from coding_review_agent_loop.issue_body_limits import shortened_section, shortening_notice
from coding_review_agent_loop.protocol import (
    EXECUTION_DISPOSITION_DIRECT,
    EXECUTION_DISPOSITION_PLANNING,
    ExecutionChildStage,
    validate_structured_plan_state,
)
from coding_review_agent_loop.github import IssueComment, IssueContext
from coding_review_agent_loop.issue_pr_handoff import format_issue_pr_handoff_comment
import coding_review_agent_loop.phase_progress as phase_progress_module
from coding_review_agent_loop.phase_progress import (
    StagedTopologyOutcome,
    resolve_staged_phase_progress,
)
from coding_review_agent_loop.child_topology import NeedsHumanDecision
from coding_review_agent_loop.panel_evidence import PostedRoundMetadata, _plan_subject
from coding_review_agent_loop.discuss_loop import _attach_round_metadata
from coding_review_agent_loop.execution_policy import _preflight_fresh_one_shot_recovery, _preflight_fresh_staged_topology
from coding_review_agent_loop.plan_execution import (
    _dispatch_current_decomposition_phase,
)
from coding_review_agent_loop.split_materialization import (
    MaterializedSplitChild,
    SplitMaterializationMetadata,
    format_split_materialization_summary,
)
from agent_loop_helpers import (
    FakeRunner,
    approved_plan_comments,
    child_pr_handoff_comment,
    make_config,
    phase_handoff_comment,
    pr_payload_for_state,
    staged_legacy_plan_records,
    staged_v1_recorded_plan_records,
    plan_decomposition_json,
    structured_plan_review,
    structured_plan_state,
    structured_v1_plan_state,
)
import coding_review_agent_loop.execution_policy as execution_policy
import coding_review_agent_loop.issue_implementation as issue_implementation
import coding_review_agent_loop.plan_first_loop as plan_first_loop
import coding_review_agent_loop.pr_loop as pr_loop
from agent_loop_helpers import patch_attr_in


def test_parse_plan_decomposition_accepts_agent_and_human_phases():
    parsed = parse_plan_decomposition(
        plan_decomposition_json(
            {
                "title": "Internal schema utilities",
                "scope": "Add helpers.",
                "non_goals": "No live switch.",
                "dependency_notes": "First phase.",
                "rollout_risk": "low - internal only.",
                "validation": "Run python -m pytest.",
                "parent_context": "Approved plan slice and invariant details.",
                "automation": "agent-pr",
                "depends_on": [],
            },
            {
                "title": "Manual rollout checkpoint",
                "scope": "Human validates the deployed behavior.",
                "non_goals": "No code changes.",
                "dependency_notes": "After Internal schema utilities.",
                "rollout_risk": "medium - live checkpoint.",
                "validation": "Human remark and closure required.",
                "parent_context": "Approved plan slice for the manual checkpoint.",
                "automation": "human-action",
                "depends_on": ["Internal schema utilities"],
            },
        )
    )

    assert [phase.title for phase in parsed.phases] == [
        "Internal schema utilities",
        "Manual rollout checkpoint",
    ]
    assert parsed.phases[1].automation == "human-action"
    assert parsed.phases[1].depends_on == ("Internal schema utilities",)


def test_legacy_typed_adapter_rejects_reviewed_generation_one_children():
    stage = ExecutionChildStage(
        stage_id="stage-1",
        position=1,
        title="Reviewed stage",
        summary="Audit-only recommendation stage.",
        deliverables=("A deliverable.",),
        non_goals=(),
        acceptance_criteria=("The stage is complete.",),
        depends_on_stage_ids=(),
        dependency_notes="No dependencies.",
        automation="agent-pr",
        rollout_risk="low",
        compatibility_constraints=(),
        covered_scope_item_ids=("scope-1",),
    )

    with pytest.raises(AgentLoopError, match="cannot reach the legacy typed-stage adapter"):
        adapt_typed_child_stages(
            (stage,), approved_plan="Approved plan.", plan_subject="subject"
        )


def test_fresh_recommendation_normalizer_preserves_reviewed_allocation_and_identity():
    recommendation = ExecutionStrategyRecommendation(
        strategy="staged",
        rationale="The API and its compatibility tests have a safe boundary.",
        staging_feasibility="safe",
        scope_items=(
            ExecutionScopeItem("scope-api", "Preserve the API.", ("Callers still work.",)),
            ExecutionScopeItem("scope-tests", "Cover the behavior.", ("The focused test passes.",)),
        ),
        coupling_constraints=(),
        one_shot_delivery=None,
        child_stages=(
            ExecutionChildStage(
                stage_id="stage-api",
                position=1,
                title="API change",
                summary="Implement the compatibility-preserving API change.",
                deliverables=("API implementation.",),
                non_goals=("No rollout.",),
                acceptance_criteria=("The API remains compatible.",),
                depends_on_stage_ids=(),
                dependency_notes="This is the first stage.",
                automation="agent-pr",
                rollout_risk="low",
                compatibility_constraints=("Preserve existing callers.",),
                covered_scope_item_ids=("scope-api",),
            ),
        ),
        retained_parent_work=ExecutionAllocation("none", (), (), ()),
        final_integration_work=ExecutionAllocation(
            "required", ("Compatibility tests." ,), ("The focused test passes.",), ("scope-tests",)
        ),
        caveats=("Run the focused suite.",),
    )
    plan = "Approved fresh plan."
    decomposition, retained = normalize_execution_recommendation(
        recommendation,
        approved_plan=plan,
        plan_subject="fresh-subject",
    )

    phase = decomposition.phases[0]
    assert decomposition.strategy == "staged"
    assert decomposition.topology_source == "approved-plan-v1"
    assert phase.stage_id == "stage-api"
    assert phase.position == 1
    assert phase.deliverables == ("API implementation.",)
    assert phase.non_goals_items == ("No rollout.",)
    assert phase.acceptance_criteria == ("The API remains compatible.",)
    assert phase.compatibility_constraints == ("Preserve existing callers.",)
    assert phase.covered_scope_item_ids == ("scope-api",)
    assert retained.status == "none"
    assert retained.deliverables == ()
    assert retained.covered_scope_item_ids == ()


def test_legacy_phase_identity_digest_remains_byte_stable():
    phase = PlanPhase(
        title="Legacy phase",
        scope="Keep old behavior.",
        non_goals="No new path.",
        dependency_notes="No dependencies.",
        rollout_risk="low.",
        validation="Run tests.",
        parent_context="Approved context.",
        automation="agent-pr",
        depends_on=(),
    )
    assert phase_identity(
        parent_issue=56,
        plan_hash="0123456789abcdef",
        topology_source="model",
        phase_index=1,
        phase=phase,
    ) == "445715b616bf8e71572a804c6172dc6645d2ed97d040c0be5110a60c115403fd"


def _fresh_recovery_topology(plan: str = "Approved fresh staged plan"):
    first = PlanPhase(
        title="API contract",
        scope="Implement the reviewed API contract.",
        non_goals="No rollout.",
        dependency_notes="No dependencies.",
        rollout_risk="low.",
        validation="The API contract tests pass.",
        parent_context=plan,
        automation="agent-pr",
        stage_id="stage-api",
        position=1,
        deliverables=("API contract implementation.",),
        non_goals_items=("No rollout.",),
        acceptance_criteria=("The API contract tests pass.",),
        depends_on_stage_ids=(),
        compatibility_constraints=("Keep existing callers working.",),
        covered_scope_item_ids=("scope-api",),
    )
    second = PlanPhase(
        title="Integration verification",
        scope="Verify the integrated behavior.",
        non_goals="No new API surface.",
        dependency_notes="After the API contract phase.",
        rollout_risk="medium.",
        validation="The integration tests pass.",
        parent_context=plan,
        automation="human-action",
        depends_on=("API contract",),
        stage_id="stage-integration",
        position=2,
        deliverables=("Integration verification record.",),
        non_goals_items=("No new API surface.",),
        acceptance_criteria=("The integration tests pass.",),
        depends_on_stage_ids=("stage-api",),
        compatibility_constraints=(),
        covered_scope_item_ids=("scope-integration",),
    )
    return PlanDecomposition(
        phases=(first, second),
        strategy="staged",
        topology_source="approved-plan-v1",
        execution_strategy_contract_version=1,
        recommendation_digest="recommendation-digest",
        scope_items=(
            ExecutionScopeItem("scope-api", "Implement the API.", ("The API contract tests pass.",)),
            ExecutionScopeItem(
                "scope-integration", "Verify integration.", ("The integration tests pass.",)
            ),
        ),
        retained_parent_work=ExecutionAllocation("none", (), (), ()),
        final_integration_work=ExecutionAllocation("none", (), (), ()),
    )


def _fresh_child_issue(phase: PlanPhase, plan: str, issue_number: int) -> dict[str, object]:
    plan_hash = approved_plan_hash(plan)
    identity = phase_identity(
        parent_issue=56,
        plan_hash=plan_hash,
        topology_source="approved-plan-v1",
        phase_index=phase.position or 0,
        phase=phase,
        stage_id=phase.stage_id,
        execution_strategy_contract_version=1,
    )
    body = format_phase_issue_body(
        repo="OWNER/REPO",
        parent_issue=56,
        approved_plan=plan,
        phase=phase,
        created_so_far=(),
        phase_identity_value=identity,
        topology_source="approved-plan-v1",
        phase_index=phase.position or 0,
        phase_plan_hash=plan_hash,
        strategy="staged",
        recommendation_digest="recommendation-digest",
        execution_strategy_contract_version=1,
    )
    return {
        "number": issue_number,
        "title": _phase_issue_title_for_test(56, phase),
        "url": f"https://github.com/OWNER/REPO/issues/{issue_number}",
        "body": body,
    }


def _phase_issue_title_for_test(parent_issue: int, phase: PlanPhase) -> str:
    prefix = "[Human] " if phase.automation in {"human-action", "manual-close"} else ""
    return f"{prefix}Phase {phase.position}: {phase.title} (from #{parent_issue})"


def test_fresh_child_recovery_adopts_each_matching_stage_without_unbound_phase(tmp_path):
    plan = "Approved fresh staged plan"
    topology = _fresh_recovery_topology(plan)
    candidates = [
        _fresh_child_issue(phase, plan, 100 + index)
        for index, phase in enumerate(topology.phases, start=1)
    ]
    runner = FakeRunner(search_issues_payload=candidates)

    recovered = create_decomposition_child_issues(
        runner,
        config=make_config(tmp_path),
        parent_issue=56,
        approved_plan=plan,
        decomposition=topology,
        topology_source="approved-plan-v1",
        issue_comments=(),
        mode="implement-by-phase",
        strategy="staged",
        execution_strategy_contract_version=1,
        recommendation_digest="recommendation-digest",
        preflight_only=True,
    )

    assert [item.origin for item in recovered] == ["adopted", "adopted"]
    assert [item.issue_number for item in recovered] == [101, 102]


def test_fresh_child_recovery_adopts_partial_topology_and_creates_remainder(tmp_path):
    plan = "Approved fresh staged plan"
    topology = _fresh_recovery_topology(plan)
    runner = FakeRunner(
        search_issues_payload=[_fresh_child_issue(topology.phases[0], plan, 101)],
        issue_urls=["https://github.com/OWNER/REPO/issues/102"],
    )

    recovered = create_decomposition_child_issues(
        runner,
        config=make_config(tmp_path),
        parent_issue=56,
        approved_plan=plan,
        decomposition=topology,
        topology_source="approved-plan-v1",
        issue_comments=(),
        mode="implement-by-phase",
        strategy="staged",
        execution_strategy_contract_version=1,
        recommendation_digest="recommendation-digest",
    )

    assert [item.origin for item in recovered] == ["adopted", "created"]
    assert [item.issue_number for item in recovered] == [101, 102]
    assert len(runner.issues) == 1


def test_execution_decision_format_is_reused_for_same_identity():
    from types import SimpleNamespace

    decision = ExecutionDecision(
        parent_issue=56,
        plan_hash="0123456789abcdef",
        plan_subject="subject",
        execution_strategy_contract_version=1,
        strategy="one-shot",
        topology_source="approved-plan-v1",
        recommendation_digest="digest",
        requested_policy="implement-one-shot",
        current_action="implement-one-shot",
        scope_item_ids=("scope-1",),
    )
    body = format_execution_decision(decision)
    comments = (SimpleNamespace(body=body),)

    recovered = find_existing_execution_decision(
        comments,
        parent_issue=56,
        plan_hash="0123456789abcdef",
        plan_subject="subject",
        strategy="one-shot",
        recommendation_digest="digest",
    )

    assert recovered == decision


def test_execution_decision_recovery_rejects_a_changed_parent_plan():
    from types import SimpleNamespace

    decision = ExecutionDecision(
        parent_issue=56,
        plan_hash="old-plan-hash",
        plan_subject="old-subject",
        execution_strategy_contract_version=1,
        strategy="one-shot",
        topology_source="approved-plan-v1",
        recommendation_digest="old-digest",
        requested_policy="implement-one-shot",
        current_action="implement-one-shot",
    )

    with pytest.raises(AgentLoopError, match="different approved plan hash"):
        find_existing_execution_decision(
            (SimpleNamespace(body=format_execution_decision(decision)),),
            parent_issue=56,
            plan_hash="new-plan-hash",
            plan_subject="new-subject",
            strategy="one-shot",
            recommendation_digest="new-digest",
        )


def test_execution_decision_honors_a_recorded_supersession():
    """#1087: a decision naming the unrealized one it retired keeps it retired."""
    from dataclasses import replace
    from types import SimpleNamespace

    old = ExecutionDecision(
        parent_issue=56,
        plan_hash="old-plan-hash",
        plan_subject="old-subject",
        execution_strategy_contract_version=1,
        strategy="one-shot",
        topology_source="approved-plan-v1",
        recommendation_digest="old-digest",
        requested_policy="implement-one-shot",
        current_action="implement-one-shot",
    )
    # An empty field is omitted, so records predating it stay byte-identical.
    assert "retires_plan_hashes" not in old.to_payload()
    new = replace(
        old,
        plan_hash="new-plan-hash",
        plan_subject="new-subject",
        recommendation_digest="new-digest",
        retires_plan_hashes=("old-plan-hash",),
    )
    assert new.identity() == replace(new, retires_plan_hashes=()).identity()
    body = format_execution_decision(new)
    assert "Supersedes terminal or unrealized decision(s) under plan hash old-plan-hash." in body
    comments = (
        SimpleNamespace(body=format_execution_decision(old)),
        SimpleNamespace(body=body),
    )
    kwargs = dict(
        parent_issue=56, plan_subject="new-subject", strategy="one-shot",
        recommendation_digest="new-digest",
    )

    assert find_existing_execution_decision(
        comments, plan_hash="new-plan-hash", **kwargs
    ) == new
    # The superseding decision itself is not retired: a later plan still conflicts.
    with pytest.raises(AgentLoopError, match=r"\(new-plan-hash vs later-plan-hash\)"):
        find_existing_execution_decision(comments, plan_hash="later-plan-hash", **kwargs)


def test_execution_decision_supersession_is_per_record_not_per_hash():
    """#1087: A, B retiring A, then A retiring B leaves the last A live."""
    from dataclasses import replace
    from types import SimpleNamespace

    from coding_review_agent_loop.decomposition import live_execution_decisions

    first_a = ExecutionDecision(
        parent_issue=56,
        plan_hash="plan-a",
        plan_subject="subject-a",
        execution_strategy_contract_version=1,
        strategy="one-shot",
        topology_source="approved-plan-v1",
        recommendation_digest="digest-a",
        requested_policy="implement-one-shot",
        current_action="implement-one-shot",
    )
    b = replace(
        first_a, plan_hash="plan-b", plan_subject="subject-b",
        recommendation_digest="digest-b", retires_plan_hashes=("plan-a",),
    )
    second_a = replace(first_a, retires_plan_hashes=("plan-b",))
    comments = tuple(
        SimpleNamespace(body=format_execution_decision(item))
        for item in (first_a, b, second_a)
    )

    assert live_execution_decisions(comments, parent_issue=56) == (second_a,)
    assert find_existing_execution_decision(
        comments, parent_issue=56, plan_hash="plan-a", plan_subject="subject-a",
        strategy="one-shot", recommendation_digest="digest-a",
    ) == second_a
    # The re-approved A is live, so a later plan C conflicts with it.
    with pytest.raises(AgentLoopError, match=r"\(plan-a vs plan-c\)"):
        find_existing_execution_decision(
            comments, parent_issue=56, plan_hash="plan-c", plan_subject="subject-c",
            strategy="one-shot", recommendation_digest="digest-c",
        )


def _parent_recovery_record(kind: str) -> str:
    old_plan_hash = "old-plan-hash"
    phase = _phase("Recorded stage")
    created = CreatedPhaseIssue(
        phase=phase,
        issue_url="https://github.com/OWNER/REPO/issues/101",
        issue_number=101,
    )
    if kind == "summary":
        return format_decomposition_parent_summary(
            parent_issue=56,
            mode="decompose-only",
            plan_hash=old_plan_hash,
            created=(created,),
            topology_source="model",
        )
    if kind == "checkpoint":
        return format_topology_checkpoint(
            TopologyCheckpoint(
                parent_issue=56,
                plan_hash=old_plan_hash,
                mode="decompose-only",
                topology_source="model",
                phases=(phase,),
            )
        )
    if kind == "phase-handoff":
        return format_phase_implementation_handoff_comment(
            parent_issue=56,
            mode="implement-by-phase",
            plan_hash=old_plan_hash,
            phase_index=1,
            created=created,
        )
    raise AssertionError(f"unknown recovery record kind: {kind}")


@pytest.mark.parametrize("record_kind", ["summary", "checkpoint", "phase-handoff"])
def test_fresh_staged_preflight_inventories_record_only_parent_state_before_writes(
    tmp_path, record_kind
):
    plan = "Approved fresh staged plan"
    topology = _fresh_recovery_topology(plan)
    context = IssueContext(
        number=56,
        repo="OWNER/REPO",
        title="Issue",
        body="Body",
        url="https://github.com/OWNER/REPO/issues/56",
        comments=(IssueComment(author="bot", created_at=None, body=_parent_recovery_record(record_kind)),),
    )
    runner = FakeRunner()

    with pytest.raises(AgentLoopError, match="recorded topology|handoff|record-only"):
        _preflight_fresh_staged_topology(
            runner,
            issue_number=56,
            approved_plan=plan,
            config=make_config(tmp_path),
            issue_context=context,
            mode="decompose-only",
            normalized_topology=(topology, RetainedParentScope(
                plan_subject=_plan_subject(plan), plan_hash=approved_plan_hash(plan), excerpt=plan,
                status="none",
            )),
        )

    assert runner.comments == []
    assert runner.issues == []


@pytest.mark.parametrize("record_kind", ["summary", "checkpoint", "phase-handoff"])
def test_fresh_one_shot_preflight_inventories_record_only_parent_state_before_writes(
    tmp_path, record_kind
):
    plan = structured_v1_plan_state()
    recommendation = validate_structured_plan_state(plan).execution_recommendation
    assert recommendation is not None
    context = IssueContext(
        number=56,
        repo="OWNER/REPO",
        title="Issue",
        body="Body",
        url="https://github.com/OWNER/REPO/issues/56",
        comments=(IssueComment(author="bot", created_at=None, body=_parent_recovery_record(record_kind)),),
    )
    runner = FakeRunner()

    with pytest.raises(AgentLoopError, match="existing|recorded topology"):
        _preflight_fresh_one_shot_recovery(
            runner,
            issue_number=56,
            approved_plan=plan,
            config=make_config(tmp_path),
            issue_context=context,
            recommendation=recommendation,
        )

    assert runner.comments == []
    assert runner.issues == []


@pytest.mark.parametrize("split_state", ["materialized", "orphan-child"])
def test_fresh_one_shot_preflight_rejects_existing_split_state_before_writes(
    tmp_path, split_state
):
    plan = structured_v1_plan_state()
    from coding_review_agent_loop.protocol import validate_structured_plan_state

    recommendation = validate_structured_plan_state(plan).execution_recommendation
    assert recommendation is not None
    if split_state == "materialized":
        split_body = format_split_materialization_summary(
            parent_issue=56,
            metadata=SplitMaterializationMetadata(
                parent_issue=56,
                subject="split subject",
                children=(
                    MaterializedSplitChild(
                        title="Existing split stage",
                        key="a" * 64,
                        url="https://github.com/OWNER/REPO/issues/99",
                        number=99,
                        origin="created",
                    ),
                ),
            ),
        )
        comments = (IssueComment(author="bot", created_at=None, body=split_body),)
        runner = FakeRunner()
    else:
        comments = ()
        runner = FakeRunner(
            search_issues_payload=[
                [
                    {
                        "number": 99,
                        "title": "[#56 stage] Existing split stage",
                        "url": "https://github.com/OWNER/REPO/issues/99",
                        "body": "",
                    }
                ]
            ]
        )
    context = IssueContext(
        number=56,
        repo="OWNER/REPO",
        title="Issue",
        body="Issue body",
        url="https://github.com/OWNER/REPO/issues/56",
        comments=comments,
    )

    with pytest.raises(AgentLoopError, match="existing split"):
        _preflight_fresh_one_shot_recovery(
            runner,
            issue_number=56,
            approved_plan=plan,
            config=make_config(tmp_path),
            issue_context=context,
            recommendation=recommendation,
        )

    assert runner.comments == []
    assert runner.issues == []


def test_fresh_parent_summary_round_trips_final_integration_obligation():
    phase = PlanPhase(
        title="First stage",
        scope="Deliver the first stage.",
        non_goals="No final integration.",
        dependency_notes="No dependencies.",
        rollout_risk="low",
        validation="The first stage passes.",
        parent_context="Approved parent plan.",
        automation="agent-pr",
        stage_id="stage-1",
        position=1,
        deliverables=("First stage.",),
        non_goals_items=("No final integration.",),
        acceptance_criteria=("The first stage passes.",),
        covered_scope_item_ids=("scope-1",),
    )
    final = ExecutionAllocation(
        "required",
        ("Run the final integration verification.",),
        ("The integrated behavior passes.",),
        ("scope-final",),
    )
    body = format_decomposition_parent_summary(
        parent_issue=56,
        mode="implement-by-phase",
        plan_hash="a" * 16,
        created=(CreatedPhaseIssue(phase=phase, issue_url="https://example/issues/99", issue_number=99),),
        topology_source="approved-plan-v1",
        retained_parent_scope=RetainedParentScope(
            plan_subject="b" * 64,
            plan_hash="a" * 16,
            excerpt="Approved parent plan.",
            status="none",
        ),
        final_integration_work=final,
        strategy="staged",
        execution_strategy_contract_version=1,
        recommendation_digest="c" * 64,
        plan_subject="b" * 64,
    )
    restored = find_existing_decomposition(
        [IssueComment(author="bot", created_at=None, body=body)],
        parent_issue=56,
        plan_hash="a" * 16,
    )
    assert restored is not None
    assert restored.final_integration_work == final
    assert "## Final integration work" in body
    assert "scope-final" in body


def test_fresh_plan_decomposition_requires_architecture_impact():
    payload = plan_decomposition_json(
        {
            "title": "Internal schema utilities",
            "scope": "Add helpers.",
            "non_goals": "No live switch.",
            "dependency_notes": "First phase.",
            "rollout_risk": "low - internal only.",
            "validation": "Run python -m pytest.",
            "parent_context": "Approved plan slice and invariant details.",
            "automation": "agent-pr",
            "depends_on": [],
        }
    )
    payload_dict = json.loads(payload)
    payload_dict.pop("architecture_impact")
    payload_without_impact = json.dumps(payload_dict)
    # An absent required assessment is a field-scope defect (#925): the
    # decomposition parses, carrying an unsatisfied contract for the seam.
    parsed = parse_plan_decomposition(
        payload_without_impact, required_architecture_impact_contract=1
    )
    assert parsed.architecture_impact is None
    assert parsed.architecture_impact_contract.required is True
    assert parsed.architecture_impact_contract.satisfied is False

def test_parse_plan_decomposition_accepts_normalized_earlier_phase_dependency():
    parsed = parse_plan_decomposition(
        plan_decomposition_json(
            {
                "title": "Internal schema utilities",
                "scope": "Add helpers.",
                "non_goals": "No live switch.",
                "dependency_notes": "First phase.",
                "rollout_risk": "low - internal only.",
                "validation": "Run python -m pytest.",
                "parent_context": "Approved plan slice and invariant details.",
                "automation": "agent-pr",
                "depends_on": [],
            },
            {
                "title": "Manual rollout checkpoint",
                "scope": "Human validates the deployed behavior.",
                "non_goals": "No code changes.",
                "dependency_notes": "After Internal schema utilities.",
                "rollout_risk": "medium - live checkpoint.",
                "validation": "Human remark and closure required.",
                "parent_context": "Approved plan slice for the manual checkpoint.",
                "automation": "human-action",
                "depends_on": ["  internal   SCHEMA utilities  "],
            },
        )
    )

    assert parsed.phases[1].depends_on == ("internal   SCHEMA utilities",)

def test_parse_plan_decomposition_rejects_self_dependency():
    phase = {
        "title": "Internal schema utilities",
        "scope": "Add helpers.",
        "non_goals": "No live switch.",
        "dependency_notes": "First phase.",
        "rollout_risk": "low - internal only.",
        "validation": "Run python -m pytest.",
        "parent_context": "Approved plan slice and invariant details.",
        "automation": "agent-pr",
        "depends_on": ["Internal schema utilities"],
    }

    with pytest.raises(AgentLoopError, match="cannot depend on itself"):
        parse_plan_decomposition(plan_decomposition_json(phase))

def test_parse_plan_decomposition_rejects_forward_dependency():
    first_phase = {
        "title": "Internal schema utilities",
        "scope": "Add helpers.",
        "non_goals": "No live switch.",
        "dependency_notes": "First phase.",
        "rollout_risk": "low - internal only.",
        "validation": "Run python -m pytest.",
        "parent_context": "Approved plan slice and invariant details.",
        "automation": "agent-pr",
        "depends_on": ["Manual rollout checkpoint"],
    }
    second_phase = {
        "title": "Manual rollout checkpoint",
        "scope": "Human validates the deployed behavior.",
        "non_goals": "No code changes.",
        "dependency_notes": "After Internal schema utilities.",
        "rollout_risk": "medium - live checkpoint.",
        "validation": "Human remark and closure required.",
        "parent_context": "Approved plan slice for the manual checkpoint.",
        "automation": "human-action",
        "depends_on": [],
    }

    with pytest.raises(AgentLoopError, match="dependencies must reference an earlier phase"):
        parse_plan_decomposition(plan_decomposition_json(first_phase, second_phase))

@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda phase: phase.pop("parent_context"), "parent_context"),
        (lambda phase: phase.pop("rollout_risk"), "rollout_risk"),
        (lambda phase: phase.pop("validation"), "validation"),
        (lambda phase: phase.__setitem__("automation", "robot"), "invalid automation"),
        (lambda phase: phase.__setitem__("depends_on", ["Missing phase"]), "unknown phase"),
    ],
)
def test_parse_plan_decomposition_rejects_invalid_phase_fields(mutate, message):
    phase = {
        "title": "Internal schema utilities",
        "scope": "Add helpers.",
        "non_goals": "No live switch.",
        "dependency_notes": "First phase.",
        "rollout_risk": "low - internal only.",
        "validation": "Run python -m pytest.",
        "parent_context": "Approved plan slice and invariant details.",
        "automation": "agent-pr",
        "depends_on": [],
    }
    mutate(phase)

    with pytest.raises(AgentLoopError, match=message):
        parse_plan_decomposition(plan_decomposition_json(phase))

def test_parse_plan_decomposition_rejects_duplicates_but_leaves_cap_to_preflight():
    phase = {
        "title": "Repeated phase",
        "scope": "Add helpers.",
        "non_goals": "No live switch.",
        "dependency_notes": "First phase.",
        "rollout_risk": "low - internal only.",
        "validation": "Run python -m pytest.",
        "parent_context": "Approved plan slice and invariant details.",
        "automation": "agent-pr",
        "depends_on": [],
    }
    with pytest.raises(AgentLoopError, match="duplicate phase title"):
        parse_plan_decomposition(plan_decomposition_json(phase, dict(phase)))

    phases = [dict(phase, title=f"Phase {index}") for index in range(DEFAULT_FLAT_CHILD_LIMIT + 1)]
    parsed = parse_plan_decomposition(plan_decomposition_json(*phases))
    assert len(parsed.phases) == DEFAULT_FLAT_CHILD_LIMIT + 1


def _phase(title: str, *, depends_on: tuple[str, ...] = ()) -> PlanPhase:
    return PlanPhase(
        title=title,
        scope=f"Implement {title}.",
        non_goals="No unrelated changes.",
        dependency_notes="Follow the parent plan.",
        rollout_risk="low.",
        validation="Run focused tests.",
        parent_context="Approved parent constraints.",
        automation="agent-pr",
        depends_on=depends_on,
    )


def test_format_phase_body_points_to_parent_for_complete_constraints():
    body = format_phase_issue_body(
        repo="OWNER/REPO",
        parent_issue=56,
        approved_plan="The complete approved plan.",
        phase=_phase("Model-selected phase"),
        created_so_far=(),
    )

    assert "The linked parent issue is the source of truth" in body
    assert "complete historical constraint context" not in body


def test_child_disposition_persistence_is_optional_and_legacy_stable():
    legacy = dataclasses.replace(_phase("Disposition phase"), stage_id="stage-one", position=1)
    legacy_payload = _fresh_phase_payload(legacy)
    assert legacy_payload == {
        "stage_id": "stage-one",
        "position": 1,
        "title": "Disposition phase",
        "summary": "Implement Disposition phase.",
        "deliverables": [],
        "non_goals": [],
        "acceptance_criteria": [],
        "depends_on_stage_ids": [],
        "dependency_notes": "Follow the parent plan.",
        "automation": "agent-pr",
        "rollout_risk": "low.",
        "compatibility_constraints": [],
        "covered_scope_item_ids": [],
        "parent_context": "Approved parent constraints.",
    }
    restored_legacy = _phase_from_payload(legacy_payload, fresh=True)
    assert restored_legacy.execution_disposition is None
    assert _fresh_phase_payload(restored_legacy) == legacy_payload
    # Pin the pre-disposition phase identity: the additive field must not
    # perturb already-recorded checkpoints that do not carry it.
    legacy_identity = phase_identity(
        parent_issue=55,
        plan_hash="parent-plan",
        topology_source="approved-plan-v1",
        phase_index=1,
        phase=legacy,
        stage_id="stage-one",
        execution_strategy_contract_version=1,
    )
    assert legacy_identity == "b4ccf9463522f008bfe7a70758f66710fd1491af8141f7bfc18196237aa3dd03"
    assert legacy_identity == phase_identity(
        parent_issue=55,
        plan_hash="parent-plan",
        topology_source="approved-plan-v1",
        phase_index=1,
        phase=dataclasses.replace(legacy, execution_disposition=None),
        stage_id="stage-one",
        execution_strategy_contract_version=1,
    )

    planning = dataclasses.replace(
        legacy,
        execution_disposition=EXECUTION_DISPOSITION_PLANNING,
        disposition_rationale="Resolve the remaining design choice first.",
        unresolved_design_decisions=("Choose the storage representation.",),
    )
    planning_payload = _fresh_phase_payload(planning)
    assert planning_payload["execution_disposition"] == {
        "disposition": EXECUTION_DISPOSITION_PLANNING,
        "rationale": planning.disposition_rationale,
        "unresolved_design_decisions": list(planning.unresolved_design_decisions),
    }
    restored_planning = _phase_from_payload(planning_payload, fresh=True)
    assert restored_planning.execution_disposition == EXECUTION_DISPOSITION_PLANNING
    assert restored_planning.disposition_rationale == planning.disposition_rationale
    assert restored_planning.unresolved_design_decisions == planning.unresolved_design_decisions
    assert _fresh_phase_payload(restored_planning) == planning_payload

    decomposition_metadata = DecompositionMetadata(
        parent_issue=55,
        plan_hash="parent-plan",
        mode="implement-by-phase",
        phase_count=2,
        phase_titles=("Direct child", "Planning child"),
        automation=("agent-pr", "agent-pr"),
        children=(("Direct child", "direct-url", 56), ("Planning child", "plan-url", 57)),
        topology_source="approved-plan-v1",
        final_integration_work=ExecutionAllocation("none", (), (), ()),
        strategy="staged",
        execution_strategy_contract_version=1,
        recommendation_digest="r" * 64,
        plan_subject="s" * 64,
        stage_ids=("stage-one", "stage-two"),
        phase_identities=("identity-one", "identity-two"),
        dispositions=(EXECUTION_DISPOSITION_DIRECT, EXECUTION_DISPOSITION_PLANNING),
    )
    assert _decode_metadata(_encode_metadata(decomposition_metadata)) == decomposition_metadata
    legacy_metadata = dataclasses.replace(decomposition_metadata, dispositions=())
    encoded_legacy_metadata = _encode_metadata(legacy_metadata)
    assert "dispositions" not in _decode_json_payload(
        encoded_legacy_metadata, marker_name="AGENT_PLAN_DECOMPOSITION"
    )
    assert _decode_metadata(encoded_legacy_metadata) == legacy_metadata

    metadata = PhaseImplementationHandoffMetadata(
        parent_issue=55,
        plan_hash="parent-plan",
        mode="implement-by-phase",
        phase_index=1,
        phase_title=legacy.title,
        automation="agent-pr",
        child_issue_number=56,
        child_issue_url="https://github.com/OWNER/REPO/issues/56",
        strategy="staged",
        topology_source="approved-plan-v1",
        execution_strategy_contract_version=1,
        recommendation_digest="r" * 64,
        stage_id="stage-one",
        plan_subject="s" * 64,
        execution_disposition=EXECUTION_DISPOSITION_PLANNING,
        override_digest="d" * 64,
    )
    assert _decode_phase_implementation_handoff_metadata(
        _encode_phase_implementation_handoff_metadata(metadata)
    ) == metadata
    legacy_handoff = dataclasses.replace(
        metadata, execution_disposition=None, override_digest=None
    )
    decoded_legacy = _decode_phase_implementation_handoff_metadata(
        _encode_phase_implementation_handoff_metadata(legacy_handoff)
    )
    assert decoded_legacy == legacy_handoff
    assert handoff_effective_disposition(decoded_legacy) == EXECUTION_DISPOSITION_DIRECT


def test_child_disposition_digest_and_issue_instructions_are_canonical():
    payload = {
        "kind": "child-execution-disposition-override",
        "schema_version": 1,
        "parent_issue": 55,
        "plan_hash": "parent-plan",
        "stage_id": "stage-one",
        "disposition": EXECUTION_DISPOSITION_PLANNING,
        "rationale": "Require reviewed design decisions.",
    }
    assert child_disposition_override_digest(payload) == child_disposition_override_digest(
        dict(reversed(tuple(payload.items())))
    )
    direct = dataclasses.replace(
        _phase("Direct child"), execution_disposition=EXECUTION_DISPOSITION_DIRECT
    )
    planning = dataclasses.replace(
        _phase("Planning child"), execution_disposition=EXECUTION_DISPOSITION_PLANNING
    )
    direct_body = format_phase_issue_body(
        repo="OWNER/REPO", parent_issue=55, approved_plan="Parent plan",
        phase=direct, created_so_far=(),
    )
    planning_body = format_phase_issue_body(
        repo="OWNER/REPO", parent_issue=55, approved_plan="Parent plan",
        phase=planning, created_so_far=(),
    )
    assert "implementation-ready" in direct_body
    assert "do not run it with `--plan-first`" in direct_body
    assert "requires its own reviewed plan" in planning_body
    assert "--plan-first --plan-execution-mode auto" in planning_body


def test_topology_checkpoint_stores_shared_context_once_and_round_trips(tmp_path):
    excerpt = "Approved parent constraints.\n" + ("constraint detail\n" * 500)
    phases = tuple(
        PlanPhase(
            title=f"Stage {index}",
            scope=f"Implement stage {index}.",
            non_goals="No unrelated changes.",
            dependency_notes="Follow the parent plan.",
            rollout_risk="low.",
            validation="Run focused tests.",
            parent_context=excerpt,
            automation="agent-pr",
            depends_on=(),
        )
        for index in range(13)
    )
    checkpoint = TopologyCheckpoint(
        parent_issue=56,
        plan_hash="plan-hash",
        mode="decompose-only",
        topology_source="typed",
        phases=phases,
        retained_parent_scope=RetainedParentScope(
            plan_subject="Primary scope",
            plan_hash="plan-hash",
            excerpt=excerpt,
        ),
        architecture_identity={"repository": "OWNER/REPO", "revision": "abc"},
        architecture_impact={
            "status": "unchanged", "rationale": "No architectural contract changed.",
        },
        architecture_contract_version=1,
    )

    body = format_topology_checkpoint(checkpoint)
    restored = find_existing_topology_checkpoint(
        (IssueComment(author="bot", created_at=None, body=body),),
        parent_issue=56,
        plan_hash="plan-hash",
        mode="decompose-only",
    )

    assert len(body) < 60000
    assert "constraint detail" not in body
    assert restored is not None
    assert restored.phases == checkpoint.phases
    assert restored.architecture_identity == checkpoint.architecture_identity
    assert restored.architecture_impact is not None
    assert restored.architecture_impact["status"] == "unchanged"
    assert restored.architecture_contract_version == 1


def test_topology_checkpoint_sanitizes_agent_impact_before_serialization():
    checkpoint = TopologyCheckpoint(
        parent_issue=56,
        plan_hash="plan-hash",
        mode="decompose-only",
        topology_source="model",
        phases=(_phase("Stage"),),
        architecture_impact={
            "status": "unchanged",
            "rationale": "The contract changed. <!-- AGENT_LOOP_SIDECAR: eyJ4IjoxfQ== -->",
            "affected_components": ["worker <!-- AGENT_PLAN_PHASE_IDENTITY: eyJ4IjoxfQ== -->"],
            "canonical_document_path": "docs/ARCHITECTURE.md",
        },
        architecture_contract_version=1,
    )

    body = format_topology_checkpoint(checkpoint)
    assert "<!-- AGENT_LOOP_SIDECAR:" not in body
    assert "<!-- AGENT_PLAN_PHASE_IDENTITY:" not in body
    restored = find_existing_topology_checkpoint(
        (IssueComment(author="bot", created_at=None, body=body),),
        parent_issue=56,
        plan_hash="plan-hash",
        mode="decompose-only",
    )
    assert restored is not None
    assert "AGENT_LOOP_SIDECAR" not in str(restored.architecture_impact)
    assert "AGENT_PLAN_PHASE_IDENTITY" not in str(restored.architecture_impact)


def test_dry_run_decomposition_previews_dependency_phases_without_issue_numbers(tmp_path):
    phases = parse_plan_decomposition(
        plan_decomposition_json(
            {
                "title": "First phase",
                "scope": "First.",
                "non_goals": "None.",
                "dependency_notes": "First.",
                "rollout_risk": "low.",
                "validation": "Tests.",
                "parent_context": "Context.",
                "automation": "agent-pr",
                "depends_on": [],
            },
            {
                "title": "Second phase",
                "scope": "Second.",
                "non_goals": "None.",
                "dependency_notes": "After first.",
                "rollout_risk": "low.",
                "validation": "Tests.",
                "parent_context": "Context.",
                "automation": "agent-pr",
                "depends_on": ["First phase"],
            },
        )
    )
    runner = FakeRunner()

    created = create_decomposition_child_issues(
        runner,
        config=make_config(tmp_path, dry_run=True),
        parent_issue=56,
        approved_plan="approved plan",
        decomposition=phases,
    )

    assert len(created) == 2
    assert all(item.issue_url is None and item.issue_number is None for item in created)
    assert len(runner.issues) == 2
    assert runner.comments == []


def test_decomposition_preflight_counts_split_children_toward_shared_limit(tmp_path):
    existing_children = [
        {
            "number": 100 + index,
            "title": f"[#56 stage] Existing {index}",
            "url": f"https://github.com/OWNER/REPO/issues/{100 + index}",
            "body": f"Part of #56\n<!-- AGENT_SPLIT_CHILD: parent=56 key={index + 1:064x} -->",
        }
        for index in range(DEFAULT_FLAT_CHILD_LIMIT)
    ]
    runner = FakeRunner(search_issues_payload=existing_children)

    decision = create_decomposition_child_issues(
        runner,
        config=make_config(tmp_path),
        parent_issue=56,
        approved_plan="approved plan",
        decomposition=PlanDecomposition(phases=(_phase("New phase"),)),
    )

    assert isinstance(decision, NeedsHumanDecision)
    assert decision.recognized_existing_count == DEFAULT_FLAT_CHILD_LIMIT
    assert decision.projected_total == DEFAULT_FLAT_CHILD_LIMIT + 1
    assert runner.issues == []
    assert runner.comments == []


def test_decomposition_adopts_closed_exact_identity(tmp_path):
    phase = _phase("Schema helpers")
    plan = "approved plan"
    identity = phase_identity(
        parent_issue=56,
        plan_hash=approved_plan_hash(plan),
        topology_source="model",
        phase_index=1,
        phase=phase,
    )
    body = format_phase_issue_body(
        repo="OWNER/REPO",
        parent_issue=56,
        approved_plan=plan,
        phase=phase,
        created_so_far=(),
        phase_identity_value=identity,
        topology_source="model",
        phase_index=1,
        phase_plan_hash=approved_plan_hash(plan),
    )
    runner = FakeRunner(
        search_issues_payload=[
            {
                "number": 101,
                "title": "Phase 1: Schema helpers (from #56)",
                "url": "https://github.com/OWNER/REPO/issues/101",
                "body": body,
                "state": "closed",
            }
        ]
    )

    created = create_decomposition_child_issues(
        runner,
        config=make_config(tmp_path),
        parent_issue=56,
        approved_plan=plan,
        decomposition=PlanDecomposition(phases=(phase,)),
    )

    assert created[0].origin == "adopted"
    assert created[0].issue_number == 101
    assert runner.issues == []


def test_decomposition_rejects_ambiguous_exact_identity_before_checkpoint(tmp_path):
    phase = _phase("Schema helpers")
    plan = "approved plan"
    identity = phase_identity(
        parent_issue=56,
        plan_hash=approved_plan_hash(plan),
        topology_source="model",
        phase_index=1,
        phase=phase,
    )
    body = format_phase_issue_body(
        repo="OWNER/REPO",
        parent_issue=56,
        approved_plan=plan,
        phase=phase,
        created_so_far=(),
        phase_identity_value=identity,
        topology_source="model",
        phase_index=1,
        phase_plan_hash=approved_plan_hash(plan),
    )
    runner = FakeRunner(search_issues_payload=[
        {"number": 101, "title": "Phase 1: Schema helpers (from #56)", "url": "u101", "body": body},
        {"number": 102, "title": "Phase 1: Schema helpers (from #56)", "url": "u102", "body": body},
    ])

    with pytest.raises(AgentLoopError, match="Ambiguous decomposition recovery"):
        create_decomposition_child_issues(
            runner,
            config=make_config(tmp_path),
            parent_issue=56,
            approved_plan=plan,
            decomposition=PlanDecomposition(phases=(phase,)),
        )
    assert runner.issues == []
    assert runner.comments == []


def test_decomposition_partial_create_recovers_from_checkpoint_and_identity(tmp_path, monkeypatch):
    phases = parse_plan_decomposition(
        plan_decomposition_json(
            {
                "title": "First phase",
                "scope": "First.",
                "non_goals": "None.",
                "dependency_notes": "First.",
                "rollout_risk": "low.",
                "validation": "Tests.",
                "parent_context": "Context.",
                "automation": "agent-pr",
                "depends_on": [],
            },
            {
                "title": "Second phase",
                "scope": "Second.",
                "non_goals": "None.",
                "dependency_notes": "Second.",
                "rollout_risk": "low.",
                "validation": "Tests.",
                "parent_context": "Context.",
                "automation": "agent-pr",
                "depends_on": [],
            },
        )
    )
    plan = "approved plan"
    runner = FakeRunner(
        issue_urls=[
            "https://github.com/OWNER/REPO/issues/101",
            "https://github.com/OWNER/REPO/issues/102",
        ],
        search_issues_payload=[[]],
    )
    config = make_config(tmp_path)
    original_create = __import__(
        "coding_review_agent_loop.decomposition", fromlist=["create_issue"]
    ).create_issue
    calls = {"count": 0}

    def fail_after_first(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise AgentLoopError("simulated create failure")
        return original_create(*args, **kwargs)

    import coding_review_agent_loop.decomposition as decomp

    monkeypatch.setattr(decomp, "create_issue", fail_after_first)
    with pytest.raises(AgentLoopError, match="simulated create failure"):
        create_decomposition_child_issues(
            runner,
            config=config,
            parent_issue=56,
            approved_plan=plan,
            decomposition=phases,
        )
    assert len(runner.issues) == 1
    checkpoint_comments = tuple(
        IssueComment(author="bot", created_at=None, body=comment["body"])
        for comment in runner.issue_comments
    )
    first_identity = phase_identity(
        parent_issue=56,
        plan_hash=approved_plan_hash(plan),
        topology_source="model",
        phase_index=1,
        phase=phases.phases[0],
    )
    first_body = format_phase_issue_body(
        repo="OWNER/REPO",
        parent_issue=56,
        approved_plan=plan,
        phase=phases.phases[0],
        created_so_far=(),
        phase_identity_value=first_identity,
        topology_source="model",
        phase_index=1,
        phase_plan_hash=approved_plan_hash(plan),
    )
    runner.search_issues_payload = [{
        "number": 101,
        "title": "Phase 1: First phase (from #56)",
        "url": "https://github.com/OWNER/REPO/issues/101",
        "body": first_body,
    }]
    monkeypatch.setattr(decomp, "create_issue", original_create)

    resumed = create_decomposition_child_issues(
        runner,
        config=config,
        parent_issue=56,
        approved_plan=plan,
        decomposition=phases,
        issue_comments=checkpoint_comments,
    )

    assert [item.origin for item in resumed] == ["adopted", "created"]
    assert [item.issue_number for item in resumed] == [101, 102]
    assert len(runner.issues) == 2
    assert sum("Topology checkpoint recorded" in comment for comment in runner.comments) == 1


def test_typed_decompose_only_materializes_one_thirteen_stage_topology(tmp_path):
    stages = [
        {"title": f"Backend stage {index}", "summary": f"Backend work {index}."}
        for index in range(8)
    ] + [
        {"title": f"Frontend stage {index}", "summary": f"Frontend work {index}."}
        for index in range(5)
    ]
    runner = FakeRunner(
        claude_outputs=[structured_plan_state(summary="Primary approved scope", child_stages=stages)],
        codex_outputs=[structured_plan_review(state="approved")],
        issue_urls=[f"https://github.com/OWNER/REPO/issues/{100 + index}" for index in range(13)],
    )
    config = make_config(tmp_path, plan_execution_mode="decompose-only")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    assert len(runner.issues) == 13
    assert len([cmd for cmd, _cwd in runner.commands if cmd[:1] == ["claude"]]) == 1
    assert not any("AGENT_TYPED_PLAN_STAGES" in issue["body"] for issue in runner.issues)
    assert "Retained parent scope" in runner.comments[-1]


def test_decomposition_preflights_last_unsafe_phase_before_any_write(tmp_path):
    phases = parse_plan_decomposition(
        plan_decomposition_json(
            {
                "title": "Safe phase",
                "scope": "Safe.",
                "non_goals": "None.",
                "dependency_notes": "None.",
                "rollout_risk": "low.",
                "validation": "Tests.",
                "parent_context": "Context.",
                "automation": "agent-pr",
                "depends_on": [],
            },
            {
                "title": "Unsafe phase",
                "scope": "Contains <!-- AGENT_TYPED_PLAN_STAGES: historical -->",
                "non_goals": "None.",
                "dependency_notes": "None.",
                "rollout_risk": "low.",
                "validation": "Tests.",
                "parent_context": "Context.",
                "automation": "agent-pr",
                "depends_on": [],
            },
        )
    )
    runner = FakeRunner(issue_urls=["https://github.com/OWNER/REPO/issues/101"])
    with pytest.raises(AgentLoopError, match="marker set mismatch"):
        create_decomposition_child_issues(
            runner,
            config=make_config(tmp_path),
            parent_issue=56,
            approved_plan="approved plan",
            decomposition=phases,
        )
    assert runner.issues == []
    assert runner.comments == []

def test_issue_loop_plan_first_decompose_only_summarizes_instead_of_filing_plan_followups(tmp_path):
    runner = FakeRunner(
        claude_outputs=[
            structured_plan_state(summary="Split the implementation into phases."),
            plan_decomposition_json(
                {
                    "title": "Schema helpers",
                    "scope": "Add parser dataclasses and tests.",
                    "non_goals": "No live orchestrator switch.",
                    "dependency_notes": "First phase; no dependencies.",
                    "rollout_risk": "low - internal only.",
                    "validation": "Run python -m pytest tests/test_agent_loop.py.",
                    "parent_context": "Approved plan slice: add schema helpers and preserve behavior.",
                    "automation": "agent-pr",
                    "depends_on": [],
                }
            ),
        ],
        codex_outputs=[
            structured_plan_review(
                state="approved",
                future_followups=["Add a later cleanup to dedupe shared prompt rendering."],
            ),
        ],
        issue_urls=["https://github.com/OWNER/REPO/issues/101"],
    )
    config = make_config(
        tmp_path,
        approved_followups="issue",
        plan_execution_mode="decompose-only",
    )

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    assert len(runner.issues) == 1
    assert runner.issues[0]["title"] == "Phase 1: Schema helpers (from #56)"
    assert not any(
        issue["title"].startswith("Follow up future plan-review note:")
        for issue in runner.issues
    )
    planning_summary = runner.comments[2]
    assert planning_summary.startswith("Planning complete for issue #56.")
    assert "Approved plan future follow-ups:" in planning_summary
    assert "Add a later cleanup to dedupe shared prompt rendering." in planning_summary
    assert "Filed future follow-up issues:" not in planning_summary
    assert "mode=summarize" in planning_summary
    assert "mode=issue" not in planning_summary

@pytest.mark.parametrize("additional_closing_ids", [None, []])
def test_issue_loop_plan_first_decompose_only_creates_child_issues(tmp_path, additional_closing_ids):
    plan = structured_plan_state(summary="Add schema helpers.")
    if additional_closing_ids is not None:
        payload, end = json.JSONDecoder().raw_decode(plan)
        payload["additional_closing_issue_ids"] = additional_closing_ids
        plan = json.dumps(payload) + plan[end:]
    runner = FakeRunner(
        claude_outputs=[
            plan,
            plan_decomposition_json(
                {
                    "title": "Schema helpers",
                    "scope": "Add parser dataclasses and tests.",
                    "non_goals": "No live orchestrator switch.",
                    "dependency_notes": "First phase; no dependencies.",
                    "rollout_risk": "low - internal only.",
                    "validation": "Run python -m pytest tests/test_agent_loop.py.",
                    "parent_context": "Approved plan slice: add schema helpers and preserve behavior.",
                    "automation": "agent-pr",
                    "depends_on": [],
                },
                {
                    "title": "Human rollout checkpoint",
                    "scope": "Human validates rollout readiness.",
                    "non_goals": "No code changes.",
                    "dependency_notes": "Depends on Schema helpers.",
                    "rollout_risk": "medium - manual checkpoint.",
                    "validation": "Human must add a remark and close the issue.",
                    "parent_context": "Approved plan slice: stop for human validation.",
                    "automation": "manual-close",
                    "depends_on": ["Schema helpers"],
                },
            ),
        ],
        codex_outputs=[
            "Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex",
        ],
        issue_urls=[
            "https://github.com/OWNER/REPO/issues/101",
            "https://github.com/OWNER/REPO/issues/102",
        ],
    )
    config = make_config(tmp_path, plan_execution_mode="decompose-only")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    assert len(runner.issues) == 2
    assert runner.issues[0]["title"] == "Phase 1: Schema helpers (from #56)"
    assert "Run `agent-loop issue <this issue number>`" in runner.issues[0]["body"]
    assert "Approved plan slice: add schema helpers" in runner.issues[0]["body"]
    assert runner.issues[1]["title"] == "[Human] Phase 2: Human rollout checkpoint (from #56)"
    assert "depends on #101: Schema helpers" in runner.issues[1]["body"]
    assert "human should add the required remark/update and close this issue" in runner.issues[1]["body"]
    summary = runner.comments[-1]
    assert summary.startswith("Approved plan decomposed for issue #56.")
    assert "Every phase above has a GitHub child issue" in summary
    assert "<!-- AGENT_PLAN_DECOMPOSITION:" in summary
    assert not any(cmd[:3] == ["gh", "pr", "view"] for cmd, _cwd in runner.commands)


@pytest.mark.parametrize("mode", ["decompose-only", "implement-by-phase"])
@pytest.mark.parametrize("source", ["plan", "cli"])
def test_issue_loop_split_rejects_nonempty_closing_ids_before_materialization(tmp_path, mode, source):
    plan = structured_plan_state(summary="Add schema helpers.")
    payload, end = json.JSONDecoder().raw_decode(plan)
    payload["additional_closing_issue_ids"] = [99] if source == "plan" else []
    plan = json.dumps(payload) + plan[end:]
    runner = FakeRunner(
        claude_outputs=[plan],
        codex_outputs=["Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"],
    )
    config = make_config(
        tmp_path, plan_execution_mode=mode,
        expected_closing_issue_ids=(99,) if source == "cli" else None,
    )
    with pytest.raises(AgentLoopError, match="Additional expected closing issue IDs are single-PR-only"):
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    assert runner.issues == []
    assert not any(cmd[:3] == ["gh", "pr", "create"] for cmd, _cwd in runner.commands)

def test_issue_loop_plan_first_decompose_only_is_idempotent(tmp_path):
    plan = structured_plan_state(summary="Add schema helpers.")
    summary = format_decomposition_parent_summary(
        parent_issue=56,
        mode="decompose-only",
        plan_hash=approved_plan_hash(plan),
        created=(),
    )
    runner = FakeRunner(
        issue_comments=[
            {
                "author": {"login": "bot"},
                "createdAt": "2026-05-23T00:00:00Z",
                "body": _attach_round_metadata(
                    plan,
                    PostedRoundMetadata(
                        flow="plan",
                        role="coder",
                        agent="Claude",
                        round_number=1,
                        subject=_plan_subject(plan),
                    ),
                ),
            },
            {
                "author": {"login": "bot"},
                "createdAt": "2026-05-23T00:00:01Z",
                "body": _attach_round_metadata(
                    "Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex",
                    PostedRoundMetadata(
                        flow="plan",
                        role="reviewer",
                        agent="Codex",
                        round_number=1,
                        subject=_plan_subject(plan),
                        state="approved",
                    ),
                ),
            },
            {"author": {"login": "bot"}, "createdAt": "2026-05-23T00:00:02Z", "body": summary},
        ],
    )
    config = make_config(tmp_path, plan_execution_mode="decompose-only")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    assert runner.issues == []
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)

def test_issue_loop_plan_first_implement_by_phase_rerun_without_handoff_implements_once(tmp_path):
    plan = structured_plan_state(summary="Add schema helpers.")
    child = CreatedPhaseIssue(
        phase=RecordedPhase(title="Schema helpers", automation="agent-pr"),
        issue_url="https://github.com/OWNER/REPO/issues/99",
        issue_number=99,
    )
    summary = format_decomposition_parent_summary(
        parent_issue=56,
        mode="implement-by-phase",
        plan_hash=approved_plan_hash(plan),
        created=(child,),
    )
    runner = FakeRunner(
        claude_outputs=[
            "Implemented first phase.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        ],
        codex_outputs=[
            "LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex",
        ],
        issue_comments=[
            {
                "author": {"login": "bot"},
                "createdAt": "2026-05-23T00:00:00Z",
                "body": _attach_round_metadata(
                    plan,
                    PostedRoundMetadata(
                        flow="plan",
                        role="coder",
                        agent="Claude",
                        round_number=1,
                        subject=_plan_subject(plan),
                    ),
                ),
            },
            {
                "author": {"login": "bot"},
                "createdAt": "2026-05-23T00:00:01Z",
                "body": _attach_round_metadata(
                    "Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex",
                    PostedRoundMetadata(
                        flow="plan",
                        role="reviewer",
                        agent="Codex",
                        round_number=1,
                        subject=_plan_subject(plan),
                        state="approved",
                    ),
                ),
            },
            {"author": {"login": "bot"}, "createdAt": "2026-05-23T00:00:02Z", "body": summary},
        ],
        pr_payload={"body": "Fixes #99"},
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    assert runner.issues == []
    assert any("<!-- AGENT_PLAN_PHASE_IMPLEMENTATION:" in comment for comment in runner.comments)
    claude_calls = [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["claude"]]
    assert len(claude_calls) == 1
    assert "GitHub issue #99" in claude_calls[0][-1]

def test_issue_loop_plan_first_implement_by_phase_rerun_with_handoff_resumes(tmp_path, capsys, monkeypatch):
    resumed = []
    def resume(_runner, **kwargs):
        resumed.append(kwargs)
        return 0
    monkeypatch.setattr(plan_execution, "_implement_approved_issue", resume)
    plan = structured_plan_state(summary="Add schema helpers.")
    child = CreatedPhaseIssue(
        phase=RecordedPhase(title="Schema helpers", automation="agent-pr"),
        issue_url="https://github.com/OWNER/REPO/issues/99",
        issue_number=99,
    )
    summary = format_decomposition_parent_summary(
        parent_issue=56,
        mode="implement-by-phase",
        plan_hash=approved_plan_hash(plan),
        created=(child,),
    )
    handoff = format_phase_implementation_handoff_comment(
        parent_issue=56,
        mode="implement-by-phase",
        plan_hash=approved_plan_hash(plan),
        phase_index=1,
        created=child,
    )
    runner = FakeRunner(
        issue_comments=[
            {
                "author": {"login": "bot"},
                "createdAt": "2026-05-23T00:00:00Z",
                "body": _attach_round_metadata(
                    plan,
                    PostedRoundMetadata(
                        flow="plan",
                        role="coder",
                        agent="Claude",
                        round_number=1,
                        subject=_plan_subject(plan),
                    ),
                ),
            },
            {
                "author": {"login": "bot"},
                "createdAt": "2026-05-23T00:00:01Z",
                "body": _attach_round_metadata(
                    "Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex",
                    PostedRoundMetadata(
                        flow="plan",
                        role="reviewer",
                        agent="Codex",
                        round_number=1,
                        subject=_plan_subject(plan),
                        state="approved",
                    ),
                ),
            },
            {"author": {"login": "bot"}, "createdAt": "2026-05-23T00:00:02Z", "body": summary},
            {"author": {"login": "bot"}, "createdAt": "2026-05-23T00:00:03Z", "body": handoff},
        ],
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    output = capsys.readouterr().out
    assert [call["issue_number"] for call in resumed] == [99]
    assert runner.issues == []
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)
    assert not any(cmd[:2] == ["codex", "exec"] for cmd, _cwd in runner.commands)

def test_issue_loop_plan_first_implement_by_phase_human_first_rerun_does_not_handoff(tmp_path):
    plan = structured_plan_state(summary="Validate migration manually first.")
    child = CreatedPhaseIssue(
        phase=RecordedPhase(title="Manual readiness check", automation="human-action"),
        issue_url="https://github.com/OWNER/REPO/issues/99",
        issue_number=99,
    )
    summary = format_decomposition_parent_summary(
        parent_issue=56,
        mode="implement-by-phase",
        plan_hash=approved_plan_hash(plan),
        created=(child,),
    )
    runner = FakeRunner(
        issue_comments=[
            {
                "author": {"login": "bot"},
                "createdAt": "2026-05-23T00:00:00Z",
                "body": _attach_round_metadata(
                    plan,
                    PostedRoundMetadata(
                        flow="plan",
                        role="coder",
                        agent="Claude",
                        round_number=1,
                        subject=_plan_subject(plan),
                    ),
                ),
            },
            {
                "author": {"login": "bot"},
                "createdAt": "2026-05-23T00:00:01Z",
                "body": _attach_round_metadata(
                    "Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex",
                    PostedRoundMetadata(
                        flow="plan",
                        role="reviewer",
                        agent="Codex",
                        round_number=1,
                        subject=_plan_subject(plan),
                        state="approved",
                    ),
                ),
            },
            {"author": {"login": "bot"}, "createdAt": "2026-05-23T00:00:02Z", "body": summary},
        ],
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    assert runner.issues == []
    assert not any("<!-- AGENT_PLAN_PHASE_IMPLEMENTATION:" in comment for comment in runner.comments)
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)

def test_issue_loop_plan_first_implement_by_phase_stops_on_human_first_phase(tmp_path):
    runner = FakeRunner(
        claude_outputs=[
            structured_plan_state(summary="Validate migration manually first."),
            plan_decomposition_json(
                {
                    "title": "Manual readiness check",
                    "scope": "Human validates external readiness.",
                    "non_goals": "No agent PR.",
                    "dependency_notes": "First phase; no dependencies.",
                    "rollout_risk": "medium - manual readiness gate.",
                    "validation": "Human remark and closure required.",
                    "parent_context": "Approved plan slice: manual readiness gate.",
                    "automation": "human-action",
                    "depends_on": [],
                }
            ),
        ],
        codex_outputs=["Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"],
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    assert len(runner.issues) == 1
    assert runner.issues[0]["title"].startswith("[Human] Phase 1")
    assert not any("<!-- AGENT_PLAN_PHASE_IMPLEMENTATION:" in comment for comment in runner.comments)
    assert not any(cmd[:3] == ["gh", "pr", "view"] for cmd, _cwd in runner.commands)


def test_issue_loop_dry_run_implement_by_phase_allows_dependency_preview(tmp_path):
    runner = FakeRunner(
        claude_outputs=[
            structured_plan_state(summary="Add schema helpers."),
            plan_decomposition_json(
                {
                    "title": "First phase",
                    "scope": "First.",
                    "non_goals": "None.",
                    "dependency_notes": "First.",
                    "rollout_risk": "low.",
                    "validation": "Tests.",
                    "parent_context": "Context.",
                    "automation": "agent-pr",
                    "depends_on": [],
                },
                {
                    "title": "Second phase",
                    "scope": "Second.",
                    "non_goals": "None.",
                    "dependency_notes": "After first.",
                    "rollout_risk": "low.",
                    "validation": "Tests.",
                    "parent_context": "Context.",
                    "automation": "agent-pr",
                    "depends_on": ["First phase"],
                },
            ),
        ],
        codex_outputs=[structured_plan_review(state="approved")],
    )

    result = run_issue_loop(
        runner,
        issue_number=56,
        config=make_config(
            tmp_path,
            dry_run=True,
            plan_execution_mode="implement-by-phase",
        ),
        plan_first=True,
    )

    assert result == 0
    assert len(runner.issues) == 2
    claude_calls = [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["claude"]]
    assert len(claude_calls) == 2

def test_issue_loop_plan_first_implement_by_phase_implements_first_agent_phase(tmp_path):
    runner = FakeRunner(
        claude_outputs=[
            structured_plan_state(summary="Add schema helpers."),
            plan_decomposition_json(),
            "Implemented first phase.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        ],
        codex_outputs=[
            "Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex",
            "LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex",
        ],
        issue_urls=["https://github.com/OWNER/REPO/issues/99"],
        pr_payload={"body": "Fixes #99"},
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    assert len(runner.issues) == 1
    decomposition_index = next(
        index for index, comment in enumerate(runner.comments) if "<!-- AGENT_PLAN_DECOMPOSITION:" in comment
    )
    implementation_index = next(
        index for index, comment in enumerate(runner.comments) if comment.startswith("## Issue implementation")
    )
    handoff_index = next(
        index for index, comment in enumerate(runner.comments) if "<!-- AGENT_PLAN_PHASE_IMPLEMENTATION:" in comment
    )
    assert decomposition_index < handoff_index < implementation_index
    claude_calls = [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["claude"]]
    assert len(claude_calls) == 3
    assert "GitHub issue #99" in claude_calls[2][-1]
    assert "Approved implementation plan" in claude_calls[2][-1]

def test_issue_loop_plan_first_implement_by_phase_missing_child_number_does_not_handoff(tmp_path):
    runner = FakeRunner(
        claude_outputs=[
            structured_plan_state(summary="Add schema helpers."),
            plan_decomposition_json(),
        ],
        codex_outputs=[
            "Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex",
        ],
        issue_urls=[None],
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    with pytest.raises(AgentLoopError, match="child issue number"):
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)

    assert not any("<!-- AGENT_PLAN_PHASE_IMPLEMENTATION:" in comment for comment in runner.comments)

def test_phase_implementation_handoff_rejects_malformed_marker():
    comment = IssueComment(
        author="bot",
        created_at="2026-05-23T00:00:00Z",
        body="<!-- AGENT_PLAN_PHASE_IMPLEMENTATION: not-valid-base64 -->",
    )

    with pytest.raises(AgentLoopError, match="Invalid AGENT_PLAN_PHASE_IMPLEMENTATION payload"):
        find_existing_phase_implementation_handoff(
            (comment,),
            parent_issue=56,
            plan_hash="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            mode="implement-by-phase",
            phase_index=1,
            child_issue_number=99,
        )


def test_oversized_parent_excerpt_is_shortened_so_the_child_publishes():
    """#902: a plan large enough to deserve staging must not block its children.

    Issue #841 planned three stages and then died with
    'GitHub issue body exceeds 60000 characters' while creating child issues.
    """
    from coding_review_agent_loop.decomposition import format_phase_issue_body
    from coding_review_agent_loop.round_transport import MAX_GITHUB_BODY_CHARS

    huge_context = "\n".join(
        f"Parent plan line {index}: " + "context " * 30 for index in range(3_000)
    )
    assert len(huge_context) > MAX_GITHUB_BODY_CHARS
    phase = PlanPhase(
        title="Stage one",
        scope="Implement the reviewed stage contract.",
        non_goals="No rollout.",
        dependency_notes="No dependencies.",
        rollout_risk="low.",
        validation="Run the focused tests.",
        parent_context=huge_context,
        automation="agent-pr",
        depends_on=(),
    )

    body = format_phase_issue_body(
        repo="OWNER/REPO", parent_issue=841, approved_plan=huge_context, phase=phase,
        created_so_far=(),
    )

    assert len(body) <= MAX_GITHUB_BODY_CHARS
    assert "Child phase issue for parent #841" in body
    # The stage contract survives; only the inherited excerpt is cut.
    assert "Implement the reviewed stage contract." in body
    assert "Run the focused tests." in body
    assert "canonical plan comment" in body
    assert "Parent plan line 0:" in body


def test_fresh_child_recovery_adopts_children_whose_excerpt_was_shortened(tmp_path):
    """#902: an interrupted staged run over a huge plan stays resumable.

    The published children carry a shortened parent-plan excerpt, so the fresh
    recovery content check must compare against the bounded excerpt the body
    actually carries rather than the unbounded parent context.
    """
    from coding_review_agent_loop.round_transport import MAX_GITHUB_BODY_CHARS

    plan = "\n".join(f"Approved plan line {index}: " + "context " * 30 for index in range(3_000))
    assert len(plan) > MAX_GITHUB_BODY_CHARS
    topology = _fresh_recovery_topology(plan)
    candidates = [
        _fresh_child_issue(phase, plan, 100 + index)
        for index, phase in enumerate(topology.phases, start=1)
    ]
    for candidate in candidates:
        body = candidate["body"]
        assert isinstance(body, str)
        assert len(body) <= MAX_GITHUB_BODY_CHARS
        assert "canonical plan comment" in body
    runner = FakeRunner(search_issues_payload=candidates)

    recovered = create_decomposition_child_issues(
        runner,
        config=make_config(tmp_path),
        parent_issue=56,
        approved_plan=plan,
        decomposition=topology,
        topology_source="approved-plan-v1",
        issue_comments=(),
        mode="implement-by-phase",
        strategy="staged",
        execution_strategy_contract_version=1,
        recommendation_digest="recommendation-digest",
        preflight_only=True,
    )

    assert [item.origin for item in recovered] == ["adopted", "adopted"]


def test_fresh_child_recovery_still_rejects_a_foreign_parent_excerpt(tmp_path):
    """#902: bounded matching must not accept a different plan's excerpt."""
    from coding_review_agent_loop.decomposition import _fresh_phase_content_matches
    from coding_review_agent_loop.github import FoundIssue

    plan = "\n".join(f"Approved plan line {index}: " + "context " * 30 for index in range(3_000))
    topology = _fresh_recovery_topology(plan)
    phase = topology.phases[0]
    candidate = _fresh_child_issue(phase, plan, 101)
    foreign = candidate["body"].replace("Approved plan line 0:", "Unrelated plan line 0:", 1)

    assert _fresh_phase_content_matches(
        FoundIssue(
            number=101,
            title=candidate["title"],
            url=candidate["url"],
            body=candidate["body"],
        ),
        parent_issue=56,
        phase=phase,
    )
    assert not _fresh_phase_content_matches(
        FoundIssue(number=101, title=candidate["title"], url=candidate["url"], body=foreign),
        parent_issue=56,
        phase=phase,
    )


def test_oversized_retained_excerpt_is_shortened_in_the_parent_summary():
    """#907: the parent summary embeds the retained-parent excerpt.

    Issue #841 created its three child issues and then failed to publish the
    summary with 'GitHub comment body exceeds 60000 characters'.
    """
    from coding_review_agent_loop.round_transport import MAX_GITHUB_BODY_CHARS

    huge_excerpt = "\n".join(
        f"Retained scope line {index}: " + "detail " * 30 for index in range(3_000)
    )
    assert len(huge_excerpt) > MAX_GITHUB_BODY_CHARS
    phase = PlanPhase(
        title="Stage one",
        scope="Implement the reviewed stage contract.",
        non_goals="No rollout.",
        dependency_notes="No dependencies.",
        rollout_risk="low.",
        validation="Run the focused tests.",
        parent_context="Approved parent plan.",
        automation="agent-pr",
        depends_on=(),
    )

    body = format_decomposition_parent_summary(
        parent_issue=841,
        mode="implement-by-phase",
        plan_hash="a" * 16,
        created=(CreatedPhaseIssue(phase=phase, issue_url="https://example/issues/904", issue_number=904),),
        retained_parent_scope=RetainedParentScope(
            plan_subject="b" * 64, plan_hash="a" * 16, excerpt=huge_excerpt,
        ),
    )

    assert len(body) <= MAX_GITHUB_BODY_CHARS
    assert "Approved plan decomposed for issue #841." in body
    # The child table and the plan identity survive; only the excerpt is cut.
    assert "https://example/issues/904" in body
    assert "Retained scope line 0:" in body
    assert "canonical plan comment" in body


@pytest.mark.parametrize(
    "unit",
    [
        pytest.param("保留された親スコープの詳細な説明文です。", id="cjk"),
        pytest.param('He said "\\\\path\\to\\file" — \U0001f9ea test\t', id="escape-heavy"),
    ],
)
def test_non_ascii_retained_excerpt_is_shortened_in_the_parent_summary(unit):
    """#907: the excerpt budget must measure the rendered body, not characters.

    `_encode_json_payload` serializes with `ensure_ascii=True`, so a CJK
    character costs a six-character escape (an emoji, a surrogate pair) before
    base64 expands it again.  A character-ratio budget retains far more text
    than the body can hold and the summary still overflows.
    """
    from coding_review_agent_loop.round_transport import MAX_GITHUB_BODY_CHARS

    huge_excerpt = "\n".join(f"{index}: {unit * 20}" for index in range(3_000))
    assert len(huge_excerpt) > MAX_GITHUB_BODY_CHARS
    phase = PlanPhase(
        title="Stage one",
        scope="Implement the reviewed stage contract.",
        non_goals="No rollout.",
        dependency_notes="No dependencies.",
        rollout_risk="low.",
        validation="Run the focused tests.",
        parent_context="Approved parent plan.",
        automation="agent-pr",
        depends_on=(),
    )

    body = format_decomposition_parent_summary(
        parent_issue=841,
        mode="implement-by-phase",
        plan_hash="a" * 16,
        created=(
            CreatedPhaseIssue(
                phase=phase, issue_url="https://example/issues/904", issue_number=904
            ),
        ),
        retained_parent_scope=RetainedParentScope(
            plan_subject="b" * 64, plan_hash="a" * 16, excerpt=huge_excerpt,
        ),
    )

    assert len(body) <= MAX_GITHUB_BODY_CHARS
    assert "Approved plan decomposed for issue #841." in body
    assert "https://example/issues/904" in body
    assert "canonical plan comment" in body
    # The embedded record still decodes, and carries the same shortened excerpt.
    encoded = re.search(r"<!-- AGENT_PLAN_DECOMPOSITION: (\S+) -->", body).group(1)
    metadata = _decode_metadata(encoded)
    assert metadata.retained_parent_scope is not None
    assert metadata.retained_parent_scope.excerpt in body
    assert len(metadata.retained_parent_scope.excerpt) < len(huge_excerpt)


def _retained_decomposition_metadata(excerpt: str) -> DecompositionMetadata:
    return DecompositionMetadata(
        parent_issue=909,
        plan_hash="a" * 16,
        mode="implement-by-phase",
        phase_count=1,
        phase_titles=("Stage one",),
        automation=("agent-pr",),
        children=(("Stage one", "https://example/issues/910", 910),),
        topology_source="approved-plan-v1",
        retained_parent_scope=RetainedParentScope(
            plan_subject="b" * 64, plan_hash="a" * 16, excerpt=excerpt,
        ),
        final_integration_work=ExecutionAllocation("none", (), (), ()),
        strategy="staged",
        execution_strategy_contract_version=1,
        recommendation_digest="r" * 64,
        plan_subject="b" * 64,
        stage_ids=("stage-one",),
        phase_identities=("identity-one",),
    )


def _plain_decomposition_payload(encoded: str) -> str:
    """Re-encode a record the way summaries were published before #909."""
    return _encode_json_payload(
        _decode_json_payload(encoded, marker_name="AGENT_PLAN_DECOMPOSITION")
    )


@pytest.mark.parametrize(
    "excerpt",
    [
        pytest.param("Retained scope line: keep the adapter contract.\n" * 400, id="ascii"),
        pytest.param("保留された親スコープの詳細な説明文です。\n" * 400, id="cjk"),
    ],
)
def test_decomposition_record_is_compressed_and_round_trips(excerpt):
    """#909: the summary record is compressed and decodes to the same metadata."""
    metadata = _retained_decomposition_metadata(excerpt)
    encoded = _encode_metadata(metadata)
    plain = _plain_decomposition_payload(encoded)

    assert encoded.startswith("v1_")
    assert plain.startswith("ey")
    assert _decode_metadata(encoded) == metadata
    # Repetitive plan text costs a small fraction of the plain base64 form,
    # including a non-ASCII excerpt that the plain form escapes per character.
    assert len(encoded) * 20 < len(plain)


def test_decomposition_record_still_decodes_plain_published_summaries():
    """#909: summaries published before compression stay recoverable."""
    metadata = _retained_decomposition_metadata("Keep the adapter contract.")
    compressed_body = format_decomposition_parent_summary(
        parent_issue=metadata.parent_issue,
        mode=metadata.mode,
        plan_hash=metadata.plan_hash,
        created=(
            CreatedPhaseIssue(
                phase=PlanPhase(
                    title="Stage one",
                    scope="Implement the reviewed stage contract.",
                    non_goals="No rollout.",
                    dependency_notes="No dependencies.",
                    rollout_risk="low.",
                    validation="Run the focused tests.",
                    parent_context="Approved parent plan.",
                    automation="agent-pr",
                    depends_on=(),
                ),
                issue_url="https://example/issues/910",
                issue_number=910,
            ),
        ),
        retained_parent_scope=metadata.retained_parent_scope,
    )
    marker = re.search(r"<!-- AGENT_PLAN_DECOMPOSITION: (\S+) -->", compressed_body)
    assert marker is not None and marker.group(1).startswith("v1_")
    plain_body = compressed_body.replace(
        marker.group(1), _plain_decomposition_payload(marker.group(1))
    )

    recovered_plain = find_existing_decomposition(
        [IssueComment(author=None, created_at=None, body=plain_body)], parent_issue=909, plan_hash="a" * 16
    )
    recovered_compressed = find_existing_decomposition(
        [IssueComment(author=None, created_at=None, body=compressed_body)], parent_issue=909, plan_hash="a" * 16
    )
    assert recovered_plain is not None
    assert recovered_plain == recovered_compressed
    # A plain summary and a re-posted compressed one of the same metadata are
    # one decomposition, not a divergent pair.
    assert find_existing_decomposition(
        [IssueComment(author=None, created_at=None, body=plain_body), IssueComment(author=None, created_at=None, body=compressed_body)],
        parent_issue=909,
        plan_hash="a" * 16,
    ) == recovered_plain


@pytest.mark.parametrize(
    "packed",
    [
        pytest.param(zlib.compress(b" " * 16_000_001, 9), id="oversized"),
        pytest.param(zlib.compress(b'{"a":1}', 9)[:-4], id="truncated"),
        pytest.param(b"not zlib data", id="garbage"),
        pytest.param(zlib.compress(b'{"a":1}', 9) + b"junk", id="trailing-junk"),
        pytest.param(
            zlib.compress(b'{"a":1}', 9) + zlib.compress(b'{"b":2}', 9),
            id="concatenated-stream",
        ),
    ],
)
def test_compressed_record_payload_rejects_malformed_or_oversized_data(packed):
    encoded = "v1_" + base64.urlsafe_b64encode(packed).decode("ascii")
    with pytest.raises(AgentLoopError, match="Invalid AGENT_PLAN_DECOMPOSITION payload"):
        _decode_metadata(encoded)
    # Recovery reads summaries straight from comments, so the decoder itself
    # must reject the record rather than rely on writer canonicalization.
    body = f"<!-- AGENT_PLAN_DECOMPOSITION: {encoded} -->"
    with pytest.raises(AgentLoopError, match="Invalid AGENT_PLAN_DECOMPOSITION payload"):
        find_existing_decomposition(
            [IssueComment(author=None, created_at=None, body=body)],
            parent_issue=909,
            plan_hash=None,
        )


def test_parent_summary_overflow_names_the_surface_when_nothing_can_be_cut():
    """A summary whose fixed sections overflow raises a precise diagnostic."""
    from coding_review_agent_loop.round_transport import MAX_GITHUB_BODY_CHARS

    phase = PlanPhase(
        title="T" * 400,
        scope="Implement the reviewed stage contract.",
        non_goals="No rollout.",
        dependency_notes="No dependencies.",
        rollout_risk="low.",
        validation="Run the focused tests.",
        parent_context="Approved parent plan.",
        automation="agent-pr",
        depends_on=(),
    )
    created = tuple(
        CreatedPhaseIssue(phase=phase, issue_url=f"https://example/issues/{n}", issue_number=n)
        # Enough rows that the visible table alone overflows: the compressed
        # record no longer doubles the cost of each title (#909).
        for n in range(1, 200)
    )

    with pytest.raises(AgentLoopError) as excinfo:
        format_decomposition_parent_summary(
            parent_issue=841,
            mode="implement-by-phase",
            plan_hash="a" * 16,
            created=created,
        )

    message = str(excinfo.value)
    assert "Decomposition parent summary for issue #841" in message
    assert str(MAX_GITHUB_BODY_CHARS) in message


def test_retained_parent_scope_matches_only_reconciles_the_excerpt():
    """#907: every field but the excerpt must still match exactly."""
    expected = RetainedParentScope(
        plan_subject="s" * 32,
        plan_hash="a" * 16,
        excerpt="The approved plan's retained scope.\nSecond line of detail.",
        status="required",
        deliverables=("Deliver the retained scope.",),
    )
    section = retained_parent_excerpt_section(expected.excerpt, parent_issue=841)

    assert retained_parent_scope_matches(expected, expected, parent_issue=841)
    assert retained_parent_scope_matches(None, None, parent_issue=841)
    assert not retained_parent_scope_matches(None, expected, parent_issue=841)
    shortened = dataclasses.replace(
        expected, excerpt=shortened_section(section, budget=len(expected.excerpt) // 2)
    )
    assert shortened.excerpt != expected.excerpt
    assert retained_parent_scope_matches(shortened, expected, parent_issue=841)
    # A shortened excerpt recorded under a different parent points elsewhere.
    assert not retained_parent_scope_matches(
        dataclasses.replace(
            expected,
            excerpt=shortened_section(
                retained_parent_excerpt_section(expected.excerpt, parent_issue=999),
                budget=len(expected.excerpt) // 2,
            ),
        ),
        expected,
        parent_issue=841,
    )
    assert not retained_parent_scope_matches(
        dataclasses.replace(shortened, status="none"), expected, parent_issue=841
    )
    assert not retained_parent_scope_matches(
        dataclasses.replace(expected, excerpt="A different plan's scope."),
        expected,
        parent_issue=841,
    )


def test_retained_parent_scope_rejects_content_around_a_bounded_excerpt():
    """#907: the stored excerpt must be an exact full or shortened form.

    The recovery check reads an isolated record field, so anything appended to
    or prefixed onto the full text or a shortened form is divergent and must
    fail closed rather than be tolerated as surrounding body text.
    """
    expected = RetainedParentScope(
        plan_subject="s" * 32,
        plan_hash="a" * 16,
        excerpt="The approved plan's retained scope.\nSecond line of detail.",
    )
    section = retained_parent_excerpt_section(expected.excerpt, parent_issue=841)
    notice = shortening_notice(section)
    shortened = shortened_section(section, budget=len(expected.excerpt) // 2)
    assert shortened != expected.excerpt

    def matches(excerpt):
        return retained_parent_scope_matches(
            dataclasses.replace(expected, excerpt=excerpt), expected, parent_issue=841
        )

    assert matches(expected.excerpt)
    assert matches(shortened)
    assert matches(notice)
    # Appended, prefixed or interleaved content is divergent, in both forms.
    assert not matches(expected.excerpt + "\n\nForeign appended scope.")
    assert not matches("Foreign leading scope.\n\n" + expected.excerpt)
    assert not matches(shortened + "\n\nForeign appended scope.")
    assert not matches("Foreign leading scope.\n\n" + shortened)
    assert not matches(notice + "\n\nForeign appended scope.")
    assert not matches(expected.excerpt + "\n\n" + notice + "\n\nForeign scope.")
    # A retained opening that is not an opening of the recomputed plan fails.
    assert not matches("Foreign opening.\n\n" + notice)


# --- Staged parent advancement (#918) -------------------------------------


def test_staged_parent_advances_to_the_next_phase_after_the_first_completes(
    tmp_path, monkeypatch
):
    """Matrix row `advance-next-phase`: a merged stage-1 dispatches stage-2."""
    plan, created, summary = staged_legacy_plan_records()
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
    ]
    runner = FakeRunner(
        claude_outputs=[
            "Implemented stage 2.\n<!-- AGENT_PR: 78 -->\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        ],
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
        issue_comments=parent_comments,
        issue_comments_by_number={
            99: [child_pr_handoff_comment(99, 912)],
            100: [],
        },
        issue_payloads_by_number={99: {"state": "closed"}, 100: {"state": "open"}},
        pr_payloads_by_number={912: pr_payload_for_state(912, "MERGED")},
        pr_payload={"number": 78, "body": "Fixes #100"},
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")
    # Order the durable handoff against the coder invocation without relying on
    # comment/command index arithmetic.
    events = []
    real_post = execution_policy.post_phase_implementation_handoff_comment
    real_implement = issue_implementation._implement_approved_issue

    def _record_post(*args, **kwargs):
        events.append(f"handoff-{kwargs['phase_index']}")
        return real_post(*args, **kwargs)

    def _record_implement(*args, **kwargs):
        events.append("coder")
        return real_implement(*args, **kwargs)

    patch_attr_in(monkeypatch, (execution_policy, plan_execution), "post_phase_implementation_handoff_comment", _record_post
    )
    patch_attr_in(monkeypatch, (issue_implementation, plan_execution), "_implement_approved_issue", _record_implement)

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    handoffs = [
        _decode_phase_implementation_handoff_metadata(
            PHASE_IMPLEMENTATION_MARKER_RE.search(comment).group("payload")
        )
        for comment in runner.comments
        if PHASE_IMPLEMENTATION_MARKER_RE.search(comment)
    ]
    assert [item.phase_index for item in handoffs] == [2]
    assert handoffs[0].child_issue_number == 100
    # Stage-1 is never re-dispatched and never gets a duplicate handoff, and the
    # stage-2 handoff is persisted before any coder runs.
    assert events == ["handoff-2", "coder"]
    claude_calls = [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["claude"]]
    assert len(claude_calls) == 1
    assert "GitHub issue #100" in claude_calls[0][-1]
    assert "GitHub issue #99" not in claude_calls[0][-1]


def _fresh_staged_phase(index, disposition=EXECUTION_DISPOSITION_DIRECT):
    """One reviewed `approved-plan-v1` child stage at `index`."""
    return PlanPhase(
        title=f"Stage {index}",
        scope="Implement the reviewed slice.",
        non_goals="No unrelated work.",
        dependency_notes="No dependencies." if index == 1 else f"Depends on stage-{index - 1}.",
        rollout_risk="low",
        validation="Run focused tests.",
        parent_context="Approved parent slice.",
        automation="agent-pr",
        stage_id=f"stage-{index}",
        position=index,
        deliverables=(f"Stage {index} deliverable",),
        non_goals_items=("Unrelated work",),
        acceptance_criteria=("Focused tests pass",),
        compatibility_constraints=("Preserve callers",),
        covered_scope_item_ids=(f"scope-{index}",),
        execution_disposition=disposition,
        disposition_rationale="Reviewed route.",
    )


def test_fresh_staged_parent_advances_to_the_next_phase_after_the_first_completes(
    tmp_path, monkeypatch
):
    """Matrix row `advance-next-phase` on its declared fresh (v1) entry path.

    The legacy sibling above covers the recovered-summary branch; this drives
    the `recommendation is not None` branch, where override collection, route
    resolution and the child dispatch seam must all key off stage-2.
    """
    from types import SimpleNamespace

    phases = (_fresh_staged_phase(1), _fresh_staged_phase(2))
    created = tuple(
        CreatedPhaseIssue(
            phase=phase,
            issue_url=f"https://github.com/OWNER/REPO/issues/{55 + index}",
            issue_number=55 + index,
        )
        for index, phase in enumerate(phases, start=1)
    )
    recommendation = SimpleNamespace(
        strategy="staged",
        identity=lambda: {"recommendation_sha256": "digest"},
        child_stages=phases,
    )
    outcome = StagedTopologyOutcome(
        created=created,
        stage_ids=("stage-1", "stage-2"),
        automations=("agent-pr", "agent-pr"),
        plan_hash="plan-hash",
        mode="implement-by-phase",
        topology_source="approved-plan-v1",
    )
    stage_one_handoff = {
        "author": {"login": "bot"},
        "createdAt": "2026-09-20T00:01:01Z",
        "body": format_phase_implementation_handoff_comment(
            parent_issue=55,
            mode="implement-by-phase",
            plan_hash="plan-hash",
            phase_index=1,
            created=created[0],
            strategy="staged",
            topology_source="approved-plan-v1",
            execution_strategy_contract_version=1,
            recommendation_digest="digest",
            plan_subject="plan-subject",
            execution_disposition=EXECUTION_DISPOSITION_DIRECT,
        ),
    }
    runner = FakeRunner(
        issue_comments=[stage_one_handoff],
        issue_comments_by_number={
            55: [stage_one_handoff],
            56: [child_pr_handoff_comment(56, 912)],
            57: [],
        },
        issue_payloads_by_number={
            55: {"state": "open"},
            56: {"state": "closed"},
            57: {"state": "open"},
        },
        pr_payloads_by_number={912: pr_payload_for_state(912, "MERGED")},
    )
    parent_context = IssueContext(
        number=55,
        repo="OWNER/REPO",
        title="Parent",
        body="Parent",
        url="https://github.com/OWNER/REPO/issues/55",
        comments=(
            IssueComment(
                author="bot",
                body=stage_one_handoff["body"],
                created_at="2026-09-20T00:01:01Z",
            ),
        ),
    )

    events = []
    override_calls = []
    route_calls = []
    handoff_calls = []
    real_overrides = execution_policy.collect_child_disposition_overrides
    real_route = execution_policy.resolve_child_execution_route
    real_post = execution_policy.post_phase_implementation_handoff_comment

    def _record_overrides(*args, **kwargs):
        override_calls.append(kwargs)
        return real_overrides(*args, **kwargs)

    def _record_route(phase, **kwargs):
        route_calls.append(phase)
        return real_route(phase, **kwargs)

    def _record_post(*args, **kwargs):
        handoff_calls.append(kwargs)
        events.append(f"handoff-{kwargs['phase_index']}")
        return real_post(*args, **kwargs)

    patch_attr_in(monkeypatch, (execution_policy, pr_loop, plan_execution), "collect_child_disposition_overrides", _record_overrides
    )
    patch_attr_in(monkeypatch, (execution_policy, plan_execution), "resolve_child_execution_route", _record_route
    )
    patch_attr_in(monkeypatch, (execution_policy, plan_execution), "post_phase_implementation_handoff_comment", _record_post
    )
    patch_attr_in(monkeypatch, (issue_implementation, plan_execution), "_implement_approved_issue",
        lambda *_args, **kwargs: events.append(f"coder-{kwargs['issue_context'].number}") or 0,
    )

    result = _dispatch_current_decomposition_phase(
        runner,
        run_plan_first_loop=plan_first_loop._run_plan_first_loop, config=make_config(tmp_path, plan_execution_mode="implement-by-phase"),
        memory=None,
        usage_context=SimpleNamespace(),
        issue_number=55,
        current_plan="Approved parent plan",
        plan_subject="plan-subject",
        outcome=outcome,
        recommendation=recommendation,
        approved_plan_context=SimpleNamespace(
            matrix_available=False, risk_test_matrix_payload=None
        ),
        issue_context=parent_context,
        mode="implement-by-phase",
        coder_session_id=None,
    )

    assert result == 0
    # Stage-2 is dispatched with its real index, and its handoff is durable
    # before any coder runs.  Stage-1 is neither re-dispatched nor re-recorded.
    assert events == ["handoff-2", "coder-57"]
    assert len(handoff_calls) == 1
    assert handoff_calls[0]["phase_index"] == 2
    assert handoff_calls[0]["created"].issue_number == 57
    # Override collection and route resolution are driven by stage-2.
    assert [call["routed_stage_id"] for call in override_calls] == ["stage-2"]
    assert [call["child_stage_id"] for call in override_calls] == ["stage-2"]
    assert [call["child_issue_number"] for call in override_calls] == [57]
    assert [phase.stage_id for phase in route_calls] == ["stage-2"]


def test_staged_parent_reports_a_terminal_state_when_every_phase_is_complete(tmp_path, capsys):
    """Matrix row `all-phases-complete-terminal`."""
    plan, created, summary = staged_legacy_plan_records()
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
        phase_handoff_comment(plan, created, 2),
        phase_handoff_comment(plan, created, 3),
    ]
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={
            99: [child_pr_handoff_comment(99, 912)],
            100: [child_pr_handoff_comment(100, 913)],
            101: [child_pr_handoff_comment(101, 914)],
        },
        issue_payloads_by_number={
            99: {"state": "closed"}, 100: {"state": "closed"}, 101: {"state": "closed"},
        },
        pr_payloads_by_number={
            912: pr_payload_for_state(912, "MERGED"),
            913: pr_payload_for_state(913, "MERGED"),
            914: pr_payload_for_state(914, "MERGED"),
        },
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    output = capsys.readouterr().out
    assert "all 3 staged phases are delivered" in output
    assert "delivered by child issue #99 with merged PR #912" in output
    assert "delivered by child issue #101 with merged PR #914" in output
    assert "resume directly with" not in output
    assert "No parent-side work remains" in output
    assert not any("AGENT_PLAN_PHASE_IMPLEMENTATION" in comment for comment in runner.comments)
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)
    assert not any(cmd[:3] == ["gh", "issue", "close"] for cmd, _cwd in runner.commands)


def _merged_pr_payload(pr_number, merge_commit):
    return {**pr_payload_for_state(pr_number, "MERGED"), "mergeCommit": {"oid": merge_commit}}


def _two_stage_parent_records():
    plan, created, summary = staged_legacy_plan_records(stage_count=2)
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
        phase_handoff_comment(plan, created, 2),
    ]
    return plan, parent_comments


def _completion_records(runner):
    return [comment for comment in runner.comments if "AGENT_PLAN_STAGED_COMPLETION" in comment]


def test_delivered_staged_parent_carries_one_completion_record_naming_every_child(
    tmp_path, capsys
):
    """#1018: completing both stages writes a completion record back to the parent."""
    plan, parent_comments = _two_stage_parent_records()
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={
            99: [child_pr_handoff_comment(99, 912)],
            100: [child_pr_handoff_comment(100, 913)],
        },
        issue_payloads_by_number={99: {"state": "closed"}, 100: {"state": "closed"}},
        pr_payloads_by_number={
            912: _merged_pr_payload(912, "0c657e93" + "a" * 32),
            913: _merged_pr_payload(913, "3c48424d" + "b" * 32),
        },
        authenticated_actor=_ACTOR,
        serve_rest_issue_comments=True,
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    records = _completion_records(runner)
    assert len(records) == 1
    record = records[0]
    assert "All 2 staged phases of the approved plan for issue #56 are delivered." in record
    assert "| #99 | PR #912 merged at `0c657e93aaaa` |" in record
    assert "| #100 | PR #913 merged at `3c48424dbbbb` |" in record
    assert "agent-loop does not close this issue itself" in record
    ((_comment, metadata),) = phase_progress_module.find_staged_completion_records(
        [IssueComment(author="bot", body=record, created_at=None)],
        parent_issue=56,
        plan_hash=approved_plan_hash(plan),
        mode="implement-by-phase",
    )
    assert [
        (stage.child_issue_number, stage.pr_number, stage.merge_commit)
        for stage in metadata.stages
    ] == [(99, 912, "0c657e93" + "a" * 32), (100, 913, "3c48424d" + "b" * 32)]
    assert "Recorded the staged completion on issue #56." in capsys.readouterr().out
    assert not any(cmd[:3] == ["gh", "issue", "close"] for cmd, _cwd in runner.commands)

    # A normal parent rerun reads the parent through the `gh issue view`
    # projection, which shows the record's author login but no numeric ID.
    # The record is still recognized, from the REST history, and not reposted.
    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0
    assert len(_completion_records(runner)) == 1
    assert "Recorded the staged completion" not in capsys.readouterr().out


def _staged_child_context(number):
    return IssueContext(
        number=number,
        repo="OWNER/REPO",
        title=f"Stage {number}",
        body="Child phase issue for parent #56.\n\nStage work.",
        url=f"https://github.com/OWNER/REPO/issues/{number}",
        comments=(),
    )


@pytest.mark.parametrize(
    "last_pr_state,merged_pr,recorded",
    [
        pytest.param("MERGED", 913, True, id="last-stage-merged"),
        pytest.param("OPEN", 913, False, id="last-stage-still-open"),
        pytest.param("MERGED", 999, False, id="other-pr-merged"),
    ],
)
def test_child_merge_of_the_last_stage_records_parent_completion(
    tmp_path, capsys, last_pr_state, merged_pr, recorded
):
    """#1018: the child run that merges the final stage writes the parent record.

    GitHub closes the child from its PR asynchronously, so the child is still
    OPEN here; only the exact child/PR pair this run merged counts as complete.
    """
    _plan, parent_comments = _two_stage_parent_records()
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={
            99: [child_pr_handoff_comment(99, 912)],
            100: [child_pr_handoff_comment(100, 913)],
        },
        issue_payloads_by_number={99: {"state": "closed"}, 100: {"state": "open"}},
        pr_payloads_by_number={
            912: _merged_pr_payload(912, "0c657e93" + "a" * 32),
            913: (
                _merged_pr_payload(913, "3c48424d" + "b" * 32)
                if last_pr_state == "MERGED"
                else pr_payload_for_state(913, "OPEN")
            ),
        },
        authenticated_actor=_ACTOR,
        serve_rest_issue_comments=True,
    )

    def merge_hook():
        with unittest.mock.patch(
            "coding_review_agent_loop.execution_policy.require_child_closed_or_report",
            return_value=True,
        ), unittest.mock.patch(
            "coding_review_agent_loop.phase_progress.close_child_after_integration_merge",
            return_value="default-branch",
        ):
            execution_policy._record_staged_parent_completion_after_merge(
                runner,
                config=make_config(tmp_path, plan_execution_mode="implement-by-phase"),
                issue_context=_staged_child_context(100),
                pr_number=merged_pr,
            )

    merge_hook()

    records = _completion_records(runner)
    output = capsys.readouterr().out
    if recorded:
        assert len(records) == 1
        assert "| #99 | PR #912 merged" in records[0]
        assert "| #100 | PR #913 merged" in records[0]
        assert "PR #913 delivered the last staged phase of issue #56" in output
        # The record is written once per plan identity: a second writer (a
        # parent rerun, or a repeated hook) finds it and posts nothing.
        merge_hook()
        assert len(_completion_records(runner)) == 1
    else:
        assert records == []
    if merged_pr == 999:
        assert "no completion record was written" in output


_ACTOR = ("coding-review-agent-loop", 4242)


def _delivered_two_stage_runner(*, extra_parent_comments=(), merge_commit_913=True):
    _plan, parent_comments = _two_stage_parent_records()
    return FakeRunner(
        issue_comments=parent_comments + list(extra_parent_comments),
        issue_comments_by_number={
            99: [child_pr_handoff_comment(99, 912)],
            100: [child_pr_handoff_comment(100, 913)],
        },
        issue_payloads_by_number={99: {"state": "closed"}, 100: {"state": "closed"}},
        pr_payloads_by_number={
            912: _merged_pr_payload(912, "0c657e93" + "a" * 32),
            913: (
                _merged_pr_payload(913, "3c48424d" + "b" * 32)
                if merge_commit_913
                else pr_payload_for_state(913, "MERGED")
            ),
        },
        authenticated_actor=_ACTOR,
        serve_rest_issue_comments=True,
    )


def _run_merge_hook(runner, tmp_path):
    # These default-branch scenarios predate integration-base closure (#1285);
    # that gate has its own tests in test_managed_ci_integration_bases.py.
    with unittest.mock.patch(
        "coding_review_agent_loop.execution_policy.require_child_closed_or_report",
        return_value=True,
    ), unittest.mock.patch(
        "coding_review_agent_loop.phase_progress.close_child_after_integration_merge",
        return_value="default-branch",
    ):
        execution_policy._record_staged_parent_completion_after_merge(
            runner,
            config=make_config(tmp_path, plan_execution_mode="implement-by-phase"),
            issue_context=_staged_child_context(100),
            pr_number=913,
        )


def test_completion_record_is_not_published_without_every_merge_commit(tmp_path, capsys):
    """#1018 review: an unreadable merge commit withholds the record entirely.

    A record written with a gap would be accepted as complete by later runs,
    so nothing is posted and a later run can still write the full record.
    """
    runner = _delivered_two_stage_runner(merge_commit_913=False)

    _run_merge_hook(runner, tmp_path)

    assert _completion_records(runner) == []
    assert "Unable to read the merge commit of PR #913" in capsys.readouterr().out

    # Once the commit is readable, the same writer publishes the full record.
    runner.pr_payloads_by_number[913] = _merged_pr_payload(913, "3c48424d" + "b" * 32)
    _run_merge_hook(runner, tmp_path)
    records = _completion_records(runner)
    assert len(records) == 1
    assert "| #100 | PR #913 merged at `3c48424dbbbb` |" in records[0]


def _completion_comment_by(author, record_body, *, rest_only=False):
    """A parent comment in the shape GitHub returns it.

    The `gh issue view` projection carries only the login; a numeric ``id`` in
    ``author`` is exposed solely through the REST history.
    """
    comment = {
        "author": {"login": author["login"]},
        "createdAt": "2026-09-21T00:00:00Z",
        "body": record_body,
    }
    # None explicitly models an absent REST ID; omission lets FakeRunner
    # supply the invocation ID for legacy loop-publication fixtures.
    comment["_rest_author_id"] = author.get("id")
    if rest_only:
        comment["_rest_only"] = True
    return comment


def _genuine_record_body(tmp_path):
    """The exact record body a trusted writer publishes for the delivered topology."""
    runner = _delivered_two_stage_runner()
    _run_merge_hook(runner, tmp_path)
    (body,) = [
        comment["body"]
        for comment in runner.issue_comments
        if "AGENT_PLAN_STAGED_COMPLETION" in comment["body"]
    ]
    return body


@pytest.mark.parametrize(
    "author",
    [
        pytest.param({"login": "someone-else", "id": 9999}, id="other-actor"),
        pytest.param({"login": _ACTOR[0], "id": 9999}, id="same-login-other-id"),
        pytest.param({"login": _ACTOR[0]}, id="no-immutable-id"),
    ],
)
def test_unauthenticated_completion_claim_does_not_suppress_the_record(
    tmp_path, capsys, author
):
    """#1018 review: only a record by the authenticated actor counts as written."""
    forged = _completion_comment_by(author, _genuine_record_body(tmp_path))
    capsys.readouterr()
    runner = _delivered_two_stage_runner(extra_parent_comments=[forged])

    _run_merge_hook(runner, tmp_path)

    output = capsys.readouterr().out
    if "id" not in author:
        # Missing identity makes the complete observation unusable; it cannot
        # be treated as an empty history and followed by a successful write.
        assert _completion_records(runner) == []
        assert "no completion record was written" in output
        assert "author_id must be a positive integer" in output
    else:
        assert len(_completion_records(runner)) == 1
        assert "recorded the staged completion on the parent" in output


def test_authenticated_record_with_different_stages_does_not_suppress_the_record(tmp_path):
    """#1018 review: a trusted record must also match the delivered topology."""
    plan, _parent_comments = _two_stage_parent_records()
    stale_metadata = phase_progress_module.StagedCompletionMetadata(
        parent_issue=56,
        plan_hash=approved_plan_hash(plan),
        mode="implement-by-phase",
        stages=(
            phase_progress_module.StagedCompletionStage(
                phase_index=1, stage_id="1", automation="agent-pr",
                child_issue_number=99, pr_number=911, merge_commit="1" * 40,
            ),
        ),
    )
    stale_body = (
        "Stale claim.\n\n<!-- AGENT_PLAN_STAGED_COMPLETION: "
        f"{phase_progress_module._encode_completion_metadata(stale_metadata)} -->"
    )
    trusted_author = {"login": _ACTOR[0], "id": _ACTOR[1]}
    runner = _delivered_two_stage_runner(
        extra_parent_comments=[_completion_comment_by(trusted_author, stale_body)]
    )

    _run_merge_hook(runner, tmp_path)

    records = _completion_records(runner)
    assert len(records) == 1
    assert "| #99 | PR #912 merged at `0c657e93aaaa` |" in records[0]


@pytest.mark.parametrize(
    "rest_only",
    [
        pytest.param(False, id="in-projection"),
        pytest.param(True, id="dropped-from-capped-projection"),
    ],
)
def test_authenticated_matching_record_suppresses_a_second_write(tmp_path, rest_only):
    """#1018: the genuine record, by the authenticated actor, is written once.

    It is recognized from the REST history even when the capped `gh issue
    view` projection no longer shows it.
    """
    trusted_author = {"login": _ACTOR[0], "id": _ACTOR[1]}
    runner = _delivered_two_stage_runner(
        extra_parent_comments=[
            _completion_comment_by(
                trusted_author, _genuine_record_body(tmp_path), rest_only=rest_only
            )
        ]
    )

    _run_merge_hook(runner, tmp_path)

    assert _completion_records(runner) == []
    rest_reads = [
        cmd for cmd, _cwd in runner.commands
        if cmd[:2] == ["gh", "api"] and "issues/56/comments?" in cmd[2]
    ]
    assert rest_reads


def test_unreadable_parent_history_withholds_the_record(tmp_path, capsys):
    """#1018 review: without the complete REST history, nothing is posted."""
    runner = _delivered_two_stage_runner()
    runner.serve_rest_issue_comments = False  # the endpoint answers a non-list

    _run_merge_hook(runner, tmp_path)

    assert _completion_records(runner) == []
    assert "no completion record was written" in capsys.readouterr().out


@pytest.mark.parametrize("pr_state", [None, "OPEN"])
def test_staged_parent_resumes_only_an_open_child(tmp_path, capsys, pr_state, monkeypatch):
    """Matrix row `open-child-runnable-hint`."""
    resumed = []
    monkeypatch.setattr(plan_execution, "_implement_approved_issue",
                        lambda _runner, **kwargs: resumed.append(kwargs) or 0)
    plan, created, summary = staged_legacy_plan_records(stage_count=1)
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
    ]
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={
            99: [] if pr_state is None else [child_pr_handoff_comment(99, 912)]
        },
        issue_payloads_by_number={99: {"state": "open"}},
        pr_payloads_by_number=(
            {} if pr_state is None else {912: pr_payload_for_state(912, pr_state)}
        ),
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    output = capsys.readouterr().out
    assert [call["issue_number"] for call in resumed] == [99]
    assert "--implementation-coder" not in output
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)


@pytest.mark.parametrize("pr_state", [None, "OPEN", "CLOSED"])
def test_staged_parent_fails_closed_when_a_closed_child_lacks_a_merged_pr(tmp_path, pr_state):
    """Matrix row `unauthenticated-child-fails-closed`."""
    plan, created, summary = staged_legacy_plan_records()
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
    ]
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={
            99: [] if pr_state is None else [child_pr_handoff_comment(99, 912)]
        },
        issue_payloads_by_number={99: {"state": "closed"}},
        pr_payloads_by_number=(
            {} if pr_state is None else {912: pr_payload_for_state(912, pr_state)}
        ),
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    with pytest.raises(AgentLoopError, match="cannot be authenticated as delivered"):
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    assert not any("AGENT_PLAN_PHASE_IMPLEMENTATION" in comment for comment in runner.comments)
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)


@pytest.mark.parametrize("pr_state", ["MERGED", "CLOSED"])
def test_staged_parent_fails_closed_when_an_open_child_has_a_nonopen_pr(tmp_path, capsys, pr_state):
    """Matrix row `open-child-nonopen-pr-fails-closed`."""
    plan, created, summary = staged_legacy_plan_records()
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
    ]
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={99: [child_pr_handoff_comment(99, 912)]},
        issue_payloads_by_number={99: {"state": "open"}},
        pr_payloads_by_number={912: pr_payload_for_state(912, pr_state)},
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    with pytest.raises(AgentLoopError, match=f"is {pr_state}, not OPEN"):
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    assert "resume directly with" not in capsys.readouterr().out
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)


def test_staged_parent_fails_closed_on_an_out_of_order_handoff(tmp_path, capsys):
    """Matrix row `out-of-order-handoff-fails-closed`."""
    plan, created, summary = staged_legacy_plan_records()
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 2),
    ]
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_payloads_by_number={99: {"state": "open"}, 100: {"state": "open"}},
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    with pytest.raises(AgentLoopError, match="while phase 1"):
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    output = capsys.readouterr().out
    assert "resume directly with" not in output
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)


def test_first_staged_run_without_a_handoff_dispatches_phase_one(tmp_path):
    """Matrix row `first-run-no-handoff`: no child-state reads, phase 1 dispatched."""
    plan, created, summary = staged_legacy_plan_records()
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
    ]
    runner = FakeRunner(
        claude_outputs=[
            "Implemented stage 1.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        ],
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
        issue_comments=parent_comments,
        pr_payload={"body": "Fixes #99"},
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    handoffs = [
        _decode_phase_implementation_handoff_metadata(
            PHASE_IMPLEMENTATION_MARKER_RE.search(comment).group("payload")
        )
        for comment in runner.comments
        if PHASE_IMPLEMENTATION_MARKER_RE.search(comment)
    ]
    assert [item.phase_index for item in handoffs] == [1]
    # No child issue-state lookup is made for any phase, including the selected
    # phase 1, because no phase carries a recorded handoff.
    assert not any(
        cmd[:2] == ["gh", "api"] and cmd[2].endswith(f"/issues/{child}")
        for cmd, _cwd in runner.commands
        for child in (99, 100, 101)
    )
    # Child PR evidence is only read for a phase whose child state was read, so
    # the absence of any child issue-state read above also excludes it.
    assert not any(
        cmd[:3] == ["gh", "pr", "view"] and "912" in cmd for cmd, _cwd in runner.commands
    )


def _outcome(created, *, plan_hash="parent-plan-hash", mode="implement-by-phase",
             stage_ids=None, automations=None, retained=None, final=None):
    return StagedTopologyOutcome(
        created=tuple(created),
        stage_ids=tuple(
            stage_ids or tuple(str(index) for index in range(1, len(created) + 1))
        ),
        automations=tuple(automations or tuple(item.phase.automation for item in created)),
        plan_hash=plan_hash,
        mode=mode,
        topology_source="model",
        retained_parent_scope=retained,
        final_integration_work=final,
    )


def _handoff(phase_index, child_issue_number, *, plan_hash="parent-plan-hash",
             mode="implement-by-phase", stage_id=None):
    return PhaseImplementationHandoffMetadata(
        parent_issue=56,
        plan_hash=plan_hash,
        mode=mode,
        phase_index=phase_index,
        phase_title=f"Stage {phase_index}",
        automation="agent-pr",
        child_issue_number=child_issue_number,
        child_issue_url=f"https://github.com/OWNER/REPO/issues/{child_issue_number}",
        stage_id=stage_id,
    )


class _ExplodingRunner:
    """Any GitHub read is a failure: reconciliation must precede child reads."""

    def run(self, *_args, **_kwargs):  # pragma: no cover - only reached on a bug
        raise AssertionError("child state must not be read before reconciliation")


def _recorded(title, automation="agent-pr"):
    return RecordedPhase(title=title, automation=automation)


@pytest.mark.parametrize(
    ("created", "handoffs", "message"),
    [
        (
            (CreatedPhaseIssue(phase=_recorded("One"), issue_url=None, issue_number=None),),
            (),
            "has no child issue number recorded",
        ),
        (
            (
                CreatedPhaseIssue(phase=_recorded("One"), issue_url=None, issue_number=99),
                CreatedPhaseIssue(phase=_recorded("Two"), issue_url=None, issue_number=99),
            ),
            (),
            "maps child issue #99 to both phase 1",
        ),
        (
            (CreatedPhaseIssue(phase=_recorded("One"), issue_url=None, issue_number=99),),
            (_handoff(1, 100),),
            "its handoff record names child issue #100",
        ),
        (
            (CreatedPhaseIssue(phase=_recorded("One"), issue_url=None, issue_number=99),),
            (_handoff(2, 99),),
            "outside its 1-phase topology",
        ),
        (
            (
                CreatedPhaseIssue(
                    phase=_recorded("One", "human-action"), issue_url=None, issue_number=99
                ),
            ),
            (_handoff(1, 99),),
            "human-owned stages are never dispatched",
        ),
        (
            (CreatedPhaseIssue(phase=_recorded("One"), issue_url=None, issue_number=99),),
            (_handoff(1, 99, stage_id="stage-one"),),
            "handoff record records `stage-one`",
        ),
    ],
)
def test_staged_progress_reconciliation_fails_closed(monkeypatch, tmp_path, created, handoffs, message):
    """Matrix row `child-mapping-reconciliation-fails-closed`."""
    monkeypatch.setattr(
        phase_progress_module, "find_phase_implementation_handoffs_for_parent",
        lambda *_args, **_kwargs: handoffs,
    )
    with pytest.raises(AgentLoopError, match=re.escape(message)):
        resolve_staged_phase_progress(
            _ExplodingRunner(),
            config=make_config(tmp_path),
            parent_issue=56,
            parent_comments=(),
            outcome=_outcome(created),
        )


@pytest.mark.parametrize(
    ("second", "shape"),
    [
        (lambda: dataclasses.replace(_handoff(1, 99), phase_title="Renamed"), "divergent"),
        (lambda: _handoff(1, 99), "duplicate"),
    ],
)
def test_staged_progress_rejects_more_than_one_handoff_for_one_index(
    monkeypatch, tmp_path, second, shape
):
    """At most one record may exist per index, identical duplicates included."""
    created = (
        CreatedPhaseIssue(phase=_recorded("One"), issue_url=None, issue_number=99),
    )
    monkeypatch.setattr(
        phase_progress_module, "find_phase_implementation_handoffs_for_parent",
        lambda *_args, **_kwargs: (_handoff(1, 99), second()),
    )
    with pytest.raises(AgentLoopError, match=f"{shape} phase handoff records"):
        resolve_staged_phase_progress(
            _ExplodingRunner(),
            config=make_config(tmp_path),
            parent_issue=56,
            parent_comments=(),
            outcome=_outcome(created),
        )


def test_staged_progress_excludes_handoffs_outside_the_outcome_plan_identity(
    monkeypatch, tmp_path
):
    """Matrix row `legacy-topology-rerun`, handoff-filter aspect only.

    The orchestrated identity, obligation and hint behavior of that row is
    covered by the legacy rerun tests above; this asserts the filter directly.

    A later-index handoff recorded under a different plan hash (or a different
    mode) is invisible to progress, so it cannot trip the ordered-prefix
    invariant on a legacy rerun.
    """
    created = (
        CreatedPhaseIssue(phase=_recorded("One"), issue_url=None, issue_number=99),
        CreatedPhaseIssue(phase=_recorded("Two"), issue_url=None, issue_number=100),
    )
    monkeypatch.setattr(
        phase_progress_module, "find_phase_implementation_handoffs_for_parent",
        lambda *_args, **_kwargs: (
            _handoff(2, 100, plan_hash="a-stale-plan-hash"),
            _handoff(2, 100, mode="decompose-only"),
        ),
    )
    progress = resolve_staged_phase_progress(
        _ExplodingRunner(),
        config=make_config(tmp_path),
        parent_issue=56,
        parent_comments=(),
        outcome=_outcome(created),
    )
    assert [item.status for item in progress] == ["not-dispatched", "not-dispatched"]
    assert [item.handoff for item in progress] == [None, None]


def test_staged_dry_run_dispatch_reads_no_child_state(tmp_path, capsys):
    """Matrix row `dry-run-unchanged`: topology-only, network-free."""
    plan, created, _summary = staged_legacy_plan_records()
    runner = FakeRunner(issue_payloads_by_number={99: {"state": "closed"}})
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase", dry_run=True)
    outcome = StagedTopologyOutcome(
        created=created,
        stage_ids=("1", "2", "3"),
        automations=("agent-pr",) * 3,
        plan_hash=approved_plan_hash(plan),
        mode="implement-by-phase",
        topology_source="model",
    )
    parent = IssueContext(
        number=56, repo="OWNER/REPO", title="Parent", body="Parent",
        url="https://github.com/OWNER/REPO/issues/56", comments=(),
    )

    result = _dispatch_current_decomposition_phase(
        runner, run_plan_first_loop=plan_first_loop._run_plan_first_loop, config=config, memory=None, usage_context=None, issue_number=56,
        current_plan=plan, plan_subject=_plan_subject(plan), outcome=outcome,
        recommendation=None,
        approved_plan_context=None, issue_context=parent,
        mode="implement-by-phase", coder_session_id=None,
    )

    assert result == 0
    output = capsys.readouterr().out
    assert "dry-run decomposed the approved plan" in output
    assert "staged child work:" not in output
    assert runner.commands == []
    assert runner.comments == []


def test_staged_parent_fails_closed_when_child_pr_evidence_is_unreadable(tmp_path):
    """Matrix row `unauthenticated-child-fails-closed`: unreadable PR evidence.

    The canonical record names PR #912, but GitHub answers with a PR whose URL
    does not match the recorded one, so the evidence cannot be authenticated.
    """
    plan, created, summary = staged_legacy_plan_records()
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
    ]
    unreadable = pr_payload_for_state(912, "MERGED")
    unreadable["url"] = "https://github.com/OWNER/REPO/pull/913"
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={99: [child_pr_handoff_comment(99, 912)]},
        issue_payloads_by_number={99: {"state": "closed"}},
        pr_payloads_by_number={912: unreadable},
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    with pytest.raises(AgentLoopError) as failure:
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    message = str(failure.value)
    # The progress boundary names the staged parent, phase, stage and child ...
    assert "Issue #56 could not authenticate phase 1 (`1`) from child issue #99" in message
    assert "then rerun the parent" in message
    # ... while preserving the underlying cause.
    assert "state could not be determined" in message
    assert "#912" in message
    assert not any("AGENT_PLAN_PHASE_IMPLEMENTATION" in comment for comment in runner.comments)
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)


@pytest.mark.parametrize("automation", ["agent-pr", "human-action"])
def test_staged_parent_names_the_phase_when_a_child_state_is_malformed(tmp_path, automation):
    """An unreadable child issue state names the parent, phase, stage and child."""
    plan, created, summary = staged_legacy_plan_records(
        stage_count=1, automations=(automation,)
    )
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
    ]
    if automation == "agent-pr":
        parent_comments.append(phase_handoff_comment(plan, created, 1))
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_payloads_by_number={99: {"state": "merged"}},
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    with pytest.raises(AgentLoopError) as failure:
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    message = str(failure.value)
    assert "Issue #56 could not authenticate phase 1 (`1`) from child issue #99" in message
    assert "reported unexpected state 'merged'" in message
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)


def test_legacy_rerun_with_recorded_stage_ids_resumes(tmp_path, capsys, monkeypatch):
    """Matrix row `legacy-topology-rerun`: recorded stage identity and hint."""
    resumed = []
    def resume(_runner, **kwargs):
        resumed.append(kwargs)
        return 0
    monkeypatch.setattr(plan_execution, "_implement_approved_issue", resume)
    plan, created, summary = staged_v1_recorded_plan_records()
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
    ]
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={99: []},
        issue_payloads_by_number={99: {"state": "open"}},
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    output = capsys.readouterr().out
    # Stage identity comes from the recorded summary, not the ordinal fallback.
    assert "recorded-stage-1: in progress (#99)" in output
    assert "recorded-stage-2: pending" in output
    # A legacy handoff resumes as direct implementation, never child planning.
    assert [call["issue_number"] for call in resumed] == [99]
    assert "--plan-first" not in output
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)
    assert not any("AGENT_PLAN_PHASE_IMPLEMENTATION" in comment for comment in runner.comments)


def test_legacy_rerun_without_recorded_stage_ids_uses_the_ordinal_fallback(tmp_path, capsys):
    """Matrix row `legacy-topology-rerun`: ordinal identity and `none` obligations."""
    plan, created, summary = staged_legacy_plan_records(stage_count=2)
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
        phase_handoff_comment(plan, created, 2),
    ]
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={
            99: [child_pr_handoff_comment(99, 912)],
            100: [child_pr_handoff_comment(100, 913)],
        },
        issue_payloads_by_number={99: {"state": "closed"}, 100: {"state": "closed"}},
        pr_payloads_by_number={
            912: pr_payload_for_state(912, "MERGED"),
            913: pr_payload_for_state(913, "MERGED"),
        },
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    output = capsys.readouterr().out
    assert "1: delivered by child issue #99 with merged PR #912" in output
    assert "2: delivered by child issue #100 with merged PR #913" in output
    # A legacy summary records no obligations, so both report `none`.
    assert "Retained-parent obligations: none." in output
    assert "Final-integration obligations: none." in output
    assert "No parent-side work remains" in output


def test_legacy_rerun_reports_recorded_summary_obligations(tmp_path, capsys):
    """Matrix row `legacy-topology-rerun`: obligations come from the summary."""
    plan, created, summary = staged_v1_recorded_plan_records()
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
        phase_handoff_comment(plan, created, 2),
    ]
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={
            99: [child_pr_handoff_comment(99, 912)],
            100: [child_pr_handoff_comment(100, 913)],
        },
        issue_payloads_by_number={99: {"state": "closed"}, 100: {"state": "closed"}},
        pr_payloads_by_number={
            912: pr_payload_for_state(912, "MERGED"),
            913: pr_payload_for_state(913, "MERGED"),
        },
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    output = capsys.readouterr().out
    assert "recorded-stage-1: delivered by child issue #99 with merged PR #912" in output
    assert "Retained-parent obligations: required" in output
    assert "The recorded rollout note." in output
    assert "Final-integration obligations: required" in output
    assert "Wire the recorded stages together." in output
    assert "remains open pending that operator-owned parent work" in output
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)


@pytest.mark.parametrize("surface", ["child-context", "pr-evidence"])
def test_staged_parent_names_the_phase_when_a_child_payload_is_unreadable(tmp_path, surface):
    """Unreadable child-context or PR-evidence output still names the phase.

    `gh ... view --json` output that is not JSON raises inside the GitHub
    readers, which is where it is translated to an `AgentLoopError`; the
    progress boundary then attaches the parent, phase, stage and child.
    """
    plan, created, summary = staged_legacy_plan_records()
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
    ]
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={99: [child_pr_handoff_comment(99, 912)]},
        issue_payloads_by_number={99: {"state": "closed"}},
        pr_payloads_by_number={912: pr_payload_for_state(912, "MERGED")},
        malformed_issue_view_numbers=(99,) if surface == "child-context" else (),
        malformed_pr_view_numbers=(912,) if surface == "pr-evidence" else (),
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    with pytest.raises(AgentLoopError) as failure:
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)
    message = str(failure.value)
    assert "Issue #56 could not authenticate phase 1 (`1`) from child issue #99" in message
    assert "then rerun the parent" in message
    # The underlying unreadable-payload cause survives.
    assert "GitHub CLI output is not JSON" in message
    assert failure.value.__cause__ is not None
    assert not any("AGENT_PLAN_PHASE_IMPLEMENTATION" in comment for comment in runner.comments)
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)


def test_staged_progress_wraps_a_raw_parsing_failure_with_phase_context(monkeypatch, tmp_path):
    """The boundary's defence-in-depth layer labels a non-AgentLoopError too."""
    created = (
        CreatedPhaseIssue(phase=_recorded("One"), issue_url=None, issue_number=99),
    )

    def _raise(*_args, **_kwargs):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")

    monkeypatch.setattr(
        phase_progress_module, "find_phase_implementation_handoffs_for_parent",
        lambda *_args, **_kwargs: (_handoff(1, 99),),
    )
    monkeypatch.setattr(phase_progress_module, "get_issue_state", _raise)

    with pytest.raises(AgentLoopError) as failure:
        resolve_staged_phase_progress(
            _ExplodingRunner(),
            config=make_config(tmp_path),
            parent_issue=56,
            parent_comments=(),
            outcome=_outcome(created),
        )
    message = str(failure.value)
    assert "Issue #56 could not authenticate phase 1 (`1`) from child issue #99" in message
    assert "Expecting value" in message
    assert isinstance(failure.value.__cause__, ValueError)


def test_later_closed_human_stage_is_reported_while_an_earlier_phase_is_open(tmp_path, capsys, monkeypatch):
    """A human stage closed ahead of its turn renders as attested, not pending.

    The earlier agent phase is still the selected, resumable one: the operator
    keeps its hint, and the closed human stage confers no authority to skip it.
    """
    resumed = []
    def resume(_runner, **kwargs):
        resumed.append(kwargs)
        return 0
    monkeypatch.setattr(plan_execution, "_implement_approved_issue", resume)
    plan, created, summary = staged_legacy_plan_records(
        stage_count=3, automations=("agent-pr", "human-action", "agent-pr")
    )
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
        phase_handoff_comment(plan, created, 1),
    ]
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_comments_by_number={99: [], 100: [], 101: []},
        issue_payloads_by_number={
            99: {"state": "open"}, 100: {"state": "closed"}, 101: {"state": "open"},
        },
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    output = capsys.readouterr().out
    assert "1: in progress (#99)" in output
    assert "2: complete (#100, human attestation)" in output
    assert "2: pending" not in output
    # The still-open earlier phase remains the resume target.
    assert [call["issue_number"] for call in resumed] == [99]
    # No PR evidence is read for the human stage, and phase 3 stays unread.
    assert not any(cmd[:3] == ["gh", "pr", "view"] for cmd, _cwd in runner.commands)
    assert not any(
        cmd[:2] == ["gh", "api"] and cmd[2].endswith("/issues/101")
        for cmd, _cwd in runner.commands
    )
    assert not any("AGENT_PLAN_PHASE_IMPLEMENTATION" in comment for comment in runner.comments)
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)


def test_human_first_topology_reports_a_later_closed_human_stage(tmp_path, capsys):
    """A later human stage is resolved even when no phase handoff exists.

    A human stage never carries a phase handoff, so its attestation cannot be
    conditioned on one: here phase 1 is human and still open, phase 2 is human
    and already closed, and the parent carries no handoff at all.
    """
    plan, created, summary = staged_legacy_plan_records(
        stage_count=3, automations=("human-action", "human-action", "agent-pr")
    )
    parent_comments = approved_plan_comments(plan) + [
        {"author": {"login": "bot"}, "createdAt": "2026-09-20T00:00:02Z", "body": summary},
    ]
    runner = FakeRunner(
        issue_comments=parent_comments,
        issue_payloads_by_number={
            99: {"state": "open"}, 100: {"state": "closed"}, 101: {"state": "open"},
        },
    )
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    output = capsys.readouterr().out
    assert "1: pending human work (#99)" in output
    assert "2: complete (#100, human attestation)" in output
    assert "2: pending" not in output
    # Phase 1 is still the selected phase and stops the run.
    assert "phase 1 (`1`) requires human work (human-action) on child issue #99" in output
    # No PR evidence for a human stage, and the later agent phase stays unread.
    assert not any(cmd[:3] == ["gh", "pr", "view"] for cmd, _cwd in runner.commands)
    assert not any(
        cmd[:2] == ["gh", "api"] and cmd[2].endswith("/issues/101")
        for cmd, _cwd in runner.commands
    )
    assert not any("AGENT_PLAN_PHASE_IMPLEMENTATION" in comment for comment in runner.comments)
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in runner.commands)


# --- #925: degraded decomposition assessments --------------------------------

from coding_review_agent_loop.decomposition import (  # noqa: E402
    create_decomposition_child_issues as _deg_create_children,
)
from coding_review_agent_loop.errors import AgentInvocationError as _DegInvocationError  # noqa: E402

_DEG_DECOMP_PHASE = {
    "title": "Schema helpers",
    "scope": "Add parser dataclasses and tests.",
    "non_goals": "No live orchestrator switch.",
    "dependency_notes": "First phase; no dependencies.",
    "rollout_risk": "low - internal only.",
    "validation": "Run python -m pytest tests/test_agent_loop.py.",
    "parent_context": "Approved plan slice: add schema helpers and preserve behavior.",
    "automation": "agent-pr",
    "depends_on": [],
}
_DEG_DECOMP_IMPACT = {
    "status": "modified",
    "rationale": "Decomposition changes the parser.",
    "affected_components": ["protocol parser"],
    "dependencies": ["repair preservation"],
    "execution_data_flows": ["response -> parser -> seam"],
    "persistence": ["round metadata"],
    "public_contracts": ["architecture_impact status"],
    "security_boundaries": ["agent payload trust boundary"],
    "canonical_document_action": "update",
    "canonical_document_path": "ARCHITECTURE.md",
    "canonical_document_rationale": "Document the degraded status.",
}


def _deg_decomposition(impact):
    payload = json.loads(plan_decomposition_json(_DEG_DECOMP_PHASE))
    if impact is None:
        payload.pop("architecture_impact")
    else:
        payload["architecture_impact"] = impact
    return json.dumps(payload)


def _deg_decompose_runner(decomposition_outputs):
    return FakeRunner(
        claude_outputs=[structured_plan_state(summary="Add schema helpers."), *decomposition_outputs],
        codex_outputs=["Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"],
        issue_urls=["https://github.com/OWNER/REPO/issues/101"],
    )


@pytest.mark.parametrize(
    "impact",
    [None, {"status": "modified", "rationale": "Something changed."}],
    ids=["omitted", "uncorroborated"],
)
def test_degraded_decomposition_publishes_no_child_issue_or_checkpoint(tmp_path, impact):
    runner = _deg_decompose_runner([_deg_decomposition(impact)])
    config = make_config(tmp_path, plan_execution_mode="decompose-only", agent_max_retries=0)

    with pytest.raises(_DegInvocationError) as error:
        run_issue_loop(runner, issue_number=56, config=config, plan_first=True)

    assert runner.issues == []
    assert not any("Topology checkpoint recorded" in comment for comment in runner.comments)
    preserved = error.value.preserved_unsatisfied_response
    assert preserved is not None
    assert "architecture_impact" in preserved.diagnostic
    assert "`changed` or `unchanged`" in preserved.diagnostic
    expected = [] if impact is None else ["degraded-to-undetermined"]
    assert [r.outcome for r in preserved.architecture_impact_degradations] == expected
    assert error.value.failure_category == "deterministic"


def test_create_children_guard_refuses_an_unsatisfied_decomposition(tmp_path):
    decomposition = parse_plan_decomposition(
        _deg_decomposition(None), required_architecture_impact_contract=1
    )
    runner = FakeRunner()
    with pytest.raises(AgentLoopError, match="absent or undetermined"):
        _deg_create_children(
            runner,
            config=make_config(tmp_path),
            parent_issue=56,
            approved_plan=structured_plan_state(summary="Add schema helpers."),
            decomposition=decomposition,
        )
    assert runner.issues == []
    assert runner.comments == []


def _deg_checkpoint_comment(runner):
    (checkpoint,) = [c for c in runner.comments if "Topology checkpoint recorded" in c]
    return checkpoint


def test_accepted_corroborated_decomposition_surfaces_records_without_changing_checkpoint(tmp_path):
    degraded_runner = _deg_decompose_runner([_deg_decomposition(_DEG_DECOMP_IMPACT)])
    assert run_issue_loop(
        degraded_runner, issue_number=56,
        config=make_config(tmp_path / "degraded", plan_execution_mode="decompose-only"),
        plan_first=True,
    ) == 0
    clean_runner = _deg_decompose_runner(
        [_deg_decomposition(dict(_DEG_DECOMP_IMPACT, status="changed"))]
    )
    assert run_issue_loop(
        clean_runner, issue_number=56,
        config=make_config(tmp_path / "clean", plan_execution_mode="decompose-only"),
        plan_first=True,
    ) == 0

    assert len(degraded_runner.issues) == 1
    degradation_comments = [
        c for c in degraded_runner.comments if "Decomposition parse degradations" in c
    ]
    assert len(degradation_comments) == 1
    assert "normalized-to-changed" in degradation_comments[0]
    assert "<!--" not in degradation_comments[0]
    assert not any("parse degradations" in c for c in clean_runner.comments)
    # The topology checkpoint payload and body are identical to an undegraded one.
    assert _deg_checkpoint_comment(degraded_runner) == _deg_checkpoint_comment(clean_runner)


def test_valid_checkpoint_reuses_unchanged_through_the_orchestrator_decode(tmp_path):
    """A pre-existing checkpoint is reused with no contract check and no records."""
    first = _deg_decompose_runner([_deg_decomposition(dict(_DEG_DECOMP_IMPACT, status="changed"))])
    first.issue_urls = []  # child creation fails after the checkpoint is posted
    plan = structured_plan_state(summary="Add schema helpers.")
    with pytest.raises(Exception):
        run_issue_loop(
            first, issue_number=56,
            config=make_config(tmp_path / "first", plan_execution_mode="decompose-only"),
            plan_first=True,
        )
    checkpoint_body = _deg_checkpoint_comment(first)
    restored = find_existing_topology_checkpoint(
        (IssueComment(author="bot", created_at=None, body=checkpoint_body),),
        parent_issue=56,
        plan_hash=approved_plan_hash(plan),
        mode="decompose-only",
    )
    assert restored is not None and restored.architecture_impact["status"] == "changed"

    def plan_record(body, role, state=None):
        return {
            "author": {"login": "bot"},
            "createdAt": "2026-05-23T00:00:00Z",
            "body": _attach_round_metadata(
                body,
                PostedRoundMetadata(
                    flow="plan", role=role, agent="Claude" if role == "coder" else "Codex",
                    round_number=1, subject=_plan_subject(plan), state=state,
                ),
            ),
        }

    second = FakeRunner(
        issue_comments=[
            plan_record(plan, "coder"),
            plan_record(
                "Plan looks sound.\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex",
                "reviewer", "approved",
            ),
            {"author": {"login": "bot"}, "createdAt": "2026-05-23T00:00:02Z", "body": checkpoint_body},
        ],
        issue_urls=["https://github.com/OWNER/REPO/issues/101"],
    )
    assert run_issue_loop(
        second, issue_number=56,
        config=make_config(tmp_path / "second", plan_execution_mode="decompose-only"),
        plan_first=True,
    ) == 0
    # Reused without a new decomposition turn, with no degradation surfacing.
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in second.commands)
    assert len(second.issues) == 1
    assert not any("parse degradations" in c for c in second.comments)


# ---------------------------------------------------------------------------
# Signed child-plan supersession, digest-bound re-plan lineage (#936)
# ---------------------------------------------------------------------------

from coding_review_agent_loop.decomposition import (  # noqa: E402
    AuthorizedReplanLineage,
    ChildPlanRebindRecord,
    authorized_replan_lineage,
    child_plan_supersession_digest,
    collect_child_plan_supersessions,
    find_child_plan_rebind_records,
    format_child_plan_rebind_section,
    format_child_plan_supersession_comment,
    parse_child_plan_supersession_records,
)
from coding_review_agent_loop.decomposition import approved_plan_hash as _m936_plan_hash  # noqa: E402
from coding_review_agent_loop.round_metadata import (
    PostedRoundMetadata as _M936Metadata,
    _attach_round_metadata as _m936_attach,
    _decode_round_metadata as _m936_decode,
    _encode_round_metadata as _m936_encode,
    _plan_subject as _m936_subject,
)


class _M936Comment:
    def __init__(self, body):
        self.body = body


def _m936_signed(superseded="aaaa000000000001", **overrides):
    fields = dict(
        child_issue=56, parent_issue=55, stage_id="stage-one",
        superseded_plan_hash=superseded, rationale="Contract tightened.",
    )
    fields.update(overrides)
    return format_child_plan_supersession_comment(**fields)


def _m936_collect(comments):
    return collect_child_plan_supersessions(
        [_M936Comment(body) for body in comments],
        child_issue=56, parent_issue=55, stage_id="stage-one",
    )


def test_m936_supersession_record_round_trips_with_a_stable_digest():
    body = _m936_signed()
    records, ignored = parse_child_plan_supersession_records(
        body, comment_locator="child issue #56 comment 1", comment_index=0
    )
    assert ignored == () and len(records) == 1
    record = records[0]
    assert (record.child_issue, record.parent_issue, record.stage_id) == (56, 55, "stage-one")
    assert record.superseded_plan_hash == "aaaa000000000001"
    payload = json.loads(body.split("```json\n", 1)[1].split("\n```", 1)[0])
    assert record.digest == child_plan_supersession_digest(payload)
    assert re.fullmatch(r"[0-9a-f]{64}", record.digest)
    # Key order in the posted JSON never changes the digest.
    assert record.digest == child_plan_supersession_digest(dict(reversed(list(payload.items()))))


def test_m936_unsigned_and_malformed_records_never_authorize():
    unsigned = _m936_signed().replace("\n-- Human Reviewer", "")
    malformed = _m936_signed().replace('"rationale": "Contract tightened."', '"rationale": ""')
    extra_key = _m936_signed().replace('"kind"', '"surprise": 1,\n  "kind"')
    ignored = []
    found = collect_child_plan_supersessions(
        [_M936Comment(unsigned), _M936Comment(malformed), _M936Comment(extra_key)],
        child_issue=56, parent_issue=55, stage_id="stage-one", ignored_sink=ignored,
    )
    assert found == ()
    assert len(ignored) == 2 and all("ignored" in note for note in ignored)


@pytest.mark.parametrize(
    "overrides", [{"child_issue": 57}, {"parent_issue": 54}, {"stage_id": "stage-two"}]
)
def test_m936_signed_record_for_another_identity_fails_closed(overrides):
    with pytest.raises(AgentLoopError, match="Human decision required"):
        _m936_collect([_m936_signed(**overrides)])


def test_m936_duplicates_collapse_and_distinct_hashes_coexist():
    found = _m936_collect(
        [_m936_signed(), _m936_signed(), _m936_signed(superseded="bbbb000000000002")]
    )
    assert [record.superseded_plan_hash for record in found] == [
        "aaaa000000000001", "bbbb000000000002",
    ]
    # The earliest identical record keeps its comment position.
    assert found[0].comment_index == 0


def test_m936_two_distinct_records_for_one_hash_fail_closed_naming_both():
    with pytest.raises(AgentLoopError) as excinfo:
        _m936_collect([_m936_signed(), _m936_signed(rationale="A different reason.")])
    message = str(excinfo.value)
    assert "comment 1" in message and "comment 2" in message
    assert "never chosen by comment order" in message


def _m936_round(plan, number, *, prior=None, digest=None, superseded=None):
    return _m936_attach(plan, _M936Metadata(
        flow="plan", role="coder", agent="Claude", round_number=number,
        subject=_m936_subject(plan),
        prior_plan_subject=_m936_subject(prior) if prior is not None else None,
        canonical_plan=plan,
        plan_supersession_digest=digest, plan_supersession_superseded_hash=superseded,
    ))


def _m936_lineage(bodies, *, through_round=None, signed_bodies=None):
    comments = [_M936Comment(body) for body in bodies]
    supersessions = collect_child_plan_supersessions(
        [_M936Comment(body) for body in (signed_bodies if signed_bodies is not None else bodies)],
        child_issue=56, parent_issue=55, stage_id="stage-one",
    )
    old_hash = _m936_plan_hash("Old plan.")
    digest = _m936_collect([_m936_signed(superseded=old_hash)])[0].digest
    return authorized_replan_lineage(
        comments, superseded_hash=old_hash, digest=digest,
        supersessions=supersessions, through_round=through_round,
    ), digest, old_hash


def test_m936_valid_lineage_spans_reviewer_only_round_gaps():
    old_hash = _m936_plan_hash("Old plan.")
    signed = _m936_signed(superseded=old_hash)
    digest = _m936_collect([signed])[0].digest
    bodies = [
        _m936_round("Old plan.", 1),
        signed,
        _m936_round("New plan.", 3, prior="Old plan.", digest=digest, superseded=old_hash),
        _m936_round("Newer plan.", 5, prior="New plan.", digest=digest, superseded=old_hash),
    ]
    lineage, _digest, _old = _m936_lineage(bodies)
    assert isinstance(lineage, AuthorizedReplanLineage)
    assert lineage.round_numbers == (3, 5)
    assert lineage.latest_plan_hash == _m936_plan_hash("Newer plan.")
    bounded, _digest, _old = _m936_lineage(bodies, through_round=3)
    assert isinstance(bounded, AuthorizedReplanLineage) and bounded.round_numbers == (3,)


def test_m936_lineage_rejects_every_unauthorized_shape():
    old_hash = _m936_plan_hash("Old plan.")
    signed = _m936_signed(superseded=old_hash)
    digest = _m936_collect([signed])[0].digest
    other = "f" * 64
    bound = dict(digest=digest, superseded=old_hash)
    cases = {
        "no digest": [_m936_round("Old plan.", 1), _m936_round("Later plan.", 2, prior="Old plan."), signed],
        "different record": [
            _m936_round("Old plan.", 1), signed,
            _m936_round("New plan.", 2, prior="Old plan.", **bound),
            _m936_round("Newer plan.", 3, prior="New plan.", digest=other, superseded=old_hash),
        ],
        "unbound follower": [
            _m936_round("Old plan.", 1), signed,
            _m936_round("New plan.", 2, prior="Old plan.", **bound),
            _m936_round("Newer plan.", 3, prior="New plan."),
        ],
        "gap": [
            _m936_round("Old plan.", 1), signed,
            _m936_round("New plan.", 2, prior="Old plan.", **bound),
            _m936_round("Newest plan.", 4, prior="Deleted middle plan.", **bound),
        ],
        "not based on superseded": [
            _m936_round("Old plan.", 1), _m936_round("Other plan.", 2, prior="Old plan."), signed,
            _m936_round("New plan.", 3, prior="Other plan.", **bound),
        ],
        "before signed comment": [
            _m936_round("Old plan.", 1),
            _m936_round("New plan.", 2, prior="Old plan.", **bound),
            signed,
        ],
    }
    for name, bodies in cases.items():
        lineage, _digest, _old = _m936_lineage(bodies)
        assert isinstance(lineage, str), name
    # The bound signed record was deleted after binding.
    deleted, _digest, _old = _m936_lineage(
        [_m936_round("Old plan.", 1), _m936_round("New plan.", 2, prior="Old plan.", **bound)],
        signed_bodies=[],
    )
    assert isinstance(deleted, str) and "not discoverable" in deleted


def test_m936_round_metadata_encoding_is_byte_stable_without_the_binding():
    legacy = _M936Metadata(
        flow="plan", role="coder", agent="Claude", round_number=1, subject="s",
        canonical_plan="Plan.",
    )
    from coding_review_agent_loop.round_transport import decode_mapping

    assert not any(key.startswith("plan_supersession") for key in decode_mapping(_m936_encode(legacy)))
    assert _m936_decode(_m936_encode(legacy)) == legacy
    bound = dataclasses.replace(
        legacy, plan_supersession_digest="a" * 64, plan_supersession_superseded_hash="b" * 16
    )
    decoded = _m936_decode(_m936_encode(bound))
    assert decoded.plan_supersession_digest == "a" * 64
    assert decoded.plan_supersession_superseded_hash == "b" * 16
    with pytest.raises(ValueError):
        dataclasses.replace(legacy, plan_supersession_digest="a" * 64)


def test_m936_rebind_audit_record_round_trips_with_its_comment_index():
    record = ChildPlanRebindRecord(
        child_issue=56, pr_number=77, superseded_plan_hash="a" * 16, new_plan_hash="b" * 16,
        plan_supersession_digest="c" * 64, first_replan_round=2, approved_round=3,
    )
    found = find_child_plan_rebind_records(
        [_M936Comment("noise"), _M936Comment(format_child_plan_rebind_section(record))]
    )
    assert found == (dataclasses.replace(record, comment_index=1),)


# --- #1207: bounded child titles and long-title child discovery -------------

from types import SimpleNamespace as _NS1207

from coding_review_agent_loop.decomposition import (
    PHASE_ISSUE_TITLE_LIMIT,
    _legacy_phase_issue_title,
    _phase_issue_title,
    _phase_issue_title_matches,
)
from coding_review_agent_loop.github import get_issue_found

_LONG_TITLE_1207 = "Extract architecture_contract.py " + "architecture-impact helpers " * 8


def _long_topology_1207(plan: str):
    topology = _fresh_recovery_topology(plan)
    phases = tuple(
        dataclasses.replace(
            phase,
            title=f"{_LONG_TITLE_1207}{index}",
            depends_on=tuple(f"{_LONG_TITLE_1207}1" for _ in phase.depends_on),
        )
        for index, phase in enumerate(topology.phases, start=1)
    )
    return dataclasses.replace(topology, phases=phases)


def _legacy_child_1207(phase, plan, number, parent=56):
    child = _fresh_child_issue(phase, plan, number)
    child["title"] = _legacy_phase_issue_title(parent, phase.position, phase)
    return child


def _run_1207(runner, tmp_path, topology, plan, comments=(), dry_run=False):
    return create_decomposition_child_issues(
        runner,
        config=make_config(tmp_path, dry_run=dry_run) if dry_run else make_config(tmp_path),
        parent_issue=56,
        approved_plan=plan,
        decomposition=topology,
        topology_source="approved-plan-v1",
        issue_comments=comments,
        mode="implement-by-phase",
        strategy="staged",
        execution_strategy_contract_version=1,
        recommendation_digest="recommendation-digest",
        preflight_only=True,
    )


def _summary_comment_1207(topology, plan, children):
    created = [
        CreatedPhaseIssue(phase=phase, issue_url=child["url"], issue_number=child["number"])
        for phase, child in zip(topology.phases, children)
    ]
    body = format_decomposition_parent_summary(
        parent_issue=56,
        mode="implement-by-phase",
        plan_hash=approved_plan_hash(plan),
        created=created,
        topology_source="approved-plan-v1",
        strategy="staged",
        execution_strategy_contract_version=1,
        recommendation_digest="recommendation-digest",
        plan_subject="plan subject",
    )
    return _NS1207(body=body)


def test_new_long_phase_title_keeps_marker_and_bound():
    for automation in ("agent-pr", "human-action"):
        phase = dataclasses.replace(
            _fresh_recovery_topology().phases[0], title="x" * 400, automation=automation
        )
        title = _phase_issue_title(56, 7, phase)
        assert len(title) <= PHASE_ISSUE_TITLE_LIMIT
        assert title.endswith(" (from #56)")
        assert "Phase 7: " in title
        assert _phase_issue_title_matches(title, 56, 7, phase)
        assert title.startswith("[Human] ") == (automation == "human-action")


@pytest.mark.parametrize("automation", ["agent-pr", "human-action", "manual-close"])
@pytest.mark.parametrize("title", ["API", "Short title", "y" * 70])
def test_short_phase_titles_are_byte_identical(title, automation):
    phase = dataclasses.replace(
        _fresh_recovery_topology().phases[0], title=title, automation=automation
    )
    prefix = "[Human] " if automation in {"human-action", "manual-close"} else ""
    old = f"{prefix}Phase 3: {title} (from #56)"[:120]
    assert _phase_issue_title(56, 3, phase) == old


def test_legacy_truncated_title_matches_only_same_phase():
    phase = dataclasses.replace(_fresh_recovery_topology().phases[0], title="z" * 300)
    legacy = _legacy_phase_issue_title(56, 1, phase)
    assert len(legacy) == 120 and "(from #56)" not in legacy
    assert _phase_issue_title_matches(legacy, 56, 1, phase)
    other = dataclasses.replace(phase, title="q" * 300)
    assert not _phase_issue_title_matches(legacy, 56, 1, other)


def test_recorded_legacy_children_are_adopted_when_searches_miss_them(tmp_path):
    plan = "Approved fresh staged plan"
    topology = _long_topology_1207(plan)
    children = [_legacy_child_1207(p, plan, 200 + i) for i, p in enumerate(topology.phases, 1)]
    runner = FakeRunner(
        search_issues_payload=[],
        issue_payloads_by_number={child["number"]: child for child in children},
    )
    comments = (_summary_comment_1207(topology, plan, children),)

    recovered = _run_1207(runner, tmp_path, topology, plan, comments)

    assert [item.origin for item in recovered] == ["adopted", "adopted"]
    assert [item.issue_number for item in recovered] == [201, 202]
    assert not runner.issues


def test_body_search_adopts_long_title_children_without_summary(tmp_path):
    plan = "Approved fresh staged plan"
    topology = _long_topology_1207(plan)
    children = [_legacy_child_1207(p, plan, 300 + i) for i, p in enumerate(topology.phases, 1)]
    runner = FakeRunner(search_issues_payload=[[], [], children])

    recovered = _run_1207(runner, tmp_path, topology, plan)

    assert [item.issue_number for item in recovered] == [301, 302]
    assert "Child phase issue for parent #56" in runner.search_issues_calls[2]


def test_duplicate_search_and_recorded_hit_adopted_once(tmp_path):
    plan = "Approved fresh staged plan"
    topology = _fresh_recovery_topology(plan)
    children = [_fresh_child_issue(p, plan, 400 + i) for i, p in enumerate(topology.phases, 1)]
    runner = FakeRunner(
        search_issues_payload=children,
        issue_payloads_by_number={child["number"]: child for child in children},
    )
    comments = (_summary_comment_1207(topology, plan, children),)

    recovered = _run_1207(runner, tmp_path, topology, plan, comments)

    assert [item.origin for item in recovered] == ["adopted", "adopted"]


def test_bodyless_search_hit_is_completed_by_direct_read(tmp_path):
    plan = "Approved fresh staged plan"
    topology = _long_topology_1207(plan)
    children = [_legacy_child_1207(p, plan, 500 + i) for i, p in enumerate(topology.phases, 1)]
    bodyless = [{**child, "body": None} for child in children]
    runner = FakeRunner(
        search_issues_payload=bodyless,
        issue_payloads_by_number={child["number"]: child for child in children},
    )
    comments = (_summary_comment_1207(topology, plan, children),)

    recovered = _run_1207(runner, tmp_path, topology, plan, comments)

    assert [item.issue_number for item in recovered] == [501, 502]


def _unadopted_phases_1207(recovered):
    return [item for item in recovered if item.origin != "adopted"]


@pytest.mark.parametrize("variant", ["empty-body", "foreign-parent", "no-identity", "unreadable"])
def test_recorded_references_without_valid_identity_are_not_adopted(tmp_path, variant):
    plan = "Approved fresh staged plan"
    topology = _long_topology_1207(plan)
    children = [_legacy_child_1207(p, plan, 600 + i) for i, p in enumerate(topology.phases, 1)]
    bad = dict(children[0])
    if variant == "empty-body":
        bad["body"] = ""
        bad["title"] = _phase_issue_title(56, 1, topology.phases[0])
    elif variant == "foreign-parent":
        phase = topology.phases[0]
        foreign_identity = phase_identity(
            parent_issue=99,
            plan_hash=approved_plan_hash(plan),
            topology_source="approved-plan-v1",
            phase_index=1,
            phase=phase,
            stage_id=phase.stage_id,
            execution_strategy_contract_version=1,
        )
        bad["body"] = format_phase_issue_body(
            repo="OWNER/REPO",
            parent_issue=99,
            approved_plan=plan,
            phase=phase,
            created_so_far=(),
            phase_identity_value=foreign_identity,
            topology_source="approved-plan-v1",
            phase_index=1,
            phase_plan_hash=approved_plan_hash(plan),
            strategy="staged",
            recommendation_digest="recommendation-digest",
            execution_strategy_contract_version=1,
        )
    elif variant == "no-identity":
        bad["body"] = "Unrelated body mentioning nothing."
    by_number = {child["number"]: child for child in children[1:]}
    if variant != "unreadable":
        by_number[bad["number"]] = bad
    runner = FakeRunner(
        search_issues_payload=[],
        issue_payloads_by_number=by_number,
        malformed_issue_view_numbers={601} if variant == "unreadable" else None,
    )
    comments = (_summary_comment_1207(topology, plan, children),)

    recovered = _run_1207(runner, tmp_path, topology, plan, comments)

    if variant == "unreadable":
        assert any(
            cmd[:4] == ["gh", "issue", "view", "601"] for cmd, _cwd in runner.commands
        )
    assert recovered[0].origin != "adopted"
    assert recovered[0].issue_number != 601


def test_recorded_empty_body_issue_not_adopted_by_title_non_fresh(tmp_path):
    topology = _fresh_recovery_topology("p")
    topology = dataclasses.replace(
        topology,
        phases=tuple(dataclasses.replace(ph, title=_LONG_TITLE_1207 + str(i)) for i, ph in enumerate(topology.phases)),
    )
    plan = "Approved plan"
    phase = topology.phases[0]
    empty = {
        "number": 700,
        "title": _phase_issue_title(56, 1, phase),
        "url": "https://github.com/OWNER/REPO/issues/700",
        "body": "",
    }
    metadata = _NS1207(
        body=format_decomposition_parent_summary(
            parent_issue=56,
            mode="implement-by-phase",
            plan_hash=approved_plan_hash(plan),
            created=[CreatedPhaseIssue(phase=phase, issue_url=empty["url"], issue_number=700)],
        )
    )
    runner = FakeRunner(search_issues_payload=[], issue_payloads_by_number={700: empty})

    recovered = create_decomposition_child_issues(
        runner,
        config=make_config(tmp_path),
        parent_issue=56,
        approved_plan=plan,
        decomposition=topology,
        topology_source="model",
        issue_comments=(metadata,),
        mode="implement-by-phase",
        preflight_only=True,
    )

    assert all(item.issue_number != 700 for item in recovered)


def test_get_issue_found_dry_run_returns_none(tmp_path):
    runner = FakeRunner(issue_payloads_by_number={800: {"number": 800, "title": "t", "body": "b", "url": "u"}})
    assert get_issue_found(runner, config=make_config(tmp_path, dry_run=True), issue_number=800) is None
    live = get_issue_found(runner, config=make_config(tmp_path), issue_number=800)
    assert live is not None and live.number == 800 and live.body == "b"


def _call_1207(runner, tmp_path, topology, plan, *, comments=(), source="approved-plan-v1",
               preflight_only=False, dry_run=False, **config_overrides):
    config = make_config(tmp_path, dry_run=dry_run, **config_overrides) if (
        dry_run or config_overrides
    ) else make_config(tmp_path)
    kwargs = {}
    if source == "approved-plan-v1":
        kwargs = dict(
            strategy="staged",
            execution_strategy_contract_version=1,
            recommendation_digest="recommendation-digest",
        )
    return create_decomposition_child_issues(
        runner,
        config=config,
        parent_issue=56,
        approved_plan=plan,
        decomposition=topology,
        topology_source=source,
        issue_comments=comments,
        mode="implement-by-phase",
        preflight_only=preflight_only,
        **kwargs,
    )


def test_crash_recovery_adopts_body_search_child_and_creates_only_missing_phase(tmp_path):
    plan = "Approved fresh staged plan"
    topology = _long_topology_1207(plan)
    existing = _legacy_child_1207(topology.phases[0], plan, 901)
    runner = FakeRunner(
        search_issues_payload=[[], [], [existing]],
        issue_urls=["https://github.com/OWNER/REPO/issues/902"],
    )

    recovered = _call_1207(runner, tmp_path, topology, plan)

    assert [item.origin for item in recovered] == ["adopted", "created"]
    assert [item.issue_number for item in recovered] == [901, 902]
    assert len(runner.issues) == 1
    assert runner.issues[0]["title"] == _phase_issue_title(56, 2, topology.phases[1])
    # The adopted child keeps its legacy title: nothing edits or renames it.
    assert not any(cmd[:3] == ["gh", "issue", "edit"] for cmd, _cwd in runner.commands)


def test_new_long_title_child_is_created_bounded_and_rediscovered_by_title_search(tmp_path):
    plan = "Approved fresh staged plan"
    topology = _long_topology_1207(plan)
    runner = FakeRunner(
        search_issues_payload=[],
        issue_urls=[
            "https://github.com/OWNER/REPO/issues/910",
            "https://github.com/OWNER/REPO/issues/911",
        ],
    )

    created = _call_1207(runner, tmp_path, topology, plan)

    assert [item.origin for item in created] == ["created", "created"]
    submitted = [issue["title"] for issue in runner.issues]
    assert len(submitted) == 2
    for title in submitted:
        assert len(title) <= PHASE_ISSUE_TITLE_LIMIT
        assert title.endswith(" (from #56)")

    # A rerun whose title search returns the created issues adopts them.
    rerun_children = [
        {
            "number": 910 + index,
            "title": issue["title"],
            "url": f"https://github.com/OWNER/REPO/issues/{910 + index}",
            "body": issue["body"],
        }
        for index, issue in enumerate(runner.issues)
    ]
    rerun = FakeRunner(search_issues_payload=rerun_children)
    recovered = _call_1207(rerun, tmp_path, topology, plan, preflight_only=True)
    assert [item.origin for item in recovered] == ["adopted", "adopted"]
    assert [item.issue_number for item in recovered] == [910, 911]
    assert not rerun.issues


def _foreign_child_1207(phase, plan, number):
    other = 99
    identity = phase_identity(
        parent_issue=other,
        plan_hash=approved_plan_hash(plan),
        topology_source="approved-plan-v1",
        phase_index=phase.position,
        phase=phase,
        stage_id=phase.stage_id,
        execution_strategy_contract_version=1,
    )
    body = format_phase_issue_body(
        repo="OWNER/REPO",
        parent_issue=other,
        approved_plan=plan,
        phase=phase,
        created_so_far=(),
        phase_identity_value=identity,
        topology_source="approved-plan-v1",
        phase_index=phase.position,
        phase_plan_hash=approved_plan_hash(plan),
        strategy="staged",
        recommendation_digest="recommendation-digest",
        execution_strategy_contract_version=1,
    )
    return {
        "number": number,
        "title": _legacy_phase_issue_title(56, phase.position, phase),
        "url": f"https://github.com/OWNER/REPO/issues/{number}",
        "body": body,
    }


@pytest.mark.parametrize("through", ["search", "recorded"])
def test_foreign_parent_child_with_identical_legacy_title_is_not_adopted(tmp_path, through):
    plan = "Approved fresh staged plan"
    topology = _long_topology_1207(plan)
    foreign = _foreign_child_1207(topology.phases[0], plan, 950)
    comments = ()
    search = []
    by_number = {}
    if through == "search":
        search = [foreign]
    else:
        by_number = {950: foreign}
        comments = (
            _summary_comment_1207(
                topology, plan, [foreign, _legacy_child_1207(topology.phases[1], plan, 951)]
            ),
        )
    runner = FakeRunner(search_issues_payload=search, issue_payloads_by_number=by_number)

    recovered = _call_1207(
        runner, tmp_path, topology, plan, comments=comments, preflight_only=True,
        flat_child_limit=2,
    )

    assert all(item.issue_number != 950 for item in recovered)
    assert not runner.issues


def test_foreign_parent_child_with_identical_legacy_title_is_not_adopted_non_fresh(tmp_path):
    plan = "Approved plan"
    topology = _long_topology_1207(plan)
    foreign = _foreign_child_1207(topology.phases[0], plan, 960)
    runner = FakeRunner(search_issues_payload=[foreign])

    recovered = _call_1207(
        runner, tmp_path, topology, plan, source="model", preflight_only=True,
        flat_child_limit=2,
    )

    assert all(item.issue_number != 960 for item in recovered)
    assert not runner.issues


def _model_summary_1207(topology, plan, number_by_index):
    created = [
        CreatedPhaseIssue(
            phase=phase,
            issue_url=f"https://github.com/OWNER/REPO/issues/{number_by_index[i]}",
            issue_number=number_by_index[i],
        )
        for i, phase in enumerate(topology.phases, start=1)
    ]
    return _NS1207(
        body=format_decomposition_parent_summary(
            parent_issue=56,
            mode="implement-by-phase",
            plan_hash=approved_plan_hash(plan),
            created=created,
        )
    )


@pytest.mark.parametrize("variant", ["no-identity", "foreign-parent", "unreadable"])
def test_non_fresh_recorded_references_without_valid_identity_are_not_adopted(tmp_path, variant):
    plan = "Approved plan"
    topology = _long_topology_1207(plan)
    phase = topology.phases[0]
    by_number = {}
    if variant == "no-identity":
        by_number[970] = {
            "number": 970,
            "title": _phase_issue_title(56, 1, phase),
            "url": "https://github.com/OWNER/REPO/issues/970",
            "body": "Mentions #56 but carries no phase identity.",
        }
    elif variant == "foreign-parent":
        by_number[970] = _foreign_child_1207(phase, plan, 970)
    comments = (_model_summary_1207(topology, plan, {1: 970, 2: 971}),)
    runner = FakeRunner(
        search_issues_payload=[],
        issue_payloads_by_number=by_number,
        malformed_issue_view_numbers={970} if variant == "unreadable" else None,
    )

    recovered = _call_1207(
        runner, tmp_path, topology, plan, comments=comments, source="model",
        preflight_only=True, flat_child_limit=5,
    )

    if variant == "unreadable":
        assert any(
            cmd[:4] == ["gh", "issue", "view", "970"] for cmd, _cwd in runner.commands
        )
    assert all(item.issue_number not in {970} for item in recovered)
    assert recovered[0].origin != "adopted"
    assert not runner.issues


def test_duplicate_search_and_recorded_hit_fits_exact_child_limit(tmp_path):
    plan = "Approved fresh staged plan"
    topology = _fresh_recovery_topology(plan)
    children = [_fresh_child_issue(p, plan, 980 + i) for i, p in enumerate(topology.phases)]
    runner = FakeRunner(
        search_issues_payload=children,
        issue_payloads_by_number={child["number"]: child for child in children},
    )
    comments = (_summary_comment_1207(topology, plan, children),)

    recovered = _call_1207(
        runner, tmp_path, topology, plan, comments=comments, preflight_only=True,
        flat_child_limit=len(topology.phases),
    )

    assert [item.origin for item in recovered] == ["adopted", "adopted"]


def test_dry_run_recovery_makes_no_issue_view_reads_or_adoptions(tmp_path):
    plan = "Approved fresh staged plan"
    topology = _long_topology_1207(plan)
    children = [_legacy_child_1207(p, plan, 990 + i) for i, p in enumerate(topology.phases)]
    runner = FakeRunner(
        search_issues_payload=[],
        issue_payloads_by_number={child["number"]: child for child in children},
    )
    comments = (_summary_comment_1207(topology, plan, children),)

    recovered = _call_1207(
        runner, tmp_path, topology, plan, comments=comments, preflight_only=True, dry_run=True
    )

    assert all(item.origin != "adopted" for item in recovered)
    assert not any(cmd[:3] == ["gh", "issue", "view"] for cmd, _cwd in runner.commands)
    assert not runner.issues


# ---------------------------------------------------------------------------
# Per-child relaunch commands in the decomposition summary (#1331)
# ---------------------------------------------------------------------------

# Encoded record payload of the v1 case below, rendered by the summary code
# before #1331 added relaunch lines: the record payload must not change.
_PRE_1331_V1_PAYLOAD = (
    "v1_eNqllNtunDAQhl-l8vWu1vgMr9HLqkI-DLtuwVBs0kRR3r2DdxNtGlW5qC-Q7Zn5ML__4ZnYrcyTLXFOpPtG7BlSOS4rOfxjetkmm47W14LvB-IvcQwr7MXPJG2Tg5V0qjmQEssIpCNfC1Z_yQ3WbuuIG5dSltydTvBop2WEU8x5g3xSDXk53CHYBwT7FMHeI_gHBP8Uwd8jxAeE-BQhyAsKE2Je5hx3nfKubIgr-HKMe-qEcl4lP5AVfm0Yyseq5HEZbUoxnckhbeNYHwiDR_DbXtDnstoC56fezwmnvvQPsOZ6eyj6EJMd-5gwY60v6H_P60_SPRPrPSzFJg-9X2OBNVo81X6BMwIg9NnPC_QYmfoY8jUWYIwYtW6E207Gc284J2lOgFKRaQ67OG-fdXRPx-ViM-CnLRaNUfqqC-mkxJ09gkffUiGdeF3HgGmoVH0JkV5r2bLWD9Bo56gdDGVaAtOi4S0djBZSKq-Y08GZQDmXwpsgmVLGs7C7BKRmA28EF44JYXAudOt5O2jjHGjqmReUN164NnCnhZChlcH4EJhpBu4RobwPvFGK24YBbRqgQUsLRuhGty33frBMMoMsYxxtWwG0DZRSqYZ2kEYiwhgQgYYBCUrbQQ40WOkorhyVwvIAQqlBM-FV0yqmpBmUZw11VGuLzL29rgJVC1Zx7rrprivu3P3m0r0YvdQj4IIXZP8a5BbOm_uBvsQM95-jetnPE7ogXL0X4hnyjvb_OSq62JjQpzdTVbuSrjbJ7soz3GxLqjhVlirIVYrXtsHD1OSAkTIv8zhjK-V5W_3uYrssK7bDtQuPD_hH-gPdgbEC"
)

# A model-source (legacy) summary rendered before #1331; it must stay byte-identical.
_PRE_1331_LEGACY_BODY = (
    "Approved plan decomposed for issue #55.\n\nMode: decompose-only\nTopology source: model\n\n"
    "| Phase | Automation | Child issue | Risk |\n| --- | --- | --- | --- |\n"
    "| 1. Schema helpers | agent-pr | https://example/issues/61 | recorded |\n"
    "| 2. Ops rollout | human-action | #62 | recorded Human remark and closure required. |\n\n"
    "Every phase above has a GitHub child issue; this table is only a summary.\n\n"
    "<!-- AGENT_PLAN_DECOMPOSITION: v1_eNplj8FqwzAMhl-l6JwQWmgPfokddhwjaI6oA7JlbBlWSt59craysvlm-ff_fboDNpWIukoC9wZ4paRjLjBAaBHTiH5_eh_Ah5WXQj12h9TiBxVwl-MAuioTOHj1gSIeAnGmUq2hFbZxUM3VTRN9YsxM01prozpdjrANT0Wn36KXXA9FmKXpoyU15s0koiw9sZCXmKXSKIlvFspoZjrv3eDOZ5sErDR7aUnBnR73HVH7pv9sn6lGyoxptj_BcPjnWLqQ4ppomX_I1Uumb09bRLKwXG9zlVZ8F-7eDNsXYIJ_iw== -->\n"
    "-- coding-review-agent-loop"
)


def _relaunch_phase(stage_id, position, disposition, automation="agent-pr"):
    return PlanPhase(
        title=f"Stage {stage_id}", scope="Implement the stage.", non_goals="None.",
        dependency_notes="None.", rollout_risk="low", validation="Run tests.",
        parent_context="Approved slice.", automation=automation, stage_id=stage_id,
        position=position, deliverables=("Stage",), acceptance_criteria=("Tests pass",),
        execution_disposition=disposition,
    )


def _relaunch_summary_kwargs(**overrides):
    phases = (
        _relaunch_phase("s1", 1, EXECUTION_DISPOSITION_DIRECT),
        _relaunch_phase("s2", 2, EXECUTION_DISPOSITION_PLANNING),
        _relaunch_phase("s3", 3, None),
        _relaunch_phase("s4", 4, None, automation="human-action"),
    )
    created = tuple(
        CreatedPhaseIssue(
            phase=phase, issue_url=f"https://example/issues/{60 + index}",
            issue_number=60 + index,
        )
        for index, phase in enumerate(phases, start=1)
    )
    kwargs = dict(
        parent_issue=55, mode="implement-by-phase", plan_hash="a" * 16, created=created,
        topology_source="approved-plan-v1", strategy="staged",
        execution_strategy_contract_version=1, recommendation_digest="c" * 64,
        plan_subject="b" * 64,
    )
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize("mode", ["implement-by-phase", "decompose-only"])
def test_v1_summary_prints_one_relaunch_line_per_child_route(mode):
    """Row summary-route-lines."""
    body = format_decomposition_parent_summary(**_relaunch_summary_kwargs(mode=mode))
    section = body.split("Relaunch commands:\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert section == [
        "- 1. Stage s1: `agent-loop issue 61`",
        "- 2. Stage s2: `agent-loop issue 62 --plan-first --plan-execution-mode auto`",
        "- 3. Stage s3: `agent-loop issue 63 --plan-first --plan-execution-mode auto`",
        "- 4. Stage s4: human-owned (human-action): no agent-loop command; close child #64 "
        "when the work is done",
    ]
    assert "--direct" not in body
    assert "agent-loop issue 64" not in body
    assert "a later child refuses to start until every earlier one is complete" in body


def test_v1_summary_record_payload_is_unchanged_and_still_matches():
    """Row summary-legacy-unchanged (v1 rerun matching)."""
    body = format_decomposition_parent_summary(**_relaunch_summary_kwargs())
    payload = re.search(r"AGENT_PLAN_DECOMPOSITION: (\S+) -->", body).group(1)
    assert payload == _PRE_1331_V1_PAYLOAD
    restored = find_existing_decomposition(
        [IssueComment(author="bot", created_at=None, body=body)],
        parent_issue=55, plan_hash="a" * 16, strategy="staged",
        topology_source="approved-plan-v1", recommendation_digest="c" * 64,
        plan_subject="b" * 64,
    )
    assert restored == _decode_metadata(_PRE_1331_V1_PAYLOAD)
    assert [number for _title, _url, number in restored.children] == [61, 62, 63, 64]


def test_legacy_model_summary_is_byte_identical():
    """Row summary-legacy-unchanged (legacy topology)."""
    created = (
        CreatedPhaseIssue(
            phase=RecordedPhase(title="Schema helpers", automation="agent-pr"),
            issue_url="https://example/issues/61", issue_number=61,
        ),
        CreatedPhaseIssue(
            phase=RecordedPhase(title="Ops rollout", automation="human-action"),
            issue_url=None, issue_number=62,
        ),
    )
    body = format_decomposition_parent_summary(
        parent_issue=55, mode="decompose-only", plan_hash="a" * 16, created=created
    )
    assert body == _PRE_1331_LEGACY_BODY
    assert "Relaunch commands" not in body


def test_oversized_v1_summary_with_relaunch_lines_still_fits():
    from coding_review_agent_loop.round_transport import MAX_GITHUB_BODY_CHARS

    excerpt = " ".join(f"word{index}" for index in range(30000))
    body = format_decomposition_parent_summary(
        **_relaunch_summary_kwargs(
            retained_parent_scope=RetainedParentScope(
                plan_subject="b" * 64, plan_hash="a" * 16, excerpt=excerpt,
            )
        )
    )
    assert len(body) <= MAX_GITHUB_BODY_CHARS
    assert "- 1. Stage s1: `agent-loop issue 61`" in body


def test_relaunch_line_without_child_number_names_no_placeholder():
    from coding_review_agent_loop.decomposition import child_relaunch_line

    line = child_relaunch_line(1, _relaunch_phase("s1", 1, EXECUTION_DISPOSITION_DIRECT), None)
    assert line == "1. Stage s1: relaunch command unavailable: no child issue number was recorded"


def test_parent_stdout_relaunch_lines_use_reviewed_routes_for_adopted_children():
    """Decompose-only and implement-by-phase stdout share one per-child rendering."""
    import coding_review_agent_loop.plan_first_loop as plan_first_loop
    from coding_review_agent_loop.phase_progress import StagedTopologyOutcome

    kwargs = _relaunch_summary_kwargs()
    phases = tuple(item.phase for item in kwargs["created"])
    # A rerun adopts children from the summary as RecordedPhase, which carries
    # no disposition; the route must still come from the reviewed topology.
    adopted = tuple(
        CreatedPhaseIssue(
            phase=RecordedPhase(title=item.phase.title, automation=item.phase.automation),
            issue_url=item.issue_url, issue_number=item.issue_number,
        )
        for item in kwargs["created"]
    )
    outcome = StagedTopologyOutcome(
        created=adopted, stage_ids=("s1", "s2", "s3", "s4"),
        automations=tuple(phase.automation for phase in phases), plan_hash="a" * 16,
        mode="decompose-only", topology_source="approved-plan-v1",
    )
    lines = plan_execution._staged_child_relaunch_lines(
        PlanDecomposition(phases=phases), outcome
    )
    body = format_decomposition_parent_summary(**kwargs)
    assert [f"- {line}" for line in lines] == (
        body.split("Relaunch commands:\n", 1)[1].split("\n\n", 1)[0].splitlines()
    )


@pytest.mark.parametrize("topology", ["fresh", "legacy", "legacy-stage-ids"])
@pytest.mark.parametrize("result", [0, 7])
@pytest.mark.parametrize("policy", ["auto", "implement-by-phase"])
def test_parent_resume_recovers_canonical_child_pr(
    tmp_path, monkeypatch, topology, result, policy
):
    """Parent entry drives real dispatch and canonical recovery, without a coder."""
    from test_child_plan_provenance import fresh_staged_plan, fresh_child_contexts, comment
    from coding_review_agent_loop.github import get_issue_context

    if topology == "fresh":
        from coding_review_agent_loop.protocol import validate_structured_plan_state
        plan = fresh_staged_plan(first_disposition=EXECUTION_DISPOSITION_DIRECT)
        payload, end = json.JSONDecoder().raw_decode(plan)
        for key in ("risk_test_matrix_contract_version", "risk_test_matrix", "risk_test_matrix_changes"):
            payload.pop(key, None)
        plan = json.dumps(payload) + plan[end:]
        raw_response = json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- Anthropic Claude"
        parsed = validate_structured_plan_state(raw_response)
        child, parent = fresh_child_contexts(
            plan, handoff_execution_disposition=EXECUTION_DISPOSITION_DIRECT,
        )
        approvals = (
            comment(_attach_round_metadata(plan, PostedRoundMetadata(
                flow="plan", role="coder", agent="Claude", round_number=1,
                subject=_plan_subject(plan), canonical_plan=plan,
                raw_structured_coder_response=raw_response, execution_strategy_contract_version=1,
                execution_strategy_identity=parsed.execution_recommendation.identity(),
            ))),
            comment(approved_plan_comments(plan)[1]["body"]),
        )
        parent = dataclasses.replace(parent, comments=(*approvals, *parent.comments[1:]))
        parent_number, child_number = 55, 56
        decomposition, _ = normalize_execution_recommendation(
            parsed.execution_recommendation, approved_plan=plan, plan_subject=_plan_subject(plan),
        )
        phase_two = decomposition.phases[1]
        second_body = format_phase_issue_body(
            repo="OWNER/REPO", parent_issue=55, approved_plan=plan, phase=phase_two,
            created_so_far=(CreatedPhaseIssue(phase=decomposition.phases[0], issue_number=56, issue_url=child.url),),
            phase_identity_value=phase_identity(
                parent_issue=55, plan_hash=approved_plan_hash(plan), topology_source="approved-plan-v1",
                phase_index=2, phase=phase_two, stage_id=phase_two.stage_id,
                execution_strategy_contract_version=1,
            ), topology_source="approved-plan-v1", phase_index=2, phase_plan_hash=approved_plan_hash(plan),
            strategy="staged", recommendation_digest=decomposition.recommendation_digest,
            execution_strategy_contract_version=1,
        )
        runner = FakeRunner(
            pr_payload={"body": "Fixes #56"},
            issue_payloads_by_number={
                56: {"title": "Phase 1: First contract (from #55)", "body": child.body, "url": child.url},
                57: {"title": "Phase 2: Second contract (from #55)", "body": second_body,
                     "url": "https://github.com/OWNER/REPO/issues/57"},
            },
        )
        real_get = get_issue_context
        def contexts(runner, *, config, issue_number):
            if issue_number in (55, 56):
                from agent_loop_helpers import serve_authenticated_issue_context
                return serve_authenticated_issue_context(
                    runner, config, parent if issue_number == 55 else child)
            return real_get(runner, config=config, issue_number=issue_number)
        patch_attr_in(monkeypatch, (execution_policy, child_plan_binding, issue_loop,
                                   plan_execution, plan_first_loop, pr_loop,
                                   pr_loop_support, phase_progress_module),
                      "get_issue_context", contexts)
    else:
        records = (staged_legacy_plan_records(stage_count=2) if topology == "legacy"
                   else staged_v1_recorded_plan_records())
        plan, created, summary = records
        child_handoff = child_pr_handoff_comment(99, 912)
        child_handoff["body"] = format_issue_pr_handoff_comment(
            issue_number=99, pr_number=912, pr_url="https://github.com/OWNER/REPO/pull/912",
            pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            flow="approved-plan-implementation", plan_hash=approved_plan_hash(plan),
        )
        runner = FakeRunner(
            issue_comments=approved_plan_comments(plan) + [
                {"author": {"login": "bot"}, "body": summary},
                phase_handoff_comment(plan, created, 1),
            ],
            issue_comments_by_number={99: [child_handoff], 100: []},
            pr_payloads_by_number={912: {**pr_payload_for_state(912, "OPEN"), "body": "Fixes #99"}},
        )
        parent_number, child_number = 56, 99
        # Legacy auto is intentionally unsupported; retain its explicit policy.
        if policy == "auto":
            policy = "implement-by-phase"
    recovered = []
    def pr_loop_boundary(_runner, **kwargs):
        recovered.append(kwargs)
        return result
    monkeypatch.setattr(issue_implementation, "run_pr_loop", pr_loop_boundary)
    config = make_config(tmp_path, plan_execution_mode=policy)
    assert run_issue_loop(runner, issue_number=parent_number, config=config, plan_first=True) == result
    assert len(recovered) == 1
    call = recovered[0]
    assert call["issue_context"].number == child_number
    assert call["parent_issue_context"].number == parent_number
    assert call["managed_ci_issue_number"] == child_number
    assert call["approved_plan_context"].plan_hash == approved_plan_hash(plan)
    assert runner.issues == []
    assert not any(cmd[0] in {"claude", "codex", "agy", "gemini"} for cmd, _ in runner.commands)
    assert not any(PHASE_IMPLEMENTATION_MARKER_RE.search(body) for body in runner.comments)


@pytest.mark.parametrize("existing", [True, False])
@pytest.mark.parametrize("topology", ["fresh", "legacy", "legacy-stage-ids"])
def test_parent_resume_before_pr_does_not_reuse_parent_session(
    tmp_path, monkeypatch, existing, topology
):
    """Drive the real child implementation until its first coder invocation."""
    from coding_review_agent_loop.round_state import make_approved_plan_context
    from coding_review_agent_loop.validated_agent import _new_usage_context
    if topology == "fresh":
        from test_child_plan_provenance import fresh_staged_plan, fresh_child_contexts
        plan = fresh_staged_plan(first_disposition=EXECUTION_DISPOSITION_DIRECT)
        child, parent = fresh_child_contexts(plan, handoff_execution_disposition=EXECUTION_DISPOSITION_DIRECT)
        child = dataclasses.replace(child, comments=())
        if not existing:
            parent = dataclasses.replace(parent, comments=parent.comments[:-1])
        fresh = execution_policy._resolve_fresh_child_provenance(
            issue_context=child, parent_issue_context=parent,
        )
        created = (fresh.created,)
        parent_number = 55
        recommendation = fresh.recommendation
        runner = FakeRunner()
        patch_attr_in(monkeypatch, (plan_execution, execution_policy, child_plan_binding), "get_issue_context",
                      lambda _runner, **kwargs: child if kwargs["issue_number"] == 56 else parent)
    else:
        plan, created, summary = (staged_legacy_plan_records(stage_count=2) if topology == "legacy"
                                  else staged_v1_recorded_plan_records())
        comments = approved_plan_comments(plan) + [{"author": {"login": "bot"}, "body": summary}]
        if existing:
            comments.append(phase_handoff_comment(plan, created, 1))
        runner = FakeRunner(issue_comments=comments, issue_comments_by_number={99: [], 100: []})
        parent_number = 56
        recommendation = None
    config = make_config(tmp_path, plan_execution_mode="implement-by-phase")
    assert issue_implementation._approved_implementation_config(config)[1] is True
    sessions = []
    class CoderReached(Exception):
        pass
    def coder_boundary(*args, **kwargs):
        sessions.append(kwargs["session_id"])
        raise CoderReached
    monkeypatch.setattr(issue_implementation, "_run_validated_agent", coder_boundary)
    if topology != "fresh":
        parent = execution_policy.get_issue_context(runner, config=config, issue_number=56)
    with pytest.raises(CoderReached):
        plan_execution._dispatch_current_decomposition_phase(
            runner, run_plan_first_loop=plan_first_loop._run_plan_first_loop,
            config=config, memory=None, usage_context=_new_usage_context(config),
            issue_number=parent_number, current_plan=plan, plan_subject=_plan_subject(plan),
            outcome=StagedTopologyOutcome(
                created=created, stage_ids=tuple(getattr(p.phase, "stage_id", None) or str(i) for i, p in enumerate(created, 1)),
                automations=("agent-pr",) * len(created), plan_hash=approved_plan_hash(plan),
                mode="implement-by-phase", topology_source="approved-plan-v1" if topology == "fresh" else "legacy",
            ), recommendation=recommendation,
            approved_plan_context=make_approved_plan_context(plan), issue_context=parent,
            mode="implement-by-phase", coder_session_id="parent-session",
        )
    assert sessions == [None if existing else "parent-session"]
    assert runner.issues == []
    assert sum(bool(PHASE_IMPLEMENTATION_MARKER_RE.search(body)) for body in runner.comments) == (0 if existing else 1)


def test_child_override_bound_to_another_parent_or_plan_stops_with_exit_4():
    """`decomposition-exit4`: decomposition.py wrong parent/plan override (#2069)."""
    from coding_review_agent_loop.decomposition import (
        collect_child_disposition_overrides,
        format_child_disposition_override_comment,
    )
    from coding_review_agent_loop.errors import (
        HumanDecisionRequiredError,
        parse_human_decision,
    )
    from coding_review_agent_loop.github import IssueComment

    for parent_issue, plan_hash in ((56, "plan-hash"), (55, "other-plan")):
        body = format_child_disposition_override_comment(
            parent_issue=parent_issue,
            plan_hash=plan_hash,
            stage_id="stage-one",
            disposition="requires-child-planning",
            rationale="Wrong binding.",
        )
        comment = IssueComment(author="human", created_at="2026-01-01T00:00:00Z", body=body)
        with pytest.raises(HumanDecisionRequiredError) as caught:
            collect_child_disposition_overrides(
                parent_comments=(comment,),
                parent_issue=55,
                plan_hash="plan-hash",
                topology_stage_ids=("stage-one",),
                routed_stage_id="stage-one",
            )
        parts = parse_human_decision(str(caught.value))
        assert parts is not None
        assert parts.what.startswith("Human decision required: signed child-disposition override")
        assert "but the bound topology is parent #55 / plan plan-hash" in parts.what
        assert parts.clear.startswith("Remove or correct the signed override at parent issue #55")
        assert parts.safe_to_automate is False


# --- last-line signature rule (#2028) ---------------------------------------


@pytest.mark.parametrize(
    "trailer",
    ["\n\n-- coding-review-agent-loop", "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"],
    ids=["tool-signature", "marker-and-agent-signature"],
)
def test_signed_override_and_supersession_followed_by_tool_text_are_ignored(trailer):
    """`fenced-records-trailing`: overrides and supersessions follow the shared shape rule."""
    from coding_review_agent_loop.decomposition import (
        format_child_disposition_override_comment,
        format_child_plan_supersession_comment,
        parse_child_disposition_override_records,
        parse_child_plan_supersession_records,
    )

    override = format_child_disposition_override_comment(
        parent_issue=55, plan_hash="plan-hash", stage_id="stage-one",
        disposition="direct-implementation", rationale="Ready to run.",
    )
    supersession = format_child_plan_supersession_comment(
        child_issue=56, parent_issue=55, stage_id="stage-one",
        superseded_plan_hash="a" * 64, rationale="Replan the child.",
    )
    cases = (
        (override, parse_child_disposition_override_records, "child-execution-disposition-override"),
        (supersession, parse_child_plan_supersession_records, "child-plan-supersession"),
    )
    for body, parse, kind in cases:
        records, _ = parse(body, comment_locator="c1")
        assert len(records) == 1
        records, ignored = parse(body + trailer, comment_locator="c1")
        assert records == ()
        (diagnostic,) = ignored
        assert diagnostic.startswith(f"c1: signed {kind} record ignored (")


# --- known host footer at signed ingestion (#2226) ----------------------------


@pytest.mark.parametrize("kind", ["override", "supersession"])
def test_footered_decomposition_record_applies_and_the_loader_logs_no_warning(tmp_path, caplog, kind):
    """`footered-records-no-warning`: one footer is stripped on both channels."""
    from coding_review_agent_loop import github
    from coding_review_agent_loop.decomposition import (
        collect_child_disposition_overrides,
        collect_child_plan_supersessions,
        format_child_disposition_override_comment,
        format_child_plan_supersession_comment,
    )
    from coding_review_agent_loop.protocol_markers import KNOWN_HOST_COMMENT_FOOTER

    caplog.set_level("WARNING")
    if kind == "override":
        body = format_child_disposition_override_comment(
            parent_issue=55, plan_hash="plan-hash", stage_id="stage-one",
            disposition=EXECUTION_DISPOSITION_DIRECT, rationale="Ready to implement.",
        )
    else:
        body = format_child_plan_supersession_comment(
            child_issue=55, parent_issue=54, stage_id="stage-one",
            superseded_plan_hash="old-hash", rationale="Replan after scope change.",
        )
    body += KNOWN_HOST_COMMENT_FOOTER
    url = "https://github.com/OWNER/REPO/issues/55#issuecomment-100"
    rows = [dict(body=body, author={"login": "operator"}, _rest_author_id=81, url=url,
                 createdAt="2026-01-01T00:00:00Z", id=100)]
    runner = FakeRunner(authenticated_actor=_ACTOR, serve_rest_issue_comments=True, issue_comments=rows)
    config = make_config(
        tmp_path, human_reviewer_trusted_actors=(github.TrustedHumanActor("operator", 81),)
    )
    context = github.get_issue_context(runner, config=config, issue_number=55)
    if kind == "override":
        (record,) = collect_child_disposition_overrides(
            parent_comments=context.comments, parent_issue=55, plan_hash="plan-hash",
            topology_stage_ids=("stage-one",), routed_stage_id="stage-one",
        )
        assert record.disposition == EXECUTION_DISPOSITION_DIRECT
    else:
        (record,) = collect_child_plan_supersessions(
            context.comments, child_issue=55, parent_issue=54, stage_id="stage-one",
        )
        assert record.superseded_plan_hash == "old-hash"
    # The requirement loader parses the same footered comment without a warning.
    projection = {"author": {"login": "operator"}, "url": url,
                  "createdAt": "2026-01-01T00:00:00Z", "body": body}
    (requirement,) = github._parse_issue_human_requirements({"body": "", "comments": [projection]})
    assert requirement.body == github.parse_signed_human_requirement_body(
        body[: -len(KNOWN_HOST_COMMENT_FOOTER)]
    )
    assert not [r for r in caplog.records
                if "no longer counts as a signed human requirement" in r.getMessage()]
