from __future__ import annotations

import json
import hashlib
import dataclasses
from types import SimpleNamespace

import pytest

from coding_review_agent_loop.comment_rendering import (
    decode_risk_test_matrix_marker,
    render_canonical_plan_state,
    render_public_agent_comment,
    render_risk_test_matrix_section,
)
from coding_review_agent_loop.errors import AgentLoopError
from coding_review_agent_loop.local_test_evidence import LocalTestObservation, TreeAttribution
from coding_review_agent_loop.protocol_risk import (
    RiskTestMatrixChange,
    SemanticRiskCoverageClaim,
    SemanticRiskCoverageClaims,
    derive_risk_test_matrix_evidence,
    parse_risk_test_matrix,
    parse_risk_test_matrix_evidence,
    risk_test_matrix_identity,
    validate_risk_test_matrix_revision,
)
from coding_review_agent_loop.protocol import (
    validate_structured_coder_followup,
    validate_structured_plan_state,
)
from coding_review_agent_loop.decomposition import validate_risk_matrix_ownership
from coding_review_agent_loop.round_metadata import (
    PostedRoundMetadata,
    _decode_round_metadata,
    _encode_round_metadata,
    _attach_round_metadata,
    scope_approved_plan_matrix,
)
from coding_review_agent_loop.round_state import (
    make_approved_plan_context,
    recover_approved_plan_context,
)
from coding_review_agent_loop.round_transport import (
    prepare_round_comment,
    risk_test_matrix_section_boundary,
)
from agent_loop_helpers import structured_coder_followup
import coding_review_agent_loop.response_validation as response_validation
import coding_review_agent_loop.validated_agent as validated_agent
from agent_loop_helpers import patch_attr_in


def _row(row_id: str = "row-ordinary") -> dict[str, object]:
    return {
        "row_id": row_id,
        "label": "Ordinary recovery reaches completion",
        "entry_path_or_mode": "ordinary / review-only",
        "initial_state": "review complete, CI obligation pending",
        "event": "repaired head passes",
        "expected_outcome": "Complete without requiring a watcher",
        "forbidden_side_effects": ["Do not merge a stale head"],
        "proposed_test_level": "orchestrator",
        "proposed_test_location": "tests/test_orchestrator_pr.py::test_review_only_recovery",
        "applicability": "applicable",
        "related_scope_item_ids": ["scope-matrix-evidence-review"],
        "execution_owner": "one-shot",
    }


def _matrix() -> dict[str, object]:
    return {
        "applicability": "applicable",
        "rows": [_row()],
        "important_exclusions": ["No Cartesian product of unrelated feature flags."],
    }


def _not_applicable() -> dict[str, object]:
    return {
        "applicability": "not-applicable",
        "rows": [],
        "important_exclusions": [],
        "not_applicable_rationale": "This is a local formatting-only change with no stateful entry path.",
    }


def _derived_observation(
    *,
    execution_ref: str,
    receipt_id: str,
    outcome: str = "passed",
    turn_id: str = "turn-current",
    command: tuple[str, ...] = ("python3", "-m", "pytest", "tests/test_protocol.py", "-q"),
) -> SimpleNamespace:
    return SimpleNamespace(
        execution_ref=execution_ref,
        receipt_id=receipt_id,
        command=command,
        normalized_command="python3 -m pytest tests/test_protocol.py -q",
        outcome=outcome,
        provenance="parent-observed",
        turn_id=turn_id,
        attribution={
            "state": "current-head",
            "head": "e3511bc949d4c1aa1f2550273a19bcc680402f62",
            "tracked_digest": "tree-current",
            "stable": True,
            "untracked_input": False,
            "caveats": [],
        },
        environment_state="not-compared",
        superseded_by=None,
        caveats=(),
        wrapper_bootstrap="verified",
        inner_exec="started",
        suite_start="verified",
    )


def test_derived_matrix_evidence_is_complete_and_selector_citations_are_tool_owned() -> None:
    matrix = parse_risk_test_matrix({
        **_matrix(),
        "rows": [_row("row-first"), _row("row-second")],
    })
    observation = _derived_observation(execution_ref="invocation:observation-1", receipt_id="receipt-1")
    claims = SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-first",
        execution_refs=("invocation:observation-1",),
        test_identifiers=("test_first",),
        test_locations=("tests/test_protocol.py::test_first",),
        workflow_path_claim="The first workflow path ran.",
        outcome_assertions=("The first test passed.",),
        forbidden_effect_assertions=("No unauthorized evidence was accepted.",),
    ),))

    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claims,
        observations=(observation,),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )

    assert [row.row_id for row in result.evidence.rows] == ["row-first", "row-second"]
    assert result.evidence.rows[0].status == "verified"
    assert result.evidence.rows[0].evidence_citations[0].receipt_id == "receipt-1"
    assert result.evidence.rows[1].status == "missing"
    assert result.diagnostics[0].code == "missing-claim"
    assert "execution_ref" not in result.evidence.to_payload()["rows"][0]["evidence_citations"][0]


def test_one_shared_selector_verifies_every_row_it_covers() -> None:
    # Regression for #865: a single passing wrapper run may evidence several rows.
    matrix = parse_risk_test_matrix({
        **_matrix(),
        "rows": [_row("row-first"), _row("row-second")],
    })
    observation = _derived_observation(execution_ref="invocation:observation-1", receipt_id="receipt-1")
    claims = SemanticRiskCoverageClaims(tuple(
        SemanticRiskCoverageClaim(
            row_id=row_id,
            execution_refs=("invocation:observation-1",),
            test_identifiers=(f"test_{row_id}",),
            test_locations=(f"tests/test_protocol.py::test_{row_id}",),
            workflow_path_claim="The shared run covered this workflow path.",
            outcome_assertions=("The row's test passed.",),
            forbidden_effect_assertions=("No unauthorized evidence was accepted.",),
        )
        for row_id in ("row-first", "row-second")
    ))

    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claims,
        observations=(observation,),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )

    assert [row.status for row in result.evidence.rows] == ["verified", "verified"]
    assert [row.evidence_citations[0].receipt_id for row in result.evidence.rows] == [
        "receipt-1", "receipt-1"
    ]
    assert not result.diagnostics


def test_builder_reports_dropped_unapproved_row_claims() -> None:
    # Regression for #920: a claim dropped for citing a sibling phase's row is
    # surfaced as a diagnostic while the valid claim still verifies its row.
    matrix = parse_risk_test_matrix(_matrix())
    observation = _derived_observation(execution_ref="invocation:observation-1", receipt_id="receipt-1")
    claims = SemanticRiskCoverageClaims(
        (
            SemanticRiskCoverageClaim(
                row_id="row-ordinary",
                execution_refs=("invocation:observation-1",),
                test_identifiers=("test_row_ordinary",),
                test_locations=("tests/test_protocol.py::test_row_ordinary",),
                workflow_path_claim="The run covered this workflow path.",
                outcome_assertions=("The row's test passed.",),
                forbidden_effect_assertions=("No unauthorized evidence was accepted.",),
            ),
        ),
        dropped_row_ids=("legacy-planning-metadata-fallback",),
    )

    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claims,
        observations=(observation,),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )

    assert [row.row_id for row in result.evidence.rows] == ["row-ordinary"]
    assert [row.status for row in result.evidence.rows] == ["verified"]
    assert [(item.row_id, item.code) for item in result.diagnostics] == [
        ("legacy-planning-metadata-fallback", "unapproved-row-claim")
    ]
    message = result.diagnostics[0].message
    assert "not in the approved enforceable matrix set for this turn" in message
    assert "not in the approved matrix" in message


def _followup_with_claims_920(claims) -> str:
    text = structured_coder_followup()
    payload, end = json.JSONDecoder().raw_decode(text)
    payload["risk_test_matrix_claims"] = claims
    return json.dumps(payload) + text[end:]


def _staged_context_920():
    payload = _matrix()
    payload["rows"] = [
        {**_row("row-first"), "execution_owner": "stage-first"},
        {**_row("row-later"), "execution_owner": "stage-later"},
    ]
    matrix = parse_risk_test_matrix(payload)
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        render_risk_test_matrix_section(matrix),
        expected_hash=None,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    return matrix, context


def test_stage_owning_no_rows_drops_sibling_claim_and_names_owners() -> None:
    """#920: an explicitly empty scoped set must not mean 'unrestricted'."""
    matrix, context = _staged_context_920()
    scoped = scope_approved_plan_matrix(
        context,
        execution_owner="stage-empty",
        valid_stage_ids=("stage-first", "stage-later", "stage-empty"),
    )
    assert scoped.risk_test_matrix_expected_row_ids == ()
    observation = _derived_observation(execution_ref="turn:observation-1", receipt_id="receipt-1")
    claim = {
        "row_id": "row-first",
        "execution_refs": ["turn:observation-1"],
        "test_identifiers": ["tests/test_protocol.py::test_first"],
        "test_locations": ["tests/test_protocol.py"],
        "workflow_path_claim": "stage path",
        "outcome_assertions": ["passed"],
        "forbidden_effect_assertions": ["none"],
    }

    parsed = validate_structured_coder_followup(
        _followup_with_claims_920([claim]),
        delivered_risk_test_matrix_row_ids=scoped.risk_test_matrix_expected_row_ids,
        execution_catalog=[observation],
    )

    assert parsed is not None
    assert parsed.risk_test_matrix_claims.claims == ()
    assert parsed.risk_test_matrix_claims.dropped_row_ids == ("row-first",)
    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=parsed.risk_test_matrix_claims,
        observations=(observation,),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
        execution_owner=scoped.risk_test_matrix_execution_owner,
    )
    assert all(row.status != "verified" for row in result.evidence.rows)
    dropped = [item for item in result.diagnostics if item.code == "unapproved-row-claim"]
    assert [item.row_id for item in dropped] == ["row-first"]
    assert "execution owner `stage-empty`" in dropped[0].message
    assert "belongs to execution owner `stage-first`" in dropped[0].message


def test_correction_keeps_the_original_dropped_row_audit_record() -> None:
    """#920: a successful correction must not erase that a claim was dropped."""
    original = validate_structured_coder_followup(
        _followup_with_claims_920([
            {"row_id": "row-sibling", "execution_refs": ["turn:observation-1"]},
        ]),
        delivered_risk_test_matrix_row_ids=("row-ordinary",),
        execution_catalog=[_derived_observation(
            execution_ref="turn:observation-1", receipt_id="receipt-1",
        )],
    )
    assert original.risk_test_matrix_claims.dropped_row_ids == ("row-sibling",)
    catalog = [_derived_observation(execution_ref="turn:observation-1", receipt_id="receipt-1")]

    corrected = response_validation._parse_fresh_correction_claims(
        _followup_with_claims_920([
            {"row_id": "row-ordinary", "execution_refs": ["turn:observation-1"]},
        ]),
        original,
        row_ids=("row-ordinary",),
        execution_catalog=catalog,
    )

    assert corrected is not None
    assert [claim.row_id for claim in corrected.risk_test_matrix_claims.claims] == ["row-ordinary"]
    assert corrected.risk_test_matrix_claims.dropped_row_ids == ("row-sibling",)
    # The audit record neither triggers nor fails the bounded correction.
    assert "unapproved-row-claim" in response_validation._NON_ACTIONABLE_RISK_DIAGNOSTICS


@pytest.mark.parametrize(
    "field",
    [
        "test_identifiers",
        "test_locations",
        "outcome_assertions",
        "forbidden_effect_assertions",
    ],
)
def test_builder_downgrades_incomplete_semantic_facts(field) -> None:
    matrix = parse_risk_test_matrix(_matrix())
    observation = _derived_observation(
        execution_ref="invocation:observation-1", receipt_id="receipt-1"
    )
    values = {
        "test_identifiers": ("test_ordinary",),
        "test_locations": ("tests/test_risk_test_matrix.py::test_ordinary",),
        "workflow_path_claim": "The workflow path ran.",
        "outcome_assertions": ("The selected test passed.",),
        "forbidden_effect_assertions": ("No stale head was merged.",),
    }
    values[field] = ()
    claim = SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-ordinary",
        execution_refs=("invocation:observation-1",),
        **values,
    ),))

    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claim,
        observations=(observation,),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )

    assert result.evidence.rows[0].status == "stale/unverified"
    assert not result.evidence.rows[0].evidence_citations
    assert any(diagnostic.code == "incomplete-semantic-claim" for diagnostic in result.diagnostics)


def _derive_for_claims(matrix, claims):
    observation = _derived_observation(
        execution_ref="invocation:observation-1", receipt_id="receipt-1"
    )
    return derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claims,
        observations=(observation,),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )


def test_builder_keeps_empty_facts_for_present_incomplete_claim() -> None:
    """#849: an all-empty present claim fails closed without copying approved-row text."""
    from coding_review_agent_loop.protocol_risk import (
        SEMANTIC_RISK_CLAIM_FACT_KEYS,
    )

    matrix = parse_risk_test_matrix(_matrix())
    approved = matrix.rows[0]
    claims = SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-ordinary",
        execution_refs=("invocation:observation-1",),
        test_identifiers=(),
        test_locations=(),
        workflow_path_claim="",
        outcome_assertions=(),
        forbidden_effect_assertions=(),
    ),))

    result = _derive_for_claims(matrix, claims)

    row = result.evidence.rows[0]
    assert row.status != "verified"
    assert row.evidence_citations == ()
    assert row.test_identifiers == ()
    assert row.test_locations == ()
    assert row.workflow_path_claim == ""
    assert row.outcome_assertions == ()
    assert row.forbidden_effect_assertions == ()
    assert row.workflow_path_claim != approved.entry_path_or_mode
    assert approved.expected_outcome not in row.outcome_assertions
    assert not set(approved.forbidden_side_effects) & set(row.forbidden_effect_assertions)
    incomplete = [d for d in result.diagnostics if d.code == "incomplete-semantic-claim"]
    assert len(incomplete) == 1
    assert incomplete[0].message == (
        "Semantic coverage is missing required facts: "
        + ", ".join(SEMANTIC_RISK_CLAIM_FACT_KEYS)
        + "."
    )


def test_builder_absent_claim_keeps_missing_status_and_approved_fallback() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    approved = matrix.rows[0]

    result = _derive_for_claims(matrix, None)

    row = result.evidence.rows[0]
    assert row.status == "missing"
    assert row.workflow_path_claim == approved.entry_path_or_mode
    assert row.outcome_assertions == (approved.expected_outcome,)
    assert row.forbidden_effect_assertions == approved.forbidden_side_effects
    assert [d.code for d in result.diagnostics] == ["missing-claim"]


def test_derived_matrix_evidence_preserves_unsuperseded_failure_caveat() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    passing = _derived_observation(execution_ref="invocation:observation-1", receipt_id="receipt-pass")
    failed = _derived_observation(
        execution_ref="invocation:observation-2",
        receipt_id="receipt-fail",
        outcome="failed",
    )
    claim = SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-ordinary",
        execution_refs=("invocation:observation-1",),
        test_identifiers=("test_ordinary",),
        test_locations=("tests/test_protocol.py::test_ordinary",),
        workflow_path_claim="The workflow path ran.",
        outcome_assertions=("The selected test passed.",),
        forbidden_effect_assertions=("No stale head was merged.",),
    ),))

    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claim,
        observations=(passing, failed),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )

    row = result.evidence.rows[0]
    assert row.status == "incomplete"
    assert any("unsuperseded" in caveat for caveat in row.caveats)
    assert any(diagnostic.code == "unsuperseded-journal-failure" for diagnostic in result.diagnostics)


def test_orchestrator_derivation_ignores_prior_turn_failure(monkeypatch, tmp_path) -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    plan_context = make_approved_plan_context(
        None,
        expected_hash="a" * 16,
        expected_subject="b" * 64,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    prior_failure = _derived_observation(
        execution_ref="old-turn:observation-1",
        receipt_id="receipt-old-failure",
        outcome="failed",
        turn_id="turn-old",
    )
    current_pass = _derived_observation(
        execution_ref="current-turn:observation-1",
        receipt_id="receipt-current-pass",
        turn_id="turn-current",
    )
    parsed = validate_structured_coder_followup(structured_coder_followup())
    parsed = dataclasses.replace(parsed, risk_test_matrix_claims=SemanticRiskCoverageClaims((
        SemanticRiskCoverageClaim(
            row_id="row-ordinary",
            execution_refs=("current-turn:observation-1",),
            test_identifiers=("test_ordinary",),
            test_locations=("tests/test_risk_test_matrix.py::test_ordinary",),
            workflow_path_claim="The current coder turn ran the workflow.",
            outcome_assertions=("The selected test passed.",),
            forbidden_effect_assertions=("No stale head was merged.",),
        ),
    )))

    monkeypatch.setattr(
        response_validation,
        "stable_tracked_tree_snapshot",
        lambda _cwd: SimpleNamespace(
            head="e3511bc949d4c1aa1f2550273a19bcc680402f62", tracked_digest="tree-current", complete=True,
            stable=True, status_clean=True,
        ),
    )
    monkeypatch.setattr(
        response_validation,
        "reconcile_test_observations",
        lambda observations, **_kwargs: SimpleNamespace(observations=tuple(observations), clearing_passes=()),
    )
    runner = SimpleNamespace(
        local_test_observations=lambda: (prior_failure, current_pass),
    )

    derived, result = response_validation._derive_authenticated_risk_evidence_for_coder(
        parsed,
        approved_plan_context=plan_context,
        runner=runner,
        assigned_workdir=tmp_path,
        head_sha="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        invocation_id="turn-current",
        _closed_execution_catalog=(current_pass,),
    )

    assert result is not None
    assert derived.risk_test_matrix_evidence.rows[0].status == "verified"
    assert not any(
        diagnostic.code == "unsuperseded-journal-failure"
        for diagnostic in result.diagnostics
    )


@pytest.mark.parametrize("outside_first", [True, False])
def test_orchestrator_derivation_excludes_out_of_checkout_broker_runs(
    monkeypatch, tmp_path, outside_first
) -> None:
    """Issue #991: a passing broker run of an outside test path is never evidence."""
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    plan_context = make_approved_plan_context(
        None,
        expected_hash="a" * 16,
        expected_subject="b" * 64,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    baseline = _derived_observation(
        execution_ref="current-turn:observation-1",
        receipt_id="receipt-baseline",
        command=("python3", "-m", "pytest", "/tmp/scratch-main-991/tests/", "-q"),
    )
    failing_baseline = _derived_observation(
        execution_ref="current-turn:observation-2",
        receipt_id="receipt-baseline-failure",
        outcome="failed",
        command=("python3", "-m", "pytest", "/tmp/scratch-main-991/tests/", "-q"),
    )
    in_checkout = _derived_observation(
        execution_ref="current-turn:observation-3",
        receipt_id="receipt-in-checkout",
    )
    parsed = validate_structured_coder_followup(structured_coder_followup())
    parsed = dataclasses.replace(parsed, risk_test_matrix_claims=SemanticRiskCoverageClaims((
        SemanticRiskCoverageClaim(
            row_id="row-ordinary",
            execution_refs=(
                "current-turn:observation-1" if outside_first else "current-turn:observation-3",
            ),
            test_identifiers=("test_ordinary",),
            test_locations=("tests/test_risk_test_matrix.py::test_ordinary",),
            workflow_path_claim="The current coder turn ran the workflow.",
            outcome_assertions=("The selected test passed.",),
            forbidden_effect_assertions=("No stale head was merged.",),
        ),
    )))
    monkeypatch.setattr(
        response_validation,
        "stable_tracked_tree_snapshot",
        lambda _cwd: SimpleNamespace(
            head="e3511bc949d4c1aa1f2550273a19bcc680402f62", tracked_digest="tree-current", complete=True,
            stable=True, status_clean=True,
        ),
    )
    monkeypatch.setattr(
        response_validation,
        "reconcile_test_observations",
        lambda observations, **_kwargs: SimpleNamespace(observations=tuple(observations), clearing_passes=()),
    )
    catalog = (baseline, failing_baseline, in_checkout)
    runner = SimpleNamespace(local_test_observations=lambda: catalog)

    derived, result = response_validation._derive_authenticated_risk_evidence_for_coder(
        parsed,
        approved_plan_context=plan_context,
        runner=runner,
        assigned_workdir=tmp_path,
        head_sha="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        invocation_id="turn-current",
        _closed_execution_catalog=catalog,
    )

    assert result is not None
    row = derived.risk_test_matrix_evidence.rows[0]
    if outside_first:
        assert row.status != "verified"
        assert not any(
            "receipt-baseline" in str(citation) for citation in row.evidence_citations
        )
    else:
        # The failing outside baseline is context, so it neither blocks the
        # in-checkout run nor surfaces as an unsuperseded journal failure.
        assert row.status == "verified"
        assert not any(
            diagnostic.code == "unsuperseded-journal-failure"
            for diagnostic in result.diagnostics
        )


@pytest.mark.parametrize("failure_command", [
    ("pytest", "tests/", "https://live.example"),
    ("python3", "-m", "pytest", "tests/test_protocol.py", "/tmp/scratch-main-991/tests/"),
    ("python3", "-m", "pytest", "tests", "/tmp/scratch-main-991/tests"),
    ("pytest", "--rootdir=/tmp/scratch-main-991", "tests/test_protocol.py"),
    ("python3", "-m", "pytest", "-q", "--junit-xml", "/tmp/scratch-main-991/r.xml"),
    ("python3", "-m", "pytest", "-q", "--", "tests/x.py", "/tmp/scratch-main-991/tests/x.py"),
    ("bash", "-c", "(cd /tmp/scratch-main-991 && pytest); pytest tests/"),
])
def test_orchestrator_derivation_keeps_unvalidatable_failures_in_journal(
    monkeypatch, tmp_path, failure_command
) -> None:
    """Issue #991: only pure out-of-checkout runs leave the failure journal.

    Unvalidatable runs and mixed runs that also name in-checkout tests keep
    degrading rows, though neither is ever a selectable execution ref.
    """
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    plan_context = make_approved_plan_context(
        None,
        expected_hash="a" * 16,
        expected_subject="b" * 64,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    unvalidatable_failure = _derived_observation(
        execution_ref="current-turn:observation-1",
        receipt_id="receipt-url-failure",
        outcome="failed",
        command=failure_command,
    )
    in_checkout_pass = _derived_observation(
        execution_ref="current-turn:observation-2",
        receipt_id="receipt-in-checkout",
    )
    parsed = validate_structured_coder_followup(structured_coder_followup())
    parsed = dataclasses.replace(parsed, risk_test_matrix_claims=SemanticRiskCoverageClaims((
        SemanticRiskCoverageClaim(
            row_id="row-ordinary",
            execution_refs=("current-turn:observation-2",),
            test_identifiers=("test_ordinary",),
            test_locations=("tests/test_risk_test_matrix.py::test_ordinary",),
            workflow_path_claim="The current coder turn ran the workflow.",
            outcome_assertions=("The selected test passed.",),
            forbidden_effect_assertions=("No stale head was merged.",),
        ),
    )))
    monkeypatch.setattr(
        response_validation,
        "stable_tracked_tree_snapshot",
        lambda _cwd: SimpleNamespace(
            head="e3511bc949d4c1aa1f2550273a19bcc680402f62", tracked_digest="tree-current", complete=True,
            stable=True, status_clean=True,
        ),
    )
    monkeypatch.setattr(
        response_validation,
        "reconcile_test_observations",
        lambda observations, **_kwargs: SimpleNamespace(observations=tuple(observations), clearing_passes=()),
    )
    catalog = (unvalidatable_failure, in_checkout_pass)
    runner = SimpleNamespace(local_test_observations=lambda: catalog)

    derived, result = response_validation._derive_authenticated_risk_evidence_for_coder(
        parsed,
        approved_plan_context=plan_context,
        runner=runner,
        assigned_workdir=tmp_path,
        head_sha="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        invocation_id="turn-current",
        _closed_execution_catalog=catalog,
    )

    assert result is not None
    assert derived.risk_test_matrix_evidence.rows[0].status == "incomplete"
    assert any(
        diagnostic.code == "unsuperseded-journal-failure" for diagnostic in result.diagnostics
    )


def test_derived_matrix_evidence_rejects_a_matching_tree_from_the_wrong_checkout_head() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    observation = _derived_observation(
        execution_ref="invocation:observation-1",
        receipt_id="receipt-1",
    )
    claim = SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-ordinary",
        execution_refs=("invocation:observation-1",),
        test_identifiers=("test_ordinary",),
        test_locations=("tests/test_protocol.py::test_ordinary",),
        workflow_path_claim="The workflow path ran.",
        outcome_assertions=("The selected test passed.",),
        forbidden_effect_assertions=("No stale head was merged.",),
    ),))

    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claim,
        observations=(observation,),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="head-other",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )

    assert result.evidence.rows[0].status == "stale/unverified"
    assert any(diagnostic.code == "checkout-head-mismatch" for diagnostic in result.diagnostics)
    assert result.evidence.rows[0].evidence_citations == ()


def test_derived_matrix_evidence_requires_explicit_post_authentication_proof() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    observation = _derived_observation(
        execution_ref="invocation:observation-1",
        receipt_id="receipt-1",
    )
    claim = SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-ordinary",
        execution_refs=("invocation:observation-1",),
        test_identifiers=("test_ordinary",),
        test_locations=("tests/test_risk_test_matrix.py::test_ordinary",),
        workflow_path_claim="The workflow path ran.",
        outcome_assertions=("The selected test passed.",),
        forbidden_effect_assertions=("No stale head was merged.",),
    ),))

    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claim,
        observations=(observation,),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        expected_identity=risk_test_matrix_identity(matrix),
    )

    assert result.evidence.rows[0].status == "stale/unverified"
    assert any(diagnostic.code == "checkout-head-mismatch" for diagnostic in result.diagnostics)
    assert any(diagnostic.code == "checkout-tree-unavailable" for diagnostic in result.diagnostics)


def _ordinary_row_claim(*execution_refs: str) -> SemanticRiskCoverageClaims:
    return SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-ordinary",
        execution_refs=execution_refs,
        test_identifiers=("test_ordinary",),
        test_locations=("tests/test_risk_test_matrix.py::test_ordinary",),
        workflow_path_claim="The workflow path ran.",
        outcome_assertions=("The selected test passed.",),
        forbidden_effect_assertions=("No stale head was merged.",),
    ),))


def _derive_at_head(
    observation, *, current_head, checkout_head=None, tree_clean=True, tree="tree-current"
):
    matrix = parse_risk_test_matrix(_matrix())
    return derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=_ordinary_row_claim(observation.execution_ref),
        observations=(observation,),
        invocation_id="turn-current",
        current_head=current_head,
        current_tree_digest=tree,
        authenticated_checkout_head=current_head if checkout_head is None else checkout_head,
        authenticated_tree_clean=tree_clean,
        expected_identity=risk_test_matrix_identity(matrix),
    )


def test_unchanged_head_receipt_with_clean_checkout_is_verified() -> None:
    """Issue #1627 `unchanged-head-untagged-verified` at the builder.

    The builder takes no predecessor head: a receipt from a clean checkout
    authenticated at the exact current head is verified whether or not the
    follow-up moved the head.
    """
    observation = _derived_observation(
        execution_ref="invocation:observation-1", receipt_id="receipt-1"
    )

    result = _derive_at_head(observation, current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62")

    row = result.evidence.rows[0]
    assert row.status == "verified"
    assert [citation.receipt_id for citation in row.evidence_citations] == ["receipt-1"]
    assert not any(d.code == "checkout-head-mismatch" for d in result.diagnostics)


def test_unchanged_head_keeps_the_clean_tree_and_digest_proofs() -> None:
    """Issue #1627 `unchanged-head-dirty-rejected`: tree proofs still disqualify."""
    observation = _derived_observation(
        execution_ref="invocation:observation-1", receipt_id="receipt-1"
    )

    dirty = _derive_at_head(observation, current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62", tree_clean=False)
    assert dirty.evidence.rows[0].status == "stale/unverified"
    assert dirty.evidence.rows[0].evidence_citations == ()
    assert any(d.code == "checkout-tree-unavailable" for d in dirty.diagnostics)

    other_tree = _derive_at_head(observation, current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62", tree="tree-edited")
    assert other_tree.evidence.rows[0].status != "verified"
    assert any(d.code == "tree-mismatch" for d in other_tree.diagnostics)


def test_unpushed_local_commit_is_rejected_as_checkout_head_mismatch() -> None:
    """Issue #1627 `unpushed-commit-rejected`."""
    observation = _derived_observation(
        execution_ref="invocation:observation-1", receipt_id="receipt-1"
    )

    result = _derive_at_head(
        observation, current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62", checkout_head="head-local-unpushed"
    )

    row = result.evidence.rows[0]
    assert row.status == "stale/unverified"
    assert row.evidence_citations == ()
    mismatches = [d for d in result.diagnostics if d.code == "checkout-head-mismatch"]
    assert mismatches
    assert all(
        d.message == "The assigned checkout was not authenticated at the exact current PR head."
        for d in mismatches
    )


def test_moved_head_verifies_new_head_evidence_and_rejects_old_head_evidence() -> None:
    """Issue #1627 `moved-head-attribution`."""
    new_receipt = _derived_observation(
        execution_ref="invocation:observation-1", receipt_id="receipt-new"
    )
    new_receipt.attribution = {**new_receipt.attribution, "head": "4c9e5811ced020e934e48e468090e0502cf6bca0"}
    old_receipt = _derived_observation(
        execution_ref="invocation:observation-2", receipt_id="receipt-old"
    )
    old_receipt.attribution = {**old_receipt.attribution, "head": "4230a696dc78b001733ea26b27813c5e3461c3b0"}

    verified = _derive_at_head(new_receipt, current_head="4c9e5811ced020e934e48e468090e0502cf6bca0")
    assert verified.evidence.rows[0].status == "verified"
    assert not any(d.code == "checkout-head-mismatch" for d in verified.diagnostics)

    rejected = _derive_at_head(old_receipt, current_head="4c9e5811ced020e934e48e468090e0502cf6bca0")
    assert rejected.evidence.rows[0].status != "verified"
    assert rejected.evidence.rows[0].evidence_citations == ()
    assert any(d.code == "head-mismatch" for d in rejected.diagnostics)
    assert not any(d.code == "checkout-head-mismatch" for d in rejected.diagnostics)


def test_moved_head_with_checkout_left_at_old_head_is_checkout_head_mismatch() -> None:
    """Issue #1627 edge case: the checkout did not follow the moved PR head."""
    old_receipt = _derived_observation(
        execution_ref="invocation:observation-1", receipt_id="receipt-old"
    )
    old_receipt.attribution = {**old_receipt.attribution, "head": "4230a696dc78b001733ea26b27813c5e3461c3b0"}

    result = _derive_at_head(old_receipt, current_head="4c9e5811ced020e934e48e468090e0502cf6bca0", checkout_head="4230a696dc78b001733ea26b27813c5e3461c3b0")

    assert result.evidence.rows[0].status != "verified"
    assert any(d.code == "checkout-head-mismatch" for d in result.diagnostics)


def test_missing_current_head_is_still_rejected() -> None:
    """Issue #1627 edge case: an omitted current head never verifies."""
    observation = _derived_observation(
        execution_ref="invocation:observation-1", receipt_id="receipt-1"
    )

    result = _derive_at_head(observation, current_head=None, checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62")

    assert result.evidence.rows[0].status != "verified"
    assert any(d.code == "checkout-head-mismatch" for d in result.diagnostics)


def test_current_turn_catalog_filters_a_misbehaving_cumulative_provider() -> None:
    old = SimpleNamespace(turn_id="turn-old", execution_ref="old:observation-1")
    current = SimpleNamespace(turn_id="turn-current", execution_ref="current:observation-1")
    runner = SimpleNamespace(
        latest_test_turn_id="turn-current",
        current_test_turn_observations=lambda: (old, current),
    )

    assert response_validation._current_test_turn_observations(runner) == (current,)


def test_derived_matrix_evidence_cannot_resolve_a_cross_turn_selector_from_the_journal() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    old_observation = _derived_observation(
        execution_ref="old-turn:observation-1",
        receipt_id="receipt-old",
        turn_id="turn-old",
    )
    claim = SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-ordinary",
        execution_refs=("old-turn:observation-1",),
        test_identifiers=("test_ordinary",),
        test_locations=("tests/test_risk_test_matrix.py::test_ordinary",),
        workflow_path_claim="The workflow path ran.",
        outcome_assertions=("The selected test passed.",),
        forbidden_effect_assertions=("No stale head was merged.",),
    ),))

    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claim,
        # The bounded journal may retain this observation, but the current
        # closed catalog is empty, so its selector must remain unresolved.
        observations=(old_observation,),
        execution_catalog=(),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )

    assert result.evidence.rows[0].status == "stale/unverified"
    assert any(diagnostic.code == "unknown-execution-ref" for diagnostic in result.diagnostics)


@pytest.mark.parametrize("with_admissible", [False, True])
def test_derived_matrix_evidence_turns_dropped_selectors_into_unknown_ref_diagnostics(
    with_admissible: bool,
) -> None:
    """#859: parser-dropped refs derive a non-verified row with claim facts kept."""
    matrix = parse_risk_test_matrix(_matrix())
    observation = _derived_observation(
        execution_ref="turn-current:observation-1", receipt_id="receipt-1"
    )
    command = "python3 -m pytest tests/test_round_transport.py -q"
    claim = SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-ordinary",
        execution_refs=("turn-current:observation-1",) if with_admissible else (),
        test_identifiers=("test_ordinary",),
        test_locations=("tests/test_risk_test_matrix.py::test_ordinary",),
        workflow_path_claim="The claimed workflow path.",
        outcome_assertions=("The claimed outcome.",),
        forbidden_effect_assertions=("The claimed forbidden effect.",),
        caveats=("Dropped execution_refs ...",),
        dropped_execution_refs=(command, "x" * 2_000),
    ),))

    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claim,
        observations=(observation,),
        execution_catalog=(observation,),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )

    row = result.evidence.rows[0]
    assert row.status == "stale/unverified"
    assert row.evidence_citations == ()
    assert row.workflow_path_claim == "The claimed workflow path."
    assert row.outcome_assertions == ("The claimed outcome.",)
    assert row.forbidden_effect_assertions == ("The claimed forbidden effect.",)
    assert "A claimed execution selector was unknown or cross-turn." in row.caveats
    unknown = [d for d in result.diagnostics if d.code == "unknown-execution-ref"]
    assert len(unknown) == 2
    assert command in unknown[0].message
    assert len(unknown[1].message) < 300
    # Dropped refs are not selectors, so they never reach the duplicate check
    # or the orchestrator's non-actionable diagnostic set.
    assert all(d.code not in {"missing-claim", "unsuperseded-journal-failure"} for d in unknown)


def test_post_authentication_head_race_downgrades_correction_output(monkeypatch, tmp_path) -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        None,
        expected_hash="a" * 16,
        expected_subject="b" * 64,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    observation = LocalTestObservation(
        command=("python3", "-m", "pytest", "tests/test_protocol.py", "-q"),
        outcome="passed",
        provenance="parent-observed",
        receipt_id="receipt-1",
        execution_ref="turn-current:observation-1",
        turn_id="turn-current",
        normalized_command="python3 -m pytest tests/test_protocol.py -q",
        attribution=TreeAttribution(
            state="current-head",
            head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
            tracked_digest="tree-current",
            stable=True,
        ),
        environment_state="not-compared",
        wrapper_bootstrap="verified",
        inner_exec="started",
        suite_start="verified",
    )
    claim = SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-ordinary",
        execution_refs=("turn-current:observation-1",),
        test_identifiers=("test_ordinary",),
        test_locations=("tests/test_risk_test_matrix.py::test_ordinary",),
        workflow_path_claim="The workflow path ran.",
        outcome_assertions=("The selected test passed.",),
        forbidden_effect_assertions=("No stale head was merged.",),
    ),))
    from coding_review_agent_loop.protocol import (
        StructuredHumanRequirementsPayload,
        StructuredIssueImplementation,
    )

    parsed = StructuredIssueImplementation(
        schema_version=1,
        kind="issue_implementation",
        state="blocking",
        summary="The implementation is complete.",
        pr_number=77,
        human_requirements=StructuredHumanRequirementsPayload((), False),
        human_requirement_dispositions=(),
        risk_test_matrix_claims=claim,
    )
    corrected_payload = {
        "schema_version": 1,
        "kind": "issue_implementation",
        "state": "blocking",
        "summary": "The implementation is complete.",
        "pr_number": 77,
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
        "human_requirement_dispositions": [],
        "risk_test_matrix_claims": [claim.claims[0].to_payload()],
    }

    class FakeRunner:
        latest_test_turn_id = "turn-current"

        def local_test_observations(self):
            return (observation,)

    monkeypatch.setattr(
        response_validation,
        "stable_tracked_tree_snapshot",
        lambda _workdir: SimpleNamespace(
            head="head-other",
            tracked_digest="tree-current",
            complete=True,
            stable=True,
            status_clean=True,
        ),
    )
    patch_attr_in(monkeypatch, (validated_agent, response_validation), "run_agent_result",
        lambda *_args, **_kwargs: SimpleNamespace(
            text=json.dumps(corrected_payload)
            + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
        ),
    )

    corrected, result = response_validation._derive_authenticated_risk_evidence_for_coder(
        parsed,
        approved_plan_context=context,
        runner=FakeRunner(),
        assigned_workdir=tmp_path,
        head_sha="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        config=SimpleNamespace(coder="codex", coder_test_command_timeout_seconds=1),
        session_id="coder-session",
        reauthenticate_head=lambda: "4c9e5811ced020e934e48e468090e0502cf6bca0",
    )

    assert result is not None
    assert result.evidence.rows[0].status != "verified"
    assert result.evidence.rows[0].evidence_citations == ()
    assert any(
        diagnostic.code == "head-changed-during-correction"
        for diagnostic in result.diagnostics
    )
    assert corrected.risk_test_matrix_evidence == result.evidence


def test_m780_01_matrix_is_bounded_and_rendered_from_structured_payload() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    changes = (RiskTestMatrixChange("change", ("row-ordinary",), "Clarified the recovery outcome."),)
    section = render_risk_test_matrix_section(matrix, changes)
    assert "### Risk-based mode and transition test matrix" in section
    assert section.index("| ID |") < section.index("row-ordinary")
    assert "Clarified the recovery outcome." in section
    marker = section.rsplit("<!-- AGENT_RISK_TEST_MATRIX: ", 1)[1].split(" -->", 1)[0]
    decoded = decode_risk_test_matrix_marker(marker)
    assert decoded["identity"] == risk_test_matrix_identity(matrix, changes)
    assert risk_test_matrix_section_boundary(decoded["identity"]) in section


def test_m780_02_trivial_work_accepts_only_a_non_empty_not_applicable_rationale() -> None:
    matrix = parse_risk_test_matrix(_not_applicable())
    assert not matrix.is_applicable
    with pytest.raises(AgentLoopError, match="not_applicable_rationale|not-applicable matrices require"):
        parse_risk_test_matrix({**_not_applicable(), "not_applicable_rationale": "   "})
    with pytest.raises(AgentLoopError, match="at least one applicable or required row"):
        parse_risk_test_matrix({**_matrix(), "rows": [{**_row(), "applicability": "not-applicable"}]})


def test_m780_03_draft_changes_are_explicit_and_approved_rows_are_immutable() -> None:
    changed = {**_matrix(), "rows": [{**_row(), "expected_outcome": "A different outcome"}]}
    changes = [{"operation": "change", "row_ids": ["row-ordinary"], "rationale": "The state transition was clarified."}]
    validate_risk_test_matrix_revision(_matrix(), changed, changes)
    with pytest.raises(AgentLoopError, match="Approved risk matrix"):
        validate_risk_test_matrix_revision(_matrix(), changed, changes, approved=True)
    with pytest.raises(AgentLoopError, match="omit audit operations"):
        validate_risk_test_matrix_revision(_matrix(), changed, [])


@pytest.mark.parametrize(
    ("operation", "current", "message"),
    [
        (
            "add",
            {**_matrix(), "rows": [{**_row(), "expected_outcome": "A different outcome"}]},
            "newly introduced",
        ),
        (
            "change",
            {**_matrix(), "rows": [{**_row("row-new")}]},
            "retained",
        ),
        (
            "retire",
            {**_matrix(), "rows": [{**_row(), "expected_outcome": "A different outcome"}]},
            "removed",
        ),
    ],
)
def test_m780_03_audit_operation_must_match_actual_row_transition(
    operation: str, current: dict[str, object], message: str
) -> None:
    with pytest.raises(AgentLoopError, match=message):
        validate_risk_test_matrix_revision(
            _matrix(),
            current,
            [{"operation": operation, "row_ids": ["row-ordinary"], "rationale": "Mislabelled change."}],
        )


def test_m780_03_split_and_merge_require_removed_added_cardinality() -> None:
    split_current = {
        **_matrix(),
        "rows": [{**_row("row-new-one")}, {**_row("row-new-two")}],
    }
    with pytest.raises(AgentLoopError, match="exactly one prior row and at least two"):
        validate_risk_test_matrix_revision(
            _matrix(),
            split_current,
            [{
                "operation": "split",
                "row_ids": ["row-ordinary", "row-new-one"],
                "rationale": "Invalid split cardinality.",
            }],
        )

    merge_current = {
        **_matrix(),
        "rows": [{**_row("row-merged")}, {**_row("row-other-new")}],
    }
    previous = {**_matrix(), "rows": [_row("row-old-one"), _row("row-old-two")]}
    with pytest.raises(AgentLoopError, match="at least two prior rows and exactly one"):
        validate_risk_test_matrix_revision(
            previous,
            merge_current,
            [{
                "operation": "merge",
                "row_ids": ["row-old-one", "row-old-two", "row-merged", "row-other-new"],
                "rationale": "Invalid merge membership.",
            }],
        )


def test_m780_03_overlapping_row_audits_are_rejected() -> None:
    previous = {**_matrix(), "rows": [_row("row-old"), _row("row-other")]}
    current = {**_matrix(), "rows": [{**_row("row-new-one")}, {**_row("row-new-two")}]}
    with pytest.raises(AgentLoopError, match="overlap"):
        validate_risk_test_matrix_revision(
            previous,
            current,
            [
                {
                    "operation": "split",
                    "row_ids": ["row-old", "row-new-one", "row-new-two"],
                    "rationale": "Split the old scenario.",
                },
                {
                    "operation": "retire",
                    "row_ids": ["row-old"],
                    "rationale": "Overlapping audit subject.",
                },
            ],
        )


def test_approved_matrix_accepts_the_final_revision_change_audit() -> None:
    changes = [{
        "operation": "change",
        "row_ids": ["row-ordinary"],
        "rationale": "Clarified the post-review recovery transition.",
    }]
    parsed = validate_risk_test_matrix_revision(_matrix(), _matrix(), changes, approved=True)
    assert parsed[0].rationale == changes[0]["rationale"]


def test_draft_revision_ignores_an_exactly_replayed_historical_audit() -> None:
    historical = [{
        "operation": "change",
        "row_ids": ["row-ordinary"],
        "rationale": "Clarified the post-review recovery transition.",
    }]
    parsed = validate_risk_test_matrix_revision(
        _matrix(),
        _matrix(),
        historical,
        historical_changes=historical,
    )
    assert parsed[0].row_ids == ("row-ordinary",)


def test_authoritative_caveats_have_headroom_across_multiple_receipts() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = _evidence_for_status(identity, "verified")
    evidence["rows"][0]["evidence_citations"] = [
        {
            "command": "python3 -m pytest tests/test_orchestrator_pr.py -q",
            "receipt_id": f"receipt-{index}",
            "claim": "current-result",
        }
        for index in range(8)
    ]
    observations = [
        _rich_receipt(
            receipt_id=f"receipt-{index}",
            attribution_caveats=(f"authoritative head caveat {index}",),
            caveats=(f"broker caveat {index}",),
        )
        for index in range(8)
    ]

    parsed = parse_risk_test_matrix_evidence(
        evidence,
        matrix=matrix,
        authoritative_test_observations=observations,
    )

    assert len(parsed.rows[0].caveats) == 16
    assert "broker caveat 7" in parsed.rows[0].caveats


def test_matrix_level_draft_changes_cannot_hide_behind_one_row_operation() -> None:
    previous = {**_matrix(), "rows": [_row("row-one"), _row("row-two")]}
    current = {**previous, "important_exclusions": ["A newly explicit exclusion."]}
    with pytest.raises(AgentLoopError, match="complete matrix scope") as exc_info:
        validate_risk_test_matrix_revision(
            previous,
            current,
            [{"operation": "change", "row_ids": ["row-one"], "rationale": "Clarified one row."}],
        )
    assert "Changed matrix fields: important_exclusions" in str(exc_info.value)
    assert "Required row_ids: [row-one, row-two]" in str(exc_info.value)
    validate_risk_test_matrix_revision(
        previous,
        current,
        [{
            "operation": "change",
            "row_ids": ["row-one", "row-two"],
            "rationale": "Clarified the matrix exclusions.",
        }],
    )


def test_matrix_level_audit_can_cover_the_full_matrix_row_bound() -> None:
    row_ids = [f"row-{index:02d}" for index in range(24)]
    previous = {**_matrix(), "rows": [_row(row_id) for row_id in row_ids]}
    current = {**previous, "important_exclusions": ["A newly explicit exclusion."]}

    parsed = validate_risk_test_matrix_revision(
        previous,
        current,
        [{
            "operation": "change",
            "row_ids": row_ids,
            "rationale": "Clarified exclusions across the complete matrix scope.",
        }],
    )

    assert parsed[0].row_ids == tuple(row_ids)


def test_matrix_level_audit_can_cover_a_full_replacement_transition_union() -> None:
    old_ids = [f"old-{index:02d}" for index in range(24)]
    new_ids = [f"new-{index:02d}" for index in range(24)]
    previous = {**_matrix(), "rows": [_row(row_id) for row_id in old_ids]}
    current = {
        **previous,
        "rows": [_row(row_id) for row_id in new_ids],
        "important_exclusions": ["A newly explicit exclusion."],
    }
    union = old_ids + new_ids
    assert len(union) == 48

    parsed = validate_risk_test_matrix_revision(
        previous,
        current,
        [
            {
                "operation": "change",
                "row_ids": union,
                "rationale": "Clarified exclusions across the complete old/new matrix scope.",
            },
            {"operation": "retire", "row_ids": old_ids, "rationale": "Replaced the prior row set."},
            {"operation": "add", "row_ids": new_ids, "rationale": "Introduced the revised row set."},
        ],
    )

    assert parsed[0].row_ids == tuple(union)


def test_matrix_audit_row_ids_remain_bounded_by_the_transition_union_limit() -> None:
    previous = _matrix()
    current = {**previous, "important_exclusions": ["A newly explicit exclusion."]}

    with pytest.raises(AgentLoopError, match="exceeds the 48-item bound"):
        validate_risk_test_matrix_revision(
            previous,
            current,
            [{
                "operation": "change",
                "row_ids": [f"row-{index:02d}" for index in range(49)],
                "rationale": "An invalid oversized matrix audit.",
            }],
        )


def test_one_row_matrix_level_and_row_change_share_one_complete_scope_audit() -> None:
    previous = _matrix()
    current = {
        **previous,
        "rows": [{**_row(), "expected_outcome": "A revised outcome"}],
        "important_exclusions": ["The revised exclusion boundary."],
    }

    parsed = validate_risk_test_matrix_revision(
        previous,
        current,
        [{
            "operation": "change",
            "row_ids": ["row-ordinary"],
            "rationale": "Updated the only row and the matrix exclusion boundary.",
        }],
    )

    assert parsed[0].row_ids == ("row-ordinary",)


def test_matrix_level_error_distinguishes_duplicate_complete_scope_audits() -> None:
    previous = _matrix()
    current = {**previous, "important_exclusions": ["A newly explicit exclusion."]}
    change = {
        "operation": "change",
        "row_ids": ["row-ordinary"],
        "rationale": "Repeated complete-scope audit.",
    }

    with pytest.raises(AgentLoopError, match="found 2; remove duplicate complete-scope entries"):
        validate_risk_test_matrix_revision(previous, current, [change, change])


def test_rowless_not_applicable_matrix_uses_matrix_sentinel_for_rationale_change() -> None:
    previous = _not_applicable()
    current = {
        **previous,
        "not_applicable_rationale": "The revised scope remains formatting-only.",
    }

    parsed = validate_risk_test_matrix_revision(
        previous,
        current,
        [{
            "operation": "change",
            "row_ids": ["matrix"],
            "rationale": "Refined why the matrix remains not applicable.",
        }],
    )

    assert parsed[0].row_ids == ("matrix",)


def test_matrix_level_change_also_audits_a_retained_row_change() -> None:
    previous = _matrix()
    current = {
        **previous,
        "rows": [{**_row(), "expected_outcome": "A revised outcome"}],
        "important_exclusions": ["The revised exclusion boundary."],
    }

    parsed = validate_risk_test_matrix_revision(
        previous,
        current,
        [{
            "operation": "change",
            "row_ids": ["row-ordinary"],
            "rationale": "Clarified the retained transition and its matrix exclusion.",
        }],
    )

    assert parsed[0].row_ids == ("row-ordinary",)


def test_matrix_level_change_audits_every_retained_row_changed_with_matrix_fields() -> None:
    previous = {
        **_matrix(),
        "rows": [_row("row-one"), _row("row-two"), _row("row-three")],
    }
    current = {
        **previous,
        "rows": [
            {**_row("row-one"), "expected_outcome": "Outcome one revised."},
            {**_row("row-two"), "expected_outcome": "Outcome two revised."},
            {**_row("row-three"), "expected_outcome": "Outcome three revised."},
        ],
        "important_exclusions": ["The complete-scope exclusion was revised."],
    }

    validate_risk_test_matrix_revision(
        previous,
        current,
        [{
            "operation": "change",
            "row_ids": ["row-one", "row-two", "row-three"],
            "rationale": "Updated every retained row and the matrix exclusions together.",
        }],
    )


@pytest.mark.parametrize("matrix_audit_first", [True, False])
def test_matrix_and_retained_row_audits_are_order_independent(matrix_audit_first: bool) -> None:
    previous = {
        **_matrix(),
        "rows": [_row("row-one"), _row("row-two")],
    }
    current = {
        **previous,
        "rows": [
            {**_row("row-one"), "expected_outcome": "Outcome one revised."},
            _row("row-two"),
        ],
        "important_exclusions": ["The complete-scope exclusion was revised."],
    }
    matrix_change = {
        "operation": "change",
        "row_ids": ["row-one", "row-two"],
        "rationale": "Updated the matrix exclusion boundary.",
    }
    row_change = {
        "operation": "change",
        "row_ids": ["row-one"],
        "rationale": "Clarified the retained transition.",
    }
    changes = [matrix_change, row_change] if matrix_audit_first else [row_change, matrix_change]

    validate_risk_test_matrix_revision(previous, current, changes)


def test_non_prefixed_stage_id_is_a_valid_parser_owner_but_topology_membership_is_checked() -> None:
    matrix = parse_risk_test_matrix({**_matrix(), "rows": [{**_row(), "execution_owner": "api"}]})
    recommendation = {
        "strategy": "staged",
        "rationale": "Split by lifecycle boundary.",
        "staging_feasibility": "safe",
        "scope_items": [{
            "scope_item_id": "scope-1", "requirement": "Do it.", "acceptance_criteria": ["Done."],
        }, {
            "scope_item_id": "scope-2", "requirement": "Integrate it.", "acceptance_criteria": ["Integrated."],
        }],
        "coupling_constraints": [],
        "child_stages": [{
            "stage_id": "api", "position": 1, "title": "API", "summary": "API.",
            "deliverables": ["API."], "non_goals": [], "acceptance_criteria": ["Done."],
            "depends_on_stage_ids": [], "dependency_notes": "None.", "automation": "agent-pr",
            "rollout_risk": "low", "compatibility_constraints": [], "covered_scope_item_ids": ["scope-1"],
        }, {
            "stage_id": "later", "position": 2, "title": "Integration", "summary": "Integration.",
            "deliverables": ["Integration."], "non_goals": [], "acceptance_criteria": ["Integrated."],
            "depends_on_stage_ids": ["api"], "dependency_notes": "After API.", "automation": "agent-pr",
            "rollout_risk": "low", "compatibility_constraints": [], "covered_scope_item_ids": ["scope-2"],
        }],
        "retained_parent_work": {"status": "none", "deliverables": [], "acceptance_criteria": [], "covered_scope_item_ids": []},
        "final_integration_work": {"status": "none", "deliverables": [], "acceptance_criteria": [], "covered_scope_item_ids": []},
        "caveats": [],
    }
    from coding_review_agent_loop.protocol import parse_execution_recommendation_payload

    parsed_recommendation = parse_execution_recommendation_payload(recommendation)
    validate_risk_matrix_ownership(matrix, parsed_recommendation)


def test_m780_04_not_applicable_and_matrix_less_plan_payloads_remain_compatible() -> None:
    base = {
        "schema_version": 1,
        "kind": "plan_state",
        "state": "blocking",
        "summary": "A narrow plan.",
        "plan_steps": ["Make the local change."],
    }
    text = json.dumps(base) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex"
    assert validate_structured_plan_state(text).risk_test_matrix is None
    matrix_payload = {
        **base,
        "risk_test_matrix_contract_version": 1,
        "risk_test_matrix": _not_applicable(),
        "risk_test_matrix_changes": [],
    }
    parsed = validate_structured_plan_state(
        json.dumps(matrix_payload) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex",
        require_risk_test_matrix_contract=1,
    )
    assert parsed is not None and parsed.risk_test_matrix is not None


def test_m780_05_evidence_requires_exact_row_identity_and_preserves_incomplete_status() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = parse_risk_test_matrix_evidence(
        {
            "matrix_identity": identity,
            "rows": [{
                "row_id": "row-ordinary",
                "status": "timed-out",
                "test_identifiers": ["test_review_only_recovery"],
                "test_locations": ["tests/test_orchestrator_pr.py:100"],
                "workflow_path_claim": "Reached the post-review recovery branch.",
                "outcome_assertions": ["Completion was not observed before timeout."],
                "forbidden_effect_assertions": ["No merge call occurred."],
                "evidence_citations": [{"command": "python -m pytest tests/test_orchestrator_pr.py -q", "receipt_id": "receipt-1", "claim": "current-result"}],
                "caveats": ["The managed test gate timed out."],
            }],
        },
        matrix=matrix,
    )
    assert evidence.rows[0].status == "timed-out"
    with pytest.raises(AgentLoopError):
        parse_risk_test_matrix_evidence(
            {"matrix_identity": identity, "rows": [{"row_id": "row-ordinary"}]},
            matrix=matrix,
        )


def test_m780_06_metadata_round_trip_authenticates_payload_not_rendered_words() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    metadata = PostedRoundMetadata(
        flow="plan",
        role="coder",
        agent="Codex",
        round_number=1,
        subject="subject",
        canonical_plan="A canonical plan\n\n" + render_risk_test_matrix_section(matrix),
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    decoded = _decode_round_metadata(_encode_round_metadata(metadata))
    assert decoded.risk_test_matrix_payload == matrix.to_payload()
    assert decoded.risk_test_matrix_identity == identity
    corrupted = _encode_round_metadata(
        PostedRoundMetadata(
            flow="plan", role="coder", agent="Codex", round_number=1, subject="subject",
            canonical_plan="A canonical plan", risk_test_matrix_contract_version=1,
            risk_test_matrix_payload={**matrix.to_payload(), "rows": []},
            risk_test_matrix_identity=identity,
        )
    )
    closed = _decode_round_metadata(corrupted)
    assert closed.risk_test_matrix_payload is None
    assert closed.risk_test_matrix_diagnostic


def test_legacy_plan_recovery_ignores_empty_default_matrix_audit() -> None:
    canonical = "Legacy approved plan\n\n### Scope\n- Preserve the API."
    comment = SimpleNamespace(
        body=_attach_round_metadata(
            canonical,
            PostedRoundMetadata(
                flow="plan",
                role="coder",
                agent="Codex",
                round_number=1,
                subject="legacy",
                canonical_plan=canonical,
            ),
        )
    )

    expected = make_approved_plan_context(canonical)
    recovered = recover_approved_plan_context(
        (comment,),
        expected_hash=expected.plan_hash,
        expected_subject=expected.plan_subject,
    )

    assert recovered.is_available
    assert recovered.risk_test_matrix_availability == "not-planned"
    assert recovered.risk_test_matrix_diagnostic is None


def test_m780_11_payload_bound_boundary_mismatch_closes_only_matrix_channel() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        "Canonical plan prose",
        expected_hash=None,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest="0" * 64,
    )
    assert context.availability == "available"
    assert not context.matrix_available
    assert context.risk_test_matrix_diagnostic


def test_m780_07_approved_context_has_matrix_channel_even_if_renderer_wording_changes() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        "Summary\n\n" + render_risk_test_matrix_section(matrix).replace(
            "### Risk-based mode and transition test matrix",
            "### Risk-based mode and transition test matrix (renderer v2)",
        ),
        expected_hash=None,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    assert context.availability == "available"
    assert context.matrix_available
    assert context.risk_test_matrix_payload == matrix.to_payload()


def test_marker_only_approved_context_preserves_non_empty_change_audit() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    changes = (
        RiskTestMatrixChange(
            "change",
            ("row-ordinary",),
            "Clarified the post-review recovery outcome.",
        ),
    )
    canonical = "Approved plan\n\n" + render_risk_test_matrix_section(matrix, changes)

    context = make_approved_plan_context(canonical)

    assert context.availability == "available"
    assert context.matrix_available
    assert context.risk_test_matrix_expected_row_ids == ("row-ordinary",)
    assert context.risk_test_matrix_changes_payload == tuple(
        change.to_payload() for change in changes
    )


def test_m780_08a_matrix_semantics_remain_available_without_canonical_prose() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        None,
        expected_hash="a" * 16,
        expected_subject="b" * 64,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    assert context.is_available
    assert context.canonical_text is None
    assert context.matrix_available


def test_m780_09_public_evidence_renders_outstanding_rows_first() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = parse_risk_test_matrix_evidence(
        {
            "matrix_identity": identity,
            "rows": [{
                "row_id": "row-ordinary", "status": "missing", "test_identifiers": [],
                "test_locations": [], "workflow_path_claim": "Not exercised.",
                "outcome_assertions": [], "forbidden_effect_assertions": [], "evidence_citations": [],
            }],
        },
        matrix=matrix,
    )
    from coding_review_agent_loop.protocol import StructuredIssueImplementation, StructuredHumanRequirementsPayload

    text = render_public_agent_comment(
        kind="issue_implementation",
        parsed=StructuredIssueImplementation(
            schema_version=1, kind="issue_implementation", state="blocking",
            summary="Implementation is complete but the workflow row is still open.", pr_number=1,
            human_requirements=StructuredHumanRequirementsPayload((), False),
            human_requirement_dispositions=(), risk_test_matrix_evidence=evidence,
        ),
        agent="Codex",
    )
    assert text.index("row-ordinary") < text.index("AGENT_STATE")


def test_m780_05_verified_evidence_requires_a_passing_authoritative_receipt() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = {
        "matrix_identity": identity,
        "rows": [{
            "row_id": "row-ordinary", "status": "verified",
            "test_identifiers": ["test_review_only_recovery"],
            "test_locations": ["tests/test_orchestrator_pr.py:1"],
            "workflow_path_claim": "The orchestrator recovery path was exercised.",
            "outcome_assertions": ["The workflow completes."],
            "forbidden_effect_assertions": ["No stale head was merged."],
            "evidence_citations": [{
                "command": "python3 -m pytest tests/test_orchestrator_pr.py -q",
                "receipt_id": "receipt-1",
                "claim": "current-result",
            }],
        }],
    }
    authoritative = SimpleNamespace(
        receipt_id="receipt-1",
        claim=None,
        normalized_command="python3 -m pytest tests/test_orchestrator_pr.py -q",
        outcome="passed",
        provenance="parent-observed",
        public_projection=lambda: {"command": "python3 -m pytest tests/test_orchestrator_pr.py -q"},
    )
    parsed = parse_risk_test_matrix_evidence(
        evidence,
        matrix=matrix,
        authoritative_test_observations=[authoritative],
    )
    assert parsed.rows[0].status == "verified"
    with pytest.raises(AgentLoopError, match="authoritative.*receipts"):
        parse_risk_test_matrix_evidence(
            evidence,
            matrix=matrix,
            authoritative_test_observations=[],
        )


def test_managed_test_wrapper_citation_matches_broker_inner_command() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = _evidence_for_status(identity, "verified")
    citation = evidence["rows"][0]["evidence_citations"][0]
    citation["command"] = (
        "/home/test/.local/bin/agent-loop run-tests --timeout-seconds 1800 "
        "--memory-dir /home/test/.cache/agent-loop -- "
        "python3 -m pytest tests/test_orchestrator_pr.py -q"
    )

    parsed = parse_risk_test_matrix_evidence(
        evidence,
        matrix=matrix,
        authoritative_test_observations=[_rich_receipt()],
    )

    assert parsed.rows[0].status == "verified"


def test_module_managed_test_wrapper_citation_matches_broker_inner_command() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = _evidence_for_status(identity, "verified")
    citation = evidence["rows"][0]["evidence_citations"][0]
    citation["command"] = (
        "/opt/venv/bin/python -m coding_review_agent_loop.cli run-tests "
        "--timeout-seconds 1800 --memory-dir /home/test/.cache/agent-loop -- "
        "python3 -m pytest tests/test_orchestrator_pr.py -q"
    )

    parsed = parse_risk_test_matrix_evidence(
        evidence,
        matrix=matrix,
        authoritative_test_observations=[_rich_receipt()],
    )

    assert parsed.rows[0].status == "verified"


def test_prefixed_managed_test_wrapper_citation_matches_broker_inner_command() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = _evidence_for_status(identity, "verified")
    citation = evidence["rows"][0]["evidence_citations"][0]
    citation["command"] = (
        "MODE=inline timeout 1800 env -u AGENT_LOOP_INVOCATION_ID "
        "/home/test/.local/bin/agent-loop run-tests --timeout-seconds 1800 "
        "--memory-dir /home/test/.cache/agent-loop -- "
        "python3 -m pytest tests/test_orchestrator_pr.py -q"
    )

    parsed = parse_risk_test_matrix_evidence(
        evidence,
        matrix=matrix,
        authoritative_test_observations=[_rich_receipt()],
    )

    assert parsed.rows[0].status == "verified"


def test_bare_launcher_citation_matches_broker_inner_command() -> None:
    """Issue #892: the launcher spelling agents actually report must project."""
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = _evidence_for_status(identity, "verified")
    citation = evidence["rows"][0]["evidence_citations"][0]
    citation["command"] = (
        "agent-loop run-tests --timeout-seconds 1800 "
        "--memory-dir /home/test/.cache/agent-loop -- "
        "python3 -m pytest tests/test_orchestrator_pr.py -q"
    )

    parsed = parse_risk_test_matrix_evidence(
        evidence,
        matrix=matrix,
        authoritative_test_observations=[_rich_receipt()],
    )

    assert parsed.rows[0].status == "verified"


def test_bare_module_launcher_citation_matches_broker_inner_command() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = _evidence_for_status(identity, "verified")
    citation = evidence["rows"][0]["evidence_citations"][0]
    citation["command"] = (
        "python3 -m coding_review_agent_loop.cli run-tests "
        "--memory-dir /home/test/.cache/agent-loop -- "
        "python3 -m pytest tests/test_orchestrator_pr.py -q"
    )

    parsed = parse_risk_test_matrix_evidence(
        evidence,
        matrix=matrix,
        authoritative_test_observations=[_rich_receipt()],
    )

    assert parsed.rows[0].status == "verified"


def test_managed_test_wrapper_citation_rejects_different_inner_command() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = _evidence_for_status(identity, "verified")
    citation = evidence["rows"][0]["evidence_citations"][0]
    citation["command"] = (
        "agent-loop run-tests --timeout-seconds 1800 -- "
        "python3 -m pytest tests/test_protocol.py -q"
    )

    with pytest.raises(AgentLoopError, match="passing.*receipts"):
        parse_risk_test_matrix_evidence(
            evidence,
            matrix=matrix,
            authoritative_test_observations=[_rich_receipt()],
        )


@pytest.mark.parametrize("command", [
    "/opt/venv/bin/agent-loop run-tests --unknown -- "
    "python3 -m pytest tests/test_orchestrator_pr.py -q",
    "/opt/venv/bin/agent-loop run-tests --timeout-seconds 1 "
    "--timeout-seconds 2 -- python3 -m pytest tests/test_orchestrator_pr.py -q",
    "agent-loop run-tests --unknown -- "
    "python3 -m pytest tests/test_orchestrator_pr.py -q",
    "../agent-loop run-tests --timeout-seconds 1800 -- "
    "python3 -m pytest tests/test_orchestrator_pr.py -q",
])
def test_managed_test_wrapper_citation_rejects_noncanonical_or_malformed_command(
    command: str,
) -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = _evidence_for_status(identity, "verified")
    evidence["rows"][0]["evidence_citations"][0]["command"] = command

    with pytest.raises(AgentLoopError, match="passing.*receipts"):
        parse_risk_test_matrix_evidence(
            evidence,
            matrix=matrix,
            authoritative_test_observations=[_rich_receipt()],
        )


def _rich_receipt(
    *,
    outcome: str = "passed",
    attribution_state: str = "current-head",
    receipt_id: str = "receipt-rich",
    stable: bool | None = True,
    attribution_caveats: tuple[str, ...] = (),
    caveats: tuple[str, ...] = (),
    wrapper_bootstrap: str = "verified",
    inner_exec: str = "started",
    suite_start: str = "verified",
    environment_state: str = "not-compared",
    superseded_by: str | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        receipt_id=receipt_id,
        claim=None,
        normalized_command="python3 -m pytest tests/test_orchestrator_pr.py -q",
        outcome=outcome,
        provenance="parent-observed",
        attribution=SimpleNamespace(
            state=attribution_state,
            stable=stable,
            untracked_input=False,
            caveats=attribution_caveats,
        ),
        environment_state=environment_state,
        superseded_by=superseded_by,
        caveats=caveats,
        wrapper_bootstrap=wrapper_bootstrap,
        inner_exec=inner_exec,
        suite_start=suite_start,
        public_projection=lambda: {
            "command": "python3 -m pytest tests/test_orchestrator_pr.py -q",
        },
    )


def _evidence_for_status(identity: str, status: str) -> dict[str, object]:
    return {
        "matrix_identity": identity,
        "rows": [{
            "row_id": "row-ordinary", "status": status,
            "test_identifiers": ["test_review_only_recovery"],
            "test_locations": ["tests/test_orchestrator_pr.py:1"],
            "workflow_path_claim": "The recovery branch was exercised.",
            "outcome_assertions": ["The observed outcome is retained."],
            "forbidden_effect_assertions": ["No forbidden side effect occurred."],
            "evidence_citations": [{
                "command": "python3 -m pytest tests/test_orchestrator_pr.py -q",
                "receipt_id": "receipt-rich", "claim": "current-result",
            }],
        }],
    }


def test_receipt_semantics_reject_stale_verified_and_relabelled_failure() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    with pytest.raises(AgentLoopError, match="passing.*receipts"):
        parse_risk_test_matrix_evidence(
            _evidence_for_status(identity, "verified"),
            matrix=matrix,
            authoritative_test_observations=[_rich_receipt(attribution_state="stale")],
        )
    with pytest.raises(AgentLoopError, match="passing.*receipts"):
        parse_risk_test_matrix_evidence(
            _evidence_for_status(identity, "verified"),
            matrix=matrix,
            authoritative_test_observations=[_rich_receipt(outcome="failed")],
        )
    parsed = parse_risk_test_matrix_evidence(
        _evidence_for_status(identity, "failed"),
        matrix=matrix,
        authoritative_test_observations=[_rich_receipt(outcome="failed")],
    )
    assert parsed.rows[0].status == "failed"


@pytest.mark.parametrize(
    "field, value",
    [
        ("wrapper_bootstrap", "unknown"),
        ("inner_exec", "not-attempted"),
        ("suite_start", "not-started"),
    ],
)
def test_verified_receipts_require_affirmative_launch_and_suite_boundaries(field: str, value: str) -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    receipt = _rich_receipt(**{field: value})
    with pytest.raises(AgentLoopError, match="passing.*receipts"):
        parse_risk_test_matrix_evidence(
            _evidence_for_status(identity, "verified"),
            matrix=matrix,
            authoritative_test_observations=[receipt],
        )


def test_receipt_caveats_and_mixed_outcomes_are_retained_as_incomplete() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    evidence = _evidence_for_status(identity, "incomplete")
    evidence["rows"][0]["evidence_citations"] = [
        {
            "command": "python3 -m pytest tests/test_orchestrator_pr.py -q",
            "receipt_id": "receipt-rich",
            "claim": "current-result",
        },
        {
            "command": "python3 -m pytest tests/test_orchestrator_pr.py -q",
            "receipt_id": "receipt-failed",
            "claim": "current-result",
        },
    ]
    parsed = parse_risk_test_matrix_evidence(
        evidence,
        matrix=matrix,
        authoritative_test_observations=[
            _rich_receipt(
                receipt_id="receipt-rich",
                attribution_caveats=("head comparison caveat",),
                caveats=("wrapper caveat",),
            ),
            _rich_receipt(receipt_id="receipt-failed", outcome="failed"),
        ],
    )
    assert parsed.rows[0].status == "incomplete"
    assert "head comparison caveat" in parsed.rows[0].caveats
    assert "wrapper caveat" in parsed.rows[0].caveats


def test_m780_05_row_not_applicable_is_not_an_evidence_obligation() -> None:
    payload = _matrix()
    payload["rows"] = [
        _row("row-required"),
        {**_row("row-excluded"), "applicability": "not-applicable"},
    ]
    matrix = parse_risk_test_matrix(payload)
    identity = risk_test_matrix_identity(matrix)
    evidence = parse_risk_test_matrix_evidence(
        {
            "matrix_identity": identity,
            "rows": [{
                "row_id": "row-required", "status": "missing",
                "test_identifiers": [], "test_locations": [],
                "workflow_path_claim": "Not run.", "outcome_assertions": [],
                "forbidden_effect_assertions": [], "evidence_citations": [],
            }],
        },
        matrix=matrix,
    )
    assert [row.row_id for row in evidence.rows] == ["row-required"]


def test_m780_08c_oversized_matrix_is_omitted_atomically_from_prompt_context() -> None:
    large = {**_row(), "label": "x" * 900, "expected_outcome": "y" * 900}
    matrix = parse_risk_test_matrix({**_matrix(), "rows": [large]})
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        "Approved plan prose\n\n" + render_risk_test_matrix_section(matrix),
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    from coding_review_agent_loop.prompts import format_approved_plan_context

    rendered = format_approved_plan_context(context, max_chars=2_000)
    assert "matrix: unavailable" in rendered
    assert "zero matrix rows are enforceable" in rendered
    assert "Row row-ordinary" not in rendered


def test_complete_fitting_matrix_context_keeps_matrix_enforceable() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        None,
        expected_hash="a" * 16,
        expected_subject="b" * 64,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    from coding_review_agent_loop.prompts import format_approved_plan_context

    rendered = format_approved_plan_context(context, max_chars=5_000)
    assert "- [ ] row-ordinary:" in rendered
    assert "matrix: unavailable" not in rendered


def test_m780_08b_fitting_identity_only_context_is_diagnostic_only() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        None,
        expected_hash="a" * 16,
        expected_subject="b" * 64,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=None,
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    from coding_review_agent_loop.prompts import format_approved_plan_context

    rendered = format_approved_plan_context(context, max_chars=5_000)
    assert not context.matrix_available
    assert context.risk_test_matrix_diagnostic
    assert "matrix: unavailable" in rendered
    assert "Row row-ordinary" not in rendered


def test_matrix_priority_omits_large_canonical_prose_before_small_matrix() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        "large approved body\n" + "x" * 70_000 + "\n" + render_risk_test_matrix_section(matrix),
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    from coding_review_agent_loop.prompts import format_approved_plan_context

    rendered = format_approved_plan_context(context, max_chars=5_000)
    assert "- [ ] row-ordinary:" in rendered
    assert "Canonical approved plan text: omitted" in rendered
    assert "matrix: unavailable" not in rendered


def test_matching_plan_records_with_divergent_matrix_metadata_close_only_matrix_channel() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    other_matrix = parse_risk_test_matrix({**_matrix(), "rows": [{**_row(), "expected_outcome": "Different."}]})
    other_identity = risk_test_matrix_identity(other_matrix)
    canonical = "Approved plan\n\n" + render_risk_test_matrix_section(matrix)
    comments = [
        SimpleNamespace(body=_attach_round_metadata(canonical, PostedRoundMetadata(
            flow="plan", role="coder", agent="Codex", round_number=1,
            subject="subject", canonical_plan=canonical,
            risk_test_matrix_contract_version=1, risk_test_matrix_payload=matrix.to_payload(),
            risk_test_matrix_identity=identity, risk_test_matrix_boundary_digest=identity,
        ))),
        SimpleNamespace(body=_attach_round_metadata(canonical, PostedRoundMetadata(
            flow="plan", role="coder", agent="Codex", round_number=2,
            subject="subject", canonical_plan=canonical,
            risk_test_matrix_contract_version=1, risk_test_matrix_payload=other_matrix.to_payload(),
            risk_test_matrix_identity=other_identity, risk_test_matrix_boundary_digest=other_identity,
        ))),
    ]
    recovered = recover_approved_plan_context(
        comments,
        expected_hash=hashlib.sha256(canonical.strip().encode()).hexdigest()[:16],
    )
    assert recovered.availability == "available"
    assert not recovered.matrix_available
    assert recovered.risk_test_matrix_diagnostic


def test_m780_12_staged_context_keeps_pending_rows_read_only() -> None:
    payload = _matrix()
    payload["rows"] = [
        {**_row("row-owned"), "execution_owner": "stage-first"},
        {**_row("row-later"), "execution_owner": "stage-later"},
    ]
    matrix = parse_risk_test_matrix(payload)
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        render_risk_test_matrix_section(matrix),
        expected_hash=None,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    scoped = scope_approved_plan_matrix(
        context,
        execution_owner="stage-first",
        valid_stage_ids=("stage-first", "stage-later"),
    )
    assert scoped.risk_test_matrix_expected_row_ids == ("row-owned",)
    assert scoped.risk_test_matrix_pending_row_ids == ("row-later",)


def test_scope_not_applicable_matrix_skips_stage_owner_validation() -> None:
    matrix = parse_risk_test_matrix(_not_applicable())
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        render_risk_test_matrix_section(matrix),
        expected_hash=None,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )

    scoped = scope_approved_plan_matrix(
        context,
        execution_owner="stage-not-in-plan",
        valid_stage_ids=("stage-first",),
    )

    assert scoped is context
    assert scoped.risk_test_matrix_expected_row_ids == ()


def test_scope_applicable_matrix_rejects_unknown_stage_owner() -> None:
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        render_risk_test_matrix_section(matrix),
        expected_hash=None,
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )

    with pytest.raises(AgentLoopError, match="not an approved stage ID"):
        scope_approved_plan_matrix(
            context,
            execution_owner="stage-not-in-plan",
            valid_stage_ids=("stage-first",),
        )


def test_truncated_semantic_claim_parses_but_never_derives_as_verified() -> None:
    """#913: accepted truncation is content loss, so the row must not verify."""
    matrix = parse_risk_test_matrix(_matrix())
    observation = _derived_observation(
        execution_ref="invocation:observation-1", receipt_id="receipt-1"
    )
    identifiers = [f"tests/test_mod.py::test_case_{index}" for index in range(13)]
    payload = {
        "schema_version": 1,
        "kind": "coder_followup",
        "state": "blocking",
        "summary": "Updated the PR.",
        "addressed_items": [],
        "remaining_items": [],
        "human_requirement_dispositions": [],
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
        "risk_test_matrix_claims": [{
            "row_id": "row-ordinary",
            "execution_refs": ["invocation:observation-1"],
            "test_identifiers": identifiers,
            "test_locations": ["tests/test_mod.py"],
            "workflow_path_claim": "ordinary / review-only",
            "outcome_assertions": ["Every listed test passed."],
            "forbidden_effect_assertions": ["No unauthorized evidence was accepted."],
        }],
    }
    parsed = validate_structured_coder_followup(
        json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        delivered_risk_test_matrix_row_ids=["row-ordinary"],
        execution_catalog=[{
            "execution_ref": "invocation:observation-1",
            "outcome": "passed",
            "provenance": "parent-observed",
        }],
    )

    claim = parsed.risk_test_matrix_claims.claims[0]
    assert claim.truncated_fact_fields == ("test_identifiers",)
    assert claim.test_identifiers == tuple(identifiers[:12])

    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=parsed.risk_test_matrix_claims,
        observations=(observation,),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )

    row = result.evidence.rows[0]
    assert row.status == "stale/unverified"
    assert row.evidence_citations == ()
    truncation = [d for d in result.diagnostics if d.code == "truncated-semantic-claim"]
    assert len(truncation) == 1
    assert "test_identifiers" in truncation[0].message
    assert any("lost listed facts" in caveat for caveat in row.caveats)


def test_untruncated_semantic_claim_still_verifies() -> None:
    """#913 guard: the truncation diagnostic must not fire on a bounded claim."""
    matrix = parse_risk_test_matrix(_matrix())
    observation = _derived_observation(
        execution_ref="invocation:observation-1", receipt_id="receipt-1"
    )
    claims = SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-ordinary",
        execution_refs=("invocation:observation-1",),
        test_identifiers=tuple(f"tests/test_mod.py::test_case_{index}" for index in range(12)),
        test_locations=("tests/test_mod.py",),
        workflow_path_claim="ordinary / review-only",
        outcome_assertions=("Every listed test passed.",),
        forbidden_effect_assertions=("No unauthorized evidence was accepted.",),
    ),))

    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claims,
        observations=(observation,),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )

    assert result.evidence.rows[0].status == "verified"
    assert not [d for d in result.diagnostics if d.code == "truncated-semantic-claim"]


# --- #926: claim-scope row-ID degradation at the pre-authentication parser ---


def _claim_926(row_id: object = "row-first", ref: str = "turn:observation-1") -> dict[str, object]:
    return {
        "row_id": row_id,
        "execution_refs": [ref],
        "test_identifiers": ["tests/test_protocol.py::test_first"],
        "test_locations": ["tests/test_protocol.py"],
        "workflow_path_claim": "The claimed workflow path ran.",
        "outcome_assertions": ["The test passed."],
        "forbidden_effect_assertions": ["No evidence was invented."],
    }


def _two_row_matrix_926():
    return parse_risk_test_matrix({**_matrix(), "rows": [_row("row-first"), _row("row-second")]})


def _parse_and_derive_926(claims, *, row_ids, matrix=None):
    matrix = matrix or _two_row_matrix_926()
    catalog = [
        _derived_observation(execution_ref="turn:observation-1", receipt_id="receipt-1"),
        _derived_observation(execution_ref="turn:observation-2", receipt_id="receipt-2"),
    ]
    parsed = validate_structured_coder_followup(
        _followup_with_claims_920(claims),
        delivered_risk_test_matrix_row_ids=row_ids,
        execution_catalog=catalog,
    )
    assert parsed is not None
    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=parsed.risk_test_matrix_claims,
        observations=tuple(catalog),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )
    return parsed, result


def _statuses(result) -> dict[str, str]:
    return {row.row_id: row.status for row in result.evidence.rows}


def test_unapproved_row_claim_drops_with_record_and_keeps_complete_evidence_926() -> None:
    """Row claim-unknown-row: an unapproved ID emits no canonical row."""
    parsed, result = _parse_and_derive_926(
        [_claim_926("row-first"), _claim_926("row-unknown", "turn:observation-2")],
        row_ids=("row-first", "row-second"),
    )

    claims = parsed.risk_test_matrix_claims
    assert [claim.row_id for claim in claims.claims] == ["row-first"]
    assert [record.element_path for record in claims.degradations] == [
        "coder_followup.risk_test_matrix_claims[1].row_id"
    ]
    assert claims.degradations[0].outcome == "claim-dropped"
    # Every approved enforceable row exactly once; no row for the unapproved ID.
    assert [row.row_id for row in result.evidence.rows] == ["row-first", "row-second"]
    assert _statuses(result) == {"row-first": "verified", "row-second": "missing"}
    codes = [(item.row_id, item.code) for item in result.diagnostics]
    assert ("row-unknown", "unapproved-row-claim") in codes
    # The unapproved record keeps its historical diagnostic only, not a second one.
    assert not [code for _row_id, code in codes if code == "degraded-row-claim"]


def test_duplicate_row_claim_drops_every_copy_926() -> None:
    """Row claim-duplicate-row: no arbitrary copy becomes the row's coverage."""
    parsed, result = _parse_and_derive_926(
        [
            _claim_926("row-first"),
            _claim_926("row-second", "turn:observation-2"),
            _claim_926("row-first", "turn:observation-2"),
        ],
        row_ids=("row-first", "row-second"),
    )

    claims = parsed.risk_test_matrix_claims
    assert [claim.row_id for claim in claims.claims] == ["row-second"]
    assert [record.element_path for record in claims.degradations] == [
        "coder_followup.risk_test_matrix_claims[0].row_id",
        "coder_followup.risk_test_matrix_claims[2].row_id",
    ]
    assert all("more than once" in record.rule for record in claims.degradations)
    assert _statuses(result) == {"row-first": "missing", "row-second": "verified"}
    degraded = [item for item in result.diagnostics if item.code == "degraded-row-claim"]
    assert [item.row_id for item in degraded] == [
        "coder_followup.risk_test_matrix_claims[0].row_id",
        "coder_followup.risk_test_matrix_claims[2].row_id",
    ]
    assert "row-first" in degraded[0].message
    assert ("row-first", "missing-claim") in [(i.row_id, i.code) for i in result.diagnostics]


@pytest.mark.parametrize(
    "bad_row_id",
    ["finding-3", "hr-2", "item-1", "bad row id", "x" * 300, "`row-first`\nline two"],
)
def test_malformed_row_id_claim_degrades_with_sanitized_preview_926(bad_row_id) -> None:
    """Row claim-invalid-row-id: sanitized, bounded, never admitted."""
    parsed, result = _parse_and_derive_926(
        [_claim_926(bad_row_id, "turn:observation-2"), _claim_926("row-first")],
        row_ids=("row-first", "row-second"),
    )

    claims = parsed.risk_test_matrix_claims
    assert [claim.row_id for claim in claims.claims] == ["row-first"]
    [record] = claims.degradations
    assert "\n" not in record.observed_preview
    assert "`" not in record.observed_preview
    assert len(record.observed_preview) <= 121
    assert [row.row_id for row in result.evidence.rows] == ["row-first", "row-second"]
    assert _statuses(result) == {"row-first": "verified", "row-second": "missing"}
    [degraded] = [item for item in result.diagnostics if item.code == "degraded-row-claim"]
    # Keyed by element path, so a namespace-like value never becomes a row ID.
    assert degraded.row_id == "coder_followup.risk_test_matrix_claims[0].row_id"
    assert "\n" not in degraded.message


@pytest.mark.parametrize("row_id", ["ABSENT", 7, 1.5, None, True, ["row-first"], {"row": "row-first"}])
def test_absent_or_mistyped_row_id_claim_degrades_at_its_index_926(row_id) -> None:
    """Row claim-rowid-absent-or-mistyped: dropped at its index, type name only."""
    bad = _claim_926(row_id, "turn:observation-2")
    if row_id == "ABSENT":
        bad.pop("row_id")
    parsed, result = _parse_and_derive_926(
        [_claim_926("row-first"), bad, _claim_926("row-second", "turn:observation-2")],
        row_ids=("row-first", "row-second"),
    )

    claims = parsed.risk_test_matrix_claims
    assert [claim.row_id for claim in claims.claims] == ["row-first", "row-second"]
    [record] = claims.degradations
    assert record.element_path == "coder_followup.risk_test_matrix_claims[1].row_id"
    if row_id == "ABSENT":
        assert record.rule == "row_id key is absent"
    else:
        assert record.rule == "row_id is not a string"
        assert record.observed_preview.startswith("type ")
        # No rendering of the value itself.
        assert "row-first" not in record.observed_preview
    assert _statuses(result) == {"row-first": "verified", "row-second": "verified"}
    assert [row.row_id for row in result.evidence.rows] == ["row-first", "row-second"]


def test_all_claims_degraded_followup_survives_with_no_coverage_926() -> None:
    bad_absent = _claim_926()
    bad_absent.pop("row_id")
    parsed, result = _parse_and_derive_926(
        [
            bad_absent,
            _claim_926(5),
            _claim_926("finding-9"),
            _claim_926("row-other"),
            _claim_926("row-first"),
            _claim_926("row-first"),
        ],
        row_ids=("row-first", "row-second"),
    )

    assert parsed.risk_test_matrix_claims.claims == ()
    assert len(parsed.risk_test_matrix_claims.degradations) == 6
    assert _statuses(result) == {"row-first": "missing", "row-second": "missing"}


@pytest.mark.parametrize("context", ["zero-owned-stage", "not-applicable-matrix"])
def test_authoritative_empty_row_set_admits_no_claim_926(context) -> None:
    """Row claim-empty-approved-rowset: [] is authoritative, None is unscoped."""
    if context == "zero-owned-stage":
        _matrix_payload, approved = _staged_context_920()
        row_ids = scope_approved_plan_matrix(
            approved,
            execution_owner="stage-empty",
            valid_stage_ids=("stage-first", "stage-later", "stage-empty"),
        ).risk_test_matrix_expected_row_ids
    else:
        na = parse_risk_test_matrix(_not_applicable())
        identity = risk_test_matrix_identity(na)
        row_ids = make_approved_plan_context(
            render_risk_test_matrix_section(na),
            expected_hash=None,
            risk_test_matrix_contract_version=1,
            risk_test_matrix_payload=na.to_payload(),
            risk_test_matrix_changes_payload=(),
            risk_test_matrix_identity=identity,
            risk_test_matrix_boundary_digest=identity,
        ).risk_test_matrix_expected_row_ids
    assert tuple(row_ids) == ()
    catalog = [_derived_observation(execution_ref="turn:observation-1", receipt_id="receipt-1")]
    claims = [_claim_926("row-first"), _claim_926("row-later")]

    scoped = validate_structured_coder_followup(
        _followup_with_claims_920(claims),
        delivered_risk_test_matrix_row_ids=row_ids,
        execution_catalog=catalog,
    )
    assert scoped.risk_test_matrix_claims.claims == ()
    assert [record.element_path for record in scoped.risk_test_matrix_claims.degradations] == [
        "coder_followup.risk_test_matrix_claims[0].row_id",
        "coder_followup.risk_test_matrix_claims[1].row_id",
    ]

    unscoped = validate_structured_coder_followup(
        _followup_with_claims_920(claims),
        delivered_risk_test_matrix_row_ids=None,
        execution_catalog=catalog,
    )
    assert [claim.row_id for claim in unscoped.risk_test_matrix_claims.claims] == [
        "row-first", "row-later",
    ]
    assert unscoped.risk_test_matrix_claims.degradations == ()


def test_degradation_is_never_stronger_than_the_undegraded_claim_set_926() -> None:
    """A degraded claim set never reports more verified rows than the clean one."""
    rank = {"verified": 2}
    _clean_parsed, clean = _parse_and_derive_926(
        [_claim_926("row-first"), _claim_926("row-second", "turn:observation-2")],
        row_ids=("row-first", "row-second"),
    )
    for degraded_claims in (
        [_claim_926("row-first"), _claim_926(3, "turn:observation-2")],
        [_claim_926("row-first"), _claim_926("finding-1", "turn:observation-2")],
        [_claim_926("row-first"), _claim_926("row-first"), _claim_926("row-second", "turn:observation-2")],
    ):
        _parsed, degraded = _parse_and_derive_926(degraded_claims, row_ids=("row-first", "row-second"))
        for row_id, status in _statuses(degraded).items():
            assert rank.get(status, 0) <= rank.get(_statuses(clean)[row_id], 0)
        assert len(degraded.diagnostics) >= len(clean.diagnostics)


def test_correction_keeps_claim_degradation_records_926() -> None:
    catalog = [_derived_observation(execution_ref="turn:observation-1", receipt_id="receipt-1")]
    original = validate_structured_coder_followup(
        _followup_with_claims_920([_claim_926(5)]),
        delivered_risk_test_matrix_row_ids=("row-ordinary",),
        execution_catalog=catalog,
    )
    assert len(original.risk_test_matrix_claims.degradations) == 1

    corrected = response_validation._parse_fresh_correction_claims(
        _followup_with_claims_920([_claim_926("row-ordinary")]),
        original,
        row_ids=("row-ordinary",),
        execution_catalog=catalog,
    )

    assert corrected.risk_test_matrix_claims.degradations == original.risk_test_matrix_claims.degradations
    assert "degraded-row-claim" in response_validation._NON_ACTIONABLE_RISK_DIAGNOSTICS


def test_degraded_row_claim_is_rendered_as_a_dropped_claim_926() -> None:
    from coding_review_agent_loop.comment_rendering import _render_risk_test_matrix_evidence

    _parsed, result = _parse_and_derive_926(
        [_claim_926("row-first"), _claim_926("finding-4", "turn:observation-2")],
        row_ids=("row-first", "row-second"),
    )

    rendered = _render_risk_test_matrix_evidence(result.evidence, diagnostics=result.diagnostics)
    dropped = [line for line in rendered.splitlines() if line.startswith("- Dropped claim:")]
    assert len(dropped) == 1
    assert "coder_followup.risk_test_matrix_claims[1].row_id" in dropped[0]
    assert "not a valid matrix-specific identifier" in dropped[0]


def test_repeated_unapproved_row_claims_each_keep_a_durable_diagnostic_926() -> None:
    """Every dropped unapproved claim reaches round metadata and the render."""
    from coding_review_agent_loop.comment_rendering import _render_risk_test_matrix_evidence

    parsed, result = _parse_and_derive_926(
        [
            _claim_926("row-sibling"),
            _claim_926("row-first"),
            _claim_926("row-sibling", "turn:observation-2"),
        ],
        row_ids=("row-first", "row-second"),
    )

    assert parsed.risk_test_matrix_claims.dropped_row_ids == ("row-sibling",)
    dropped = [item for item in result.diagnostics if item.code == "unapproved-row-claim"]
    assert [item.row_id for item in dropped] == ["row-sibling", "row-sibling"]
    assert "coder_followup.risk_test_matrix_claims[0].row_id" in dropped[0].message
    assert "coder_followup.risk_test_matrix_claims[2].row_id" in dropped[1].message
    assert all("outside the approved enforceable set" in item.message for item in dropped)
    assert all("claim-dropped" in item.message for item in dropped)

    metadata = PostedRoundMetadata(
        flow="pr",
        role="coder",
        agent="Claude",
        round_number=1,
        subject="subject",
        risk_test_matrix_diagnostics=tuple(item.to_payload() for item in result.diagnostics),
    )
    decoded = _decode_round_metadata(_encode_round_metadata(metadata))
    restored = [item for item in decoded.risk_test_matrix_diagnostics if item["code"] == "unapproved-row-claim"]
    assert [item["message"] for item in restored] == [item.message for item in dropped]

    rendered = _render_risk_test_matrix_evidence(result.evidence, diagnostics=result.diagnostics)
    lines = [line for line in rendered.splitlines() if line.startswith("- Dropped claim:")]
    assert len(lines) == 2
    assert "risk_test_matrix_claims[0].row_id" in lines[0]
    assert "risk_test_matrix_claims[2].row_id" in lines[1]


def test_unapproved_row_ids_sharing_a_preview_keep_exact_attribution_926() -> None:
    """Two distinct unapproved IDs with one bounded preview stay distinct."""
    from coding_review_agent_loop.comment_rendering import _render_risk_test_matrix_evidence

    first_id = "a" * 120 + "x"
    second_id = "a" * 120 + "y"
    parsed, result = _parse_and_derive_926(
        [_claim_926(first_id), _claim_926(second_id, "turn:observation-2")],
        row_ids=("row-first", "row-second"),
    )

    records = parsed.risk_test_matrix_claims.degradations
    assert records[0].observed_preview == records[1].observed_preview
    dropped = [item for item in result.diagnostics if item.code == "unapproved-row-claim"]
    assert [item.row_id for item in dropped] == [first_id, second_id]
    assert "coder_followup.risk_test_matrix_claims[0].row_id" in dropped[0].message
    assert "coder_followup.risk_test_matrix_claims[1].row_id" in dropped[1].message

    metadata = PostedRoundMetadata(
        flow="pr",
        role="coder",
        agent="Claude",
        round_number=1,
        subject="subject",
        risk_test_matrix_diagnostics=tuple(item.to_payload() for item in result.diagnostics),
    )
    decoded = _decode_round_metadata(_encode_round_metadata(metadata))
    restored = [item for item in decoded.risk_test_matrix_diagnostics if item["code"] == "unapproved-row-claim"]
    assert [item["row_id"] for item in restored] == [first_id, second_id]

    rendered = _render_risk_test_matrix_evidence(result.evidence, diagnostics=result.diagnostics)
    lines = [line for line in rendered.splitlines() if line.startswith("- Dropped claim:")]
    assert len(lines) == 2


def test_correction_keeps_distinct_drops_at_the_same_index_926() -> None:
    """A correction drop that looks like the original's keeps its own ID and position."""
    from coding_review_agent_loop.comment_rendering import _render_risk_test_matrix_evidence

    first_id = "a" * 120 + "x"
    second_id = "a" * 120 + "y"
    catalog = [_derived_observation(execution_ref="turn:observation-1", receipt_id="receipt-1")]
    original = validate_structured_coder_followup(
        _followup_with_claims_920([_claim_926(first_id)]),
        delivered_risk_test_matrix_row_ids=("row-ordinary",),
        execution_catalog=catalog,
    )
    corrected = response_validation._parse_fresh_correction_claims(
        _followup_with_claims_920([_claim_926(second_id)]),
        original,
        row_ids=("row-ordinary",),
        execution_catalog=catalog,
    )
    claims = corrected.risk_test_matrix_claims
    assert len(claims.degradations) == 2

    matrix = parse_risk_test_matrix(_matrix())
    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claims,
        observations=tuple(catalog),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )
    dropped = [item for item in result.diagnostics if item.code == "unapproved-row-claim"]
    assert [item.row_id for item in dropped] == [first_id, second_id]
    assert "`coder_followup.risk_test_matrix_claims[0].row_id`" in dropped[0].message
    assert "correction.coder_followup.risk_test_matrix_claims[0].row_id" in dropped[1].message

    metadata = PostedRoundMetadata(
        flow="pr",
        role="coder",
        agent="Claude",
        round_number=1,
        subject="subject",
        risk_test_matrix_diagnostics=tuple(item.to_payload() for item in result.diagnostics),
    )
    decoded = _decode_round_metadata(_encode_round_metadata(metadata))
    restored = [item for item in decoded.risk_test_matrix_diagnostics if item["code"] == "unapproved-row-claim"]
    assert [(item["row_id"], item["message"]) for item in restored] == [
        (item.row_id, item.message) for item in dropped
    ]

    rendered = _render_risk_test_matrix_evidence(result.evidence, diagnostics=result.diagnostics)
    lines = [line for line in rendered.splitlines() if line.startswith("- Dropped claim:")]
    assert len(lines) == 2
    assert "correction." in lines[1] and "correction." not in lines[0]


@pytest.mark.parametrize(
    "bad_row_id",
    [
        "finding-3", "hr-2", "item-1", "blocker_5", "review.2", "HR-0abc", "x-finding-7", "Item9",
        "Finding-3", "BLOCKER-2", "hr-hr-2", "x HR-Hr-3",
    ],
)
def test_malformed_identifier_like_row_id_is_neutralized_in_public_output_926(bad_row_id) -> None:
    """A malformed row ID cannot surface as an intact finding- or requirement-style token."""
    import re
    from coding_review_agent_loop.comment_rendering import _render_risk_test_matrix_evidence

    reserved = re.compile(r"(item|finding|review|blocker)[-_.]?\d|hr-", re.I)
    parsed, result = _parse_and_derive_926(
        [_claim_926(bad_row_id, "turn:observation-2"), _claim_926("row-first")],
        row_ids=("row-first", "row-second"),
    )

    [record] = parsed.risk_test_matrix_claims.degradations
    assert not reserved.search(record.observed_preview)
    assert "·" in record.observed_preview
    # Case variants such as ``Item9`` are reserved too (#1016), so every one
    # takes the malformed-row path rather than the unapproved-row path.
    assert record.rule == "row_id is not a valid matrix-specific identifier"
    assert not [item for item in result.diagnostics if item.code == "unapproved-row-claim"]
    [dropped] = [item for item in result.diagnostics if item.code == "degraded-row-claim"]
    assert not reserved.search(dropped.message)

    metadata = PostedRoundMetadata(
        flow="pr",
        role="coder",
        agent="Claude",
        round_number=1,
        subject="subject",
        risk_test_matrix_diagnostics=tuple(item.to_payload() for item in result.diagnostics),
    )
    decoded = _decode_round_metadata(_encode_round_metadata(metadata))
    assert not any(reserved.search(item["message"]) for item in decoded.risk_test_matrix_diagnostics)

    rendered = _render_risk_test_matrix_evidence(result.evidence, diagnostics=result.diagnostics)
    [line] = [line for line in rendered.splitlines() if line.startswith("- Dropped claim:")]
    assert "·" in line
    assert not reserved.search(rendered)


@pytest.mark.parametrize("row_id", ["Finding-3", "FINDING-3", "HR-2", "Item-1", "Blocker-2", "Review-7"])
def test_strict_matrix_parsing_refuses_reserved_case_variants_1016(row_id) -> None:
    """Row namespace-boundaries: capitalization no longer bypasses strict matrix parsing."""
    with pytest.raises(AgentLoopError, match="may not resemble a reviewer finding ID"):
        parse_risk_test_matrix({**_matrix(), "rows": [_row(row_id)]})


@pytest.mark.parametrize("row_id", ["subitem-3", "planreview-2", "lineitem-9", "chr-1", "thr-ee", "Row-Mixed"])
def test_strict_matrix_parsing_keeps_embedded_substring_ids_1016(row_id) -> None:
    matrix = parse_risk_test_matrix({**_matrix(), "rows": [_row(row_id)]})
    assert [row.row_id for row in matrix.rows] == [row_id]


@pytest.mark.parametrize("row_id", ["subitem-3", "planreview-2", "lineitem-9", "chr-1", "thr-ee"])
def test_unapproved_embedded_substring_row_id_keeps_exact_attribution_1016(row_id) -> None:
    """Row diagnostic-attribution: the dropped-claim line names the real row ID."""
    from coding_review_agent_loop.comment_rendering import _render_risk_test_matrix_evidence

    parsed, result = _parse_and_derive_926(
        [_claim_926("row-first"), _claim_926(row_id, "turn:observation-2")],
        row_ids=("row-first", "row-second"),
    )

    [record] = parsed.risk_test_matrix_claims.degradations
    assert record.rule == "row_id is outside the approved enforceable set"
    assert record.observed_preview == row_id
    assert [row.row_id for row in result.evidence.rows] == ["row-first", "row-second"]
    assert _statuses(result) == {"row-first": "verified", "row-second": "missing"}
    [dropped] = [item for item in result.diagnostics if item.code == "unapproved-row-claim"]
    assert dropped.row_id == row_id
    assert f"`{row_id}`" in dropped.message
    assert "·" not in dropped.message

    metadata = PostedRoundMetadata(
        flow="pr",
        role="coder",
        agent="Claude",
        round_number=1,
        subject="subject",
        risk_test_matrix_diagnostics=tuple(item.to_payload() for item in result.diagnostics),
    )
    decoded = _decode_round_metadata(_encode_round_metadata(metadata))
    [restored] = [item for item in decoded.risk_test_matrix_diagnostics if item["code"] == "unapproved-row-claim"]
    assert (restored["row_id"], restored["message"]) == (row_id, dropped.message)

    rendered = _render_risk_test_matrix_evidence(result.evidence, diagnostics=result.diagnostics)
    [line] = [line for line in rendered.splitlines() if line.startswith("- Dropped claim:")]
    assert row_id in line
    assert "·" not in line


# ---------------------------------------------------------------------------
# #927: claim-scope conversions, the fatal set that stays, and monotonicity.
# ---------------------------------------------------------------------------

from coding_review_agent_loop.errors import NonRepairableEvidenceRejection  # noqa: E402
from coding_review_agent_loop.protocol_risk import (
    DROPPED_VALUE_MAX_BYTES,
    _parse_semantic_risk_coverage_claims,
)

_CATALOG_927 = (
    _derived_observation(execution_ref="invocation:observation-1", receipt_id="receipt-1"),
    _derived_observation(execution_ref="invocation:observation-2", receipt_id="receipt-2"),
)
_FAILING_927 = _derived_observation(
    execution_ref="invocation:observation-9", receipt_id="receipt-9", outcome="failed"
)


def _matrix_927():
    return parse_risk_test_matrix({**_matrix(), "rows": [_row("row-a"), _row("row-b")]})


def _claim_927(row_id="row-a", refs=("invocation:observation-1",)):
    return {
        "row_id": row_id,
        "execution_refs": list(refs),
        "test_identifiers": [f"tests/test_x.py::test_{row_id}"],
        "test_locations": ["tests/test_x.py"],
        "workflow_path_claim": "The workflow path ran.",
        "outcome_assertions": ["The test passed."],
        "forbidden_effect_assertions": ["Nothing was invented."],
    }


def _parse_927(claims, *, catalog=_CATALOG_927, row_ids=("row-a", "row-b")):
    return _parse_semantic_risk_coverage_claims(
        claims,
        context="coder_followup.risk_test_matrix_claims",
        expected_row_ids=None if row_ids is None else list(row_ids),
        execution_catalog=catalog,
    )


def _derive_927(parsed):
    return derive_risk_test_matrix_evidence(
        matrix=_matrix_927(),
        claims=parsed,
        observations=_CATALOG_927,
        execution_catalog=_CATALOG_927,
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(_matrix_927()),
    )


def _row_view(result):
    return [
        (row.row_id, row.status, tuple(item.receipt_id for item in row.evidence_citations))
        for row in result.evidence.rows
    ]


def _assert_monotone_drop(defective, *, catalog=_CATALOG_927):
    """The degraded payload derives exactly what the payload without the claim derives."""
    valid = _claim_927("row-a")
    degraded = _parse_927([valid, defective], catalog=catalog)
    removed = _parse_927([valid], catalog=catalog)
    assert degraded.claims == removed.claims
    [record] = degraded.degradations
    assert record.outcome == "claim-dropped"
    assert record.element_path.startswith("coder_followup.risk_test_matrix_claims[1]")
    with_drop = _derive_927(degraded)
    without = _derive_927(removed)
    assert _row_view(with_drop) == _row_view(without)
    assert _row_view(with_drop) == [("row-a", "verified", ("receipt-1",)), ("row-b", "missing", ())]
    extra = [item for item in with_drop.diagnostics if item not in without.diagnostics]
    assert [(item.row_id, item.code) for item in extra] == [
        (record.element_path, "degraded-row-claim")
    ]
    return record


@pytest.mark.parametrize("refs", [[], None])
def test_claim_with_no_selectors_is_dropped_not_fatal_927(refs):
    """#855/#927: an empty or absent execution_refs drops only that claim."""
    defective = _claim_927("row-b")
    if refs is None:
        defective.pop("execution_refs")
    else:
        defective["execution_refs"] = refs
    record = _assert_monotone_drop(defective)
    assert record.element_path == "coder_followup.risk_test_matrix_claims[1].execution_refs"
    assert record.rule in {"execution_refs contains no selector", "execution_refs key is absent"}


@pytest.mark.parametrize(
    ("mutate", "rule"),
    [
        (lambda c: c.update(execution_refs=["invocation:observation-2", "invocation:observation-2"]), "more than once"),
        (lambda c: c.update(execution_refs=[3]), "non-blank strings"),
        (lambda c: c.update(execution_refs="invocation:observation-2"), "non-blank strings"),
        (lambda c: c.update(notes="free text"), "unknown keys"),
        (lambda c: c.update(citations=[]), "unknown keys"),
        (lambda c: c.update(Status="verified"), "unknown keys"),
        (lambda c: c.update(workflow_path_claim=7), "ill-typed"),
        (lambda c: c.update(workflow_path_claim=True), "ill-typed"),
        (lambda c: c.update(workflow_path_claim=["path"]), "ill-typed"),
        (lambda c: c.update(workflow_path_claim={"path": 1}), "ill-typed"),
        (lambda c: c.update(test_locations="tests/test_x.py"), "ill-typed"),
        (lambda c: c.update(outcome_assertions=["dup", "dup"]), "duplicated"),
        (lambda c: c.update(test_identifiers=["x" * 2_000]), "exceeds the field bound"),
        (lambda c: c.update(workflow_path_claim="x" * 2_000), "exceeds the field bound"),
        (lambda c: c.update(caveats=[None]), "ill-typed"),
    ],
)
def test_claim_format_defect_drops_only_that_claim_927(mutate, rule):
    defective = _claim_927("row-b", refs=("invocation:observation-2",))
    mutate(defective)
    record = _assert_monotone_drop(defective)
    assert rule in record.rule


def test_non_object_claim_records_only_its_type_927():
    record = _assert_monotone_drop("row-b")
    assert record.element_path == "coder_followup.risk_test_matrix_claims[1]"
    assert record.rule == "claim is not a JSON object"
    assert record.observed_preview == "type string"


@pytest.mark.parametrize(("value", "label"), [(None, "null"), ({"row_id": "row-a"}, "object"), ("row-a", "string")])
def test_non_array_claims_field_yields_no_claims_and_one_record_927(value, label):
    parsed = _parse_927(value)
    assert parsed.claims == ()
    [record] = parsed.degradations
    assert record.element_path == "coder_followup.risk_test_matrix_claims"
    assert record.observed_preview == f"type {label}"
    assert [status for _row_id, status, _c in _row_view(_derive_927(parsed))] == ["missing", "missing"]


def test_non_array_claims_field_with_colliding_catalog_still_rejects_927():
    collision = (*_CATALOG_927, _CATALOG_927[0])
    with pytest.raises(NonRepairableEvidenceRejection, match="colliding execution_ref"):
        _parse_927({"not": "an array"}, catalog=collision)


def test_absent_row_id_and_empty_refs_yield_one_row_id_record_927():
    defective = _claim_927("row-b")
    defective.pop("row_id")
    defective["execution_refs"] = []
    record = _assert_monotone_drop(defective)
    assert record.rule == "row_id key is absent"


def test_empty_approved_set_keeps_the_unapproved_pairing_over_empty_refs_927():
    parsed = _parse_927([{**_claim_927("row-a"), "execution_refs": []}], row_ids=())
    [record] = parsed.degradations
    assert record.rule == "row_id is outside the approved enforceable set"
    assert parsed.dropped_row_ids == ("row-a",)
    assert parsed.unapproved_claim_row_ids == ((record, "row-a"),)


def test_admissible_plus_out_of_catalog_ref_keeps_the_claim_927():
    parsed = _parse_927([_claim_927("row-a", refs=("invocation:observation-1", "invocation:elsewhere"))])
    [claim] = parsed.claims
    assert claim.execution_refs == ("invocation:observation-1",)
    assert claim.dropped_execution_refs == ("invocation:elsewhere",)
    assert parsed.degradations == ()


def test_no_catalog_oversize_selector_drops_the_claim_and_hard_cap_rejects_927():
    dropped = _parse_927([_claim_927("row-a", refs=("x" * 2_000,))], catalog=None)
    assert dropped.claims == ()
    [record] = dropped.degradations
    assert record.rule == "selector exceeds the field bound without a catalog"
    assert record.element_path.endswith("[0].execution_refs")
    assert record.observed_preview == "2000 bytes"
    with_row_defect = _parse_927([_claim_927("finding-3", refs=("x" * 2_000,))], catalog=None)
    [row_record] = with_row_defect.degradations
    assert row_record.rule == "row_id is not a valid matrix-specific identifier"
    with pytest.raises(AgentLoopError, match="16384-byte bound"):
        _parse_927([_claim_927("row-a", refs=("x" * 20_000,))], catalog=None)


def test_degraded_claim_citing_a_failing_selector_still_rejects_927():
    catalog = (*_CATALOG_927, _FAILING_927)
    claim = {**_claim_927("finding-3", refs=("invocation:observation-9",)), "notes": "degradable"}
    with pytest.raises(NonRepairableEvidenceRejection, match="not an admissible passing observation"):
        _parse_927([_claim_927("row-a"), claim], catalog=catalog)


@pytest.mark.parametrize(
    "key",
    [
        "status", "evidence_citations", "receipt_id", "command", "claim",
        # Agent-supplied operator-signed provenance is rejected (#1325).
        "evidence_source", "signed_evidence_reference",
    ],
)
def test_reserved_authority_key_rejects_while_ordinary_unknown_keys_degrade_927(key):
    with pytest.raises(AgentLoopError, match="orchestrator-owned authority"):
        _parse_927([_claim_927("row-a"), {**_claim_927("row-b"), key: "forged"}])
    for ordinary in ("citations", "notes", key.capitalize()):
        parsed = _parse_927([{**_claim_927("row-b"), ordinary: "x"}])
        [record] = parsed.degradations
        assert record.rule == "claim carries unknown keys"


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c.update(workflow_path_claim="x" * 16_385), "16384-byte bound"),
        (lambda c: c.update(test_identifiers=["x" * 16_385]), "16384-byte bound"),
        (lambda c: c.update(execution_refs=[f"r{i}" for i in range(8)] + [" r0" + " " * 9_000] * 2), "bound"),
        (lambda c: c.update(execution_refs=[f"r{i}" for i in range(8)] + [f"x{i}" + " " * 9_000 for i in range(2)]), "bound"),
        (lambda c: c.update(caveats=[f"c{i}" for i in range(17)]), "16-item bound"),
    ],
)
def test_hard_bound_claim_defects_still_reject_even_when_degraded_927(mutate, match):
    claim = _claim_927("finding-3")
    claim["notes"] = "also degradable"
    mutate(claim)
    with pytest.raises(AgentLoopError, match=match):
        _parse_927([claim])


def test_every_claim_degraded_keeps_the_envelope_927():
    parsed = _parse_927([7, {"row_id": "row-a"}, {**_claim_927("row-b"), "notes": 1}])
    assert parsed.claims == ()
    assert len(parsed.degradations) == 3
    assert [status for _r, status, _c in _row_view(_derive_927(parsed))] == ["missing", "missing"]


def test_dropped_value_bound_edge_and_over_bound_values_reject_927():
    at_bound = "x" * (DROPPED_VALUE_MAX_BYTES - 2)  # compact JSON adds two quotes
    assert len(json.dumps(at_bound)) == DROPPED_VALUE_MAX_BYTES
    parsed = _parse_927([at_bound])
    assert [record.rule for record in parsed.degradations] == ["claim is not a JSON object"]
    with pytest.raises(AgentLoopError, match="bound for a dropped value"):
        _parse_927([at_bound + "x"])
    with pytest.raises(AgentLoopError, match="bound for a dropped value"):
        _parse_927({"blob": "x" * DROPPED_VALUE_MAX_BYTES})
    oversized_unknown = {**_claim_927("row-b"), "notes": "y" * DROPPED_VALUE_MAX_BYTES}
    with pytest.raises(AgentLoopError, match="bound for a dropped value"):
        _parse_927([_claim_927("row-a"), oversized_unknown])


def test_canonical_evidence_citations_stay_strict_927():
    matrix = parse_risk_test_matrix(_matrix())
    identity = risk_test_matrix_identity(matrix)
    valid = {"command": "python -m pytest tests/test_x.py -q", "receipt_id": "receipt-1", "claim": "current-result"}

    def evidence(citations):
        return {
            "matrix_identity": identity,
            "rows": [{
                "row_id": "row-ordinary",
                "status": "timed-out",
                "test_identifiers": ["test_x"],
                "test_locations": ["tests/test_x.py:1"],
                "workflow_path_claim": "Reached the branch.",
                "outcome_assertions": ["Timed out."],
                "forbidden_effect_assertions": ["No merge."],
                "evidence_citations": citations,
                "caveats": [],
            }],
        }

    assert parse_risk_test_matrix_evidence(evidence([valid]), matrix=matrix).rows[0].evidence_citations
    with pytest.raises(AgentLoopError, match=r"evidence_citations\[1\]"):
        parse_risk_test_matrix_evidence(evidence([valid, {"command": "x"}]), matrix=matrix)
    with pytest.raises(AgentLoopError, match="must be a JSON array"):
        parse_risk_test_matrix_evidence(evidence(valid), matrix=matrix)


@pytest.mark.parametrize("catalog", [_CATALOG_927, None], ids=["catalog", "no-catalog"])
@pytest.mark.parametrize(
    "mutate",
    [
        lambda c: c.update(execution_refs=["invocation:observation-1" + " " * 20_000]),
        lambda c: c.update(execution_refs=["invocation:observation-1", " " * 20_000]),
        lambda c: c.update(workflow_path_claim="The workflow path ran." + " " * 20_000),
        lambda c: c.update(test_identifiers=[" " * 20_000 + "tests/test_x.py::test_row-a"]),
        lambda c: c.update(caveats=["caveat" + "\n" * 20_000]),
        lambda c: c.update(row_id="row-a" + " " * 20_000),
    ],
    ids=["padded-ref", "blank-ref", "padded-workflow", "padded-fact", "padded-caveat", "padded-row-id"],
)
def test_whitespace_padding_never_bypasses_the_hard_cap_927(mutate, catalog):
    """The 16,384-byte cap is measured on the raw value, before trimming."""
    claim = _claim_927("row-a")
    mutate(claim)
    with pytest.raises(AgentLoopError, match="16384-byte bound"):
        _parse_927([claim], catalog=catalog)


def test_padding_within_the_hard_cap_still_normalizes_927():
    claim = _claim_927("row-a", refs=("invocation:observation-1" + " " * 100,))
    [parsed] = _parse_927([claim]).claims
    assert parsed.execution_refs == ("invocation:observation-1",)


def _large_bounded_claim_927(row_id):
    """A claim within every per-field bound whose compact JSON exceeds the dropped-value bound."""
    claim = _claim_927(row_id)
    claim["outcome_assertions"] = [f"{index:02d}" + "a" * 998 for index in range(12)]
    claim["test_identifiers"] = [f"{index:02d}" + "t" * 798 for index in range(6)]
    assert len(json.dumps(claim, separators=(",", ":"))) > DROPPED_VALUE_MAX_BYTES
    return claim


def test_large_bounded_claim_is_accepted_for_an_approved_row_927():
    [claim] = _parse_927([_large_bounded_claim_927("row-a")]).claims
    assert claim.row_id == "row-a"


@pytest.mark.parametrize(
    ("claims", "row_ids", "rule"),
    [
        (lambda: [_large_bounded_claim_927("row-b")], ("row-a",), "outside the approved enforceable set"),
        (lambda: [_large_bounded_claim_927("row-a"), _large_bounded_claim_927("row-a")], ("row-a",), "more than once"),
        (lambda: [_large_bounded_claim_927("finding-3")], ("row-a",), "not a valid matrix-specific identifier"),
        (lambda: [{k: v for k, v in _large_bounded_claim_927("row-a").items() if k != "row_id"}], ("row-a",), "key is absent"),
    ],
    ids=["unapproved", "duplicate", "malformed", "absent"],
)
def test_row_id_only_drop_of_a_large_bounded_claim_keeps_the_envelope_927(claims, row_ids, rule):
    """#920/#926: a row-ID drop never rejects more strongly than accepting the claim would."""
    parsed = _parse_927(claims(), row_ids=row_ids)
    assert parsed.claims == ()
    assert parsed.degradations
    assert all(rule in record.rule for record in parsed.degradations)


def test_large_claim_with_a_non_row_id_defect_still_hits_the_bound_927():
    claim = {**_large_bounded_claim_927("row-b"), "notes": "x"}
    with pytest.raises(AgentLoopError, match="bound for a dropped value"):
        _parse_927([claim], row_ids=("row-a",))
    mistyped = {**_claim_927("row-a"), "row_id": ["x" * 1_000] * 20}
    with pytest.raises(AgentLoopError, match="bound for a dropped value"):
        _parse_927([mistyped], row_ids=("row-a",))


@pytest.mark.parametrize("duplicate", [False, True], ids=["unapproved", "duplicate"])
def test_row_id_only_drop_still_bounds_a_truncated_fact_tail_927(duplicate):
    """The discarded tail of an over-long fact list is the one unbounded part of a row-ID-only drop."""
    row_id = "row-a" if duplicate else "row-b"
    claim = _claim_927(row_id)
    claim["test_identifiers"] = [f"tests/test_x.py::t{index}" for index in range(3_000)]
    claims = [claim, _claim_927("row-a")] if duplicate else [claim]
    with pytest.raises(AgentLoopError, match="bound for a dropped value"):
        _parse_927(claims, row_ids=("row-a",))
    # A short tail stays within the bound, so the drop keeps the envelope.
    claim["test_identifiers"] = claim["test_identifiers"][:20]
    parsed = _parse_927(claims, row_ids=("row-a",))
    assert parsed.degradations and parsed.claims == ()


# --- #1229: lossless normalization of lone-string list fields ---------------

from coding_review_agent_loop.protocol_risk import (
    normalize_risk_test_matrix_string_lists,
    parse_risk_test_matrix_changes,
)


def _plan_payload_1229() -> dict[str, object]:
    return {
        "risk_test_matrix": _matrix(),
        "risk_test_matrix_changes": [
            {"operation": "add", "row_ids": ["row-ordinary"], "rationale": "New row."}
        ],
    }


_STRING_LIST_SETTERS_1229 = {
    "risk_test_matrix.rows[0].forbidden_side_effects": lambda p, v: p["risk_test_matrix"]["rows"][0].__setitem__("forbidden_side_effects", v),
    "risk_test_matrix.rows[0].related_scope_item_ids": lambda p, v: p["risk_test_matrix"]["rows"][0].__setitem__("related_scope_item_ids", v),
    "risk_test_matrix.important_exclusions": lambda p, v: p["risk_test_matrix"].__setitem__("important_exclusions", v),
    "risk_test_matrix_changes[0].row_ids": lambda p, v: p["risk_test_matrix_changes"][0].__setitem__("row_ids", v),
}


@pytest.mark.parametrize("path", sorted(_STRING_LIST_SETTERS_1229))
def test_matrix_string_list_normalization_wraps_each_field(path):
    payload = _plan_payload_1229()
    value = "row-ordinary" if path.endswith("row_ids") else "A lone string"
    _STRING_LIST_SETTERS_1229[path](payload, value)
    before = json.dumps(payload, sort_keys=True)
    normalized, paths = normalize_risk_test_matrix_string_lists(payload)
    assert paths == (path,)
    assert json.dumps(payload, sort_keys=True) == before
    parse_risk_test_matrix(normalized["risk_test_matrix"])
    parse_risk_test_matrix_changes(normalized["risk_test_matrix_changes"])
    again, again_paths = normalize_risk_test_matrix_string_lists(normalized)
    assert again_paths == () and again == normalized


@pytest.mark.parametrize("bad", ["", "   ", None, 3, True, {}])
@pytest.mark.parametrize("path", sorted(_STRING_LIST_SETTERS_1229))
def test_matrix_string_list_normalization_leaves_invalid_values(path, bad):
    payload = _plan_payload_1229()
    _STRING_LIST_SETTERS_1229[path](payload, bad)
    normalized, paths = normalize_risk_test_matrix_string_lists(payload)
    assert paths == ()
    assert normalized == payload
    with pytest.raises(AgentLoopError):
        parse_risk_test_matrix(normalized["risk_test_matrix"])
        parse_risk_test_matrix_changes(normalized["risk_test_matrix_changes"])


def test_matrix_string_list_normalization_keeps_scalar_fields_and_wrapper_changes():
    payload = _plan_payload_1229()
    payload["risk_test_matrix_changes"] = {"changes": payload["risk_test_matrix_changes"]}
    payload["risk_test_matrix_changes"]["changes"][0]["row_ids"] = "row-ordinary"
    payload["risk_test_matrix"]["rows"][0]["label"] = "label stays a string"
    normalized, paths = normalize_risk_test_matrix_string_lists(payload)
    assert paths == ("risk_test_matrix_changes[0].row_ids",)
    assert normalized["risk_test_matrix"]["rows"][0]["label"] == "label stays a string"


# --- #1290: coverage-map schema (test_level and coverage gaps) -----------------

def _coverage_claim_payload(**extra) -> dict[str, object]:
    return {
        "row_id": "row-a",
        "execution_refs": ["ref-1"],
        "test_identifiers": ["tests/test_x.py::test_a"],
        "test_locations": ["tests/test_x.py"],
        "workflow_path_claim": "path",
        "outcome_assertions": ["outcome"],
        "forbidden_effect_assertions": ["none"],
        "caveats": [],
        **extra,
    }


def _parse_claims_1290(claims: list[object]):
    from coding_review_agent_loop.protocol_risk import (
        _parse_semantic_risk_coverage_claims,
    )

    return _parse_semantic_risk_coverage_claims(
        claims, context="issue_implementation.risk_test_matrix_claims", expected_row_ids=["row-a", "row-b"]
    )


def test_test_level_parses_normalizes_and_degrades_without_dropping_the_claim() -> None:
    parsed = _parse_claims_1290([_coverage_claim_payload(test_level=" Workflow ")])
    assert [c.test_level for c in parsed.claims] == ["workflow"]
    assert parsed.claims[0].to_payload()["test_level"] == "workflow"

    invalid = _parse_claims_1290([_coverage_claim_payload(test_level="e2e")])
    assert len(invalid.claims) == 1
    assert invalid.claims[0].test_level is None
    assert "test_level" not in invalid.claims[0].to_payload()
    assert any("test_level" in caveat for caveat in invalid.claims[0].caveats)

    wrong_type = _parse_claims_1290([_coverage_claim_payload(test_level=3)])
    assert len(wrong_type.claims) == 1 and wrong_type.claims[0].test_level is None


def test_absent_test_level_leaves_payload_unchanged() -> None:
    parsed = _parse_claims_1290([_coverage_claim_payload()])
    assert "test_level" not in parsed.claims[0].to_payload()
    assert parsed.claims[0].test_level is None


def _impl_with_gaps(gaps: object, *, kind: str = "issue_implementation") -> str:
    import json as _json
    from agent_loop_helpers import structured_issue_implementation

    base = _json.loads(structured_issue_implementation().split("\n<!--")[0])
    base["risk_test_matrix_coverage_gaps"] = gaps
    return _json.dumps(base) + "\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude"


def test_coverage_gaps_parse_and_drop_without_rejecting_the_envelope() -> None:
    from coding_review_agent_loop.protocol import validate_structured_issue_implementation

    good = {"row_id": "row-a", "reason": "cannot be driven", "proposed_correction": "use a unit row"}
    parsed = validate_structured_issue_implementation(
        _impl_with_gaps([
            good,
            {"row_id": "row-b", "reason": "", "proposed_correction": "x"},          # blank
            {"row_id": "row-zzz", "reason": "r", "proposed_correction": "c"},       # unknown row
            {"row_id": "row-b", "reason": "r", "proposed_correction": "c", "x": 1},  # extra key
            "not-an-object",
        ]),
        delivered_risk_test_matrix_row_ids=["row-a", "row-b"],
    )
    assert parsed is not None
    gaps = parsed.risk_test_matrix_coverage_gaps
    assert [g.row_id for g in gaps.gaps] == ["row-a"]
    assert len(gaps.degradations) == 4
    assert gaps.to_payload() == [good]


def test_duplicate_gap_rows_are_all_dropped_and_non_array_is_degraded() -> None:
    from coding_review_agent_loop.protocol import validate_structured_issue_implementation

    entry = {"row_id": "row-a", "reason": "r", "proposed_correction": "c"}
    parsed = validate_structured_issue_implementation(
        _impl_with_gaps([entry, dict(entry)]), delivered_risk_test_matrix_row_ids=["row-a"]
    )
    assert parsed.risk_test_matrix_coverage_gaps.gaps == ()
    assert len(parsed.risk_test_matrix_coverage_gaps.degradations) == 2
    not_array = validate_structured_issue_implementation(
        _impl_with_gaps({"row_id": "row-a"}), delivered_risk_test_matrix_row_ids=["row-a"]
    )
    assert not_array.risk_test_matrix_coverage_gaps.gaps == ()
    assert len(not_array.risk_test_matrix_coverage_gaps.degradations) == 1


def test_absent_gaps_field_is_none() -> None:
    from coding_review_agent_loop.protocol import validate_structured_issue_implementation
    from agent_loop_helpers import structured_issue_implementation

    parsed = validate_structured_issue_implementation(structured_issue_implementation())
    assert parsed.risk_test_matrix_coverage_gaps is None


def test_coverage_gaps_parse_on_coder_followup() -> None:
    import json as _json
    from coding_review_agent_loop.protocol import validate_structured_coder_followup

    payload = {
        "schema_version": 1, "kind": "coder_followup", "state": "blocking",
        "summary": "s", "addressed_items": [], "remaining_items": [],
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
        "human_requirement_dispositions": [],
        "architecture_impact": {
            "status": "unchanged", "rationale": "No architectural contract changed.",
            "affected_components": [], "dependencies": [], "execution_data_flows": [],
            "persistence": [], "public_contracts": [], "security_boundaries": [],
            "canonical_document_action": "no-change", "canonical_document_path": None,
            "canonical_document_rationale": "",
        },
        "risk_test_matrix_coverage_gaps": [
            {"row_id": "row-a", "reason": "r", "proposed_correction": "c"},
            {"row_id": "nope", "reason": "r", "proposed_correction": "c"},
        ],
    }
    parsed = validate_structured_coder_followup(
        _json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        delivered_risk_test_matrix_row_ids=["row-a"],
    )
    assert [g.row_id for g in parsed.risk_test_matrix_coverage_gaps.gaps] == ["row-a"]


def test_default_claim_schema_text_and_example_are_unchanged_by_coverage_keys() -> None:
    from coding_review_agent_loop.protocol_risk import (
        semantic_risk_claim_example,
        semantic_risk_claim_schema_text,
    )

    default = semantic_risk_claim_schema_text()
    assert "test_level" not in default
    assert "test_level" not in semantic_risk_claim_example()
    gated = semantic_risk_claim_schema_text(include_coverage_map=True)
    assert "`test_level`" in gated
    assert semantic_risk_claim_example(include_coverage_map=True)["test_level"] == "unit"
    preserved = semantic_risk_claim_schema_text(preserve_optional_keys=True)
    assert "preserve-only" in preserved
    assert preserved.endswith("never add, change, or drop it.")
    assert preserved.startswith(default.rstrip()[:200])


def _derive_with(observations):
    matrix = parse_risk_test_matrix(_matrix())
    claim = SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(
        row_id="row-ordinary",
        execution_refs=("invocation:observation-1",),
        test_identifiers=("test_ordinary",),
        test_locations=("tests/test_protocol.py::test_ordinary",),
        workflow_path_claim="The workflow path ran.",
        outcome_assertions=("The selected test passed.",),
        forbidden_effect_assertions=("No stale head was merged.",),
    ),))
    return derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claim,
        observations=observations,
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )


def test_non_evidence_launch_failure_does_not_block_matrix_evidence() -> None:
    """Issue #1182: a pre-collection launch failure is not an unsuperseded failure."""
    from dataclasses import replace  # noqa: F401 - SimpleNamespace copies below

    passing = _derived_observation(execution_ref="invocation:observation-1", receipt_id="receipt-pass")
    launch = _derived_observation(
        execution_ref="invocation:observation-2", receipt_id="receipt-launch", outcome="launch-failed",
    )
    launch.caveats = ("pre-collection launch failure; not evidence: usage error",)
    result = _derive_with((passing, launch))
    assert not any(d.code == "unsuperseded-journal-failure" for d in result.diagnostics)
    assert result.evidence.rows[0].status == "verified"

    forged = _derived_observation(
        execution_ref="invocation:observation-2", receipt_id="receipt-forged", outcome="failed",
    )
    forged.caveats = ("pre-collection launch failure; not evidence: usage error",)
    forged_result = _derive_with((passing, forged))
    assert any(d.code == "unsuperseded-journal-failure" for d in forged_result.diagnostics)
    assert forged_result.evidence.rows[0].status == "incomplete"


# --- #1300: over-long execution_refs are normalised, not rejected ---------

import logging  # noqa: E402

from coding_review_agent_loop.protocol_risk import (
    SEMANTIC_RISK_CLAIMS_MAX_EXECUTION_REFS,
    semantic_risk_claim_schema_text,
)

_CATALOG_1300 = tuple(
    _derived_observation(execution_ref=f"invocation:observation-{i}", receipt_id=f"receipt-{i}")
    for i in range(11)
)
_REFS_1300 = [c.execution_ref for c in _CATALOG_1300]


def _derive_1300(parsed, observations):
    return derive_risk_test_matrix_evidence(
        matrix=_matrix_927(),
        claims=parsed,
        observations=observations,
        execution_catalog=observations,
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(_matrix_927()),
    )


def test_overlong_refs_are_normalised_with_caveat_and_one_warning_1300(caplog):
    refs = _REFS_1300[:8] + [_REFS_1300[0], _REFS_1300[1], _REFS_1300[8]]
    with caplog.at_level(logging.WARNING, logger="coding_review_agent_loop.protocol"):
        parsed = _parse_927([_claim_927("row-a", refs)], catalog=_CATALOG_1300)
    assert parsed.degradations == ()
    [claim] = parsed.claims
    assert claim.execution_refs == tuple(_REFS_1300[:8])
    # Distinct overflow first, then every removed duplicate occurrence.
    assert claim.overflow_execution_refs == (_REFS_1300[8], _REFS_1300[0], _REFS_1300[1])
    [caveat] = [c for c in claim.caveats if "trimmed" in c]
    assert "1 over-bound selector(s) and 2 duplicate occurrence(s)" in caveat
    for name in (_REFS_1300[8], _REFS_1300[0], _REFS_1300[1]):
        assert f"`{name}`" in caveat
    assert "more)" not in caveat
    assert len(caveat.encode()) <= 1024
    warnings = [r for r in caplog.records if "execution_refs" in r.getMessage()]
    assert len(warnings) == 1
    assert "execution_refs listed 11" in warnings[0].getMessage()


@pytest.mark.parametrize("count", [3, 8])
def test_refs_within_bound_are_unchanged_1300(count, caplog):
    with caplog.at_level(logging.WARNING, logger="coding_review_agent_loop.protocol"):
        parsed = _parse_927([_claim_927("row-a", _REFS_1300[:count])], catalog=_CATALOG_1300)
    [claim] = parsed.claims
    assert claim.execution_refs == tuple(_REFS_1300[:count])
    assert claim.overflow_execution_refs == ()
    assert claim.caveats == ()
    assert not caplog.records


def test_repeated_ref_within_bound_still_drops_claim_1300():
    parsed = _parse_927([_claim_927("row-a", [_REFS_1300[0], _REFS_1300[0]])], catalog=_CATALOG_1300)
    assert parsed.claims == ()
    assert len(parsed.degradations) == 1


def test_overflow_refs_carry_no_authority_but_journal_failure_counts_1300():
    failing = _derived_observation(
        execution_ref="invocation:observation-failed", receipt_id="receipt-failed", outcome="failed"
    )
    # All passing: verified from the kept refs only, no citation for dropped.
    parsed = _parse_927([_claim_927("row-a", _REFS_1300)], catalog=_CATALOG_1300)
    [claim] = parsed.claims
    assert claim.execution_refs == tuple(_REFS_1300[:8])
    result = _derive_1300(parsed, _CATALOG_1300)
    [row] = [r for r in result.evidence.rows if r.row_id == "row-a"]
    assert row.status == "verified"
    assert {c.receipt_id for c in row.evidence_citations} <= {f"receipt-{i}" for i in range(8)}

    # A failing handle only past the bound: no parse rejection, row incomplete.
    catalog = (*_CATALOG_1300[:10], failing)
    refs = [c.execution_ref for c in catalog]
    parsed = _parse_927([_claim_927("row-a", refs)], catalog=catalog)
    result = _derive_1300(parsed, catalog)
    [row] = [r for r in result.evidence.rows if r.row_id == "row-a"]
    assert row.status == "incomplete"
    assert all(c.receipt_id != "receipt-failed" for c in row.evidence_citations)
    assert any(d.code == "unsuperseded-journal-failure" for d in result.diagnostics)

    # Variant 3: same plus a blank item -> dropped claim, no authority rejection.
    parsed = _parse_927([_claim_927("row-a", [*refs, "  "])], catalog=catalog)
    assert parsed.claims == ()
    [record] = parsed.degradations
    assert "execution_refs" in record.element_path

    # A failing handle within the kept 8 still raises.
    with pytest.raises(NonRepairableEvidenceRejection):
        _parse_927([_claim_927("row-a", [failing.execution_ref, *refs[:9]])], catalog=(*catalog,))


@pytest.mark.parametrize("padding_variant", ["duplicates", "distinct"])
@pytest.mark.parametrize("row_id", ["row-a", "unapproved-row", 7])
def test_padded_discarded_tail_rejects_before_degradation_1300(padding_variant, row_id):
    kept = [f"r{i}" for i in range(8)]
    if padding_variant == "duplicates":
        tail = ["r0" + " " * 10_000, "r1" + " " * 10_000]
    else:
        tail = ["x0" + " " * 10_000, "x1" + " " * 10_000]
    claim = _claim_927("row-a", kept + tail)
    claim["row_id"] = row_id
    with pytest.raises(AgentLoopError, match="byte bound"):
        _parse_927([claim], catalog=None)


def test_discarded_tail_just_under_bound_and_oversize_item_1300():
    kept = [f"r{i}" for i in range(8)]
    parsed = _parse_927([_claim_927("row-a", kept + ["x" * 100, "y" * 100])], catalog=None)
    assert len(parsed.claims) == 1
    with pytest.raises(AgentLoopError, match="16384-byte bound"):
        _parse_927([_claim_927("row-a", kept + ["z" * 16_385])], catalog=None)


def test_overflow_caveat_coexists_with_other_bookkeeping_1300():
    # The unknown ref sits among the first 8 distinct refs, so it is kept for
    # the catalog lookup and lands in ``dropped_execution_refs``.
    claim = _claim_927("row-a", [*_REFS_1300[:7], "unknown-ref", *_REFS_1300[7:]])
    claim["caveats"] = [f"c{i}" for i in range(16)]
    claim["test_identifiers"] = [f"t{i}" for i in range(20)]
    parsed = _parse_927([claim], catalog=_CATALOG_1300)
    [kept] = parsed.claims
    assert kept.dropped_execution_refs == ("unknown-ref",)
    assert kept.overflow_execution_refs == tuple(_REFS_1300[7:])
    assert len(kept.caveats) <= 16
    assert any("trimmed" in c for c in kept.caveats)
    assert any(c.startswith("Dropped execution_refs") for c in kept.caveats)
    assert any("Truncated" in c for c in kept.caveats)
    assert all(len(c.encode()) <= 1024 for c in kept.caveats)
    result = _derive_1300(parsed, _CATALOG_1300)
    assert any(d.code == "unknown-execution-ref" for d in result.diagnostics)


def test_duplicate_only_overflow_is_recorded_and_named_1300():
    refs = [*_REFS_1300[:8], _REFS_1300[0], _REFS_1300[0], _REFS_1300[3]]
    [claim] = _parse_927([_claim_927("row-a", refs)], catalog=_CATALOG_1300).claims
    assert claim.execution_refs == tuple(_REFS_1300[:8])
    assert claim.overflow_execution_refs == (_REFS_1300[0], _REFS_1300[0], _REFS_1300[3])
    [caveat] = [c for c in claim.caveats if "trimmed" in c]
    assert "0 over-bound selector(s) and 3 duplicate occurrence(s)" in caveat
    assert f"`{_REFS_1300[0]}`" in caveat and f"`{_REFS_1300[3]}`" in caveat
    assert "overflow_execution_refs" not in claim.to_payload()


def test_overflow_caveat_budget_adds_omission_suffix_1300():
    refs = [*_REFS_1300[:8], *(f"extra-ref-{i:03d}-" + "x" * 40 for i in range(60))]
    [claim] = _parse_927([_claim_927("row-a", refs)], catalog=None).claims
    [caveat] = [c for c in claim.caveats if "trimmed" in c]
    assert len(caveat.encode()) <= 1024
    assert "more)" in caveat
    assert len(claim.overflow_execution_refs) == 60


def _tail_1300(kind, total_bytes):
    """Two raw whitespace-padded discarded items whose compact JSON is exactly total_bytes."""
    names = ("r0", "r1") if kind == "duplicates" else ("x0", "x1")
    base = [names[0], names[1]]
    size = len(json.dumps(base, separators=(",", ":")).encode())
    pad = total_bytes - size
    first, second = pad // 2, pad - pad // 2
    return [names[0] + " " * first, names[1] + " " * second]


@pytest.mark.parametrize("kind", ["duplicates", "distinct"])
@pytest.mark.parametrize("with_blank", [False, True])
def test_discarded_tail_boundary_measures_raw_compact_json_1300(kind, with_blank):
    kept = [f"r{i}" for i in range(8)]
    limit = DROPPED_VALUE_MAX_BYTES
    extra = [" "] if with_blank else []
    # A claim dropped for a degradable defect is also bounded as a whole, so
    # the at-limit tail is only acceptable without the blank item.
    tail = _tail_1300(kind, 500 if with_blank else limit)
    parsed = _parse_927([_claim_927("row-a", kept + tail + extra)], catalog=None)
    if with_blank:
        assert parsed.claims == ()
        [record] = parsed.degradations
        assert "execution_refs" in record.element_path
    else:
        [claim] = parsed.claims
        assert claim.execution_refs == tuple(kept)
    over = _tail_1300(kind, limit + 1)
    with pytest.raises(AgentLoopError, match="byte bound"):
        _parse_927([_claim_927("row-a", kept + over + extra)], catalog=None)


@pytest.mark.parametrize(
    "kwargs",
    [{}, {"include_coverage_map": True}, {"preserve_optional_keys": True}],
)
def test_schema_text_states_execution_ref_bound_1300(kwargs):
    text = semantic_risk_claim_schema_text(**kwargs)
    bound = SEMANTIC_RISK_CLAIMS_MAX_EXECUTION_REFS
    assert f"holds at most {bound} selectors" in text
    assert "not every run" in text
    assert "list a selector at most once within a row" in text
    assert f"in a list of {bound} or fewer still drops the claim" in text


# --- Operator-signed evidence overlay and parse contract (#1325) ------------

from coding_review_agent_loop.protocol_risk import (
    EVIDENCE_SOURCE_OPERATOR_SIGNED,
    SignedEvidenceReference,
    apply_signed_evidence_references,
)

_SIGNED_HEAD = "c0ffee12"


def _signed_matrix():
    return parse_risk_test_matrix({**_matrix(), "rows": [_row("row-signed"), _row("row-tool")]})


def _tool_evidence(matrix):
    """Canonical evidence: row-tool verified by a receipt, row-signed capture-limited."""
    claims = SemanticRiskCoverageClaims(tuple(
        SemanticRiskCoverageClaim(
            row_id=row_id,
            execution_refs=(ref,),
            test_identifiers=(f"test_{row_id}",),
            test_locations=(f"tests/test_protocol.py::test_{row_id}",),
            workflow_path_claim="The workflow path ran.",
            outcome_assertions=("It passed.",),
            forbidden_effect_assertions=("No forbidden effect.",),
        )
        for row_id, ref in (("row-signed", "invocation:o-1"), ("row-tool", "invocation:o-2"))
    ))
    return derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=claims,
        observations=(_derived_observation(execution_ref="invocation:o-2", receipt_id="r-2"),),
        execution_catalog=(
            _derived_observation(execution_ref="invocation:o-1", receipt_id="r-1", outcome="incomplete"),
            _derived_observation(execution_ref="invocation:o-2", receipt_id="r-2"),
        ),
        invocation_id="turn-current",
        current_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        current_tree_digest="tree-current",
        authenticated_checkout_head="e3511bc949d4c1aa1f2550273a19bcc680402f62",
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    ).evidence


def _signed_reference(matrix, *, head=_SIGNED_HEAD, row_id="row-signed", identity=None):
    identity = identity or risk_test_matrix_identity(matrix)
    return SignedEvidenceReference.build(
        matrix_identity=identity,
        row_id=row_id,
        head=head,
        obligation_identity=f"human-exact-head-evidence:row:{row_id}",
        obligation_item_id="item-7",
        owners=("Codex",),
        signed_requirement_ids=("hr-abc",),
        clearing_reviewers=("Codex",),
        cleared_round=4,
    )


def test_bound_signed_reference_verifies_a_row_without_receipts_and_round_trips():
    """`signed-reference-binding`: the bound reference round-trips through parse and render."""
    matrix = _signed_matrix()
    identity = risk_test_matrix_identity(matrix)
    evidence = _tool_evidence(matrix)
    reference = _signed_reference(matrix)
    overlaid = apply_signed_evidence_references(
        evidence, [reference], matrix_identity=identity, current_head=_SIGNED_HEAD, approved_matrix=matrix
    )
    signed_row = next(row for row in overlaid.rows if row.row_id == "row-signed")
    tool_row = next(row for row in overlaid.rows if row.row_id == "row-tool")
    assert signed_row.status == "verified"
    assert signed_row.evidence_source == EVIDENCE_SOURCE_OPERATOR_SIGNED
    assert signed_row.signed_evidence_reference == reference.reference_id
    assert signed_row.evidence_citations == ()
    assert tool_row.evidence_source == "tool-captured"
    payload = overlaid.to_payload()
    reparsed = parse_risk_test_matrix_evidence(
        payload,
        expected_identity=identity,
        trusted_signed_references=[reference],
        expected_signed_head=_SIGNED_HEAD,
    )
    assert reparsed == overlaid
    # Replayed after a restart: the decoded reference is identical.
    assert SignedEvidenceReference.from_payload(reference.to_payload()) == reference


def test_tool_captured_payloads_are_unchanged_and_decode_as_tool_captured():
    matrix = _signed_matrix()
    evidence = _tool_evidence(matrix)
    payload = evidence.to_payload()
    for row in payload["rows"]:
        assert "evidence_source" not in row and "signed_evidence_reference" not in row
        assert set(row) == {
            "row_id", "status", "test_identifiers", "test_locations", "workflow_path_claim",
            "outcome_assertions", "forbidden_effect_assertions", "evidence_citations", "caveats",
        }
    assert [row["status"] for row in payload["rows"]] == ["stale/unverified", "verified"]
    reparsed = parse_risk_test_matrix_evidence(payload)
    assert all(row.evidence_source == "tool-captured" for row in reparsed.rows)
    assert json.dumps(reparsed.to_payload(), sort_keys=True) == json.dumps(payload, sort_keys=True)
    # A tool-captured verified row still needs its receipts and semantic facts.
    stripped = json.loads(json.dumps(payload))
    tool = next(row for row in stripped["rows"] if row["row_id"] == "row-tool")
    tool["evidence_citations"] = []
    with pytest.raises(AgentLoopError, match="evidence citations"):
        parse_risk_test_matrix_evidence(stripped)


def test_agent_provenance_and_foreign_references_are_rejected():
    matrix = _signed_matrix()
    identity = risk_test_matrix_identity(matrix)
    reference = _signed_reference(matrix)
    overlaid = apply_signed_evidence_references(
        _tool_evidence(matrix), [reference], matrix_identity=identity, current_head=_SIGNED_HEAD
    ).to_payload()
    # Without trusted references (every agent-output path) the label is refused.
    with pytest.raises(AgentLoopError, match="only the orchestrator"):
        parse_risk_test_matrix_evidence(overlaid)
    # A label alone, with no reference, never verifies.
    label_only = json.loads(json.dumps(_tool_evidence(matrix).to_payload()))
    signed = next(row for row in label_only["rows"] if row["row_id"] == "row-signed")
    signed.update(status="verified", evidence_source="operator-signed")
    with pytest.raises(AgentLoopError, match="invalid evidence provenance"):
        parse_risk_test_matrix_evidence(
            label_only, trusted_signed_references=[reference], expected_signed_head=_SIGNED_HEAD
        )
    for foreign in (
        _signed_reference(matrix, head="deadbeef"),
        _signed_reference(matrix, row_id="row-tool"),
        _signed_reference(matrix, identity="0" * 64),
    ):
        foreign_payload = json.loads(json.dumps(overlaid))
        row = next(row for row in foreign_payload["rows"] if row["row_id"] == "row-signed")
        row["signed_evidence_reference"] = foreign.reference_id
        with pytest.raises(AgentLoopError, match="not bound to this row"):
            parse_risk_test_matrix_evidence(
                foreign_payload,
                trusted_signed_references=[foreign],
                expected_signed_head=_SIGNED_HEAD,
            )
    # A reference for another head leaves the row unverified in the overlay.
    elsewhere = apply_signed_evidence_references(
        _tool_evidence(matrix), [_signed_reference(matrix, head="deadbeef")],
        matrix_identity=identity, current_head=_SIGNED_HEAD,
    )
    assert next(row for row in elsewhere.rows if row.row_id == "row-signed").status != "verified"


def test_a_tampered_reference_does_not_decode():
    reference = _signed_reference(_signed_matrix())
    tampered = reference.to_payload()
    tampered["head"] = "deadbeef"
    assert SignedEvidenceReference.from_payload(tampered) is None
    unsigned = reference.to_payload()
    unsigned["signed_requirement_ids"] = []
    assert SignedEvidenceReference.from_payload(unsigned) is None


# --- #2215: actionable inadmissible-execution diagnostics -------------------

_HEAD_2215 = "e3511bc949d4c1aa1f2550273a19bcc680402f62"


def _observation_2215(ref: str, receipt: str, **overrides) -> SimpleNamespace:
    observation = _derived_observation(execution_ref=ref, receipt_id=receipt)
    for name, value in overrides.items():
        setattr(observation, name, value)
    return observation


def _derive_2215(refs, catalog, *, journal=None, claim_overrides=None, invocation_id="turn-current"):
    matrix = parse_risk_test_matrix(_matrix())
    fields = dict(
        row_id="row-ordinary",
        execution_refs=tuple(refs),
        test_identifiers=("test_ordinary",),
        test_locations=("tests/test_protocol.py::test_ordinary",),
        workflow_path_claim="The workflow path ran.",
        outcome_assertions=("The selected test passed.",),
        forbidden_effect_assertions=("No stale head was merged.",),
    )
    fields.update(claim_overrides or {})
    result = derive_risk_test_matrix_evidence(
        matrix=matrix,
        claims=SemanticRiskCoverageClaims((SemanticRiskCoverageClaim(**fields),)),
        observations=tuple(journal if journal is not None else catalog),
        execution_catalog=tuple(catalog),
        invocation_id=invocation_id,
        current_head=_HEAD_2215,
        current_tree_digest="tree-current",
        authenticated_checkout_head=_HEAD_2215,
        authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )
    [row] = result.evidence.rows
    return result, row


def _inadmissible_messages(result) -> list[str]:
    return [item.message for item in result.diagnostics if item.code == "inadmissible-execution"]


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"environment_state": "different"}, "environment is not equivalent"),
        ({"suite_start": "not-started"}, "launch-integrity defect: the test suite never started"),
        ({"wrapper_bootstrap": "failed"}, "launch-integrity defect: the run-tests wrapper bootstrap failed"),
    ],
)
def test_single_inadmissible_selector_names_reason_and_admissible_receipts_2215(overrides, reason) -> None:
    bad = _observation_2215("turn:observation-3", "receipt-bad", **overrides)
    good_one = _observation_2215("turn:observation-1", "receipt-1")
    good_two = _observation_2215(
        "turn:observation-5", "receipt-5", command=("node", "--test", "tests/x.test.js"),
    )
    result, row = _derive_2215(
        ("turn:observation-1", "turn:observation-3", "turn:observation-5"),
        (good_one, bad, good_two),
    )

    # Admissibility is unchanged: no verification, no citation for the subset.
    assert row.status == "stale/unverified"
    assert row.evidence_citations == ()
    assert [item.code for item in result.diagnostics] == ["inadmissible-execution"]
    [message] = _inadmissible_messages(result)
    assert message.startswith(
        "Execution selector `turn:observation-3` is not an admissible passing receipt (stale/unverified)."
    )
    assert reason in message
    assert "Only selector(s) `turn:observation-3` failed this row" in message
    assert "`turn:observation-1` (receipt receipt-1)" in message
    assert "`turn:observation-5` (receipt receipt-5)" in message
    assert "would verify the row" in message


def test_failed_receipt_reason_names_the_outcome_2215() -> None:
    bad = _observation_2215("turn:observation-3", "receipt-bad", outcome="failed", provenance="agent-reported")
    good = _observation_2215("turn:observation-1", "receipt-1")
    result, row = _derive_2215(("turn:observation-1", "turn:observation-3"), (good, bad))
    assert row.status == "stale/unverified"
    [message] = _inadmissible_messages(result)
    assert "Reason: failed receipt (outcome=failed)." in message
    # Not parent-observed, so the journal predicate does not hold it: dropping verifies.
    assert "would verify the row" in message


def test_same_command_unselected_rerun_is_listed_as_the_replacement_2215() -> None:
    bad = _observation_2215("turn:observation-3", "receipt-bad", environment_state="different")
    rerun = _observation_2215("turn:observation-4", "receipt-4")
    cross_turn = _observation_2215("turn:observation-6", "receipt-6", turn_id="turn-old")
    wrong_head = _observation_2215("turn:observation-7", "receipt-7")
    wrong_head.attribution = {**wrong_head.attribution, "head": "f" * 40}
    receiptless = _observation_2215("turn:observation-8", "")
    other_command = _observation_2215(
        "turn:observation-9", "receipt-9", command=("python3", "-m", "pytest", "tests/test_other.py"),
    )
    result, row = _derive_2215(
        ("turn:observation-3",),
        (bad, rerun, cross_turn, wrong_head, receiptless, other_command),
    )

    assert row.status == "stale/unverified"
    assert row.evidence_citations == ()
    assert [item.code for item in result.diagnostics] == ["inadmissible-execution"]
    [message] = _inadmissible_messages(result)
    assert (
        "replacing them with the admissible same-command rerun(s) `turn:observation-4` "
        "(receipt receipt-4) would verify the row"
    ) in message
    for excluded in ("observation-6", "observation-7", "observation-8", "observation-9"):
        assert excluded not in message


def test_unsuperseded_selected_failure_never_promises_verification_2215() -> None:
    failed = _observation_2215("turn:observation-3", "receipt-bad", outcome="failed")
    good = _observation_2215("turn:observation-1", "receipt-1")
    result, row = _derive_2215(("turn:observation-1", "turn:observation-3"), (good, failed))

    assert row.status == "stale/unverified"
    assert row.evidence_citations == ()
    # No new unsuperseded-journal-failure diagnostic: only the existing code.
    assert [item.code for item in result.diagnostics] == ["inadmissible-execution"]
    [message] = _inadmissible_messages(result)
    assert "would verify" not in message
    assert "Admissible alternatives: selected `turn:observation-1` (receipt receipt-1)" in message
    assert "unsuperseded failed, timed-out or incomplete run remains" in message
    # Dropping the failed selector alone yields an incomplete row, as promised.
    _dropped, dropped_row = _derive_2215(("turn:observation-1",), (good, failed))
    assert dropped_row.status == "incomplete"


@pytest.mark.parametrize("variant", ["unknown-ref", "incomplete-semantic-claim"])
def test_other_claim_defects_suppress_the_promise_2215(variant) -> None:
    bad = _observation_2215("turn:observation-3", "receipt-bad", environment_state="different")
    good = _observation_2215("turn:observation-1", "receipt-1")
    refs = ["turn:observation-1", "turn:observation-3"]
    overrides = {}
    if variant == "unknown-ref":
        refs.append("turn:observation-missing")
    else:
        overrides["outcome_assertions"] = ()
    result, row = _derive_2215(refs, (good, bad), claim_overrides=overrides)

    assert row.status == "stale/unverified"
    assert row.evidence_citations == ()
    codes = sorted(item.code for item in result.diagnostics)
    expected = sorted(["inadmissible-execution", "unknown-execution-ref" if variant == "unknown-ref" else variant])
    assert codes == expected
    [message] = _inadmissible_messages(result)
    assert "would verify" not in message
    assert "Admissible alternatives:" in message
    assert "another defect" in message


def test_only_the_last_inadmissible_diagnostic_of_a_row_carries_the_hint_2215() -> None:
    first = _observation_2215("turn:observation-2", "receipt-2", environment_state="different")
    second = _observation_2215("turn:observation-3", "receipt-3", suite_start="not-started")
    good = _observation_2215("turn:observation-1", "receipt-1")
    result, row = _derive_2215(
        ("turn:observation-1", "turn:observation-2", "turn:observation-3"), (good, first, second),
    )
    assert row.status == "stale/unverified"
    first_message, last_message = _inadmissible_messages(result)
    assert "would verify" not in first_message
    assert "Only selector(s) `turn:observation-2`, `turn:observation-3` failed this row" in last_message
    assert all(item.row_id == "row-ordinary" for item in result.diagnostics)


def test_no_admissible_alternative_appends_only_the_reason_2215() -> None:
    bad = _observation_2215("turn:observation-3", "receipt-bad", environment_state="different")
    result, row = _derive_2215(("turn:observation-3",), (bad,))
    [message] = _inadmissible_messages(result)
    assert message.endswith("(environment=different).")
    assert "alternatives" not in message and "would verify" not in message


_NAMESPACE_2215 = "0a424508db354759a6a9cbba7e7ba6cee2eaf7fb8ffc441bb63e688851430fc4"


def _production_ref(n):
    return f"{_NAMESPACE_2215}:observation-{n}"


def _production_receipt(n):
    return hashlib.sha256(f"receipt-{n}".encode()).hexdigest()[:32]


def test_production_length_remediation_survives_the_text_budget_2215() -> None:
    """[item-1]: six selected refs plus five same-command reruns used to drop the whole hint."""
    from coding_review_agent_loop.protocol_risk import EVIDENCE_REASK_MAX_CHARS

    bad = _observation_2215(_production_ref(1), _production_receipt(1), environment_state="different")
    selected = [
        _observation_2215(
            _production_ref(n), _production_receipt(n),
            command=("python3", "-m", "pytest", f"tests/test_suite_{n}.py", "-q"),
        )
        for n in range(2, 7)
    ]
    reruns = [_observation_2215(_production_ref(n), _production_receipt(n)) for n in range(7, 12)]
    refs = [_production_ref(n) for n in range(1, 7)]
    result, row = _derive_2215(refs, [bad, *selected, *reruns])

    assert row.status == "stale/unverified"
    assert row.evidence_citations == ()
    assert [item.code for item in result.diagnostics] == ["inadmissible-execution"]
    [message] = _inadmissible_messages(result)
    assert len(message) <= EVIDENCE_REASK_MAX_CHARS
    assert f"Only selector(s) `{_production_ref(1)}` failed this row" in message
    assert "would verify the row" in message
    assert _production_receipt(2) in message
    # Optional reruns are omitted before any admissible selection is.
    assert _production_receipt(7) not in message


@pytest.mark.parametrize(
    ("budget", "expected_shown", "expect_reruns"),
    [(10_000, 5, True), (1_200, 5, False), (800, 3, False), (400, 1, False), (150, 0, False), (20, None, False)],
    ids=["full", "drop-reruns", "three-items", "one-item", "count-only", "nothing-fits"],
)
def test_remediation_sentence_degrades_stage_by_stage_within_its_budget_2215(budget, expected_shown, expect_reruns):
    """Generalization of [item-1]: every rendering stage fits the budget, largest first."""
    from coding_review_agent_loop.protocol_risk import _inadmissible_remediation_sentence

    admissible = [(_production_ref(n), _production_receipt(n)) for n in range(2, 8)]
    reruns = [(_production_ref(n), _production_receipt(n)) for n in range(8, 13)]
    sentence = _inadmissible_remediation_sentence(
        receipt_only_refs=[_production_ref(1)], admissible_selections=admissible,
        alternatives=reruns, all_selected_accounted=True, claim_defect=False,
        journal_failure=False, budget=budget,
    )
    assert len(sentence) <= budget
    if expected_shown is None:
        assert sentence == ""
        return
    assert "would verify the row" in sentence
    shown = [receipt for _ref, receipt in admissible if receipt in sentence]
    assert len(shown) == expected_shown
    assert any(receipt in sentence for _ref, receipt in reruns) is expect_reruns
    if expected_shown == 0:
        assert "6 admissible receipt(s) available" in sentence


def test_a_coder_reported_waived_row_status_is_rejected_by_the_existing_status_set() -> None:
    """#2217 `coder-waived-status`: only the orchestrator overlay displays a waiver."""
    from coding_review_agent_loop.evidence_waiver import WAIVED_DISPLAY_STATUS
    from coding_review_agent_loop.protocol_risk import RISK_MATRIX_EVIDENCE_STATUSES
    from test_evidence_conversion import _claim, _derive, _matrix, _observation

    matrix = _matrix("row-a")
    payload = _derive(matrix, [_claim("row-a", "ref-1")], [_observation("ref-1")]).evidence.to_payload()
    for status in ("waived", WAIVED_DISPLAY_STATUS):
        assert status not in RISK_MATRIX_EVIDENCE_STATUSES
        forged = {**payload, "rows": [{**payload["rows"][0], "status": status}]}
        with pytest.raises(AgentLoopError):
            parse_risk_test_matrix_evidence(forged, matrix=matrix)


# --- #2229: census-limited receipts and same-head carry-forward ------------------

import census_2229_helpers as c2229  # noqa: E402
from coding_review_agent_loop.local_test_evidence import (  # noqa: E402
    ENVIRONMENT_DIFFERS_CAVEAT,
    RESTORED_ENVIRONMENT_UNKNOWN_CAVEAT,
    reconcile_test_observations,
)
from coding_review_agent_loop.protocol_risk import (  # noqa: E402
    _authoritative_receipt_passes,
    substantive_row_diagnostics,
)


def test_census_limited_pass_never_supersedes_a_failure_and_never_verifies_2229() -> None:
    """Matrix row `census-pass-no-supersede`."""
    failure = c2229.observation("receiptfail", outcome="failed", fixture=c2229.fixture_record(setup=0),
                                command="tests/test_admission_redis.py", timestamp="2026-12-08T09:00:00Z")
    census = c2229.observation("receiptredis", ref="turn-2:observation-7", fixture=c2229.census_limited_record(),
                               command="tests/test_admission_redis.py")
    reconciled = reconcile_test_observations([failure, census])
    by_receipt = {row.receipt_id: row for row in reconciled.observations}
    assert by_receipt["receiptfail"].superseded_by is None
    assert "receiptfail" in reconciled.authoritative_failures
    result = c2229.derive([c2229.claim(c2229.REDIS_ROW, "turn-2:observation-7")], [census],
                          journal=[census], rows=(c2229.REDIS_ROW,))
    [row] = result.evidence.rows
    assert row.status == "stale/unverified" and row.evidence_citations == ()
    [diagnostic] = result.diagnostics
    assert diagnostic.code == "census-limited-execution" and diagnostic.receipt_id == "receiptredis"
    assert not _authoritative_receipt_passes(census, claim="current-result")


def test_census_limited_receipt_does_not_flag_every_row_2229() -> None:
    """Matrix rows `no-journal-failure-spread` and `incident-replay` (round 2)."""
    catalog = c2229.round_two_catalog()
    result = c2229.derive(c2229.round_two_claims(), catalog)
    statuses = c2229.statuses(result)
    assert all(statuses[row] == "verified" for row in c2229.CLEAN_ROWS)
    assert statuses[c2229.REDIS_ROW] == "stale/unverified"
    assert [(d.row_id, d.code) for d in result.diagnostics] == [(c2229.REDIS_ROW, "census-limited-execution")]
    for row_id, entry in result.row_capture_classifications.items():
        assert "journal-failure" not in entry["disqualifiers"], row_id
    assert not any(d.code == "unsuperseded-journal-failure" for d in result.diagnostics)


def test_incident_replay_round_three_empty_claims_carries_all_rows_2229() -> None:
    """Matrix row `incident-replay`: round 3 is derived in a fresh process from the decoded record."""
    catalog = c2229.round_two_catalog()
    round_two = c2229.derive(c2229.round_two_claims(), catalog)
    record = c2229.persisted_coder_record(round_two, catalog)
    assert record.risk_test_matrix_diagnostics[0]["receipt_id"] == "receiptredis"
    journal = c2229.restored_journal(record)
    assert all(item.restored and item.environment_state == "identity-unknown" for item in journal)
    round_three = c2229.derive([], [], invocation_id="turn-3", **c2229.carry_inputs(record, journal))
    statuses = c2229.statuses(round_three)
    assert all(statuses[row] == "verified" for row in c2229.CLEAN_ROWS)
    assert statuses[c2229.REDIS_ROW] == "stale/unverified"
    assert not any(d.code in {"missing-claim", "unsuperseded-journal-failure"} for d in round_three.diagnostics)
    [census] = substantive_row_diagnostics(round_three.diagnostics, c2229.REDIS_ROW)
    assert census["code"] == "census-limited-execution" and census["receipt_id"] == "receiptredis"
    rows = {row.row_id: row for row in round_three.evidence.rows}
    assert rows[c2229.REDIS_ROW].evidence_citations == ()
    assert any(caveat.startswith("Carried forward from the coder record of round 3") for caveat in rows["row-clean-1"].caveats)


@pytest.mark.parametrize("variant", ["live", "restored-no-caveat", "restored-with-caveat"])
def test_same_head_empty_claims_keep_prior_verified_rows_2229(variant) -> None:
    """Matrix row `carry-forward-same-head` (live and resumed variants)."""
    catalog = c2229.round_two_catalog()
    round_two = c2229.derive(c2229.round_two_claims(), catalog)
    record = c2229.persisted_coder_record(round_two, catalog)
    if variant == "live":
        journal = tuple(catalog)
    else:
        journal = c2229.restored_journal(record)
        if variant == "restored-with-caveat":
            journal = tuple(dataclasses.replace(item, caveats=(*item.caveats, RESTORED_ENVIRONMENT_UNKNOWN_CAVEAT))
                            for item in journal)
    result = c2229.derive([], [], invocation_id="turn-3", **c2229.carry_inputs(record, journal))
    assert all(c2229.statuses(result)[row] == "verified" for row in c2229.CLEAN_ROWS)
    assert all(c2229.codes(result, row) == ["carried-forward-claim"] for row in c2229.CLEAN_ROWS)
    assert response_validation._NON_ACTIONABLE_RISK_DIAGNOSTICS >= {"carried-forward-claim", "census-limited-execution"}


def _refusal_journal(variant, catalog, record):
    restored = list(c2229.restored_journal(record))
    first = restored[0]
    if variant == "environment-different":
        restored[0] = dataclasses.replace(first, environment_state="different")
    elif variant == "environment-differs-caveat":
        restored[0] = dataclasses.replace(first, caveats=(ENVIRONMENT_DIFFERS_CAVEAT,))
    elif variant == "non-restored-identity-unknown":
        restored[0] = dataclasses.replace(catalog[0], environment_state="identity-unknown")
    elif variant == "other-caveat":
        restored[0] = dataclasses.replace(first, caveats=("tracked tree changed during the run",))
    elif variant == "superseded":
        restored[0] = dataclasses.replace(first, superseded_by="receipt-later")
    elif variant == "digest-mismatch":
        restored[0] = dataclasses.replace(
            first, attribution=dataclasses.replace(first.attribution, tracked_digest="c" * 64))
    elif variant == "missing-receipt":
        restored.pop(0)
    return restored


@pytest.mark.parametrize("variant", [
    "environment-different", "environment-differs-caveat", "non-restored-identity-unknown",
    "other-caveat", "superseded", "digest-mismatch", "missing-receipt",
])
def test_carry_forward_refuses_a_receipt_that_no_longer_passes_2229(variant) -> None:
    """Matrix row `carry-forward-same-head` (refusal variants)."""
    catalog = c2229.round_two_catalog()
    round_two = c2229.derive(c2229.round_two_claims(), catalog)
    record = c2229.persisted_coder_record(round_two, catalog)
    journal = _refusal_journal(variant, catalog, record)
    result = c2229.derive([], [], invocation_id="turn-3", **c2229.carry_inputs(record, journal))
    assert c2229.statuses(result)["row-clean-1"] == "missing"
    assert c2229.codes(result, "row-clean-1") == ["missing-claim"]
    assert c2229.statuses(result)["row-clean-2"] == "verified"


def test_fresh_claims_still_reject_a_restored_identity_unknown_receipt_2229() -> None:
    catalog = c2229.round_two_catalog()
    record = c2229.persisted_coder_record(c2229.derive(c2229.round_two_claims(), catalog), catalog)
    restored = c2229.restored_journal(record)[0]
    assert restored.restored and restored.environment_state == "identity-unknown"
    assert not _authoritative_receipt_passes(restored, claim="current-result")
    selectable = dataclasses.replace(restored, execution_ref="turn-3:observation-1", turn_id="turn-3")
    result = c2229.derive([c2229.claim("row-clean-1", "turn-3:observation-1")], [selectable],
                          invocation_id="turn-3", rows=("row-clean-1",))
    assert c2229.statuses(result)["row-clean-1"] == "stale/unverified"
    assert c2229.codes(result, "row-clean-1") == ["inadmissible-execution"]


@pytest.mark.parametrize("variant", [
    "head-differs", "tree-differs", "identity-differs", "digest-absent", "unauthenticated-head", "dirty-tree",
])
def test_carry_forward_refused_when_identity_moved_or_unauthenticated_2229(variant) -> None:
    """Matrix row `carry-forward-refused`."""
    catalog = c2229.round_two_catalog()
    record = c2229.persisted_coder_record(c2229.derive(c2229.round_two_claims(), catalog), catalog)
    carry = c2229.carry_inputs(record, catalog)
    kwargs: dict[str, object] = {}
    if variant == "head-differs":
        carry["prior_head"] = "f" * 40
    elif variant == "tree-differs":
        kwargs["tree"] = "d" * 64
    elif variant == "identity-differs":
        carry["prior_risk_evidence"] = {**carry["prior_risk_evidence"], "matrix_identity": "e" * 64}
    elif variant == "digest-absent":
        kwargs["tree"] = None
    elif variant == "unauthenticated-head":
        kwargs["checkout_head"] = "f" * 40
    elif variant == "dirty-tree":
        kwargs["clean"] = False
    result = c2229.derive([], [], invocation_id="turn-3", **kwargs, **carry)
    assert set(c2229.statuses(result).values()) == {"missing"}
    assert not any(d.code == "carried-forward-claim" for d in result.diagnostics)


def _census_record(*, extra_diagnostics=(), drop_receipt=False, prior_informational=False):
    catalog = c2229.round_two_catalog()
    round_two = c2229.derive(c2229.round_two_claims(), catalog)
    diagnostics = list(round_two.diagnostics)
    if drop_receipt:
        diagnostics = [dataclasses.replace(item, receipt_id=None) for item in diagnostics]
    if prior_informational:
        diagnostics.insert(0, type(diagnostics[0])(c2229.REDIS_ROW, "carried-forward-claim", "carried"))
    diagnostics.extend(extra_diagnostics)
    return catalog, c2229.persisted_coder_record(dataclasses.replace(round_two, diagnostics=tuple(diagnostics)), catalog)


@pytest.mark.parametrize("prior_informational", [False, True])
def test_prior_census_only_row_carries_non_verified_2229(prior_informational) -> None:
    """Matrix row `carry-forward-census-row` (base case, with or without the informational code)."""
    _catalog, record = _census_record(prior_informational=prior_informational)
    result = c2229.derive([], [], invocation_id="turn-3", **c2229.carry_inputs(record, c2229.restored_journal(record)))
    rows = {row.row_id: row for row in result.evidence.rows}
    redis = rows[c2229.REDIS_ROW]
    assert redis.status == "stale/unverified" and redis.evidence_citations == ()
    assert any(caveat.startswith("Carried forward") for caveat in redis.caveats)
    assert c2229.codes(result, c2229.REDIS_ROW) == ["carried-forward-claim", "census-limited-execution"]
    [census] = substantive_row_diagnostics(result.diagnostics, c2229.REDIS_ROW)
    assert census["receipt_id"] == "receiptredis"


@pytest.mark.parametrize("variant", ["no-receipt-id", "second-substantive", "receipt-missing", "receipt-superseded",
                                     "digest-differs"])
def test_prior_census_row_variants_carry_nothing_2229(variant) -> None:
    """Matrix row `carry-forward-census-row` (variants)."""
    from coding_review_agent_loop.protocol_risk import PostAuthClaimDiagnostic

    extra = (PostAuthClaimDiagnostic(c2229.REDIS_ROW, "semantic-correction-exhausted", "exhausted"),) \
        if variant == "second-substantive" else ()
    _catalog, record = _census_record(extra_diagnostics=extra, drop_receipt=variant == "no-receipt-id")
    journal = list(c2229.restored_journal(record))
    index = next(i for i, item in enumerate(journal) if item.receipt_id == "receiptredis")
    if variant == "receipt-missing":
        journal.pop(index)
    elif variant == "receipt-superseded":
        journal[index] = dataclasses.replace(journal[index], superseded_by="receipt-later")
    elif variant == "digest-differs":
        journal[index] = dataclasses.replace(
            journal[index], attribution=dataclasses.replace(journal[index].attribution, tracked_digest="c" * 64))
    result = c2229.derive([], [], invocation_id="turn-3", **c2229.carry_inputs(record, journal))
    assert c2229.statuses(result)[c2229.REDIS_ROW] == "missing"
    assert c2229.codes(result, c2229.REDIS_ROW) == ["missing-claim"]


def test_a_current_claim_wins_over_a_carried_row_2229() -> None:
    """Matrix row `reclaim-overrides-prior`."""
    catalog = c2229.round_two_catalog()
    record = c2229.persisted_coder_record(c2229.derive(c2229.round_two_claims(), catalog), catalog)
    bad = c2229.observation("receiptbad", ref="turn-3:observation-1", turn="turn-3", environment="different",
                            command="tests/test_clean_1.py")
    result = c2229.derive([c2229.claim("row-clean-1", "turn-3:observation-1")], [bad], invocation_id="turn-3",
                          **c2229.carry_inputs(record, (*catalog, bad)))
    rows = {row.row_id: row for row in result.evidence.rows}
    assert rows["row-clean-1"].status == "stale/unverified"
    assert rows["row-clean-1"].evidence_citations == ()
    assert "carried-forward-claim" not in c2229.codes(result, "row-clean-1")
    assert rows["row-clean-2"].status == "verified"


def test_unsuperseded_failure_in_either_journal_blocks_carry_forward_2229() -> None:
    """Matrix row `carry-forward-later-failure` (derivation level)."""
    catalog = c2229.round_two_catalog()
    record = c2229.persisted_coder_record(c2229.derive(c2229.round_two_claims(), catalog), catalog)
    failure = c2229.observation("receiptfailed", outcome="failed", turn="turn-1", command="tests/test_other.py")
    blocked = c2229.derive([], [], invocation_id="turn-3", **c2229.carry_inputs(record, (*catalog, failure)))
    assert set(c2229.statuses(blocked).values()) == {"missing"}
    current = c2229.observation("receiptnow", outcome="timed_out", turn="turn-3", command="tests/test_other.py")
    blocked_now = c2229.derive([], [], journal=[current], invocation_id="turn-3", **c2229.carry_inputs(record, catalog))
    assert set(c2229.statuses(blocked_now).values()) == {"missing"}


def _parsed_reclaims_2229(raw_claims, catalog):
    from coding_review_agent_loop.protocol_risk import _parse_semantic_risk_coverage_claims

    return _parse_semantic_risk_coverage_claims(
        raw_claims, context="risk_test_matrix_claims", expected_row_ids=c2229.ALL_ROWS, execution_catalog=catalog,
    )


def _raw_claim_2229(row_id, *refs):
    return {
        "row_id": row_id, "execution_refs": list(refs), "test_identifiers": ["tests/test_x.py::test_row"],
        "test_locations": ["tests/test_x.py"], "workflow_path_claim": "path", "outcome_assertions": ["ok"],
        "forbidden_effect_assertions": ["none"], "caveats": [], "test_level": "unit",
    }


@pytest.mark.parametrize("shape", ["duplicate", "empty-selectors", "absent-selectors", "bad-fact"])
def test_a_degraded_reclaim_is_never_carried_forward_2229(shape) -> None:
    """Matrix row `reclaim-overrides-prior`: a re-claim the parser drops still blocks carrying that row."""
    catalog = c2229.round_two_catalog()
    record = c2229.persisted_coder_record(c2229.derive(c2229.round_two_claims(), catalog), catalog)
    current = c2229.observation("receiptnew", ref="turn-3:observation-1", turn="turn-3", command="tests/test_clean_1.py")
    if shape == "duplicate":
        raw = [_raw_claim_2229("row-clean-1", "turn-3:observation-1")] * 2
    elif shape == "empty-selectors":
        raw = [_raw_claim_2229("row-clean-1")]
    elif shape == "absent-selectors":
        raw = [{k: v for k, v in _raw_claim_2229("row-clean-1").items() if k != "execution_refs"}]
    else:
        raw = [{**_raw_claim_2229("row-clean-1", "turn-3:observation-1"), "outcome_assertions": "not-a-list"}]
    parsed = _parsed_reclaims_2229(raw, [current])
    assert parsed.claims == () and parsed.degradations
    assert "row-clean-1" in parsed.attempted_row_ids
    result = c2229.derive(parsed, [current], invocation_id="turn-3", **c2229.carry_inputs(record, (*catalog, current)))
    statuses = c2229.statuses(result)
    assert statuses["row-clean-1"] == "missing"
    assert "carried-forward-claim" not in c2229.codes(result, "row-clean-1")
    # Genuinely omitted rows stay eligible.
    assert all(statuses[row] == "verified" for row in c2229.CLEAN_ROWS[1:])


@pytest.mark.parametrize("raw", [[{"execution_refs": []}], [{"row_id": 7}], ["not-an-object"], "not-an-array"])
def test_an_unattributed_dropped_claim_carries_nothing_2229(raw) -> None:
    """Matrix row `reclaim-overrides-prior`: a dropped claim naming no row could target any row."""
    catalog = c2229.round_two_catalog()
    record = c2229.persisted_coder_record(c2229.derive(c2229.round_two_claims(), catalog), catalog)
    parsed = _parsed_reclaims_2229(raw, [])
    assert parsed.claims == () and parsed.unattributed_claim_attempt
    result = c2229.derive(parsed, [], invocation_id="turn-3", **c2229.carry_inputs(record, catalog))
    assert "verified" not in c2229.statuses(result).values()
    assert not any(item.code == "carried-forward-claim" for item in result.diagnostics)


def test_parsed_empty_claims_still_carry_every_row_2229() -> None:
    """Control for the degraded-reclaim rule: an empty parsed array attempts nothing."""
    catalog = c2229.round_two_catalog()
    record = c2229.persisted_coder_record(c2229.derive(c2229.round_two_claims(), catalog), catalog)
    parsed = _parsed_reclaims_2229([], [])
    assert parsed.attempted_row_ids == () and not parsed.unattributed_claim_attempt
    result = c2229.derive(parsed, [], invocation_id="turn-3", **c2229.carry_inputs(record, catalog))
    assert all(c2229.statuses(result)[row] == "verified" for row in c2229.CLEAN_ROWS)
