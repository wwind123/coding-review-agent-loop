"""PR-loop evidence-only stall stop (#1324, stage 1 of #1317)."""

from __future__ import annotations

import dataclasses
import json

import pytest

from coding_review_agent_loop.cli import build_parser, run_pr_loop
from coding_review_agent_loop.config import config_from_args
from coding_review_agent_loop.errors import AgentLoopError, HumanDecisionRequiredError
from coding_review_agent_loop.github import get_pr_review_context
from coding_review_agent_loop.protocol_risk import (
    parse_risk_test_matrix,
    risk_test_matrix_identity,
)
from coding_review_agent_loop.comment_rendering import render_risk_test_matrix_section
from coding_review_agent_loop.round_state import _extract_round_metadata_records

from agent_loop_helpers import FakeRunner, make_config, structured_coder_followup
import coding_review_agent_loop.execution_policy as execution_policy


def _row(row_id: str) -> dict:
    return {
        "row_id": row_id,
        "label": f"Behaviour {row_id}",
        "entry_path_or_mode": "agent-loop pr",
        "initial_state": "approved plan",
        "event": "coder reports",
        "expected_outcome": f"outcome {row_id}",
        "forbidden_side_effects": [f"no side effect {row_id}"],
        "proposed_test_level": "integration",
        "proposed_test_location": f"tests/test_{row_id}.py",
        "applicability": "applicable",
        "related_scope_item_ids": ["scope-1"],
        "execution_owner": "one-shot",
    }


def _plan_context(*row_ids: str):
    matrix = parse_risk_test_matrix(
        {"applicability": "applicable", "rows": [_row(r) for r in row_ids], "important_exclusions": []}
    )
    identity = risk_test_matrix_identity(matrix)
    return execution_policy.make_approved_plan_context(
        "Approved plan.\n\n" + render_risk_test_matrix_section(matrix),
        source_locator="test approved plan",
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )


def _review(blocking=(), *, carried=(), resolved=(), state=None):
    state = state or ("blocking" if blocking or carried else "approved")
    dispositions = [{"item_id": i, "disposition": "resolved"} for i in resolved]
    dispositions += [
        {"item_id": i, "disposition": "blocking", "note": "still no admissible citation"}
        for i in carried
    ]
    return (
        json.dumps({
            "schema_version": 1, "kind": "pr_review", "state": state, "summary": "review",
            "blocking_items": list(blocking), "same_pr_followups": [], "future_followups": [],
            "prior_item_dispositions": dispositions,
        })
        + f"\n<!-- AGENT_STATE: {state} -->\n-- OpenAI Codex"
    )


def _tagged(text="Capture an admissible passing test observation for the rows", rows=("row-a",)):
    return {"text": text, "evidence_row_ids": list(rows)}


def _coder(*numbers):
    return structured_coder_followup(
        addressed_items=[f"item-{n}" for n in numbers], summary="Retried capture."
    )


def _config(tmp_path, **overrides):
    overrides.setdefault("max_rounds", 8)
    return make_config(tmp_path, coder="claude", reviewer="codex", **overrides)


def _coder_count(runner):
    return sum(1 for cmd, _cwd in runner.commands if cmd[:1] == ["claude"])


def _posted_records(runner, config):
    return _extract_round_metadata_records(
        get_pr_review_context(runner, config=config, pr_number=77).comments, flow="pr"
    )


@pytest.mark.parametrize('failure', ['actor', 'page', 'owned-envelope', 'owned-payload', 'owned-sidecar'])
def test_late_evidence_stall_history_failure_stops_before_dispatch(tmp_path, monkeypatch, failure):
    from coding_review_agent_loop import pr_loop, pr_loop_support as support
    from coding_review_agent_loop import pr_round_ingestion as ingestion
    from coding_review_agent_loop import github
    from coding_review_agent_loop.pr_head_sync import PrHeadObservationError
    from coding_review_agent_loop.pr_round_errors import PrRoundHistoryError
    from test_pr_round_ingestion import raw, corruptions

    runner = FakeRunner(claude_outputs=[_coder(1)], codex_outputs=[_review([_tagged()])])
    config = _config(tmp_path)
    original_decision = support._pr_evidence_stall_decision
    original_listing = ingestion.read_complete_comment_listing
    original_actor = ingestion.resolve_authenticated_github_actor
    reached = []
    in_late_read = False

    def actor(*args, **kwargs):
        if in_late_read and failure == 'actor':
            raise AgentLoopError('late actor unavailable')
        return original_actor(*args, **kwargs)

    def listing(*args, **kwargs):
        if in_late_read and failure == 'page':
            return github.UnknownCommentListing('pr:77', 'late incomplete REST page')
        return original_listing(*args, **kwargs)

    def late_decision(*args, **kwargs):
        nonlocal in_late_read
        # Earlier acquisition, review publication and decoding all succeeded.
        records = support.admitted_pr_records(runner, config, pr_number=77)
        assert any(r.metadata.role == 'reviewer' and r.metadata.state == 'blocking' for r in records)
        reached.append(len(runner.comments))
        if failure.startswith('owned-'):
            bad = {'owned-envelope': corruptions()[1], 'owned-payload': corruptions()[2],
                   'owned-sidecar': corruptions()[3]}[failure]
            runner.pr_payload['comments'].append({
                **raw(bad), 'author': {'login': 'coding-review-agent-loop'},
            })
        in_late_read = True
        try:
            return original_decision(*args, **kwargs)
        finally:
            in_late_read = False

    monkeypatch.setattr(ingestion, 'resolve_authenticated_github_actor', actor)
    monkeypatch.setattr(ingestion, 'read_complete_comment_listing', listing)
    monkeypatch.setattr(pr_loop, '_pr_evidence_stall_decision', late_decision)
    expected = PrHeadObservationError if failure in {'actor', 'page'} else PrRoundHistoryError
    with pytest.raises(expected):
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=_plan_context('row-a'))
    assert reached and len(runner.comments) == reached[0]  # no subsequent dispatch publication
    assert _coder_count(runner) == 0
    assert runner.claude_outputs == [_coder(1)]


def test_two_consecutive_evidence_only_reviews_stop_before_the_next_coder_turn(tmp_path):
    """`stall-trigger`, `stall-round-mapping`, `tag-carry-forward`, `stall-row-explanation`."""
    runner = FakeRunner(
        claude_outputs=[_coder(1), _coder(1)],
        codex_outputs=[_review([_tagged()]), _review(carried=["item-1"]), _review(carried=["item-1"])],
    )
    config = _config(tmp_path)
    with pytest.raises(HumanDecisionRequiredError) as stopped:
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a", "row-b"))
    message = str(stopped.value)
    assert HumanDecisionRequiredError.EXIT_CODE == 4
    assert "PR #77 is stalled on evidence only" in message
    assert "`row-a`: canonical-status:" in message
    # Every unsatisfied row is listed with an orchestrator-derived, non-empty explanation.
    assert "`row-b`: canonical-status:" in message
    for line in message.splitlines():
        if line.startswith("- `row-"):
            assert line.split(": ", 1)[1].strip()
    assert "`--pr-evidence-stall-rounds 0`" in message and "signed human decision" in message
    assert _coder_count(runner) == 2  # no third coder turn
    records = _posted_records(runner, config)
    snapshots = {
        r.metadata.evidence_stall["review_round"]: r.metadata.evidence_stall
        for r in records if r.metadata.role == "coder" and r.metadata.evidence_stall
    }
    # Round 1 had no head-bound evidence, rounds 2 and 3 are indexed by the review they classify.
    assert snapshots[1]["qualifies"] is False and "evidence-head-unbound" in snapshots[1]["reasons"]
    assert snapshots[2]["qualifies"] is True and snapshots[2]["unsatisfied_row_ids"] == ["row-a", "row-b"]
    assert 3 not in snapshots
    for record in records:
        if record.metadata.role == "coder" and record.metadata.evidence_stall:
            assert record.metadata.evidence_stall["review_round"] == record.metadata.round_number - 1


def _stall_snapshots(runner, config):
    return {
        r.metadata.evidence_stall["review_round"]: r.metadata.evidence_stall
        for r in _posted_records(runner, config)
        if r.metadata.role == "coder" and r.metadata.evidence_stall
    }


def test_code_finding_round_resets_the_window_so_one_evidence_round_does_not_stop(tmp_path):
    """`stall-window-reset`: round 1 carries a code finding, so round 2 alone is not a stall."""
    runner = FakeRunner(
        claude_outputs=[_coder(1, 2), _coder(2)],
        codex_outputs=[
            _review(["A real code defect in the loader", _tagged()]),
            _review(carried=["item-2"], resolved=["item-1"]),
            _review(resolved=["item-2"]),
        ],
    )
    config = _config(tmp_path)
    assert run_pr_loop(
        runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a")
    ) == 0
    assert _coder_count(runner) == 2
    snapshots = _stall_snapshots(runner, config)
    assert snapshots[1]["qualifies"] is False and "untagged-finding" in snapshots[1]["reasons"]
    assert snapshots[2]["qualifies"] is True


def test_stall_after_a_reset_fires_only_after_k_consecutive_qualifying_rounds(tmp_path):
    runner = FakeRunner(
        claude_outputs=[_coder(1, 2), _coder(2)],
        codex_outputs=[
            _review(["A real code defect in the loader", _tagged()]),
            _review(carried=["item-2"], resolved=["item-1"]),
            _review(carried=["item-2"]),
        ],
    )
    with pytest.raises(HumanDecisionRequiredError):
        run_pr_loop(
            runner, pr_number=77, config=_config(tmp_path), approved_plan_context=_plan_context("row-a")
        )
    assert _coder_count(runner) == 2


def test_k_zero_disables_the_stop_but_still_writes_snapshots(tmp_path):
    """`stall-disabled`."""
    runner = FakeRunner(
        claude_outputs=[_coder(1), _coder(1), _coder(1)],
        codex_outputs=[
            _review([_tagged()]), _review(carried=["item-1"]), _review(carried=["item-1"]),
            _review(resolved=["item-1"]),
        ],
    )
    config = _config(tmp_path, pr_evidence_stall_rounds=0)
    assert run_pr_loop(
        runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a")
    ) == 0
    assert _coder_count(runner) == 3
    snapshots = _stall_snapshots(runner, config)
    assert [snapshots[n]["qualifies"] for n in (1, 2, 3)] == [False, True, True]


def test_rerun_after_the_stop_recomputes_the_same_stop_with_one_audit_per_invocation(tmp_path):
    """`stall-resume`: state comes only from posted records."""
    runner = FakeRunner(
        claude_outputs=[_coder(1), _coder(1)],
        codex_outputs=[_review([_tagged()]), _review(carried=["item-1"]), _review(carried=["item-1"])],
    )
    config = _config(tmp_path)
    context = _plan_context("row-a")
    with pytest.raises(HumanDecisionRequiredError) as first:
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=context)
    coders_after_first = _coder_count(runner)
    runner.codex_outputs.append(_review(carried=["item-1"]))
    with pytest.raises(HumanDecisionRequiredError) as second:
        run_pr_loop(runner, pr_number=77, config=_config(tmp_path), approved_plan_context=context)
    assert str(first.value) == str(second.value)
    assert _coder_count(runner) == coders_after_first
    assert len(_hd_diagnostics(runner)) == 2
    assert all("stalled on evidence only" in body for body in _hd_diagnostics(runner))


def test_changed_approved_matrix_identity_unbinds_evidence_and_resets_the_window(tmp_path):
    """`stall-matrix-identity`: same row IDs, different approved matrix."""
    runner = FakeRunner(
        claude_outputs=[_coder(1), _coder(1), _coder(1)],
        codex_outputs=[_review([_tagged()]), _review(carried=["item-1"]), _review(carried=["item-1"])],
    )
    config = _config(tmp_path)
    with pytest.raises(HumanDecisionRequiredError):
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a"))
    changed = _plan_context("row-a")
    matrix = dict(changed.risk_test_matrix_payload)
    matrix["important_exclusions"] = ["A newly approved exclusion changes the matrix identity."]
    matrix_obj = parse_risk_test_matrix(matrix)
    identity = risk_test_matrix_identity(matrix_obj)
    assert identity != changed.risk_test_matrix_identity
    other = execution_policy.make_approved_plan_context(
        "Approved plan.\n\n" + render_risk_test_matrix_section(matrix_obj),
        source_locator="test approved plan",
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix_obj.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    runner.codex_outputs.extend([_review(carried=["item-1"]), _review(resolved=["item-1"])])
    coders_before = _coder_count(runner)
    # The recorded evidence belongs to the old matrix, so the head is unbound under the new one.
    assert run_pr_loop(runner, pr_number=77, config=_config(tmp_path), approved_plan_context=other) in (0,)
    assert _coder_count(runner) > coders_before


def test_failing_check_first_seen_on_the_dispatch_path_disqualifies_the_round(tmp_path):
    """`stall-negative`: the board is fetched after the review, with no prior CI obligation."""
    runner = FakeRunner(
        claude_outputs=[_coder(1, 2)] * 4,
        codex_outputs=[_review([_tagged()])] + [_review(carried=["item-1", "item-2"])] * 5,
        pr_check_runs_payload={"check_runs": [{"name": "test", "status": "completed", "conclusion": "failure"}]},
    )
    with pytest.raises(AgentLoopError) as raised:
        run_pr_loop(
            runner, pr_number=77, config=_config(tmp_path, max_rounds=4),
            approved_plan_context=_plan_context("row-a"),
        )
    assert not isinstance(raised.value, HumanDecisionRequiredError)
    assert _coder_count(runner) == 3


def test_untagged_blockers_never_stall(tmp_path):
    runner = FakeRunner(
        claude_outputs=[_coder(1)] * 3,
        codex_outputs=[_review(["Plain finding"]), _review(carried=["item-1"]), _review(carried=["item-1"]), _review(resolved=["item-1"])],
    )
    assert run_pr_loop(
        runner, pr_number=77, config=_config(tmp_path), approved_plan_context=_plan_context("row-a")
    ) == 0


def test_final_allowed_round_takes_the_existing_round_limit_exit(tmp_path):
    """`stall-precedence`: the round-limit exit runs before the stall decision."""
    runner = FakeRunner(
        claude_outputs=[_coder(1)] * 2,
        codex_outputs=[_review([_tagged()]), _review(carried=["item-1"]), _review(carried=["item-1"])],
    )
    with pytest.raises(AgentLoopError) as raised:
        run_pr_loop(
            runner, pr_number=77, config=_config(tmp_path, max_rounds=3),
            approved_plan_context=_plan_context("row-a"),
        )
    assert not isinstance(raised.value, HumanDecisionRequiredError)
    assert "blocking issues after round 3" in str(raised.value)


def test_stall_helper_is_not_called_on_the_merge_conflict_path(tmp_path, monkeypatch):
    """`stall-precedence`: a conflicted round skips the stall and census helpers.

    Its only check read is the context-only prompt snapshot (#2278)."""
    import coding_review_agent_loop.pr_loop as pr_loop_module

    def _unexpected(*args, **kwargs):
        raise AssertionError("stall decision must not run on the merge-conflict path")

    monkeypatch.setattr(pr_loop_module, "_pr_evidence_stall_decision", _unexpected)
    monkeypatch.setattr(pr_loop_module, "census_only_stop_decision", _unexpected)
    old_head = "6367c48dd193d56ea7b0baad25b19455e529f5ee"
    real_checks = pr_loop_module.get_pr_checks

    def _checks(runner, *, config, metadata, **kwargs):
        board = real_checks(runner, config=config, metadata=metadata, **kwargs)
        if metadata.head_sha != old_head:
            return board
        failed = dataclasses.replace(board.passing[0], name="unit-tests", status="failure")
        return dataclasses.replace(board, state="failing", failing=(failed,), passing=())

    monkeypatch.setattr(pr_loop_module, "get_pr_checks", _checks)
    runner = FakeRunner(
        claude_outputs=["Resolved the conflict.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude"],
        codex_outputs=[_review(resolved=[])],
        mergeability_payloads=[
            {"mergeable": "CONFLICTING", "mergeStateStatus": "DIRTY", "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee", "baseRefName": "main"},
        ],
    )
    assert run_pr_loop(
        runner, pr_number=77, config=_config(tmp_path), approved_plan_context=_plan_context("row-a")
    ) == 0
    # The conflicted round read one check board before its conflict-resolution coder
    # turn, and the failure on it reached only the prompt.
    commands = [cmd for cmd, _cwd in runner.commands]
    first_coder = next(i for i, cmd in enumerate(commands) if cmd[:1] == ["claude"])
    check_calls = [
        cmd for cmd in commands[:first_coder]
        if cmd[:2] == ["gh", "api"] and cmd[2].endswith(("/check-runs", "/status"))
    ]
    assert [cmd[2].rsplit("/", 1)[1] for cmd in check_calls] == ["check-runs", "status"]
    assert "unit-tests (failure)" in "\n".join(commands[first_coder])


def test_no_applicable_matrix_never_calls_the_helper_history_fetch(tmp_path):
    runner = FakeRunner(
        claude_outputs=[_coder(1)] * 2,
        codex_outputs=[_review(["Plain finding"]), _review(resolved=["item-1"])],
    )
    config = _config(tmp_path)
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    assert not _stall_snapshots(runner, config)


def test_stall_rounds_flag_defaults_validates_and_parses(tmp_path):
    assert make_config(tmp_path).pr_evidence_stall_rounds == 2
    assert make_config(tmp_path, pr_evidence_stall_rounds=0).pr_evidence_stall_rounds == 0
    for invalid in (-1, True, 1.5, "2"):
        with pytest.raises(AgentLoopError, match="--pr-evidence-stall-rounds must be"):
            make_config(tmp_path, pr_evidence_stall_rounds=invalid)
    base = [
        "pr", "77", "--repo", "OWNER/REPO", "--reviewer", "codex",
        "--codex-dir", str(tmp_path / "codex"), "--dangerous-agent-permissions",
    ]
    parser = build_parser()
    assert parser.parse_args(base).pr_evidence_stall_rounds is None
    assert config_from_args(parser.parse_args(base), FakeRunner()).pr_evidence_stall_rounds == 2
    parsed = parser.parse_args([*base, "--pr-evidence-stall-rounds", "0"])
    assert config_from_args(parsed, FakeRunner()).pr_evidence_stall_rounds == 0
    with pytest.raises(AgentLoopError, match="--pr-evidence-stall-rounds must be"):
        config_from_args(parser.parse_args([*base, "--pr-evidence-stall-rounds", "-1"]), FakeRunner())


# --- workflow-level coverage for the remaining matrix transitions -----------

import dataclasses  # noqa: E402

import coding_review_agent_loop.evidence_stall as evidence_stall_module  # noqa: E402
import coding_review_agent_loop.pr_loop as pr_loop_module  # noqa: E402
from coding_review_agent_loop.protocol_risk import (
    PostAuthClaimDiagnostic,
)
from coding_review_agent_loop.protocol_common import (
    TestObservationCitation as _Citation,
)
from coding_review_agent_loop.round_transport import decode_mapping, encode_mapping  # noqa: E402
from coding_review_agent_loop.unresolved_items import _upsert_machine_obligation  # noqa: E402

_FAILING_RUNS = {"check_runs": [{"name": "test", "status": "completed", "conclusion": "failure"}]}
_GREEN_RUNS = {"check_runs": [{"name": "test", "status": "completed", "conclusion": "success"}]}
_STALLED_RUNS = {
    "check_runs": [{
        "name": "test", "status": "queued", "conclusion": None,
        "created_at": "2020-01-01T00:00:00Z", "started_at": None,
    }]
}


def _spy_classifier(monkeypatch):
    """Record every real classification the dispatch path performs."""
    calls = []
    real = evidence_stall_module.classify_round

    def spy(**kwargs):
        snapshot = real(**kwargs)
        calls.append((kwargs, snapshot))
        return snapshot

    monkeypatch.setattr(evidence_stall_module, "classify_round", spy)
    return calls


def _shape_evidence(monkeypatch, plans):
    """Post-process the real follow-up derivation, one plan per coder turn.

    A plan maps row_id -> (status, diagnostic codes); ``"absent"`` drops the
    matrix evidence from the coder record entirely.  The real derivation still
    runs and binds the record to the authenticated head.
    """
    real = pr_loop_module._derive_authenticated_risk_evidence_for_coder
    remaining = list(plans)

    def derive(*args, **kwargs):
        parsed, result = real(*args, **kwargs)
        plan = remaining.pop(0) if remaining else None
        if plan is None or parsed.risk_test_matrix_evidence is None:
            return parsed, result
        if plan == "absent":
            return dataclasses.replace(
                parsed, risk_test_matrix_evidence=None, risk_test_matrix_diagnostics=()
            ), result
        rows = []
        diagnostics = []
        for row in parsed.risk_test_matrix_evidence.rows:
            status, codes = plan.get(row.row_id, (row.status, ()))
            if status == "verified":
                row = dataclasses.replace(
                    row, status="verified",
                    test_identifiers=("tests/test_x.py::test_row",), test_locations=("tests/test_x.py",),
                    workflow_path_claim="agent-loop pr", outcome_assertions=("ok",),
                    forbidden_effect_assertions=("none",),
                    evidence_citations=(_Citation("pytest", "receipt-1", "current-result"),),
                )
            else:
                row = dataclasses.replace(row, status=status, evidence_citations=())
            rows.append(row)
            diagnostics.extend(PostAuthClaimDiagnostic(row.row_id, code, f"{code} detail") for code in codes)
        evidence = dataclasses.replace(parsed.risk_test_matrix_evidence, rows=tuple(rows))
        return dataclasses.replace(
            parsed, risk_test_matrix_evidence=evidence, risk_test_matrix_diagnostics=tuple(diagnostics)
        ), result

    monkeypatch.setattr(pr_loop_module, "_derive_authenticated_risk_evidence_for_coder", derive)


def _inject_obligation(monkeypatch, kind, *, at_rounds):
    """Add a real machine obligation to the reconciled ledger at chosen rounds."""
    real = pr_loop_module._pr_evidence_stall_decision

    def decide(*args, **kwargs):
        if kwargs["round_number"] in at_rounds:
            kwargs["open_items"] = _upsert_machine_obligation(
                kwargs["open_items"], item_number=90, kind=kind,
                source_round=kwargs["round_number"], text=f"Open {kind} obligation.",
                failed_head_sha=kwargs["head_sha"],
            )
        return real(*args, **kwargs)

    monkeypatch.setattr(pr_loop_module, "_pr_evidence_stall_decision", decide)


def _evidence_only_runner(reviews, coders, **kwargs):
    return FakeRunner(
        claude_outputs=[_coder(1)] * coders,
        codex_outputs=[_review([_tagged()])] + [_review(carried=["item-1"])] * (reviews - 1),
        **kwargs,
    )


def _checks_switch(monkeypatch, runner, payloads_by_review):
    """Serve a different check board once the given number of reviews were consumed."""
    real = pr_loop_module.get_pr_checks
    total = len(runner.codex_outputs)

    def fetch(*args, **kwargs):
        consumed = total - len(runner.codex_outputs)
        runner.pr_check_runs_payload = payloads_by_review.get(consumed, _GREEN_RUNS)
        return real(*args, **kwargs)

    monkeypatch.setattr(pr_loop_module, "get_pr_checks", fetch)


def test_infrastructure_stalled_check_on_the_dispatch_fetch_disqualifies(tmp_path, monkeypatch):
    """`stall-negative`: an infrastructure-stalled board is never an evidence-only round."""
    calls = _spy_classifier(monkeypatch)
    runner = _evidence_only_runner(4, 3, pr_check_runs_payload=_STALLED_RUNS)
    with pytest.raises(AgentLoopError) as raised:
        run_pr_loop(
            runner, pr_number=77, config=_config(tmp_path, max_rounds=4),
            approved_plan_context=_plan_context("row-a"),
        )
    assert not isinstance(raised.value, HumanDecisionRequiredError)
    assert _coder_count(runner) == 3
    assert len(calls) == 3
    for kwargs, snapshot in calls:
        assert kwargs["checks"] is not None and kwargs["checks"].infrastructure_stalls
        assert "checks-failing" in snapshot.reasons and not snapshot.qualifies


def test_failing_check_reconciled_into_a_ci_obligation_is_seen_by_the_classifier(tmp_path, monkeypatch):
    """`stall-negative`: the classifier sees both the failing board and the new CI obligation."""
    calls = _spy_classifier(monkeypatch)
    runner = FakeRunner(
        claude_outputs=[_coder(1, 2)] * 4,
        codex_outputs=[_review([_tagged()])] + [_review(carried=["item-1", "item-2"])] * 5,
        pr_check_runs_payload=_FAILING_RUNS,
    )
    with pytest.raises(AgentLoopError) as raised:
        run_pr_loop(
            runner, pr_number=77, config=_config(tmp_path, max_rounds=4),
            approved_plan_context=_plan_context("row-a"),
        )
    assert not isinstance(raised.value, HumanDecisionRequiredError)
    assert _coder_count(runner) == 3
    for kwargs, snapshot in calls:
        assert kwargs["checks"].failing
        assert any(
            item.is_machine_obligation and item.obligation_kind == "github-pr-checks"
            for item in kwargs["open_items"]
        )
        assert {"checks-failing", "machine-obligation-open"} <= set(snapshot.reasons)


@pytest.mark.parametrize("kind", ["github-pr-checks", "managed-exact-head-ci", "alembic-migration"])
def test_open_non_evidence_machine_obligation_suppresses_the_stop(tmp_path, monkeypatch, kind):
    """`stall-negative`: a preexisting CI, managed-CI, or migration obligation disqualifies."""
    calls = _spy_classifier(monkeypatch)
    _inject_obligation(monkeypatch, kind, at_rounds={2, 3})
    runner = _evidence_only_runner(4, 3)
    with pytest.raises(AgentLoopError) as raised:
        run_pr_loop(
            runner, pr_number=77, config=_config(tmp_path, max_rounds=4),
            approved_plan_context=_plan_context("row-a"),
        )
    assert not isinstance(raised.value, HumanDecisionRequiredError)
    assert _coder_count(runner) == 3
    by_round = {kwargs["review_round"]: (kwargs, snap) for kwargs, snap in calls}
    for review_round in (2, 3):
        kwargs, snapshot = by_round[review_round]
        assert any(item.obligation_kind == kind for item in kwargs["open_items"])
        assert snapshot.reasons == ("machine-obligation-open",)


def test_changed_canonical_row_set_resets_the_window(tmp_path, monkeypatch):
    """`stall-negative` / `stall-trigger`: a changed unsatisfied-row set restarts the count."""
    _shape_evidence(monkeypatch, [
        {"row-a": ("stale/unverified", ()), "row-b": ("stale/unverified", ())},
        {"row-a": ("stale/unverified", ()), "row-b": ("verified", ())},
        {"row-a": ("stale/unverified", ()), "row-b": ("verified", ())},
    ])
    runner = _evidence_only_runner(4, 3)
    config = _config(tmp_path)
    with pytest.raises(HumanDecisionRequiredError) as stopped:
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a", "row-b"))
    # Review 2 saw {a, b}; review 3 saw {a}: no stop; review 4 repeated {a}: stop.
    assert _coder_count(runner) == 3
    snapshots = _stall_snapshots(runner, config)
    assert snapshots[2]["unsatisfied_row_ids"] == ["row-a", "row-b"]
    assert snapshots[3]["unsatisfied_row_ids"] == ["row-a"] and snapshots[3]["qualifies"] is True
    message = str(stopped.value)
    assert "`row-a`" in message and "`row-b`" not in message


def test_tag_naming_a_row_that_became_verified_is_an_ordinary_finding(tmp_path, monkeypatch):
    """`tag-verified-row`: on the dispatch path the tag cannot hide the finding.

    The evidence stall never qualifies, so the persisting finding stays an
    ordinary blocker up to the round limit.
    """
    _shape_evidence(monkeypatch, [{"row-a": ("verified", ()), "row-b": ("stale/unverified", ())}] * 3)
    calls = _spy_classifier(monkeypatch)
    runner = _evidence_only_runner(4, 3)
    with pytest.raises(AgentLoopError) as raised:
        run_pr_loop(
            runner, pr_number=77,
            config=_config(tmp_path, max_rounds=4),
            approved_plan_context=_plan_context("row-a", "row-b"),
        )
    # Every coder turn moved the head, so neither the evidence stall nor the
    # no-progress stop (#2097) owns it: the round limit is reached.
    message = str(raised.value)
    assert not isinstance(raised.value, HumanDecisionRequiredError)
    assert "is stalled on evidence only" not in message
    assert _coder_count(runner) == 3
    later = [snap for kwargs, snap in calls if kwargs["review_round"] >= 2]
    assert later and all(
        "tag-names-satisfied-row" in snap.reasons and not snap.qualifies
        and snap.unsatisfied_row_ids == ("row-b",)
        for snap in later
    )


def test_head_matched_record_without_matrix_evidence_never_qualifies(tmp_path, monkeypatch):
    """`tag-verified-row`: absent evidence is never read as every row unverified."""
    _shape_evidence(monkeypatch, ["absent"] * 3)
    calls = _spy_classifier(monkeypatch)
    runner = _evidence_only_runner(4, 3)
    config = _config(tmp_path, max_rounds=4)
    with pytest.raises(AgentLoopError) as raised:
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a"))
    # No usable row set: the stall cannot own the tagged finding.
    message = str(raised.value)
    assert not isinstance(raised.value, HumanDecisionRequiredError)
    assert "is stalled on evidence only" not in message
    assert _coder_count(runner) == 3
    later = [snap for kwargs, snap in calls if kwargs["review_round"] >= 2]
    assert len(later) == 2 and all(
        "evidence-absent" in snap.reasons and not snap.qualifies for snap in later
    )
    assert all(snap.unsatisfied_row_ids == () for snap in later)


def test_row_explanation_from_a_head_race_downgrade_lists_every_row(tmp_path, monkeypatch):
    """`stall-row-explanation`: only the first downgraded row carries the race diagnostic."""
    race = {
        "row-a": ("stale/unverified", ("head-changed-during-correction",)),
        "row-b": ("stale/unverified", ()),
    }
    _shape_evidence(monkeypatch, [race, race])
    runner = _evidence_only_runner(3, 2)
    config = _config(tmp_path)
    with pytest.raises(HumanDecisionRequiredError) as stopped:
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a", "row-b"))
    lines = {
        line.split("`")[1]: line.split(": ", 1)[1]
        for line in str(stopped.value).splitlines() if line.startswith("- `row-")
    }
    assert lines == {
        "row-a": "canonical-status:stale/unverified, head-changed-during-correction",
        "row-b": "canonical-status:stale/unverified",
    }
    # The diagnostic was read from the posted, head-bound coder record.
    coder = [r for r in _posted_records(runner, config) if r.metadata.role == "coder"][-1]
    assert [d["row_id"] for d in coder.metadata.risk_test_matrix_diagnostics] == ["row-a"]
    assert _coder_count(runner) == 2


def test_k3_replay_stops_exactly_at_the_third_consecutive_qualifying_review(tmp_path):
    """`stall-round-mapping` at K=3 through real posted records, then resume."""
    runner = _evidence_only_runner(4, 3)
    config = _config(tmp_path, pr_evidence_stall_rounds=3)
    context = _plan_context("row-a")
    with pytest.raises(HumanDecisionRequiredError) as first:
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=context)
    assert _coder_count(runner) == 3  # reviews 2, 3, 4 qualify; stop before coder 4
    records = [r for r in _posted_records(runner, config) if r.metadata.role == "coder"]
    assert [
        (r.metadata.round_number, r.metadata.evidence_stall["review_round"], r.metadata.evidence_stall["qualifies"])
        for r in records
    ] == [(2, 1, False), (3, 2, True), (4, 3, True)]
    runner.codex_outputs.append(_review(carried=["item-1"]))
    with pytest.raises(HumanDecisionRequiredError) as second:
        run_pr_loop(
            runner, pr_number=77, config=_config(tmp_path, pr_evidence_stall_rounds=3),
            approved_plan_context=context,
        )
    assert str(first.value) == str(second.value)
    assert _coder_count(runner) == 3


def _rewrite_posted_snapshot(runner, review_round, mutate):
    for comment in runner.pr_payload["comments"]:
        body = comment.get("body") if isinstance(comment, dict) else None
        if not isinstance(body, str) or "AGENT_LOOP_META: " not in body:
            continue
        head, rest = body.split("AGENT_LOOP_META: ", 1)
        encoded, tail = rest.split(" -->", 1)
        payload = decode_mapping(encoded)
        stall = payload.get("evidence_stall")
        if payload.get("role") == "coder" and isinstance(stall, dict) and stall.get("review_round") == review_round:
            mutate(payload)
            comment["body"] = head + "AGENT_LOOP_META: " + encode_mapping(payload) + " -->" + tail
            return
    raise AssertionError(f"no posted snapshot for review round {review_round}")


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda payload: payload.pop("evidence_stall"), id="missing"),
        pytest.param(lambda payload: payload["evidence_stall"].update(review_round=7), id="misnumbered"),
        pytest.param(
            lambda payload: payload["evidence_stall"].update(reasons=["checks-failing"]),
            id="contradictory",
        ),
    ],
)
def test_k3_replay_resets_at_a_missing_or_invalid_posted_snapshot(tmp_path, mutate):
    """`stall-window-reset` / `stall-round-mapping`: corrupt history ends the window walk."""
    runner = _evidence_only_runner(4, 3)
    context = _plan_context("row-a")
    config = _config(tmp_path, max_rounds=4, pr_evidence_stall_rounds=0)
    with pytest.raises(AgentLoopError):
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=context)
    assert _coder_count(runner) == 3
    _rewrite_posted_snapshot(runner, 2, mutate)
    # Review 4 + reviews 3 and 2 would be three; the corrupt round 2 ends the walk.
    runner.codex_outputs.extend([_review(carried=["item-1"]), _review(carried=["item-1"])])
    runner.claude_outputs.extend([_coder(1)])
    with pytest.raises(HumanDecisionRequiredError):
        run_pr_loop(
            runner, pr_number=77, config=_config(tmp_path, max_rounds=8, pr_evidence_stall_rounds=3),
            approved_plan_context=context,
        )
    assert _coder_count(runner) == 4  # one more coder turn before reviews 3, 4, 5 fill the window


@pytest.mark.parametrize("disqualifier", ["stalled-check", "machine-obligation"])
def test_k3_window_restarts_after_a_round_disqualified_by_a_check_or_obligation(
    tmp_path, monkeypatch, disqualifier
):
    """`stall-window-reset` at K=3: review 3 is disqualified, so the stop waits for 4, 5, 6."""
    runner = _evidence_only_runner(6, 5)
    if disqualifier == "stalled-check":
        # A real dispatch-path fetch returns an infrastructure-stalled board for
        # review 3 only; it disqualifies the round without leaving an obligation.
        _checks_switch(monkeypatch, runner, {3: _STALLED_RUNS})
    else:
        _inject_obligation(monkeypatch, "alembic-migration", at_rounds={3})
    config = _config(tmp_path, pr_evidence_stall_rounds=3)
    with pytest.raises(HumanDecisionRequiredError):
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a"))
    assert _coder_count(runner) == 5
    snapshots = _stall_snapshots(runner, config)
    assert [snapshots[n]["qualifies"] for n in (1, 2, 3, 4, 5)] == [False, True, False, True, True]
    expected = "checks-failing" if disqualifier == "stalled-check" else "machine-obligation-open"
    assert expected in snapshots[3]["reasons"]


def _spy_decision(monkeypatch):
    """Record the review rounds that reach the stall decision on the dispatch path."""
    rounds = []
    real = pr_loop_module._pr_evidence_stall_decision

    def decide(*args, **kwargs):
        rounds.append(kwargs["round_number"])
        return real(*args, **kwargs)

    monkeypatch.setattr(pr_loop_module, "_pr_evidence_stall_decision", decide)
    return rounds


def _forbidden_side_effects(commands):
    return [
        cmd for cmd in commands
        if cmd[:2] == ["git", "push"]
        or cmd[:3] == ["gh", "pr", "merge"]
        or (cmd[:3] == ["gh", "pr", "review"] and "--approve" in cmd)
    ]


def test_stall_stop_dispatches_no_coder_push_or_approval_after_the_final_review(tmp_path, monkeypatch):
    """`stall-trigger`: forbidden effects at the stop, asserted on recorded commands."""
    rounds = _spy_decision(monkeypatch)
    runner = _evidence_only_runner(3, 2)
    config = _config(tmp_path)
    with pytest.raises(HumanDecisionRequiredError):
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a"))
    commands = [cmd for cmd, _cwd in runner.commands]
    last_review = max(i for i, cmd in enumerate(commands) if cmd[:1] == ["codex"])
    after = commands[last_review + 1:]
    assert not any(cmd[:1] == ["claude"] for cmd in after)
    assert not _forbidden_side_effects(commands)
    assert rounds == [1, 2, 3]
    # The stopping round wrote no coder record of its own.
    assert max(_stall_snapshots(runner, config)) == 2


def test_all_approved_board_finishes_before_any_stall_decision(tmp_path, monkeypatch):
    """`stall-precedence`: approval wins although the previous round qualified."""
    rounds = _spy_decision(monkeypatch)
    runner = FakeRunner(
        claude_outputs=[_coder(1)] * 2,
        codex_outputs=[_review([_tagged()]), _review(carried=["item-1"]), _review(resolved=["item-1"])],
    )
    config = _config(tmp_path)
    assert run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a")) == 0
    assert rounds == [1, 2]
    assert _stall_snapshots(runner, config)[2]["qualifies"] is True


def test_live_evidence_freeze_takes_precedence_and_a_frozen_rerun_never_reaches_the_stall(
    tmp_path, monkeypatch
):
    """`stall-precedence`: no stall stop at a frozen head."""
    from pr_loop_test_helpers import _EVIDENCE_TEXT, _evidence_review

    rounds = _spy_decision(monkeypatch)
    runner = FakeRunner(
        claude_outputs=[_coder(1)],
        codex_outputs=[
            _evidence_review(state="blocking", blocking=[_tagged()], evidence=[_EVIDENCE_TEXT]),
            _evidence_review(state="blocking", dispositions=[
                {"item_id": "item-1", "disposition": "resolved"},
                {"item_id": "item-2", "disposition": "blocking", "note": "No signed evidence yet."},
            ]),
        ],
    )
    config = _config(tmp_path)
    context = _plan_context("row-a")
    with pytest.raises(HumanDecisionRequiredError) as frozen:
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=context)
    assert "frozen at head" in str(frozen.value)
    assert "stalled on evidence only" not in str(frozen.value)
    assert rounds == [1]
    coders = _coder_count(runner)
    with pytest.raises(HumanDecisionRequiredError) as rerun:
        run_pr_loop(runner, pr_number=77, config=_config(tmp_path), approved_plan_context=context)
    assert "stalled on evidence only" not in str(rerun.value)
    assert rounds == [1]
    assert _coder_count(runner) == coders


def test_reraised_duplicate_is_a_new_item_with_its_own_tag_and_the_original_keeps_its_tag(
    tmp_path, monkeypatch
):
    """`tag-carry-forward`: a duplicate raise is a new item; neither item borrows the other's tag."""
    calls = _spy_classifier(monkeypatch)
    text = "Capture an admissible passing test observation for the rows"
    runner = FakeRunner(
        claude_outputs=[_coder(1), _coder(1, 2), _coder(1, 2)],
        codex_outputs=[
            _review([_tagged(text)]),
            # The reviewer carries item-1 and raises the same text again, untagged.
            _review([text], carried=["item-1"]),
            _review(carried=["item-1", "item-2"]),
            _review(resolved=["item-1", "item-2"]),
        ],
    )
    config = _config(tmp_path)
    assert run_pr_loop(
        runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a")
    ) == 0
    by_round = {kwargs["review_round"]: kwargs for kwargs, _snap in calls}
    for review_round in (2, 3):
        tags = {
            item.item_id: item.evidence_row_ids
            for item in by_round[review_round]["open_items"] if not item.is_machine_obligation
        }
        assert tags == {"item-1": ("row-a",), "item-2": ()}
    snapshots = _stall_snapshots(runner, config)
    # The untagged duplicate is an ordinary finding, so no round qualifies.
    assert all(
        not snapshots[n]["qualifies"] and "untagged-finding" in snapshots[n]["reasons"]
        for n in (2, 3)
    )
    # Replay from posted records keeps the same two items and tags.
    coder = [r for r in _posted_records(runner, config) if r.metadata.role == "coder"][-1]
    assert {
        item.item_id: item.evidence_row_ids
        for item in coder.metadata.prior_items if not item.is_machine_obligation
    } == {"item-1": ("row-a",), "item-2": ()}


# --- #1627: unchanged-head follow-ups authenticate against the current head --

from types import SimpleNamespace  # noqa: E402

import coding_review_agent_loop.response_validation as response_validation_module  # noqa: E402
from coding_review_agent_loop.agent_failure import ValidatedAgentResponse  # noqa: E402
from coding_review_agent_loop.local_test_evidence import (  # noqa: E402
    LocalTestObservation,
    TreeAttribution,
)
from coding_review_agent_loop.protocol import validate_structured_coder_followup  # noqa: E402


def _receipt(turn_id, head="6367c48dd193d56ea7b0baad25b19455e529f5ee"):
    return LocalTestObservation(
        command=("python3", "-m", "pytest", "tests/test_row_a.py", "-q"),
        outcome="passed",
        provenance="parent-observed",
        receipt_id=f"receipt-{turn_id}",
        execution_ref=f"{turn_id}:observation-1",
        turn_id=turn_id,
        normalized_command="python3 -m pytest tests/test_row_a.py -q",
        attribution=TreeAttribution(
            state="current-head", head=head, tracked_digest="tree-current", stable=True,
        ),
        environment_state="not-compared",
        wrapper_bootstrap="verified",
        inner_exec="started",
        suite_start="verified",
    )


def _citing_followup(turn_id, plan_context, *, addressed, remaining, receipt_head):
    receipt = _receipt(turn_id, head=receipt_head)
    raw = structured_coder_followup(
        addressed_items=list(addressed), remaining_items=list(remaining),
        summary="Re-ran the row tests.",
    )
    payload, end = json.JSONDecoder().raw_decode(raw)
    payload["risk_test_matrix_claims"] = [{
        "row_id": "row-a", "execution_refs": [receipt.execution_ref],
        "test_identifiers": ["tests/test_row_a.py::test_row_a"],
        "test_locations": ["tests/test_row_a.py"],
        "workflow_path_claim": "agent-loop pr follow-up",
        "outcome_assertions": ["The row test passed."],
        "forbidden_effect_assertions": ["No stale head was merged."],
        "caveats": [], "test_level": "integration",
    }]
    text = json.dumps(payload) + raw[end:]
    parsed = validate_structured_coder_followup(
        text, required_architecture_impact_contract=1,
        delivered_risk_test_matrix=plan_context.risk_test_matrix_payload,
        delivered_risk_test_matrix_identity=plan_context.risk_test_matrix_identity,
        required_risk_test_matrix_contract=1,
        delivered_risk_test_matrix_row_ids=plan_context.risk_test_matrix_expected_row_ids,
        execution_catalog=(receipt,),
    )
    assert parsed is not None
    return ValidatedAgentResponse(
        text=text, session_id="coder-session", marker_value=parsed,
        acquisition_test_turn_id=turn_id, acquisition_test_observations=(receipt,),
    )


def _run_followups(tmp_path, monkeypatch, *, reviews, turns, expected_error=None):
    """Drive run_pr_loop with scripted coder turns.

    Each turn is ``(addressed, remaining, pushed_head, receipt_head)``:
    ``pushed_head=None`` leaves the PR head unchanged (nothing pushed), and
    the turn cites one passing receipt attributed to ``receipt_head``.  The
    assigned checkout is clean at whatever the PR head is after the turn.
    With ``expected_error`` the loop must raise it; the raised exception is
    returned in place of the exit code.
    """
    plan_context = _plan_context("row-a")
    runner = FakeRunner(codex_outputs=list(reviews))
    config = _config(tmp_path)
    remaining_turns = list(enumerate(turns, start=1))
    real_validated_agent = pr_loop_module._run_validated_agent

    def current_head():
        return runner.pr_payload.get("headRefOid") or "6367c48dd193d56ea7b0baad25b19455e529f5ee"

    def fake_validated_agent(*args, **kwargs):
        if kwargs.get("role") != "coder":
            return real_validated_agent(*args, **kwargs)
        number, (addressed, remaining, pushed_head, receipt_head) = remaining_turns.pop(0)
        if pushed_head is not None:
            runner.pr_payload["headRefOid"] = pushed_head
        runner.simulate_agent_turn(config, config.claude_dir, head=pushed_head)
        return _citing_followup(
            f"coder-turn-{number}", plan_context,
            addressed=addressed, remaining=remaining, receipt_head=receipt_head,
        )

    monkeypatch.setattr(pr_loop_module, "_run_validated_agent", fake_validated_agent)
    monkeypatch.setattr(
        response_validation_module,
        "stable_tracked_tree_snapshot",
        lambda _workdir: SimpleNamespace(
            head=current_head(), tracked_digest="tree-current",
            complete=True, stable=True, status_clean=True,
        ),
    )
    monkeypatch.setattr(pr_loop_module, "_read_assigned_workdir_head", lambda *_a, **_k: current_head())
    # The fake snapshot carries no file digests; keep the receipts' recorded
    # attribution so only the builder's head and tree proofs decide admission.
    monkeypatch.setattr(
        response_validation_module,
        "reconcile_test_observations",
        lambda observations, **_kwargs: SimpleNamespace(observations=tuple(observations), clearing_passes=()),
    )
    if expected_error is None:
        result = run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=plan_context)
    else:
        with pytest.raises(expected_error) as raised:
            run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=plan_context)
        result = raised.value
    coder_records = {
        record.metadata.round_number: record.metadata
        for record in _posted_records(runner, config) if record.metadata.role == "coder"
    }
    return result, runner, config, coder_records


def _row_evidence(metadata, row_id="row-a"):
    rows = metadata.risk_test_matrix_evidence["rows"]
    return next(row for row in rows if row["row_id"] == row_id)


def _codes(metadata, code):
    return [d for d in metadata.risk_test_matrix_diagnostics if d.get("code") == code]


def _assert_verified(metadata):
    row = _row_evidence(metadata)
    assert row["status"] == "verified"
    assert row["evidence_citations"]
    assert not _codes(metadata, "checkout-head-mismatch")


def test_citation_only_followup_at_unchanged_head_verifies_and_never_stalls(tmp_path, monkeypatch):
    """Issue #1338 `pr-loop-evidence-only-no-stall`, kept under #1627.

    Turn 1 pushes a fix but cites a receipt from the old head, leaving row-a
    unsatisfied; turn 2 pushes nothing and re-runs the row at the head it
    already has, so the third review sees a verified row and never stalls.
    """
    result, runner, config, coder_records = _run_followups(
        tmp_path, monkeypatch,
        reviews=[
            _review([_tagged()]),
            _review(carried=["item-1"]),
            _review(carried=["item-1"]),
            _review(resolved=["item-1"]),
        ],
        turns=[
            (["item-1"], [], "2f36b5091671a29e8f73e18a3723e66714617f9e", "6367c48dd193d56ea7b0baad25b19455e529f5ee"),
            (["item-1"], [], None, "2f36b5091671a29e8f73e18a3723e66714617f9e"),
            (["item-1"], [], "a586f3aaed927059bbbfa9c6644835ed18f87874", "a586f3aaed927059bbbfa9c6644835ed18f87874"),
        ],
    )

    assert result == 0
    # The moved head rejects the old-head receipt by its own attribution.
    assert _row_evidence(coder_records[2])["status"] != "verified"
    assert _codes(coder_records[2], "head-mismatch")
    assert not _codes(coder_records[2], "checkout-head-mismatch")
    _assert_verified(coder_records[3])
    snapshots = _stall_snapshots(runner, config)
    assert snapshots[2]["qualifies"] is True
    # The next review sees the verified row, so the stall window does not fill.
    assert snapshots[3]["qualifies"] is False
    assert "no-unsatisfied-rows" in snapshots[3]["reasons"]


def test_untagged_finding_evidence_only_followup_at_unchanged_head_verifies(tmp_path, monkeypatch):
    """Issue #1627 `unchanged-head-untagged-verified` (the #1747 shape).

    An ordinary reviewer finding with no ``evidence_row_ids`` asks for
    admissible observations.  The coder re-runs the row at the head it
    already has and pushes nothing; the receipt from the clean checkout at
    that exact head is verified, whatever the finding's wording or tags.
    """
    result, _runner, _config_, coder_records = _run_followups(
        tmp_path, monkeypatch,
        reviews=[
            _review([
                "Provide admissible passing test observations for the risk-matrix rows; "
                "do not change code just to move the SHA."
            ]),
            _review(resolved=["item-1"]),
        ],
        turns=[(["item-1"], [], None, "6367c48dd193d56ea7b0baad25b19455e529f5ee")],
    )

    assert result == 0
    assert len(coder_records) == 1
    (metadata,) = coder_records.values()
    _assert_verified(metadata)
    assert not _codes(metadata, "head-mismatch")


@pytest.mark.parametrize(
    "turn_two",
    [
        pytest.param((["item-1", "item-2"], [], None, "2f36b5091671a29e8f73e18a3723e66714617f9e"), id="mixed"),
        pytest.param((["item-1"], ["item-2"], None, "2f36b5091671a29e8f73e18a3723e66714617f9e"), id="code-only"),
    ],
)
def test_code_claim_followup_at_unchanged_head_receipts_verify_and_reviewer_keeps_finding(
    tmp_path, monkeypatch, turn_two
):
    """Issue #1627 `code-finding-tests-only-stop`: admissibility ignores the head move.

    Turn 2 answers a real code finding without pushing.  Its receipt is a
    true test of the current head and is verified; the reviewer still keeps
    the code finding open, so verified evidence never resolves it.
    """
    result, runner, config, coder_records = _run_followups(
        tmp_path, monkeypatch,
        reviews=[
            _review(["A real code defect in the loader", _tagged()]),
            _review(carried=["item-1", "item-2"]),
            _review(carried=["item-2"], resolved=["item-1"]),
            _review(resolved=["item-2"]),
        ],
        turns=[
            (["item-1", "item-2"], [], "2f36b5091671a29e8f73e18a3723e66714617f9e", "6367c48dd193d56ea7b0baad25b19455e529f5ee"),
            turn_two,
            (["item-2"], [], "a586f3aaed927059bbbfa9c6644835ed18f87874", "a586f3aaed927059bbbfa9c6644835ed18f87874"),
        ],
    )

    assert result == 0
    _assert_verified(coder_records[3])
    assert not _codes(coder_records[3], "inadmissible-execution")
    assert not _codes(coder_records[3], "head-mismatch")
    # The reviewer carried the code finding past the verified evidence.
    carried = {item.item_id for item in coder_records[4].prior_items}
    assert "item-2" in carried


def test_no_progress_stop_still_fires_with_verified_evidence(tmp_path, monkeypatch):
    """Issue #1627 `code-finding-tests-only-stop`, via #2097: independent of evidence.

    The coder answers a code finding only with tests and pushes nothing.  Every
    receipt is verified, yet the reviewer keeps the finding, so K identical
    completed rounds stop with the no-progress message before a third turn.
    """
    from coding_review_agent_loop.no_progress import NO_PROGRESS_PREFIX_TEXT

    turns = [(["item-1"], [], None, "6367c48dd193d56ea7b0baad25b19455e529f5ee")] * 2
    reviews = [_review(["A real code defect in the loader"])] + [
        _review(carried=["item-1"]) for _ in range(2)
    ]
    error, runner, _config_, coder_records = _run_followups(
        tmp_path, monkeypatch, reviews=reviews, turns=turns,
        expected_error=HumanDecisionRequiredError,
    )
    assert NO_PROGRESS_PREFIX_TEXT in str(error)
    assert "6367c48dd193d56ea7b0baad25b19455e529f5ee" in str(error)
    assert len(coder_records) == 2
    for metadata in coder_records.values():
        _assert_verified(metadata)
    reviews_run = [cmd for cmd, _cwd in runner.commands if cmd[:2] == ["codex", "exec"]]
    assert len(reviews_run) == 3


# --- #1329: historical obsolete-tree failures through display transport ----------

import sys
from dataclasses import replace as _dc_replace
from pathlib import Path

from coding_review_agent_loop.comment_rendering import _render_test_observation_citations
from coding_review_agent_loop.local_test_evidence import (
    MAX_ROUND_OBSERVATIONS,
    TREE_CHANGE_SUPERSESSION,
    EnvironmentIdentityRegistry,
    EvidenceScope,
    LocalTestObservation,
    TrackedTreeSnapshot,
    TreeAttribution,
    canonicalize_bounded_evidence,
    decode_bounded_evidence,
)
from coding_review_agent_loop.local_test_evidence import (
    tool_identity_clause,
    unsuperseded_receipts_sentence,
)
from coding_review_agent_loop.runner import Runner

_HISTORICAL_LINE = "historical failure at an obsolete tree (not an outstanding obligation)"


def _evidence_row(registry, *, receipt, outcome, digest, head, minute, test_path):
    return LocalTestObservation(
        command=(sys.executable, "-m", "pytest", test_path, "-q"),
        outcome=outcome,
        provenance="parent-observed",
        scope=EvidenceScope("suite", (test_path,)),
        receipt_id=receipt,
        turn_id="turn-1329",
        timestamp=f"2026-10-09T10:{minute:02d}:00+00:00",
        cwd="/checkout",
        normalized_command=f"python -m pytest {test_path} -q",
        returncode=0 if outcome == "passed" else 1,
        attribution=TreeAttribution(
            state="current-head", head=head, tracked_digest=digest, stable=True,
        ),
        environment_state="not-compared",
        environment_identity=registry.capture({"PATH": "/usr/bin"}),
    )


def _render_with_snapshot(monkeypatch, tmp_path, rows, registry):
    snapshot = TrackedTreeSnapshot(
        root=str(tmp_path), head="head-b", digest="all", tracked_digest="tree-b",
        status_clean=True, complete=True, stable=True,
    )
    monkeypatch.setattr(
        "coding_review_agent_loop.local_test_evidence.stable_tracked_tree_snapshot",
        lambda _cwd: snapshot,
    )
    runner = Runner()
    runner._environment_registry = registry
    runner._local_test_observations.extend(rows)
    rendered = runner.render_local_test_evidence(current_head="head-b", cwd=tmp_path)
    return canonicalize_bounded_evidence(rendered)


def _stop_text(evidence):
    """The receipt section the no-progress stop renders from coder evidence (#2097)."""
    return unsuperseded_receipts_sentence(evidence) + tool_identity_clause(evidence)


def _comment(evidence):
    return _render_test_observation_citations(
        [], local_test_evidence=evidence, current_test_turn_id="turn-1329"
    )


def test_retained_historical_row_renders_as_history_and_is_not_a_stop_obligation(
    monkeypatch, tmp_path
):
    registry = EnvironmentIdentityRegistry()
    rows = [
        _evidence_row(registry, receipt="fail-a", outcome="failed", digest="tree-a",
                      head="head-a", minute=0, test_path="tests/test_protocol.py"),
        _evidence_row(registry, receipt="pass-b", outcome="passed", digest="tree-b",
                      head="head-b", minute=5, test_path="tests/test_protocol.py"),
    ]

    canonical = _render_with_snapshot(monkeypatch, tmp_path, rows, registry)

    by_receipt = {row["receipt_id"]: row for row in json.loads(canonical)["observations"]}
    assert by_receipt["fail-a"]["superseded_by"] == TREE_CHANGE_SUPERSESSION
    # Canonicalization is idempotent for the label.
    assert canonicalize_bounded_evidence(canonical) == canonical
    # Reconciliation input still decodes without the label.
    default = {row.receipt_id: row for row in decode_bounded_evidence(canonical).observations}
    assert default["fail-a"].superseded_by is None

    comment = _comment(canonical)
    assert "receipt `fail-a`" in comment
    assert _HISTORICAL_LINE in comment
    assert "uncited authoritative" not in comment
    assert "unsuperseded failure receipts" not in _stop_text(canonical)


def test_historical_rows_are_evicted_first_under_count_pressure(monkeypatch, tmp_path):
    registry = EnvironmentIdentityRegistry()
    unresolved = [
        _evidence_row(registry, receipt=f"fail-b-{index:02d}", outcome="failed",
                      digest="tree-b", head="head-b", minute=index,
                      test_path=f"tests/test_unresolved_{index:02d}.py")
        for index in range(MAX_ROUND_OBSERVATIONS)
    ]
    # The newest row is historical, so recency alone would keep it.
    historical = _evidence_row(registry, receipt="fail-a-history", outcome="failed",
                               digest="tree-a", head="head-a", minute=59,
                               test_path="tests/test_historical.py")

    canonical = _render_with_snapshot(monkeypatch, tmp_path, [*unresolved, historical], registry)

    kept = [row["receipt_id"] for row in json.loads(canonical)["observations"]]
    assert "fail-a-history" not in kept
    # Only unresolved failures remain; any further eviction under the byte cap
    # drops the oldest unresolved rows, never a newer one.
    order = [row.receipt_id for row in unresolved]
    assert kept and kept == order[len(order) - len(kept):]
    stop = _stop_text(canonical)
    assert "unsuperseded failure receipts" in stop
    assert "test_historical" not in stop
    assert "test_historical" not in _comment(canonical)


def test_historical_rows_are_evicted_first_under_byte_pressure(monkeypatch, tmp_path):
    registry = EnvironmentIdentityRegistry()
    padding = "p" * 150
    rows = []
    for index in range(24):
        historical = index % 2 == 0
        rows.append(_evidence_row(
            registry,
            receipt=f"{'hist' if historical else 'open'}-{index:02d}",
            outcome="failed",
            digest="tree-a" if historical else "tree-b",
            head="head-a" if historical else "head-b",
            minute=index,
            test_path=f"tests/test_{'historical' if historical else 'open'}_{index:02d}_{padding}.py",
        ))
    unresolved = {row.receipt_id for row in rows if row.receipt_id.startswith("open")}

    canonical = _render_with_snapshot(monkeypatch, tmp_path, rows, registry)

    payload = json.loads(canonical)
    kept = {row["receipt_id"] for row in payload["observations"]}
    assert len(kept) < len(rows)  # the byte cap, not the count cap, applied
    assert payload["capture_incomplete"] is True
    if any(receipt.startswith("hist") for receipt in kept):
        assert unresolved <= kept
    assert kept & unresolved
    stop = _stop_text(canonical)
    assert "unsuperseded failure receipts" in stop
    assert "test_historical" not in stop


def test_cited_historical_failure_keeps_its_historical_label(monkeypatch, tmp_path):
    from types import SimpleNamespace

    registry = EnvironmentIdentityRegistry()
    rows = [
        _evidence_row(registry, receipt="fail-a", outcome="failed", digest="tree-a",
                      head="head-a", minute=0, test_path="tests/test_protocol.py"),
        _evidence_row(registry, receipt="pass-b", outcome="passed", digest="tree-b",
                      head="head-b", minute=5, test_path="tests/test_protocol.py"),
    ]
    canonical = _render_with_snapshot(monkeypatch, tmp_path, rows, registry)
    command = f"{sys.executable} -m pytest tests/test_protocol.py -q"
    citations = [
        SimpleNamespace(receipt_id="fail-a", command=command, claim="current-result"),
        SimpleNamespace(receipt_id="pass-b", command=command, claim="current-result"),
    ]

    comment = _render_test_observation_citations(
        citations, local_test_evidence=canonical, current_test_turn_id="turn-1329"
    )

    (fail_line,) = [line for line in comment.splitlines() if "receipt `fail-a`" in line]
    assert _HISTORICAL_LINE in fail_line
    assert "`failed`" in fail_line
    assert comment.count(_HISTORICAL_LINE) == 1
    (pass_line,) = [line for line in comment.splitlines() if "receipt `pass-b`" in line]
    assert _HISTORICAL_LINE not in pass_line
    assert "uncited authoritative" not in comment


# --- No-progress / evidence-stall precedence (#1372 mechanics, #2097 stop) ---

from coding_review_agent_loop.no_progress import NO_PROGRESS_PREFIX_TEXT  # noqa: E402
import coding_review_agent_loop.pr_loop_support as _support_module  # noqa: E402


def _spy_deferral(monkeypatch):
    """Record each no-progress deferral decision made at a dispatch."""
    seen = []
    real = _support_module.defers_to_evidence_stall

    def spy(item_rows, rows, *waived):
        decision = real(item_rows, rows, *waived)
        seen.append(decision)
        return decision

    monkeypatch.setattr(_support_module, "defers_to_evidence_stall", spy)
    return seen


def _unchanged_evidence_runner(reviews, coders):
    """Evidence-only reviews of one head the coder never moves."""
    return _evidence_only_runner(reviews, coders, advance_pr_head_on_coder_followup=False)


def _stop_message(runner, config, plan_context):
    with pytest.raises(HumanDecisionRequiredError) as raised:
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=plan_context)
    return str(raised.value)


def _hd_diagnostics(runner):
    return [
        comment["body"] for comment in runner.pr_payload.get("comments", [])
        if comment["body"].startswith("PR review scheduling diagnostic (")
    ]


def test_an_evidence_stall_that_owns_the_window_stops_first_with_one_message(
    tmp_path, monkeypatch
):
    """`pr-evidence-owned`: both qualify at dispatch 3; the evidence stall decides."""
    from coding_review_agent_loop.pr_loop import render_pr_human_decision_diagnostic

    deferrals = _spy_deferral(monkeypatch)
    runner = _unchanged_evidence_runner(3, 2)
    config = _config(tmp_path, pr_evidence_stall_rounds=2)
    message = _stop_message(runner, config, _plan_context("row-a"))
    assert "is stalled on evidence only" in message and NO_PROGRESS_PREFIX_TEXT not in message
    assert True in deferrals  # the no-progress window existed and was deferred
    assert _coder_count(runner) == 2
    # No double stop message: one diagnostic, the evidence stall's.
    assert _hd_diagnostics(runner) == [render_pr_human_decision_diagnostic("round 3", message)]
    assert not any(NO_PROGRESS_PREFIX_TEXT in body for body in _hd_diagnostics(runner))


def test_with_the_evidence_stall_disabled_the_no_progress_stop_owns_the_window(
    tmp_path, monkeypatch
):
    """`pr-evidence-owned`: no evidence stall, so nothing is deferred."""
    deferrals = _spy_deferral(monkeypatch)
    runner = _unchanged_evidence_runner(3, 2)
    config = _config(tmp_path, pr_evidence_stall_rounds=0)
    message = _stop_message(runner, config, _plan_context("row-a"))
    assert NO_PROGRESS_PREFIX_TEXT in message and "[item-1]" in message
    assert True not in deferrals
    assert _coder_count(runner) == 2


def test_a_declining_evidence_stall_leaves_the_deferred_no_progress_stop(tmp_path, monkeypatch):
    """`pr-evidence-owned`: the stall decides first; when it does not stop, the
    deferred no-progress stop fires before any coder turn, posted once."""
    from coding_review_agent_loop.history_export import recognize_diagnostic

    deferrals = _spy_deferral(monkeypatch)
    rounds = _spy_decision(monkeypatch)
    runner = _unchanged_evidence_runner(3, 2)
    config = _config(tmp_path, pr_evidence_stall_rounds=3)
    message = _stop_message(runner, config, _plan_context("row-a"))
    assert True in deferrals
    assert 3 in rounds  # the evidence-stall decision ran at this dispatch first
    assert NO_PROGRESS_PREFIX_TEXT in message and "is stalled on evidence only" not in message
    (posted,) = _hd_diagnostics(runner)
    assert recognize_diagnostic(posted).reason == "pr-no-progress"
    assert _coder_count(runner) == 2


def test_a_deferred_no_progress_stop_still_beats_the_round_limit(tmp_path, monkeypatch):
    """The evidence stall is not evaluated on the final allowed round, so a
    deferred no-progress stop fires there instead of the round-limit exit."""
    deferrals = _spy_deferral(monkeypatch)
    runner = _unchanged_evidence_runner(3, 2)
    config = _config(tmp_path, max_rounds=3, pr_evidence_stall_rounds=3)
    message = _stop_message(runner, config, _plan_context("row-a"))
    assert True in deferrals
    assert NO_PROGRESS_PREFIX_TEXT in message and "Reached max rounds" not in message
    assert _coder_count(runner) == 2


def test_an_untagged_unchanged_item_never_defers_to_the_evidence_stall(tmp_path, monkeypatch):
    """`pr-evidence-owned`: a mixed or untagged window is never evidence-owned."""
    deferrals = _spy_deferral(monkeypatch)
    runner = FakeRunner(
        claude_outputs=[
            structured_coder_followup(remaining_items=["item-1", "item-2"], addressed_items=[])
        ] * 2,
        codex_outputs=[_review([_tagged(), "code gap at src/a.py:10"])]
        + [_review(carried=["item-1", "item-2"])] * 2,
        advance_pr_head_on_coder_followup=False,
    )
    config = _config(tmp_path, pr_evidence_stall_rounds=2)
    message = _stop_message(runner, config, _plan_context("row-a"))
    assert NO_PROGRESS_PREFIX_TEXT in message
    assert "[item-1]" in message and "[item-2]" in message
    assert deferrals == [False]


@pytest.mark.parametrize("error_type", [AgentLoopError, OSError])
def test_stall_diagnostic_failure_preserves_identical_stop(tmp_path, monkeypatch, capsys, error_type):
    import coding_review_agent_loop.pr_loop as loop
    runner = _evidence_only_runner(4, 3)
    config = _config(tmp_path, pr_evidence_stall_rounds=3, quiet=False)
    real_decision = loop._pr_evidence_stall_decision
    original = []
    attempts = []
    real_post = loop.post_pr_comment

    def decision(*args, **kwargs):
        try:
            return real_decision(*args, **kwargs)
        except HumanDecisionRequiredError as exc:
            original.append(exc)
            raise

    def post(*args, **kwargs):
        if str(kwargs["body"]).startswith("PR review scheduling diagnostic ("):
            attempts.append(kwargs["body"])
            raise error_type("audit unavailable")
        return real_post(*args, **kwargs)

    monkeypatch.setattr(loop, "_pr_evidence_stall_decision", decision)
    monkeypatch.setattr(loop, "post_pr_comment", post)
    with pytest.raises(HumanDecisionRequiredError) as raised:
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a"))
    assert len(original) == 1 and raised.value is original[0]
    assert raised.value.EXIT_CODE == 4
    assert attempts == [loop.render_pr_human_decision_diagnostic("round 4", str(raised.value))]
    assert "Warning: could not post the human-decision diagnostic" in capsys.readouterr().err
    assert _coder_count(runner) == 3


def test_a_deferred_no_progress_stop_raises_the_carried_error_object(tmp_path, monkeypatch):
    """`deferred-no-progress-object` (#2069): the stop built from the renderer in
    pr_loop_support reaches the stop three-part and prefixed.  Since #2215 it is
    re-rendered at raise time: the carried base message plus the evidence-only
    section, which applies here (tagged evidence only, green checks)."""
    from coding_review_agent_loop.cli import main
    from coding_review_agent_loop.errors import parse_human_decision
    import coding_review_agent_loop.cli as cli_module

    carried = []
    real_decision = pr_loop_module._pr_dispatch_convergence

    def recording_decision(*args, **kwargs):
        decision = real_decision(*args, **kwargs)
        if decision.deferred_stop is not None:
            carried.append(decision.deferred_stop)
        return decision

    monkeypatch.setattr(pr_loop_module, "_pr_dispatch_convergence", recording_decision)
    runner = _unchanged_evidence_runner(3, 2)
    config = _config(tmp_path, max_rounds=3, pr_evidence_stall_rounds=3)
    with pytest.raises(HumanDecisionRequiredError) as raised:
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=_plan_context("row-a"))
    assert carried and isinstance(carried[-1], HumanDecisionRequiredError)
    message = str(raised.value)
    base = str(carried[-1])
    assert "Remaining blockers are evidence only" not in base
    section_start = message.index("Remaining blockers are evidence only")
    section_end = message.index("\nDecide how to proceed:")
    section = message[section_start:section_end]
    assert "- `row-a` (canonical-status:missing): missing-claim" in section
    # Removing the section restores the carried base message exactly.
    assert message[:section_start] + message[section_end + 1:] == base
    assert message.startswith("PR #77: " + NO_PROGRESS_PREFIX_TEXT)
    parts = parse_human_decision(message)
    assert parts is not None and parts.safe_to_automate is False
    assert _hd_diagnostics(runner)[0].rstrip().endswith(message.split("\n")[-1])

    def raise_carried(*_args, **_kwargs):
        raise raised.value

    monkeypatch.setattr(cli_module, "run_pr_loop", raise_carried)
    assert main(["pr", "77", "--repo", "OWNER/REPO"]) == 4


def _resumed_after_three_unchanged_tagged_rounds(tmp_path, monkeypatch, evidence_plan, **overrides):
    """K=4 lets rounds 1-3 (one tagged item, unchanged head) and coder records 2-4
    land; round 4's review is missing, so a rerun starts at round 4."""
    if evidence_plan is not None:
        _shape_evidence(monkeypatch, [evidence_plan] * 6)
    runner = _unchanged_evidence_runner(3, 3)
    with pytest.raises(AgentLoopError, match="scripted agent output exhausted"):
        run_pr_loop(
            runner, pr_number=77, config=_config(tmp_path, no_progress_rounds=4, **overrides),
            approved_plan_context=_plan_context("row-a", "row-b"),
        )
    assert _coder_count(runner) == 3
    return runner


def _codex_count(runner):
    return sum(1 for cmd, _cwd in runner.commands if cmd[:2] == ["codex", "exec"])


@pytest.mark.parametrize(
    "evidence_plan",
    [
        {"row-a": ("verified", ()), "row-b": ("stale/unverified", ())},
        "absent",
    ],
    ids=["tagged-row-already-verified", "matrix-evidence-absent"],
)
def test_round_start_applies_the_real_evidence_ownership_predicate(
    tmp_path, monkeypatch, evidence_plan
):
    """`pr-evidence-owned` (round start): a tag alone never defers the stop.

    The resumed run must stop before any agent turn when the tagged row is
    already verified or no usable matrix evidence exists, exactly as the
    dispatch site would decide.
    """
    runner = _resumed_after_three_unchanged_tagged_rounds(tmp_path, monkeypatch, evidence_plan)
    reviews_before = _codex_count(runner)
    with pytest.raises(HumanDecisionRequiredError) as stopped:
        run_pr_loop(
            runner, pr_number=77, config=_config(tmp_path),
            approved_plan_context=_plan_context("row-a", "row-b"),
        )
    message = str(stopped.value)
    assert NO_PROGRESS_PREFIX_TEXT in message and "rounds 1-3" in message
    assert _codex_count(runner) == reviews_before  # no reviewer turn
    assert _coder_count(runner) == 3


def test_round_start_defers_only_when_every_tagged_row_is_unsatisfied(tmp_path, monkeypatch):
    """`pr-evidence-owned` (round start control): the evidence stall may own the
    window, so round start leaves it to the dispatch and the reviewer runs."""
    runner = _resumed_after_three_unchanged_tagged_rounds(
        tmp_path, monkeypatch, None, pr_evidence_stall_rounds=6,
    )
    reviews_before = _codex_count(runner)
    with pytest.raises(AgentLoopError) as stopped:
        run_pr_loop(
            runner, pr_number=77, config=_config(tmp_path, pr_evidence_stall_rounds=6),
            approved_plan_context=_plan_context("row-a", "row-b"),
        )
    assert NO_PROGRESS_PREFIX_TEXT not in str(stopped.value)
    assert "scripted agent output exhausted" in str(stopped.value)
    assert _codex_count(runner) == reviews_before + 1  # round 4 was reviewed


# --- #2229: census-only early stop and same-head carry-forward ------------------------

import census_2229_helpers as c2229  # noqa: E402
from coding_review_agent_loop import pr_census_stop  # noqa: E402
from coding_review_agent_loop.config import AgentLoopConfig  # noqa: E402
from coding_review_agent_loop.protocol_risk import substantive_row_diagnostics  # noqa: E402

_HEAD_2229 = "6367c48dd193d56ea7b0baad25b19455e529f5ee"
_ADVISORY_2229 = AgentLoopConfig.__dataclass_fields__["pr_human_evidence"].default


def _census_plan_context():
    matrix = parse_risk_test_matrix(c2229.matrix_payload())
    identity = risk_test_matrix_identity(matrix)
    return execution_policy.make_approved_plan_context(
        "Approved plan.\n\n" + render_risk_test_matrix_section(matrix),
        source_locator="test approved plan",
        risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )


def _census_turn_2229(turn_id, plan_context, claim_rows, *, addressed, remaining):
    observations, claims = [], []
    for index, row_id in enumerate(claim_rows, 1):
        observation = c2229.observation(
            f"{turn_id}-receipt-{index}", ref=f"{turn_id}:observation-{index}", turn=turn_id, head=_HEAD_2229,
            digest="tree-current", command=f"tests/test_{row_id}.py",
            fixture=c2229.census_limited_record() if row_id == c2229.REDIS_ROW else None,
        )
        observations.append(observation)
        claims.append({
            "row_id": row_id, "execution_refs": [observation.execution_ref],
            "test_identifiers": [f"tests/test_{row_id}.py::test_row"], "test_locations": [f"tests/test_{row_id}.py"],
            "workflow_path_claim": "agent-loop pr follow-up", "outcome_assertions": ["The row test passed."],
            "forbidden_effect_assertions": ["No stale head was merged."], "caveats": [], "test_level": "integration",
        })
    raw = structured_coder_followup(addressed_items=list(addressed), remaining_items=list(remaining),
                                    summary="Re-ran the row tests.")
    payload, end = json.JSONDecoder().raw_decode(raw)
    payload["risk_test_matrix_claims"] = claims
    text = json.dumps(payload) + raw[end:]
    parsed = validate_structured_coder_followup(
        text, required_architecture_impact_contract=1,
        delivered_risk_test_matrix=plan_context.risk_test_matrix_payload,
        delivered_risk_test_matrix_identity=plan_context.risk_test_matrix_identity,
        required_risk_test_matrix_contract=1,
        delivered_risk_test_matrix_row_ids=plan_context.risk_test_matrix_expected_row_ids,
        execution_catalog=tuple(observations),
    )
    assert parsed is not None
    return observations, ValidatedAgentResponse(
        text=text, session_id="coder-session", marker_value=parsed,
        acquisition_test_turn_id=turn_id, acquisition_test_observations=tuple(observations),
    )


def _run_census_loop(tmp_path, monkeypatch, *, reviews, turns, mode=None, expected_error=None, **overrides):
    """Drive run_pr_loop at an unchanged head; each turn is ``(claim_rows, addressed, remaining)``."""
    plan_context = _census_plan_context()
    runner = FakeRunner(codex_outputs=list(reviews))
    config = _config(tmp_path, **overrides)
    if mode is not None:
        config = dataclasses.replace(config, pr_human_evidence=mode)
    remaining_turns = list(enumerate(turns, start=1))
    real_validated_agent = pr_loop_module._run_validated_agent

    def fake_validated_agent(*args, **kwargs):
        if kwargs.get("role") != "coder":
            return real_validated_agent(*args, **kwargs)
        number, (claim_rows, addressed, remaining) = remaining_turns.pop(0)
        runner.simulate_agent_turn(config, config.claude_dir, head=None)
        observations, response = _census_turn_2229(
            f"coder-turn-{number}", plan_context, claim_rows, addressed=addressed, remaining=remaining,
        )
        runner._local_test_observations.extend(observations)
        return response

    monkeypatch.setattr(pr_loop_module, "_run_validated_agent", fake_validated_agent)
    monkeypatch.setattr(response_validation_module, "stable_tracked_tree_snapshot", lambda _workdir: SimpleNamespace(
        head=_HEAD_2229, tracked_digest="tree-current", complete=True, stable=True, status_clean=True,
    ))
    monkeypatch.setattr(pr_loop_module, "_read_assigned_workdir_head", lambda *_a, **_k: _HEAD_2229)
    monkeypatch.setattr(response_validation_module, "reconcile_test_observations",
                        lambda observations, **_kwargs: SimpleNamespace(observations=tuple(observations), clearing_passes=()))
    # The fake snapshot carries no file digests; the cumulative journal keeps
    # the recorded attribution, exactly like the catalog above.
    monkeypatch.setattr(runner, "cumulative_reconciled_observations",
                        lambda **_kwargs: tuple(runner.local_test_observations()))
    if expected_error is None:
        result = run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=plan_context)
    else:
        with pytest.raises(expected_error) as raised:
            run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=plan_context)
        result = raised.value
    coder_records = {
        record.metadata.round_number: record.metadata
        for record in _posted_records(runner, config) if record.metadata.role == "coder"
    }
    return result, runner, coder_records


def _row_statuses_2229(metadata):
    return {row["row_id"]: row["status"] for row in metadata.risk_test_matrix_evidence["rows"]}


def _assert_census_stop_2229(message):
    assert "blocked only by census-limited fixture evidence" in message
    assert f"comm=sleep pid=4242 ppid=4100 cgroup={c2229.TMUX_CGROUP}" in message
    assert f"--fixture-foreign-scope '{c2229.TMUX_GLOB}'" in message


@pytest.mark.parametrize("mode", ["advisory-default", "freeze"])
def test_first_census_only_review_stops_without_a_reask_or_another_coder_turn_2229(tmp_path, monkeypatch, mode):
    """Matrix rows `early-stop-census-only` and `incident-replay` (loop level)."""
    assert _ADVISORY_2229 != "freeze"
    error, runner, records = _run_census_loop(
        tmp_path, monkeypatch,
        reviews=[_review([_tagged(rows=(c2229.REDIS_ROW,))]), _review(carried=["item-1"])],
        turns=[(c2229.ALL_ROWS, ["item-1"], [])],
        mode=_ADVISORY_2229 if mode == "advisory-default" else "freeze",
        expected_error=HumanDecisionRequiredError,
    )
    _assert_census_stop_2229(str(error))
    assert _coder_count(runner) == 0  # the scripted turn replaces the CLI; no round-3 dispatch
    assert sorted(records) == [2]
    statuses = _row_statuses_2229(records[2])
    assert all(statuses[row] == "verified" for row in c2229.CLEAN_ROWS)
    assert statuses[c2229.REDIS_ROW] == "stale/unverified"
    [census] = substantive_row_diagnostics(records[2].risk_test_matrix_diagnostics, c2229.REDIS_ROW)
    assert census["code"] == "census-limited-execution" and census["receipt_id"] == "coder-turn-1-receipt-7"
    assert not any(item["code"] == "semantic-correction-exhausted" for item in records[2].risk_test_matrix_diagnostics)


def test_final_round_census_only_stop_replaces_the_round_limit_error_2229(tmp_path, monkeypatch):
    """Matrix row `early-stop-census-only` (final allowed round)."""
    error, _runner, records = _run_census_loop(
        tmp_path, monkeypatch,
        reviews=[_review([_tagged(rows=(c2229.REDIS_ROW,))]), _review(carried=["item-1"])],
        turns=[(c2229.ALL_ROWS, ["item-1"], [])],
        expected_error=HumanDecisionRequiredError, max_rounds=2,
    )
    _assert_census_stop_2229(str(error))
    assert sorted(records) == [2]


def test_repeated_empty_claims_carry_the_census_row_to_the_census_stop_2229(tmp_path, monkeypatch):
    """Matrix row `early-stop-after-carry`: a code finding blocks rounds 2-3, then the stop fires at round 4."""
    items = ["item-1", "item-2"]
    error, runner, records = _run_census_loop(
        tmp_path, monkeypatch,
        reviews=[
            _review(["A real code defect in the loader", _tagged(rows=(c2229.REDIS_ROW,))]),
            _review(carried=items), _review(carried=items),
            _review(resolved=["item-1"], carried=["item-2"]),
        ],
        turns=[(c2229.ALL_ROWS, items, []), ((), items, []), ((), items, [])],
        expected_error=HumanDecisionRequiredError, no_progress_rounds=9,
    )
    _assert_census_stop_2229(str(error))
    assert sorted(records) == [2, 3, 4]
    for round_number in (3, 4):
        metadata = records[round_number]
        statuses = _row_statuses_2229(metadata)
        assert all(statuses[row] == "verified" for row in c2229.CLEAN_ROWS), round_number
        assert statuses[c2229.REDIS_ROW] == "stale/unverified"
        codes = [item["code"] for item in metadata.risk_test_matrix_diagnostics if item["row_id"] == c2229.REDIS_ROW]
        assert codes == ["carried-forward-claim", "census-limited-execution"]
        [census] = substantive_row_diagnostics(metadata.risk_test_matrix_diagnostics, c2229.REDIS_ROW)
        assert census["receipt_id"] == "coder-turn-1-receipt-7"
        assert not any(item["code"] == "missing-claim" for item in metadata.risk_test_matrix_diagnostics)


def test_mixed_causes_keep_the_existing_window_and_show_the_census_diagnostic_2229(tmp_path, monkeypatch):
    """Matrix row `early-stop-not-triggered`: a missing row keeps today's no-progress window."""
    from coding_review_agent_loop.no_progress import NO_PROGRESS_PREFIX_TEXT

    claimed = tuple(row for row in c2229.ALL_ROWS if row != "row-clean-6")
    error, _runner, records = _run_census_loop(
        tmp_path, monkeypatch,
        reviews=[_review([_tagged(rows=(c2229.REDIS_ROW, "row-clean-6"))])] + [_review(carried=["item-1"])] * 3,
        turns=[(claimed, ["item-1"], []), ((), ["item-1"], []), ((), ["item-1"], [])],
        expected_error=HumanDecisionRequiredError, pr_evidence_stall_rounds=0, no_progress_rounds=3,
    )
    message = str(error)
    assert "blocked only by census-limited fixture evidence" not in message
    assert NO_PROGRESS_PREFIX_TEXT in message
    assert f"`{c2229.REDIS_ROW}` (canonical-status:stale/unverified): census-limited-execution" in message
    assert "- `row-clean-6` (" in message
    assert "carried-forward-claim" not in message
    assert sorted(records) == [2, 3]
    codes = [item["code"] for item in records[3].risk_test_matrix_diagnostics if item["row_id"] == c2229.REDIS_ROW]
    assert codes == ["carried-forward-claim", "census-limited-execution"]


def test_census_stop_predicate_failure_falls_back_to_todays_path_2229(monkeypatch):
    """Matrix row `early-stop-not-triggered` (a predicate exception never suppresses a stop)."""
    def boom(*_args, **_kwargs):
        raise RuntimeError("predicate failed")

    monkeypatch.setattr(pr_census_stop, "admitted_pr_records", boom)
    logged = []
    monkeypatch.setattr(pr_census_stop, "log", lambda _config, message: logged.append(message))
    decision = pr_census_stop.census_only_stop_decision(
        object(), object(), pr_number=77, head_sha=_HEAD_2229, approved_plan_context=_census_plan_context(),
        open_items=(), pr_checks=None,
    )
    assert decision is None and "Census-only stop check skipped" in logged[0]


def _followup_2229(plan_context, claims):
    raw = structured_coder_followup(addressed_items=["item-1"], remaining_items=[], summary="Follow-up.")
    payload, end = json.JSONDecoder().raw_decode(raw)
    payload["risk_test_matrix_claims"] = claims
    text = json.dumps(payload) + raw[end:]
    parsed = validate_structured_coder_followup(
        text, required_architecture_impact_contract=1,
        delivered_risk_test_matrix=plan_context.risk_test_matrix_payload,
        delivered_risk_test_matrix_identity=plan_context.risk_test_matrix_identity,
        required_risk_test_matrix_contract=1,
        delivered_risk_test_matrix_row_ids=plan_context.risk_test_matrix_expected_row_ids,
        execution_catalog=(),
    )
    assert parsed is not None
    return text, parsed


@pytest.mark.parametrize("journal_case", ["clean", "earlier-turn-failure", "current-turn-timeout", "receipt-superseded"])
@pytest.mark.parametrize("path", ["direct", "after-correction"])
def test_followup_validation_carries_only_without_an_unsuperseded_failure_2229(
    tmp_path, monkeypatch, journal_case, path,
):
    """Matrix row `carry-forward-later-failure` through the production follow-up validation path."""
    from coding_review_agent_loop.protocol import StructuredCoderFollowup
    import coding_review_agent_loop.validated_agent as validated_agent_module
    from agent_loop_helpers import patch_attr_in

    plan_context = _census_plan_context()
    prior_catalog = c2229.round_two_catalog()
    prior = c2229.persisted_coder_record(c2229.derive(c2229.round_two_claims(), prior_catalog), prior_catalog)
    journal = list(prior_catalog)
    current_turn = []
    if journal_case == "earlier-turn-failure":
        journal.append(c2229.observation("receipt-earlier-fail", outcome="failed", turn="turn-1",
                                         command="tests/test_other.py"))
    elif journal_case == "current-turn-timeout":
        current_turn.append(c2229.observation("receipt-now-timeout", outcome="timed_out", turn="turn-3",
                                              command="tests/test_other.py"))
        journal.extend(current_turn)
    elif journal_case == "receipt-superseded":
        journal[0] = dataclasses.replace(journal[0], superseded_by="receipt-later")
    claims = [] if path == "direct" else [{
        "row_id": "row-clean-1", "execution_refs": ["turn-3:observation-99"],
        "test_identifiers": ["tests/test_x.py::test_row"], "test_locations": ["tests/test_x.py"],
        "workflow_path_claim": "path", "outcome_assertions": ["ok"], "forbidden_effect_assertions": ["none"],
        "caveats": [], "test_level": "unit",
    }]
    _text, parsed = _followup_2229(plan_context, claims)
    assert isinstance(parsed, StructuredCoderFollowup)
    correction_text, _ = _followup_2229(plan_context, [])
    asked = []

    def correction(*_args, **_kwargs):
        asked.append(True)
        return SimpleNamespace(text=correction_text)

    patch_attr_in(monkeypatch, (validated_agent_module, response_validation_module), "run_agent_result", correction)
    monkeypatch.setattr(response_validation_module, "stable_tracked_tree_snapshot", lambda _workdir: SimpleNamespace(
        head=c2229.HEAD, tracked_digest=c2229.TREE, complete=True, stable=True, status_clean=True,
    ))
    monkeypatch.setattr(response_validation_module, "reconcile_test_observations",
                        lambda observations, **_kwargs: SimpleNamespace(observations=tuple(observations), clearing_passes=()))

    class _Runner:
        latest_test_turn_id = "turn-3"

        def local_test_observations(self):
            return tuple(current_turn)

        def cumulative_reconciled_observations(self, **_kwargs):
            return tuple(journal)

    runner = _Runner()
    carry = response_validation_module.coder_carry_forward_inputs(runner, prior, head_sha=c2229.HEAD, cwd=tmp_path)
    assert carry is not None and carry["prior_round"] == prior.round_number
    _derived, result = response_validation_module._derive_authenticated_risk_evidence_for_coder(
        parsed, approved_plan_context=plan_context, runner=runner, assigned_workdir=tmp_path, head_sha=c2229.HEAD,
        config=SimpleNamespace(coder="claude", coder_test_command_timeout_seconds=1),
        session_id="coder-session", reauthenticate_head=lambda: c2229.HEAD,
        invocation_id="turn-3", _closed_execution_catalog=(), _journal_observations=tuple(current_turn),
        carry_forward=carry,
    )
    assert bool(asked) is (path == "after-correction")
    statuses = {row.row_id: row.status for row in result.evidence.rows}
    if journal_case == "clean":
        assert all(statuses[row] == "verified" for row in c2229.CLEAN_ROWS)
        assert statuses[c2229.REDIS_ROW] == "stale/unverified"
        assert not any(item.code == "semantic-correction-exhausted" for item in result.diagnostics)
    elif journal_case == "receipt-superseded":
        assert statuses["row-clean-1"] != "verified"
        assert statuses["row-clean-2"] == "verified"
    else:
        assert "verified" not in statuses.values()
        assert not any(item.code == "carried-forward-claim" for item in result.diagnostics)
    # A carried receipt never becomes a fresh selector.
    assert all(
        citation.receipt_id != "turn-3:observation-99"
        for row in result.evidence.rows for citation in row.evidence_citations
    )


def _claim_2229(row_id, *refs):
    return {
        "row_id": row_id, "execution_refs": list(refs),
        "test_identifiers": ["tests/test_x.py::test_row"], "test_locations": ["tests/test_x.py"],
        "workflow_path_claim": "path", "outcome_assertions": ["ok"], "forbidden_effect_assertions": ["none"],
        "caveats": [], "test_level": "unit",
    }


def _derive_after_correction_2229(tmp_path, monkeypatch, original_claims, *, response="valid", captured="none"):
    """Run original claims through the bounded correction over a same-head carry record."""
    from agent_loop_helpers import patch_attr_in
    import coding_review_agent_loop.validated_agent as validated_agent_module

    plan_context = _census_plan_context()
    prior_catalog = c2229.round_two_catalog()
    prior = c2229.persisted_coder_record(c2229.derive(c2229.round_two_claims(), prior_catalog), prior_catalog)
    journal = list(prior_catalog)
    _text, parsed = _followup_2229(plan_context, original_claims)
    correction_text, _ = _followup_2229(plan_context, [])
    asked = []

    def correction(*_args, **_kwargs):
        asked.append(True)
        if captured != "none":
            # The broker captures a new receipt during the correction turn.
            journal.append(c2229.observation("receipt-correction", outcome=captured, turn="turn-3",
                                             command="tests/test_other.py"))
        if response == "raises":
            raise RuntimeError("correction transport failed")
        if response == "invalid":
            return SimpleNamespace(text="not a structured response")
        return SimpleNamespace(text=correction_text)

    patch_attr_in(monkeypatch, (validated_agent_module, response_validation_module), "run_agent_result", correction)
    monkeypatch.setattr(response_validation_module, "stable_tracked_tree_snapshot", lambda _workdir: SimpleNamespace(
        head=c2229.HEAD, tracked_digest=c2229.TREE, complete=True, stable=True, status_clean=True,
    ))
    monkeypatch.setattr(response_validation_module, "reconcile_test_observations",
                        lambda observations, **_kwargs: SimpleNamespace(observations=tuple(observations), clearing_passes=()))

    class _Runner:
        latest_test_turn_id = "turn-3"

        def local_test_observations(self):
            return ()

        def cumulative_reconciled_observations(self, **_kwargs):
            return tuple(journal)

    runner = _Runner()
    carry = response_validation_module.coder_carry_forward_inputs(runner, prior, head_sha=c2229.HEAD, cwd=tmp_path)
    assert carry is not None
    _derived, result = response_validation_module._derive_authenticated_risk_evidence_for_coder(
        parsed, approved_plan_context=plan_context, runner=runner, assigned_workdir=tmp_path, head_sha=c2229.HEAD,
        config=SimpleNamespace(coder="claude", coder_test_command_timeout_seconds=1),
        session_id="coder-session", reauthenticate_head=lambda: c2229.HEAD,
        invocation_id="turn-3", _closed_execution_catalog=(), _journal_observations=(),
        carry_forward=carry,
    )
    assert asked == [True]
    return result


@pytest.mark.parametrize("response", ["valid", "invalid", "raises"])
@pytest.mark.parametrize("captured", ["failed", "timed_out", "none"])
def test_a_failure_captured_by_the_correction_turn_vetoes_carry_forward_2229(tmp_path, monkeypatch, captured, response):
    """Matrix row `carry-forward-later-failure`: the correction invocation's own receipts veto carrying.

    This holds whether the correction returns a valid claim set, an invalid
    response or raises: every invocation may have captured receipts.
    """
    result = _derive_after_correction_2229(
        tmp_path, monkeypatch, [_claim_2229("row-clean-1", "turn-3:observation-99")],
        response=response, captured=captured,
    )
    statuses = {row.row_id: row.status for row in result.evidence.rows}
    if response != "valid":
        assert any(item.code == "semantic-correction-exhausted" for item in result.diagnostics)
    if captured == "none":
        # A valid correction withdrew the row-clean-1 claim; a failed one kept
        # its unresolvable selector, so that row is not carried.
        carried = c2229.CLEAN_ROWS if response == "valid" else c2229.CLEAN_ROWS[1:]
        assert all(statuses[row] == "verified" for row in carried)
        if response != "valid":
            assert statuses["row-clean-1"] != "verified"
    else:
        assert "verified" not in statuses.values()
        assert not any(item.code == "carried-forward-claim" for item in result.diagnostics)


@pytest.mark.parametrize("dropped", ["duplicate", "empty-selectors", "unattributed"])
def test_a_dropped_reclaim_survives_an_unrelated_correction_2229(tmp_path, monkeypatch, dropped):
    """Matrix row `reclaim-overrides-prior`: parser -> correction -> derivation keeps dropped re-claims barred.

    R (row-clean-1) is re-claimed in a shape the parser drops; S (row-clean-2)
    has an actionable unresolvable selector that triggers the correction,
    which returns empty claims.  R must stay non-verified while the genuinely
    omitted rows stay carry-eligible.
    """
    if dropped == "duplicate":
        reclaim = [_claim_2229("row-clean-1", "turn-3:observation-98")] * 2
    elif dropped == "empty-selectors":
        reclaim = [_claim_2229("row-clean-1")]
    else:
        reclaim = [{**_claim_2229("row-clean-1", "turn-3:observation-98"), "row_id": 7}]
    result = _derive_after_correction_2229(
        tmp_path, monkeypatch, [*reclaim, _claim_2229("row-clean-2", "turn-3:observation-99")],
    )
    statuses = {row.row_id: row.status for row in result.evidence.rows}
    if dropped == "unattributed":
        # A dropped claim naming no row could have targeted any row.
        assert "verified" not in statuses.values()
        assert not any(item.code == "carried-forward-claim" for item in result.diagnostics)
        return
    assert statuses["row-clean-1"] != "verified"
    assert not any(
        item.code == "carried-forward-claim" and item.row_id == "row-clean-1" for item in result.diagnostics
    )
    # S's claim survived parsing, so the correction may withdraw it; the
    # remaining rows were never claimed.
    assert all(statuses[row] == "verified" for row in c2229.CLEAN_ROWS[1:])
