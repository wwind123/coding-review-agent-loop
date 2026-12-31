"""Issue #2268: a pass that only adds environment variables may clear a failure.

Covers the decision, the strict per-test report reader, the visible record, the
clearing pass's label, restarts, and real broker runs of a small pytest project.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_loop_helpers import structured_coder_followup
from coding_review_agent_loop import local_test_evidence as evidence_module
from coding_review_agent_loop import response_validation
from coding_review_agent_loop.comment_rendering import _render_test_observation_citations
from coding_review_agent_loop.environment_addition import (
    ADDED_ENVIRONMENT_CAVEAT_PREFIX,
    MAX_DIFFERENCE_LINE_BYTES,
    MAX_DIFFERENCE_NAMES,
    MAX_OUTCOME_DIGESTS,
    MAX_OUTCOME_REPORT_BYTES,
    REASON_FAILED_TESTS_NOT_PROVEN,
    REASON_TEST_RESULTS_UNAVAILABLE,
    TestOutcomes,
    added_environment_caveat,
    added_variable_names,
    decode_environment_difference,
    describe_environment_difference,
    names_from_caveats,
    read_test_outcomes,
)
from coding_review_agent_loop.local_test_evidence import (
    CROSS_RESTART_SUPERSESSION_CAVEAT,
    ENVIRONMENT_DIFFERS_CAVEAT,
    REASON_COMMAND_DIFFERS,
    REASON_FIXTURE_DIFFERS,
    REASON_SCOPE_DIFFERS,
    REASON_TREE_CHANGED,
    RESTORED_CLEARANCE_REFUSED_CAVEAT,
    EnvironmentIdentity,
    EnvironmentIdentityRegistry,
    EvidenceScope,
    FixtureRecord,
    LocalTestObservation,
    TestBrokerClient as BrokerClient,
    TestBrokerServer as BrokerServer,
    TrackedTreeSnapshot,
    TreeAttribution,
    _safe_text,
    bounded_evidence_for_round,
    canonical_environment_bytes,
    canonicalize_bounded_evidence,
    decode_bounded_evidence,
    is_supersession_reason,
    reconcile_test_observations,
    stable_tracked_tree_snapshot,
    unsuperseded_receipts_sentence,
)
from coding_review_agent_loop.local_test_rerun import RerunCatalog, unsuperseded_failure_rerun_block
from coding_review_agent_loop.protocol import validate_structured_coder_followup
from coding_review_agent_loop.protocol_risk import (
    SemanticRiskCoverageClaim,
    SemanticRiskCoverageClaims,
    _receipt_passes_core,
    derive_risk_test_matrix_evidence,
    parse_risk_test_matrix,
    risk_test_matrix_identity,
)
from coding_review_agent_loop.round_state import make_approved_plan_context
from coding_review_agent_loop.test_runtime import normalize_test_command
from coding_review_agent_loop.test_workers import WorkerBudget

HEAD = "a" * 40
TREE = "b" * 64
BASE = {"PATH": "/usr/bin"}
WITH_VAR = {**BASE, "TEST_REDIS_URL": "redis://sentinel"}
DIFFERENT = "environment identity is different"
COMMAND = ("python", "-m", "pytest", "tests/test_x.py", "-q")
REGISTRY = EnvironmentIdentityRegistry()


def _digest(node: str) -> str:
    return hashlib.sha256(node.encode()).hexdigest()


def _digests(nodes) -> frozenset[str]:
    return frozenset(_digest(node) for node in nodes)


def _row(receipt, outcome, minute, environment, tests=("a",), **overrides) -> LocalTestObservation:
    """A broker-shaped row; ``tests`` failed or passed according to ``outcome``."""
    command = overrides.pop("command", COMMAND)
    attribution = dict(
        state="current-head", head=HEAD, pre_digest="p", post_digest="p", tracked_digest=TREE, stable=True,
    )
    attribution.update(overrides.pop("attribution", {}))
    passed = outcome == "passed"
    values = dict(
        command=command, outcome=outcome, provenance="parent-observed",
        scope=EvidenceScope("suite", ("tests",)), receipt_id=receipt, turn_id="turn-2268",
        execution_ref=f"ref-{receipt}",
        timestamp=f"2026-12-25T10:{minute:02d}:00+00:00", cwd="/checkout",
        normalized_command=normalize_test_command(command, cwd=Path("/checkout")),
        returncode=0 if passed else 1, attribution=TreeAttribution(**attribution),
        environment_state="not-compared", environment_identity=REGISTRY.capture(environment),
        caveats=("output stream was broker-forwarded",),
        wrapper_bootstrap="verified", inner_exec="started", suite_start="verified",
        restart_command_digest="c" * 32,
        test_outcomes=(
            TestOutcomes(0, passed=_digests(tests)) if passed else TestOutcomes(1, failed=_digests(tests))
        ),
    )
    values.update(overrides)
    return LocalTestObservation(**values)


def _reconcile(*rows, registry=REGISTRY):
    return reconcile_test_observations(
        rows, current_head=HEAD, registry=registry,
        current_snapshot=TrackedTreeSnapshot(
            root="/checkout", head=HEAD, digest="d", tracked_digest=TREE,
            status_clean=True, complete=True, stable=True,
        ),
    )


def _by_receipt(evidence):
    return {row.receipt_id: row for row in evidence.observations}


def _restore(evidence):
    """The rows a new invocation decodes from the posted round record."""
    decoded = decode_bounded_evidence(canonicalize_bounded_evidence(bounded_evidence_for_round(evidence)))
    assert all(
        row.restored and row.environment_identity is None and row.test_outcomes is None
        and row.superseded_by is None for row in decoded.observations
    )
    return list(decoded.observations)


def _assert_cleared(evidence, failure, by, names=("TEST_REDIS_URL",)):
    row = _by_receipt(evidence)[failure]
    assert row.superseded_by == by and row.outcome == "failed"
    assert names_from_caveats(row.caveats) == tuple(names)
    assert failure not in evidence.authoritative_failures


def _assert_open(evidence, failure, reason):
    row = _by_receipt(evidence)[failure]
    assert row.superseded_by is None and names_from_caveats(row.caveats) == ()
    assert failure in evidence.authoritative_failures
    assert evidence.latest_rejection_for(failure)[1] == reason
    assert is_supersession_reason(reason)


# --- Decision ------------------------------------------------------------------


def test_addition_clears_the_failure_and_its_exact_rerun_and_names_the_variable():
    evidence = _reconcile(
        _row("f1", "failed", 0, BASE), _row("f2", "failed", 1, BASE, rerun_of="f1"),
        _row("p", "passed", 2, WITH_VAR, ("a", "b")),
    )
    for failure in ("f1", "f2"):
        _assert_cleared(evidence, failure, "p")
    assert evidence.authoritative_failures == ()
    # Reconciling the already reconciled rows derives the same record again.
    again = _reconcile(*evidence.observations)
    assert [row.superseded_by for row in again.observations] == ["p", "p", None]
    assert [names_from_caveats(row.caveats) for row in again.observations] == [("TEST_REDIS_URL",)] * 2 + [()]


@pytest.mark.parametrize("environment", [
    {"PATH": "/other"},
    {"PATH": "/other", "TEST_REDIS_URL": "x"},
    {},
    {"TEST_REDIS_URL": "x"},
], ids=["changed", "changed-and-added", "removed", "removed-and-added"])
def test_a_changed_or_removed_variable_never_clears(environment):
    evidence = _reconcile(_row("f", "failed", 0, BASE), _row("p", "passed", 1, environment))
    _assert_open(evidence, "f", DIFFERENT)


def test_an_empty_string_later_set_is_a_changed_value():
    evidence = _reconcile(
        _row("f", "failed", 0, {**BASE, "TEST_REDIS_URL": ""}), _row("p", "passed", 1, WITH_VAR),
    )
    _assert_open(evidence, "f", DIFFERENT)


@pytest.mark.parametrize("overrides, reason", [
    ({"command": ("python", "-m", "pytest", "tests", "-q")}, REASON_COMMAND_DIFFERS),
    ({"fixture": FixtureRecord(path="fixture.py", digest="100755:" + "a" * 40)}, REASON_FIXTURE_DIFFERS),
    ({"scope": EvidenceScope("subset", ("tests",))}, REASON_SCOPE_DIFFERS),
    # Handoff reconciliation marks a run at another tree stale first.
    ({"attribution": {"tracked_digest": "e" * 64}}, "tracked-tree attribution differs"),
], ids=["command", "fixture", "scope", "tree"])
def test_every_other_identity_check_still_decides_first(overrides, reason):
    evidence = _reconcile(_row("f", "failed", 0, BASE), _row("p", "passed", 1, WITH_VAR, **overrides))
    _assert_open(evidence, "f", reason)


def test_a_different_tree_or_head_without_a_snapshot_never_clears():
    failure = _row("f", "failed", 0, BASE)
    other_tree = _row("p", "passed", 1, WITH_VAR, attribution={"tracked_digest": "e" * 64})
    evidence = reconcile_test_observations([failure, other_tree], registry=REGISTRY)
    _assert_open(evidence, "f", REASON_TREE_CHANGED)
    # The reconciled head is not the snapshot's head: both rows turn stale.
    evidence = reconcile_test_observations(
        [failure, _row("p", "passed", 1, WITH_VAR)], registry=REGISTRY, current_head="f" * 40,
        current_snapshot=TrackedTreeSnapshot(
            root="/checkout", head=HEAD, digest="d", tracked_digest=TREE,
            status_clean=True, complete=True, stable=True,
        ),
    )
    _assert_open(evidence, "f", "failure does not have stable current-head attribution")


def test_the_same_fixture_on_both_runs_allows_the_addition():
    fixture = FixtureRecord(path="fixture.py", digest="100755:" + "a" * 40, setup_status=0, teardown_status=0)
    evidence = _reconcile(
        _row("f", "failed", 0, BASE, fixture=fixture), _row("p", "passed", 1, WITH_VAR, fixture=fixture),
    )
    _assert_cleared(evidence, "f", "p")


def test_a_pass_that_did_not_run_and_pass_every_failed_test_never_clears():
    evidence = _reconcile(
        _row("f", "failed", 0, BASE, ("a", "b")), _row("p", "passed", 1, WITH_VAR, ("a", "c")),
    )
    _assert_open(evidence, "f", REASON_FAILED_TESTS_NOT_PROVEN)


@pytest.mark.parametrize("failure, passing", [
    ({"test_outcomes": None}, {}),
    ({}, {"test_outcomes": None}),
    ({"test_outcomes": TestOutcomes(1)}, {}),
    ({"outcome": "timed_out", "returncode": 124}, {}),
    ({"returncode": 2}, {}),
    ({"returncode": 0}, {}),
], ids=["failure-none", "pass-none", "nothing-failed", "timeout", "collection-exit", "fixture-teardown"])
def test_unavailable_results_on_either_side_keep_the_failure(failure, passing):
    row = replace(_row("f", "failed", 0, BASE), **failure)
    evidence = _reconcile(row, _row("p", "passed", 1, WITH_VAR, **passing))
    _assert_open(evidence, "f", REASON_TEST_RESULTS_UNAVAILABLE)


def test_an_explicitly_unstable_failure_follows_the_same_rules():
    unstable = {"attribution": {"stable": False, "tracked_digest": "e" * 64}}
    failure = _row("f", "failed", 0, BASE, **unstable)
    _assert_cleared(_reconcile(failure, _row("p", "passed", 1, WITH_VAR)), "f", "p")
    _assert_open(
        _reconcile(failure, _row("p", "passed", 1, WITH_VAR, ("b",))), "f", REASON_FAILED_TESTS_NOT_PROVEN,
    )
    _assert_open(_reconcile(failure, _row("p", "passed", 1, {"X": "1"})), "f", DIFFERENT)
    # The pass still needs its own current-head proof.
    stale = _row("p", "passed", 1, WITH_VAR, attribution={"tracked_digest": "e" * 64})
    _assert_open(
        _reconcile(failure, stale), "f",
        "later pass is not stable current-head at the current tracked digest",
    )


@pytest.mark.parametrize("names", [
    ("BASH_FUNC_x%%",), ("GOOD", "BAD NAME"), ("BAD`NAME",),
    tuple(f"LONG_VARIABLE_NAME_{index:03d}" for index in range(12)),
], ids=["function", "one-of-two", "markup", "too-long"])
def test_names_that_cannot_be_recorded_completely_keep_the_failure(names):
    environment = {**BASE, **{name: "1" for name in names}}
    evidence = _reconcile(_row("f", "failed", 0, BASE), _row("p", "passed", 1, environment))
    _assert_open(evidence, "f", DIFFERENT)


def test_more_than_64_additions_are_compared_in_full_not_capped():
    # The capped diagnostic would miss the change behind the first 64 names.
    many = {f"A{index:03d}": "1" for index in range(70)}
    before = canonical_environment_bytes({"ZZ": "old"})
    assert added_variable_names(before, canonical_environment_bytes({**many, "ZZ": "new"})) is None
    assert len(added_variable_names(before, canonical_environment_bytes({**many, "ZZ": "old"}))) == 70
    assert added_variable_names(before, before) is None
    assert added_variable_names(before, before + b"\x00") is None


def test_caveat_names_round_trip_and_reject_other_text():
    caveat = added_environment_caveat(("A", "_B2"), safe_text=_safe_text)
    assert names_from_caveats(("other", caveat)) == ("A", "_B2")
    for text in (ADDED_ENVIRONMENT_CAVEAT_PREFIX, caveat + ", ", caveat + " x`y`", None, 7):
        assert names_from_caveats((text,)) == ()


# --- Report reader -------------------------------------------------------------


def _record(exit_code=1, *, session="s1", **digests):
    if not digests:
        digests = {"failed" if exit_code else "passed": [_digest("a")]}
    return {"session": session, "seq": 3, "pid": 1, "budget": 2, "mode": "clamp",
            "kind": "outcomes", "exit_code": exit_code, **digests}


CONFIRMED = {"kind": "confirmed", "session": "s1"}


def _read(tmp_path, rows, *, returncode=1, command_class="direct-pytest"):
    path = tmp_path / "report.jsonl"
    path.write_text(
        "".join((row if isinstance(row, str) else json.dumps(row)) + "\n" for row in rows), encoding="utf-8",
    )
    return read_test_outcomes(path, command_class=command_class, returncode=returncode)


def test_reader_accepts_one_well_formed_record(tmp_path):
    nested = {"kind": "nested", "where": "child", "pid": 9}
    result = _read(tmp_path, [CONFIRMED, nested, _record()])
    assert result.exit_code == 1 and result.failed == _digests("a") and result.passed == frozenset()
    assert _digest("a") not in repr(result)
    result = _read(tmp_path, [CONFIRMED, _record(0, passed=[])], returncode=0)
    assert result == TestOutcomes(0)


@pytest.mark.parametrize("rows, kwargs", [
    ([CONFIRMED], {}),
    ([], {}),
    ([CONFIRMED, _record(), _record()], {}),
    ([{"kind": "confirmed", "session": "s0"}, _record()], {}),
    ([_record(session=None)], {}),
    ([CONFIRMED, _record(), "{torn"], {}),
    ([CONFIRMED, _record(), "[1]"], {}),
    ([CONFIRMED, json.dumps(_record())[:-1] + ', "exit_code": 1}'], {}),
    ([CONFIRMED, _record(0)], {}),
    ([CONFIRMED, _record()], {"returncode": 124}),
    ([CONFIRMED, _record()], {"returncode": 130}),
    ([CONFIRMED, _record()], {"returncode": None}),
    ([CONFIRMED, _record(True)], {}),
    ([CONFIRMED, _record(2, failed=[_digest("a")])], {"returncode": 2}),
    ([CONFIRMED, _record(1, passed=[_digest("a")])], {}),
    ([CONFIRMED, _record(1, failed=[_digest("a")], passed=[])], {}),
    ([CONFIRMED, _record(1, failed=[_digest("a")], extra=1)], {}),
    ([CONFIRMED, {k: v for k, v in _record().items() if k != "failed"}], {}),
    ([CONFIRMED, _record(1, failed=["tests/test_x.py::a"])], {}),
    ([CONFIRMED, _record(1, failed=[_digest("a")] * 2)], {}),
    ([CONFIRMED, _record(1, failed="a" * 64)], {}),
    ([CONFIRMED, _record(1, failed=[[]])], {}),
    ([CONFIRMED, _record()], {"command_class": "other"}),
], ids=[
    "no-record", "empty", "duplicate-record", "two-sessions", "no-session", "torn-line", "non-object",
    "duplicate-key", "exit-mismatch", "timeout", "interrupt", "no-returncode", "bool-exit", "exit-2",
    "wrong-list", "both-lists", "extra-key", "no-digests", "raw-node-id", "repeated-digest",
    "string-list", "unhashable", "not-direct-pytest",
])
def test_reader_treats_every_doubt_as_unavailable(tmp_path, rows, kwargs):
    assert _read(tmp_path, rows, **kwargs) is None


def test_reader_bounds_and_missing_report(tmp_path):
    too_many = [f"{index:064x}" for index in range(MAX_OUTCOME_DIGESTS + 1)]
    assert _read(tmp_path, [CONFIRMED, _record(1, failed=too_many)]) is None
    assert len(_read(tmp_path, [CONFIRMED, _record(1, failed=too_many[:-1])]).failed) == MAX_OUTCOME_DIGESTS
    assert _read(tmp_path, [CONFIRMED, _record(), " " * MAX_OUTCOME_REPORT_BYTES]) is None
    for path in (None, tmp_path / "absent"):
        assert read_test_outcomes(path, command_class="direct-pytest", returncode=1) is None


# --- The clearing pass stays usable --------------------------------------------


def _refused_then_clearing():
    """A failure, a pass that skipped its test, then a pass that ran it."""
    return (
        _row("f", "failed", 0, BASE),
        _row("skip", "passed", 1, {**BASE, "SKIP_IT": "1"}, ("b",)),
        _row("p", "passed", 2, WITH_VAR, ("a", "b")),
    )


def _matrix_and_claims(*names):
    """One unit row per name, each claiming the run with that receipt."""
    matrix = parse_risk_test_matrix({
        "applicability": "applicable", "important_exclusions": ["none"],
        "rows": [{
            "row_id": name, "label": name, "entry_path_or_mode": "run-tests", "initial_state": "failure",
            "event": "pass", "expected_outcome": "cleared", "forbidden_side_effects": ["none"],
            "proposed_test_level": "unit", "proposed_test_location": "tests/test_x.py",
            "applicability": "required", "related_scope_item_ids": ["scope"], "execution_owner": "one-shot",
        } for name in names],
    })
    return matrix, SemanticRiskCoverageClaims(tuple(SemanticRiskCoverageClaim(
        row_id=name, execution_refs=(f"ref-{name}",), test_identifiers=("a",),
        test_locations=("tests/test_x.py::a",), workflow_path_claim="path",
        outcome_assertions=("passed",), forbidden_effect_assertions=("none",),
    ) for name in names))


def _matrix_statuses(evidence, *names):
    matrix, claims = _matrix_and_claims(*names)
    result = derive_risk_test_matrix_evidence(
        matrix=matrix, observations=evidence.observations, claims=claims,
        invocation_id="turn-2268", current_head=HEAD, current_tree_digest=TREE,
        authenticated_checkout_head=HEAD, authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )
    return {row.row_id: row.status for row in result.evidence.rows}


def _assert_marks(row, *, refuses_restored):
    assert row.environment_state == "not-compared" and ENVIRONMENT_DIFFERS_CAVEAT not in row.caveats
    assert row.caveats.count(RESTORED_CLEARANCE_REFUSED_CAVEAT) == int(refuses_restored)


def _assert_unlabelled(row, *, refuses_restored):
    """An ordinary pass, with or without the #2290 caveat; admissible either way."""
    _assert_marks(row, refuses_restored=refuses_restored)
    assert _receipt_passes_core(row, claim="current-result")


def _assert_labelled(row):
    assert row.environment_state == "different"
    assert row.caveats.count(ENVIRONMENT_DIFFERS_CAVEAT) == 1
    assert RESTORED_CLEARANCE_REFUSED_CAVEAT not in row.caveats
    assert not _receipt_passes_core(row, claim="current-result")


def test_clearing_pass_is_matrix_evidence_and_the_refused_pass_only_once_the_failure_is_cleared():
    failure, refused, passing = _refused_then_clearing()
    evidence = _reconcile(failure, refused, passing)
    rows = _by_receipt(evidence)
    _assert_cleared(evidence, "f", "p")
    _assert_unlabelled(rows["p"], refuses_restored=False)
    # Issue #2290: no open failure refuses the skipping pass any more.
    _assert_unlabelled(rows["skip"], refuses_restored=True)
    assert _matrix_statuses(evidence, "skip", "p") == {"skip": "verified", "p": "verified"}
    # While the failure is open, the pass it refused stays labelled.
    still_open = _reconcile(failure, refused)
    _assert_open(still_open, "f", REASON_FAILED_TESTS_NOT_PROVEN)
    _assert_labelled(_by_receipt(still_open)["skip"])
    assert _matrix_statuses(still_open, "skip")["skip"] != "verified"


def _validate_turn(monkeypatch, tmp_path, rows, *names):
    """Row statuses from the real validation path; only ``turn-2268`` is selectable."""
    matrix, claims = _matrix_and_claims(*names)
    identity = risk_test_matrix_identity(matrix)
    context = make_approved_plan_context(
        None, expected_hash="a" * 16, expected_subject="b" * 64,
        risk_test_matrix_contract_version=1, risk_test_matrix_payload=matrix.to_payload(),
        risk_test_matrix_changes_payload=(), risk_test_matrix_identity=identity,
        risk_test_matrix_boundary_digest=identity,
    )
    rows = [replace(row, cwd=str(tmp_path)) for row in rows]
    current = tuple(row for row in rows if row.turn_id == "turn-2268")
    monkeypatch.setattr(response_validation, "stable_tracked_tree_snapshot", lambda _cwd: TrackedTreeSnapshot(
        root=str(tmp_path), head=HEAD, digest="d", tracked_digest=TREE,
        status_clean=True, complete=True, stable=True,
    ))
    parsed = replace(validate_structured_coder_followup(structured_coder_followup()), risk_test_matrix_claims=claims)
    derived, _result = response_validation._derive_authenticated_risk_evidence_for_coder(
        parsed, approved_plan_context=context, assigned_workdir=tmp_path, head_sha=HEAD,
        runner=SimpleNamespace(latest_test_turn_id="turn-2268", local_test_observations=lambda: tuple(rows)),
        invocation_id="turn-2268", assigned_worktree_head=HEAD,
        _closed_execution_catalog=current, _journal_observations=current,
    )
    return {row.row_id: row.status for row in derived.risk_test_matrix_evidence.rows}


def test_validation_accepts_a_pass_that_cleared_an_earlier_turns_failure(monkeypatch, tmp_path):
    failure, refused, passing = _refused_then_clearing()
    failure = replace(failure, turn_id="turn-earlier")
    assert _validate_turn(monkeypatch, tmp_path, (failure, refused, passing), "p") == {"p": "verified"}
    # Without the failure both are ordinary passes (#2290).
    assert _validate_turn(monkeypatch, tmp_path, (refused, passing), "p") == {"p": "verified"}


@pytest.mark.parametrize("first, clears_in_turn", [
    (("f1", "failed", 0, {**BASE, "OLD": "1"}), True),
    (("f1", "failed", 0, BASE, ("a", "extra")), True),
    (("f1", "failed", 0, BASE, ("a", "extra")), False),
])
def test_validation_refuses_a_pass_an_earlier_open_failure_refused(monkeypatch, tmp_path, first, clears_in_turn):
    turn = "turn-2268" if clears_in_turn else "turn-earlier"
    rows = [
        _row(*first, turn_id="turn-earlier"), _row("f2", "failed", 1, BASE, turn_id=turn),
        _row("skip", "passed", 2, {**BASE, "SKIP_IT": "1"}, ("b",)), _row("p", "passed", 3, WITH_VAR),
    ]
    assert _validate_turn(monkeypatch, tmp_path, rows, "p")["p"] != "verified"


def test_validation_never_selects_or_relabels_from_an_earlier_turn(monkeypatch, tmp_path):
    # A passing run of an earlier turn is not selectable, and it does not make a
    # current pass in another environment inadmissible.
    old = _row("old", "passed", 0, BASE, turn_id="turn-earlier")
    status = _validate_turn(monkeypatch, tmp_path, (old, _row("p", "passed", 1, WITH_VAR)), "old", "p")
    assert status["old"] != "verified" and status["p"] == "verified"


def test_a_divergent_pass_that_cleared_nothing_by_addition_keeps_its_caveat():
    evidence = _reconcile(
        _row("f", "failed", 0, BASE), _row("p1", "passed", 1, BASE), _row("p2", "passed", 2, WITH_VAR),
    )
    rows = _by_receipt(evidence)
    assert rows["f"].superseded_by == "p1" and names_from_caveats(rows["f"].caveats) == ()
    _assert_unlabelled(rows["p2"], refuses_restored=True)


# --- A difference alone is no refusal (issue #2290) ------------------------------


def test_a_second_pass_with_one_changed_variable_is_admissible(monkeypatch, tmp_path):
    rows = (
        _row("p1", "passed", 0, {**BASE, "VAR": "1"}), _row("p2", "passed", 1, {**BASE, "VAR": "2"}),
    )
    evidence = _reconcile(*rows)
    _assert_unlabelled(_by_receipt(evidence)["p1"], refuses_restored=False)
    _assert_unlabelled(_by_receipt(evidence)["p2"], refuses_restored=True)
    assert _validate_turn(monkeypatch, tmp_path, rows, "p1", "p2") == {"p1": "verified", "p2": "verified"}
    # Reconciling again neither repeats the caveat nor changes the state.
    _assert_unlabelled(_by_receipt(_reconcile(*evidence.observations))["p2"], refuses_restored=True)


@pytest.mark.parametrize("environment", [WITH_VAR, {"PATH": "/other"}], ids=["added", "changed"])
def test_a_failure_on_an_older_tree_does_not_refuse_a_current_pass(monkeypatch, tmp_path, environment):
    rows = (
        _row("old", "failed", 0, BASE, attribution={"tracked_digest": "e" * 64, "head": "f" * 40}),
        _row("p", "passed", 1, environment),
    )
    evidence = _reconcile(*rows)
    assert evidence.authoritative_failures == ()
    old = _by_receipt(evidence)["old"]
    assert old.superseded_by == evidence_module.TREE_CHANGE_SUPERSESSION and old.outcome == "failed"
    _assert_unlabelled(_by_receipt(evidence)["p"], refuses_restored=True)
    assert _validate_turn(monkeypatch, tmp_path, rows, "p") == {"p": "verified"}


def test_a_changed_variable_never_clears_or_hides_a_failure_open_on_the_same_tree(monkeypatch, tmp_path):
    rows = (
        _row("f", "failed", 0, {**BASE, "VAR": "1"}), _row("p", "passed", 1, {**BASE, "VAR": "2"}),
    )
    evidence = _reconcile(*rows)
    _assert_open(evidence, "f", DIFFERENT)
    _assert_labelled(_by_receipt(evidence)["p"])
    assert _validate_turn(monkeypatch, tmp_path, rows, "p")["p"] != "verified"


def test_validation_refuses_a_pass_only_an_earlier_turns_open_failure_labels(monkeypatch, tmp_path):
    failure = _row("f", "failed", 0, {**BASE, "VAR": "1"}, turn_id="turn-earlier")
    passes = (
        _row("p1", "passed", 1, {**BASE, "VAR": "2"}), _row("p2", "passed", 2, {**BASE, "VAR": "3"}),
    )
    # The current turn alone sees two ordinary passes; the journal does not.
    _assert_unlabelled(_by_receipt(_reconcile(*passes))["p2"], refuses_restored=True)
    assert _validate_turn(monkeypatch, tmp_path, passes, "p2") == {"p2": "verified"}
    assert _validate_turn(monkeypatch, tmp_path, (failure, *passes), "p2")["p2"] != "verified"


def _restored_failure_and_differing_live_pass(caveats=("output stream was broker-forwarded",)):
    """A restored failure, a pass of another raw command, then the matching pass."""
    (failure,) = _restore(_reconcile(_row("f", "failed", 0, BASE)))
    return (
        failure,
        # Same normalized command, but its digest keeps it from clearing ``f``.
        _row("p1", "passed", 1, {**BASE, "VAR": "1"}, restart_command_digest="d" * 32),
        _row("p2", "passed", 2, {**BASE, "VAR": "2"}, caveats=caveats),
    )


def test_a_restored_failure_still_refuses_a_live_pass_that_differs_from_an_earlier_run():
    failure, other, passing = _restored_failure_and_differing_live_pass()
    evidence = _reconcile(failure, other, passing)
    _assert_open(evidence, "f", DIFFERENT)
    _assert_unlabelled(_by_receipt(evidence)["p2"], refuses_restored=True)
    # Without the differing run the same pass clears it, so the caveat decides.
    assert _by_receipt(_reconcile(failure, passing))["f"].superseded_by == "p2"


@pytest.mark.parametrize("with_other", [True, False])
def test_the_refusal_for_a_restored_failure_survives_further_restarts(with_other):
    # More generic caveats than the transport keeps per row.
    evidence = _reconcile(*_restored_failure_and_differing_live_pass(
        tuple(f"generic caveat {index}" for index in range(6))
    ))
    for _cycle in range(2):
        restored = [row for row in _restore(evidence) if with_other or row.receipt_id != "p1"]
        assert RESTORED_CLEARANCE_REFUSED_CAVEAT in _by_receipt(SimpleNamespace(observations=restored))["p2"].caveats
        evidence = _reconcile(*restored, registry=EnvironmentIdentityRegistry())
        assert evidence.authoritative_failures == ("f",)
        assert _by_receipt(evidence)["f"].superseded_by is None


def test_a_clearing_pass_loses_every_mark_and_clears_the_restored_failure():
    evidence = _reconcile(*_refused_then_clearing())
    _assert_cleared(evidence, "f", "p")
    _assert_unlabelled(_by_receipt(evidence)["p"], refuses_restored=False)
    restored = [row for row in _restore(evidence) if row.receipt_id != "skip"]
    after = _reconcile(*restored, registry=EnvironmentIdentityRegistry())
    assert _by_receipt(after)["f"].superseded_by == "p" and after.authoritative_failures == ()


# --- Restarts ------------------------------------------------------------------


@pytest.mark.parametrize("with_refused", [False, True])
def test_restart_clears_again_only_through_the_cross_restart_rule(with_refused):
    failure, refused, passing = _refused_then_clearing()
    rows = (failure, refused, passing) if with_refused else (failure, passing)
    restored = _restore(_reconcile(*rows))
    evidence = _reconcile(*restored, registry=EnvironmentIdentityRegistry())
    row = _by_receipt(evidence)["f"]
    assert row.superseded_by == "p" and evidence.authoritative_failures == ()
    assert CROSS_RESTART_SUPERSESSION_CAVEAT in row.caveats and names_from_caveats(row.caveats) == ()
    # Neither the persisted names nor the refused pass clear it on their own.
    without = _reconcile(*(item for item in restored if item.receipt_id != "p"))
    assert without.authoritative_failures == ("f",)
    assert names_from_caveats(_by_receipt(without)["f"].caveats) == ()


@pytest.mark.parametrize("variant", ["removed-variable", "skipped-extra-test"])
def test_restart_never_clears_a_failure_the_live_rule_refused(variant):
    if variant == "removed-variable":
        first, reason = _row("f1", "failed", 0, {**BASE, "OLD": "1"}), DIFFERENT
    else:
        first, reason = _row("f1", "failed", 0, BASE, ("a", "extra")), REASON_FAILED_TESTS_NOT_PROVEN
    live = _reconcile(first, _row("f2", "failed", 1, BASE), _row("p", "passed", 2, WITH_VAR))
    _assert_open(live, "f1", reason)
    _assert_cleared(live, "f2", "p")
    assert ENVIRONMENT_DIFFERS_CAVEAT in _by_receipt(live)["p"].caveats
    restored = _restore(live)
    assert _reconcile(*restored).authoritative_failures == ("f1", "f2")
    # A later pass that no open live failure refused clears both.
    later = _reconcile(*restored, _row("p3", "passed", 3, WITH_VAR, ("a", "extra")))
    assert later.authoritative_failures == ()


def _assert_refused_repeat_survives_restart(first_environment, repeated, reason):
    """F, then two passes in one other environment that never ran F's test (#2269)."""
    live = _reconcile(
        _row("f", "failed", 0, first_environment),
        _row("p1", "passed", 1, repeated, ("b",)), _row("p2", "passed", 2, repeated, ("b",)),
    )
    _assert_open(live, "f", reason)
    for receipt in ("p1", "p2"):
        row = _by_receipt(live)[receipt]
        assert row.environment_state == "different"
        assert row.caveats.count(ENVIRONMENT_DIFFERS_CAVEAT) == 1
    restored = _restore(live)
    evidence = _reconcile(*restored, registry=EnvironmentIdentityRegistry())
    assert evidence.authoritative_failures == ("f",)
    assert _by_receipt(evidence)["f"].superseded_by is None
    # The label is what refuses it: P2 alone is refused as well.
    alone = _reconcile(*(row for row in restored if row.receipt_id != "p1"))
    assert alone.authoritative_failures == ("f",)


def test_restart_refuses_a_repeated_pass_that_added_a_variable():
    _assert_refused_repeat_survives_restart(BASE, {**BASE, "SKIP_IT": "1"}, REASON_FAILED_TESTS_NOT_PROVEN)


@pytest.mark.parametrize("repeated", [{**BASE, "OLD": "2"}, BASE], ids=["changed", "removed"])
def test_restart_refuses_a_repeated_pass_that_changed_or_removed_a_variable(repeated):
    _assert_refused_repeat_survives_restart({**BASE, "OLD": "1"}, repeated, DIFFERENT)


def test_restart_refuses_a_pass_that_only_matches_a_nearer_failure():
    live = _reconcile(
        _row("f1", "failed", 0, {**BASE, "OLD": "1"}), _row("f2", "failed", 1, BASE), _row("p", "passed", 2, BASE),
    )
    _assert_open(live, "f1", DIFFERENT)
    assert _by_receipt(live)["f2"].superseded_by == "p"
    assert _by_receipt(live)["p"].caveats.count(ENVIRONMENT_DIFFERS_CAVEAT) == 1
    restored = _restore(live)
    # The label also stops the pass from clearing f2 again, so both need a new one.
    assert _reconcile(*restored).authoritative_failures == ("f1", "f2")
    assert _reconcile(*restored, _row("p3", "passed", 3, BASE)).authoritative_failures == ()


def test_a_failure_cleared_later_in_the_same_reconcile_labels_no_refused_pass():
    skipping = {**BASE, "SKIP_IT": "1"}
    evidence = _reconcile(
        _row("f", "failed", 0, BASE), _row("p1", "passed", 1, skipping, ("b",)),
        _row("p2", "passed", 2, skipping, ("b",)), _row("p3", "passed", 3, BASE),
    )
    rows = _by_receipt(evidence)
    assert rows["f"].superseded_by == "p3" and evidence.authoritative_failures == ()
    assert rows["p2"].environment_state == "equivalent"
    assert ENVIRONMENT_DIFFERS_CAVEAT not in rows["p2"].caveats


def test_an_unknown_environment_comparison_claims_no_difference():
    (restored,) = _restore(_reconcile(_row("p", "passed", 1, WITH_VAR)))
    evidence = _reconcile(_row("f", "failed", 0, BASE), restored)
    _assert_open(evidence, "f", "environment identity is unknown")
    row = _by_receipt(evidence)["p"]
    assert row.environment_state != "different" and ENVIRONMENT_DIFFERS_CAVEAT not in row.caveats


@pytest.mark.parametrize("with_refused", [False, True])
@pytest.mark.parametrize("restored_first", [True, False])
def test_restored_and_live_failures_are_cleared_by_one_pass(with_refused, restored_first):
    old_minute, live_minute = (0, 1) if restored_first else (1, 0)
    (old,) = _restore(_reconcile(_row("old", "failed", old_minute, BASE)))
    live = [_row("f", "failed", live_minute, BASE)]
    if with_refused:
        live.append(_row("skip", "passed", 2, {**BASE, "SKIP_IT": "1"}, ("b",)))
    evidence = _reconcile(old, *live, _row("p", "passed", 3, WITH_VAR))
    _assert_cleared(evidence, "f", "p")
    assert _by_receipt(evidence)["old"].superseded_by == "p"
    assert evidence.authoritative_failures == ()


# --- Real broker, real pytest --------------------------------------------------

SENTINEL = "sentinel-value-2268"
PROJECT = f'''
import os
import pytest

@pytest.mark.parametrize("value", ["{SENTINEL}"])
@pytest.mark.skipif("SKIP_REDIS" in os.environ, reason="skipped by flag")
def test_needs_redis(value):
    assert os.environ.get("TEST_REDIS_URL") == value

def test_plain():
    pass
'''
BROKEN_IMPORT = '''
import os
import pytest
if "SKIP_BROKEN" in os.environ:
    pytest.skip("skipped by flag", allow_module_level=True)
raise RuntimeError("cannot import")
'''


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


class _Broker:
    """One real broker with worker enforcement over a small committed project."""

    def __init__(self, tmp_path, files):
        self.root = tmp_path / "repo"
        self.root.mkdir()
        for name, content in files.items():
            (self.root / name).write_text(content, encoding="utf-8")
        _git(self.root, "init", "-q")
        _git(self.root, "add", "-A")
        _git(self.root, "-c", "user.name=T", "-c", "user.email=t@example.invalid", "commit", "-qm", "initial")
        self.registry = EnvironmentIdentityRegistry()
        self.catalog = RerunCatalog()
        self.server = BrokerServer(
            root=self.root, turn_id="turn-2268", environment_registry=self.registry, rerun_catalog=self.catalog,
        )
        self.server.set_execution_context(
            containment_handle=None, process_started=None, process_finished=None,
            worker_budget=WorkerBudget(2, "derived", "clamp", "cpu", {}, False),
        )
        self.server._worker_lock_root = tmp_path / "locks"

    def __enter__(self):
        self.server.start()
        return self

    def __exit__(self, *_exc):
        self.server.stop()

    def run(self, *extra, rerun_of=None, **added):
        environment = {
            "PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1",
            # Never wait on the host's real shared worker pool.
            "AGENT_LOOP_TEST_WORKER_HOST_SHARING": "off", **self.server.environment,
            "AGENT_LOOP_INVOCATION_ID": self.server.turn_id, **added,
        }
        argv = [] if rerun_of else [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *extra]
        return BrokerClient(environment).run(argv, timeout_seconds=60, cwd=self.root, rerun_of=rerun_of)

    def evidence(self):
        return reconcile_test_observations(
            self.server.journal, current_head=_git(self.root, "rev-parse", "HEAD").strip(),
            current_snapshot=stable_tracked_tree_snapshot(self.root), registry=self.registry,
        )


needs_linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the test broker requires Linux")


@needs_linux
@pytest.mark.parametrize("workers", ["0", "2"])
def test_broker_missing_variable_is_cleared_and_no_value_leaves_the_process(tmp_path, workers, capfd):
    if workers != "0":
        pytest.importorskip("xdist")
    with _Broker(tmp_path, {"test_sample.py": PROJECT}) as broker:
        first = broker.run("-n", workers) if workers != "0" else broker.run()
        replay = broker.run(rerun_of=first.receipt_id)
        assert (first.outcome, replay.outcome) == ("failed", "failed"), first.output_tail
        open_evidence = broker.evidence()
        passing = broker.run(*(("-n", workers) if workers != "0" else ()), TEST_REDIS_URL=SENTINEL)
        assert passing.outcome == "passed", passing.output_tail
        evidence = broker.evidence()
        journal = broker.server.journal
    for failure in (first, replay):
        _assert_cleared(evidence, failure.receipt_id, passing.receipt_id)
    assert evidence.authoritative_failures == ()
    encoded = canonicalize_bounded_evidence(bounded_evidence_for_round(evidence))
    citation = SimpleNamespace(
        command=" ".join(journal[2].command), receipt_id=passing.receipt_id, claim="current-result",
    )
    comment = _render_test_observation_citations(
        [citation], local_test_evidence=encoded, current_test_turn_id="turn-2268",
    )
    assert "TEST_REDIS_URL" in encoded and "TEST_REDIS_URL" in comment
    captured = capfd.readouterr()
    node_digest = _digest(f"test_sample.py::test_needs_redis[{SENTINEL}]")
    assert journal[0].test_outcomes.failed == {node_digest}
    outputs = {
        "encoded": encoded, "comment": comment, "stderr": captured.err,
        "projections": json.dumps([row.live_projection() for row in journal]),
        "evidence": json.dumps(evidence.to_dict()), "repr": repr(journal) + repr(evidence),
        "prompt": unsuperseded_failure_rerun_block(open_evidence, broker.catalog, broker.root),
        "stop": unsuperseded_receipts_sentence(bounded_evidence_for_round(open_evidence)),
    }
    assert outputs["prompt"] and outputs["stop"]
    for name, text in outputs.items():
        assert SENTINEL not in text and node_digest not in text, name


@needs_linux
@pytest.mark.parametrize("added", [
    {"SKIP_REDIS": "1"},
    {"PYTEST_ADDOPTS": "--deselect=test_sample.py::test_needs_redis"},
    {"PYTEST_ADDOPTS": "-k test_plain"},
], ids=["skip", "deselect", "keyword"])
def test_broker_addition_that_avoids_the_failed_test_never_clears(tmp_path, added):
    with _Broker(tmp_path, {"test_sample.py": PROJECT}) as broker:
        failure = broker.run()
        passing = broker.run(**added)
        evidence = broker.evidence()
    assert (failure.outcome, passing.outcome, passing.returncode) == ("failed", "passed", 0)
    _assert_open(evidence, failure.receipt_id, REASON_FAILED_TESTS_NOT_PROVEN)


@needs_linux
def test_broker_collection_error_beside_a_failed_test_is_never_cleared(tmp_path):
    files = {"test_sample.py": PROJECT, "test_broken.py": BROKEN_IMPORT}
    with _Broker(tmp_path, files) as broker:
        failure = broker.run("--continue-on-collection-errors")
        passing = broker.run("--continue-on-collection-errors", TEST_REDIS_URL=SENTINEL, SKIP_BROKEN="1")
        evidence = broker.evidence()
    assert (failure.returncode, passing.returncode) == (1, 0), failure.output_tail
    _assert_open(evidence, failure.receipt_id, REASON_TEST_RESULTS_UNAVAILABLE)


# --- Naming the variables that differ (issue #2280) ------------------------------


def _line(current, earlier, receipt="earlier"):
    return describe_environment_difference(
        canonical_environment_bytes(current), canonical_environment_bytes(earlier), receipt, safe_text=_safe_text,
    )


def test_difference_line_names_added_changed_and_removed_variables_without_values():
    line = _line({"ADDED": "value-1", "CHANGED": "value-2", "SAME": "s"}, {"CHANGED": "value-3", "GONE": "value-4", "SAME": "s"})
    assert line == (
        "environment differs from earlier run earlier of the same command; "
        "variable name(s): ADDED, CHANGED, GONE; values are never shown"
    )


@pytest.mark.parametrize("names, shown, hidden", [
    ([f"NAME_{i:03d}" for i in range(100)], [f"NAME_{i:03d}" for i in range(MAX_DIFFERENCE_NAMES)], 84),
    # A name that does not fit is counted and does not hide a later one.
    (["A" * 8193, "Z"], ["Z"], 1),
    (["ODD NAME", "BASH_FUNC_x%%", "\u96ea", "OK", "TRICK\nLINE"], ["OK"], 4),
    (["odd-name"], [], 1),
])
def test_difference_line_is_bounded_and_only_counts_odd_names(names, shown, hidden):
    line = _line({name: "secret" for name in names}, {})
    assert f"variable name(s): {', '.join(shown) or 'none can be shown'} (+{hidden} more not shown);" in line
    assert len(line.encode("utf-8")) <= MAX_DIFFERENCE_LINE_BYTES
    assert "secret" not in line and "\n" not in line and _safe_text(line, MAX_DIFFERENCE_LINE_BYTES) == line


def test_difference_line_stays_within_the_byte_bound_for_long_names():
    names = [f"{letter * 200}" for letter in "ABCDEFGH"]
    line = _line({name: "x" for name in names}, {})
    assert len(line.encode("utf-8")) <= MAX_DIFFERENCE_LINE_BYTES
    assert 0 < sum(name in line for name in names) < len(names)


@pytest.mark.parametrize("raw", [b"\x00", b"\x00\x00\x00\x09abc", b"\x00\x00\x00\x01\xff\x00\x00\x00\x00"])
def test_difference_line_survives_malformed_bytes(raw):
    good = canonical_environment_bytes({"A": "secret"})
    for pair in ((raw, good), (good, raw)):
        line = describe_environment_difference(*pair, "earlier", safe_text=_safe_text)
        assert "the variable names are unavailable" in line and "secret" not in line


def test_difference_line_from_an_older_or_odd_broker_is_ignored():
    assert decode_environment_difference({}, safe_text=_safe_text) == ""
    assert decode_environment_difference({"environment_difference": ["X"]}, safe_text=_safe_text) == ""
    long = decode_environment_difference({"environment_difference": "x\x1b[31m" * 5000}, safe_text=_safe_text)
    assert "\x1b" not in long and len(long.encode("utf-8")) <= MAX_DIFFERENCE_LINE_BYTES


def test_reconcile_names_the_differing_earlier_row_and_none_when_equivalent():
    rows = [_row("one", "passed", 0, {**BASE, "VAR": "1"}), _row("two", "passed", 1, {**BASE, "VAR": "2"}),
            _row("three", "passed", 2, {**BASE, "VAR": "2"})]
    evidence = _reconcile(*rows)
    assert [(later, earlier) for later, earlier, _line in evidence.environment_differences] == [("two", "one")]
    assert [row.environment_state for row in evidence.observations] == ["not-compared", "not-compared", "equivalent"]
    _assert_unlabelled(evidence.observations[1], refuses_restored=True)


def test_reconcile_names_nothing_for_a_pass_whose_label_was_withdrawn():
    evidence = _reconcile(_row("f", "failed", 0, BASE), _row("p", "passed", 1, WITH_VAR))
    _assert_cleared(evidence, "f", "p")
    assert evidence.environment_differences == ()


@pytest.mark.parametrize("failed", [
    {"outcome": "timed_out", "returncode": 124},
    {"outcome": "failed", "command": ("npm", "test")},
], ids=["timed-out", "not-pytest"])
def test_the_pr_label_never_keeps_a_failure_open_or_adds_a_caveat(failed):
    # Issue #2288: neither row has per-test results, so the added-variable rule
    # could not clear these failures if the label took part in the comparison.
    same = {"test_outcomes": None, "command": failed.get("command", COMMAND)}
    evidence = _reconcile(
        _row("f", failed["outcome"], 0, BASE, **same, returncode=failed.get("returncode", 1)),
        _row("p", "passed", 1, {**BASE, "AGENT_LOOP_RUN_PR": "2288"}, **same),
    )
    rows = _by_receipt(evidence)
    assert rows["f"].superseded_by == "p"
    assert evidence.authoritative_failures == () and evidence.environment_differences == ()
    assert rows["p"].environment_state == "equivalent"
    for row in rows.values():
        assert names_from_caveats(row.caveats) == () and ENVIRONMENT_DIFFERS_CAVEAT not in row.caveats


VALUES = ("private-value-one-2280", "private-value-two-2280")
SIMPLE = {"test_sample.py": "def test_plain():\n    pass\n"}


@needs_linux
def test_broker_result_names_one_changed_variable_and_no_value_leaves_the_process(tmp_path, capfd):
    with _Broker(tmp_path, SIMPLE) as broker:
        first, second = (broker.run(DIFFERING_NAME=value) for value in VALUES)
        evidence = broker.evidence()
        journal, catalog = broker.server.journal, broker.server.live_execution_catalog()
    assert (first.outcome, second.outcome) == ("passed", "passed"), second.output_tail
    assert first.environment_difference == ""
    line = second.environment_difference
    assert "variable name(s): DIFFERING_NAME;" in line and first.receipt_id in line
    # A real run's suite-start probe may be unavailable, so only the marks are checked.
    _assert_marks(evidence.observations[0], refuses_restored=False)
    _assert_marks(evidence.observations[1], refuses_restored=True)
    captured = capfd.readouterr()
    outputs = {
        "evidence": json.dumps(evidence.to_dict()), "round": bounded_evidence_for_round(evidence),
        "projections": json.dumps([row.live_projection() for row in journal]), "catalog": json.dumps(catalog),
        "repr": repr((journal, evidence, first, second)), "captured": captured.out + captured.err,
    }
    for name, text in outputs.items():
        assert "DIFFERING_NAME" not in text, name
        assert not any(value in text for value in VALUES), name
    assert not any(value in line for value in VALUES)


@needs_linux
def test_broker_result_is_silent_for_equivalent_environments(tmp_path):
    with _Broker(tmp_path, SIMPLE) as broker:
        results = [broker.run(VAR="same", CODEX_TOOL_CALL_ID=call) for call in ("a", "a", "b")]
        evidence = broker.evidence()
    assert [item.environment_difference for item in results] == ["", "", ""]
    assert [row.environment_state for row in evidence.observations] == ["not-compared", "equivalent", "equivalent"]
    assert evidence.environment_differences == ()


@needs_linux
def test_broker_result_is_silent_when_the_pr_label_appears(tmp_path):
    with _Broker(tmp_path, SIMPLE) as broker:
        first, second = broker.run(), broker.run(AGENT_LOOP_RUN_PR="2288")
        evidence = broker.evidence()
    assert (first.outcome, second.outcome) == ("passed", "passed"), second.output_tail
    assert (first.environment_difference, second.environment_difference) == ("", "")
    assert [row.environment_state for row in evidence.observations] == ["not-compared", "equivalent"]


@needs_linux
def test_broker_result_names_a_difference_against_an_earlier_coder_turn(tmp_path, capfd):
    from coding_review_agent_loop.containment import default_policy
    from coding_review_agent_loop.runner import Runner

    root = tmp_path / "repo"
    root.mkdir()
    (root / "test_sample.py").write_text(SIMPLE["test_sample.py"], encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=T", "-c", "user.email=t@example.invalid", "commit", "-qm", "initial")
    runner = Runner(containment_policy=default_policy(mode="off", cache_dir=tmp_path / ".runtime"))
    results = []
    for value in VALUES:
        broker, turn_id = runner._start_test_broker(cwd=root, role="coder", env=None)
        assert broker is not None
        try:
            results.append(BrokerClient({
                "PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1",
                "AGENT_LOOP_TEST_WORKER_HOST_SHARING": "off", **broker.environment,
                "AGENT_LOOP_INVOCATION_ID": turn_id, "DIFFERING_NAME": value,
            }).run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], timeout_seconds=60, cwd=root,
            ))
            catalog = broker.live_execution_catalog()
        finally:
            runner._finish_test_broker(broker, turn_id)
    first, second = results
    assert (first.outcome, second.outcome) == ("passed", "passed"), second.output_tail
    assert first.environment_difference == ""
    assert "variable name(s): DIFFERING_NAME;" in second.environment_difference
    assert first.receipt_id in second.environment_difference
    # The earlier row only explains the difference; it is never selectable here.
    assert len(catalog) == 1 and first.receipt_id not in json.dumps(catalog)
    assert [row.receipt_id for row in runner.current_test_turn_observations()] == [second.receipt_id]
    # The run log explains the same pair as the coder's result.
    capfd.readouterr()
    rendered = runner.render_local_test_evidence(cwd=root)
    log = capfd.readouterr().err
    assert second.environment_difference in log and second.receipt_id in log
    assert "DIFFERING_NAME" not in rendered
    assert not any(value in text for value in VALUES for text in (log, rendered, second.environment_difference))


@needs_linux
@pytest.mark.parametrize("problem", ["malformed", "raises"])
def test_broker_run_is_unaffected_when_names_cannot_be_computed(tmp_path, monkeypatch, problem):
    with _Broker(tmp_path, SIMPLE) as broker:
        first = broker.run(DIFFERING_NAME=VALUES[0])
        if problem == "malformed":
            (row,) = broker.server._journal
            broker.server._journal[0] = replace(
                row, environment_identity=EnvironmentIdentity(row.environment_identity.process_token, b"\x00"),
            )
        with monkeypatch.context() as patched:
            if problem == "raises":
                def fail(*_args, **_kwargs):
                    raise RuntimeError("synthetic diagnostic failure")

                patched.setattr(evidence_module, "reconcile_test_observations", fail)
            second = broker.run(DIFFERING_NAME=VALUES[1])
        evidence = broker.evidence()
    assert (second.outcome, second.returncode) == ("passed", 0), second.output_tail
    assert ("names are unavailable" in second.environment_difference) is (problem == "malformed")
    assert [row.receipt_id for row in evidence.observations] == [first.receipt_id, second.receipt_id]
    _assert_marks(evidence.observations[1], refuses_restored=True)
