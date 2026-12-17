"""Unit tests for the requirement-change planner-first decision (#2239)."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from coding_review_agent_loop.plan_requirement_change import (
    REQUIREMENT_DISPOSITION_BLOCKER_REASON,
    RoundWorkState,
    completed_reviews_allow_skip,
    current_round_work_state,
    open_disposition_blocker,
    requirement_change_budget_message,
    requirement_change_needs_planner_first,
    requirement_digest_only_change,
)
from coding_review_agent_loop.plan_review_scheduling import (
    PLAN_HISTORY_CONTRADICTORY_KEY,
    PLAN_HISTORY_INTACT,
    PlanCandidateKey,
)
from coding_review_agent_loop.protocol import UnresolvedReviewItem


def _key(requirements="req-1", **override):
    values = dict(
        subject="subject",
        aggregate_plan_identity="aggregate",
        execution_strategy_identity="strategy",
        risk_test_matrix_identity="matrix",
        surfaced_requirement_id_digest=requirements,
    )
    values.update(override)
    return PlanCandidateKey(**values)


CURRENT = _key("req-2")
STALE = _key("req-1")


def _record(key, state="approved"):
    return SimpleNamespace(key=key, metadata=SimpleNamespace(state=state))


def _key_of(record):
    return record.key


def _decide(**override):
    values = dict(
        staged_planning=True,
        history_class=PLAN_HISTORY_INTACT,
        previous_key=STALE,
        current_key=CURRENT,
        surfaced_requirement_ids=("hr-1",),
        dispositions_complete=False,
        round_work=RoundWorkState(),
        approved_shortcut=False,
        ownership_review_failure=None,
        premature_secondary_stop=False,
    )
    values.update(override)
    return requirement_change_needs_planner_first(**values)


def test_skip_fires_when_every_condition_holds():
    assert _decide()


@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"staged_planning": False}, id="a-all-reviewers"),
        pytest.param({"history_class": PLAN_HISTORY_CONTRADICTORY_KEY}, id="b-degraded"),
        pytest.param({"history_class": None}, id="b-unclassified"),
        pytest.param({"previous_key": None}, id="c-no-previous-key"),
        pytest.param({"previous_key": CURRENT}, id="c-exact-match"),
        pytest.param({"previous_key": _key("req-1", aggregate_plan_identity="other")}, id="c-plan-changed"),
        pytest.param({"previous_key": _key("req-1", execution_strategy_contract_version=None)}, id="c-incomplete"),
        pytest.param({"surfaced_requirement_ids": ()}, id="d-no-requirements"),
        pytest.param({"dispositions_complete": True}, id="e-dispositions-complete"),
        pytest.param({"round_work": RoundWorkState(reconciled=True)}, id="f1-reconciled"),
        pytest.param({"round_work": RoundWorkState(spool_records=True)}, id="f2-spool"),
        pytest.param({"round_work": RoundWorkState(failed_seat_retry=True)}, id="f3-failed-seat"),
        pytest.param({"round_work": RoundWorkState(completed_reviews_allow_skip=False)}, id="f4-review"),
        pytest.param({"approved_shortcut": True}, id="g-shortcut"),
        pytest.param({"ownership_review_failure": "ownership"}, id="g-ownership"),
        pytest.param({"premature_secondary_stop": True}, id="h-premature-secondary"),
    ],
)
def test_each_condition_blocks_the_skip(override):
    assert not _decide(**override)


def test_digest_only_change_requires_identity_match_and_exact_mismatch():
    assert requirement_digest_only_change(STALE, CURRENT)
    assert not requirement_digest_only_change(CURRENT, CURRENT)
    assert not requirement_digest_only_change(None, CURRENT)
    assert not requirement_digest_only_change(_key("req-1", subject="other"), CURRENT)


def _allow(records, binding="stale"):
    return completed_reviews_allow_skip(
        records, current_key=CURRENT, key_of=_key_of, approval_binding=lambda _record: binding
    )


def test_stale_digest_reviews_do_not_block_the_skip():
    assert _allow([])
    assert _allow([_record(STALE), _record(STALE, state="blocking")])


@pytest.mark.parametrize(
    "record,binding",
    [
        pytest.param(_record(None), "stale", id="no-key"),
        pytest.param(_record(CURRENT), "bound", id="exact-key"),
        pytest.param(_record(CURRENT, state="blocking"), "stale", id="exact-key-blocking"),
        pytest.param(_record(_key("req-1", risk_test_matrix_identity="x")), "stale", id="plan-component"),
        pytest.param(_record(STALE), "unproven", id="unproven-approval"),
        pytest.param(_record(STALE), "bound", id="bound-approval"),
    ],
)
def test_non_stale_same_round_reviews_block_the_skip(record, binding):
    assert not _allow([_record(STALE), record], binding=binding)


def _resume(**override):
    values = dict(round_number=3, reconciled=False, completed_reviews=())
    values.update(override)
    return SimpleNamespace(**values)


def _work(resume, **override):
    values = dict(
        round_number=3,
        spool_records=False,
        failed_seat_retry=False,
        current_key=CURRENT,
        key_of=_key_of,
        approval_binding=lambda _record: "stale",
    )
    values.update(override)
    return current_round_work_state(resume, **values)


def test_coder_only_or_empty_anchor_is_not_current_round_work():
    assert _work(None) == RoundWorkState()
    assert _work(_resume()) == RoundWorkState()
    # A resume of another round never blocks this one.
    assert _work(_resume(round_number=2, reconciled=True, completed_reviews=(_record(None),))) == RoundWorkState()


def test_current_round_work_state_reports_each_preserved_kind():
    assert _work(_resume(reconciled=True)).reconciled
    assert _work(_resume(), spool_records=True).spool_records
    assert _work(_resume(), failed_seat_retry=True).failed_seat_retry
    assert not _work(_resume(completed_reviews=(_record(CURRENT),))).completed_reviews_allow_skip
    assert _work(_resume(completed_reviews=(_record(STALE),))).completed_reviews_allow_skip


def _item(**override):
    values = dict(
        item_id="item-4",
        reviewer="Orchestrator",
        source_round=2,
        text=REQUIREMENT_DISPOSITION_BLOCKER_REASON,
        status="blocking",
    )
    values.update(override)
    return UnresolvedReviewItem(**values)


def test_open_disposition_blocker_is_reused_only_when_open_and_identical():
    blocker = _item()
    assert open_disposition_blocker([_item(item_id="item-1", reviewer="Codex"), blocker]) is blocker
    assert open_disposition_blocker([replace(blocker, status="resolved")]) is None
    assert open_disposition_blocker([replace(blocker, reviewer="Codex")]) is None
    assert open_disposition_blocker([replace(blocker, text="Other orchestrator item.")]) is None
    assert open_disposition_blocker([]) is None


def test_budget_message_is_specific_and_not_a_reviewer_blocker():
    message = requirement_change_budget_message(issue_number=56, budget_label="3")
    assert "requirement set had changed" in message
    assert "--max-rounds" in message
    assert "still reported blocking plan issues" not in message
