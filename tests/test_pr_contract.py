"""Version-2 PR contract codec (#827)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from coding_review_agent_loop.errors import AgentLoopError
from coding_review_agent_loop.pr_contract import (
    PR_CONTRACT_SUPERSESSION_COMBINED,
    decode_pr_contract,
    decode_pr_contract_v2,
    encode_pr_contract,
    encode_pr_contract_v2,
    find_latest_pr_contract,
    format_pr_contract_comment,
    format_pr_contract_v2_comment,
    make_pr_contract,
    make_pr_contract_v2,
    pr_contract_record_hash,
)
from coding_review_agent_loop.protocol_markers import PR_COMMENT_SURFACE, TrustedBody

REPO = "OWNER/REPO"
ISSUE = 813
PR = 826
FLOW_ISSUE = "issue-implementation"
FLOW_APPROVED_PLAN = "approved-plan-implementation"
PLAN_HASH = "0123456789abcdef"
TX = "a" * 64


def v1_contract(origin_flow=FLOW_ISSUE, ids=(ISSUE,), supersedes_hash=None):
    return make_pr_contract(
        repository=REPO,
        pr_number=PR,
        origin_flow=origin_flow,
        expected_closing_issue_ids=ids,
        primary_issue_number=ISSUE,
        supersedes_hash=supersedes_hash,
    )


def v1_contract_comment(contract=None):
    return SimpleNamespace(body=format_pr_contract_comment(contract or v1_contract()))


V1_HASH = pr_contract_record_hash(v1_contract())


def _v2(**overrides):
    fields = dict(
        repository=REPO,
        pr_number=PR,
        origin_flow="issue-implementation",
        expected_closing_issue_ids=(ISSUE,),
        transaction_id=TX,
        primary_issue_number=ISSUE,
    )
    fields.update(overrides)
    return make_pr_contract_v2(**fields)


def test_v2_contract_round_trips_and_renders_one_trusted_pr_comment_record():
    contract = _v2(supersession_kind="flow-correction", supersedes_record_hash=V1_HASH)
    assert decode_pr_contract_v2(encode_pr_contract_v2(contract)) == contract
    body = TrustedBody.canonical(
        format_pr_contract_v2_comment(contract),
        surface=PR_COMMENT_SURFACE,
        expected_tokens=("AGENT_PR_EXPECTED_CLOSING_ISSUES",),
    )
    assert TX in body and "flow-correction" in body


@pytest.mark.parametrize(
    "overrides",
    [
        {"transaction_id": "short"},
        {"transaction_id": None},
        {"supersession_kind": "flow-correction"},
        {"supersedes_record_hash": V1_HASH},
        {"supersession_kind": "rename", "supersedes_record_hash": V1_HASH},
        {"supersession_kind": "closing-widening", "supersedes_record_hash": "zz"},
        {"origin_flow": "sideways"},
        {"pr_number": 0},
        {"primary_issue_number": True},
    ],
)
def test_v2_contract_codec_is_strict(overrides):
    with pytest.raises(AgentLoopError):
        _v2(**overrides)


def test_v2_decoder_rejects_v1_payloads_extra_keys_and_a_wrong_contract_hash():
    with pytest.raises(AgentLoopError, match="expected exactly"):
        decode_pr_contract_v2(encode_pr_contract(v1_contract()))
    with pytest.raises(AgentLoopError, match="contract_hash is invalid"):
        encode_pr_contract_v2(
            decode_pr_contract_v2(encode_pr_contract_v2(replace(_v2(), contract_hash="0" * 64)))
        )


def test_record_hash_identifies_flow_not_only_closing_ids():
    direct, planned = v1_contract(), v1_contract(origin_flow=FLOW_APPROVED_PLAN)
    assert direct.contract_hash == planned.contract_hash
    assert pr_contract_record_hash(direct) != pr_contract_record_hash(planned)
    assert pr_contract_record_hash(_v2()) != pr_contract_record_hash(_v2(transaction_id="b" * 64))


def test_existing_entry_points_still_reject_a_v2_payload_exactly_as_before():
    body = format_pr_contract_v2_comment(_v2())
    with pytest.raises(AgentLoopError, match="expected exactly"):
        decode_pr_contract(encode_pr_contract_v2(_v2()))
    with pytest.raises(AgentLoopError, match="expected exactly"):
        find_latest_pr_contract([SimpleNamespace(body=body)], repository=REPO, pr_number=PR)
    # Version-1 behavior is untouched, including the divergence outcome for a
    # same-scope flow change.
    v1_direct = v1_contract_comment()
    v1_planned = v1_contract_comment(v1_contract(origin_flow=FLOW_APPROVED_PLAN))
    assert find_latest_pr_contract([v1_direct], repository=REPO, pr_number=PR) == v1_contract()
    with pytest.raises(AgentLoopError, match="Divergent"):
        find_latest_pr_contract([v1_direct, v1_planned], repository=REPO, pr_number=PR)



def test_combined_supersession_kind_round_trips_and_unknown_kinds_are_rejected():
    contract = _v2(
        expected_closing_issue_ids=(ISSUE, 900),
        supersession_kind=PR_CONTRACT_SUPERSESSION_COMBINED,
        supersedes_record_hash=V1_HASH,
    )
    assert decode_pr_contract_v2(encode_pr_contract_v2(contract)) == contract
    with pytest.raises(AgentLoopError):
        _v2(
            supersession_kind="closing-widening+flow-correction",
            supersedes_record_hash=V1_HASH,
        )


def test_v2_contract_carries_the_plan_hash_exactly_for_the_approved_plan_flow():
    planned = _v2(origin_flow=FLOW_APPROVED_PLAN, approved_plan_hash=PLAN_HASH)
    assert decode_pr_contract_v2(encode_pr_contract_v2(planned)) == planned
    assert planned.approved_plan_hash == PLAN_HASH
    assert f"Plan hash: {PLAN_HASH}" in format_pr_contract_v2_comment(planned)
    assert _v2().approved_plan_hash is None
    assert "Plan hash" not in format_pr_contract_v2_comment(_v2())
    # The hash is part of the full record hash, so a replacement is a new record.
    assert pr_contract_record_hash(planned) != pr_contract_record_hash(
        _v2(origin_flow=FLOW_APPROVED_PLAN, approved_plan_hash="1" * 16)
    )
    for bad in (
        dict(origin_flow=FLOW_APPROVED_PLAN),
        dict(origin_flow=FLOW_APPROVED_PLAN, approved_plan_hash="B" * 16),
        dict(origin_flow=FLOW_APPROVED_PLAN, approved_plan_hash="b" * 15),
        dict(origin_flow=FLOW_APPROVED_PLAN, approved_plan_hash=7),
        dict(approved_plan_hash=PLAN_HASH),
        dict(origin_flow="direct-pr", primary_issue_number=None, approved_plan_hash=PLAN_HASH),
    ):
        with pytest.raises(AgentLoopError, match="approved_plan_hash"):
            _v2(**bad)
    # A payload without the field is not a version-2 contract at all.
    import base64
    import json

    encoded = encode_pr_contract_v2(planned)
    payload = json.loads(base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)))
    del payload["approved_plan_hash"]
    stripped = base64.urlsafe_b64encode(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).decode().rstrip("=")
    with pytest.raises(AgentLoopError):
        decode_pr_contract_v2(stripped)


def _reencode(encoded, **dumps_kwargs):
    import base64
    import json

    value = json.loads(base64.urlsafe_b64decode(encoded.encode()).decode())
    return base64.urlsafe_b64encode(json.dumps(value, **dumps_kwargs).encode()).decode()


def test_v2_contract_decoder_rejects_a_noncanonical_wire_record():
    canonical = encode_pr_contract_v2(_v2())
    assert decode_pr_contract_v2(canonical) == _v2()
    for noncanonical in (
        _reencode(canonical, sort_keys=True),  # default separators add whitespace
        _reencode(canonical, separators=(",", ":"), sort_keys=False),
        _reencode(canonical, indent=1, sort_keys=True),
    ):
        if noncanonical == canonical:
            continue
        with pytest.raises(AgentLoopError, match="not canonically encoded"):
            decode_pr_contract_v2(noncanonical)


@pytest.mark.parametrize(
    "overrides",
    [
        {"repository": "x"},
        {"repository": "OWNER/REPO/extra"},
        {"repository": " OWNER/REPO"},
        {"primary_issue_number": None},
        {"origin_flow": "approved-plan-implementation", "primary_issue_number": None},
        {"expected_closing_issue_ids": (900,)},
        {"origin_flow": "direct-pr", "expected_closing_issue_ids": ()},
    ],
)
def test_v2_contract_codec_enforces_the_typed_intent_invariants(overrides):
    with pytest.raises(AgentLoopError):
        _v2(**overrides)


def test_v2_contract_codec_still_accepts_a_direct_pr_without_primary_issue():
    contract = _v2(origin_flow="direct-pr", primary_issue_number=None, expected_closing_issue_ids=())
    assert decode_pr_contract_v2(encode_pr_contract_v2(contract)) == contract
    # The version-1 codec keeps its historical permissiveness.
    assert decode_pr_contract(encode_pr_contract(replace(v1_contract(), repository="x")))
