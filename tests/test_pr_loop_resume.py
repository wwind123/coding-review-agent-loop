"""PR-loop tests for round_state and round_transport: PR round resume (#1542)."""

from coding_review_agent_loop import round_metadata

import base64
import dataclasses
import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from coding_review_agent_loop.cli import AgentLoopError, run_pr_loop
from coding_review_agent_loop.comment_rendering import (
    _render_public_coder_followup_comment,
    _render_public_pr_review_comment,
)
from coding_review_agent_loop.github import (
    IssueComment,
    IssueContext,
    PullRequestCheck,
)
from coding_review_agent_loop.qualification_checkpoint import (
    QualificationCheckpoint,
)
from coding_review_agent_loop.round_state import (
    _resume_pr_round,
)
from coding_review_agent_loop.round_metadata import (
    PostedRoundMetadata,
    _attach_round_metadata,
    _decode_round_metadata,
    _strip_round_metadata,
)
from coding_review_agent_loop.protocol import (
    ReviewItemDisposition,
    UnresolvedReviewItem,
    parse_review,
    parse_unresolved_item_dispositions,
    validate_structured_coder_followup,
)
from coding_review_agent_loop.github import _parse_pr_human_requirements
from pr_loop_test_helpers import _with_code_classification
from agent_loop_helpers import (
    FakeRunner,
    blocking_issues,
    command_index,
    make_config,
    prior_item_dispositions,
    structured_coder_followup,
    structured_pr_review,
)
import coding_review_agent_loop.discuss_loop as discuss_loop
import coding_review_agent_loop.issue_implementation as issue_implementation
import coding_review_agent_loop.issue_loop as issue_loop
import coding_review_agent_loop.plan_first_loop as plan_first_loop
import coding_review_agent_loop.pr_loop as pr_loop
import coding_review_agent_loop.response_validation as response_validation
import coding_review_agent_loop.round_state as round_state
import coding_review_agent_loop.triage as triage
import coding_review_agent_loop.validated_agent as validated_agent
from agent_loop_helpers import patch_attr_in, patch_object_in
from pr_loop_test_helpers import (
    _followup_matrix_context,
    _watch_check_board,
)


def test_resume_pr_round_reparses_orchestrator_rendered_blocking_issues_comment():
    carried_item = UnresolvedReviewItem(
        item_id="item-1",
        reviewer="OpenAI Codex",
        source_round=1,
        text="Need one more regression test before merge.",
        status="blocking",
        source_status="blocking",
    )
    rendered_review = _render_public_pr_review_comment(
        parse_review(
            "Need one more regression test before merge."
            + blocking_issues("Exercise the structured-resume path.")
            + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex",
            reviewer="OpenAI Codex",
        ),
        reviewer="Codex",
        human_requirements_resolved_flag=False,
        prior_items=(),
        dispositions=(),
    )
    review_comment = _attach_round_metadata(
        rendered_review,
        PostedRoundMetadata(
            flow="pr",
            role="reviewer",
            agent="Codex",
            round_number=2,
            subject="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            prior_items=(carried_item,),
            dispositions=(),
            new_items=(),
            state="blocking",
        ),
    )
    coder_comment = _attach_round_metadata(
        "Addressed the review.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        PostedRoundMetadata(
            flow="pr",
            role="coder",
            agent="Claude",
            round_number=2,
            subject="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            prior_items=(carried_item,),
        ),
    )

    resumed = _resume_pr_round(
        [
            IssueComment(author="bot", created_at="2026-05-25T00:00:00Z", body=coder_comment),
            IssueComment(author="bot", created_at="2026-05-25T00:01:00Z", body=review_comment),
        ],
        head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
        configured_reviewers=("codex",),
    )

    assert resumed is not None
    resumed_review = parse_review(resumed.completed_reviews[0].body, reviewer="Codex")
    assert [item.text for item in resumed_review.blocking_items] == [
        "Exercise the structured-resume path."
    ]
    assert resumed_review.summary == "Need one more regression test before merge."

def test_resume_pr_round_prefers_structured_coder_followup_metadata():
    carried_item = UnresolvedReviewItem(
        item_id="item-1",
        reviewer="OpenAI Codex",
        source_round=1,
        text="Need one more regression test before merge.",
        status="blocking",
        source_status="blocking",
    )
    raw_structured_followup = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "Added the requested regression test.",
                "addressed_items": ["item-1"],
                "remaining_items": [],
                "human_requirement_dispositions": [],
                "human_requirements": {
                    "addressed_ids": ["Requirement 1"],
                    "checked_discussion_directly": False,
                },
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude"
    )
    parsed = validate_structured_coder_followup(raw_structured_followup)
    assert parsed is not None
    public_comment = _render_public_coder_followup_comment(parsed, agent="Claude")
    coder_comment = _attach_round_metadata(
        public_comment,
        PostedRoundMetadata(
            flow="pr",
            role="coder",
            agent="Claude",
            round_number=2,
            subject="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            prior_items=(carried_item,),
            raw_structured_coder_response=raw_structured_followup,
        ),
    )

    resumed = _resume_pr_round(
        [IssueComment(author="bot", created_at="2026-05-25T00:00:00Z", body=coder_comment)],
        head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
        configured_reviewers=("codex",),
    )

    assert resumed is not None
    assert resumed.coder_output == raw_structured_followup
    resumed_followup = validate_structured_coder_followup(resumed.coder_output)
    assert resumed_followup is not None
    assert resumed_followup.human_requirements.addressed_ids == ("Requirement 1",)
    assert '"kind": "coder_followup"' not in _strip_round_metadata(coder_comment)


def test_resume_pr_round_recovers_summary_only_qualification_checkpoint():
    item = UnresolvedReviewItem(
        item_id="item-30",
        reviewer="GitHub managed exact-head CI",
        source_round=1,
        text="Managed exact-head CI failed.",
        status="blocking",
        source_status="blocking",
        authority="machine",
        obligation_kind="managed-exact-head-ci",
        lifecycle="repair_required",
        failed_head_sha="0109780857a5f763d3dacdb5f43c546d6776b3ba",
        candidate_head_sha=None,
        obligation_identity="managed-exact-head-ci:item-30",
    )
    checkpoint = QualificationCheckpoint(
        obligation_kind="managed-exact-head-ci",
        obligation_identity=item.obligation_identity,
        lifecycle="repair_required",
        failed_head_sha="0109780857a5f763d3dacdb5f43c546d6776b3ba",
        candidate_head_sha=None,
        base_branch="main",
        watch_failure_extension_used=True,
        allowed_rounds=2,
    )
    summary_comment = _attach_round_metadata(
        "Persisted repair handoff.",
        PostedRoundMetadata(
            flow="pr",
            role="summary",
            agent="Orchestrator",
            round_number=2,
            subject="0109780857a5f763d3dacdb5f43c546d6776b3ba",
            prior_items=(item,),
            state="blocking",
            phase="qualification-checkpoint",
            qualification_checkpoint=checkpoint,
        ),
    )

    resumed = _resume_pr_round(
        [IssueComment(author="bot", created_at="2026-05-25T00:00:00Z", body=summary_comment)],
        head_sha="0109780857a5f763d3dacdb5f43c546d6776b3ba",
        configured_reviewers=("codex",),
    )

    assert resumed is not None
    assert resumed.round_number == 2
    assert resumed.coder_output is None
    assert resumed.completed_reviews == ()
    assert resumed.prior_items == (item,)
    assert resumed.qualification_checkpoint == checkpoint


_HEAD_1981 = "6367c48dd193d56ea7b0baad25b19455e529f5ee"


def _carried_only_round_comments_1981(*, checkpoint=None):
    """Round 2 reconciled with a finding; round 3 settled on carried approvals only."""
    item = UnresolvedReviewItem(
        item_id="item-4",
        reviewer="Codex",
        source_round=2,
        text="Document the retry bound.",
        status="same-pr",
        source_status="same-pr",
    )

    def summary(round_number, phase, prior_items, **extra):
        return _attach_round_metadata(
            f"Round {round_number} {phase}.",
            PostedRoundMetadata(
                flow="pr", role="summary", agent="Orchestrator", round_number=round_number,
                subject=_HEAD_1981, prior_items=prior_items, phase=phase, **extra,
            ),
        )

    bodies = [
        summary(2, "scheduler-prelaunch", ()),
        summary(2, "reconciliation", (), new_items=(item,)),
        summary(3, "scheduler-prelaunch", (item,)),
        summary(3, "reconciliation", (item,)),
    ]
    if checkpoint is not None:
        bodies.append(summary(
            3, "qualification-checkpoint", (item,), state="blocking",
            qualification_checkpoint=checkpoint,
        ))
    return item, [
        IssueComment(author="bot", created_at=f"2026-11-08T00:00:{i:02d}Z", body=body)
        for i, body in enumerate(bodies)
    ]


def test_1981_carried_only_reconciled_round_anchors_resume():
    """Row reader-carried-only-reconciled."""
    item, comments = _carried_only_round_comments_1981()
    resumed = _resume_pr_round(
        comments, head_sha=_HEAD_1981, configured_reviewers=("codex", "gemini"),
    )
    assert resumed is not None
    assert resumed.round_number == 3
    assert resumed.reconciled is True
    assert resumed.completed_reviews == ()
    assert resumed.coder_output is None
    assert resumed.prior_items == (item,)
    # The global finding-ID high-water mark is kept.
    assert resumed.next_unresolved_item_number == 5
    assert resumed.qualification_checkpoint is None


def test_1981_carried_only_reconciled_round_keeps_a_later_qualification_checkpoint():
    """Row reader-carried-only-with-qualification-checkpoint."""
    checkpoint = QualificationCheckpoint(
        obligation_kind="managed-exact-head-ci",
        obligation_identity="managed-exact-head-ci:item-5",
        lifecycle="repair_required",
        failed_head_sha=_HEAD_1981,
        candidate_head_sha=None,
        base_branch="main",
        watch_failure_extension_used=False,
        allowed_rounds=2,
    )
    item, comments = _carried_only_round_comments_1981(checkpoint=checkpoint)
    resumed = _resume_pr_round(
        comments, head_sha=_HEAD_1981, configured_reviewers=("codex", "gemini"),
    )
    assert resumed is not None
    assert resumed.round_number == 3
    assert resumed.reconciled is True
    assert resumed.prior_items == (item,)
    assert resumed.qualification_checkpoint == checkpoint


def test_pr_loop_resume_after_interrupted_coder_keeps_failed_head_and_budget(
    tmp_path, monkeypatch
):
    failed = PullRequestCheck(
        name="test", kind="check_run", status="failure", url="https://example.test/555"
    )
    runner = FakeRunner(
        codex_outputs=[
            structured_pr_review(state="approved", summary="Initial review."),
            structured_pr_review(
                state="approved",
                summary="Repaired head approved.",
                prior_item_dispositions=[
                    {"item_id": "item-1", "disposition": "resolved"}
                ],
            ),
        ],
        claude_outputs=[
            structured_coder_followup(
                state="blocking", summary="Repaired the failing check.", addressed_items=["item-1"]
            )
        ],
    )
    config = make_config(tmp_path, auto_merge=False, watch_pending_ci=False, max_rounds=3)

    def checks(*args, **kwargs):
        if kwargs["metadata"].head_sha == "6367c48dd193d56ea7b0baad25b19455e529f5ee":
            return _watch_check_board("failing", failing=(failed,))
        return _watch_check_board("passing")

    monkeypatch.setattr(pr_loop, "get_pr_checks", checks)
    original = validated_agent._run_validated_agent
    interrupt = True

    class CoderInterrupted(Exception):
        pass

    def interrupt_during_coder(*args, **kwargs):
        nonlocal interrupt
        if kwargs.get("role") == "coder" and interrupt:
            interrupt = False
            raise CoderInterrupted
        return original(*args, **kwargs)

    patch_attr_in(monkeypatch, (validated_agent, discuss_loop, pr_loop, issue_implementation, plan_first_loop, triage, issue_loop), "_run_validated_agent", interrupt_during_coder)
    with pytest.raises(CoderInterrupted):
        run_pr_loop(runner, pr_number=77, config=config)

    checkpoint_records = [
        comment for comment in runner.pr_payload["comments"]
        if "qualification checkpoint: machine obligation state persisted before coder handoff"
        in comment["body"]
    ]
    assert len(checkpoint_records) == 1
    assert "AGENT_LOOP_META" in checkpoint_records[0]["body"]

    assert run_pr_loop(runner, pr_number=77, config=config) == 0

    review_commands = [cmd for cmd, _cwd in runner.commands if cmd[:2] == ["codex", "exec"]]
    assert len(review_commands) == 2
    assert sum(
        comment.startswith(
            "PR #77 qualification checkpoint: machine obligation state persisted before coder handoff."
        )
        for comment in runner.comments
    ) == 2

def test_resume_pr_round_marks_empty_ledger_incomplete_after_same_subject_prior_new_items():
    prior_new_item = UnresolvedReviewItem(
        item_id="item-1",
        reviewer="OpenAI Codex",
        source_round=1,
        text="Prior same-head item.",
        status="blocking",
    )
    prior_review_comment = _attach_round_metadata(
        "Prior review.\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex",
        PostedRoundMetadata(
            flow="pr",
            role="reviewer",
            agent="Codex",
            round_number=1,
            subject="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            prior_items=(),
            new_items=(prior_new_item,),
            state="blocking",
        ),
    )
    current_coder_comment = _attach_round_metadata(
        "Current coder output.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        PostedRoundMetadata(
            flow="pr",
            role="coder",
            agent="Claude",
            round_number=2,
            subject="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            prior_items=(),
        ),
    )

    resumed = _resume_pr_round(
        [
            IssueComment(author="bot", created_at="2026-05-25T00:00:00Z", body=prior_review_comment),
            IssueComment(author="bot", created_at="2026-05-25T00:01:00Z", body=current_coder_comment),
        ],
        head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
        configured_reviewers=("codex",),
    )

    assert resumed is not None
    assert resumed.ledger_may_be_incomplete is True

def test_resume_pr_round_does_not_mark_ledger_incomplete_for_cross_subject_prior_new_items():
    prior_new_item = UnresolvedReviewItem(
        item_id="item-1",
        reviewer="OpenAI Codex",
        source_round=1,
        text="Prior 5e6741348108b11e3f3ef936c335b1967d17ac6c item.",
        status="blocking",
    )
    prior_review_comment = _attach_round_metadata(
        "Prior review.\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex",
        PostedRoundMetadata(
            flow="pr",
            role="reviewer",
            agent="Codex",
            round_number=1,
            subject="old-sha",
            prior_items=(),
            new_items=(prior_new_item,),
            state="blocking",
        ),
    )
    current_coder_comment = _attach_round_metadata(
        "Current coder output.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        PostedRoundMetadata(
            flow="pr",
            role="coder",
            agent="Claude",
            round_number=1,
            subject="fd2d39cf710f84ca537091424fc212fa5211885b",
            prior_items=(),
        ),
    )

    resumed = _resume_pr_round(
        [
            IssueComment(author="bot", created_at="2026-05-25T00:00:00Z", body=prior_review_comment),
            IssueComment(author="bot", created_at="2026-05-25T00:01:00Z", body=current_coder_comment),
        ],
        head_sha="fd2d39cf710f84ca537091424fc212fa5211885b",
        configured_reviewers=("codex",),
    )

    assert resumed is not None
    assert resumed.ledger_may_be_incomplete is False

def test_resume_pr_round_recovers_unrecorded_head_advance_reviewer_new_item():
    active_item = UnresolvedReviewItem(
        item_id="item-2",
        reviewer="Google Gemini",
        source_round=1,
        text="Fix the regression before merge.",
        status="blocking",
    )
    coder_comment = _attach_round_metadata(
        "Initial PR handoff.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        PostedRoundMetadata(
            flow="pr",
            role="coder",
            agent="Claude",
            round_number=1,
            subject="old-sha",
            prior_items=(),
        ),
    )
    review_comment = _attach_round_metadata(
        "Blocked.\n<!-- AGENT_STATE: blocking -->\n-- Google Gemini",
        PostedRoundMetadata(
            flow="pr",
            role="reviewer",
            agent="Gemini",
            round_number=1,
            subject="old-sha",
            prior_items=(),
            new_items=(active_item,),
            state="blocking",
        ),
    )

    resumed = _resume_pr_round(
        [
            IssueComment(author="bot", created_at="2026-05-25T00:00:00Z", body=coder_comment),
            IssueComment(author="bot", created_at="2026-05-25T00:01:00Z", body=review_comment),
        ],
        head_sha="fd2d39cf710f84ca537091424fc212fa5211885b",
        configured_reviewers=("gemini",),
    )

    assert resumed is not None
    assert resumed.unrecorded_head_advance is True
    assert resumed.ledger_may_be_incomplete is True
    assert resumed.round_number == 1
    assert resumed.completed_reviews == ()
    assert [item.item_id for item in resumed.prior_items] == ["item-2"]
    assert resumed.next_unresolved_item_number == 3


def test_resume_pr_round_reviews_the_current_head_for_an_incoherent_unrecorded_head_advance():
    """Row unrecoverable-advance: no refusal; review the current head from the latest ledger (#2087)."""
    def record(items):
        return _attach_round_metadata(
            "Bad metadata.\n<!-- AGENT_STATE: blocking -->\n-- Bot",
            PostedRoundMetadata(
                flow="pr", role="observer", agent="Bot", round_number=3,
                subject="old-sha", prior_items=tuple(items),
            ),
        )

    head = "fd2d39cf710f84ca537091424fc212fa5211885b"
    # No active ledger: an ordinary first review of the head, never a refusal.
    assert _resume_pr_round(
        [IssueComment(author="bot", created_at="2026-05-25T00:00:00Z", body=record(()))],
        head_sha=head, configured_reviewers=("codex",),
    ) is None
    item = UnresolvedReviewItem(
        item_id="item-4", reviewer="OpenAI Codex", source_round=2, text="Carried.",
        status="blocking", source_status="blocking",
    )
    resumed = _resume_pr_round(
        [IssueComment(author="bot", created_at="2026-05-25T00:00:00Z", body=record((item,)))],
        head_sha=head, configured_reviewers=("codex",),
    )
    assert resumed is not None
    assert resumed.head_review_recovery == "unrecorded-advance"
    assert resumed.round_number == 3 and [i.item_id for i in resumed.prior_items] == ["item-4"]
    # A review of the current head: no coder routing, output or record, never an approval.
    assert resumed.unrecorded_head_advance is False and resumed.coder_output is None
    assert resumed.completed_reviews == () and resumed.reconciled is False
    assert resumed.head_advanced_without_record is True


def test_removed_review_unrecorded_head_flag_is_an_unrecognized_argument(capsys):
    """#2162, #2191: the one-release no-op is gone; argparse rejects the flag."""
    from coding_review_agent_loop.cli import build_parser

    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(["pr", "123", "--repo", "OWNER/REPO", "--review-unrecorded-head"])
    assert raised.value.code == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments: --review-unrecorded-head" in err
    assert "was removed (#2162)" not in err


def test_pr_resume_preserves_persisted_failure_in_next_coder_metadata(tmp_path):
    from coding_review_agent_loop.local_test_evidence import (
        bounded_evidence_for_round,
        decode_bounded_evidence,
    )

    item = UnresolvedReviewItem(
        item_id="item-1",
        reviewer="OpenAI Codex",
        source_round=1,
        text="Preserve the prior local failure.",
        status="blocking",
    )
    prior_evidence = bounded_evidence_for_round({"observations": [{
        "command": ["python", "-m", "pytest"],
        "outcome": "failed",
        "provenance": "parent-observed",
        "receipt_id": "persisted-failure",
        "turn_id": "old-turn",
        "environment": "equivalent",
        "attribution": {"state": "current-head", "head": "6367c48dd193d56ea7b0baad25b19455e529f5ee", "stable": True, "tracked_digest": "tree-a"},
    }]})
    coder_comment = _attach_round_metadata(
        structured_coder_followup(remaining_items=["item-1"]),
        PostedRoundMetadata(
            flow="pr", role="coder", agent="Claude", round_number=1,
            subject="6367c48dd193d56ea7b0baad25b19455e529f5ee", prior_items=(item,), local_test_evidence=prior_evidence,
            raw_structured_coder_response=structured_coder_followup(remaining_items=["item-1"]),
        ),
    )
    review_comment = _attach_round_metadata(
        structured_pr_review(
            state="blocking",
            summary="Failure remains.",
            prior_item_dispositions=[{"item_id": "item-1", "disposition": "blocking", "note": "Fix it."}],
        ),
        PostedRoundMetadata(
            flow="pr", role="reviewer", agent="Codex", round_number=1,
            subject="6367c48dd193d56ea7b0baad25b19455e529f5ee", prior_items=(item,), state="blocking",
            dispositions=(ReviewItemDisposition("item-1", "OpenAI Codex", "blocking", "Fix it."),),
        ),
    )
    runner = FakeRunner(
        claude_outputs=[structured_coder_followup(addressed_items=["item-1"], tests_run=[])],
        codex_outputs=[structured_pr_review(
            state="approved",
            summary="Resolved.",
            prior_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
        )],
        pr_payload={"comments": [
            {"author": {"login": "bot"}, "createdAt": "2026-05-20T09:00:00Z", "body": coder_comment},
            {"author": {"login": "bot"}, "createdAt": "2026-05-20T09:01:00Z", "body": review_comment},
        ]},
    )

    assert run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, reviewer="codex")) == 0
    posted = next(
        comment["body"] for comment in reversed(runner.pr_payload["comments"])
        if "## Coder follow-up" in comment["body"]
    )
    match = re.search(r"<!--\s*AGENT_LOOP_META:\s*(?P<payload>[A-Za-z0-9+/=_-]+)\s*-->", posted)
    assert match is not None
    metadata = _decode_round_metadata(match.group("payload"))
    decoded = decode_bounded_evidence(metadata.local_test_evidence)
    assert decoded is not None
    assert "persisted-failure" in [row.receipt_id for row in decoded.observations]
    preserved = next(row for row in decoded.observations if row.receipt_id == "persisted-failure")
    assert preserved.environment_state == "identity-unknown"
    assert preserved.attribution.state == "stale"

def test_pr_loop_routes_unrecorded_head_advance_through_coder_before_reviewers(tmp_path):
    old_item = UnresolvedReviewItem(
        item_id="item-2",
        reviewer="Google Gemini",
        source_round=1,
        text="Preserve the metadata-backed unresolved item on rerun.",
        status="blocking",
    )
    old_coder_comment = _attach_round_metadata(
        "Opened the PR.\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        PostedRoundMetadata(
            flow="pr",
            role="coder",
            agent="Claude",
            round_number=1,
            subject="old-sha",
            prior_items=(),
        ),
    )
    # The historical reviewer is the configured one: a reviewer missing from
    # the configured board would be a recorded board change (#1376).
    old_review_comment = _attach_round_metadata(
        "Blocked.\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex",
        PostedRoundMetadata(
            flow="pr",
            role="reviewer",
            agent="Codex",
            round_number=1,
            subject="old-sha",
            prior_items=(),
            new_items=(old_item,),
            state="blocking",
        ),
    )
    runner = FakeRunner(
        claude_outputs=[
            structured_coder_followup(
                summary="Addressed the recovered prior item.",
                addressed_items=["item-2"],
                tests_run=["python -m pytest tests/test_agent_loop.py -k unrecorded_head"],
            )
        ],
        codex_outputs=[
            structured_pr_review(
                state="approved",
                summary="Recovered item is resolved.",
                prior_item_dispositions=[
                    {"item_id": "item-2", "disposition": "resolved"},
                ],
            )
        ],
        pr_payload={
            "headRefOid": "fd2d39cf710f84ca537091424fc212fa5211885b",
            "comments": [
                {"author": {"login": "bot"}, "createdAt": "2026-05-20T09:00:00Z", "body": old_coder_comment},
                {"author": {"login": "bot"}, "createdAt": "2026-05-20T09:01:00Z", "body": old_review_comment},
            ],
        },
        advance_pr_head_on_coder_followup=False,
    )
    config = make_config(tmp_path, reviewer="codex")

    assert run_pr_loop(runner, pr_number=77, config=config) == 0

    first_coder = command_index(runner.commands, ["claude"])
    first_reviewer = command_index(runner.commands, ["codex", "exec"])
    assert first_coder < first_reviewer
    reviewer_prompt = runner.commands[first_reviewer][0][-1]
    assert "[item-2]" in reviewer_prompt
    assert "Preserve the metadata-backed unresolved item on rerun." in reviewer_prompt
    posted_coder_comment = next(
        comment["body"]
        for comment in runner.pr_payload["comments"]
        if "## Coder follow-up" in comment["body"]
    )
    match = re.search(r"<!--\s*AGENT_LOOP_META:\s*(?P<payload>[A-Za-z0-9+/=_-]+)\s*-->", posted_coder_comment)
    assert match is not None
    metadata = _decode_round_metadata(match.group("payload"))
    assert metadata.subject == "fd2d39cf710f84ca537091424fc212fa5211885b"
    assert metadata.round_number == 2
    assert [item.item_id for item in metadata.prior_items] == ["item-2"]

def test_pr_loop_unrecorded_head_advance_prevents_empty_ledger_unknown_item_abort(tmp_path):
    old_item = UnresolvedReviewItem(
        item_id="item-2",
        reviewer="Google Gemini",
        source_round=1,
        text="Carry this item instead of starting an empty ledger.",
        status="blocking",
    )
    old_review_comment = _attach_round_metadata(
        "Blocked.\n<!-- AGENT_STATE: blocking -->\n-- Google Gemini",
        PostedRoundMetadata(
            flow="pr",
            role="reviewer",
            agent="Gemini",
            round_number=1,
            subject="old-sha",
            prior_items=(),
            new_items=(old_item,),
            state="blocking",
        ),
    )
    runner = FakeRunner(
        claude_outputs=[
            structured_coder_followup(
                summary="Classified the recovered item.",
                addressed_items=["item-2"],
            )
        ],
        codex_outputs=[
            structured_pr_review(
                state="approved",
                summary="Old item is resolved.",
                prior_item_dispositions=[
                    {"item_id": "item-2", "disposition": "resolved"},
                ],
            )
        ],
        pr_payload={
            "headRefOid": "fd2d39cf710f84ca537091424fc212fa5211885b",
            "comments": [
                {"author": {"login": "bot"}, "createdAt": "2026-05-20T09:01:00Z", "body": old_review_comment},
            ],
        },
    )
    config = make_config(tmp_path, reviewer="codex")

    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    assert runner.claude_outputs == []
    assert runner.codex_outputs == []
    assert not any("unknown item" in comment.lower() for comment in runner.comments)


# --- Visible sidecar labels on the PR posting seam (#842) --------------------


def _oversized_pr_round_body(role: str):
    import os

    from coding_review_agent_loop.protocol_markers import TrustedBody
    from coding_review_agent_loop.round_metadata import (
        PostedRoundMetadata,
        _attach_round_metadata,
    )

    text = _attach_round_metadata(
        "Visible PR round response",
        PostedRoundMetadata(
            flow="pr",
            role=role,
            agent="claude",
            round_number=2,
            subject="sidecar-label-pr-seam",
            canonical_reviewer_response=base64.urlsafe_b64encode(os.urandom(70_000)).decode("ascii"),
        ),
    )
    return TrustedBody.canonical(text, expected_tokens=("AGENT_LOOP_META",))


def _post_oversized_pr_round(monkeypatch, role: str) -> list[str]:
    import coding_review_agent_loop.github as github_module

    monkeypatch.setattr(github_module, "active_workdir", lambda config: None)
    posted: list[str] = []

    class _Runner:
        def run(self, args, *, cwd, input_text=None, check=True, env=None):
            if "--body-file" not in args:
                # Reconciliation baseline reads (#510) are unsupported here.
                return SimpleNamespace(returncode=1, stdout="", stderr="unsupported read")
            posted.append(Path(args[args.index("--body-file") + 1]).read_text())
            return SimpleNamespace(returncode=0, stdout="", stderr="")

    github_module.post_pr_comment(
        _Runner(),
        config=SimpleNamespace(quiet=True, dry_run=False, gh_cmd="gh", repo="owner/repo"),
        pr_number=857,
        body=_oversized_pr_round_body(role),
    )
    return posted


def test_pr_reviewer_round_sidecars_use_review_wording_before_anchor(monkeypatch):
    from coding_review_agent_loop.round_transport import (
        ROUND_RESUME_MARKER_RE,
        ROUND_TRANSPORT_SIDECAR_RE,
        is_round_transport_sidecar,
    )

    posted = _post_oversized_pr_round(monkeypatch, "reviewer")

    sidecars, anchor = posted[:-1], posted[-1]
    assert sidecars
    for position, body in enumerate(sidecars, start=1):
        assert body.startswith(f"Agent-loop review attachment {position}/{len(sidecars)} ")
        assert body.endswith(ROUND_TRANSPORT_SIDECAR_RE.search(body).group(0))
        assert "see the following review comment." in body
        payload = json.loads(
            base64.urlsafe_b64decode(ROUND_TRANSPORT_SIDECAR_RE.search(body).group("payload"))
        )
        assert "kind" not in payload
    assert not is_round_transport_sidecar(anchor)
    assert ROUND_RESUME_MARKER_RE.search(anchor)


def test_pr_coder_response_sidecars_use_neutral_wording(monkeypatch):
    posted = _post_oversized_pr_round(monkeypatch, "coder")

    sidecars = posted[:-1]
    assert sidecars
    for body in sidecars:
        assert body.startswith("Agent-loop attachment ")
        assert "review attachment" not in body and "plan attachment" not in body


# --- #959: delta-rendered coder matrix evidence ----------------------------

from coding_review_agent_loop.round_transport import (  # noqa: E402
    decode_mapping,
    encode_mapping,
)

_EVIDENCE_HEADING_959 = "### Risk-based mode and transition test matrix evidence"


def _coder_records_959(runner):
    records = []
    for item in runner.pr_payload.get("comments", []):
        body = item.get("body") if isinstance(item, dict) else None
        if not isinstance(body, str) or "AGENT_LOOP_META: " not in body:
            continue
        metadata = round_metadata._decode_round_metadata(
            body.split("AGENT_LOOP_META: ", 1)[1].split(" -->", 1)[0]
        )
        if metadata.role == "coder":
            records.append((body, metadata))
    return records


def _blocking_reviews_959(count):
    reviews = [
        structured_pr_review(state="blocking", blocking_items=["Exercise the follow-up row."])
    ]
    for _ in range(count - 1):
        reviews.append(structured_pr_review(
            state="blocking",
            prior_item_dispositions=[{
                "item_id": "item-1", "disposition": "blocking", "note": "Still open.",
            }],
        ))
    reviews.append(structured_pr_review(
        prior_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
    ))
    return reviews


def test_959_in_process_coder_rounds_render_full_then_deltas_with_stable_anchor(tmp_path):
    plan_context = _followup_matrix_context()
    runner = FakeRunner(
        claude_outputs=[
            structured_coder_followup(addressed_items=["item-1"], summary=f"Round {n}.")
            for n in (1, 2, 3)
        ],
        codex_outputs=_blocking_reviews_959(3),
    )
    config = make_config(tmp_path, coder="claude", reviewer="codex", max_rounds=4)
    spy_calls = []
    real_resolve = pr_loop.resolve_matrix_evidence_render

    def spy(current, previous, current_round):
        decision = real_resolve(current, previous, current_round)
        spy_calls.append((previous, current_round, decision))
        return decision

    with patch.object(pr_loop, "resolve_matrix_evidence_render", spy):
        assert run_pr_loop(
            runner, pr_number=77, config=config, approved_plan_context=plan_context
        ) == 0

    records = _coder_records_959(runner)
    assert len(records) == 3
    (first_body, first), (second_body, second), (third_body, third) = records
    # The establishing round renders every row and anchors to its own record.
    assert first.risk_test_matrix_evidence_full_round == first.round_number
    assert first.risk_test_matrix_evidence_full_round_status == "valid"
    assert "<summary>Full matrix evidence (1 row)</summary>" in first_body
    assert "**followup-derived-evidence**" in first_body
    assert [call[1] for call in spy_calls] == [
        first.round_number, second.round_number, third.round_number
    ]
    # The in-process record reused as previous metadata is valid by construction.
    assert spy_calls[1][0].risk_test_matrix_evidence_full_round_status == "valid"
    for body, record, previous in ((second_body, second, first), (third_body, third, second)):
        assert record.risk_test_matrix_evidence_full_round == first.round_number
        assert record.risk_test_matrix_evidence is not None
        assert len(record.risk_test_matrix_evidence["rows"]) == 1
        assert "**followup-derived-evidence**" not in body
        assert (
            f"1 row unchanged since round {previous.round_number}; "
            f"full matrix in round {first.round_number}."
        ) in body
        assert "<details>" in body and body.index(_EVIDENCE_HEADING_959) < body.index("<details>")


def _seeded_resume_runner_959(plan_context, *, anchor_mutation=None, full_round=None):
    carried_item = UnresolvedReviewItem(
        item_id="item-1",
        reviewer="OpenAI Codex",
        source_round=1,
        text="Exercise follow-up evidence derivation.",
        status="blocking",
        source_status="blocking",
    )
    raw_coder = structured_coder_followup(addressed_items=["item-1"], summary="Seeded.")
    parsed_coder = validate_structured_coder_followup(raw_coder)
    evidence = {
        "matrix_identity": plan_context.risk_test_matrix_identity,
        "rows": [{
            "row_id": "followup-derived-evidence",
            "status": "missing",
            "test_identifiers": [],
            "test_locations": [],
            "workflow_path_claim": "Seeded legacy evidence.",
            "outcome_assertions": [],
            "forbidden_effect_assertions": [],
            "evidence_citations": [],
            "caveats": [],
        }],
    }
    extra = {}
    if full_round is not None:
        extra["risk_test_matrix_evidence_full_round"] = full_round
    coder_comment = _attach_round_metadata(
        _render_public_coder_followup_comment(
            parsed_coder, agent="Claude", prior_items=(carried_item,)
        ),
        PostedRoundMetadata(
            flow="pr",
            role="coder",
            agent="Claude",
            round_number=1,
            subject="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            prior_items=(carried_item,),
            raw_structured_coder_response=raw_coder,
            risk_test_matrix_evidence=evidence,
            **extra,
        ),
    )
    if anchor_mutation is not None:
        encoded = coder_comment.split("AGENT_LOOP_META: ", 1)[1].split(" -->", 1)[0]
        payload = decode_mapping(encoded)
        payload["risk_test_matrix_evidence_full_round"] = anchor_mutation
        coder_comment = coder_comment.replace(encoded, encode_mapping(payload))
    review_comment = _attach_round_metadata(
        structured_pr_review(
            state="blocking",
            prior_item_dispositions=[
                {"item_id": "item-1", "disposition": "blocking", "note": "Still open."}
            ],
        ),
        PostedRoundMetadata(
            flow="pr",
            role="reviewer",
            agent="Codex",
            round_number=1,
            subject="6367c48dd193d56ea7b0baad25b19455e529f5ee",
            prior_items=(carried_item,),
            dispositions=(
                ReviewItemDisposition("item-1", "OpenAI Codex", "blocking", "Still open."),
            ),
            state="blocking",
        ),
    )
    return FakeRunner(
        claude_outputs=[
            structured_coder_followup(addressed_items=["item-1"], summary="Resumed follow-up.")
        ],
        # Resume re-reviews first, so every review carries the item-1 disposition.
        codex_outputs=_blocking_reviews_959(2)[1:],
        pr_payload={
            "headRefOid": "6367c48dd193d56ea7b0baad25b19455e529f5ee",
            "comments": [
                {"author": {"login": "bot"}, "createdAt": "2026-06-01T00:00:00Z", "body": coder_comment},
                {"author": {"login": "bot"}, "createdAt": "2026-06-01T00:01:00Z", "body": review_comment},
            ],
        },
    )


def test_959_resume_from_legacy_coder_record_anchors_to_its_round(tmp_path):
    plan_context = _followup_matrix_context()
    runner = _seeded_resume_runner_959(plan_context)
    seeded = _coder_records_959(runner)[0][1]
    assert seeded.risk_test_matrix_evidence_full_round_status == "absent"

    assert run_pr_loop(
        runner,
        pr_number=77,
        config=make_config(tmp_path, coder="claude", reviewer="codex", max_rounds=3),
        approved_plan_context=plan_context,
    ) == 0

    records = _coder_records_959(runner)
    assert len(records) >= 2
    body, posted = records[-1]
    assert posted.round_number > seeded.round_number
    assert posted.risk_test_matrix_evidence_full_round == seeded.round_number
    assert posted.risk_test_matrix_evidence_full_round_status == "valid"
    assert f"full matrix in round {seeded.round_number}." in body
    assert f"unchanged since round {seeded.round_number}" in body
    assert posted.risk_test_matrix_evidence is not None
    assert len(posted.risk_test_matrix_evidence["rows"]) == 1


@pytest.mark.parametrize(
    "seed", [{"anchor_mutation": "bogus"}, {"anchor_mutation": 0}, {"full_round": 5}],
    ids=["invalid-string", "invalid-zero", "future"],
)
def test_959_unusable_prior_anchor_posts_full_comment_anchored_to_own_record(tmp_path, seed):
    plan_context = _followup_matrix_context()
    runner = _seeded_resume_runner_959(plan_context, **seed)
    seeded = _coder_records_959(runner)[0][1]
    if "anchor_mutation" in seed:
        assert seeded.risk_test_matrix_evidence_full_round_status == "invalid"
    else:
        assert seeded.risk_test_matrix_evidence_full_round > seeded.round_number

    assert run_pr_loop(
        runner,
        pr_number=77,
        config=make_config(tmp_path, coder="claude", reviewer="codex", max_rounds=3),
        approved_plan_context=plan_context,
    ) == 0

    body, posted = _coder_records_959(runner)[-1]
    assert posted.round_number > seeded.round_number
    assert posted.risk_test_matrix_evidence_full_round == posted.round_number
    assert "<summary>Full matrix evidence (1 row)</summary>" in body
    assert "**followup-derived-evidence**" in body
    assert "unchanged since round" not in body


def test_959_followup_without_evidence_posts_no_section_then_full_on_evidence(tmp_path):
    plan_context = _followup_matrix_context()
    runner = FakeRunner(
        claude_outputs=[
            structured_coder_followup(addressed_items=["item-1"], summary=f"Round {n}.")
            for n in (1, 2)
        ],
        codex_outputs=_blocking_reviews_959(2),
    )
    config = make_config(tmp_path, coder="claude", reviewer="codex", max_rounds=3)
    real_derive = response_validation._derive_authenticated_risk_evidence_for_coder
    derive_calls = []

    def derive(followup, **kwargs):
        derive_calls.append(followup)
        derived, result = real_derive(followup, **kwargs)
        if len(derive_calls) == 1:
            # First follow-up: no canonical evidence after derivation.
            return dataclasses.replace(derived, risk_test_matrix_evidence=None), result
        return derived, result

    resolve_calls = []
    real_resolve = pr_loop.resolve_matrix_evidence_render

    def resolve(current, previous, current_round):
        assert current is not None
        resolve_calls.append(current_round)
        return real_resolve(current, previous, current_round)

    with patch_object_in((
        response_validation, pr_loop, issue_implementation, issue_loop,
    ), "_derive_authenticated_risk_evidence_for_coder", derive), \
            patch.object(pr_loop, "resolve_matrix_evidence_render", resolve):
        assert run_pr_loop(
            runner, pr_number=77, config=config, approved_plan_context=plan_context
        ) == 0

    records = _coder_records_959(runner)
    assert len(records) == 2
    (first_body, first), (second_body, second) = records
    assert first.risk_test_matrix_evidence is None
    assert first.risk_test_matrix_evidence_full_round is None
    assert first.risk_test_matrix_evidence_full_round_status == "absent"
    assert _EVIDENCE_HEADING_959 not in first_body
    assert "<details>" not in first_body.split("AGENT_LOOP_META", 1)[0]
    assert resolve_calls == [second.round_number]
    assert second.risk_test_matrix_evidence is not None
    assert second.risk_test_matrix_evidence_full_round == second.round_number
    assert "<summary>Full matrix evidence (1 row)</summary>" in second_body
    assert "unchanged since round" not in second_body


from acknowledgement_helpers import (
    ACK_ID, UNTRUSTED_NOTE, dedicated_ack, durable_record, legacy_ack,
    promoted_ack, pr_payload as ack_pr_payload, unrelated_item, ack_resume_history,
)


def _capture_ack_blockers(monkeypatch):
    captured = []
    import coding_review_agent_loop.dispute_release as dispute_release
    real = dispute_release._raise_if_maintained_disputed_items
    def capture(items, **kwargs):
        captured.append(tuple(items))
        return real(items, **kwargs)
    monkeypatch.setattr(dispute_release, "_raise_if_maintained_disputed_items", capture)
    return captured


@pytest.mark.parametrize("promoted", [False, True])
@pytest.mark.parametrize("complete_board", [False, True])
@pytest.mark.parametrize("carrier", ["plain", "matrix", "coder-followup-rejected", "head-review-recovery"])
def test_ack_legacy_resume_board_clearance_without_coder_ack(tmp_path, monkeypatch, promoted, complete_board, carrier):
    from acknowledgement_helpers import ack_origin_history
    history = ack_origin_history(ack_resume_history(promoted=promoted), carrier)
    partial_resume = _resume_pr_round(
        [IssueComment(author="bot", created_at=None, body=b) for b in history],
        head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee", configured_reviewers=("codex", "gemini"),
    )
    assert partial_resume.completed_reviews, partial_resume
    snapshots = _capture_ack_blockers(monkeypatch)
    runner = FakeRunner(
        gemini_outputs=[structured_pr_review(
            reviewer="Google Gemini", human_requirements_resolved=complete_board,
            prior_item_dispositions=[
                {"item_id": ACK_ID, "disposition": "resolved", "note": "Ordinary disposition is insufficient."},
                {"item_id": "item-2", "disposition": "resolved", "note": "Keep unrelated machine gate."},
            ],
        )],
        pr_payload=ack_pr_payload(history), advance_pr_head_on_coder_followup=False,
    )
    # An unmarked approval is asked once more in the same turn (#2281).
    runner.gemini_outputs = [
        _with_code_classification(output, _parse_pr_human_requirements(runner.pr_payload))
        for output in runner.gemini_outputs
    ] * (1 if complete_board else 2)
    config = make_config(tmp_path, reviewer=("codex", "gemini"), max_rounds=2)
    with pytest.raises(AgentLoopError, match="blocking issues after round 2"):
        run_pr_loop(runner, pr_number=77, config=config)
    assert snapshots
    assert {i.item_id for i in snapshots[-1]} == ({"item-2"} if complete_board else {ACK_ID, "item-2"})
    assert not any(cmd[0] in {"claude", "pytest"} for cmd, _ in runner.commands)
    comments = [IssueComment(author="bot", created_at=None, body=b) for b in history]
    resumed = _resume_pr_round(comments, head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee", configured_reviewers=("codex", "gemini"))
    assert resumed.next_unresolved_item_number == 14
    assert [d.item_id for d in resumed.completed_reviews[0].metadata.dispositions] == [ACK_ID, "item-2"]
    # Persist the settled ledger just as a later coder checkpoint does, then
    # restart twice. No original comment needs editing or deletion.
    checkpoint = durable_record(snapshots[-1], round_number=3)
    for _ in range(2):
        restart = _resume_pr_round(
            [*comments, IssueComment(author="bot", created_at=None, body=checkpoint)],
            head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee", configured_reviewers=("codex", "gemini"),
        )
        assert {i.item_id for i in restart.prior_items} == {i.item_id for i in snapshots[-1]}
        assert restart.next_unresolved_item_number == 14


@pytest.mark.parametrize("promoted", [False, True])
def test_ack_resume_coder_clearance_consumes_alias_replay(tmp_path, monkeypatch, promoted):
    snapshots = _capture_ack_blockers(monkeypatch)
    runner = FakeRunner(
        pr_payload=ack_pr_payload(ack_resume_history(promoted=promoted, coder_ack=True, conflict=True)),
        gemini_outputs=[structured_pr_review(
            reviewer="Google Gemini", human_requirements_resolved=True,
            prior_item_dispositions=[{"item_id": "item-2", "disposition": "resolved", "note": "Keep unrelated machine gate."}],
        )],
    )
    with pytest.raises(AgentLoopError, match="blocking issues after round 2"):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, reviewer=("codex", "gemini"), max_rounds=2))
    assert {i.item_id for i in snapshots[-1]} == {"item-2"}


def test_ack_resume_preserves_unrelated_unknown_disposition_error(tmp_path):
    runner = FakeRunner(pr_payload=ack_pr_payload(ack_resume_history(coder_ack=True, bad_id=True)))
    with pytest.raises(AgentLoopError, match="unknown item `item-999`"):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, reviewer=("codex", "gemini"), max_rounds=2))


def test_ack_conflicting_alias_resume_retains_machine_gate_and_notes(tmp_path, monkeypatch):
    snapshots = _capture_ack_blockers(monkeypatch)
    runner = FakeRunner(
        pr_payload=ack_pr_payload(ack_resume_history(promoted=True, conflict=True)),
        gemini_outputs=[structured_pr_review(
            reviewer="Google Gemini", human_requirements_resolved=True,
            prior_item_dispositions=[
                {"item_id": ACK_ID, "disposition": "resolved", "note": "Acknowledged."},
                {"item_id": "item-2", "disposition": "resolved", "note": "Ordinary disposition."},
            ],
        )],
    )
    with pytest.raises(AgentLoopError, match="blocking issues after round 2"):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, reviewer=("codex", "gemini"), max_rounds=2))
    ack = next(item for item in snapshots[-1] if item.item_id == ACK_ID)
    assert ack.lifecycle == "repair_required"
    assert any("Alias reviewed." in note and "Keep ack gate." in note for note in ack.notes)
    assert {i.item_id for i in snapshots[-1]} == {ACK_ID, "item-2"}


@pytest.mark.parametrize("round_number", [1, 5])
@pytest.mark.parametrize("head", ["6367c48dd193d56ea7b0baad25b19455e529f5ee", "4ebf8a1679f50e9e49fc965072f996bfe0dc18c6"])
@pytest.mark.parametrize("prelaunch", [False, True])
def test_ack_failure_boundary_excludes_same_ledger_earlier_reviews(round_number, head, prelaunch):
    prior = (dedicated_ack(), unrelated_item())
    history = [
        durable_record(prior, round_number=round_number),
        durable_record(prior, round_number=round_number, role="reviewer", agent="Codex",
                       state="approved", body=structured_pr_review()),
        durable_record(prior, round_number=round_number, role="summary", agent="Orchestrator",
                       phase="acknowledgement-repair-failed"),
    ]
    from coding_review_agent_loop.round_state import (
        drop_inert_post_reconciliation_checkpoints, _extract_round_metadata_records,
        _latest_prior_pr_subject_is_coherent,
    )
    # Reconciliation precedes the gate; the failure reopens this same round.
    history.insert(-1, durable_record(prior, round_number=round_number,
                   role="summary", agent="Orchestrator", phase="reconciliation"))
    # An older numbered finding must still reserve its number on either head.
    history.insert(0, durable_record((dataclasses.replace(unrelated_item(), item_id="item-99"),),
                                    round_number=round_number))
    if prelaunch:
        history.append(durable_record(prior, round_number=round_number, role="summary",
                                      agent="Orchestrator", phase="scheduler-prelaunch"))
    comments = [IssueComment(author="bot", created_at=None, body=b) for b in history]
    records = _extract_round_metadata_records(comments, flow="pr")
    assert drop_inert_post_reconciliation_checkpoints(records) == records
    assert _latest_prior_pr_subject_is_coherent(records, head_sha="4ebf8a1679f50e9e49fc965072f996bfe0dc18c6")
    resumed = _resume_pr_round(comments, head_sha=head, configured_reviewers=("codex",))
    assert resumed.next_unresolved_item_number == 100
    assert resumed.unrecorded_head_advance == (head != "6367c48dd193d56ea7b0baad25b19455e529f5ee")
    assert resumed.round_number == round_number
    assert resumed.prior_items == prior
    assert resumed.coder_output is None
    assert resumed.completed_reviews == ()
    assert not resumed.reconciled


@pytest.mark.parametrize('fresh', [False, True])
def test_resume_desync_stops_before_entry_writes(tmp_path, fresh):
    from coding_review_agent_loop.pr_head_sync import PrHeadObservationError
    runner = FakeRunner()
    runner.branch_tip = 'b' * 40
    config = make_config(tmp_path, managed_ci=fresh, managed_ci_fresh_authorization=fresh, managed_ci_issue_number=56 if fresh else None)
    with pytest.raises(PrHeadObservationError, match='desync'):
        run_pr_loop(runner, pr_number=77, config=config)
    assert not runner.comments
    assert not any(cmd[:2] in (['claude', '--print'], ['codex', 'exec']) for cmd, _ in runner.commands)
    assert not any('--method' in cmd and 'POST' in cmd for cmd, _ in runner.commands)


def test_entry_transient_lag_uses_latest_complete_context(tmp_path):
    runner = FakeRunner(codex_outputs=[structured_pr_review(state='approved')])
    runner.branch_tip = 'b' * 40
    original = runner.run
    def run(args, **kwargs):
        if args == ['sleep', '2']:
            runner.pr_payload.update(headRefOid='b' * 40, title='Coherent title')
        return original(args, **kwargs)
    runner.run = run
    assert run_pr_loop(runner, pr_number=77, config=make_config(tmp_path)) == 0
    prompt = next(cmd[-1] for cmd, _ in runner.commands if cmd[:2] == ['codex', 'exec'])
    assert 'Coherent title' in prompt
    assert 'b' * 40 in prompt
    assert len([cmd for cmd, _ in runner.commands if cmd == ['sleep', '2']]) == 1


@pytest.mark.parametrize("state,deleted", [("CLOSED", False), ("MERGED", True)])
def test_non_open_entry_stops_before_branch_observation(tmp_path, state, deleted):
    runner = FakeRunner(pr_payload={"state": state})
    runner.branch_tip = "b" * 40
    original = runner.run

    def run(args, **kwargs):
        result = original(args, **kwargs)
        if deleted and len(args) > 2 and "/git/ref/heads/" in args[2]:
            return dataclasses.replace(result, returncode=1, stderr="HTTP 404")
        return result

    runner.run = run
    with pytest.raises(AgentLoopError, match=f"PR #77 is {state}; provide an open PR number") as error:
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path))
    assert "force-push" not in str(error.value)
    assert not runner.comments
    assert not any("/git/ref/heads/" in " ".join(cmd) for cmd, _ in runner.commands)
    assert not any(cmd[:1] in (["claude"], ["codex"]) for cmd, _ in runner.commands)


# --- #2035: posted reviews resume rejects (unreplayable since #2064) --------

# The removed classification-only continuation prompt (#2035); a rerun never sends it.
_CLASSIFY = "Continue the PR review with semantic signed-source classification"


def _classification_failed_round(tmp_path, *, codex_state="approved", codex_blocking=(), signed=("Fix the retry bound.",)):
    """Run A: every review is published, then Codex's classification exhausts its re-ask."""
    from pr_loop_test_helpers import _association, _classified_review, _evidence_review, _signed
    runner = FakeRunner()
    for index, body in enumerate(signed, start=1):
        runner.pr_payload["comments"].append(_signed(body, index))
    rids = [r.requirement_id for r in _parse_pr_human_requirements(runner.pr_payload)]
    config = make_config(tmp_path, reviewer=("codex", "gemini"), review_parallel=True)
    published = _evidence_review(state=codex_state, blocking=list(codex_blocking))
    bad = _classified_review([_association(rid, "mixed", leftover="Fix retries.") for rid in rids],
                             state=codex_state, blocking=list(codex_blocking))
    # An unmarked approval is asked once more before publication (#2281).
    runner.codex_outputs = [published] * (2 if codex_state == "approved" else 1) + [bad, bad]
    runner.gemini_outputs = [_classified_review([_association(rid, "code") for rid in rids],
                                                reviewer="Google Gemini", hr=True)]
    with pytest.raises(AgentLoopError, match="the reviewer did not supply requirement_evidence"):
        run_pr_loop(runner, pr_number=77, config=config)
    assert not runner.codex_outputs and not runner.gemini_outputs
    return runner, config, rids


def _plan_context(plan_hash):
    return SimpleNamespace(plan_hash=plan_hash, plan_subject="subject-" + plan_hash)


@pytest.mark.parametrize("mismatch", ["plan", "acquisition", "seat", "legacy"])
def test_2035_rejected_posted_review_names_its_cause(tmp_path, mismatch):
    """A posted review resume rejects is unreplayable; its closure record names why (#2035, #2064)."""
    from pr_loop_test_helpers import _pr_records
    runner, config, rids = _classification_failed_round(tmp_path)
    requirements = _parse_pr_human_requirements(runner.pr_payload)
    codex = [r for r in _pr_records(runner) if r.metadata.agent == "Codex"][-1]
    plan = acquisition = seat = None
    if mismatch == "plan":
        plan, expected = _plan_context("other"), "the approved plan changed since publication"
    elif mismatch == "acquisition":
        acquisition = {"Codex": ("some-other-model", "high")}
        expected = "the reviewer acquisition contract no longer matches"
    elif mismatch == "seat":
        seat, expected = {"seat": "different"}, "the reviewer seat binding changed"
    else:
        codex = dataclasses.replace(codex, metadata=dataclasses.replace(
            codex.metadata, surfaced_reviewer_requirement_ids=("1",)))
        expected = "its signed requirement coverage uses legacy identities"
    assert not response_validation._resumed_pr_reviewer_matches_requirements(
        codex, requirements, plan, acquisition)
    assert response_validation.posted_review_rejection_reason(
        codex, requirements, plan, acquisition, seat_binding=seat) == expected


def test_2035_refusal_cause_names_the_rejecting_reason(tmp_path):
    from coding_review_agent_loop import review_rounds
    spool = SimpleNamespace()
    cause = review_rounds._replay_unavailable_cause(
        spool, "Codex", own_posted=True, own_posted_reason="the approved plan changed since publication")
    assert "already posted but no longer accepted (resume rejected it because the approved plan changed" in cause


def _keep_through_last_reviewer_record(runner, agent, *, drop_agent):
    """Simulate an interruption right after ``agent``'s latest reviewer record and the
    loss of ``drop_agent``'s settlements, leaving that peer classification-pending."""
    from coding_review_agent_loop.round_state import _extract_round_metadata_records
    from types import SimpleNamespace as NS

    def meta(comment):
        records = _extract_round_metadata_records([NS(body=comment["body"])], flow="pr")
        return records[0].metadata if records else None

    comments = runner.pr_payload["comments"]
    last = max(i for i, c in enumerate(comments)
               if (m := meta(c)) is not None and m.role == "reviewer" and m.agent == agent)
    del comments[last + 1:]
    comments[:] = [c for c in comments
                   if not ((m := meta(c)) is not None and m.role == "reviewer" and m.agent == drop_agent
                           and m.phase != "publication")]


def _managed_checkpoint_round(tmp_path):
    """A managed-CI qualifying checkpoint for the head, then a signed requirement
    that invalidates its requirement identity and forces the round's reviews."""
    from coding_review_agent_loop.qualification_checkpoint import QualificationCheckpoint
    import coding_review_agent_loop.pr_loop_support as pr_loop_support
    from pr_loop_test_helpers import _signed
    head = "6367c48dd193d56ea7b0baad25b19455e529f5ee"
    config = make_config(tmp_path, reviewer=("codex", "gemini"), review_parallel=True,
                         managed_ci=True, auto_merge=True, max_rounds=1)
    acquisition = {
        name: (inv.configured_model, inv.resolved_effort, provider)
        for name, provider in (("Codex", "codex"), ("Gemini", "gemini"))
        for inv in [pr_loop.resolve_invocation(config, provider=provider, role="reviewer")]
    }
    item = UnresolvedReviewItem(
        item_id="item-1", reviewer="GitHub managed exact-head CI", source_round=1,
        text="Managed CI failed on the previous head.", status="blocking",
        source_status="blocking", authority="machine",
        obligation_kind="managed-exact-head-ci", lifecycle="qualifying",
        failed_head_sha="old-head", candidate_head_sha=head,
        obligation_identity="managed-exact-head-ci:item-1",
    )
    checkpoint = QualificationCheckpoint(
        obligation_kind="managed-exact-head-ci", obligation_identity=item.obligation_identity,
        lifecycle="qualifying", failed_head_sha="old-head", candidate_head_sha=head,
        base_branch="main",
        requirements_digest=pr_loop_support._qualification_digest(tuple()),
        acquisition_digest=pr_loop_support._qualification_digest(acquisition),
        approval_digest=pr_loop_support._qualification_digest(("Codex", "Gemini")),
        scheduler_digest=pr_loop_support._qualification_digest(
            pr_loop_support._prior_item_ledger_signature((item,))),
        qualification_attempt_id="123/1", allowed_rounds=1,
    )
    checkpoint_comment = _attach_round_metadata(
        "Qualification was dispatched.",
        PostedRoundMetadata(
            flow="pr", role="summary", agent="Orchestrator", round_number=1, subject=head,
            prior_items=(item,), state="blocking", phase="qualification-checkpoint",
            qualification_checkpoint=checkpoint, architecture_contract_version=1,
        ),
    )
    runner = FakeRunner(pr_payload={"comments": [
        {"author": {"login": "coding-review-agent-loop"}, "body": checkpoint_comment}]})
    runner.pr_payload["comments"].append(_signed("Fix the retry bound.", 1))
    return runner, config, checkpoint_comment


def _run_managed_checkpoint_scenario(tmp_path, monkeypatch, *, interrupted):
    from coding_review_agent_loop.managed_ci_types import ManagedCiContract, ManagedCiOutcome
    import coding_review_agent_loop.pr_loop_support as pr_loop_support
    from pr_loop_test_helpers import _association, _classified_review, _evidence_review
    runner, config, checkpoint_comment = _managed_checkpoint_round(tmp_path)
    (rid,) = [r.requirement_id for r in _parse_pr_human_requirements(runner.pr_payload)]
    head = "6367c48dd193d56ea7b0baad25b19455e529f5ee"
    contract = ManagedCiContract(protocol_version=2, attached_run_id=123, run_attempt=1, expected_head_sha=head)
    calls = SimpleNamespace(dispatches=[], waited=[], merges=[])
    monkeypatch.setattr(pr_loop, "activate_managed_ci", lambda *a, **k: contract)
    monkeypatch.setattr(pr_loop, "revalidate_adopted_managed_ci", lambda *a, **k: True)
    monkeypatch.setattr(pr_loop, "dispatch_final_qualification", lambda *a, **k: calls.dispatches.append(k))
    def wait(*a, **k):
        calls.waited.append((k["contract"].attached_run_id, k["contract"].run_attempt))
        return ManagedCiOutcome(status="passed", head_sha=head)
    monkeypatch.setattr(pr_loop, "wait_for_final_qualification", wait)
    monkeypatch.setattr(pr_loop_support, "merge_pr", lambda *a, **k: calls.merges.append(k))
    done = [{"item_id": "item-1", "disposition": "resolved"}]
    good = _classified_review([_association(rid, "code")], hr=True, dispositions=done)
    bad = _classified_review([_association(rid, "mixed", leftover="Fix retries.")], dispositions=done)
    runner.gemini_outputs = [_classified_review([_association(rid, "code")], reviewer="Google Gemini",
                                                hr=True, dispositions=done)]
    if not interrupted:
        runner.codex_outputs = [_evidence_review(dispositions=done), good]
        assert run_pr_loop(runner, pr_number=77, config=config) == 0
        return runner, calls, checkpoint_comment, 0
    runner.codex_outputs = [_evidence_review(dispositions=done), bad, bad]
    with pytest.raises(AgentLoopError, match="did not supply requirement_evidence"):
        run_pr_loop(runner, pr_number=77, config=config)
    assert calls.waited == [] and calls.merges == []
    before = len(runner.commands)
    runner.codex_outputs = [good]
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    return runner, calls, checkpoint_comment, before


def _checkpoint_sequence(runner):
    from pr_loop_test_helpers import _pr_records
    return [(r.metadata.qualification_checkpoint.lifecycle,
             r.metadata.qualification_checkpoint.qualification_attempt_id,
             r.metadata.qualification_checkpoint.requirements_digest)
            for r in _pr_records(runner) if r.metadata.phase == "qualification-checkpoint"]


# --- #2086: resume after a degraded or synthesized coder record ------------

# An unknown ID alone is dropped live since #2114; the live-target tests_run
# entry supplies the rejection that produces the degraded record.
_UNKNOWN_ITEM_FOLLOWUP_2086 = structured_coder_followup(
    summary="Added the test.", addressed_items=["item-1", "item-99"],
    tests_run=["pytest tests/test_foo.py https://live.example"], reviewer="OpenAI Codex",
)


@pytest.mark.parametrize(
    ("coder_output", "source"),
    [(_UNKNOWN_ITEM_FOLLOWUP_2086, "degraded"), ("No structured response at all.", "synthesized")],
)
def test_resume_after_a_degraded_or_synthesized_record_reviews_the_head_without_a_coder_turn(
    tmp_path, coder_output, source
):
    """Row resume-from-degraded."""
    blocking = structured_pr_review(
        state="blocking", summary="Needs a test.", blocking_items=["Add a regression test."],
        reviewer="Anthropic Claude",
    )
    approving = structured_pr_review(
        state="approved", summary="Resolved.", reviewer="Anthropic Claude",
        prior_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
    )
    # The reviewer outputs run out right after the coder record: an interruption.
    runner = FakeRunner(claude_outputs=[blocking], codex_outputs=[coder_output])
    config = make_config(tmp_path, coder="codex", reviewer="claude")
    with pytest.raises(AgentLoopError):
        run_pr_loop(runner, pr_number=77, config=config)
    pushed = runner.pr_payload["headRefOid"]
    assert pushed != "6367c48dd193d56ea7b0baad25b19455e529f5ee"
    coder_records = [
        metadata for comment in runner.pr_payload["comments"]
        if (metadata := _metadata_from_body_2086(comment["body"])) is not None
        and metadata.role == "coder"
    ]
    assert [(m.subject, m.coder_record_source) for m in coder_records] == [(pushed, source)]
    coder_calls = [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["codex"]]

    runner.claude_outputs.append(approving)
    assert run_pr_loop(runner, pr_number=77, config=config) == 0

    # No coder turn first: the resume reviewed the recorded head.
    assert [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["codex"]] == coder_calls
    reviews = [
        metadata for comment in runner.pr_payload["comments"]
        if (metadata := _metadata_from_body_2086(comment["body"])) is not None
        and metadata.role == "reviewer" and metadata.subject == pushed
    ]
    assert [m.state for m in reviews] == ["approved"]


def _metadata_from_body_2086(body):
    match = re.search(r"<!--\s*AGENT_LOOP_META:\s*(?P<payload>[A-Za-z0-9+/=_:-]+)\s*-->", body)
    return round_metadata._decode_round_metadata(match.group("payload")) if match else None


# --- #2145: plan-review implementation notes on a restarted PR run ------------


@pytest.mark.parametrize("foreign_malformed", [False, True])
def test_restarted_one_shot_pr_shows_notes_from_every_round_of_the_plan_scope(tmp_path, foreign_malformed):
    """Matrix row `pr-reviewer-context-resume`.

    The PR loop restarts with only the issue-to-PR handoff, recovers the plan
    from it, and still shows the earlier blocking round's notes beside the
    approving round's, exactly as a fresh execution renders them.
    """
    from coding_review_agent_loop.issue_pr_handoff import format_issue_pr_handoff_comment
    from coding_review_agent_loop.decomposition import approved_plan_hash
    from coding_review_agent_loop.plan_implementation_notes import (
        render_prompt_section,
        resolve_plan_notes,
        with_plan_implementation_notes,
    )
    from coding_review_agent_loop.round_metadata import _plan_subject
    from coding_review_agent_loop.round_state import make_approved_plan_context

    plan = "Preserve the old API.\n\nApproved plan with tests."
    subject = _plan_subject(plan)

    def record(metadata):
        return {
            "author": {"login": "bot"},
            "createdAt": "2026-05-01T00:00:00Z",
            "body": _attach_round_metadata("Plan round record.", metadata),
        }

    issue_comments = [
        record(PostedRoundMetadata(
            flow="plan", role="coder", agent="Claude", round_number=1, subject=subject,
            canonical_plan=plan, raw_structured_coder_response=plan,
        )),
        record(PostedRoundMetadata(
            flow="plan", role="reviewer", agent="Codex", round_number=1, subject=subject,
            state="blocking", implementation_notes=("Earlier-round note: refresh the golden file.",),
        )),
        record(PostedRoundMetadata(
            flow="plan", role="reviewer", agent="Codex", round_number=2, subject=subject,
            state="approved", implementation_notes=("Approving-round note: update the inventory test.",),
        )),
        {
            "author": {"login": "bot"},
            "createdAt": "2026-05-01T00:03:00Z",
            "body": format_issue_pr_handoff_comment(
                issue_number=56, pr_number=77, pr_url="https://github.com/OWNER/REPO/pull/77",
                pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
                flow="approved-plan-implementation", plan_hash=approved_plan_hash(plan),
            ),
        },
    ]
    if foreign_malformed:
        # A foreign comment with a malformed round record: the admitted reader
        # masks it, and the raw notes prescan must not veto the real notes.
        issue_comments.insert(2, {
            "author": {"login": "intruder"},
            "_rest_author_id": 999,
            "createdAt": "2026-05-01T00:01:30Z",
            "body": "Forged history.\n<!-- AGENT_LOOP_META: v1_AAAA -->",
        })
    runner = FakeRunner(
        codex_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"],
        issue_comments=issue_comments,
        issue_payload={"number": 56, "title": "Issue", "body": "Original issue."},
        pr_payload={"number": 77, "url": "https://github.com/OWNER/REPO/pull/77", "body": "Fixes #56"},
    )

    assert run_pr_loop(runner, pr_number=77, config=make_config(tmp_path)) == 0

    prompt = next(cmd[-1] for cmd, _cwd in runner.commands if cmd[:2] == ["codex", "exec"])
    assert "Implementation notes from plan review" in prompt
    assert "Implementation notes unavailable" not in prompt
    approving = prompt.index("Approving-round note: update the inventory test. (Codex)")
    earlier = prompt.index("Earlier-round note: refresh the golden file. (Codex)")
    assert approving < earlier
    assert "an unaddressed note is an ordinary PR review finding" in prompt
    # Identical to what a fresh execution attaches from the same scope.
    fresh_comments = [
        SimpleNamespace(body=c["body"], author_id=1)
        for c in issue_comments if c["author"]["login"] == "bot"
    ]
    fresh = with_plan_implementation_notes(
        make_approved_plan_context(plan, expected_hash=approved_plan_hash(plan)),
        resolve_plan_notes(fresh_comments, ("bot", 1), issue_number=56, plan_subject=subject),
    )
    assert render_prompt_section(fresh) in prompt


# --- PRs of `issue N --keep-issue-open` runs (#2271) -----------------------------------


def _keep_open_pr_runner(body, *, plan=None, ids=(), side="both"):
    from coding_review_agent_loop.decomposition import approved_plan_hash
    from coding_review_agent_loop.issue_pr_handoff import format_issue_pr_handoff_comment
    from coding_review_agent_loop.panel_evidence import _plan_subject
    from coding_review_agent_loop.pr_contract import format_pr_contract_comment, make_pr_contract

    flow = "issue-implementation" if plan is None else "approved-plan-implementation"
    issue_comments = [] if plan is None else [{
        "author": {"login": "bot"}, "createdAt": "2026-05-22T00:00:00Z",
        "body": _attach_round_metadata(plan, PostedRoundMetadata(
            flow="plan", role="coder", agent="Claude", round_number=1,
            subject=_plan_subject(plan), canonical_plan=plan, raw_structured_coder_response=plan,
        )),
    }]
    issue_comments.append({
        "author": {"login": "bot"}, "createdAt": "2026-05-23T00:00:00Z",
        "body": format_issue_pr_handoff_comment(
            issue_number=56, pr_number=77, pr_url="https://github.com/OWNER/REPO/pull/77",
            pr_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee", flow=flow,
            plan_hash=None if plan is None else approved_plan_hash(plan),
            expected_closing_issue_ids=ids, primary_issue_kept_open=True,
        ),
    })
    contract = make_pr_contract(
        repository="OWNER/REPO", pr_number=77, origin_flow=flow, primary_issue_number=56,
        expected_closing_issue_ids=ids, primary_issue_kept_open=True,
    )
    return FakeRunner(
        issue_comments=issue_comments,
        pr_payload={"body": body, "comments": [] if side == "handoff" else [{
            "author": {"login": "bot"}, "createdAt": "2026-05-23T00:00:00Z",
            "body": format_pr_contract_comment(contract),
        }]},
        codex_outputs=[structured_pr_review(state="approved")],
    )


@pytest.mark.parametrize("plan", [None, "Approved plan.\n\n### Scope\n- Change one part."])
def test_pr_resume_of_a_keep_open_run_continues_and_reports_the_open_issue(tmp_path, capsys, plan):
    runner = _keep_open_pr_runner("Refs #56", plan=plan)

    assert run_pr_loop(runner, pr_number=77, config=make_config(tmp_path)) == 0

    prompt = next(cmd[-1] for cmd, _ in runner.commands if cmd[:2] == ["codex", "exec"])
    assert "intentionally leaves issue #56 open" in prompt
    assert "Issue #56 stays open: PR #77 only refers to it." in capsys.readouterr().out
    assert not any("AGENT_PR_EXPECTED_CLOSING_ISSUES" in body for body in runner.comments)
    assert not any(cmd[:3] == ["gh", "issue", "close"] for cmd, _ in runner.commands)


@pytest.mark.parametrize("side", ["both", "handoff"])
def test_pr_resume_stops_when_the_body_was_edited_to_close_the_issue(tmp_path, capsys, side):
    runner = _keep_open_pr_runner("Refs #56\n\nFixes #56", side=side)

    with pytest.raises(AgentLoopError, match="uses a closing keyword for issue #56.*`Refs #56`"):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path))

    assert not any(cmd[:1] in (["claude"], ["codex"]) for cmd, _ in runner.commands)
    assert "stays open" not in capsys.readouterr().out


def test_pr_resume_with_only_the_handoff_refuses_new_closing_issues(tmp_path):
    runner = _keep_open_pr_runner("Fixes #56", side="handoff")
    with pytest.raises(AgentLoopError, match="has no PR-side expected-closing record"):
        run_pr_loop(
            runner, pr_number=77, config=make_config(tmp_path, expected_closing_issue_ids=(90,))
        )
    assert runner.comments == []


def test_pr_resume_refuses_to_add_the_kept_open_issue_to_the_contract(tmp_path):
    for supersede in (False, True):
        runner = _keep_open_pr_runner("Refs #56")
        with pytest.raises(AgentLoopError, match="Issue #56 is kept open"):
            run_pr_loop(runner, pr_number=77, config=make_config(
                tmp_path, expected_closing_issue_ids=(56,),
                supersede_expected_closing_contract=supersede,
            ))
        assert runner.comments == []


def test_pr_resume_can_widen_a_keep_open_contract_by_another_issue(tmp_path):
    from coding_review_agent_loop.expected_closure import contract_hash
    from coding_review_agent_loop.issue_pr_handoff import find_latest_issue_pr_handoff
    from coding_review_agent_loop.pr_contract import find_latest_pr_contract

    runner = _keep_open_pr_runner("Refs #56\n\nCloses #90")
    assert run_pr_loop(runner, pr_number=77, config=make_config(
        tmp_path, expected_closing_issue_ids=(90,), supersede_expected_closing_contract=True,
    )) == 0
    record = find_latest_pr_contract(
        [SimpleNamespace(body=c["body"]) for c in runner.pr_payload["comments"]],
        repository="OWNER/REPO", pr_number=77,
    )
    handoff = find_latest_issue_pr_handoff(
        [SimpleNamespace(body=c["body"]) for c in runner.issue_comments],
        issue_number=56, repo="OWNER/REPO",
    )
    for item in (record, handoff):
        assert item.expected_closing_issue_ids == (90,)
        assert item.primary_issue_kept_open is True
        assert item.supersedes_hash == contract_hash(())


def test_coder_followup_repeats_the_keep_open_rule(tmp_path):
    runner = _keep_open_pr_runner("Refs #56")
    runner.codex_outputs = [
        structured_pr_review(state="blocking", blocking_items=["Fix the bug."]),
        structured_pr_review(
            state="approved",
            prior_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
        ),
    ]
    runner.claude_outputs = [structured_coder_followup(addressed_items=["item-1"])]
    assert run_pr_loop(runner, pr_number=77, config=make_config(tmp_path)) == 0
    prompt = next(cmd[-1] for cmd, _ in runner.commands if cmd[:2] == ["claude", "--print"])
    assert "Issue #56 must stay open" in prompt


def _edit_body_during_agent_turn(runner, agent, body):
    """Change the live PR body once, while ``agent``'s first turn is running."""
    original = runner._record_command
    edited = []

    def record(args, cwd, **kwargs):
        if not edited and [str(arg) for arg in args[:2]] == agent:
            edited.append(runner.pr_payload["body"])
            runner.pr_payload["body"] = body
        return original(args, cwd, **kwargs)

    runner._record_command = record
    return edited


@pytest.mark.parametrize("keyword", ["Closes", "Fixes", "Resolves"])
@pytest.mark.parametrize("editing_agent", [["codex", "exec"], ["claude", "--print"]])
def test_keep_open_run_stops_at_the_next_round_after_the_body_gains_a_closing_keyword(
    tmp_path, capsys, editing_agent, keyword
):
    """pr-body-edited: round 1 is reviewed on a valid body, which is then edited mid-run."""
    runner = _keep_open_pr_runner("Refs #56")
    runner.codex_outputs = [
        structured_pr_review(state="blocking", blocking_items=["Fix the bug."]),
        structured_pr_review(
            state="approved",
            prior_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
        ),
    ]
    runner.claude_outputs = [structured_coder_followup(addressed_items=["item-1"])]
    edited = _edit_body_during_agent_turn(
        runner, editing_agent, f"Refs #56\n\n{keyword} #56"
    )

    with pytest.raises(AgentLoopError, match="uses a closing keyword for issue #56.*`Refs #56`"):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, auto_merge=True))

    assert edited == ["Refs #56"]
    agents = [cmd[0] for cmd, _ in runner.commands if cmd[:2] in (
        ["codex", "exec"], ["claude", "--print"]
    )]
    # Round 1 really ran; round 2 dispatched no reviewer and nothing was merged.
    assert agents == ["codex", "claude"]
    assert len(runner.codex_outputs) == 1
    assert not any(cmd[:3] == ["gh", "pr", "merge"] for cmd, _ in runner.commands)
    assert "stays open" not in capsys.readouterr().out


_MISSING_56 = r"missing affirmative closing references for expected issue\(s\): #56\."
_MISSING_90 = r"missing affirmative closing references for expected issue\(s\): #90\."
_CLOSES_KEPT_OPEN = "uses a closing keyword for issue #56"


@pytest.mark.parametrize("source", ["ordinary", "managed exact-head", "ordinary recovery"])
@pytest.mark.parametrize("expected, kept_open, bad_body, error, good_body", [
    pytest.param((56,), None, "Refs #56", _MISSING_56, "Fixes #56", id="source-issue"),
    pytest.param(
        (56, 90), None, "Fixes #56", _MISSING_90, "Fixes #56\n\nCloses #90", id="one-of-two",
    ),
    pytest.param(
        (90,), 56, "Refs #56", _MISSING_90, "Refs #56\n\nCloses #90", id="kept-open-and-addition",
    ),
    pytest.param(
        (90,), 56, "Fixes #56\n\nCloses #90", _CLOSES_KEPT_OPEN, "Refs #56\n\nCloses #90",
        id="kept-open-closed-with-addition",
    ),
    pytest.param((), 56, "Fixes #56", _CLOSES_KEPT_OPEN, "Refs #56", id="kept-open-empty-set"),
    pytest.param(None, None, None, None, "No issue reference.", id="no-contract"),
])
def test_shared_merge_step_rechecks_the_body_against_the_closing_contract(
    tmp_path, source, expected, kept_open, bad_body, error, good_body
):
    """Every merge path ends in this step; runs without a contract gain no extra body read."""
    from coding_review_agent_loop.pr_loop_support import (
        ExactHeadCiProof, _merge_with_exact_head_proof,
    )

    runner = FakeRunner(pr_payload={"body": good_body if bad_body is None else bad_body})
    config = make_config(
        tmp_path, expected_closing_issue_ids=expected, keep_open_issue_number=kept_open
    )
    proof = ExactHeadCiProof(head_sha=runner.pr_payload["headRefOid"], source=source)

    def merge():
        _merge_with_exact_head_proof(runner, config=config, pr_number=77, proof=proof)

    def ran(fragment):
        return [cmd for cmd, _ in runner.commands if fragment in " ".join(cmd)]

    if error is None:
        merge()
        assert len(ran("gh pr merge")) == 1 and not ran("--json body,url")
        return
    with pytest.raises(AgentLoopError, match=error):
        merge()
    assert not ran("gh pr merge")
    runner.pr_payload["body"] = good_body
    merge()
    assert len(ran("gh pr merge")) == 1


def test_recorded_contract_does_not_merge_a_body_edited_during_the_approving_review(tmp_path):
    """The contract is known only from the PR-side record; the resume passes no closing flag."""
    from coding_review_agent_loop.pr_contract import format_pr_contract_comment, make_pr_contract

    contract = make_pr_contract(
        repository="OWNER/REPO", pr_number=77, origin_flow="direct-pr",
        primary_issue_number=None, expected_closing_issue_ids=(56,),
    )
    runner = FakeRunner(
        pr_payload={"body": "Fixes #56", "comments": [{
            "author": {"login": "bot"}, "createdAt": "2026-05-23T00:00:00Z",
            "body": format_pr_contract_comment(contract),
        }]},
        codex_outputs=[structured_pr_review(state="approved")],
    )
    edited = _edit_body_during_agent_turn(runner, ["codex", "exec"], "Refs #56")

    with pytest.raises(AgentLoopError, match=_MISSING_56):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, auto_merge=True))

    assert edited == ["Fixes #56"]
    assert not any(cmd[:3] == ["gh", "pr", "merge"] for cmd, _ in runner.commands)
    assert not any("AGENT_PR_EXPECTED_CLOSING_ISSUES" in body for body in runner.comments)


def test_keep_open_run_does_not_merge_when_an_additional_closing_reference_is_removed(
    tmp_path, capsys
):
    runner = _keep_open_pr_runner("Refs #56\n\nCloses #90", ids=(90,))
    edited = _edit_body_during_agent_turn(runner, ["codex", "exec"], "Refs #56")

    with pytest.raises(AgentLoopError, match=_MISSING_90):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, auto_merge=True))

    assert edited == ["Refs #56\n\nCloses #90"]
    assert not any(cmd[:3] == ["gh", "pr", "merge"] for cmd, _ in runner.commands)
    assert "stays open" not in capsys.readouterr().out


def test_legacy_refs_only_issue_resume_still_merges_without_a_closing_reference(tmp_path):
    """No PR-side record exists, so startup clears the contract that the config carries."""
    runner = FakeRunner(
        pr_payload={"body": "Refs #56"},
        codex_outputs=[structured_pr_review(state="approved")],
    )
    config = make_config(
        tmp_path, auto_merge=True, expected_closing_issue_ids=(56,),
        expected_closing_contract_resolved=True,
    )
    issue = IssueContext(
        number=56, repo="OWNER/REPO", title="Issue", body="Body", url=None, comments=()
    )

    assert run_pr_loop(runner, pr_number=77, config=config, issue_context=issue) == 0

    commands = [" ".join(cmd) for cmd, _ in runner.commands]
    assert sum(cmd.startswith("gh pr merge") for cmd in commands) == 1
    assert not any("--json body,url" in cmd for cmd in commands)
    assert not any("AGENT_PR_EXPECTED_CLOSING_ISSUES" in body for body in runner.comments)


def test_keep_open_run_does_not_merge_a_body_edited_during_the_approving_review(tmp_path, capsys):
    runner = _keep_open_pr_runner("Refs #56")
    edited = _edit_body_during_agent_turn(runner, ["codex", "exec"], "Fixes #56")

    with pytest.raises(AgentLoopError, match="uses a closing keyword for issue #56"):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, auto_merge=True))

    assert edited == ["Refs #56"]
    assert not any(cmd[:3] == ["gh", "pr", "merge"] for cmd, _ in runner.commands)
    assert "stays open" not in capsys.readouterr().out
