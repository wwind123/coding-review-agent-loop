"""Draft-aware approved-stop summaries (#2237, #2245).

An approved PR that is still a draft awaiting human action must not be
reported as "you can merge manually" at either approved stop point.
"""

import dataclasses

import pytest

from coding_review_agent_loop.checks import (
    _pending_ci_stop_guidance,
    _pending_ci_stop_message,
    ci_watch_passed_summary,
    draft_awaiting_human_notice,
    manual_qualification_merge_guidance,
)
from coding_review_agent_loop.cli import run_pr_loop
from coding_review_agent_loop.config import AgentLoopConfig
from coding_review_agent_loop.github import read_pr_is_draft
from coding_review_agent_loop.human_evidence_mode import (
    HumanCheck,
    HumanEvidenceRun,
    known_pending_human_items,
)
from coding_review_agent_loop.protocol import UnresolvedReviewItem
from coding_review_agent_loop.runner import CommandResult
from agent_loop_helpers import FakeRunner, make_config
from pr_loop_test_helpers import _evidence_review

HEAD = "6367c48dd193d56ea7b0baad25b19455e529f5ee"
DEFAULT_MODE = AgentLoopConfig.__dataclass_fields__["pr_human_evidence"].default
IMAGE_TEXT = (
    "Approve the regenerated UI-review image digest for the featured-share screenshot "
    "at this exact head"
)
MERGE = "you can merge manually"
DRAFT = "is still a draft awaiting human action"
CAVEAT = "draft state of PR #77 could not be confirmed"
PENDING_CHECKS = {"check_runs": [{"name": "test", "status": "in_progress", "conclusion": None}]}


def _config(tmp_path, **overrides):
    """``make_config`` pins freeze; drop the pin to get the production default."""
    mode = overrides.pop("pr_human_evidence", DEFAULT_MODE)
    return dataclasses.replace(make_config(tmp_path, **overrides), pr_human_evidence=mode)


def _writes(runner):
    return [
        cmd for cmd, _cwd in runner.commands
        if cmd[:3] in (["gh", "pr", "ready"], ["gh", "pr", "merge"])
    ]


def _draft_reads(runner):
    return [
        cmd for cmd, _cwd in runner.commands
        if cmd[:3] == ["gh", "pr", "view"] and "--json" in cmd
        and cmd[cmd.index("--json") + 1] == "isDraft"
    ]


def _stop_comment(runner):
    [body] = [c for c in runner.comments if c.startswith("Reviewers approved PR #77, but GitHub checks")]
    return body


def _runner(*, is_draft, evidence=(), checks=None):
    payload = {} if is_draft is None else {"isDraft": is_draft}
    kwargs = {"pr_check_runs_payload": checks} if checks is not None else {}
    return FakeRunner(
        codex_outputs=[_evidence_review(evidence=list(evidence))], pr_payload=payload, **kwargs
    )


class _UnreadableDraftRunner(FakeRunner):
    def run(self, cmd, *args, **kwargs):
        if cmd[:3] == ["gh", "pr", "view"] and "--json" in cmd and cmd[cmd.index("--json") + 1] == "isDraft":
            self.commands.append((list(cmd), kwargs.get("cwd")))
            return CommandResult(list(cmd), kwargs.get("cwd"), "", "boom", 1)
        return super().run(cmd, *args, **kwargs)


def _item(item_id="item-1", reviewer="Codex", text=IMAGE_TEXT, **kwargs):
    return UnresolvedReviewItem(
        item_id=item_id, reviewer=reviewer, source_round=1, text=text, status="blocking", **kwargs
    )


def _evidence_item(item_id="item-1", **kwargs):
    return _item(
        item_id,
        authority="machine",
        obligation_kind="human-exact-head-evidence",
        lifecycle="evidence_deferred",
        obligation_identity=f"ev:{item_id}",
        **kwargs,
    )


# --- helper units ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stdout", "returncode", "expected"),
    [
        ('{"isDraft": true}', 0, True),
        ('{"isDraft": false}', 0, False),
        ("", 1, None),
        ("not json", 0, None),
        ('{"isDraft": "yes"}', 0, None),
        ('["isDraft"]', 0, None),
    ],
)
def test_read_pr_is_draft_is_read_only_and_fails_to_none(tmp_path, stdout, returncode, expected):
    class Runner:
        commands = []

        def run(self, cmd, *, cwd=None, check=True, **_kwargs):
            self.commands.append(list(cmd))
            return CommandResult(list(cmd), cwd, stdout, "err" if returncode else "", returncode)

    runner = Runner()
    runner.commands = []
    config = make_config(tmp_path)
    assert read_pr_is_draft(runner, config=config, pr_number=77) is expected
    assert all(cmd[:3] == ["gh", "pr", "view"] and "isDraft" in cmd for cmd in runner.commands)


def test_draft_notice_wording_for_draft_nondraft_and_unknown():
    assert draft_awaiting_human_notice(77, is_draft=False, pending_items=[_item()]) == ""
    unknown = draft_awaiting_human_notice(77, is_draft=None)
    assert CAVEAT in unknown and MERGE not in unknown
    generic = draft_awaiting_human_notice(77, is_draft=True)
    assert DRAFT in generic and "does not know what the draft is waiting for" in generic
    named = draft_awaiting_human_notice(77, is_draft=True, pending_items=[_item("item-3")])
    assert f"Waiting on: [item-3] requested by Codex: {IMAGE_TEXT}." in named
    assert "merge manually" not in generic + named


def test_pending_ci_guidance_draft_replaces_merge_sentence_and_caveat_appends():
    plain = _pending_ci_stop_guidance("pending")
    assert _pending_ci_stop_guidance("pending", draft_notice="") == plain
    assert _pending_ci_stop_message(77, "pending", ["d"]) == _pending_ci_stop_message(
        77, "pending", ["d"], draft_notice=""
    )
    draft = _pending_ci_stop_guidance("pending", draft_notice=draft_awaiting_human_notice(77, is_draft=True))
    assert DRAFT in draft and "merge manually" not in draft
    assert "If checks fail, inspect/fix the failure" in draft
    unknown = _pending_ci_stop_guidance("pending", draft_notice=draft_awaiting_human_notice(77, is_draft=None))
    assert MERGE in unknown and unknown.endswith("before merging.") and CAVEAT in unknown


def test_known_pending_items_combines_advisory_and_ledger_without_mutation(tmp_path, monkeypatch):
    import coding_review_agent_loop.evidence_waiver as evidence_waiver

    run = HumanEvidenceRun(_config(tmp_path), 77)
    advisory = _evidence_item("item-1")
    run.checks = (HumanCheck("Codex", IMAGE_TEXT, 1, HEAD, "native", advisory),)
    before = run.checks
    assert known_pending_human_items([], run, HEAD) == (advisory,)
    ledger = _evidence_item("item-2", reviewer="Claude")
    duplicate = _evidence_item("item-1", reviewer="Claude")
    assert known_pending_human_items([duplicate, ledger], run, HEAD) == (advisory, ledger)
    assert run.checks is before
    empty = HumanEvidenceRun(_config(tmp_path, pr_human_evidence="freeze"), 77)
    assert known_pending_human_items([ledger], empty, HEAD) == (ledger,)
    # An operator-waived converted row is excluded from both sources.
    monkeypatch.setattr(evidence_waiver, "is_waived_item", lambda item: item.item_id == "item-2")
    monkeypatch.setattr(evidence_waiver, "is_waived_check", lambda check, head: True)
    assert known_pending_human_items([ledger], run, HEAD) == ()
    assert run.checks is before


# --- stop point 1: pending/unavailable-CI approved stop ---------------------------------


def test_pending_ci_stop_nondraft_keeps_merge_manually(tmp_path, capsys):
    """Row pending-ci-nondraft."""
    runner = _runner(is_draft=False, checks=PENDING_CHECKS)
    assert run_pr_loop(runner, pr_number=77, config=_config(tmp_path)) == 0
    out = capsys.readouterr().out
    comment = _stop_comment(runner)
    for text in (out, comment):
        assert MERGE in text and DRAFT not in text and CAVEAT not in text
    assert _draft_reads(runner) and _writes(runner) == []


def test_pending_ci_stop_draft_says_draft_awaiting_human_action(tmp_path, capsys):
    """Row pending-ci-draft."""
    runner = _runner(is_draft=True, checks=PENDING_CHECKS)
    assert run_pr_loop(runner, pr_number=77, config=_config(tmp_path)) == 0
    out = capsys.readouterr().out
    comment = _stop_comment(runner)
    for text in (out, comment):
        assert DRAFT in text and "merge manually" not in text
    assert _writes(runner) == []


@pytest.mark.parametrize("mode", ["advisory", "freeze"])
def test_pending_ci_stop_draft_names_known_image_approval(tmp_path, capsys, mode):
    """Row pending-ci-draft-named (advisory and freeze modes)."""
    runner = _runner(is_draft=True, evidence=[IMAGE_TEXT], checks=PENDING_CHECKS)
    assert run_pr_loop(runner, pr_number=77, config=_config(tmp_path, pr_human_evidence=mode)) == 0
    out = capsys.readouterr().out
    comment = _stop_comment(runner)
    for text in (out, comment):
        assert DRAFT in text and "merge manually" not in text
        assert "Waiting on: [item-1] requested by Codex: " + IMAGE_TEXT in text
    assert _writes(runner) == []


# --- stop point 2: final approved non-auto-merge stop -----------------------------------


def test_final_stop_nondraft_output_unchanged(tmp_path, capsys):
    """Row final-stop-nondraft."""
    runner = _runner(is_draft=False)
    assert run_pr_loop(runner, pr_number=77, config=_config(tmp_path, auto_merge=False)) == 0
    out = capsys.readouterr().out
    assert "PR #77 approved by Codex. To add instructions" in out
    assert DRAFT not in out and CAVEAT not in out
    assert _draft_reads(runner) and _writes(runner) == []


def test_final_stop_draft_adds_draft_text(tmp_path, capsys):
    """Row final-stop-draft."""
    runner = _runner(is_draft=True)
    assert run_pr_loop(runner, pr_number=77, config=_config(tmp_path, auto_merge=False)) == 0
    out = capsys.readouterr().out
    assert f"PR #77 approved by Codex. PR #77 {DRAFT}" in out
    assert "merge manually" not in out
    assert _writes(runner) == []


def test_final_stop_draft_names_advisory_image_approval(tmp_path, capsys, monkeypatch):
    """Row final-stop-draft-named."""
    holds = []
    original = HumanEvidenceRun.hold

    def spy(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        holds.append((result, self.checks))
        return result

    monkeypatch.setattr(HumanEvidenceRun, "hold", spy)
    runner = _runner(is_draft=True, evidence=[IMAGE_TEXT])
    config = _config(tmp_path, auto_merge=False)
    assert config.pr_human_evidence == "advisory"
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    out = capsys.readouterr().out
    assert DRAFT in out and "merge manually" not in out
    assert "Waiting on: [item-1] requested by Codex: " + IMAGE_TEXT in out
    [(held, checks)] = holds
    assert held is False and [check.text for check in checks] == [IMAGE_TEXT]
    assert _writes(runner) == []


# --- unreadable draft state -------------------------------------------------------------


def test_unreadable_draft_state_adds_caveat_at_both_stops(tmp_path, capsys):
    """Row draft-read-unreadable."""
    runner = _UnreadableDraftRunner(
        codex_outputs=[_evidence_review()], pr_check_runs_payload=PENDING_CHECKS
    )
    assert run_pr_loop(runner, pr_number=77, config=_config(tmp_path)) == 0
    out = capsys.readouterr().out
    comment = _stop_comment(runner)
    for text in (out, comment):
        assert MERGE in text and CAVEAT in text
    assert _writes(runner) == []

    runner = _UnreadableDraftRunner(codex_outputs=[_evidence_review()])
    assert run_pr_loop(runner, pr_number=77, config=_config(tmp_path, auto_merge=False)) == 0
    out = capsys.readouterr().out
    assert "PR #77 approved by Codex." in out and CAVEAT in out
    assert _writes(runner) == []


def test_malformed_draft_payload_adds_caveat(tmp_path, capsys):
    """Row draft-read-unreadable (malformed payload)."""
    runner = _runner(is_draft=None)
    runner.pr_payload["isDraft"] = "maybe"
    assert run_pr_loop(runner, pr_number=77, config=_config(tmp_path, auto_merge=False)) == 0
    out = capsys.readouterr().out
    assert "PR #77 approved by Codex." in out and CAVEAT in out
    assert _writes(runner) == []


# --- stop point 3: managed-CI manual qualification (#2243) -------------------------------

QUALIFIED = "approved and qualified; manual merge required"
AWAITS = "approved and qualified, but it still awaits human action, so it is not ready to merge."
CMD = "gh pr merge 77 --merge --match-head-commit abc"
RISK = " GitHub cannot force a human or other automation to use that SHA."


@pytest.mark.parametrize("risk", ["", RISK])
def test_manual_qualification_guidance_empty_variant_is_legacy_sentence(risk):
    """Row renderer-variants (empty pending, strict and non-strict)."""
    text = manual_qualification_merge_guidance(
        77, qualified_head="abc", merge_command=CMD, risk=risk, pending_items=()
    )
    assert text == (
        f"PR #77 approved and qualified; manual merge required. Qualified head: abc. "
        f"Run `{CMD}` after confirming the live head.{risk}"
    )


@pytest.mark.parametrize("risk", ["", RISK])
def test_manual_qualification_guidance_kept_draft_variant(risk):
    """Renderer kept-draft variant (#2247): draft, pending items, ready command, then the merge command."""
    text = manual_qualification_merge_guidance(
        77, qualified_head="abc", merge_command=CMD, risk=risk,
        pending_items=[_item("item-3")], kept_draft=True, repo="OWNER/REPO",
    )
    assert text == (
        "PR #77 approved and qualified, but it is left as a draft because it still awaits human action, "
        f"so it is not ready to merge. Waiting on: [item-3] requested by Codex: {IMAGE_TEXT}. "
        "Qualified head: abc. After that action is done, mark it ready (`gh pr ready 77 --repo OWNER/REPO`) "
        f"or rerun agent-loop, confirm the live head, and run `{CMD}`.{risk}"
    )
    # The default keeps both existing variants byte-identical.
    assert manual_qualification_merge_guidance(
        77, qualified_head="abc", merge_command=CMD, risk=risk
    ) == manual_qualification_merge_guidance(
        77, qualified_head="abc", merge_command=CMD, risk=risk, kept_draft=False, repo="OWNER/REPO"
    )


@pytest.mark.parametrize("risk", ["", RISK])
def test_manual_qualification_guidance_pending_variant_conditions_command(risk):
    """Row renderer-variants (pending items, strict and non-strict)."""
    text = manual_qualification_merge_guidance(
        77,
        qualified_head="abc",
        merge_command=CMD,
        risk=risk,
        pending_items=[_item("item-3"), _item("item-4", reviewer="Claude", text="Check it")],
    )
    assert text.startswith(f"PR #77 {AWAITS}")
    assert f"Waiting on: [item-3] requested by Codex: {IMAGE_TEXT}; [item-4] requested by Claude: Check it." in text
    assert "Qualified head: abc." in text
    assert f"Run `{CMD}` only after that action is done and you have confirmed the live head.{risk}" in text
    assert text.endswith(risk)
    assert "manual merge required" not in text and "draft" not in text


def _managed_manual(monkeypatch, tmp_path, *, evidence=(), runner=None, auto_merge=False, adopted=False,
                    hold_kwargs=None, publish_kwargs=None):
    from coding_review_agent_loop import pr_loop, pr_loop_support
    from coding_review_agent_loop.managed_ci_types import ManagedCiContract, ManagedCiOutcome

    published = []
    holds = []
    original = HumanEvidenceRun.hold

    def spy(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        holds.append(result)
        if hold_kwargs is not None:
            hold_kwargs.append(kwargs)
        return result

    def publish(*args, **kwargs):
        if publish_kwargs is not None:
            publish_kwargs.append(kwargs)
        published.append(kwargs["expected_head_sha"])
        return HEAD

    contract = ManagedCiContract(protocol_version=2, protection_mode="voluntary", adopted_existing_pr=adopted)
    monkeypatch.setattr(HumanEvidenceRun, "hold", spy)
    monkeypatch.setattr(pr_loop, "activate_managed_ci", lambda *args, **kwargs: contract)
    monkeypatch.setattr(pr_loop, "dispatch_final_qualification", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        pr_loop,
        "wait_for_final_qualification",
        lambda *args, **kwargs: ManagedCiOutcome(status="passed", head_sha=HEAD),
    )
    monkeypatch.setattr(pr_loop, "publish_manual_v2_qualification", publish)
    monkeypatch.setattr(pr_loop, "prepare_v2_merge", lambda *a, **k: pytest.fail("the hold must stop before merge"))
    monkeypatch.setattr(
        pr_loop_support, "merge_pr", lambda *args, **kwargs: pytest.fail("manual qualification must not merge")
    )
    runner = runner or _runner(is_draft=False, evidence=list(evidence))
    config = _config(tmp_path, managed_ci=True, max_rounds=1, auto_merge=auto_merge)
    assert config.pr_human_evidence == "advisory" and config.auto_merge is auto_merge
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    return runner, published, holds


def _legacy_line():
    return (
        f"PR #77 approved and qualified; manual merge required. Qualified head: {HEAD}. "
        f"Run `gh pr merge 77 --repo OWNER/REPO --merge --match-head-commit {HEAD}` after "
        f"confirming the live head.{RISK}"
    )


def test_manual_qualification_no_pending_summary_unchanged(tmp_path, capsys, monkeypatch):
    """Row manual-no-pending."""
    runner, published, holds = _managed_manual(monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert _legacy_line() in out
    assert "awaits human action" not in out
    assert published == [HEAD] and holds == [False]
    assert _writes(runner) == [] and _draft_reads(runner) == []


KEPT = "approved and qualified, but it is left as a draft because it still awaits human action"


def _human_check_comments(runner):
    return [c["body"] for c in runner.pr_payload["comments"] if c["body"].startswith("## Human checks requested")]


def test_manual_qualification_advisory_pending_keeps_draft_and_names_check(tmp_path, capsys, monkeypatch):
    """Rows manual-advisory-pending and manual-advisory-keeps-draft (#2247)."""
    from coding_review_agent_loop.human_evidence_mode import HUMAN_CHECKS_DRAFT_SENTENCE

    hold_kwargs, publish_kwargs = [], []
    runner, published, holds = _managed_manual(
        monkeypatch, tmp_path, evidence=[IMAGE_TEXT], hold_kwargs=hold_kwargs, publish_kwargs=publish_kwargs,
    )
    out = capsys.readouterr().out
    assert f"PR #77 {KEPT}" in out
    assert "Waiting on: [item-1] requested by Codex: " + IMAGE_TEXT in out
    assert QUALIFIED not in out and AWAITS not in out
    assert "mark it ready (`gh pr ready 77 --repo OWNER/REPO`) or rerun agent-loop" in out
    assert f"confirm the live head, and run `gh pr merge 77 --repo OWNER/REPO --merge --match-head-commit {HEAD}`" in out
    assert published == [HEAD] and holds == [False]
    assert [k["draft"] for k in hold_kwargs] == [True] and hold_kwargs[0]["merging"] is False
    assert [k["keep_draft"] for k in publish_kwargs] == [True]
    [body] = _human_check_comments(runner)
    assert HUMAN_CHECKS_DRAFT_SENTENCE in body and "rerun agent-loop" in body
    assert _writes(runner) == [] and _draft_reads(runner) == []


def test_manual_qualification_without_checks_publishes_ready_path(tmp_path, capsys, monkeypatch):
    """Row manual-no-effective-check-readies: no check means keep_draft=False and an undrafted hold."""
    hold_kwargs, publish_kwargs = [], []
    _managed_manual(monkeypatch, tmp_path, hold_kwargs=hold_kwargs, publish_kwargs=publish_kwargs)
    assert _legacy_line() in capsys.readouterr().out
    assert [k["draft"] for k in hold_kwargs] == [False]
    assert [k["keep_draft"] for k in publish_kwargs] == [False]


def test_manual_qualification_adopted_pr_never_keeps_draft(tmp_path, capsys, monkeypatch):
    """Row adopted-unchanged: an adopted contract passes keep_draft=False even with an effective check."""
    hold_kwargs, publish_kwargs = [], []
    runner, published, holds = _managed_manual(
        monkeypatch, tmp_path, evidence=[IMAGE_TEXT], adopted=True,
        hold_kwargs=hold_kwargs, publish_kwargs=publish_kwargs,
    )
    out = capsys.readouterr().out
    assert f"PR #77 {AWAITS}" in out and KEPT not in out
    assert [k["draft"] for k in hold_kwargs] == [False]
    assert [k["keep_draft"] for k in publish_kwargs] == [False]
    [body] = _human_check_comments(runner)
    assert "is still a draft" not in body
    assert _writes(runner) == []


def test_auto_merge_hold_with_effective_check_is_unchanged(tmp_path, capsys, monkeypatch):
    """Row auto-merge-hold-unchanged: hold(merging=True) stops before publication or merge."""
    hold_kwargs, publish_kwargs = [], []
    runner, published, holds = _managed_manual(
        monkeypatch, tmp_path, evidence=[IMAGE_TEXT], auto_merge=True,
        hold_kwargs=hold_kwargs, publish_kwargs=publish_kwargs,
    )
    out = capsys.readouterr().out
    assert "PR #77 approved but not merged: 1 human check(s) requested" in out
    assert holds == [True] and published == [] and publish_kwargs == []
    assert [k["draft"] for k in hold_kwargs] == [False]
    [body] = _human_check_comments(runner)
    assert "is still a draft" not in body
    assert _writes(runner) == []


def test_seeded_same_head_rerun_posts_draft_worded_comment(tmp_path, capsys, monkeypatch):
    """Row seeded-rerun-posts-draft-comment: an earlier non-draft record does not suppress the draft wording."""
    from coding_review_agent_loop.human_evidence_mode import HUMAN_CHECKS_DRAFT_SENTENCE

    runner = _runner(is_draft=False, evidence=[IMAGE_TEXT])
    # First run: an ordinary (non-managed) approved stop posts the non-draft comment at HEAD.
    assert run_pr_loop(runner, pr_number=77, config=_config(tmp_path, auto_merge=False, max_rounds=1)) == 0
    [earlier] = _human_check_comments(runner)
    assert HUMAN_CHECKS_DRAFT_SENTENCE not in earlier
    runner.codex_outputs.append(_evidence_review(evidence=[IMAGE_TEXT]))
    capsys.readouterr()

    hold_kwargs, publish_kwargs = [], []
    _managed_manual(monkeypatch, tmp_path, runner=runner, hold_kwargs=hold_kwargs, publish_kwargs=publish_kwargs)
    assert f"PR #77 {KEPT}" in capsys.readouterr().out
    assert [k["keep_draft"] for k in publish_kwargs] == [True]
    comments = _human_check_comments(runner)
    assert len(comments) == 2 and comments[0] == earlier
    assert HUMAN_CHECKS_DRAFT_SENTENCE in comments[1]


def test_manual_qualification_waived_check_summary_unchanged(tmp_path, capsys, monkeypatch):
    """Row manual-waived-check."""
    import coding_review_agent_loop.evidence_waiver as evidence_waiver

    monkeypatch.setattr(evidence_waiver, "is_waived_check", lambda check, head: True)
    monkeypatch.setattr(evidence_waiver, "is_waived_item", lambda item: True)
    runner, published, _holds = _managed_manual(monkeypatch, tmp_path, evidence=[IMAGE_TEXT])
    out = capsys.readouterr().out
    assert _legacy_line() in out
    assert "awaits human action" not in out
    assert "Waiting on:" not in out
    assert published == [HEAD]
    assert _writes(runner) == []


# --- stop point 4: non-auto-merge --watch-pending-ci passed stop (#2245) ----------------

WATCH_LEGACY = "PR #77 is merge-ready after CI watch completed."


def test_ci_watch_passed_summary_variants():
    assert ci_watch_passed_summary(77, draft_notice="") == WATCH_LEGACY
    assert ci_watch_passed_summary(77, draft_notice="", details=" X.") == WATCH_LEGACY + " X."
    draft = ci_watch_passed_summary(
        77, draft_notice=draft_awaiting_human_notice(77, is_draft=True), details=" X."
    )
    assert draft.startswith("PR #77 CI watch completed with passing checks. PR #77 " + DRAFT)
    assert draft.endswith(" X.") and "merge-ready" not in draft
    unknown_notice = draft_awaiting_human_notice(77, is_draft=None)
    unknown = ci_watch_passed_summary(77, draft_notice=unknown_notice, details=" X.")
    assert unknown == f"{WATCH_LEGACY} X. {unknown_notice}"


def _watch_passed(monkeypatch, tmp_path, runner, *, auto_merge=False):
    from coding_review_agent_loop import pr_loop
    from coding_review_agent_loop.ci_health import PullRequestCheck, PullRequestChecks
    from coding_review_agent_loop.github import CiWatchOutcome

    def board(status):
        check = PullRequestCheck(name="tests", kind="check_run", status=status)
        done = status == "success"
        return PullRequestChecks(
            state="passing" if done else "pending", required_checks=("tests",),
            passing=(check,) if done else (), pending=() if done else (check,), failing=(),
            missing_required=(), branch_protection_status="configured",
            check_query_status="ok", listing_complete=True,
        )

    merged = []
    outcome = CiWatchOutcome(status="passed", pr_checks=board("success"), head_sha=HEAD, attempts_used=1)
    monkeypatch.setattr(pr_loop, "get_pr_checks", lambda *_a, **_k: board("in_progress"))
    monkeypatch.setattr(pr_loop, "watch_pr_checks", lambda *_a, **_k: outcome)
    monkeypatch.setattr(pr_loop, "_merge_with_exact_head_proof", lambda *a, **k: merged.append(k))
    config = _config(tmp_path, watch_pending_ci=True, auto_merge=auto_merge, max_rounds=1)
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    return merged


def test_watch_passed_nondraft_keeps_legacy_line(tmp_path, capsys, monkeypatch):
    """Row watch-pass-nondraft."""
    runner = _runner(is_draft=False)
    assert _watch_passed(monkeypatch, tmp_path, runner) == []
    out = capsys.readouterr().out
    assert WATCH_LEGACY in out
    assert DRAFT not in out and CAVEAT not in out
    assert len(_draft_reads(runner)) == 1 and _writes(runner) == []


def test_watch_passed_draft_is_not_reported_merge_ready(tmp_path, capsys, monkeypatch):
    """Row watch-pass-draft."""
    runner = _runner(is_draft=True)
    assert _watch_passed(monkeypatch, tmp_path, runner) == []
    out = capsys.readouterr().out
    assert "merge-ready" not in out
    assert f"PR #77 CI watch completed with passing checks. PR #77 {DRAFT}" in out
    assert len(_draft_reads(runner)) == 1 and _writes(runner) == []


def test_watch_passed_draft_names_known_image_approval(tmp_path, capsys, monkeypatch):
    """Row watch-pass-draft (known pending human-only item, advisory mode)."""
    runner = _runner(is_draft=True, evidence=[IMAGE_TEXT])
    assert _watch_passed(monkeypatch, tmp_path, runner) == []
    out = capsys.readouterr().out
    assert DRAFT in out and "merge-ready" not in out
    assert "Waiting on: [item-1] requested by Codex: " + IMAGE_TEXT in out
    assert _writes(runner) == []


@pytest.mark.parametrize("variant", ["failed-read", "malformed"])
def test_watch_passed_unreadable_draft_state_appends_caveat(tmp_path, capsys, monkeypatch, variant):
    """Row watch-pass-draft-unknown."""
    if variant == "failed-read":
        runner = _UnreadableDraftRunner(codex_outputs=[_evidence_review()])
    else:
        runner = _runner(is_draft=None)
        runner.pr_payload["isDraft"] = "maybe"
    assert _watch_passed(monkeypatch, tmp_path, runner) == []
    out = capsys.readouterr().out
    assert WATCH_LEGACY in out and CAVEAT in out
    assert out.index(WATCH_LEGACY) < out.index(CAVEAT)
    assert _writes(runner) == []


def test_watch_passed_auto_merge_has_no_draft_read(tmp_path, capsys, monkeypatch):
    """Row watch-pass-auto-merge."""
    runner = _runner(is_draft=True)
    merged = _watch_passed(monkeypatch, tmp_path, runner, auto_merge=True)
    out = capsys.readouterr().out
    assert len(merged) == 1
    assert "PR #77 merged after CI watch completed." in out
    assert DRAFT not in out
    assert _draft_reads(runner) == []
