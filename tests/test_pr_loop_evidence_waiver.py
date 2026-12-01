"""PR-loop operator evidence waivers (#2217): integration through ``run_pr_loop``."""

from __future__ import annotations

import json

import pytest

from coding_review_agent_loop import evidence_waiver
from coding_review_agent_loop.cli import run_pr_loop
from coding_review_agent_loop.errors import HumanDecisionRequiredError
from coding_review_agent_loop.github import TrustedHumanActor, get_pr_review_context
from coding_review_agent_loop.round_state import _extract_round_metadata_records

from agent_loop_helpers import FakeRunner, make_config
from test_pr_loop_evidence_stall import _coder, _plan_context, _review, _tagged

START_HEAD = "6367c48dd193d56ea7b0baad25b19455e529f5ee"
TRUSTED = (TrustedHumanActor("maintainer", 101),)
REASON = "The route, Node and Playwright tests exist and passed; the capture tool cannot cite them."
CODE_FINDING = "Fix the unchecked None return at src/coding_review_agent_loop/x.py:10"
WAIVER_CONTEXT = "Operator evidence waivers at this exact head"


def _config(tmp_path, **overrides):
    overrides.setdefault("max_rounds", 8)
    return make_config(tmp_path, coder="claude", reviewer="codex",
                       human_reviewer_trusted_actors=TRUSTED, **overrides)


def _post_waiver(runner, rows=("row-a",), *, head=START_HEAD, ack=None, prose="", reason=REASON,
                 login="maintainer", user_id=101):
    """Append a signed waiver comment whose locator matches the fake REST read."""
    payload = {"schema_version": 1, "pr_number": 77, "head": head, "row_ids": list(rows), "reason": reason}
    if ack is not None:
        payload["acknowledged_failing_row_ids"] = list(ack)
    comments = runner.pr_payload.setdefault("comments", [])
    index = len(comments) + 1
    body = (prose + "\n\n" if prose else "") + "```evidence-waiver\n" + json.dumps(payload) + "\n```\n\n-- Human Reviewer"
    comments.append({
        "author": {"login": login},
        "_rest_author_id": user_id,
        "createdAt": f"2026-01-01T00:00:{index:02d}Z",
        "url": f"https://github.com/OWNER/REPO/issues/77#issuecomment-{10_000 + index}",
        "body": body,
    })
    return body


def _prompts(runner, name):
    prefix = ["codex", "exec"] if name == "codex" else [name]
    return ["\n".join(cmd) for cmd, _cwd in runner.commands if cmd[: len(prefix)] == prefix]


def _bodies(runner):
    return [comment["body"] for comment in runner.pr_payload.get("comments", [])]


def _records(runner, config):
    return _extract_round_metadata_records(
        get_pr_review_context(runner, config=config, pr_number=77).comments, flow="pr"
    )


def _waiver_audits(runner):
    return [body for body in _bodies(runner) if body.startswith("## Operator evidence waivers (round")]


# --- trusted waiver at the current head ----------------------------------------


def _with_classification(review: str, requirement_id: str) -> str:
    """A review that classifies the one signed source as a code requirement."""
    payload_text, footer = review.split("\n<!-- AGENT_STATE", 1)
    payload = json.loads(payload_text)
    payload["requirement_evidence"] = [{
        "requirement_id": requirement_id, "role": "code", "request": "",
        "answered_item_ids": [], "leftover_instructions": "",
    }]
    return json.dumps(payload) + "\n<!-- HUMAN_REQUIREMENTS_RESOLVED -->\n<!-- AGENT_STATE" + footer


def _projected_requirement_id(runner, config):
    from coding_review_agent_loop.response_validation import _build_requirements_context

    context = get_pr_review_context(runner, config=config, pr_number=77)
    [requirement] = _build_requirements_context(target_issue_context=None, pr_context=context).effective_requirements
    return requirement.requirement_id


def test_a_trusted_waiver_clears_only_the_evidence_blocker_and_the_pr_finishes(tmp_path, capsys):
    """`trusted-current`, `visibility`: the code finding still goes to the coder."""
    prose = ""
    plan = _plan_context("row-a", "row-b")
    runner = FakeRunner(
        claude_outputs=[_coder(1, 2)],
        codex_outputs=[
            _review([_tagged(), CODE_FINDING]),
            _review(resolved=["item-2"], carried=["item-1"]),
        ],
        advance_pr_head_on_coder_followup=False,
    )
    _post_waiver(runner, ack=["row-a"], prose=prose)
    config = _config(tmp_path)
    assert run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=plan) == 0
    coder_prompts = _prompts(runner, "claude")
    assert len(coder_prompts) == 1  # only the code finding was coder work
    assert WAIVER_CONTEXT in coder_prompts[0] and "need no further evidence work" in coder_prompts[0]
    codex_prompts = _prompts(runner, "codex")
    assert all(WAIVER_CONTEXT in prompt for prompt in codex_prompts)
    assert "do not block on" in codex_prompts[-1]
    # The waiver block itself never surfaces as a signed requirement.
    assert all('"row_ids"' not in prompt for prompt in coder_prompts + codex_prompts)
    # Round audit, then the merge-ready record, each naming row, login, head and reason.
    [audit] = _waiver_audits(runner)
    final = [body for body in _bodies(runner) if body.startswith("## Operator evidence waivers at the merge")]
    assert len(final) == 1
    for body in (audit, final[0], capsys.readouterr().out):
        assert f"`row-a`: {evidence_waiver.WAIVED_DISPLAY_STATUS} by `maintainer` at `{START_HEAD}`" in body
        assert "The route, Node and Playwright tests exist" in body
        assert ": verified" not in body
    # The ledger item was never mutated or tombstoned by the waiver.
    item = next(i for r in _records(runner, config) for i in r.metadata.prior_items if i.item_id == "item-1")
    assert item.status == "blocking" and item.evidence_row_ids == ("row-a",)


def test_requirement_consumers_see_identical_ids_under_the_selective_policy(tmp_path, monkeypatch):
    """`trusted-current` (mixed prose and waiver): every consumer agrees; no final-sweep loop.

    Stripping is by body shape, so the round-start set, the live collector and
    the selective-policy qualification read all carry the prose remainder's ID.
    """
    import coding_review_agent_loop.pr_loop as pr_loop_module

    runner = FakeRunner(claude_outputs=[], codex_outputs=[], advance_pr_head_on_coder_followup=False)
    _post_waiver(runner, ack=["row-a"], prose="Keep the public API unchanged.")
    config = _config(tmp_path, pr_review_policy="selective-intermediate")
    requirement_id = _projected_requirement_id(runner, config)
    runner.codex_outputs.append(_with_classification(_review(), requirement_id))
    seen = []
    real_snapshot = pr_loop_module._fresh_pr_qualification_snapshot

    def snapshot(*args, **kwargs):
        result = real_snapshot(*args, **kwargs)
        seen.append(tuple(result[1]))
        return result

    monkeypatch.setattr(pr_loop_module, "_fresh_pr_qualification_snapshot", snapshot)
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    assert seen and set(seen) == {(requirement_id,)}
    [prompt] = _prompts(runner, "codex")  # no repeated final sweep
    assert requirement_id in prompt and "Keep the public API unchanged." in prompt
    assert '"row_ids"' not in prompt


# --- head lapse ----------------------------------------------------------------


def test_a_new_commit_lapses_the_waiver_and_the_row_blocks_again(tmp_path):
    """`head-lapse`: lapsed and rejected waivers are tool-owned context only."""
    plan = _plan_context("row-a", "row-b")
    runner = FakeRunner(
        claude_outputs=[_coder(1, 2), _coder(1)],
        codex_outputs=[
            _review([_tagged(), CODE_FINDING]),
            _review(resolved=["item-2"], carried=["item-1"]),
            _review(resolved=["item-1"]),
        ],
    )
    _post_waiver(runner, ack=["row-a"])  # applies at the start head
    _post_waiver(runner, rows=("row-b",))  # rejected: row-b is unclassified and unacknowledged
    config = _config(tmp_path)
    assert run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=plan) == 0
    coder_prompts = _prompts(runner, "claude")
    # Round 1 sent only the code finding; after the push the waived row blocks again.
    assert len(coder_prompts) == 2
    assert WAIVER_CONTEXT in coder_prompts[0]
    assert WAIVER_CONTEXT not in coder_prompts[1]
    assert "Capture an admissible passing test observation" in coder_prompts[1]
    for prompt in coder_prompts + _prompts(runner, "codex"):
        assert '"row_ids"' not in prompt  # neither waiver surfaces as a signed requirement
    first, later = _waiver_audits(runner)[0], _waiver_audits(runner)[-1]
    assert f"`row-a`: accepted by operator (waived) by `maintainer` at `{START_HEAD}`" in first
    assert "rejected:" in first and "row-b (unclassified (acknowledgement required))" in first
    # At the pushed head nothing carries: both comments are lapsed context only.
    assert START_HEAD not in later.splitlines()[2]
    assert later.count("- lapsed:") == 2 and "no waiver applies at this head" in later
    assert "accepted by operator (waived) by" not in later


# --- resume ----------------------------------------------------------------------


@pytest.mark.parametrize("keep_comment", [True, False], ids=["comment-kept", "comment-deleted"])
def test_resume_re_derives_the_waiver_from_the_live_comment_only(tmp_path, keep_comment):
    """`resume-reconstruct`: nothing local is consulted; a deleted comment no longer applies."""
    plan = _plan_context("row-a", "row-b")
    runner = FakeRunner(
        claude_outputs=[_coder(1, 2)],
        codex_outputs=[_review([_tagged(), CODE_FINDING])],
        advance_pr_head_on_coder_followup=False,
    )
    _post_waiver(runner, ack=["row-a"])
    config = _config(tmp_path)
    with pytest.raises(Exception, match="scripted agent output exhausted"):
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=plan)
    assert evidence_waiver.active_projection() is evidence_waiver.EMPTY_PROJECTION
    if not keep_comment:
        runner.pr_payload["comments"] = [
            c for c in runner.pr_payload["comments"] if "```evidence-waiver" not in c["body"]
            or not c["body"].rstrip().endswith("-- Human Reviewer")
        ]
    runner.codex_outputs.append(_review(resolved=["item-2"], carried=["item-1"]))
    if not keep_comment:
        runner.codex_outputs.append(_review(resolved=["item-1"]))
        runner.claude_outputs.append(_coder(1))
    reviews_before = len(_prompts(runner, "codex"))
    assert run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=plan) == 0
    resumed = _prompts(runner, "codex")[reviews_before:]
    assert resumed and all((WAIVER_CONTEXT in prompt) is keep_comment for prompt in resumed)
    # Kept: the waived row needs no coder turn.  Deleted: the row blocks again.
    assert len(_prompts(runner, "claude")) == (1 if keep_comment else 2)


@pytest.mark.parametrize("stall_rounds", [0, 2], ids=["stall-disabled", "stall-enabled"])
def test_a_no_progress_stopped_pr_resumes_past_the_round_start_gate_after_a_waiver(
    tmp_path, monkeypatch, stall_rounds
):
    """`resume-after-stop`: admitted before the gate; history is never rewritten."""
    from test_pr_loop_evidence_stall import _config as stall_config
    from test_pr_loop_evidence_stall import _resumed_after_three_unchanged_tagged_rounds

    runner = _resumed_after_three_unchanged_tagged_rounds(
        tmp_path, monkeypatch, None, pr_evidence_stall_rounds=0,
    )
    plan = _plan_context("row-a", "row-b")
    # Without a waiver the rerun stops at round start, before any review.
    with pytest.raises(HumanDecisionRequiredError, match="no progress across"):
        run_pr_loop(runner, pr_number=77, config=stall_config(tmp_path, pr_evidence_stall_rounds=0),
                    approved_plan_context=plan)
    config = _config(tmp_path, pr_evidence_stall_rounds=stall_rounds)
    history = [r.metadata for r in _records(runner, config)]
    head = runner.pr_payload["headRefOid"]
    _post_waiver(runner, head=head, ack=["row-a"])
    runner.codex_outputs.append(_review(carried=["item-1"]))
    reviews_before = len(_prompts(runner, "codex"))
    assert run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=plan) == 0
    assert len(_prompts(runner, "codex")) == reviews_before + 1  # reviewed, then finalized
    assert WAIVER_CONTEXT in _prompts(runner, "codex")[-1]
    after = [r.metadata for r in _records(runner, config)]
    assert after[: len(history)] == history  # historical observations are read as-is


def test_a_frozen_converted_row_is_released_as_operator_waived_and_finalizes(tmp_path, monkeypatch):
    """`resume-after-stop` (frozen): the distinct release reason, never evidence-cleared."""
    from test_pr_loop_evidence_conversion import _config as conversion_config
    from test_pr_loop_evidence_conversion import _frozen_after_auto_conversion
    from test_pr_loop_evidence_conversion import _plan_context as conversion_plan
    from test_pr_loop_evidence_conversion import _records as conversion_records

    context = conversion_plan("row-a", "row-b")
    config = conversion_config(tmp_path, human_reviewer_trusted_actors=TRUSTED)
    runner, config = _frozen_after_auto_conversion(tmp_path, monkeypatch, context, config=config)
    frozen_head = runner.pr_payload["headRefOid"]
    _post_waiver(runner, head=frozen_head)  # row-a is capture-limited: no acknowledgement needed
    commands_before = len(runner.commands)
    assert run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=context) == 0
    new_commands = runner.commands[commands_before:]
    assert not any(cmd[:1] == ["claude"] for cmd, _cwd in new_commands)
    assert not any(cmd[:2] == ["codex", "exec"] for cmd, _cwd in new_commands)
    [release] = [r for r in conversion_records(runner) if r.metadata.phase == "evidence-release"]
    assert release.metadata.evidence_release.reason == "operator-waived"
    assert "a trusted operator waived the remaining evidence rows at this exact head" in release.body
    assert "verified (operator-signed" not in release.body


def test_a_partial_waiver_keeps_a_frozen_pr_frozen_and_lists_the_waived_row(tmp_path, monkeypatch):
    """`resume-after-stop` (partial): the freeze diagnostic still stops on the unwaived row."""
    from test_pr_loop_evidence_conversion import _plan_context as conversion_plan
    from test_pr_loop_evidence_conversion import _records as conversion_records
    from test_pr_loop_evidence_conversion import _two_rows_frozen

    context = conversion_plan("row-a", "row-b")
    runner, _config_unused = _two_rows_frozen(tmp_path, monkeypatch, context)
    runner.pr_payload["comments"].pop()  # drop the helper's signed answer: no new signed input
    frozen_head = runner.pr_payload["headRefOid"]
    _post_waiver(runner, head=frozen_head)
    config = _config(tmp_path)
    with pytest.raises(HumanDecisionRequiredError) as stopped:
        run_pr_loop(runner, pr_number=77, config=config, approved_plan_context=context)
    message = str(stopped.value)
    assert f"frozen at head {frozen_head}" in message
    assert "`row-a`: accepted by operator (waived) by `maintainer`" in message
    assert not [r for r in conversion_records(runner) if r.metadata.phase == "evidence-release"]
