"""One same-turn question for an approval that lacks the signed-requirements marker (#2281)."""
import dataclasses
from types import SimpleNamespace

import pytest

import coding_review_agent_loop.child_plan_binding as child_plan_binding
import coding_review_agent_loop.discuss_loop as discuss_loop
import coding_review_agent_loop.execution_policy as execution_policy
import coding_review_agent_loop.issue_loop as issue_loop
import coding_review_agent_loop.plan_execution as plan_execution
import coding_review_agent_loop.plan_first_loop as plan_first_loop
import coding_review_agent_loop.pr_loop as pr_loop
import coding_review_agent_loop.pr_loop_support as pr_loop_support
from agent_loop_helpers import FakeRunner, make_config, patch_attr_in, structured_coder_followup
from coding_review_agent_loop.cli import AgentLoopError, run_issue_loop, run_pr_loop
from coding_review_agent_loop.errors import AgentInvocationError, HumanDecisionRequiredError
from coding_review_agent_loop.github import _parse_pr_human_requirements
from coding_review_agent_loop.pr_loop_decisions import missing_acknowledgement_reviewers
from coding_review_agent_loop.qualification_checkpoint import QualificationCheckpoint
from coding_review_agent_loop.protocol import UnresolvedReviewItem, human_requirements_resolved
from coding_review_agent_loop.requirement_evidence import acknowledgement_scope, run_review_with_acknowledgement
from coding_review_agent_loop.response_reask import (
    MISSING_ACKNOWLEDGEMENT_HEADER,
    REASK_PROMPT_HEADER,
    build_missing_acknowledgement_prompt,
)
from coding_review_agent_loop.round_metadata import PostedRoundMetadata, PostedRoundRecord, _attach_round_metadata
from coding_review_agent_loop.unresolved_items import HUMAN_REQUIREMENTS_ACK_ITEM_ID
from issue_loop_test_helpers import _plan_round_records, _repaired_acknowledgement_fixtures
from pr_loop_test_helpers import (
    _EVIDENCE_TEXT,
    _association,
    _classified_review,
    _evidence_review,
    _pr_records,
    _signed,
)

_ASK_LOG = "asking it once more before its review is published"
_CONTINUATION = "Continue the PR review with semantic signed-source classification"
_GEMINI = "Google Gemini"


def _signed_runner(*bodies):
    runner = FakeRunner()
    for index, body in enumerate(bodies or ("Fix the retry bound.",), start=1):
        runner.pr_payload["comments"].append(_signed(body, index))
    return runner, [r.requirement_id for r in _parse_pr_human_requirements(runner.pr_payload)]


def _code_review(rids, **kwargs):
    return _classified_review([_association(rid, "code") for rid in rids], **kwargs)


def _prompts(runner, agent="codex"):
    return [cmd[-1] for cmd, _cwd in runner.commands if cmd[:1] == [agent]]


def _questions(runner, agent="codex"):
    return [p for p in _prompts(runner, agent) if MISSING_ACKNOWLEDGEMENT_HEADER in p]


def _reviews(runner, agent="Codex"):
    return [r for r in _pr_records(runner) if r.metadata.role == "reviewer" and r.metadata.agent == agent]


def _ack_boundaries(runner):
    return [r for r in _pr_records(runner) if r.metadata.phase == "acknowledgement-repair-failed"]


def _ack_recorded(runner):
    return any(item.item_id == HUMAN_REQUIREMENTS_ACK_ITEM_ID
               for r in _pr_records(runner) for item in (*r.metadata.prior_items, *r.metadata.new_items))


# --- PR loop ------------------------------------------------------------------


@pytest.mark.parametrize("parallel", [False, True], ids=["sequential", "parallel"])
def test_marker_supplied_on_the_second_ask_completes_the_round(tmp_path, parallel, capsys):
    runner, rids = _signed_runner()
    runner.codex_outputs = [_code_review(rids, summary="Forgot it."), _code_review(rids, hr=True, summary="With it.")]
    runner.gemini_outputs = [_code_review(rids, hr=True, reviewer=_GEMINI)]
    config = make_config(tmp_path, reviewer=("codex", "gemini"), review_parallel=parallel, max_rounds=3, quiet=False)

    assert run_pr_loop(runner, pr_number=77, config=config) == 0

    assert not runner.codex_outputs and not runner.gemini_outputs
    assert len(_questions(runner)) == 1 and not _questions(runner, "gemini")
    assert not _prompts(runner, "claude")
    assert {r.metadata.round_number for r in _reviews(runner)} == {1}
    assert all(human_requirements_resolved(r.body) and "With it." in r.body for r in _reviews(runner))
    assert not any("Forgot it." in c["body"] for c in runner.pr_payload["comments"])
    assert not _ack_recorded(runner)
    assert f"Codex approved without HUMAN_REQUIREMENTS_RESOLVED; {_ASK_LOG}" in capsys.readouterr().err


@pytest.mark.parametrize("parallel", [False, True], ids=["sequential", "parallel"])
def test_marker_missing_twice_records_todays_item(tmp_path, parallel):
    runner, rids = _signed_runner()
    runner.codex_outputs = [_code_review(rids)] * 3
    runner.gemini_outputs = [_code_review(rids, hr=True, reviewer=_GEMINI)]
    config = make_config(tmp_path, reviewer=("codex", "gemini"), review_parallel=parallel, max_rounds=1)

    with pytest.raises(AgentLoopError, match="blocking issues after round 1"):
        run_pr_loop(runner, pr_number=77, config=config)

    assert len(runner.codex_outputs) == 1  # no third question
    assert len(_questions(runner)) == 1
    assert _reviews(runner) and not any(human_requirements_resolved(r.body) for r in _reviews(runner))
    (boundary,) = _ack_boundaries(runner)
    (item,) = boundary.metadata.prior_items
    assert item.item_id == HUMAN_REQUIREMENTS_ACK_ITEM_ID
    assert item.text.startswith("Reviewer(s) Codex approved without")


def test_blocking_second_answer_is_a_normal_blocking_review(tmp_path):
    runner, rids = _signed_runner()
    runner.codex_outputs = [
        _code_review(rids, summary="Hasty approval."),
        _code_review(rids, state="blocking", blocking=["The retry bound is still unbounded."]),
        _code_review(rids, hr=True, dispositions=[{"item_id": "item-1", "disposition": "resolved"}]),
    ]
    runner.claude_outputs = [structured_coder_followup(
        addressed_items=["item-1"], human_requirement_ids=rids, human_requirement_dispositions=[
            {"requirement_id": rids[0], "disposition": "addressed", "evidence": "Bounded the retries."}])]

    assert run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, max_rounds=2)) == 0

    (coder_prompt,) = _prompts(runner, "claude")
    assert "The retry bound is still unbounded." in coder_prompt
    minted = [item for r in _reviews(runner) for item in r.metadata.new_items]
    assert {item.text for item in minted} == {"The retry bound is still unbounded."}
    assert not _ack_recorded(runner)
    assert not any("Hasty approval." in c["body"] for c in runner.pr_payload["comments"])


@pytest.mark.parametrize("parallel", [False, True], ids=["sequential", "parallel"])
def test_failed_second_invocation_keeps_the_first_review(tmp_path, parallel, capsys):
    runner, rids = _signed_runner()
    runner.codex_outputs = [_code_review(rids, summary="First review."), ("ERROR: insufficient credits", 1)]
    runner.gemini_outputs = [_code_review(rids, hr=True, reviewer=_GEMINI)]
    config = make_config(tmp_path, reviewer=("codex", "gemini"), review_parallel=parallel, max_rounds=1,
                         agent_max_retries=0, agent_retry_backoff_seconds=0, quiet=False)

    with pytest.raises(AgentLoopError, match="blocking issues after round 1"):
        run_pr_loop(runner, pr_number=77, config=config)

    assert not runner.codex_outputs
    assert all("First review." in r.body for r in _reviews(runner)) and _reviews(runner)
    assert len(_ack_boundaries(runner)) == 1
    err = capsys.readouterr().err
    assert "Codex: the acknowledgement question failed" in err
    assert "became unavailable" not in err


@pytest.mark.parametrize("case", ["no-requirements", "human-only", "superseded", "evidence-only"])
def test_no_in_scope_requirement_means_no_question(tmp_path, case):
    if case == "evidence-only":
        from test_pr_loop_human_requirements import _evidence_only_cited_round
        runner, config, _rid, entry, vote = _evidence_only_cited_round(tmp_path, "full")
        runner.codex_outputs = [_classified_review([entry], dispositions=[vote])]
        before = len(_prompts(runner))
        assert run_pr_loop(runner, pr_number=77, config=config) == 0
        assert len(_prompts(runner)) == before + 1
    else:
        config = make_config(tmp_path, max_rounds=1)
        if case == "no-requirements":
            runner = FakeRunner(codex_outputs=[_evidence_review()])
            assert run_pr_loop(runner, pr_number=77, config=config) == 0
        else:
            bodies = ["A human must accept the policy at this exact head."]
            if case == "superseded":
                bodies.insert(0, "Approved for head 13fd8b50.")
            runner, rids = _signed_runner(*bodies)
            entries = [_association(rid, "superseded") for rid in rids[:-1]]
            entries.append(_association(rids[-1], "human-only", request=_EVIDENCE_TEXT))
            runner.codex_outputs = [_classified_review(entries, evidence=[_EVIDENCE_TEXT])]
            with pytest.raises(HumanDecisionRequiredError):
                run_pr_loop(runner, pr_number=77, config=config)
        assert len(_prompts(runner)) == 1
    assert not runner.codex_outputs
    assert not _questions(runner)
    assert not _ack_recorded(runner)


def test_freeze_with_a_code_source_asks_once(tmp_path):
    runner, (human, code) = _signed_runner("A human must accept the policy.", "Fix the retry bound.")
    entries = [_association(human, "human-only", request=_EVIDENCE_TEXT), _association(code, "code")]
    runner.codex_outputs = [_classified_review(entries, evidence=[_EVIDENCE_TEXT]),
                            _classified_review(entries, evidence=[_EVIDENCE_TEXT], hr=True)]
    with pytest.raises(HumanDecisionRequiredError):  # the human-only evidence stays the final barrier
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, max_rounds=1))
    (question,) = _questions(runner)
    assert "must classify every surfaced signed requirement" in question
    assert not runner.codex_outputs and not _ack_recorded(runner)


def test_advisory_scope_is_the_whole_signed_set(tmp_path):
    runner, (rid,) = _signed_runner("A human must accept the policy at this exact head.")
    review = _classified_review([_association(rid, "human-only", request=_EVIDENCE_TEXT)], evidence=[_EVIDENCE_TEXT])
    runner.codex_outputs = [review, review]
    config = make_config(tmp_path, pr_human_evidence="advisory", max_rounds=1)
    with pytest.raises(AgentLoopError, match="blocking issues after round 1"):
        run_pr_loop(runner, pr_number=77, config=config)
    (question,) = _questions(runner)
    assert "must classify every surfaced signed requirement" not in question
    assert len(_prompts(runner)) == 2 and _ack_recorded(runner)


def test_unmarked_continuation_answer_is_asked_before_publication(tmp_path):
    runner, (first, second) = _signed_runner("Fix the retry bound.", "Keep the audit log.")
    partial = _classified_review([_association(first, "code")], hr=True)
    runner.codex_outputs = [partial, _code_review([first, second], summary="Unmarked continuation."),
                            _code_review([first, second], hr=True, summary="Marked continuation.")]

    assert run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, max_rounds=2)) == 0

    prompts = _prompts(runner)
    assert len(prompts) == 3
    assert [_CONTINUATION in p for p in prompts] == [False, True, True]
    assert [MISSING_ACKNOWLEDGEMENT_HEADER in p for p in prompts] == [False, False, True]
    final = _reviews(runner)[-1]
    assert "Marked continuation." in final.body and final.metadata.round_number == 1
    assert {e["requirement_id"] for e in final.metadata.requirement_evidence} == {first, second}
    assert not any("Unmarked continuation." in c["body"] for c in runner.pr_payload["comments"])
    assert not _prompts(runner, "claude") and not _ack_recorded(runner)


@pytest.mark.parametrize("complete", [True, False], ids=["classified", "incomplete"])
def test_spent_question_is_not_repeated_for_the_continuation(tmp_path, complete):
    runner, (first, second) = _signed_runner("Fix the retry bound.", "Keep the audit log.")
    partial = _classified_review([_association(first, "code")])
    runner.codex_outputs = [partial, partial, _code_review([first, second]) if complete else partial, partial]
    # Classification checks still run on the continuation's answer.
    expected = (AgentLoopError, "blocking issues after round 1") if complete else (
        HumanDecisionRequiredError, "classification remained absent")
    with pytest.raises(expected[0], match=expected[1]):
        run_pr_loop(runner, pr_number=77, config=make_config(tmp_path, max_rounds=1))
    prompts = _prompts(runner)
    assert len(prompts) == 3 and len(_questions(runner)) == 1
    assert _CONTINUATION in prompts[2] and MISSING_ACKNOWLEDGEMENT_HEADER not in prompts[2]
    assert len(_ack_boundaries(runner)) == int(complete)


# --- next-round log -----------------------------------------------------------


def _ack_followup(rids):
    return structured_coder_followup(human_requirement_ids=rids, human_requirement_dispositions=[
        {"requirement_id": rid, "disposition": "addressed", "evidence": "Bounded the retries."} for rid in rids])


def _again_lines(err):
    return [line for line in err.splitlines() if "must be asked again" in line]


def test_next_round_log_names_only_the_unacknowledged_reviewer(tmp_path, capsys):
    runner, rids = _signed_runner()
    runner.codex_outputs = [_code_review(rids)] * 2 + [_code_review(rids, hr=True)]
    runner.gemini_outputs = [_code_review(rids, hr=True, reviewer=_GEMINI)] * 2
    runner.claude_outputs = [_ack_followup(rids)]
    config = make_config(tmp_path, reviewer=("codex", "gemini"), max_rounds=2, quiet=False)

    assert run_pr_loop(runner, pr_number=77, config=config) == 0

    (line,) = _again_lines(capsys.readouterr().err)
    assert line.endswith("Round 2: Codex must be asked again; approved round 1 without HUMAN_REQUIREMENTS_RESOLVED")


def test_checkpoint_fallback_reason_names_the_unacknowledged_reviewer(tmp_path, monkeypatch):
    """A ready CI checkpoint whose board lacks the unmarked approval says which one is missing."""
    runner, rids = _signed_runner()
    config = make_config(tmp_path, reviewer=("codex", "gemini"), max_rounds=1)
    head, digest = runner.pr_payload["headRefOid"], pr_loop_support._qualification_digest
    ci_item = UnresolvedReviewItem(
        item_id="item-1", reviewer="GitHub PR checks", source_round=1, text="CI failed on the previous head.",
        status="blocking", source_status="blocking", authority="machine", obligation_kind="github-pr-checks",
        lifecycle="qualification_ready", failed_head_sha="old-head", candidate_head_sha=head,
        obligation_identity="github-pr-checks:item-1")
    invocations = {name: (pr_loop.resolve_invocation(config, provider=provider, role="reviewer"), provider)
                   for name, provider in (("Codex", "codex"), ("Gemini", "gemini"))}
    checkpoint = QualificationCheckpoint(
        obligation_kind="github-pr-checks", obligation_identity=ci_item.obligation_identity,
        lifecycle="qualification_ready", failed_head_sha="old-head", candidate_head_sha=head, base_branch="main",
        requirements_digest=digest(tuple(rids)), approval_digest=digest(("Codex", "Gemini")),
        acquisition_digest=digest({name: (inv.configured_model, inv.resolved_effort, provider)
                                   for name, (inv, provider) in invocations.items()}),
        scheduler_digest=digest(pr_loop_support._prior_item_ledger_signature((ci_item,))), allowed_rounds=1)
    runner.pr_payload["comments"].append({"author": {"login": "coding-review-agent-loop"}, "body": _attach_round_metadata(
        "Qualification is ready.", PostedRoundMetadata(
            flow="pr", role="summary", agent="Orchestrator", round_number=1, subject=head, prior_items=(ci_item,),
            state="blocking", phase="qualification-checkpoint", qualification_checkpoint=checkpoint,
            architecture_contract_version=1))})
    reasons = []
    real_invalid = QualificationCheckpoint.invalid
    monkeypatch.setattr(QualificationCheckpoint, "invalid",
                        staticmethod(lambda reason: reasons.append(reason) or real_invalid(reason)))
    kept = [{"item_id": "item-1", "disposition": "resolved"}]
    runner.codex_outputs = [_code_review(rids, dispositions=kept)] * 2
    runner.gemini_outputs = [_code_review(rids, hr=True, dispositions=kept, reviewer=_GEMINI)]
    with pytest.raises(AgentLoopError, match="blocking issues after round 1"):
        run_pr_loop(runner, pr_number=77, config=config)
    reasons.clear()
    resolved = [*kept, {"item_id": HUMAN_REQUIREMENTS_ACK_ITEM_ID, "disposition": "resolved"}]
    runner.codex_outputs = [_code_review(rids, hr=True, dispositions=resolved)]
    runner.gemini_outputs = [_code_review(rids, hr=True, dispositions=resolved, reviewer=_GEMINI)]

    assert run_pr_loop(runner, pr_number=77, config=config) == 0

    assert reasons == ["qualification checkpoint review identities are incomplete or stale: "
                       "Codex approved without HUMAN_REQUIREMENTS_RESOLVED"]
    assert not runner.codex_outputs and not runner.gemini_outputs  # the full board was asked again


def test_restart_logs_the_same_reviewer_from_posted_records(tmp_path, capsys):
    runner, rids = _signed_runner()
    runner.codex_outputs = [_code_review(rids)] * 2
    runner.gemini_outputs = [_code_review(rids, hr=True, reviewer=_GEMINI)]
    config = make_config(tmp_path, reviewer=("codex", "gemini"), max_rounds=1, quiet=False)
    with pytest.raises(AgentLoopError, match="blocking issues after round 1"):
        run_pr_loop(runner, pr_number=77, config=config)
    assert not _again_lines(capsys.readouterr().err)
    assert _pr_records(runner)[-1].metadata.phase == "acknowledgement-repair-failed"

    # The restart reopens round 1 with the carried item and asks the whole board.
    resolved = [{"item_id": HUMAN_REQUIREMENTS_ACK_ITEM_ID, "disposition": "resolved"}]
    runner.codex_outputs = [_code_review(rids, hr=True, dispositions=resolved)]
    runner.gemini_outputs = [_code_review(rids, hr=True, dispositions=resolved, reviewer=_GEMINI)]
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    (line,) = _again_lines(capsys.readouterr().err)
    assert line.endswith("Codex must be asked again; approved round 1 without HUMAN_REQUIREMENTS_RESOLVED")


def _record(index, agent, round_number, *, state="approved", marked=False, phase=None, role="reviewer"):
    return PostedRoundRecord(index=index, body="<!-- HUMAN_REQUIREMENTS_RESOLVED -->" if marked else "LGTM", metadata=(
        PostedRoundMetadata(flow="pr", role=role, agent=agent, round_number=round_number, subject="a" * 40,
                            state=state, phase=phase)))


def test_missing_acknowledgement_reviewers_reads_posted_records():
    boundary = _record(3, "Orchestrator", 4, role="summary", phase="acknowledgement-repair-failed")
    records = [_record(0, "Gemini", 3), _record(1, "Codex", 4), _record(2, "Claude", 4, marked=True), boundary]
    assert missing_acknowledgement_reviewers(records, 5) == (4, ("Codex",))
    assert missing_acknowledgement_reviewers(records, 4) == (4, ("Codex",))
    assert missing_acknowledgement_reviewers(records, 6) is None  # an older round's summary
    assert missing_acknowledgement_reviewers(records[:3], 5) is None
    # A later marked or blocking review settles it; a later unmarked one does not.
    assert missing_acknowledgement_reviewers([*records, _record(4, "Codex", 5, marked=True)], 5) is None
    assert missing_acknowledgement_reviewers([*records, _record(4, "Codex", 5, state="blocking")], 5) is None
    assert missing_acknowledgement_reviewers([*records, _record(4, "Codex", 5)], 5) == (4, ("Codex",))
    # Only the latest review before the summary counts.
    assert missing_acknowledgement_reviewers(
        [_record(0, "Codex", 4), _record(1, "Codex", 4, marked=True), boundary], 5) is None


# --- plan review ----------------------------------------------------------------


@pytest.mark.parametrize("parallel", [False, True], ids=["sequential", "parallel"])
def test_plan_marker_supplied_on_the_second_ask(tmp_path, monkeypatch, parallel):
    requirement, plan, unacknowledged, acknowledged, panel = _repaired_acknowledgement_fixtures()
    real_context = discuss_loop.get_issue_context
    patch_attr_in(monkeypatch, (
        discuss_loop, execution_policy, child_plan_binding, pr_loop_support,
        pr_loop, plan_first_loop, issue_loop, plan_execution,
    ), "get_issue_context", lambda runner, **kwargs: dataclasses.replace(
        real_context(runner, **kwargs), human_requirements=(requirement,)))
    runner = FakeRunner(claude_outputs=[plan], codex_outputs=[unacknowledged, acknowledged], gemini_outputs=[panel])
    config = make_config(tmp_path, reviewer=("codex", "gemini"), max_rounds=2,
                         plan_execution_mode="plan-only", review_parallel=parallel)

    assert run_issue_loop(runner, issue_number=56, config=config, plan_first=True) == 0

    assert not runner.codex_outputs and len(_questions(runner)) == 1
    assert len(_prompts(runner, "claude")) == 1  # the initial plan only
    records = [r for r in _plan_round_records(runner) if r.role == "reviewer" and r.agent == "Codex"]
    assert records and {r.round_number for r in records} == {1}
    assert all(tuple(r.surfaced_reviewer_requirement_ids) == (requirement.requirement_id,) for r in records)


# --- units ----------------------------------------------------------------------


@pytest.mark.parametrize("session", [None, "session-1"])
def test_question_prompt_quotes_the_review_only_without_a_session(tmp_path, session):
    config = make_config(tmp_path)
    calls = []

    def run(runner, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(marker_value=SimpleNamespace(state="approved"), session_id=session,
                               text="My earlier review.\n<!-- AGENT_STATE: approved -->")

    asked = set()
    run_review_with_acknowledgement(run, None, in_scope=lambda parsed: ("r",), asked=asked, reviewer_name="Codex",
                                    config=config, prompt="ORIGINAL", session_id="caller", role="reviewer")
    first, second = calls
    assert (first["session_id"], first["prompt"], first["role"]) == ("caller", "ORIGINAL", "reviewer")
    assert (second["session_id"], second["role"]) == (session, "reviewer")
    assert second["prompt"].startswith("ORIGINAL\n")
    assert ("My earlier review." in second["prompt"]) is (session is None)
    assert "<!-- AGENT_STATE: approved -->" not in second["prompt"]
    assert asked == {"Codex"}
    # The round's question is spent: a later invocation is never asked again.
    run_review_with_acknowledgement(run, None, in_scope=lambda parsed: ("r",), asked=asked, reviewer_name="Codex",
                                    config=config, prompt="ORIGINAL")
    assert len(calls) == 3


def test_question_prompt_states_both_choices_and_is_not_a_rejection():
    prompt = build_missing_acknowledgement_prompt("ORIGINAL", prior_response=None)
    assert "<!-- HUMAN_REQUIREMENTS_RESOLVED -->" in prompt
    assert "Verify each in-scope signed requirement" in prompt and "blocking review" in prompt
    assert "will not add the marker" in prompt
    assert "outside it is never a reason to withhold the marker or to return blocking" in prompt
    assert REASK_PROMPT_HEADER not in prompt and "rejected" not in prompt
    assert "PREVIOUS RESPONSE" not in prompt


@pytest.mark.parametrize("error, kept", [
    (AgentInvocationError("out of credits", failure_category="quota"), True),
    (AgentLoopError("rejected"), True),
    (KeyboardInterrupt(), False),
])
def test_second_call_failure_keeps_the_first_response_but_interrupts_propagate(tmp_path, error, kept):
    first = SimpleNamespace(marker_value=SimpleNamespace(state="approved"), session_id=None, text="LGTM")
    outcomes = [first, error]

    def run(runner, **kwargs):
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def ask():
        return run_review_with_acknowledgement(run, None, in_scope=lambda parsed: ("r",), asked=set(),
                                               reviewer_name="Codex", config=make_config(tmp_path), prompt="P")
    if kept:
        assert ask() is first
    else:
        with pytest.raises(KeyboardInterrupt):
            ask()


def _parsed(*entries, evidence=()):
    return SimpleNamespace(requirement_evidence=tuple(entries), exact_head_evidence_requests=tuple(evidence))


def test_acknowledgement_scope_follows_the_gate_projection():
    runner, (human, code) = _signed_runner("Accept the policy.", "Fix the retry bound.")
    requirements = _parse_pr_human_requirements(runner.pr_payload)
    human_only = _association(human, "human-only", request=_EVIDENCE_TEXT)

    def scope(parsed, **kwargs):
        return [r.requirement_id for r in acknowledgement_scope(
            parsed, requirements, items=(), reviewer_name="Codex", **kwargs)]

    assert acknowledgement_scope(_parsed(), (), items=(), reviewer_name="Codex") == ()
    assert scope(_parsed()) == [human, code]
    assert scope(_parsed(human_only, evidence=[_EVIDENCE_TEXT])) == [code]
    # Unclassified here, but already routed by the round or a settled review.
    assert scope(_parsed(), owned_ids=(human.lower(),)) == [code]
    settled = {"Gemini": _parsed(human_only, evidence=[_EVIDENCE_TEXT])}
    assert scope(_parsed(), settled=settled) == [code]
    # This reviewer's own code classification disputes the routing and stays in scope.
    assert scope(_parsed(_association(human, "code")), settled=settled, owned_ids=(human.lower(),)) == [human, code]
