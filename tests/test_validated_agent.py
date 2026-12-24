"""Validated-agent tests: architecture-contract seam and completion recovery (#1543)."""

import hashlib
import json
from unittest.mock import patch

import pytest

import coding_review_agent_loop.plan_first_loop as plan_first_loop_module
from coding_review_agent_loop.cli import AgentLoopError
from coding_review_agent_loop.protocol import (
    validate_structured_plan_state,
    validate_structured_issue_implementation,
)
import coding_review_agent_loop.architecture_contract as architecture_contract
import coding_review_agent_loop.response_validation as response_validation
from issue_loop_test_helpers import (
    _DEG_CORROBORATED,
    _DEG_UNCORROBORATED,
    _deg_task_text,
    _deg_with,
)
from agent_loop_helpers import (
    FakeRunner as _FakeRunner,
    make_config,
    structured_plan_revision,
    structured_plan_state,
    structured_issue_implementation,
)
from coding_review_agent_loop.errors import AgentInvocationError as _DegInvocationError  # noqa: E402
from coding_review_agent_loop.protocol import (
    validate_structured_plan_revision as _deg_validate_plan_revision,
)
from coding_review_agent_loop.validated_agent import CompletionRecoveryPolicy as _r2_CompletionRecoveryPolicy, _attempt_claude_completion_recovery as _r2_attempt_recovery, _new_usage_context as _r2_new_usage_context
from agent_loop_helpers import (
    FakeRunner as _r2_FakeRunner,
    structured_plan_review as _r2_plan_review,
)
import coding_review_agent_loop.validated_agent as validated_agent_module


def _deg_issue_validators():
    """The opt-in degradable validate and its strict re-parse, as call sites build them."""
    return architecture_contract._architecture_mode_validators(
        lambda mode: lambda text: response_validation._validate_issue_implementation_response(
            text, human_requirements=(), require_architecture_impact=True,
            architecture_status_mode=mode,
        )
    )


@pytest.mark.parametrize(
    "impact,records",
    [(None, []), (_DEG_UNCORROBORATED, ["degraded-to-undetermined"])],
    ids=["omitted", "uncorroborated"],
)
def test_seam_refuses_and_retains_an_unsatisfied_response(tmp_path, impact, records):
    text = _deg_with(structured_issue_implementation(), impact)
    runner = _FakeRunner(claude_outputs=[text])
    config = make_config(tmp_path, agent_max_retries=0)

    with pytest.raises(_DegInvocationError) as error:
        validated_agent_module._run_validated_agent(
            runner, agent="claude", config=config, prompt="Implement.",
            marker_description="structured issue_implementation result",
            **_deg_issue_validators(),
            require_architecture_impact_contract=True,
        )

    preserved = error.value.preserved_unsatisfied_response
    assert preserved is not None and preserved.text == text
    assert "issue_implementation must include architecture_impact" in preserved.diagnostic
    assert "`changed` or `unchanged`" in preserved.diagnostic
    assert [r.outcome for r in preserved.architecture_impact_degradations] == records
    assert error.value.failure_category == "deterministic"
    assert "architecture_impact" in str(error.value)
    assert "response rejected after 2 same-agent re-asks" in str(error.value)
    # The primary turn plus the two shared same-agent re-asks (#2066).
    claude_calls = [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["claude"]]
    assert len(claude_calls) == 3
    assert "Previous response not accepted: architecture_impact" in claude_calls[1][-1]


def test_seam_accepts_a_corroborated_near_miss_with_its_record(tmp_path):
    text = _deg_with(structured_issue_implementation(), _DEG_CORROBORATED)
    runner = _FakeRunner(claude_outputs=[text])
    response = validated_agent_module._run_validated_agent(
        runner, agent="claude", config=make_config(tmp_path, agent_max_retries=0),
        prompt="Implement.", marker_description="structured issue_implementation result",
        **_deg_issue_validators(), require_architecture_impact_contract=True,
    )
    assert response.marker_value.architecture_impact.status == "changed"
    # The accepted text is canonical: it re-parses strictly and no longer
    # carries the near miss.
    assert '"modified"' not in response.text
    assert validate_structured_issue_implementation(
        response.text, required_architecture_impact_contract=1
    ).architecture_impact.status == "changed"
    assert [r.outcome for r in response.marker_value.architecture_impact_degradations] == [
        "normalized-to-changed"
    ]


def test_unsatisfied_blocking_task_is_not_hidden_by_the_no_pr_wrapper(tmp_path):
    result = response_validation._require_task_implementation_result(
        _deg_task_text(None, outcome="blocking"), required_architecture_impact_contract=1, architecture_status_mode="legacy"
    )
    assert not isinstance(result, architecture_contract._TerminalNoPrImplementation)
    assert architecture_contract.architecture_impact_contract_unsatisfied(result)
    satisfied = response_validation._require_task_implementation_result(
        _deg_task_text({"status": "unchanged", "rationale": "No change."}, outcome="blocking"),
        required_architecture_impact_contract=1, architecture_status_mode="legacy",
    )
    assert isinstance(satisfied, architecture_contract._TerminalNoPrImplementation)

    runner = _FakeRunner(claude_outputs=[_deg_task_text(None, outcome="blocking")])
    with pytest.raises(_DegInvocationError) as error:
        validated_agent_module._run_validated_agent(
            runner, agent="claude", config=make_config(tmp_path, agent_max_retries=0),
            prompt="Task.", marker_description="structured task_result JSON",
            validate=lambda text: response_validation._require_task_implementation_result(
                text, required_architecture_impact_contract=1, architecture_status_mode="legacy"
            ),
            require_architecture_impact_contract=True,
        )
    assert "task_result must include architecture_impact" in (
        error.value.preserved_unsatisfied_response.diagnostic
    )


def test_unknown_result_type_fails_closed(tmp_path):
    with pytest.raises(AgentLoopError, match="not an enumerated"):
        architecture_contract.architecture_impact_contract_unsatisfied(object())
    with pytest.raises(AgentLoopError, match="not an enumerated"):
        architecture_contract._architecture_result_fields(object())
    runner = _FakeRunner(claude_outputs=[structured_issue_implementation()])
    with pytest.raises(_DegInvocationError, match="not an enumerated"):
        validated_agent_module._run_validated_agent(
            runner, agent="claude", config=make_config(tmp_path, agent_max_retries=0),
            prompt="Implement.", marker_description="result",
            validate=lambda text: object(), require_architecture_impact_contract=True,
        )
    # Contract-free results pass through.
    for value in ("clarification", 77, architecture_contract._TerminalNoPrImplementation("clarification")):
        assert architecture_contract.architecture_impact_contract_unsatisfied(value) is False


@pytest.mark.parametrize("kind", ["plan_state", "plan_revision"])
def test_unsatisfied_repair_outcome_is_dispatched_as_deterministic(tmp_path, kind):
    factory = structured_plan_state if kind == "plan_state" else structured_plan_revision
    source = _deg_with(factory(), _DEG_UNCORROBORATED, unexpected_key=True)
    repaired = _deg_with(factory(), None)
    validators = architecture_contract._architecture_mode_validators(
        (lambda mode: lambda text: validate_structured_plan_state(
            text, required_architecture_impact_contract=1, architecture_status_mode=mode))
        if kind == "plan_state"
        else (lambda mode: lambda text: _deg_validate_plan_revision(
            text, required_architecture_impact_contract=1, architecture_status_mode=mode))
    )
    persisted = []
    # The planner corrects the unexpected key on its first re-ask but still
    # leaves the contract unsatisfied on both re-asks (#2066).
    runner = _FakeRunner(claude_outputs=[source, repaired, repaired])
    with pytest.raises(_DegInvocationError) as error:
        validated_agent_module._run_validated_agent(
            runner, agent="claude", config=make_config(tmp_path, agent_max_retries=0),
            prompt="Plan.", marker_description="<!-- AGENT_PLAN_STATE: approved|blocking -->",
            **validators, repair_expected_kind=kind,
            require_architecture_impact_contract=True,
            plan_validation_failure_handler=lambda exhaustion, err: persisted.append(exhaustion),
        )

    assert len([cmd for cmd, _cwd in runner.commands if cmd[:1] == ["claude"]]) == 3
    assert error.value.failure_category == "deterministic"
    assert error.value.failure_category != "repair-provider-failure"
    exhaustion = error.value.plan_validation_exhaustion
    assert exhaustion is not None
    assert exhaustion.candidate_kind == kind
    assert exhaustion.candidate_text == repaired
    assert exhaustion.candidate_digest == hashlib.sha256(repaired.encode()).hexdigest()
    assert f"{kind} must include architecture_impact" in exhaustion.diagnostic
    assert persisted == [exhaustion]
    preserved = error.value.preserved_unsatisfied_response
    # The retained candidate is the planner's own latest response; it omitted
    # the assessment, so it carries no near-miss record of its own.
    assert preserved.text == repaired
    assert [r.outcome for r in preserved.architecture_impact_degradations] == []
    assert "undetermined" not in preserved.text


# ---------------------------------------------------------------------------
# #925 review round 2: contract retry, artifact and recovery routes, the
# acceptance boundary, per-candidate repair refusal, and carriers
# ---------------------------------------------------------------------------



def _r2_claude_prompts(runner):
    return ["\n".join(cmd) for cmd, _cwd in runner.commands if cmd[:1] == ["claude"]]


def _r2_run(runner, tmp_path, *, retries, **extra):
    return validated_agent_module._run_validated_agent(
        runner, agent="claude", config=make_config(tmp_path, agent_max_retries=retries),
        prompt="Implement the issue.",
        marker_description="structured issue_implementation result",
        **_deg_issue_validators(), require_architecture_impact_contract=True, **extra,
    )


@pytest.mark.parametrize("impact", [None, _DEG_UNCORROBORATED], ids=["omitted", "uncorroborated"])
def test_unsatisfied_contract_retries_once_with_a_field_naming_reprompt(tmp_path, impact):
    unsatisfied = _deg_with(structured_issue_implementation(), impact)
    valid = structured_issue_implementation()
    runner = _r2_FakeRunner(claude_outputs=[unsatisfied, valid])

    response = _r2_run(runner, tmp_path, retries=1)

    assert response.marker_value.architecture_impact.status in {"changed", "unchanged"}
    first, second = _r2_claude_prompts(runner)
    assert "Previous response not accepted: architecture_impact" not in first
    assert "Previous response not accepted: architecture_impact" in second
    for token in ("architecture_impact", "`changed`", "`unchanged`"):
        assert token in second
    section = architecture_contract._architecture_contract_retry_prompt(
        "P", "<!-- AGENT_STATE: approved --> " + "x" * 5000
    )
    assert "<!--" not in section and len(section) < 2000


def test_always_unsatisfied_contract_stops_after_the_existing_budget(tmp_path):
    unsatisfied = _deg_with(structured_issue_implementation(), None)
    runner = _r2_FakeRunner(claude_outputs=[unsatisfied, unsatisfied, unsatisfied, unsatisfied])

    with pytest.raises(_DegInvocationError) as error:
        _r2_run(runner, tmp_path, retries=2)

    assert len(_r2_claude_prompts(runner)) == 3  # agent_max_retries + 1
    assert error.value.failure_category == "deterministic"
    assert error.value.preserved_unsatisfied_response.text == unsatisfied


def test_contract_only_failure_makes_no_repair_invocation(tmp_path):
    unsatisfied = _deg_with(structured_issue_implementation(), None)
    runner = _r2_FakeRunner(claude_outputs=[unsatisfied])
    with pytest.raises(_DegInvocationError):
        _r2_run(runner, tmp_path, retries=0,
                repair_expected_kind="issue_implementation")
    assert not hasattr(validated_agent_module, "attempt_repair")


@pytest.mark.parametrize("returncode", [1, None], ids=["nonzero", "timeout"])
def test_unsatisfied_response_file_artifact_is_a_deterministic_contract_retry(tmp_path, returncode):
    artifact = _deg_with(structured_issue_implementation(), None)
    valid = structured_issue_implementation()
    runner = _r2_FakeRunner(
        claude_outputs=[("provider diagnostics only", returncode), valid],
        public_response_outputs=[artifact],
    )
    usage = _r2_new_usage_context(make_config(tmp_path))

    response = _r2_run(runner, tmp_path, retries=1, usage_context=usage)

    assert response.marker_value.architecture_impact is not None
    prompts = _r2_claude_prompts(runner)
    assert len(prompts) == 2
    assert "Previous response not accepted: architecture_impact" in prompts[1]
    first_record = usage.records[0]
    assert first_record.validation_status == "invalid"


@pytest.mark.parametrize("returncode", [1, None], ids=["nonzero", "timeout"])
def test_unsatisfied_artifact_exhaustion_preserves_the_artifact(tmp_path, returncode):
    artifact = _deg_with(structured_issue_implementation(), _DEG_UNCORROBORATED)
    # The primary turn and both same-agent re-asks (#2066) leave the same
    # unsatisfied artifact.
    runner = _r2_FakeRunner(
        claude_outputs=[("provider diagnostics only", returncode)] * 3,
        public_response_outputs=[artifact] * 3,
    )
    with pytest.raises(_DegInvocationError) as error:
        _r2_run(runner, tmp_path, retries=0)
    assert len(_r2_claude_prompts(runner)) == 3
    assert error.value.failure_category == "deterministic"
    preserved = error.value.preserved_unsatisfied_response
    assert preserved.text == artifact
    assert [r.outcome for r in preserved.architecture_impact_degradations] == [
        "degraded-to-undetermined"
    ]


@pytest.mark.parametrize("returncode", [1, None], ids=["nonzero", "timeout"])
def test_artifact_canonicalization_failure_is_deterministic_not_transport(tmp_path, returncode):
    # A corroborated `modified` artifact parses with a record, but its strict
    # re-parse fails the canonical comparison: the attempt keeps the
    # canonicalization diagnostic and is never classified as a timeout or
    # command failure, nor as an unsatisfied architecture contract.
    artifact = _deg_with(structured_issue_implementation(), _DEG_CORROBORATED)
    mismatched = validate_structured_issue_implementation(
        _deg_with(structured_issue_implementation(pr_number=99), dict(_DEG_CORROBORATED, status="changed"))
    )
    runner = _r2_FakeRunner(
        claude_outputs=[("provider diagnostics only", returncode)],
        public_response_outputs=[artifact],
    )
    usage = _r2_new_usage_context(make_config(tmp_path))
    validators = dict(_deg_issue_validators(), strict_revalidate=lambda _text: mismatched)
    with pytest.raises(_DegInvocationError) as error:
        validated_agent_module._run_validated_agent(
            runner, agent="claude", config=make_config(tmp_path, agent_max_retries=1),
            prompt="Implement the issue.",
            marker_description="structured issue_implementation result",
            **validators, require_architecture_impact_contract=True, usage_context=usage,
        )
    assert error.value.failure_category == "deterministic"
    reason = str(error.value).split("Reason: ", 1)[1].split(". Required marker", 1)[0]
    assert reason.startswith("Accepted-text canonicalization failed")
    assert "timed out" not in reason and "exited with" not in reason
    assert "architecture_impact" not in reason
    assert error.value.preserved_unsatisfied_response is None
    assert len(_r2_claude_prompts(runner)) == 1
    assert usage.records[0].validation_status == "invalid"


@pytest.mark.parametrize("form", ["artifact", "text"])
def test_completion_recovery_routes_an_unsatisfied_contract_to_the_ordinary_retry(tmp_path, form):
    unsatisfied = _deg_with(structured_issue_implementation(), None)
    if form == "artifact":
        runner = _r2_FakeRunner(
            claude_outputs=[("still running", 1)], public_response_outputs=[unsatisfied]
        )
    else:
        runner = _r2_FakeRunner(claude_outputs=[unsatisfied])
    validators = _deg_issue_validators()

    def refusing(text):
        parsed = validators["validate"](text)
        if architecture_contract.architecture_impact_contract_unsatisfied(parsed):
            raise architecture_contract._ArchitectureImpactContractUnsatisfied(
                architecture_contract._architecture_contract_diagnostic(parsed)
            )
        return parsed

    config = make_config(tmp_path, coder="claude")
    outcome = _r2_attempt_recovery(
        runner, config=config, completion_recovery=_r2_CompletionRecoveryPolicy(issue_number=56),
        session_id="sess-1", validate=refusing, usage_context=_r2_new_usage_context(config),
        run_id="run-1", role=None, label=None, timeout_seconds=None,
    )
    assert outcome.validated is None
    assert outcome.contract_unsatisfied is True
    assert outcome.failure_category == "deterministic"
    assert outcome.terminal_public_response is None
    assert "architecture_impact" in outcome.error
    assert runner.comments == []


def test_accepted_uncorroborated_review_text_drops_the_assessment(tmp_path):
    text = _deg_with(_r2_plan_review(), _DEG_UNCORROBORATED)
    runner = _r2_FakeRunner(codex_outputs=[text])
    validators = architecture_contract._architecture_mode_validators(
        lambda mode: lambda candidate: plan_first_loop_module._validate_plan_review_response(
            candidate, reviewer="OpenAI Codex", unresolved_items=(),
            architecture_status_mode=mode,
        )
    )
    response = validated_agent_module._run_validated_agent(
        runner, agent="codex", config=make_config(tmp_path, agent_max_retries=0),
        prompt="Review.", marker_description="plan review", **validators,
    )
    assert response.marker_value.architecture_impact is None
    (record,) = response.marker_value.architecture_impact_degradations
    assert record.outcome == "degraded-to-undetermined"
    assert "architecture_impact" not in json.loads(response.text.split("\n<!--", 1)[0])
    assert response.text.rstrip().endswith("-- OpenAI Codex")
    # The accepted text passes every strict re-parse.
    strict = plan_first_loop_module._validate_plan_review_response(
        response.text, reviewer="OpenAI Codex", unresolved_items=(),
        architecture_status_mode="strict",
    )
    assert strict.architecture_impact is None


def test_degrade_flag_without_a_strict_reparse_fails_closed(tmp_path):
    with pytest.raises(AgentLoopError, match="strict re-parse"):
        validated_agent_module._run_validated_agent(
            _r2_FakeRunner(), agent="claude", config=make_config(tmp_path),
            prompt="x", marker_description="x", validate=lambda text: text,
            degrade_architecture_impact=True,
        )


def test_nested_pr_phase_carries_pr_number_without_a_second_window(tmp_path):
    from types import SimpleNamespace

    from coding_review_agent_loop.worker_telemetry import load_records, telemetry_log_path

    runner = _FakeRunner()
    config = make_config(tmp_path)
    context = SimpleNamespace(run_id="outer-run")
    outer = validated_agent_module._begin_run_telemetry(runner, config, context, True, issue_number=56)
    inner = validated_agent_module._begin_run_telemetry(runner, config, context, False, pr_number=99)
    assert runner.telemetry_attribution["run_id"] == "outer-run"
    assert (runner.telemetry_attribution["issue_number"], runner.telemetry_attribution["pr_number"]) == (56, 99)
    validated_agent_module._end_run_telemetry(runner, inner)
    assert runner.telemetry_attribution["pr_number"] is None
    validated_agent_module._end_run_telemetry(runner, outer)
    assert runner.telemetry_attribution is None
    kinds = [r["record"] for r in load_records(telemetry_log_path())]
    assert kinds == ["run-start", "run-end"]


# --- #2026: one coder acknowledgement-strip line per accepted follow-up ---

from coding_review_agent_loop.errors import NonRepairableEvidenceRejection as _ack_NonRepairable  # noqa: E402
from coding_review_agent_loop.protocol import UnresolvedReviewItem as _AckItem  # noqa: E402
from coding_review_agent_loop.unresolved_items import (  # noqa: E402
    HUMAN_REQUIREMENTS_ACK_ITEM_ID as _ACK,
    _validate_coder_followup_response as _ack_validate_followup,
)
from agent_loop_helpers import structured_coder_followup as _ack_followup  # noqa: E402

_ACK_ITEMS = (_AckItem(item_id="item-1", reviewer="Codex", source_round=1, text="Fix.", status="blocking"),)


def _ack_validators(reject_first=None):
    calls = {"n": 0}

    def factory(mode, observations_mode):
        def validate(text):
            parsed = _ack_validate_followup(
                text, unresolved_items=_ACK_ITEMS, human_requirements=(),
                architecture_status_mode=mode, test_observations_mode=observations_mode,
            )
            calls["n"] += 1
            if reject_first is not None and reject_first(text):
                raise _ack_NonRepairable("report outside the assigned checkout", reason="report-workdir")
            return parsed
        return validate

    return architecture_contract._architecture_and_test_observation_mode_validators(factory)


def _ack_lines(caplog):
    return [r.getMessage() for r in caplog.records if "acknowledgement record" in r.getMessage()]


@pytest.mark.parametrize(
    "placement,credited",
    [
        ({"addressed_items": ["item-1", _ACK]}, True),
        ({"addressed_items": ["item-1"], "remaining_items": [_ACK]}, False),
        ({"addressed_items": ["item-1"], "disputed_items": [_ACK]}, False),
        ({"addressed_items": ["item-1", _ACK], "remaining_items": [_ACK]}, True),
    ],
    ids=["addressed", "remaining", "disputed", "multi-bucket"],
)
def test_accepted_coder_followup_logs_one_ack_strip_line(tmp_path, caplog, placement, credited):
    caplog.set_level("WARNING")
    runner = _FakeRunner(claude_outputs=[_ack_followup(**placement)])
    response = validated_agent_module._run_validated_agent(
        runner, agent="claude", config=make_config(tmp_path, agent_max_retries=0),
        prompt="Address feedback.", marker_description="<!-- AGENT_STATE: approved|blocking -->",
        **_ack_validators(), require_architecture_impact_contract=True,
    )
    assert _ACK not in response.marker_value.addressed_items
    lines = _ack_lines(caplog)
    assert len(lines) == 1
    assert ("counted as the coder's acknowledgement" in lines[0]) is credited


def test_strict_reparse_still_logs_one_ack_strip_line(tmp_path, caplog):
    caplog.set_level("WARNING")
    text = _deg_with(_ack_followup(addressed_items=["item-1", _ACK]), _DEG_CORROBORATED)
    runner = _FakeRunner(claude_outputs=[text])
    response = validated_agent_module._run_validated_agent(
        runner, agent="claude", config=make_config(tmp_path, agent_max_retries=0),
        prompt="Address feedback.", marker_description="<!-- AGENT_STATE: approved|blocking -->",
        **_ack_validators(), require_architecture_impact_contract=True,
    )
    assert [r.outcome for r in response.marker_value.architecture_impact_degradations] == [
        "normalized-to-changed"
    ]
    assert len(_ack_lines(caplog)) == 1


def test_workdir_guard_rejected_candidate_logs_no_ack_strip_line(tmp_path, caplog):
    caplog.set_level("WARNING")
    rejected = _ack_followup(addressed_items=["item-1", _ACK], summary="Outside checkout.")
    runner = _FakeRunner(claude_outputs=[rejected])
    with pytest.raises(AgentLoopError):
        validated_agent_module._run_validated_agent(
            runner, agent="claude", config=make_config(tmp_path, agent_max_retries=0),
            prompt="Address feedback.", marker_description="<!-- AGENT_STATE: approved|blocking -->",
            **_ack_validators(reject_first=lambda text: "Outside checkout." in text),
            require_architecture_impact_contract=True,
        )
    assert _ack_lines(caplog) == []


# --- OpenAI usage-policy flag (#2256) ----------------------------------------

from coding_review_agent_loop.agents.base import AgentResult as _PolAgentResult  # noqa: E402
from coding_review_agent_loop.runner import (  # noqa: E402
    CommandResult as _PolCommandResult,
    ExecutableIdentity as _PolExecutableIdentity,
    ExecutionObservation as _PolExecutionObservation,
)
from coding_review_agent_loop.workdir_guard import GitProbeResult as _PolProbe  # noqa: E402
import coding_review_agent_loop.response_validation as _pol_response_validation  # noqa: E402
from agent_loop_helpers import patch_object_in as _pol_patch  # noqa: E402

_POLICY_MESSAGE = (
    "Invalid prompt: your prompt was flagged as potentially violating our usage policy. "
    "Please try again with a different prompt: https://platform.openai.com/docs/guides/reasoning"
)
# The #2560 capture: work items, then the error event and turn.failed.
_POLICY_STREAM = "\n".join(
    json.dumps(event)
    for event in (
        {"type": "thread.started", "thread_id": "thread-2560"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "Opened PR #2581."}},
        {"type": "error", "message": _POLICY_MESSAGE},
        {"type": "turn.failed", "error": {"message": _POLICY_MESSAGE}},
    )
)


def _pol_stream(*errors):
    return "\n".join(json.dumps(event) for event in errors)


def _policy_result(*, artifact=None):
    return _PolAgentResult(
        text="", raw_output=_POLICY_STREAM, returncode=1, provider="codex",
        response_file_text=artifact,
    )


def _pol_ok(text):
    return _PolAgentResult(text=text, raw_output="", returncode=0, provider="codex")


def _pol_run(tmp_path, results, *, retries, agent="codex", monkeypatch=None, **extra):
    config = make_config(tmp_path, coder=agent, agent_max_retries=retries,
                         agent_retry_backoff_seconds=(0, 0))
    runner = _FakeRunner()
    with _pol_patch(
        (validated_agent_module, _pol_response_validation), "run_agent_result",
        side_effect=list(results),
    ) as invoke:
        try:
            response = validated_agent_module._run_validated_agent(
                runner, agent=agent, config=config, prompt="Implement the issue.",
                marker_description="structured issue_implementation result",
                **_deg_issue_validators(), require_architecture_impact_contract=True,
                **extra,
            )
        except _DegInvocationError as exc:
            return exc, invoke, runner
    return response, invoke, runner


def _pol_sleeps(runner):
    return [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["sleep"]]


def test_policy_flag_is_retried_once_then_succeeds(tmp_path, caplog):
    """`policy-retry-success`."""
    valid = structured_issue_implementation(pr_number=2581)
    response, invoke, runner = _pol_run(
        tmp_path, [_policy_result(), _pol_ok(valid)], retries=0,
    )
    assert response.text == valid
    assert response.acquisition_outcome == "success"
    assert invoke.call_count == 2
    # One ordinary backoff sleep, never a quota-reset wait.
    assert len(_pol_sleeps(runner)) == 1


@pytest.mark.parametrize("retries", [0, 3])
def test_second_policy_flag_fails_the_turn_in_plain_words(tmp_path, retries):
    """`policy-retry-exhausted`."""
    error, invoke, _runner = _pol_run(
        tmp_path, [_policy_result(), _policy_result(), _policy_result()], retries=retries,
    )
    assert isinstance(error, _DegInvocationError)
    assert invoke.call_count == 2
    assert error.failure_category == "policy-flag"
    message = str(error)
    assert "Failure category: policy-flag" in message
    assert "Suggestion: the provider rejected the prompt under its usage policy" in message
    assert "the provider flagged the prompt under its usage policy" in message
    assert "quota/session-limit" not in message
    assert "Failure category: deterministic" not in message


def test_policy_retry_does_not_consume_the_ordinary_retry_budget(tmp_path):
    """`policy-then-transient`."""
    unavailable = _PolAgentResult(
        text="", returncode=1, provider="codex",
        raw_output=_pol_stream({"type": "turn.failed",
                                "error": {"message": "503 Service Unavailable", "status": 503}}),
    )
    valid = structured_issue_implementation(pr_number=2581)
    response, invoke, _runner = _pol_run(
        tmp_path, [_policy_result(), unavailable, _pol_ok(valid)], retries=1,
    )
    assert response.text == valid
    assert invoke.call_count == 3


def test_valid_response_file_written_before_the_policy_flag_is_accepted(tmp_path):
    """`artifact-before-flag` at the validated-turn level."""
    valid = structured_issue_implementation(pr_number=2581)
    response, invoke, runner = _pol_run(
        tmp_path, [_policy_result(artifact=valid)], retries=3,
    )
    assert response.text == valid
    assert response.marker_value.pr_number == 2581
    assert response.acquisition_outcome == "accepted_nonzero_exit"
    assert response.acquisition_returncode == 1
    assert invoke.call_count == 1
    assert _pol_sleeps(runner) == []


def test_invalid_response_file_with_policy_flag_takes_the_policy_retry(tmp_path):
    """`invalid-artifact-flag`."""
    error, invoke, _runner = _pol_run(
        tmp_path,
        [_policy_result(artifact="partial notes, no structured result"),
         _policy_result(artifact="partial notes, no structured result")],
        retries=0,
    )
    assert isinstance(error, _DegInvocationError)
    assert invoke.call_count == 2
    assert error.failure_category == "policy-flag"
    assert "A public response file exists" in str(error) or "public response" in str(error)


def test_policy_flag_during_a_coder_reask_keeps_the_reask_and_head_guard(tmp_path, monkeypatch):
    """`policy-retry-reask-carry`."""
    reads = []

    def read(_runner, _config):
        reads.append(True)
        return _PolProbe(command=("git", "rev-parse", "HEAD"), kind="available", value="head-1")

    monkeypatch.setattr(validated_agent_module, "_read_reask_head", read)
    unsatisfied = _deg_with(structured_issue_implementation(), None)
    valid = structured_issue_implementation(pr_number=2581)
    first = _PolAgentResult(text=unsatisfied, returncode=0, provider="codex",
                            session_id="coder-session")
    flagged = _PolAgentResult(text="", raw_output=_POLICY_STREAM, returncode=1,
                              provider="codex", session_id="coder-session")
    response, invoke, _runner = _pol_run(
        tmp_path, [first, flagged, _pol_ok(valid)], retries=0, role="coder",
    )
    assert response.text == valid
    assert invoke.call_count == 3
    _primary, reask, retried = (call.kwargs for call in invoke.call_args_list)
    assert "Previous response not accepted: architecture_impact" in reask["prompt"]
    assert retried["prompt"] == reask["prompt"]
    assert retried["session_id"] == reask["session_id"] == "coder-session"
    # Baseline read at scheduling, then the guard after each re-ask dispatch.
    assert len(reads) == 3


def _pol_replaced_result(tmp_path):
    before = _PolExecutableIdentity(
        "/tmp/codex", "/tmp/codex-target", (1, 1, 100_000_000_000), (1, 2, 100_000_000_000)
    )
    after = _PolExecutableIdentity(
        "/tmp/codex", "/tmp/codex-new", (1, 3, 101_000_000_000), (1, 4, 101_000_000_000)
    )
    observation = _PolExecutionObservation(100, 100, 101, 1, before, after, False)
    return _PolAgentResult(
        text="", raw_output="", returncode=1, provider="codex",
        command_result=_PolCommandResult(
            ["codex", "exec", "--json"], tmp_path, "", "", 1, observation
        ),
        self_update_reason="Codex executable changed during invocation",
    )


def test_policy_retry_is_not_squeezed_out_by_the_attempt_cap(tmp_path, monkeypatch):
    """`policy-retry-attempt-budget`: replay plus two re-asks, then a policy flag."""
    monkeypatch.setattr(
        validated_agent_module, "_read_reask_head",
        lambda _runner, _config: _PolProbe(
            command=("git", "rev-parse", "HEAD"), kind="available", value="head-1"
        ),
    )
    unsatisfied = _deg_with(structured_issue_implementation(), None)
    valid = structured_issue_implementation(pr_number=2581)
    results = [
        _pol_replaced_result(tmp_path),
        _pol_ok(unsatisfied),
        _pol_ok(unsatisfied),
        _policy_result(),
        _pol_ok(valid),
    ]
    config_runner = _FakeRunner()
    config_runner.wait_for_executable_stability = lambda command, *, deadline=None: True
    config = make_config(tmp_path, coder="codex", agent_max_retries=0,
                         agent_retry_backoff_seconds=(0, 0))
    with _pol_patch(
        (validated_agent_module, _pol_response_validation), "run_agent_result",
        side_effect=results,
    ) as invoke:
        response = validated_agent_module._run_validated_agent(
            config_runner, agent="codex", config=config, prompt="Implement the issue.",
            marker_description="structured issue_implementation result",
            **_deg_issue_validators(), require_architecture_impact_contract=True,
        )
    assert response.text == valid
    assert invoke.call_count == 5
    assert invoke.call_args_list[1].kwargs["attempt_suffix"] == "executable-replacement-attempt2"


def test_quota_evidence_from_an_earlier_attempt_does_not_leak(tmp_path):
    """`quota-evidence-no-leak`: a short-reset 429, then a generic failure."""
    quota = _PolAgentResult(
        text="", returncode=1, provider="codex",
        raw_output=_pol_stream({"type": "turn.failed", "error": {
            "message": "429 Too Many Requests: rate limit reached, try again in 20s",
            "status": 429}}),
    )
    generic = _PolAgentResult(text="", raw_output="segmentation fault in helper", returncode=1)
    error, invoke, _runner = _pol_run(tmp_path, [quota, generic], retries=1)
    assert isinstance(error, _DegInvocationError)
    assert invoke.call_count == 2
    message = str(error)
    assert "quota/session-limit" not in message
    assert "the agent command exited with failing status 1" in message


def test_issue_loop_proceeds_with_a_response_file_written_before_the_policy_flag(tmp_path):
    """`artifact-before-flag` through the issue-implementation coder caller."""
    from coding_review_agent_loop.cli import run_issue_loop
    from issue_loop_test_helpers import FakeRunner as _IssueFakeRunner

    created = "Created PR.\n<!-- AGENT_PR: 77 -->\n<!-- AGENT_STATE: blocking -->"
    runner = _IssueFakeRunner(
        public_response_outputs=[created],
        claude_outputs=["LGTM.\n<!-- AGENT_STATE: approved -->\n-- Anthropic Claude"],
    )
    # The fake advances the checkout head from the last message, standing in
    # for the commit Codex pushed before the flag; stdout is the #2560 policy
    # stream and the assigned response file holds the answer.
    runner.codex_outputs.append(
        {"public_response": created, "stdout": _POLICY_STREAM, "returncode": 1}
    )
    config = make_config(tmp_path, coder="codex", reviewer="claude", agent_max_retries=0)

    assert run_issue_loop(runner, issue_number=56, config=config) == 0

    agent_commands = [cmd[:2] for cmd, _cwd in runner.commands if cmd[:1] in (["claude"], ["codex"])]
    # One coder turn (no retry that could duplicate the PR), then the review.
    assert agent_commands == [["codex", "exec"], ["claude", "--print"]]
    assert runner.comments[-1].startswith("**Review verdict:** Approved")
    import re as _re
    from coding_review_agent_loop.round_metadata import _decode_round_metadata

    outcomes = [
        _decode_round_metadata(match.group("payload")).acquisition_outcome
        for comment in runner.pr_payload["comments"]
        for match in _re.finditer(
            r"<!--\s*AGENT_LOOP_META:\s*(?P<payload>[A-Za-z0-9+/=_-]+)\s*-->", comment["body"]
        )
    ]
    assert "accepted_nonzero_exit" in outcomes


# --- #2256 review: policy category owns its retry; auth beats policy ---------

_POL_MIXED_STDERR = "\n".join([
    json.dumps({"type": "thread.started", "thread_id": "thread-mixed"}),
    "Reconnecting... 1/5 (429 rate limit); try again in 20m",
    f"ERROR: {_POLICY_MESSAGE}",
])


def _pol_stderr_result(raw):
    return _PolAgentResult(text="", raw_output=raw, returncode=1, provider="codex")


def _pol_forbid_quota_wait(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("a policy flag must never reserve or wait for a quota reset")

    monkeypatch.setattr(validated_agent_module.quota_wait, "wait_for_reset", refuse)
    monkeypatch.setattr(
        validated_agent_module.quota_wait, "quota_wait_budget_for_current_run", refuse
    )


@pytest.mark.parametrize("retries", [0, 3])
def test_mixed_stderr_policy_flag_takes_exactly_its_dedicated_retry(tmp_path, monkeypatch, retries):
    _pol_forbid_quota_wait(monkeypatch)
    config = make_config(tmp_path, coder="codex", agent_max_retries=retries,
                         agent_retry_backoff_seconds=(0, 0), wait_for_quota_reset_seconds=7200)
    with _pol_patch(
        (validated_agent_module, _pol_response_validation), "run_agent_result",
        side_effect=[_pol_stderr_result(_POL_MIXED_STDERR)] * 5,
    ) as invoke:
        with pytest.raises(_DegInvocationError) as error:
            validated_agent_module._run_validated_agent(
                _FakeRunner(), agent="codex", config=config, prompt="Implement the issue.",
                marker_description="structured issue_implementation result",
                **_deg_issue_validators(), require_architecture_impact_contract=True,
            )
    assert invoke.call_count == 2
    assert error.value.failure_category == "policy-flag"
    assert "quota/session-limit" not in str(error.value)


def test_mixed_stderr_policy_flag_retry_succeeds(tmp_path, monkeypatch):
    _pol_forbid_quota_wait(monkeypatch)
    valid = structured_issue_implementation(pr_number=2581)
    response, invoke, _runner = _pol_run(
        tmp_path, [_pol_stderr_result(_POL_MIXED_STDERR), _pol_ok(valid)], retries=0,
    )
    assert response.text == valid
    assert invoke.call_count == 2


@pytest.mark.parametrize(
    "raw,category",
    [
        ("\n".join([json.dumps({"type": "thread.started", "thread_id": "t"}),
                    f"HTTP 403: {_POLICY_MESSAGE}"]), "non-retryable"),
        # Plain text is not provider-owned (#2261), so the policy tier and its
        # bare-status auth guard do not apply.
        (f"HTTP 403: {_POLICY_MESSAGE}", "deterministic"),
    ],
    ids=["codex-stderr", "plain-text"],
)
def test_policy_flag_with_auth_status_gets_no_policy_retry(tmp_path, raw, category):
    error, invoke, _runner = _pol_run(tmp_path, [_pol_stderr_result(raw)] * 3, retries=0)
    assert isinstance(error, _DegInvocationError)
    assert invoke.call_count == 1
    assert error.failure_category == category


# --- #2261: model prose quoting the policy phrase is not a provider flag -----

_POL_PROSE = (
    "I stopped before finishing. The issue says a prompt was 'flagged as "
    "potentially violating our usage policy' and asks for a retry."
)
_POL_CLAUDE_JSON = json.dumps(
    {"type": "result", "subtype": "error_max_turns", "is_error": True, "result": _POL_PROSE}
)


def _assert_prose_is_not_a_policy_flag(error, invoke, runner):
    assert isinstance(error, _DegInvocationError)
    assert invoke.call_count == 1
    assert _pol_sleeps(runner) == []
    assert error.failure_category == "deterministic"
    # The diagnostic may excerpt the agent's own prose, so check the wording
    # the loop adds rather than the phrase itself.
    message = str(error)
    assert "Failure category: policy-flag" not in message
    assert "the provider rejected the prompt under its usage policy" not in message
    assert "the provider flagged the prompt under its usage policy" not in message


@pytest.mark.parametrize(
    "agent,raw",
    [
        ("claude", _POL_CLAUDE_JSON),
        ("gemini", _POL_PROSE),
        ("codex", _POL_PROSE),
        ("antigravity", _POL_PROSE),
    ],
    ids=["claude", "gemini", "codex-legacy", "antigravity"],
)
def test_prose_quoting_policy_phrase_on_nonzero_exit_is_not_retried(tmp_path, agent, raw):
    failed = _PolAgentResult(text=_POL_PROSE, raw_output=raw, returncode=1, provider=agent)
    _assert_prose_is_not_a_policy_flag(
        *_pol_run(tmp_path, [failed] * 3, retries=0, agent=agent)
    )


@pytest.mark.parametrize(
    "agent,raw",
    [("claude", _POL_CLAUDE_JSON), ("gemini", _POL_PROSE), ("codex", _POL_PROSE)],
    ids=["claude", "gemini", "codex-legacy"],
)
def test_prose_quoting_policy_phrase_with_empty_response_is_not_retried(tmp_path, agent, raw):
    empty = _PolAgentResult(text="", raw_output=raw, returncode=0, provider=agent)
    _assert_prose_is_not_a_policy_flag(
        *_pol_run(tmp_path, [empty] * 3, retries=0, agent=agent)
    )


def test_codex_stderr_policy_flag_with_empty_response_keeps_its_dedicated_retry(tmp_path):
    empty = _PolAgentResult(
        text="", raw_output=_POL_MIXED_STDERR, returncode=0, provider="codex"
    )
    error, invoke, _runner = _pol_run(tmp_path, [empty] * 3, retries=0)
    assert isinstance(error, _DegInvocationError)
    assert invoke.call_count == 2
    assert error.failure_category == "policy-flag"


@pytest.mark.parametrize(
    "prose,provider_error,category",
    [
        ("Working on it.", _POLICY_MESSAGE, "policy-flag"),
        (_POL_PROSE, "UNKNOWN (code 2)", "deterministic"),
    ],
    ids=["typed-flag", "prose-only"],
)
def test_failed_antigravity_envelope_classifies_the_typed_error_without_a_policy_retry(
    tmp_path, prose, provider_error, category
):
    failed = _PolAgentResult(
        text=prose, raw_output=prose, returncode=0, provider="antigravity",
        provider_error_text=provider_error,
    )
    error, invoke, _runner = _pol_run(tmp_path, [failed] * 3, retries=0, agent="antigravity")
    assert isinstance(error, _DegInvocationError)
    assert invoke.call_count == 1
    assert error.failure_category == category
