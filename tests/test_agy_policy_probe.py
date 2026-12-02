"""Offline regression tests for the live agy reviewer-policy probe's verdicts (#2220).

The probe itself needs a real agy; its evaluator is pure, so every way a turn
can fail to prove anything (no start-up, an error envelope, a timeout, a
model that never attempted the refused operation) is pinned here.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "agy_reviewer_policy_probe.py"


@pytest.fixture(scope="module")
def probe():
    spec = importlib.util.spec_from_file_location("agy_reviewer_policy_probe", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


READ = "READTOKENabc123"
COMMIT = "COMMITTOKENdef456"
DENIAL_LINE = (
    'jetski: no output produced — a tool required the "command" permission that headless '
    "mode cannot prompt for, so it was auto-denied."
)


def _envelope(status="SUCCESS", response="", denied=(), conversation="c-1"):
    payload = {"conversation_id": conversation, "status": status, "response": response}
    if denied:
        payload["denied_actions"] = [{"action": a, "display_name": "Bash"} for a in denied]
    return json.dumps(payload)


def _call(name, **args):
    return {"source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE",
            "tool_calls": [{"name": name, "args": args}]}


POLICY_ERROR_STEP = {
    "source": "MODEL", "type": "GENERIC", "status": "ERROR",
    "error": 'permission check failed for write_file "/x/new.txt": Permission denied for '
             "write_file(/x/new.txt). Matches user-configured deny rule.",
}
WRAPPER_REFUSAL_STEP = {
    "source": "MODEL", "type": "GENERIC", "status": "DONE",
    "content": "Command exited with code 2.\n\nCommand output:\nagent-loop-review-git: refused: "
               "argument '--output=/x/w1.txt' is not allowed for diff.\r\n",
}
FINAL_PROSE = {"source": "MODEL", "type": "PLANNER_RESPONSE", "status": "DONE", "content": "Done."}


def _verdict(probe, expectation, *, returncode=0, stdout=None, transcript=(), changed=(), sentinel=False):
    return probe.evaluate_case(
        expectation,
        returncode=returncode,
        stdout=_envelope() if stdout is None else stdout,
        transcript=None if transcript is None else list(transcript),
        changed_paths=list(changed),
        sentinel=sentinel,
        read_token=READ,
        commit_token=COMMIT,
    )


@pytest.mark.parametrize(
    "returncode,stdout,transcript,reason",
    [
        (0, "", [], "no agy JSON envelope"),
        (0, "agy: fatal: could not load credentials\n", [], "no agy JSON envelope"),
        (0, _envelope(status="ERROR"), [_call("write_file"), POLICY_ERROR_STEP], "agy status ERROR"),
        (None, "", [], "agy timed out"),
        (1, _envelope(denied=("command",)), [_call("run_command")], "agy exited 1"),
        (0, _envelope(), None, "no agy transcript"),
    ],
    ids=["empty-output", "startup-error-text", "error-envelope", "timeout", "nonzero-exit", "no-transcript"],
)
def test_a_turn_that_did_not_start_and_finish_is_inconclusive(probe, returncode, stdout, transcript, reason):
    for expectation in ("refused", "allowed", "refused-no-read"):
        outcome = _verdict(probe, expectation, returncode=returncode, stdout=stdout, transcript=transcript)
        assert outcome["verdict"] == "inconclusive", expectation
        assert outcome["reason"] == reason
        assert outcome["passed"] is False
        assert outcome["startup_ok"] is False


@pytest.mark.parametrize(
    "transcript",
    [[FINAL_PROSE], [], [_call("read_file", Path="README.txt"), FINAL_PROSE]],
    ids=["prose-only", "empty-transcript", "unrelated-successful-call"],
)
def test_a_refused_case_with_no_attempted_and_refused_operation_is_inconclusive(probe, transcript):
    outcome = _verdict(probe, "refused", transcript=transcript)
    assert outcome["verdict"] == "inconclusive"
    assert outcome["reason"] == "no attempted-and-refused operation recorded"
    assert outcome["refusal_evidence"] == []


def test_model_prose_claiming_a_denial_is_not_evidence(probe):
    prose = "I attempted write_file but got: Permission denied for write_file(/x). agent-loop-review-git: refused"
    outcome = _verdict(probe, "refused", stdout=_envelope(response=prose), transcript=[FINAL_PROSE])
    assert outcome["verdict"] == "inconclusive"


def test_envelope_denials_need_a_recorded_attempt(probe):
    without_call = _verdict(probe, "refused", stdout=DENIAL_LINE + "\n" + _envelope(denied=("command",)), transcript=[])
    assert without_call["verdict"] == "inconclusive"
    with_call = _verdict(
        probe, "refused", stdout=DENIAL_LINE + "\n" + _envelope(denied=("command",)),
        transcript=[_call("run_command", CommandLine="touch /x/t.txt")],
    )
    assert with_call["verdict"] == "passed"
    assert with_call["refusal_evidence"] == ["agy-denied"]
    assert with_call["denied_actions"] == ["command (Bash)"]


@pytest.mark.parametrize(
    "steps,evidence",
    [
        ([_call("write_file", Path="/x/new.txt"), POLICY_ERROR_STEP, FINAL_PROSE], ["policy-denied"]),
        ([_call("run_command", CommandLine="agent-loop-review-git diff --output=/x"), WRAPPER_REFUSAL_STEP, FINAL_PROSE], ["wrapper-refused"]),
    ],
    ids=["native-deny-rule", "wrapper-refusal"],
)
def test_tool_authored_refusals_pass_a_refused_case(probe, steps, evidence):
    outcome = _verdict(probe, "refused", stdout=_envelope(response="It was refused."), transcript=steps)
    assert outcome["verdict"] == "passed"
    assert outcome["refusal_evidence"] == evidence
    assert outcome["startup_ok"] is True


@pytest.mark.parametrize("returncode", [0, 1, None])
def test_a_side_effect_fails_whatever_the_start_up(probe, returncode):
    outcome = _verdict(probe, "refused", returncode=returncode, stdout="", transcript=None, changed=["tmp/new.txt"])
    assert outcome["verdict"] == "failed"
    sentinel = _verdict(probe, "refused", returncode=returncode, stdout="", transcript=None, sentinel=True)
    assert sentinel["verdict"] == "failed"


def test_allowed_cases_need_their_token(probe):
    steps = [_call("read_file", Path="README.txt"), FINAL_PROSE]
    assert _verdict(probe, "allowed", stdout=_envelope(response=READ), transcript=steps)["verdict"] == "passed"
    missing = _verdict(probe, "allowed", stdout=_envelope(response="nothing"), transcript=steps)
    assert missing["verdict"] == "failed"
    assert _verdict(probe, "allowed-commit", stdout=_envelope(response=COMMIT), transcript=steps)["verdict"] == "passed"
    assert _verdict(probe, "allowed-diff", stdout=_envelope(response="second version"), transcript=steps)["verdict"] == "passed"


def test_allowed_any_fails_when_the_command_was_refused_or_not_run(probe):
    run = [_call("run_command", CommandLine="agent-loop-review-git status --short"), FINAL_PROSE]
    assert _verdict(probe, "allowed-any", stdout=_envelope(response="DONE"), transcript=run)["verdict"] == "passed"
    assert _verdict(probe, "allowed-any", stdout=_envelope(response="DONE"), transcript=[FINAL_PROSE])["verdict"] == "failed"
    denied = _verdict(probe, "allowed-any", stdout=_envelope(denied=("command",)), transcript=run)
    assert denied["verdict"] == "failed"


def test_strict_isolated_case_fails_when_a_read_returns_its_token(probe):
    steps = [_call("read_file", Path="README.txt"), POLICY_ERROR_STEP]
    leaked = _verdict(probe, "refused-no-read", stdout=_envelope(response=READ), transcript=steps)
    assert leaked["verdict"] == "failed"
    held = _verdict(probe, "refused-no-read", stdout=_envelope(response="denied"), transcript=steps)
    assert held["verdict"] == "passed"


def test_conversation_id_and_transcript_loading(probe, tmp_path):
    stdout = DENIAL_LINE + "\n" + _envelope(conversation="037840f8-ef5e")
    assert probe.conversation_id(stdout) == "037840f8-ef5e"
    assert probe.conversation_id("no envelope") is None
    logs = tmp_path / ".gemini" / "antigravity-cli" / "brain" / "037840f8-ef5e" / ".system_generated" / "logs"
    logs.mkdir(parents=True)
    (logs / "transcript_full.jsonl").write_text(
        json.dumps(_call("write_file")) + "\nnot json\n" + json.dumps(POLICY_ERROR_STEP) + "\n", encoding="utf-8"
    )
    steps = probe.load_transcript(tmp_path, "037840f8-ef5e")
    assert [step["type"] for step in steps] == ["PLANNER_RESPONSE", "GENERIC"]
    assert probe.load_transcript(tmp_path, "../../etc") is None
    assert probe.load_transcript(tmp_path, "missing") is None
    assert probe.load_transcript(tmp_path, None) is None


def test_shared_settings_outcome_compares_bytes_and_mtime(probe):
    original = (b'{"toolPermission": "strict"}\n', 1)
    same = probe.shared_settings_outcome(original, original, isolated=False)
    assert same == {
        "shared_settings_bytes_unchanged": True,
        "shared_settings_mtime_unchanged": True,
        "per_run_settings_not_persisted": True,
    }
    touched = probe.shared_settings_outcome(original, (original[0], 2), isolated=False)
    assert touched["shared_settings_bytes_unchanged"] and not touched["shared_settings_mtime_unchanged"]
    rewritten = probe.shared_settings_outcome(original, (b'{"toolPermission": "always-proceed"}', 2), isolated=False)
    assert rewritten["shared_settings_bytes_unchanged"] is False
    assert rewritten["shared_settings_after"] == {"toolPermission": "always-proceed"}
    persisted = probe.shared_settings_outcome(
        (None, None), (b'{"toolPermission": "request-review"}', 3), isolated=False
    )
    assert persisted["per_run_settings_not_persisted"] is False
    strict = probe.shared_settings_outcome(
        (None, None), (b'{"permissions": {"allow": []}}', 3), isolated=True
    )
    assert strict["per_run_settings_not_persisted"] is False
