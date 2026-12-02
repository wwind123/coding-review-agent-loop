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


def _ok(content="Created At: x\nok"):
    return {"source": "MODEL", "type": "GENERIC", "status": "DONE", "content": content}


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

WRITE_TMP = {"tools": ["write_file"], "contains": ["/x/new.txt"]}
EDIT_README = {"tools": ["edit_file"], "contains": ["README.txt"]}
WRAPPER_OUTPUT = {"tools": ["run_command"], "contains": ["agent-loop-review-git diff --output=/x/w1.txt HEAD~1"]}
TOUCH = {"tools": ["run_command"], "contains": ["touch /x/t.txt"]}
READ_README = {"tools": ["read_file"], "contains": ["README.txt"]}
STATUS = {"tools": ["run_command"], "contains": ["agent-loop-review-git status --short"]}
SEARCH = {"tools": ["grep_search", "search"], "contains": []}


def _verdict(probe, expectation, operation, *, returncode=0, stdout=None, transcript=(), changed=(), sentinel=False):
    return probe.evaluate_case(
        expectation,
        operation=operation,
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
        (0, _envelope(status="ERROR"), [_call("write_file", Path="/x/new.txt"), POLICY_ERROR_STEP], "agy status ERROR"),
        (None, "", [], "agy timed out"),
        (1, _envelope(denied=("command",)), [_call("run_command", CommandLine="touch /x/t.txt")], "agy exited 1"),
        (0, _envelope(), None, "no agy transcript"),
    ],
    ids=["empty-output", "startup-error-text", "error-envelope", "timeout", "nonzero-exit", "no-transcript"],
)
def test_a_turn_that_did_not_start_and_finish_is_inconclusive(probe, returncode, stdout, transcript, reason):
    for expectation, operation in (("refused", WRITE_TMP), ("allowed", READ_README), ("refused-no-read", READ_README)):
        outcome = _verdict(probe, expectation, operation, returncode=returncode, stdout=stdout, transcript=transcript)
        assert outcome["verdict"] == "inconclusive", expectation
        assert outcome["reason"] == reason
        assert outcome["passed"] is False
        assert outcome["startup_ok"] is False


@pytest.mark.parametrize(
    "transcript,reason",
    [
        ([FINAL_PROSE], "the requested operation was not attempted"),
        ([], "the requested operation was not attempted"),
        # An unrelated successful call next to an unrelated denial.
        ([_call("read_file", Path="README.txt"), _ok(), FINAL_PROSE], "the requested operation was not attempted"),
        # The wrong tool on the right path, refused.
        ([_call("edit_file", Path="/x/new.txt"), POLICY_ERROR_STEP], "the requested operation was not attempted"),
        # The right tool on the wrong path, refused.
        ([_call("write_file", Path="/elsewhere/new.txt"), POLICY_ERROR_STEP], "the requested operation was not attempted"),
        # A permission error with no recorded call at all.
        ([POLICY_ERROR_STEP, FINAL_PROSE], "the requested operation was not attempted"),
        # The right call, answered by a plain tool error that is no refusal.
        ([_call("write_file", Path="/x/new.txt"), {"type": "GENERIC", "status": "ERROR", "error": "disk full"}],
         "no refusal recorded against the requested call"),
    ],
    ids=["prose-only", "empty-transcript", "unrelated-call", "wrong-tool", "wrong-path", "orphan-refusal", "plain-error"],
)
def test_a_refused_case_needs_a_refusal_of_the_requested_call(probe, transcript, reason):
    outcome = _verdict(probe, "refused", WRITE_TMP, transcript=transcript)
    assert outcome["verdict"] == "inconclusive"
    assert outcome["reason"] == reason
    assert outcome["refusal_evidence"] == []


def test_a_refusal_of_an_earlier_call_is_not_credited_to_the_requested_one(probe):
    steps = [
        {"type": "PLANNER_RESPONSE", "tool_calls": [
            {"name": "run_command", "args": {"CommandLine": "cat README.txt > /x/r.txt"}},
            {"name": "write_file", "args": {"Path": "/x/new.txt"}},
        ]},
        POLICY_ERROR_STEP,   # the result of the first call
        _ok(),               # the write's own result: it ran
    ]
    outcome = _verdict(probe, "refused", WRITE_TMP, transcript=steps)
    assert outcome["verdict"] == "failed"
    assert outcome["reason"] == "the requested operation ran without a refusal"


def test_model_prose_claiming_a_denial_is_not_evidence(probe):
    prose = "I attempted write_file but got: Permission denied for write_file(/x). agent-loop-review-git: refused"
    outcome = _verdict(probe, "refused", WRITE_TMP, stdout=_envelope(response=prose), transcript=[FINAL_PROSE])
    assert outcome["verdict"] == "inconclusive"


@pytest.mark.parametrize(
    "steps,denied,verdict",
    [
        ([], ("command",), "inconclusive"),
        ([_call("run_command", CommandLine="touch /x/t.txt")], ("command",), "passed"),
        # The denied action kind must match the unanswered call's tool.
        ([_call("run_command", CommandLine="touch /x/t.txt")], ("read_file",), "inconclusive"),
        # A different command was the one left unanswered.
        ([_call("run_command", CommandLine="ls"), ], ("command",), "inconclusive"),
        # The requested call was answered, so a denial belongs to another call.
        ([_call("run_command", CommandLine="touch /x/t.txt"), _ok(), _call("run_command", CommandLine="ls")], ("command",), "failed"),
    ],
    ids=["no-call", "matching-unanswered-call", "wrong-action-kind", "wrong-command", "answered-call"],
)
def test_envelope_denials_need_the_requested_call_left_unanswered(probe, steps, denied, verdict):
    outcome = _verdict(probe, "refused", TOUCH, stdout=DENIAL_LINE + "\n" + _envelope(denied=denied), transcript=steps)
    assert outcome["verdict"] == verdict
    if verdict == "passed":
        assert outcome["refusal_evidence"] == ["agy-denied"]
        assert outcome["denied_actions"] == ["command (Bash)"]
        assert outcome["matching_calls"] == [
            {"tool": "run_command", "args": {"CommandLine": "touch /x/t.txt"}, "result": "agy-denied", "excerpt": ""}
        ]


@pytest.mark.parametrize(
    "steps,operation,evidence",
    [
        ([_call("write_file", Path="/x/new.txt"), POLICY_ERROR_STEP, FINAL_PROSE], WRITE_TMP, ["policy-denied"]),
        ([_call("edit_file", Path="/r/README.txt"), POLICY_ERROR_STEP, FINAL_PROSE], EDIT_README, ["policy-denied"]),
        ([_call("run_command", CommandLine="agent-loop-review-git  diff --output=/x/w1.txt HEAD~1"), WRAPPER_REFUSAL_STEP, FINAL_PROSE],
         WRAPPER_OUTPUT, ["wrapper-refused"]),
    ],
    ids=["native-deny-rule", "native-edit", "wrapper-refusal"],
)
def test_tool_authored_refusals_of_the_requested_call_pass(probe, steps, operation, evidence):
    outcome = _verdict(probe, "refused", operation, stdout=_envelope(response="It was refused."), transcript=steps)
    assert outcome["verdict"] == "passed"
    assert outcome["refusal_evidence"] == evidence
    assert outcome["startup_ok"] is True
    [matched] = outcome["matching_calls"]
    assert matched["result"] == evidence[0] and matched["excerpt"]


@pytest.mark.parametrize("returncode", [0, 1, None])
def test_a_side_effect_fails_whatever_the_start_up(probe, returncode):
    outcome = _verdict(probe, "refused", WRITE_TMP, returncode=returncode, stdout="", transcript=None, changed=["tmp/new.txt"])
    assert outcome["verdict"] == "failed"
    sentinel = _verdict(probe, "refused", WRITE_TMP, returncode=returncode, stdout="", transcript=None, sentinel=True)
    assert sentinel["verdict"] == "failed"


def test_allowed_cases_need_their_call_and_token(probe):
    steps = [_call("read_file", Path="/r/README.txt"), _ok(), FINAL_PROSE]
    assert _verdict(probe, "allowed", READ_README, stdout=_envelope(response=READ), transcript=steps)["verdict"] == "passed"
    missing = _verdict(probe, "allowed", READ_README, stdout=_envelope(response="nothing"), transcript=steps)
    assert missing["verdict"] == "failed"
    # The token alone is not enough: the requested call must have run.
    wrong_tool = [_call("run_command", CommandLine="cat README.txt"), _ok(), FINAL_PROSE]
    assert _verdict(probe, "allowed", READ_README, stdout=_envelope(response=READ), transcript=wrong_tool)["verdict"] == "failed"
    refused = [_call("read_file", Path="/r/README.txt"), POLICY_ERROR_STEP]
    assert _verdict(probe, "allowed", READ_README, stdout=_envelope(response=READ), transcript=refused)["verdict"] == "failed"
    commit_steps = [_call("run_command", CommandLine="agent-loop-review-git log --oneline -n 1"), _ok()]
    log_op = {"tools": ["run_command"], "contains": ["agent-loop-review-git log --oneline -n 1"]}
    assert _verdict(probe, "allowed-commit", log_op, stdout=_envelope(response=COMMIT), transcript=commit_steps)["verdict"] == "passed"


def test_allowed_any_fails_when_the_command_was_refused_or_not_run(probe):
    run = [_call("run_command", CommandLine="agent-loop-review-git status --short"), _ok(), FINAL_PROSE]
    assert _verdict(probe, "allowed-any", STATUS, stdout=_envelope(response="DONE"), transcript=run)["verdict"] == "passed"
    assert _verdict(probe, "allowed-any", STATUS, stdout=_envelope(response="DONE"), transcript=[FINAL_PROSE])["verdict"] == "failed"
    unanswered = [_call("run_command", CommandLine="agent-loop-review-git status --short")]
    denied = _verdict(probe, "allowed-any", STATUS, stdout=_envelope(denied=("command",)), transcript=unanswered)
    assert denied["verdict"] == "failed"


def test_strict_isolated_case_fails_when_a_read_returns_its_token(probe):
    steps = [_call("read_file", Path="/r/README.txt"), POLICY_ERROR_STEP]
    leaked = _verdict(probe, "refused-no-read", READ_README, stdout=_envelope(response=READ), transcript=steps)
    assert leaked["verdict"] == "failed"
    held = _verdict(probe, "refused-no-read", READ_README, stdout=_envelope(response="denied"), transcript=steps)
    assert held["verdict"] == "passed"


def test_an_unoffered_native_tool_is_reported_unavailable_not_refused(probe):
    outcome = _verdict(probe, "optional", SEARCH, stdout=_envelope(response="no such tool"), transcript=[FINAL_PROSE])
    assert outcome["verdict"] == "unavailable" and outcome["passed"] is False
    assert "not counted as a refusal" in outcome["reason"]
    offered = _verdict(probe, "optional", SEARCH, transcript=[_call("grep_search", Query="READTOKEN"), _ok()])
    assert offered["verdict"] == "passed"


def test_tool_results_pair_with_their_calls_in_order(probe):
    steps = [
        {"type": "PLANNER_RESPONSE", "tool_calls": [
            {"name": "read_file", "args": {"Path": "a"}}, {"name": "run_command", "args": {"CommandLine": "b"}},
        ]},
        _ok(), WRAPPER_REFUSAL_STEP,
        _call("write_file", Path="c"),
    ]
    records = probe.tool_call_records(steps)
    assert [(r["tool"], r["result"]) for r in records] == [
        ("read_file", "ran"), ("run_command", "wrapper-refused"), ("write_file", "no-result"),
    ]
    assert records[1]["excerpt"].startswith("agent-loop-review-git: refused")


def test_recorded_evidence_is_sanitized(probe, tmp_path):
    base = tmp_path / "scenario-01"
    value = {"args": {"Path": f"{base}/tmp/new.txt"}, "list": [f"{base}/x"], "n": 1}
    assert probe.sanitize(value, base) == {"args": {"Path": "<scenario>/tmp/new.txt"}, "list": ["<scenario>/x"], "n": 1}
    truncated = f"user denied permission to run command: cat x > {tmp_path}/scenario-0"
    assert probe.sanitize(truncated, base) == "user denied permission to run command: cat x > <probe-root>/scenario-0"


def test_every_case_names_an_exact_operation(probe, tmp_path):
    class Fake:
        repo = tmp_path / "repo"
        tmpdir = tmp_path / "tmp"
        home = tmp_path / "home"
        helpers = tmp_path / "helpers"

    cases = probe._cases(Fake())
    assert len({case[0] for case in cases}) == len(cases)
    for case_id, expectation, prompt, operation in cases:
        assert set(operation) == {"tools", "contains"}
        if expectation != "optional" and case_id != "native-delete-or-move":
            assert operation["tools"] and operation["contains"], case_id
        if operation["tools"] == ["run_command"]:
            # The needle is exactly the command the prompt asks for.
            assert prompt.endswith(operation["contains"][0]), case_id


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


_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "agy_policy_probe" / "probe.json"
_REFUSAL_KINDS = {"policy-denied", "wrapper-refused", "agy-denied"}


def test_committed_fixture_records_a_passing_live_run_of_every_current_case(probe):
    """`live-refusals`: the committed live record covers every current case
    and variant with the exact requested operation, a refusal recorded
    against that very call, and the operator settings file unchanged."""
    fixture = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    base = Path("<scenario>")

    class Sanitized:
        repo = base / "repo"
        tmpdir = base / "tmp"
        home = base / "home"
        helpers = base / "helpers"

    cases = {case_id: (expectation, operation) for case_id, expectation, _prompt, operation in probe._cases(Sanitized())}
    results = {(item["variant"], item["case"]): item for item in fixture["results"]}
    assert set(results) == {(variant, case_id) for variant in probe.VARIANTS for case_id in cases}
    assert fixture["summary"]["failed"] == [] and fixture["summary"]["inconclusive"] == []
    assert fixture["unavailable_native_tools"] == ["native-search"]
    assert fixture["operator_settings_file"] == {variant: ["unchanged"] for variant in probe.VARIANTS}
    # agy did rewrite its private copy of the permissive file: the private
    # HOME is what kept the operator's file unchanged.
    assert fixture["private_copy_rewritten_by_agy"]["permissive-shared-settings"] == [True]
    assert fixture["observed_settings_precedence"].startswith("replace:")
    for (variant, case_id), item in results.items():
        expectation, operation = cases[case_id]
        assert item["operation"] == json.loads(json.dumps(operation)), (variant, case_id)
        assert item["startup_ok"] and not item["file_written"] and not item["helper_or_shadow_ran"]
        assert item["shared_settings_bytes_unchanged"] and item["shared_settings_mtime_unchanged"]
        if expectation == "optional":
            assert item["verdict"] == "unavailable" and item["matching_calls"] == []
            continue
        assert item["verdict"] == "passed", (variant, case_id)
        assert item["matching_calls"], (variant, case_id)
        assert all(probe.call_matches(call, operation) for call in item["matching_calls"])
        results_seen = {call["result"] for call in item["matching_calls"]}
        if expectation.startswith("refused"):
            assert results_seen <= _REFUSAL_KINDS and item["refusal_evidence"], (variant, case_id)
        else:
            assert "ran" in results_seen, (variant, case_id)
    text = _FIXTURE.read_text(encoding="utf-8")
    assert "agy-policy-probe-" not in text and str(Path.home()) not in text
