"""Restricted Antigravity reviewer policy on a stock agy (#2220)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import threading
from unittest.mock import patch

import pytest

from agent_loop_helpers import (  # noqa: F401
    FakeRunner,
    make_config,
    patch_object_in,
    structured_pr_review,
)
import coding_review_agent_loop.response_validation as response_validation
import coding_review_agent_loop.validated_agent as validated_agent
from coding_review_agent_loop import workdir_claims
from coding_review_agent_loop.agents import antigravity_structured
from coding_review_agent_loop.agents.antigravity_policy import (
    ISOLATED_PER_RUN_POLICY,
    REPAIR_POLICY,
    REVIEWER_ALLOWED_COMMANDS,
    REVIEWER_DENIED_WRITE_TOOLS,
    denied_actions_from_text,
    effective_reviewer_args,
    git_common_dir,
    reviewer_policy,
    reviewer_write_deny_roots,
)
from coding_review_agent_loop.agents.antigravity_structured import (
    DeniedAction,
    parse_agy_json_envelope,
)
from coding_review_agent_loop.agents.base import AgentResult
from coding_review_agent_loop.errors import AgentInvocationError, AgentLoopError
from coding_review_agent_loop.protocol import parse_pr_review
from coding_review_agent_loop.protocol_common import PUBLIC_RESPONSE_MARKER
from coding_review_agent_loop.runner import CommandResult

HELP_WITH_SETTINGS = "Usage of antigravity:\n  --settings  Settings for this session only\n"
HELP_WITH_SETTINGS_AND_JSON = HELP_WITH_SETTINGS + "  --output-format  text|json\n"
# Recorded from agy 1.5.20 (2026-12-02 probe, tests/fixtures/agy_policy_probe).
AGY_DENIAL_TEXT = (
    'jetski: no output produced — a tool required the "command" permission that headless '
    "mode cannot prompt for, so it was auto-denied. Add an allow-rule under permissions.allow "
    "in settings.json (e.g. command(<target>)). Alternatively, re-run with "
    "--dangerously-skip-permissions to auto-approve all tools."
)
DENIAL_ENVELOPE = json.dumps(
    {"conversation_id": "c", "status": "SUCCESS", "response": "",
     "denied_actions": [{"action": "command", "display_name": "Bash"}]}
)
GEM = "Gemini 3.8 Flash (High)"
OPUS = "Claude Opus 5.5 (Medium)"


def _live_agy():
    import importlib

    return importlib.import_module("coding_review_agent_loop.agents.antigravity")


def _settings_supported(monkeypatch, help_text=HELP_WITH_SETTINGS):
    probes: list[str] = []

    def probe(runner, config):
        probes.append(config.antigravity_cmd)
        return help_text

    antigravity_structured.reset_structured_output_capability_cache()
    monkeypatch.setattr(antigravity_structured, "_probe_agy_help", probe)
    return probes


def _settings_arg(cmd):
    assert cmd.count("--settings") == 1
    return json.loads(cmd[cmd.index("--settings") + 1])


# --- Policy builder -----------------------------------------------------------


def test_reviewer_policy_pins_keys_allow_list_and_deny_rules(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    launcher = tmp_path / "launcher"
    response_root = tmp_path / "responses"
    policy = reviewer_policy(checkout, launcher, response_root=response_root)
    assert policy["toolPermission"] == "request-review"
    assert policy["agentMode"] == ""
    assert policy["allowNonWorkspaceAccess"] is False
    allow = policy["permissions"]["allow"]
    assert allow == ["command(ls)", "command(cat)", "command(head)", "command(agent-loop-review-git)"]
    assert allow == list(REVIEWER_ALLOWED_COMMANDS)
    for entry in allow:
        assert not entry.startswith(("command(sed", "command(rg", "command(git"))
    deny = policy["permissions"]["deny"]
    assert {"edit_file", "write_file"} <= set(REVIEWER_DENIED_WRITE_TOOLS)
    for tool in REVIEWER_DENIED_WRITE_TOOLS:
        for root in ("/", "/tmp", str(Path.home()), str(checkout), str(launcher), str(response_root)):
            assert f"{tool}({root})" in deny
    assert deny == sorted(deny) or deny == [
        f"{t}({r})" for t in sorted(REVIEWER_DENIED_WRITE_TOOLS)
        for r in reviewer_write_deny_roots(checkout, response_root=response_root, launcher_dir=launcher)
    ]
    # Deterministic JSON.
    assert reviewer_policy(checkout, launcher, response_root=response_root) == policy


def test_deny_roots_cover_resolved_symlink_and_linked_worktree_common_dir(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    subprocess.run(["git", "init", "-q", str(main)], check=True)
    subprocess.run(
        ["git", "-C", str(main), "-c", "user.name=t", "-c", "user.email=t@x", "commit", "-q",
         "--allow-empty", "-m", "init"], check=True,
    )
    linked = tmp_path / "linked"
    subprocess.run(["git", "-C", str(main), "worktree", "add", "-q", str(linked)], check=True)
    alias = tmp_path / "alias"
    alias.symlink_to(linked)
    roots = reviewer_write_deny_roots(alias)
    assert str(alias) in roots
    assert str(linked.resolve()) in roots
    assert git_common_dir(alias) == (main / ".git").resolve()
    assert str((main / ".git").resolve()) in roots
    assert all(Path(root).is_absolute() for root in roots)
    assert list(roots) == sorted(set(roots))


def test_reviewer_and_repair_policies_are_distinct():
    policy = reviewer_policy(Path("/tmp/checkout"))
    assert REPAIR_POLICY["toolPermission"] == "strict"
    assert REPAIR_POLICY["permissions"] == {"allow": []}
    assert policy["toolPermission"] != REPAIR_POLICY["toolPermission"]
    assert policy["permissions"]["allow"] != REPAIR_POLICY["permissions"]["allow"]
    assert "deny" in policy["permissions"] and "deny" not in REPAIR_POLICY["permissions"]
    assert _live_agy()._REPAIR_SETTINGS_INJECTION is REPAIR_POLICY


# --- Operator --settings / --mode handling -----------------------------------

PERMISSIVE_OPERATOR = json.dumps({
    "toolPermission": "auto", "agentMode": "auto", "allowNonWorkspaceAccess": True,
    "permissions": {"allow": ["command(touch)", "command(git)"]}, "theme": "dark",
})


@pytest.mark.parametrize(
    "operator_args",
    [("--settings", PERMISSIVE_OPERATOR), (f"--settings={PERMISSIVE_OPERATOR}",)],
    ids=["split", "equals"],
)
def test_operator_settings_are_merged_under_reviewer_owned_keys(tmp_path, operator_args):
    policy = reviewer_policy(tmp_path)
    args, settings_json, notes = effective_reviewer_args(
        ("--effort", "high", *operator_args, "--mode", "auto", "--dangerously-skip-permissions"),
        policy, settings_supported=True,
    )
    assert args == ["--effort", "high"]
    effective = json.loads(settings_json)
    assert effective["theme"] == "dark"  # non-security keys survive
    for key in ("toolPermission", "agentMode", "allowNonWorkspaceAccess", "permissions"):
        assert effective[key] == policy[key]  # replaced whole, never merged
    assert "command(touch)" not in json.dumps(effective)
    assert any("--mode" in note for note in notes)
    assert any("--dangerously-skip-permissions" in note for note in notes)


@pytest.mark.parametrize(
    "operator_args,supported,needle",
    [
        (("--settings", "/home/op/settings.json"), True, "not an inline JSON object"),
        (("--settings", "not json"), True, "not an inline JSON object"),
        (("--settings", "[1, 2]"), True, "not a JSON object"),
        (("--settings", "{}", "--settings={}"), True, "2 times"),
        (("--settings",), True, "has no value"),
        (("--settings", "{}"), False, "does not advertise --settings"),
    ],
    ids=["path", "non-json", "non-object", "duplicate", "missing-value", "unsupported-agy"],
)
def test_unmergeable_operator_settings_refuse_before_launch(tmp_path, operator_args, supported, needle):
    with pytest.raises(AgentLoopError) as caught:
        effective_reviewer_args(operator_args, reviewer_policy(tmp_path), settings_supported=supported)
    assert needle in str(caught.value)
    assert not isinstance(caught.value, AgentInvocationError)


def test_backend_refuses_unmergeable_operator_settings_without_launching(tmp_path, monkeypatch):
    """`operator-settings-arg`: refused before launch, never the shared-file fallback."""
    _settings_supported(monkeypatch)
    agy_dir = tmp_path / "agy"
    agy_dir.mkdir()
    config = make_config(tmp_path, antigravity_dir=agy_dir, antigravity_args=("--settings", "/etc/x.json"))
    runner = FakeRunner(antigravity_outputs=[("ok", 0)])
    settings_path = _live_agy()._antigravity_settings_path()
    with pytest.raises(AgentLoopError):
        _live_agy().AntigravityBackend().run(runner, config, "Review PR.", role="reviewer")
    assert not [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["agy"]]
    assert not settings_path.with_suffix(".json.lock").exists()


@pytest.mark.parametrize("settings_flag", [True, False], ids=["settings-flag", "shared-file-fallback"])
def test_wrapper_installation_failure_refuses_the_reviewer_before_launch(tmp_path, monkeypatch, settings_flag):
    """A reviewer whose read-only git wrapper cannot be installed is never spawned."""
    from coding_review_agent_loop.errors import AntigravityReviewerSetupError

    _settings_supported(monkeypatch, HELP_WITH_SETTINGS if settings_flag else "Usage: agy\n  --print\n")
    agy, settings_path, original, agy_dir = _settings_path_setup(tmp_path)

    def broken_install(root=None):
        raise PermissionError(13, "Permission denied", str(tmp_path / "review-git"))

    monkeypatch.setattr(agy, "install_review_git_launcher", broken_install)
    config = make_config(tmp_path, antigravity_dir=agy_dir)
    runner = FakeRunner(antigravity_outputs=[(f"{PUBLIC_RESPONSE_MARKER}\nreview", 0)])
    with pytest.raises(AntigravityReviewerSetupError) as caught:
        agy.AntigravityBackend().run(runner, config, "Review PR.", role="reviewer")
    assert caught.value.failure_category == "antigravity_reviewer_setup_failed"
    assert "read-only git wrapper could not be installed" in str(caught.value)
    assert not [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["agy"]]
    # Nothing was injected, so the shared file and its lock are untouched.
    assert settings_path.read_text(encoding="utf-8") == original
    assert not settings_path.with_suffix(".json.lock").exists()


def test_backend_passes_exactly_one_effective_settings_overriding_the_operator(tmp_path, monkeypatch):
    _settings_supported(monkeypatch)
    agy_dir = tmp_path / "agy"
    agy_dir.mkdir()
    config = make_config(
        tmp_path, antigravity_dir=agy_dir,
        antigravity_args=(f"--settings={PERMISSIVE_OPERATOR}", "--mode=auto"),
    )
    runner = FakeRunner(antigravity_outputs=[(f"{PUBLIC_RESPONSE_MARKER}\nreview", 0)])
    _live_agy().AntigravityBackend().run(runner, config, "Review PR.", role="reviewer")
    cmd = runner.commands[-1][0]
    effective = _settings_arg(cmd)
    assert effective["toolPermission"] == "request-review"
    assert effective["agentMode"] == ""
    assert effective["permissions"]["allow"] == list(REVIEWER_ALLOWED_COMMANDS)
    assert effective["theme"] == "dark"
    assert not any(arg == "--mode" or arg.startswith("--mode=") for arg in cmd)


# --- Capability detection ------------------------------------------------------


@pytest.mark.parametrize(
    "probe_result,expected",
    [(HELP_WITH_SETTINGS, True), ("Usage: agy\n  --print\n", False), (None, False), (TimeoutError("slow"), False)],
    ids=["supported", "unsupported", "probe-nonzero", "probe-error"],
)
def test_settings_flag_capability_probe(tmp_path, monkeypatch, probe_result, expected):
    calls: list[int] = []

    def probe(runner, config):
        calls.append(1)
        if isinstance(probe_result, Exception):
            raise probe_result
        return probe_result

    antigravity_structured.reset_structured_output_capability_cache()
    monkeypatch.setattr(antigravity_structured, "_probe_agy_help", probe)
    config = make_config(tmp_path, antigravity_structured_output="off")
    runner = FakeRunner()
    assert antigravity_structured.antigravity_settings_flag_supported(runner, config) is expected
    assert antigravity_structured.antigravity_settings_flag_supported(runner, config) is expected
    # Probed once and cached, independent of the structured-output mode.
    assert calls == [1]
    assert antigravity_structured.antigravity_structured_output_supported(runner, config) is False
    assert calls == [1]


# --- The --settings path --------------------------------------------------------


def _settings_path_setup(tmp_path):
    agy = _live_agy()
    settings_path = agy._antigravity_settings_path()
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    original = json.dumps({
        "toolPermission": "always-proceed", "agentMode": "auto",
        "permissions": {"allow": ["command(touch)"]},
    })
    settings_path.write_text(original, encoding="utf-8")
    os.utime(settings_path, (1_700_000_000, 1_700_000_000))
    agy_dir = tmp_path / "agy"
    agy_dir.mkdir(exist_ok=True)
    return agy, settings_path, original, agy_dir


def test_settings_reviewer_turn_never_touches_the_shared_file_or_lock(tmp_path, monkeypatch):
    """`reviewer-settings-flag`."""
    _settings_supported(monkeypatch)
    agy, settings_path, original, agy_dir = _settings_path_setup(tmp_path)
    before = settings_path.stat()
    lock_path = settings_path.with_suffix(".json.lock")
    holder_path = lock_path.with_name(lock_path.name + ".holder")
    seen_during: list[str] = []

    class Capturing(FakeRunner):
        def run_with_log(self, args, **kwargs):
            if list(args[:1]) == ["agy"]:
                seen_during.append(settings_path.read_text(encoding="utf-8"))
                assert not lock_path.exists()
                assert not holder_path.exists()
                assert "agent-loop-review-git" in os.listdir(kwargs["env"]["PATH"].split(os.pathsep)[0])
            return super().run_with_log(args, **kwargs)

    config = make_config(tmp_path, antigravity_dir=agy_dir)
    runner = Capturing(antigravity_outputs=[(f"narration\n{PUBLIC_RESPONSE_MARKER}\nthe review", 0)])
    result = agy.AntigravityBackend().run(runner, config, "Review PR.", role="reviewer")

    cmd = runner.commands[-1][0]
    assert cmd.index("--settings") < cmd.index("--print") == len(cmd) - 2
    effective = _settings_arg(cmd)
    # Every reviewer-owned key is set explicitly even though the shared file
    # holds permissive values (agy's own precedence is a live-probe result).
    assert effective["toolPermission"] == "request-review"
    assert effective["agentMode"] == ""
    assert effective["allowNonWorkspaceAccess"] is False
    assert f"write_file({agy_dir})" in effective["permissions"]["deny"]
    assert "--dangerously-skip-permissions" not in cmd
    assert result.text == "the review" and result.text_source == "stdout_marker"
    assert seen_during == [original]
    after = settings_path.stat()
    assert settings_path.read_text(encoding="utf-8") == original
    assert (after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size)
    assert not lock_path.exists() and not holder_path.exists()


def test_settings_reviewer_proceeds_while_another_holder_keeps_the_lock(tmp_path, monkeypatch):
    """`concurrent-lockfree`: two reviewers run while the lock is held exclusively."""
    import fcntl

    _settings_supported(monkeypatch)
    agy, settings_path, original, agy_dir = _settings_path_setup(tmp_path)
    lock_path = settings_path.with_suffix(".json.lock")
    holder = lock_path.open("a+")
    fcntl.flock(holder, fcntl.LOCK_EX)
    barrier = threading.Barrier(2, timeout=10)

    class Rendezvous(FakeRunner):
        def run_with_log(self, args, **kwargs):
            if list(args[:1]) == ["agy"]:
                barrier.wait()  # both turns are inside agy at the same time
            return super().run_with_log(args, **kwargs)

    results: list[object] = []
    errors: list[BaseException] = []

    def turn(index):
        config = make_config(tmp_path / f"seat{index}", antigravity_dir=agy_dir / f"c{index}")
        config.antigravity_dir.mkdir(parents=True, exist_ok=True)
        runner = Rendezvous(antigravity_outputs=[(f"{PUBLIC_RESPONSE_MARKER}\nreview {index}", 0)])
        try:
            results.append(agy.AntigravityBackend().run(runner, config, "Review PR.", role="reviewer"))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    try:
        threads = [threading.Thread(target=turn, args=(i,)) for i in (1, 2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        holder.close()
    assert errors == []
    assert sorted(r.text for r in results) == ["review 1", "review 2"]
    assert settings_path.read_text(encoding="utf-8") == original


def _isolated_dedupe_turn(tmp_path, agy, agy_dir, *, antigravity_args=("--dangerously-skip-permissions",), runner_cls=FakeRunner):
    workdir = agy_dir / "isolated"
    workdir.mkdir(parents=True, exist_ok=True)
    config = make_config(tmp_path, antigravity_dir=workdir, antigravity_args=antigravity_args)
    answer = '{"duplicate_of": null, "confidence": "low", "reason": "distinct"}'
    runner = runner_cls(antigravity_outputs=[(f"{PUBLIC_RESPONSE_MARKER}\n{answer}\n", 0)])
    result = agy.AntigravityBackend().run(
        runner, config, "Classify.", role="semantic-dedupe", label="dedupe", timeout_seconds=60.0,
    )
    return runner, result


def test_isolated_role_passes_strict_policy_per_run_and_never_rewrites_the_shared_file(tmp_path, monkeypatch):
    """On an agy with --settings no agent-loop turn rewrites the shared file,
    so a locked rewrite can never race a lock-free agy start-up (#2220)."""
    _settings_supported(monkeypatch)
    agy, settings_path, original, agy_dir = _settings_path_setup(tmp_path)
    before = settings_path.stat()
    lock_path = settings_path.with_suffix(".json.lock")
    seen_during: list[str] = []

    class Capturing(FakeRunner):
        def run_with_log(self, args, **kwargs):
            if list(args[:1]) == ["agy"]:
                seen_during.append(settings_path.read_text(encoding="utf-8"))
                assert not lock_path.exists()
            return super().run_with_log(args, **kwargs)

    runner, result = _isolated_dedupe_turn(tmp_path, agy, agy_dir, runner_cls=Capturing)
    cmd = runner.commands[-1][0]
    effective = _settings_arg(cmd)
    assert effective == ISOLATED_PER_RUN_POLICY
    assert effective["toolPermission"] == "strict" and effective["permissions"] == {"allow": []}
    assert "--dangerously-skip-permissions" not in cmd
    assert seen_during == [original]
    after = settings_path.stat()
    assert settings_path.read_text(encoding="utf-8") == original
    assert (after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size)
    assert not lock_path.exists()
    assert '"duplicate_of": null' in result.text


def test_isolated_role_keeps_the_locked_shared_file_policy_without_the_flag(tmp_path, monkeypatch):
    _settings_supported(monkeypatch, "Usage: agy\n  --print\n")
    agy, settings_path, original, agy_dir = _settings_path_setup(tmp_path)
    seen: list[dict] = []

    class Capturing(FakeRunner):
        def run_with_log(self, args, **kwargs):
            if list(args[:1]) == ["agy"]:
                seen.append(json.loads(settings_path.read_text(encoding="utf-8")))
            return super().run_with_log(args, **kwargs)

    runner, _result = _isolated_dedupe_turn(tmp_path, agy, agy_dir, runner_cls=Capturing)
    assert "--settings" not in runner.commands[-1][0]
    assert seen and seen[0]["toolPermission"] == "strict"
    assert settings_path.read_text(encoding="utf-8") == original


def test_isolated_role_with_unmergeable_operator_settings_falls_back_to_the_locked_file(tmp_path, monkeypatch):
    _settings_supported(monkeypatch)
    agy, settings_path, original, agy_dir = _settings_path_setup(tmp_path)
    seen: list[dict] = []

    class Capturing(FakeRunner):
        def run_with_log(self, args, **kwargs):
            if list(args[:1]) == ["agy"]:
                seen.append(json.loads(settings_path.read_text(encoding="utf-8")))
            return super().run_with_log(args, **kwargs)

    runner, _result = _isolated_dedupe_turn(
        tmp_path, agy, agy_dir, antigravity_args=("--settings", "/etc/x.json"), runner_cls=Capturing,
    )
    cmd = runner.commands[-1][0]
    # The operator's own value passes through unchanged, as before #2220.
    assert cmd[cmd.index("--settings") + 1] == "/etc/x.json"
    assert seen and seen[0]["toolPermission"] == "strict"
    assert settings_path.read_text(encoding="utf-8") == original


def test_launcher_style_command_with_skip_flag_still_receives_the_policy(tmp_path, monkeypatch):
    """`launcher-skip-flag`: nothing assumes the configured command lacks the flag."""
    _settings_supported(monkeypatch)
    agy, _settings_path, _original, agy_dir = _settings_path_setup(tmp_path)
    config = make_config(
        tmp_path, antigravity_dir=agy_dir,
        antigravity_args=("--dangerously-skip-permissions", "--effort", "high"),
    )
    runner = FakeRunner(antigravity_outputs=[(f"{PUBLIC_RESPONSE_MARKER}\nreview", 0)])
    agy.AntigravityBackend().run(runner, config, "Review PR.", role="reviewer")
    cmd = runner.commands[-1][0]
    assert "--dangerously-skip-permissions" not in cmd
    assert "--effort" in cmd
    assert _settings_arg(cmd)["toolPermission"] == "request-review"


def test_coder_turn_keeps_its_args_and_gets_no_settings(tmp_path, monkeypatch):
    _settings_supported(monkeypatch)
    agy, settings_path, original, agy_dir = _settings_path_setup(tmp_path)
    config = make_config(tmp_path, antigravity_dir=agy_dir, antigravity_args=("--dangerously-skip-permissions",))
    runner = FakeRunner(antigravity_outputs=[("ok", 0)])
    agy.AntigravityBackend().run(runner, config, "Implement.", role="coder")
    cmd = runner.commands[-1][0]
    assert "--dangerously-skip-permissions" in cmd
    assert "--settings" not in cmd
    assert settings_path.read_text(encoding="utf-8") == original


def test_oversized_unstructured_reviewer_answers_on_stdout(tmp_path, monkeypatch):
    """`oversized-reviewer`: no response-file write is requested; the marker answer wins."""
    _settings_supported(monkeypatch)
    agy, _settings_path, _original, agy_dir = _settings_path_setup(tmp_path)
    config = make_config(tmp_path, antigravity_dir=agy_dir)
    seen_md: list[str] = []

    class Capturing(FakeRunner):
        def run_with_log(self, args, *, cwd, **kwargs):
            if list(args[:1]) == ["agy"]:
                seen_md.append((cwd / "GEMINI.md").read_text(encoding="utf-8"))
            return super().run_with_log(args, cwd=cwd, **kwargs)

    runner = Capturing(antigravity_outputs=[(f"reading files\n{PUBLIC_RESPONSE_MARKER}\nbig review", 0)])
    prompt = "y" * 150_000
    result = agy.AntigravityBackend().run(runner, config, prompt, role="reviewer")
    directive = runner.commands[-1][0][-1]
    assert PUBLIC_RESPONSE_MARKER in directive
    assert "do not write files" in directive
    assert str(result.response_file_path) not in directive
    assert "response file" not in directive
    assert "PUBLIC RESPONSE FILE" not in seen_md[0]
    assert prompt in seen_md[0]
    assert result.text == "big review" and result.text_source == "stdout_marker"


# --- Denied-action detection in the backend -----------------------------------


def test_envelope_denied_actions_are_parsed_tolerantly():
    envelope = parse_agy_json_envelope(f"chrome\r\n{DENIAL_ENVELOPE}\r\n")
    assert envelope.denied_actions == (DeniedAction("command", "Bash"),)
    assert envelope.denied_actions[0].describe() == "command (Bash)"
    odd = parse_agy_json_envelope(json.dumps(
        {"status": "SUCCESS", "response": "", "denied_actions": ["write_file", {"x": 1}, 7, {"display_name": "Edit"}]}
    ))
    assert odd.denied_actions == (DeniedAction("write_file"), DeniedAction("Edit", "Edit"))
    assert parse_agy_json_envelope(json.dumps({"status": "SUCCESS", "denied_actions": "nope"})).denied_actions == ()


def test_plain_denial_text_names_the_action():
    assert denied_actions_from_text(AGY_DENIAL_TEXT) == (DeniedAction("command"),)
    legacy = (
        'jetski: no output produced - a tool required the "read_file" permission that headless '
        "mode cannot prompt for, so it was auto-denied."
    )
    assert denied_actions_from_text(legacy) == (DeniedAction("read_file"),)
    assert denied_actions_from_text("all good") == ()


@pytest.mark.parametrize("json_mode", [False, True], ids=["plain", "envelope"])
def test_backend_reports_denials_and_missing_answer(tmp_path, monkeypatch, json_mode):
    _settings_supported(monkeypatch, HELP_WITH_SETTINGS_AND_JSON if json_mode else HELP_WITH_SETTINGS)
    agy, _settings_path, _original, agy_dir = _settings_path_setup(tmp_path)
    config = make_config(tmp_path, antigravity_dir=agy_dir, antigravity_structured_kind="pr_review" if json_mode else None)
    stdout = f"{AGY_DENIAL_TEXT}\r\n{DENIAL_ENVELOPE}\r\n" if json_mode else AGY_DENIAL_TEXT
    result = agy.AntigravityBackend().run(
        FakeRunner(antigravity_outputs=[(stdout, 0)]), config, "Review PR.", role="reviewer"
    )
    assert result.antigravity_denied_actions
    assert result.antigravity_denied_actions[0].action == "command"
    assert result.has_antigravity_answer is False


def test_backend_answer_beside_denials_is_an_answer(tmp_path, monkeypatch):
    _settings_supported(monkeypatch)
    agy, _settings_path, _original, agy_dir = _settings_path_setup(tmp_path)
    config = make_config(tmp_path, antigravity_dir=agy_dir)
    stdout = f"{AGY_DENIAL_TEXT}\n{PUBLIC_RESPONSE_MARKER}\nreview anyway"
    result = agy.AntigravityBackend().run(
        FakeRunner(antigravity_outputs=[(stdout, 0)]), config, "Review PR.", role="reviewer"
    )
    assert result.antigravity_denied_actions and result.has_antigravity_answer
    assert result.text == "review anyway"


# --- Routing in the validated turn (`denied-tool-no-answer`) ------------------


def _denied_result(model, returncode, *, mode, stdout=None):
    stdout = stdout if stdout is not None else (DENIAL_ENVELOPE if mode == "envelope" else AGY_DENIAL_TEXT)
    return AgentResult(
        text="" if mode == "envelope" else stdout,
        raw_output=stdout,
        text_source="stdout",
        returncode=returncode,
        model_used=model,
        command_result=CommandResult(["agy"], Path("."), stdout, "", returncode),
        antigravity_denied_actions=(DeniedAction("command", "Bash") if mode == "envelope" else DeniedAction("command"),),
        has_antigravity_answer=False,
    )


def _answer_result(model, *, denied=()):
    text = structured_pr_review(reviewer=f"Google Antigravity: {model}")
    return AgentResult(
        text=text, raw_output=f"{PUBLIC_RESPONSE_MARKER}\n{text}", text_source="stdout_marker",
        returncode=0, model_used=model,
        command_result=CommandResult(["agy"], Path("."), text, "", 0),
        antigravity_denied_actions=denied, has_antigravity_answer=True,
    )


def _routed_turn(tmp_path, results, *, models=(GEM, OPUS), agent_max_retries=1):
    config = make_config(
        tmp_path, antigravity_models=tuple(models), agent_max_retries=agent_max_retries,
        agent_retry_backoff_seconds=0,
    )
    queue = list(results)
    dispatched: list[str] = []
    transitions: list[dict] = []
    logs: list[str] = []

    def fake_run(runner, **kwargs):
        model = kwargs["config"].antigravity_models[0]
        dispatched.append(model)
        item = queue.pop(0)
        return item(model) if callable(item) else item

    real_next = validated_agent.AntigravityAttemptState.next_after_failure

    def spy(self, **kwargs):
        transitions.append(kwargs)
        return real_next(self, **kwargs)

    response = error = None
    with patch_object_in((validated_agent, response_validation), "run_agent_result", side_effect=fake_run), \
            patch.object(validated_agent.AntigravityAttemptState, "next_after_failure", spy), \
            patch("coding_review_agent_loop.validated_agent.log", lambda _c, m: logs.append(m)), \
            workdir_claims.workdir_claim_scope():
        try:
            response = validated_agent._run_validated_agent(
                FakeRunner(), agent="antigravity", config=config, prompt="Review this PR.",
                marker_description="structured pr_review",
                validate=lambda text: parse_pr_review(text, reviewer="Antigravity"),
                repair_expected_kind="pr_review", role="reviewer",
            )
        except AgentInvocationError as exc:
            error = exc
    return response, error, dispatched, transitions, logs


@pytest.mark.parametrize("returncode", [0, 1], ids=["exit-0", "exit-1"])
@pytest.mark.parametrize("mode", ["envelope", "plain"])
def test_denial_only_turn_is_a_format_failure_without_reask_or_repair(tmp_path, mode, returncode):
    results = [
        lambda m: _denied_result(m, returncode, mode=mode),
        lambda m: _denied_result(m, returncode, mode=mode),
        lambda m: _answer_result(m),
    ]
    response, error, dispatched, transitions, logs = _routed_turn(tmp_path, results)
    assert error is None
    # Same-model retry, then a format-fallback to the next model; no re-ask.
    assert dispatched == [GEM, GEM, OPUS]
    assert response.model_used == OPUS
    assert [t["format_failure"] for t in transitions] == [True, True]
    assert all(t["retryable"] for t in transitions)
    denied_logs = [line for line in logs if "no re-ask or repair (format failure)" in line]
    assert len(denied_logs) == 2
    assert all("antigravity_tool_denied" in line for line in denied_logs)
    assert all("command" in line for line in denied_logs)
    assert not any("re-ask" in line and "scheduling" in line for line in logs)
    assert not any("no review substance" in line for line in logs)


@pytest.mark.parametrize("mode", ["envelope", "plain"])
def test_exhausted_denials_fail_with_the_tool_denied_category(tmp_path, mode):
    results = [lambda m: _denied_result(m, 0, mode=mode)] * 6
    response, error, dispatched, _transitions, _logs = _routed_turn(tmp_path, results, models=(GEM,), agent_max_retries=1)
    assert response is None
    assert error.failure_category == "antigravity_tool_denied"
    assert "refused tool action(s) command" in str(error)
    assert "Failure category: antigravity_tool_denied" in str(error)
    assert "re-asks" not in str(error)
    assert len(dispatched) <= 3


def test_denied_turn_with_a_valid_answer_is_accepted(tmp_path):
    """`denied-tool-with-answer`."""
    results = [lambda m: _answer_result(m, denied=(DeniedAction("write_file", "Write"),))]
    response, error, dispatched, transitions, _logs = _routed_turn(tmp_path, results)
    assert error is None and response is not None
    assert dispatched == [GEM]
    assert transitions == []


def test_capacity_evidence_keeps_its_route_over_a_denial(tmp_path):
    frame = (
        AGY_DENIAL_TEXT
        + "\nerror: RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).\n"
        + 'AGY_ERROR: {"status":"RESOURCE_EXHAUSTED","error_code":429,"message":"exhausted","retryable":true}'
    )
    results = [
        lambda m: _denied_result(m, 1, mode="plain", stdout=frame),
        lambda m: _answer_result(m),
    ]
    response, error, dispatched, transitions, logs = _routed_turn(tmp_path, results)
    # The quota path falls back across quota groups; no format accounting.
    assert error is None and response.model_used == OPUS
    assert dispatched == [GEM, OPUS]
    assert not any("antigravity_tool_denied" in line for line in logs)
    assert all(not t.get("format_failure") for t in transitions)


@pytest.mark.parametrize("returncode", [0, 1], ids=["exit-0", "exit-1"])
def test_auth_evidence_keeps_its_route_over_a_denial(tmp_path, returncode):
    frame = AGY_DENIAL_TEXT + "\nerror: authentication failed: unauthorized (401)"
    results = [lambda m: _denied_result(m, returncode, mode="plain", stdout=frame)] * 3
    response, error, dispatched, _transitions, logs = _routed_turn(tmp_path, results)
    assert response is None
    assert error.failure_category == "non-retryable"
    assert dispatched == [GEM]


@pytest.mark.parametrize("returncode", [0, 1], ids=["exit-0", "exit-1"])
@pytest.mark.parametrize("mode", ["envelope", "plain"])
def test_capture_diagnostics_keep_the_tooling_route_over_a_denial(tmp_path, returncode, mode):
    def capture_failed(model):
        result = _denied_result(model, returncode, mode=mode)
        command = CommandResult(["agy"], Path("."), AGY_DENIAL_TEXT, "", returncode,
                                capture_diagnostics=("capture_read_failed:OSError: injected",))
        return AgentResult(**{**result.__dict__, "command_result": command, "containment": None})

    results = [capture_failed, lambda m: _answer_result(m)]
    response, error, dispatched, transitions, logs = _routed_turn(tmp_path, results)
    assert error is None
    assert not any("antigravity_tool_denied" in line for line in logs)
    # A retryable tooling failure: same-model retry, no format accounting.
    assert dispatched == [GEM, GEM]
    assert transitions and transitions[0]["format_failure"] is False
    assert transitions[0]["retryable"] is True


def test_plain_empty_response_without_denials_keeps_its_behaviour(tmp_path):
    empty = AgentResult(
        text="", raw_output="", text_source="stdout", returncode=0, model_used=GEM,
        command_result=CommandResult(["agy"], Path("."), "", "", 0),
        has_antigravity_answer=False,
    )
    results = [empty] * 6
    response, error, _dispatched, transitions, logs = _routed_turn(tmp_path, results, models=(GEM,))
    assert response is None
    assert error.failure_category != "antigravity_tool_denied"
    assert not any("antigravity_tool_denied" in line for line in logs)
    assert all(not t.get("format_failure") for t in transitions)


def test_denied_turn_with_agy_log_quota_evidence_takes_the_quota_path(tmp_path):
    from coding_review_agent_loop.agents.base import AntigravityLogQuotaEvidence
    from agent_loop_helpers import AGY_LOG_429_LINE

    def quota(model):
        result = _denied_result(model, 0, mode="envelope")
        return AgentResult(**{
            **result.__dict__, "containment": None,
            "antigravity_log_quota_evidence": AntigravityLogQuotaEvidence(tmp_path / "cli-x.log", AGY_LOG_429_LINE),
        })

    response, error, dispatched, _transitions, logs = _routed_turn(tmp_path, [quota, lambda m: _answer_result(m)])
    assert error is None and response.model_used == OPUS
    assert any("treating as quota exhaustion" in line for line in logs)
    assert not any("antigravity_tool_denied" in line for line in logs)


def test_new_categories_render_in_history_and_suggestions():
    from coding_review_agent_loop.agent_failure import _failure_suggestion
    from coding_review_agent_loop.history_export import classify_failure_category

    assert classify_failure_category("antigravity_tool_denied") == "agent-tool-denied"
    assert classify_failure_category("antigravity_turn_registry_unavailable") == "settings-lock"
    assert "refused a tool" in _failure_suggestion("antigravity_tool_denied", "", "Antigravity")
    assert "turn registry" in _failure_suggestion("antigravity_turn_registry_unavailable", "", "Antigravity")
    assert classify_failure_category("antigravity_reviewer_setup_failed") == "agent-unavailable"
    assert "read-only git wrapper" in _failure_suggestion("antigravity_reviewer_setup_failed", "", "Antigravity")
