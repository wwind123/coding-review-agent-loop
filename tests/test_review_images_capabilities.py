"""Seat identity, unpaid catalog admission and unchanged reviewer boundaries."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_loop_helpers import FakeRunner, make_config
from coding_review_agent_loop import review_images_capabilities as capabilities
from coding_review_agent_loop.agents.registry import run_agent_result
from coding_review_agent_loop.reviewer_seats import ReviewerSeat, SeatAgent
from coding_review_agent_loop.runner import CommandResult
from test_review_images_transport import inputs, claude_events, encode


def setup_config(tmp_path, monkeypatch, provider="claude", *, named=False, mode="default"):
    model = "claude-sonnet-4-6" if provider == "claude" else "gpt-6.1-sol"
    executable = tmp_path / "executable"
    executable.write_text("fixture executable")
    executable.chmod(0o700)
    secondary = "codex" if provider == "claude" else "claude"
    config = make_config(tmp_path, reviewer=(provider, secondary), primary_reviewer=provider,
                         pr_review_policy="primary-then-panel",
                         semantic_followup_backend="codex",
                         agent_permissions=mode,
                         **{f"{provider}_cmd": str(executable), f"{provider}_model": "agent-wide-conflict",
                            f"reviewer_{provider}_model": model,
                            "containment_coder_memory_max": "4G", "containment_reviewer_memory_max": "2G"})
    if named:
        agent = SeatAgent(ReviewerSeat("visual", provider, (model,), "high"), getattr(config, f"{provider}_dir"))
        config = replace(config, reviewer=(agent, secondary), primary_reviewer=agent)
    else:
        agent = provider
    version = "2.1.316 (Claude Code)" if provider == "claude" else "codex-cli 0.166.0"
    checksum = capabilities.EXECUTABLE_DIGESTS["claude-stream-v1" if provider == "claude" else "codex-native-v1"]
    monkeypatch.setattr(capabilities, "executable_identity", lambda _: ((1, 2, 3, 4), checksum))
    calls = []
    real_run = capabilities.subprocess.run
    def probe(args, **kwargs):
        if args != [str(executable), "--version"]:
            return real_run(args, **kwargs)
        calls.append((args, kwargs))
        assert args == [str(executable), "--version"]
        return SimpleNamespace(stdout=(version + "\n").encode(), stderr=b"")
    monkeypatch.setattr(capabilities.subprocess, "run", probe)
    return config, agent, calls


@pytest.mark.parametrize("returncode", [0, 1, None])
@pytest.mark.parametrize("cleanup", ["absent", "process-group", "confirmed", "unconfirmed"])
@pytest.mark.parametrize("provider", ["codex", "claude"])
@pytest.mark.parametrize("named", [False, True])
@pytest.mark.parametrize("mode", ["default", "sandboxed"])
def test_exact_seat_model_effort_permissions_and_reviewer_containment(tmp_path, monkeypatch, provider, named, mode, private_response_tempdir, cleanup, returncode):
    from coding_review_agent_loop import agent_permissions, checkout_verification, worktree_pr_env
    from coding_review_agent_loop import review_images_adapter as adapter
    from coding_review_agent_loop.review_images_transport import acquire_images
    config, agent, probes = setup_config(tmp_path, monkeypatch, provider, named=named, mode=mode)
    capability = capabilities.preflight_images(config)
    snapshot, unused = inputs(provider)
    unused.close()
    images = acquire_images(snapshot, capability, head_sha=snapshot.head_sha,
                            config_digest=snapshot.config_digest, snapshot_digest=snapshot.digest)
    snapshot.close()
    expected = capability.invocation_view
    monkeypatch.setattr(checkout_verification, "verify_checkout", lambda *a, **k: None)
    monkeypatch.setattr(checkout_verification, "record_checkout_baseline", lambda *a, **k: None)
    monkeypatch.setattr(worktree_pr_env, "refuse_linked_turn", lambda *a, **k: None)
    response = tmp_path / "response.md"
    response.touch()
    monkeypatch.setattr(adapter, "public_response_path", lambda *a: response)
    if mode == "sandboxed":
        agent_permissions.establish_response_root_boundary(expected)
        if provider == "claude":
            agent_permissions.establish_inspect_provenance(expected)
    monkeypatch.setattr(adapter, "executable_identity", capabilities.executable_identity)
    class CaptureRunner(FakeRunner):
        def configure_from_config(self, c):
            self.captured_config = c
        def set_containment_role(self, r):
            self.captured_role = r
        def run_with_log(self, args, **kwargs):
            self.actual = args, kwargs
            assert self.captured_role == kwargs["containment_role"] == "reviewer"
            assert self.captured_config.containment_reviewer_memory_max == "2G"
            assert kwargs["cwd"] == getattr(expected, f"{provider}_dir")
            assert args[args.index("--model") + 1] == capability.model
            assert capability.effort == ("high" if named else "medium")
            if provider == "claude":
                assert args[args.index("--effort") + 1] == capability.effort
                message = json.loads(kwargs["input_text"])
                assert len(message["message"]["content"]) == 1 + len(images.entries)
                raw = encode(claude_events(images))
            else:
                assert args[-2:] == ["--", "-"]
                assert [arg for arg in args if arg.startswith("--image=")] == [f"--image={path}" for path in images.paths()]
                assert f'model_reasoning_effort="{capability.effort}"' in args
                from test_review_images_recovery import codex_records, THREAD
                from coding_review_agent_loop import review_images_proof as parser
                events = codex_records(images, [capability.model])
                events[0]["payload"]["cwd"] = str(kwargs["cwd"])
                monkeypatch.setattr(parser, "open_codex_records", lambda *a, **k: events)
                raw = json.dumps({"type": "thread.started", "thread_id": THREAD})
            assert "base64" not in kwargs["stdin_log_summary"]
            return CommandResult(args, kwargs["cwd"], raw, "", returncode, containment=evidence)
    from coding_review_agent_loop import validated_agent
    from coding_review_agent_loop.containment import ContainmentEvidence
    from coding_review_agent_loop.errors import AgentLoopError
    evidence = None if cleanup == "absent" else ContainmentEvidence(
        backend="process-group" if cleanup == "process-group" else "systemd-cgroup-v2",
        cleanup_confirmed=cleanup == "confirmed")
    acquired = []
    def acquire(*args, **kwargs):
        result = run_agent_result(*args, **kwargs)
        acquired.append(result)
        return result
    monkeypatch.setattr(validated_agent, "run_agent_result", acquire)
    parsed = []
    def validate(text):
        parsed.append(text)
        assert text == "VISUAL_OK"
        return text
    runner = CaptureRunner()
    def run():
        return validated_agent._run_validated_agent(
            runner, agent=agent, config=config, prompt="visible defects", role="reviewer",
            marker_description="visual", timeout_seconds=30, image_inputs=images,
            validate=validate)
    if cleanup == "unconfirmed":
        with pytest.raises(AgentLoopError, match="cleanup-failed"):
            run()
        assert parsed == []
        assert acquired[0].image_delivery_proof is None
        assert acquired[0].raw_output == "" and acquired[0].message_text is None
        assert acquired[0].command_result.stdout == acquired[0].command_result.stderr == ""
    else:
        response = run()
        assert response.image_delivery_proof is acquired[0].image_delivery_proof
        assert response.acquisition_outcome == (
            "success" if returncode == 0 else "accepted_timeout" if returncode is None else "accepted_nonzero_exit")
    assert len(acquired) == 1 and images._closed
    assert acquired[0].containment is evidence
    args, kwargs = runner.actual
    if mode == "sandboxed":
        if provider == "claude":
            assert args.count("--tools") == 1
            assert args[args.index("--tools") + 1] == agent_permissions.CLAUDE_READ_ONLY_TOOLS
            response_dir = Path(args[args.index("--add-dir") + 1])
            assert response_dir.name.startswith("turn-")
        else:
            assert args[args.index("--sandbox") + 1] == "read-only"
            assert 'approval_policy="never"' in args
    assert all(call[0][-1] == "--version" for call in probes)


@pytest.mark.parametrize("fault", ["primary", "model", "alias", "fallback", "args", "binary", "version", "provider"])
def test_unverified_contracts_refuse_without_model_call(tmp_path, monkeypatch, fault):
    config, agent, calls = setup_config(tmp_path, monkeypatch)
    if fault == "primary": config = replace(config, primary_reviewer=None, pr_review_policy="all-reviewers")
    elif fault == "model": config = replace(config, reviewer_claude_model=None, claude_model=None)
    elif fault == "alias": config = replace(config, reviewer_claude_model="sonnet")
    elif fault == "fallback":
        seat = SeatAgent(ReviewerSeat("visual", "claude", ("claude-sonnet-4-6", "unknown")), config.claude_dir)
        config = replace(config, reviewer=(seat, "codex"), primary_reviewer=seat)
    elif fault == "args": config = replace(config, claude_args=("--verbose",))
    elif fault == "binary": monkeypatch.setattr(capabilities, "executable_identity", lambda _: ((1, 2, 3, 4), "not-admitted"))
    elif fault == "version": monkeypatch.setattr(capabilities.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"new-release", stderr=b""))
    elif fault == "provider": config = replace(config, reviewer=("gemini", "codex"), primary_reviewer="gemini")
    with pytest.raises(ValueError):
        capabilities.preflight_images(config)
    assert all(call[0][-1] == "--version" for call in calls)


def test_capability_drift_closed_input_wrong_seat_and_role_refuse(tmp_path, monkeypatch):
    from coding_review_agent_loop.review_images_transport import acquire_images
    config, agent, _ = setup_config(tmp_path, monkeypatch)
    cap = capabilities.preflight_images(config)
    snapshot, unused = inputs()
    unused.close()
    images = acquire_images(snapshot, cap, head_sha=snapshot.head_sha,
                            config_digest=snapshot.config_digest, snapshot_digest=snapshot.digest)
    try:
        for role, session in (("coder", None), ("reviewer", "resume")):
            with pytest.raises(ValueError):
                capabilities.require_image_invocation(images, config, agent, role=role, session_id=session)
        with pytest.raises(ValueError):
            capabilities.require_image_invocation(images, replace(config, reviewer_claude_effort="high"), agent,
                                                  role="reviewer", session_id=None)
        with pytest.raises(ValueError):
            capabilities.require_image_invocation(images, config, "absent", role="reviewer", session_id=None)
        images.close()
        with pytest.raises(ValueError):
            capabilities.require_image_invocation(images, config, agent, role="reviewer", session_id=None)
    finally:
        images.close(); snapshot.close()


@pytest.mark.parametrize("drift", ["model", "effort", "permissions", "binary", "fallback"])
def test_preflight_binding_refuses_every_contract_change(tmp_path, monkeypatch, drift):
    from coding_review_agent_loop.review_images_transport import acquire_images
    config, agent, calls = setup_config(tmp_path, monkeypatch)
    cap = capabilities.preflight_images(config)
    snapshot, unused = inputs()
    unused.close()
    with acquire_images(snapshot, cap, head_sha=snapshot.head_sha,
                        config_digest=snapshot.config_digest, snapshot_digest=snapshot.digest) as images:
        if drift == "model": config = replace(config, reviewer_claude_model="unknown")
        elif drift == "effort": config = replace(config, reviewer_claude_effort="high")
        elif drift == "permissions": config = replace(config, agent_permissions="dangerous")
        elif drift == "binary":
            monkeypatch.setattr(capabilities, "executable_identity", lambda _: ((5, 6, 7, 8), "changed"))
        else:
            agent = SeatAgent(ReviewerSeat("visual", "claude", (cap.model, "unknown")), config.claude_dir)
            config = replace(config, reviewer=(agent, "codex"), primary_reviewer=agent)
        with pytest.raises(ValueError):
            capabilities.require_image_invocation(images, config, agent, role="reviewer", session_id=None)
    snapshot.close()
    assert all(args[-1] == "--version" for args, _ in calls)


@pytest.mark.parametrize("when", ["before-spawn", "after-spawn"])
def test_adapter_executable_replacement_cannot_keep_delivery_proof(tmp_path, monkeypatch, when):
    from coding_review_agent_loop import review_images_adapter as adapter
    from coding_review_agent_loop.review_images_transport import acquire_images
    config, agent, _ = setup_config(tmp_path, monkeypatch)
    cap = capabilities.preflight_images(config)
    snapshot, unused = inputs()
    unused.close()
    images = acquire_images(snapshot, cap, head_sha=snapshot.head_sha,
                            config_digest=snapshot.config_digest, snapshot_digest=snapshot.digest)
    snapshot.close()
    raw = encode(claude_events(images))
    identity = (cap.executable_identity, cap.executable_digest)
    replacements = iter([identity, ((9, 9, 9, 9), "changed")] if when == "after-spawn"
                        else [((9, 9, 9, 9), "changed")])
    monkeypatch.setattr(adapter, "executable_identity", lambda _: next(replacements))
    monkeypatch.setattr(adapter, "public_response_path", lambda *a: tmp_path / "response.md")
    calls = []
    class Scripted:
        def run_with_log(self, args, **kwargs):
            calls.append(args)
            return CommandResult(args, kwargs["cwd"], raw, "", 0)
    kwargs = dict(provider="claude", role="reviewer", session_id=None, run_id=None,
                  label=None, timeout_seconds=30, attempt_suffix=None)
    if when == "before-spawn":
        with pytest.raises(ValueError, match="before spawn"):
            adapter.run_image_adapter(Scripted(), config, "visible defects", images, **kwargs)
        assert calls == []
    else:
        result = adapter.run_image_adapter(Scripted(), config, "visible defects", images, **kwargs)
        assert len(calls) == 1 and result.image_delivery_proof is None
        assert result.raw_output == "" and result.message_text is None
    assert images._closed


@pytest.mark.parametrize("raw_kind", ["malformed", "partial", "replayed-transient"])
def test_adapter_failure_never_exposes_replay_or_images(tmp_path, monkeypatch, raw_kind):
    from coding_review_agent_loop import review_images_adapter as adapter
    from coding_review_agent_loop.review_images_transport import acquire_images
    config, agent, _ = setup_config(tmp_path, monkeypatch)
    cap = capabilities.preflight_images(config)
    snapshot, unused = inputs()
    unused.close()
    images = acquire_images(snapshot, cap, head_sha=snapshot.head_sha,
                            config_digest=snapshot.config_digest, snapshot_digest=snapshot.digest)
    snapshot.close()
    events = claude_events(images)
    if raw_kind == "partial": events[1]["message"]["content"].pop()
    raw = encode(events)
    if raw_kind == "malformed": raw += "\nmalformed base64 overload retry"
    elif raw_kind == "replayed-transient": events.pop(2); raw = encode(events)
    response = tmp_path / "response.md"
    monkeypatch.setattr(adapter, "public_response_path", lambda *a: response)
    monkeypatch.setattr(adapter, "role_permission_env", lambda *a: {})
    monkeypatch.setattr(adapter, "executable_identity", capabilities.executable_identity)
    class Scripted:
        def run_with_log(self, args, **kwargs):
            return CommandResult(args, kwargs["cwd"], raw, "provider overload from replay", 1)
    result = adapter.run_image_adapter(Scripted(), cap.invocation_view, "schema example", images,
                                       provider="claude", role="reviewer", session_id=None,
                                       run_id=None, label=None, timeout_seconds=30, attempt_suffix=None)
    assert result.image_delivery_proof is None and images._closed
    assert result.raw_output == "" and result.message_text is None
    assert result.command_result is None and result.response_file_text is None
    assert "base64" not in repr(result) and "overload" not in repr(result)


@pytest.mark.parametrize("provider", ["codex", "claude"])
def test_text_only_model_mismatch_warns_and_retains_completed_turn(tmp_path, monkeypatch, provider):
    from coding_review_agent_loop.agents import registry
    from coding_review_agent_loop.agents.base import AgentResult

    config, agent, probes = setup_config(tmp_path, monkeypatch, provider)
    messages = []
    calls = []

    def acquire(*args, **kwargs):
        calls.append(kwargs)
        assert "image_inputs" not in kwargs
        return AgentResult(text="completed text review", observed_model="different-model")

    backend = SimpleNamespace(workdir=lambda c: getattr(c, f"{provider}_dir"), run=acquire)
    monkeypatch.setattr(registry, "get_backend", lambda _: backend)
    monkeypatch.setattr(registry, "log", lambda c, message: messages.append(message))
    runner = FakeRunner()
    runner.dry_run = True  # The backend is a stub; no checkout or CLI is launched.
    result = run_agent_result(runner, agent=agent, config=config, prompt="text review", role="reviewer")

    assert len(calls) == 1 and not probes
    assert result.text == "completed text review" and result.returncode == 0
    assert result.observed_model == "different-model" and result.image_delivery_proof is None
    assert any("observed model" in message and "retaining the completed turn" in message
               for message in messages)


@pytest.mark.parametrize("version,model,contract,admitted", [
    ("codex-cli 0.168.0", "gpt-6.2-sol", "codex-native-v2", True),
    ("codex-cli 0.168.0", "gpt-6.1-sol", "codex-native-v2", True),
    ("codex-cli 0.166.0", "gpt-6.1-sol", "codex-native-v1", True),
    ("codex-cli 0.168.0", "gpt-6.2-sol", "codex-native-v1", False),  # 0.166.0 digest
    ("codex-cli 0.168.0", "gpt-6.1-sol", "codex-native-v1", False),
    ("codex-cli 0.166.0", "gpt-6.2-sol", "codex-native-v1", False),  # model not admitted for 0.166.0
    ("codex-cli 0.167.2", "gpt-6.2-sol", "codex-native-v2", False),
    ("codex-cli 0.167.2", "gpt-6.1-sol", "codex-native-v2", False),
    ("codex-cli 0.168.0", "gpt-6.3-sol", "codex-native-v2", False),
    ("codex-cli 0.168", "gpt-6.2-sol", "codex-native-v2", False),  # no prefix/alias expansion
    ("codex-cli 0.168.0-beta", "gpt-6.2-sol", "codex-native-v2", False),
])
def test_codex_0_168_0_exact_preflight_admission(tmp_path, monkeypatch, version, model, contract, admitted):
    config, _agent, calls = setup_config(tmp_path, monkeypatch, "codex")
    config = replace(config, reviewer_codex_model=model)
    monkeypatch.setattr(capabilities, "executable_identity",
                        lambda _: ((1, 2, 3, 4), capabilities.EXECUTABLE_DIGESTS[contract]))
    monkeypatch.setattr(capabilities.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(stdout=(version + "\n").encode(), stderr=b""))
    if admitted:
        capability = capabilities.preflight_images(config)
        assert (capability.version, capability.model, capability.contract_id) == (version, model, contract)
        assert capability.executable_digest == capabilities.EXECUTABLE_DIGESTS[contract]
        assert capabilities.CODEX_SESSION_VERSIONS[contract] == version.removeprefix("codex-cli ")
    else:
        with pytest.raises(ValueError):
            capabilities.preflight_images(config)
    assert all(call[0][-1] == "--version" for call in calls)


def test_codex_session_versions_cover_exactly_the_admitted_codex_contracts():
    codex = {contract: version for (provider, version, _model), contract in capabilities.CONTRACTS.items()
             if provider == "codex"}
    assert set(capabilities.CODEX_SESSION_VERSIONS) == set(codex)
    for contract, version in codex.items():
        assert version == "codex-cli " + capabilities.CODEX_SESSION_VERSIONS[contract]
    assert capabilities.EXECUTABLE_DIGESTS["codex-native-v2"] == (
        "a8cb58c528c76e7313d4a70294ec614757b0f4c7bf9683e11c88ecad8c3d421b")


@pytest.mark.parametrize("cli_version,accepted", [("0.168.0", True), ("0.166.0", False), ("0.167.2", False)])
def test_adapter_binds_codex_session_version_to_the_admitted_0_168_0_contract(tmp_path, monkeypatch,
                                                                             cli_version, accepted):
    from coding_review_agent_loop import review_images_adapter as adapter
    from coding_review_agent_loop import review_images_proof as parser
    from coding_review_agent_loop.review_images_transport import acquire_images
    from test_review_images_recovery import codex_records, THREAD
    config, _agent, _ = setup_config(tmp_path, monkeypatch, "codex")
    config = replace(config, reviewer_codex_model="gpt-6.2-sol")
    monkeypatch.setattr(capabilities, "executable_identity",
                        lambda _: ((1, 2, 3, 4), capabilities.EXECUTABLE_DIGESTS["codex-native-v2"]))
    monkeypatch.setattr(capabilities.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(stdout=b"codex-cli 0.168.0\n", stderr=b""))
    cap = capabilities.preflight_images(config)
    assert cap.contract_id == "codex-native-v2"
    snapshot, unused = inputs("codex")
    unused.close()
    images = acquire_images(snapshot, cap, head_sha=snapshot.head_sha,
                            config_digest=snapshot.config_digest, snapshot_digest=snapshot.digest)
    snapshot.close()
    assert images.binding.contract_id == "codex-native-v2"
    events = codex_records(images, ["gpt-6.2-sol"])
    events[0]["payload"]["cli_version"] = cli_version
    monkeypatch.setattr(parser, "open_codex_records", lambda *a, **k: events)
    monkeypatch.setattr(adapter, "public_response_path", lambda *a: tmp_path / "response.md")
    monkeypatch.setattr(adapter, "role_permission_env", lambda *a: {})
    monkeypatch.setattr(adapter, "executable_identity", capabilities.executable_identity)
    class Scripted:
        def run_with_log(self, args, **kwargs):
            events[0]["payload"]["cwd"] = str(kwargs["cwd"])
            return CommandResult(args, kwargs["cwd"], json.dumps({"type": "thread.started", "thread_id": THREAD}), "", 0)
    result = adapter.run_image_adapter(Scripted(), cap.invocation_view, "visible defects", images,
                                       provider="codex", role="reviewer", session_id=None,
                                       run_id=None, label=None, timeout_seconds=30, attempt_suffix=None)
    if accepted:
        assert result.text == "VISUAL_OK" and result.returncode == 0
        result.image_delivery_proof.require(images.binding)
        assert result.image_delivery_proof.reported_models == ("gpt-6.2-sol",)
    else:
        assert result.image_delivery_proof is None
        assert result.text == "Image acquisition lacks complete delivery/model evidence."
        assert result.returncode != 0
        assert result.raw_output == "" and result.message_text is None
