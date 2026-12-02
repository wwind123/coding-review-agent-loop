"""Host-wide agy turn registry and lock-free log attribution (#2220)."""

from __future__ import annotations

import json
import os
import time

import pytest

from agent_loop_helpers import (  # noqa: F401
    AGY_LOG_429_LINE,
    AGY_LOG_STARTUP_LINES,
    AGY_SILENT_WARNING,
    AgyLogRunner,
    FakeRunner,
    agy_log_name,
    make_config,
)
from coding_review_agent_loop.agents import antigravity_turn_registry as registry
from coding_review_agent_loop.errors import AntigravityTurnRegistryUnavailable

AGY_429_LOG = AGY_LOG_STARTUP_LINES + AGY_LOG_429_LINE + "\n"


def _live_agy():
    import importlib

    return importlib.import_module("coding_review_agent_loop.agents.antigravity")


def _write_new_log(log_dir, text, *, at=None):
    at = time.time() if at is None else at
    path = log_dir / agy_log_name(at)
    path.write_text(text, encoding="utf-8")
    return path


def test_lone_turn_may_claim_its_log(tmp_path):
    directory = tmp_path / "turns.d"
    turn = registry.register_turn(directory, role="reviewer")
    assert turn.alone_at_registration
    assert turn.attribution_problem() is None
    turn.release()
    assert not turn.entry_path.exists()


def test_overlapping_turns_are_unattributable_for_both(tmp_path, _isolated_agy_log_dir):
    """`attribution-overlap`: a coder holding the lock and a lock-free reviewer overlap."""
    agy = _live_agy()
    directory = tmp_path / "turns.d"
    first = registry.register_turn(directory, role="coder")
    inventory_first = agy.snapshot_antigravity_logs(_isolated_agy_log_dir)
    second = registry.register_turn(directory, role="reviewer")
    inventory_second = agy.snapshot_antigravity_logs(_isolated_agy_log_dir)
    assert not second.alone_at_registration
    spawn = time.time()
    _write_new_log(_isolated_agy_log_dir, AGY_429_LOG, at=spawn)
    lookups = [
        agy.find_antigravity_attempt_log(
            _isolated_agy_log_dir, inventory, spawn, spawn + 1, registration=turn
        )
        for turn, inventory in ((first, inventory_first), (second, inventory_second))
    ]
    for lookup in lookups:
        assert lookup.log_path is None
        assert lookup.reason == registry.OVERLAP_REASON
    second.release()
    # A turn that registered and left inside the first turn's window still
    # bumped the generation, so the first turn stays unattributable.
    assert first.attribution_problem() == registry.OVERLAP_REASON
    first.release()


def test_overlap_yields_no_quota_evidence_from_a_foreign_log(tmp_path, _isolated_agy_log_dir):
    agy = _live_agy()
    config = make_config(tmp_path)
    directory = tmp_path / "turns.d"
    other = registry.register_turn(directory, role="coder")
    mine = registry.register_turn(directory, role="reviewer")
    inventory = agy.snapshot_antigravity_logs(_isolated_agy_log_dir)
    spawn = time.time()
    _write_new_log(_isolated_agy_log_dir, AGY_429_LOG, at=spawn)
    lookup = agy.find_antigravity_attempt_log(
        _isolated_agy_log_dir, inventory, spawn, spawn + 1, registration=mine
    )
    runner = AgyLogRunner(antigravity_outputs=[(AGY_SILENT_WARNING, 0)], log_dir=_isolated_agy_log_dir)
    result = runner.run_with_log(["agy", "--print", "x"], cwd=tmp_path, log_path=tmp_path / "l.log",
                                 label="agy", progress_interval_seconds=0, check=False)
    log_path, evidence, _rejection = agy._silent_attempt_log_evidence(config, result, None, lookup)
    assert log_path is None and evidence is None
    mine.release()
    other.release()


def test_four_argument_lookup_still_works_without_a_registration(tmp_path, _isolated_agy_log_dir):
    agy = _live_agy()
    inventory = agy.snapshot_antigravity_logs(_isolated_agy_log_dir)
    spawn = time.time()
    path = _write_new_log(_isolated_agy_log_dir, AGY_429_LOG, at=spawn)
    lookup = agy.find_antigravity_attempt_log(_isolated_agy_log_dir, inventory, spawn, spawn + 1)
    assert lookup.log_path == path


def test_dead_pid_entry_is_removed_and_does_not_block_attribution(tmp_path):
    """`registry-stale-or-io-failure`: stale entry cleanup."""
    directory = tmp_path / "turns.d"
    directory.mkdir()
    stale = directory / f"{registry.ENTRY_PREFIX}deadbeef.json"
    stale.write_text(json.dumps({"pid": 2**22 + 12345, "token": "deadbeef"}), encoding="utf-8")
    turn = registry.register_turn(directory, role="reviewer")
    assert not stale.exists()
    assert turn.alone_at_registration
    assert turn.attribution_problem() is None
    turn.release()


def test_live_foreign_entry_is_treated_as_overlapping(tmp_path):
    directory = tmp_path / "turns.d"
    directory.mkdir()
    # A live pid (this process) under a foreign token: conservatively overlapping.
    (directory / f"{registry.ENTRY_PREFIX}foreign.json").write_text(
        json.dumps({"pid": os.getpid(), "token": "foreign"}), encoding="utf-8"
    )
    turn = registry.register_turn(directory, role="reviewer")
    assert not turn.alone_at_registration
    assert turn.attribution_problem() == registry.OVERLAP_REASON
    turn.release()


def test_registration_failure_raises_and_agy_is_not_launched(tmp_path, monkeypatch):
    """`registry-stale-or-io-failure`: a failed registration prevents launch."""
    agy = _live_agy()
    blocker = tmp_path / "agy-cli-settings"
    blocker.mkdir()
    settings = blocker / "settings.json"
    # The registry directory path is occupied by a regular file.
    registry.registry_dir_for(settings).write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(agy, "_antigravity_settings_path", lambda: settings)
    agy_dir = tmp_path / "agy"
    agy_dir.mkdir()
    config = make_config(tmp_path, antigravity_dir=agy_dir)
    runner = FakeRunner(antigravity_outputs=[("ok", 0)])
    with pytest.raises(AntigravityTurnRegistryUnavailable) as caught:
        agy.AntigravityBackend().run(runner, config, "Implement.", role="coder")
    assert caught.value.failure_category == "antigravity_turn_registry_unavailable"
    assert not [cmd for cmd, _cwd in runner.commands if cmd[:1] == ["agy"]]
    # The GEMINI.md injection was cleaned up.
    assert not (agy_dir / "GEMINI.md").exists()


def test_post_exit_registry_read_failure_makes_attribution_unavailable(tmp_path, monkeypatch):
    directory = tmp_path / "turns.d"
    turn = registry.register_turn(directory, role="reviewer")

    def unreadable(_directory):
        raise OSError("registry vanished")

    monkeypatch.setattr(registry, "read_registry", unreadable)
    problem = turn.attribution_problem()
    assert problem is not None and problem.startswith("attribution unavailable")
    monkeypatch.undo()
    turn.release()


def test_every_role_registers_and_deregisters_around_spawn(tmp_path, monkeypatch):
    agy = _live_agy()
    settings = agy._antigravity_settings_path()
    directory = registry.registry_dir_for(settings)
    seen: list[set[str]] = []

    class Capturing(FakeRunner):
        def run_with_log(self, args, **kwargs):
            if list(args[:1]) == ["agy"]:
                seen.append(set(registry.read_registry(directory).live_tokens))
            return super().run_with_log(args, **kwargs)

    agy_dir = tmp_path / "agy"
    agy_dir.mkdir()
    config = make_config(tmp_path, antigravity_dir=agy_dir)
    runner = Capturing(antigravity_outputs=[("ok", 0)] * 3)
    for role in ("coder", "reviewer", "semantic-dedupe"):
        agy.AntigravityBackend().run(runner, config, "Task.", role=role)
    assert [len(tokens) for tokens in seen] == [1, 1, 1]
    assert registry.read_registry(directory).live_tokens == frozenset()
    assert registry.read_registry(directory).generation == 3


def test_validated_turn_retries_registry_failure_once_in_place(tmp_path, monkeypatch):
    from unittest.mock import patch

    from coding_review_agent_loop import validated_agent
    from coding_review_agent_loop.agents import registry as agent_registry

    calls: list[int] = []
    real = agent_registry.run_agent_result

    def flaky(runner, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise AntigravityTurnRegistryUnavailable("cannot register: disk full")
        return real(runner, **kwargs)

    config = make_config(tmp_path, antigravity_model="Gemini 3.8 Flash (High)")
    runner = FakeRunner(antigravity_outputs=[("<!-- AGENT_STATE: approved -->\nok", 0)])
    logs: list[str] = []
    with patch.object(validated_agent, "run_agent_result", flaky), patch(
        "coding_review_agent_loop.validated_agent.log", lambda _c, m: logs.append(m)
    ):
        response = validated_agent._run_validated_agent(
            runner, agent="antigravity", config=config, prompt="Do it.",
            marker_description="state", validate=lambda text: text, role="coder",
        )
    assert response is not None
    assert len(calls) == 2
    assert any("agy turn registry unavailable" in line for line in logs)
