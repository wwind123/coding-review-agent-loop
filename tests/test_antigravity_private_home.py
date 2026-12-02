"""Per-run agy turns run with a private HOME, so the operator's shared
settings.json stays byte-for-byte unchanged even when agy rewrites its own
settings at start-up (#2220)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from agent_loop_helpers import (  # noqa: F401
    AGY_LOG_429_LINE,
    AGY_LOG_STARTUP_LINES,
    AGY_SILENT_WARNING,
    AgyLogRunner,
    FakeRunner,
    make_config,
)
from coding_review_agent_loop import workdir_claims
from coding_review_agent_loop.agents import antigravity_structured
from coding_review_agent_loop.agents.antigravity_private_home import (
    PRIVATE_HOME_COPIED_FILES,
    prepare_private_agy_home,
)
from coding_review_agent_loop.errors import AntigravityReviewerSetupError
from coding_review_agent_loop.protocol_common import PUBLIC_RESPONSE_MARKER

HELP_WITH_SETTINGS = "Usage of antigravity:\n  --settings  Settings for this session only\n"
HELP_WITHOUT_SETTINGS = "Usage: agy\n  --print\n"
AGY_429_LOG = AGY_LOG_STARTUP_LINES + AGY_LOG_429_LINE + "\n"
# agy drops values it no longer accepts and rewrites its settings file at
# start-up; the live probe recorded this for agentMode "auto".
OPERATOR_SETTINGS = json.dumps({
    "toolPermission": "always-proceed", "agentMode": "auto", "model": "Gemini 4 Hydrogen (Low)",
    "permissions": {"allow": ["command(touch)"]},
}, indent=2) + "\n"


def _live_agy():
    import importlib

    return importlib.import_module("coding_review_agent_loop.agents.antigravity")


def _help(monkeypatch, text):
    antigravity_structured.reset_structured_output_capability_cache()
    monkeypatch.setattr(antigravity_structured, "_probe_agy_help", lambda runner, config: text)


def _operator_state(tmp_path):
    agy = _live_agy()
    settings_path = agy._antigravity_settings_path()
    state = settings_path.parent
    state.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(OPERATOR_SETTINGS, encoding="utf-8")
    (state / "antigravity-oauth-token").write_text("operator-token", encoding="utf-8")
    (state / "installation_id").write_text("operator-install", encoding="utf-8")
    for path in state.iterdir():
        os.utime(path, (1_700_000_000, 1_700_000_000))
    agy_dir = tmp_path / "agy"
    agy_dir.mkdir(exist_ok=True)
    return agy, settings_path, agy_dir


def _state_fingerprint(state_dir: Path) -> dict[str, tuple[bytes, int]]:
    return {
        path.name: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(state_dir.iterdir()) if path.is_file()
    }


class NormalizingAgy(FakeRunner):
    """A fake agy that rewrites the settings file under its HOME, as agy does."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.envs: list[dict] = []
        self.private_seen: list[dict[str, bytes]] = []

    def run_with_log(self, args, **kwargs):
        if list(args[:1]) == ["agy"]:
            env = dict(kwargs.get("env") or {})
            self.envs.append(env)
            home = Path(env.get("HOME") or os.path.expanduser("~"))
            state = home / ".gemini" / "antigravity-cli"
            if env.get("HOME"):
                self.private_seen.append({
                    p.name: p.read_bytes() for p in state.iterdir() if p.is_file()
                })
                assert not any(p.is_symlink() for p in state.iterdir())
                settings = state / "settings.json"
                data = json.loads(settings.read_text(encoding="utf-8"))
                data.pop("agentMode", None)
                settings.write_text(json.dumps(data), encoding="utf-8")
                (state / "brain").mkdir(exist_ok=True)
                (state / "brain" / "transcript.jsonl").write_text("{}\n", encoding="utf-8")
        return super().run_with_log(args, **kwargs)


def _run(agy, runner, tmp_path, agy_dir, role):
    if role == "semantic-dedupe":
        workdir = agy_dir / "isolated"
        workdir.mkdir(parents=True, exist_ok=True)
        config = make_config(tmp_path, antigravity_dir=workdir)
        return agy.AntigravityBackend().run(
            runner, config, "Classify.", role=role, label="dedupe", timeout_seconds=60.0,
        )
    config = make_config(tmp_path, antigravity_dir=agy_dir)
    return agy.AntigravityBackend().run(runner, config, "Review PR.", role=role)


# --- prepare_private_agy_home ---------------------------------------------------


def test_private_home_holds_byte_copies_never_links(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "antigravity-oauth-token").write_text("token", encoding="utf-8")
    (shared / "installation_id").write_text("install", encoding="utf-8")
    real_settings = tmp_path / "elsewhere.json"
    real_settings.write_text('{"model": "m"}', encoding="utf-8")
    (shared / "settings.json").symlink_to(real_settings)
    (shared / "history.jsonl").write_text("not copied", encoding="utf-8")

    private = prepare_private_agy_home(shared, tmp_path / "root")
    try:
        assert stat.S_IMODE(private.home.stat().st_mode) == 0o700
        assert private.log_dir.is_dir() and not list(private.log_dir.iterdir())
        copied = sorted(p.name for p in private.state_dir.iterdir() if p.is_file())
        assert copied == sorted(PRIVATE_HOME_COPIED_FILES)
        for name in PRIVATE_HOME_COPIED_FILES:
            target = private.state_dir / name
            assert not target.is_symlink()
            assert stat.S_IMODE(target.stat().st_mode) == 0o600
        assert (private.state_dir / "settings.json").read_bytes() == real_settings.read_bytes()
        # A write to the copy never reaches the operator's file.
        (private.state_dir / "settings.json").write_text("{}", encoding="utf-8")
        assert real_settings.read_text(encoding="utf-8") == '{"model": "m"}'
        assert private.environment() == {"HOME": str(private.home), "AGY_CLI_DISABLE_AUTO_UPDATE": "true"}
    finally:
        private.remove()
    assert not private.home.exists()


def test_private_home_preparation_failure_leaves_nothing_behind(tmp_path, monkeypatch):
    from coding_review_agent_loop.agents import antigravity_private_home as module

    shared = tmp_path / "shared"
    shared.mkdir()
    (shared / "antigravity-oauth-token").write_text("token", encoding="utf-8")

    def broken_copy(source, target):
        raise PermissionError(13, "Permission denied", str(target))

    monkeypatch.setattr(module.shutil, "copyfile", broken_copy)
    with pytest.raises(PermissionError):
        prepare_private_agy_home(shared, tmp_path / "root")
    assert list((tmp_path / "root").iterdir()) == []


# --- Backend --------------------------------------------------------------------


@pytest.mark.parametrize("role", ["reviewer", "semantic-dedupe"])
def test_per_run_turn_keeps_the_operator_settings_byte_for_byte_while_agy_rewrites_its_copy(
    tmp_path, monkeypatch, role
):
    """`reviewer-settings-flag`: agy's own start-up rewrite touches only the
    private copy; the operator's agy files keep their bytes and mtimes."""
    _help(monkeypatch, HELP_WITH_SETTINGS)
    agy, settings_path, agy_dir = _operator_state(tmp_path)
    state = settings_path.parent
    before = _state_fingerprint(state)
    answer = (
        '{"duplicate_of": null, "confidence": "low", "reason": "distinct"}'
        if role == "semantic-dedupe" else "the review"
    )
    runner = NormalizingAgy(antigravity_outputs=[(f"{PUBLIC_RESPONSE_MARKER}\n{answer}\n", 0)])

    result = _run(agy, runner, tmp_path, agy_dir, role)

    [env] = runner.envs
    private_home = Path(env["HOME"])
    assert env["AGY_CLI_DISABLE_AUTO_UPDATE"] == "true"
    assert private_home != Path.home() and state not in private_home.parents
    # agy started from copies of the operator's files.
    [seen] = runner.private_seen
    assert seen["settings.json"] == OPERATOR_SETTINGS.encode()
    assert seen["antigravity-oauth-token"] == b"operator-token"
    assert seen["installation_id"] == b"operator-install"
    # The operator's files are byte-for-byte and mtime unchanged, no lock or
    # agy state was created beside them (only the turn registry directory),
    # and the private HOME is gone.
    assert _state_fingerprint(state) == before
    assert sorted(p.name for p in state.iterdir()) == sorted([*before, "settings.json.turns.d"])
    assert not private_home.exists()
    assert ("distinct" if role == "semantic-dedupe" else "the review") in result.text


def test_fallback_turn_without_settings_flag_keeps_the_real_home(tmp_path, monkeypatch):
    """`reviewer-fallback`: an agy without --settings keeps today's locked path."""
    _help(monkeypatch, HELP_WITHOUT_SETTINGS)
    agy, settings_path, agy_dir = _operator_state(tmp_path)
    runner = NormalizingAgy(antigravity_outputs=[(f"{PUBLIC_RESPONSE_MARKER}\nthe review", 0)])
    _run(agy, runner, tmp_path, agy_dir, "reviewer")
    [env] = runner.envs
    assert "HOME" not in env
    assert "--settings" not in runner.commands[-1][0]
    assert settings_path.read_text(encoding="utf-8") == OPERATOR_SETTINGS


def test_private_home_failure_refuses_the_turn_before_launch(tmp_path, monkeypatch):
    _help(monkeypatch, HELP_WITH_SETTINGS)
    agy, settings_path, agy_dir = _operator_state(tmp_path)
    before = _state_fingerprint(settings_path.parent)

    def broken(shared_state_dir, parent=None):
        raise PermissionError(13, "Permission denied", "agy-home")

    monkeypatch.setattr(agy, "prepare_private_agy_home", broken)
    runner = NormalizingAgy(antigravity_outputs=[(f"{PUBLIC_RESPONSE_MARKER}\nthe review", 0)])
    with pytest.raises(AntigravityReviewerSetupError) as caught:
        _run(agy, runner, tmp_path, agy_dir, "reviewer")
    assert caught.value.failure_category == "antigravity_reviewer_setup_failed"
    assert "private agy state directory" in str(caught.value)
    assert not runner.envs
    assert _state_fingerprint(settings_path.parent) == before


def test_silent_private_home_turn_keeps_its_agy_log_beside_the_agent_log(tmp_path, monkeypatch, _isolated_agy_log_dir):
    """`silent-quota-lockfree-alone`: the 429 lives only in the private log,
    which is attributed, kept beside the agent log, and then dropped."""
    _help(monkeypatch, HELP_WITH_SETTINGS)
    agy, settings_path, agy_dir = _operator_state(tmp_path)
    runner = AgyLogRunner(
        antigravity_outputs=[(AGY_SILENT_WARNING, 0)], log_dir=_isolated_agy_log_dir, agy_logs=[AGY_429_LOG],
    )
    config = make_config(tmp_path, antigravity_dir=agy_dir)
    with workdir_claims.workdir_claim_scope():
        result = agy.AntigravityBackend().run(runner, config, "Review PR.", role="reviewer")
    [home] = runner.agy_homes
    assert home is not None and not Path(home).exists()
    assert not list(_isolated_agy_log_dir.iterdir())  # the shared log dir saw nothing
    assert result.antigravity_log_quota_evidence is not None
    kept = result.antigravity_log_path
    assert kept is not None and kept.name.endswith(".agy.log") and kept.parent == result.log_path.parent
    assert AGY_LOG_429_LINE in kept.read_text(encoding="utf-8")


def test_overlapping_backend_turns_lose_log_attribution_on_both_paths(tmp_path, monkeypatch, _isolated_agy_log_dir):
    """`attribution-overlap` through the backend: a coder turn holding the
    settings lock and a lock-free private-HOME reviewer overlap; both are
    silent with a 429 in their own logs, and neither yields quota evidence."""
    _help(monkeypatch, HELP_WITH_SETTINGS)
    agy, settings_path, agy_dir = _operator_state(tmp_path)
    lock_path = settings_path.with_suffix(".json.lock")
    reviewer_dir = tmp_path / "reviewer-checkout"
    reviewer_dir.mkdir()
    reviewer_results = []
    lock_held_during_reviewer: list[bool] = []

    class CoderAgy(AgyLogRunner):
        def run_with_log(self, args, **kwargs):
            if list(args[:1]) == ["agy"] and not reviewer_results:
                import fcntl

                with lock_path.open("a+") as probe:
                    try:
                        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        lock_held_during_reviewer.append(False)
                        fcntl.flock(probe, fcntl.LOCK_UN)
                    except BlockingIOError:
                        lock_held_during_reviewer.append(True)
                reviewer_runner = AgyLogRunner(
                    antigravity_outputs=[(AGY_SILENT_WARNING, 0)],
                    log_dir=_isolated_agy_log_dir, agy_logs=[AGY_429_LOG],
                )
                reviewer_config = make_config(tmp_path, antigravity_dir=reviewer_dir)
                reviewer_results.append((reviewer_runner, agy.AntigravityBackend().run(
                    reviewer_runner, reviewer_config, "Review PR.", role="reviewer",
                )))
            return super().run_with_log(args, **kwargs)

    coder_runner = CoderAgy(
        antigravity_outputs=[(AGY_SILENT_WARNING, 0)], log_dir=_isolated_agy_log_dir, agy_logs=[AGY_429_LOG],
    )
    coder_config = make_config(tmp_path, antigravity_dir=agy_dir)
    with workdir_claims.workdir_claim_scope():
        coder_result = agy.AntigravityBackend().run(coder_runner, coder_config, "Implement.")
    [(reviewer_runner, reviewer_result)] = reviewer_results
    assert lock_held_during_reviewer == [True]  # the coder held the settings lock
    assert reviewer_runner.agy_homes[0] is not None  # the reviewer skipped it
    assert coder_runner.agy_homes == [None]
    assert coder_result.antigravity_log_quota_evidence is None
    assert reviewer_result.antigravity_log_quota_evidence is None
    assert coder_result.antigravity_log_path is None and reviewer_result.antigravity_log_path is None
