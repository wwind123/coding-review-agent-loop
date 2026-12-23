"""Antigravity quota-group fallback, run-owned memory and early stop (#1236)."""
import contextvars
import threading
from unittest.mock import patch

from agent_loop_helpers import *  # noqa: F403
from coding_review_agent_loop import validated_agent, workdir_claims
from coding_review_agent_loop.agents import antigravity as agy
from coding_review_agent_loop.config import (
    DEFAULT_ANTIGRAVITY_MODELS,
    parse_antigravity_quota_group_overrides,
)
from coding_review_agent_loop.errors import AgentInvocationError, QuotaResetExceededError
from coding_review_agent_loop.reviewer_seats import ReviewerSeat, SeatAgent


def test_named_seat_fallback_stays_local_and_usage_is_separate(tmp_path):
    import json
    from coding_review_agent_loop.cli import run_pr_loop

    first = SeatAgent(ReviewerSeat("flash", "antigravity", ("Model A", "Model B")), tmp_path / "flash")
    second = SeatAgent(ReviewerSeat("opus", "antigravity", ("Model C",)), tmp_path / "opus")
    first.workdir.mkdir()
    second.workdir.mkdir()
    runner = FakeRunner(antigravity_outputs=[
        ("quota exceeded", 1),
        (structured_pr_review(reviewer="flash (Google Antigravity: Model B)"), 0),
        (structured_pr_review(reviewer="opus (Google Antigravity: Model C)"), 0),
    ])
    config = make_config(
        tmp_path, reviewer=(first, second), reviewer_seats=(first, second),
        agent_max_retries=0, pre_review_tests=False,
    )
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    reviews = [
        comment["body"] for comment in runner.pr_payload["comments"]
        if "**Review verdict:**" in comment["body"]
    ]
    assert len(reviews) == 2
    assert any(body.endswith("-- flash (Google Antigravity: Model B)") for body in reviews)
    assert any(body.endswith("-- opus (Google Antigravity: Model C)") for body in reviews)
    models = [cmd[cmd.index("--model") + 1] for cmd, _ in runner.commands
              if cmd and cmd[0] == "agy" and "--model" in cmd]
    assert models == ["Model A", "Model B", "Model C"]
    summary = json.loads(next(config.log_dir.glob("*-usage-summary.json")).read_text())
    assert [call["agent"] for call in summary["calls"]] == ["flash", "flash", "opus"]
    assert [call["backend"] for call in summary["calls"]] == ["antigravity"] * 3
    assert sum(call["validation_status"] == "validated" for call in summary["calls"]) == 2
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    assert len([cmd for cmd, _ in runner.commands if cmd and cmd[0] == "agy" and "--model" in cmd]) == 3


def test_named_seats_share_backend_quota_memory_without_model_substitution(tmp_path):
    first = SeatAgent(ReviewerSeat("flash", "antigravity", (GEM1, OPUS)), tmp_path / "flash")
    second = SeatAgent(ReviewerSeat("other", "antigravity", ("Gemini 3.7 Flash (High)",)), tmp_path / "other")
    first.workdir.mkdir()
    second.workdir.mkdir()
    config = make_config(
        tmp_path, reviewer=(first, second), reviewer_seats=(first, second),
        agent_max_retries=0,
    )
    runner = FakeRunner(antigravity_outputs=[_fail(LIVE_SAMPLE), ("approved", 0)])
    with workdir_claims.workdir_claim_scope():
        response = validated_agent._run_validated_agent(
            runner, agent=first, config=config, prompt="Review", marker_description="none",
            validate=lambda text: text,
        )
        assert response.model_used == OPUS
        with pytest.raises(AgentInvocationError, match="tried no models"):
            validated_agent._run_validated_agent(
                runner, agent=second, config=config, prompt="Review", marker_description="none",
                validate=lambda text: text,
            )
    models = [cmd[cmd.index("--model") + 1] for cmd, _ in runner.commands
              if cmd and cmd[0] == "agy" and "--model" in cmd]
    assert models == [GEM1, OPUS]

LIVE_SAMPLE = (
    "error: RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).\n"
    'AGY_ERROR: {"status":"RESOURCE_EXHAUSTED","error_code":429,"message":"exhausted","retryable":true}'
)
QUOTA_4H = "Error: quota exceeded, try again in 4h"
INDENTED_4H = "Error: quota exceeded\n    daily limit reached\n    plan: pro\n    try again in 4h"
JSON_4H = (
    '{\n  "error": {\n    "code": 429,\n    "status": "RESOURCE_EXHAUSTED",\n'
    '    "details": [\n      {"retryDelay": "14400s"}\n    ]\n  }\n}'
)
HIGH_TRAFFIC = "Error: high traffic, try again in a minute"
OPUS = "claude-opus-5-5-medium"  # the default chain names stable agy ids (#2251)
GEM1 = "gemini-4-hydrogen-high"
# Test-local multi-Gemini chain for walk-mechanics tests that need several
# entries in the gemini quota group. It is a fixture, not a production default.
GEM2 = "Gemini Sibling B (High)"
MULTI_GEMINI_CHAIN = (GEM1, GEM2, "Gemini Sibling C (High)", "Gemini Sibling D (High)", OPUS)
REMOVED_DEFAULT_MODELS = (
    "Gemini 3.8 Flash (High)",
    "Gemini 3.7 Flash (High)",
    "Gemini 3.6 Flash (High)",
    "Gemini 3.1 Pro (High)",
)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _fail(text):
    return (text, 1)


def _turn(tmp_path, outputs, *, agent_max_retries=1, runner=None, **overrides):
    runner = runner or FakeRunner(antigravity_outputs=list(outputs))
    config = make_config(tmp_path, agent_max_retries=agent_max_retries, **overrides)
    logs: list[str] = []
    try:
        with patch("coding_review_agent_loop.validated_agent.log", lambda _c, m: logs.append(m)), \
                patch.object(agy, "log", lambda _c, m: logs.append(m)):
            response = validated_agent._run_validated_agent(
                runner,
                agent="antigravity",
                config=config,
                prompt="PROMPT",
                marker_description="none",
                validate=lambda text: text,
            )
        error = None
    except (AgentInvocationError, QuotaResetExceededError) as exc:
        response, error = None, exc
    cmds = [c for c, _cwd in runner.commands if c[:1] == ["agy"]]
    models = [c[c.index("--model") + 1] for c in cmds if "--model" in c]
    sleeps = [c for c, _cwd in runner.commands if c[:1] == ["sleep"]]
    return response, error, models, sleeps, logs


# --- config / groups -------------------------------------------------------

def test_default_chain_has_opus_last():
    assert DEFAULT_ANTIGRAVITY_MODELS == (GEM1, OPUS)
    assert DEFAULT_ANTIGRAVITY_MODELS[-1] == OPUS


def test_default_chain_quota_groups_are_gemini_then_claude():
    assert [agy.antigravity_quota_group(m) for m in DEFAULT_ANTIGRAVITY_MODELS] == ["gemini", "claude"]


def test_group_derivation_and_override():
    assert agy.antigravity_quota_group("Gemini 3.1 Pro (High)") == "gemini"
    assert agy.antigravity_quota_group(" claude Sonnet 5.5 (Medium)") == "claude"
    assert agy.antigravity_quota_group("Other X") == "model:Other X"
    assert agy.antigravity_quota_group(OPUS, ((OPUS, "gemini"),)) == "gemini"


def test_config_validation_of_cooldown_and_overrides(tmp_path):
    for bad in (0, -1, 3601, True):
        with pytest.raises(AgentLoopError):
            make_config(tmp_path, antigravity_quota_cooldown_seconds=bad)
    with pytest.raises(AgentLoopError):
        make_config(tmp_path, antigravity_quota_groups=(("a", ""),))
    with pytest.raises(AgentLoopError):
        make_config(tmp_path, antigravity_quota_groups=(("a", "g"), ("a", "h")))
    for bad in ("nogroup", "=g", "m="):
        with pytest.raises(AgentLoopError):
            parse_antigravity_quota_group_overrides([bad])
    assert parse_antigravity_quota_group_overrides(["A B (X)=g"]) == (("A B (X)", "g"),)


def test_cli_override_must_name_a_chain_model(tmp_path):
    parser = build_parser()
    base = ["pr", "1", "--repo", "O/R", "--coder", "antigravity", "--reviewer", "codex",
            "--codex-dir", str(tmp_path / "codex"), "--dangerous-agent-permissions"]
    with pytest.raises(AgentLoopError):
        config_from_args(parser.parse_args([*base, "--antigravity-quota-group", "Nope=g"]), FakeRunner())
    config = config_from_args(
        parser.parse_args([*base, "--antigravity-quota-group", f"{OPUS}=gemini"]), FakeRunner()
    )
    assert config.antigravity_quota_groups == ((OPUS, "gemini"),)
    # Narrowing to a single model keeps every override and constructs cleanly.
    state = agy.AntigravityAttemptState.from_config(config, 1)
    assert state.groups[-1] == "gemini"
    assert state.singleton_config(config).antigravity_quota_groups == ((OPUS, "gemini"),)


def test_override_only_on_fallback_entry_survives_singleton(tmp_path):
    config = make_config(
        tmp_path, antigravity_models=MULTI_GEMINI_CHAIN, antigravity_quota_groups=((OPUS, "x"),)
    )
    state = agy.AntigravityAttemptState.from_config(config, 1)
    assert state.groups == ("gemini",) * 4 + ("x",)
    narrowed = state.singleton_config(config)
    assert narrowed.antigravity_models == (GEM1,)
    assert narrowed.antigravity_quota_groups == ((OPUS, "x"),)


# --- validated turns -------------------------------------------------------

def test_quota_on_first_link_skips_gemini_group_without_sleep(tmp_path):
    response, error, models, sleeps, logs = _turn(tmp_path, [_fail(LIVE_SAMPLE), ("ok review", 0)])
    assert error is None and response.text == "ok review"
    assert models == [GEM1, OPUS]
    assert sleeps == []
    assert any("capacity failure after" in line for line in logs)
    assert any("skipping quota group gemini" in line for line in logs)
    assert response.model_used == OPUS


def test_default_chain_quota_exhaustion_jumps_straight_to_opus(tmp_path):
    with workdir_claims.workdir_claim_scope():
        response, error, models, sleeps, _l = _turn(tmp_path, [_fail(QUOTA_4H), ("ok review", 0)])
    assert error is None and response.text == "ok review"
    assert response.model_used == OPUS
    assert models == [GEM1, OPUS]  # no retry of the exhausted model
    assert sleeps == []
    assert not set(models) & set(REMOVED_DEFAULT_MODELS)


def test_default_chain_transient_failures_end_at_opus_with_ordinary_error(tmp_path):
    with workdir_claims.workdir_claim_scope():
        runner = FakeRunner(antigravity_outputs=[_fail(HIGH_TRAFFIC)] * 3)
        _r, error, models, _s, _l = _turn(tmp_path, [], agent_max_retries=1, runner=runner)
        assert runner.antigravity_outputs == []  # every queued failure was consumed
        memory = agy.quota_memory_for_current_run()
        assert all(memory.entry(g) is None for g in ("gemini", "claude"))
    assert models == [GEM1, GEM1, OPUS]
    assert type(error) is AgentInvocationError
    assert not isinstance(error, QuotaResetExceededError)
    assert not str(error).startswith("Antigravity unavailable")
    assert not set(models) & set(REMOVED_DEFAULT_MODELS)


def test_quota_exhaustion_does_not_consume_retry_budget(tmp_path):
    _r, error, models, sleeps, _l = _turn(
        tmp_path, [_fail(LIVE_SAMPLE), _fail(HIGH_TRAFFIC), ("done", 0)], agent_max_retries=1
    )
    assert error is None
    assert models == [GEM1, OPUS, OPUS]
    assert len(sleeps) == 1  # only the transient retry sleeps


def test_transient_failure_retries_same_model_first(tmp_path):
    _r, error, models, sleeps, _l = _turn(tmp_path, [_fail(HIGH_TRAFFIC), ("done", 0)])
    assert error is None
    assert models == [GEM1, GEM1]
    assert len(sleeps) == 1


def test_run_memory_next_turn_and_expiry_with_fake_clock(tmp_path):
    clock = FakeClock()
    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope():
        _t1 = _turn(tmp_path, [_fail(LIVE_SAMPLE), ("one", 0)])
        r2, e2, models2, _s, logs2 = _turn(tmp_path, [("two", 0)])
        assert e2 is None and models2 == [OPUS]
        assert not any("exhausted until" in line for line in logs2)
        clock.now += 601
        r3, e3, models3, _s, logs3 = _turn(tmp_path, [("three", 0)])
        assert models3 == [GEM1]
        assert sum("eligible again" in line for line in logs3) == 1


def test_parsed_long_reset_variants_fall_back_and_expire(tmp_path):
    for frame in (QUOTA_4H, INDENTED_4H, JSON_4H):
        clock = FakeClock()
        with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope():
            _r, error, models, sleeps, _l = _turn(tmp_path, [_fail(frame), ("fine", 0)])
            assert error is None, frame
            assert models == [GEM1, OPUS] and sleeps == []
            entry = agy.quota_memory_for_current_run().entry("gemini")
            assert entry.source == "parsed"
            assert 14390 <= entry.expires_at - clock.now <= 14400
            clock.now += 14401
            assert not agy.quota_memory_for_current_run().is_exhausted("gemini")


def test_all_groups_parsed_long_reset_raises_quota_reset(tmp_path):
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        agy.quota_memory_for_current_run().mark_exhausted(
            "gemini", 14400, "parsed", QUOTA_4H, 0.0, cooldown_seconds=600
        )
        _r, error, models, _s, _l = _turn(tmp_path, [_fail(QUOTA_4H)])
        assert isinstance(error, QuotaResetExceededError)
        assert models == [OPUS]
        assert "quota exhausted. Reset in" in str(error)


def test_cooldown_only_exhaustion_stops_with_unavailable_message(tmp_path):
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        agy.quota_memory_for_current_run().mark_exhausted(
            "gemini", None, "cooldown", LIVE_SAMPLE, 0.0, cooldown_seconds=600
        )
        _r, error, models, sleeps, _l = _turn(tmp_path, [_fail(LIVE_SAMPLE)])
        assert type(error) is AgentInvocationError
        assert str(error).startswith("Antigravity unavailable on all models")
        assert models == [OPUS] and sleeps == []


def test_turn_start_with_every_group_cooling_makes_no_invocation(tmp_path):
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        memory = agy.quota_memory_for_current_run()
        for group in ("gemini", "claude"):
            memory.mark_exhausted(group, None, "cooldown", LIVE_SAMPLE, 0.0, cooldown_seconds=600)
        _r, error, models, sleeps, _l = _turn(tmp_path, [("never", 0)])
        assert str(error).startswith("Antigravity unavailable on all models")
        assert models == [] and sleeps == []


def test_second_exhaustion_after_jump_is_shared_limit_and_third_group_untried(tmp_path):
    chain = (GEM1, OPUS, "Model X")
    _r, error, models, sleeps, _l = _turn(
        tmp_path, [_fail("Error: quota exceeded"), _fail(LIVE_SAMPLE), ("never", 0)],
        antigravity_models=chain,
    )
    assert type(error) is AgentInvocationError
    assert models == [GEM1, OPUS]
    assert "failed the same way" in str(error)
    assert sleeps == []


def test_transient_walk_to_opus_then_exhaustion_jumps_back_to_gemini(tmp_path):
    _r, error, models, _s, _l = _turn(
        tmp_path,
        [_fail(HIGH_TRAFFIC)] * 4 + [_fail(QUOTA_4H), _fail(HIGH_TRAFFIC), _fail(HIGH_TRAFFIC)],
        agent_max_retries=0,
        antigravity_models=MULTI_GEMINI_CHAIN,
    )
    assert models[:5] == list(MULTI_GEMINI_CHAIN)
    assert models[5] == GEM1  # Claude group exhausted; jump back, no raise
    assert not isinstance(error, QuotaResetExceededError)


@pytest.mark.parametrize("chain", [MULTI_GEMINI_CHAIN, DEFAULT_ANTIGRAVITY_MODELS], ids=["multi-gemini", "default"])
def test_unverified_transcript_reset_at_end_of_chain_does_not_raise_quota_reset(tmp_path, chain):
    noise = "reviewing: the quota note says try again in 4h\nmore transcript\n"
    # One retry is spent on the first entry, then the walk reaches Opus, which
    # fails last with the transcript noise. Queue exactly one output per call.
    expected_models = [GEM1, GEM1, *chain[1:]]
    outputs = [_fail(HIGH_TRAFFIC)] * (len(expected_models) - 1) + [_fail(noise + HIGH_TRAFFIC)]
    runner = FakeRunner(antigravity_outputs=list(outputs))
    with workdir_claims.workdir_claim_scope():
        _r, error, models, _s, _l = _turn(
            tmp_path, outputs, agent_max_retries=1, runner=runner, antigravity_models=chain
        )
        memory = agy.quota_memory_for_current_run()
        assert all(memory.entry(g) is None for g in ("gemini", "claude"))
    assert models == expected_models
    assert runner.antigravity_outputs == []  # the end-of-chain noise output was consumed
    assert type(error) is AgentInvocationError
    assert not str(error).startswith("Antigravity unavailable")


def test_sparse_newline_head_header_never_becomes_exhaustion(tmp_path):
    text = "Error: quota exceeded, try again in 4h\n" + "x" * 3000
    capacity = validated_agent.classify_antigravity_capacity(
        text, returncode=1, empty_response=False, signatures=make_config(tmp_path).antigravity_quota_signatures
    )
    assert capacity.is_capacity and capacity.frame == ""
    with workdir_claims.workdir_claim_scope():
        _r, error, models, sleeps, _l = _turn(
            tmp_path, [_fail(text), ("ok", 0)], agent_max_retries=0,
            antigravity_models=MULTI_GEMINI_CHAIN,
        )
        assert error is None
        assert models == [GEM1, GEM2]  # transient sibling fallback, no skip
        assert agy.quota_memory_for_current_run().entry("gemini") is None


def test_shared_limit_message_names_the_actual_last_failure(tmp_path):
    claude_frame = "Error: quota exceeded (claude frame)"
    gemini_frame = "Error: quota exceeded (gemini frame)"
    outputs = [_fail(HIGH_TRAFFIC)] * 4 + [_fail(claude_frame), _fail(gemini_frame)]
    _r, error, models, _s, _l = _turn(
        tmp_path, outputs, agent_max_retries=0, antigravity_models=MULTI_GEMINI_CHAIN
    )
    assert models[-2:] == [OPUS, GEM1]
    assert type(error) is AgentInvocationError
    assert "gemini frame" in str(error) and "claude frame" not in str(error)


def test_remembered_later_group_does_not_override_current_failure_frame(tmp_path):
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        agy.quota_memory_for_current_run().mark_exhausted(
            "claude", None, "cooldown", "Error: quota exceeded (old claude frame)", 0.0,
            cooldown_seconds=600,
        )
        _r, error, _m, _s, _l = _turn(tmp_path, [_fail("Error: quota exceeded (current gemini frame)")])
        assert "current gemini frame" in str(error) and "old claude" not in str(error)


def test_turn_start_stop_reports_most_recent_remembered_frame(tmp_path):
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        memory = agy.quota_memory_for_current_run()
        memory.mark_exhausted("claude", None, "cooldown", "Error: quota (first, claude)", 0.0, cooldown_seconds=600)
        memory.mark_exhausted("gemini", None, "cooldown", "Error: quota (latest, gemini)", 0.0, cooldown_seconds=600)
        _r, error, models, _s, _l = _turn(tmp_path, [("never", 0)])
        assert models == [] and "latest, gemini" in str(error)
        assert error.failure_category == "transient"


def test_expiry_while_opus_runs_then_quota_jumps_back_to_gemini_once(tmp_path):
    clock = FakeClock()

    class ClockAdvancingRunner(FakeRunner):
        def run_with_log(self, args, *, cwd, **kwargs):
            if list(args)[:1] == ["agy"] and not getattr(self, "advanced", False):
                self.advanced = True
                clock.now += 601  # Gemini's 600 s reset passes while Opus is running
            return super().run_with_log(args, cwd=cwd, **kwargs)

    runner = ClockAdvancingRunner(antigravity_outputs=[_fail(LIVE_SAMPLE), ("fine", 0)])
    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope():
        agy.quota_memory_for_current_run().mark_exhausted(
            "gemini", 600, "parsed", "Error: quota 10m", 0.0, cooldown_seconds=600
        )
        response, error, models, sleeps, logs = _turn(tmp_path, [], runner=runner)
    assert error is None and response.text == "fine"
    assert models == [OPUS, GEM1] and sleeps == []
    assert sum("eligible again" in line for line in logs) == 1


def test_all_groups_quoted_json_long_reset_raises_and_ignores_unrelated_groups(tmp_path):
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        memory = agy.quota_memory_for_current_run()
        memory.mark_exhausted("model:unrelated", 60, "parsed", "f", 0.0, cooldown_seconds=600)
        memory.mark_exhausted("gemini", 14400, "parsed", JSON_4H, 0.0, cooldown_seconds=600)
        _r, error, models, _s, _l = _turn(tmp_path, [_fail(JSON_4H.replace("14400s", "18000s"))])
        assert isinstance(error, QuotaResetExceededError)
        assert models == [OPUS]
        assert "Reset in 4h" in str(error)  # earliest chain reset (Gemini's 14400 s), not 60 s


# Bound for the two reviewer turns to meet at the launcher barrier (#1471).
# Barrier.wait returns as soon as both parties arrive, so a green run pays
# nothing; a serialized launcher still raises BrokenBarrierError after it.
_PEER_BARRIER_TIMEOUT_SECONDS = 60.0


def test_parallel_memory_through_production_reviewer_launcher(tmp_path):
    from coding_review_agent_loop import review_rounds

    config = make_config(tmp_path)
    quota = validated_agent.classify_antigravity_quota_exhaustion(
        validated_agent.classify_antigravity_capacity(
            LIVE_SAMPLE, returncode=1, empty_response=False,
            signatures=config.antigravity_quota_signatures,
        )
    )
    logs: list[str] = []
    seen = []
    barrier = threading.Barrier(2)

    def run_turn(reviewer):
        state = agy.AntigravityAttemptState.from_config(config, 1)
        seen.append(state.memory)
        barrier.wait(timeout=_PEER_BARRIER_TIMEOUT_SECONDS)
        state.next_after_quota_exhaustion(quota, 0.0)
        return review_rounds._ReviewerTurnResult(reviewer_name=str(reviewer))

    with patch.object(agy, "_now", FakeClock()), patch.object(agy, "log", lambda _c, m: logs.append(m)), \
            workdir_claims.workdir_claim_scope():
        early = agy.AntigravityAttemptState.from_config(config, 1)
        review_rounds._launch_reviewer_turns(
            FakeRunner(), ["codex", "gemini"], thread_name_prefix="t", run_turn=run_turn
        )
        assert seen[0] is seen[1] is early.memory
        assert sum("exhausted until" in line for line in logs) == 1
        assert early.ensure_eligible_before_attempt() == "ok"
        assert early.models[early.model_index] == OPUS


def test_interleaved_custom_chain_never_invokes_exhausted_group(tmp_path):
    chain = ("Gemini A", "Claude B", "Gemini C")
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        agy.quota_memory_for_current_run().mark_exhausted(
            "gemini", None, "cooldown", LIVE_SAMPLE, 0.0, cooldown_seconds=600
        )
        _r, error, models, _s, _l = _turn(
            tmp_path, [_fail(HIGH_TRAFFIC)] * 4, agent_max_retries=1, antigravity_models=chain
        )
        assert set(models) == {"Claude B"}
        assert error is not None


def test_non_antigravity_agent_keeps_long_reset_raise(tmp_path):
    runner = FakeRunner(codex_outputs=[("Error: rate limit exceeded, try again in 4h", 1)])
    config = make_config(tmp_path, agent_max_retries=1)
    with pytest.raises(QuotaResetExceededError):
        validated_agent._run_validated_agent(
            runner, agent="codex", config=config, prompt="P", marker_description="none",
            validate=lambda t: t,
        )


# --- run ownership / threads ----------------------------------------------

def test_memory_is_owned_by_the_logical_run():
    with patch.object(agy, "_now", FakeClock()):
        with workdir_claims.workdir_claim_scope():
            first = agy.quota_memory_for_current_run()
            first.mark_exhausted("gemini", None, "cooldown", "f", 0.0, cooldown_seconds=600)
            with workdir_claims.workdir_claim_scope():  # nested loop joins the run
                assert agy.quota_memory_for_current_run() is first
                assert agy.quota_memory_for_current_run().is_exhausted("gemini")
        with workdir_claims.workdir_claim_scope():
            assert not agy.quota_memory_for_current_run().is_exhausted("gemini")
    assert agy._run_memories == {}


def test_no_owner_gives_local_memory_per_state(tmp_path):
    config = make_config(tmp_path)
    a = agy.AntigravityAttemptState.from_config(config, 1)
    b = agy.AntigravityAttemptState.from_config(config, 1)
    assert a.memory is not b.memory


def test_parallel_threads_share_run_memory_and_log_once(tmp_path):
    config = make_config(tmp_path)
    logs: list[str] = []
    with patch.object(agy, "_now", FakeClock()), patch.object(agy, "log", lambda _c, m: logs.append(m)), \
            workdir_claims.workdir_claim_scope():
        early = agy.AntigravityAttemptState.from_config(config, 1)
        quota = validated_agent.classify_antigravity_quota_exhaustion(
            validated_agent.classify_antigravity_capacity(
                LIVE_SAMPLE, returncode=1, empty_response=False,
                signatures=config.antigravity_quota_signatures,
            )
        )
        barrier = threading.Barrier(2)
        states = []

        def worker():
            state = agy.AntigravityAttemptState.from_config(config, 1)
            states.append(state)
            barrier.wait()
            state.next_after_quota_exhaustion(quota, 0.0)

        threads = [
            threading.Thread(target=contextvars.copy_context().run, args=(worker,)) for _ in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert states[0].memory is states[1].memory is early.memory
        assert sum("exhausted until" in line for line in logs) == 1
        assert early.ensure_eligible_before_attempt() == "ok"
        assert early.models[early.model_index] == OPUS


def test_unverified_reset_with_retry_budget_on_opus_retries_same_model_then_fails(tmp_path):
    noise = "reviewing: the quota note says try again in 4h\nmore transcript\n"
    with workdir_claims.workdir_claim_scope():
        _r, error, models, sleeps, _l = _turn(
            tmp_path, [_fail(noise + HIGH_TRAFFIC)] * 2, agent_max_retries=1,
            antigravity_models=(OPUS,),
        )
        memory = agy.quota_memory_for_current_run()
        assert memory.entry("claude") is None
    assert models == [OPUS, OPUS]  # same-model retry inside the budget
    assert len(sleeps) == 1
    assert type(error) is AgentInvocationError
    assert not isinstance(error, QuotaResetExceededError)


def test_every_unavailable_stop_is_a_transient_category(tmp_path):
    _r, shared, *_ = _turn(
        tmp_path, [_fail("Error: quota exceeded"), _fail(LIVE_SAMPLE)],
        antigravity_models=(GEM1, OPUS, "Model X"),
    )
    assert shared.failure_category == "transient"
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        _r, error, *_ = _turn(tmp_path, [_fail(LIVE_SAMPLE)] * 2)
        assert str(error).startswith("Antigravity unavailable")
        assert error.failure_category == "transient"


def test_exhausted_antigravity_is_marked_unavailable_not_fatal_in_a_pr_round(tmp_path):
    from agent_loop_helpers import structured_pr_review  # noqa: F401

    runner = FakeRunner(
        codex_outputs=[structured_pr_review(summary="Codex ok.")],
        antigravity_outputs=[_fail(LIVE_SAMPLE)] * 3,
    )
    config = make_config(tmp_path, reviewer=("antigravity", "codex"), review_parallel=False)
    with workdir_claims.workdir_claim_scope():
        with pytest.raises(AgentLoopError) as excinfo:
            run_pr_loop(runner, pr_number=77, config=config)
    # The round finished Codex's review and then stopped for the unavailable reviewer.
    assert any("Codex ok." in c for c in runner.comments)
    assert "unavailable" in str(excinfo.value).lower()


# --- credits-balance exhaustion and auth precedence (#1598) -------------------

CREDITS_OUTPUT = (
    "error: Your AI credits balance is too low to continue.\n"
    'AGY_ERROR: {"short_error":"RESOURCE_EXHAUSTED (code 429): Resource has been exhausted '
    '(e.g. check quota).","status":"RESOURCE_EXHAUSTED","error_code":429,'
    '"code_kind":"http","retryable":true}'
)
RETRYABLE_429 = (
    'AGY_ERROR: {"status":"RESOURCE_EXHAUSTED","error_code":429,'
    '"message":"Resource has been exhausted","retryable":true}'
)


def _gemini_marked():
    return agy.quota_memory_for_current_run().entry("gemini") is not None


def test_credits_exhaustion_falls_back_to_next_group_without_sleep(tmp_path):
    with workdir_claims.workdir_claim_scope():
        response, error, models, sleeps, logs = _turn(
            tmp_path, [_fail(CREDITS_OUTPUT), ("ok review", 0)],
            antigravity_models=(GEM1, OPUS),
        )
        assert error is None and response.model_used == OPUS
        assert models == [GEM1, OPUS]
        assert sleeps == []
        assert _gemini_marked()
        assert agy.quota_memory_for_current_run().entry("gemini").source == "cooldown"
    assert f'Antigravity model "{GEM1}" out of credits; falling back to "{OPUS}"' in logs
    assert any("skipping quota group gemini" in line for line in logs)
    assert not any("non-retryable" in line for line in logs)


def test_credits_exhaustion_on_single_model_chain_is_transient_unavailable(tmp_path):
    _r, error, models, sleeps, _logs = _turn(
        tmp_path, [_fail(CREDITS_OUTPUT)], antigravity_models=(GEM1,)
    )
    assert type(error) is AgentInvocationError
    assert error.failure_category == "transient"
    assert str(error).startswith("Antigravity unavailable on all models")
    assert "check credentials or billing" not in str(error)
    assert models == [GEM1] and sleeps == []


@pytest.mark.parametrize(
    "output",
    [
        "error: invalid api key",
        'AGY_ERROR: {"status":"X","error_code":401,"message":"nope"}',
        'AGY_ERROR: {"status":"X","error_code":403,"message":"nope"}',
        "Error: request timed out (code 429)\n"
        'AGY_ERROR: {"status":"X","error_code":401,"message":"timeout"}',
        "error: Your AI credits balance is too low to continue.\n"
        'AGY_ERROR: {"status":"X","error_code":401,"retryable":true}',
    ],
)
def test_auth_failure_is_one_invocation_without_fallback(tmp_path, output):
    with workdir_claims.workdir_claim_scope():
        _r, error, models, sleeps, logs = _turn(
            tmp_path, [_fail(output), ("never", 0)],
            agent_max_retries=2, antigravity_models=(GEM1, OPUS),
        )
        assert not _gemini_marked()
        assert agy.quota_memory_for_current_run().entry("claude") is None
    assert type(error) is AgentInvocationError
    assert error.failure_category == "non-retryable"
    assert models == [GEM1] and sleeps == []
    assert not any("out of credits" in line for line in logs)


def test_transcript_only_credits_wording_records_no_credits_cooldown(tmp_path):
    output = (
        "The issue quotes: Your AI credits balance is too low to continue.\n"
        "Reviewing the classifier next.\n"
        f"Error: high traffic\n{RETRYABLE_429}"
    )
    with workdir_claims.workdir_claim_scope():
        _r, error, models, sleeps, logs = _turn(
            tmp_path, [_fail(output), ("never", 0)], antigravity_models=(GEM1, OPUS),
        )
        assert not _gemini_marked()
    assert error is not None and error.failure_category == "non-retryable"
    assert models == [GEM1] and sleeps == []
    assert not any("out of credits" in line for line in logs)


def test_dirty_checkout_beats_credits_exemption_in_turn(tmp_path):
    with workdir_claims.workdir_claim_scope():
        _r, error, models, sleeps, logs = _turn(
            tmp_path, [_fail(f"Error: dirty checkout\n{CREDITS_OUTPUT}"), ("never", 0)],
            antigravity_models=(GEM1, OPUS),
        )
        assert not _gemini_marked()
    assert error is not None and error.failure_category == "non-retryable"
    assert models == [GEM1] and sleeps == []
    assert not any("out of credits" in line for line in logs)


def test_nonterminal_status_403_json_keeps_capacity_path(tmp_path):
    output = "\n".join([
        '{"message":"Resource not accessible","status":"403"}',
        "Reading the diff to draft the review...",
        "Checking tests next.",
        "Still drafting.",
        "Almost there.",
        "Error: RESOURCE_EXHAUSTED",
        RETRYABLE_429,
    ])
    with workdir_claims.workdir_claim_scope():
        response, error, models, sleeps, logs = _turn(
            tmp_path, [_fail(output), ("ok review", 0)], antigravity_models=(GEM1, OPUS),
        )
        assert _gemini_marked()
    assert error is None and response.model_used == OPUS
    assert models == [GEM1, OPUS] and sleeps == []
    assert any("capacity failure after" in line for line in logs)


@pytest.mark.parametrize(
    "auth_text",
    ["unauthorized", 'AGY_ERROR: {"status":"X","error_code":401,"message":"nope"}'],
)
def test_typed_target_exec_retry_outranks_antigravity_auth_verdict(tmp_path, auth_text):
    from coding_review_agent_loop.agents.base import AgentResult
    from coding_review_agent_loop.containment import ContainmentEvidence
    from coding_review_agent_loop.runner import CommandResult

    class TargetExecRunner(FakeRunner):
        def target_exec_retry_decision(self, command, errno_value):
            return True, "agy temporarily unavailable/being replaced after successful preflight"

    failed = AgentResult(
        text="",
        raw_output=auth_text,
        returncode=127,
        model_used=GEM1,
        command_result=CommandResult(["agy", "exec"], tmp_path, "", "", 127),
        containment=ContainmentEvidence(
            backend="systemd-cgroup-v2",
            termination_cause="target-exec-error",
            target_exec_errno=2,
            cleanup_confirmed=True,
            diagnostics=("target exec failed (2): missing",),
        ),
    )
    ok = AgentResult(text="ok review", raw_output="ok review", returncode=0, model_used=GEM1)
    from coding_review_agent_loop import response_validation

    with patch_object_in(
        (validated_agent, response_validation), "run_agent_result", side_effect=[failed, ok],
    ) as run_mock:
        response, error, _models, sleeps, logs = _turn(
            tmp_path, [], runner=TargetExecRunner(), antigravity_models=(GEM1, OPUS),
        )
    assert error is None and response.text == "ok review"
    assert run_mock.call_count == 2
    assert len(sleeps) == 1
    assert any("transient failure" in line for line in logs)
    assert not any("non-retryable" in line for line in logs)


def test_bare_json_retryable_credits_frame_causes_no_quota_marking_or_fallback(tmp_path):
    output = (
        "error: Your AI credits balance is too low to continue.\n"
        '{"message":"credits balance too low","code":402,"retryable":true}'
    )
    with workdir_claims.workdir_claim_scope():
        _r, error, models, sleeps, logs = _turn(
            tmp_path, [_fail(output), ("never", 0)], antigravity_models=(GEM1, OPUS),
        )
        assert not _gemini_marked()
    assert error is not None and error.failure_category == "non-retryable"
    assert models == [GEM1] and sleeps == []
    assert not any("out of credits" in line for line in logs)


# --- #1601: opt-in wait for a verified all-groups parsed reset --------------

SIX_HOURS = 6 * 3600


@pytest.fixture
def advancing_sleeper(monkeypatch):
    """Injected quota-wait sleeper that advances the quota-memory clock."""
    from coding_review_agent_loop import quota_wait

    clock = FakeClock()
    slept: list[float] = []

    def sleep(seconds):
        slept.append(seconds)
        clock.now += seconds

    wait_logs: list[str] = []
    monkeypatch.setattr(quota_wait, "_sleeper", sleep)
    monkeypatch.setattr(quota_wait, "log", lambda _c, m: wait_logs.append(m))
    return clock, slept, wait_logs


def test_wait_pre_dispatch_all_parsed_builds_the_normal_first_invocation(tmp_path, advancing_sleeper):
    clock, slept, wait_logs = advancing_sleeper
    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope(), \
            patch.object(validated_agent, "run_agent_result", wraps=validated_agent.run_agent_result) as invoke:
        memory = agy.quota_memory_for_current_run()
        memory.mark_exhausted("gemini", 3600, "parsed", QUOTA_4H, 0.0, cooldown_seconds=600)
        memory.mark_exhausted("claude", 7200, "parsed", QUOTA_4H, 0.0, cooldown_seconds=600)
        response, error, models, sleeps, logs = _turn(
            tmp_path, [("first", 0)], agent_max_retries=0, wait_for_quota_reset_seconds=SIX_HOURS,
        )
    assert error is None and response.text == "first"
    assert models == [GEM1]  # zero dispatches before the wait, one after
    assert invoke.call_count == 1
    assert invoke.call_args.kwargs["prompt"] == "PROMPT"
    assert invoke.call_args.kwargs["session_id"] is None
    assert "attempt_suffix" not in invoke.call_args.kwargs  # not a quota replay
    assert sum(slept) == 3600 + 60 and sleeps == []
    assert any(
        "quota exhausted; waiting until" in line and "(wait 1 of 2)" in line
        for line in wait_logs
    )


def test_wait_pre_dispatch_keeps_a_pending_judgement_reask(tmp_path, advancing_sleeper):
    from coding_review_agent_loop.errors import MissingJudgementFieldError

    clock, slept, wait_logs = advancing_sleeper
    config = make_config(tmp_path, agent_max_retries=0, wait_for_quota_reset_seconds=SIX_HOURS)
    runner = FakeRunner(antigravity_outputs=[("no verdict", 0), ("with verdict", 0)])
    calls = []

    def validate(text):
        calls.append(text)
        if text == "no verdict":
            # A peer reviewer thread exhausts the remaining group meanwhile.
            agy.quota_memory_for_current_run().mark_exhausted(
                "claude", 3600, "parsed", QUOTA_4H, 0.0, cooldown_seconds=600
            )
            raise MissingJudgementFieldError(
                "missing verdict", field_path="verdict", allowed_values=("approved", "blocking")
            )
        return text

    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope(), \
            patch.object(validated_agent, "run_agent_result", wraps=validated_agent.run_agent_result) as invoke:
        agy.quota_memory_for_current_run().mark_exhausted(
            "gemini", 1800, "parsed", QUOTA_4H, 0.0, cooldown_seconds=600
        )
        response = validated_agent._run_validated_agent(
            runner, agent="antigravity", config=config, prompt="PROMPT", marker_description="none",
            validate=validate, session_id="S1",
        )
    assert response.text == "with verdict"
    assert invoke.call_count == 2
    first, second = (call.kwargs for call in invoke.call_args_list)
    assert first["prompt"] == "PROMPT"
    assert second["prompt"] != first["prompt"]  # the pending re-ask, not a stale replay
    assert second["prompt"].startswith("PROMPT") and "verdict" in second["prompt"][len("PROMPT"):]
    assert second["session_id"] == first["session_id"] == "S1"
    assert sum(slept) == 1800 + 60


def test_wait_after_fresh_two_group_shared_limit_replays_failed_invocation(tmp_path, advancing_sleeper):
    clock, slept, wait_logs = advancing_sleeper
    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope(), \
            patch.object(validated_agent, "run_agent_result", wraps=validated_agent.run_agent_result) as invoke:
        response, error, models, sleeps, _logs = _turn(
            tmp_path, [_fail(QUOTA_4H), _fail(QUOTA_4H.replace("4h", "5h")), ("after reset", 0)],
            agent_max_retries=0, wait_for_quota_reset_seconds=SIX_HOURS,
        )
    assert error is None and response.text == "after reset"
    # Waits for the earliest (Gemini) reset, then replays on that group.
    assert models == [GEM1, OPUS, GEM1]
    assert sum(slept) == 14400 + 60 and sleeps == []
    prompts = [call.kwargs["prompt"] for call in invoke.call_args_list]
    assert prompts[2] == prompts[1]


@pytest.mark.parametrize("case", ["untried-group", "cooldown-only", "beyond-duration"])
def test_no_wait_unless_every_group_is_parsed_within_duration(tmp_path, advancing_sleeper, case):
    clock, slept, wait_logs = advancing_sleeper
    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope():
        if case == "untried-group":
            _r, error, models, _s, _l = _turn(
                tmp_path, [_fail(QUOTA_4H), _fail(QUOTA_4H), ("never", 0)],
                antigravity_models=(GEM1, OPUS, "Model X"), wait_for_quota_reset_seconds=SIX_HOURS,
            )
            assert type(error) is AgentInvocationError and "failed the same way" in str(error)
        elif case == "cooldown-only":
            agy.quota_memory_for_current_run().mark_exhausted(
                "gemini", None, "cooldown", LIVE_SAMPLE, 0.0, cooldown_seconds=600
            )
            _r, error, models, _s, _l = _turn(
                tmp_path, [_fail(QUOTA_4H)], wait_for_quota_reset_seconds=SIX_HOURS,
            )
            assert type(error) is AgentInvocationError
            assert str(error).startswith("Antigravity unavailable on all models")
        else:
            _r, error, models, _s, _l = _turn(
                tmp_path, [_fail(QUOTA_4H), _fail(QUOTA_4H)], wait_for_quota_reset_seconds=3600,
            )
            assert isinstance(error, QuotaResetExceededError)
    assert slept == []


# --- silent quota failure read from agy's own CLI log (#1604) -----------------

SILENT = (AGY_SILENT_WARNING + "\n", 0)
AGY_429_LOG = AGY_LOG_STARTUP_LINES + AGY_LOG_429_LINE + "\n"


def _live_agy():
    """The adapter module the backend runs from (another test re-imports it)."""
    import importlib

    return importlib.import_module("coding_review_agent_loop.agents.antigravity")


def _strict_validate(text):
    if not text.startswith("ok"):
        raise AgentLoopError("missing required format")
    return text


def _silent_turn(tmp_path, log_dir, outputs, agy_logs, *, spawn_wall_time=None, **overrides):
    runner = AgyLogRunner(
        antigravity_outputs=list(outputs), log_dir=log_dir, agy_logs=agy_logs,
        spawn_wall_time=spawn_wall_time,
    )
    config = make_config(tmp_path, agent_max_retries=overrides.pop("agent_max_retries", 1), **overrides)
    logs: list[str] = []
    repairs: list[object] = []

    try:
        with patch("coding_review_agent_loop.validated_agent.log", lambda _c, m: logs.append(m)), \
                patch.object(_live_agy(), "log", lambda _c, m: logs.append(m)):
            response = validated_agent._run_validated_agent(
                runner, agent="antigravity", config=config, prompt="PROMPT",
                marker_description="none", validate=_strict_validate,
            )
        error = None
    except (AgentInvocationError, QuotaResetExceededError) as exc:
        response, error = None, exc
    cmds = [c for c, _cwd in runner.commands if c[:1] == ["agy"]]
    models = [c[c.index("--model") + 1] for c in cmds if "--model" in c]
    return response, error, models, logs, repairs, runner


def test_silent_attempt_with_agy_log_429_falls_back_in_the_same_turn(tmp_path, _isolated_agy_log_dir):
    with workdir_claims.workdir_claim_scope():
        response, error, models, logs, repairs, runner = _silent_turn(
            tmp_path, _isolated_agy_log_dir, [SILENT, ("ok review", 0)], [AGY_429_LOG, None],
            antigravity_models=(GEM1, OPUS),
        )
        assert error is None and response.model_used == OPUS
        assert models == [GEM1, OPUS]
        entry = agy.quota_memory_for_current_run().entry("gemini")
        assert entry is not None and entry.source == "cooldown"
    assert repairs == []
    name = runner.written_agy_logs[0].name
    assert (
        f"Antigravity printed no output; agy log {name} shows RESOURCE_EXHAUSTED (code 429); "
        "treating as quota exhaustion"
    ) in logs
    assert any("skipping quota group gemini" in line for line in logs)
    assert not any("retrying in" in line for line in logs)


def test_silent_agy_log_429_on_every_group_stops_unavailable_on_all_models(tmp_path, _isolated_agy_log_dir):
    with workdir_claims.workdir_claim_scope():
        _r, error, models, _logs, repairs, _runner = _silent_turn(
            tmp_path, _isolated_agy_log_dir, [SILENT, SILENT], [AGY_429_LOG, AGY_429_LOG],
            antigravity_models=(GEM1, OPUS),
        )
    assert type(error) is AgentInvocationError
    assert str(error).startswith("Antigravity unavailable on all models")
    assert error.failure_category == "transient"
    assert models == [GEM1, OPUS]
    assert repairs == []


@pytest.mark.parametrize(
    "agy_log", [None, AGY_LOG_STARTUP_LINES + "I1022 02:03:52.000000 1 run.go:1] done\n"],
    ids=["no-log", "log-without-429"],
)
def test_silent_attempt_without_usable_agy_log_keeps_format_failure_path(
    tmp_path, _isolated_agy_log_dir, agy_log
):
    with workdir_claims.workdir_claim_scope():
        _r, error, models, logs, repairs, runner = _silent_turn(
            tmp_path, _isolated_agy_log_dir, [SILENT], [agy_log],
            antigravity_models=(GEM1, OPUS), agent_max_retries=0,
        )
        assert agy.quota_memory_for_current_run().entry("gemini") is None
    assert isinstance(error, AgentInvocationError)
    assert "Antigravity unavailable" not in str(error)
    assert error.failure_category != "transient"
    assert models == [GEM1] * 3  # primary + two same-agent re-asks (#2066)
    assert repairs == []
    assert not any("treating as quota exhaustion" in line for line in logs)
    if agy_log is None:
        assert any("no new matching agy log" in line for line in logs)
        assert "agy log:" not in str(error)
    else:
        path = runner.written_agy_logs[0]
        assert any(f"agy log {path.name} has no RESOURCE_EXHAUSTED 429 line" in line for line in logs)
        assert f"agy log: {path}" in str(error)


def test_silent_attempt_with_unreadable_agy_log_dir_keeps_today_behavior(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr(_live_agy(), "_antigravity_log_dir", lambda: blocker / "log")
    with workdir_claims.workdir_claim_scope():
        _r, error, models, _logs, repairs, _runner = _silent_turn(
            tmp_path, tmp_path / "unused", [SILENT], [None],
            antigravity_models=(GEM1, OPUS), agent_max_retries=0,
        )
        assert agy.quota_memory_for_current_run().entry("gemini") is None
    assert isinstance(error, AgentInvocationError)
    assert models == [GEM1] * 3 and repairs == []  # primary + two same-agent re-asks (#2066)


def test_agy_log_lookup_exception_never_fails_the_turn(tmp_path, _isolated_agy_log_dir, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("lookup exploded")

    monkeypatch.setattr(_live_agy(), "find_antigravity_attempt_log", boom)
    with workdir_claims.workdir_claim_scope():
        _r, error, models, logs, repairs, _runner = _silent_turn(
            tmp_path, _isolated_agy_log_dir, [SILENT], [AGY_429_LOG],
            antigravity_models=(GEM1, OPUS), agent_max_retries=0,
        )
        assert agy.quota_memory_for_current_run().entry("gemini") is None
    assert "lookup exploded" not in str(error)
    assert any("agy log lookup failed: lookup exploded" in line for line in logs)
    assert models == [GEM1] * 3 and repairs == []  # primary + two same-agent re-asks (#2066)


def test_prior_attempt_429_log_near_spawn_leaves_quota_unchanged(tmp_path, _isolated_agy_log_dir):
    import os
    import time

    spawn = time.time()
    prior = _isolated_agy_log_dir / agy_log_name(spawn - 1)
    prior.write_text(AGY_429_LOG, encoding="utf-8")
    os.utime(prior, (spawn - 0.5, spawn - 0.5))
    # Inside both tolerance windows: only the pre-spawn inventory rejects it.
    assert agy.find_antigravity_attempt_log(
        _isolated_agy_log_dir, frozenset(), spawn, spawn + 1
    ).log_path == prior
    with workdir_claims.workdir_claim_scope():
        _r, error, models, logs, repairs, _runner = _silent_turn(
            tmp_path, _isolated_agy_log_dir, [SILENT], [None],
            spawn_wall_time=spawn, antigravity_models=(GEM1, OPUS), agent_max_retries=0,
        )
        assert agy.quota_memory_for_current_run().entry("gemini") is None
        assert agy.quota_memory_for_current_run().entry("claude") is None
    assert models == [GEM1] * 3  # primary + two same-agent re-asks (#2066)
    assert "Antigravity unavailable" not in str(error)
    assert repairs == []
    assert not any("treating as quota exhaustion" in line for line in logs)
    assert any("no new matching agy log" in line for line in logs)


_AGY_LONG_RESET_LOG = AGY_LOG_STARTUP_LINES + AGY_LOG_429_LINE + " retryDelay: 14400s\n"
_AGY_NO_429_LOG = AGY_LOG_STARTUP_LINES + "I1022 02:03:52.000000 1 run.go:1] done\n"


@pytest.mark.parametrize(
    "agy_logs,error_type,prefix,max_retries",
    [
        ([AGY_429_LOG, AGY_429_LOG], AgentInvocationError, "Antigravity unavailable on all models", 1),
        ([_AGY_LONG_RESET_LOG, _AGY_LONG_RESET_LOG], QuotaResetExceededError, "", 1),
        ([_AGY_NO_429_LOG], AgentInvocationError, "", 0),
    ],
    ids=["all-models-stop", "parsed-reset-stop", "ordinary-failure"],
)
def test_every_terminal_error_names_each_located_agy_log(
    tmp_path, _isolated_agy_log_dir, agy_logs, error_type, prefix, max_retries
):
    with workdir_claims.workdir_claim_scope():
        _r, error, _models, _logs, _repairs, runner = _silent_turn(
            tmp_path, _isolated_agy_log_dir, [SILENT] * len(agy_logs), agy_logs,
            antigravity_models=(GEM1, OPUS), agent_max_retries=max_retries,
        )
    assert type(error) is error_type
    assert str(error).startswith(prefix)
    assert len(runner.written_agy_logs) == len(agy_logs)
    for path in runner.written_agy_logs:
        assert f"agy log: {path}." in str(error)


# --- the post-exit agy log lookup is taken under the settings lock (#1614) ----

def _spy_attempt_log_lookup(monkeypatch, on_call):
    live = _live_agy()
    real = live.find_antigravity_attempt_log
    calls: list[tuple] = []

    def spy(*args, **kwargs):
        calls.append(args)
        on_call()
        return real(*args, **kwargs)

    monkeypatch.setattr(live, "find_antigravity_attempt_log", spy)
    return calls


def test_silent_attempt_lists_agy_logs_while_the_settings_lock_is_held(
    tmp_path, _isolated_agy_log_dir, monkeypatch
):
    import fcntl

    live = _live_agy()
    settings_path = tmp_path / "agy-settings" / "settings.json"
    monkeypatch.setattr(live, "_antigravity_settings_path", lambda: settings_path)
    probes: list[str] = []

    def probe_lock():
        with settings_path.with_suffix(".json.lock").open("a+") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                probes.append("held")
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
                probes.append("free")

    calls = _spy_attempt_log_lookup(monkeypatch, probe_lock)
    with workdir_claims.workdir_claim_scope():
        response, error, models, logs, _repairs, runner = _silent_turn(
            tmp_path, _isolated_agy_log_dir, [SILENT, ("ok review", 0)], [AGY_429_LOG, None],
            antigravity_models=(GEM1, OPUS),
        )
        assert agy.quota_memory_for_current_run().entry("gemini") is not None
    assert error is None and response.model_used == OPUS
    assert len(calls) == 1 and probes == ["held"]
    assert any(
        f"agy log {runner.written_agy_logs[0].name} shows RESOURCE_EXHAUSTED" in line
        for line in logs
    )


def test_agy_log_created_after_the_locked_lookup_is_never_a_candidate(
    tmp_path, _isolated_agy_log_dir, monkeypatch
):
    import os
    import time

    live = _live_agy()
    monkeypatch.setattr(
        live, "_antigravity_settings_path", lambda: tmp_path / "agy-settings" / "settings.json"
    )
    spawn = time.time()
    intruder = _isolated_agy_log_dir / agy_log_name(spawn + 1)
    real_remove = live._remove_own_settings_lock_holder

    def plant_then_release(*args, **kwargs):
        # Another agent-loop turn's 429 log, inside this attempt's windows,
        # appears after the lookup but before the settings lock is released.
        intruder.write_text(AGY_429_LOG, encoding="utf-8")
        os.utime(intruder, (spawn + 0.5, spawn + 0.5))
        return real_remove(*args, **kwargs)

    monkeypatch.setattr(live, "_remove_own_settings_lock_holder", plant_then_release)
    with workdir_claims.workdir_claim_scope():
        _r, error, models, logs, repairs, _runner = _silent_turn(
            tmp_path, _isolated_agy_log_dir, [SILENT], [None],
            spawn_wall_time=spawn, antigravity_models=(GEM1, OPUS), agent_max_retries=0,
        )
        assert agy.quota_memory_for_current_run().entry("gemini") is None
    assert intruder.exists()
    # The same file would have been the single candidate for a later listing.
    assert live.find_antigravity_attempt_log(
        _isolated_agy_log_dir, frozenset(), spawn, spawn + 1
    ).log_path == intruder
    assert isinstance(error, AgentInvocationError)
    assert "Antigravity unavailable" not in str(error)
    assert intruder.name not in str(error)
    assert models == [GEM1] * 3 and repairs == []  # primary + two same-agent re-asks (#2066)
    assert not any("treating as quota exhaustion" in line for line in logs)
    assert any("no new matching agy log" in line for line in logs)


def test_non_silent_turn_does_not_list_agy_logs(tmp_path, _isolated_agy_log_dir, monkeypatch):
    calls = _spy_attempt_log_lookup(monkeypatch, lambda: None)
    with workdir_claims.workdir_claim_scope():
        response, error, models, _logs, repairs, _runner = _silent_turn(
            tmp_path, _isolated_agy_log_dir, [("ok review", 0)], [None],
            antigravity_models=(GEM1, OPUS),
        )
    assert error is None and response.model_used == GEM1
    assert models == [GEM1] and repairs == []
    assert calls == []


# --- format-failure fallback and JSON-mode classification (#2029) -------------

NARRATION = "I reviewed the PR as markdown in chat; it looks fine overall."
MODEL_A = "Gemini 4 Hydrogen (Medium)"
MODEL_B = "Gemini 3.8 Flash (High)"


def _state(models, retries):
    return agy.AntigravityAttemptState(tuple(models), retries)


def test_two_format_failures_on_a_move_to_b_without_consuming_retries():
    state = _state((MODEL_A, MODEL_B), 2)
    assert state.next_after_failure(retryable=True, provider_capacity=False, format_failure=True) == "retry"
    assert state.retries_remaining == 1
    assert state.next_after_failure(retryable=True, provider_capacity=False, format_failure=True) == "format-fallback"
    assert state.models[state.model_index] == MODEL_B
    assert state.retries_remaining == 1  # the fallback consumed no chain-wide retry
    assert state.format_failures == {MODEL_A: 2}


def test_one_format_failure_with_no_retries_left_moves_to_b():
    state = _state((MODEL_A, MODEL_B), 0)
    assert state.next_after_failure(retryable=True, provider_capacity=False, format_failure=True) == "format-fallback"
    assert state.models[state.model_index] == MODEL_B


def test_format_failures_on_the_last_model_retry_then_stop():
    state = _state((MODEL_A,), 1)
    assert state.next_after_failure(retryable=True, provider_capacity=False, format_failure=True) == "retry"
    assert state.next_after_failure(retryable=True, provider_capacity=False, format_failure=True) == "stop"
    assert state.model_index == 0


def test_capacity_and_plain_failures_ignore_format_counts():
    state = _state((MODEL_A, MODEL_B), 0)
    assert state.next_after_failure(retryable=True, provider_capacity=True) == "fallback"
    assert state.format_failures == {}
    other = _state((MODEL_A, MODEL_B), 0)
    assert other.next_after_failure(retryable=False, provider_capacity=False) == "stop"
    assert other.model_index == 0


def _review_turn(tmp_path, outputs, *, models, agent_max_retries=1, runner=None):
    runner = runner or FakeRunner(antigravity_outputs=list(outputs))
    config = make_config(
        tmp_path, antigravity_models=tuple(models), agent_max_retries=agent_max_retries,
        agent_retry_backoff_seconds=0,
    )
    logs: list[str] = []
    repairs: list[object] = []

    try:
        with patch("coding_review_agent_loop.validated_agent.log", lambda _c, m: logs.append(m)), \
                patch.object(_live_agy(), "log", lambda _c, m: logs.append(m)):
            response = validated_agent._run_validated_agent(
                runner, agent="antigravity", config=config, prompt="Review this PR.",
                marker_description="structured pr_review",
                validate=lambda text: parse_pr_review(text, reviewer="Antigravity"),
                repair_expected_kind="pr_review", role="reviewer",
            )
        error = None
    except (AgentInvocationError, QuotaResetExceededError) as exc:
        response, error = None, exc
    cmds = [c for c, _cwd in runner.commands if c[:1] == ["agy"]]
    models_run = [c[c.index("--model") + 1] for c in cmds if "--model" in c]
    return response, error, models_run, logs, repairs


def test_repeated_narration_on_a_falls_back_to_b_and_accepts_its_review(tmp_path):
    valid = structured_pr_review(reviewer=f"Google Antigravity: {MODEL_B}")
    with workdir_claims.workdir_claim_scope():
        response, error, models, logs, repairs = _review_turn(
            tmp_path, [(NARRATION, 0)] * 4 + [(valid, 0)], models=(MODEL_A, MODEL_B),
        )
    assert error is None
    assert response.model_used == MODEL_B
    assert response.marker_value.state == "approved"
    # The primary turn and both same-agent re-asks stay on A (#2066); each
    # narration-only outcome then counts as one format failure.
    assert models == [MODEL_A, MODEL_A, MODEL_A, MODEL_A, MODEL_B]
    assert repairs == []  # the substance gate refused repair before any backend call
    assert (
        f"Antigravity: {MODEL_A} produced no recoverable structured payload 2 times; "
        f"falling back to {MODEL_B}"
    ) in logs


def test_single_narration_with_no_retries_falls_back_at_once(tmp_path):
    valid = structured_pr_review(reviewer=f"Google Antigravity: {MODEL_B}")
    with workdir_claims.workdir_claim_scope():
        response, error, models, _logs, _repairs = _review_turn(
            tmp_path, [(NARRATION, 0)] * 3 + [(valid, 0)], models=(MODEL_A, MODEL_B), agent_max_retries=0,
        )
    assert error is None and response.model_used == MODEL_B
    assert models == [MODEL_A, MODEL_A, MODEL_A, MODEL_B]


@pytest.mark.parametrize(
    "models,outputs,expected_models",
    [
        ((MODEL_A,), [(NARRATION, 0)] * 6, [MODEL_A] * 4),
        ((MODEL_A, MODEL_B), [(NARRATION, 0)] * 6, [MODEL_A] * 4 + [MODEL_B]),
    ],
    ids=["single-model", "chain-exhausted"],
)
def test_seat_is_unavailable_only_when_the_chain_is_exhausted(tmp_path, models, outputs, expected_models):
    with workdir_claims.workdir_claim_scope():
        response, error, models_run, logs, repairs = _review_turn(
            tmp_path, outputs, models=models,
        )
    assert response is None
    assert isinstance(error, AgentInvocationError)
    assert error.failure_category == "agent-unavailable"
    assert "response rejected after 2 same-agent re-asks" in str(error)
    assert models_run == expected_models
    # Bounded by max_attempts (len(models) + retries + 2 + the two re-asks),
    # and no synthesized verdict.
    assert len(models_run) <= len(models) + 1 + 2 + 2
    assert repairs == []


def _structured_on(monkeypatch):
    from coding_review_agent_loop.agents import antigravity_structured

    antigravity_structured.reset_structured_output_capability_cache()
    monkeypatch.setattr(
        antigravity_structured, "_probe_agy_help",
        lambda runner, config: "--output-format string\n--json-schema string\n",
    )


def _json_envelope(prefix="agy starting", **fields):
    import json as json_module

    return f"{prefix}\r\n" + json_module.dumps(fields) + "\r\n"


_MULTILINE_NARRATION = (
    "## Review\n\nI looked at the diff carefully.\nThe parser change reads well.\n"
    "The tests cover the new branch.\nI would approve this change."
)


@pytest.mark.parametrize("returncode", [1, 0], ids=["nonzero-exit", "zero-exit"])
@pytest.mark.parametrize("response", ["", _MULTILINE_NARRATION], ids=["empty", "multiline-narration"])
def test_json_mode_quota_frame_is_classified_and_falls_back_by_quota(
    tmp_path, monkeypatch, returncode, response
):
    """The decoded 429 frame stays terminal for classification in every phase (#2029)."""
    _structured_on(monkeypatch)
    failure = _json_envelope(status="ERROR", response=response, error=LIVE_SAMPLE)
    success = _json_envelope(status="SUCCESS", response="prose\n" + structured_pr_review())
    with workdir_claims.workdir_claim_scope():
        response, error, models, logs, repairs = _review_turn(
            tmp_path, [(failure, returncode), (success, 0)], models=(GEM1, OPUS),
        )
        assert _gemini_marked()
    assert error is None and response.model_used == OPUS
    assert models == [GEM1, OPUS]
    assert repairs == []
    assert any("skipping quota group gemini" in line for line in logs)
    assert not any("no recoverable structured payload" in line for line in logs)


def test_json_mode_silent_envelope_still_reads_the_agy_log(tmp_path, monkeypatch, _isolated_agy_log_dir):
    _structured_on(monkeypatch)
    # Only agy's known no-output warning surrounds an empty envelope.
    silent = _json_envelope(AGY_SILENT_WARNING, status="ERROR", response="")
    success = _json_envelope(status="SUCCESS", response=structured_pr_review())
    runner = AgyLogRunner(
        antigravity_outputs=[(silent, 0), (success, 0)], log_dir=_isolated_agy_log_dir,
        agy_logs=[AGY_429_LOG, None],
    )
    with workdir_claims.workdir_claim_scope():
        response, error, models, logs, repairs = _review_turn(
            tmp_path, [], models=(GEM1, OPUS), runner=runner,
        )
        assert _gemini_marked()
    assert error is None and response.model_used == OPUS
    assert models == [GEM1, OPUS]
    assert repairs == []
    assert any("treating as quota exhaustion" in line for line in logs)
    assert not any("no recoverable structured payload" in line for line in logs)


# --- Lock-free --settings reviewer keeps silent-quota evidence (#2220) ------

_HELP_WITH_SETTINGS = "--output-format string\n--json-schema string\n--settings string\n"


@pytest.mark.parametrize("json_mode", [True, False], ids=["json-envelope", "plain-warning"])
def test_lone_settings_reviewer_keeps_silent_quota_evidence(
    tmp_path, monkeypatch, _isolated_agy_log_dir, json_mode
):
    """`silent-quota-lockfree-alone`: a reviewer passing --settings takes no
    settings lock, yet with no overlapping registered agy turn its silent
    attempt still reads the agy-log 429 and takes the quota path."""
    from coding_review_agent_loop.agents import antigravity_structured

    antigravity_structured.reset_structured_output_capability_cache()
    help_text = _HELP_WITH_SETTINGS if json_mode else "--settings string\n"
    monkeypatch.setattr(antigravity_structured, "_probe_agy_help", lambda runner, config: help_text)
    if json_mode:
        silent = _json_envelope(AGY_SILENT_WARNING, status="ERROR", response="")
        success = _json_envelope(status="SUCCESS", response=structured_pr_review())
    else:
        silent = AGY_SILENT_WARNING
        success = f"{PUBLIC_RESPONSE_MARKER}\n{structured_pr_review()}"
    runner = AgyLogRunner(
        antigravity_outputs=[(silent, 0), (success, 0)], log_dir=_isolated_agy_log_dir,
        agy_logs=[AGY_429_LOG, None],
    )
    settings_path = _live_agy()._antigravity_settings_path()
    with workdir_claims.workdir_claim_scope():
        response, error, models, logs, repairs = _review_turn(
            tmp_path, [], models=(GEM1, OPUS), runner=runner,
        )
        assert _gemini_marked()
    assert error is None and response.model_used == OPUS
    assert models == [GEM1, OPUS]
    assert repairs == []
    assert any("treating as quota exhaustion" in line for line in logs)
    cmds = [c for c, _cwd in runner.commands if c[:1] == ["agy"]]
    assert cmds and all("--settings" in c for c in cmds)
    # The lock-free path never created or flocked the shared settings lock.
    assert not settings_path.with_suffix(".json.lock").exists()
    assert not settings_path.exists()


_AGY_DENIAL_LINE = (
    'jetski: no output produced — a tool required the "command" permission that headless '
    "mode cannot prompt for, so it was auto-denied. Add an allow-rule under permissions.allow "
    "in settings.json (e.g. command(<target>)). Alternatively, re-run with "
    "--dangerously-skip-permissions to auto-approve all tools."
)


@pytest.mark.parametrize("returncode", [0, 1], ids=["exit-0", "exit-1"])
@pytest.mark.parametrize("json_mode", [True, False], ids=["json-envelope", "plain-denial"])
def test_denial_only_reviewer_still_reads_its_agy_log_429(
    tmp_path, monkeypatch, _isolated_agy_log_dir, json_mode, returncode
):
    """A denial-only reviewer attempt whose own agy log holds the executor's
    429 takes the quota path, not the tool-denied format failure (#2220):
    agy's denial diagnostic is not an answer, so the silent-attempt log
    lookup still runs through the real backend and validated turn."""
    from coding_review_agent_loop.agents import antigravity_structured

    antigravity_structured.reset_structured_output_capability_cache()
    help_text = _HELP_WITH_SETTINGS if json_mode else "--settings string\n"
    monkeypatch.setattr(antigravity_structured, "_probe_agy_help", lambda runner, config: help_text)
    if json_mode:
        denied = _json_envelope(
            _AGY_DENIAL_LINE, status="SUCCESS", response="",
            denied_actions=[{"action": "command", "display_name": "Bash"}],
        )
        success = _json_envelope(status="SUCCESS", response=structured_pr_review())
    else:
        denied = _AGY_DENIAL_LINE
        success = f"{PUBLIC_RESPONSE_MARKER}\n{structured_pr_review()}"
    runner = AgyLogRunner(
        antigravity_outputs=[(denied, returncode), (success, 0)], log_dir=_isolated_agy_log_dir,
        agy_logs=[AGY_429_LOG, None],
    )
    with workdir_claims.workdir_claim_scope():
        response, error, models, logs, repairs = _review_turn(
            tmp_path, [], models=(GEM1, OPUS), runner=runner,
        )
        assert _gemini_marked()
    assert error is None and response.model_used == OPUS
    assert models == [GEM1, OPUS]
    assert repairs == []
    assert any("treating as quota exhaustion" in line for line in logs)
    assert not any("antigravity_tool_denied" in line for line in logs)


# --- agy rejects a model as an invalid model selection (#2233) ----------------

RETIRED = "Gemini 3.8 Flash (High)"  # agy no longer offers it
RETIRED_B = "Gemini Retired B (High)"
RETIRED_CLAUDE = "Claude Retired (Medium)"
INVALID = 'Error: invalid model selection: "Gemini 3.8 Flash (High)"'
REJECTED_LOG = "rejected by agy (invalid model selection); skipping it for the rest of this run"
AGY_DENIAL = (
    'jetski: no output produced — a tool required the "read_file" permission that headless '
    "mode cannot prompt for, so it was auto-denied."
)


def _invalid(channel="stdout"):
    if channel == "stderr":
        return {"stdout": "", "stderr": INVALID, "returncode": 1}
    return _fail(INVALID)


def _rejected_logs(logs):
    return [line for line in logs if REJECTED_LOG in line]


@pytest.mark.parametrize("channel", ["stdout", "stderr"])
def test_invalid_first_model_falls_through_and_is_skipped_by_later_turns(tmp_path, channel):
    with workdir_claims.workdir_claim_scope():
        response, error, models, sleeps, logs = _turn(
            tmp_path, [_invalid(channel), ("ok review", 0)],
            agent_max_retries=0, antigravity_models=(RETIRED, OPUS),
        )
        assert error is None and response.text == "ok review"
        assert response.model_used == OPUS
        # No retry is needed (retries=0) and nothing sleeps.
        assert models == [RETIRED, OPUS] and sleeps == []
        memory = agy.quota_memory_for_current_run()
        assert memory.is_invalid(RETIRED) and not memory.is_invalid(OPUS)
        assert all(memory.entry(g) is None for g in ("gemini", "claude"))
        assert len(_rejected_logs(logs)) == 1
        assert any(f"{RETIRED} rejected by agy as an invalid model selection; trying {OPUS}" in line
                   for line in logs)
        assert not any("no recoverable structured payload" in line for line in logs)
        # A later turn of the same run never dispatches the rejected model.
        response2, error2, models2, _s, logs2 = _turn(
            tmp_path, [("two", 0)], antigravity_models=(RETIRED, OPUS),
        )
        assert error2 is None and models2 == [OPUS]
        assert _rejected_logs(logs2) == []
    # A different run owner rediscovers it.
    with workdir_claims.workdir_claim_scope():
        assert not agy.quota_memory_for_current_run().is_invalid(RETIRED)
        _r, _e, models3, _s, _l = _turn(
            tmp_path, [("three", 0)], antigravity_models=(RETIRED, OPUS),
        )
        assert models3 == [RETIRED]


def test_reported_sequence_falls_forward_after_format_fallback(tmp_path):
    chain = (GEM1, RETIRED, OPUS)
    with workdir_claims.workdir_claim_scope():
        response, error, models, _s, logs = _turn(
            tmp_path, [(AGY_DENIAL, 0), (AGY_DENIAL, 0), _invalid(), ("ok review", 0)],
            agent_max_retries=1, antigravity_models=chain,
        )
        assert agy.quota_memory_for_current_run().is_invalid(RETIRED)
        assert not agy.quota_memory_for_current_run().is_invalid(GEM1)
    assert error is None and response.model_used == OPUS
    assert models == [GEM1, GEM1, RETIRED, OPUS]


def test_no_later_entry_after_invalid_ends_with_ordinary_transient_failure(tmp_path):
    with workdir_claims.workdir_claim_scope():
        _r, error, models, _s, _l = _turn(
            tmp_path, [_fail(HIGH_TRAFFIC), _invalid(), ("never", 0)],
            agent_max_retries=0, antigravity_models=(GEM1, RETIRED),
        )
        assert models == [GEM1, RETIRED]  # GEM1 is not redispatched in this turn
        assert type(error) is AgentInvocationError
        assert error.failure_category == "transient"
        assert RETIRED in str(error)
        assert "agy rejected every model" not in str(error)
        response, error2, models2, _s, _l = _turn(
            tmp_path, [("later", 0)], antigravity_models=(GEM1, RETIRED),
        )
    assert error2 is None and models2 == [GEM1]


def test_every_chain_model_invalid_is_a_non_retryable_stop(tmp_path):
    chain = (RETIRED, RETIRED_B)
    with workdir_claims.workdir_claim_scope():
        _r, error, models, sleeps, logs = _turn(
            tmp_path, [_invalid(), _invalid(), ("never", 0)],
            agent_max_retries=2, antigravity_models=chain,
            wait_for_quota_reset_seconds=SIX_HOURS,
        )
        assert models == [RETIRED, RETIRED_B] and sleeps == []
        assert type(error) is AgentInvocationError
        assert error.failure_category == "unsupported_model"
        assert f'"{RETIRED}"' in str(error) and f'"{RETIRED_B}"' in str(error)
        assert "agy models" in str(error)
        assert "Antigravity unavailable" not in str(error)
        assert len(_rejected_logs(logs)) == 2
        # A later turn stops before invoking agy.
        _r, error2, models2, _s, _l = _turn(tmp_path, [("never", 0)], antigravity_models=chain)
    assert models2 == []
    assert error2.failure_category == "unsupported_model" and "agy models" in str(error2)


CHAIN_COOLING_BEFORE_INVALID = (GEM1, RETIRED_CLAUDE)


def test_cooling_before_invalid_in_turn_parsed_reset_raises_quota_reset(tmp_path):
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        _r, error, models, sleeps, _l = _turn(
            tmp_path, [_fail(QUOTA_4H), _invalid(), ("never", 0)],
            agent_max_retries=1, antigravity_models=CHAIN_COOLING_BEFORE_INVALID,
        )
    assert models == [GEM1, RETIRED_CLAUDE] and sleeps == []
    assert isinstance(error, QuotaResetExceededError)


def test_cooling_before_invalid_in_turn_cooldown_stops_unavailable(tmp_path):
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        _r, error, models, sleeps, _l = _turn(
            tmp_path, [_fail(LIVE_SAMPLE), _invalid(), ("never", 0)],
            agent_max_retries=1, antigravity_models=CHAIN_COOLING_BEFORE_INVALID,
        )
    assert models == [GEM1, RETIRED_CLAUDE] and sleeps == []
    assert type(error) is AgentInvocationError and error.failure_category == "transient"
    assert str(error).startswith("Antigravity unavailable on all models")
    assert f'rejected by agy as an invalid model selection: "{RETIRED_CLAUDE}"' in str(error)


def test_cooling_before_invalid_in_turn_waits_then_runs_the_earlier_entry(tmp_path, advancing_sleeper):
    clock, slept, _wait_logs = advancing_sleeper
    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope(), \
            patch.object(validated_agent, "run_agent_result", wraps=validated_agent.run_agent_result) as invoke:
        response, error, models, sleeps, _l = _turn(
            tmp_path, [_fail(QUOTA_4H), _invalid(), ("after reset", 0)],
            agent_max_retries=0, antigravity_models=CHAIN_COOLING_BEFORE_INVALID,
            wait_for_quota_reset_seconds=SIX_HOURS,
        )
    assert error is None and response.text == "after reset"
    assert response.model_used == GEM1
    assert models == [GEM1, RETIRED_CLAUDE, GEM1]  # never the rejected model again
    assert sum(slept) == 14400 + 60 and sleeps == []
    # A fresh invocation, not a replay of the dispatch pinned to the rejected model.
    assert invoke.call_args_list[-1].kwargs["config"].antigravity_models == (GEM1,)


@pytest.mark.parametrize("wait", [True, False], ids=["wait", "no-wait"])
def test_turn_starting_past_a_cooling_entry_treats_invalid_as_all_exhausted(
    tmp_path, advancing_sleeper, wait
):
    clock, slept, _wait_logs = advancing_sleeper
    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope():
        agy.quota_memory_for_current_run().mark_exhausted(
            "gemini", 3600, "parsed", QUOTA_4H, 0.0, cooldown_seconds=600
        )
        response, error, models, _s, _l = _turn(
            tmp_path, [_invalid(), ("after reset", 0)],
            agent_max_retries=0, antigravity_models=CHAIN_COOLING_BEFORE_INVALID,
            wait_for_quota_reset_seconds=SIX_HOURS if wait else None,
        )
    if wait:
        assert error is None and response.model_used == GEM1
        assert models == [RETIRED_CLAUDE, GEM1]
        assert sum(slept) == 3600 + 60
    else:
        assert models == [RETIRED_CLAUDE]
        assert isinstance(error, QuotaResetExceededError)
        assert slept == []


@pytest.mark.parametrize("wait", [True, False], ids=["wait", "no-wait"])
def test_invalid_only_group_is_ignored_by_the_verified_reset_wait(tmp_path, advancing_sleeper, wait):
    clock, slept, _wait_logs = advancing_sleeper
    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope():
        memory = agy.quota_memory_for_current_run()
        memory.mark_invalid(RETIRED, INVALID)
        # A stale, shorter cooldown on the invalid-only group never picks the wait.
        memory.mark_exhausted("gemini", 600, "parsed", QUOTA_4H, 0.0, cooldown_seconds=600)
        response, error, models, sleeps, _l = _turn(
            tmp_path, [_fail(QUOTA_4H), ("after reset", 0)],
            agent_max_retries=0, antigravity_models=(RETIRED, OPUS),
            wait_for_quota_reset_seconds=SIX_HOURS if wait else None,
        )
    assert RETIRED not in models
    if wait:
        assert error is None and response.model_used == OPUS
        assert models == [OPUS, OPUS]
        assert sum(slept) == 14400 + 60 and sleeps == []
    else:
        assert models == [OPUS]
        assert isinstance(error, QuotaResetExceededError)


def test_invalid_then_parsed_reset_on_the_remaining_group_in_one_turn(tmp_path, advancing_sleeper):
    clock, slept, _wait_logs = advancing_sleeper
    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope():
        response, error, models, _s, _l = _turn(
            tmp_path, [_invalid(), _fail(QUOTA_4H), ("after reset", 0)],
            agent_max_retries=0, antigravity_models=(RETIRED, OPUS),
            wait_for_quota_reset_seconds=SIX_HOURS,
        )
    assert error is None and response.model_used == OPUS
    assert models == [RETIRED, OPUS, OPUS]
    assert sum(slept) == 14400 + 60


def test_invalid_plus_cooling_stop_uses_only_the_live_group(tmp_path):
    clock = FakeClock()
    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope():
        memory = agy.quota_memory_for_current_run()
        memory.mark_invalid(RETIRED, INVALID)
        memory.mark_exhausted("claude", None, "cooldown", "Error: CLAUDE FRAME", 0.0, cooldown_seconds=600)
        # The invalid-only group cools down sooner and was marked last.
        memory.mark_exhausted("gemini", None, "cooldown", "Error: GEMINI FRAME", 0.0, cooldown_seconds=100)
        expected = memory.reeligible_at(["claude"])
        stale = memory.reeligible_at(["gemini"])
        assert expected != stale
        _r, error, models, sleeps, logs = _turn(
            tmp_path, [("never", 0)], antigravity_models=(RETIRED, OPUS),
        )
        assert models == [] and sleeps == []
        message = str(error)
        assert type(error) is AgentInvocationError and error.failure_category == "transient"
        assert message.startswith("Antigravity unavailable on all models: Error: CLAUDE FRAME")
        assert f"re-eligible from {expected}" in message
        assert f'rejected by agy as an invalid model selection: "{RETIRED}"' in message
        assert f'"{OPUS}"' not in message.split("rejected by agy")[1]
        assert not memory.is_invalid(OPUS)
        assert _rejected_logs(logs) == []


def test_invalid_rejection_with_only_cooling_later_entries_stops_unavailable(tmp_path):
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        agy.quota_memory_for_current_run().mark_exhausted(
            "claude", None, "cooldown", LIVE_SAMPLE, 0.0, cooldown_seconds=600
        )
        _r, error, models, _s, _l = _turn(
            tmp_path, [_invalid(), ("never", 0)], antigravity_models=(RETIRED, OPUS),
        )
    assert models == [RETIRED]
    assert str(error).startswith("Antigravity unavailable on all models")
    assert f'"{RETIRED}"' in str(error)
    assert error.failure_category == "transient"


def test_answer_prose_quoting_the_phrase_is_not_classified(tmp_path):
    prose = "The log said: invalid model selection. Otherwise the change looks fine."
    with workdir_claims.workdir_claim_scope():
        response, error, models, _s, logs = _turn(
            tmp_path, [(prose, 0)], antigravity_models=(GEM1, OPUS),
        )
        assert error is None and response.text == prose
        assert not agy.quota_memory_for_current_run().is_invalid(GEM1)
        _r, _e, models2, _s, _l = _turn(tmp_path, [("again", 0)], antigravity_models=(GEM1, OPUS))
    assert models == [GEM1] and models2 == [GEM1]
    assert _rejected_logs(logs) == []


def test_invalid_model_helper_requires_a_failed_turn_with_no_answer(tmp_path):
    from coding_review_agent_loop.agents.base import AgentResult
    from coding_review_agent_loop.runner import CommandResult

    def result(**kw):
        kw.setdefault("text", INVALID)
        kw.setdefault("raw_output", INVALID)
        kw.setdefault("returncode", 1)
        return AgentResult(**kw)

    assert agy.antigravity_invalid_model_selection(result()) == INVALID
    assert agy.antigravity_invalid_model_selection(result(
        text="", raw_output="",
        command_result=CommandResult(["agy"], tmp_path, "", "INVALID MODEL SELECTION\n", 1),
    )) == "INVALID MODEL SELECTION"
    assert agy.antigravity_invalid_model_selection(result(returncode=0)) is None
    assert agy.antigravity_invalid_model_selection(result(returncode=None)) is None
    assert agy.antigravity_invalid_model_selection(result(response_file_text="answer")) is None
    assert agy.antigravity_invalid_model_selection(result(text_source="structured_output")) is None
    assert agy.antigravity_invalid_model_selection(result(text_source="stdout_marker", text="answer")) is None
    assert agy.antigravity_invalid_model_selection(result(text="", raw_output="other failure")) is None


def test_capture_diagnostics_keep_the_retryable_tooling_path(tmp_path):
    from coding_review_agent_loop.agents.base import AgentResult
    from coding_review_agent_loop import response_validation
    from coding_review_agent_loop.runner import CommandResult

    failed = AgentResult(
        text=INVALID,
        raw_output=INVALID,
        returncode=1,
        model_used=GEM1,
        command_result=CommandResult(
            ["agy", "exec"], tmp_path, INVALID, "", 1,
            capture_diagnostics=("capture_read_failed:OSError:boom",),
        ),
    )
    ok = AgentResult(text="ok review", raw_output="ok review", returncode=0, model_used=GEM1)
    with workdir_claims.workdir_claim_scope():
        with patch_object_in(
            (validated_agent, response_validation), "run_agent_result", side_effect=[failed, ok],
        ) as run_mock:
            response, error, _models, sleeps, logs = _turn(
                tmp_path, [], antigravity_models=(GEM1, OPUS), agent_max_retries=1,
            )
        assert not agy.quota_memory_for_current_run().is_invalid(GEM1)
    assert error is None and response.text == "ok review"
    assert run_mock.call_count == 2
    assert [call.kwargs["config"].antigravity_models for call in run_mock.call_args_list] == [(GEM1,), (GEM1,)]
    assert len(sleeps) == 1
    assert _rejected_logs(logs) == []


# --- attempt-state unit transitions (#2233) -----------------------------------

def _invalid_state(models, memory=None, retries=1):
    return agy.AntigravityAttemptState(tuple(models), retries, memory=memory or agy.AntigravityQuotaGroupMemory())


def test_next_after_invalid_model_transitions():
    state = _invalid_state((RETIRED, GEM1, OPUS))
    assert state.next_after_invalid_model(INVALID) == "fallback"
    assert state.model_index == 1
    assert state.retries_remaining == 1 and state.exhaustion_jumps == 0

    state = _invalid_state((RETIRED, RETIRED_B))
    assert state.next_after_invalid_model(INVALID) == "fallback"
    assert state.next_after_invalid_model(INVALID) == "all-invalid"
    assert state.ensure_eligible_before_attempt() == "all-invalid"

    state = _invalid_state((GEM1, RETIRED_CLAUDE))
    state.model_index = 1  # the turn left GEM1 by a format or capacity fallback
    assert state.next_after_invalid_model(INVALID) == "chain-exhausted"

    with patch.object(agy, "_now", FakeClock()):
        memory = agy.AntigravityQuotaGroupMemory()
        memory.mark_exhausted("gemini", None, "cooldown", "f", 0.0, cooldown_seconds=600)
        state = _invalid_state((GEM1, RETIRED_CLAUDE), memory=memory)
        state.model_index = 1
        assert state.next_after_invalid_model(INVALID) == "all-exhausted"
        assert state.ensure_eligible_before_attempt() == "all-exhausted"


def test_live_groups_exclude_invalid_only_groups():
    memory = agy.AntigravityQuotaGroupMemory()
    state = _invalid_state((RETIRED, GEM1, OPUS), memory=memory)
    assert state._live_groups() == ("gemini", "claude")
    memory.mark_invalid(RETIRED, INVALID)
    assert state._live_groups() == ("gemini", "claude")  # GEM1 keeps gemini live
    memory.mark_invalid(GEM1, INVALID)
    assert state._live_groups() == ("claude",)
    assert state.rejected_models() == (RETIRED, GEM1)


def test_invalid_memory_logs_once_and_is_isolated_between_run_owners(tmp_path):
    config = make_config(tmp_path)
    logs: list[str] = []
    with patch.object(agy, "log", lambda _c, m: logs.append(m)):
        with workdir_claims.workdir_claim_scope():
            memory = agy.quota_memory_for_current_run()
            memory.mark_invalid(RETIRED, INVALID, config)
            memory.mark_invalid(RETIRED, INVALID, config)
            assert memory.invalid_models() == {RETIRED: INVALID}
        with workdir_claims.workdir_claim_scope():
            assert not agy.quota_memory_for_current_run().is_invalid(RETIRED)
    assert len(_rejected_logs(logs)) == 1
    assert "check `agy models`" in logs[0]


# --- only agy's own terminal frame classifies; provider verdicts win (#2233) ---

TRANSCRIPT_QUOTE = (
    "Reviewing validated_agent.py: an `invalid model selection` exit now falls through.\n"
    "The helper reads agy output to decide whether to latch the model.\n"
    "I still need to check the tests.\n"
)


@pytest.mark.parametrize(
    "output,expect_quota_group",
    [
        (TRANSCRIPT_QUOTE + QUOTA_4H, True),
        (TRANSCRIPT_QUOTE + LIVE_SAMPLE, True),
        (TRANSCRIPT_QUOTE + HIGH_TRAFFIC, False),
        (TRANSCRIPT_QUOTE + AGY_DENIAL, False),
        (TRANSCRIPT_QUOTE + "Error: tool process crashed", False),
        ("Error: invalid model selection\n" + QUOTA_4H, True),
    ],
    ids=["quota-frame", "agy-error-429", "capacity", "tool-denied", "unrelated-error",
         "quota-frame-beside-invalid-frame"],
)
def test_failed_turn_quoting_the_phrase_never_latches_the_model(tmp_path, output, expect_quota_group):
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        _r, _error, models, _s, logs = _turn(
            tmp_path, [_fail(output), ("ok review", 0), ("ok review", 0)],
            agent_max_retries=1, antigravity_models=(GEM1, OPUS),
        )
        memory = agy.quota_memory_for_current_run()
        assert not memory.is_invalid(GEM1)
        assert (memory.entry("gemini") is not None) is expect_quota_group
    assert models[0] == GEM1
    assert _rejected_logs(logs) == []
    assert not any("rejected by agy as an invalid model selection" in line for line in logs)


def test_terminal_tool_line_reads_only_agy_frames():
    from coding_review_agent_loop.transient import antigravity_terminal_tool_line

    sig = ("invalid model selection",)
    assert antigravity_terminal_tool_line(INVALID, sig) == INVALID
    assert antigravity_terminal_tool_line("invalid model selection\n", sig) == "invalid model selection"
    assert antigravity_terminal_tool_line(
        "agy v1.2\n" + INVALID, sig
    ) == INVALID
    assert antigravity_terminal_tool_line(TRANSCRIPT_QUOTE, sig) is None
    assert antigravity_terminal_tool_line(TRANSCRIPT_QUOTE + "Error: crashed", sig) is None
    # A quoted frame followed by more transcript is not terminal.
    assert antigravity_terminal_tool_line(
        INVALID + "\n" + TRANSCRIPT_QUOTE + "one\ntwo\nthree\n", sig
    ) is None


# --- stable agy ids and the `agy models` catalog (#2251) ------------------------

# The issue's `agy models` output, with its exact single-tab separators: every
# Gemini label dropped its "4" while the ids stayed the same.
RENAMED_CATALOG = (
    "gemini-4-hydrogen-high\tGemini Hydrogen (High)\n"
    "gemini-4-neon-high\tGemini Neon (High)\n"
    "claude-opus-5-5-medium\tClaude Opus 5.5 (Medium)\n"
)
HYDROGEN_LABEL = "Gemini Hydrogen (High)"
OPUS_LABEL = "Claude Opus 5.5 (Medium)"
STALE_LABEL = "Gemini 4 Hydrogen (High)"


def _catalog_turn(tmp_path, outputs, *, catalog=RENAMED_CATALOG, runner=None, **overrides):
    """``_turn`` with a stubbed catalog; also captures catalog and registry logs."""
    from coding_review_agent_loop.agents import antigravity_models, registry

    runner = runner or FakeRunner(
        antigravity_outputs=list(outputs), antigravity_catalog_outputs=[(catalog, 0)]
    )
    extra: list[str] = []
    with patch.object(antigravity_models, "log", lambda _c, m: extra.append(m)), \
            patch.object(registry, "log", lambda _c, m: extra.append(m)):
        response, error, models, sleeps, logs = _turn(tmp_path, [], runner=runner, **overrides)
    catalog_calls = [c for c, _cwd in runner.commands if c[:1] == ["agy"] and "models" in c]
    return response, error, models, sleeps, logs + extra, catalog_calls


def test_id_entry_resolves_to_the_current_label_and_keeps_the_id_identity(
    tmp_path, agy_catalog_from_runner, monkeypatch
):
    signatures = []
    real_signature = agy.structured_output_signature
    monkeypatch.setattr(
        agy, "structured_output_signature",
        lambda config, model: signatures.append(model) or real_signature(config, model),
    )
    with workdir_claims.workdir_claim_scope():
        response, error, models, sleeps, logs, catalog_calls = _catalog_turn(
            tmp_path, [("ok review", 0)], antigravity_models=(GEM1, OPUS),
        )
        response2, _e, models2, _s, logs2, _c = _catalog_turn(
            tmp_path, [("again", 0)], antigravity_models=(GEM1, OPUS),
            runner=FakeRunner(antigravity_outputs=[("again", 0)]),
        )
        assert agy.quota_memory_for_current_run().invalid_models() == {}
    assert error is None and response.text == "ok review"
    assert models == [HYDROGEN_LABEL] and models2 == [HYDROGEN_LABEL] and sleeps == []
    assert len(catalog_calls) == 1
    assert response.model_used == GEM1 and response2.model_used == GEM1
    resolved = [line for line in logs + logs2 if "resolved to" in line]
    assert resolved == [f'Antigravity model "{GEM1}" resolved to "{HYDROGEN_LABEL}" via agy models']
    assert not any("observed model" in line for line in logs + logs2)
    assert all(model == GEM1 for model in signatures)


def test_id_entry_usage_record_keeps_the_configured_id(tmp_path, agy_catalog_from_runner):
    import json
    from coding_review_agent_loop.cli import run_pr_loop

    seat = SeatAgent(ReviewerSeat("hydrogen", "antigravity", (GEM1, OPUS)), tmp_path / "hydrogen")
    seat.workdir.mkdir()
    runner = FakeRunner(
        antigravity_catalog_outputs=[(RENAMED_CATALOG, 0)],
        antigravity_outputs=[(structured_pr_review(reviewer=f"hydrogen (Google Antigravity: {GEM1})"), 0)],
    )
    config = make_config(
        tmp_path, reviewer=(seat,), reviewer_seats=(seat,), agent_max_retries=0, pre_review_tests=False,
    )
    assert run_pr_loop(runner, pr_number=77, config=config) == 0
    models = [cmd[cmd.index("--model") + 1] for cmd, _ in runner.commands
              if cmd and cmd[0] == "agy" and "--model" in cmd]
    assert models == [HYDROGEN_LABEL]
    summary = json.loads(next(config.log_dir.glob("*-usage-summary.json")).read_text())
    agy_calls = [call for call in summary["calls"] if call.get("backend") == "antigravity"]
    assert agy_calls and all(call["model"] == GEM1 for call in agy_calls)
    assert all(HYDROGEN_LABEL not in json.dumps(call) for call in agy_calls)


def test_no_owner_validated_turn_resolves_once_and_forwards_the_label(
    tmp_path, agy_catalog_from_runner, monkeypatch
):
    from coding_review_agent_loop.agents import antigravity_models

    forwarded = []
    real_argument = agy._antigravity_model_argument

    def spy(runner, config, model):
        forwarded.append(config.antigravity_model_argument)
        return real_argument(runner, config, model)

    monkeypatch.setattr(agy, "_antigravity_model_argument", spy)
    queries = []
    real_query = antigravity_models.query_antigravity_model_catalog
    monkeypatch.setattr(
        antigravity_models, "query_antigravity_model_catalog",
        lambda runner, config: queries.append(1) or real_query(runner, config),
    )
    response, error, models, _s, _l, catalog_calls = _catalog_turn(
        tmp_path, [("ok", 0)], antigravity_models=(GEM1,),
    )
    assert error is None and response.model_used == GEM1
    assert models == [HYDROGEN_LABEL]
    assert len(catalog_calls) == 1 and len(queries) == 1
    assert forwarded == [HYDROGEN_LABEL]


CATALOG_REJECTED = f'Antigravity model "{STALE_LABEL}" is not offered by agy models'


def test_unknown_entry_falls_through_before_dispatch_without_retry_or_quota(
    tmp_path, agy_catalog_from_runner
):
    with workdir_claims.workdir_claim_scope():
        response, error, models, sleeps, logs, catalog_calls = _catalog_turn(
            tmp_path, [("ok review", 0)], agent_max_retries=0,
            antigravity_models=(STALE_LABEL, OPUS),
        )
        memory = agy.quota_memory_for_current_run()
        assert memory.is_invalid(STALE_LABEL) and not memory.is_invalid(OPUS)
        assert memory.catalog_rejection(STALE_LABEL).startswith(CATALOG_REJECTED)
        assert all(memory.entry(g) is None for g in ("gemini", "claude"))
    assert error is None and response.text == "ok review" and response.model_used == OPUS
    assert models == [OPUS_LABEL] and sleeps == []  # no dispatch of the unknown entry
    assert len(catalog_calls) == 1
    rejection = [line for line in logs if line.startswith(CATALOG_REJECTED)]
    assert len(rejection) == 1
    assert "gemini-4-hydrogen-high = Gemini Hydrogen (High)" in rejection[0]
    assert rejection[0].endswith("; skipping it for the rest of this run")
    fallback = [line for line in logs if "is not offered by agy models; trying" in line]
    assert len(fallback) == 1 and f"trying {OPUS} without delay" in fallback[0]
    assert "gemini-4-hydrogen-high = Gemini Hydrogen (High)" in fallback[0]
    # The post-dispatch #2233 wording is never used for a catalog rejection.
    assert _rejected_logs(logs) == []
    assert not any("rejected by agy as an invalid model selection" in line for line in logs)


def test_unknown_entry_skip_on_a_reask_attempt_keeps_the_pending_reask(
    tmp_path, agy_catalog_from_runner, monkeypatch
):
    """A pending re-ask reaching a catalog-rejected entry is dispatched unchanged."""
    from coding_review_agent_loop.errors import MissingJudgementFieldError

    stale_claude = "Claude Opus 5.4 (Medium)"  # outside the gemini group cooled below
    config = make_config(tmp_path, agent_max_retries=0, antigravity_models=(GEM1, stale_claude, OPUS))
    runner = FakeRunner(
        antigravity_catalog_outputs=[(RENAMED_CATALOG, 0)],
        antigravity_outputs=[("no verdict", 0), ("with verdict", 0)],
    )
    carries = []
    real_replace = validated_agent.dataclasses_replace

    def validate(text):
        if text == "no verdict":
            # The rejected response's entry becomes quota-cooling, so the
            # re-ask moves forward onto the catalog-rejected entry first.
            agy.quota_memory_for_current_run().mark_exhausted(
                "gemini", None, "cooldown", QUOTA_4H, 0.0, cooldown_seconds=600
            )
            raise MissingJudgementFieldError(
                "missing verdict", field_path="verdict", allowed_values=("approved", "blocking")
            )
        return text

    def tracking_replace(obj, **changes):
        if "retries" in changes:
            carries.append(changes)
        return real_replace(obj, **changes)

    monkeypatch.setattr(validated_agent, "dataclasses_replace", tracking_replace)
    with workdir_claims.workdir_claim_scope(), \
            patch.object(validated_agent, "run_agent_result", wraps=validated_agent.run_agent_result) as invoke:
        response = validated_agent._run_validated_agent(
            runner, agent="antigravity", config=config, prompt="PROMPT", marker_description="none",
            validate=validate, session_id="S1",
        )
        assert agy.quota_memory_for_current_run().is_invalid(stale_claude)
    assert response.text == "with verdict"
    assert invoke.call_count == 2
    first, second = (call.kwargs for call in invoke.call_args_list)
    assert second["prompt"] != first["prompt"] and "verdict" in second["prompt"][len("PROMPT"):]
    assert second["session_id"] == "S1"
    assert second["config"].antigravity_models == (OPUS,)
    assert carries == []  # _carry_reask_for_retry never ran for the skip


def test_every_entry_unknown_is_the_unsupported_model_stop_with_candidates(
    tmp_path, agy_catalog_from_runner
):
    with workdir_claims.workdir_claim_scope():
        _r, error, models, sleeps, logs, _c = _catalog_turn(
            tmp_path, [("never", 0)], agent_max_retries=2,
            antigravity_models=(STALE_LABEL, "Claude Opus 5.4 (Medium)"),
            wait_for_quota_reset_seconds=SIX_HOURS,
        )
    assert models == [] and sleeps == []
    assert type(error) is AgentInvocationError
    assert error.failure_category == "unsupported_model"
    message = str(error)
    assert "Antigravity unavailable" not in message
    assert CATALOG_REJECTED in message
    assert "gemini-4-hydrogen-high = Gemini Hydrogen (High)" in message
    assert "claude-opus-5-5-medium = Claude Opus 5.5 (Medium)" in message


def test_unknown_later_entry_after_leaving_an_earlier_one_is_chain_exhausted(
    tmp_path, agy_catalog_from_runner
):
    with workdir_claims.workdir_claim_scope():
        _r, error, models, _s, _l, _c = _catalog_turn(
            tmp_path, [_fail(HIGH_TRAFFIC), ("never", 0)], agent_max_retries=0,
            antigravity_models=(GEM1, STALE_LABEL),
        )
    assert models == [HYDROGEN_LABEL]  # the earlier entry is not redispatched
    assert type(error) is AgentInvocationError and error.failure_category == "transient"
    assert CATALOG_REJECTED in str(error)
    assert "gemini-4-hydrogen-high = Gemini Hydrogen (High)" in str(error)
    assert "no later Antigravity chain model remains in this turn" in str(error)


def test_unknown_entry_with_cooling_remaining_entries_uses_the_quota_stop(
    tmp_path, agy_catalog_from_runner
):
    with patch.object(agy, "_now", FakeClock()), workdir_claims.workdir_claim_scope():
        agy.quota_memory_for_current_run().mark_exhausted(
            "claude", None, "cooldown", LIVE_SAMPLE, 0.0, cooldown_seconds=600
        )
        _r, error, models, sleeps, _l, _c = _catalog_turn(
            tmp_path, [("never", 0)], agent_max_retries=1,
            antigravity_models=(STALE_LABEL, OPUS),
        )
        state = agy.AntigravityAttemptState.from_config(
            make_config(tmp_path, antigravity_models=(STALE_LABEL, OPUS)), 1
        )
        assert state._live_groups() == ("claude",)  # the invalid-only group is excluded
    assert models == [] and sleeps == []
    assert type(error) is AgentInvocationError and error.failure_category == "transient"
    assert str(error).startswith("Antigravity unavailable on all models")
    assert CATALOG_REJECTED in str(error)


def test_unknown_entry_with_cooling_remaining_entries_waits_then_runs_the_live_entry(
    tmp_path, agy_catalog_from_runner, advancing_sleeper
):
    clock, slept, _wait_logs = advancing_sleeper
    with patch.object(agy, "_now", clock), workdir_claims.workdir_claim_scope():
        agy.quota_memory_for_current_run().mark_exhausted(
            "claude", 1800, "parsed", QUOTA_4H, 0.0, cooldown_seconds=600
        )
        response, error, models, _s, _l, _c = _catalog_turn(
            tmp_path, [("after wait", 0)], agent_max_retries=0,
            antigravity_models=(STALE_LABEL, OPUS), wait_for_quota_reset_seconds=SIX_HOURS,
        )
    assert error is None and response.text == "after wait"
    assert models == [OPUS_LABEL]  # never a dispatch pinned to the unknown entry
    assert sum(slept) >= 1800


def test_agy_rejecting_a_resolved_label_uses_the_unchanged_2233_path(
    tmp_path, agy_catalog_from_runner
):
    with workdir_claims.workdir_claim_scope():
        response, error, models, _s, logs, _c = _catalog_turn(
            tmp_path, [_invalid(), ("ok review", 0)], agent_max_retries=0,
            antigravity_models=(GEM1, OPUS),
        )
        memory = agy.quota_memory_for_current_run()
        assert memory.is_invalid(GEM1) and memory.catalog_rejection(GEM1) is None
    assert error is None and response.model_used == OPUS
    assert models == [HYDROGEN_LABEL, OPUS_LABEL]
    assert len(_rejected_logs(logs)) == 1
    assert any(f"{GEM1} rejected by agy as an invalid model selection; trying {OPUS}" in line
               for line in logs)


# --- a failed `agy models` query is retried before an entry is marked (#2254) ---

CATALOG_DOWN = ("agy: network unavailable", 1)


def _retry_runner(outputs, *catalogs):
    return FakeRunner(antigravity_outputs=list(outputs), antigravity_catalog_outputs=list(catalogs))


@pytest.mark.parametrize("chain", [(GEM1,), (GEM1, OPUS)], ids=["one-entry", "two-entry"])
def test_rejected_raw_id_is_resent_as_its_label_after_the_catalog_retry(
    tmp_path, agy_catalog_from_runner, chain
):
    runner = _retry_runner([_invalid(), ("ok review", 0)], CATALOG_DOWN, (RENAMED_CATALOG, 0))
    states = []
    real_from_config = agy.AntigravityAttemptState.from_config.__func__

    def capture(cls, *args, **kwargs):
        states.append(real_from_config(cls, *args, **kwargs))
        return states[-1]

    with patch.object(agy.AntigravityAttemptState, "from_config", classmethod(capture)), \
            workdir_claims.workdir_claim_scope():
        response, error, models, sleeps, logs, catalog_calls = _catalog_turn(
            tmp_path, [], runner=runner, agent_max_retries=0, antigravity_models=chain,
        )
        memory = agy.quota_memory_for_current_run()
        assert memory.invalid_models() == {}
        assert all(memory.entry(g) is None for g in ("gemini", "claude"))
    assert error is None and response.text == "ok review" and response.model_used == GEM1
    assert models == [GEM1, HYDROGEN_LABEL] and sleeps == []
    assert len(catalog_calls) == 2
    assert [(s.model_index, s.exhaustion_jumps) for s in states] == [(0, 0)]
    assert _rejected_logs(logs) == []
    resent = [line for line in logs if "was sent to agy unresolved" in line]
    assert len(resent) == 1
    assert f'{GEM1} was sent to agy unresolved; retrying it as "{HYDROGEN_LABEL}"' in resent[0]


def test_resent_label_keeps_the_ordinary_retry_budget(tmp_path, agy_catalog_from_runner):
    runner = _retry_runner(
        [_invalid(), _fail(HIGH_TRAFFIC), ("ok review", 0)], CATALOG_DOWN, (RENAMED_CATALOG, 0)
    )
    with workdir_claims.workdir_claim_scope():
        response, error, models, sleeps, _l, _c = _catalog_turn(
            tmp_path, [], runner=runner, agent_max_retries=1, antigravity_models=(GEM1,),
        )
    assert error is None and response.text == "ok review"
    assert models == [GEM1, HYDROGEN_LABEL, HYDROGEN_LABEL] and len(sleeps) == 1


def test_rejected_raw_ids_with_a_failed_retry_end_in_the_unsupported_model_stop(
    tmp_path, agy_catalog_from_runner
):
    # A third catalog output would recover the turn, so a third query is visible.
    runner = _retry_runner(
        [_invalid(), _invalid(), ("never", 0)], CATALOG_DOWN, CATALOG_DOWN, (RENAMED_CATALOG, 0)
    )
    with workdir_claims.workdir_claim_scope():
        _r, error, models, sleeps, logs, catalog_calls = _catalog_turn(
            tmp_path, [], runner=runner, agent_max_retries=2, antigravity_models=(GEM1, OPUS),
        )
        assert set(agy.quota_memory_for_current_run().invalid_models()) == {GEM1, OPUS}
    assert type(error) is AgentInvocationError and error.failure_category == "unsupported_model"
    assert models == [GEM1, OPUS] and sleeps == []
    assert len(catalog_calls) == 2
    assert not any("was sent to agy unresolved" in line for line in logs)


@pytest.mark.parametrize("after_redispatch", [False, True], ids=["resolved-first", "after-redispatch"])
def test_rejected_label_is_marked_invalid_without_a_second_dispatch(
    tmp_path, agy_catalog_from_runner, after_redispatch
):
    loaded = (RENAMED_CATALOG, 0)
    if after_redispatch:
        runner = _retry_runner(
            [_invalid(), _invalid(), ("ok review", 0)], CATALOG_DOWN, loaded, loaded
        )
        expected = [GEM1, HYDROGEN_LABEL, OPUS_LABEL]
    else:
        runner = _retry_runner([_invalid(), ("ok review", 0)], loaded, loaded)
        expected = [HYDROGEN_LABEL, OPUS_LABEL]
    with workdir_claims.workdir_claim_scope():
        response, error, models, sleeps, logs, catalog_calls = _catalog_turn(
            tmp_path, [], runner=runner, agent_max_retries=0, antigravity_models=(GEM1, OPUS),
        )
        assert set(agy.quota_memory_for_current_run().invalid_models()) == {GEM1}
    assert error is None and response.model_used == OPUS
    assert models == expected and sleeps == []
    assert len(catalog_calls) == (2 if after_redispatch else 1)
    assert len(_rejected_logs(logs)) == 1
