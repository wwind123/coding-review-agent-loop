"""agy model ids and labels resolved through a per-run ``agy models`` catalog (#2251)."""
import contextvars
import threading
from unittest.mock import patch

from agent_loop_helpers import *  # noqa: F403
from coding_review_agent_loop import validated_agent, workdir_claims
from coding_review_agent_loop.agents import antigravity as agy
from coding_review_agent_loop.agents import antigravity_models as catalog_mod
from coding_review_agent_loop.agents.antigravity_models import (
    AntigravityCatalogCache,
    AntigravityModelCatalog,
    CatalogRow,
    antigravity_model_catalog_for_current_run,
    catalog_rejection_message,
    parse_model_catalog_rows,
    resolve_antigravity_model,
)
from coding_review_agent_loop.errors import AgentInvocationError

# The issue's `agy models` output, with its exact single-tab separators.
ISSUE_CATALOG = (
    "gemini-4-hydrogen-high\tGemini Hydrogen (High)\n"
    "gemini-4-neon-high\tGemini Neon (High)\n"
    "claude-opus-5-5-medium\tClaude Opus 5.5 (Medium)\n"
)
HYDROGEN_ID = "gemini-4-hydrogen-high"
HYDROGEN = "Gemini Hydrogen (High)"


def _catalog(raw=ISSUE_CATALOG):
    return AntigravityModelCatalog(parse_model_catalog_rows(raw))


def _agy_models_calls(runner):
    return [c for c, _cwd in runner.commands if c[:1] == ["agy"] and "models" in c]


def _agy_turn_models(runner):
    return [c[c.index("--model") + 1] for c, _cwd in runner.commands
            if c[:1] == ["agy"] and "--model" in c]


# --- parsing -----------------------------------------------------------------

def test_parse_rows_single_tab_multi_space_single_column_and_spinner():
    raw = (
        "\x1b[32mFetching available models...\x1b[0mgemini-4-hydrogen-high\tGemini Hydrogen (High)\n"
        "Available models:\n"
        "gemini-4-neon-high    Gemini Neon (High)\n"
        "  - Legacy Label (Medium)\n"
        "-----\n"
        "warning: something\n"
    )
    assert parse_model_catalog_rows(raw) == (
        CatalogRow(HYDROGEN_ID, HYDROGEN),
        CatalogRow("gemini-4-neon-high", "Gemini Neon (High)"),
        CatalogRow(None, "Legacy Label (Medium)"),
    )
    # The flat set kept by discover_models has every id and label.
    assert agy._parse_model_catalog(raw) == {
        HYDROGEN_ID, HYDROGEN, "gemini-4-neon-high", "Gemini Neon (High)", "Legacy Label (Medium)",
    }


def test_issue_catalog_single_tab_rows_are_two_columns():
    rows = _catalog().rows
    assert [row.model_id for row in rows] == [
        HYDROGEN_ID, "gemini-4-neon-high", "claude-opus-5-5-medium",
    ]
    assert rows[0].label == HYDROGEN


# --- resolution --------------------------------------------------------------

def test_exact_id_resolves_to_current_label_and_exact_label_is_unchanged():
    by_id = resolve_antigravity_model(_catalog(), HYDROGEN_ID)
    assert (by_id.outcome, by_id.argument) == ("exact-id", HYDROGEN)
    by_label = resolve_antigravity_model(_catalog(), HYDROGEN)
    assert (by_label.outcome, by_label.argument) == ("exact-label", HYDROGEN)
    # A legacy one-column label row also resolves exactly.
    legacy = _catalog("Gemini 3.1 Pro (High)\n")
    assert resolve_antigravity_model(legacy, "Gemini 3.1 Pro (High)").argument == "Gemini 3.1 Pro (High)"


def test_normalized_match_only_when_unique_and_never_across_version_or_tier():
    raw = ISSUE_CATALOG + "gemini-4-hydrogen-xhigh\tGemini Hydrogen (XHigh)\n" + (
        "model-a\tModel A\nmodel-a-alt\tmodel  a\n"
    )
    catalog = _catalog(raw)
    variant = resolve_antigravity_model(catalog, "gemini hydrogen  (HIGH)")
    assert (variant.outcome, variant.argument) == ("normalized-label", HYDROGEN)
    # A renamed version is unknown, with the current row among the candidates.
    renamed = resolve_antigravity_model(catalog, "Gemini 4 Hydrogen (High)")
    assert renamed.outcome == "unknown" and renamed.argument == "Gemini 4 Hydrogen (High)"
    assert f"{HYDROGEN_ID} = {HYDROGEN}" in renamed.candidates
    # A tier change never resolves to a different tier.
    tier = resolve_antigravity_model(_catalog("gemini-4-hydrogen-xhigh\tGemini Hydrogen (XHigh)\n"), HYDROGEN)
    assert tier.outcome == "unknown" and tier.argument == HYDROGEN
    # A normalized form matching two rows is ambiguous and lists both.
    ambiguous = resolve_antigravity_model(catalog, "MODEL A")
    assert ambiguous.outcome == "ambiguous" and not ambiguous.resolved
    assert set(ambiguous.candidates) == {"model-a = Model A", "model-a-alt = model  a"}
    assert "matches more than one agy models entry" in catalog_rejection_message("MODEL A", ambiguous)


def test_unknown_entry_message_lists_closest_ids_and_labels():
    resolution = resolve_antigravity_model(_catalog(), "Gemini 4 Hydrogen (High)")
    message = catalog_rejection_message("Gemini 4 Hydrogen (High)", resolution)
    assert message.startswith('Antigravity model "Gemini 4 Hydrogen (High)" is not offered by agy models')
    assert HYDROGEN_ID in message and HYDROGEN in message
    # With no close match, catalog rows are listed instead.
    far = resolve_antigravity_model(_catalog(), "zzz")
    assert far.candidates and all(" = " in c for c in far.candidates)


# --- cache -------------------------------------------------------------------

def _counting_query(result):
    calls = []

    def query(runner, config):
        calls.append(config)
        return result

    return query, calls


def test_one_catalog_call_per_run_across_threads_and_turns_then_requery(tmp_path, monkeypatch):
    query, calls = _counting_query((_catalog(), ""))
    monkeypatch.setattr(catalog_mod, "query_antigravity_model_catalog", query)
    config = make_config(tmp_path)
    with workdir_claims.workdir_claim_scope():
        barrier = threading.Barrier(4)
        caches = []

        def worker():
            cache = antigravity_model_catalog_for_current_run(config)
            barrier.wait()
            cache.get(FakeRunner(), config)
            caches.append(cache)

        threads = [
            threading.Thread(target=contextvars.copy_context().run, args=(worker,)) for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len({id(c) for c in caches}) == 1
        # A later turn (round) of the same run reuses the cache.
        state = agy.AntigravityAttemptState.from_config(config, 1)
        assert state.resolve_current(FakeRunner(), config).argument == HYDROGEN
        assert len(calls) == 1
    assert catalog_mod._run_caches == {}
    with workdir_claims.workdir_claim_scope():
        antigravity_model_catalog_for_current_run(config).get(FakeRunner(), config)
    assert len(calls) == 2


def test_no_owner_local_holder_queries_once(tmp_path, monkeypatch):
    query, calls = _counting_query((_catalog(), ""))
    monkeypatch.setattr(catalog_mod, "query_antigravity_model_catalog", query)
    config = make_config(tmp_path)
    holder = AntigravityCatalogCache()
    assert antigravity_model_catalog_for_current_run(config, local=holder) is holder
    holder.get(FakeRunner(), config)
    holder.get(FakeRunner(), config)
    assert len(calls) == 1
    # Without a holder, a direct call gets a fresh one-call holder.
    assert antigravity_model_catalog_for_current_run(config) is not holder


def _run_turn(runner, config):
    return validated_agent._run_validated_agent(
        runner, agent="antigravity", config=config, prompt="P",
        marker_description="none", validate=lambda text: text,
    )


UNAVAILABLE = "passing configured model names to agy unchanged"


@pytest.mark.parametrize(
    "catalog_output",
    [("agy: not logged in", 1), ("", 0), ("Fetching available models...", 0), None],
    ids=["nonzero", "empty", "unparseable", "timeout"],
)
def test_catalog_failure_is_retried_once_then_final_and_passes_through(
    tmp_path, agy_catalog_from_runner, monkeypatch, catalog_output
):
    """Two failed queries over three turns (#2254): no third query, raw ids throughout."""
    runner = FakeRunner(
        antigravity_catalog_outputs=[catalog_output] * 2 if catalog_output else [],
        antigravity_outputs=[("one", 0), ("two", 0), ("three", 0)],
    )
    real_query = catalog_mod.query_antigravity_model_catalog
    queries = []

    def query(run, config):
        queries.append(len(_agy_turn_models(runner)))
        if catalog_output is None:
            raise TimeoutError("timed out")
        return real_query(run, config)

    monkeypatch.setattr(catalog_mod, "query_antigravity_model_catalog", query)
    config = make_config(tmp_path, antigravity_models=(HYDROGEN_ID, "claude-opus-5-5-medium"))
    logs: list[str] = []
    with patch.object(catalog_mod, "log", lambda _c, m: logs.append(m)), \
            workdir_claims.workdir_claim_scope():
        texts = [_run_turn(runner, config).text for _ in range(3)]
        assert agy.quota_memory_for_current_run().invalid_models() == {}
    assert texts == ["one", "two", "three"]
    assert queries == [0, 1]  # one before each of the first two turns, none in the third
    assert _agy_turn_models(runner) == [HYDROGEN_ID] * 3
    unavailable = [line for line in logs if "model catalog unavailable" in line]
    assert len(unavailable) == 2
    assert unavailable[0].endswith(f"{UNAVAILABLE}; will retry the query once")
    assert unavailable[1].endswith(f"{UNAVAILABLE} for the rest of this run")


@pytest.mark.parametrize("failure", ["nonzero", "timeout"])
def test_catalog_recovers_on_a_later_turn_of_the_run(tmp_path, monkeypatch, failure):
    queries = []

    def query(_runner, _config):
        queries.append(1)
        if len(queries) > 1:
            return _catalog(), ""
        if failure == "timeout":
            raise TimeoutError("timed out")
        return None, "agy: not logged in"

    monkeypatch.setattr(catalog_mod, "query_antigravity_model_catalog", query)
    runner = FakeRunner(antigravity_outputs=[("one", 0), ("two", 0), ("three", 0)])
    config = make_config(tmp_path, antigravity_models=(HYDROGEN_ID,))
    counts = []
    with workdir_claims.workdir_claim_scope():
        for _ in range(3):
            assert _run_turn(runner, config).model_used == HYDROGEN_ID
            counts.append(len(queries))
        assert agy.quota_memory_for_current_run().invalid_models() == {}
    assert _agy_turn_models(runner) == [HYDROGEN_ID, HYDROGEN, HYDROGEN]
    assert counts == [1, 2, 2]


def test_threads_waiting_on_a_failing_query_share_it_and_leave_the_retry(tmp_path, monkeypatch):
    started, release = threading.Event(), threading.Event()
    queries = []

    def query(_runner, _config):
        queries.append(1)
        if len(queries) > 1:
            return _catalog(), ""
        started.set()
        assert release.wait(10)
        return None, "timed out"

    monkeypatch.setattr(catalog_mod, "query_antigravity_model_catalog", query)
    config = make_config(tmp_path)

    class ObservedLock:
        """Counts callers that reached the lock, i.e. already read the counter."""

        def __init__(self):
            self.lock = threading.Lock()
            self.arrivals = threading.Semaphore(0)

        def __enter__(self):
            self.arrivals.release()
            self.lock.acquire()

        def __exit__(self, *_exc):
            self.lock.release()

    lock = ObservedLock()
    cache = AntigravityCatalogCache(_lock=lock)
    results = []
    threads = [
        threading.Thread(target=lambda: results.append(cache.get(FakeRunner(), config)), daemon=True)
        for _ in range(4)
    ]
    threads[0].start()
    assert started.wait(10)
    # The other callers arrive only while the first query is running.
    for thread in threads[1:]:
        thread.start()
    try:
        for _ in threads:
            assert lock.arrivals.acquire(timeout=10)
    finally:
        release.set()
    for thread in threads:
        thread.join(10)
    assert results == [None] * 4
    assert len(queries) == 1  # no waiter spent the retry
    assert cache.get(FakeRunner(), config) == _catalog()
    assert len(queries) == 2


@pytest.mark.parametrize("failure", ["raises", "home"])
def test_catalog_exception_or_private_home_failure_passes_through(tmp_path, monkeypatch, failure):
    config = make_config(tmp_path)
    runner = FakeRunner()
    if failure == "raises":
        monkeypatch.setattr(runner, "run_with_log", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("timed out")))
    else:
        def broken(*_a, **_k):
            raise OSError("no space")

        monkeypatch.setattr(agy, "prepare_private_agy_home", broken)
    rows, reason = agy.AntigravityBackend().discover_model_catalog(runner, config, timeout_seconds=5)
    assert rows is None and reason
    cache = AntigravityCatalogCache()
    monkeypatch.setattr(
        catalog_mod, "query_antigravity_model_catalog",
        lambda r, c: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert cache.get(runner, config) is None and cache.reason == "boom"


def test_catalog_query_uses_a_private_home_and_leaves_operator_settings_untouched(
    tmp_path, _isolated_agy_private_home_root
):
    settings_path = agy._antigravity_settings_path()
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text('{"operator": true}\n', encoding="utf-8")
    envs = []

    class RecordingRunner(FakeRunner):
        def run_with_log(self, args, **kwargs):
            envs.append(dict(kwargs.get("env") or {}))
            return super().run_with_log(args, **kwargs)

    runner = RecordingRunner(antigravity_catalog_outputs=[(ISSUE_CATALOG, 0)])
    rows, _detail = agy.AntigravityBackend().discover_model_catalog(
        runner, make_config(tmp_path), timeout_seconds=5
    )
    assert rows is not None and rows[0] == CatalogRow(HYDROGEN_ID, HYDROGEN)
    home = envs[0]["HOME"]
    assert home.startswith(str(_isolated_agy_private_home_root))
    assert not Path(home).exists()  # removed afterwards
    assert settings_path.read_text(encoding="utf-8") == '{"operator": true}\n'


# --- label entries and the legacy single-model flag ---------------------------

def test_exact_label_passes_unchanged_and_legacy_id_resolves(tmp_path, agy_catalog_from_runner):
    for config_kwargs, expected in (
        ({"antigravity_models": (HYDROGEN,)}, HYDROGEN),
        ({"antigravity_model": HYDROGEN_ID}, HYDROGEN),
    ):
        runner = FakeRunner(
            antigravity_catalog_outputs=[(ISSUE_CATALOG, 0)], antigravity_outputs=[("ok", 0)],
        )
        config = make_config(tmp_path, **config_kwargs)
        response = validated_agent._run_validated_agent(
            runner, agent="antigravity", config=config, prompt="P",
            marker_description="none", validate=lambda text: text,
        )
        assert _agy_turn_models(runner) == [expected]
        assert response.model_used == config.antigravity_models[0]


def test_cli_legacy_flag_accepts_an_id(tmp_path):
    base = ["pr", "1", "--repo", "O/R", "--coder", "antigravity", "--reviewer", "codex",
            "--codex-dir", str(tmp_path / "codex"), "--dangerous-agent-permissions"]
    config = config_from_args(
        build_parser().parse_args([*base, "--antigravity-model", HYDROGEN_ID]), FakeRunner()
    )
    assert config.antigravity_models == (HYDROGEN_ID,)
    assert agy.antigravity_quota_group(config.antigravity_models[0]) == "gemini"
    config = config_from_args(
        build_parser().parse_args([*base, "--antigravity-models", HYDROGEN_ID, "claude-opus-5-5-medium",
                                   "--antigravity-quota-group", f"{HYDROGEN_ID}=g"]),
        FakeRunner(),
    )
    assert config.antigravity_quota_groups == ((HYDROGEN_ID, "g"),)


def test_no_real_agy_fixture_makes_the_catalog_unavailable(tmp_path):
    runner = FakeRunner(antigravity_outputs=[("ok", 0)])
    config = make_config(tmp_path, antigravity_models=(HYDROGEN_ID,))
    validated_agent._run_validated_agent(
        runner, agent="antigravity", config=config, prompt="P",
        marker_description="none", validate=lambda text: text,
    )
    assert _agy_models_calls(runner) == []
    assert _agy_turn_models(runner) == [HYDROGEN_ID]


def test_unknown_entry_never_appears_in_models_tried(tmp_path, agy_catalog_from_runner):
    runner = FakeRunner(
        antigravity_catalog_outputs=[(ISSUE_CATALOG, 0)],
        antigravity_outputs=[("quota exceeded", 1)],
    )
    config = make_config(
        tmp_path, agent_max_retries=0,
        antigravity_models=("Gemini 4 Hydrogen (High)", "claude-opus-5-5-medium"),
    )
    with pytest.raises(AgentInvocationError) as excinfo:
        validated_agent._run_validated_agent(
            runner, agent="antigravity", config=config, prompt="P",
            marker_description="none", validate=lambda text: text,
        )
    assert "tried claude-opus-5-5-medium;" in str(excinfo.value)
    assert '"Gemini 4 Hydrogen (High)" is not offered by agy models' in str(excinfo.value)
