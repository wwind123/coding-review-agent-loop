"""Real pytest + pytest-xdist tests for the injected worker-cap plugin (issue #848).

Each case runs an inner pytest in a subprocess with the wrapper-private spec
and reads the plugin's JSON-lines report.  The module skips cleanly when
pytest-xdist is not installed in the running interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import tempfile
from pathlib import Path

import pytest

pytest.importorskip("xdist")

from coding_review_agent_loop.test_workers import (  # noqa: E402
    ENV_WORKER_CAP_NESTED,
    ENV_WORKER_CAP_SPEC,
    PLUGIN_MODULE,
    analyze_worker_report,
    apply_worker_budget,
    plugin_directory,
    WorkerBudget,
)

TESTS = textwrap.dedent(
    """
    import os

    def _mark(name):
        path = os.environ.get("RAN_MARKER")
        if path:
            with open(path, "a") as stream:
                stream.write(name + "\\n")

    def test_one():
        _mark("one")

    def test_two():
        _mark("two")

    def test_three():
        _mark("three")

    def test_four():
        _mark("four")
    """
)

_SCRUB = (
    "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_XDIST_AUTO_NUM_WORKERS",
    ENV_WORKER_CAP_SPEC, ENV_WORKER_CAP_NESTED, "PYTEST_XDIST_WORKER",
)


def _project(tmp_path: Path, files: dict[str, str] | None = None) -> Path:
    project = tmp_path / "project"
    project.mkdir()
    (project / "test_cases.py").write_text(TESTS, encoding="utf-8")
    for name, content in (files or {}).items():
        path = project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(content), encoding="utf-8")
    return project


def _run(
    project: Path,
    args: list[str],
    *,
    budget: int = 3,
    mode: str = "clamp",
    env: dict[str, str] | None = None,
    inject_token: bool = True,
    report: Path | None = None,
    command: list[str] | None = None,
    timeout: float = 120,
    default_workers: int | None = None,
    host_cap: int | None = None,
):
    report = report or (project.parent / "report.jsonl")
    marker = project.parent / "ran.txt"
    for path in (report, marker):
        if path.exists():
            path.unlink()
    child_env = {key: value for key, value in os.environ.items() if key not in _SCRUB}
    child_env["PYTHONPATH"] = os.pathsep.join(
        [str(plugin_directory()), str(Path(__file__).resolve().parents[1] / "src")]
    )
    child_env["PYTEST_PLUGINS"] = PLUGIN_MODULE
    child_env["PYTEST_XDIST_AUTO_NUM_WORKERS"] = "8"
    child_env["RAN_MARKER"] = str(marker)
    spec = {"version": 1, "budget": budget, "mode": mode, "report": str(report)}
    if default_workers is not None:
        spec["default_workers"] = default_workers
    if host_cap is not None:
        spec["host_cap"] = host_cap
    child_env[ENV_WORKER_CAP_SPEC] = json.dumps(spec)
    child_env.update(env or {})
    for key, value in list(child_env.items()):
        if value is None:
            del child_env[key]
    session_root = Path(tempfile.mkdtemp(prefix="pytest-sessions-", dir=project.parent))
    child_env["WORKER_TEST_TEMP_ROOT"] = str(session_root)
    argv = command or [
        sys.executable, "-m", "pytest", *(["-p", PLUGIN_MODULE] if inject_token else []),
        "-p", "no:cacheprovider", "-q", "--basetemp=" + str(session_root / "direct"), *args,
    ]
    from private_directory_helpers import run_owned_child

    proc = run_owned_child(argv, cwd=project, env=child_env, timeout=timeout, owned=session_root)
    rows = []
    if report.exists():
        rows = [json.loads(line) for line in report.read_text().splitlines() if line.strip()]
    ran = marker.read_text().split() if marker.exists() else []
    return proc, rows, ran


def _only(rows, kind):
    return [row for row in rows if row.get("kind") == kind]


def _confirmed(rows):
    (row,) = _only(rows, "confirmed")
    return row


# ---------------------------------------------------------------------------
# Option sources (clamp and refuse)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "files, args, env",
    [
        ({}, ["-n", "12"], {}),
        ({}, ["--numprocesses=12"], {}),
        ({}, ["-n", "auto"], {}),
        ({}, [], {"PYTEST_ADDOPTS": "-n 12"}),
        ({}, ["-o", "addopts=-n 9"], {}),
        ({"pytest.ini": "[pytest]\naddopts = -n 12\n"}, [], {}),
        ({"pyproject.toml": "[tool.pytest.ini_options]\naddopts = '-n 12'\n"}, [], {}),
        ({"alt.ini": "[pytest]\naddopts = -n 12\n"}, ["-calt.ini"], {}),
        ({"alt.ini": "[pytest]\naddopts = -n 12\n"}, ["--config-file=alt.ini"], {}),
    ],
)
def test_clamp_lowers_every_option_source(tmp_path, files, args, env):
    project = _project(tmp_path, files)
    proc, rows, ran = _run(project, args, budget=3, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    confirmed = _confirmed(rows)
    assert confirmed["effective"] == 3
    assert confirmed["action"] == "clamped"
    assert sorted(ran) == ["four", "one", "three", "two"]
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="direct-pytest", mode="clamp")
    assert analysis.workers_cohort == "3"


def test_nested_ini_selected_by_rootdir_rules(tmp_path):
    project = _project(tmp_path, {"tests/nested/pytest.ini": "[pytest]\naddopts = -n 12\n"})
    (project / "tests" / "nested" / "test_nested.py").write_text(TESTS, encoding="utf-8")
    proc, rows, _ran = _run(project, ["tests/nested"], budget=3)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _confirmed(rows)["effective"] == 3


@pytest.mark.parametrize(
    "files, args, env, expected",
    [
        ({"pytest.ini": "[pytest]\naddopts = -n 12\n"}, [], {"PYTEST_ADDOPTS": "-n 0"}, 0),
        ({"pytest.ini": "[pytest]\naddopts = -n 12\n"}, ["-o", "addopts=-n 2"], {}, 2),
        ({}, ["-n", "2"], {}, 2),
        ({}, [], {}, 0),
    ],
)
def test_serial_and_in_budget_values_are_never_raised(tmp_path, files, args, env, expected):
    project = _project(tmp_path, files)
    proc, rows, _ran = _run(project, args, budget=3, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    confirmed = _confirmed(rows)
    assert confirmed["effective"] == expected
    assert confirmed["action"] == "unchanged"


@pytest.mark.parametrize(
    "files, args, env, stage",
    [
        ({}, ["-n", "8"], {}, "cmdline"),
        ({"pytest.ini": "[pytest]\naddopts = -n 8\n"}, [], {}, "cmdline"),
        ({}, [], {"PYTEST_ADDOPTS": "-n 8"}, "cmdline"),
        ({}, ["-o", "addopts=-n 8"], {}, "cmdline"),
        ({}, ["-n", "auto"], {}, "auto"),
        ({}, ["--dist=load", "--tx", "8*popen"], {}, "setupnodes"),
        ({}, ["-n", "8", "--maxprocesses=4"], {}, "cmdline"),
        ({}, ["-n", "auto", "--maxprocesses=4"], {}, "auto"),
    ],
)
def test_refuse_writes_one_refused_line_before_any_test(tmp_path, files, args, env, stage):
    project = _project(tmp_path, files)
    proc, rows, ran = _run(project, args, budget=2, mode="refuse", env=env)
    assert proc.returncode == 4, proc.stdout + proc.stderr
    assert ran == []
    refused = _only(rows, "refused")
    assert len(refused) == 1 and refused[0]["stage"] == stage
    assert not _only(rows, "confirmed")
    assert "agent-loop worker budget refused" in proc.stdout + proc.stderr
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="direct-pytest", mode="refuse")
    assert analysis.direct_refusal


@pytest.mark.parametrize(
    "files, args",
    [
        ({}, ["-n", "8", "--maxprocesses=2"]),
        ({}, ["-n", "auto", "--maxprocesses=2"]),
        ({"pytest.ini": "[pytest]\naddopts = -n 8\n"}, ["--maxprocesses=2"]),
    ],
)
def test_refuse_honours_maxprocesses(tmp_path, files, args):
    project = _project(tmp_path, files)
    proc, rows, ran = _run(project, args, budget=2, mode="refuse")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    confirmed = _confirmed(rows)
    assert confirmed["effective"] == 2 and confirmed["action"] == "unchanged"
    assert len(ran) == 4


# ---------------------------------------------------------------------------
# Auto-resolution hook, hook ordering and node creation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("hook_value, expected", [(16, 3), (1, 1)])
def test_repository_auto_hook_is_capped_through_new_style_wrapper(tmp_path, hook_value, expected):
    project = _project(tmp_path, {"conftest.py": f"def pytest_xdist_auto_num_workers(config):\n    return {hook_value}\n"})
    proc, rows, _ran = _run(project, ["-n", "auto"], budget=3)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    confirmed = _confirmed(rows)
    assert confirmed["auto_raw"] == hook_value
    assert confirmed["effective"] == expected
    refuse_proc, refuse_rows, ran = _run(project, ["-n", "auto"], budget=3, mode="refuse")
    if hook_value > 3:
        assert refuse_proc.returncode == 4 and ran == []
        assert _only(refuse_rows, "refused")[0]["stage"] == "auto"
    else:
        assert refuse_proc.returncode == 0


@pytest.mark.parametrize("inject_token", [True, False])
@pytest.mark.parametrize("source", ["argv", "addopts"])
def test_budget_one_runs_serially_in_every_registration_order(tmp_path, inject_token, source):
    project = _project(tmp_path)
    args = ["-n", "4"] if source == "argv" else []
    env = {"PYTEST_ADDOPTS": "-n 4"} if source == "addopts" else {}
    proc, rows, ran = _run(project, args, budget=1, env=env, inject_token=inject_token)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    confirmed = _confirmed(rows)
    assert confirmed["effective"] == 0 and confirmed["action"] == "clamped"
    assert not _only(rows, "decision")
    assert len(ran) == 4


def test_session_start_and_inner_setupnodes_changes_are_trimmed(tmp_path):
    conftest = """
    import execnet, pytest

    @pytest.hookimpl(tryfirst=True)
    def pytest_sessionstart(session):
        pass

    def pytest_xdist_setupnodes(config, specs):
        specs.append(execnet.XSpec("popen"))
        specs.append(execnet.XSpec("popen"))
    """
    project = _project(tmp_path, {"conftest.py": conftest})
    proc, rows, ran = _run(project, ["-n", "2"], budget=2)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    decision = _only(rows, "decision")[0]
    confirmed = _confirmed(rows)
    assert decision["planned"] == 2
    assert confirmed["effective"] == 2 and confirmed["action"] == "clamped"
    assert rows.index(decision) < rows.index(confirmed)
    assert len(ran) == 4


def test_late_tryfirst_wrapper_is_reported_exceeded(tmp_path):
    conftest = """
    import execnet, pytest

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_xdist_setupnodes(config, specs):
        result = yield
        specs.append(execnet.XSpec("popen"))
        return result
    """
    project = _project(tmp_path, {"conftest.py": conftest})
    proc, rows, _ran = _run(project, ["-n", "4"], budget=2)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _only(rows, "decision")[0]["planned"] == 2
    confirmed = _confirmed(rows)
    assert confirmed["effective"] == 3 and confirmed["action"] == "exceeded"
    assert "worker budget WARNING" in proc.stdout + proc.stderr
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="direct-pytest", mode="clamp")
    assert analysis.enforcement == "exceeded" and analysis.workers_cohort == "unknown"


def test_tx_without_dist_creates_no_gateway(tmp_path):
    project = _project(tmp_path)
    proc, rows, _ran = _run(project, ["--tx", "3*popen"], budget=2)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _confirmed(rows)["effective"] == 0


def test_tx_list_is_trimmed_in_order(tmp_path):
    project = _project(tmp_path)
    proc, rows, _ran = _run(project, ["--dist=load", "--tx", "5*popen"], budget=2)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _confirmed(rows)["effective"] == 2


# ---------------------------------------------------------------------------
# Bypass, reports, workers and sessions
# ---------------------------------------------------------------------------


def test_injected_token_overrides_config_and_addopts_disable(tmp_path):
    project = _project(tmp_path, {"pytest.ini": f"[pytest]\naddopts = -p no:{PLUGIN_MODULE} -n 12\n"})
    proc, rows, _ran = _run(project, [], budget=3, env={"PYTEST_ADDOPTS": f"-p no:{PLUGIN_MODULE}"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _confirmed(rows)["effective"] == 3


@pytest.mark.parametrize("body, expected", [("pass", 0), ("assert False", 1)])
def test_unwritable_report_never_changes_exit_status(tmp_path, body, expected):
    project = _project(tmp_path, {"test_extra.py": f"def test_extra():\n    {body}\n"})
    report = tmp_path / "missing-dir" / "report.jsonl"
    proc, rows, _ran = _run(project, ["-n", "2"], budget=2, report=report)
    assert proc.returncode == expected
    assert rows == []
    assert "agent-loop worker cap: report not written" in proc.stderr
    analysis = analyze_worker_report(report, command_class="direct-pytest", mode="clamp")
    assert analysis.enforcement == "unverified" and analysis.workers_cohort == "unknown"


def test_worker_processes_write_nothing_and_executed_marker_once(tmp_path):
    project = _project(tmp_path)
    proc, rows, _ran = _run(project, ["-n", "2"], budget=2)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    sessions = {row["session"] for row in rows if "session" in row}
    assert len(sessions) == 1
    assert {row["pid"] for row in rows} == {rows[0]["pid"]}
    assert len(_only(rows, "executed")) == 1
    assert not _only(rows, "nested")


# ---------------------------------------------------------------------------
# Budget default for a plain pytest (issue #1073)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["clamp", "refuse"])
def test_plain_pytest_runs_with_the_default_workers(tmp_path, mode):
    project = _project(tmp_path)
    proc, rows, ran = _run(project, [], budget=3, mode=mode, default_workers=3)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    confirmed = _confirmed(rows)
    assert confirmed["effective"] == 3 and confirmed["defaulted"] is True
    assert sorted(ran) == ["four", "one", "three", "two"]
    assert "running with -n 3" in proc.stdout + proc.stderr
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="direct-pytest", mode=mode)
    assert analysis.workers_cohort == "3"


@pytest.mark.parametrize(
    "files, args, env, expected",
    [
        ({}, ["-n", "0"], {}, 0),
        ({}, ["-n", "2"], {}, 2),
        ({}, [], {"PYTEST_ADDOPTS": "-n 0"}, 0),
        ({"pytest.ini": "[pytest]\naddopts = -n 2\n"}, [], {}, 2),
        ({}, ["--collect-only"], {}, 0),
        ({}, ["--tx", "popen"], {}, 0),
        # An explicit ``--dist no`` resolves to the same value as the default;
        # it must still win over the budget default (review item-1).
        ({}, ["--dist", "no"], {}, 0),
        ({}, [], {"PYTEST_ADDOPTS": "--dist no"}, 0),
        ({}, [], {"PYTEST_ADDOPTS": "--dist=no"}, 0),
        ({"pytest.ini": "[pytest]\naddopts = --dist no\n"}, [], {}, 0),
        ({}, ["-o", "addopts=--dist no"], {}, 0),
    ],
)
def test_resolved_worker_choice_wins_over_default(tmp_path, files, args, env, expected):
    project = _project(tmp_path, files)
    proc, rows, _ran = _run(project, args, budget=3, env=env, default_workers=3)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    confirmed = _confirmed(rows)
    assert confirmed["effective"] == expected and confirmed["defaulted"] is False


@pytest.mark.parametrize(
    "files, args",
    [({}, ["-p", "no:xdist"]), ({"pytest.ini": "[pytest]\naddopts = -p no:xdist\n"}, [])],
)
def test_default_fails_soft_when_xdist_is_not_active(tmp_path, files, args):
    project = _project(tmp_path, files)
    proc, rows, ran = _run(project, args, budget=3, default_workers=3)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _confirmed(rows)["effective"] == 0
    assert sorted(ran) == ["four", "one", "three", "two"]
    assert "pytest-xdist is not active" in proc.stdout + proc.stderr


def test_wrapper_resolved_plain_pytest_runs_with_budget_workers(tmp_path):
    """End to end: a plain pytest resolved by the wrapper in an xdist repo runs parallel."""
    project = _project(tmp_path, {"requirements-dev.txt": "pytest-xdist\n"})
    report_dir = tmp_path / "wrapper-report"
    report_dir.mkdir()
    budget = WorkerBudget(3, "inherited", "clamp", "cpu", {}, True)
    base_env = {key: value for key, value in os.environ.items() if key not in _SCRUB}
    base_env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    decision = apply_worker_budget(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q",
         "--basetemp=" + str(tmp_path / "wrapper-temp")],
        base_env, project, budget,
        report_location=(report_dir, report_dir / "report.jsonl"),
    )
    from private_directory_helpers import run_owned_child
    proc = run_owned_child(
        list(decision.argv), cwd=project, env=decision.env, timeout=120,
        owned=tmp_path / "wrapper-temp",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rows = [json.loads(line) for line in decision.report_path.read_text().splitlines() if line.strip()]
    confirmed = _confirmed(rows)
    assert confirmed["effective"] == 3 and confirmed["defaulted"] is True


def test_plugin_inert_without_xdist(tmp_path):
    project = _project(tmp_path)
    proc, rows, _ran = _run(project, ["-p", "no:xdist"], budget=2)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    confirmed = _confirmed(rows)
    assert confirmed["effective"] == 0 and confirmed["action"] == "unchanged"


def test_sequential_pytest_main_sessions_each_claim_and_report(tmp_path):
    project = _project(tmp_path)
    runner = project.parent / "runner.py"
    runner.write_text(
        textwrap.dedent(
            """
            import os, sys, tempfile, pytest
            first_temp, second_temp = [tempfile.mkdtemp(dir=os.environ["WORKER_TEST_TEMP_ROOT"]) for _ in range(2)]
            assert first_temp != second_temp
            first = pytest.main(["--basetemp=" + first_temp, "-p", "_agent_loop_worker_cap", "-p", "no:cacheprovider", "-q", "-n", sys.argv[1]])
            sentinel = os.path.join(first_temp, "session-sentinel")
            with open(sentinel, "w") as stream: stream.write("retained")
            second = pytest.main(["--basetemp=" + second_temp, "-p", "_agent_loop_worker_cap", "-p", "no:cacheprovider", "-q", "-n", sys.argv[2]])
            with open(sentinel) as stream: assert stream.read() == "retained"
            sys.exit(int(first) or int(second))
            """
        ),
        encoding="utf-8",
    )
    proc, rows, _ran = _run(project, [], budget=2, command=[sys.executable, str(runner), "1", "16"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    confirmed = _only(rows, "confirmed")
    assert len({row["session"] for row in confirmed}) == 2
    assert [row["effective"] for row in confirmed] == [1, 2]
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="other", mode="clamp")
    assert analysis.workers_cohort == "unknown"
    assert "worker-budget-mixed" in analysis.caveats and "worker-budget-partial-observation" in analysis.caveats

    refused_first, rows, _ran = _run(
        project, [], budget=2, mode="refuse", command=[sys.executable, str(runner), "16", "1"]
    )
    assert refused_first.returncode == 4
    assert len(_only(rows, "refused")) == 1 and len(_only(rows, "confirmed")) == 1
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="other", mode="refuse")
    assert analysis.enforcement == "refused-in-command" and not analysis.direct_refusal


NESTED_TEST = """
import os, subprocess, sys, tempfile
import pytest

def test_env_entry_withdrawn():
    assert "_agent_loop_worker_cap" not in os.environ.get("PYTEST_PLUGINS", "")
    assert os.environ.get("PYTEST_PLUGINS") == os.environ.get("EXPECT_PLUGINS")

def test_nested_in_process(tmp_path):
    (tmp_path / "test_inner.py").write_text("def test_inner():\\n    pass\\n")
    assert pytest.main(["--basetemp=" + tempfile.mkdtemp(dir=os.environ["WORKER_TEST_TEMP_ROOT"]), "-p", "no:cacheprovider", "-q", str(tmp_path / "test_inner.py")]) == 0

def test_nested_child(tmp_path):
    (tmp_path / "test_inner.py").write_text("def test_inner():\\n    pass\\n")
    env = dict(os.environ)
    assert "AGENT_LOOP_WORKER_CAP_SPEC" not in env
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "--basetemp=" + tempfile.mkdtemp(dir=os.environ["WORKER_TEST_TEMP_ROOT"]), str(tmp_path / "test_inner.py")],
        env=env,
    )
    assert proc.returncode == 0

def test_nested_child_with_replaced_pythonpath(tmp_path):
    (tmp_path / "test_inner.py").write_text("def test_inner():\\n    pass\\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "--basetemp=" + tempfile.mkdtemp(dir=os.environ["WORKER_TEST_TEMP_ROOT"]), str(tmp_path / "test_inner.py")],
        env=env, capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
"""


@pytest.mark.parametrize("inject_token", [True, False])
# ``string`` stands in for a caller's own importable, hook-free plugin entry.
@pytest.mark.parametrize("caller_plugins", [None, "string"])
def test_nested_sessions_do_not_inherit_the_plugin_env(tmp_path, inject_token, caller_plugins):
    """Issue #1008: nested pytest runs succeed and stay unobserved (top-level only)."""
    project = _project(tmp_path, {"test_nested.py": NESTED_TEST})
    env = {"EXPECT_PLUGINS": caller_plugins}
    if caller_plugins:
        env["PYTEST_PLUGINS"] = f"{caller_plugins},{PLUGIN_MODULE}"
    proc, rows, _ran = _run(project, ["test_nested.py"], budget=2, env=env, inject_token=inject_token)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "4 passed" in proc.stdout
    assert not _only(rows, "nested")
    assert len(_only(rows, "confirmed")) == 1
    command_class = "direct-pytest" if inject_token else "other"
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class=command_class, mode="clamp")
    assert "worker-budget-nested-session" not in analysis.caveats


def test_in_process_nested_session_with_explicit_token_writes_nested_marker(tmp_path):
    nested_test = """
    import os, tempfile, pytest

    def test_nested_in_process(tmp_path):
        (tmp_path / "test_inner.py").write_text("def test_inner():\\n    pass\\n")
        args = ["--basetemp=" + tempfile.mkdtemp(dir=os.environ["WORKER_TEST_TEMP_ROOT"]), "-p", "_agent_loop_worker_cap", "-p", "no:cacheprovider", "-q", str(tmp_path / "test_inner.py")]
        assert pytest.main(args) == 0
    """
    project = _project(tmp_path, {"test_nested.py": nested_test})
    proc, rows, _ran = _run(project, ["test_nested.py"], budget=2)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [row["where"] for row in _only(rows, "nested")] == ["in-process"]
    assert len(_only(rows, "confirmed")) == 1
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="direct-pytest", mode="clamp")
    assert analysis.workers_cohort == "unknown"
    assert "worker-budget-nested-session" in analysis.caveats


def test_env_only_sequential_sessions_each_claim_after_withdrawal(tmp_path):
    """The withdrawn env entry is restored between claims for launcher scripts."""
    project = _project(tmp_path)
    runner = project.parent / "runner.py"
    runner.write_text(
        textwrap.dedent(
            """
            import os, sys, tempfile, pytest
            first_temp, second_temp = [tempfile.mkdtemp(dir=os.environ["WORKER_TEST_TEMP_ROOT"]) for _ in range(2)]
            assert first_temp != second_temp
            first = pytest.main(["--basetemp=" + first_temp, "-p", "no:cacheprovider", "-q", "-n", sys.argv[1]])
            assert "_agent_loop_worker_cap" in os.environ.get("PYTEST_PLUGINS", "")
            sentinel = os.path.join(first_temp, "session-sentinel")
            with open(sentinel, "w") as stream: stream.write("retained")
            second = pytest.main(["--basetemp=" + second_temp, "-p", "no:cacheprovider", "-q", "-n", sys.argv[2]])
            with open(sentinel) as stream: assert stream.read() == "retained"
            sys.exit(int(first) or int(second))
            """
        ),
        encoding="utf-8",
    )
    proc, rows, _ran = _run(project, [], budget=2, command=[sys.executable, str(runner), "1", "16"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    confirmed = _only(rows, "confirmed")
    assert len({row["session"] for row in confirmed}) == 2
    assert [row["effective"] for row in confirmed] == [1, 2]


def test_env_only_session_after_early_usage_error_still_claims(tmp_path):
    """A pytest.main that fails before claiming must not withdraw the env entry."""
    project = _project(tmp_path)
    runner = project.parent / "runner.py"
    runner.write_text(
        textwrap.dedent(
            """
            import os, sys, tempfile, pytest
            early = pytest.main(["--basetemp=" + tempfile.mkdtemp(dir=os.environ["WORKER_TEST_TEMP_ROOT"]), "--no-such-agent-loop-option"])
            assert int(early) == 4, early
            assert "_agent_loop_worker_cap" in sys.modules
            assert "_agent_loop_worker_cap" in os.environ.get("PYTEST_PLUGINS", "")
            sys.exit(int(pytest.main(["--basetemp=" + tempfile.mkdtemp(dir=os.environ["WORKER_TEST_TEMP_ROOT"]), "-p", "no:cacheprovider", "-q", "-n", "16"])))
            """
        ),
        encoding="utf-8",
    )
    proc, rows, ran = _run(project, [], budget=2, command=[sys.executable, str(runner)])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    (confirmed,) = _only(rows, "confirmed")
    assert confirmed["effective"] == 2 and confirmed["action"] == "clamped"
    assert sorted(ran) == ["four", "one", "three", "two"]


def test_filtered_child_pytest_is_unobservable_top_level_only(tmp_path):
    child_test = """
    import os, subprocess, sys, tempfile

    def test_child(tmp_path):
        (tmp_path / "test_inner.py").write_text("def test_inner():\\n    pass\\n")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": os.environ.get("PYTHONPATH", ""), "WORKER_TEST_TEMP_ROOT": os.environ["WORKER_TEST_TEMP_ROOT"]}
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "-n", "2", "--basetemp=" + tempfile.mkdtemp(dir=os.environ["WORKER_TEST_TEMP_ROOT"]), str(tmp_path / "test_inner.py")],
            env=env,
        )
        assert proc.returncode == 0
    """
    project = _project(tmp_path, {"test_child.py": child_test})
    proc, rows, _ran = _run(project, ["-n", "2", "test_child.py"], budget=2)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert not _only(rows, "nested")
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="direct-pytest", mode="clamp")
    assert analysis.workers_cohort == "2" and analysis.enforcement == "unchanged"


def test_script_wrapper_other_command_is_capped_through_env(tmp_path):
    project = _project(tmp_path)
    script = project.parent / "run.sh"
    script.write_text(f"#!/bin/sh\nexec {sys.executable} -m pytest -p no:cacheprovider -q -n 8 --basetemp \"$WORKER_TEST_TEMP_ROOT/shell\"\n", encoding="utf-8")
    script.chmod(0o755)
    proc, rows, _ran = _run(project, [], budget=2, command=[str(script)])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _confirmed(rows)["effective"] == 2
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="other", mode="clamp")
    assert analysis.workers_cohort == "unknown" and analysis.enforcement == "clamped"


# ---------------------------------------------------------------------------
# Gateway creation instrumentation, worker restarts and socket gateways
# ---------------------------------------------------------------------------


_GATEWAY_PROBE = """
import json, os, time


def pytest_xdist_newgateway(gateway):
    # Records, at the moment xdist creates each gateway, whether the cap's
    # pre-creation decision line is already on disk.
    report = os.environ["PROBE_REPORT"]
    decided = False
    if os.path.exists(report):
        with open(report) as stream:
            decided = any(json.loads(line).get("kind") == "decision" for line in stream if line.strip())
    with open(os.environ["PROBE_LOG"], "a") as stream:
        spec = gateway.spec
        kind = "popen" if getattr(spec, "popen", None) else ("socket" if getattr(spec, "socket", None) else "other")
        stream.write(json.dumps({"kind": kind, "decided": decided, "ns": time.monotonic_ns()}) + "\\n")
"""


def _probe_env(project: Path) -> dict[str, str]:
    return {
        "PROBE_REPORT": str(project.parent / "report.jsonl"),
        "PROBE_LOG": str(project.parent / "gateways.jsonl"),
    }


def _gateway_log(project: Path) -> list[dict]:
    path = project.parent / "gateways.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.mark.parametrize(
    "args, budget, expected",
    [
        (["-n", "4"], 2, 2),
        (["--dist=load", "--tx", "5*popen"], 2, 2),
        (["-n", "2"], 3, 2),
    ],
)
def test_decision_line_precedes_every_gateway_creation(tmp_path, args, budget, expected):
    project = _project(tmp_path, {"conftest.py": _GATEWAY_PROBE})
    proc, rows, ran = _run(project, args, budget=budget, env=_probe_env(project))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    gateways = _gateway_log(project)
    assert len(gateways) == expected
    # Every gateway, including the first, was created after the decision
    # line had been written: the decision is a pre-creation record.
    assert all(entry["decided"] for entry in gateways)
    assert _confirmed(rows)["effective"] == expected == len(gateways)
    assert len(ran) == 4


def test_worker_restarts_are_not_counted(tmp_path):
    crash = """
    import os

    def test_crash_once():
        flag = os.path.join(os.environ["CRASH_DIR"], "crashed")
        if not os.path.exists(flag):
            open(flag, "w").close()
            os._exit(1)
    """
    project = _project(tmp_path, {"conftest.py": _GATEWAY_PROBE, "test_crash.py": crash})
    env = {**_probe_env(project), "CRASH_DIR": str(tmp_path)}
    proc, rows, _ran = _run(project, ["-n", "4", "--max-worker-restart=2"], budget=2, env=env)
    # The crashed test is reported as a failure; the run itself completes.
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert (tmp_path / "crashed").exists()
    gateways = _gateway_log(project)
    # A replacement gateway was created after the crash ...
    assert len(gateways) >= 3, gateways
    # ... but the confirmation counts only the setup-phase gateways.
    confirmed = _confirmed(rows)
    assert confirmed["effective"] == 2 and confirmed["action"] == "clamped"
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="direct-pytest", mode="clamp")
    assert analysis.workers_cohort == "2"


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def socket_servers(tmp_path):
    """Local execnet socket servers (one per socket gateway; never ssh)."""
    import execnet

    script = Path(execnet.__file__).parent / "script" / "socketserver.py"
    started: list[subprocess.Popen] = []

    def start(count: int, project: Path) -> list[str]:
        import socket
        import time

        env = {key: value for key, value in os.environ.items() if key not in _SCRUB}
        env["PYTHONPATH"] = os.pathsep.join(
            [str(plugin_directory()), str(Path(__file__).resolve().parents[1] / "src")]
        )
        env["RAN_MARKER"] = str(project.parent / "ran.txt")
        addresses = []
        for _ in range(count):
            port = _free_port()
            started.append(
                subprocess.Popen(
                    [sys.executable, "-u", str(script), f"127.0.0.1:{port}"], cwd=project, env=env,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            )
            deadline = time.monotonic() + 20
            while True:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError("socket server did not start")
                    time.sleep(0.05)
            addresses.append(f"socket=127.0.0.1:{port}//chdir={project}")
        return addresses

    # A readiness probe connection consumes one accept; the server's loop
    # mode accepts the next connection afterwards.
    yield start
    for proc in started:
        proc.kill()
        proc.wait(timeout=10)


def _tx(specs: list[str]) -> list[str]:
    args = ["--dist=load"]
    for spec in specs:
        args += ["--tx", spec]
    return args


@pytest.mark.parametrize(
    "budget, popen, sockets, kept_popen, kept_remote",
    [
        (1, 1, 1, 1, 0),
        (2, 0, 3, 0, 2),
        (3, 2, 2, 2, 1),
    ],
)
def test_socket_gateways_count_against_the_budget(
    tmp_path, socket_servers, budget, popen, sockets, kept_popen, kept_remote
):
    project = _project(tmp_path, {"conftest.py": _GATEWAY_PROBE})
    specs = ["popen"] * popen + socket_servers(sockets, project)
    proc, rows, ran = _run(project, _tx(specs), budget=budget, env=_probe_env(project), timeout=180)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    decision = _only(rows, "decision")[0]
    assert decision["planned"] == budget and decision["remote"] == kept_remote
    gateways = _gateway_log(project)
    # Clamp keeps the first `budget` specs in order.
    assert [entry["kind"] for entry in gateways] == (
        ["popen"] * kept_popen + ["socket"] * kept_remote
    )
    assert all(entry["decided"] for entry in gateways)
    confirmed = _confirmed(rows)
    assert confirmed["effective"] == budget and confirmed["remote"] == kept_remote
    assert confirmed["action"] == "clamped"
    assert sorted(ran) == ["four", "one", "three", "two"]
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="direct-pytest", mode="clamp")
    if kept_remote:
        assert analysis.workers_cohort == "unknown"
        assert "worker-budget-remote-gateways" in analysis.caveats
    else:
        assert analysis.workers_cohort == str(budget)


def test_socket_gateways_refused_before_any_gateway(tmp_path, socket_servers):
    project = _project(tmp_path, {"conftest.py": _GATEWAY_PROBE})
    specs = ["popen", "popen"] + socket_servers(2, project)
    proc, rows, ran = _run(project, _tx(specs), budget=3, mode="refuse", env=_probe_env(project))
    assert proc.returncode == 4, proc.stdout + proc.stderr
    refused = _only(rows, "refused")
    assert len(refused) == 1
    assert refused[0]["stage"] == "setupnodes"
    assert refused[0]["total"] == 4 and refused[0]["remote"] == 2
    assert _gateway_log(project) == [] and ran == []
    analysis = analyze_worker_report(project.parent / "report.jsonl", command_class="direct-pytest", mode="refuse")
    assert analysis.direct_refusal


# ---------------------------------------------------------------------------
# Host-capacity fallback cap (#1108): applied after the configured judgement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["clamp", "refuse"])
@pytest.mark.parametrize("args, cap, expected", [
    (["-n", "4"], 1, 0),
    (["-n", "4"], 2, 2),
    (["-n", "2"], 3, 2),
    (["--dist=load", "--tx", "4*popen"], 2, 2),
])
def test_host_cap_lowers_requests_within_the_configured_budget(tmp_path, mode, args, cap, expected):
    project = _project(tmp_path, {"conftest.py": _GATEWAY_PROBE})
    proc, rows, ran = _run(
        project, args, budget=4, mode=mode, host_cap=cap, env=_probe_env(project),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "refused" not in proc.stdout + proc.stderr
    assert len(_gateway_log(project)) == expected
    assert _confirmed(rows)["effective"] == expected
    assert rows[0]["budget"] == 4  # the report keeps the configured budget
    assert len(ran) == 4


def test_host_cap_does_not_weaken_refuse_mode_judgement(tmp_path):
    project = _project(tmp_path)
    proc, rows, ran = _run(project, ["-n", "8"], budget=4, mode="refuse", host_cap=2)
    assert proc.returncode != 0 and ran == []
    assert _only(rows, "refused")
    project2 = tmp_path / "second"
    project2.mkdir()
    project2 = _project(project2)
    proc, rows, ran = _run(
        project2, ["--dist=load", "--tx", "8*popen"], budget=4, mode="refuse", host_cap=2,
    )
    assert proc.returncode != 0 and ran == []


def test_host_cap_lowers_over_budget_requests_in_clamp_mode(tmp_path):
    project = _project(tmp_path, {"conftest.py": _GATEWAY_PROBE})
    proc, rows, ran = _run(
        project, ["-n", "8"], budget=4, mode="clamp", host_cap=2, env=_probe_env(project),
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(_gateway_log(project)) == 2 and len(ran) == 4


@pytest.mark.parametrize("mode", ["clamp", "refuse"])
def test_host_cap_caps_auto_resolution_within_budget(tmp_path, mode):
    project = _project(tmp_path, {"conftest.py": _GATEWAY_PROBE})
    env = {**_probe_env(project), "PYTEST_XDIST_AUTO_NUM_WORKERS": "3"}
    proc, rows, ran = _run(project, ["-n", "auto"], budget=4, mode=mode, host_cap=1, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert len(_gateway_log(project)) == 1


def test_host_cap_in_refuse_mode_still_refuses_auto_above_budget(tmp_path):
    project = _project(tmp_path)
    proc, rows, ran = _run(
        project, ["-n", "auto"], budget=4, mode="refuse", host_cap=2,
        env={"PYTEST_XDIST_AUTO_NUM_WORKERS": "8"},
    )
    assert proc.returncode != 0 and ran == []


def test_apply_worker_budget_exports_the_host_cap_but_keeps_the_configured_budget(tmp_path):
    budget = WorkerBudget(4, "operator", "refuse", "cpu", {}, False)
    decision = apply_worker_budget(
        [sys.executable, "-c", "pass"], {}, tmp_path, budget, host_cap=2,
    )
    assert decision.env["AGENT_LOOP_TEST_WORKERS"] == "2"
    spec = json.loads(decision.env[ENV_WORKER_CAP_SPEC])
    assert spec["budget"] == 4 and spec["mode"] == "refuse" and spec["host_cap"] == 2
    plain = apply_worker_budget([sys.executable, "-c", "pass"], {}, tmp_path, budget)
    assert plain.env["AGENT_LOOP_TEST_WORKERS"] == "4"
    assert "host_cap" not in json.loads(plain.env[ENV_WORKER_CAP_SPEC])
    clamp = apply_worker_budget(
        [sys.executable, "-c", "pass"], {"PYTEST_XDIST_AUTO_NUM_WORKERS": "3"}, tmp_path,
        WorkerBudget(4, "operator", "clamp", "cpu", {}, False), host_cap=1,
    )
    assert clamp.env["PYTEST_XDIST_AUTO_NUM_WORKERS"] == "1"


# ---------------------------------------------------------------------------
# Host fallback through run_foreground_test: real pytest + xdist targets (#1108)
# ---------------------------------------------------------------------------

import textwrap as _textwrap  # noqa: E402

from coding_review_agent_loop.runner import run_foreground_test  # noqa: E402
from coding_review_agent_loop.test_workers import (  # noqa: E402
    ENV_HOST_WAIT,
    HostCapacity,
    WorkerBudgetLock,
)

_GIB = 1024 ** 3


def _fallback_run(tmp_path, args, *, mode, held, env=None, command=None, reports=None):
    """Run a real pytest target as a host-fallback run (holder keeps `held` of 4 workers)."""
    project = _project(tmp_path, {"conftest.py": _GATEWAY_PROBE})
    locks = tmp_path / "locks"
    holder, problem = WorkerBudgetLock.acquire(invocation_id="holder", cwd=tmp_path, root=locks)
    assert holder is not None, problem
    assert holder.reserve_host_workers(held, HostCapacity(4, 1024 * _GIB, _GIB)) == held
    budget = WorkerBudget(
        4, "inherited", mode, "cpu",
        {"cpu_available": 4, "host_usable_bytes": 64 * _GIB, "per_worker_bytes": _GIB, "reserve_bytes": _GIB},
        False,
    )
    environment = {key: value for key, value in os.environ.items() if key not in _SCRUB}
    environment.update(_probe_env(project))
    environment.update({
        "AGENT_LOOP_INVOCATION_ID": "fallback-run", ENV_HOST_WAIT: "0.2",
        "AGENT_LOOP_TEST_WORKER_HOST_SHARING": "on",
        "RAN_MARKER": str(tmp_path / "ran.txt"), "PYTEST_XDIST_AUTO_NUM_WORKERS": "8",
    })
    environment.update(env or {})
    session_root = Path(tempfile.mkdtemp(prefix="pytest-sessions-", dir=project.parent))
    environment["WORKER_TEST_TEMP_ROOT"] = str(session_root)
    argv = command or [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "--basetemp=" + str(session_root / "direct"), *args]
    from coding_review_agent_loop import runner as runner_module

    real_analyze = runner_module.analyze_worker_report

    def capturing(report_path, **kwargs):
        if reports is not None and report_path is not None and Path(report_path).exists():
            reports.extend(
                json.loads(line) for line in Path(report_path).read_text().splitlines() if line.strip()
            )
        return real_analyze(report_path, **kwargs)

    runner_module.analyze_worker_report = capturing
    try:
        result = run_foreground_test(
            argv, cwd=project, timeout_seconds=120, env=environment, environment_is_complete=True,
            echo_output=False, worker_budget=budget, worker_lock_root=locks,
        )
    finally:
        runner_module.analyze_worker_report = real_analyze
        holder.close()
        from private_directory_helpers import release_owned_tree
        release_owned_tree(session_root)
    ran = (tmp_path / "ran.txt").read_text().split() if (tmp_path / "ran.txt").exists() else []
    return result, len(_gateway_log(project)), ran


@pytest.mark.parametrize("mode", ["clamp", "refuse"])
@pytest.mark.parametrize("held, grant", [(3, 1), (4, 1)])
@pytest.mark.parametrize("how", ["argv", "addopts"])
def test_fallback_grant_lowers_a_within_budget_dash_n_in_both_modes(tmp_path, mode, held, grant, how):
    args = ["-n", "4"] if how == "argv" else []
    env = {"PYTEST_ADDOPTS": "-n 4"} if how == "addopts" else None
    result, gateways, ran = _fallback_run(tmp_path, args, mode=mode, held=held, env=env)
    assert result.returncode == 0, result.output_tail
    assert result.outcome == "passed" and len(ran) == 4
    assert gateways <= grant


@pytest.mark.parametrize("mode", ["clamp", "refuse"])
def test_fallback_grant_keeps_the_configured_judgement_for_over_budget_requests(tmp_path, mode):
    result, gateways, ran = _fallback_run(tmp_path, ["-n", "8"], mode=mode, held=3)
    if mode == "refuse":
        assert result.returncode != 0 and ran == []
    else:
        assert result.returncode == 0 and gateways <= 1 and len(ran) == 4


@pytest.mark.parametrize("mode", ["clamp", "refuse"])
def test_fallback_grant_auto_resolution(tmp_path, mode):
    within = _fallback_run(tmp_path / "a", ["-n", "auto"], mode=mode, held=3, env={"PYTEST_XDIST_AUTO_NUM_WORKERS": "3"}) if (tmp_path / "a").mkdir() is None else None
    result, gateways, ran = within
    assert result.returncode == 0 and gateways <= 1 and len(ran) == 4
    (tmp_path / "b").mkdir()
    result, gateways, ran = _fallback_run(tmp_path / "b", ["-n", "auto"], mode=mode, held=3)
    if mode == "refuse":
        assert result.returncode != 0 and ran == []
    else:
        assert result.returncode == 0 and gateways <= 1
    (tmp_path / "c").mkdir()
    result, gateways, ran = _fallback_run(
        tmp_path / "c", ["-n", "auto", "--maxprocesses", "3"], mode=mode, held=3,
    )
    assert result.returncode == 0 and gateways <= 1 and len(ran) == 4


@pytest.mark.parametrize("mode", ["clamp", "refuse"])
def test_fallback_grant_tx_gateways(tmp_path, mode):
    result, gateways, ran = _fallback_run(
        tmp_path, ["--dist=load", "--tx", "4*popen"], mode=mode, held=3,
    )
    assert result.returncode == 0 and gateways == 1 and len(ran) == 4
    (tmp_path / "over").mkdir()
    result, gateways, ran = _fallback_run(
        tmp_path / "over", ["--dist=load", "--tx", "8*popen"], mode=mode, held=3,
    )
    if mode == "refuse":
        assert result.returncode != 0 and ran == [] and gateways == 0
    else:
        assert result.returncode == 0 and gateways == 1 and len(ran) == 4


@pytest.mark.parametrize("mode", ["clamp", "refuse"])
@pytest.mark.parametrize("held", [3, 4])
def test_fallback_grant_reaches_printer_and_wrapper_targets(tmp_path, mode, held, dirty_pytest_root):
    printer = [sys.executable, "-c", (
        "import os; print('workers=' + os.environ['AGENT_LOOP_TEST_WORKERS']); "
        "print('auto=' + os.environ.get('PYTEST_XDIST_AUTO_NUM_WORKERS', 'unset'))"
    )]
    result, _gateways, _ran = _fallback_run(tmp_path, [], mode=mode, held=held, command=printer,
        env={"PYTEST_DEBUG_TEMPROOT": str(dirty_pytest_root[0])})
    assert result.returncode == 0 and "workers=1" in result.output_tail
    if mode == "clamp":
        assert "auto=1" in result.output_tail
    (tmp_path / "w").mkdir()
    wrapper = [sys.executable, "-c", _textwrap.dedent("""
        import os, subprocess, sys, tempfile
        count = os.environ["AGENT_LOOP_TEST_WORKERS"]
        print("wrapper-workers=" + count)
        print("wrapper-auto=" + os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS", "unset"))
        sys.stdout.flush()
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", "--basetemp=" + tempfile.mkdtemp(dir=os.environ["WORKER_TEST_TEMP_ROOT"]), "-n", count]))
    """)]
    reports = []
    result, gateways, ran = _fallback_run(
        tmp_path / "w", [], mode=mode, held=held, command=wrapper, reports=reports,
        env={"PYTEST_DEBUG_TEMPROOT": str(dirty_pytest_root[0])},
    )
    assert result.returncode == 0 and gateways == 1 and len(ran) == 4
    assert "wrapper-workers=1" in result.output_tail
    if mode == "clamp":
        assert "wrapper-auto=1" in result.output_tail
    # The plugin report keeps the configured budget although the grant is 1,
    # and the nested pytest launched no more workers than the grant.
    assert reports, "the nested pytest wrote no worker-cap report"
    assert {row["budget"] for row in reports} == {4}
    assert all(row.get("effective", 0) <= 1 for row in reports if row.get("kind") == "confirmed")
    assert any(row.get("kind") == "confirmed" and row["effective"] == 1 for row in reports)
    for path, inode, mode_bits, contents in dirty_pytest_root[1]:
        assert (path.stat().st_ino, path.stat().st_mode) == (inode, mode_bits)
        if contents is not None:
            assert path.read_bytes() == contents


@pytest.fixture
def dirty_pytest_root():
    """Eligible debris in a short, private simulated shared root, never the host root."""
    import getpass
    import shutil
    from coding_review_agent_loop.agent_permissions import release_unlistable_tree

    if os.name != "posix" or os.geteuid() == 0:
        pytest.skip("requires non-root POSIX directory permissions")
    root = Path(tempfile.mkdtemp(prefix="pc-", dir="/tmp"))
    shared = root / ("pytest-of-" + getpass.getuser())
    shared.mkdir(mode=0o700)
    seeds = [shared / f"pytest-{i}" for i in range(8)]
    seeds.append(shared / "garbage-12345678-1234-1234-1234-123456789abc")
    for seed in seeds:
        private = seed / "private"
        private.mkdir(parents=True)
        (private / "evidence").write_text("retained")
        private.chmod(0o300)
    snapshot = [
        (p, p.stat().st_ino, p.stat().st_mode, p.read_bytes() if p.name == "evidence" else None)
        for seed in seeds for p in (seed, seed / "private", seed / "private/evidence")
    ]
    try:
        yield root, snapshot
    finally:
        release_unlistable_tree(root)
        shutil.rmtree(root)


def test_dirty_root_control_exercises_rotation(tmp_path, dirty_pytest_root):
    root, snapshot = dirty_pytest_root
    project = _project(tmp_path, {"test_cases.py": "def test_allocate(tmp_path): assert tmp_path.is_dir()"})
    environment = {k: v for k, v in os.environ.items() if k not in _SCRUB}
    environment["PYTEST_DEBUG_TEMPROOT"] = str(root)
    from private_directory_helpers import run_child
    proc = run_child(
        [sys.executable, "-m", "pytest", "-n", "1", "-q", "-p", "no:cacheprovider"],
        cwd=project, env=environment, timeout=120,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    changed = any(not p.exists() or (p.stat().st_ino, p.stat().st_mode) != (ino, mode)
                  for p, ino, mode, _contents in snapshot)
    assert changed or ("rm_rf" in proc.stderr and str(root) in proc.stderr), proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# Per-test outcome digests (issue #2268)
# ---------------------------------------------------------------------------

OUTCOME_SENTINEL = "outcome-sentinel-2268"
OUTCOME_TESTS = f"""
import os, tempfile, pytest

@pytest.fixture
def bad_teardown():
    yield
    assert False

@pytest.mark.parametrize("value", ["{OUTCOME_SENTINEL}"])
def test_pass(value):
    pass

def test_fail():
    assert "FIXED" in os.environ

@pytest.mark.skip
def test_skip():
    pass

@pytest.mark.xfail
def test_xfail():
    assert False

@pytest.mark.xfail
def test_xpass():
    pass

@pytest.mark.skipif("FIXED" in os.environ, reason="fixed")
def test_teardown(bad_teardown):
    pass

def test_nested(tmp_path):
    (tmp_path / "test_inner.py").write_text(
        "def test_inner_pass():\\n    pass\\ndef test_inner_fail():\\n    assert False\\n"
    )
    args = ["--basetemp=" + tempfile.mkdtemp(dir=os.environ["WORKER_TEST_TEMP_ROOT"]),
            "-p", "{PLUGIN_MODULE}", "-p", "no:cacheprovider", "-q", "--rootdir=" + str(tmp_path),
            str(tmp_path / "test_inner.py")]
    assert pytest.main(args) == 1
"""
RUN_MODES = pytest.mark.parametrize(
    "mode_args", [["-n", "0"], ["-n", "2"], ["--continue-on-collection-errors"]],
    ids=["serial", "xdist", "continue"],
)


def _node_digests(*names):
    import hashlib

    return sorted(hashlib.sha256(f"test_outcomes.py::{name}".encode()).hexdigest() for name in names)


@RUN_MODES
def test_outcome_record_names_the_top_level_session_only(tmp_path, mode_args):
    project = _project(tmp_path, {"test_outcomes.py": OUTCOME_TESTS})
    proc, rows, _ran = _run(project, ["test_outcomes.py", *mode_args])
    assert proc.returncode == 1, proc.stdout + proc.stderr
    (record,) = _only(rows, "outcomes")
    assert record["exit_code"] == 1 and "passed" not in record
    assert record["failed"] == _node_digests("test_fail", "test_teardown")
    assert record["session"] == _confirmed(rows)["session"]
    proc, rows, _ran = _run(project, ["test_outcomes.py", *mode_args], env={"FIXED": "1"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    (record,) = _only(rows, "outcomes")
    assert record["exit_code"] == 0 and "failed" not in record
    # Skipped, xfailed and xpassed tests did not plainly run and pass.
    assert record["passed"] == _node_digests("test_fail", "test_nested", f"test_pass[{OUTCOME_SENTINEL}]")
    assert "test_" not in json.dumps(record) and OUTCOME_SENTINEL not in json.dumps(record)


@RUN_MODES
def test_a_collection_error_beside_a_failure_records_no_digests(tmp_path, mode_args):
    project = _project(tmp_path, {
        "test_outcomes.py": "def test_fail():\n    assert False\n",
        "test_broken.py": "raise RuntimeError('cannot import')\n",
    })
    proc, rows, _ran = _run(project, ["test_outcomes.py", "test_broken.py", *mode_args])
    assert proc.returncode == (2 if mode_args == ["-n", "0"] else 1), proc.stdout + proc.stderr
    (record,) = _only(rows, "outcomes")
    assert record["exit_code"] == proc.returncode
    assert "failed" not in record and "passed" not in record


def test_outcome_digest_bound_matches_the_parent_reader():
    from coding_review_agent_loop.environment_addition import MAX_OUTCOME_DIGESTS

    source = (plugin_directory() / f"{PLUGIN_MODULE}.py").read_text(encoding="utf-8")
    assert f"_MAX_OUTCOME_DIGESTS = {MAX_OUTCOME_DIGESTS:_}\n" in source
