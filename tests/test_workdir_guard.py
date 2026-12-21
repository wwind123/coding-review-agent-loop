import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import coding_review_agent_loop.test_runtime as runtime
import coding_review_agent_loop.workdir_guard as workdir_guard
from agent_loop_helpers import *  # noqa: F403

from coding_review_agent_loop.workdir_guard import (
    capture_workdir_snapshot,
    gate_workdir_replay,
    GitProbeResult,
    read_workdir_head,
    WorkdirSnapshot,
)
from coding_review_agent_loop.pr_loop_support import _read_assigned_workdir_head
from coding_review_agent_loop.workdir_guard import validate_test_commands_within_workdir


def test_managed_run_tests_wrapper_exempts_only_wrapper_and_memory_output(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    wrapper = [
        "/home/user/.local/pipx/venvs/agent-loop/bin/agent-loop", "run-tests",
        "--memory-dir=/outside/cache", "--timeout-seconds", "720", "--",
        sys.executable, "tests/test_protocol.py", "-q",
    ]
    validate_test_commands_within_workdir(
        [shlex.join(wrapper)], assigned_workdir=checkout
    )


def test_workdir_managed_traversal_uses_runtime_contract():
    tokens = shlex.split(
        "MODE=inline timeout --kill-after=10s env -u FIRST "
        "/outside/agent-loop run-tests -- python3 -m pytest tests/test_api.py"
    )

    assert workdir_guard._wrapper_traversal(tokens, managed=True) == (
        runtime.managed_wrapper_traversal(tokens)
    )


@pytest.mark.parametrize("origin", ["structured", "response"])
@pytest.mark.parametrize("launcher", [
    "/home/wwind123/.local/bin/agent-loop run-tests",
    shlex.join([sys.executable, "-m", "coding_review_agent_loop.cli", "run-tests"]),
], ids=["agent-loop-entry-point", "python-module"])
@pytest.mark.parametrize("prefix", [
    "env -u AGENT_LOOP_INVOCATION_ID",
    "env --unset AGENT_LOOP_INVOCATION_ID",
    "env --unset=AGENT_LOOP_INVOCATION_ID",
    "env -uAGENT_LOOP_INVOCATION_ID -i MODE=inline",
    "env --ignore-environment -- MODE=inline",
    "MODE=inline /usr/bin/env -u FIRST -u SECOND LABEL='two words'",
    "timeout --kill-after=10s --signal TERM --foreground 1800s env -u AGENT_LOOP_INVOCATION_ID",
    "env -u AGENT_LOOP_INVOCATION_ID timeout -k10s 1800",
    "nice -n 5 stdbuf -oL -eL nohup",
    "nice --adjustment=5 stdbuf --output=L --error=L",
    "time -p command -p env -u AGENT_LOOP_INVOCATION_ID",
])
@pytest.mark.parametrize("template", [
    "{cmd}",
    "pwd && git status --branch --short && {cmd} ; pwd",
    "false || {cmd}",
])
def test_managed_prefix_combinations(tmp_path, origin, launcher, prefix, template):
    command = (
        f"{prefix} {launcher} --timeout-seconds 1800 "
        "--memory-dir '/outside/cache with spaces' -- python3 -m pytest tests/test_protocol.py -q"
    )
    validate_test_commands_within_workdir(
        [template.format(cmd=command)], assigned_workdir=tmp_path, origin=origin,
    )


def test_prefixed_wrapper_in_backticked_report(tmp_path):
    validate_test_commands_within_workdir(
        ["Tests: `pwd && env -u AGENT_LOOP_INVOCATION_ID /outside/agent-loop run-tests "
         "--memory-dir /outside/cache -- python3 -m pytest tests/test_protocol.py -q` (975 passed)."],
        assigned_workdir=tmp_path, origin="response",
    )


@pytest.mark.parametrize("prefix", [
    "env -u AGENT_LOOP_INVOCATION_ID", "timeout 1800 env -u FIRST MODE=inline",
])
@pytest.mark.parametrize("origin", ["structured", "response"])
@pytest.mark.parametrize("template", [
    "{prefix} {wrapper} /outside/test.py",
    "{prefix} {wrapper} --rootdir=/outside",
    "{prefix} {wrapper} https://live.example",
    "E2E_BASE=https://live.example {prefix} {wrapper}",
    "{prefix} E2E_BASE=https://live.example {wrapper}",
    "cd /outside && {prefix} {wrapper}",
    "{prefix} {wrapper} && cd /outside && pytest",
    "{prefix} {wrapper} && curl https://live.example",
    "curl https://live.example ; {prefix} {wrapper}",
    "{prefix} {wrapper} && /outside/unknown-script tests/test_api.py",
    "echo {prefix} {wrapper}",
])
def test_managed_prefix_retains_other_checks(tmp_path, prefix, origin, template):
    wrapper = "/outside/agent-loop run-tests --memory-dir /outside/cache -- python3 -m pytest"
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir(
            [template.format(prefix=prefix, wrapper=wrapper)], assigned_workdir=tmp_path, origin=origin,
        )


@pytest.mark.parametrize("prefix", [
    "env --unknown", "env --help", "env -u", "env --unset=", "env -u ''",
    "env -S 'python3 /outside/test.py'", "env --split-string='python3 /outside/test.py'",
    "env -C /outside", "env -C../outside", "env --chdir=/outside",
    "env -C .", "env --chdir .",
    "timeout --unknown 1800", "timeout invalid", "timeout -k",
    "timeout --kill-after=bogus 1800", "timeout -kbogus 1800",
    "timeout --signal=bogus 1800", "timeout -s 999 1800",
    "timeout --kill-after=١ 1800", "timeout -k" + "9" * 65 + " 1800",
    "timeout ١", "timeout " + "9" * 65,
    "nice -n bogus", "nice -nbogus", "nice --adjustment=1.5",
    "nice -n ١", "nice -n2147483648", "nice --adjustment=-2147483649",
    "stdbuf -o bogus", "stdbuf -obogus", "stdbuf --output=bogus",
    "stdbuf -o ١", "stdbuf -o18446744073709551616",
    "stdbuf --output=18446744073709551615K",
    "stdbuf -i L", "stdbuf --input=L",
    "command -v", "command -V", "xargs -I{}", "sudo -u root",
    "env -u FIRST /outside/unknown-script",
    "timeout 1800 MODE=inline", "nice MODE=inline", "stdbuf -oL MODE=inline",
    "nohup MODE=inline", "time -p MODE=inline", "command -p MODE=inline",
    "ENV -u FIRST", "Timeout 1800", "TIME -p", "COMMAND -p",
    "env, -u FIRST", "timeout, 1800", "nice, -n 5", "nohup,",
    "'.\\env' -u FIRST", "'foo\\timeout' 1800",
])
def test_unsupported_prefix_cannot_grant_managed_exemption(tmp_path, prefix):
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir(
            [f"{prefix} /outside/agent-loop run-tests -- python3 -m pytest tests/test_api.py"],
            assigned_workdir=tmp_path,
        )


@pytest.mark.parametrize("options", [
    "--unknown --", "--timeout-seconds 120", "--memory-dir /a --memory-dir /b --",
])
def test_env_prefix_preserves_managed_contract_validation(tmp_path, options):
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir(
            [f"pwd && env -u FIRST /outside/agent-loop run-tests {options} python3 -m pytest"],
            assigned_workdir=tmp_path,
        )


def test_managed_run_tests_wrapper_still_rejects_inner_outside_target(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    outside_target = tmp_path / "outside.py"
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir(
            [shlex.join([
                sys.executable, "-m", "coding_review_agent_loop.cli", "run-tests",
                "--", sys.executable, str(outside_target),
            ])],
            assigned_workdir=checkout,
        )


def test_malformed_managed_run_tests_never_gets_a_wrapper_exemption(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir(
            ["/tmp/agent-loop run-tests --unknown -- python3 tests/test_protocol.py"],
            assigned_workdir=checkout,
        )


@pytest.mark.parametrize("origin", ["structured", "response"])
@pytest.mark.parametrize("wrapper", [
    "/home/wwind123/.local/bin/agent-loop run-tests",
    shlex.join([sys.executable, "-m", "coding_review_agent_loop.cli", "run-tests"]),
], ids=["agent-loop-entry-point", "python-module"])
@pytest.mark.parametrize("chain", [
    "pwd && git status --branch --short && {wrapper}",
    "pwd ; {wrapper} ; git status --short",
    "false || {wrapper}",
    "{wrapper} && pwd && {wrapper}",
])
def test_chained_managed_tests_preserve_wrapper_exemption(tmp_path, origin, wrapper, chain):
    wrapped = (
        f"EXECUTION_MODE=inline {wrapper} --timeout-seconds 120 "
        "--memory-dir '/outside/cache with spaces' -- python3 -m pytest "
        "tests/test_repair.py tests/test_decomposition.py tests/test_split_materialization.py -q"
    )
    validate_test_commands_within_workdir(
        [chain.format(wrapper=wrapped)], assigned_workdir=tmp_path, origin=origin,
    )


@pytest.mark.parametrize("origin", ["structured", "response"])
@pytest.mark.parametrize("chain,error", [
    ("cd /outside && {wrapper}", "outside the assigned checkout"),
    ("{wrapper} && cd /outside && pytest", "outside the assigned checkout"),
    ("pwd && {wrapper} /outside/tests/test_api.py", "outside the assigned checkout"),
    ("pwd && {wrapper} --rootdir=/outside", "outside the assigned checkout"),
    ("curl https://live.example && {wrapper}", "live remote target"),
    ("{wrapper} && curl https://live.example", "live remote target"),
    ("pwd && E2E_BASE=https://live.example {wrapper}", "live remote target"),
    ("pwd && {wrapper} https://live.example", "live remote target"),
    ("{wrapper} && /outside/agent-loop run-tests -- python3 /outside/test.py", "outside the assigned checkout"),
    ("echo /outside/agent-loop run-tests -- python3 tests/test_api.py && {wrapper}", "outside the assigned checkout"),
])
def test_chained_managed_tests_do_not_hide_other_targets(tmp_path, origin, chain, error):
    wrapped = "/outside/agent-loop run-tests --memory-dir /outside/cache -- python3 -m pytest tests/test_api.py"
    with pytest.raises(AgentLoopError, match=error):
        validate_test_commands_within_workdir(
            [chain.format(wrapper=wrapped)], assigned_workdir=tmp_path, origin=origin,
        )


@pytest.mark.parametrize("options", [
    "--unknown --", "--timeout-seconds 120", "--timeout-seconds invalid --",
    "--memory-dir /outside/cache --memory-dir /another/cache --",
])
def test_chained_malformed_wrapper_is_not_exempt(tmp_path, options):
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir(
            [f"pwd && /outside/agent-loop run-tests {options} python3 -m pytest tests/test_api.py"],
            assigned_workdir=tmp_path,
        )


def test_chained_wrapper_in_legacy_backticked_report(tmp_path):
    validate_test_commands_within_workdir(
        ["Tests: `pwd && /outside/agent-loop run-tests -- python3 -m pytest tests/test_api.py` (passed)."],
        assigned_workdir=tmp_path, origin="response",
    )


@pytest.mark.parametrize("origin", ["structured", "response"])
@pytest.mark.parametrize("wrapper", [
    ["/outside/bin/agent-loop", "run-tests"],
    [sys.executable, "-m", "coding_review_agent_loop.cli", "run-tests"],
])
def test_managed_run_tests_accepts_leading_shell_assignments(tmp_path, origin, wrapper):
    command = shlex.join([
        "DATABASE_URL=postgresql+asyncpg://localhost/example_test",
        "EXECUTION_MODE=inline", "TEST_LABEL=two words", "EMPTY=",
        "PYTHONPATH=/outside/interpreter/config",
        *wrapper, "--memory-dir", "/outside/cache", "--timeout-seconds", "120",
        "--", ".venv/bin/python", "-m", "pytest", "tests/test_pat_auth.py", "-q",
    ])
    validate_test_commands_within_workdir(
        [command], assigned_workdir=tmp_path, origin=origin
    )


@pytest.mark.parametrize("origin", ["structured", "response"])
@pytest.mark.parametrize(("assignments", "inner", "error"), [
    (["E2E_BASE=https://live.example"], ["python3", "tests/test_api.py"], "live remote target"),
    (["EXECUTION_MODE=inline", "E2E_BASE=https://live.example"],
     ["python3", "tests/test_api.py"], "live remote target"),
    (["EXECUTION_MODE=inline"], ["python3", "/outside/tests/test_api.py"], "outside the assigned checkout"),
    (["EXECUTION_MODE=inline"], ["curl", "https://live.example"], "live remote target"),
    (["EXECUTION_MODE=inline"], ["pytest", "--rootdir=/outside/source"], "outside the assigned checkout"),
])
def test_managed_run_tests_assignments_do_not_hide_targets(tmp_path, origin, assignments, inner, error):
    command = shlex.join([
        *assignments, "/outside/bin/agent-loop", "run-tests",
        "--memory-dir", "/outside/cache", "--", *inner,
    ])
    with pytest.raises(AgentLoopError, match=error):
        validate_test_commands_within_workdir(
            [command], assigned_workdir=tmp_path, origin=origin
        )


@pytest.mark.parametrize("prefix", ["EXAMPLE_VAR=1", "INVALID-NAME=1"])
@pytest.mark.parametrize("options", ["--unknown --", "--timeout-seconds 120"])
def test_prefixed_malformed_managed_run_tests_has_no_exemption(tmp_path, prefix, options):
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir(
            [f"{prefix} /outside/bin/agent-loop run-tests {options} python3 tests/test_api.py"],
            assigned_workdir=tmp_path,
        )


def test_workdir_snapshot_runs_exact_read_only_git_probes_and_accepts_clean_status(tmp_path):
    runner = FakeRunner(
        git_probe_results=[
            {"stdout": "6367c48dd193d56ea7b0baad25b19455e529f5ee\n", "returncode": 0},
            {"stdout": "", "returncode": 0},
        ]
    )

    snapshot = capture_workdir_snapshot(runner, tmp_path)

    assert snapshot.available
    assert snapshot.head.value == "6367c48dd193d56ea7b0baad25b19455e529f5ee"
    assert snapshot.status.value == ""
    assert runner.git_probe_calls == [
        ("git", "rev-parse", "HEAD"),
        ("git", "status", "--porcelain"),
    ]


def test_workdir_snapshot_preserves_identical_dirty_status_and_detects_changes(tmp_path):
    before_runner = FakeRunner(
        git_probe_results=[
            {"stdout": "6367c48dd193d56ea7b0baad25b19455e529f5ee\n", "returncode": 0},
            {"stdout": " M src/app.py\n", "returncode": 0},
        ]
    )
    after_runner = FakeRunner(
        git_probe_results=[
            {"stdout": "6367c48dd193d56ea7b0baad25b19455e529f5ee\n", "returncode": 0},
            {"stdout": " M src/app.py\n", "returncode": 0},
        ]
    )

    before = capture_workdir_snapshot(before_runner, tmp_path)
    after = capture_workdir_snapshot(after_runner, tmp_path)

    assert before.status.value == after.status.value == " M src/app.py\n"
    assert before == after

    changed = capture_workdir_snapshot(
        FakeRunner(
            git_probe_results=[
                {"stdout": "0b3d8b29493059afd7f9912106279c4643ac4939\n", "returncode": 0},
                {"stdout": " M src/app.py\n", "returncode": 0},
            ]
        ),
        tmp_path,
    )
    assert changed.head.value != before.head.value


@pytest.mark.parametrize(
    ("results", "expected_head_kind", "expected_status_kind"),
    [
        (
            [{"stdout": "fatal: not a git repository\n", "returncode": 128},
             {"stdout": "", "returncode": 128}],
            "command-failed",
            "command-failed",
        ),
        (
            [{"stdout": "", "returncode": 0}, {"stdout": "", "returncode": 0}],
            "blank",
            "available",
        ),
        (
            [{"stdout": "", "returncode": 128}, {"stdout": "", "returncode": 128}],
            "command-failed",
            "command-failed",
        ),
    ],
)
def test_workdir_snapshot_distinguishes_failed_blank_and_unborn_git_results(
    tmp_path, results, expected_head_kind, expected_status_kind
):
    snapshot = capture_workdir_snapshot(
        FakeRunner(git_probe_results=results),
        tmp_path,
        tolerate_exceptions=True,
    )

    assert snapshot.head.kind == expected_head_kind
    assert snapshot.status.kind == expected_status_kind


def test_workdir_snapshot_tolerates_agent_loop_error_and_oserror_per_probe(tmp_path):
    runner = FakeRunner(
        git_probe_exceptions=[AgentLoopError("runner interrupted"), OSError("git missing")]
    )

    snapshot = capture_workdir_snapshot(runner, tmp_path, tolerate_exceptions=True)

    assert snapshot.head.kind == "exception"
    assert snapshot.head.exception_type == "AgentLoopError"
    assert snapshot.status.kind == "exception"
    assert snapshot.status.exception_type == "OSError"


def test_workdir_replay_gate_preserves_provider_label_and_changed_status_refusal():
    before = WorkdirSnapshot(
        GitProbeResult(("git", "rev-parse", "HEAD"), "available", "6367c48dd193d56ea7b0baad25b19455e529f5ee"),
        GitProbeResult(("git", "status", "--porcelain"), "available", ""),
    )
    after = WorkdirSnapshot(
        GitProbeResult(("git", "rev-parse", "HEAD"), "available", "6367c48dd193d56ea7b0baad25b19455e529f5ee"),
        GitProbeResult(("git", "status", "--porcelain"), "available", " M file.py\n"),
    )

    evidence = gate_workdir_replay(
        "Gemini executable replacement",
        "Gemini executable changed during invocation",
        before_snapshot=before,
        after_snapshot=after,
    )

    assert evidence.reason == "Gemini executable changed during invocation"
    assert evidence.replay_refusal_kind == "changed-status"
    assert "Gemini executable replacement" in evidence.replay_refusal_detail


def test_head_only_probe_does_not_invoke_status_and_strict_mode_reraises(tmp_path):
    runner = FakeRunner(git_probe_exceptions=[OSError("git unavailable")])

    with pytest.raises(OSError, match="git unavailable"):
        read_workdir_head(runner, tmp_path)

    assert runner.git_probe_calls == [("git", "rev-parse", "HEAD")]


@pytest.mark.parametrize(
    "scripted", [{"stdout": "", "returncode": 1}, {"stdout": "\n", "returncode": 0}]
)
def test_orchestrator_strict_head_probe_maps_only_nonzero_or_blank_to_none(tmp_path, scripted):
    runner = FakeRunner(git_probe_results=[scripted])
    config = make_config(tmp_path)

    assert _read_assigned_workdir_head(runner, config) is None
    assert runner.git_probe_calls == [("git", "rev-parse", "HEAD")]


def test_orchestrator_strict_head_probe_reraises_exception(tmp_path):
    runner = FakeRunner(git_probe_exceptions=[AgentLoopError("interrupted runner")])
    config = make_config(tmp_path)

    with pytest.raises(AgentLoopError, match="interrupted runner"):
        _read_assigned_workdir_head(runner, config)


def test_workdir_guard_rejects_outside_home_path(tmp_path):
    assigned = tmp_path / "claude" / "repo"
    assigned.mkdir(parents=True)

    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir(
            ("cd ~/llm-dialectic && python -m pytest",),
            assigned_workdir=assigned,
        )

def test_workdir_guard_rejects_outside_absolute_cwd(tmp_path):
    assigned = tmp_path / "claude" / "repo"
    assigned.mkdir(parents=True)

    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir(
            ("cd /outside && python -m pytest",),
            assigned_workdir=assigned,
        )

def test_workdir_guard_rejects_windows_path_with_clear_message(tmp_path):
    assigned = tmp_path / "claude" / "repo"
    assigned.mkdir(parents=True)

    with pytest.raises(
        AgentLoopError,
        match="cannot be validated against the assigned Unix checkout",
    ):
        validate_test_commands_within_workdir(
            (r"cd C:\Users\dev\repo && python -m pytest",),
            assigned_workdir=assigned,
        )

def test_workdir_guard_accepts_assigned_absolute_path(tmp_path):
    assigned = tmp_path / "claude" / "repo"
    tests_dir = assigned / "tests"
    tests_dir.mkdir(parents=True)

    validate_test_commands_within_workdir(
        (f"cd {assigned} && python -m pytest {tests_dir}",),
        assigned_workdir=assigned,
    )

def test_workdir_guard_accepts_absolute_test_path_inside_checkout(tmp_path):
    assigned = tmp_path / "claude" / "repo"
    test_file = assigned / "tests" / "test_agent_loop.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("def test_placeholder():\n    assert True\n", encoding="utf-8")

    validate_test_commands_within_workdir(
        (f"python -m pytest {test_file}",),
        assigned_workdir=assigned,
    )

def test_workdir_guard_ignores_environment_prose_in_tests_line(tmp_path):
    assigned = tmp_path / "claude" / "repo"
    assigned.mkdir(parents=True)
    text = (
        "Tests: `python -m pytest` run from a fresh `pip install -e '.[dev]'` venv "
        "(matching CI exactly) — 1332 passed, 0 failed."
    )

    validate_response_tests_within_workdir(text, assigned_workdir=assigned)

def test_workdir_guard_ignores_url_like_prose_in_tests_line(tmp_path):
    assigned = tmp_path / "claude" / "repo"
    assigned.mkdir(parents=True)
    text = (
        "Tests: `.venv/bin/python -m pytest tests/test_server.py tests/test_security.py "
        "tests/test_pricing.py tests/test_summarizer.py tests/test_language.py "
        "tests/test_providers.py tests/test_attachments.py -q` (the mandated CI command) - "
        "435 passed. Also ran `tests/test_database.py`, `tests/test_sitemap.py`, and the new "
        "`tests/test_routes.py` - all passed. Did not run the Playwright E2E suite "
        "(`test_debate_e2e.js`, `test_csrf_redirect_e2e.js`); those target a live "
        "`https://dev.aispar.app` session cookie and are not runnable from this sandboxed "
        "checkout - recommend running them before any prod deploy, per project policy."
    )

    validate_response_tests_within_workdir(text, assigned_workdir=assigned)

def test_workdir_guard_accepts_javascript_regex_closing_script_tag(tmp_path):
    assigned = tmp_path / "codex" / "repo"
    assigned.mkdir(parents=True)

    validate_test_commands_within_workdir(
        (
            r"""node -e "const fs=require('fs'); const html=fs.readFileSync('server/static/index.html','utf8'); const scripts=[...html.matchAll(/<script(?![^>]*\\bsrc=)[^>]*>([\\s\\S]*?)<\\/script>/gi)].map(m=>m[1]); scripts.forEach((code,i)=>{ try { new Function(code); } catch(e) { console.error('script '+i+' parse failed'); throw e; } }); console.log(scripts.length+' inline scripts parsed');" (failed: naive regex matched non-code text)""",
        ),
        assigned_workdir=assigned,
    )

def test_workdir_guard_accepts_relative_test_commands(tmp_path):
    assigned = tmp_path / "claude" / "repo"
    assigned.mkdir(parents=True)

    validate_test_commands_within_workdir(
        ("python -m pytest tests/test_agent_loop.py", "make test"),
        assigned_workdir=assigned,
    )

def test_workdir_guard_extracts_tests_section_only(tmp_path):
    assigned = tmp_path / "claude" / "repo"
    assigned.mkdir(parents=True)
    text = (
        "Issue context mentioned Tests: cd ~/other && pytest.\n\n"
        "Implemented.\n"
        "Tests: python -m pytest tests/test_agent_loop.py passed.\n"
        "<!-- AGENT_PR: 77 -->"
    )

    assert extract_reported_tests_from_response(text) == (
        "python -m pytest tests/test_agent_loop.py passed.",
    )
    validate_response_tests_within_workdir(text, assigned_workdir=assigned)


# ---------------------------------------------------------------------------
# Issue #584: role-aware test-location validation (interpreter/toolchain
# paths in program position, package acquisition, and live-remote-target
# detection in both structured `tests_run` entries and `Tests:` prose).
# ---------------------------------------------------------------------------


def _assigned(tmp_path):
    assigned = tmp_path / "claude" / "repo"
    (assigned / "tests").mkdir(parents=True)
    (assigned / ".venv" / "bin").mkdir(parents=True)
    return assigned


ACCEPTED_STRUCTURED_PATH_COMMANDS = [
    "/usr/bin/python3 -m pytest tests/test_foo.py",
    "/usr/bin/python3 -m pytest tests/test_foo.py -q",
    "/other/checkout/.venv/bin/pytest tests/test_foo.py",
    "/usr/bin/env python3 -m pytest tests/test_foo.py",
    "sudo /usr/bin/python3 -m pytest tests/test_foo.py",
    "~/.pyenv/versions/3.12.1/bin/python -m pytest tests/test_foo.py",
    "/nix/store/6367c48dd193d56ea7b0baad25b19455e529f5ee-python3-3.12.1/bin/python3 -m pytest tests/test_foo.py",
    "PYTHONPATH=/usr/lib/python3.12 pytest tests/test_foo.py",
    "tox --python=/usr/bin/python3.12",
]


@pytest.mark.parametrize("command", ACCEPTED_STRUCTURED_PATH_COMMANDS)
def test_accepts_interpreter_and_toolchain_paths(tmp_path, command):
    assigned = _assigned(tmp_path)
    validate_test_commands_within_workdir((command,), assigned_workdir=assigned)


def test_accepts_assigned_venv_bin_pytest(tmp_path):
    assigned = _assigned(tmp_path)
    command = f"{assigned}/.venv/bin/pytest tests/test_foo.py"
    validate_test_commands_within_workdir((command,), assigned_workdir=assigned)


def test_accepts_cd_then_absolute_interpreter(tmp_path):
    assigned = _assigned(tmp_path)
    command = f"cd {assigned} && /usr/bin/python3 -m pytest tests/test_foo.py"
    validate_test_commands_within_workdir((command,), assigned_workdir=assigned)


def test_accepts_windows_interpreter_absolute_path(tmp_path):
    assigned = _assigned(tmp_path)
    command = r"C:\Python311\python.exe -m pytest tests\test_foo.py"
    validate_test_commands_within_workdir((command,), assigned_workdir=assigned)


# ---------------------------------------------------------------------------
# Issue #616: operand-aware wrapper traversal.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("command", [
    "timeout 180s /other/checkout/.venv/bin/python -m pytest tests/test_foo.py",
    "timeout 180s /other/checkout/.venv/bin/pytest tests/test_foo.py",
    "timeout -k 10s -s TERM 180s /other/checkout/.venv/bin/python -m pytest tests/test_foo.py",
    "timeout -k10s -sTERM 180s /other/checkout/.venv/bin/python -m pytest tests/test_foo.py",
    "timeout --kill-after=10s --signal=TERM 180 /other/checkout/.venv/bin/python -m pytest tests/test_foo.py",
    "timeout -- 0.5 /other/checkout/.venv/bin/python -m pytest tests/test_foo.py",
    "timeout --foreground 1h /other/checkout/.venv/bin/python -m pytest tests/test_foo.py",
    "timeout 180s env VAR=1 /other/checkout/.venv/bin/python -m pytest tests/test_foo.py",
    "sudo -u root /usr/bin/python3 -m pytest tests/test_foo.py",
    "sudo -E /usr/bin/python3 -m pytest tests/test_foo.py",
    "nice -n 10 /usr/bin/python3 -m pytest tests/test_foo.py",
    "nice -10 /usr/bin/python3 -m pytest tests/test_foo.py",
    "stdbuf -o L /usr/bin/python3 -m pytest tests/test_foo.py",
    "env -i /usr/bin/python3 -m pytest tests/test_foo.py",
    "xargs -n 1 /usr/bin/python3 -m pytest tests/test_foo.py",
])
def test_accepts_operand_aware_wrapper_interpreters(tmp_path, command):
    validate_test_commands_within_workdir((command,), assigned_workdir=_assigned(tmp_path))


def test_accepts_gnu_timeout_windows_interpreter(tmp_path):
    validate_test_commands_within_workdir(
        (r"timeout 180s C:\Python311\python.exe -m pytest tests\test_foo.py",),
        assigned_workdir=_assigned(tmp_path),
    )


@pytest.mark.parametrize("command", [
    "timeout 180s /outside/checkout/run_tests.sh",
    "timeout 180s pytest /outside/checkout/tests/test_foo.py",
    "timeout 180s cd /outside/checkout && pytest tests/test_foo.py",
    "timeout 180s pytest --rootdir /outside/checkout tests/test_foo.py",
    "timeout 180s pytest tests/test_foo.py > /outside/results.log",
    "timeout -k /outside/value 180s /usr/bin/python3 -m pytest tests/test_foo.py",
    "timeout /outside/checkout/run_tests.sh",
])
def test_rejects_timeout_wrapped_outside_paths(tmp_path, command):
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir((command,), assigned_workdir=_assigned(tmp_path))


@pytest.mark.parametrize("command", [
    "python scripts/qualify_localization.py --output-dir /tmp/localization-report",
    "python scripts/qualify_localization.py --output=/tmp/localization-report",
    "python scripts/qualify_localization.py --report-file /tmp/localization-report.json",
])
def test_accepts_explicit_report_outputs_outside_checkout(tmp_path, command):
    validate_test_commands_within_workdir((command,), assigned_workdir=_assigned(tmp_path))


@pytest.mark.parametrize("command", [
    "python /outside/checkout/scripts/qualify.py --output-dir /tmp/report",
    "python tests/test_foo.py --rootdir /outside/checkout",
])
def test_report_output_exemption_does_not_allow_outside_execution_or_workdir(tmp_path, command):
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir((command,), assigned_workdir=_assigned(tmp_path))


@pytest.mark.parametrize("command", [
    "timeout curl https://live.example",
    "timeout badduration curl https://live.example",
    "timeout -k",
    "timeout 180s",
    "sudo -u",
])
def test_malformed_wrappers_do_not_grant_exemptions(tmp_path, command):
    assigned = _assigned(tmp_path)
    if "https://" in command:
        with pytest.raises(AgentLoopError, match="live remote target"):
            validate_test_commands_within_workdir((command,), assigned_workdir=assigned)
    else:
        validate_test_commands_within_workdir((command,), assigned_workdir=assigned)


def test_rejects_windows_native_timeout_option(tmp_path):
    with pytest.raises(AgentLoopError, match="cannot be validated"):
        validate_test_commands_within_workdir(
            (r"timeout /t 180 C:\Python311\python.exe -m pytest tests\test_foo.py",),
            assigned_workdir=_assigned(tmp_path),
        )


def test_timeout_wrapped_urls_in_response_are_command_classified(tmp_path):
    assigned = _assigned(tmp_path)
    for command in (
        "timeout 180s curl https://live.example",
        "timeout curl https://live.example",
        "timeout badduration curl https://live.example",
    ):
        with pytest.raises(AgentLoopError, match="live remote target"):
            validate_response_tests_within_workdir(f"Tests: `{command}`", assigned_workdir=assigned)


NARRATIVE_WRAPPED_LIVE_TARGETS = [
    "Tests: ran timeout -k 5 180s curl https://live.example",
    "Tests: ran sudo -u none curl https://live.example",
    "Tests: ran nohup --verbose curl https://live.example",
    "Tests: ran nice -n 5 curl https://live.example",
    "Tests: ran time -p curl https://live.example",
    "Tests: ran stdbuf -o L curl https://live.example",
    "Tests: ran command -p curl https://live.example",
    "Tests: ran env -u NO curl https://live.example",
    "Tests: ran xargs -n 1 curl https://live.example",
    "Tests: ran timeout --foreground 180s curl https://live.example",
    "Tests: ran sudo -E nohup nice -10 time -p stdbuf -p command -p env -i xargs -r curl https://live.example",
    "Tests: ran timeout 180s sudo -u none env -u NO curl https://live.example",
    "Tests: ran /usr/bin/timeout 180s curl https://live.example",
    "Tests: ran the curl https://live.example",
    "Tests: ran the timeout 180s curl https://live.example",
    "Tests: ran https://live.example",
    "Tests: ran the https://live.example",
    "Tests: ran FOO=1 https://live.example",
]


@pytest.mark.parametrize("text", NARRATIVE_WRAPPED_LIVE_TARGETS)
def test_rejects_non_backticked_wrapped_live_targets(tmp_path, text):
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_response_tests_within_workdir(text, assigned_workdir=_assigned(tmp_path))


@pytest.mark.parametrize("text", [
    "Tests: ran timeout curl https://live.example",
    "Tests: timeout curl https://live.example",
    "Tests: ran timeout badduration curl https://live.example",
    "Tests: ran /usr/bin/timeout badduration curl https://live.example",
    "Tests: /usr/bin/timeout badduration curl https://live.example",
    "Tests: ran the /usr/bin/timeout badduration curl https://live.example",
    "Tests: ran timeout badduration /usr/bin/timeout 180s curl https://live.example",
    "Tests: timeout badduration /usr/bin/timeout 180s curl https://live.example",
    "Tests: ran timeout --kill-after curl https://live.example",
    "Tests: ran sudo -u curl https://live.example",
    "Tests: ran env -u curl https://live.example",
    "Tests: ran xargs -n curl https://live.example",
])
def test_malformed_wrapper_recovery_rejects_only_when_a_head_is_recoverable(tmp_path, text):
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_response_tests_within_workdir(text, assigned_workdir=_assigned(tmp_path))


@pytest.mark.parametrize("text", [
    "Tests: time constraints meant we relied on the report at https://ci.example/123",
    "Tests: env variables are documented at https://ci.example/123",
    "Tests: Command output was saved to https://ci.example/123",
])
def test_accepts_wrapper_word_narrative_with_unattached_url(tmp_path, text):
    validate_response_tests_within_workdir(text, assigned_workdir=_assigned(tmp_path))


def test_timeout_wrapped_package_acquisition_keeps_path_checks(tmp_path):
    assigned = _assigned(tmp_path)
    validate_test_commands_within_workdir(
        ("timeout 180s python -m pip install https://packages.example/pkg.whl",),
        assigned_workdir=assigned,
    )
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir(
            ("timeout 180s python -m pip install --target /outside/site https://packages.example/pkg.whl",),
            assigned_workdir=assigned,
        )


def test_accepts_ran_absolute_interpreter_through_response_path(tmp_path):
    assigned = _assigned(tmp_path)
    text = "Tests: ran /usr/bin/python3 -m pytest tests/test_foo.py - 12 passed."
    validate_response_tests_within_workdir(text, assigned_workdir=assigned)


def test_accepts_backticked_interpreter_reproducer_through_response_path(tmp_path):
    assigned = _assigned(tmp_path)
    text = (
        "Tests: `/usr/bin/python3 -m pytest tests/test_durable_jobs.py -q` "
        "- 12 passed, run from the assigned checkout."
    )
    validate_response_tests_within_workdir(text, assigned_workdir=assigned)


REJECTED_STRUCTURED_PATH_COMMANDS = [
    "cd /outside && python -m pytest",
    "/usr/bin/python3 -m pytest /outside/checkout/tests/test_foo.py",
    "pytest /outside/bin/tests/test_foo.py",
    "pytest /other/checkout/.venv/tests/test_foo.py",
    "pytest /nix/store/abc/tests/test_foo.py",
    "pytest tests/test_foo.py | tee /outside/bin/results.log",
    "pytest tests/test_foo.py > /outside/bin/results.log",
    "/usr/local/src/other-checkout/run_tests.sh",
    "/usr/share/other-checkout/run_tests.sh",
    "/outside/.venv/tests/run_e2e.sh",
    "/nix/store/abc/other-checkout/run_tests.sh",
    "/outside/bin/run_tests.sh",
    "/outside/checkout/run_tests.sh",
    "pytest --rootdir=/outside/checkout tests/test_foo.py",
    "python -m pip install --target /outside/site-packages requests",
]


@pytest.mark.parametrize("command", REJECTED_STRUCTURED_PATH_COMMANDS)
def test_rejects_genuine_out_of_checkout_paths(tmp_path, command):
    assigned = _assigned(tmp_path)
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir((command,), assigned_workdir=assigned)


def test_rejects_chained_cd_back_to_outside(tmp_path):
    assigned = _assigned(tmp_path)
    command = f"cd {assigned} && pytest tests/test_foo.py && cd /outside && pytest"
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir((command,), assigned_workdir=assigned)


def test_rejects_did_not_run_outside_script_through_response_path(tmp_path):
    assigned = _assigned(tmp_path)
    text = "Tests: Did not run /outside/checkout/run_tests.sh"
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_response_tests_within_workdir(text, assigned_workdir=assigned)


REJECTED_STRICT_COMMAND_URLS = [
    "pytest -k not --base-url https://live.example tests/test_e2e.py",
    "curl --data no https://live.example",
    "python tests/e2e.py staging https://live.example",
    "curl -sf https://dev.aispar.app/health",
    "pytest --base-url https://dev.aispar.app tests/test_e2e.py",
    "python tests/e2e.py https://live.example",
    "pytest -k smoke https://live.example",
    "python -m pytest https://live.example",
    "python -m pip https://live.example",
    "pytest --maxfail 1 https://live.example",
]


@pytest.mark.parametrize("command", REJECTED_STRICT_COMMAND_URLS)
def test_rejects_strict_command_live_targets(tmp_path, command):
    assigned = _assigned(tmp_path)
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_test_commands_within_workdir((command,), assigned_workdir=assigned)


def test_rejects_strict_command_code_span_live_target(tmp_path):
    assigned = _assigned(tmp_path)
    text = "Tests: `npx playwright test --base-url https://dev.aispar.app` - 4 passed."
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_response_tests_within_workdir(text, assigned_workdir=assigned)


@pytest.mark.parametrize("url", [
    "http://localhost:8765",
    "http://127.0.0.1:8765",
    "http://127.42.0.9:8765",
    "http://[::1]:8765",
])
def test_accepts_loopback_test_targets(tmp_path, url):
    validate_test_commands_within_workdir(
        (f"E2E_BASE={url} node tests/test_e2e.js",),
        assigned_workdir=_assigned(tmp_path),
    )


def test_accepts_loopback_target_in_nested_shell_command(tmp_path):
    command = (
        "timeout 180 bash -c 'ADMISSION_BACKEND=local DEPLOYMENT_MODE=single "
        "python3 -m server --host 127.0.0.1 --port 8765 >/tmp/server.log 2>&1 & "
        "server_pid=$!; trap \"kill $server_pid 2>/dev/null || true\" EXIT; sleep 4; "
        "E2E_BASE=http://127.0.0.1:8765 timeout 120 node tests/test_e2e.js'"
    )
    validate_test_commands_within_workdir((command,), assigned_workdir=_assigned(tmp_path))


@pytest.mark.parametrize("origin", ["structured", "response"])
@pytest.mark.parametrize("shell", ["bash -lc", "/bin/sh -c", "zsh -ec", "timeout 120 env X=1 bash -l -c"])
def test_quoted_shell_keeps_external_interpreter_separate_from_tests(tmp_path, shell, origin):
    script = "/home/wwind123/llm-dialectic/.venv/bin/pytest tests/test_grafana_dashboards.py tests/test_production_topology_artifacts.py -q"
    validate_test_commands_within_workdir(
        [f"{shell} {shlex.quote(script)}"], assigned_workdir=_assigned(tmp_path), origin=origin,
    )


@pytest.mark.parametrize("script", [
    "/outside/.venv/bin/pytest /outside/tests/test_api.py",
    "cd /outside && python3 -m pytest tests/test_api.py",
    "/outside/.venv/bin/python -m pytest --rootdir=/outside",
    "E2E_BASE=https://live.example python3 -m pytest tests/test_api.py",
    "python3 -m pytest tests/test_api.py && curl https://live.example",
    "/outside/custom_script tests/test_api.py",
])
@pytest.mark.parametrize("origin", ["structured", "response"])
def test_quoted_shell_still_rejects_external_targets(tmp_path, script, origin):
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir(
            [f"bash -lc {shlex.quote(script)}"], assigned_workdir=_assigned(tmp_path), origin=origin,
        )


@pytest.mark.parametrize("origin", ["structured", "response"])
@pytest.mark.parametrize("operator", [";", "&&", "||", "|", "|&", "&", ";;"])
def test_quoted_shell_rejects_external_command_after_adjacent_operator(
    tmp_path, origin, operator,
):
    script = f"pytest tests/test_api.py{operator}/outside/custom_script"
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir(
            [f"bash -c {shlex.quote(script)}"],
            assigned_workdir=_assigned(tmp_path),
            origin=origin,
        )


def test_quoted_shell_does_not_split_quoted_control_operator(tmp_path):
    script = "python3 -c 'print(\"safe;value\")'"
    validate_test_commands_within_workdir(
        [f"bash -c {shlex.quote(script)}"], assigned_workdir=_assigned(tmp_path),
    )


@pytest.mark.parametrize("shell_options", [
    "-euo pipefail",
    "-eu -o pipefail",
    "--login",
    "--noprofile --norc",
])
def test_quoted_shell_with_supported_options_validates_nested_command(tmp_path, shell_options):
    assigned = _assigned(tmp_path)
    validate_test_commands_within_workdir(
        [f"bash {shell_options} -c 'python -m pytest -q'"],
        assigned_workdir=assigned,
    )
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir(
            [f"bash {shell_options} -c 'cd /outside && pytest -q'"],
            assigned_workdir=assigned,
        )


def test_quoted_shell_with_unsupported_option_before_command_fails_closed(tmp_path):
    command = "bash --rcfile config/bashrc -c 'python -m pytest -q'"
    with pytest.raises(AgentLoopError, match="unsupported shell option"):
        validate_test_commands_within_workdir([command], assigned_workdir=_assigned(tmp_path))


@pytest.mark.parametrize("script", ["python -m pytest -q", "cd /outside && pytest -q"])
def test_quoted_shell_with_unsupported_cluster_containing_c_fails_closed(tmp_path, script):
    with pytest.raises(AgentLoopError, match="unsupported shell option"):
        validate_test_commands_within_workdir(
            [f"bash -ac {shlex.quote(script)}"], assigned_workdir=_assigned(tmp_path),
        )


def test_multi_word_shell_operand_fails_closed(tmp_path):
    with pytest.raises(AgentLoopError, match="multi-word shell script operand"):
        validate_test_commands_within_workdir(
            ["bash 'cd /outside && pytest'"], assigned_workdir=_assigned(tmp_path),
        )


def test_shell_script_operand_keeps_ordinary_path_validation(tmp_path):
    assigned = _assigned(tmp_path)
    validate_test_commands_within_workdir(
        ["bash tests/run.sh"], assigned_workdir=assigned,
    )
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir(
            ["bash /outside/run.sh"], assigned_workdir=assigned,
        )


def test_nested_shell_and_managed_wrapper_are_checked(tmp_path):
    assigned = _assigned(tmp_path)
    inner = "/outside/agent-loop run-tests --memory-dir /outside/cache -- python3 -m pytest tests/test_api.py"
    command = "pwd && bash -c " + shlex.quote("sh -c " + shlex.quote(inner))
    validate_test_commands_within_workdir([command], assigned_workdir=assigned)
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir(
            [command + " && cd /outside"], assigned_workdir=assigned,
        )


@pytest.mark.parametrize("command", [
    "bash -lc '/outside/.venv/bin/pytest tests/test_api.py' name /outside/test.py",
    "bash /outside/test.sh",
    "bash --rcfile /outside/rc -c 'python3 -m pytest'",
    "echo bash -c '/outside/.venv/bin/pytest tests/test_api.py'",
    "bash -c \"'unterminated\"",
])
def test_shell_exemption_is_not_an_arbitrary_argument_exemption(tmp_path, command):
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir([command], assigned_workdir=_assigned(tmp_path))


def test_shell_nesting_is_bounded(tmp_path):
    command = "pytest"
    for _ in range(9):
        command = "bash -c " + shlex.quote(command)
    with pytest.raises(AgentLoopError, match="nesting"):
        validate_test_commands_within_workdir([command], assigned_workdir=_assigned(tmp_path))


@pytest.mark.parametrize("url", [
    "http://0.0.0.0:8765",
    "http://192.168.1.10:8765",
    "https://live.example",
])
def test_loopback_exemption_does_not_accept_other_network_targets(tmp_path, url):
    with pytest.raises(AgentLoopError, match=re.escape(url)):
        validate_test_commands_within_workdir(
            (f"E2E_BASE={url} node tests/test_e2e.js",),
            assigned_workdir=_assigned(tmp_path),
        )


def test_loopback_target_does_not_hide_remote_target_in_same_command(tmp_path):
    command = "E2E_BASE=http://127.0.0.1:8765 node tests/test_e2e.js && curl https://live.example"
    with pytest.raises(AgentLoopError, match="https://live.example"):
        validate_test_commands_within_workdir((command,), assigned_workdir=_assigned(tmp_path))


def test_rejects_backslash_ambiguous_loopback_authority(tmp_path):
    # WHATWG URL consumers (Node, browsers) treat `\` as a path separator for
    # http(s) and would resolve this to live.example, not localhost, even
    # though a strict URL parse reports "localhost" as the hostname.
    command = "E2E_BASE='http://live.example\\@localhost' node tests/test_e2e.js"
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_test_commands_within_workdir((command,), assigned_workdir=_assigned(tmp_path))


def test_rejects_live_target_concatenated_with_loopback_url(tmp_path):
    command = "E2E_BASE=http://127.0.0.1:8765/foo,http://evil.com node tests/test_e2e.js"
    with pytest.raises(AgentLoopError, match=re.escape("http://evil.com")):
        validate_test_commands_within_workdir((command,), assigned_workdir=_assigned(tmp_path))


def test_rejects_incomplete_url_scheme_token(tmp_path):
    command = "curl http:// tests/test_e2e.js"
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_test_commands_within_workdir((command,), assigned_workdir=_assigned(tmp_path))


def test_rejects_nested_scheme_hiding_behind_loopback_fragment(tmp_path):
    # The outer "http://" scheme can't supply any characters to its own URL
    # value because the next chars start a nested "https://" scheme, so a
    # naive "only judge whatever _url_values found" check would evaluate
    # just the inner "https://localhost" fragment (loopback) and miss that
    # the outer target itself is unverifiable.
    command = "E2E_BASE=http://https://localhost node tests/test_e2e.js"
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_test_commands_within_workdir((command,), assigned_workdir=_assigned(tmp_path))


REJECTED_NARRATIVE_URLS = [
    "Tests: hit https://live.example/health",
    "Tests: curled https://live.example/health",
    "Tests: ran the e2e suite against https://live.example only in staging.",
    "Tests: ran the smoke suite at https://live.example.",
    "Tests: ran python tests/e2e.py https://live.example",
    "Tests: also ran pytest tests/e2e.py https://live.example",
    "Tests: `pytest tests/unit` passed; also ran curl https://live.example/health",
    "Tests: ran curl https://live.example/health to verify.",
    "Tests: did not run unit tests but ran curl https://live.example",
    "Tests: ran curl with no proxy https://live.example",
    "Tests: ran curl skipped nothing https://live.example",
    "Tests: ran timeout 180s curl with no proxy https://live.example",
    # The attached URL sits behind an earlier, non-URL prepositional object;
    # only scanning the first preposition would read this as benign prose.
    "Tests: ran the suite against the production environment at https://live.example",
    "Tests: ran the smoke suite on staging targeting https://live.example",
    "Tests: retested the checkout suite via the shared runner against https://live.example",
]


@pytest.mark.parametrize("text", REJECTED_NARRATIVE_URLS)
def test_rejects_narrative_live_targets(tmp_path, text):
    assigned = _assigned(tmp_path)
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_response_tests_within_workdir(text, assigned_workdir=assigned)


ACCEPTED_ACQUISITION_COMMANDS = [
    "pip install git+https://github.com/org/pkg && pytest tests/test_foo.py",
    "python -m pip install https://packages.example/pkg.whl",
    "/usr/bin/python3 -m pip install https://packages.example/pkg.whl",
    "python -m pip install https://packages.example/pkg.whl && python -m pytest tests/test_foo.py",
]


@pytest.mark.parametrize("command", ACCEPTED_ACQUISITION_COMMANDS)
def test_accepts_package_acquisition_urls(tmp_path, command):
    assigned = _assigned(tmp_path)
    validate_test_commands_within_workdir((command,), assigned_workdir=assigned)


def test_accepts_package_acquisition_url_through_response_path(tmp_path):
    assigned = _assigned(tmp_path)
    text = (
        "Tests: `python -m pip install https://packages.example/pkg.whl` "
        "then `pytest tests/test_foo.py` - 12 passed."
    )
    validate_response_tests_within_workdir(text, assigned_workdir=assigned)


def test_acquisition_exclusion_is_per_clause_not_per_entry(tmp_path):
    assigned = _assigned(tmp_path)
    command = "python -m pip install https://packages.example/pkg.whl && pytest https://live.example"
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_test_commands_within_workdir((command,), assigned_workdir=assigned)


def test_module_acquisition_requires_package_manager_module(tmp_path):
    assigned = _assigned(tmp_path)
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_test_commands_within_workdir(
            ("python -m pytest https://live.example",), assigned_workdir=assigned
        )


def test_module_acquisition_requires_subcommand(tmp_path):
    assigned = _assigned(tmp_path)
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_test_commands_within_workdir(
            ("python -m pip https://live.example",), assigned_workdir=assigned
        )


ACCEPTED_NARRATIVE_TEXTS = [
    "Tests: Did not run curl https://live.example because it is live.",
    "Tests: Did not run the E2E suite; it is configured with --base-url https://live.example.",
    "Tests: pytest tests/test_foo.py -q - did not run the https://dev.aispar.app e2e suite.",
    "Tests: pytest tests/test_foo.py -q passed. Deployment notes live at https://dev.aispar.app/docs.",
    "Tests: ran pytest tests/test_foo.py -q, release notes at https://dev.aispar.app/notes.",
    "Tests: ran timeout regression checks and attached https://docs.example/run",
    "Tests: ran timeout notes and no curl https://live.example",
    "Tests: ran timeout regression checks and ran release notes about https://docs.example/run.",
    "Tests: Timeout tuning notes live in https://pkg.go.dev/net/http",
    "Tests: ran timeout tuning notes and published https://pkg.go.dev/net/http",
    # Negation still wins over the full-phrase preposition scan, both when the
    # verb itself is negated and when the negation precedes the preposition.
    "Tests: Did not run the suite against the production environment at https://live.example.",
    "Tests: ran the unit suite against the local stub and never against https://live.example.",
    "Tests: Timeout tuning did not make https://ci.example/123 flaky",
    "Tests: Timeout budgets were not enough to go https://ci.example/123",
    "Tests: Timeout tuning means no curl runs against https://ci.example/123",
]


@pytest.mark.parametrize("text", ACCEPTED_NARRATIVE_TEXTS)
def test_accepts_narrative_controls(tmp_path, text):
    assigned = _assigned(tmp_path)
    validate_response_tests_within_workdir(text, assigned_workdir=assigned)


def test_accepts_bare_backticked_url_in_negated_sentence(tmp_path):
    assigned = _assigned(tmp_path)
    text = (
        "Tests: pytest tests/test_foo.py -q - 40 passed. Did not run the Playwright "
        "E2E suite; it is only reachable at `https://dev.aispar.app` in this sandbox."
    )
    validate_response_tests_within_workdir(text, assigned_workdir=assigned)


def test_same_text_is_strict_under_structured_origin(tmp_path):
    assigned = _assigned(tmp_path)
    command = "pytest tests/test_foo.py https://live.example"
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_test_commands_within_workdir((command,), assigned_workdir=assigned)


def test_same_text_is_narrative_and_accepted_under_response_origin_when_negated(tmp_path):
    assigned = _assigned(tmp_path)
    text = "Tests: Did not run pytest tests/test_foo.py https://live.example because it is live."
    validate_response_tests_within_workdir(text, assigned_workdir=assigned)


def test_default_origin_is_structured(tmp_path):
    assigned = _assigned(tmp_path)
    with pytest.raises(AgentLoopError, match="live remote target"):
        validate_test_commands_within_workdir(
            ("pytest tests/test_foo.py https://live.example",),
            assigned_workdir=assigned,
        )


def _checkout_claim(source, *, verification_basis="checkout-inspected", status="verified", fact="fact"):
    return DiscussEvidenceClaim(fact=fact, status=status, source=source, verification_basis=verification_basis)


def test_checkout_inspected_evidence_accepts_valid_in_range_reference(tmp_path):
    (tmp_path / "src.py").write_text("line1\nline2\nline3\n", encoding="utf-8")

    validate_checkout_inspected_evidence(
        [_checkout_claim("src.py:2")], assigned_workdir=tmp_path
    )


def test_checkout_inspected_evidence_rejects_missing_file(tmp_path):
    with pytest.raises(AgentLoopError, match="not a file"):
        validate_checkout_inspected_evidence(
            [_checkout_claim("nope.py:1")], assigned_workdir=tmp_path
        )


def test_checkout_inspected_evidence_rejects_out_of_range_line(tmp_path):
    (tmp_path / "src.py").write_text("line1\nline2\n", encoding="utf-8")

    with pytest.raises(AgentLoopError, match="outside the file's range"):
        validate_checkout_inspected_evidence(
            [_checkout_claim("src.py:99")], assigned_workdir=tmp_path
        )


def test_checkout_inspected_evidence_rejects_implausibly_large_line_number_without_crashing(tmp_path):
    # Python 3.11+ raises ValueError (not AgentLoopError) converting a
    # digit string beyond its default int-conversion digit limit; the
    # parser's `\d+` source pattern is otherwise unbounded, so this must be
    # rejected as AgentLoopError before ever calling int() on it.
    (tmp_path / "src.py").write_text("line1\nline2\n", encoding="utf-8")
    huge_line = "9" * 4500

    with pytest.raises(AgentLoopError, match="implausibly large line number"):
        validate_checkout_inspected_evidence(
            [_checkout_claim(f"src.py:{huge_line}")], assigned_workdir=tmp_path
        )


def test_checkout_inspected_evidence_rejects_unreadable_file_without_crashing(tmp_path, monkeypatch):
    # is_file() only checks the path resolves to a regular file; it does not
    # guarantee the file can actually be opened (deleted or made unreadable
    # between the check and open() -- e.g. a permission race). An OSError
    # from open() must be translated into AgentLoopError like every other
    # unresolvable reference, not left to escape and bypass the repair path.
    # The OSError is injected rather than produced with chmod(0o000), which
    # root ignores.
    target = tmp_path / "src.py"
    target.write_text("line1\nline2\n", encoding="utf-8")
    real_open = Path.open

    def failing_open(self, *args, **kwargs):
        if self == target.resolve():
            raise PermissionError(13, "Permission denied", str(self))
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)
    with pytest.raises(AgentLoopError, match="could not be read"):
        validate_checkout_inspected_evidence(
            [_checkout_claim("src.py:1")], assigned_workdir=tmp_path
        )


def test_checkout_inspected_evidence_rejects_line_zero(tmp_path):
    (tmp_path / "src.py").write_text("line1\n", encoding="utf-8")

    with pytest.raises(AgentLoopError, match="outside the file's range"):
        validate_checkout_inspected_evidence(
            [_checkout_claim("src.py:0")], assigned_workdir=tmp_path
        )


def test_checkout_inspected_evidence_rejects_absolute_path(tmp_path):
    with pytest.raises(AgentLoopError, match="absolute path"):
        validate_checkout_inspected_evidence(
            [_checkout_claim("/etc/passwd:1")], assigned_workdir=tmp_path
        )


def test_checkout_inspected_evidence_rejects_parent_traversal(tmp_path):
    outside = tmp_path.parent / "outside.py"
    outside.write_text("secret\n", encoding="utf-8")
    assigned = tmp_path / "repo"
    assigned.mkdir()

    with pytest.raises(AgentLoopError, match="traversal"):
        validate_checkout_inspected_evidence(
            [_checkout_claim("../outside.py:1")], assigned_workdir=assigned
        )


def test_checkout_inspected_evidence_rejects_symlink_escape(tmp_path):
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    target = outside_dir / "secret.py"
    target.write_text("secret line\n", encoding="utf-8")
    assigned = tmp_path / "repo"
    assigned.mkdir()
    link = assigned / "escape.py"
    link.symlink_to(target)

    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_checkout_inspected_evidence(
            [_checkout_claim("escape.py:1")], assigned_workdir=assigned
        )


def test_checkout_inspected_evidence_leaves_external_source_claim_alone(tmp_path):
    validate_checkout_inspected_evidence(
        [_checkout_claim("https://example.com/spec:1", verification_basis="external-source-inspected")],
        assigned_workdir=tmp_path,
    )


def test_checkout_inspected_evidence_leaves_missing_status_claim_alone(tmp_path):
    claim = DiscussEvidenceClaim(fact="fact", status="missing", source=None, verification_basis=None)

    validate_checkout_inspected_evidence([claim], assigned_workdir=tmp_path)


# --- issue #892: launcher-spelling recognition for report-side validation ----

_MEMORY_DIR_892 = "/home/wwind123/.cache/coding-review-agent-loop/repos/wwind123-coding-review-agent-loop/memory"


def test_emitted_absolute_invocation_guidance_command_is_accepted(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    validate_test_commands_within_workdir(
        [
            "/home/wwind123/.local/bin/agent-loop run-tests --timeout-seconds 360 "
            f"--memory-dir {_MEMORY_DIR_892} -- python3 -m pytest tests/ -q -p no:cacheprovider"
        ],
        assigned_workdir=checkout,
    )


def test_bare_launcher_wrapper_memory_dir_is_not_a_test_location(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    validate_test_commands_within_workdir(
        [
            f"agent-loop run-tests --timeout-seconds 900 --memory-dir {_MEMORY_DIR_892} "
            "-- python3 -m pytest tests/test_followups.py tests/test_protocol_markers.py"
        ],
        assigned_workdir=checkout,
    )


@pytest.mark.parametrize("memory_option", [
    f"--memory-dir {_MEMORY_DIR_892}",
    f"--memory-dir={_MEMORY_DIR_892}",
])
def test_bare_interpreter_module_launcher_is_accepted(tmp_path, memory_option):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    validate_test_commands_within_workdir(
        [
            "python3 -m coding_review_agent_loop.cli run-tests "
            f"{memory_option} -- python3 -m pytest tests/"
        ],
        assigned_workdir=checkout,
    )


def test_bare_launcher_prefix_wrapped_clause_is_accepted(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    validate_test_commands_within_workdir(
        [
            f"pwd && timeout 1800 agent-loop run-tests --memory-dir {_MEMORY_DIR_892} "
            "-- python3 -m pytest tests/"
        ],
        assigned_workdir=checkout,
    )


def test_bare_launcher_inner_selection_is_still_checked(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    outside_target = tmp_path / "outside" / "test_thing.py"
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir(
            [
                f"agent-loop run-tests --memory-dir {_MEMORY_DIR_892} "
                f"-- python3 -m pytest {outside_target}"
            ],
            assigned_workdir=checkout,
        )


def test_memory_dir_repeated_as_inner_test_path_is_still_rejected(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir(
            [
                f"agent-loop run-tests --memory-dir {_MEMORY_DIR_892} "
                f"-- python3 -m pytest {_MEMORY_DIR_892}"
            ],
            assigned_workdir=checkout,
        )


@pytest.mark.parametrize("launcher", ["../agent-loop", "./agent-loop", "bin/agent-loop"])
def test_relative_path_launcher_spellings_gain_no_exemption(tmp_path, launcher):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir(
            [
                f"{launcher} run-tests --memory-dir {_MEMORY_DIR_892} "
                "-- python3 -m pytest tests/"
            ],
            assigned_workdir=checkout,
        )


@pytest.mark.parametrize("origin", ["structured", "response"])
@pytest.mark.parametrize("options", [
    f"--memory-dir {_MEMORY_DIR_892}",
    f"--unknown 1 --memory-dir {_MEMORY_DIR_892} --",
    f"--memory-dir {_MEMORY_DIR_892} --memory-dir {_MEMORY_DIR_892} --",
])
def test_malformed_bare_launcher_options_get_no_exemption(tmp_path, origin, options):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir(
            [f"agent-loop run-tests {options} python3 -m pytest tests/test_api.py"],
            assigned_workdir=checkout,
            origin=origin,
        )


def test_managed_run_tests_with_worker_flags_keeps_wrapper_contract(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    wrapper = [
        "/home/user/.local/bin/agent-loop", "run-tests",
        "--test-workers", "2", "--test-worker-memory=2G", "--test-worker-enforcement", "refuse",
        "--memory-dir=/outside/cache", "--timeout-seconds", "720", "--",
        sys.executable, "-m", "pytest", "tests/test_protocol.py", "-n", "2",
    ]
    validate_test_commands_within_workdir([shlex.join(wrapper)], assigned_workdir=checkout)
    outside = [*wrapper[:-4], str(tmp_path / "outside.py")]
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir([shlex.join(outside)], assigned_workdir=checkout)


# Issue #991: a reported run outside the assigned checkout (for example a
# baseline on a clean copy of the base branch) is context, not evidence.


@pytest.mark.parametrize("command", [
    "git grep -nE '/codex([^[:alnum:]_-]|$)'",
    "git grep -e '/codex([^[:alnum:]_-]|$)' -- tests/",
    "git grep --regexp='/codex([^[:alnum:]_-]|$)' -- tests/",
    "grep -E '/codex([^[:alnum:]_-]|$)' tests/test_workdir_guard.py",
    "grep -e '/codex([^[:alnum:]_-]|$)' -e '/tmp/also-a-pattern' tests/",
    "grep -e '/codex' -- tests/test_workdir_guard.py",
    "grep -- '/codex' tests/test_workdir_guard.py",
    "grep -m 1 '/codex' tests/",
    "grep --max-count 1 '/codex' tests/",
    "git grep -m 1 '/codex' -- tests/",
    "grep -A 2 '/codex' tests/",
    "grep --include '*.py' '/codex' tests/",
])
def test_grep_patterns_are_not_outside_checkout_paths(tmp_path, command):
    validate_test_commands_within_workdir([command], assigned_workdir=tmp_path)
    partition = workdir_guard.partition_reported_tests_by_workdir(
        [command], assigned_workdir=tmp_path,
    )
    assert partition.in_checkout == (command,)
    assert partition.out_of_checkout == ()


@pytest.mark.parametrize("command", [
    "git grep -e '/codex' -- /outside/tests",
    "grep -e '/codex' -- /outside/tests",
    "grep -E '/codex' /outside/tests",
    "git -C /outside grep '/codex'",
    "grep -f /outside/patterns tests/",
    "grep -f tests/patterns /outside/tests",
    "grep -- -e /outside/file",
    "grep -m 1 '/codex' /outside/tests",
    "grep --max-count 1 '/codex' /outside/tests",
    "git grep -m 1 '/codex' -- /outside/tests",
    "grep -A 2 '/codex' /outside/tests",
])
def test_grep_file_operands_and_workdirs_still_reject_outside_paths(tmp_path, command):
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir([command], assigned_workdir=tmp_path)
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        workdir_guard.partition_reported_tests_by_workdir(
            [command], assigned_workdir=tmp_path,
        )


_BASELINE_991 = (
    "PYTHONPATH=/tmp/scratch-main-1176 timeout 900 /usr/bin/python3 -m pytest "
    "/tmp/scratch-main-1176/tests/ -q -n 4"
)


def test_partition_moves_out_of_checkout_baseline_to_context(tmp_path):
    partition = workdir_guard.partition_reported_tests_by_workdir(
        ["python3 -m pytest tests/test_api.py -q", _BASELINE_991],
        assigned_workdir=tmp_path,
    )

    assert partition.in_checkout == ("python3 -m pytest tests/test_api.py -q",)
    assert partition.out_of_checkout == (_BASELINE_991,)
    # The strict validator used for evidence citations still fails closed.
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir([_BASELINE_991], assigned_workdir=tmp_path)


def test_partition_moves_managed_wrapper_outside_target_to_context(tmp_path):
    command = (
        "/home/user/.local/bin/agent-loop run-tests --memory-dir /cache -- "
        "python3 -m pytest /tmp/scratch-main/tests/ -q"
    )
    partition = workdir_guard.partition_reported_tests_by_workdir(
        [command], assigned_workdir=tmp_path
    )

    assert partition.in_checkout == ()
    assert partition.out_of_checkout == (command,)


@pytest.mark.parametrize("command", [
    "python -m pytest tests/test_foo.py /tmp/scratch-main/tests/test_foo.py",
    "pytest -c /tmp/scratch-main/pytest.ini tests/test_foo.py",
    "pytest -c /tmp/scratch-main/pytest.ini",
    "(cd /tmp/scratch-main && pytest tests/)",
])
def test_partition_refuses_command_that_may_also_test_the_checkout(tmp_path, command):
    """Issue #991: only a run proven to test only outside becomes context."""
    with pytest.raises(AgentLoopError, match="as separate commands") as exc_info:
        workdir_guard.partition_reported_tests_by_workdir(
            ["python3 -m pytest tests/test_api.py -q", command],
            assigned_workdir=tmp_path,
        )
    assert "/tmp/scratch-main" in str(exc_info.value)


@pytest.mark.parametrize("command", [
    "cd /tmp/scratch-main && pytest tests/",
    "bash -c 'cd /tmp/scratch-main && pytest'",
    "python -m pytest -q -- /tmp/scratch-main/tests/test_foo.py",
])
def test_partition_keeps_pure_outside_runs_as_context(tmp_path, command):
    partition = workdir_guard.partition_reported_tests_by_workdir(
        [command], assigned_workdir=tmp_path
    )

    assert partition.in_checkout == ()
    assert partition.out_of_checkout == (command,)


@pytest.mark.parametrize("command", [
    "cd /tmp/scratch-main && pytest tests/ https://live.example",
    "pytest /tmp/scratch-main/tests/ --base-url https://live.example",
    r"pytest C:\outside\tests",
])
def test_partition_still_rejects_non_path_violations(tmp_path, command):
    with pytest.raises(AgentLoopError):
        workdir_guard.partition_reported_tests_by_workdir(
            [command], assigned_workdir=tmp_path
        )


@pytest.mark.parametrize("tests_run", [None, ()])
def test_partition_preserves_empty_reports(tmp_path, tests_run):
    partition = workdir_guard.partition_reported_tests_by_workdir(
        tests_run, assigned_workdir=tmp_path
    )

    assert partition.in_checkout == tests_run
    assert partition.out_of_checkout == ()


@pytest.mark.parametrize(("argv", "admissible"), [
    (("python3", "-m", "pytest", "tests/test_api.py", "-q"), True),
    (("/usr/bin/python3", "-m", "pytest", "tests/"), True),
    (("python3", "-m", "pytest", "/tmp/scratch-main-991/tests/"), False),
    (("pytest", "--rootdir=/tmp/scratch-main-991"), False),
    (("pytest", "tests/", "https://live.example"), False),
    ((), False),
])
def test_command_is_admissible_evidence(tmp_path, argv, admissible):
    assert workdir_guard.command_is_admissible_evidence(
        argv, assigned_workdir=tmp_path
    ) is admissible


@pytest.mark.parametrize(("command", "outside_only"), [
    ("python3 -m pytest /tmp/scratch-main-991/tests/ -q", True),
    ("python3 -m pytest -q /tmp/scratch-main-991/tests/", True),
    ("bash -c 'cd /tmp/scratch-main-991 && pytest tests/'", True),
    ("bash -c 'cd /tmp/scratch-main-991 && pytest'", True),
    (
        "PYTHONPATH=/tmp/scratch-main-991 timeout 900 /usr/bin/python3 -m pytest "
        "/tmp/scratch-main-991/tests/ -q -n 4 -p no:cacheprovider",
        True,
    ),
    ("make -C /tmp/scratch-main-991 test", True),
    # --rootdir selects configuration; operands still resolve in the checkout.
    ("pytest --rootdir=/tmp/scratch-main-991 tests/", False),
    ("pytest --rootdir /tmp/scratch-main-991 tests/test_foo.py", False),
    # Bare directories, node IDs and the implicit cwd are in-checkout targets.
    ("python3 -m pytest tests /tmp/scratch-main-991/tests", False),
    ("python3 -m pytest test_a.py::t /tmp/scratch-main-991/tests", False),
    ("python3 -m pytest -q --junit-xml /tmp/scratch-main-991/r.xml", False),
    ("python3 -m pytest -q --html /tmp/scratch-main-991/r.html", False),
    ("python3 -m pytest -q --unknown-report /tmp/scratch-main-991/r.html", False),
    # Mixed runs and outside option values still test the checkout (#991).
    ("python3 -m pytest tests/test_foo.py /tmp/scratch-main-991/tests/test_foo.py", False),
    ("python3 -m pytest -c /tmp/scratch-main-991/pytest.ini tests/", False),
    ("pytest -c /tmp/scratch-main-991/pytest.ini", False),
    ("bash -c 'cd /tmp/scratch-main-991 && pytest; cd {checkout} && pytest tests/'", False),
    ("python3 -m pytest tests/ -q", False),
    ("pytest tests/ https://live.example", False),
    # Everything after the -- terminator is an operand, never an option value.
    ("python3 -m pytest -q -- {checkout}/tests/x.py /tmp/scratch-main-991/tests/x.py", False),
    ("python3 -m pytest -q -- tests/x.py /tmp/scratch-main-991/tests/x.py", False),
    ("python3 -m pytest -q -- /tmp/scratch-main-991/tests/x.py", True),
    # An inside path after an unknown option may be an operand.
    ("python3 -m pytest --weird {checkout}/tests/x.py /tmp/scratch-main-991/tests", False),
    # The directory is unknown once a move's scope may have ended.
    ("(cd /tmp/scratch-main-991 && pytest tests/); pytest tests/", False),
    ("(cd /tmp/scratch-main-991 && pytest tests/)", False),
    ("bash -c 'cd /tmp/scratch-main-991 && pytest tests/'; pytest tests/", False),
    ("pushd /tmp/scratch-main-991 && pytest /tmp/scratch-main-991/tests; popd; pytest tests/", False),
    ("cd /tmp/scratch-main-991 && pytest; cd - && pytest tests/", False),
    ("cd /tmp/scratch-main-991 && pytest; cd .. && pytest tests/", False),
    ("cd /tmp/scratch-main-991 && pytest; cd && pytest tests/", False),
    ("cd /tmp/scratch-main-991 && pytest $(echo tests)", False),
    ("cd /tmp/scratch-main-991 && pytest tests/", True),
])
def test_command_targets_outside_workdir_only_for_pure_outside_runs(
    tmp_path, command, outside_only
):
    command = command.format(checkout=tmp_path)
    assert workdir_guard.command_targets_outside_workdir(
        command, assigned_workdir=tmp_path
    ) is outside_only
    if not outside_only and "/tmp/scratch-main-991" in command:
        # Runs naming any outside path remain unselectable as evidence.
        assert not workdir_guard.command_is_admissible_evidence(
            command, assigned_workdir=tmp_path
        )


@pytest.mark.parametrize('flag', ['--python-report', '--npm-report', '--input', '--baseline', '--sarif'])
@pytest.mark.parametrize('equals', [False, True])
@pytest.mark.parametrize('wrapper', ['{}', 'agent-loop run-tests -- {}', 'bash -c {}'])
def test_scratch_option_display_only(tmp_path, monkeypatch, flag, equals, wrapper):
    root = tmp_path / 'coding-review-agent-loop'
    monkeypatch.setattr(workdir_guard, 'scratch_root', lambda: root)
    report = root / 'scratch/1837/report.json'
    option = f'{flag}={report}' if equals else f'{flag} {report}'
    command = f'python scripts/dependency_audit.py evaluate --policy .github/dependency-audit-policy.json {option}'
    if wrapper == 'bash -c {}':
        command = wrapper.format(shlex.quote(command))
    else:
        command = wrapper.format(command)
    checkout = tmp_path / 'checkout'
    partition = workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=checkout)
    assert partition.in_checkout == (command,)
    assert partition.out_of_checkout == ()
    assert workdir_guard.command_is_admissible_evidence(command, assigned_workdir=checkout) is equals
    assert not workdir_guard.command_targets_outside_workdir(command, assigned_workdir=checkout)
    if equals:
        validate_test_commands_within_workdir([command], assigned_workdir=checkout)
    else:
        with pytest.raises(AgentLoopError):
            validate_test_commands_within_workdir([command], assigned_workdir=checkout)


@pytest.mark.parametrize("flag,refused", [
    ("--junitxml", False), ("--junit-xml", False), ("--basetemp", False),
    ("--log-file", False), ("--html", False), ("--custom-report", False),
    ("-c", True), ("--config", True), ("--config-file", True),
    ("--confcutdir", True), ("--ignore", True), ("--ignore-glob", True),
    ("--cov-config", True), ("--rootdir", True),
])
@pytest.mark.parametrize("wrapper", ["{}", "agent-loop run-tests -- {}", "bash -c {}"])
def test_equals_option_path_contracts(tmp_path, flag, refused, wrapper):
    """#1738/item-1: generic values must not become execution inputs."""
    command = f"python -m pytest tests/test_api.py {flag}=/outside/report.xml"
    command = wrapper.format(shlex.quote(command) if wrapper == "bash -c {}" else command)
    checkout = tmp_path / "checkout"
    validators = [
        lambda: workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=checkout),
        lambda: validate_test_commands_within_workdir([command], assigned_workdir=checkout),
        lambda: workdir_guard.validate_response_tests_within_workdir(
            f"Tests: {command}", assigned_workdir=checkout),
        lambda: workdir_guard.validate_test_observation_citations_within_workdir(
            [SimpleNamespace(command=command)], assigned_workdir=checkout),
    ]
    for validate in validators:
        if refused:
            with pytest.raises(AgentLoopError):
                validate()
        else:
            result = validate()
            if isinstance(result, workdir_guard.ReportedTestsPartition):
                assert result.in_checkout == (command,)
                assert result.out_of_checkout == ()
    assert workdir_guard.command_is_admissible_evidence(command, assigned_workdir=checkout) is not refused
    assert not workdir_guard.command_targets_outside_workdir(command, assigned_workdir=checkout)


@pytest.mark.parametrize('operand', [
    '{p}', '--input {p} {p}', '--input {p} -- {p}', '-- --input {p}',
    '-c {p}', '--config={p}', '--ignore {p}',
    '--input {root}/repos/report.json', '--input {root}/runs/report.json',
    '--input {root}/scratch/../repos/report.json', '--input /arbitrary/report.json',
    '--input {p} https://live.example/test',
])
def test_scratch_option_execution_boundaries(tmp_path, monkeypatch, operand):
    root = tmp_path / 'coding-review-agent-loop'
    monkeypatch.setattr(workdir_guard, 'scratch_root', lambda: root)
    command = 'python -m pytest tests/test_api.py ' + operand.format(p=root / 'scratch/report.json', root=root)
    with pytest.raises(AgentLoopError):
        workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=tmp_path / 'checkout')


@pytest.mark.parametrize('redirect_root', [False, True])
def test_scratch_symlink_escapes(tmp_path, monkeypatch, redirect_root):
    root = tmp_path / 'coding-review-agent-loop'
    root.mkdir()
    store = root / 'repos'
    store.mkdir()
    scratch = root / 'scratch'
    if redirect_root:
        scratch.symlink_to(store, target_is_directory=True)
        report = scratch / 'report.json'
    else:
        scratch.mkdir()
        (scratch / 'escape').symlink_to(store, target_is_directory=True)
        report = scratch / 'escape/report.json'
    monkeypatch.setattr(workdir_guard, 'scratch_root', lambda: root)
    with pytest.raises(AgentLoopError):
        workdir_guard.partition_reported_tests_by_workdir(
            [f'python -m pytest tests/test_api.py --input {report}'],
            assigned_workdir=tmp_path / 'checkout',
        )


def test_scratch_display_honors_tmpdir(tmp_path, monkeypatch):
    import tempfile
    from coding_review_agent_loop.scratch import scratch_root
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    report = scratch_root() / 'scratch/1837/report.json'
    command = f'python scripts/dependency_audit.py evaluate --input={report}'
    assert workdir_guard.partition_reported_tests_by_workdir(
        [command], assigned_workdir=tmp_path / 'checkout',
    ).in_checkout == (command,)


def test_scratch_input_does_not_hide_outside_cwd_or_program(tmp_path, monkeypatch):
    root = tmp_path / 'coding-review-agent-loop'
    monkeypatch.setattr(workdir_guard, 'scratch_root', lambda: root)
    report = root / 'scratch/report.json'
    outside = f'python -m pytest --cwd={root}/scratch tests/test_api.py --input {report}'
    partition = workdir_guard.partition_reported_tests_by_workdir([outside], assigned_workdir=tmp_path / 'checkout')
    assert partition.out_of_checkout == (outside,)
    assert not partition.in_checkout
    with pytest.raises(AgentLoopError):
        workdir_guard.partition_reported_tests_by_workdir(
            [f'{root}/scratch/run-audit.py tests/test_api.py --input {report}'],
            assigned_workdir=tmp_path / 'checkout',
        )


@pytest.mark.parametrize("wrapper", ["{}", "agent-loop run-tests --timeout-seconds 180 --memory-dir /private/memory -- {}"])
@pytest.mark.parametrize("booleans", ["--test", "--unknown-boolean --another-boolean --test"])
def test_node_scratch_require_is_display_only(tmp_path, monkeypatch, wrapper, booleans):
    root = tmp_path / "coding-review-agent-loop"
    monkeypatch.setattr(workdir_guard, "scratch_root", lambda: root)
    command = wrapper.format(f"node {booleans} --require {root}/scratch/issue-1868-local-assets.cjs tests/test_history_delete_frontend.js")
    checkout = tmp_path / "checkout"
    partition = workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=checkout)
    assert partition.in_checkout == (command,) and not partition.out_of_checkout
    assert not workdir_guard.command_is_admissible_evidence(command, assigned_workdir=checkout)
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir([command], assigned_workdir=checkout)


@pytest.mark.parametrize("operand", [
    "--require /outside/shim.cjs", "/outside/test.js", "-- /outside/test.js",
    "--config /outside/config.json",
])
@pytest.mark.parametrize("wrapper", ["{}", "agent-loop run-tests -- {}"])
def test_unknown_boolean_keeps_outside_inputs_guarded(tmp_path, wrapper, operand):
    command = wrapper.format(f"node --unknown --test {operand} tests/test_a.js")
    with pytest.raises(AgentLoopError):
        workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=tmp_path / "checkout")


@pytest.mark.parametrize("wrapper", ["{}", "agent-loop run-tests -- {}"])
def test_unknown_boolean_outside_cwd_is_never_checkout_evidence(tmp_path, wrapper):
    command = wrapper.format("node --unknown --test --cwd /outside tests/test_a.js")
    checkout = tmp_path / "checkout"
    partition = workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=checkout)
    assert not partition.in_checkout
    assert partition.out_of_checkout == (command,)
    assert not workdir_guard.command_is_admissible_evidence(command, assigned_workdir=checkout)
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir([command], assigned_workdir=checkout)


@pytest.mark.parametrize("wrapper", ["{}", "env MODE=review timeout 30 {}", "agent-loop run-tests --timeout-seconds 60 -- {}"])
@pytest.mark.parametrize("option", ["--output /outside/artifacts", "--output='/outside/artifacts with spaces'", "--output-dir /outside/first --output-dir=/outside/second", "--output-file=/outside/results.xml", "--report /outside/report", "--report-file=/outside/report.xml"])
@pytest.mark.parametrize("npm", ["npm run capture", "npm run-script capture"])
def test_forwarded_output_guard_and_receipt_agree(tmp_path, wrapper, option, npm):
    command = wrapper.format(f"{npm} -- {option}")
    validate_test_commands_within_workdir([command], assigned_workdir=tmp_path)
    partition = workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=tmp_path)
    assert partition.in_checkout == (command,)
    assert not partition.out_of_checkout
    workdir_guard.validate_response_tests_within_workdir(f"Tests: `{command}`", assigned_workdir=tmp_path)
    workdir_guard.validate_test_observation_citations_within_workdir(
        [SimpleNamespace(command=command)], assigned_workdir=tmp_path)
    assert workdir_guard.is_package_manager_command(command)
    assert not workdir_guard.command_is_admissible_evidence(command, assigned_workdir=tmp_path)
    resolved = f"node --test tests/test_capture.js {option}"
    assert workdir_guard.command_is_admissible_evidence(
        command, assigned_workdir=tmp_path, executed_argv=shlex.split(resolved))
    assert not workdir_guard.command_targets_outside_workdir(command, assigned_workdir=tmp_path)


@pytest.mark.parametrize("operand", [
    "--config /outside/config.js", "--config=/outside/config.js", "--ignore /outside/ignore",
    "--ignore=/outside/ignore", "--cwd /outside", "--unknown /outside/input",
    "--unknown=/outside/input", "--setup=/outside/input.js", "--junitxml=/outside/results.xml",
    "--rootDir=/outside", "--require=/outside/shim.js",
    "-o /outside/input", "/outside/test.js", "-- /outside/test.js",
    "-- --output=/outside/positional", "; node --test tests/a.js --config /outside/config",
    "&& /outside/custom-runner tests/a.js",
])
@pytest.mark.parametrize("wrapper", ["{}", "env MODE=review timeout 30 {}", "agent-loop run-tests -- {}"])
@pytest.mark.parametrize("npm", ["npm run capture", "npm run-script capture"])
def test_forwarded_output_does_not_exempt_inputs(tmp_path, operand, wrapper, npm):
    command = wrapper.format(f"{npm} -- --output /outside/artifacts {operand}")
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir([command], assigned_workdir=tmp_path)
    if operand == "--cwd /outside":
        partition = workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=tmp_path)
        assert partition.out_of_checkout == (command,)
    else:
        with pytest.raises(AgentLoopError):
            workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=tmp_path)
    with pytest.raises(AgentLoopError):
        workdir_guard.validate_response_tests_within_workdir(f"Tests: `{command}`", assigned_workdir=tmp_path)
    with pytest.raises(AgentLoopError):
        workdir_guard.validate_test_observation_citations_within_workdir(
            [SimpleNamespace(command=command)], assigned_workdir=tmp_path)
    assert not workdir_guard.command_is_admissible_evidence(
        command, assigned_workdir=tmp_path, executed_argv=["node", "--test", "tests/a.js"])
    assert workdir_guard.command_targets_outside_workdir(
        command, assigned_workdir=tmp_path) == (operand == "--cwd /outside")


@pytest.mark.parametrize("command", [
    "pytest tests/test_a.py -o /outside/config",
    "grep -o pattern /outside/input",
    "pnpm run capture -- --output /outside/artifacts",
    "yarn run capture -- --output /outside/artifacts",
    "node --test tests/a.js -- --output /outside/positional",
    "npm run capture -- --output ; node --test tests/a.js /outside/input",
])
def test_output_ambiguities_remain_strict(tmp_path, command):
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir([command], assigned_workdir=tmp_path)


@pytest.mark.parametrize("launcher", ['"$AGENT_LOOP_EXECUTABLE"', '"${AGENT_LOOP_EXECUTABLE}"'])
def test_exported_launcher_reports_validate_inner_targets(tmp_path, launcher):
    prefix = launcher + " run-tests --memory-dir /outside/cache -- python3 -m pytest "
    validate_test_commands_within_workdir([prefix + "tests/test_example.py"], assigned_workdir=tmp_path)
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir([prefix + "/outside/foreign/test_example.py"], assigned_workdir=tmp_path)


# --- #2052: allowlisted read-only measurements of outside paths are context ---
#
# Scope amendment (2026-11-21): the rule is a narrow allowlist that never
# models the shell.  A wrong refusal is recovered by the single coder re-ask;
# a wrong acceptance must never happen.


@pytest.fixture
def measure_layout(tmp_path, monkeypatch):
    """An assigned checkout at <parent>/checkout and an unrelated outside directory."""
    monkeypatch.setattr(workdir_guard, "scratch_root", lambda: tmp_path / "no-scratch-root")
    parent = tmp_path / "parent"
    checkout = parent / "checkout"
    (checkout / "tests").mkdir(parents=True)
    outside = tmp_path / "outside" / "dir"
    outside.mkdir(parents=True)
    return SimpleNamespace(parent=parent, checkout=checkout, outside=outside)


def _measure_fmt(command, layout):
    return command.format(
        outside=layout.outside, parent=layout.parent, checkout=layout.checkout,
        wrap='"${{AGENT_LOOP_EXECUTABLE:-agent-loop}}" run-tests'.format(),
    )


@pytest.mark.parametrize("command", [
    "du -sk {outside}",
    "agent-loop run-tests -- du -sk {outside}",
    # The issue's exact hand-off.
    "{wrap} --timeout-seconds 30 -- du -sk {outside}",
    '"$AGENT_LOOP_EXECUTABLE" run-tests -- du -sk {outside}',
    "find {outside} -maxdepth 1 -type f",
    "find {outside} -mindepth 1 -type d -print",
    "ls -la {outside}",
    "wc -l {outside}/f",
    "stat {outside}",
    "sha256sum {outside}/f",
    "md5sum -b {outside}/f",
    "file -b {outside}/f",
    "df -h {outside}",
    "du -sh --apparent-size -- {outside} {outside}/f",
])
def test_allowlisted_outside_measurement_is_context_2052(measure_layout, command):
    """Contrast: plain allowlisted measurements of outside paths become context."""
    command = _measure_fmt(command, measure_layout)
    partition = workdir_guard.partition_reported_tests_by_workdir(
        [command, "pytest tests"], assigned_workdir=measure_layout.checkout,
    )
    assert partition.in_checkout == ("pytest tests",)
    assert partition.out_of_checkout == (command,)
    assert workdir_guard.command_targets_outside_workdir(
        command, assigned_workdir=measure_layout.checkout
    )
    # Context is never evidence.
    assert not workdir_guard.command_is_admissible_evidence(
        command, assigned_workdir=measure_layout.checkout
    )


@pytest.mark.parametrize("command", [
    # Each disqualifying token class.
    pytest.param("du -sk {outside}/$NAME", id="dollar"),
    pytest.param("du -sk {outside}/`pwd`", id="backtick"),
    pytest.param("du -sk {outside} ~/x", id="tilde"),
    pytest.param("du -sk '{outside}'", id="single-quote"),
    pytest.param('du -sk "{outside}"', id="double-quote"),
    pytest.param("du -sk {outside}/*", id="glob-star"),
    pytest.param("du -sk {outside}/?", id="glob-question"),
    pytest.param("du -sk {outside}/[ab]", id="glob-bracket"),
    pytest.param("du -sk {outside}/{{a,b}}", id="brace"),
    pytest.param("du --max-depth=1 {outside}", id="equals"),
    pytest.param("sha256sum {outside}/file::part", id="double-colon"),
    pytest.param("du -sk {outside}/a\\ b", id="backslash"),
    pytest.param("du -sk {outside}; true", id="semicolon"),
    pytest.param("du -sk {outside} & true", id="ampersand"),
    pytest.param("du -sk {outside} | sort", id="pipe"),
    pytest.param("du -sk {outside} < /dev/null", id="redirect-in"),
    pytest.param("du -sk {outside} > /dev/null", id="redirect-out"),
    pytest.param("(du -sk {outside})", id="subshell"),
    pytest.param("du -sk {outside}\npytest tests", id="newline"),
    # A preceding cd, -C, assignment, wrapper or path-named program.
    pytest.param("cd {checkout} && du -sk {outside}", id="cd"),
    pytest.param("env -C {outside} du -sk {outside}", id="dash-C"),
    pytest.param("LC_ALL=C du -sk {outside}", id="assignment"),
    pytest.param("nice du -sk {outside}", id="wrapper"),
    pytest.param("/usr/bin/du -sk {outside}", id="path-program"),
    pytest.param("cat {outside}/f", id="unlisted-program"),
    # Value-taking or unlisted options.
    pytest.param("du --exclude x -sk {outside}", id="long-value-option"),
    pytest.param("ls -I x {outside}", id="short-value-option"),
    pytest.param("du -d 1 {outside}", id="separate-value"),
    pytest.param("du --files0-from {outside}/list", id="indirect-input"),
    pytest.param("du -X {outside}/ex {outside}", id="exclude-from"),
    pytest.param("sha256sum -c {outside}/sums", id="checksum-check"),
    pytest.param("du -sk - {outside}", id="stdin"),
    pytest.param("find {outside} -name x", id="find-name"),
    pytest.param("find {outside} -newer {outside}/ref", id="find-newer"),
    pytest.param("find {outside} -exec true", id="find-exec"),
    pytest.param("find {outside} -delete", id="find-delete"),
    pytest.param("find {outside} -maxdepth x", id="find-nonnumeric"),
    pytest.param("find {outside} -type q", id="find-bad-type"),
    pytest.param("find -L {outside}", id="find-leading-option"),
    # Operands that are not plain absolute outside paths.
    pytest.param("du -sk {outside} tests", id="mixed-relative"),
    pytest.param("du -sk {outside} {checkout}/tests", id="mixed-absolute"),
    pytest.param("du -sk {outside} ../sibling", id="relative-outside"),
    pytest.param("du -sk {outside} {parent}", id="checkout-ancestor"),
    pytest.param("du -sk {outside}/../dir", id="dot-dot"),
    # Malformed launcher prefixes.
    pytest.param("agent-loop run-tests du -sk {outside}", id="launcher-no-separator"),
    pytest.param("agent-loop run-tests --timeout-seconds x -- du -sk {outside}", id="launcher-bad-timeout"),
    pytest.param("/tmp/agent-loop run-tests -- du -sk {outside}", id="launcher-path"),
    # Forms the test-runner predicate alone would accept: the allowlist is
    # mandatory for any entry naming a measurement program.
    pytest.param("find {outside} -name x=$PATTERN", id="find-assignment-value"),
    pytest.param("du --exclude x=$EXCLUDES -sk {outside}", id="long-assignment-value"),
    pytest.param("ls -I x=$EXCLUDES {outside}", id="short-assignment-value"),
    pytest.param("du -s '{outside}'", id="quoted-outside"),
    pytest.param("cd {outside} && du -sk .", id="cd-outside"),
    pytest.param("bash -c 'du -sk {outside}'", id="shell-c"),
    pytest.param("ls tests && pytest {outside}/t.py", id="measurement-clause"),
    # Unresolved-only operands record no path, yet are refused (item-21).
    pytest.param('du -sk "$DIR"', id="unresolved-variable"),
    pytest.param("du -sk `pwd`", id="unresolved-substitution"),
    pytest.param('{wrap} -- du -sk "$DIR"', id="wrapped-unresolved"),
    pytest.param("du -sk '{outside}", id="malformed-quote"),
    pytest.param("{wrap} -- du -sk '{outside}", id="wrapped-malformed-quote"),
    # Launcher spellings are exempt only in the leading launcher position.
    pytest.param('du -sk "$AGENT_LOOP_EXECUTABLE"', id="launcher-variable-operand"),
    pytest.param('du -sk "${{AGENT_LOOP_EXECUTABLE:-agent-loop}}"', id="launcher-default-operand"),
    pytest.param('{wrap} -- du -sk "$AGENT_LOOP_EXECUTABLE"', id="wrapped-launcher-operand"),
    # Relative-only and glob-only operands record no absolute path (item-22).
    pytest.param("du -sk ../scratch", id="relative-only-outside"),
    pytest.param("du -sk *", id="glob-only"),
    pytest.param("pytest tests && du -sk", id="measurement-beside-runner"),
])
def test_disqualified_measurement_is_never_allowlisted_2052(measure_layout, command):
    """Each disqualifying token class is refused through both public entry points.

    The display partition raises the refusal the acquisition re-asks on (see
    test_semantic_evidence_repair_routing.py), and the journal relabel keeps
    the run authoritative.  The allowlist predicate rejects it as well, so no
    class can pass by relying on the test-runner classifier.
    """
    command = _measure_fmt(command, measure_layout)
    assert not workdir_guard._is_outside_measurement(
        command, assigned=measure_layout.checkout
    )
    with pytest.raises(workdir_guard.ReportWorkdirRefusal):
        workdir_guard.partition_reported_tests_by_workdir(
            [command], assigned_workdir=measure_layout.checkout,
        )
    assert not workdir_guard.command_targets_outside_workdir(
        command, assigned_workdir=measure_layout.checkout
    )


@pytest.mark.parametrize("command", [
    "du -sk {outside}/$NAME",
    "du -sk '{outside}'",
    "du -sk {outside}/*",
    "du --max-depth=1 {outside}",
    "du -sk {outside}; true",
    "cd {checkout} && du -sk {outside}",
    "nice du -sk {outside}",
    "du --exclude x -sk {outside}",
    "find {outside} -name x",
    "find {outside} -exec true",
    "du -sk {outside} tests",
    "du -sk {outside} {checkout}/tests",
    "du -sk {outside} ../sibling",
    "pytest tests {outside}/test_a.py",
    "pytest -c {outside}/pytest.ini tests",
    "pytest tests && du -sk {outside}",
])
def test_ambiguous_outside_entry_is_refused_2052(measure_layout, command):
    """An entry naming an outside path that is not provably outside-only is refused."""
    command = _measure_fmt(command, measure_layout)
    with pytest.raises(
        workdir_guard.ReportWorkdirRefusal, match="may also test the checkout itself"
    ) as refusal:
        workdir_guard.partition_reported_tests_by_workdir(
            [command], assigned_workdir=measure_layout.checkout,
        )
    assert "measurement of an outside directory is context only as its own entry" in str(
        refusal.value
    )
    assert not workdir_guard.command_targets_outside_workdir(
        command, assigned_workdir=measure_layout.checkout
    )


@pytest.mark.parametrize("command", [
    "du -sk", "du -sk tests", "ls tests", "{wrap} -- du -sk tests",
    "du -sk {checkout}/tests", "find tests -maxdepth 1 -type f",
    # Real test runners keep main's handling, expansions included.
    'pytest -k "$EXPR" tests',
])
def test_in_checkout_measurement_is_kept_2052(measure_layout, command):
    """An in-checkout measurement keeps main's in-checkout handling."""
    command = _measure_fmt(command, measure_layout)
    partition = workdir_guard.partition_reported_tests_by_workdir(
        [command], assigned_workdir=measure_layout.checkout,
    )
    assert partition.in_checkout == (command,)
    assert partition.out_of_checkout == ()


def test_measurement_operand_symlinked_into_checkout_is_not_allowlisted_2052(measure_layout):
    """Refusing is always safe: an outside link that resolves inside is not allowlisted."""
    link = measure_layout.outside / "link"
    link.symlink_to(measure_layout.checkout / "tests")
    assert not workdir_guard._is_outside_measurement(
        f"du -sk {link}", assigned=measure_layout.checkout
    )


def test_measurement_allowlist_accepts_argv_sequences_2052(measure_layout):
    """The journal relabel may pass an argv list; it is judged by the same rule."""
    argv = ["du", "-sk", str(measure_layout.outside)]
    assert workdir_guard.command_targets_outside_workdir(
        argv, assigned_workdir=measure_layout.checkout
    )
    assert not workdir_guard.command_targets_outside_workdir(
        ["du", "-sk", str(measure_layout.outside), "tests"],
        assigned_workdir=measure_layout.checkout,
    )


# ---------------------------------------------------------------------------
# Issue #2134: standard device paths are not outside-checkout paths.
# ---------------------------------------------------------------------------

_DEVICE_REDIRECTS = [
    "> /dev/null",
    "2>/dev/null",
    ">/dev/null 2>&1",
    "> /dev/null 2>&1",
    "< /dev/null",
    "> /dev/stdout",
    "2> /dev/stderr",
    ">/dev/stderr",
    ">'/dev/null'",
    '2>"/dev/null"',
]
_MANAGED_BASELINE = (
    "agent-loop run-tests --memory-dir /cache -- "
    "python3 -m pytest /tmp/scratch-main/tests/ -q"
)


def _partition_2134(command, workdir):
    return workdir_guard.partition_reported_tests_by_workdir(
        [command], assigned_workdir=workdir
    )


@pytest.mark.parametrize("redirect", _DEVICE_REDIRECTS)
def test_device_redirect_on_in_checkout_test_is_kept(tmp_path, redirect):
    command = f"python -m pytest tests/ {redirect}"

    partition = _partition_2134(command, tmp_path)

    assert partition.in_checkout == (command,)
    assert partition.out_of_checkout == ()
    validate_test_commands_within_workdir([command], assigned_workdir=tmp_path)


@pytest.mark.parametrize("command", [
    "sh -c 'pytest tests > /dev/null'",
    "pytest tests /dev/null",
    'unset X; "${AGENT_LOOP_EXECUTABLE:-agent-loop}" run-tests --timeout-seconds 120 '
    "-- .venv/bin/python -m pytest tests/test_x.py > /dev/null",
    '"${AGENT_LOOP_EXECUTABLE:-agent-loop}" run-tests --timeout-seconds 120 '
    "-- .venv/bin/python -m pytest tests/test_x.py >/dev/null 2>&1",
    "agent-loop run-tests -- python3 -m pytest tests >'/dev/null'",
])
def test_device_redirect_shell_and_managed_forms_are_kept(tmp_path, command):
    partition = _partition_2134(command, tmp_path)

    assert partition.in_checkout == (command,)
    validate_test_commands_within_workdir([command], assigned_workdir=tmp_path)


@pytest.mark.parametrize("baseline", [
    "python -m pytest /tmp/scratch-main/tests",
    "python -m pytest -- /tmp/scratch-main/tests",
    _MANAGED_BASELINE,
    "pwd; " + _MANAGED_BASELINE,
])
@pytest.mark.parametrize("redirect", _DEVICE_REDIRECTS)
def test_device_redirect_on_outside_baseline_matches_baseline(tmp_path, baseline, redirect):
    command = f"{baseline} {redirect}"

    expected = _partition_2134(baseline, tmp_path)
    partition = _partition_2134(command, tmp_path)

    assert expected.out_of_checkout == (baseline,)
    assert partition.in_checkout == expected.in_checkout == ()
    assert partition.out_of_checkout == (command,)
    assert workdir_guard.command_targets_outside_workdir(
        command, assigned_workdir=tmp_path
    ) is workdir_guard.command_targets_outside_workdir(
        baseline, assigned_workdir=tmp_path
    ) is True


def test_device_redirect_with_inside_and_outside_targets_names_only_real_path(tmp_path):
    command = "python -m pytest tests/ /tmp/x 2>/dev/null"

    with pytest.raises(AgentLoopError, match="as separate commands") as exc_info:
        _partition_2134(command, tmp_path)

    message = str(exc_info.value)
    assert "('/tmp/x')" in message
    assert "/dev/null'" not in message.split("in command")[0]


@pytest.mark.parametrize("command", [
    "pytest tests > /dev/sda",
    "pytest tests /dev/sda",
    "pytest tests 2> /dev/tty",
    "pytest tests /dev/tty",
    "pytest tests > /dev/../dev/null",
    "/dev/null tests",
])
def test_other_device_paths_and_program_role_stay_refused(tmp_path, command):
    with pytest.raises(AgentLoopError):
        _partition_2134(command, tmp_path)
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir([command], assigned_workdir=tmp_path)


@pytest.mark.parametrize("command", [
    "make -C /dev/null test",
    "pytest --directory /dev/null",
    "pytest --directory=/dev/null",
])
def test_device_working_directory_keeps_outside_handling(tmp_path, command):
    # The working-directory role is still logged: the strict validator refuses
    # it and the display partition never keeps it as in-checkout evidence.
    with pytest.raises(AgentLoopError, match="/dev/null"):
        validate_test_commands_within_workdir([command], assigned_workdir=tmp_path)
    assert _partition_2134(command, tmp_path).in_checkout == ()


@pytest.mark.parametrize("command", [
    "pytest --config=/dev/null",
    "pytest tests --config=/dev/null",
    "pytest --config /dev/null",
])
def test_device_argument_role_equals_form_is_kept(tmp_path, command):
    # The argument role treats the standard device path like the positional
    # `pytest tests /dev/null` case, unlike the working-directory role
    # (`--directory=`, `-C`), which keeps outside handling.
    partition = _partition_2134(command, tmp_path)

    assert partition.in_checkout == (command,)
    assert partition.out_of_checkout == ()
    validate_test_commands_within_workdir([command], assigned_workdir=tmp_path)


@pytest.mark.parametrize("command", [
    "du -sk /tmp/scratch-main > /dev/null",
    "du -sk /tmp/scratch-main < /dev/null",
])
def test_measurement_with_device_redirect_stays_refused(tmp_path, command):
    with pytest.raises(AgentLoopError, match="as separate commands"):
        _partition_2134(command, tmp_path)


@pytest.mark.parametrize(("text", "expected"), [
    ("pytest tests 2>&1", [["pytest", "tests", "2>&1"]]),
    ("pytest tests >&2", [["pytest", "tests", ">&2"]]),
    ("pytest tests 2>&-", [["pytest", "tests", "2>&-"]]),
    ("a & b", [["a"], ["b"]]),
    ("a && b", [["a"], ["b"]]),
    ("pytest tests 2>& rm x", [["pytest", "tests", "2>"], ["rm", "x"]]),
    ("pytest tests 2>&rm x", [["pytest", "tests", "2>"], ["rm", "x"]]),
    ("cmd 2> & 1", [["cmd", "2>"], ["1"]]),
    ("cmd '2>'&1", [["cmd", "2>"], ["1"]]),
    ("pytest /tmp/base '2>' & 1", [["pytest", "/tmp/base", "2>"], ["1"]]),
])
def test_fd_duplication_joining_is_narrow(text, expected):
    clauses = workdir_guard._clauses_for_entry(text, "structured")

    assert [clause.tokens for clause in clauses] == expected


@pytest.mark.parametrize("command", [
    "pytest /tmp/base '>/dev/null'",
    'pytest /tmp/base ">" /dev/null',
    "pytest /tmp/base \\>/dev/null",
    "pytest /tmp/base '2>' & 1",
    _MANAGED_BASELINE + " '>/dev/null'",
])
def test_quoted_redirect_literals_keep_mixed_classification(tmp_path, command):
    # The literal is still an inside relative operand, so the run is mixed.
    with pytest.raises(AgentLoopError, match="as separate commands"):
        _partition_2134(command, tmp_path)
    assert not workdir_guard.command_targets_outside_workdir(
        command, assigned_workdir=tmp_path
    )


def test_argv_redirect_literal_is_not_redirect_syntax(tmp_path):
    argv = ["pytest", "/tmp/base", ">/dev/null"]

    assert not workdir_guard.command_targets_outside_workdir(argv, assigned_workdir=tmp_path)
    assert workdir_guard.command_targets_outside_workdir(
        ["pytest", "/tmp/base"], assigned_workdir=tmp_path
    )


@pytest.mark.parametrize("redirect", ["'/dev/null'", '"/dev/null"'])
def test_glued_quoted_device_target_is_a_redirect(tmp_path, redirect):
    inside = f"pytest tests >{redirect}"
    outside = f"pytest /tmp/base 2>{redirect}"

    assert _partition_2134(inside, tmp_path).in_checkout == (inside,)
    validate_test_commands_within_workdir([inside], assigned_workdir=tmp_path)
    assert _partition_2134(outside, tmp_path).out_of_checkout == (outside,)


def test_managed_inner_kinds_align_with_whole_word_fd_dup():
    command = _MANAGED_BASELINE + " >/dev/null 2>&1"
    inner = shlex.split(command)[5:]

    kinds = workdir_guard._managed_inner_redirect_kinds(command, inner)

    assert inner[-2:] == [">/dev/null", "2>&1"]
    assert kinds is not None and kinds[-2:] == ["glued-device", "fd-dup"]
    assert workdir_guard._managed_inner_redirect_kinds(command, ["other", "argv"]) is None
    assert workdir_guard._join_preserving_redirects(["a", ">"], None) == "a '>'"


@pytest.mark.parametrize("text", [
    "pytest tests > /dev/null 2>&1",
    "pytest tests >'/dev/null' '>/dev/null' \">\" x",
    "pytest '' 'a b' 2>\"/dev/stderr\" <  /dev/stdin >&2",
])
def test_join_preserving_redirects_round_trips(text):
    tokens, kinds = workdir_guard._annotated_tokens(text)

    rejoined = workdir_guard._join_preserving_redirects(tokens, kinds)

    assert workdir_guard._annotated_tokens(rejoined) == (tokens, kinds)


def test_annotated_tokens_falls_back_on_unlexable_text():
    assert workdir_guard._annotated_tokens("pytest 'unterminated") is None


@pytest.mark.parametrize("text, expected", [
    ("git status", ["git", "status"]),
    ("a&&b", ["a", "&&", "b"]),
    ("x;y", ["x", ";", "y"]),
    ("a|b", ["a", "|", "b"]),
    ("echo 'one two' \"three four\"", ["echo", "one two", "three four"]),
    ("cmd > out.txt 2>&1", ["cmd", ">", "out.txt", "2>", "&", "1"]),
    ("echo # not a comment", ["echo", "#", "not", "a", "comment"]),
    ("echo 'oops", ["echo", "'oops"]),
])
def test_tokenize_delegates_to_strict_tokenize(text, expected):
    """One shlex configuration (#2137): results are unchanged, with the split fallback."""
    assert workdir_guard._tokenize(text) == expected
    strict = workdir_guard._strict_tokenize(text)
    if strict is None:
        assert workdir_guard._tokenize(text) == text.split()
    else:
        assert workdir_guard._tokenize(text) == strict


# ---------------------------------------------------------------------------
# #2236: run-tests --fixture wrappers validate the inner command as its own
# clause, under the unchanged confined scratch rules.
# ---------------------------------------------------------------------------

_LAUNCHERS_2236 = ['"${AGENT_LOOP_EXECUTABLE:-agent-loop}"', "agent-loop"]


def _fixture_2511_command(launcher, value):
    return (
        f"{launcher} run-tests --timeout-seconds 240 "
        "--fixture tests/frontend_qualification_fixture.sh -- node "
        f"scripts/frontend_qualification.mjs --dev-verify-collect {value} --part standalone"
    )


@pytest.fixture
def scratch_2236(tmp_path, monkeypatch):
    root = tmp_path / "coding-review-agent-loop"
    (root / "scratch").mkdir(parents=True)
    monkeypatch.setattr(workdir_guard, "scratch_root", lambda: root)
    return root


@pytest.mark.parametrize("launcher", _LAUNCHERS_2236)
@pytest.mark.parametrize("fixture_option", ["--fixture tests/f.sh", "--fixture=tests/f.sh"])
def test_issue_2511_fixture_wrapped_scratch_value_is_kept_in_checkout(
    tmp_path, scratch_2236, launcher, fixture_option,
):
    value = scratch_2236 / "scratch/issue-2511.IN7jbpaO/qualification"
    command = _fixture_2511_command(launcher, value).replace(
        "--fixture tests/frontend_qualification_fixture.sh", fixture_option
    )
    partition = workdir_guard.partition_reported_tests_by_workdir(
        [command], assigned_workdir=tmp_path / "checkout"
    )
    assert partition.in_checkout == (command,)
    assert partition.out_of_checkout == ()


@pytest.mark.parametrize("launcher", _LAUNCHERS_2236)
@pytest.mark.parametrize("escape", ["outside", "dotdot", "symlink"])
def test_issue_2511_fixture_wrapped_escaping_value_is_refused(tmp_path, scratch_2236, launcher, escape):
    if escape == "outside":
        value = tmp_path / "elsewhere/qualification"
    elif escape == "dotdot":
        value = f"{scratch_2236}/scratch/../repos/qualification"
    else:
        store = scratch_2236 / "repos"
        store.mkdir()
        (scratch_2236 / "scratch/escape").symlink_to(store, target_is_directory=True)
        value = scratch_2236 / "scratch/escape/qualification"
    command = _fixture_2511_command(launcher, value)
    with pytest.raises(workdir_guard.ReportWorkdirRefusal) as refusal:
        workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=tmp_path / "checkout")
    assert "outside the assigned checkout" in str(refusal.value)
    assert "qualification" in str(refusal.value)


@pytest.mark.parametrize("fixture", ["/tmp/outside.sh", "../outside.sh"])
def test_fixture_script_outside_checkout_is_refused(tmp_path, scratch_2236, fixture):
    checkout = tmp_path / "checkout"
    command = f"agent-loop run-tests --fixture {fixture} -- pytest tests/x.py"
    with pytest.raises(AgentLoopError, match="outside the assigned checkout"):
        validate_test_commands_within_workdir([command], assigned_workdir=checkout)
    with pytest.raises(workdir_guard.ReportWorkdirRefusal, match="outside the assigned checkout"):
        workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=checkout)


def test_fixture_script_in_scratch_is_not_exempt(tmp_path, scratch_2236):
    fixture = scratch_2236 / "scratch/f.sh"
    command = f"agent-loop run-tests --fixture {fixture} -- pytest tests/x.py"
    with pytest.raises(workdir_guard.ReportWorkdirRefusal):
        workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=tmp_path / "checkout")


def test_in_checkout_fixture_script_is_accepted(tmp_path, scratch_2236):
    checkout = tmp_path / "checkout"
    for fixture in ("tests/f.sh", f"{checkout}/tests/f.sh"):
        command = f"agent-loop run-tests --timeout-seconds 45 --fixture {fixture} -- pytest tests/x.py"
        validate_test_commands_within_workdir([command], assigned_workdir=checkout)
        assert workdir_guard.partition_reported_tests_by_workdir(
            [command], assigned_workdir=checkout
        ).in_checkout == (command,)


@pytest.mark.parametrize("options", [
    "--fixture tests/f.sh --fixture tests/g.sh",
    "--fixture tests/f.sh --rerun abc",
])
def test_malformed_fixture_wrapper_falls_back_to_strict_clause(tmp_path, scratch_2236, options):
    value = scratch_2236 / "scratch/q"
    command = f"agent-loop run-tests {options} -- node s.mjs --collect {value}"
    with pytest.raises(workdir_guard.ReportWorkdirRefusal):
        workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=tmp_path / "checkout")


def test_issue_2511_scratch_value_is_still_refused_for_receipt_citations(tmp_path, scratch_2236):
    command = _fixture_2511_command("agent-loop", scratch_2236 / "scratch/issue-2511/qualification")
    checkout = tmp_path / "checkout"
    with pytest.raises(AgentLoopError):
        validate_test_commands_within_workdir([command], assigned_workdir=checkout)
    with pytest.raises(workdir_guard.ReportWorkdirRefusal):
        workdir_guard.validate_test_observation_citations_within_workdir(
            [SimpleNamespace(command=command)], assigned_workdir=checkout)


def test_bare_tmp_socket_is_refused_with_scratch_pointer(tmp_path, scratch_2236):
    command = "agent-loop run-tests --timeout-seconds 45 --fixture tests/f.sh -- pytest tests/x.py --sock /tmp/x.sock"
    checkout = tmp_path / "checkout"
    with pytest.raises(workdir_guard.ReportWorkdirRefusal) as display:
        workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=checkout)
    with pytest.raises(AgentLoopError) as strict:
        validate_test_commands_within_workdir([command], assigned_workdir=checkout)
    for message in (str(display.value), str(strict.value)):
        assert "/tmp/x.sock" in message
        assert "outside the assigned checkout" in message
        assert f"{scratch_2236 / 'scratch'}/<subdir>" in message
        assert "sockets" in message
        assert "--fixture script must stay a tracked file inside the checkout" in message
    assert str(strict.value).startswith("Coder reported tests from outside the assigned checkout: '/tmp/x.sock'")
    assert str(display.value).startswith("Coder reported a test command that names a path outside the assigned checkout")


# --- #2255: confined scratch values of output-only and npm-forwarded options ---


def _scratch_setup_2255(tmp_path, monkeypatch):
    root = tmp_path / "scratch-root"
    (root / "scratch").mkdir(parents=True)
    monkeypatch.setattr(workdir_guard, "scratch_root", lambda: root)
    checkout = tmp_path / "checkout"
    (checkout / "tests").mkdir(parents=True)
    return root / "scratch", checkout


def _strict_accepts(command, checkout):
    try:
        validate_test_commands_within_workdir([command], assigned_workdir=checkout)
    except workdir_guard.AgentLoopError:
        return False
    return True


def _partition(command, checkout):
    try:
        return workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=checkout)
    except workdir_guard.AgentLoopError:
        return None


def test_issue_2598_basetemp_scratch_command_passes_both_validators(tmp_path, monkeypatch):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    command = (
        ".venv/bin/python -m pytest tests/test_dev_resummarize.py -q -n 0 "
        f"--basetemp {scratch}/issue-2598-398661/dev"
    )

    validate_test_commands_within_workdir([command], assigned_workdir=checkout)
    partition = workdir_guard.partition_reported_tests_by_workdir([command], assigned_workdir=checkout)

    assert partition.in_checkout == (command,)
    assert partition.out_of_checkout == ()
    assert workdir_guard.command_is_admissible_evidence(command, assigned_workdir=checkout)
    assert not workdir_guard.command_targets_outside_workdir(command, assigned_workdir=checkout)


@pytest.mark.parametrize("option", ["--junitxml", "--junit-xml", "--cache-dir", "--html", "--log-file", "--basetemp"])
@pytest.mark.parametrize("equals", [False, True])
def test_scratch_output_options_pass_both_validators(tmp_path, monkeypatch, option, equals):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    value = f"{scratch}/sub/out"
    spelled = f"{option}={value}" if equals else f"{option} {value}"
    command = f"python -m pytest tests -q {spelled}"

    assert _strict_accepts(command, checkout)
    assert _partition(command, checkout).in_checkout == (command,)


def test_scratch_basetemp_with_real_outside_target_is_refused(tmp_path, monkeypatch):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    outside = tmp_path / "baseline" / "tests"
    mixed = f"python -m pytest tests {outside} --basetemp {scratch}/b"
    only_outside = f"python -m pytest {outside} --basetemp {scratch}/b"

    assert not _strict_accepts(mixed, checkout)
    assert _partition(mixed, checkout) is None
    assert not workdir_guard.command_is_admissible_evidence(mixed, assigned_workdir=checkout)
    assert not _strict_accepts(only_outside, checkout)
    partition = _partition(only_outside, checkout)
    assert partition is not None
    assert partition.in_checkout == ()
    assert partition.out_of_checkout == (only_outside,)


def test_basetemp_outside_or_escaping_scratch_is_refused(tmp_path, monkeypatch):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    link = scratch / "escape-link"
    link.symlink_to(elsewhere, target_is_directory=True)
    for value in (str(tmp_path / "other"), f"{scratch}/../x", f"{link}/inner", "/tmp/not-scratch"):
        command = f"python -m pytest tests --basetemp {value}"
        assert not _strict_accepts(command, checkout), value
        assert not workdir_guard.command_is_admissible_evidence(command, assigned_workdir=checkout)


@pytest.mark.parametrize(
    "spelled",
    ["-c {v}/pytest.ini", "--confcutdir {v}", "--rootdir {v}", "--ignore {v}/x",
     "--rootdir={v}", "--confcutdir={v}"],
)
def test_config_options_with_scratch_values_stay_guarded(tmp_path, monkeypatch, spelled):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    command = "python -m pytest tests " + spelled.format(v=f"{scratch}/cfg")

    assert not _strict_accepts(command, checkout)
    assert _partition(command, checkout) is None


@pytest.mark.parametrize("equals", [False, True])
def test_npm_forwarded_scratch_option_passes_both_validators(tmp_path, monkeypatch, equals):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    value = f"{scratch}/p"
    command = f"npm run e2e -- --panel={value}" if equals else f"npm run e2e -- --panel {value}"

    assert _strict_accepts(command, checkout)
    assert _partition(command, checkout).in_checkout == (command,)


@pytest.mark.parametrize(
    "command_template",
    ["npm run e2e -- --config {v}/c.json", "npm run e2e -- --config={v}/c.json",
     "npm run e2e -- -- {v}/p", "npm run e2e -- --require {v}/hook.cjs"],
)
def test_npm_forwarded_config_positional_and_program_values_stay_guarded(
    tmp_path, monkeypatch, command_template
):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    command = command_template.format(v=scratch)

    assert not _strict_accepts(command, checkout)
    if "--require" not in command:
        assert _partition(command, checkout) is None


def test_generic_option_on_non_npm_command_stays_display_only(tmp_path, monkeypatch):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    command = f"node --test --panel {scratch}/p tests/t.js"

    assert not _strict_accepts(command, checkout)
    assert _partition(command, checkout).in_checkout == (command,)
    assert not workdir_guard.command_is_admissible_evidence(command, assigned_workdir=checkout)


def _write_package_2255(checkout, body):
    import json as _json

    (checkout / "package.json").write_text(_json.dumps({"scripts": {"e2e": body}}), encoding="utf-8")


def _frozen(command, checkout):
    resolution = runtime.resolve_package_script(shlex.split(command), cwd=checkout)
    assert isinstance(resolution, runtime.PackageScriptResolution)
    return resolution.executed_argv


@pytest.mark.parametrize("equals", [False, True])
def test_frozen_package_script_argv_admits_verified_forwarded_scratch_suffix(
    tmp_path, monkeypatch, equals
):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    _write_package_2255(checkout, "node --test tests/test_capture.js")
    value = f"{scratch}/p"
    command = f"npm run e2e -- --panel={value}" if equals else f"npm run e2e -- --panel {value}"
    executed = _frozen(command, checkout)

    assert executed[:3] == ("node", "--test", "tests/test_capture.js")
    assert workdir_guard.command_is_admissible_evidence(
        command, assigned_workdir=checkout, executed_argv=executed
    )
    assert not workdir_guard.command_targets_outside_workdir(
        command, assigned_workdir=checkout, executed_argv=executed
    )
    wrapped = f"agent-loop run-tests -- {command}"
    assert workdir_guard.command_is_admissible_evidence(
        wrapped, assigned_workdir=checkout, executed_argv=executed
    )
    if not equals:
        # Without the reported npm argv, the same frozen tokens are a generic
        # option on a directly invoked command: strict-refused.
        assert not workdir_guard.command_is_admissible_evidence(
            list(executed), assigned_workdir=checkout
        )


@pytest.mark.parametrize(
    "body",
    ["node --test tests/test_capture.js --panel /tmp/not-scratch",
     "node --test /tmp/outside/test_capture.js"],
)
def test_frozen_argv_never_exempts_script_body_tokens(tmp_path, monkeypatch, body):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    _write_package_2255(checkout, body)
    command = f"npm run e2e -- --panel {scratch}/p"
    executed = _frozen(command, checkout)

    assert not workdir_guard.command_is_admissible_evidence(
        command, assigned_workdir=checkout, executed_argv=executed
    )


def test_frozen_argv_scratch_in_body_not_forwarded_is_refused(tmp_path, monkeypatch):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    _write_package_2255(checkout, f"node --test tests/test_capture.js --panel {scratch}/body")
    command = f"npm run e2e -- --panel {scratch}/p"
    executed = _frozen(command, checkout)

    assert not workdir_guard.command_is_admissible_evidence(
        command, assigned_workdir=checkout, executed_argv=executed
    )


def test_frozen_argv_with_mismatched_suffix_gets_no_exemption(tmp_path, monkeypatch):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    command = f"npm run e2e -- --panel {scratch}/p"
    mismatched = ("node", "--test", "tests/test_capture.js", "--panel", f"{scratch}/other")

    assert workdir_guard._verified_forwarded_scratch_suffix(command, mismatched) == 0
    assert not workdir_guard.command_is_admissible_evidence(
        command, assigned_workdir=checkout, executed_argv=mismatched
    )


def test_frozen_argv_forwarded_config_is_refused(tmp_path, monkeypatch):
    scratch, checkout = _scratch_setup_2255(tmp_path, monkeypatch)
    _write_package_2255(checkout, "node --test tests/test_capture.js")
    command = f"npm run e2e -- --panel {scratch}/p --config {scratch}/c.json"
    executed = _frozen(command, checkout)

    assert not workdir_guard.command_is_admissible_evidence(
        command, assigned_workdir=checkout, executed_argv=executed
    )
