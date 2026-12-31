"""Scripted fixture supervisor for the issue #2292 broker and CLI tests.

The real broker, record, diagnostics and client run; only the supervisor
subprocess and the host gate are replaced, so host processes never matter.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import coding_review_agent_loop.cli as cli_module
import coding_review_agent_loop.fixture_runtime as fx_runtime
import coding_review_agent_loop.local_test_evidence as evidence_module

FIXTURE = "fixture.sh"


def add_fixture(root: Path) -> None:
    path = root / FIXTURE
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    for args in (("add", FIXTURE), ("commit", "-qm", "fixture")):
        subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def install_supervisor(monkeypatch, cleanup_event) -> list[tuple[str, ...]]:
    """Every fixture run reports ``cleanup_event``; returns the declared scopes per launch."""
    launches: list[tuple[str, ...]] = []

    class Scripted(fx_runtime.FixtureSupervisor):
        def start_setup(self, parent_cgroup, *, setup_deadline):
            return True

        def wait_setup(self, deadline):
            self.setup_event = {"event": "setup", "status": 0, "duration": 0.1, "log": "", "ran": True}
            return self.setup_event

        def request_teardown(self):
            pass

        def finish(self, *, budget=None):
            self.teardown_event = {"event": "teardown", "status": 0, "duration": 0.1, "log": "", "ran": True}
            self.cleanup_event = cleanup_event

    def launch(provenance, *, cwd, foreign_scopes=(), **_kwargs):
        launches.append(tuple(foreign_scopes))
        return Scripted(provenance, SimpleNamespace(pid=0), 5.0, cwd)

    monkeypatch.setattr(fx_runtime.FixtureSupervisor, "launch", staticmethod(launch))
    monkeypatch.setattr(
        fx_runtime, "verify_host_process_authority", lambda **_kwargs: SimpleNamespace(mount_id="1"),
    )
    return launches


def handle_for(event, tmp_path: Path) -> fx_runtime.FixtureSupervisor:
    provenance = fx_runtime.FixtureProvenance(FIXTURE, tmp_path / FIXTURE, "100755", "a" * 40)
    handle = fx_runtime.FixtureSupervisor(provenance, SimpleNamespace(pid=1), 5.0, None)
    handle.cleanup_event = event
    return handle


def rendered(event, tmp_path: Path) -> tuple[str, ...]:
    """The lines as the client decodes them."""
    lines = handle_for(event, tmp_path).diagnostics()
    decoded = evidence_module._fixture_diagnostics(list(lines))
    assert decoded == lines
    return decoded


def run_cli(monkeypatch, root: Path, environment, *args: str) -> int:
    monkeypatch.setattr(
        cli_module, "broker_client_from_environment",
        lambda: evidence_module.TestBrokerClient(environment),
    )
    monkeypatch.setattr(cli_module, "prelaunch_notice", lambda *a, **k: None)
    monkeypatch.chdir(root)
    return cli_module.main(["run-tests", "--timeout-seconds", "40", *args])
