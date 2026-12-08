"""Structure guard for the census-only stop module (issue #2229)."""

import ast
import os
import subprocess
import sys
from pathlib import Path

import orchestrator_split_guard as guard

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "coding_review_agent_loop"


def _imported_modules(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            if node.level and node.module:
                names.add(node.module.split(".")[0])
            elif node.level:
                names.update(alias.name for alias in node.names)
            elif node.module and node.module.startswith("coding_review_agent_loop."):
                names.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("coding_review_agent_loop."):
                    names.add(alias.name.split(".")[1])
    return names


def test_census_stop_module_is_outside_the_split_registry():
    assert "pr_census_stop" not in guard.EXTRACTED_MODULES


def test_census_stop_module_never_imports_the_loop_or_decisions():
    imported = _imported_modules(PACKAGE / "pr_census_stop.py")
    assert not imported & {"pr_loop", "pr_loop_decisions", "orchestrator"}


def test_only_pr_loop_imports_the_census_stop_module():
    importers = {
        path.stem for path in PACKAGE.glob("*.py")
        if path.stem != "pr_census_stop" and "pr_census_stop" in _imported_modules(path)
    }
    assert importers == {"pr_loop"}


def test_census_stop_module_imports_alone():
    completed = subprocess.run(
        [sys.executable, "-c", (
            "import sys, coding_review_agent_loop.pr_census_stop; "
            "assert 'coding_review_agent_loop.pr_loop' not in sys.modules, 'pr_loop loaded'"
        )],
        capture_output=True, text=True, stdin=subprocess.DEVNULL, check=False,
        env={**os.environ, "PYTHONPATH": str(PACKAGE.parent)},
    )
    assert completed.returncode == 0, completed.stderr
