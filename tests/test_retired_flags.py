"""Flags removed in #2162 after their one-release no-op window (#2065-#2067).

Their hidden targeted-error registrations were removed by #2191, so argparse
now rejects each one as an unrecognized argument.
"""

import argparse
import re
from pathlib import Path

import pytest

from agent_loop_helpers import FakeRunner
from coding_review_agent_loop import cli
from coding_review_agent_loop.cli import build_parser
from coding_review_agent_loop.config import config_from_args


_STALL_FLAGS = (
    "--sub-item-stall-rounds",
    "--plan-primary-stall-rounds",
    "--plan-step-back-rounds",
    "--plan-sweep-rounds",
    "--plan-step-back-escalation-rounds",
    "--pr-step-back-rounds",
    "--pr-step-back-line-window",
    "--pr-non-convergence-rounds",
)
_COMMON_REPAIR_FLAGS = (
    "--repair-backend",
    "--repair-model",
    "--repair-reasoning-effort",
    "--repair-timeout-seconds",
)
_CONTAINMENT_FLAGS = (
    "--containment-repair-memory-high",
    "--containment-repair-memory-max",
    "--containment-repair-memory-swap-max",
    "--containment-repair-tasks-max",
)
_PR_FLAGS = ("--review-unrecorded-head",)
_COMMON_FLAGS = _STALL_FLAGS + _COMMON_REPAIR_FLAGS
# Every flag removed by #2162, kept test-locally since the source table is gone.
REMOVED_FLAGS = _COMMON_FLAGS + _CONTAINMENT_FLAGS + _PR_FLAGS

# The subcommand prefix each formerly accepting parser needs to reach option parsing.
_COMMON_PARSERS = {
    "issue": ["issue", "1"],
    "pr": ["pr", "1"],
    "managed-pr": ["managed-pr", "--head", "feature", "--title", "T"],
    "task": ["task", "do it"],
    "discuss": ["discuss", "1"],
}
_CONTAINMENT_ONLY_PARSERS = {
    "run-tests": ["run-tests"],
    "containment-preflight": ["containment-preflight"],
}


def _cases():
    for flag in _COMMON_FLAGS + _CONTAINMENT_FLAGS:
        for name, prefix in _COMMON_PARSERS.items():
            yield pytest.param(flag, prefix, id=f"{name}{flag}")
    for flag in _CONTAINMENT_FLAGS:
        for name, prefix in _CONTAINMENT_ONLY_PARSERS.items():
            yield pytest.param(flag, prefix, id=f"{name}{flag}")
    for flag in _PR_FLAGS:
        yield pytest.param(flag, _COMMON_PARSERS["pr"], id=f"pr{flag}")


def test_removed_flag_set_is_complete_and_the_registry_is_gone():
    assert len(REMOVED_FLAGS) == len(set(REMOVED_FLAGS)) == 17
    for name in (
        "RETIRED_FLAGS", "RETIRED_COMMON_FLAGS", "RETIRED_CONTAINMENT_FLAGS",
        "RETIRED_PR_FLAGS", "_RETIRED_FLAG_DEST", "_RetiredFlagAction", "_add_retired_flags",
    ):
        assert not hasattr(cli, name), name


@pytest.mark.parametrize("form", ["bare", "valued", "equals"])
@pytest.mark.parametrize("flag,prefix", list(_cases()))
def test_removed_flag_is_an_unrecognized_argument(capsys, flag, prefix, form):
    """`retired-flag-unrecognized`: exit 2 with argparse's generic error naming the flag."""
    extra = {"bare": [flag], "valued": [flag, "3"], "equals": [f"{flag}=3"]}[form]
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args([*prefix, *extra])
    assert raised.value.code == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments" in err
    assert flag in err
    assert "was removed (#2162)" not in err


def _all_parsers(parser):
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from _all_parsers(child)


def test_no_removed_flag_is_a_prefix_of_any_live_option():
    """`retired-flag-no-abbreviation`: default allow_abbrev can never map a removed name onto a live option."""
    parsers = list(_all_parsers(build_parser()))
    assert len(parsers) > 5
    live = {
        option
        for parser in parsers
        for action in parser._actions
        for option in action.option_strings
    }
    assert live
    assert not set(REMOVED_FLAGS) & live
    collisions = sorted((flag, option) for flag in REMOVED_FLAGS for option in live if option.startswith(flag))
    assert collisions == []


def test_plan_sweep_rounds_is_not_abbreviated_to_the_live_effort_option(capsys):
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(["issue", "1", "--plan-sweep-rounds", "high"])
    assert raised.value.code == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments" in err
    assert "--plan-sweep-rounds" in err
    args, unknown = build_parser().parse_known_args(["issue", "1", "--plan-sweep-rounds", "high"])
    assert args.plan_sweep_reasoning_effort is None
    assert unknown == ["--plan-sweep-rounds", "high"]


@pytest.mark.parametrize("command", ["issue", "pr", "managed-pr", "task", "discuss", "run-tests", "containment-preflight"])
def test_retired_flags_are_absent_from_help(capsys, command):
    with pytest.raises(SystemExit):
        build_parser().parse_args([command, "--help"])
    help_text = capsys.readouterr().out
    for flag in REMOVED_FLAGS:
        assert flag not in help_text
    assert "Deprecated no-op" not in help_text
    assert "ignored for one release" not in help_text


def test_live_neighbours_still_parse_into_config(tmp_path):
    """`live-neighbours-parse`: similar surviving options keep working."""
    args = build_parser().parse_args([
        "issue", "1", "--repo", "OWNER/REPO", "--plan-first",
        "--reviewer", "codex", "--reviewer", "gemini",
        "--codex-dir", str(tmp_path / "codex"), "--gemini-dir", str(tmp_path / "gemini"),
        "--claude-dir", str(tmp_path / "claude"),
        "--subprocess-log-dir", str(tmp_path / "logs"),
        "--dangerous-agent-permissions",
        "--plan-review-policy", "primary-then-panel", "--primary-plan-reviewer", "codex",
        "--plan-sweep-reasoning-effort", "high",
        "--pr-evidence-stall-rounds", "4",
        "--no-progress-rounds", "5",
        "--containment-coder-memory-high", "900M",
    ])
    assert "retired_flag_sink" not in vars(args)
    config = config_from_args(args, FakeRunner())
    assert config.plan_sweep_reasoning_effort == "high"
    assert config.pr_evidence_stall_rounds == 4
    assert config.no_progress_rounds == 5
    assert dict(config.containment_policy.roles)["coder"].memory_high == 900_000_000


def test_live_containment_role_options_still_parse_on_run_tests():
    args = build_parser().parse_args([
        "run-tests", "--containment-reviewer-tasks-max", "321",
        "--containment-coder-memory-max", "200M", "--", "pytest",
    ])
    assert args.containment_reviewer_tasks_max == "321"
    assert args.containment_coder_memory_max == "200M"


_SRC = Path(__file__).resolve().parents[1] / "src" / "coding_review_agent_loop"
_DEAD_IDENTIFIERS = re.compile(
    r"repair_backend|repair_model|repair_timeout_seconds|reask_on_|review_unrecorded_head"
)


def test_no_dead_repair_or_reask_identifier_remains_in_src():
    """`src-static-guard`: no file is exempt."""
    offenders = {
        path.relative_to(_SRC).as_posix(): sorted(set(_DEAD_IDENTIFIERS.findall(text)))
        for path in sorted(_SRC.rglob("*.py"))
        if _DEAD_IDENTIFIERS.search(text := path.read_text(encoding="utf-8"))
    }
    assert offenders == {}


def test_repair_role_and_entry_point_are_gone():
    from coding_review_agent_loop import checkout_verification, coder_ci_guard, config, containment
    from coding_review_agent_loop.agents.antigravity import AntigravityBackend

    assert "repair" not in containment.CONTAINED_ROLES
    assert not hasattr(containment, "DEPRECATED_NOOP_ROLES")
    assert not hasattr(AntigravityBackend, "run_repair")
    assert not hasattr(config, "DEFAULT_REPAIR_MODELS")
    assert "repair" not in checkout_verification.TOOL_ISOLATED_ROLES
    assert "repair" not in coder_ci_guard.GUARD_ROLES
