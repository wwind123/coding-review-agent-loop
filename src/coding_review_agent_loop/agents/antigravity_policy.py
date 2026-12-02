"""Antigravity per-role permission policies (#2220).

Reviewer turns run under the policy that passed the 2026-11-28 probe against
a stock agy: ``toolPermission: request-review`` with Default agent mode,
``allowNonWorkspaceAccess: false``, a shell allow list that names no command
with a write-capable or child-launching option, and deny rules for every
native file-modification tool on every root a reviewer could reach.  In
strict mode agy refuses native file reads whatever read rule is added, which
is why the reviewer policy is not strict.

Repair and the isolated no-tool roles keep the strict empty-allowlist policy.
Coder turns get no injection.

When agy advertises ``--settings`` the reviewer policy is passed per run as
one effective settings object; the operator's own ``--settings`` object is
merged underneath it, with every reviewer-owned key replaced whole.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
from typing import Iterable, Sequence

from ..errors import AgentLoopError
from ..review_git_readonly import LAUNCHER_NAME
from .antigravity_structured import SETTINGS_FLAG, DeniedAction

# No entry may name a command with an option that writes a file or launches a
# child process: raw sed (-i), rg (--pre) and git (--output, external diff,
# textconv, signature helpers) are absent; git reads use the wrapper.
REVIEWER_ALLOWED_COMMANDS: tuple[str, ...] = (
    "command(ls)",
    "command(cat)",
    "command(head)",
    f"command({LAUNCHER_NAME})",
)
# Every native file-modification tool agy exposes gets a deny rule per root.
REVIEWER_DENIED_WRITE_TOOLS: tuple[str, ...] = ("edit_file", "write_file")
REVIEWER_OWNED_KEYS: tuple[str, ...] = (
    "toolPermission",
    "agentMode",
    "allowNonWorkspaceAccess",
    "permissions",
)
REVIEWER_TOOL_PERMISSION = "request-review"
# "" selects agy's Default agent mode; headless agy otherwise runs Auto mode,
# in which the probe saw non-allow-listed shell commands run.
REVIEWER_AGENT_MODE = ""

REPAIR_POLICY: dict[str, object] = {
    "toolPermission": "strict",
    "permissions": {"allow": []},
}
# The isolated no-tool role's per-run --settings object.  agy replaces the
# shared file's values under --settings (live probe), so every owned key is
# pinned rather than left to agy's headless defaults.
ISOLATED_PER_RUN_POLICY: dict[str, object] = {
    **REPAIR_POLICY,
    "agentMode": REVIEWER_AGENT_MODE,
    "allowNonWorkspaceAccess": False,
}

MODE_FLAG = "--mode"
SKIP_PERMISSIONS_FLAG = "--dangerously-skip-permissions"


def git_common_dir(checkout: Path) -> Path | None:
    """The git metadata dir of ``checkout`` (the common dir of a linked worktree).

    Reads ``.git`` pointers only; never spawns git and never creates anything.
    """
    git_path = checkout / ".git"
    try:
        if git_path.is_dir():
            return git_path.resolve()
        if not git_path.is_file():
            return None
        content = git_path.read_text(encoding="utf-8", errors="replace").strip()
        if not content.startswith("gitdir:"):
            return None
        gitdir = (checkout / content[len("gitdir:"):].strip()).resolve()
        commondir_file = gitdir / "commondir"
        if commondir_file.is_file():
            common = commondir_file.read_text(encoding="utf-8", errors="replace").strip()
            return (gitdir / common).resolve()
        return gitdir
    except OSError:
        return None


def reviewer_write_deny_roots(
    checkout: Path,
    *,
    response_root: Path | None = None,
    launcher_dir: Path | None = None,
) -> tuple[str, ...]:
    """Every writable root a reviewer could reach, absolute, deduplicated and sorted."""
    candidates: list[Path] = [
        Path("/"),
        Path("/tmp"),
        Path(tempfile.gettempdir()),
        Path.home(),
        Path(os.path.abspath(checkout)),
    ]
    try:
        candidates.append(checkout.resolve())
    except OSError:
        pass
    common = git_common_dir(checkout)
    if common is not None:
        candidates.append(common)
    for extra in (response_root, launcher_dir):
        if extra is not None:
            candidates.append(Path(os.path.abspath(extra)))
            try:
                candidates.append(extra.resolve())
            except OSError:
                pass
    roots = {str(path) for path in candidates if path.is_absolute()}
    return tuple(sorted(roots))


def reviewer_policy(
    checkout: Path,
    launcher_dir: Path | None = None,
    *,
    response_root: Path | None = None,
) -> dict[str, object]:
    """The reviewer settings object, deny paths filled in from the checkout."""
    roots = reviewer_write_deny_roots(
        checkout, response_root=response_root, launcher_dir=launcher_dir
    )
    deny = [f"{tool}({root})" for tool in sorted(REVIEWER_DENIED_WRITE_TOOLS) for root in roots]
    return {
        "toolPermission": REVIEWER_TOOL_PERMISSION,
        "agentMode": REVIEWER_AGENT_MODE,
        "allowNonWorkspaceAccess": False,
        "permissions": {
            "allow": list(REVIEWER_ALLOWED_COMMANDS),
            "deny": deny,
        },
    }


def compact_settings_json(settings: dict[str, object]) -> str:
    return json.dumps(settings, sort_keys=True, separators=(",", ":"))


def _split_operator_settings(args: Sequence[str]) -> tuple[list[str], list[str]]:
    """(args without any --settings occurrence, the operator values)."""
    remaining: list[str] = []
    values: list[str] = []
    index = 0
    items = list(args)
    while index < len(items):
        arg = items[index]
        if arg == SETTINGS_FLAG:
            if index + 1 >= len(items):
                raise AgentLoopError(
                    f"Antigravity reviewer refused before launch: operator {SETTINGS_FLAG} has no value."
                )
            values.append(items[index + 1])
            index += 2
            continue
        if arg.startswith(f"{SETTINGS_FLAG}="):
            values.append(arg[len(SETTINGS_FLAG) + 1:])
            index += 1
            continue
        remaining.append(arg)
        index += 1
    return remaining, values


def _strip_mode(args: Sequence[str]) -> tuple[list[str], bool]:
    remaining: list[str] = []
    removed = False
    index = 0
    items = list(args)
    while index < len(items):
        arg = items[index]
        if arg == MODE_FLAG:
            removed = True
            index += 2
            continue
        if arg.startswith(f"{MODE_FLAG}="):
            removed = True
            index += 1
            continue
        remaining.append(arg)
        index += 1
    return remaining, removed


def effective_reviewer_args(
    operator_args: Sequence[str],
    policy: dict[str, object],
    *,
    settings_supported: bool,
) -> tuple[list[str], str | None, list[str]]:
    """(reviewer args, effective --settings JSON or None, log notes).

    Removes ``--dangerously-skip-permissions``, any ``--mode`` and every
    operator ``--settings`` occurrence.  With ``--settings`` support the
    result carries one effective settings object: the operator's JSON object
    (if exactly one was given) with every reviewer-owned key replaced whole.
    Without support the JSON is None and the caller uses the shared-file
    fallback.  A non-JSON, path, non-object or repeated operator value, or an
    operator ``--settings`` on an agy without support, raises a non-retryable
    configuration error before launch.
    """
    notes: list[str] = []
    args = [arg for arg in operator_args if arg != SKIP_PERMISSIONS_FLAG]
    if len(args) != len(operator_args):
        notes.append(f"removed {SKIP_PERMISSIONS_FLAG} from reviewer args")
    args, mode_removed = _strip_mode(args)
    if mode_removed:
        notes.append(f"removed operator {MODE_FLAG} from reviewer args (the policy sets agentMode)")
    args, values = _split_operator_settings(args)
    if values and not settings_supported:
        raise AgentLoopError(
            f"Antigravity reviewer refused before launch: the operator passes {SETTINGS_FLAG}, "
            f"but this agy does not advertise {SETTINGS_FLAG}; remove it from the Antigravity args."
        )
    if not settings_supported:
        return args, None, notes
    if len(values) > 1:
        raise AgentLoopError(
            f"Antigravity reviewer refused before launch: the operator passes {SETTINGS_FLAG} "
            f"{len(values)} times; pass at most one inline JSON object."
        )
    operator: dict[str, object] = {}
    if values:
        try:
            parsed = json.loads(values[0])
        except ValueError:
            raise AgentLoopError(
                f"Antigravity reviewer refused before launch: the operator {SETTINGS_FLAG} value "
                "is not an inline JSON object (file paths cannot be merged with the reviewer policy)."
            ) from None
        if not isinstance(parsed, dict):
            raise AgentLoopError(
                f"Antigravity reviewer refused before launch: the operator {SETTINGS_FLAG} value "
                "is not a JSON object."
            )
        operator = parsed
        overridden = sorted(key for key in REVIEWER_OWNED_KEYS if key in operator)
        if overridden:
            notes.append(
                f"reviewer policy overrides operator {SETTINGS_FLAG} keys: {', '.join(overridden)}"
            )
    effective = {**operator, **{key: policy[key] for key in REVIEWER_OWNED_KEYS if key in policy}}
    return args, compact_settings_json(effective), notes


# agy's headless denial text, as recorded from agy 1.1.x output:
#   a tool required the "read_file" permission that headless mode cannot
#   prompt for, so it was auto-denied.
_DENIAL_TEXT_RE = re.compile(
    r'a tool required the ["“]([^"”\n]{1,200})["”] permission[^\n]*?auto-denied',
    re.IGNORECASE,
)


# One whole line of agy's headless denial diagnostic, with its optional
# ``<component>: no output produced`` lead-in (agy 1.5.x prefixes "jetski:").
_DENIAL_LINE_RE = re.compile(
    r'^(?:[\w.-]{1,40}:\s*)?(?:no output produced\s*[—–-]+\s*)?a tool required the '
    r'["“][^"”\n]{1,200}["”] permission\b.*auto-denied\b',
    re.IGNORECASE,
)


def is_denial_diagnostic_line(line: str) -> bool:
    """True when a stripped stdout line is only agy's tool-denial diagnostic.

    Tool-authored, not an answer: a turn that printed only such lines is
    still silent for the agy-log quota lookup (#2220).
    """
    return bool(_DENIAL_LINE_RE.match(line.strip()))


def denied_actions_from_text(text: str | None) -> tuple[DeniedAction, ...]:
    """Denied tool actions named by agy's headless denial text. Never raises."""
    if not text:
        return ()
    try:
        names = [match.group(1).strip() for match in _DENIAL_TEXT_RE.finditer(text)]
    except Exception:  # noqa: BLE001
        return ()
    return merge_denied_actions(DeniedAction(name) for name in names if name)


def merge_denied_actions(*groups: Iterable[DeniedAction]) -> tuple[DeniedAction, ...]:
    seen: set[tuple[str, str]] = set()
    merged: list[DeniedAction] = []
    for group in groups:
        for action in group:
            key = (action.action, action.display_name)
            if key not in seen:
                seen.add(key)
                merged.append(action)
    return tuple(merged)


def describe_denied_actions(actions: Sequence[DeniedAction]) -> str:
    return ", ".join(action.describe() for action in actions) or "unknown action"
