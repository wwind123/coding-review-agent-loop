"""Host-wide registry of in-flight agent-loop agy turns (#2220).

agy's silent-quota evidence is read from the agy CLI log one attempt wrote
(#1604, #1614).  That attribution used to rely on the shared settings lock,
which serialized every agent-loop agy turn on the host.  Reviewer turns that
pass their policy per run with ``--settings`` no longer take that lock, so
provenance now comes from this registry, which every agent-loop agy turn
joins whichever lock it holds.

Layout: ``<settings>.json.turns.d/`` holds one ``entry-<token>.json`` per
in-flight turn (pid, token, role) and a ``generation`` counter, both updated
under a short-held flock on ``registry.lock`` in the same directory.

A turn may claim an agy log only when it was alone at registration and, at
exit, the generation still equals its own value and only its own entry is
live.  Any other registry state, including a read failure, makes the log
unattributable, so no foreign log can become quota evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import secrets
import time

from ..errors import AntigravityTurnRegistryUnavailable

LOCK_NAME = "registry.lock"
GENERATION_NAME = "generation"
ENTRY_PREFIX = "entry-"
OVERLAP_REASON = "unattributable: overlapping agy turn"


def registry_dir_for(settings_path: Path) -> Path:
    """The registry directory beside the shared agy settings file."""
    return settings_path.with_suffix(".json.turns.d")


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        # Unknown state: conservatively treat the entry as live.
        return True
    return True


class _RegistryLock:
    def __init__(self, directory: Path) -> None:
        self.path = directory / LOCK_NAME
        self.handle = None

    def __enter__(self) -> "_RegistryLock":
        import fcntl

        self.handle = self.path.open("a+")
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX)
        except BaseException:
            self.handle.close()
            raise
        return self

    def __exit__(self, *exc) -> None:
        import fcntl

        try:
            fcntl.flock(self.handle, fcntl.LOCK_UN)
        finally:
            self.handle.close()


def _read_generation(directory: Path) -> int:
    try:
        text = (directory / GENERATION_NAME).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return 0
    return int(text or "0")


def _write_generation(directory: Path, value: int) -> None:
    temporary = directory / f".{GENERATION_NAME}.{os.getpid()}.{secrets.token_hex(4)}"
    temporary.write_text(str(value), encoding="utf-8")
    os.replace(temporary, directory / GENERATION_NAME)


def _live_tokens(directory: Path) -> set[str]:
    """Tokens of live entries; entries of dead pids are removed. Raises OSError."""
    live: set[str] = set()
    for name in os.listdir(directory):
        if not (name.startswith(ENTRY_PREFIX) and name.endswith(".json")):
            continue
        path = directory / name
        token = name[len(ENTRY_PREFIX):-len(".json")]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            pid = int(data.get("pid", 0))
        except FileNotFoundError:
            continue
        except (ValueError, TypeError, AttributeError):
            # A torn or foreign entry is kept and counted: conservative.
            live.add(token)
            continue
        if _pid_alive(pid):
            live.add(token)
        else:
            path.unlink(missing_ok=True)
    return live


@dataclass(frozen=True)
class RegistrySnapshot:
    generation: int
    live_tokens: frozenset[str]


def read_registry(directory: Path) -> RegistrySnapshot:
    """The current generation and live entries. Raises OSError/ValueError."""
    with _RegistryLock(directory):
        return RegistrySnapshot(_read_generation(directory), frozenset(_live_tokens(directory)))


@dataclass
class TurnRegistration:
    directory: Path
    token: str
    pid: int
    role: str | None
    generation: int
    alone_at_registration: bool
    released: bool = False

    @property
    def entry_path(self) -> Path:
        return self.directory / f"{ENTRY_PREFIX}{self.token}.json"

    def attribution_problem(self) -> str | None:
        """None when this turn may claim an agy log; else the reason it may not."""
        if not self.alone_at_registration:
            return OVERLAP_REASON
        try:
            snapshot = read_registry(self.directory)
        except (OSError, ValueError) as exc:
            return f"attribution unavailable: agy turn registry unreadable ({exc})"
        if snapshot.generation != self.generation or snapshot.live_tokens != {self.token}:
            return OVERLAP_REASON
        return None

    def release(self) -> None:
        """Remove this turn's entry; raises OSError on failure."""
        if self.released:
            return
        with _RegistryLock(self.directory):
            self.entry_path.unlink(missing_ok=True)
        self.released = True


def register_turn(directory: Path, *, role: str | None) -> TurnRegistration:
    """Register one agy turn before spawn; raise when that is impossible.

    The caller must not launch agy when this raises.
    """
    token = secrets.token_hex(16)
    try:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _RegistryLock(directory):
            others = _live_tokens(directory)
            generation = _read_generation(directory) + 1
            entry = directory / f"{ENTRY_PREFIX}{token}.json"
            temporary = directory / f".{ENTRY_PREFIX}{token}.tmp"
            temporary.write_text(
                json.dumps({"pid": os.getpid(), "token": token, "role": role, "created": time.time()}),
                encoding="utf-8",
            )
            os.replace(temporary, entry)
            try:
                _write_generation(directory, generation)
            except OSError:
                entry.unlink(missing_ok=True)
                raise
    except (OSError, ValueError) as exc:
        raise AntigravityTurnRegistryUnavailable(
            f"cannot register the agy turn in {directory}: {exc}; agy was not launched"
        ) from exc
    return TurnRegistration(
        directory=directory,
        token=token,
        pid=os.getpid(),
        role=role,
        generation=generation,
        alone_at_registration=not others,
    )
