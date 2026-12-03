"""A private, per-turn agy state directory for lock-free turns (#2220).

agy rewrites ``$HOME/.gemini/antigravity-cli/settings.json`` on its own at
start-up (it drops values it no longer accepts, for example
``agentMode: "auto"``) and keeps conversations, logs and other state beside
it.  A turn that passes its policy per run with ``--settings`` takes no
settings lock, so it must not let agy touch the operator's real settings
file at all.  Such a turn therefore runs agy with ``HOME`` pointing at a
private directory that holds copies (never links) of the files agy needs to
start: its credentials, its installation id and the operator's
``settings.json``.  agy may rewrite or extend those copies freely; the
operator's files stay byte-for-byte unchanged, and the directory is removed
after the turn.

The private log directory holds only this turn's agy log, which the
post-exit quota lookup reads instead of the shared one.

Stale homes (#2222): the owner holds an exclusive ``flock`` on
``.owner.lock`` inside its home for as long as it needs the directory.  The
kernel drops that lock when the process dies, even on SIGKILL, and no lock
survives a reboot.  The lock file is created under a unique temporary name,
locked, and only then renamed to ``.owner.lock``, so the published name
always refers to a locked inode while its owner is alive; credentials are
copied only after publication.  Each new preparation first sweeps the base:
it removes ``turn-*`` homes whose lock can be taken (dead owner) and homes
with no lock file that are older than :data:`LEGACY_GRACE_SECONDS`, and
never touches a live, symlinked, non-directory or foreign-owned entry.
"""

from __future__ import annotations

import os
import secrets
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

try:  # POSIX only; without fcntl the sweep is a no-op and homes are unlocked.
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX hosts
    fcntl = None  # type: ignore[assignment]

# Files copied from the operator's agy directory: what agy needs to start a
# headless turn with the operator's account and settings.
PRIVATE_HOME_COPIED_FILES = ("antigravity-oauth-token", "installation_id", "settings.json")
# The copies that are credentials; a kept home drops them at once (#2222).
PRIVATE_HOME_CREDENTIAL_FILES = ("antigravity-oauth-token", "installation_id")
AGY_STATE_RELATIVE = Path(".gemini") / "antigravity-cli"
OWNER_LOCK_NAME = ".owner.lock"
HOME_PREFIX = "turn-"
# A home with no owner lock (the #2220 layout, or one interrupted before its
# lock was published) is removed only after this age: far above any turn
# bound, and a home still being prepared is seconds old.
LEGACY_GRACE_SECONDS = 24 * 60 * 60


@dataclass
class SweepReport:
    removed: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)


@dataclass(eq=False)
class PrivateAgyHome:
    home: Path
    # The descriptor holding the owner flock; None once released or when
    # fcntl is unavailable.  It is not inheritable, so agy never holds it.
    owner_fd: int | None = None

    @property
    def state_dir(self) -> Path:
        return self.home / AGY_STATE_RELATIVE

    @property
    def log_dir(self) -> Path:
        return self.state_dir / "log"

    def environment(self) -> dict[str, str]:
        """The child environment overrides for this private HOME."""
        return {
            "HOME": str(self.home),
            # A fresh state directory has no update timestamp; never let a
            # review turn start agy's self-updater.
            "AGY_CLI_DISABLE_AUTO_UPDATE": "true",
        }

    def remove(self) -> None:
        """Remove the home, then release its owner lock (idempotent)."""
        try:
            shutil.rmtree(self.home, ignore_errors=True)
        finally:
            self._release_owner_lock()

    def release_credentials(self) -> list[str]:
        """Delete the copied credential files, keeping the log and settings.

        The owner lock stays held: a kept home is still read by this turn,
        so it is released only when the process exits, and a later sweep
        then removes the directory.  Returns one problem per failed removal.
        """
        problems: list[str] = []
        for name in PRIVATE_HOME_CREDENTIAL_FILES:
            try:
                (self.state_dir / name).unlink(missing_ok=True)
            except OSError as exc:
                problems.append(f"{name}: {exc}")
        return problems

    def _release_owner_lock(self) -> None:
        fd, self.owner_fd = self.owner_fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass


def _publish_owner_lock(home: Path, on_open) -> int | None:
    """Create, lock, then rename the owner lock into place; return its fd."""
    if fcntl is None:
        return None
    temporary = home / f"{OWNER_LOCK_NAME}.tmp-{secrets.token_hex(8)}"
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    on_open(fd)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # The held lock moves with the inode, so the published name is locked.
    os.rename(temporary, home / OWNER_LOCK_NAME)
    return fd


def sweep_stale_private_agy_homes(
    base: Path, *, now: float | None = None, legacy_grace_seconds: float = LEGACY_GRACE_SECONDS
) -> SweepReport:
    """Remove stale ``turn-*`` homes under ``base``; never raises ``OSError``.

    A home is stale when its owner lock can be taken without blocking (its
    owner is dead) or, with no owner lock, when it is older than the grace
    period.  Symlinks, non-directories, other names and entries owned by
    another uid are skipped.
    """
    report = SweepReport()
    if fcntl is None:
        return report
    current = time.time() if now is None else now
    try:
        entries = list(os.scandir(base))
    except OSError:
        return report
    uid = os.getuid()
    for entry in entries:
        name = entry.name
        try:
            if not name.startswith(HOME_PREFIX):
                report.skipped.append((name, "not a turn home"))
                continue
            if not entry.is_dir(follow_symlinks=False):
                report.skipped.append((name, "not a directory"))
                continue
            info = entry.stat(follow_symlinks=False)
            if info.st_uid != uid:
                report.skipped.append((name, "foreign owner"))
                continue
            path = Path(entry.path)
            try:
                fd = os.open(path / OWNER_LOCK_NAME, os.O_RDWR | os.O_NOFOLLOW)
            except FileNotFoundError:
                if current - info.st_mtime > legacy_grace_seconds:
                    shutil.rmtree(path, ignore_errors=True)
                    report.removed.append(name)
                else:
                    report.skipped.append((name, "no owner lock; within grace period"))
                continue
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    report.skipped.append((name, "owner alive"))
                    continue
                shutil.rmtree(path, ignore_errors=True)
                report.removed.append(name)
            finally:
                os.close(fd)
        except OSError as exc:
            report.skipped.append((name, f"error: {exc}"))
    return report


def prepare_private_agy_home(shared_state_dir: Path, parent: Path | None = None) -> PrivateAgyHome:
    """Create a private HOME holding copies of the operator's agy start files.

    Raises ``OSError`` when the directory or a copy cannot be made; the
    caller refuses to launch rather than fall back to the shared state.
    """
    from ..scratch import make_private_dirs, scratch_root

    base = make_private_dirs(parent or scratch_root() / "agy-home")
    try:
        # Best effort: a sweep problem never fails or blocks this turn.
        sweep_stale_private_agy_homes(base)
    except Exception:
        pass
    home = Path(tempfile.mkdtemp(prefix=HOME_PREFIX, dir=base))
    owner_fd: int | None = None

    def opened(fd: int) -> None:
        nonlocal owner_fd
        owner_fd = fd

    try:
        os.chmod(home, 0o700)
        _publish_owner_lock(home, opened)
        private = PrivateAgyHome(home, owner_fd)
        private.log_dir.mkdir(parents=True, mode=0o700)
        for name in PRIVATE_HOME_COPIED_FILES:
            source = shared_state_dir / name
            if not source.is_file():
                continue
            target = private.state_dir / name
            # A byte copy: agy's later rewrites of the copy never reach the
            # operator's file.
            shutil.copyfile(source, target)
            os.chmod(target, 0o600)
    except BaseException:
        shutil.rmtree(home, ignore_errors=True)
        if owner_fd is not None:
            try:
                os.close(owner_fd)
            except OSError:
                pass
        raise
    return private
