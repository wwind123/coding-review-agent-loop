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
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

# Files copied from the operator's agy directory: what agy needs to start a
# headless turn with the operator's account and settings.
PRIVATE_HOME_COPIED_FILES = ("antigravity-oauth-token", "installation_id", "settings.json")
AGY_STATE_RELATIVE = Path(".gemini") / "antigravity-cli"


@dataclass(frozen=True)
class PrivateAgyHome:
    home: Path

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
        shutil.rmtree(self.home, ignore_errors=True)


def prepare_private_agy_home(shared_state_dir: Path, parent: Path | None = None) -> PrivateAgyHome:
    """Create a private HOME holding copies of the operator's agy start files.

    Raises ``OSError`` when the directory or a copy cannot be made; the
    caller refuses to launch rather than fall back to the shared state.
    """
    from ..scratch import make_private_dirs, scratch_root

    base = make_private_dirs(parent or scratch_root() / "agy-home")
    home = Path(tempfile.mkdtemp(prefix="turn-", dir=base))
    try:
        os.chmod(home, 0o700)
        private = PrivateAgyHome(home)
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
        raise
    return private
