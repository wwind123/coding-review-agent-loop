"""Antigravity (agy) model catalog: parse, resolve and cache per run (#2251).

agy accepts only an exact display label on ``--model`` and renames labels
without notice, while its stable model ids (``gemini-4-hydrogen-high``) stay
fixed.  Each configured chain entry may therefore be an id, an exact label,
or a label differing only in case or whitespace from exactly one catalog row.
The entry is resolved against ``agy models`` before agy is invoked and the
label agy currently prints is passed.  An entry that matches nothing is
reported with the closest current ids and labels.  While no catalog has
loaded, configured strings pass through unchanged (the pre-#2251 behaviour);
a failed query is retried once per run (#2254).

The configured entry stays the model identity everywhere (quota groups,
invalid-model memory, ``model_used``, usage, signatures); the resolved label
only reaches agy's argv and one resolution log line.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import re
import threading
from typing import TYPE_CHECKING, Literal

from ..logging import log
from ..runner import strip_ansi
from .. import workdir_claims

if TYPE_CHECKING:
    from ..config import AgentLoopConfig
    from ..runner import Runner

# Whole-command bound for one ``agy models`` query.
CATALOG_QUERY_TIMEOUT_SECONDS = 60
# One query plus one retry after a failure, per cache (#2254).
MAX_CATALOG_QUERIES = 2
MAX_CLOSE_CANDIDATES = 5
CLOSE_MATCH_CUTOFF = 0.5
MAX_LISTED_ROWS = 10

_STATUS = "fetching available models..."
_HEADERS = {"models", "available models", "available model", "name", "model"}
# agy 1.1.22+ prints ``<id><TAB><label>``; earlier two-column builds padded
# with spaces.  A single space never separates columns: legacy one-column
# labels contain single spaces.
_ROW_RE = re.compile(
    r"(?P<slug>[a-z0-9][a-z0-9._-]*)(?:[ \t]*\t[ \t]*|[ \t]{2,})(?P<label>\S.*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class CatalogRow:
    """One ``agy models`` row; ``model_id`` is None for a legacy label-only row."""

    model_id: str | None
    label: str

    def describe(self) -> str:
        return f"{self.model_id} = {self.label}" if self.model_id else self.label


@dataclass(frozen=True)
class AntigravityModelCatalog:
    rows: tuple[CatalogRow, ...]

    def names(self) -> set[str]:
        """Every id and label (the flat set ``discover_models`` returns)."""
        out: set[str] = set()
        for row in self.rows:
            out.add(row.label)
            if row.model_id:
                out.add(row.model_id)
        return out


def parse_model_catalog_rows(raw: str) -> tuple[CatalogRow, ...]:
    """Rows of the human-readable ``agy models`` output, in printed order."""
    rows: list[CatalogRow] = []
    seen: set[CatalogRow] = set()
    for line in strip_ansi(raw).splitlines():
        value = line.strip().lstrip("-*• ").strip()
        if not value or set(value) <= {"-", "=", "_"}:
            continue
        lowered = value.lower().rstrip(":")
        if _STATUS in lowered:
            # PTY capture normalizes carriage-return spinner updates away, so
            # the final status frame can be joined directly to the first row.
            value = value[lowered.rfind(_STATUS) + len(_STATUS) :].strip()
            if not value:
                continue
            lowered = value.lower().rstrip(":")
        if lowered in _HEADERS:
            continue
        if lowered.startswith(("error:", "warning:", "usage:", "command:")):
            continue
        match = _ROW_RE.fullmatch(value)
        row = (
            CatalogRow(match.group("slug"), match.group("label").strip())
            if match is not None
            else CatalogRow(None, value)
        )
        if row not in seen:
            seen.add(row)
            rows.append(row)
    return tuple(rows)


ResolutionOutcome = Literal["exact-id", "exact-label", "normalized-label", "unknown", "ambiguous"]


@dataclass(frozen=True)
class ModelResolution:
    entry: str
    outcome: ResolutionOutcome
    # The value to pass to ``agy --model``; the entry itself when unresolved.
    argument: str
    candidates: tuple[str, ...] = ()

    @property
    def resolved(self) -> bool:
        return self.outcome in {"exact-id", "exact-label", "normalized-label"}


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def _candidates(catalog: AntigravityModelCatalog, entry: str) -> tuple[str, ...]:
    by_key: dict[str, list[CatalogRow]] = {}
    for row in catalog.rows:
        for name in (row.label, row.model_id):
            if name:
                by_key.setdefault(_normalized(name), []).append(row)
    close = difflib.get_close_matches(
        _normalized(entry), list(by_key), n=len(by_key), cutoff=CLOSE_MATCH_CUTOFF
    )
    picked: list[str] = []
    for key in close:
        for row in by_key[key]:
            text = row.describe()
            if text not in picked:
                picked.append(text)
        if len(picked) >= MAX_CLOSE_CANDIDATES:
            break
    if picked:
        return tuple(picked[:MAX_CLOSE_CANDIDATES])
    return tuple(row.describe() for row in catalog.rows[:MAX_LISTED_ROWS])


def resolve_antigravity_model(catalog: AntigravityModelCatalog, entry: str) -> ModelResolution:
    """Resolve ``entry`` by exact id, exact label, then a unique normalized match.

    Never guesses across version or tier: only case and whitespace differ in
    a normalized match, and a form that matches several rows is ambiguous.
    """
    for row in catalog.rows:
        if row.model_id and row.model_id == entry:
            return ModelResolution(entry, "exact-id", row.label or row.model_id)
    for row in catalog.rows:
        if row.label == entry:
            return ModelResolution(entry, "exact-label", entry)
    key = _normalized(entry)
    matches = list(
        dict.fromkeys(
            row
            for row in catalog.rows
            if _normalized(row.label) == key or (row.model_id and _normalized(row.model_id) == key)
        )
    )
    if len(matches) == 1:
        return ModelResolution(entry, "normalized-label", matches[0].label)
    outcome: ResolutionOutcome = "ambiguous" if matches else "unknown"
    candidates = (
        tuple(row.describe() for row in matches) if matches else _candidates(catalog, entry)
    )
    return ModelResolution(entry, outcome, entry, candidates)


def candidate_list(resolution: ModelResolution) -> str:
    return ", ".join(resolution.candidates) or "(none)"


def catalog_rejection_message(entry: str, resolution: ModelResolution) -> str:
    """The single candidate-bearing diagnostic for an unknown or ambiguous entry."""
    problem = (
        "matches more than one agy models entry"
        if resolution.outcome == "ambiguous"
        else "is not offered by agy models"
    )
    return f'Antigravity model "{entry}" {problem}; closest current models: {candidate_list(resolution)}'


# --- per-run cache ------------------------------------------------------------


@dataclass
class AntigravityCatalogCache:
    """One lazily queried catalog, kept once loaded.

    A failed query is retried by a later ``get``, up to ``MAX_CATALOG_QUERIES``
    queries in all; after that the failure is final for this cache (#2254).
    """

    _lock: threading.Lock = field(default_factory=threading.Lock)
    _queries: int = 0  # finished queries
    catalog: AntigravityModelCatalog | None = None
    reason: str = ""
    _logged: set[str] = field(default_factory=set)
    _log_lock: threading.Lock = field(default_factory=threading.Lock)

    def get(self, runner: "Runner", config: "AgentLoopConfig") -> AntigravityModelCatalog | None:
        # The lock is held while a query runs, so concurrent turns share one
        # call.  The counter moves only when a query finishes: a caller that
        # waited on a failing query sees it changed and shares that failure
        # instead of spending the retry at once.
        queries_seen = self._queries
        with self._lock:
            if (
                self.catalog is None
                and self._queries == queries_seen
                and self._queries < MAX_CATALOG_QUERIES
            ):
                try:
                    self.catalog, self.reason = query_antigravity_model_catalog(runner, config)
                except Exception as exc:  # never fail a turn on the catalog
                    self.catalog, self.reason = None, str(exc) or type(exc).__name__
                self._queries += 1
                if self.catalog is None:
                    outlook = (
                        "; will retry the query once"
                        if self._queries < MAX_CATALOG_QUERIES
                        else " for the rest of this run"
                    )
                    log(
                        config,
                        f"Antigravity model catalog unavailable ({_one_line(self.reason)}); "
                        f"passing configured model names to agy unchanged{outlook}",
                    )
            return self.catalog

    def log_once(self, config: "AgentLoopConfig", key: str, message: str) -> None:
        with self._log_lock:
            if key in self._logged:
                return
            self._logged.add(key)
        log(config, message)


def _one_line(text: str, limit: int = 300) -> str:
    lines = [line.strip() for line in strip_ansi(text or "").splitlines() if line.strip()]
    first = lines[0] if lines else "no detail"
    return first if len(first) <= limit else first[: limit - 3] + "..."


def query_antigravity_model_catalog(
    runner: "Runner", config: "AgentLoopConfig"
) -> tuple[AntigravityModelCatalog | None, str]:
    """Run ``agy models`` once (private HOME); tests replace this seam."""
    from .antigravity import AntigravityBackend

    rows, detail = AntigravityBackend().discover_model_catalog(
        runner, config, timeout_seconds=CATALOG_QUERY_TIMEOUT_SECONDS
    )
    if rows is None:
        return None, detail
    return AntigravityModelCatalog(rows), ""


_run_caches: dict[tuple[str, str], AntigravityCatalogCache] = {}
_run_caches_lock = threading.Lock()


def _command_key(config: "AgentLoopConfig") -> str:
    from .antigravity_structured import _capability_cache_key

    return _capability_cache_key(config)


def antigravity_model_catalog_for_current_run(
    config: "AgentLoopConfig", *, local: AntigravityCatalogCache | None = None
) -> AntigravityCatalogCache:
    """The run-owned cache, else ``local``, else a fresh one-call holder.

    With a ``workdir_claims`` owner the cache is keyed by the run and the agy
    command and is dropped by a run finalizer, like the quota memory.
    """
    owner = workdir_claims.current_claim_owner()
    if owner is None:
        return local if local is not None else AntigravityCatalogCache()
    key = (owner.run_id, _command_key(config))
    with _run_caches_lock:
        cache = _run_caches.get(key)
        if cache is None:
            cache = AntigravityCatalogCache()
            _run_caches[key] = cache
            run_id = owner.run_id

            def _drop() -> None:
                with _run_caches_lock:
                    for stale in [k for k in _run_caches if k[0] == run_id]:
                        _run_caches.pop(stale, None)

            workdir_claims.register_run_finalizer("antigravity-model-catalog", _drop)
    return cache


def resolve_configured_model(
    runner: "Runner",
    config: "AgentLoopConfig",
    entry: str,
    *,
    cache: AntigravityCatalogCache,
) -> ModelResolution | None:
    """Resolve ``entry`` through ``cache``; None when the catalog is unavailable.

    Logs the resolution once per cache when the argument differs from the entry.
    """
    catalog = cache.get(runner, config)
    if catalog is None:
        return None
    resolution = resolve_antigravity_model(catalog, entry)
    if resolution.resolved and resolution.argument != entry:
        cache.log_once(
            config,
            f"resolved:{entry}",
            f'Antigravity model "{entry}" resolved to "{resolution.argument}" via agy models',
        )
    return resolution
