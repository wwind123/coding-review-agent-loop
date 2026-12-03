"""Shared response validation and envelope primitives."""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from .errors import AgentLoopError
from .protocol_markers import sanitize_historical_text, scan_reserved_markers, strip_known_host_footer


# Preserve the existing diagnostic channel across the ownership move.
_logger = logging.getLogger("coding_review_agent_loop.protocol")

PUBLIC_RESPONSE_MARKER = "=== AGENT_LOOP_PUBLIC_RESPONSE_BELOW ==="

# Tool-owned pending-acknowledgement item; unresolved_items re-exports it (#2026).
HUMAN_REQUIREMENTS_ACK_ITEM_ID = "item-human-requirements-acknowledgement"

HUMAN_REQUIREMENTS_ADDRESSED_MARKER = "<!-- HUMAN_REQUIREMENTS_ADDRESSED -->"

PLAN_STATE_RE = re.compile(r"<!--\s*AGENT_PLAN_STATE:\s*(approved|blocking)\s*-->", re.I)

HUMAN_REQUIREMENTS_RESOLVED_RE = re.compile(
    r"<!--\s*HUMAN_REQUIREMENTS_RESOLVED\s*-->",
    re.I,
)

HUMAN_REQUIREMENTS_ADDRESSED_RE = re.compile(
    re.escape(HUMAN_REQUIREMENTS_ADDRESSED_MARKER),
    re.I,
)

def _followup_heading_re(title: str) -> re.Pattern[str]:
    title_with_punctuation = rf"{title}[:.]?"
    return re.compile(
        rf"^\s*#{{2,6}}\s+"
        rf"(?:{title_with_punctuation}|\*\*{title}\*\*[:.]?|\*\*{title_with_punctuation}\*\*)"
        rf"\s*$",
        re.I,
    )

HUMAN_REQUIREMENTS_HEADING_RE = _followup_heading_re(r"human requirements")

ANY_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")

HTML_COMMENT_RE = re.compile(r"^\s*<!--.*-->\s*$")

SIGNATURE_RE = re.compile(r"^\s*--\s+\S")

# One line, matched per line (no re.M): the standalone human signature (#2028).
HUMAN_SIGNATURE_LINE_RE = re.compile(r"^\s*--\s*Human Reviewer\s*$", re.I)


def signed_body_shape_problem(text: str) -> str | None:
    """Why a complete body is not a well-shaped human-signed body, or ``None``.

    Shared by the signed-requirement parser and the evidence waiver (#2028):
    the last non-blank line must be the standalone human signature, no earlier
    line may be a human or agent/tool signature line, and the body may carry
    no reserved protocol marker and no ``<!--``.
    """
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines or not HUMAN_SIGNATURE_LINE_RE.match(lines[-1]):
        return "content follows the standalone -- Human Reviewer signature"
    for line in lines[:-1]:
        if HUMAN_SIGNATURE_LINE_RE.match(line):
            return "the comment carries more than one human signature line"
        if SIGNATURE_RE.match(line):
            return "the comment carries an agent or tool signature line"
    if scan_reserved_markers(text) or "<!--" in text:
        return "the comment carries a reserved protocol marker or record span"
    return None


_signed_shape_rejections_logged: set[tuple[str, str]] = set()
# Canonical body digests already reported on any channel (loader log or record diagnostic).
_signed_shape_reported_digests: set[str] = set()


def reset_signed_shape_rejection_log() -> None:
    """Forget which signed-shape rejections were already logged (tests, new runs)."""
    _signed_shape_rejections_logged.clear()
    _signed_shape_reported_digests.clear()


def _signed_shape_digest(body: str) -> str:
    """One digest per comment body across the raw, CRLF and host-footer projections."""
    import hashlib

    canonical, _footered = strip_known_host_footer(body.replace("\r\n", "\n"))
    return hashlib.sha256(canonical.strip().encode("utf-8")).hexdigest()


def claim_signed_shape_report(body: str) -> bool:
    """True only the first time any channel reports this body's shape rejection (#2028)."""
    digest = _signed_shape_digest(body)
    if digest in _signed_shape_reported_digests:
        return False
    _signed_shape_reported_digests.add(digest)
    return True


def log_signed_shape_rejection(
    source_type: str, locator: str | None, body: str, reason: str
) -> None:
    """Warn once per (locator, body digest) that a signed body stopped counting."""
    digest = _signed_shape_digest(body)
    key = (locator or "no-locator", digest)
    if key in _signed_shape_rejections_logged:
        return
    _signed_shape_rejections_logged.add(key)
    _signed_shape_reported_digests.add(digest)
    _logger.warning(
        "%s %s no longer counts as a signed human requirement: %s "
        "(the standalone -- Human Reviewer signature must be the last line, with no "
        "other signature line, protocol marker or HTML comment)",
        source_type,
        key[0],
        reason,
    )

BULLET_RE = re.compile(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)(?P<text>.+?)\s*$")

HUMAN_REQUIREMENT_STABLE_ID_RE = re.compile(r"^hr-[0-9a-f]{64}$", re.I)

# Ledger item IDs (owned here so the disposition partition shares the parser's rule).
ITEM_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

# Optional keyword shape for live validation: (carried IDs, carried alias IDs).
CarriedItemIds = tuple[frozenset[str], frozenset[str]]


def normalized_disposition_item_id(entry: object) -> str | None:
    """The item ID a disposition parser would read from ``entry``, else None.

    Mirrors ``_expect_item_id``: a JSON object whose ``item_id`` is a string
    that, stripped, is non-empty and matches ``ITEM_ID_RE``.  Any other shape
    yields None so the caller keeps the entry and the parser's own shape error
    fires exactly as before (#2100).
    """
    if not isinstance(entry, dict):
        return None
    value = entry.get("item_id")
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if not normalized or not ITEM_ID_RE.fullmatch(normalized):
        return None
    return normalized


def partition_raw_dispositions(
    raw_entries: object,
    carried_ids: frozenset[str] | set[str],
    alias_ids: frozenset[str] | set[str] = frozenset(),
) -> tuple[object, tuple[str, ...]]:
    """Split a raw disposition array into kept entries and dropped IDs (#2100).

    Runs on the raw JSON array before ``_expect_disposition_list``, so every
    parser-derived per-entry record (and its array index) is produced only for
    kept entries.  An entry is dropped only when its normalized ``item_id`` is
    well formed and is neither a carried ID nor a carried alias.  Malformed
    entries and non-arrays are kept for the parser to reject as today.  There
    is no count or length bound, and this never raises.  Dropped IDs are
    deduplicated and sorted.
    """
    if not isinstance(raw_entries, list):
        return raw_entries, ()
    allowed = set(carried_ids) | set(alias_ids)
    kept: list[object] = []
    dropped: set[str] = set()
    for entry in raw_entries:
        item_id = normalized_disposition_item_id(entry)
        if item_id is not None and item_id not in allowed:
            dropped.add(item_id)
            continue
        kept.append(entry)
    return kept, tuple(sorted(dropped))


PARSE_DEGRADATION_FIELD_CHARS = 200

PARSE_DEGRADATION_PREVIEW_CHARS = 120

PARSE_DEGRADATION_OUTCOMES = frozenset(
    {
        "normalized-to-changed",
        "degraded-to-undetermined",
        "claim-dropped",
        # A future follow-up filing claim that is kept but not counted (#2208).
        "claim-not-counted",
        "citation-dropped",
        "citations-decoded-from-string",
    }
)

# Records beyond this count are summarized rather than rendered; the
# rendering module re-exports it under the same name.
PARSE_DEGRADATION_RENDER_LIMIT = 8

def _bounded_single_line(text: str, limit: int) -> str:
    # Records are rendered into round comments, so no angle bracket survives:
    # an HTML comment opener can never reach a body as a protocol record.
    flattened = " ".join(
        sanitize_historical_text(text)
        .replace("`", "'")
        .replace("<", "\u2039")
        .replace(">", "\u203a")
        .split()
    )
    if len(flattened) <= limit:
        return flattened
    return flattened[:limit] + "\u2026"

@dataclass(frozen=True)
class ParseDegradation:
    """A bounded, parser-derived record of one degraded element (#924).

    Records are produced only by parser code from the element it reads; no
    agent schema carries them, so an agent can never author one.
    """

    element_path: str
    rule: str
    observed_preview: str
    outcome: str

    @classmethod
    def build(cls, *, element_path: str, rule: str, observed: object, outcome: str) -> "ParseDegradation":
        observed_text = observed if isinstance(observed, str) else json.dumps(observed, sort_keys=True, default=str)
        if not observed_text.strip():
            # A blank observation renders as its JSON literal, so the record
            # still decodes on resume (#2208).
            observed_text = json.dumps(observed_text)
        return cls(
            element_path=_bounded_single_line(element_path, PARSE_DEGRADATION_FIELD_CHARS),
            rule=_bounded_single_line(rule, PARSE_DEGRADATION_FIELD_CHARS),
            observed_preview=_bounded_single_line(observed_text, PARSE_DEGRADATION_PREVIEW_CHARS),
            outcome=_bounded_single_line(outcome, PARSE_DEGRADATION_FIELD_CHARS),
        )

    def to_payload(self) -> dict[str, str]:
        return {
            "element_path": sanitize_historical_text(self.element_path),
            "rule": sanitize_historical_text(self.rule),
            "observed_preview": sanitize_historical_text(self.observed_preview),
            "outcome": sanitize_historical_text(self.outcome),
        }

def parse_degradation_payload(value: object) -> ParseDegradation:
    """Strictly decode one orchestrator-written record for metadata rehydration."""
    if not isinstance(value, Mapping) or set(value) != {"element_path", "rule", "observed_preview", "outcome"}:
        raise AgentLoopError("Parse degradation record must have exactly the documented keys.")
    fields: dict[str, str] = {}
    for key, limit in (
        ("element_path", PARSE_DEGRADATION_FIELD_CHARS),
        ("rule", PARSE_DEGRADATION_FIELD_CHARS),
        ("observed_preview", PARSE_DEGRADATION_PREVIEW_CHARS),
        ("outcome", PARSE_DEGRADATION_FIELD_CHARS),
    ):
        item = value[key]
        if not isinstance(item, str) or not item.strip() or len(item) > limit + 1:
            raise AgentLoopError(f"Parse degradation record field {key} is invalid.")
        fields[key] = _bounded_single_line(item, limit)
    if fields["outcome"] not in PARSE_DEGRADATION_OUTCOMES:
        raise AgentLoopError("Parse degradation record outcome is invalid.")
    return ParseDegradation(**fields)

@dataclass(frozen=True)
class TestObservationCitation:
    """A historical/display citation for a broker or parent test receipt.

    Fresh risk-matrix evidence is never selected with this type.  It remains
    readable for already-published comments and for the ordinary test-report
    display channel, while the deterministic builder creates authoritative
    citations from invocation-local execution handles.
    """

    command: str
    receipt_id: str
    claim: str

@dataclass(frozen=True)
class ParsedHumanRequirementsAcknowledgement:
    marker_present: bool
    section_present: bool
    addressed_ids: tuple[str, ...]
    section_text: str

def _normalize_requirement_label(text: str) -> str:
    stable = HUMAN_REQUIREMENT_STABLE_ID_RE.fullmatch(text.strip())
    if stable:
        return stable.group(0).lower()
    legacy = re.fullmatch(r"\s*Requirement\s+(\d+)\s*", text, re.I)
    if not legacy:
        raise AgentLoopError(
            f"Invalid human requirement label: {text}. Only exact surfaced signed labels like "
            "`hr-<64 hexadecimal characters>` are valid; issue acceptance criteria, reviewer item IDs, reviewer "
            "comments, and arbitrary labels are not signed human requirements."
        )
    return f"Requirement {legacy.group(1)}"

def parse_human_requirements_acknowledgement(text: str) -> ParsedHumanRequirementsAcknowledgement:
    marker_present = bool(HUMAN_REQUIREMENTS_ADDRESSED_RE.search(text))
    section_present = False
    section_lines: list[str] = []
    addressed_ids: list[str] = []
    active = False

    for line in text.splitlines():
        if HUMAN_REQUIREMENTS_HEADING_RE.match(line):
            section_present = True
            active = True
            continue
        if not active:
            continue
        if ANY_HEADING_RE.match(line) or HTML_COMMENT_RE.match(line) or SIGNATURE_RE.match(line):
            active = False
            continue
        section_lines.append(line)
        bullet = BULLET_RE.match(line)
        if not bullet:
            continue
        for match in re.finditer(
            r"\b(?:Requirement\s+)?hr-[0-9a-f]{64}\b|\bRequirement\s+\d+\b",
            bullet.group("text"),
            re.I,
        ):
            label = match.group(0)
            stable = re.search(r"hr-[0-9a-f]{64}", label, re.I)
            addressed_ids.append(
                _normalize_requirement_label(stable.group(0) if stable else label)
            )

    return ParsedHumanRequirementsAcknowledgement(
        marker_present=marker_present,
        section_present=section_present,
        addressed_ids=tuple(addressed_ids),
        section_text="\n".join(section_lines).strip(),
    )

def _expect_object(value: object, *, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise AgentLoopError(f"{context} must be a JSON object.")
    return value

def _expect_exact_keys(
    value: dict[str, object],
    *,
    context: str,
    required: set[str],
    optional: set[str] = frozenset(),
) -> None:
    keys = set(value)
    missing = sorted(required - keys)
    if missing:
        raise AgentLoopError(f"{context} is missing required field(s): {', '.join(missing)}")
    unknown = sorted(keys - required - optional)
    if unknown:
        raise AgentLoopError(f"{context} has unknown field(s): {', '.join(unknown)}")


# Lenient agent-response key policy (#2114).  Unknown string-valued keys are
# dropped with a warning at opted-in agent-response sites, but these names
# (and any authority-looking name) always keep the strict unknown-field error.
PROTECTED_RESPONSE_KEY_NAMES = frozenset(
    {
        "schema_version",
        "kind",
        "state",
        "item_id",
        "id",
        "disposition",
        "requirement_id",
        "requirement_label",
        "pr_number",
        "head_sha",
        "head",
        "expected_head_sha",
        "risk_test_matrix_evidence",
        "evidence_requirement_ids",
        "evidence_row_ids",
        "evidence_citations",
        "matrix_identity",
        "identity",
        "receipt_id",
        "execution_ref",
        "dispatch_id",
        "dispatch_nonce",
        "nonce",
        "qualification",
        "workflow_run_id",
        "run_id",
        # Tool-stamped recommendation fields (#1333): rejected when nested.
        "topology_source",
        "recommendation_digest",
        "execution_strategy_contract_version",
    }
)
_AUTHORITY_KEY_RE = re.compile(r"agent_|signature|managed_ci|provenance|marker|nonce|dispatch", re.I)

RENAME_CONFLICT = "conflict"
RENAME_PREFER_CANONICAL = "prefer-canonical"

# Ordered alias -> canonical renames for an optional ``note`` (#2114).
NOTE_KEY_RENAMES: tuple[tuple[str, str, str], ...] = (
    ("reason", "note", RENAME_PREFER_CANONICAL),
    ("rationale", "note", RENAME_PREFER_CANONICAL),
)


# Semantic plan-patch operations write approved plan state verbatim, so every
# parser they reach stays strict (#2114).  Set only by ``strict_response_keys``.
_STRICT_RESPONSE_KEYS: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "strict_response_keys", default=False
)


@contextlib.contextmanager
def strict_response_keys():
    """Disable every #2114 leniency for parsers called inside this block."""
    token = _STRICT_RESPONSE_KEYS.set(True)
    try:
        yield
    finally:
        _STRICT_RESPONSE_KEYS.reset(token)


def response_keys_strict() -> bool:
    """True inside ``strict_response_keys`` (semantic plan-patch operations)."""
    return _STRICT_RESPONSE_KEYS.get()


def is_protected_response_key(name: object) -> bool:
    """True when an unknown key must never be dropped silently (#2114)."""
    if not isinstance(name, str):
        return True
    return (
        name in PROTECTED_RESPONSE_KEY_NAMES
        or name.strip().lower() in PROTECTED_RESPONSE_KEY_NAMES
        or "<" in name
        or ">" in name
        or _AUTHORITY_KEY_RE.search(name) is not None
    )


def _apply_key_renames(
    value: dict[str, object],
    *,
    context: str,
    renames: Collection[tuple[str, str, str]],
) -> dict[str, object]:
    """Return a copy with alias keys renamed to canonical keys (#2114).

    ``conflict`` rejects when the alias and canonical key are both present.
    ``prefer-canonical`` requires a string alias (a non-string one always
    rejects), renames it when the canonical key is absent, and otherwise
    keeps the canonical value and drops the alias with a warning.
    The input is never mutated.
    """
    result = dict(value)
    for alias, canonical, policy in renames:
        if alias not in result:
            continue
        if policy == RENAME_PREFER_CANONICAL and not isinstance(result[alias], str):
            # A prefer-canonical alias is only ever read as text, whether or
            # not the canonical key is present: a null or list value is never
            # renamed or dropped silently.
            raise AgentLoopError(
                f"{context}.{alias} must be a string to be read as `{canonical}`."
            )
        if canonical in result:
            if policy == RENAME_PREFER_CANONICAL:
                result.pop(alias)
                _logger.warning("%s: dropped field %s because %s is present", context, alias, canonical)
                continue
            raise AgentLoopError(
                f"{context} has both `{alias}` and `{canonical}`; use only `{canonical}`."
            )
        result = {(canonical if key == alias else key): entry for key, entry in result.items()}
        _logger.warning("%s: renamed field %s -> %s", context, alias, canonical)
    return result


def _expect_known_keys_lenient(
    value: dict[str, object],
    *,
    context: str,
    required: Collection[str],
    optional: Collection[str] = frozenset(),
    renames: Collection[tuple[str, str, str]] = (),
) -> dict[str, object]:
    """Lenient twin of ``_expect_exact_keys`` for agent-response sites (#2114).

    Applies ``renames``, raises the missing-required error, then drops each
    unknown key whose name is not protected and whose value is a string,
    logging a warning.  Any other unknown key raises the existing
    unknown-field error.  Returns a new dict; the input is never mutated, so
    stored response text and digests of it are unaffected.
    """
    known = set(required) | set(optional)
    if response_keys_strict():
        # Inside a semantic plan-patch operation: no rename, no drop.
        _expect_exact_keys(value, context=context, required=set(required), optional=set(optional))
        return dict(value)
    result = _apply_key_renames(
        value,
        context=context,
        renames=[rename for rename in renames if rename[0] not in known],
    )
    missing = sorted(set(required) - set(result))
    if missing:
        raise AgentLoopError(f"{context} is missing required field(s): {', '.join(missing)}")
    unknown = sorted(key for key in result if key not in known)
    strict = [key for key in unknown if is_protected_response_key(key) or not isinstance(result[key], str)]
    if strict:
        raise AgentLoopError(f"{context} has unknown field(s): {', '.join(strict)}")
    for key in unknown:
        _logger.warning("%s: dropped unknown field %s", context, key)
        result.pop(key)
    return result


def partition_item_id_buckets(
    buckets: Mapping[str, object],
    allowed: Collection[str],
) -> tuple[dict[str, object], tuple[str, ...]]:
    """Drop well-formed item IDs outside ``allowed`` from each bucket (#2114).

    Shared by the coder-response degradation path and the live coder
    follow-up validator.  Non-list buckets and non-string entries are kept for
    the parser to judge.  A dropped ID must take its notes, sub-items and
    dispute evidence with it; callers apply that rule.  Dropped IDs keep
    first-seen order without repeats.  Never raises.
    """
    allowed_set = set(allowed)
    kept: dict[str, object] = {}
    dropped: list[str] = []
    for name, values in buckets.items():
        if not isinstance(values, (list, tuple)):
            kept[name] = values
            continue
        kept_values = []
        for entry in values:
            if isinstance(entry, str) and entry not in allowed_set:
                if entry not in dropped:
                    dropped.append(entry)
                continue
            kept_values.append(entry)
        kept[name] = type(values)(kept_values) if isinstance(values, tuple) else kept_values
    return kept, tuple(dropped)


def _expect_int(value: object, *, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise AgentLoopError(f"{context} must be an integer.")
    return value

_INT_LIKE_STRING_RE = re.compile(r"^\s*#?(\d+)\s*$")


def _expect_int_like(value: object, *, context: str) -> int:
    """An integer, or a lossless digit string such as ``"77"`` or ``"#77"`` (#2109).

    Booleans, signs, decimals and any other text still raise the integer
    error; range rules (positive, non-null) stay with the caller.  A digit
    string too long for ``int()`` also gets the integer error (#2123).
    """
    if isinstance(value, str):
        match = _INT_LIKE_STRING_RE.fullmatch(value)
        if match is not None:
            try:
                converted = int(match.group(1))
            except ValueError:
                return _expect_int(value, context=context)
            _logger.warning("%s: converted digit string to integer %d", context, converted)
            return converted
    return _expect_int(value, context=context)

def _expect_bool(value: object, *, context: str) -> bool:
    if not isinstance(value, bool):
        raise AgentLoopError(f"{context} must be a boolean.")
    return value

def _expect_strict_string(value: object, *, context: str) -> str:
    """Exact non-empty string: identifiers, signed labels and envelope fields.

    No shape normalization, so a list-wrapped ID never becomes an ID (#2109).
    """
    if not isinstance(value, str):
        raise AgentLoopError(f"{context} must be a string.")
    normalized = value.strip()
    if not normalized:
        raise AgentLoopError(f"{context} must be a non-empty string.")
    return normalized


def _expect_non_empty_string(value: object, *, context: str) -> str:
    """Non-empty text; a one-element list of a string is unwrapped (#2109).

    Multi-element, empty and nested lists stay ambiguous and still raise, as do
    objects, numbers, booleans and null.  The unwrap happens on the parsed
    value only, never on stored response text.
    """
    if isinstance(value, list):
        if len(value) == 1 and isinstance(value[0], str):
            _logger.warning("%s: unwrapped single-element list to string", context)
            value = value[0]
        else:
            raise AgentLoopError(
                f"{context} must be a string; a one-element list of a string is "
                f"accepted, got a list of {len(value)} element(s)."
            )
    return _expect_strict_string(value, context=context)

def _flat_object_defect(value: Mapping[object, object]) -> tuple[str, str] | None:
    """Return `(key, description)` for the first value that cannot render losslessly.

    A renderable object is non-empty, has only non-empty string keys, and every
    value is a non-blank string or a non-empty list of non-blank strings.
    Anything else (nested objects, nested lists, numbers, booleans, null, empty
    strings, empty lists) would change meaning when rendered, so it is a defect.
    """
    if not value:
        return "", "an empty object"
    for key, child in value.items():
        if not isinstance(key, str) or not key.strip():
            return str(key), "a non-string or empty key"
        if isinstance(child, str):
            if not child.strip():
                return key, "an empty string"
            continue
        if isinstance(child, list):
            if not child:
                return key, "an empty list"
            for entry in child:
                if isinstance(entry, bool) or not isinstance(entry, str):
                    return key, "a list with a non-string entry"
                if not entry.strip():
                    return key, "a list with an empty string entry"
            continue
        if isinstance(child, Mapping):
            return key, "a nested object"
        if child is None:
            return key, "null"
        if isinstance(child, bool):
            return key, "a boolean"
        if isinstance(child, (int, float)):
            return key, "a number"
        return key, f"a {type(child).__name__} value"
    return None

def _render_flat_object(value: Mapping[object, object]) -> str:
    """Render an object already known to have no `_flat_object_defect`."""
    pairs: list[str] = []
    for key, child in value.items():
        text = child.strip() if isinstance(child, str) else ", ".join(
            entry.strip() for entry in child
        )
        pairs.append(f"{str(key).strip()}: {text}")
    return "; ".join(pairs)

def _flatten_labelled_object(value: Mapping[object, object], *, context: str) -> str:
    """Render a flat object item to text, or raise naming the offending key."""
    defect = _flat_object_defect(value)
    if defect is not None:
        key, description = defect
        raise AgentLoopError(
            f"{context} object item must contain only non-empty string or "
            f"string-list values; got {description} for key {key!r}."
        )
    return _render_flat_object(value)

def _expect_string_list(
    value: object,
    *,
    context: str,
    item_context: str,
    min_length: int = 0,
    flatten_object_items: bool = False,
    strict_shape: bool = False,
) -> tuple[str, ...]:
    if not strict_shape:
        # #2109: lossless outer-shape normalization on the parsed value only.
        if value is None and min_length == 0:
            _logger.warning("%s: normalized null to an empty list", context)
            value = []
        elif isinstance(value, str) and value.strip():
            _logger.warning("%s: wrapped a lone string as a one-item list", context)
            value = [value]
    if not isinstance(value, list):
        raise AgentLoopError(f"{context} must be a JSON array.")
    items: list[object] = []
    for index, item in enumerate(value):
        if flatten_object_items and isinstance(item, Mapping):
            # Opt-in for the architecture_impact list fields only (#1330):
            # flatten before validation so a structured item never needs a
            # model repair pass, and leave an audit line for the normalization.
            item = _flatten_labelled_object(item, context=f"{item_context} at index {index}")
            _logger.warning(
                "%s at index %d: flattened architecture-impact object item to text",
                item_context,
                index,
            )
        items.append(item)
    rendered = tuple(
        _expect_strict_string(item, context=f"{item_context} at index {index}")
        for index, item in enumerate(items)
    )
    if len(rendered) < min_length:
        raise AgentLoopError(f"{context} must contain at least {min_length} item(s).")
    return rendered

def _expect_optional_string_list(
    payload: dict[str, object],
    field_name: str,
    *,
    context: str,
    item_context: str,
    min_length: int = 0,
) -> tuple[str, ...]:
    value = payload.get(field_name, [])
    return _expect_string_list(
        value,
        context=context,
        item_context=item_context,
        min_length=min_length,
    )

def _extract_structured_response_object(text: str) -> dict[str, object] | None:
    stripped = text.strip()
    if not stripped:
        return None
    decoder = json.JSONDecoder()
    try:
        payload, end = decoder.raw_decode(stripped)
    except json.JSONDecodeError:
        return None
    if stripped[end:].strip():
        return None
    if not isinstance(payload, dict):
        return None
    return payload

def normalize_response_file_structured_text(text: str) -> tuple[str, str | None]:
    """Recover a public-response stdout marker only when it leaked at the front.

    The public response file is already authoritative, so the stdout filtering
    marker is invalid there.  This helper is intentionally narrow: it only strips
    a leading marker after whitespace when the remaining body begins like the
    required structured response.
    """
    stripped = text.lstrip()
    if not stripped.startswith(PUBLIC_RESPONSE_MARKER):
        return text, None
    remainder = stripped[len(PUBLIC_RESPONSE_MARKER) :].lstrip()
    if remainder.startswith("{"):
        return remainder, "leading-public-response-marker-recovered"
    return text, "leading-public-response-marker-not-recoverable"

def _extract_json_object_prefix(text: str) -> tuple[dict[str, object], str] | None:
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return None
    decoder = json.JSONDecoder()
    try:
        payload, end = decoder.raw_decode(stripped)
    except json.JSONDecodeError as exc:
        raise AgentLoopError("Structured response must begin with one top-level JSON object.") from exc
    if not isinstance(payload, dict):
        raise AgentLoopError("Structured response must begin with a JSON object.")
    return payload, stripped[end:]

def _consume_structured_footer_and_signature(
    *,
    payload: dict[str, object],
    trailing: str,
    state_re: re.Pattern[str],
    state_marker_name: str,
    context_label: str,
    allow_human_requirements_prefix: bool = False,
    allow_human_requirements_marker_after_footer: bool = False,
) -> dict[str, object]:
    trailing = trailing.lstrip()
    state_match = state_re.search(trailing)
    if state_match is None:
        raise AgentLoopError(
            f"{context_label} must place <!-- {state_marker_name}: approved|blocking --> after the JSON object."
        )

    before_footer = trailing[: state_match.start()].strip()
    if before_footer:
        if not allow_human_requirements_prefix:
            raise AgentLoopError(
                f"{context_label} may not include prose between the JSON object and the {state_marker_name} footer."
            )
        parsed_human_requirements = parse_human_requirements_acknowledgement(before_footer)
        if not parsed_human_requirements.marker_present or not parsed_human_requirements.section_present:
            raise AgentLoopError(
                f"{context_label} may only include a signed human requirements acknowledgement before the {state_marker_name} footer."
            )

    trailing = trailing[state_match.end() :].lstrip()
    if allow_human_requirements_marker_after_footer and HUMAN_REQUIREMENTS_RESOLVED_RE.match(trailing):
        marker_match = HUMAN_REQUIREMENTS_RESOLVED_RE.match(trailing)
        assert marker_match is not None
        trailing = trailing[marker_match.end() :].lstrip()
    signature_match = re.match(r"^--\s+\S[^\n]*(?:\n)?$", trailing)
    if signature_match is None or trailing[signature_match.end() :].strip():
        raise AgentLoopError(
            f"{context_label} may not include trailing prose after the JSON footer and signature."
        )

    footer_state = state_match.group(1).lower()
    payload_state = payload.get("state")
    if isinstance(payload_state, str) and payload_state.strip():
        # Compare the closed-enum fold, so `Blocking` matches a blocking
        # footer; the footer grammar itself is unchanged (#2109).
        if closed_enum_fold_key(payload_state) != footer_state:
            raise AgentLoopError(
                f"{context_label} footer {state_marker_name} must match the payload state."
            )
    return payload

def _require_supported_schema_version(payload: dict[str, object]) -> None:
    if "schema_version" not in payload:
        raise AgentLoopError("Structured response is missing required field: schema_version")
    version = _expect_int(payload["schema_version"], context="schema_version")
    if version != 1:
        raise AgentLoopError(f"Unsupported structured response schema_version: {version}")


# #2009: the only accepted ``staging_feasibility`` tokens and their meanings.
STAGING_FEASIBILITY_VALUES = ("safe", "inseparable")
# A fixed, audited alias set that unambiguously means "can be staged".  Add a
# token only with evidence of a real planner slip; never fuzzy-match.  Nothing
# except the canonical token's own case/spacing variants maps to
# ``inseparable``, so normalization never invents an unsafe-to-stage claim.
STAGING_FEASIBILITY_SAFE_ALIASES = frozenset(
    {"separable", "stageable", "stagable", "safe-to-stage", "can-stage"}
)


def normalize_staging_feasibility(value: object) -> tuple[object, bool]:
    """Return ``(canonical, matched)`` for a raw ``staging_feasibility`` value.

    Strips, lowercases and turns runs of whitespace/underscores into ``-``.
    Canonical tokens map to themselves and audited aliases map to ``safe``.
    Any other value, including a non-string, comes back unchanged with
    ``matched`` false so the caller keeps rejecting it.
    """
    canonical, matched = fold_closed_enum(value, STAGING_FEASIBILITY_VALUES)
    if matched:
        return canonical, True
    if isinstance(value, str) and closed_enum_fold_key(value) in STAGING_FEASIBILITY_SAFE_ALIASES:
        return "safe", True
    return value, False


def closed_enum_fold_key(value: str) -> str:
    """The shared closed-enum fold: strip, lowercase, ``[\\s_]+`` to ``-`` (#2109)."""
    return re.sub(r"[\s_]+", "-", value.strip().lower())


def fold_closed_enum(value: object, allowed: Collection[str]) -> tuple[object, bool]:
    """Return ``(canonical, matched)`` for a raw closed-enum value (#2109).

    A value matches an allowed token when both fold to the same key, so
    underscore-canonical tokens such as ``opened_pr`` match too.  There are no
    synonym tables: anything else, including a non-string, comes back
    unchanged with ``matched`` false so the caller keeps its own error.  Pure
    and non-raising.
    """
    if not isinstance(value, str):
        return value, False
    if value in allowed:
        return value, True
    key = closed_enum_fold_key(value)
    for token in sorted(allowed):
        if closed_enum_fold_key(token) == key:
            return token, True
    return value, False


def fold_enum_value(value: str, allowed: Collection[str], *, context: str) -> str:
    """Fold ``value`` onto its canonical allowed token, logging any change.

    An unmatched value is returned as given so the caller's existing enum
    error (and its echo of the value) fires unchanged.
    """
    canonical, matched = fold_closed_enum(value, allowed)
    if matched and canonical != value:
        _logger.warning(
            "%s: folded enum value %r to %r before validation", context, value[:40], canonical
        )
        return str(canonical)
    return value
