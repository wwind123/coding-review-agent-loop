"""Human-only, head-scoped per-row evidence waivers (#2217).

A trusted human reviewer can accept an unverifiable risk-matrix evidence row
at one exact PR head.  The waiver rides the existing verified signed-requirement
channel: a signed ``-- Human Reviewer`` PR comment whose author verification
admitted it, carrying exactly one fenced ``evidence-waiver`` JSON block.

Nothing here is persisted.  Every round re-derives a :class:`WaiverProjection`
from freshly read GitHub records and the current head; the stored ledger is
never mutated, so a new commit restores blocking by itself.  The projection
only removes the evidence obligation of the named rows: code findings, other
rows and CI keep blocking, and a waived row is displayed as accepted by the
operator, never as verified.

Models never create a waiver: admission requires a live-verified trusted
author, inspects the complete REST body (not the truncated signed body) for
agent signatures, protocol markers or content after the human signature, and
ignores tool-owned publications.  The stop-notice template this module renders
cannot parse as a waiver.
"""

from __future__ import annotations

import contextvars
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from .errors import AgentLoopError

WAIVER_FENCE = "evidence-waiver"
WAIVER_SCHEMA_VERSION = 1
HUMAN_SIGNATURE = "-- Human Reviewer"
WAIVED_DISPLAY_STATUS = "accepted by operator (waived)"
OPERATOR_WAIVED_RELEASE_REASON = "operator-waived"
OPERATOR_WAIVED_RELEASE_MESSAGE = (
    "a trusted operator waived the remaining evidence rows at this exact head; the evidence "
    "remains unverified and all other gates remain active."
)
MAX_WAIVER_ROWS = 64
MAX_REASON_CHARS = 2000
_REQUIRED_KEYS = frozenset({"schema_version", "pr_number", "head", "row_ids", "reason"})
_OPTIONAL_KEYS = frozenset({"acknowledged_failing_row_ids"})
_HEAD_RE = re.compile(r"[0-9a-f]{40}")
_PLACEHOLDER_RE = re.compile(r"<[^<>\n]*>")
_EVIDENCE_KIND = "human-exact-head-evidence"
_MANDATORY = frozenset({"blocking", "same-pr"})

# Acknowledgement categories (step 4 of the approved plan).
PER_ROW_FAILURE = "per-row-failure"
JOURNAL_FAILURE = "journal-failure"
UNCLASSIFIED = "unclassified"
CATEGORY_LABELS = {
    PER_ROW_FAILURE: "per-row authoritative failure",
    JOURNAL_FAILURE: "record-wide journal failure (acknowledgement required)",
    UNCLASSIFIED: "unclassified (acknowledgement required)",
}
_FAILED_STATUSES = frozenset({"failed", "timed-out"})
_PER_ROW_DISQUALIFIERS = frozenset({"authoritative-failure", "authoritative-timeout"})


class WaiverError(AgentLoopError):
    """A waiver block that cannot apply; the named rows keep blocking."""


@dataclass(frozen=True)
class EvidenceWaiver:
    """One admitted waiver record, bound to its source comment."""

    pr_number: int
    head: str
    row_ids: tuple[str, ...]
    acknowledged_failing_row_ids: tuple[str, ...]
    reason: str
    actor_login: str | None = None
    actor_id: int | None = None
    locator: str | None = None
    requirement_id: str | None = None
    created_at: str | None = None


@dataclass(frozen=True)
class WaiverOutcome:
    """What happened to one waiver-shaped comment this round."""

    status: str  # applied | lapsed | rejected | ignored
    locator: str | None
    login: str | None
    diagnostic: str = ""
    head: str | None = None
    row_ids: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class WaiverProjection:
    """One round's waiver view; recomputed from GitHub every round."""

    head: str | None = None
    matrix_identity: str | None = None
    waived_row_ids: frozenset[str] = frozenset()
    waivers: tuple[EvidenceWaiver, ...] = ()
    outcomes: tuple[WaiverOutcome, ...] = ()
    row_categories: Mapping[str, str] = field(default_factory=dict)

    def applies(self, head: object = None) -> bool:
        return bool(self.waived_row_ids) and (head is None or head == self.head)

    def waiver_for(self, row_id: str) -> EvidenceWaiver | None:
        """The newest applied waiver naming ``row_id`` (by comment time)."""
        named = [w for w in self.waivers if row_id in w.row_ids]
        return max(named, key=lambda w: w.created_at or "") if named else None


EMPTY_PROJECTION = WaiverProjection()
_ACTIVE: contextvars.ContextVar[WaiverProjection] = contextvars.ContextVar(
    "evidence_waiver_projection", default=EMPTY_PROJECTION
)


def activate(projection: WaiverProjection) -> None:
    """Install this round's projection for the shared predicates."""
    _ACTIVE.set(projection)


def active_projection() -> WaiverProjection:
    return _ACTIVE.get()


class round_scope:
    """Bind projections to one PR-loop invocation; restore the outer value on exit."""

    def __enter__(self) -> "round_scope":
        self._token = _ACTIVE.set(EMPTY_PROJECTION)
        return self

    def __exit__(self, *exc: object) -> None:
        _ACTIVE.reset(self._token)


def scoped(func):  # type: ignore[no-untyped-def]
    """Decorate the PR loop so no projection outlives its invocation."""
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):  # type: ignore[no-untyped-def]
        with round_scope():
            return func(*args, **kwargs)

    return wrapper


# ---------------------------------------------------------------------------
# Body shape


def _waiver_fences(body: str) -> list:
    from markdown_it import MarkdownIt

    return [
        token for token in MarkdownIt("commonmark").parse(body)
        if token.type == "fence" and (token.info.strip().split() or [""])[0] == WAIVER_FENCE
    ]


def has_waiver_block(body: object) -> bool:
    return isinstance(body, str) and WAIVER_FENCE in body and bool(_waiver_fences(body))


def strip_waiver_blocks(body: str) -> str:
    """``body`` without any ``evidence-waiver`` fence, whatever its validity."""
    fences = _waiver_fences(body)
    if not fences:
        return body
    lines = body.splitlines()
    drop: set[int] = set()
    for token in fences:
        start, end = token.map
        drop.update(range(start, end))
    return "\n".join(line for index, line in enumerate(lines) if index not in drop).strip()


def project_signed_requirements(requirements: Sequence[object]) -> tuple[object, ...]:
    """Strip every waiver block from signed requirements, by body shape only.

    Stripping never depends on the head or the admission outcome, so the
    projected IDs are identical for every consumer and across heads, and a
    lapsed or rejected waiver never surfaces as a signed requirement.  A body
    that held only waiver blocks is dropped; a prose remainder stays an
    ordinary requirement (its ID covers the remainder, as for post-merge
    directives).
    """
    result = []
    for requirement in requirements:
        body = getattr(requirement, "body", "")
        if not has_waiver_block(body):
            result.append(requirement)
            continue
        remainder = strip_waiver_blocks(body)
        if remainder:
            result.append(replace(requirement, body=remainder))  # type: ignore[type-var]
    return tuple(result)


# ---------------------------------------------------------------------------
# Parsing and admission


def _strict_object(pairs: Iterable[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise WaiverError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _string_list(value: object, name: str, *, allow_empty: bool) -> tuple[str, ...]:
    if not isinstance(value, list) or (not value and not allow_empty) or len(value) > MAX_WAIVER_ROWS:
        raise WaiverError(f"{name} must be a {'' if allow_empty else 'non-empty '}bounded list")
    if any(not isinstance(entry, str) or not entry.strip() or entry != entry.strip() for entry in value):
        raise WaiverError(f"{name} entries must be non-empty row ID strings")
    if len(set(value)) != len(value):
        raise WaiverError(f"{name} contains duplicate row IDs")
    return tuple(value)


def parse_waiver_body(body: str) -> EvidenceWaiver:
    """Strictly parse the single waiver block in a signed body; any defect raises."""
    fences = _waiver_fences(body)
    if len(fences) != 1:
        raise WaiverError("exactly one evidence-waiver block is required")
    token = fences[0]
    if token.info.strip() != WAIVER_FENCE:
        raise WaiverError("the fence info string must be exactly evidence-waiver")
    start, end = token.map
    lines = body.splitlines()
    closing = lines[end - 1].strip() if end - 1 < len(lines) else ""
    if end - start < 2 or not closing.startswith(token.markup) or closing.strip(token.markup[0]):
        raise WaiverError("the evidence-waiver fence must have a closing delimiter")
    try:
        payload = json.loads(token.content, object_pairs_hook=_strict_object)
    except WaiverError:
        raise
    except (ValueError, TypeError) as exc:
        raise WaiverError(f"malformed waiver JSON ({exc})") from exc
    if not isinstance(payload, dict):
        raise WaiverError("the waiver must be a JSON object")
    keys = set(payload)
    if not _REQUIRED_KEYS <= keys or keys - _REQUIRED_KEYS - _OPTIONAL_KEYS:
        raise WaiverError(
            "the waiver must hold exactly schema_version, pr_number, head, row_ids and reason "
            "(plus optional acknowledged_failing_row_ids)"
        )
    version = payload["schema_version"]
    if type(version) is not int or version != WAIVER_SCHEMA_VERSION:
        raise WaiverError("schema_version must be 1")
    pr_number = payload["pr_number"]
    if type(pr_number) is not int or pr_number <= 0:
        raise WaiverError("pr_number must be a positive integer")
    head = payload["head"]
    if not isinstance(head, str) or not _HEAD_RE.fullmatch(head):
        raise WaiverError("head must be a full 40-character lowercase commit SHA")
    row_ids = _string_list(payload["row_ids"], "row_ids", allow_empty=False)
    acknowledged = _string_list(
        payload.get("acknowledged_failing_row_ids", []), "acknowledged_failing_row_ids", allow_empty=True
    )
    if set(acknowledged) - set(row_ids):
        raise WaiverError("acknowledged_failing_row_ids may only name rows listed in row_ids")
    reason = payload["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise WaiverError("reason must be a non-empty string")
    if len(reason) > MAX_REASON_CHARS:
        raise WaiverError(f"reason exceeds {MAX_REASON_CHARS} characters")
    if _PLACEHOLDER_RE.search(reason):
        raise WaiverError("reason still contains an unfilled <...> placeholder")
    return EvidenceWaiver(
        pr_number=pr_number, head=head, row_ids=row_ids,
        acknowledged_failing_row_ids=acknowledged, reason=reason.strip(),
    )


def full_body_problem(full_body: object) -> str | None:
    """Why a complete live REST body is not an admissible human waiver, or ``None``.

    The signed body stops at the first human signature, so a model could hide
    an agent signature or a round record after an injected signature.  The
    complete body must end with the standalone human signature, carry no
    other signature line and no reserved protocol marker anywhere.
    """
    if not isinstance(full_body, str) or not full_body.strip():
        return "the complete live comment body is unavailable (fail closed)"
    from .protocol_common import signed_body_shape_problem

    return signed_body_shape_problem(full_body)


def classify_rows(
    evidence: object,
    classification: object,
    enforceable_row_ids: Sequence[str],
    matrix_identity: str | None,
    head: str | None,
) -> dict[str, str]:
    """Acknowledgement category per row that needs ``acknowledged_failing_row_ids``.

    Reuses the #1325 per-row capture classification persisted on the coder
    record bound to the current head.  A failed or timed-out canonical status,
    or an ``authoritative-failure``/``authoritative-timeout`` disqualifier, is
    a per-row authoritative failure; ``journal-failure`` (set on every row of
    a record whose test history holds an unsuperseded failed or timed-out run)
    is record-wide; a row with no decodable classification is unclassified.
    A row in more than one group is listed once, as a per-row failure.
    Verified rows and capture-limited rows need nothing.
    """
    statuses: dict[str, str] = {}
    if evidence is not None and matrix_identity:
        try:
            from .protocol_risk import parse_risk_test_matrix_evidence

            parsed = parse_risk_test_matrix_evidence(
                evidence, expected_identity=matrix_identity, expected_row_ids=tuple(enforceable_row_ids)
            )
            statuses = {row.row_id: row.status for row in parsed.rows}
        except AgentLoopError:
            statuses = {}
    rows: Mapping[str, object] = {}
    if (
        isinstance(classification, Mapping)
        and classification.get("matrix_identity") == matrix_identity
        and classification.get("head") == head
        and isinstance(classification.get("rows"), Mapping)
    ):
        rows = classification["rows"]  # type: ignore[assignment]
    categories: dict[str, str] = {}
    for row_id in enforceable_row_ids:
        status = statuses.get(row_id)
        entry = rows.get(row_id)
        disqualifiers = set(entry.get("disqualifiers") or ()) if isinstance(entry, Mapping) else set()
        if status in _FAILED_STATUSES or disqualifiers & _PER_ROW_DISQUALIFIERS:
            categories[row_id] = PER_ROW_FAILURE
        elif status == "verified":
            continue
        elif not isinstance(entry, Mapping):
            categories[row_id] = UNCLASSIFIED
        elif "journal-failure" in disqualifiers:
            categories[row_id] = JOURNAL_FAILURE
    return categories


def categories_from_record(record: object) -> dict[str, str]:
    """Acknowledgement categories read from one head-bound coder record.

    Stop notices use the same record their decision read, so a rerun renders
    the same hint; the record's own evidence names its matrix and rows.
    """
    metadata = getattr(record, "metadata", None)
    evidence = getattr(metadata, "risk_test_matrix_evidence", None)
    if not isinstance(evidence, Mapping) or not isinstance(evidence.get("rows"), list):
        return {}
    row_ids = tuple(r["row_id"] for r in evidence["rows"] if isinstance(r, Mapping) and isinstance(r.get("row_id"), str))
    return classify_rows(evidence, getattr(metadata, "risk_test_matrix_capture_classification", None),
                         row_ids, evidence.get("matrix_identity"), getattr(metadata, "subject", None))


def _locator(requirement: object) -> str | None:
    return getattr(requirement, "url", None) or getattr(requirement, "node_id", None)


_COMMENT_PERMALINK = re.compile(r"https://github\.com/([^/]+/[^/]+)/(?:pull|issues)/(\d+)#issuecomment-(\d+)")


def _locator_key(locator: object) -> str | None:
    """Comment identity for membership tests (#2231).

    ``/pull/N#issuecomment-ID`` and ``/issues/N#issuecomment-ID`` name the same
    PR conversation comment; any other locator compares exactly (stripped).
    """
    if not isinstance(locator, str) or not locator.strip():
        return None
    text = locator.strip()
    match = _COMMENT_PERMALINK.fullmatch(text)
    if match is None:
        return text
    return f"comment:{match.group(1).casefold()}:{match.group(2)}:{match.group(3)}"


def _locator_keys(locators: Iterable[object]) -> frozenset[str]:
    return frozenset(key for key in map(_locator_key, locators) if key is not None)


def admit_waivers(
    requirements: Sequence[object],
    *,
    pr_number: int,
    head: str | None,
    enforceable_row_ids: Sequence[str],
    row_categories: Mapping[str, str],
    trusted_configured: bool,
    tool_owned_locators: Iterable[str] = (),
) -> tuple[tuple[EvidenceWaiver, ...], tuple[WaiverOutcome, ...]]:
    """Admit waivers from verified signed requirements; every defect fails closed."""
    owned = _locator_keys(tool_owned_locators)
    enforceable = set(enforceable_row_ids)
    applied: list[EvidenceWaiver] = []
    outcomes: list[WaiverOutcome] = []
    for requirement in requirements:
        body = getattr(requirement, "body", "")
        if not has_waiver_block(body):
            continue
        locator = _locator(requirement)
        login = getattr(requirement, "author", None)

        def outcome(status: str, diagnostic: str, waiver: EvidenceWaiver | None = None) -> None:
            outcomes.append(WaiverOutcome(
                status=status, locator=locator, login=login, diagnostic=diagnostic,
                head=waiver.head if waiver else None, row_ids=waiver.row_ids if waiver else (),
                reason=waiver.reason if waiver else "",
            ))

        if not trusted_configured:
            outcome("ignored", "no trusted human reviewer identities are configured; configure "
                    "--human-reviewer-trusted-actor so a waiver can be live-verified")
            continue
        author_id = getattr(requirement, "author_id", None)
        if (
            getattr(requirement, "author_verification", None) != "verified"
            or type(author_id) is not int or author_id <= 0 or not getattr(requirement, "url", None)
        ):
            outcome("ignored", "the author is not a live-verified trusted human reviewer")
            continue
        if str(getattr(requirement, "source_type", "")).lower() not in {"pr comment", "pr-comment"}:
            outcome("ignored", "a waiver must be a signed PR conversation comment")
            continue
        if _locator_key(locator) in owned:
            outcome("ignored", "the comment is a tool-owned publication")
            continue
        problem = full_body_problem(getattr(requirement, "full_body", None))
        if problem is not None:
            outcome("ignored", problem)
            continue
        try:
            waiver = parse_waiver_body(body)
        except WaiverError as exc:
            outcome("rejected", str(exc))
            continue
        waiver = replace(
            waiver, actor_login=login, actor_id=author_id, locator=locator,
            requirement_id=getattr(requirement, "requirement_id", None),
            created_at=getattr(requirement, "created_at", None),
        )
        if waiver.pr_number != pr_number:
            outcome("rejected", f"the waiver names PR #{waiver.pr_number}, not PR #{pr_number}", waiver)
            continue
        unknown = sorted(set(waiver.row_ids) - enforceable)
        if unknown:
            outcome("rejected", "unknown approved-matrix row ID(s): " + ", ".join(unknown), waiver)
            continue
        if waiver.head != head:
            outcome("lapsed", f"the waiver names head {waiver.head}; the current head is {head}", waiver)
            continue
        missing = [row for row in waiver.row_ids
                   if row in row_categories and row not in waiver.acknowledged_failing_row_ids]
        if missing:
            outcome("rejected", "acknowledged_failing_row_ids must list " + "; ".join(
                f"{row} ({CATEGORY_LABELS[row_categories[row]]})" for row in missing), waiver)
            continue
        applied.append(waiver)
        outcome("applied", "", waiver)
    return tuple(applied), tuple(outcomes)


def unadmitted_waiver_outcomes(
    comments: Sequence[object], admitted_locators: Iterable[str]
) -> tuple[WaiverOutcome, ...]:
    """Signed waiver-shaped PR comments that author verification excluded."""
    from .protocol import parse_signed_human_requirement_body
    from .protocol_markers import strip_known_host_footer

    admitted = _locator_keys(admitted_locators)
    outcomes = []
    for comment in comments:
        url = getattr(comment, "url", None)
        raw = getattr(comment, "body", None)
        # Same single footer strip as the requirement loaders (#2226).
        signed = parse_signed_human_requirement_body(
            strip_known_host_footer(raw)[0] if isinstance(raw, str) else raw
        )
        if signed is None or not has_waiver_block(signed) or _locator_key(url) in admitted:
            continue
        outcomes.append(WaiverOutcome(
            status="ignored", locator=url, login=getattr(comment, "author", None),
            diagnostic="excluded by signed-requirement author verification (not a trusted human reviewer)",
        ))
    return tuple(outcomes)


# ---------------------------------------------------------------------------
# Effect


def is_waived_item(item: object, projection: WaiverProjection | None = None) -> bool:
    """Whether ``item``'s only obligation is evidence for rows waived at this head.

    A converted-row evidence obligation for a waived row, or a reviewer
    finding whose residual evidence rows are all waived.  Untagged findings,
    findings that still name an unwaived row and every other obligation are
    never waived.
    """
    projection = projection or active_projection()
    waived = projection.waived_row_ids
    if not waived or getattr(item, "status", None) not in _MANDATORY:
        return False
    converted = getattr(item, "converted_row_id", None)
    if converted is not None:
        return (
            getattr(item, "obligation_kind", None) == _EVIDENCE_KIND
            and converted in waived
            and getattr(item, "converted_matrix_identity", None) == projection.matrix_identity
        )
    if getattr(item, "authority", None) is not None or getattr(item, "obligation_kind", None) is not None:
        return False
    if bool(getattr(item, "is_inert_ledger_record", False)) or not getattr(item, "evidence_row_ids", ()):
        return False
    residual = tuple(getattr(item, "residual_evidence_row_ids", ()) or ())
    return bool(residual) and set(residual) <= waived


_ANY_HEAD = object()


def without_waived(items: Sequence[object], head: object = _ANY_HEAD) -> tuple[object, ...]:
    """``items`` minus those waived at this round's head (a read-only view)."""
    projection = active_projection()
    if not projection.waived_row_ids or (head is not _ANY_HEAD and head != projection.head):
        return tuple(items)
    return tuple(item for item in items if not is_waived_item(item, projection))


def project_observations(observations: Sequence[object], open_items: Sequence[object], head: object) -> tuple:
    """No-progress observations compared under the same waiver view as the live set.

    Stored history is never rewritten: only observations at the waiver head
    lose the IDs waived now, so durable and live sets stay comparable (#2217).
    """
    projection = active_projection()
    if head is None or not projection.applies(head):
        return tuple(observations)
    waived = waived_item_ids(open_items, projection)
    return tuple(
        replace(o, blocking_ids=frozenset(o.blocking_ids) - waived)  # type: ignore[type-var,attr-defined]
        if getattr(o, "subject", None) == projection.head else o
        for o in observations
    )


def display_status_at(row_id: str, canonical_status: str, *, head: object, matrix_identity: object) -> str:
    """The rendered row status for evidence bound to ``head`` and ``matrix_identity``."""
    projection = active_projection()
    if (
        head is not None
        and projection.applies(head)
        and matrix_identity == projection.matrix_identity
        and row_id in projection.waived_row_ids
    ):
        return f"{WAIVED_DISPLAY_STATUS}; canonical status {canonical_status}"
    return canonical_status


def is_waived_check(check: object, head: object) -> bool:
    """Whether an advisory converted-row human check is waived at ``head``."""
    projection = active_projection()
    return (
        head is not None
        and projection.applies(head)
        and getattr(check, "kind", None) == "converted"
        and is_waived_item(getattr(check, "origin_item", None), projection)
    )


def waived_rows_at(head: object) -> frozenset[str]:
    """Rows waived at ``head`` by this round's projection (empty elsewhere)."""
    projection = active_projection()
    return projection.waived_row_ids if projection.applies(head) else frozenset()


def waived_item_ids(items: Iterable[object], projection: WaiverProjection | None = None) -> frozenset[str]:
    projection = projection or active_projection()
    return frozenset(str(item.item_id) for item in items if is_waived_item(item, projection))  # type: ignore[attr-defined]


def residual_unwaived_rows(item: object, waived: Iterable[str]) -> tuple[str, ...]:
    excluded = set(waived)
    return tuple(r for r in (getattr(item, "residual_evidence_row_ids", ()) or ()) if r not in excluded)


def build_projection(
    *,
    pr_number: int,
    head: str | None,
    requirements: Sequence[object],
    comments: Sequence[object],
    approved_plan_context: object | None,
    bound_evidence: object = None,
    bound_classification: object = None,
    trusted_configured: bool,
    tool_owned_locators: Iterable[str] = (),
) -> WaiverProjection:
    """The round's projection from freshly read, already-verified records."""
    identity = getattr(approved_plan_context, "risk_test_matrix_identity", None)
    enforceable = tuple(getattr(approved_plan_context, "risk_test_matrix_expected_row_ids", None) or ())
    matrix = bool(getattr(approved_plan_context, "matrix_available", False)) and bool(identity) and bool(enforceable)
    categories = classify_rows(bound_evidence, bound_classification, enforceable, identity, head) if matrix else {}
    owned = tuple(tool_owned_locators)
    if matrix:
        applied, outcomes = admit_waivers(
            requirements, pr_number=pr_number, head=head, enforceable_row_ids=enforceable,
            row_categories=categories, trusted_configured=trusted_configured, tool_owned_locators=owned,
        )
    else:
        applied, outcomes = (), tuple(
            WaiverOutcome(status="rejected", locator=_locator(r), login=getattr(r, "author", None),
                          diagnostic="this PR has no applicable approved risk matrix")
            for r in requirements if has_waiver_block(getattr(r, "body", ""))
        )
    owned_keys = _locator_keys(owned)
    outcomes = (*outcomes, *unadmitted_waiver_outcomes(
        [c for c in comments if _locator_key(getattr(c, "url", None)) not in owned_keys],
        [_locator(r) for r in requirements],
    ))
    return WaiverProjection(
        head=head, matrix_identity=identity,
        waived_row_ids=frozenset(row for waiver in applied for row in waiver.row_ids),
        waivers=applied, outcomes=tuple(outcomes), row_categories=categories,
    )


def round_projection(
    *, config: object, pr_number: int, context: object, approved_plan_context: object | None
) -> WaiverProjection:
    """Derive the round's projection from one admitted PR context (fail closed)."""
    from .round_state import _extract_round_metadata_records

    metadata = getattr(context, "metadata", None)
    head = getattr(metadata, "head_sha", None)
    comments = tuple(getattr(context, "comments", ()) or ())
    requirements = tuple(getattr(context, "human_requirements", ()) or ())
    evidence = classification = None
    owned: list[str] = []
    try:
        records = _extract_round_metadata_records(comments, flow="pr")
    except AgentLoopError:
        records = ()
    for record in records:
        if 0 <= record.index < len(comments) and getattr(comments[record.index], "url", None):
            owned.append(comments[record.index].url)
    for record in reversed(records):
        if record.metadata.role == "coder" and record.metadata.subject == head:
            evidence = record.metadata.risk_test_matrix_evidence
            classification = record.metadata.risk_test_matrix_capture_classification
            break
    return build_projection(
        pr_number=pr_number, head=head, requirements=requirements, comments=comments,
        approved_plan_context=approved_plan_context, bound_evidence=evidence,
        bound_classification=classification, tool_owned_locators=owned,
        trusted_configured=bool(getattr(config, "human_reviewer_trusted_actors", ()) or ()),
    )


def resume_waived(runner: object, *, config: object, pr: int, head: str | None,
                  items: Sequence[object], round_number: int, baseline: object,
                  collect_requirement_ids: object, clearances: Sequence[tuple[str, str]],
                  references: Sequence[object]) -> object:
    """Release a frozen head whose every pending evidence obligation is waived.

    Mirrors the post-merge-scheduled release: only when the frozen head is the
    waiver head, every pending obligation is waived and nothing else blocks.
    The release carries the distinct ``operator-waived`` reason, never
    ``evidence-cleared``.  A partial waiver keeps the freeze.
    """
    from .pr_loop_support import _partition_unresolved_items, _publish_evidence_release
    from .review_images_coverage_run import boundary
    from .unresolved_items import _pending_evidence_obligations

    projection = active_projection()
    pending = _pending_evidence_obligations(items, include_waived=True)
    if not pending or not projection.applies(head) or not all(is_waived_item(i, projection) for i in pending):
        return False
    if _partition_unresolved_items(items, current_head_sha=head)["finalization_blockers"]:
        return False
    result = boundary(runner, config=config, pr=pr, head=head,
                      baseline=baseline.signed_requirement_ids_at_freeze,  # type: ignore[attr-defined]
                      collect_requirement_ids=collect_requirement_ids)
    if result.action != "coverage_satisfied":
        return result
    _publish_evidence_release(
        runner, config=config, pr_number=pr, round_number=round_number, head_sha=head,  # type: ignore[arg-type]
        items=items, reason=OPERATOR_WAIVED_RELEASE_REASON,
        surfaced_requirement_ids=baseline.signed_requirement_ids_at_freeze,  # type: ignore[attr-defined]
        allowed_rounds=baseline.allowed_rounds,  # type: ignore[attr-defined]
        watch_failure_extension_used=baseline.watch_failure_extension_used,  # type: ignore[attr-defined]
        watch_head_extension_used=baseline.watch_head_extension_used,  # type: ignore[attr-defined]
        clearances=clearances, signed_evidence_references=references,
    )
    return replace(result, round_number=round_number)


# ---------------------------------------------------------------------------
# Rendering


def _clean(text: object, limit: int = 240) -> str:
    from .protocol_markers import sanitize_untrusted_prose

    cleaned = " ".join(sanitize_untrusted_prose(str(text or "")).split()).replace("`", "'")
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "…"


def display_status(row_id: str, canonical_status: str, projection: WaiverProjection | None = None) -> str:
    """The row status shown to humans: waived rows are never shown as verified."""
    projection = projection or active_projection()
    return WAIVED_DISPLAY_STATUS if row_id in projection.waived_row_ids else canonical_status


def render_waiver_summary(projection: WaiverProjection | None = None) -> str:
    """The "Operator evidence waivers" block for round, final and stop records."""
    projection = projection or active_projection()
    if not projection.waivers and not projection.outcomes:
        return ""
    lines = [f"Operator evidence waivers (head `{_clean(projection.head, 64)}`):"]
    for row_id in sorted(projection.waived_row_ids):
        waiver = projection.waiver_for(row_id)
        assert waiver is not None
        lines.append(
            f"- `{_clean(row_id, 80)}`: {WAIVED_DISPLAY_STATUS} by `{_clean(waiver.actor_login, 80)}` "
            f"at `{waiver.head}`; reason: {_clean(waiver.reason)} (source: {_clean(waiver.locator, 200)})"
        )
    if not projection.waived_row_ids:
        lines.append("- no waiver applies at this head")
    others = [o for o in projection.outcomes if o.status != "applied"]
    if others:
        lines.append("Lapsed, rejected or ignored waivers (no effect):")
        for o in others[:20]:
            lines.append(
                f"- {o.status}: {_clean(o.locator, 200)} by `{_clean(o.login, 80)}`: {_clean(o.diagnostic)}"
            )
    lines.append("A waived row's evidence remains unverified; code review, other rows and CI are "
                 "unchanged, and any new commit lapses the waiver.")
    return "\n".join(lines)


def prompt_context(*, role: str = "reviewer", projection: WaiverProjection | None = None) -> str:
    """Bounded tool-owned prompt section naming the rows waived at this head."""
    projection = projection or active_projection()
    if not projection.waived_row_ids:
        return ""
    lines = ["\nOperator evidence waivers at this exact head (orchestrator-verified trusted human; tool-owned):"]
    for row_id in sorted(projection.waived_row_ids):
        waiver = projection.waiver_for(row_id)
        assert waiver is not None
        lines.append(f"- row `{_clean(row_id, 80)}`: evidence {WAIVED_DISPLAY_STATUS} by "
                     f"`{_clean(waiver.actor_login, 80)}` at head `{waiver.head}`; reason: {_clean(waiver.reason)}")
    if role == "coder":
        lines.append("These rows need no further evidence work at this head. Every other row, "
                     "finding and check is unchanged.")
    else:
        lines.append("The operator accepted these rows' evidence at this exact head only: do not block on, "
                     "or request, evidence for these rows. They remain unverified (never call them "
                     "verified). Code review and every other row are unchanged.")
    return "\n".join(lines) + "\n"


def render_waiver_hint(
    *,
    pr_number: int,
    head: str | None,
    blocking_row_ids: Iterable[str],
    projection: WaiverProjection | None = None,
    categories: Mapping[str, str] | None = None,
) -> str:
    """The shared waiver hint for every evidence-only stop notice.

    The template cannot self-waive: the signature is described inline rather
    than emitted as a standalone line, and the reason is a placeholder that
    fails validation if posted unchanged.
    """
    projection = projection or active_projection()
    rows = sorted({r for r in blocking_row_ids if r not in projection.waived_row_ids})
    if not rows or not head:
        return ""
    if categories is None:
        categories = projection.row_categories if projection.head == head else {}
    lines = [
        "Operator evidence waiver: a trusted human reviewer (a configured "
        "`--human-reviewer-trusted-actor`) may accept these rows' unverified evidence at this exact "
        "head. Post a PR comment holding exactly one fenced code block whose info string is "
        "`evidence-waiver` with the JSON below (replace the reason placeholder), and end the comment "
        "with a line containing exactly `-- Human Reviewer`, with nothing after it. The rows are then "
        "shown as accepted by operator (waived), never verified; code review, other rows and CI still "
        "apply, and any new commit lapses the waiver."
    ]
    needing = [r for r in rows if r in categories]
    groups = (
        (PER_ROW_FAILURE, "Per-row authoritative failures (failed or timed-out status, or an "
                          "authoritative failure/timeout receipt)"),
        (JOURNAL_FAILURE, "Rows flagged by a record-wide journal failure (set on every row when the "
                          "test history holds an unsuperseded failed or timed-out run)"),
        (UNCLASSIFIED, "Unclassified rows (no decodable capture classification)"),
    )
    if needing:
        lines.append("Rows you can waive only by also listing them in `acknowledged_failing_row_ids`:")
        for category, label in groups:
            named = [r for r in needing if categories[r] == category]
            if named:
                lines.append(f"- {label}: " + ", ".join(f"`{_clean(r, 80)}`" for r in named))
    if projection.waived_row_ids and projection.head == head:
        lines.append("Already waived at this head: " + ", ".join(
            f"`{_clean(r, 80)}`" for r in sorted(projection.waived_row_ids)))
    payload: dict[str, object] = {
        "schema_version": WAIVER_SCHEMA_VERSION, "pr_number": pr_number, "head": head, "row_ids": rows,
    }
    if needing:
        payload["acknowledged_failing_row_ids"] = []
    payload["reason"] = "<reason>"
    lines.extend(["", "```" + WAIVER_FENCE, json.dumps(payload), "```"])
    return "\n".join(lines)


def hint_for_items(pr_number: int, head: str | None, items: Iterable[object], item_ids: Iterable[str],
                   categories: Mapping[str, str] | None = None) -> str:
    """The waiver hint for an evidence-only stop, naming the still-blocking rows."""
    wanted = set(item_ids)
    rows = {row for item in items if getattr(item, "item_id", None) in wanted
            for row in (getattr(item, "residual_evidence_row_ids", ()) or ())}
    hint = render_waiver_hint(pr_number=pr_number, head=head, blocking_row_ids=rows, categories=categories)
    return "\n" + hint if hint else ""


def log_outcomes(log: object, config: object, round_number: int, projection: WaiverProjection) -> None:
    for o in projection.outcomes:
        log(config, f"Round {round_number}: evidence waiver {o.status}: {_clean(o.locator, 200)} by "  # type: ignore[operator]
                    f"{_clean(o.login, 80)}" + (f" ({_clean(o.diagnostic)})" if o.diagnostic else "")
                    + (f" rows {', '.join(o.row_ids)}" if o.status == "applied" else ""))


def final_record(runner: object, config: object, pr_number: int, *, merged: bool) -> None:
    """Print, and best-effort post, the applied waivers at finalization."""
    projection = active_projection()
    if not projection.waivers:
        return
    summary = render_waiver_summary(projection)
    print(summary)
    from .github import post_pr_comment

    try:
        post_pr_comment(
            runner, config=config, pr_number=pr_number,  # type: ignore[arg-type]
            body=("## Operator evidence waivers at the " + ("merged" if merged else "merge-ready")
                  + " head\n\n" + summary + "\n\n-- coding-review-agent-loop"),
        )
    except (AgentLoopError, OSError) as exc:
        print(f"Warning: could not post the operator evidence waiver record ({type(exc).__name__}: {exc})")
