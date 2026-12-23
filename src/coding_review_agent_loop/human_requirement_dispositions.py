"""One-pass human-requirement disposition diagnostics and their re-ask hint (#2257).

The disposition parser used to raise on the first defective entry, and the
coverage check reported missing requirement IDs only afterwards, so each
same-agent re-ask fixed one omission and exposed the next.  This module
collects every entry defect in one pass, builds the typed
:class:`IncompleteHumanRequirementDispositionsError`, enriches it with the
surfaced requirement text, and renders one bounded, marker-free re-ask
section that names everything needed to pass.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence

from .errors import (
    HUMAN_REQUIREMENT_DISPOSITIONS_FIELD_NAME,
    AgentLoopError,
    DispositionEntryDefect,
    IncompleteHumanRequirementDispositionsError,
)
from .protocol_common import (
    _expect_known_keys_lenient,
    _expect_non_empty_string,
    _expect_strict_string,
    _normalize_requirement_label,
    fold_enum_value,
)
from .protocol_markers import sanitize_historical_text

DISPOSITION_ENTRY_REQUIRED_KEYS = ("requirement_id", "disposition", "evidence")
DISPOSITION_VALUES_TEXT = "addressed, blocked, not-applicable"


def collect_disposition_entry(
    payload: dict[str, object],
    *,
    index: int,
    item_context: str,
    allowed_dispositions: Collection[str],
) -> tuple[tuple[str, str, str] | None, str | None, DispositionEntryDefect | None]:
    """Validate one entry object without stopping at its first defect.

    Returns ``(values, readable_requirement_id, defect)``: ``values`` is the
    ``(requirement_id, disposition, evidence)`` triple only when the entry has
    no defect.  Every present field is checked with the same helpers as
    before, so accepted input shapes are unchanged (a one-element string list
    is still unwrapped for ``disposition`` and ``evidence``, #2109).  An
    unknown authority-looking key still raises immediately.
    """
    missing = tuple(key for key in DISPOSITION_ENTRY_REQUIRED_KEYS if key not in payload)
    invalid: list[str] = []
    details: list[str] = []
    try:
        payload = _expect_known_keys_lenient(
            payload,
            context=item_context,
            required=tuple(key for key in DISPOSITION_ENTRY_REQUIRED_KEYS if key in payload),
            optional=DISPOSITION_ENTRY_REQUIRED_KEYS,
        )
    except AgentLoopError as exc:
        if not missing:
            raise
        # The entry is rejected either way; report the unknown key beside
        # its missing fields instead of hiding them.
        details.append(str(exc))
        payload = {key: payload[key] for key in DISPOSITION_ENTRY_REQUIRED_KEYS if key in payload}

    def _record(field: str, exc: AgentLoopError) -> None:
        message = str(exc)
        invalid.append(field)
        details.append(message if message.startswith(item_context) else f"{item_context}.{field}: {message}")

    requirement_id = disposition = evidence = None
    if "requirement_id" in payload:
        try:
            requirement_id = _normalize_requirement_label(
                _expect_strict_string(payload["requirement_id"], context=f"{item_context}.requirement_id")
            )
        except AgentLoopError as exc:
            _record("requirement_id", exc)
    if "disposition" in payload:
        try:
            value = fold_enum_value(
                _expect_non_empty_string(payload["disposition"], context=f"{item_context}.disposition"),
                allowed_dispositions,
                context=f"{item_context}.disposition",
            )
            if value not in allowed_dispositions:
                raise AgentLoopError(f"{item_context}.disposition must be one of: {DISPOSITION_VALUES_TEXT}")
            disposition = value
        except AgentLoopError as exc:
            _record("disposition", exc)
    if "evidence" in payload:
        try:
            evidence = _expect_non_empty_string(payload["evidence"], context=f"{item_context}.evidence")
        except AgentLoopError as exc:
            _record("evidence", exc)
    if missing or invalid:
        defect = DispositionEntryDefect(
            index=index,
            requirement_id=requirement_id,
            missing_fields=missing,
            invalid_fields=tuple(invalid),
            details=tuple(details),
        )
        return None, requirement_id, defect
    assert requirement_id is not None and disposition is not None and evidence is not None
    return (requirement_id, disposition, evidence), requirement_id, None


def _normalized_surfaced(surfaced_requirement_ids: Sequence[str]) -> tuple[str, ...]:
    return tuple(_normalize_requirement_label(item) for item in surfaced_requirement_ids)


def incomplete_dispositions_error(
    *,
    context: str,
    present_ids: Sequence[str],
    entry_defects: Sequence[DispositionEntryDefect] = (),
    surfaced_requirement_ids: Sequence[str] | None = None,
) -> IncompleteHumanRequirementDispositionsError:
    """Build the combined error; missing IDs need a known surfaced set."""
    error = IncompleteHumanRequirementDispositionsError(
        context=context,
        present_ids=tuple(present_ids),
        entry_defects=tuple(entry_defects),
    )
    if surfaced_requirement_ids is None:
        return error
    return error.completed(surfaced_requirement_ids=_normalized_surfaced(surfaced_requirement_ids))


def raise_if_dispositions_field_absent(
    payload: Mapping[str, object],
    *,
    context: str,
    required: Collection[str],
    surfaced_requirement_ids: Sequence[str] | None,
) -> None:
    """Raise the typed error when a live response omits the whole field.

    Only a known, non-empty surfaced set takes this path; historical decode
    (``None``) and a run with no surfaced requirement (``()``) keep the
    generic missing-field error.  Every other missing top-level key is
    named too, so no diagnostic is lost.
    """
    if HUMAN_REQUIREMENT_DISPOSITIONS_FIELD_NAME in payload or not surfaced_requirement_ids:
        return
    others = sorted(
        key for key in required if key not in payload and key != HUMAN_REQUIREMENT_DISPOSITIONS_FIELD_NAME
    )
    raise IncompleteHumanRequirementDispositionsError(
        context=f"{context}.{HUMAN_REQUIREMENT_DISPOSITIONS_FIELD_NAME}",
        field_absent=True,
        other_missing_fields=tuple(others),
    ).completed(surfaced_requirement_ids=_normalized_surfaced(surfaced_requirement_ids))


def complete_human_requirement_disposition_error(
    exc: IncompleteHumanRequirementDispositionsError,
    *,
    surfaced_requirement_ids: Sequence[str],
    human_requirements: Sequence[object] | None,
) -> IncompleteHumanRequirementDispositionsError:
    """Recompute missing IDs against the live surfaced set and attach texts."""
    texts: dict[str, str] = {}
    for requirement in human_requirements or ():
        try:
            requirement_id = str(getattr(requirement, "requirement_id")).lower()
        except Exception:  # noqa: BLE001 - texts are advisory enrichment only
            continue
        body = getattr(requirement, "body", None)
        if isinstance(body, str) and requirement_id not in texts:
            texts[requirement_id] = body
    return exc.completed(
        surfaced_requirement_ids=_normalized_surfaced(surfaced_requirement_ids),
        requirement_texts=texts,
    )


DISPOSITION_REASK_MAX_IDS = 50
DISPOSITION_REASK_TEXT_CHARS = 300
_PLACEHOLDER_REQUIREMENT_ID = "hr-<64 hexadecimal characters>"


def _clean(text: str, limit: int = DISPOSITION_REASK_TEXT_CHARS) -> str:
    cleaned = " ".join(sanitize_historical_text(str(text)).replace("<", "(").replace(">", ")").split())
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 3] + "..."
    return cleaned


def human_requirement_dispositions_reask_prompt(
    prompt: str, exc: IncompleteHumanRequirementDispositionsError
) -> str:
    """Append one bounded, marker-free section naming every disposition defect."""
    kind = exc.response_kind
    lines = [f"{prompt}\n\n## Previous response not accepted: human requirement dispositions\n"]
    if exc.field_absent:
        lines.append(f"Your previous response omitted the required `{HUMAN_REQUIREMENT_DISPOSITIONS_FIELD_NAME}` field.")
        if exc.other_missing_fields:
            others = ", ".join(f"`{_clean(name, 80)}`" for name in exc.other_missing_fields)
            lines.append(f"It also omitted these required top-level fields: {others}.")
    if exc.missing_ids:
        lines.append("Add exactly one disposition entry for each of these signed human requirement IDs:")
        for requirement_id in exc.missing_ids[:DISPOSITION_REASK_MAX_IDS]:
            text = exc.requirement_texts.get(requirement_id)
            suffix = f": {_clean(text)}" if text else ""
            lines.append(f"- {_clean(requirement_id, 80)}{suffix}")
        if len(exc.missing_ids) > DISPOSITION_REASK_MAX_IDS:
            lines.append("- ...")
    if exc.entry_defects:
        lines.append("Fix these defective entries:")
        for defect in exc.entry_defects[:DISPOSITION_REASK_MAX_IDS]:
            label = f" ({_clean(defect.requirement_id, 80)})" if defect.requirement_id else ""
            problems = [f"missing {', '.join(defect.missing_fields)}"] if defect.missing_fields else []
            if defect.invalid_fields:
                problems.append(f"invalid {', '.join(defect.invalid_fields)}")
            lines.append(f"- entry [{defect.index}]{label}: {'; '.join(problems)}")
        if len(exc.entry_defects) > DISPOSITION_REASK_MAX_IDS:
            lines.append("- ...")
    lines.extend([
        "Each entry must be an object with exactly these fields:",
        "- `requirement_id`: the exact surfaced signed ID (`hr-` followed by 64 hexadecimal characters);",
        f"- `disposition`: one of {DISPOSITION_VALUES_TEXT};",
        "- `evidence`: a non-blank string saying how the requirement was handled or why it is blocked or not applicable.",
    ])
    if exc.missing_ids:
        example_id = exc.missing_ids[0]
    else:
        example_id = next(
            (defect.requirement_id for defect in exc.entry_defects if defect.requirement_id),
            _PLACEHOLDER_REQUIREMENT_ID,
        )
    example = json.dumps(
        {
            "requirement_id": example_id,
            "disposition": "addressed",
            "evidence": "Describe the change that satisfies this requirement.",
        }
    )
    lines.append(f"Example entry: {example}")
    if kind in {"issue_implementation", "coder_followup"}:
        lines.append(
            "List only the IDs whose disposition is `addressed` in `human_requirements.addressed_ids`."
        )
    if kind == "coder_followup":
        lines.append("A `blocked` disposition requires `state: blocking`.")
    if kind == "issue_implementation":
        lines.append(
            "A `blocked` disposition keeps a positive `pr_number` valid; give the concrete reason in `evidence`."
        )
    lines.append("Fix every item above in one response and re-emit the complete structured response.")
    return "\n".join(lines) + "\n"
