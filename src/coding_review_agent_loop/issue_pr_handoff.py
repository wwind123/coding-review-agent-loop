"""Canonical issue-to-PR handoff record for issue reruns (#589).

After an issue implementation creates a validated open PR, a rerun of
`agent-loop issue <n>` (direct or plan-first) should resume reviewing that PR
instead of invoking a coder again and creating a duplicate. This module
defines the `AGENT_ISSUE_PR_HANDOFF` marker that records which PR is the
authoritative implementation PR for an issue, and the resolver that consults
it (falling back to the legacy exactly-one-open-PR GitHub search for issues
predating this marker) before any coder invocation.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal
from urllib.parse import urlparse

from .config import AgentLoopConfig
from .errors import AgentLoopError
from .expected_closure import ExpectedClosingContract, contract_hash, normalize_issue_ids
from .issue_pr_provenance import (
    IssuePrProvenanceScope,
    compare_issue_pr_provenance,
    parse_issue_pr_provenance_messages,
)
from .github import (
    IssueContext,
    OpenPrClosingMatch,
    PullRequestMetadata,
    find_open_pr_closing_issue,
    get_pr_state,
    get_pr_review_context,
    list_open_pr_bodies,
    parse_non_closing_issue_reference_evidence,
    post_issue_comment,
    post_trusted_issue_comment,
    read_pull_request_commit_metadata,
)
from .logging import log
from .plan_growth import PlanGrowthApprovalVerdict
from .pr_contract import PrExpectedClosingContract, find_latest_pr_contract
from .runner import Runner
from .protocol_markers import TrustedBody

SCHEMA_VERSION = 1
_VALID_FLOWS = {"issue-implementation", "approved-plan-implementation"}

AGENT_ISSUE_PR_HANDOFF_RE = re.compile(
    r"<!--\s*AGENT_ISSUE_PR_HANDOFF:\s*(?P<payload>[A-Za-z0-9+/=_-]+)\s*-->",
    re.I,
)


_UNSET_FALLBACK_SCOPE = object()


def _require_primary_issue_choice(
    issue_number: int, expected_ids: Sequence[int], *, kept_open: bool
) -> None:
    """The closing IDs retain the issue exactly when it is not kept open."""
    if kept_open and issue_number in expected_ids:
        raise AgentLoopError(
            f"Issue handoff contract closes issue #{issue_number} although it is recorded as "
            "kept open."
        )
    if not kept_open and issue_number not in expected_ids:
        raise AgentLoopError(
            f"Issue handoff contract must retain primary issue #{issue_number}."
        )


@dataclass(frozen=True)
class IssuePrHandoffMetadata:
    schema_version: int
    issue_number: int
    pr_number: int
    pr_url: str
    pr_head_sha: str
    flow: str
    plan_hash: str | None
    expected_closing_issue_ids: tuple[int, ...] = ()
    contract_hash: str | None = None
    supersedes_hash: str | None = None
    legacy_contract: bool = False
    # Approval-time plan-growth gate verdict (#1074).  ``None`` means the
    # record predates it; handoff-backed resume accepts such a record as
    # legacy by definition.  Only approved-plan records carry one.
    plan_growth_verdict: PlanGrowthApprovalVerdict | None = None
    # The PR only refers to its issue, which stays open after the merge
    # (#2271).  Only then may the closing IDs omit the issue or be empty.
    primary_issue_kept_open: bool = False

    def __post_init__(self) -> None:
        # Handoff records are issue-origin records, so the primary issue is
        # part of their contract unless the record explicitly keeps it open.
        # Preserve compatibility with callers that construct the pre-contract
        # dataclass without the new fields.
        if (
            not self.primary_issue_kept_open
            and not self.expected_closing_issue_ids
            and isinstance(self.issue_number, int)
            and not isinstance(self.issue_number, bool)
            and self.issue_number > 0
        ):
            object.__setattr__(self, "expected_closing_issue_ids", (self.issue_number,))
        if not self.expected_closing_issue_ids and not self.primary_issue_kept_open:
            return
        normalized = normalize_issue_ids(
            self.expected_closing_issue_ids,
            field_name="expected_closing_issue_ids",
        )
        assert normalized is not None
        _require_primary_issue_choice(
            self.issue_number, normalized, kept_open=self.primary_issue_kept_open
        )
        object.__setattr__(self, "expected_closing_issue_ids", normalized)
        if self.contract_hash is None:
            object.__setattr__(self, "contract_hash", contract_hash(normalized))


@dataclass(frozen=True)
class ResolvedIssuePr:
    pr_number: int
    source: Literal["canonical", "legacy-closing-reference"]
    evidence: IssuePrHandoffMetadata | OpenPrClosingMatch

    @property
    def metadata(self) -> IssuePrHandoffMetadata | None:
        return self.evidence if isinstance(self.evidence, IssuePrHandoffMetadata) else None

    @property
    def evidence_summary(self) -> str:
        if self.metadata is not None:
            return (
                "canonical marker "
                f"(flow={self.metadata.flow}, plan_hash={self.metadata.plan_hash or 'none'}, "
                f"pr_url={self.metadata.pr_url})"
            )
        match = self.evidence
        return "legacy-closing-reference " + "; ".join(
            f"keyword={item.keyword}, target={item.target_repo}#{item.issue_number}, "
            f"form={item.reference_form}, text={item.matched_text!r}"
            for item in match.evidence
        )


def _encode_json_payload(payload: dict[str, object]) -> str:
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def _decode_json_payload(encoded: str) -> dict[str, object]:
    try:
        payload = json.loads(base64.urlsafe_b64decode(encoded.encode("ascii")).decode("utf-8"))
    except (ValueError, UnicodeError, json.JSONDecodeError) as exc:
        raise AgentLoopError("Invalid AGENT_ISSUE_PR_HANDOFF payload.") from exc
    if not isinstance(payload, dict):
        raise AgentLoopError("Invalid AGENT_ISSUE_PR_HANDOFF payload.")
    return payload


def _encode_issue_pr_handoff_metadata(metadata: IssuePrHandoffMetadata) -> str:
    payload: dict[str, object] = {
        "schema_version": metadata.schema_version,
        "issue_number": metadata.issue_number,
        "pr_number": metadata.pr_number,
        "pr_url": metadata.pr_url,
        "pr_head_sha": metadata.pr_head_sha,
        "flow": metadata.flow,
        "plan_hash": metadata.plan_hash,
        "expected_closing_issue_ids": list(metadata.expected_closing_issue_ids),
        "contract_hash": metadata.contract_hash,
        "supersedes_hash": metadata.supersedes_hash,
    }
    # Emitted only when present, so every pre-verdict record keeps its exact
    # canonical encoding.
    if metadata.plan_growth_verdict is not None:
        payload["plan_growth_verdict"] = metadata.plan_growth_verdict.to_payload()
    if metadata.primary_issue_kept_open:
        payload["primary_issue_kept_open"] = True
    return _encode_json_payload(payload)


def _require_non_empty_str(payload: dict[str, object], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise AgentLoopError(
            f"Invalid AGENT_ISSUE_PR_HANDOFF payload: `{key}` must be a non-empty string."
        )
    return value


def _decode_issue_pr_handoff_metadata(encoded: str) -> IssuePrHandoffMetadata:
    payload = _decode_json_payload(encoded)
    raw_schema_version = payload.get("schema_version")
    if isinstance(raw_schema_version, bool) or not isinstance(raw_schema_version, int):
        raise AgentLoopError(
            "Invalid AGENT_ISSUE_PR_HANDOFF payload: `schema_version` must be an integer "
            "(not a bool or fractional value)."
        )
    schema_version = raw_schema_version
    if schema_version != SCHEMA_VERSION:
        raise AgentLoopError(
            f"Invalid AGENT_ISSUE_PR_HANDOFF payload: unsupported schema_version {schema_version}."
        )
    flow = payload.get("flow")
    if flow not in _VALID_FLOWS:
        raise AgentLoopError(f"Invalid AGENT_ISSUE_PR_HANDOFF payload: unknown flow {flow!r}.")
    raw_issue_number = payload.get("issue_number")
    raw_pr_number = payload.get("pr_number")
    if (
        isinstance(raw_issue_number, bool)
        or not isinstance(raw_issue_number, int)
        or isinstance(raw_pr_number, bool)
        or not isinstance(raw_pr_number, int)
    ):
        raise AgentLoopError(
            "Invalid AGENT_ISSUE_PR_HANDOFF payload: `issue_number`/`pr_number` must be integers."
        )
    issue_number = raw_issue_number
    pr_number = raw_pr_number
    if issue_number <= 0 or pr_number <= 0:
        raise AgentLoopError(
            "Invalid AGENT_ISSUE_PR_HANDOFF payload: `issue_number`/`pr_number` must be positive."
        )
    pr_url = _require_non_empty_str(payload, "pr_url")
    pr_head_sha = _require_non_empty_str(payload, "pr_head_sha")
    plan_hash = payload.get("plan_hash")
    if flow == "approved-plan-implementation":
        if not isinstance(plan_hash, str) or not plan_hash.strip():
            raise AgentLoopError(
                "Invalid AGENT_ISSUE_PR_HANDOFF payload: `plan_hash` is required for "
                "approved-plan-implementation flow."
            )
    elif plan_hash is not None:
        raise AgentLoopError(
            "Invalid AGENT_ISSUE_PR_HANDOFF payload: `plan_hash` must be absent for "
            "issue-implementation flow."
        )
    kept_open = "primary_issue_kept_open" in payload
    if kept_open and payload["primary_issue_kept_open"] is not True:
        raise AgentLoopError(
            "Invalid AGENT_ISSUE_PR_HANDOFF payload: `primary_issue_kept_open` must be true "
            "when present."
        )
    raw_expected = payload.get("expected_closing_issue_ids")
    if kept_open and raw_expected is None:
        raise AgentLoopError(
            "Invalid AGENT_ISSUE_PR_HANDOFF payload: `primary_issue_kept_open` requires "
            "expected_closing_issue_ids."
        )
    legacy_contract = raw_expected is None and payload.get("contract_hash") is None
    if raw_expected is None:
        expected_ids = (issue_number,)
    else:
        expected_ids = normalize_issue_ids(
            raw_expected, field_name="AGENT_ISSUE_PR_HANDOFF.expected_closing_issue_ids"
        )
        assert expected_ids is not None
        if kept_open and issue_number in expected_ids:
            raise AgentLoopError(
                "Invalid AGENT_ISSUE_PR_HANDOFF payload: `primary_issue_kept_open` contradicts "
                f"expected closing IDs that include issue #{issue_number}."
            )
        if not kept_open and issue_number not in expected_ids:
            raise AgentLoopError(
                "Invalid AGENT_ISSUE_PR_HANDOFF payload: expected closing IDs must retain "
                f"the primary issue #{issue_number}."
            )
    raw_contract_hash = payload.get("contract_hash")
    expected_contract_hash = contract_hash(expected_ids)
    if raw_contract_hash is None:
        handoff_contract_hash = expected_contract_hash
    elif isinstance(raw_contract_hash, str) and raw_contract_hash == expected_contract_hash:
        handoff_contract_hash = raw_contract_hash
    else:
        raise AgentLoopError(
            "Invalid AGENT_ISSUE_PR_HANDOFF payload: `contract_hash` does not match "
            "expected_closing_issue_ids."
        )
    supersedes_hash = payload.get("supersedes_hash")
    if supersedes_hash is not None and (
        not isinstance(supersedes_hash, str) or not supersedes_hash.strip()
    ):
        raise AgentLoopError(
            "Invalid AGENT_ISSUE_PR_HANDOFF payload: `supersedes_hash` is invalid."
        )
    plan_growth_verdict = None
    if "plan_growth_verdict" in payload:
        if flow != "approved-plan-implementation":
            raise AgentLoopError(
                "Invalid AGENT_ISSUE_PR_HANDOFF payload: `plan_growth_verdict` is only "
                "valid for approved-plan-implementation flow."
            )
        plan_growth_verdict = PlanGrowthApprovalVerdict.from_payload(
            payload["plan_growth_verdict"],
            context="Invalid AGENT_ISSUE_PR_HANDOFF payload: `plan_growth_verdict`",
        )
    return IssuePrHandoffMetadata(
        schema_version=schema_version,
        issue_number=issue_number,
        pr_number=pr_number,
        pr_url=pr_url,
        pr_head_sha=pr_head_sha,
        flow=str(flow),
        plan_hash=plan_hash if isinstance(plan_hash, str) else None,
        expected_closing_issue_ids=expected_ids,
        contract_hash=handoff_contract_hash,
        supersedes_hash=supersedes_hash if isinstance(supersedes_hash, str) else None,
        legacy_contract=legacy_contract,
        plan_growth_verdict=plan_growth_verdict,
        primary_issue_kept_open=kept_open,
    )


def _validate_issue_pr_handoff_url(url: str, *, repo: str, pr_number: int) -> None:
    parsed = urlparse(url)
    expected_path = f"/{repo}/pull/{pr_number}".casefold()
    if (
        parsed.scheme != "https"
        or parsed.netloc.casefold() != "github.com"
        or parsed.path.rstrip("/").casefold() != expected_path
        or parsed.query
        or parsed.fragment
    ):
        raise AgentLoopError(
            f"Invalid AGENT_ISSUE_PR_HANDOFF payload: `pr_url` {url!r} does not match "
            f"https://github.com/{repo}/pull/{pr_number}."
        )


@dataclass(frozen=True)
class IssuePrHandoffLineage:
    """The latest handoff record plus the record cross-side checks compare against.

    A same-PR approved-plan replacement (#936) changes only the plan hash: it
    is an issue-side record with no PR-side counterpart, and every such
    replacement shares the closing-ID contract digest of the record it
    replaces.  ``closing_base`` is therefore the most recent record that is
    not such a replacement; the PR-side closing contract authenticates against
    it, while the plan hash always comes from ``latest``.  A plan replacement
    is identified only by its plan-changing edge (plan hash plus its audit
    record), never by the closing-ID contract digest.

    The most recent plan-changing edge for the current PR is tracked
    independently of the closing base: ``replaced`` is the record whose plan
    was replaced, ``replacement`` the record that first named the new plan,
    and ``replacement_comment_index`` its comment.  A later closing-ID
    superset moves the base but never erases that edge, so the rebind stays
    verifiable for as long as the PR is bound to the replacement plan.
    """

    latest: IssuePrHandoffMetadata
    closing_base: IssuePrHandoffMetadata
    replaced: IssuePrHandoffMetadata | None = None
    replacement: IssuePrHandoffMetadata | None = None
    replacement_comment_index: int = -1
    latest_comment_index: int = -1
    # Every plan-changing edge of the current PR's lineage, oldest first, as
    # ``(replaced, replacement, comment_index)`` (#988).  The last entry is the
    # ``replaced``/``replacement`` edge above.
    replacement_edges: tuple[
        tuple[IssuePrHandoffMetadata, IssuePrHandoffMetadata, int], ...
    ] = ()

    @property
    def is_plan_replacement(self) -> bool:
        return self.replaced is not None


def find_latest_issue_pr_handoff(
    comments: Sequence[object], *, issue_number: int, repo: str
) -> IssuePrHandoffMetadata | None:
    lineage = resolve_issue_pr_handoff_lineage(comments, issue_number=issue_number, repo=repo)
    return lineage.latest if lineage is not None else None


def resolve_issue_pr_handoff_lineage(
    comments: Sequence[object], *, issue_number: int, repo: str
) -> IssuePrHandoffLineage | None:
    found: IssuePrHandoffMetadata | None = None
    closing_base: IssuePrHandoffMetadata | None = None
    replaced: IssuePrHandoffMetadata | None = None
    replacement: IssuePrHandoffMetadata | None = None
    replacement_index = -1
    found_index = -1
    edges: list[tuple[IssuePrHandoffMetadata, IssuePrHandoffMetadata, int]] = []
    from .pr_round_ingestion import record_body
    for comment_index, comment in enumerate(comments):
        body = record_body(comment)
        if not isinstance(body, str):
            continue
        for match in AGENT_ISSUE_PR_HANDOFF_RE.finditer(body):
            encoded = match.group("payload")
            metadata = _decode_issue_pr_handoff_metadata(encoded)
            canonical_encoded = _encode_issue_pr_handoff_metadata(metadata)
            if canonical_encoded != encoded:
                legacy_keys = {
                    "schema_version",
                    "issue_number",
                    "pr_number",
                    "pr_url",
                    "pr_head_sha",
                    "flow",
                    "plan_hash",
                }
                payload = _decode_json_payload(encoded)
                if set(payload) != legacy_keys:
                    raise AgentLoopError(
                        "AGENT_ISSUE_PR_HANDOFF record is not canonically encoded."
                    )
            if metadata.issue_number != issue_number:
                continue
            _validate_issue_pr_handoff_url(metadata.pr_url, repo=repo, pr_number=metadata.pr_number)
            if found is not None and found.pr_number == metadata.pr_number and found != metadata:
                if metadata.primary_issue_kept_open != found.primary_issue_kept_open:
                    # The contract hash covers closing IDs only, so a changed
                    # choice is never a valid supersession of either kind.
                    raise AgentLoopError(
                        "Divergent AGENT_ISSUE_PR_HANDOFF records were found for "
                        f"issue #{issue_number}: they disagree on whether it stays open."
                    )
                if metadata.supersedes_hash == found.contract_hash and set(
                    found.expected_closing_issue_ids
                ) < set(metadata.expected_closing_issue_ids):
                    if found.plan_hash != metadata.plan_hash:
                        # A superset that also changes the plan is a
                        # plan-changing edge in its own right.
                        replaced, replacement = found, metadata
                        replacement_index = comment_index
                        edges.append((found, metadata, comment_index))
                    found = closing_base = metadata
                    found_index = comment_index
                    continue
                if (
                    # An approved implementation plan may be replaced
                    # for the same PR without changing its closing
                    # issue contract.  The explicit supersession still
                    # prevents an unannotated divergent handoff from
                    # silently replacing the authoritative identity.
                    metadata.supersedes_hash == found.contract_hash
                    and found.flow == metadata.flow == "approved-plan-implementation"
                    and found.plan_hash != metadata.plan_hash
                    and set(found.expected_closing_issue_ids)
                    == set(metadata.expected_closing_issue_ids)
                ):
                    replaced, replacement = found, metadata
                    replacement_index = comment_index
                    edges.append((found, metadata, comment_index))
                    found = metadata
                    found_index = comment_index
                    continue
                raise AgentLoopError(
                    "Divergent AGENT_ISSUE_PR_HANDOFF records were found for "
                    f"issue #{issue_number}."
                )
            if found != metadata:
                # First record, or a record for a different PR: a new lineage.
                closing_base = metadata
                replaced = replacement = None
                replacement_index = -1
                edges = []
                found_index = comment_index
            found = metadata
    if found is None:
        return None
    assert closing_base is not None
    return IssuePrHandoffLineage(
        latest=found,
        closing_base=closing_base,
        replaced=replaced,
        replacement=replacement,
        replacement_comment_index=replacement_index,
        latest_comment_index=found_index,
        replacement_edges=tuple(edges),
    )


@dataclass(frozen=True)
class AuthenticatedCanonicalPr:
    """A canonical issue-to-PR handoff whose identity and contract are verified.

    Identity, URL, and closing-contract authentication are separated here
    from the `OPEN`-only gate that resume applies, so a staged parent can
    authenticate a *merged* child PR as completion evidence with exactly the
    same checks resume uses.
    """

    record: IssuePrHandoffMetadata
    state: str
    # The lineage the record was resolved from, so a direct-mode rerun can
    # match a later retirement record against it (#2212).
    lineage: IssuePrHandoffLineage | None = None

    @property
    def pr_number(self) -> int:
        return self.record.pr_number

    @property
    def pr_url(self) -> str:
        return self.record.pr_url


def authenticate_canonical_issue_pr(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    issue_number: int,
    issue_context: IssueContext,
) -> AuthenticatedCanonicalPr | None:
    """Authenticate the canonical PR recorded for an issue, whatever its state.

    Returns ``None`` when the issue carries no canonical
    `AGENT_ISSUE_PR_HANDOFF` record. Otherwise the recorded PR number, URL and
    expected-closing contract are reconciled against live GitHub state and the
    live PR state is returned; any mismatch raises, so an unauthenticatable
    record can never be read as evidence.
    """
    lineage = resolve_issue_pr_handoff_lineage(
        issue_context.comments, issue_number=issue_number, repo=config.repo
    )
    if lineage is None:
        return None
    canonical = lineage.latest
    # The PR-side closing contract is never rewritten by a same-PR plan
    # replacement, so it authenticates against the lineage base.
    closing_base = lineage.closing_base
    try:
        pr_context = get_pr_review_context(
            runner, config=config, pr_number=canonical.pr_number
        )
        actual = pr_context.metadata
        if actual.number != canonical.pr_number:
            raise AgentLoopError(
                f"GitHub returned PR #{actual.number} for canonical PR "
                f"#{canonical.pr_number}."
            )
        if not actual.url:
            raise AgentLoopError("GitHub returned no PR URL.")
        _validate_issue_pr_handoff_url(
            actual.url, repo=config.repo, pr_number=canonical.pr_number
        )
        if actual.url.casefold() != canonical.pr_url.casefold():
            raise AgentLoopError(
                f"recorded URL {canonical.pr_url!r} does not match GitHub URL "
                f"{actual.url!r}"
            )
        pr_contract = find_latest_pr_contract(
            pr_context.comments,
            repository=config.repo,
            pr_number=canonical.pr_number,
        )
        if pr_contract is not None and tuple(pr_contract.expected_closing_issue_ids) != tuple(
            closing_base.expected_closing_issue_ids
        ):
            raise AgentLoopError(
                "issue-side and PR-side expected closing contracts diverge: "
                f"issue side {closing_base.expected_closing_issue_ids!r}, PR side "
                f"{pr_contract.expected_closing_issue_ids!r}."
            )
        if pr_contract is not None and (
            pr_contract.primary_issue_number != closing_base.issue_number
            or pr_contract.origin_flow != closing_base.flow
            or pr_contract.contract_hash != closing_base.contract_hash
            or pr_contract.supersedes_hash != closing_base.supersedes_hash
            or pr_contract.primary_issue_kept_open != closing_base.primary_issue_kept_open
        ):
            raise AgentLoopError(
                "issue-side and PR-side expected closing contract metadata diverge: "
                "primary issue, origin flow, hash, or supersession lineage differs."
            )
        state = get_pr_state(runner, config=config, pr_number=canonical.pr_number)
    except AgentLoopError as exc:
        raise AgentLoopError(
            f"Canonical handoff record for issue #{issue_number} references PR "
            f"#{canonical.pr_number}, but its state could not be determined in {config.repo} "
            f"({exc}). Verify the PR exists and rerun `agent-loop pr {canonical.pr_number}` "
            "directly to continue, or close/select the correct duplicate."
        ) from exc
    return AuthenticatedCanonicalPr(record=canonical, state=state, lineage=lineage)


def resolve_canonical_pr_for_issue(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    issue_number: int,
    issue_context: IssueContext,
    expected_fallback_scope: IssuePrProvenanceScope | None | object = _UNSET_FALLBACK_SCOPE,
    defer_terminal: bool = False,
) -> ResolvedIssuePr | None:
    """Resolve the PR a rerun of `agent-loop issue <issue_number>` should resume.

    Consults the canonical `AGENT_ISSUE_PR_HANDOFF` record first; if none
    exists, falls back to strong closing-reference recovery for issues
    predating this marker. A canonical marker is authoritative: malformed,
    stale, or mismatched remote state raises instead of falling through to a
    potentially unrelated PR.
    """
    if config.dry_run:
        return None
    from .execution_retirement import execution_view
    issue_context = execution_view(config, issue_context)
    authenticated = authenticate_canonical_issue_pr(
        runner, config=config, issue_number=issue_number, issue_context=issue_context
    )
    if authenticated is not None:
        if defer_terminal and authenticated.state in {"CLOSED", "MERGED"}:
            return None
        if authenticated.state != "OPEN":
            raise AgentLoopError(
                f"Canonical handoff record for issue #{issue_number} references PR "
                f"#{authenticated.pr_number}, which is {authenticated.state}, not OPEN. Rerun "
                f"`agent-loop pr {authenticated.pr_number}` directly if that PR should still be "
                "reviewed, or close/select the correct duplicate before rerunning the issue."
            )
        return ResolvedIssuePr(
            pr_number=authenticated.pr_number, source="canonical", evidence=authenticated.record
        )
    return _resolve_legacy_closing_reference(
        runner,
        config=config,
        issue_number=issue_number,
        expected_fallback_scope=expected_fallback_scope,
    )


def _resolve_legacy_closing_reference(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    issue_number: int,
    expected_fallback_scope: IssuePrProvenanceScope | None | object,
) -> ResolvedIssuePr | None:
    if expected_fallback_scope is _UNSET_FALLBACK_SCOPE:
        expected_fallback_scope = IssuePrProvenanceScope(
            repository=config.repo, issue_number=issue_number, flow="direct"
        )
    legacy_match = find_open_pr_closing_issue(
        runner,
        config=config,
        issue_number=issue_number,
        expected_scope=expected_fallback_scope,
    )
    if (
        legacy_match is None
        and config.keep_open_issue_number == issue_number
        and isinstance(expected_fallback_scope, IssuePrProvenanceScope)
    ):
        legacy_match = find_open_pr_keeping_issue_open(
            runner,
            config=config,
            issue_number=issue_number,
            expected_scope=expected_fallback_scope,
        )
    if legacy_match is None:
        return None
    return ResolvedIssuePr(
        pr_number=legacy_match.pr_number,
        source="legacy-closing-reference",
        evidence=legacy_match,
    )


def find_open_pr_keeping_issue_open(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    issue_number: int,
    expected_scope: IssuePrProvenanceScope,
) -> OpenPrClosingMatch | None:
    """Find the one open ``Refs #N`` PR that this issue's implementation created.

    Covers a ``--keep-issue-open`` run interrupted between PR creation and the
    handoff record (#2271).  ``Refs`` is weak evidence, so commit provenance
    selects the PR: a candidate without the expected trailer is skipped, while
    an unreadable listing or commit history stops the run, because treating it
    as "no match" would create a duplicate PR.
    """
    matches: list[OpenPrClosingMatch] = []
    for item in list_open_pr_bodies(runner, config=config, strict=True):
        body = item["body"]
        evidence = parse_non_closing_issue_reference_evidence(
            body if isinstance(body, str) else None,
            repo=config.repo,
            issue_number=issue_number,
        )
        if not evidence:
            continue
        number = int(item["number"])
        try:
            commits = read_pull_request_commit_metadata(
                runner, config=config, pr_number=number
            )
        except AgentLoopError as exc:
            raise AgentLoopError(
                f"Open PR #{number} refers to issue #{issue_number}, but its commit provenance "
                f"could not be read: {exc} Rerun the same command once GitHub is readable, or "
                f"resume PR #{number} with `agent-loop pr {number}`."
            ) from exc
        try:
            compare_issue_pr_provenance(
                parse_issue_pr_provenance_messages(commit.message for commit in commits),
                expected=expected_scope,
            )
        except AgentLoopError as exc:
            log(
                config,
                f"Issue #{issue_number}: open PR #{number} refers to the issue but is not its "
                f"recorded implementation; skipping it ({exc})",
            )
            continue
        matches.append(OpenPrClosingMatch(number, evidence))
    if len(matches) > 1:
        numbers = ", ".join(f"#{match.pr_number}" for match in matches)
        raise AgentLoopError(
            f"Multiple open PRs ({numbers}) refer to issue #{issue_number} and carry its "
            "implementation provenance; cannot automatically determine which to resume. Close "
            "the duplicate PR(s), then rerun the same command."
        )
    return matches[0] if matches else None


@dataclass(frozen=True)
class RecoveredClosingContract:
    """What is recorded about closing issues for a PR that a rerun found."""

    issue_ids: tuple[int, ...] | None
    keep_open: bool = False
    # Set only for a PR found without a handoff whose PR-side record exists.
    pr_record: PrExpectedClosingContract | None = None

    def reuses_pr_record(self, contract: ExpectedClosingContract) -> bool:
        """The PR-side record already states ``contract``; never post it twice."""
        return (
            self.pr_record is not None
            and self.pr_record.expected_closing_issue_ids == contract.issue_ids
            and self.pr_record.primary_issue_kept_open == contract.keep_open
        )

    def settle(self, contract: ExpectedClosingContract) -> ExpectedClosingContract:
        """Keep the recorded supersession hash when the record is reused.

        The resolver returns no hash for an equal contract, and a handoff
        without it would not authenticate against the PR-side record.
        """
        if self.pr_record is None or not self.reuses_pr_record(contract):
            return contract
        return replace(contract, supersedes_hash=self.pr_record.supersedes_hash)


def recover_closing_contract(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    issue_number: int,
    resolved: ResolvedIssuePr | None,
    flow: str,
) -> RecoveredClosingContract:
    """Return the recorded closing contract of the PR an issue rerun resumes."""
    if resolved is None:
        return RecoveredClosingContract(None)
    if resolved.metadata is not None:
        return RecoveredClosingContract(
            resolved.metadata.expected_closing_issue_ids,
            keep_open=resolved.metadata.primary_issue_kept_open,
        )
    if config.keep_open_issue_number != issue_number:
        return RecoveredClosingContract((issue_number,))
    # With --keep-issue-open a PR found without a handoff has no assumed
    # contract: use its PR-side record, or resolve a fresh contract.
    pr_context = get_pr_review_context(runner, config=config, pr_number=resolved.pr_number)
    record = find_latest_pr_contract(
        pr_context.comments, repository=config.repo, pr_number=resolved.pr_number
    )
    if record is None:
        return RecoveredClosingContract(None)
    if record.primary_issue_number != issue_number or record.origin_flow != flow:
        raise AgentLoopError(
            f"PR #{resolved.pr_number} records an expected closing contract for issue "
            f"#{record.primary_issue_number} (flow {record.origin_flow}), not for issue "
            f"#{issue_number} (flow {flow}). No durable metadata changed; review it with "
            f"`agent-loop pr {resolved.pr_number}`."
        )
    return RecoveredClosingContract(
        record.expected_closing_issue_ids,
        keep_open=record.primary_issue_kept_open,
        pr_record=record,
    )


@dataclass(frozen=True)
class DirectIssuePrResolution:
    """What a direct-mode (`--no-plan`) issue rerun should do (#2212).

    ``resolved`` keeps the ``ResolvedIssuePr | None`` meaning of
    :func:`resolve_canonical_pr_for_issue`.  ``retired`` is the canonical
    handoff whose PR was closed unmerged and is therefore abandoned;
    ``retirement_needed`` says no handoff-retirement record names it yet, so
    the caller must post one before any coder invocation.
    """

    resolved: ResolvedIssuePr | None
    retired: AuthenticatedCanonicalPr | None = None
    retirement_needed: bool = False


def resolve_direct_canonical_pr_for_issue(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    issue_number: int,
    issue_context: IssueContext,
    expected_fallback_scope: IssuePrProvenanceScope | None | object = _UNSET_FALLBACK_SCOPE,
) -> DirectIssuePrResolution:
    """Direct-mode resolver: a CLOSED (unmerged) canonical PR is abandoned (#2212).

    Unlike :func:`resolve_canonical_pr_for_issue`, a live-CLOSED canonical
    handoff PR does not raise: it is reported as retired so the caller can
    record the retirement and start a fresh attempt.  A MERGED PR still
    raises.  A PR named by an authenticated handoff-retirement record is
    never resumed or adopted again: if it was reopened before a newer handoff
    exists, or if the legacy open-PR fallback surfaces it, this raises.
    """
    if config.dry_run:
        return DirectIssuePrResolution(resolved=None)
    from .execution_retirement import execution_view
    issue_context = execution_view(config, issue_context)
    retirements = find_issue_pr_handoff_retirements(
        issue_context.comments, issue_number=issue_number, repo=config.repo
    )
    authenticated = authenticate_canonical_issue_pr(
        runner, config=config, issue_number=issue_number, issue_context=issue_context
    )
    retired: AuthenticatedCanonicalPr | None = None
    retirement_needed = False
    if authenticated is not None:
        recorded = _matching_retirement(authenticated, retirements) is not None
        if authenticated.state == "OPEN":
            if recorded:
                raise AgentLoopError(
                    f"Canonical handoff to PR #{authenticated.pr_number} for issue "
                    f"#{issue_number} was retired because the PR was closed unmerged, but the "
                    "PR is OPEN again and no newer handoff exists. Close PR "
                    f"#{authenticated.pr_number} again to continue the fresh attempt, or "
                    f"review it directly with `agent-loop pr {authenticated.pr_number}`."
                )
            return DirectIssuePrResolution(
                resolved=ResolvedIssuePr(
                    pr_number=authenticated.pr_number,
                    source="canonical",
                    evidence=authenticated.record,
                )
            )
        if authenticated.state != "CLOSED":
            raise AgentLoopError(
                f"Canonical handoff record for issue #{issue_number} references PR "
                f"#{authenticated.pr_number}, which is {authenticated.state}, not OPEN. Rerun "
                f"`agent-loop pr {authenticated.pr_number}` directly if that PR should still be "
                "reviewed, or close/select the correct duplicate before rerunning the issue."
            )
        retired = authenticated
        retirement_needed = not recorded
    resolved = _resolve_legacy_closing_reference(
        runner,
        config=config,
        issue_number=issue_number,
        expected_fallback_scope=expected_fallback_scope,
    )
    if resolved is not None:
        retired_numbers = {record.pr_number for _index, record in retirements}
        if retired is not None:
            retired_numbers.add(retired.pr_number)
        if resolved.pr_number in retired_numbers:
            raise AgentLoopError(
                f"Open PR #{resolved.pr_number} references issue #{issue_number}, but its "
                "earlier handoff was retired because it was closed unmerged. Issue mode will "
                f"not adopt a retired PR again. Close PR #{resolved.pr_number} to start a "
                f"fresh attempt, or review it directly with `agent-loop pr {resolved.pr_number}`."
            )
    return DirectIssuePrResolution(
        resolved=resolved, retired=retired, retirement_needed=retirement_needed
    )


def require_pr_metadata_for_handoff(metadata: PullRequestMetadata) -> tuple[str, str]:
    """Return `(pr_url, pr_head_sha)`, raising if either is unavailable.

    Guards every handoff-posting call site so a record is never posted with
    an incomplete PR URL or head SHA.
    """
    if not metadata.url:
        raise AgentLoopError(
            f"Cannot record issue-to-PR handoff for PR #{metadata.number}: PR URL is unavailable."
        )
    if not metadata.head_sha:
        raise AgentLoopError(
            f"Cannot record issue-to-PR handoff for PR #{metadata.number}: PR head SHA is unavailable."
        )
    return metadata.url, metadata.head_sha


def format_issue_pr_handoff_comment(
    *,
    issue_number: int,
    pr_number: int,
    pr_url: str,
    pr_head_sha: str,
    flow: str,
    plan_hash: str | None,
    expected_closing_issue_ids: Sequence[int] | None = None,
    supersedes_hash: str | None = None,
    plan_growth_verdict: PlanGrowthApprovalVerdict | None = None,
    primary_issue_kept_open: bool = False,
) -> str:
    expected_ids = normalize_issue_ids(
        (expected_closing_issue_ids or ()) if primary_issue_kept_open
        else (expected_closing_issue_ids or (issue_number,)),
        field_name="expected_closing_issue_ids",
    )
    assert expected_ids is not None
    _require_primary_issue_choice(
        issue_number, expected_ids, kept_open=primary_issue_kept_open
    )
    metadata = IssuePrHandoffMetadata(
        schema_version=SCHEMA_VERSION,
        issue_number=issue_number,
        pr_number=pr_number,
        pr_url=pr_url,
        pr_head_sha=pr_head_sha,
        flow=flow,
        plan_hash=plan_hash,
        expected_closing_issue_ids=expected_ids,
        contract_hash=contract_hash(expected_ids),
        supersedes_hash=supersedes_hash,
        plan_growth_verdict=plan_growth_verdict,
        primary_issue_kept_open=primary_issue_kept_open,
    )
    encoded_metadata = _encode_issue_pr_handoff_metadata(metadata)
    if _encode_issue_pr_handoff_metadata(_decode_issue_pr_handoff_metadata(encoded_metadata)) != encoded_metadata:
        raise AgentLoopError("Issue-to-PR handoff failed canonical rendering validation.")
    lines = [
        f"Issue #{issue_number} implementation handed off to PR #{pr_number}.",
        "",
        f"Flow: {flow}",
        f"PR: {pr_url}",
        f"PR head SHA: {pr_head_sha}",
    ]
    if plan_hash:
        lines.append(f"Plan hash: {plan_hash}")
    if plan_growth_verdict is not None:
        lines.append(f"Plan-growth gate at approval: {plan_growth_verdict.describe()}.")
    lines.append(
        "Expected closing issues: "
        + (", ".join(f"#{item}" for item in expected_ids) or "(none)")
        + "."
    )
    if primary_issue_kept_open:
        lines.append(f"Issue #{issue_number} stays open.")
    lines.extend(
        [
            "",
            "Reruns of `agent-loop issue` for this issue will resume review of this PR instead of "
            "invoking a coder again.",
            "",
            f"<!-- AGENT_ISSUE_PR_HANDOFF: {encoded_metadata} -->",
            "-- coding-review-agent-loop",
        ]
    )
    return "\n".join(lines)


def post_issue_pr_handoff_comment(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    issue_number: int,
    pr_number: int,
    pr_url: str,
    pr_head_sha: str,
    flow: str,
    plan_hash: str | None,
    expected_closing_issue_ids: Sequence[int] | None = None,
    supersedes_hash: str | None = None,
    plan_growth_verdict: PlanGrowthApprovalVerdict | None = None,
    primary_issue_kept_open: bool = False,
) -> None:
    post_trusted_issue_comment(
        runner,
        config=config,
        issue_number=issue_number,
        body=TrustedBody.canonical(
            format_issue_pr_handoff_comment(
                issue_number=issue_number,
                pr_number=pr_number,
                pr_url=pr_url,
                pr_head_sha=pr_head_sha,
                flow=flow,
                plan_hash=plan_hash,
                expected_closing_issue_ids=expected_closing_issue_ids,
                supersedes_hash=supersedes_hash,
                plan_growth_verdict=plan_growth_verdict,
                primary_issue_kept_open=primary_issue_kept_open,
            ),
            expected_tokens=("AGENT_ISSUE_PR_HANDOFF",),
        ),
    )


# ---------------------------------------------------------------------------
# Handoff retirement records (#2212).
#
# A direct-mode issue rerun retires a canonical handoff whose PR was closed
# unmerged.  The orchestrator posts this record on the issue before the fresh
# attempt's coder runs, so later reruns and readers see why the issue has
# more than one PR and never adopt the retired PR again.
# ---------------------------------------------------------------------------

RETIREMENT_SCHEMA_VERSION = 1
RETIREMENT_REASON_CLOSED_UNMERGED = "closed-unmerged"
_RETIREMENT_REASONS = frozenset({RETIREMENT_REASON_CLOSED_UNMERGED})
_RETIREMENT_KEYS = frozenset(
    {"schema_version", "issue_number", "pr_number", "pr_url", "contract_hash", "reason"}
)

AGENT_ISSUE_PR_RETIREMENT_RE = re.compile(
    r"<!--\s*AGENT_ISSUE_PR_RETIREMENT:\s*(?P<payload>[A-Za-z0-9+/=_-]+)\s*-->",
    re.I,
)


@dataclass(frozen=True)
class IssuePrHandoffRetirement:
    issue_number: int
    pr_number: int
    pr_url: str
    contract_hash: str | None
    reason: str = RETIREMENT_REASON_CLOSED_UNMERGED
    schema_version: int = RETIREMENT_SCHEMA_VERSION


def encode_issue_pr_handoff_retirement(record: IssuePrHandoffRetirement) -> str:
    return _encode_json_payload(
        {
            "schema_version": record.schema_version,
            "issue_number": record.issue_number,
            "pr_number": record.pr_number,
            "pr_url": record.pr_url,
            "contract_hash": record.contract_hash,
            "reason": record.reason,
        }
    )


def _positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def decode_issue_pr_handoff_retirement(encoded: str) -> IssuePrHandoffRetirement:
    try:
        payload = json.loads(base64.urlsafe_b64decode(encoded.encode("ascii")).decode("utf-8"))
    except (ValueError, UnicodeError, json.JSONDecodeError) as exc:
        raise AgentLoopError("Invalid issue-to-PR handoff retirement payload.") from exc
    if not isinstance(payload, dict) or set(payload) != _RETIREMENT_KEYS:
        raise AgentLoopError("Invalid issue-to-PR handoff retirement payload: unexpected fields.")
    contract = payload["contract_hash"]
    if (
        payload["schema_version"] != RETIREMENT_SCHEMA_VERSION
        or not _positive_int(payload["issue_number"])
        or not _positive_int(payload["pr_number"])
        or not isinstance(payload["pr_url"], str)
        or not payload["pr_url"]
        or not (contract is None or (isinstance(contract, str) and contract))
        or payload["reason"] not in _RETIREMENT_REASONS
    ):
        raise AgentLoopError("Invalid issue-to-PR handoff retirement payload.")
    record = IssuePrHandoffRetirement(
        issue_number=payload["issue_number"],
        pr_number=payload["pr_number"],
        pr_url=payload["pr_url"],
        contract_hash=contract,
        reason=payload["reason"],
    )
    if encode_issue_pr_handoff_retirement(record) != encoded:
        raise AgentLoopError("Issue-to-PR handoff retirement record is not canonically encoded.")
    return record


def find_issue_pr_handoff_retirements(
    comments: Sequence[object], *, issue_number: int, repo: str
) -> tuple[tuple[int, IssuePrHandoffRetirement], ...]:
    """Every retirement record for ``issue_number`` with its comment index.

    Reads the invocation-actor projection (``record_body``) of the same
    authenticated issue view the handoff lineage uses, so records from other
    authors are never seen.  Records for other issues or with a URL that does
    not name the recorded PR in ``repo`` are ignored.
    """
    from .pr_round_ingestion import record_body
    found: list[tuple[int, IssuePrHandoffRetirement]] = []
    for comment_index, comment in enumerate(comments):
        body = record_body(comment)
        if not isinstance(body, str):
            continue
        for match in AGENT_ISSUE_PR_RETIREMENT_RE.finditer(body):
            record = decode_issue_pr_handoff_retirement(match.group("payload"))
            if record.issue_number != issue_number:
                continue
            try:
                _validate_issue_pr_handoff_url(
                    record.pr_url, repo=repo, pr_number=record.pr_number
                )
            except AgentLoopError:
                continue
            found.append((comment_index, record))
    return tuple(found)


def retirement_matches_lineage(
    lineage: IssuePrHandoffLineage,
    comment_index: int,
    record: IssuePrHandoffRetirement,
) -> bool:
    """Whether ``record`` (at ``comment_index``) retires exactly ``lineage``'s handoff.

    The retirement must be posted after the lineage's latest record and name
    its issue, PR number, URL and closing-contract hash.  Direct-mode reruns
    and plan-first execution retirement share this predicate (#2213), so the
    two can never disagree about which handoff a record retires.
    """
    base = lineage.closing_base
    latest = lineage.latest
    return (
        comment_index > lineage.latest_comment_index
        and record.issue_number == base.issue_number
        and record.pr_number == latest.pr_number
        and record.pr_url.casefold() == latest.pr_url.casefold()
        and record.contract_hash == base.contract_hash
    )


def _matching_retirement(
    authenticated: AuthenticatedCanonicalPr,
    retirements: Sequence[tuple[int, IssuePrHandoffRetirement]],
) -> IssuePrHandoffRetirement | None:
    """A retirement of exactly this canonical handoff, posted after it."""
    lineage = authenticated.lineage
    if lineage is None:
        return None
    for comment_index, record in retirements:
        if retirement_matches_lineage(lineage, comment_index, record):
            return record
    return None


def format_issue_pr_handoff_retirement_comment(record: IssuePrHandoffRetirement) -> str:
    encoded = encode_issue_pr_handoff_retirement(record)
    if encode_issue_pr_handoff_retirement(decode_issue_pr_handoff_retirement(encoded)) != encoded:
        raise AgentLoopError("Issue-to-PR handoff retirement failed canonical rendering validation.")
    return "\n".join(
        [
            f"Issue #{record.issue_number} handoff to PR #{record.pr_number} retired: "
            "the PR was closed without merging.",
            "",
            f"Retired PR: {record.pr_url}",
            "",
            "A direct-mode rerun of `agent-loop issue` starts a fresh implementation; its new "
            f"handoff becomes canonical. Issue mode will not resume or adopt PR "
            f"#{record.pr_number} again, even if it is reopened.",
            "",
            f"<!-- AGENT_ISSUE_PR_RETIREMENT: {encoded} -->",
            "-- coding-review-agent-loop",
        ]
    )


def post_issue_pr_handoff_retirement_comment(
    runner: Runner,
    *,
    config: AgentLoopConfig,
    issue_number: int,
    retired: AuthenticatedCanonicalPr,
) -> IssuePrHandoffRetirement:
    base = retired.lineage.closing_base if retired.lineage is not None else retired.record
    record = IssuePrHandoffRetirement(
        issue_number=issue_number,
        pr_number=retired.pr_number,
        pr_url=retired.pr_url,
        contract_hash=base.contract_hash,
    )
    post_trusted_issue_comment(
        runner,
        config=config,
        issue_number=issue_number,
        body=TrustedBody.canonical(
            format_issue_pr_handoff_retirement_comment(record),
            expected_tokens=("AGENT_ISSUE_PR_RETIREMENT",),
        ),
    )
    return record


# ---------------------------------------------------------------------------
# Version 2: transaction-bound handoff records (#827).
#
# A separate codec.  ``resolve_issue_pr_handoff_lineage`` and the version-1
# decoder are deliberately not taught version 2 and keep rejecting it, so a
# comment snapshot that was not read through the author-authenticated reader
# can never be interpreted as a version-2 record.
# ---------------------------------------------------------------------------

HANDOFF_V2_SCHEMA_VERSION = 2
_TRANSACTION_ID_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_V2_HEAD_SHA_RE = re.compile(r"\A(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
_V2_PLAN_HASH_RE = re.compile(r"\A[0-9a-f]{16}\Z")
_V2_PR_URL_RE = re.compile(
    r"\Ahttps://github\.com/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/pull/(?P<number>[1-9][0-9]*)\Z"
)


@dataclass(frozen=True)
class IssuePrHandoffMetadataV2:
    issue_number: int
    pr_number: int
    pr_url: str
    pr_head_sha: str
    flow: str
    plan_hash: str | None
    expected_closing_issue_ids: tuple[int, ...]
    contract_hash: str
    transaction_id: str
    schema_version: int = HANDOFF_V2_SCHEMA_VERSION


def encode_issue_pr_handoff_v2(metadata: IssuePrHandoffMetadataV2) -> str:
    return _encode_json_payload(
        {
            "schema_version": metadata.schema_version,
            "issue_number": metadata.issue_number,
            "pr_number": metadata.pr_number,
            "pr_url": metadata.pr_url,
            "pr_head_sha": metadata.pr_head_sha,
            "flow": metadata.flow,
            "plan_hash": metadata.plan_hash,
            "expected_closing_issue_ids": list(metadata.expected_closing_issue_ids),
            "contract_hash": metadata.contract_hash,
            "transaction_id": metadata.transaction_id,
        }
    )


def decode_issue_pr_handoff_v2(encoded: str) -> IssuePrHandoffMetadataV2:
    payload = _decode_json_payload(encoded)
    required = {
        "schema_version",
        "issue_number",
        "pr_number",
        "pr_url",
        "pr_head_sha",
        "flow",
        "plan_hash",
        "expected_closing_issue_ids",
        "contract_hash",
        "transaction_id",
    }
    prefix = "Invalid AGENT_ISSUE_PR_HANDOFF v2 payload"
    if set(payload) != required:
        raise AgentLoopError(f"{prefix}: expected exactly {', '.join(sorted(required))}.")
    version = payload["schema_version"]
    if isinstance(version, bool) or version != HANDOFF_V2_SCHEMA_VERSION:
        raise AgentLoopError(f"{prefix}: schema_version must be 2.")
    numbers: dict[str, int] = {}
    for key in ("issue_number", "pr_number"):
        value = payload[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise AgentLoopError(f"{prefix}: `{key}` must be a positive integer.")
        numbers[key] = value
    pr_url = _require_non_empty_str(payload, "pr_url")
    pr_head_sha = _require_non_empty_str(payload, "pr_head_sha")
    url_match = _V2_PR_URL_RE.match(pr_url)
    if url_match is None or int(url_match.group("number")) != numbers["pr_number"]:
        raise AgentLoopError(f"{prefix}: `pr_url` is not this PR's canonical GitHub URL.")
    if _V2_HEAD_SHA_RE.match(pr_head_sha) is None:
        raise AgentLoopError(f"{prefix}: `pr_head_sha` must be a full lowercase commit SHA.")
    flow = payload["flow"]
    if flow not in _VALID_FLOWS:
        raise AgentLoopError(f"{prefix}: unknown flow {flow!r}.")
    plan_hash = payload["plan_hash"]
    if flow == "approved-plan-implementation":
        if not isinstance(plan_hash, str) or _V2_PLAN_HASH_RE.match(plan_hash) is None:
            raise AgentLoopError(
                f"{prefix}: `plan_hash` is required for approved-plan-implementation flow."
            )
    elif plan_hash is not None:
        raise AgentLoopError(
            f"{prefix}: `plan_hash` must be absent for issue-implementation flow."
        )
    expected_ids = normalize_issue_ids(
        payload["expected_closing_issue_ids"],
        field_name="AGENT_ISSUE_PR_HANDOFF.expected_closing_issue_ids",
    )
    assert expected_ids is not None
    if list(expected_ids) != payload["expected_closing_issue_ids"]:
        raise AgentLoopError(f"{prefix}: expected closing IDs are not canonical.")
    if numbers["issue_number"] not in expected_ids:
        raise AgentLoopError(
            f"{prefix}: expected closing IDs must retain the primary issue "
            f"#{numbers['issue_number']}."
        )
    digest = payload["contract_hash"]
    if not isinstance(digest, str) or digest != contract_hash(expected_ids):
        raise AgentLoopError(
            f"{prefix}: `contract_hash` does not match expected_closing_issue_ids."
        )
    transaction_id = payload["transaction_id"]
    if not isinstance(transaction_id, str) or _TRANSACTION_ID_RE.match(transaction_id) is None:
        raise AgentLoopError(f"{prefix}: `transaction_id` is invalid.")
    metadata = IssuePrHandoffMetadataV2(
        issue_number=numbers["issue_number"],
        pr_number=numbers["pr_number"],
        pr_url=pr_url,
        pr_head_sha=pr_head_sha,
        flow=str(flow),
        plan_hash=plan_hash if isinstance(plan_hash, str) else None,
        expected_closing_issue_ids=expected_ids,
        contract_hash=digest,
        transaction_id=transaction_id,
    )
    if encode_issue_pr_handoff_v2(metadata) != encoded:
        raise AgentLoopError(f"{prefix}: record is not canonically encoded.")
    return metadata


def issue_pr_handoff_payload_schema_version(encoded: str) -> object:
    """Peek at a payload's declared version without interpreting the record."""
    return _decode_json_payload(encoded).get("schema_version")


def decode_issue_pr_handoff_record(
    encoded: str,
) -> IssuePrHandoffMetadata | IssuePrHandoffMetadataV2:
    """Decode one handoff record of either schema version.

    Both versions share one record label, so the declared version selects
    the decoder.  A malformed payload raises ``AgentLoopError``.
    """
    if issue_pr_handoff_payload_schema_version(encoded) == HANDOFF_V2_SCHEMA_VERSION:
        return decode_issue_pr_handoff_v2(encoded)
    return _decode_issue_pr_handoff_metadata(encoded)


def issue_pr_handoff_record_hash(
    metadata: IssuePrHandoffMetadata | IssuePrHandoffMetadataV2,
) -> str:
    """Hash the full canonical payload of one handoff record."""
    encoded = (
        encode_issue_pr_handoff_v2(metadata)
        if isinstance(metadata, IssuePrHandoffMetadataV2)
        else _encode_issue_pr_handoff_metadata(metadata)
    )
    return hashlib.sha256(base64.urlsafe_b64decode(encoded.encode("ascii"))).hexdigest()


def format_issue_pr_handoff_v2_comment(metadata: IssuePrHandoffMetadataV2, *, repo: str) -> str:
    encoded = encode_issue_pr_handoff_v2(metadata)
    if encode_issue_pr_handoff_v2(decode_issue_pr_handoff_v2(encoded)) != encoded:
        raise AgentLoopError("Issue-to-PR handoff failed canonical rendering validation.")
    _validate_issue_pr_handoff_url(metadata.pr_url, repo=repo, pr_number=metadata.pr_number)
    lines = [
        f"Issue #{metadata.issue_number} implementation handed off to PR #{metadata.pr_number}.",
        "",
        f"Flow: {metadata.flow}",
        f"PR: {metadata.pr_url}",
        f"PR head SHA: {metadata.pr_head_sha}",
    ]
    if metadata.plan_hash:
        lines.append(f"Plan hash: {metadata.plan_hash}")
    lines.extend(
        [
            "Expected closing issues: "
            + ", ".join(f"#{item}" for item in metadata.expected_closing_issue_ids)
            + ".",
            f"Workflow transaction: {metadata.transaction_id}",
            "",
            f"<!-- AGENT_ISSUE_PR_HANDOFF: {encoded} -->",
            "-- coding-review-agent-loop",
        ]
    )
    return "\n".join(lines)
