"""Prompt builders for coder and reviewer agent turns."""

from __future__ import annotations

import functools
import inspect
import json
import shlex
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from . import prompt_support
from .agents.base import AgentName
from .agents.registry import agent_display_name, agent_signature
from .architecture_context import ArchitecturePair, ArchitectureSnapshot, architecture_material
from .config import AgentLoopConfig, phased_delivery_guard_active, reviewers
from .decomposition import (
    INHERITED_SCENARIO_FIELDS,
    InheritedMatrixBinding,
    InheritedRowDifference,
    approved_plan_hash,
)
from .errors import AgentLoopError
from .github import HumanReviewRequirement, IssueContext, PullRequestChecks, PullRequestMetadata
from .issue_pr_provenance import IssuePrProvenanceScope
from .memory import AgentMemoryContext
from .managed_ci_types import (
    ManagedCiCreationIntent,
    UNPROTECTED_OVERRIDE_TRAILER,
)
from .protocol import UnresolvedReviewItem, is_failed_discuss_response
from .protocol_risk import (
    RISK_TEST_MATRIX_CHANGE_CONTAINER_KEYS,
    RISK_TEST_MATRIX_CHANGE_KEYS,
    RISK_TEST_MATRIX_OPTIONAL_KEYS,
    RISK_TEST_MATRIX_REQUIRED_KEYS,
    RISK_TEST_MATRIX_ROW_KEYS,
    risk_test_matrix_prompt_examples,
    semantic_risk_claim_schema_text,
)
from .protocol_discuss_types import (
    ParsedDiscussAgenda,
    ParsedDiscussAnswer,
    ParsedDiscussRoundSynthesis,
    ParsedDiscussResponse,
)
from .protocol_discuss import (
    discuss_round_synthesis_payload,
)
from .protocol_markers import sanitize_historical_text
from .risk_coverage_map import coverage_map_applies
from .scope_declarations import declared_out_of_scope_block
from .finding_history import (
    PHASE_PLAN as _HISTORY_PHASE_PLAN,
    PHASE_PR as _HISTORY_PHASE_PR,
    FindingHistoryView,
    render_finding_history_block,
    render_generalization_guidance,
)
from .review_step_back import (
    PlanBaseline,
    PlanStepBackAnchor,
    PlanStepBackContext,
    render_plan_step_back_anchor_guidance,
    render_plan_step_back_anchor_review_notice,
    render_plan_step_back_guidance,
    render_plan_step_back_review_notice,
    render_plan_sweep_guidance,
    render_provenance_baseline_block,
)
from .decomposition import HUMAN_MATRIX_OWNERSHIP_GUIDANCE

from .prompt_context import (
    neutralize_untrusted_github_text,
    format_issue_context,
    format_human_requirements,
    _human_requirements_block,
    _format_unresolved_review_items,
    _format_unresolved_plan_items,
    format_pr_checks,
    _issue_context_block,
    format_plan_validation_diagnostic_context,
    _labeled_issue_context_block,
    format_approved_plan_context,
    _approved_plan_review_context_block,
    _compact_issue_context_block,
)

if TYPE_CHECKING:
    from .round_metadata import (
        ApprovedPlanContext,
    )

PR_REVIEW_SUB_ITEM_GUIDANCE = """A `blocking_items` or `same_pr_followups` object may also carry an optional
ordered `sub_items` array of 2 to 12 distinct statements:
`{"text": "...", "sub_items": ["first obligation", "second obligation"]}`.
Use it only when the finding is a conjunction of separately checkable
obligations; never decompose a single-obligation finding, and never put
`sub_items` on `future_followups`. When a carried item lists sub-items, add an
optional `sub_item_dispositions` object to its `prior_item_dispositions` entry
mapping each sub-item ID you checked to `resolved` or `unresolved`, for example
`{"item_id": "item-1", "disposition": "blocking", "note": "...", "sub_item_dispositions": {"item-1.s1": "resolved", "item-1.s2": "unresolved"}}`.
For a native human evidence obligation, `resolved` may include the optional
`evidence_requirement_ids` array of surfaced signed requirement IDs. This attests
that the cited signed input supplies adequate acceptance for the reviewed head;
the final gate verifies live content, head binding and requester ownership. Bare
resolved votes remain notes outside a frozen-head evidence-response pass.

Disposition every sub-item you checked and verify each coder sub-item claim
with a sub-item disposition. While any sub-item remains open, keep the
item-level `blocking`/`same-pr` with the usual actionable note. When you
resolve the last open sub-item, send item-level `resolved`; a `blocking` entry
that resolves every remaining sub-item is treated as resolved and needs no
remaining-defect note. If a concern remains, keep or reopen a sub-item as
`unresolved`, or file a new finding."""


PR_REVIEW_POST_MERGE_GUIDANCE = """Optional `post_merge_obligations` declares required work that can only happen after merge.
Each entry contains requirement, rationale, non-empty free-text owner, and canonical tracker_url
for an existing open same-repository issue outside the PR closing set. A transition additionally
contains target_kind="evidence-item", target_id and source_requirement_text exactly matching the
full existing requirement. Every resolution owner must consent to the identical payload.
Reviewers cannot schedule signed requirements, converted machine evidence, CI, conflicts,
migrations or acknowledgement gates. Only directly parsed live-verified operator directives
can schedule operator-only targets; claims, citations and free prose confer no authority.
Rejected requests keep their pre-merge evidence barrier. Never claim scheduling or tracking
fulfills evidence. Preserve admitted scheduling shown below across heads; do not re-raise an
unchanged source as pre-merge work. Owners are free text, without assignment or account validation.
"""

PR_REVIEW_EVIDENCE_REQUEST_GUIDANCE = """Signed-source classification: include `requirement_evidence`, an array
of objects with exactly `requirement_id`, `role`, `request`, `answered_item_ids`
and `leftover_instructions`. Classify every surfaced signed source whenever the
review does not acknowledge it as resolved, including ordinary work with role
`code`. Missing classification triggers one bounded reviewer continuation; a
repeated omission stops the run before coder dispatch. Roles: `code` (ordinary code requirement), `human-only`
(link `request` to a string in your exact_head_evidence_requests), `evidence-only`
(answered prior item IDs, no remaining instructions), `mixed` (answered prior
item IDs plus explicit leftover code instruction text), or `superseded`. Use
`superseded` (`request` `""`, `answered_item_ids` `[]`, `leftover_instructions`
`""`) for a signed source that a later signed source from the same author
replaces, such as an older exact-head approval or a note limiting it: it creates
no coder work and no evidence, and it is valid only when a strictly newer signed
source from the same author is surfaced. Use `human-only` only when you emit its
linked exact_head_evidence_request in the same response. `request` and
`leftover_instructions` are strings (`""` when inapplicable); `answered_item_ids`
is a list (`[]` when inapplicable). Use explicit nonblank `leftover_instructions`
only for `mixed`; use `""` for `code`, `human-only`, `evidence-only` and
`superseded`. Put code
findings in `blocking_items`. You may classify answers only to your own native evidence
items. Mixed sources retain their original signed ID. Do not invent leftover
instructions or acknowledge human acceptance as coder work. A classification
never grants clearance: dispose answered items resolved with live surfaced
`evidence_requirement_ids` citations only when adequate for the exact head.
This applies before and after freeze; early answers require no repost.

`exact_head_evidence_requests` is optional and only for evidence that an agent
session cannot produce but an approved contract requires at the exact reviewed
head (for example an authenticated live-CLI run that only a human can perform).
Never list missing human evidence in `blocking_items`, and never list a code
defect in `exact_head_evidence_requests`: each concern belongs in exactly one
field. Evidence that no available agent session or configured CI runner can
produce (for example a run on a platform or OS with no runner, a real external
service, or specific hardware) is human-only: put it only in
`exact_head_evidence_requests`, never in `blocking_items` and never folded into
a code-fix request, even when other findings in the same review are code
defects. The orchestrator defers these requests until every code finding and
machine gate is clean, then publishes one evidence freeze at that head. When the
carried items show a frozen evidence item you requested together with new signed
human input, dispose it `resolved` only if that input supplies adequate evidence
for that exact head or withdraws the request; otherwise keep it `blocking` with a
note. When your only open items are evidence requests you keep, use
`"state": "blocking"` with empty `blocking_items`; the orchestrator treats that
as approving the code. Do not re-emit a request you just resolved."""


PR_REVIEW_ADVISORY_EVIDENCE_GUIDANCE = """`exact_head_evidence_requests` is optional and only for checks that an agent
session cannot perform but a human should, at the exact reviewed head (for example an
authenticated live-CLI run). This run uses `--pr-human-evidence advisory`: these requests
are non-blocking human checks. The orchestrator collects them into one "Human checks
requested" list posted at approval; they never hold the PR open for a coder round. Never put
a code defect in `exact_head_evidence_requests`, and never list a human check in
`blocking_items`. Signed-source classification is not requested in this mode: omit
`requirement_evidence` (it is ignored); signed human requirements are ordinary requirements
for the coder. If your only remaining concerns are human checks, approve the code.
Already-listed checks appear under "Advisory human checks"; never re-request one, even
rephrased. The optional `withdrawn_human_checks` array lists IDs of your own listed checks
to withdraw (stale for this head, or replaced by a rephrased request); it is never for
`prior_item_dispositions` IDs."""

PR_REVIEW_OFF_EVIDENCE_GUIDANCE = """`exact_head_evidence_requests` is ignored in this run
(`--pr-human-evidence off`): do not use it, and never list a human-only check in
`blocking_items`. Signed-source classification is not requested: omit
`requirement_evidence` (it is ignored); signed human requirements are ordinary requirements
for the coder."""


def pr_review_evidence_request_guidance(config: object) -> str:
    """Mode-aware evidence-request wording (#2063); freeze is byte-identical to before."""
    mode = getattr(config, "pr_human_evidence", "advisory")
    if mode == "freeze":
        return PR_REVIEW_EVIDENCE_REQUEST_GUIDANCE
    return PR_REVIEW_OFF_EVIDENCE_GUIDANCE if mode == "off" else PR_REVIEW_ADVISORY_EVIDENCE_GUIDANCE


PR_REVIEW_EVIDENCE_ROW_TAG_GUIDANCE = """A `blocking_items` entry may be an object with an optional `evidence_row_ids`
array: `{{"text": "...", "evidence_row_ids": ["row-id"]}}`. Use it only for a
finding whose sole demand is admissible citation evidence (a passing,
tool-captured test observation) for the listed approved risk-matrix rows, with
no code defect in it. Keep every code defect in a separate untagged item. List
only unique row IDs from the enforceable rows below; the orchestrator verifies
each tag against the canonical evidence at the reviewed head, and a tag naming a
satisfied row makes the item an ordinary finding. A tagged prior item keeps its
tag while it stays unresolved; if the concern becomes a code defect, resolve or
replace the item and raise a new untagged blocking item. Never put the tag on
`same_pr_followups` or `future_followups`.
A row whose evidence the coder repeatedly could not capture may be converted by
the orchestrator (or by the operator) to a human-only exact-head evidence
obligation; it then appears among the human-only evidence obligations, owned by
the reviewers whose tagged finding named it, and the converted part of that
finding is no longer coder work. Do not re-tag a converted row: a new tag naming
it is treated as an ordinary code finding.
Enforceable approved matrix rows: {rows}"""


def _pr_review_evidence_row_tag_guidance(
    approved_plan_context: ApprovedPlanContext | None,
) -> str:
    """Evidence-row tag guidance; empty unless an applicable approved matrix exists (#1324)."""
    row_ids = (
        approved_plan_context.risk_test_matrix_expected_row_ids
        if approved_plan_context is not None and approved_plan_context.matrix_available
        else None
    )
    if not row_ids:
        return ""
    return "\n\n" + PR_REVIEW_EVIDENCE_ROW_TAG_GUIDANCE.format(
        rows=", ".join(f"`{row_id}`" for row_id in row_ids)
    )


def _agent_unavailable_guidance(signature: str) -> str:
    return f"""If an internal environment, permission, provider, or tooling problem makes it impossible to complete this assigned operation after safe recovery attempts, do not invent a blocking code finding or claim approval. Return this instead of the normal response schema:

{{
  "schema_version": 1,
  "kind": "agent_unavailable",
  "retryable": false,
  "category": "environment|permissions|provider|tooling|unknown",
  "summary": "concise description of what prevented completion",
  "suggested_action": "specific operator action"
}}
<!-- AGENT_UNAVAILABLE -->
-- {signature}

Use `retryable: true` only when a fresh invocation may succeed without changing code or configuration. This is an agent-operational failure, not review feedback; do not use it for a genuine code blocker, a request for clarification, or a normal disagreement.
"""


def _issue_implementation_terminal_marker_guidance(
    *, reviewer_name: str, coder_signature: str
) -> str:
    """Shared terminal-marker grammar for a direct issue-implementation turn.

    Used by build_issue_prompt, build_issue_implementation_prompt, and
    build_completion_recovery_prompt so all three stay in sync on the exact
    marker grammar (#588); a discrepancy here would let a completion-recovery
    resume diverge from what the original turn was told.
    """
    return f"""{_agent_unavailable_guidance(coder_signature)}
Do not wait for {reviewer_name} yourself; this local orchestrator will run
{reviewer_name} after you create the PR. Use the structured
`issue_implementation` JSON contract above. A positive `pr_number` hands the
PR to {reviewer_name} for review; `pr_number: null` is the terminal no-PR
blocking result. A signed requirement that is blocked after you opened a PR
stays beside the positive `pr_number` as a `blocked` disposition with a
concrete reason, and the PR still goes to review; reserve `pr_number: null`
for the no-PR result. Do not invent a placeholder PR identity or
add an `AGENT_PR` marker to the structured result. For clarification, use the
separate `AGENT_CLARIFY` terminal alternative.

The structured response must end with this exact footer and signature:

<!-- AGENT_STATE: blocking -->
-- {coder_signature}

For clarification:
<!-- AGENT_CLARIFY -->
-- {coder_signature}
"""


_RISK_COVERAGE_MAP_RULES = (
    "Before reporting the PR, account for every enforceable row listed under the risk-matrix coverage "
    "obligations: either a claim citing at least one committed test (`path::test_name` in "
    "`test_identifiers` and/or a path in `test_locations`), a non-empty `workflow_path_claim` and "
    "`outcome_assertions`, and a `test_level` (`unit`, `integration`, or `workflow`) at least the row's "
    "required level, or an entry in `risk_test_matrix_coverage_gaps` (objects with exactly `row_id`, "
    "`reason`, and `proposed_correction`) for a row that genuinely cannot be tested as specified, with "
    "the evidence-backed correction a reviewer would otherwise request. A row with no test, or tested "
    "below its required level, is a gap to close before reporting, not something to leave for review. "
    "Cited test files must be committed and pushed to the PR. Never list a row in both."
)


def _structured_coder_followup_guidance(
    *,
    reviewer_name: str,
    human_requirements_context: prompt_support.CoderHumanRequirementsPromptContext,
    coder_signature: str,
    include_coverage_map: bool = False,
    classifiable_item_ids: Sequence[str] | None = None,
) -> str:
    # ``classifiable_item_ids=()`` means this dispatch carries no reviewer item
    # to classify, so the example and rules must not invite item IDs (#1388).
    # ``None`` keeps the generic example for callers that do not know.
    no_items = classifiable_item_ids is not None and not tuple(classifiable_item_ids)
    example_human_requirement_dispositions = (
        [{
            "requirement_id": human_requirements_context.surfaced_requirement_ids[0],
            "disposition": "blocked",
            "evidence": "The requested dependency is unavailable in this environment.",
        }]
        if human_requirements_context.surfaced_requirement_ids
        else []
    )
    example_human_requirement_dispositions_json = json.dumps(example_human_requirement_dispositions)
    lines = [
        f"Use this mandatory structured JSON follow-up format so {reviewer_name} and the orchestrator can validate your response deterministically:",
        "",
        "{",
        '  "schema_version": 1,',
        '  "kind": "coder_followup",',
        '  "state": "blocking",',
        *(
            [
                '  "summary": "Checked the current head against the remaining handoff requirements.",',
                '  "addressed_items": [],',
                '  "remaining_items": [],',
                '  "disputed_items": [],',
            ]
            if no_items
            else [
                '  "summary": "Implemented the requested fix and left one reviewer item for follow-up.",',
                '  "addressed_items": ["item-1"],',
                '  "remaining_items": ["item-2"],',
                '  "disputed_items": ["item-3"],',
            ]
        ),
        '  "architecture_impact": {"status":"unchanged","rationale":"No architectural contract changed.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""},',
        *(
            [
                '  "addressed_item_notes": {},',
                '  "remaining_item_notes": {},',
                '  "dispute_evidence": {},',
            ]
            if no_items
            else [
                '  "addressed_item_notes": {"item-1": "Updated the parser and added regression coverage."},',
                '  "remaining_item_notes": {"item-2": "Deferred because it requires a separate UI change."},',
                '  "dispute_evidence": {"item-3": "Checked Google pricing page (https://...): $1.50/1M tokens is correct per the official docs."},',
            ]
        ),
        f'  "human_requirement_dispositions": {example_human_requirement_dispositions_json},',
        '  "human_requirements": {',
        '    "addressed_ids": [],',
        '    "checked_discussion_directly": false',
        "  },",
        '  "tests_run": ["python -m pytest tests/test_agent_loop.py -k followup"],',
        '  "risk_test_matrix_claims": []' + (',' if include_coverage_map else ''),
        *(['  "risk_test_matrix_coverage_gaps": []'] if include_coverage_map else []),
        "}",
        "",
        "Required structured fields: `schema_version`, `kind`, `state`, `summary`, `addressed_items`, `remaining_items`, `human_requirements`, `human_requirement_dispositions`, and `architecture_impact` for this fresh coder turn. `addressed_item_notes`, `remaining_item_notes`, `disputed_items`, `dispute_evidence`, `tests_run`, and `test_observations` are optional.",
        prompt_support.TEST_OBSERVATIONS_ARRAY_GUIDANCE,
        "Your response and public response file must start directly with `{`, contain exactly one top-level JSON object, and must not include stdout filtering markers, prose, headings, or code fences before or between the JSON and footer.",
        "After the JSON object, add exactly one footer `<!-- AGENT_STATE: approved|blocking -->`, then only your standalone signature. The JSON `state` must match the `AGENT_STATE` footer exactly.",
        *(
            [
                "No reviewer items are unresolved in this round, so `addressed_items`, `remaining_items`, and `disputed_items` must all be empty arrays, and `addressed_item_notes`, `remaining_item_notes`, and `dispute_evidence` must be empty objects. Do not list items resolved earlier, including items resolved by a human decision.",
            ]
            if no_items
            else [
                "Use `addressed_items`, `remaining_items`, and `disputed_items` to classify every unresolved reviewer item ID shown in this prompt. Do not omit any listed reviewer item ID and do not list any item ID more than once.",
                "Use `addressed_item_notes` to summarize how each addressed item was resolved, and use `remaining_item_notes` to give a visible reason for each intentionally deferred remaining item.",
                "When a listed item shows sub-items and you leave it in `remaining_items`, classify each open sub-item you addressed in the optional `addressed_sub_items` array (for example `[\"item-2.s1\"]`); the rest stay remaining. Listing an item in `addressed_items` implies every open sub-item is addressed. `addressed_sub_items` entries are advisory claims that the reviewer verifies; invalid entries are dropped, never rejected.",
            ]
        ),
        "Use `disputed_items` when a reviewer claim is factually incorrect (wrong pricing, stale diff reading, incorrect behavior assumption) or when the reviewer requests a change that is mutually incompatible with a verified approved-plan decision and you have counter-evidence. For a plan conflict, `dispute_evidence` must name the conflicting approved decision, concrete counter-evidence, and why the requested change is incompatible. Put the item ID in `disputed_items` instead of `addressed_items` or `remaining_items`; never park a verified plan conflict in `remaining_items`, whose retry semantics would silently recycle it. Ordinary implementation defects and evidence-backed correctness, security, compatibility, or test defects must be fixed and classified as addressed or genuinely remaining, never disputed merely because the implementation followed the plan. The reviewer will get one more turn to reconsider with your evidence attached. If the reviewer still blocks after seeing the evidence, the orchestrator will surface the disagreement to a human for resolution.",
        "When you use the managed `agent-loop run-tests` wrapper, report the exact command, outcome, caveats, test identifiers, and locations. The wrapper prints an invocation-local `execution_ref`; use that selector only in semantic coverage claims. Never copy a receipt ID into a risk claim, and never infer a selector from command text, test identifiers, list position, or outcome.",
        "A standalone Node test script is citable only when run as `node --test <file>`; it counts as one runner test that passes only on exit 0. A package.json script is citable via `npm run <name>` (or `pnpm run`/`yarn run`) only when it is a single recognized test command with no pre/post scripts.",
        prompt_support.CITABLE_RECEIPT_GUIDANCE,
        "If the approved plan delivered an applicable risk matrix, include `risk_test_matrix_claims` as a bounded JSON array of semantic claims. "
        + semantic_risk_claim_schema_text(include_coverage_map=include_coverage_map)
        + " "
        "Claims may name only approved row IDs and execution_ref selectors printed by the current managed-test turn. The orchestrator supplies the matrix identity, canonical rows, statuses, ordering, receipt citations, mappings, and authoritative caveats after PR/head authentication. "
        + (
            _RISK_COVERAGE_MAP_RULES
            if include_coverage_map
            else "Omit the claim set when no row was exercised; the orchestrator will retain complete non-verified rows."
        ),
        "Do not include `risk_test_matrix_evidence` as a JSON object with exactly `matrix_identity` and `rows`, or \"evidence_citations\". Do not emit `risk_test_matrix_evidence` as an array or legacy `coverage_level` either; those canonical fields are removed during fresh semantic repair.",
        _agent_unavailable_guidance(coder_signature),
    ]
    if human_requirements_context.surfaced_requirement_ids:
        surfaced = ", ".join(f"`{item}`" for item in human_requirements_context.surfaced_requirement_ids)
        lines.append(
            "In structured replies, `human_requirement_dispositions` must cover exactly these surfaced signed labels: "
            f"{surfaced}. Only those exact surfaced labels are valid."
        )
        lines.append(
            "Set `human_requirement_dispositions` to exactly one object per surfaced label, using the exact `requirement_id`, disposition `addressed`, `blocked`, or `not-applicable`, and non-blank evidence. Put only `addressed` dispositions in `human_requirements.addressed_ids`; omit `blocked` and `not-applicable` dispositions. A `blocked` disposition requires `state: blocking`, while `not-applicable` may be used with `state: approved`."
        )
    elif human_requirements_context.requires_direct_discussion_ack:
        lines.append(
            "If the prompt omitted detailed signed human requirements, set `human_requirement_dispositions` to `[]`, set `human_requirements.addressed_ids` to `[]`, and set `human_requirements.checked_discussion_directly` to `true` only after checking the GitHub discussion directly. Do not put issue numbers, issue acceptance criteria, reviewer item IDs, reviewer comments, summaries, or arbitrary labels in `addressed_ids`."
        )
    else:
        lines.append(
            "No signed human requirements are surfaced in this prompt, so structured replies must set both `human_requirement_dispositions` and `human_requirements.addressed_ids` to `[]`, with `checked_discussion_directly` false. Do not put issue numbers, issue acceptance criteria, reviewer item IDs, reviewer comments, summaries, or arbitrary labels in `addressed_ids`; only exact surfaced signed requirement labels are valid when such labels are actually shown."
        )
    return "\n".join(lines) + "\n"


def _structured_issue_implementation_guidance(
    *,
    human_requirements_context: prompt_support.CoderHumanRequirementsPromptContext,
    coder_signature: str,
    include_coverage_map: bool = False,
) -> str:
    """Return the one structured result contract shared by implementation turns."""
    if human_requirements_context.surfaced_requirement_ids:
        disposition_example = [
            {
                "requirement_id": requirement_id,
                "disposition": "addressed",
                "evidence": "The implementation and tests cover this requirement.",
            }
            for requirement_id in human_requirements_context.surfaced_requirement_ids
        ]
        addressed_ids = list(human_requirements_context.surfaced_requirement_ids)
        checked_directly = False
        requirement_rules = (
            "`human_requirement_dispositions` must contain exactly one object for every surfaced "
            "label, with non-empty evidence. Put exactly the addressed labels in "
            "`human_requirements.addressed_ids`; blocked and not-applicable labels do not belong "
            "there. Each evidence note must explain how you addressed that item or why it could "
            "not be satisfied safely."
        )
    elif human_requirements_context.requires_direct_discussion_ack:
        disposition_example = []
        addressed_ids = []
        checked_directly = True
        requirement_rules = (
            "The detailed signed requirements were omitted for context bounds. Use an empty "
            "disposition ledger and set `checked_discussion_directly` true only after checking "
            "the GitHub discussion directly."
        )
    else:
        disposition_example = []
        addressed_ids = []
        checked_directly = False
        requirement_rules = (
            "No signed human requirements were surfaced, so both the disposition ledger and "
            "`addressed_ids` must be empty and `checked_discussion_directly` must be false."
        )
    example = {
        "schema_version": 1,
        "kind": "issue_implementation",
        "state": "blocking",
        "summary": "Implemented the approved plan and opened the pull request.",
        "pr_number": 123,
        "human_requirements": {
            "addressed_ids": addressed_ids,
            "checked_discussion_directly": checked_directly,
        },
        "human_requirement_dispositions": disposition_example,
        "tests_run": ["python -m pytest tests/test_protocol.py -q"],
        "risk_test_matrix_claims": [],
        **({"risk_test_matrix_coverage_gaps": []} if include_coverage_map else {}),
        "architecture_impact": {
            "status": "unchanged", "rationale": "No architectural contract changed.",
            "affected_components": [], "dependencies": [], "execution_data_flows": [],
            "persistence": [], "public_contracts": [], "security_boundaries": [],
            "canonical_document_action": "no-change", "canonical_document_path": None,
            "canonical_document_rationale": "",
        },
    }
    coverage_map_rules = (" " + _RISK_COVERAGE_MAP_RULES) if include_coverage_map else ""
    return f"""Use this mandatory structured `issue_implementation` result so the orchestrator can validate the implementation deterministically:

{json.dumps(example, indent=2)}

Rules:
- `schema_version` is 1, `kind` is `issue_implementation`, and `state` is `blocking`.
- `summary` is non-blank and must explain the implementation outcome. `pr_number` is either a positive integer for the newly reported PR or `null` when no PR was accepted for handoff.
- {requirement_rules}
- A signed requirement that is blocked after you opened a PR (for example a human-only step) keeps the real positive `pr_number`: mark the requirement `blocked` with a concrete reason and use `state: blocking`. The PR still goes to review, and the blocked requirement is carried there as the human-requirements acknowledgement item. Reserve `pr_number: null` for the no-PR result.
- A null-PR blocker unrelated to signed requirements is valid with the empty ledger required by the rules above.
- `tests_run` is optional and may be absent, `null`, or an empty array when no tests ran. When supplied, it contains only exact command strings; report why tests could not run in `summary`.
- `test_observations` is optional display evidence; when supplied, report only exact managed-wrapper commands and outcomes. A legacy or direct-shell report remains capture-limited. {prompt_support.TEST_OBSERVATIONS_ARRAY_GUIDANCE}
- A standalone Node test script is citable only when run as `node --test <file>` (one runner test that passes only on exit 0); a package.json script is citable via `npm run <name>` only when it is a single recognized test command with no pre/post scripts.
- {prompt_support.CITABLE_RECEIPT_GUIDANCE}
- When the approved-plan context contains an applicable risk matrix, report semantic `risk_test_matrix_claims` only: each claim names an approved `row_id`, current-turn `execution_refs`, actual test identifiers/locations, workflow/outcome/forbidden-effect assertions, and optional caveats. {semantic_risk_claim_schema_text(include_coverage_map=include_coverage_map)}{coverage_map_rules} Do not emit `risk_test_matrix_evidence`, matrix identities, canonical rows, receipt IDs, mappings, statuses, or envelope bookkeeping. The orchestrator derives those fields from the approved matrix, authoritative journal, and authenticated PR head. Never emit `evidence_source` or `signed_evidence_reference`: only the orchestrator labels a row operator-signed, from signed human evidence the owning reviewers cleared. Planned tests and unverified commands are not evidence.
- Start directly with exactly one top-level JSON object. Put the `<!-- AGENT_STATE: blocking -->` footer immediately after it and only your standalone signature after the footer.

The structured result is the public implementation record. Do not add prose,
code fences, a `Tests:` section, an `AGENT_PR` marker, or another footer to it."""




def _compact_prior_ledger_block(compact_prior: prompt_support.CompactPriorContext | None) -> str:
    summaries = compact_prior.prior_item_summaries if compact_prior is not None else ()
    if not summaries:
        return "Compact prior item ledger (bounded)\n\n(none)\n"
    return (
        "Compact prior item ledger (bounded)\n\n"
        + "\n\n".join(summaries)
        + "\n"
    )


def _phased_plan_guard(config: AgentLoopConfig) -> str:
    # One shared predicate with the staged-plan stop and --plan-narrow-staged
    # validation, so the prompt and the orchestrator cannot drift (#1268).
    if not phased_delivery_guard_active(config.plan_execution_mode):
        return ""
    return (
        "Phased-delivery guard: if the plan defers any implementation to future PRs, "
        "future phases, or future issues — for example, language like \"Phase N of M\", "
        "\"phases X–Y deferred to future PRs\", or \"handled in a follow-up PR\" — "
        "return blocking and include a blocking issue instructing the coder to either "
        "(1) scope the plan down to a single deliverable that fits in one PR, or "
        "(2) re-invoke with `--plan-execution-mode decompose-only` (tracked stage "
        "issues are created, nothing is implemented, and review still precedes "
        "implementation) or `--plan-execution-mode implement-by-phase` so phases are "
        "tracked as GitHub child issues created mechanically from structured JSON. "
        "A phased plan approved in this mode leaves later phases as untracked prose "
        "with no mechanical follow-up. Do not block for independent scope the plan "
        "records in the typed `deferred_work` category when the one-shot deliverable "
        "is complete and useful without it: that category is recorded only and the "
        "operator files any follow-up issues manually. Still block when the current "
        "deliverable depends on deferred work (it is incomplete or unusable without a "
        "future PR) or when deferral is stated only in prose such as step text or "
        "plan actions.\n"
    )


_EXECUTION_MODE_APPROVAL_EFFECTS = {
    "plan-only": (
        "approval stops after review: no child issues are created and nothing is "
        "implemented"
    ),
    "decompose-only": (
        "approval creates tracked child issues from the approved staged recommendation "
        "and implements nothing"
    ),
    "implement-one-shot": "approval implements the plan as one pull request",
    "implement-by-phase": (
        "approval creates tracked child issues and dispatches the first phase"
    ),
    "auto": (
        "approval resolves one-shot or by-phase delivery from the approved "
        "recommendation"
    ),
}


def _execution_mode_fact(
    config: AgentLoopConfig,
    prior_mode: str | None = None,
    history_present: bool = False,
) -> str:
    """Authoritative runtime fact about the current execution mode (#1268)."""
    mode = config.plan_execution_mode
    lines = [
        "Execution mode (authoritative runtime fact)",
        f"This invocation runs with --plan-execution-mode {mode}: "
        f"{_EXECUTION_MODE_APPROVAL_EFFECTS.get(mode, 'approval routes by this mode')}.",
    ]
    if mode in {"decompose-only", "implement-by-phase", "auto"}:
        lines.append(
            "A staged v1 recommendation is materialized as tracked child issues by "
            "this invocation, so staged delivery is satisfied in this mode."
        )
    if prior_mode is not None and prior_mode != mode:
        lines.append(
            f"The operator changed the execution mode from {prior_mode} to {mode} "
            "since earlier rounds. Re-evaluate carried findings that are premised on "
            "the previous mode against the current mode, and resolve those that the "
            "current mode satisfies."
        )
    elif prior_mode is None and history_present:
        lines.append(
            "Earlier rounds did not record their execution mode. Judge any carried "
            "finding that depends on the execution mode only against the current mode "
            "stated above."
        )
    return "\n".join(lines) + "\n"


def _with_execution_mode_fact(builder):
    """Prepend the execution-mode fact to a plan prompt builder's output."""
    signature = inspect.signature(builder)

    @functools.wraps(builder)
    def wrapper(
        *args,
        prior_execution_mode: str | None = None,
        execution_mode_history_present: bool = False,
        **kwargs,
    ) -> str:
        prompt = builder(*args, **kwargs)
        config = signature.bind(*args, **kwargs).arguments["config"]
        return (
            _execution_mode_fact(
                config, prior_execution_mode, execution_mode_history_present
            )
            + "\n"
            + prompt
        )

    return wrapper


def _canonical_plan_ledger_rules() -> str:
    return """Canonical compact planning ledger rules

- Treat active prior unresolved plan items as approval-critical until explicitly dispositioned.
- Treat compact prior ledger entries as the history for prior blocking and same-plan concerns that left the active ledger. The ledger is size-bounded and lossy: the newest entries are verbatim, older entries may be reduced to their header line marked "(details compacted)", and the oldest may be folded into a single "[compacted] N earlier prior item summaries omitted" notice. Those items were already dispositioned; do not reopen them merely because their details are compacted or omitted.
- Do not reinterpret or reorder compact ledger entries; new resolved or future-follow-up summaries are appended after later review rounds.
- Future follow-ups are relevant in compact mode only when elevated, referenced, or preserved in the compact prior ledger.
"""


def _plan_review_provenance_guidance(config: AgentLoopConfig) -> str:
    """Static finding-provenance rules (#1505); primary-then-panel planning only."""
    if config.plan_review_policy != "primary-then-panel":
        return ""
    return (
        "Finding provenance: when this prompt supplies a previous-plan baseline (a "
        "diff, compact diff, or the full text of the plan you last reviewed), give every "
        "new `blocking_plan_issues` "
        "and `same_plan_followups` finding in object form with a `provenance` key, for "
        'example {"finding": "Step 4 skips the resumed path.", "provenance": '
        '"pre_existing"}. Use `revision_introduced` when a change shown by the '
        "baseline introduced the defect, or `pre_existing` when it was already "
        "present in the plan you last reviewed. Omit the key on your first plan review, "
        "when the baseline is unavailable, and on `future_followups`. Do not re-raise a "
        "carried unresolved item as a new finding; disposition it instead. The tag is "
        "advisory and never changes a finding's classification or the approval rules.\n"
    )


def _plan_review_volatile_blocks(
    plan: str,
    config: AgentLoopConfig,
    *,
    plan_sweep_classes: Sequence[str] | None,
    provenance_baseline: PlanBaseline | None,
) -> str:
    """Per-round sweep request and provenance baseline (#1505, #1516); never cacheable."""
    sweep = (
        render_plan_sweep_guidance(plan_sweep_classes)
        if plan_sweep_classes is not None
        else ""
    )
    return sweep + render_provenance_baseline_block(
        provenance_baseline, plan, max_chars=config.plan_provenance_baseline_max_chars
    )


# Filing-claim guidance (#2208); the same in every --approved-followups mode.
_FUTURE_FOLLOWUP_FILING_GUIDANCE = """To have a `future_followups` entry filed as a GitHub issue, write it as an
object with `text`, `trigger` (an input or sequence that reaches the case in
the current code) and `impact` (what goes wrong). An entry without both is
listed in the run summary and not filed.
"""


def _future_followup_scope_guidance(flow: str) -> str:
    """Static guidance separating future work from implementer advice (#2192)."""
    if flow == "plan":
        return """`future_followups` is only for independent later work that survives the
merge of the change this plan produces. Advice for the implementer of this plan
(step ordering, fixture or inventory updates, what to link from this PR)
belongs in `implementation_notes`, never in `future_followups`. A note about
code outside the change, or about later work, still belongs in
`future_followups`.
""" + _FUTURE_FOLLOWUP_FILING_GUIDANCE
    return """`future_followups` is only for independent later work that survives the
merge of this PR. Advice for the implementer of this PR belongs in a
non-blocking note in the review `summary` (or in current-PR work when it must
be done before merge), never in `future_followups`. A note about code outside
the change, or about later work, still belongs in `future_followups`.
""" + _FUTURE_FOLLOWUP_FILING_GUIDANCE


def _plan_review_implementation_notes_guidance() -> str:
    """The implementation-note qualification test (#2145), shared by both plan-review prompts."""
    return """`implementation_notes` holds non-blocking notes for the implementer. A
finding is an implementation note only if it (a) is in scope under the blocking
scope criteria, (b) needs no change to the plan's design, steps, or acceptance
criteria, and (c) would be found anyway by building the change or running the
tests. Typical cases: exact-list or inventory updates in tests and fixtures,
snapshot or golden-file refreshes, and other files that must change in step with
files the plan already names. A plan need not enumerate every test or fixture
file that changes in step with the code; flagging an omitted one is an
implementation note, not a Same-plan follow-up. Anything about design,
correctness, requirement coverage, or risk still goes in `blocking_plan_issues`
or `same_plan_followups`; when in doubt, the finding blocks. Implementation
notes never block, are allowed in approved and blocking reviews, are not carried
items or planner work, and are never filed as issues: on approval they are
listed in the approval comment and passed to the implementer and the PR
reviewers as non-binding context. Implementer-directed advice for this plan is
an implementation-note candidate when it meets tests (a)-(c), and is never a
future follow-up.
"""


def _plan_review_schema_and_rules() -> str:
    return """Plan review response protocol

Use this mandatory structured JSON response format:

{
  "schema_version": 1,
  "kind": "plan_review",
  "state": "approved",
  "summary": "Plan looks good.",
  "blocking_plan_issues": [],
  "same_plan_followups": [],
  "future_followups": ["Consider a later cleanup pass."],
  "implementation_notes": [],
  "prior_plan_item_dispositions": [
    {"item_id": "item-1", "disposition": "resolved", "note": "Covered by the revised tests."}
  ],
  "human_requirement_dispositions": [],
  "architecture_impact": {"status":"unchanged","rationale":"No architectural contract changed.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""}
}
<!-- AGENT_PLAN_STATE: approved -->
-- reviewer signature shown in the volatile tail

If signed human requirements are present in the stable prefix and are fully
addressed or explicitly resolved with complete dispositions and concrete
canonical-plan coverage, include exactly this marker before the
`AGENT_PLAN_STATE` footer:

<!-- HUMAN_REQUIREMENTS_RESOLVED -->

Compare every `addressed` evidence note with the current canonical plan. A
named external integration such as Grafana requires its dashboard,
provisioning, or other named integration artifact in the plan; an `admin.html`
view alone is not coverage. If the plan cannot satisfy the request, record a
visible `blocked` or `not-applicable` reason and approve only if you accept it.

""" + prompt_support._reviewer_exhaustiveness_guidance("plan") + prompt_support._reviewer_blocking_scope_guidance("plan") + prompt_support._reviewer_unproducible_evidence_guidance("plan") + """Blocking plan issues and Same-plan follow-ups both prevent approval. Same-plan
follow-ups are small current-plan refinements that must be incorporated before
implementation starts; they may appear only in blocking plan reviews. Future
follow-ups are independent later work that remains valid after the current
plan is approved; they are allowed in both approved and blocking plan reviews,
never block, are not required work for the planner, and are published when the
plan is approved.
""" + _future_followup_scope_guidance("plan") + """Classify each finding in this order. First decide scope
eligibility under the blocking scope criteria: a finding that is not eligible
goes in `future_followups` or is omitted, however small it is, and never becomes
`same_plan_followups` or `blocking_plan_issues` work; that includes a trivially
small suggestion touching an operator-declared out-of-scope area. Only for an
eligible finding: if it is satisfiable within the current plan's design (a small
addition with no new mechanism, state machine, persistence, or process
boundary), put it in `same_plan_followups`, not `blocking_plan_issues`;
otherwise it blocks. An eligible one-line or trivially small mechanical change —
initialising a variable, renaming for clarity, adding a missing annotation —
also belongs in `same_plan_followups`, never in `future_followups`; a separate
PR just for a one-liner adds overhead without value. A concern or
paraphrase belongs in exactly one current-round list: `blocking_plan_issues`,
`same_plan_followups`, `future_followups`, or `implementation_notes`. Do not
duplicate or reclassify the same concern across these lists.
""" + _plan_review_implementation_notes_guidance() + """Approved means there are no blocking plan issues, no Same-plan follow-ups, and
no carried-forward plan items left active for this planning round. If you
return `<!-- AGENT_PLAN_STATE: blocking -->`, keep all required current-round
issues in `blocking_plan_issues` or `same_plan_followups` so they are not missed
during plan revision; `future_followups` in a blocking review may hold only
off-scope independent later work.
Only items listed under `Prior unresolved plan items from earlier rounds` are
eligible for dispositions in this round. If same-round findings from other
reviewers appear elsewhere in the issue discussion, treat them as
informational only and do not disposition them until a later round carries
them forward explicitly.
Plan items resolved in earlier rounds (including items raised on an earlier
plan revision) are closed: never include them in `prior_plan_item_dispositions`.
When no prior unresolved plan items are listed, that array must be empty.
When prior items are present, evaluate each displayed Original claim rather
than replacing its meaning. Narrower evidence for the same defect may remain
on that ID. If you accept the original predicate but discover a materially
different defect, resolve the old item and report the new defect in a separate
`blocking_plan_issues` or `same_plan_followups` entry in the same response.
Those arrays contain new findings only; an active carried item is represented
solely by its `blocking` or `same-plan` disposition and note. Use `same-plan`,
never `same-pr`, for plan-only work.
Structured responses must start with one top-level JSON object, place the
`AGENT_PLAN_STATE` footer immediately after that payload, and end with only
your standalone signature. Do not include prose or code fences before the JSON
object.
""" + "\n" + _execution_strategy_review_guidance()


def _execution_strategy_review_guidance() -> str:
    return """
For a generation-1 plan, review the complete execution recommendation rather
than treating its child stages as executable instructions. Check staging
feasibility, exact scope ownership, coupled work, earlier-only dependencies,
automation class, rollout risk, compatibility and migration/recovery
constraints, retained-parent work, final integration, caveats, security
boundaries, and meaningful test combinations. Reject missing, duplicated,
unknown, uncovered, or split scope IDs and any mismatch between strategy and
conditional delivery fields. This recommendation does not select the current
execution mode (see the execution-mode runtime fact) or change issue count in Stage 1.
""" + STAGING_FEASIBILITY_ENUM_GUIDANCE + """

For every child stage, review the planner's semantic execution disposition as
part of the implementation contract. Approve `direct-implementation` only
when the stage has no unresolved design decisions and its deliverables,
non-goals, dependencies, compatibility constraints, and acceptance criteria
are complete enough to implement without another planning round. Approve
`requires-child-planning` when the child needs its own reviewed plan, and
`human-owned` only for `human-action` or `manual-close`. The orchestrator
checks typed fields, consistency, and provenance; it does not infer semantic
readiness from issue size, file count, or prose.

For an applicable risk-based mode/transition matrix, check meaningful
combinations, contradictory outcomes, important exclusions, owner allocation,
and whether each proposed test can reach the intended workflow transition.
Helper or earlier-guard coverage is insufficient when a row names an
orchestration transition. A narrow local change may instead provide a
proportionate non-applicable rationale; do not demand a Cartesian product.
"""


PLANNER_CAPTURED_EVIDENCE_RULE = (
    "Captured test evidence: a verification step or risk-matrix row that needs captured "
    "or parent-observed evidence should name the command as run through "
    "`agent-loop run-tests -- <command>`. Repository rules such as 'run pytest directly' "
    "or 'no wrapper' apply to the inner command, so do not require an uncaptured direct "
    "run as the evidence of record."
)


# #2009: the exact staging_feasibility enum with meanings, stated once in the
# shared contract guidance that accompanies every plan JSON example.
STAGING_FEASIBILITY_ENUM_GUIDANCE = (
    "`staging_feasibility` is exactly one of `safe` (the work can be staged) or "
    "`inseparable` (it cannot be staged); no other value such as `separable` is "
    "accepted. Staged recommendations require `safe`."
)


def _execution_strategy_contract_guidance(
    *, include_risk_test_matrix_contract: bool = True
) -> str:
    """Shared generation-1 planning contract for full and compact prompts."""
    execution_guidance = """
Every newly invoked `plan_state` and `plan_revision` must include
`execution_strategy_contract_version`: `1` and a complete
`execution_recommendation`. Historical unversioned records are legacy-undecided
and must not be upgraded by inference. The recommendation contains stable scope
items, coupling constraints, conditional one-shot delivery, enriched child
stages, retained-parent and final-integration allocations, and caveats.

Its exact required keys are `strategy`, `rationale`, `staging_feasibility`,
`scope_items`, `coupling_constraints`, `child_stages`,
`retained_parent_work`, `final_integration_work`, and `caveats`, plus
`one_shot_delivery` only for one-shot. Scope items are exactly
`{scope_item_id, requirement, acceptance_criteria}`. Coupling entries are
exactly `{constraint_id, scope_item_ids, rationale}`. Allocations are exactly
`{status, deliverables, acceptance_criteria, covered_scope_item_ids}`; child
stages are exactly `{stage_id, position, title, summary, deliverables,
non_goals, acceptance_criteria, depends_on_stage_ids, dependency_notes,
automation, rollout_risk, compatibility_constraints, covered_scope_item_ids,
execution_disposition}`. The disposition object has exactly
`{disposition, rationale, unresolved_design_decisions}`.

For one-shot, set `child_stages` to an empty array, use a delivery covering
every scope-item ID exactly once, and set retained-parent and final-integration
work to `none`.
""" + STAGING_FEASIBILITY_ENUM_GUIDANCE + """ For staged, omit one-shot delivery,
order dependencies by earlier stage position, allocate
every scope item exactly once across children and required retained/final work,
keep coupling groups together, and provide at least two real allocations. A
single child with no retained or final work is invalid; recommend one-shot.
`none` allocations have three empty arrays; `required` allocations have all
three arrays non-empty. Automation is exactly `agent-pr`, `human-action`, or
`manual-close`. Every child stage must declare a reviewed disposition:
`agent-pr` uses `direct-implementation` or `requires-child-planning`, while
`human-action` and `manual-close` use `human-owned`. Direct implementation
requires an empty `unresolved_design_decisions` list and non-empty `non_goals`,
`compatibility_constraints`, `dependency_notes`, and disposition `rationale`.
Planning-required children may retain unresolved decisions but still require a
non-empty rationale. The planner makes this semantic recommendation, plan
reviewers approve or block it, and the orchestrator validates typed fields,
consistency, and approved-parent provenance. Preserve issue references and tracker actions in existing
non-child typed categories. Do not include non-empty top-level legacy
`child_stages` in a v1 response: a versioned response has exactly one
reviewed topology. The enriched v1 stages under `execution_recommendation`
are review/audit data only in this phase, and historical unversioned
`child_stages` remain the only legacy materialization input.

Minimal valid one-shot example (the recommendation is complete even when the
legacy typed categories are omitted):

```json
{
  "execution_strategy_contract_version": 1,
  "execution_recommendation": {
    "strategy": "one-shot",
    "rationale": "The coupled deliverables must ship together.",
    "staging_feasibility": "inseparable",
    "scope_items": [{"scope_item_id": "scope-1", "requirement": "Deliver the request.", "acceptance_criteria": ["The request is complete."]}],
    "coupling_constraints": [],
    "one_shot_delivery": {"deliverables": ["Complete implementation"], "acceptance_criteria": ["The implementation passes its focused tests."], "covered_scope_item_ids": ["scope-1"]},
    "child_stages": [],
    "retained_parent_work": {"status": "none", "deliverables": [], "acceptance_criteria": [], "covered_scope_item_ids": []},
    "final_integration_work": {"status": "none", "deliverables": [], "acceptance_criteria": [], "covered_scope_item_ids": []},
    "caveats": []
  }
}
```

""" + PLANNER_CAPTURED_EVIDENCE_RULE + "\n"
    if not include_risk_test_matrix_contract:
        return execution_guidance + """
Historical matrix-less revision contract:
This revision resumes a durable planning round that predates the risk-based
matrix generation gate. Do not add `risk_test_matrix_contract_version`,
`risk_test_matrix`, or `risk_test_matrix_changes`; preserve their absence.
Only an explicitly fresh generation-1 planning lifecycle may introduce those
fields, and the validator rejects an unsolicited matrix here.
"""
    return execution_guidance + HUMAN_MATRIX_OWNERSHIP_GUIDANCE + "\n" + _risk_test_matrix_contract_guidance()


def _risk_test_matrix_contract_guidance() -> str:
    examples = risk_test_matrix_prompt_examples()
    required = ", ".join(f"`{key}`" for key in RISK_TEST_MATRIX_REQUIRED_KEYS)
    optional = ", ".join(f"`{key}`" for key in RISK_TEST_MATRIX_OPTIONAL_KEYS)
    row_keys = ", ".join(f"`{key}`" for key in RISK_TEST_MATRIX_ROW_KEYS)
    change_keys = ", ".join(f"`{key}`" for key in RISK_TEST_MATRIX_CHANGE_KEYS)
    container_keys = ", ".join(f"`{key}`" for key in RISK_TEST_MATRIX_CHANGE_CONTAINER_KEYS)
    return f"""
Risk-based mode and transition matrix contract:
For work involving multiple execution modes, lifecycle states, persistence or
restart, authorization boundaries, or recovery/failure paths, also include
`risk_test_matrix_contract_version`: `1`, `risk_test_matrix`, and
`risk_test_matrix_changes`. The matrix must be bounded and must be either an
`applicable` object with meaningful rows or a `not-applicable` object with a
non-empty proportionate rationale.

The matrix object requires exactly {required}; it may also contain only
{optional}. Each row object requires exactly {row_keys}. Each audit entry in
`risk_test_matrix_changes` requires exactly {change_keys}; the changes value is
an array (or the exact wrapper object {{{container_keys}}}). Row
`applicability` is `applicable`, `required`, or `not-applicable`; row-level
`not-applicable` scenarios are excluded from coder evidence obligations.
Include important exclusions and do not use reviewer finding IDs such as
`reviewer-id` for matrix rows. Planned tests are proposals, not evidence that
tests exist or pass. Before approval, make corrections visible in
`risk_test_matrix_changes` with add/change/retire/split/merge operations and
rationales; after approval, substantive changes require the normal newly
reviewed plan workflow. Narrow local changes may use the non-empty
`not_applicable_rationale`.

On a plan revision, `risk_test_matrix_changes` is the audit for the current
revision only: describe exactly the semantic diff from the immediately prior
matrix and use an empty list when the matrix is unchanged. Do not copy the
prior revision's audit entries into a new unchanged revision. Exact historical
entries that are repeated from the prior canonical matrix are tolerated for
resume compatibility, but they do not count as coverage for a new change.
If the revision changes a matrix-level field (`applicability`,
`important_exclusions`, or `not_applicable_rationale`), include exactly one
matrix-level audit entry. Its operation must be `change`, `split`, or `merge`,
and its `row_ids` must list the complete union of row IDs in the prior and revised matrices
(use `["matrix"]` when both matrices have no rows). An
existing precise `change`, `split`, or `merge` entry that already covers this
complete union satisfies the matrix-level requirement; do not duplicate it.
Add separate precise row add/change/retire/split/merge entries only for row
transitions not already covered by that complete-scope entry.

Minimal validator-accepted applicable matrix example:
```json
{json.dumps(examples["applicable"], indent=2)}
```

Minimal validator-accepted not-applicable matrix example:
```json
{json.dumps(examples["not_applicable"], indent=2)}
```

Minimal validator-accepted `risk_test_matrix_changes` example:
```json
{json.dumps(examples["changes"], indent=2)}
```
"""


def _plan_revision_schema_and_rules(
    *, include_risk_test_matrix_contract: bool = True
) -> str:
    return """Plan revision response protocol

Revise the plan item by item instead of replying only with free-form prose. If
prior unresolved plan items are listed in the stable prefix, include this exact
section in your response and address each item ID exactly once:

### Prior plan review item dispositions
- [item-id] resolved: brief explanation of how the revised plan addresses it
- [item-id] still blocking: brief explanation if you cannot resolve it yet
- [item-id] same-plan: brief explanation of the remaining current-plan refinement
- [item-id] future: brief explanation only if a reviewer explicitly asked to move it to future work

Then provide the revised implementation plan with concrete file areas, edge
cases, and tests. Use `same-plan`, never `same-pr`, when describing plan-only
current-round refinements.

Use this mandatory structured JSON response format:

{
  "schema_version": 1,
  "kind": "plan_revision",
  "state": "blocking",
  "summary": "Updated the plan to cover parser hard-fail behavior and resume state reconstruction.",
  "prior_plan_item_dispositions": [
    {"item_id": "item-3", "disposition": "resolved", "note": "Added the carry-forward metadata step."}
  ],
  "plan_steps": [
    "Update `src/coding_review_agent_loop/protocol.py` to hard-fail invalid structured plan payloads after JSON-prefix detection.",
    "Normalize structured plan rendering and metadata-backed resume behavior in `src/coding_review_agent_loop/orchestrator.py`.",
    "Extend prompts and targeted tests for structured planning flows."
  ],
  "execution_strategy_contract_version": 1,
  "execution_recommendation": {
    "strategy": "one-shot",
    "rationale": "The coupled deliverables must ship together.",
    "staging_feasibility": "inseparable",
    "scope_items": [{"scope_item_id": "scope-1", "requirement": "Deliver the request.", "acceptance_criteria": ["The request is complete."]}],
    "coupling_constraints": [],
    "one_shot_delivery": {"deliverables": ["Complete implementation"], "acceptance_criteria": ["The implementation passes its focused tests."], "covered_scope_item_ids": ["scope-1"]},
    "child_stages": [],
    "retained_parent_work": {"status": "none", "deliverables": [], "acceptance_criteria": [], "covered_scope_item_ids": []},
    "final_integration_work": {"status": "none", "deliverables": [], "acceptance_criteria": [], "covered_scope_item_ids": []},
    "caveats": []
  },
  "child_stages": [],
  "external_dependencies": [{"title": "#481", "summary": "Existing issue to link, never create."}],
  "deferred_work": [{"title": "Future work", "summary": "Recorded only."}],
  "plan_actions": [{"title": "Post-approval materialization", "summary": "Tracker action, never an issue."}],
  "architecture_impact": {"status":"unchanged","rationale":"No architectural contract changed.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""}
}
<!-- AGENT_PLAN_STATE: blocking -->
-- coder signature shown in the volatile tail

If an unversioned historical plan intentionally narrows scope (mentions a
later stage, follow-up issue, or explicitly out-of-scope work), declare EVERY
such stage in the legacy typed categories instead of overloading
`deferred_stages`: only historical top-level `child_stages` are eligible for
filing. Put existing `#N`, issue URLs, or `owner/repo#N` references in
`external_dependencies`; use `deferred_work` and `plan_actions` for record-only
entries. Legacy `deferred_stages` remains record-only. A fresh generation-1
plan must put reviewed delivery stages only under
`execution_recommendation.child_stages`; those stages are audit-only in this
phase, while record-only entries still use `external_dependencies`,
`deferred_work`, and `plan_actions`.

The orchestrator will normalize structured plan revisions into canonical
markdown for stored plan state, reviewer prompts, subject hashing, and resume.
Your response must start with exactly one top-level JSON object, with no prose
or code fences before it. If signed human requirements are present, put
`<!-- HUMAN_REQUIREMENTS_ADDRESSED -->` and a `### Human requirements` section
after the JSON object and before the `AGENT_PLAN_STATE` footer. Otherwise, put
the `AGENT_PLAN_STATE` footer immediately after the JSON. Make the footer state
match the JSON state, and include only your standalone signature after the
footer.
""" + "\n" + _execution_strategy_contract_guidance(
    include_risk_test_matrix_contract=include_risk_test_matrix_contract
)


def _compact_plan_stable_prefix(
    *,
    config: AgentLoopConfig,
    workdir_guidance: str,
    memory: AgentMemoryContext | None,
    issue_context: IssueContext | None,
    unresolved_items: Sequence[UnresolvedReviewItem],
    compact_prior: prompt_support.CompactPriorContext | None,
    human_requirements_block: str,
    human_requirements_guidance: str,
    response_protocol: str,
    architecture_context: str = "",
    review_command_policy: str = "",
) -> str:
    return "\n".join(
        part.rstrip()
        for part in (
            "Compact cache-aware planning context",
            f"Repository: {config.repo}",
            workdir_guidance,
            prompt_support._scratch_file_guidance(),
            review_command_policy,
            architecture_context,
            response_protocol,
            prompt_support._memory_block(memory, config),
            _compact_issue_context_block(issue_context),
            declared_out_of_scope_block(issue_context),
            human_requirements_block,
            human_requirements_guidance,
            _canonical_plan_ledger_rules(),
            _format_unresolved_plan_items(unresolved_items) or "Prior unresolved plan items from earlier rounds\n\n(none)\n",
            _compact_prior_ledger_block(compact_prior),
        )
        if part
    ) + "\n"


def _issue_human_requirements_block(
    issue_context: IssueContext | None,
    *,
    requirement_scope: str,
    full_omission_fallback: str,
    config: AgentLoopConfig | None = None,
) -> str:
    if config is not None and architecture_material(config.architecture_context):
        return _issue_human_requirements_prompt_context(
            issue_context,
            requirement_scope=requirement_scope,
            full_omission_fallback=full_omission_fallback,
            config=config,
        ).block
    return _human_requirements_block(
        issue_context.human_requirements if issue_context is not None else (),
        requirement_scope=requirement_scope,
        full_omission_fallback=full_omission_fallback,
    )


def _issue_human_requirements_prompt_context(
    issue_context: IssueContext | None,
    *,
    requirement_scope: str,
    full_omission_fallback: str,
    config: AgentLoopConfig | None = None,
) -> prompt_support.CoderHumanRequirementsPromptContext:
    if issue_context is None:
        return prompt_support.CoderHumanRequirementsPromptContext(
            block="",
            surfaced_requirement_ids=(),
            requires_direct_discussion_ack=False,
        )
    return prompt_support.render_coder_human_requirements_prompt_context(
        issue_context.human_requirements,
        max_chars=(None if config is not None and architecture_material(config.architecture_context) else 12_000),
        requirement_scope=requirement_scope,
        full_omission_fallback=full_omission_fallback,
    )


def _expected_closing_issue_ids(
    issue_number: int, expected_closing_issue_ids: Sequence[int] | None
) -> tuple[int, ...]:
    # An explicit empty set is a resolved contract that closes nothing (#2271).
    if expected_closing_issue_ids is None:
        return (issue_number,)
    return tuple(sorted(set(expected_closing_issue_ids)))


def _keep_issue_open_rule(issue_number: int) -> str:
    """The one rule every coder turn gets when its PR must not close the issue."""
    return (
        f"Issue #{issue_number} must stay open after this pull request merges, because the pull "
        f"request covers only part of it. The pull request body must include the non-closing "
        f"reference `Refs #{issue_number}`. Do NOT use a closing keyword (any form of close, fix "
        f"or resolve) for #{issue_number} in the pull request title, the pull request body, or "
        "any commit message, because GitHub would then close the issue.\n"
    )


def _keep_issue_open_coder_reminder(config: AgentLoopConfig) -> str:
    number = config.keep_open_issue_number
    return "" if number is None else _keep_issue_open_rule(number)


def _keep_issue_open_reviewer_note(config: AgentLoopConfig) -> str:
    number = config.keep_open_issue_number
    if number is None:
        return ""
    return (
        f"\nThis PR intentionally leaves issue #{number} open: its body must say `Refs #{number}`, "
        f"and the run stops on a closing keyword for #{number}. Do not ask for `Fixes #{number}`, "
        "and do not report the missing closing reference as a finding.\n"
    )


def _issue_pr_reference_guidance(
    issue_number: int,
    *,
    expected_closing_issue_ids: Sequence[int] | None = None,
    keep_issue_open: bool = False,
) -> str:
    if keep_issue_open:
        additions = ", ".join(
            f"`Closes #{issue_id}`" for issue_id in sorted(set(expected_closing_issue_ids or ()))
        )
        return _keep_issue_open_rule(issue_number) + (
            "In the pull request body, also include a separate GitHub closing phrase/reference "
            f"pair for each additional issue this pull request completes: use {additions}. A "
            "single keyword/reference pair must not be shared across multiple issues.\n"
            if additions else ""
        )
    expected_ids = _expected_closing_issue_ids(issue_number, expected_closing_issue_ids)
    if len(expected_ids) == 1:
        issue_id = expected_ids[0]
        return (
            f"In the pull request body, include a GitHub closing phrase targeting issue "
            f"#{issue_id}: use `Fixes #{issue_id}`, `Closes #{issue_id}`, or "
            f"`Resolves #{issue_id}`. A bare `#{issue_id}`, `Refs` reference, contextual "
            "issue URL, title, or branch name is not sufficient implementation evidence.\n"
        )
    else:
        issue_text = "every expected issue"
        examples = ", ".join(f"`Closes #{issue_id}`" for issue_id in expected_ids)
    return (
        f"In the pull request body, include a separate GitHub closing phrase/reference pair "
        f"for {issue_text}: use {examples}. A single keyword/reference pair must not be "
        "shared across multiple issues. A bare issue reference, `Refs` reference, contextual "
        "issue URL, title, or branch name is not sufficient implementation evidence.\n"
    )


def _staged_issue_pr_reference_guidance(
    issue_number: int,
    *,
    staged_parent_issue: int,
    expected_closing_issue_ids: Sequence[int] | None = None,
) -> str:
    """PR-reference guidance for a staged implementation (#476).

    Used when `issue_number` is one split/deferred stage of `staged_parent_issue`
    and other stages remain unfiled or unimplemented: the PR must close only the
    stage issue, and must NOT use a closing keyword against the parent, or the
    parent would auto-close while the other stages are still outstanding.
    """
    expected_ids = _expected_closing_issue_ids(issue_number, expected_closing_issue_ids)
    closing_pairs = ", ".join(f"`Closes #{issue_id}`" for issue_id in expected_ids)
    return (
        f"This PR implements one stage (#{issue_number}) split out of parent issue "
        f"#{staged_parent_issue}; other stages may remain unfiled or unimplemented. In the pull "
        f"request body, include a separate GitHub closing phrase/reference pair for every "
        f"expected child/additional issue ({closing_pairs}), plus the explicit non-closing reference "
        f"`Refs #{staged_parent_issue}`. Do NOT use a closing keyword "
        f"(Fixes/Closes/Resolves) against #{staged_parent_issue} — that would auto-close the "
        "parent while other stages remain outstanding.\n"
    )


def _salvage_summary_block(salvage_summary: str | None) -> str:
    if not salvage_summary:
        return ""
    return f"""Previous implementation attempt salvage:

The previous attempt stopped. The salvage summary below may contain useful
partial work, but it is incomplete context only. Do not infer a successful
response or PR from it. Do not auto-apply the patch; cherry-pick or ignore it
selectively, and validate any reused changes yourself.

{salvage_summary}

"""


def _managed_ci_creation_guidance(
    intent: ManagedCiCreationIntent | None,
    *,
    base: str | None,
) -> str:
    if intent is None:
        return ""
    override = ""
    if intent.audit_nonce:
        override = (
            " This invocation uses the explicit unprotected override. Include this exact "
            f"PR-body trailer on its own line: `{UNPROTECTED_OVERRIDE_TRAILER} nonce={intent.audit_nonce}`. "
            "Include it exactly once and do not include any other reserved protocol record in the PR body. "
            "This is a voluntary gate: GitHub cannot force a later human merge, other automation, "
            "a compromised credential, or an agent-loop defect to use the qualified SHA."
        )
    # Name the base explicitly: `gh pr create` otherwise targets the repository
    # default branch, which contradicts a non-default `--base` (#1183).
    base_flag = f" --base {shlex.quote(base)}" if base else ""
    return (
        "\nThis invocation has authenticated managed-CI v2 enabled. Create the PR atomically: "
        f"use exactly the reserved branch `{intent.branch}`, create or verify the `agent-loop-managed` "
        f"label, then run `gh pr create --draft --label agent-loop-managed --body-file <path>{base_flag}` so it "
        "is born open, draft, "
        "and labeled. Do not create a second PR or apply a readiness transition. Do not mark it ready; "
        f"agent-loop will dispatch exact-head qualification after review.{override}\n"
    )


def build_issue_prompt(
    issue_number: int,
    config: AgentLoopConfig,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    salvage_summary: str | None = None,
    staged_parent_issue: int | None = None,
    managed_ci_creation_intent: ManagedCiCreationIntent | None = None,
    parent_issue_context: IssueContext | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
) -> str:
    config = prompt_support._with_architecture_context(config, architecture_context)
    reviewer_name = prompt_support.format_agent_list(reviewers(config))
    coder_signature = agent_signature(config.coder, config, role="coder")
    human_requirements_context = _issue_human_requirements_prompt_context(
        issue_context,
        requirement_scope="implementation requirements",
        full_omission_fallback="Fetch the issue discussion directly before implementing.",
        config=config,
    )
    pr_reference_guidance = (
        _staged_issue_pr_reference_guidance(
            issue_number,
            staged_parent_issue=staged_parent_issue,
            expected_closing_issue_ids=config.expected_closing_issue_ids,
        )
        if staged_parent_issue is not None
        else _issue_pr_reference_guidance(
            issue_number,
            expected_closing_issue_ids=config.expected_closing_issue_ids,
            keep_issue_open=config.keep_open_issue_number == issue_number,
        )
    )
    provenance_guidance = prompt_support._issue_pr_provenance_guidance(
        IssuePrProvenanceScope(repository=config.repo, issue_number=issue_number, flow="direct"),
        keep_issue_open=config.keep_open_issue_number == issue_number,
    )
    managed_creation_guidance = _managed_ci_creation_guidance(
        managed_ci_creation_intent, base=config.base
    )
    return f"""Fix GitHub issue #{issue_number} in {config.repo}.

Use this local checkout as your workspace. Create a branch, implement the fix,
run relevant tests, commit, push, and open a pull request against {config.base}.
{prompt_support._coder_workdir_guidance(config)}
{prompt_support._scratch_file_guidance()}
{prompt_support._coder_test_reporting_guidance(structured=True)}{prompt_support._coder_local_test_scope_guidance(config, structured=True)}{prompt_support._coder_ci_wait_guidance()}{prompt_support._coder_managed_ci_dispatch_guidance(getattr(config, "coder_ci_dispatch_guard", False))}{prompt_support._coder_documentation_guidance()}{prompt_support._coder_github_body_file_guidance()}
{pr_reference_guidance}
{provenance_guidance}
{managed_creation_guidance}
{prompt_support._architecture_context_block(config, architecture_context, protected_context=(human_requirements_context.block,))}
{prompt_support._architecture_impact_guidance(required=True, config=config)}
{human_requirements_context.block}{_structured_issue_implementation_guidance(
    human_requirements_context=human_requirements_context,
    coder_signature=coder_signature,
)}
{_labeled_issue_context_block(parent_issue_context, label="Authoritative parent issue context")}
{_labeled_issue_context_block(issue_context, label="Target child/primary issue context")}
{prompt_support._memory_block(memory, config, include_runtime=True)}
{_salvage_summary_block(salvage_summary)}

{_issue_implementation_terminal_marker_guidance(reviewer_name=reviewer_name, coder_signature=coder_signature)}"""


# Fail-closed caps: neither block is ever truncated.  The enforceable tier
# stops child planning before any planner turn when the parent rows exceed
# it; an over-cap delta set rejects the candidate into the replan loop.
INHERITED_OBLIGATIONS_ENFORCEABLE_MAX_BYTES = 96 * 1024
INHERITED_COVERAGE_DELTA_MAX_BYTES = 64 * 1024
_INHERITED_PRESERVATION_RULES = (
    "Preservation rules for every inherited row: keep the row ID; never lower "
    "applicability (not-applicable < applicable < required); copy every forbidden side "
    "effect exactly, case and whitespace included (additions and reordering are "
    "allowed); keep the text of entry_path_or_mode, initial_state, event, and "
    "expected_outcome verbatim and add refinements after it; proposed test level and "
    "location may change with justification and are shown to reviewers; the label, "
    "scope links, and execution owner are free; child-local rows may be added."
)


def _inherited_literal(value: object) -> str:
    # A JSON string literal is lossless: decoding it yields exactly the
    # sanitized text the validator compares, case and whitespace included.
    return json.dumps(value, ensure_ascii=False)


def _inherited_enforceable_tier(binding: InheritedMatrixBinding) -> str:
    lines: list[str] = []
    for row in binding.inherited_rows():
        payload = row.to_payload()
        lines.append(f"- row_id: {_inherited_literal(payload['row_id'])}")
        lines.append(f"  applicability: {_inherited_literal(payload['applicability'])}")
        for field in INHERITED_SCENARIO_FIELDS:
            lines.append(f"  {field}: {_inherited_literal(payload[field])}")
        lines.append("  forbidden_side_effects:")
        for effect in payload["forbidden_side_effects"]:  # type: ignore[union-attr]
            lines.append(f"    - {_inherited_literal(effect)}")
    return "\n".join(lines)


def inherited_obligations_enforceable_size(binding: InheritedMatrixBinding) -> int:
    """UTF-8 size of the never-shortened enforceable tier."""
    return len(_inherited_enforceable_tier(binding).encode("utf-8"))


def render_inherited_matrix_obligations(binding: InheritedMatrixBinding | None) -> str:
    """Shared lossless inherited-obligation block for every plan prompt form."""
    if binding is None:
        return ""
    enforceable = _inherited_enforceable_tier(binding)
    if not enforceable:
        return ""
    measured = len(enforceable.encode("utf-8"))
    if measured > INHERITED_OBLIGATIONS_ENFORCEABLE_MAX_BYTES:
        raise AgentLoopError(
            f"Inherited parent matrix obligations for stage `{binding.stage_id}` measure "
            f"{measured} bytes, above the {INHERITED_OBLIGATIONS_ENFORCEABLE_MAX_BYTES}-byte "
            "lossless prompt cap; they are never truncated. Reduce or split the rows the "
            f"parent plan on issue #{binding.parent_issue} allocates to this stage."
        )
    descriptive_lines = []
    for row in binding.inherited_rows():
        payload = row.to_payload()
        descriptive_lines.append(
            f"- {_inherited_literal(payload['row_id'])}: label={_inherited_literal(payload['label'])}; "
            f"proposed_test_level={_inherited_literal(payload['proposed_test_level'])}; "
            f"proposed_test_location={_inherited_literal(payload['proposed_test_location'])}"
        )
    descriptive = "\n".join(descriptive_lines)
    if measured + len(descriptive.encode("utf-8")) > INHERITED_OBLIGATIONS_ENFORCEABLE_MAX_BYTES:
        descriptive = (
            "[Descriptive tier (labels and proposed tests) omitted as a whole for prompt "
            "size; every enforceable value above is complete.]"
        )
    return (
        f"Inherited parent risk-matrix obligations (authenticated approved plan of parent "
        f"issue #{binding.parent_issue}, stage `{sanitize_historical_text(binding.stage_id)}`; "
        "not issue prose):\n"
        f"{_INHERITED_PRESERVATION_RULES}\n"
        "Each value is a JSON string literal; the decoded text is exactly what the "
        "deterministic validator compares.\n"
        "Enforceable tier:\n"
        f"{enforceable}\n"
        "Descriptive tier:\n"
        f"{descriptive}\n"
    )


def _inherited_coverage_delta_entries(deltas: Sequence[InheritedRowDifference]) -> str:
    return "\n".join(
        f"- row {_inherited_literal(sanitize_historical_text(delta.row_id))} field `{delta.field}` "
        f"({delta.reason}):\n"
        f"  parent: {_inherited_literal(delta.parent_value) if delta.parent_value else '(none)'}\n"
        f"  child: {_inherited_literal(delta.child_value) if delta.child_value else '(none)'}"
        for delta in deltas
    )


def inherited_coverage_delta_size(deltas: Sequence[InheritedRowDifference]) -> int:
    """UTF-8 size of the never-shortened reviewer coverage-delta entries."""
    return len(_inherited_coverage_delta_entries(deltas).encode("utf-8"))


def render_inherited_coverage_delta(
    binding: InheritedMatrixBinding | None,
    deltas: Sequence[InheritedRowDifference] | None,
    *,
    check_failure: str | None = None,
) -> str:
    """Deterministic parent-versus-child coverage delta for plan reviewers."""
    if binding is None or not binding.inherited_rows():
        return ""
    if check_failure:
        return (
            "Inherited coverage check FAILED for this candidate (published before the "
            "planning-time check existed). It cannot be approved: report a blocking plan "
            "issue naming each row and field below so the revision restores the inherited "
            "obligations.\n"
            f"{sanitize_historical_text(check_failure)}\n"
        )
    if not deltas:
        return (
            "Inherited coverage delta: none; every inherited row is identical to the parent "
            "in all reviewed fields.\n"
        )
    entries = _inherited_coverage_delta_entries(deltas)
    measured = len(entries.encode("utf-8"))
    if measured > INHERITED_COVERAGE_DELTA_MAX_BYTES:
        raise AgentLoopError(
            f"Inherited coverage delta measures {measured} bytes, above the "
            f"{INHERITED_COVERAGE_DELTA_MAX_BYTES}-byte lossless prompt cap; it is never "
            "truncated. Make fewer or smaller departures from the inherited text."
        )
    return (
        "Inherited coverage delta (deterministic parent-versus-child comparison of this "
        "candidate; these differences passed the mechanical check and are admissible only "
        "under your review):\n"
        f"{entries}\n"
        "For every listed delta, decide whether the child value is equivalent to or stronger "
        "than the parent value for entry path or mode, initial state, event, expected "
        "outcome, forbidden side effects, and test reachability. An extension that narrows, "
        "conditions, or negates the retained parent text, or a test level/location change "
        "that makes the scenario less reachable, is a blocking plan issue naming the row "
        "and field.\n"
    )


PLAN_GROWTH_REVIEWER_LEVER = (
    "this detail belongs in a child plan; restructure as staged"
)


def _plan_growth_thresholds_text(config: AgentLoopConfig) -> str:
    from .plan_growth import PlanGrowthThresholds

    thresholds = PlanGrowthThresholds.from_config(config)
    return (
        f"`rendered-size` at {thresholds.max_chars} characters of canonical plan text; "
        f"`scope-items` at {thresholds.max_scope_items} distinct execution-recommendation "
        f"scope items; `matrix-rows` at {thresholds.max_matrix_rows} risk-matrix rows; "
        f"`revision-count` at {thresholds.max_revisions} planner-authored candidates, "
        f"counted only while the plan is at least {thresholds.max_chars // 2} characters"
    )


def _plan_growth_planner_guidance(
    config: AgentLoopConfig,
    growth_notice: str | None = None,
    *,
    semantic_patch: bool = False,
) -> str:
    """Planner-facing plan-growth rules (#886)."""
    ledger_rule = (
        "Converting a one-shot plan to staged must preserve the scope ledger: every prior "
        "scope item keeps its `scope_item_id`, its `requirement` text and all of its "
        "`acceptance_criteria` verbatim (adding criteria or new scope items is allowed); make "
        "intentional scope edits in a separate non-converting revision."
    )
    if getattr(config, "plan_growth_gate", "enforce") != "enforce":
        return f"Plan-growth gate is off for this run. {ledger_rule}\n"
    if semantic_patch:
        write_rule = (
            "Write it with `{\"op\": \"replace\", \"field\": \"one_shot_growth_justification\", "
            "\"value\": {\"crossed_signals\": [\"rendered-size\"], \"rationale\": \"...\"}}`; "
            "`value` null removes it."
        )
    else:
        write_rule = (
            "Add it as a top-level `\"one_shot_growth_justification\": "
            "{\"crossed_signals\": [\"rendered-size\"], \"rationale\": \"...\"}` object."
        )
    lines = [
        "Plan-growth gate: a signal crosses when its measurement reaches its threshold: "
        f"{_plan_growth_thresholds_text(config)}. A one-shot plan that crosses any signal "
        "cannot be approved unless it carries `one_shot_growth_justification` whose "
        "`crossed_signals` names exactly the signals it crosses, with a `rationale` (at most "
        "2000 characters) that reviewers evaluate as a semantic claim. A one-shot plan that "
        "crosses nothing, and every staged plan, must not carry one. "
        f"{write_rule} {ledger_rule}",
    ]
    if growth_notice:
        lines.append(
            f"{growth_notice} While a one-shot plan crosses signals, the revision must either "
            "restructure it as a staged execution_recommendation or justify one-shot for "
            "exactly the signals it still crosses (shrinking below every threshold is also "
            "acceptable, and then no justification may remain). When staging, the "
            "parent keeps scope, stage boundaries, interfaces between stages and acceptance "
            "criteria; per-stage design goes to `requires-child-planning` children. Weigh the "
            "cost: staged work adds child issues, handoffs and a managed-CI cycle per child, a "
            "too-thin parent under-specifies its children, and a child that itself recommends "
            "staging stops for human handling (#720)."
        )
    return "\n".join(lines) + "\n"


def _proactive_generalization_block(
    phase: str, guidance: bool, history: FindingHistoryView | None
) -> str:
    """Standing guidance plus bounded history (#1273); empty when both are off.

    Rendered immediately before any step-back instruction so a step-back turn's
    text still comes last and governs.
    """
    if not guidance and history is None:
        return ""
    parts: list[str] = []
    if guidance:
        parts.append(render_generalization_guidance(phase))
    if history is not None:
        parts.append(render_finding_history_block(history))
    return "\n".join(parts) + "\n"


def _step_back_planner_block(context: PlanStepBackContext | None) -> str:
    """Step-back planner instruction, identical in every revision branch (#1251)."""
    return render_plan_step_back_guidance(context) + "\n" if context is not None else ""


def _step_back_anchor_planner_block(anchor: PlanStepBackAnchor | None) -> str:
    """Episode anchor for planner revisions; empty outside an episode (#1278)."""
    return render_plan_step_back_anchor_guidance(anchor) + "\n" if anchor is not None else ""


def _step_back_anchor_review_block(anchor: PlanStepBackAnchor | None) -> str:
    """Episode anchor for primary plan reviewers; empty outside an episode (#1278)."""
    return render_plan_step_back_anchor_review_notice(anchor) if anchor is not None else ""


SMALLEST_ALTERNATIVE_STEP_PREFIX = "Smallest alternative:"


def render_smallest_alternative_guidance() -> str:
    """Planner rule: name the smallest alternative as a reviewable plan step (#1628)."""
    return (
        f"Smallest alternative: include one `plan_steps` entry that begins "
        f"`{SMALLEST_ALTERNATIVE_STEP_PREFIX}`. In a few sentences, name the smallest change "
        "that could resolve the issue, explicitly considering removing or relaxing the "
        "existing check or guard that produces the bad outcome, then end with either "
        "`adopted` or a one-to-two-sentence rejection reason. Do this even when the issue "
        "body prescribes a design: that design is a suggestion unless the issue marks it as "
        "a hard requirement. On a revision, keep or update that step; do not drop it.\n"
    )


def render_smallest_alternative_review_guidance() -> str:
    """Plan-reviewer rule shared by the full and compact review prompts (#1628)."""
    return (
        f"Smallest alternative: if the plan has no `{SMALLEST_ALTERNATIVE_STEP_PREFIX}` step, "
        "its rejection reason is weak, or the rejected alternative is clearly sufficient, "
        "raise that as a blocking finding.\n"
    )


def render_plan_added_criteria_guidance() -> str:
    """Planner rule: beyond-issue criteria need a reachable-today trigger and a mark (#2177)."""
    prefix = prompt_support.PLAN_ADDED_CRITERION_PREFIX
    return (
        "Plan-added criteria: a requirement that goes beyond the issue text and any signed "
        "human requirement becomes an acceptance criterion only if it guards an input, state, "
        "or caller that exists today, named in the criterion, or a security or data-loss risk. "
        f"Start every such acceptance criterion, and every such scope-item `requirement`, with "
        f"`{prefix}`, wherever it appears (scope items, plan steps, delivery or stage criteria). "
        f"A criterion without the `{prefix}` prefix claims to trace to the issue text or a "
        "signed human requirement. Record any other beyond-issue requirement as a `plan_steps` "
        "note, an optional implementation note, or deferred work, not as an acceptance "
        "criterion. When a reviewer proposes a requirement beyond the issue, apply the same "
        "test before adopting it as a criterion.\n"
    )


def render_plan_added_criteria_review_guidance() -> str:
    """Plan-reviewer rule shared by the full and compact review prompts (#2177)."""
    prefix = prompt_support.PLAN_ADDED_CRITERION_PREFIX
    return (
        "Plan-added criteria: when you propose a requirement beyond the issue text and any "
        "signed human requirement, you may require it as an acceptance criterion only if you "
        "name the input, state, or caller that exists today, or the security or data-loss risk "
        "it guards. Otherwise it is not eligible: put it in `future_followups` or omit it. "
        "Never put it in `blocking_plan_issues` or `same_plan_followups` as a criterion demand, "
        "and do not use `implementation_notes` for it; the implementation-note qualification "
        "rule is unchanged. Two findings are eligible `same_plan_followups` (a small marking or "
        f"demotion fix): a beyond-issue criterion that lacks the `{prefix}` prefix, and a "
        f"`{prefix}` criterion that names no current trigger and no security or data-loss risk.\n"
    )


def _plan_growth_review_guidance(
    config: AgentLoopConfig,
    growth_notice: str | None = None,
    growth_measurements: str | None = None,
) -> str:
    """Reviewer-facing plan-growth lever (#886)."""
    lever = (
        "Plan-growth lever: when a one-shot plan is accumulating per-stage design detail, you "
        f"may block with a finding that says \"{PLAN_GROWTH_REVIEWER_LEVER}\" instead of "
        "asking for more detail in the parent plan. Evaluate any "
        "`one_shot_growth_justification` in the plan as a semantic claim like any other: "
        "block it when the rationale does not show why one-shot remains correct."
    )
    if growth_measurements:
        lever += f"\n{growth_measurements}"
    if growth_notice:
        lever += (
            f"\n{growth_notice} The orchestrator will not approve this plan until a revision "
            "satisfies the plan-growth gate: a one-shot plan justifies exactly the signals it "
            "crosses, and a plan that crosses nothing, or is staged, carries no justification."
        )
    return lever + "\n"


@_with_execution_mode_fact
def build_issue_plan_prompt(
    issue_number: int,
    config: AgentLoopConfig,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
    plan_validation_diagnostic: object | None = None,
    inherited_matrix_binding: InheritedMatrixBinding | None = None,
) -> str:
    config = prompt_support._with_architecture_context(config, architecture_context)
    reviewer_name = prompt_support.format_agent_list(reviewers(config))
    coder_signature = agent_signature(config.coder, config, role="coder")
    human_requirements_context = _issue_human_requirements_prompt_context(
        issue_context,
        requirement_scope="planning requirements",
        full_omission_fallback="Fetch the issue discussion directly before finalizing the plan.",
        config=config,
    )
    return f"""Plan GitHub issue #{issue_number} in {config.repo}.

Use this local checkout only to inspect context. Do not edit files, create a
branch, commit, push, or open a pull request during this planning stage.
{prompt_support._architecture_impact_guidance(required=True, config=config)}
For a plan (rather than a clarification), respond with exactly one structured JSON
`plan_state` object. It must have this complete contract:

{_execution_strategy_contract_guidance()}

{_plan_growth_planner_guidance(config)}{render_smallest_alternative_guidance()}{render_plan_added_criteria_guidance()}
{{
  "schema_version": 1,
  "kind": "plan_state",
  "state": "blocking",
  "summary": "<non-empty concise implementation summary>",
  "plan_steps": ["<non-empty step>"],
  "execution_strategy_contract_version": 1,
  "execution_recommendation": {{
    "strategy": "one-shot",
    "rationale": "The coupled deliverables must ship together.",
    "staging_feasibility": "inseparable",
    "scope_items": [{{"scope_item_id": "scope-1", "requirement": "Deliver the request.", "acceptance_criteria": ["The request is complete."]}}],
    "coupling_constraints": [],
    "one_shot_delivery": {{"deliverables": ["Complete implementation"], "acceptance_criteria": ["The implementation passes its focused tests."], "covered_scope_item_ids": ["scope-1"]}},
    "child_stages": [],
    "retained_parent_work": {{"status": "none", "deliverables": [], "acceptance_criteria": [], "covered_scope_item_ids": []}},
    "final_integration_work": {{"status": "none", "deliverables": [], "acceptance_criteria": [], "covered_scope_item_ids": []}},
    "caveats": []
  }},
  "additional_closing_issue_ids": [],
  "human_requirement_dispositions": [],
  "architecture_impact": {{"status":"unchanged","rationale":"No architectural contract changed.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""}}
}}

`plan_steps` must be a non-empty list of non-empty strings and should cover the
intended approach, key files or areas to change, edge cases, and test strategy.
`additional_closing_issue_ids` is optional. When present, it must be a unique
array of positive integer issue IDs completed by this one approved implementation
PR. Do not include ordinary mentions, `Refs` links, related issues, external
dependencies, staged parents, unselected stages, deferred work, or plan actions.
Absence means no declaration; an explicit empty array means no additional issue.
When signed requirements are surfaced, the disposition array must contain every
generated surfaced requirement label exactly once; when none are surfaced, it must be empty.
For an unversioned historical response, use the optional typed `child_stages`, `external_dependencies`, `deferred_work`,
and `plan_actions` arrays (each has non-empty `title` and `summary` strings).
Only historical top-level
`child_stages` may be materialized; existing issue references belong in
`external_dependencies`, not a child title or summary. For every fresh
generation-1 response, put reviewed delivery stages under
`execution_recommendation.child_stages` and leave top-level legacy
`child_stages` empty; those v1 stages are audit-only in this phase.
Do not substitute a generic `implementation_plan` object or markdown plan for this
schema. If signed human-requirements acknowledgement is required, put its
`<!-- HUMAN_REQUIREMENTS_ADDRESSED -->` marker and `### Human requirements` section
after the JSON object and before the AGENT_PLAN_STATE footer. Do not put any other
prose between the JSON object and footer.
{prompt_support._coder_workdir_guidance(config, implementation=False)}
{prompt_support._architecture_context_block(config, protected_context=(human_requirements_context.block,))}
{prompt_support._scratch_file_guidance()}
{human_requirements_context.block}{prompt_support._coder_human_requirements_guidance(
    human_requirements_context,
    response_kind="plan_state",
    requirement_label="planning requirements",
    include_disposition_json=True,
    surfaced_requirement_instruction=(
        "Each bullet must explain how the plan covers that item or what remains risky or blocked."
    ),
)}
{format_plan_validation_diagnostic_context(plan_validation_diagnostic)}{render_inherited_matrix_obligations(inherited_matrix_binding)}
{_issue_context_block(issue_context)}{declared_out_of_scope_block(issue_context)}
{prompt_support._memory_block(memory, config, include_runtime=True)}

{_agent_unavailable_guidance(coder_signature)}
Do not wait for {reviewer_name} yourself; this local orchestrator will run
{reviewer_name} to review the plan. Use blocking to hand the plan to {reviewer_name}
for review. If the issue is materially ambiguous before a useful plan can be written,
ask focused clarifying questions and use <!-- AGENT_CLARIFY --> instead. Do not place
your signature before the AGENT_PLAN_STATE or AGENT_CLARIFY marker. Your response
must end with, in this exact order:

<!-- AGENT_PLAN_STATE: blocking -->
-- {coder_signature}

or, if clarifying:

<!-- AGENT_CLARIFY -->
-- {coder_signature}
"""


@_with_execution_mode_fact
def build_plan_review_prompt(
    issue_number: int,
    round_number: int,
    plan: str,
    config: AgentLoopConfig,
    *,
    reviewer: AgentName,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    unresolved_items: Sequence[UnresolvedReviewItem] = (),
    compact_context: bool = False,
    compact_prior: prompt_support.CompactPriorContext | None = None,
    compact_tail: prompt_support.CompactPlanTailContext | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
    superseded_prepanel_review: SupersededPrepanelReview | None = None,
    inherited_matrix_binding: InheritedMatrixBinding | None = None,
    inherited_reviewed_deltas: Sequence[InheritedRowDifference] | None = None,
    inherited_check_failure: str | None = None,
    ownership_check_failure: str | None = None,
    plan_growth_notice: str | None = None,
    plan_growth_measurements: str | None = None,
    step_back_review_notice: bool = False,
    step_back_anchor: PlanStepBackAnchor | None = None,
    plan_sweep_classes: Sequence[str] | None = None,
    provenance_baseline: PlanBaseline | None = None,
) -> str:
    config = prompt_support._with_architecture_context(config, architecture_context)
    if compact_context:
        compact_prompt = _build_compact_plan_review_prompt(
            issue_number,
            round_number,
            plan,
            config,
            reviewer=reviewer,
            memory=memory,
            issue_context=issue_context,
            unresolved_items=unresolved_items,
            compact_prior=compact_prior,
            compact_tail=compact_tail,
            superseded_prepanel_review=superseded_prepanel_review,
            inherited_matrix_binding=inherited_matrix_binding,
            inherited_reviewed_deltas=inherited_reviewed_deltas,
            inherited_check_failure=inherited_check_failure,
            ownership_check_failure=ownership_check_failure,
            plan_growth_notice=plan_growth_notice,
            plan_growth_measurements=plan_growth_measurements,
            step_back_review_notice=step_back_review_notice,
            step_back_anchor=step_back_anchor,
            plan_sweep_classes=plan_sweep_classes,
            provenance_baseline=provenance_baseline,
        )
        return compact_prompt
    coder_name = agent_display_name(config.coder)
    reviewer_signature = agent_signature(reviewer, config, role="reviewer")
    reviewer_group = prompt_support.format_agent_list(reviewers(config))
    unresolved_items_block = _format_unresolved_plan_items(unresolved_items)
    human_requirements_block = _issue_human_requirements_block(
        issue_context,
        requirement_scope="planning requirements",
        full_omission_fallback="Fetch the issue discussion directly before approving the plan.",
        config=config,
    )
    human_requirements_guidance = prompt_support._human_requirements_review_guidance(
        issue_context.human_requirements if issue_context is not None else (),
        requirement_label="signed human issue requirements",
        require_plan_dispositions=True,
    )
    plan_dispositions_example = prompt_support._plan_review_disposition_example_json(
        issue_context.human_requirements if issue_context is not None else ()
    )
    unresolved_items_guidance = _build_unresolved_plan_items_guidance() if unresolved_items else ""
    superseded_prepanel_block = superseded_prepanel_plan_review_context_block(
        superseded_prepanel_review
    )
    return f"""Review the implementation plan for GitHub issue #{issue_number} in {config.repo} (planning round {round_number}).

Use this local checkout only to inspect context. Do not edit files, create a
branch, commit, push, or open a pull request during this planning review.
{prompt_support._review_command_policy(config, reviewer=reviewer)}
{prompt_support._coder_workdir_guidance(config, implementation=False, agent=reviewer)}
{prompt_support._architecture_impact_guidance(config=config)}
{prompt_support._architecture_context_block(config, protected_context=(human_requirements_block,))}
{prompt_support._scratch_file_guidance()}
{human_requirements_block}{_issue_context_block(issue_context)}{declared_out_of_scope_block(issue_context)}
{unresolved_items_block}{prompt_support._memory_block(memory, config)}

Plan from {coder_name}:

{plan}
{render_inherited_matrix_obligations(inherited_matrix_binding)}{render_inherited_coverage_delta(inherited_matrix_binding, inherited_reviewed_deltas, check_failure=inherited_check_failure)}{superseded_prepanel_block}{("Deterministic ownership check (producer correction required): " + ownership_check_failure) if ownership_check_failure else ""}
{_plan_growth_review_guidance(config, plan_growth_notice, plan_growth_measurements)}{render_smallest_alternative_review_guidance()}{render_plan_added_criteria_review_guidance()}{render_plan_step_back_review_notice() if step_back_review_notice else ''}{_step_back_anchor_review_block(step_back_anchor)}{_plan_review_volatile_blocks(plan, config, plan_sweep_classes=plan_sweep_classes, provenance_baseline=provenance_baseline)}
Review the plan for correctness, architecture fit, missing edge cases within
the issue's scope, test strategy, and ambiguity. Use this mandatory structured JSON response format:

{{
  "schema_version": 1,
  "kind": "plan_review",
  "state": "approved",
  "summary": "Plan looks good.",
  "blocking_plan_issues": [],
  "same_plan_followups": [],
  "future_followups": ["Consider a later cleanup pass."],
  "implementation_notes": [],
  "prior_plan_item_dispositions": [
    {{"item_id": "item-1", "disposition": "resolved", "note": "Covered by the revised tests."}}
  ],
  "human_requirement_dispositions": {plan_dispositions_example},
  "architecture_impact": {{"status":"unchanged","rationale":"No architectural contract changed.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""}}
}}
<!-- AGENT_PLAN_STATE: approved -->
-- {reviewer_signature}

{prompt_support._reviewer_exhaustiveness_guidance('plan')}{prompt_support._reviewer_blocking_scope_guidance('plan')}{prompt_support._reviewer_unproducible_evidence_guidance('plan')}Blocking plan issues and Same-plan follow-ups both prevent approval. Same-plan
follow-ups are small current-plan refinements that must be incorporated before
implementation starts; they may appear only in blocking plan reviews. Future
follow-ups are independent later work that remains valid after the current
plan is approved; they are allowed in both approved and blocking plan reviews,
never block, are not required work for the planner, and are published when the
plan is approved.
{_future_followup_scope_guidance('plan')}Classify each finding in this order. First decide scope
eligibility under the blocking scope criteria: a finding that is not eligible
goes in `future_followups` or is omitted, however small it is, and never becomes
`same_plan_followups` or `blocking_plan_issues` work; that includes a trivially
small suggestion touching an operator-declared out-of-scope area. Only for an
eligible finding: if it is satisfiable within the current plan's design (a small
addition with no new mechanism, state machine, persistence, or process
boundary), put it in `same_plan_followups`, not `blocking_plan_issues`;
otherwise it blocks. An eligible one-line or trivially small mechanical change —
initialising a variable, renaming for clarity, adding a missing annotation —
also belongs in `same_plan_followups`, never in `future_followups`; a separate
PR just for a one-liner adds overhead without value. A concern or
paraphrase belongs in exactly one current-round list: `blocking_plan_issues`,
`same_plan_followups`, `future_followups`, or `implementation_notes`. Do not
duplicate or reclassify the same concern across these lists.
{_plan_review_implementation_notes_guidance()}Approved means there are no blocking plan issues, no Same-plan follow-ups, and
no carried-forward plan items left active for this planning round. If you
return `<!-- AGENT_PLAN_STATE: blocking -->`, keep all required current-round
issues in `blocking_plan_issues` or `same_plan_followups` so they are not missed
during plan revision; `future_followups` in a blocking review may hold only
off-scope independent later work.
Only items listed under `Prior unresolved plan items from earlier rounds` are
eligible for dispositions in this round. If same-round findings from other
reviewers appear elsewhere in the issue discussion, treat them as
informational only and do not disposition them until a later round carries
them forward explicitly.
Plan items resolved in earlier rounds (including items raised on an earlier
plan revision) are closed: never include them in `prior_plan_item_dispositions`.
When no prior unresolved plan items are listed, that array must be empty.
{unresolved_items_guidance}{_plan_review_provenance_guidance(config)}
Signed human issue requirements are approval-critical issue constraints for this
plan review.
{human_requirements_guidance}
{_phased_plan_guard(config)}{_agent_unavailable_guidance(reviewer_signature)}Use blocking only when the current plan still has blocking plan issues or
same-plan follow-ups. {_plan_review_scheduling_guidance(config, reviewer_group)}Use approved only if there are no blocking plan issues, no Same-plan
follow-ups, and no carried-forward plan items left active for this planning
round. Structured responses must start with one top-level JSON object, place
the `AGENT_PLAN_STATE` footer immediately after that payload, then your
standalone signature on the final line. Do not include prose or code fences
before the JSON object. Do not place your signature before the
AGENT_PLAN_STATE footer. Your response must end with, in this exact order:

<!-- AGENT_PLAN_STATE: approved -->
-- {reviewer_signature}

or:

<!-- AGENT_PLAN_STATE: blocking -->
-- {reviewer_signature}
"""


def _build_compact_plan_review_prompt(
    issue_number: int,
    round_number: int,
    plan: str,
    config: AgentLoopConfig,
    *,
    reviewer: AgentName,
    memory: AgentMemoryContext | None,
    issue_context: IssueContext | None,
    unresolved_items: Sequence[UnresolvedReviewItem],
    compact_prior: prompt_support.CompactPriorContext | None,
    compact_tail: prompt_support.CompactPlanTailContext | None,
    superseded_prepanel_review: SupersededPrepanelReview | None = None,
    inherited_matrix_binding: InheritedMatrixBinding | None = None,
    inherited_reviewed_deltas: Sequence[InheritedRowDifference] | None = None,
    inherited_check_failure: str | None = None,
    ownership_check_failure: str | None = None,
    plan_growth_notice: str | None = None,
    plan_growth_measurements: str | None = None,
    step_back_review_notice: bool = False,
    step_back_anchor: PlanStepBackAnchor | None = None,
    plan_sweep_classes: Sequence[str] | None = None,
    provenance_baseline: PlanBaseline | None = None,
) -> str:
    coder_name = agent_display_name(config.coder)
    reviewer_name = agent_display_name(reviewer)
    reviewer_signature = agent_signature(reviewer, config, role="reviewer")
    reviewer_group = prompt_support.format_agent_list(reviewers(config))
    human_requirements_block = _issue_human_requirements_block(
        issue_context,
        requirement_scope="planning requirements",
        full_omission_fallback="Fetch the issue discussion directly before approving the plan.",
        config=config,
    )
    human_requirements_guidance = prompt_support._human_requirements_review_guidance(
        issue_context.human_requirements if issue_context is not None else (),
        requirement_label="signed human issue requirements",
        require_plan_dispositions=True,
    )
    unresolved_items_guidance = _build_unresolved_plan_items_guidance() if unresolved_items else ""
    # Volatile, per-reviewer context: it must never enter the cached stable prefix.
    superseded_prepanel_block = superseded_prepanel_plan_review_context_block(
        superseded_prepanel_review
    )
    stable_prefix = _compact_plan_stable_prefix(
        config=config,
        workdir_guidance=prompt_support._coder_workdir_guidance(config, implementation=False, agent=reviewer),
        memory=memory,
        issue_context=issue_context,
        unresolved_items=unresolved_items,
        compact_prior=compact_prior,
        human_requirements_block=human_requirements_block,
        human_requirements_guidance=(
            "Signed human issue requirements are approval-critical issue constraints for this plan review.\n"
            f"{human_requirements_guidance}"
        ),
            architecture_context=prompt_support._architecture_context_block(
                config, protected_context=(human_requirements_block,)
            ),
        review_command_policy=prompt_support._review_command_policy(config, reviewer=reviewer),
        response_protocol=(
            _plan_review_schema_and_rules() + "\n" + unresolved_items_guidance
            + _plan_review_provenance_guidance(config)
            + _phased_plan_guard(config) + _plan_growth_review_guidance(config)
            + render_smallest_alternative_review_guidance()
            + render_plan_added_criteria_review_guidance()
        ),
    )
    subject_line = f"Current plan subject: {compact_tail.subject}" if compact_tail and compact_tail.subject else "Current plan subject: (unknown)"
    action = (
        compact_tail.action
        if compact_tail and compact_tail.action
        else "Review the current plan for correctness, architecture fit, missing edge cases within the issue's scope, test strategy, and ambiguity."
    )
    return f"""{stable_prefix}
{prompt_support.COMPACT_PLANNING_VOLATILE_TAIL_MARKER}

GitHub issue #{issue_number}
Planning round: {round_number}
Role: reviewer
Reviewer: {reviewer_name}
Coder: {coder_name}
{subject_line}
Action for this call: {action}

Current implementation plan from {coder_name}:

{plan}
{render_inherited_matrix_obligations(inherited_matrix_binding)}{render_inherited_coverage_delta(inherited_matrix_binding, inherited_reviewed_deltas, check_failure=inherited_check_failure)}{superseded_prepanel_block}{("Deterministic ownership check (producer correction required): " + ownership_check_failure) if ownership_check_failure else ""}
{(plan_growth_measurements + chr(10)) if plan_growth_measurements else ""}{(plan_growth_notice + chr(10)) if plan_growth_notice else ""}{render_plan_step_back_review_notice() if step_back_review_notice else ""}{_step_back_anchor_review_block(step_back_anchor)}{_plan_review_volatile_blocks(plan, config, plan_sweep_classes=plan_sweep_classes, provenance_baseline=provenance_baseline)}{_agent_unavailable_guidance(reviewer_signature)}
{_plan_review_scheduling_guidance(config, reviewer_group, compact=True)}Use approved only if there are no
blocking plan issues, no Same-plan follow-ups, and no carried-forward plan
items left active for this planning round. Do not place your signature before
the AGENT_PLAN_STATE footer. Your response must end with, in this exact order:

<!-- AGENT_PLAN_STATE: approved -->
-- {reviewer_signature}

or:

<!-- AGENT_PLAN_STATE: blocking -->
-- {reviewer_signature}
"""


def build_plan_decomposition_prompt(
    issue_number: int,
    approved_plan: str,
    config: AgentLoopConfig,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
) -> str:
    config = prompt_support._with_architecture_context(config, architecture_context)
    coder_signature = agent_signature(config.coder, config, role="coder")
    human_requirements_block = _issue_human_requirements_block(
        issue_context,
        requirement_scope="decomposition requirements",
        full_omission_fallback="Fetch the issue discussion directly before decomposing the plan.",
        config=config,
    )
    return f"""Decompose the approved implementation plan for GitHub issue #{issue_number} in {config.repo}.

Use this local checkout only to inspect context. Do not edit files, create a
branch, commit, push, or open a pull request during this decomposition stage.
{prompt_support._coder_workdir_guidance(config, implementation=False)}
{prompt_support._architecture_impact_guidance(required=True, config=config)}
{prompt_support._architecture_context_block(config, protected_context=(human_requirements_block, approved_plan))}
{prompt_support._scratch_file_guidance()}
{human_requirements_block}{_issue_context_block(issue_context)}
{prompt_support._memory_block(memory, config)}

Approved implementation plan:

{approved_plan}

Return exactly one JSON object. The orchestrator will validate it and create one
GitHub child issue for every phase. A parent checklist or table is only summary
text and cannot replace child issues.

Schema:
{{
  "schema_version": 1,
  "kind": "plan_decomposition",
  "architecture_impact": {{"status":"unchanged","rationale":"No architectural contract changed.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""}},
  "phases": [
    {{
      "title": "Short phase title",
      "scope": "What this phase implements.",
      "non_goals": "What this phase explicitly does not do.",
      "dependency_notes": "Ordering and dependency notes.",
      "rollout_risk": "low|medium|high plus a short reason.",
      "validation": "Expected validation and soak/checkpoint before the next phase.",
      "parent_context": "Self-contained excerpt of the approved parent-plan slice and constraints needed to run this child issue independently.",
      "automation": "agent-pr",
      "depends_on": []
    }}
  ]
}}

Rules:
- Use between 1 and {config.flat_child_limit} phases. If the plan seems larger,
  consolidate related steps; do not exceed the cap.
- Preserve dependency ordering. `depends_on` must reference earlier phase titles.
- Every child issue must be self-contained enough for `agent-loop issue <N>` to
  run without rediscovering the full parent thread.
- Classify automation as exactly one of: `agent-pr`, `human-action`, or
  `manual-close`.
- Most implementation phases should be `agent-pr`: each one should be automatable
  through a child issue and later PR.
- Use `human-action` or `manual-close` only when a human must perform extra work,
  add a remark/update, and close that child issue manually.
- Include explicit scope boundaries, risk, validation/soak requirements, parent
  constraints/invariants, and non-goals for every phase.

Do not wrap the JSON in markdown fences. Signatures and AGENT markers are not
needed for this response.
-- {coder_signature}
"""


def _build_semantic_plan_revision_prompt(
    issue_number: int,
    round_number: int,
    previous_plan: str,
    review: str,
    config: AgentLoopConfig,
    *,
    memory: AgentMemoryContext | None,
    issue_context: IssueContext | None,
    unresolved_items: Sequence[UnresolvedReviewItem],
    base_round_number: int,
    base_state_identity: str,
    plan_validation_diagnostic: object | None,
    inherited_matrix_binding: InheritedMatrixBinding | None = None,
    plan_growth_notice: str | None = None,
    step_back_context: PlanStepBackContext | None = None,
    step_back_anchor: PlanStepBackAnchor | None = None,
    generalization_guidance: bool = False,
    finding_history: FindingHistoryView | None = None,
) -> str:
    """Prompt for the revision-only semantic contract.

    The prior canonical plan is authenticated context, not a response target.
    The model returns only decisions; assembly supplies the generation-1 wire
    object and all derived metadata.
    """
    coder_signature = agent_signature(config.coder, config, role="coder")
    unresolved_items_block = _format_unresolved_plan_items(unresolved_items)
    human_requirements_context = _issue_human_requirements_prompt_context(
        issue_context,
        requirement_scope="planning requirements",
        full_omission_fallback="Fetch the issue discussion directly before revising the plan.",
        config=config,
    )
    return f"""Revise the implementation plan for GitHub issue #{issue_number} in {config.repo}.

This is an eligible unapproved planning revision. Return the semantic patch
contract `plan_revision_patch` v1 only. Do not echo the prior canonical plan,
unchanged matrix rows, execution metadata, architecture metadata, closing
declarations, or audit records. Deterministic code will hydrate the
authenticated base and assemble the complete generation-1 plan.

{prompt_support._coder_workdir_guidance(config, implementation=False)}
{prompt_support._scratch_file_guidance()}
{human_requirements_context.block}
{_issue_context_block(issue_context)}{declared_out_of_scope_block(issue_context)}
{prompt_support._memory_block(memory, config, include_runtime=True)}
{format_plan_validation_diagnostic_context(plan_validation_diagnostic)}{render_inherited_matrix_obligations(inherited_matrix_binding)}

Authenticated base binding:
- base_round_number: {base_round_number}
- base_state_identity: {base_state_identity}

Current canonical plan (read-only context):

{previous_plan}

{_proactive_generalization_block(_HISTORY_PHASE_PLAN, generalization_guidance, finding_history)}{_step_back_planner_block(step_back_context)}{_step_back_anchor_planner_block(step_back_anchor)}Blocking plan review payload:

{review}

{unresolved_items_block}

Use this exact response shape. `summary` describes this response and does not
change canonical plan state. Include every prior plan item disposition exactly
once. Use complete replacement values for whole-field `replace` operations and
complete rows for matrix operations. Never write derived fields such as
schema versions, identities, ordering, sidecars, or audits.

Each `prior_plan_item_dispositions` entry must use exactly these keys:
`item_id`, `disposition`, and optional `note`. Valid `disposition` values are
`resolved`, `blocking`, `same-plan`, and `future`. Use `note` for explanatory
text; do not use `rationale` or omit `disposition`.

{{
  "schema_version": 1,
  "kind": "plan_revision_patch",
  "semantic_patch_contract_version": 1,
  "state": "blocking",
  "summary": "Changed the plan decisions required by the blocking review.",
  "prior_plan_item_dispositions": [
    {{"item_id": "item-1", "disposition": "resolved", "note": "The revised plan addresses the original finding."}}
  ],
  "base_round_number": {base_round_number},
  "base_state_identity": "{base_state_identity}",
  "operations": [
    {{"op": "replace", "field": "plan_steps", "value": ["Complete step"]}}
  ]
}}
<!-- AGENT_PLAN_STATE: blocking -->
-- {coder_signature}

Whole-field `replace` accepts only these fields: `summary`, `plan_steps`,
`architecture_impact`, `additional_closing_issue_ids`,
`human_requirement_dispositions`, `execution_recommendation`,
`external_dependencies`, `deferred_work`, `plan_actions`, `deferred_stages`,
`one_shot_growth_justification` (value null removes it).
Never `replace` `risk_test_matrix` and never re-emit the whole matrix; revise it
with these per-row operations (each object uses exactly the keys shown, and
every `row`/`target_row`/`target_rows` entry is a complete matrix row):
- `{{"op": "matrix_add", "row": {{...}}, "final_position": 0, "rationale": "..."}}`
  adds a new row at a zero-based position in the revised matrix.
- `{{"op": "matrix_edit", "row_id": "existing-row", "row": {{...}}, "rationale": "..."}}`
  replaces one existing row, for example to correct its `expected_outcome`.
- `{{"op": "matrix_retire", "row_id": "existing-row", "rationale": "..."}}`
  removes one existing row.
- `{{"op": "matrix_split", "source_row_id": "existing-row", "target_rows": [{{...}}, {{...}}], "rationale": "..."}}`
  replaces one row with two or more rows.
- `{{"op": "matrix_merge", "source_row_ids": ["row-a", "row-b"], "target_row": {{...}}, "rationale": "..."}}`
  consolidates two or more rows into one.
- `{{"op": "matrix_metadata_replace", "value": {{"applicability": "applicable", "important_exclusions": ["..."]}}, "audit_operation": "change", "rationale": "..."}}`
  replaces matrix-level metadata; `audit_operation` is `change`, `split`, or
  `merge`, and `value` may add `not_applicable_rationale`.
No other operation names exist.

{HUMAN_MATRIX_OWNERSHIP_GUIDANCE}
{_plan_growth_planner_guidance(config, plan_growth_notice, semantic_patch=True)}{render_smallest_alternative_guidance()}{render_plan_added_criteria_guidance()}
Operations are applied atomically and simultaneously. Every listed operation
must be a real change; a payload-identical operation is rejected. The one
allowed zero-change form is a hold: `"operations": []` with a disposition and
`note` for every carried item. Use a hold only when you dispute or cannot
address the blocking items and the plan should stay unchanged; repeated holds
over unchanged plan content while reviewers keep the same blocking items end
the run with a no-progress stop that asks for a human decision. The binding
must match the authenticated values above exactly. Repair may fix only
response-envelope presentation; it cannot invent or rewrite semantic
operations.
"""


@_with_execution_mode_fact
def build_plan_revision_prompt(
    issue_number: int,
    round_number: int,
    previous_plan: str,
    review: str,
    config: AgentLoopConfig,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    unresolved_items: Sequence[UnresolvedReviewItem] = (),
    compact_context: bool = False,
    compact_prior: prompt_support.CompactPriorContext | None = None,
    compact_tail: prompt_support.CompactPlanTailContext | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
    require_risk_test_matrix_contract: bool = True,
    plan_validation_diagnostic: object | None = None,
    response_form: str | None = None,
    base_round_number: int | None = None,
    base_state_identity: str | None = None,
    inherited_matrix_binding: InheritedMatrixBinding | None = None,
    plan_growth_notice: str | None = None,
    step_back_context: PlanStepBackContext | None = None,
    step_back_anchor: PlanStepBackAnchor | None = None,
    generalization_guidance: bool = False,
    finding_history: FindingHistoryView | None = None,
) -> str:
    config = prompt_support._with_architecture_context(config, architecture_context)
    if response_form == "semantic-patch-v1":
        if base_round_number is None or base_state_identity is None:
            raise ValueError("semantic-patch-v1 prompts require an authenticated base binding")
        return _build_semantic_plan_revision_prompt(
            issue_number,
            round_number,
            previous_plan,
            review,
            config,
            memory=memory,
            issue_context=issue_context,
            unresolved_items=unresolved_items,
            base_round_number=base_round_number,
            base_state_identity=base_state_identity,
            plan_validation_diagnostic=plan_validation_diagnostic,
            inherited_matrix_binding=inherited_matrix_binding,
            plan_growth_notice=plan_growth_notice,
            step_back_context=step_back_context,
            step_back_anchor=step_back_anchor,
            generalization_guidance=generalization_guidance,
            finding_history=finding_history,
        )
    if compact_context:
        return _build_compact_plan_revision_prompt(
            issue_number,
            round_number,
            previous_plan,
            review,
            config,
            memory=memory,
            issue_context=issue_context,
            unresolved_items=unresolved_items,
            compact_prior=compact_prior,
            compact_tail=compact_tail,
            require_risk_test_matrix_contract=require_risk_test_matrix_contract,
            plan_validation_diagnostic=plan_validation_diagnostic,
            inherited_matrix_binding=inherited_matrix_binding,
            plan_growth_notice=plan_growth_notice,
            step_back_context=step_back_context,
            step_back_anchor=step_back_anchor,
            generalization_guidance=generalization_guidance,
            finding_history=finding_history,
        )
    reviewer_name = prompt_support.format_agent_list(reviewers(config))
    coder_signature = agent_signature(config.coder, config, role="coder")
    unresolved_items_block = _format_unresolved_plan_items(unresolved_items)
    human_requirements_context = _issue_human_requirements_prompt_context(
        issue_context,
        requirement_scope="planning requirements",
        full_omission_fallback="Fetch the issue discussion directly before revising the plan.",
        config=config,
    )
    return f"""{reviewer_name} reviewed the implementation plan for GitHub issue #{issue_number} in {config.repo} and found blocking issues.

Revise the plan in this local checkout without editing code. Do not create a
branch, commit, push, or open a pull request during this planning stage.
{prompt_support._coder_workdir_guidance(config, implementation=False)}
{prompt_support._architecture_impact_guidance(required=True, config=config)}
{prompt_support._scratch_file_guidance()}
{human_requirements_context.block}{prompt_support._coder_human_requirements_guidance(
    human_requirements_context,
    response_kind="plan_revision",
    requirement_label="planning requirements",
    include_disposition_json=True,
    surfaced_requirement_instruction=(
        "Each bullet must explain how the revised plan covers that item or what remains risky or blocked."
    ),
)}
{format_plan_validation_diagnostic_context(plan_validation_diagnostic)}{render_inherited_matrix_obligations(inherited_matrix_binding)}
{prompt_support._architecture_context_block(config, protected_context=(human_requirements_context.block, previous_plan))}
{_issue_context_block(issue_context)}{declared_out_of_scope_block(issue_context)}
{unresolved_items_block}{prompt_support._memory_block(memory, config, include_runtime=True)}

Previous plan:

{previous_plan}

{_proactive_generalization_block(_HISTORY_PHASE_PLAN, generalization_guidance, finding_history)}{_step_back_planner_block(step_back_context)}{_step_back_anchor_planner_block(step_back_anchor)}{reviewer_name} plan review:

{review}

{_agent_unavailable_guidance(coder_signature)}
Revise the plan item by item instead of replying only with free-form prose. If
prior unresolved plan items are listed above, include this exact section in
your response and address each item ID exactly once:

### Prior plan review item dispositions
- [item-id] resolved: brief explanation of how the revised plan addresses it
- [item-id] still blocking: brief explanation if you cannot resolve it yet
- [item-id] same-plan: brief explanation of the remaining current-plan refinement
- [item-id] future: brief explanation only if a reviewer explicitly asked to move it to future work

Then provide the revised implementation plan with concrete file areas, edge
cases, and tests. Use `same-plan`, never `same-pr`, when describing plan-only
current-round refinements.

Use this mandatory structured JSON response format:

{_execution_strategy_contract_guidance(
    include_risk_test_matrix_contract=require_risk_test_matrix_contract
)}

{_plan_growth_planner_guidance(config, plan_growth_notice)}{render_smallest_alternative_guidance()}{render_plan_added_criteria_guidance()}
{{
  "schema_version": 1,
  "kind": "plan_revision",
  "state": "blocking",
  "summary": "Updated the plan to cover parser hard-fail behavior and resume state reconstruction.",
  "prior_plan_item_dispositions": [
    {{"item_id": "item-3", "disposition": "resolved", "note": "Added the carry-forward metadata step."}}
  ],
  "plan_steps": [
    "Update `src/coding_review_agent_loop/protocol.py` to hard-fail invalid structured plan payloads after JSON-prefix detection.",
    "Normalize structured plan rendering and metadata-backed resume behavior in `src/coding_review_agent_loop/orchestrator.py`.",
    "Extend prompts and targeted tests for structured planning flows."
  ],
  "execution_strategy_contract_version": 1,
  "execution_recommendation": {{
    "strategy": "one-shot",
    "rationale": "The coupled deliverables must ship together.",
    "staging_feasibility": "inseparable",
    "scope_items": [{{"scope_item_id": "scope-1", "requirement": "Deliver the request.", "acceptance_criteria": ["The request is complete."]}}],
    "coupling_constraints": [],
    "one_shot_delivery": {{"deliverables": ["Complete implementation"], "acceptance_criteria": ["The implementation passes its focused tests."], "covered_scope_item_ids": ["scope-1"]}},
    "child_stages": [],
    "retained_parent_work": {{"status": "none", "deliverables": [], "acceptance_criteria": [], "covered_scope_item_ids": []}},
    "final_integration_work": {{"status": "none", "deliverables": [], "acceptance_criteria": [], "covered_scope_item_ids": []}},
    "caveats": []
  }},
  "additional_closing_issue_ids": [],
  "architecture_impact": {{"status":"unchanged","rationale":"No architectural contract changed.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""}}
}}
<!-- AGENT_PLAN_STATE: blocking -->
-- {coder_signature}

The orchestrator will normalize structured plan revisions into canonical
markdown for stored plan state, reviewer prompts, subject hashing, and resume.
Preserve `additional_closing_issue_ids` when revising the plan. It covers only
additional issues completed by this single implementation PR; do not infer it
from issue mentions or PR prose, and do not add a staged parent, unselected
stage, deferred work, or plan action. Omit it only when no declaration exists;
use `[]` for an intentional explicit empty declaration.
Your response must start with exactly one top-level JSON object, with no prose
or code fences before it. If signed human requirements are present, put
`<!-- HUMAN_REQUIREMENTS_ADDRESSED -->` and a `### Human requirements` section
after the JSON object and before the `AGENT_PLAN_STATE` footer. Otherwise, put
the `AGENT_PLAN_STATE` footer immediately after the JSON. Make the footer state
match the JSON state, and include only your standalone signature after the
footer.

This is planning round {round_number}. Use blocking to hand the revised plan back to
{reviewer_name}. Do not place your signature before the AGENT_PLAN_STATE footer. Your
response must end with, in this exact order:

<!-- AGENT_PLAN_STATE: blocking -->
-- {coder_signature}
"""


def _build_compact_plan_revision_prompt(
    issue_number: int,
    round_number: int,
    previous_plan: str,
    review: str,
    config: AgentLoopConfig,
    *,
    memory: AgentMemoryContext | None,
    issue_context: IssueContext | None,
    unresolved_items: Sequence[UnresolvedReviewItem],
    compact_prior: prompt_support.CompactPriorContext | None,
    compact_tail: prompt_support.CompactPlanTailContext | None,
    require_risk_test_matrix_contract: bool,
    plan_validation_diagnostic: object | None,
    inherited_matrix_binding: InheritedMatrixBinding | None = None,
    plan_growth_notice: str | None = None,
    step_back_context: PlanStepBackContext | None = None,
    step_back_anchor: PlanStepBackAnchor | None = None,
    generalization_guidance: bool = False,
    finding_history: FindingHistoryView | None = None,
) -> str:
    reviewer_name = prompt_support.format_agent_list(reviewers(config))
    coder_signature = agent_signature(config.coder, config, role="coder")
    human_requirements_context = _issue_human_requirements_prompt_context(
        issue_context,
        requirement_scope="planning requirements",
        full_omission_fallback="Fetch the issue discussion directly before revising the plan.",
        config=config,
    )
    stable_prefix = _compact_plan_stable_prefix(
        config=config,
        workdir_guidance=prompt_support._coder_workdir_guidance(config, implementation=False),
        memory=memory,
        issue_context=issue_context,
        unresolved_items=unresolved_items,
        compact_prior=compact_prior,
        human_requirements_block=human_requirements_context.block,
        human_requirements_guidance=prompt_support._coder_human_requirements_guidance(
            human_requirements_context,
            response_kind="plan_revision",
            requirement_label="planning requirements",
            include_disposition_json=True,
            surfaced_requirement_instruction=(
                "Each bullet must explain how the revised plan covers that item or what remains risky or blocked."
            ),
        ),
        architecture_context=prompt_support._architecture_context_block(
            config, protected_context=(human_requirements_context.block, previous_plan)
        ),
        response_protocol=_plan_revision_schema_and_rules(
            include_risk_test_matrix_contract=require_risk_test_matrix_contract
        ) + "\n" + _plan_growth_planner_guidance(config)
        + render_smallest_alternative_guidance()
        + render_plan_added_criteria_guidance()
        + (
            "\n" + render_generalization_guidance(_HISTORY_PHASE_PLAN)
            if generalization_guidance
            else ""
        ),
    )
    subject_line = f"Current plan subject: {compact_tail.subject}" if compact_tail and compact_tail.subject else "Current plan subject: (unknown)"
    action = (
        compact_tail.action
        if compact_tail and compact_tail.action
        else "Revise the implementation plan to address the blocking plan review."
    )
    return f"""{stable_prefix}
{prompt_support.COMPACT_PLANNING_VOLATILE_TAIL_MARKER}

GitHub issue #{issue_number}
Planning round: {round_number}
Role: coder
Coder: {agent_display_name(config.coder)}
Reviewers: {reviewer_name}
{subject_line}
Action for this call: {action}

{format_plan_validation_diagnostic_context(plan_validation_diagnostic)}{render_inherited_matrix_obligations(inherited_matrix_binding)}
{_plan_growth_planner_guidance(config, plan_growth_notice) if plan_growth_notice else ""}
Previous implementation plan:

{previous_plan}

{render_finding_history_block(finding_history) + chr(10) if finding_history is not None else ""}{_step_back_planner_block(step_back_context)}{_step_back_anchor_planner_block(step_back_anchor)}Blocking plan review payload:

{review}

Use blocking to hand the revised plan back to {reviewer_name}. Do not place
your signature before the AGENT_PLAN_STATE footer. Your response must end with,
in this exact order:

<!-- AGENT_PLAN_STATE: blocking -->
-- {coder_signature}
"""


def build_issue_implementation_prompt(
    issue_number: int,
    approved_plan: str,
    config: AgentLoopConfig,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    salvage_summary: str | None = None,
    staged_parent_issue: int | None = None,
    managed_ci_creation_intent: ManagedCiCreationIntent | None = None,
    approved_plan_context: ApprovedPlanContext | None = None,
    parent_issue_context: IssueContext | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
) -> str:
    from .round_state import make_approved_plan_context

    config = prompt_support._with_architecture_context(config, architecture_context)
    reviewer_name = prompt_support.format_agent_list(reviewers(config))
    coder_signature = agent_signature(config.coder, config, role="coder")
    plan_context = approved_plan_context or make_approved_plan_context(approved_plan)
    human_requirements_context = _issue_human_requirements_prompt_context(
        issue_context,
        requirement_scope="implementation requirements",
        full_omission_fallback="Fetch the issue discussion directly before implementing.",
        config=config,
    )
    pr_reference_guidance = (
        _staged_issue_pr_reference_guidance(
            issue_number,
            staged_parent_issue=staged_parent_issue,
            expected_closing_issue_ids=config.expected_closing_issue_ids,
        )
        if staged_parent_issue is not None
        else _issue_pr_reference_guidance(
            issue_number,
            expected_closing_issue_ids=config.expected_closing_issue_ids,
            keep_issue_open=config.keep_open_issue_number == issue_number,
        )
    )
    provenance_guidance = prompt_support._issue_pr_provenance_guidance(
        IssuePrProvenanceScope(
            repository=config.repo,
            issue_number=issue_number,
            flow="approved",
            approved_plan_hash=plan_context.plan_hash or approved_plan_hash(approved_plan),
        ),
        keep_issue_open=config.keep_open_issue_number == issue_number,
    )
    managed_creation_guidance = _managed_ci_creation_guidance(
        managed_ci_creation_intent, base=config.base
    )
    phase_slice = ""
    if plan_context.canonical_text and plan_context.canonical_text.strip() != approved_plan.strip():
        phase_slice = (
            "\nImplementation slice selected from the approved plan:\n\n"
            + approved_plan
            + "\n"
        )
    return f"""Implement the approved plan for GitHub issue #{issue_number} in {config.repo}.

Use this local checkout as your workspace. Create a branch, implement the
approved plan, run relevant tests, commit, push, and open a pull request against
{config.base}.
{prompt_support._coder_workdir_guidance(config)}
{prompt_support._scratch_file_guidance()}
{prompt_support._coder_test_reporting_guidance(structured=True)}{prompt_support._coder_local_test_scope_guidance(config, structured=True)}{prompt_support._coder_ci_wait_guidance()}{prompt_support._coder_managed_ci_dispatch_guidance(getattr(config, "coder_ci_dispatch_guard", False))}{prompt_support._coder_documentation_guidance()}{prompt_support._coder_github_body_file_guidance()}
{pr_reference_guidance}
{provenance_guidance}
{managed_creation_guidance}
{prompt_support._architecture_context_block(config, protected_context=(human_requirements_context.block, format_approved_plan_context(plan_context, max_chars=None)))}
{prompt_support._architecture_impact_guidance(required=True, config=config)}
{human_requirements_context.block}{_structured_issue_implementation_guidance(
    human_requirements_context=human_requirements_context,
    coder_signature=coder_signature,
    include_coverage_map=coverage_map_applies(plan_context),
)}
{_labeled_issue_context_block(parent_issue_context, label="Authoritative parent issue context")}
{_labeled_issue_context_block(issue_context, label="Target child/primary issue context")}
{prompt_support._memory_block(memory, config, include_runtime=True)}
{_salvage_summary_block(salvage_summary)}

{format_approved_plan_context(plan_context, max_chars=None)}
{phase_slice}

{_issue_implementation_terminal_marker_guidance(reviewer_name=reviewer_name, coder_signature=coder_signature)}"""


def build_completion_recovery_prompt(
    config: AgentLoopConfig,
    *,
    issue_context: IssueContext | None = None,
    approved_plan_context: ApprovedPlanContext | None = None,
    parent_issue_context: IssueContext | None = None,
    human_requirements: Sequence[HumanReviewRequirement] | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
) -> str:
    """One bounded same-session continuation for a stalled implementation turn (#588).

    Sent via ``claude --resume <session>`` when a prior implementation turn
    ended with no valid terminal marker and language suggesting it deferred to
    background work still pending. This is the only continuation the agent
    gets: the orchestrator will not send another one, regardless of what this
    turn's own text says about retrying.
    """
    reviewer_name = prompt_support.format_agent_list(reviewers(config))
    coder_signature = agent_signature(config.coder, config, role="coder")
    config = prompt_support._with_architecture_context(config, architecture_context)
    if human_requirements is None:
        human_requirements_context = _issue_human_requirements_prompt_context(
            issue_context,
            requirement_scope="implementation requirements",
            full_omission_fallback="Fetch the issue discussion directly before implementing.",
            config=config,
        )
    else:
        human_requirements_context = prompt_support.render_coder_human_requirements_prompt_context(
            human_requirements,
            max_chars=(None if architecture_material(config.architecture_context) else 12_000),
            requirement_scope="implementation requirements",
            full_omission_fallback="Fetch the issue discussion directly before implementing.",
        )
    implementation_contract = _structured_issue_implementation_guidance(
        human_requirements_context=human_requirements_context,
        coder_signature=coder_signature,
        include_coverage_map=coverage_map_applies(approved_plan_context),
    )
    return f"""Your previous turn on this same implementation ended without a valid
terminal response, and its text suggested required work (tests, a build,
subagents, Agent/Task tool work, or similar) was left running in the background
instead of being finished before the turn ended. This is a one-time, bounded continuation of that same session;
the orchestrator will not send another one after this turn.
{prompt_support._coder_workdir_guidance(config)}
{prompt_support._scratch_file_guidance()}

Inspect the existing checkout now (`git status`, `git diff`, `git log`) to see
what you already did. Do not restart the implementation from scratch. Finish
only foreground work from here: do not poll or wait on that old background job
— no PID watching, no `ps`/`kill -0`/`wait` loop, and no tailing its log or
task-output file. If you know its process ID, terminate it once (a single
`kill <pid>`, not a loop) and then re-run the command you actually need in the
foreground under the bounded timeout below, waiting for it to finish; launch
nothing new in the background. If a subagent or task group did not finish,
inspect the checkout and complete that group's work yourself in the
foreground. Then commit, push, and open the pull request if
that is not already done, or continue exactly where you left off.
{_keep_issue_open_coder_reminder(config)}{prompt_support._coder_test_reporting_guidance(structured=True)}{prompt_support._coder_local_test_scope_guidance(config, structured=True)}{prompt_support._coder_ci_wait_guidance()}{prompt_support._coder_managed_ci_dispatch_guidance(getattr(config, "coder_ci_dispatch_guard", False))}{prompt_support._coder_documentation_guidance()}{prompt_support._coder_github_body_file_guidance()}
{human_requirements_context.block}
{prompt_support._architecture_context_block(config, protected_context=(human_requirements_context.block, format_approved_plan_context(approved_plan_context, max_chars=None)))}
{_labeled_issue_context_block(parent_issue_context, label="Authoritative parent issue context")}
{_labeled_issue_context_block(issue_context, label="Target child/primary issue context")}
{format_approved_plan_context(approved_plan_context, max_chars=None)}
{implementation_contract}
{_issue_implementation_terminal_marker_guidance(reviewer_name=reviewer_name, coder_signature=coder_signature)}"""


def build_task_prompt(
    task_text: str,
    config: AgentLoopConfig,
    memory: AgentMemoryContext | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
) -> str:
    config = prompt_support._with_architecture_context(config, architecture_context)
    reviewer_name = prompt_support.format_agent_list(reviewers(config))
    coder_signature = agent_signature(config.coder, config, role="coder")
    return f"""You have been given a free-form task to implement in {config.repo}.

Task:
{task_text}
{prompt_support._architecture_impact_guidance(required=True, config=config)}
{prompt_support._architecture_context_block(config, protected_context=(task_text,))}
{prompt_support._memory_block(memory, config, include_runtime=True)}

Use this local checkout as your workspace. Decide between two paths:
{prompt_support._coder_workdir_guidance(config)}

(a) If the task is clear enough to implement, create a branch, implement the
    change, run relevant tests, commit, push, and open a pull request against
    {config.base}. Do not wait for {reviewer_name}; this local orchestrator
    will run {reviewer_name} after you create the PR.
    Finish with exactly one structured `task_result` response. The response
    must start with the JSON object, contain no prose between the object and
    its footer, and end with the footer plus your standalone signature:
    `{{"schema_version":1,"kind":"task_result","state":"blocking",`
    `"outcome":"opened_pr","summary":"...","pr_number":123,`
    `"architecture_impact":{{"status":"unchanged","rationale":"No architectural contract changed.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""}}}}`
    followed immediately by `<!-- AGENT_STATE: blocking -->` and `-- <signature>`.
    Use `outcome` `blocking` with no `pr_number`, or `clarification` with a
    non-empty `clarification` array, when those outcomes apply. Do not add an
    `AGENT_PR` or `AGENT_CLARIFY` marker to a structured result; `pr_number` is
    its sole PR value and `clarification` is its sole question value. Include
    the complete `architecture_impact` object in every fresh result.
{prompt_support._scratch_file_guidance()}
{prompt_support._coder_test_reporting_guidance(structured=False)}{prompt_support._coder_local_test_scope_guidance(config, structured=False)}{prompt_support._coder_ci_wait_guidance()}{prompt_support._coder_managed_ci_dispatch_guidance(getattr(config, "coder_ci_dispatch_guard", False))}{prompt_support._coder_documentation_guidance()}{prompt_support._coder_github_body_file_guidance()}

(b) If the task is genuinely ambiguous or missing information that would change
    the implementation, do NOT write code. Instead, ask focused clarifying
    questions.

{_agent_unavailable_guidance(coder_signature)}
Prefer (a) when reasonable assumptions can be documented in the PR description;
choose (b) only for material ambiguity. If you cannot safely proceed and
cannot create a PR — for example after a bounded local test run exceeded its
timeout — use this exact structured no-PR blocking envelope. Put the
explanation in `summary`; do not add prose between the JSON and footer, and do
not emit `AGENT_PR` or `AGENT_CLARIFY`:

`{{"schema_version":1,"kind":"task_result","state":"blocking",`
`"outcome":"blocking","summary":"Blocked by <exact command and timeout>",`
`"architecture_impact":{{"status":"unchanged","rationale":"No architectural contract changed.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""}}}}`
followed immediately by the AGENT_STATE footer and standalone signature,
without an `AGENT_PR` marker. Do not invent a placeholder like `AGENT_PR: 0`.
Do not place your signature before
the AGENT_STATE marker. Your response must end with, in this exact order:

<!-- AGENT_STATE: blocking -->
-- {coder_signature}

For a no-PR blocking result:
<!-- AGENT_STATE: blocking -->
-- {coder_signature}

For clarification, use the same JSON envelope with `outcome: "clarification"`
and a non-empty `clarification` array, followed by:
<!-- AGENT_STATE: blocking -->
-- {coder_signature}
"""


def build_task_clarification_prompt(
    task_text: str,
    history: Sequence[tuple[str, str]],
    config: AgentLoopConfig,
    memory: AgentMemoryContext | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
) -> str:
    config = prompt_support._with_architecture_context(config, architecture_context)
    coder_signature = agent_signature(config.coder, config, role="coder")
    qa_blocks = "\n\n".join(
        f"Round {idx + 1} questions from you:\n{questions}\n\n"
        f"Round {idx + 1} answers from the user:\n{answers}"
        for idx, (questions, answers) in enumerate(history)
    )
    return f"""Continuing the previous free-form task in {config.repo}.

Original task:
{task_text}
{prompt_support._architecture_impact_guidance(required=True, config=config)}
{prompt_support._architecture_context_block(config, protected_context=(task_text,))}
{prompt_support._memory_block(memory, config, include_runtime=True)}

Clarification so far:

{qa_blocks}

Now proceed. Strongly prefer to implement the task and open a PR. Only ask
again if a critical detail is still missing.
If implementing or asking another clarification, use exactly one of these
structured `task_result` JSON envelopes. Begin with the JSON object, add no
prose before its footer, and include the complete `architecture_impact` object
in every fresh result:

Opened PR:
{{"schema_version":1,"kind":"task_result","state":"blocking","outcome":"opened_pr","summary":"Implemented the task.","pr_number":123,"architecture_impact":{{"status":"unchanged","rationale":"No architectural contract changed.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""}}}}

No PR blocking:
{{"schema_version":1,"kind":"task_result","state":"blocking","outcome":"blocking","summary":"The task is blocked.","architecture_impact":{{"status":"unchanged","rationale":"No architectural contract changed.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""}}}}

Clarification:
{{"schema_version":1,"kind":"task_result","state":"blocking","outcome":"clarification","summary":"One detail is required.","clarification":["Which API should change?"],"architecture_impact":{{"status":"unchanged","rationale":"No contract is changed before clarification.","affected_components":[],"dependencies":[],"execution_data_flows":[],"persistence":[],"public_contracts":[],"security_boundaries":[],"canonical_document_action":"no-change","canonical_document_path":null,"canonical_document_rationale":""}}}}

Follow each envelope immediately with `<!-- AGENT_STATE: blocking -->` and
`-- <signature>`. Do not add an `AGENT_PR` or `AGENT_CLARIFY` marker to a
structured result; `pr_number` and `clarification` are the sole outcome data.
{prompt_support._scratch_file_guidance()}
{prompt_support._coder_test_reporting_guidance(structured=False)}{prompt_support._coder_local_test_scope_guidance(config, structured=False)}{prompt_support._coder_ci_wait_guidance()}{prompt_support._coder_managed_ci_dispatch_guidance(getattr(config, "coder_ci_dispatch_guard", False))}{prompt_support._coder_documentation_guidance()}{prompt_support._coder_github_body_file_guidance()}

{_agent_unavailable_guidance(coder_signature)}
If you cannot safely proceed and cannot create a PR, use the structured no-PR
blocking envelope above and put the exact command and timeout in its `summary`.
Do not add prose between that JSON object and its footer, and do not emit an
`AGENT_PR` or `AGENT_CLARIFY` marker. Do not place your signature before the
AGENT_STATE marker. Your response must end with, in this exact order:

For implementation or clarification:
<!-- AGENT_STATE: blocking -->
-- {coder_signature}

For a no-PR blocking result:
<!-- AGENT_STATE: blocking -->
-- {coder_signature}

For another clarification round:
<!-- AGENT_STATE: blocking -->
-- {coder_signature}
"""


def _compact_pr_review_issue_context_block(
    issue_context: IssueContext | None,
    pr_body: str | None,
) -> str:
    lines = ["Original PR context"]
    if pr_body:
        lines.extend(
            ["", "PR body:", neutralize_untrusted_github_text(pr_body, fallback="(none)")]
        )
    if issue_context is not None:
        title = neutralize_untrusted_github_text(issue_context.title, fallback="(unknown)")
        body = neutralize_untrusted_github_text(issue_context.body, fallback="(none)")
        lines.extend(
            [
                "",
                f"Linked GitHub issue #{issue_context.number}",
                "",
                "Issue title:",
                title,
                "",
                "Issue body:",
                body,
            ]
        )
    lines.extend(
        [
            "",
            "Raw prior PR-review comments are omitted in compact PR review context. "
            "Open reviewer findings appear in the active unresolved ledger; findings "
            "that left it are summarized in the bounded compact prior ledger below, "
            "where older entries may be reduced to headers or folded into an "
            "omission notice.",
            "",
        ]
    )
    return "\n".join(lines)


def _canonical_pr_review_ledger_rules() -> str:
    return """Canonical compact PR review ledger rules

- Treat active prior unresolved review items as approval-critical until explicitly dispositioned.
- Treat compact prior ledger entries as the history for prior blocking and same-PR concerns that left the active ledger. The ledger is size-bounded and lossy: the newest entries are verbatim, older entries may be reduced to their header line marked "(details compacted)", and the oldest may be folded into a single "[compacted] N earlier prior item summaries omitted" notice. Those items were already dispositioned; do not reopen them merely because their details are compacted or omitted.
- Do not reinterpret or reorder compact ledger entries; new resolved or future-follow-up summaries are appended after later review rounds.
- Future follow-ups are relevant in compact mode only when elevated, referenced, or preserved in the compact prior ledger.
"""


def _compact_pr_review_stable_prefix(
    *,
    config: AgentLoopConfig,
    reviewer: AgentName | None = None,
    workdir_guidance: str,
    memory: AgentMemoryContext | None,
    pr_metadata: PullRequestMetadata,
    issue_context: IssueContext | None,
    human_requirements: Sequence[HumanReviewRequirement] | None,
    unresolved_items: Sequence[UnresolvedReviewItem],
    compact_prior: prompt_support.CompactPriorContext | None,
    unresolved_items_guidance: str,
    followup_guidance: str,
    human_requirements_guidance: str,
    approved_plan_context: ApprovedPlanContext | None,
    approved_plan_max_chars: int | None,
    parent_issue_context: IssueContext | None,
    architecture_context: str = "",
    managed_human_block: str | None = None,
    managed_plan_block: str | None = None,
    released_disputes: Mapping[str, Sequence[str]] | None = None,
) -> str:
    reviewer_group = prompt_support.format_agent_list(reviewers(config))
    coder_name = agent_display_name(config.coder)
    response_schema = f"""Use this mandatory structured PR review format. Start your response with
exactly one top-level JSON object and no prose or code fences before it:

{{
  "schema_version": 1,
  "kind": "pr_review",
  "state": "blocking",
  "summary": "short reviewer summary",
  "blocking_items": ["render-only blocking bullet", "..."],
  "same_pr_followups": ["same-PR fix still required", "..."],
  "future_followups": ["future work after approval", "..."],
  "exact_head_evidence_requests": [],
  "architecture_impact": {{"status": "unchanged", "rationale": "No architectural contract changed.", "affected_components": [], "dependencies": [], "execution_data_flows": [], "persistence": [], "public_contracts": [], "security_boundaries": [], "canonical_document_action": "no-change", "canonical_document_path": null, "canonical_document_rationale": ""}},
  "prior_item_dispositions": [
    {{"item_id": "item-1", "disposition": "resolved"}},
    {{"item_id": "item-2", "disposition": "future", "note": "brief reason"}}
  ]
}}

`state` is either `approved` or `blocking`.
`blocking_items`, `same_pr_followups`, and `future_followups` have distinct
roles. `blocking_items` are merge-blocking defects, missing requirements,
regressions, security issues, or consistency gaps. `same_pr_followups` are
small, localized cleanup in touched files or directly adjacent code that should
be handled before merge, but is not itself a major correctness blocker.
`future_followups` are independent later work that remains valid after this PR
is merge-ready.
{_future_followup_scope_guidance('pr')}Keep `blocking_items` and `same_pr_followups` mutually
exclusive: a single current-PR concern belongs in exactly one of those lists.
Before approving, self-check every `future_followups` entry: if it is trivial
or local to the current PR, reclassify it as `same_pr_followups` and return
`blocking`, or omit it if it is only a nit.

For scheduler-enabled PR policies, a finding may be an object instead
of a string: `{{"text": "...", "fix_scope": ["src/exact_file.py"]}}`. The
optional `fix_scope` must contain only exact normalized repository-relative
POSIX paths. Never use globs, directories, absolute paths, or traversal.

{PR_REVIEW_SUB_ITEM_GUIDANCE}

{PR_REVIEW_POST_MERGE_GUIDANCE}{pr_review_evidence_request_guidance(config)}{_pr_review_evidence_row_tag_guidance(approved_plan_context)}

After the JSON object, include only:
1. optional `<!-- HUMAN_REQUIREMENTS_RESOLVED -->`
2. required `<!-- AGENT_STATE: approved -->` or `<!-- AGENT_STATE: blocking -->`
3. your standalone signature line (shown in volatile tail)

Do not include any extra prose, headings, bullets, or fenced blocks before or
after that structured response. The footer AGENT_STATE must match the JSON
`state`.

Use approved only if there are no blocking issues, no Same-PR follow-ups, and
no carried-forward unresolved items left active for this round.
Only items listed under `Prior unresolved review items from earlier rounds`
are eligible for dispositions in this round. If same-round findings from
other reviewers appear elsewhere in the PR discussion, treat them as
informational only and do not disposition them until a later round carries
them forward explicitly.
Items resolved in earlier rounds (for example a primary reviewer's finding
already cleared before a secondary audit) are closed: never include them in
`prior_item_dispositions`. When no prior unresolved items are listed, that
array must be empty.
Item IDs visible only in `issue_context`, issue history, or planning comments
are informational only. This includes planning-stage `item-*` IDs and approved
plan future follow-ups, which are tracked separately. Do not include those IDs
in `prior_item_dispositions` or `prior_plan_item_dispositions` unless they are
also listed in the active `Prior unresolved review items from earlier rounds`
section above.
All configured reviewers ({reviewer_group}) must approve in the same round for
the pull request to be considered approved.
Focus on correctness, security, test coverage, and maintainability. Review the
full diff and any existing PR discussion. Do not make code changes in this
review step; report blocking findings if {coder_name} needs to fix anything.
{prompt_support._reviewer_exhaustiveness_guidance('pr')}{prompt_support._reviewer_blocking_scope_guidance('pr')}{prompt_support._reviewer_unproducible_evidence_guidance('pr')}Treat the GitHub PR checks block in the volatile tail as authoritative for current CI state.
Do not say or imply that tests passed globally unless the GitHub PR checks
state is `passing` or `no_checks`. If only a local subset passed while GitHub
checks are `failing`, `pending`, or `unavailable`, say that explicitly.
Do not defer your review to wait for CI checks to finish. Review the PR now.
Failing GitHub checks may justify a blocking review and a `blocking_items` entry.
{prompt_support.PRE_COLLECTION_REVIEWER_GUIDANCE}
{prompt_support.MANAGED_RECEIPT_REVIEWER_GUIDANCE}
Pending or unavailable GitHub checks are an external wait state: mention them
only in `summary`, never in `blocking_items`, and never as the sole reason to
return `state: "blocking"` — only failing checks or real code-level findings
justify a blocking review.
{prompt_support._reviewer_ci_infrastructure_guidance()}When the PR changes files under `alembic/versions/`, verify migration topology:
new revisions should descend from the current head unless the PR intentionally
adds a merge migration.
{prompt_support._reviewer_documentation_check()}"""
    non_future_items = [item for item in unresolved_items if item.status != "future"]
    return "\n".join(
        part.rstrip()
        for part in (
            "Compact cache-aware PR review context",
            f"Repository: {config.repo}",
            workdir_guidance,
            prompt_support._scratch_file_guidance(),
            prompt_support._review_command_policy(config, pr_metadata, reviewer=reviewer),
            _pr_review_scheduling_guidance(config),
            architecture_context,
            response_schema,
            unresolved_items_guidance,
            followup_guidance,
            human_requirements_guidance,
            prompt_support._memory_block(memory, config),
            managed_plan_block if managed_plan_block is not None else _approved_plan_review_context_block(
                approved_plan_context,
                max_chars=approved_plan_max_chars,
            ),
            _labeled_issue_context_block(parent_issue_context, label="Authoritative parent issue context"),
            _compact_pr_review_issue_context_block(issue_context, pr_metadata.body),
            declared_out_of_scope_block(parent_issue_context, issue_context),
            managed_human_block if managed_human_block is not None else _human_requirements_block(human_requirements),
            _canonical_pr_review_ledger_rules(),
            _format_unresolved_review_items(non_future_items, released_disputes)
            or "Prior unresolved review items from earlier rounds\n\n(none)\n",
            _compact_prior_ledger_block(compact_prior),
        )
        if part
    ) + "\n"


def _build_compact_pr_review_prompt(
    pr_number: int,
    round_number: int,
    config: AgentLoopConfig,
    *,
    reviewer: AgentName,
    pr_metadata: PullRequestMetadata,
    pr_checks: PullRequestChecks | None,
    memory: AgentMemoryContext | None,
    issue_context: IssueContext | None,
    human_requirements: Sequence[HumanReviewRequirement] | None,
    unresolved_items: Sequence[UnresolvedReviewItem],
    compact_prior: prompt_support.CompactPriorContext | None,
    compact_tail: prompt_support.CompactPrReviewTailContext | None,
    approved_plan_context: ApprovedPlanContext | None,
    approved_plan_max_chars: int | None,
    parent_issue_context: IssueContext | None,
    coder_followup_context: str = "",
    reviewer_owned_requirement_ids: Sequence[str] = (),
    superseded_requirement_ids: Sequence[str] = (),
    released_disputes: Mapping[str, Sequence[str]] | None = None,
) -> str:
    reviewer_name = agent_display_name(reviewer)
    reviewer_signature = agent_signature(reviewer, config, role="reviewer")
    checks_block = f"{format_pr_checks(pr_checks)}\n" if pr_checks is not None else ""
    human_requirements_guidance = prompt_support._human_requirements_review_guidance(
        human_requirements, reviewer_owned_requirement_ids=reviewer_owned_requirement_ids,
        superseded_requirement_ids=superseded_requirement_ids,
        scoped_acknowledgement=getattr(config, "pr_human_evidence", "advisory") == "freeze",
    )
    non_future_items = [item for item in unresolved_items if item.status != "future"]
    if non_future_items:
        unresolved_items_guidance = _build_unresolved_items_guidance()
    else:
        unresolved_items_guidance = ""
    followup_guidance = _build_followup_guidance(config)
    active_architecture = architecture_material(config.architecture_context)
    managed_human_block = (
        format_human_requirements(human_requirements, max_chars=None) + "\n"
        if active_architecture and human_requirements
        else _human_requirements_block(human_requirements)
    )
    managed_plan_block = _approved_plan_review_context_block(
        approved_plan_context,
        max_chars=None if active_architecture else approved_plan_max_chars,
    )
    managed_architecture_block = prompt_support._architecture_context_block(
        config,
        protected_context=(managed_human_block, managed_plan_block),
    )
    stable_prefix = _compact_pr_review_stable_prefix(
        config=config,
        reviewer=reviewer,
        workdir_guidance=prompt_support._coder_workdir_guidance(config, implementation=False, agent=reviewer),
        memory=memory,
        pr_metadata=pr_metadata,
        issue_context=issue_context,
        human_requirements=human_requirements,
        unresolved_items=unresolved_items,
        compact_prior=compact_prior,
        unresolved_items_guidance=unresolved_items_guidance,
        followup_guidance=followup_guidance,
        human_requirements_guidance=human_requirements_guidance,
        approved_plan_context=approved_plan_context,
        approved_plan_max_chars=approved_plan_max_chars,
        parent_issue_context=parent_issue_context,
        architecture_context=managed_architecture_block,
        managed_human_block=managed_human_block,
        managed_plan_block=managed_plan_block,
        released_disputes=released_disputes,
    )
    head_sha = (compact_tail.head_sha if compact_tail else None) or pr_metadata.head_sha or "(unknown)"
    volatile_round = (compact_tail.round_number if compact_tail else None) or round_number
    action = (
        compact_tail.action if compact_tail and compact_tail.action else None
    ) or "Review the current PR diff for correctness, security, test coverage, and maintainability."
    title = neutralize_untrusted_github_text(pr_metadata.title, fallback="(unknown)")
    head_branch = pr_metadata.head_branch or "(unknown)"
    base_branch = pr_metadata.base_branch or "(unknown)"
    url_line = f"- URL: {pr_metadata.url}\n" if pr_metadata.url else ""
    return f"""{stable_prefix}
{prompt_support.COMPACT_PR_REVIEW_VOLATILE_TAIL_MARKER}

PR #{pr_number} in {config.repo} (round {volatile_round})
- Title: {title}
- Head branch: {head_branch}
- Base branch: {base_branch}
- Head SHA: {head_sha}
{url_line}
Use the Head SHA above as authoritative for this review round. The orchestrator
has already refreshed and verified the assigned checkout. If its HEAD does not
match, report a blocking tooling mismatch instead of changing the checkout. Do
not report findings based on untracked files unless those files are present in
the PR diff.

{checks_block}{coder_followup_context}
Suggested commands:
- Read the verified checkout and local base-to-head diff first.
- Use `{config.gh_cmd} pr view {pr_metadata.number} --repo {pr_metadata.repo} --json comments,reviews` only if existing PR discussion is not already present in this prompt.

If a read-only shell/tool command requires confirmation in non-interactive mode,
do not retry repeatedly. Use the PR metadata and local checkout context already
available, or produce a blocking review explaining the limitation.

Reviewer: {reviewer_name}
Action for this call: {action}

{_agent_unavailable_guidance(reviewer_signature)}
Use blocking only for issues that should prevent merge. Do not place your
signature before the AGENT_STATE footer. Your response must end with, in this
exact order:

<!-- AGENT_STATE: approved -->
-- {reviewer_signature}

or:

<!-- AGENT_STATE: blocking -->
-- {reviewer_signature}
"""


def _build_unresolved_items_guidance() -> str:
    return """Prior unresolved items are present. Disposition every listed
item in the JSON `prior_item_dispositions` array — do not add a separate prose section
or bullet list for prior items outside the JSON object. Valid `disposition` values:
- `"resolved"` — item is fixed in this PR.
- `"blocking"` — the displayed Original claim is still a merge-blocking problem.
- `"same-pr"` — the displayed Original claim needs to be fixed before merge.
- `"future"` — deferred; must include a `"note"` field; valid in approved and blocking reviews.

Use `"future"` (in an approved or a blocking review) for an item that is independent
later work, including a carried item outside the blocking scope criteria (i)-(iii) or
in an operator-declared out-of-scope area. If an item should still be fixed before
merge, use `"blocking"` or `"same-pr"` instead. For any prior item already marked
`"future"`, explicitly re-evaluate: `"resolved"`, still `"future"`, or back to
`"blocking"`/`"same-pr"`.

Machine obligations are shown in the same ledger so every reviewer must
disposition them, but those dispositions are advisory evidence only. A machine
`"resolved"` or `"future"` disposition never clears CI, migration, mergeability,
or acknowledgement state. Do not treat reviewer approval, skipped checks,
missing checks, intermediate-filtered checks, stale results, or an unrelated
run as authoritative success; the named machine authority must validate the
required current repair head.

Managed exact-head CI with lifecycle `awaiting_current_head_review` is
approval-gated: the orchestrator dispatches authoritative qualification only
after every required reviewer approves the candidate head. When the old
failed-head defect is fixed and no code-level blocker remains, return an
approved review and disposition that carried predicate as `"resolved"`. Do not
block merely because the post-approval managed dispatch has not run. Reviewer
approval does not clear the machine obligation; it advances the orchestrator
to qualification, which remains responsible for clearing it.

The displayed Original claim is this stable item ID's predicate. Narrower evidence
for that same defect may remain on the old ID. If you accept the original predicate
but discover a materially different defect, mark the old item `"resolved"` and put
the new defect in a separate `blocking_items` or `same_pr_followups` entry in this
same response. The new-finding arrays contain new findings only: never restate an
active carried item there. A resolved carried item and a new blocker may appear in
the same response.
"""


def _build_unresolved_plan_items_guidance() -> str:
    return """Prior unresolved plan items are present. Disposition every listed item
in the JSON `prior_plan_item_dispositions` array — do not add a separate prose section
or bullet list for prior items outside the JSON object. Valid `disposition` values:
- `"resolved"` — the displayed Original claim is fixed in this revision.
- `"blocking"` — the displayed Original claim is still a blocking plan problem.
- `"same-plan"` — the displayed Original claim needs to be incorporated before implementation.
- `"future"` — deferred; must include a `"note"` field; valid in approved and blocking reviews.

Use `"future"` (in an approved or a blocking review) for an item that is independent
later work, including a carried item outside the blocking scope criteria (i)-(iii) or
in an operator-declared out-of-scope area. If a plan item still needs to be fixed
before implementation starts, use `"blocking"` or `"same-plan"` instead. For any prior
item already marked `"future"`, explicitly re-evaluate.

The displayed Original claim is this stable item ID's predicate. Narrower evidence
for that same defect may remain on the old ID. If you accept the original predicate
but discover a materially different defect, mark the old item `"resolved"` and put
the new defect in a separate `blocking_plan_issues` or `same_plan_followups` entry
in the same response. The new-finding arrays contain new findings only: never
restate an active carried item there. A resolved carried item and a new blocker may
appear in the same response. Use `same-plan`, never `same-pr`, for plan-only work.
"""


def _build_followup_guidance(config: AgentLoopConfig) -> str:
    coder_name = agent_display_name(config.coder)
    if config.approved_followups == "ignore":
        return """Do not include Same-PR follow-ups, Future follow-ups, or legacy
Non-blocking follow-ups sections in approved reviews; this run is configured to
ignore approved-review follow-up sections. Mark the review blocking instead
when cleanup should be fixed before merge.
Trivial style nits in touched code should be omitted unless worth requiring
before merge; if required, they are current-PR work and the review is blocking,
not approved with Future follow-ups.
Do not use structured Future follow-ups in any review state in this run. Omit
off-scope hardening that falls outside the blocking scope criteria rather than
blocking on it.
"""
    elif config.approved_followups.startswith("fix-and-"):
        return f"""For small, localized, low-risk cleanup that must still be fixed in this PR
before merge, return `<!-- AGENT_STATE: blocking -->` and list those items
under this exact heading:

### Same-PR follow-ups

Use Same-PR follow-ups only for narrow current-PR cleanup in files already
touched by this PR or directly adjacent code. This includes indentation or
style cleanup in touched code when it is worth requiring before merge, and
duplicated helper or prompt wording introduced by this PR. Do not use this
section for larger redesigns, broad refactors, or independent future work.
Keep `blocking_items` and `same_pr_followups` mutually exclusive. Use
`blocking_items` for defects, missing requirements, regressions, security
issues, or consistency gaps that make the PR not merge-ready. Use
`same_pr_followups` only for small localized cleanup that should be handled in
this PR but is not itself the reason the PR is blocked.
Same-PR follow-ups may appear only in blocking reviews. If any Same-PR
follow-up remains, including a carried-forward prior item that stays
`still blocking` or `same-pr`, the review is not approved yet.

If you notice substantial work that is better handled separately in a future
issue or PR, list at most three highest-value items under this exact heading,
in an approved or a blocking review:

### Future follow-ups

Use Future follow-ups only for independent later work that is not necessary for
this PR to be merge-ready, such as a broader scaling or performance refinement
for very large histories. Do not put small cleanup in touched or directly
adjacent code under Future follow-ups; classify it as Same-PR if it should be
done before merge, otherwise omit it.
{_future_followup_scope_guidance('pr')}Approved means there are no blocking issues, no Same-PR follow-ups, and no
carried-forward prior unresolved items left active for this round.
Same-PR follow-ups will be sent back to {coder_name} and require another review
round before final approval. Before returning approved, self-check that no
Future follow-up is trivial or local to the current PR; reclassify it as
Same-PR or omit it. Apply the blocking scope criteria first: only in-scope
one-line fixes are current-PR work. An in-scope one-line correctness fix (e.g.
initialising a needed variable) belongs in `blocking_items`; in-scope one-line
cleanup (e.g. renaming for clarity, adding an annotation) belongs in
`same_pr_followups`. Neither belongs in `future_followups`. A trivially small
suggestion that is out of scope, or concerns an operator-declared out-of-scope
area, stays optional: put it in `future_followups` or omit it, never in
`blocking_items` or `same_pr_followups`.
Do not put trivial style nits in either follow-up section.
If you return `<!-- AGENT_STATE: blocking -->`, you may still list off-scope
independent later work in `future_followups`; those items never block and are
carried to approval-time publication. Keep all required current-round work in
`blocking_items` or `same_pr_followups` so it is not missed during revision.
"""
    else:
        return """If you notice substantial work that is better handled separately in a future
issue or PR, list at most three highest-value items under this exact heading, in
an approved or a blocking review:

### Future follow-ups

Use Future follow-ups only for independent later work that is not necessary for
this PR to be merge-ready, such as a broader scaling or performance refinement
for very large histories. Do not put small cleanup in touched or directly
adjacent code under Future follow-ups. Indentation/style cleanup in touched
code should be omitted unless worth requiring before merge; duplicated helper
or prompt wording introduced by this PR should make the review blocking if it
must be fixed now.
""" + _future_followup_scope_guidance("pr") + """Do not use the Same-PR follow-ups section in this mode; mark the review blocking
instead when small or local cleanup should be fixed before merge.
Before returning approved, self-check that no Future follow-up is trivial or
local to the current PR; reclassify it as blocking current-PR work or omit it.
Apply the blocking scope criteria first. In-scope one-line or trivially small mechanical
fixes — whether a correctness issue (initialising a needed variable) or cleanup (renaming
for clarity, adding an annotation) — belong in the current round as blocking work, not in a
future issue. A trivially small suggestion that is out of scope, or concerns an
operator-declared out-of-scope area, stays optional: put it in Future follow-ups or omit it.
If you return `<!-- AGENT_STATE: blocking -->`, you may still list off-scope independent
later work under Future follow-ups; those items never block and are carried to
approval-time publication. Keep all required current-round work in `blocking_items`.
The legacy heading `### Non-blocking follow-ups` is still accepted as future
follow-ups for compatibility, but prefer `### Future follow-ups`.
"""


SUPERSEDED_PREPANEL_CONTEXT_MAX_CLAIMS = 12
SUPERSEDED_PREPANEL_CONTEXT_MAX_CHARS = 600


@dataclass(frozen=True)
class SupersededPrepanelReview:
    """A premature pre-panel review replaced under the operator override (#840)."""

    reviewer: str
    round_number: int
    head_sha: str
    state: str
    summary: str = ""
    claims: tuple[str, ...] = ()
    item_ids: tuple[str, ...] = ()


def _bounded_context_text(text: str) -> str:
    value = " ".join(sanitize_historical_text(text).split())
    if len(value) > SUPERSEDED_PREPANEL_CONTEXT_MAX_CHARS:
        value = value[: SUPERSEDED_PREPANEL_CONTEXT_MAX_CHARS - 3].rstrip() + "..."
    return value


def superseded_prepanel_review_context_block(
    review: SupersededPrepanelReview | None,
) -> str:
    """Render the reviewer's own superseded premature review as context only."""
    if review is None:
        return ""
    lines = [
        "",
        "Superseded pre-panel review context (non-authoritative; context only):",
        f"Your earlier {review.state or 'unknown'} review of head {review.head_sha} in round "
        f"{review.round_number} was recorded before any qualified panel opening. The operator "
        "override superseded it: it is not a finding, not a disposition, not an approval, and "
        "none of its claims entered the unresolved-item ledger"
        + (f" (superseded item IDs: {', '.join(review.item_ids)})" if review.item_ids else "")
        + ".",
        "Review the current head independently. Re-raise any concern below that still holds "
        "as a new finding of this review, or leave it out. Do not disposition these claims "
        "as prior items.",
    ]
    if review.summary.strip():
        lines.append(f"- Earlier summary: {_bounded_context_text(review.summary)}")
    for claim in review.claims[:SUPERSEDED_PREPANEL_CONTEXT_MAX_CLAIMS]:
        lines.append(f"- Earlier claim: {_bounded_context_text(claim)}")
    if len(review.claims) > SUPERSEDED_PREPANEL_CONTEXT_MAX_CLAIMS:
        lines.append(
            f"- ({len(review.claims) - SUPERSEDED_PREPANEL_CONTEXT_MAX_CLAIMS} more earlier "
            "claims omitted)"
        )
    return "\n".join(lines) + "\n"


def superseded_prepanel_plan_review_context_block(
    review: SupersededPrepanelReview | None,
) -> str:
    """Render a secondary's superseded premature plan review as context only (#905).

    The planning counterpart of ``superseded_prepanel_review_context_block``:
    under ``--plan-review-force-full`` the same secondary is freshly invoked,
    and its earlier pre-panel claims must reach it as explicitly
    non-authoritative context rather than silently disappearing.
    """
    if review is None:
        return ""
    lines = [
        "",
        "Superseded pre-panel plan review context (non-authoritative; context only):",
        f"Your earlier {review.state or 'unknown'} plan review of candidate plan "
        f"{review.head_sha} in planning round {review.round_number} was recorded before any "
        "qualified panel opening. The operator planning force-full override superseded it: it "
        "is not a finding, not a plan-item disposition, not an approval, and none of its "
        "claims entered the unresolved plan-item ledger"
        + (f" (superseded plan item IDs: {', '.join(review.item_ids)})" if review.item_ids else "")
        + ".",
        "Review the current candidate plan independently. Re-raise any concern below that "
        "still holds as a new finding of this plan review, or leave it out. Do not "
        "disposition these claims as prior plan items.",
    ]
    if review.summary.strip():
        lines.append(f"- Earlier summary: {_bounded_context_text(review.summary)}")
    for claim in review.claims[:SUPERSEDED_PREPANEL_CONTEXT_MAX_CLAIMS]:
        lines.append(f"- Earlier claim: {_bounded_context_text(claim)}")
    if len(review.claims) > SUPERSEDED_PREPANEL_CONTEXT_MAX_CLAIMS:
        lines.append(
            f"- ({len(review.claims) - SUPERSEDED_PREPANEL_CONTEXT_MAX_CLAIMS} more earlier "
            "claims omitted)"
        )
    return "\n".join(lines) + "\n"


def _plan_review_scheduling_guidance(
    config: AgentLoopConfig, reviewer_group: str, *, compact: bool = False
) -> str:
    """Approval rule for the configured plan-review scheduling policy (#905).

    The compatibility default keeps today's same-round wording verbatim; the
    staged policy replaces it, because "all reviewers approve in the same
    planning round" is false once the panel opens in its own round.
    """
    if config.plan_review_policy != "primary-then-panel":
        if compact:
            return (
                f"All configured reviewers ({reviewer_group}) must approve in the same planning\n"
                "round before implementation can proceed. "
            )
        return (
            f"All configured reviewers ({reviewer_group}) must approve\n"
            "in the same planning round before implementation can proceed.\n"
        )
    primary = (
        agent_display_name(config.primary_plan_reviewer)
        if config.primary_plan_reviewer is not None
        else "(missing; configuration is invalid)"
    )
    return (
        "Issue plan review is using the opt-in `primary-then-panel` planning policy.\n"
        f"`{primary}` is the configured primary plan reviewer. The primary must approve the\n"
        "exact current candidate plan before the secondary plan panel runs at all; before\n"
        "that approval the pre-panel phase is strictly primary-only. After it, every\n"
        "configured secondary reviewer receives an independent audit of the complete issue\n"
        "context and the byte-identical approved candidate plan, in its own reviewer-only\n"
        "round with no planner turn. Reach your own conclusions; do not merely validate or\n"
        "re-triage the primary's findings. A panel blocker routes the next round to the\n"
        "active finding owners from the canonical ledger plus the primary. An exact-plan\n"
        "approval is carried across later rounds only while every component of the\n"
        "candidate plan key is unchanged, including the surfaced signed-requirement set, so\n"
        "any plan revision or requirement change invalidates it. Approval is withheld until\n"
        f"every required reviewer ({reviewer_group}) holds an approval of the exact final\n"
        "candidate plan, collected by a final exact-plan sweep if necessary. Reviewers are\n"
        "therefore not required to approve in the same planning round.\n"
    )


def _pr_review_scheduling_guidance(config: AgentLoopConfig) -> str:
    if config.pr_review_policy == "primary-then-panel":
        primary = config.primary_reviewer or "(missing; configuration is invalid)"
        return f"""PR review scheduling is using the opt-in `primary-then-panel` policy.
`{primary}` is the configured primary reviewer. The primary must approve the exact
current head before the secondary panel starts. Before that first approval the
pre-panel phase is strictly primary-only: a broad change, missing or ambiguous
fix scope, recovery ambiguity, or scheduler-metadata uncertainty re-invokes only
the primary with full context (a strict pre-panel fallback) instead of spending
the panel early. After that approval, every configured secondary reviewer
receives an independent review of the complete
base-to-head diff and the approved-plan/human-requirement context. Secondary
reviewers must reach their own conclusions; do not merely validate, repeat, or
triage findings attributed to the primary. Report your own concerns as new
findings; do not disposition primary findings that were already cleared. A remediation round rechecks every
active finding owner together with the primary, then performs an independent
exact-head sweep for every secondary still missing approval. After the panel
has opened, any mutation, ambiguous ownership/scope/history, reviewer failure,
or unavailable reviewer is conservative (a post-panel owner or full-board
fallback): stale approval is not approval and the required barrier remains
blocking. A secondary approval counts only when recorded after the qualified
panel opening. The operator's force-full option authorizes the complete board
before primary approval and is durable for the rest of the run.
"""
    if config.pr_review_policy != "selective-intermediate":
        return (
            "PR review scheduling is using the compatibility `all-reviewers` policy: "
            "every configured reviewer is required on each review head.\n"
        )
    return """PR review scheduling is using the opt-in `selective-intermediate` policy.
The initial candidate and any conservative or broad transition receive the full
configured reviewer board. During a narrow fix transition, only reviewers who
own an active blocking or Same-PR obligation (including durable shared owners)
may be invoked; a paused approval is historical evidence, never approval of a
new head. A returning reviewer receives this complete current context and must
inspect the complete base-to-head diff independently.

Use `fix_scope` only when the finding has a bounded, exact, normalized
repository-relative POSIX path set. Missing, disputed, invalid, or ambiguous
scope is conservative and reactivates the full board. A non-owner's resolved
disposition is evidence only; a non-owner blocking disposition creates a
durable resolution-owner obligation. Every owner must later clear that same
claim. Reviewer errors or unavailable reviewers are not approvals. After the
active obligations clear, the orchestrator performs a final exact-head sweep
for every required reviewer whose qualifying approval is missing. Fresh
requirements, plan/handoff changes, unexpected head movement, and CI-driven
changes invalidate stale approvals. The operator's force-full option remains
latched for the rest of the run.
"""


def build_review_prompt(
    pr_number: int,
    round_number: int,
    config: AgentLoopConfig,
    *,
    reviewer: AgentName,
    pr_metadata: PullRequestMetadata | None = None,
    pr_checks: PullRequestChecks | None = None,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    human_requirements: Sequence[HumanReviewRequirement] | None = None,
    reviewer_owned_requirement_ids: Sequence[str] = (),
    superseded_requirement_ids: Sequence[str] = (),
    unresolved_items: Sequence[UnresolvedReviewItem] | None = None,
    compact_context: bool = False,
    compact_prior: prompt_support.CompactPriorContext | None = None,
    compact_tail: prompt_support.CompactPrReviewTailContext | None = None,
    approved_plan_context: ApprovedPlanContext | None = None,
    approved_plan_max_chars: int | None = None,
    parent_issue_context: IssueContext | None = None,
    coder_followup_context: str = "",
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
    superseded_prepanel_review_context: SupersededPrepanelReview | None = None,
    sweep_context: str = "",
    evidence_scope: Mapping[str, object] | None = None,
    screenshot_context: str = "",
    released_disputes: Mapping[str, Sequence[str]] | None = None,
    human_checks_context: str = "",
) -> str:
    coder_followup_context += (
        screenshot_context + human_checks_context + _keep_issue_open_reviewer_note(config)
    )
    from .capture_acceptance import evidence_prompt
    if evidence_scope is not None:
        sweep_context = ""
        coder_followup_context += evidence_prompt(evidence_scope, plan=approved_plan_context)
    config = prompt_support._with_architecture_context(config, architecture_context)
    # The step-back sweep (#1251) rides the same sanitized channel in both the
    # full and the compact branch, and exists only for the bound reviewer.
    coder_followup_context = (
        coder_followup_context
        + superseded_prepanel_review_context_block(superseded_prepanel_review_context)
        + (f"\n{sweep_context}" if sweep_context else "")
    )
    coder_name = agent_display_name(config.coder)
    reviewer_signature = agent_signature(reviewer, config, role="reviewer")
    reviewer_group = prompt_support.format_agent_list(reviewers(config))
    metadata = pr_metadata or PullRequestMetadata(
        number=pr_number,
        repo=config.repo,
        title=None,
        head_branch=None,
        base_branch=None,
        head_sha=None,
        url=None,
    )
    if compact_context:
        compact_prompt = _build_compact_pr_review_prompt(
            pr_number,
            round_number,
            config,
            reviewer=reviewer,
            pr_metadata=metadata,
            pr_checks=pr_checks,
            memory=memory,
            issue_context=issue_context,
            human_requirements=human_requirements,
            reviewer_owned_requirement_ids=reviewer_owned_requirement_ids,
            superseded_requirement_ids=superseded_requirement_ids,
            unresolved_items=unresolved_items or [],
            compact_prior=compact_prior,
            compact_tail=compact_tail,
            approved_plan_context=approved_plan_context,
            approved_plan_max_chars=approved_plan_max_chars,
            parent_issue_context=parent_issue_context,
            coder_followup_context=sanitize_historical_text(coder_followup_context),
            released_disputes=released_disputes,
        )
        return compact_prompt
    title = neutralize_untrusted_github_text(metadata.title, fallback="(unknown)")
    head_branch = metadata.head_branch or "(unknown)"
    base_branch = metadata.base_branch or "(unknown)"
    head_sha = metadata.head_sha or "(unknown)"
    url_line = f"- URL: {metadata.url}\n" if metadata.url else ""
    checks_block = f"{format_pr_checks(pr_checks)}\n" if pr_checks is not None else ""
    human_requirements_guidance = prompt_support._human_requirements_review_guidance(
        human_requirements, reviewer_owned_requirement_ids=reviewer_owned_requirement_ids,
        superseded_requirement_ids=superseded_requirement_ids,
        scoped_acknowledgement=getattr(config, "pr_human_evidence", "advisory") == "freeze",
    )
    unresolved_items_block = _format_unresolved_review_items(unresolved_items, released_disputes)
    if unresolved_items:
        unresolved_items_guidance = _build_unresolved_items_guidance()
    else:
        unresolved_items_guidance = ""
    followup_guidance = _build_followup_guidance(config)
    active_architecture = architecture_material(config.architecture_context)
    human_requirements_block = (
        _human_requirements_block(human_requirements)
        if not active_architecture
        else (
            format_human_requirements(human_requirements, max_chars=None) + "\n"
            if human_requirements else ""
        )
    )
    approved_plan_block = _approved_plan_review_context_block(
        approved_plan_context,
        max_chars=None if active_architecture else approved_plan_max_chars,
    )
    architecture_block = prompt_support._architecture_context_block(
        config,
        protected_context=(human_requirements_block, approved_plan_block),
    )
    return f"""Review pull request #{pr_number} in {config.repo} (round {round_number}).

PR metadata:
- Repo: {metadata.repo}
- PR: #{metadata.number}
- Title: {title}
- Head branch: {head_branch}
- Base branch: {base_branch}
- Head SHA: {head_sha}
{url_line}
Use this PR metadata as authoritative. The Head SHA above is the PR head this
review round is about. The orchestrator has already refreshed and verified the
assigned checkout. If its HEAD does not match, report a blocking tooling
mismatch instead of changing the checkout. Do not spend time discovering the
PR branch. Do not report findings based on untracked files unless those files
are present in the PR diff.
{prompt_support._coder_workdir_guidance(config, implementation=False, agent=reviewer)}
{prompt_support._architecture_impact_guidance(config=config)}
{prompt_support._scratch_file_guidance()}
{prompt_support._review_command_policy(config, metadata, reviewer=reviewer)}
{_pr_review_scheduling_guidance(config)}
{checks_block}{_labeled_issue_context_block(parent_issue_context, label="Authoritative parent issue context")}{_labeled_issue_context_block(issue_context, label="Primary/child issue context")}{declared_out_of_scope_block(parent_issue_context, issue_context)}
{approved_plan_block}
{human_requirements_block}
{architecture_block}
{unresolved_items_block}{sanitize_historical_text(coder_followup_context)}
{prompt_support._memory_block(memory, config)}

Suggested commands:
- Read the verified checkout and local base-to-head diff first.
- Use `{config.gh_cmd} pr view {metadata.number} --repo {metadata.repo} --json comments,reviews` only if existing PR discussion is not already present in this prompt.

If a read-only shell/tool command requires confirmation in non-interactive
mode, do not retry repeatedly. Use the PR metadata and local checkout context
already available, or produce a blocking review explaining the limitation.

Focus on correctness, security, test coverage, and maintainability. Review the
full diff and any existing PR discussion. Do not make code changes in this
review step; report blocking findings if {coder_name} needs to fix anything.
{prompt_support._reviewer_exhaustiveness_guidance('pr')}{prompt_support._reviewer_blocking_scope_guidance('pr')}{prompt_support._reviewer_unproducible_evidence_guidance('pr')}Treat the GitHub PR checks block above as authoritative for current CI state.
Do not say or imply that tests passed globally unless the GitHub PR checks
state is `passing` or `no_checks`. If only a local subset passed while GitHub
checks are `failing`, `pending`, or `unavailable`, say that explicitly.
Do not defer your review to wait for CI checks to finish. Review the PR now.
Failing GitHub checks may justify a blocking review and a `blocking_items` entry.
{prompt_support.PRE_COLLECTION_REVIEWER_GUIDANCE}
{prompt_support.MANAGED_RECEIPT_REVIEWER_GUIDANCE}
Pending or unavailable GitHub checks are an external wait state: mention them
only in `summary`, never in `blocking_items`, and never as the sole reason to
return `state: "blocking"` — only failing checks or real code-level findings
justify a blocking review.
{prompt_support._reviewer_ci_infrastructure_guidance()}When the PR changes files under `alembic/versions/`, verify migration topology:
new revisions should descend from the current head unless the PR intentionally
adds a merge migration.
{prompt_support._reviewer_documentation_check()}{human_requirements_guidance}
Only items listed under `Prior unresolved review items from earlier rounds`
are eligible for dispositions in this round. If same-round findings from
other reviewers appear elsewhere in the PR discussion, treat them as
informational only and do not disposition them until a later round carries
them forward explicitly.
Items resolved in earlier rounds (for example a primary reviewer's finding
already cleared before a secondary audit) are closed: never include them in
`prior_item_dispositions`. When no prior unresolved items are listed, that
array must be empty.
Item IDs visible only in `issue_context`, issue history, or planning comments
are informational only. This includes planning-stage `item-*` IDs and approved
plan future follow-ups, which are tracked separately. Do not include those IDs
in `prior_item_dispositions` or `prior_plan_item_dispositions` unless they are
also listed in the active `Prior unresolved review items from earlier rounds`
section above.
{unresolved_items_guidance}
{followup_guidance}
{_agent_unavailable_guidance(reviewer_signature)}
Use blocking only for issues that should prevent merge.
All configured reviewers ({reviewer_group}) must approve in the same round for
the pull request to be considered approved.

Use this mandatory structured PR review format. Start your response with
exactly one top-level JSON object and no prose or code fences before it:

{{
  "schema_version": 1,
  "kind": "pr_review",
  "state": "blocking",
  "summary": "short reviewer summary",
  "blocking_items": ["render-only blocking bullet", "..."],
  "same_pr_followups": ["same-PR fix still required", "..."],
  "future_followups": ["future work after approval", "..."],
  "exact_head_evidence_requests": [],
  "architecture_impact": {{"status": "unchanged", "rationale": "No architectural contract changed.", "affected_components": [], "dependencies": [], "execution_data_flows": [], "persistence": [], "public_contracts": [], "security_boundaries": [], "canonical_document_action": "no-change", "canonical_document_path": null, "canonical_document_rationale": ""}},
  "prior_item_dispositions": [
    {{"item_id": "item-1", "disposition": "resolved"}},
    {{"item_id": "item-2", "disposition": "future", "note": "brief reason"}}
  ]
}}

`state` is either `approved` or `blocking`.
`blocking_items`, `same_pr_followups`, and `future_followups` have distinct
roles. `blocking_items` are merge-blocking defects, missing requirements,
regressions, security issues, or consistency gaps. `same_pr_followups` are
small, localized cleanup in touched files or directly adjacent code that should
be handled before merge, but is not itself a major correctness blocker.
`future_followups` are independent later work that remains valid after this PR
is merge-ready.
{_future_followup_scope_guidance('pr')}Keep `blocking_items` and `same_pr_followups` mutually
exclusive: a single current-PR concern belongs in exactly one of those lists.
Before approving, self-check every `future_followups` entry: if it is trivial
or local to the current PR, reclassify it as `same_pr_followups` and return
`blocking`, or omit it if it is only a nit.

For scheduler-enabled PR policies, a finding may be an object instead
of a string: `{{"text": "...", "fix_scope": ["src/exact_file.py"]}}`. The
optional `fix_scope` must contain only exact normalized repository-relative
POSIX paths. Never use globs, directories, absolute paths, or traversal.

{PR_REVIEW_SUB_ITEM_GUIDANCE}

{PR_REVIEW_POST_MERGE_GUIDANCE}{pr_review_evidence_request_guidance(config)}{_pr_review_evidence_row_tag_guidance(approved_plan_context)}

After the JSON object, include only:
1. optional `<!-- HUMAN_REQUIREMENTS_RESOLVED -->`
2. required `<!-- AGENT_STATE: approved -->` or `<!-- AGENT_STATE: blocking -->`
3. your standalone signature line `-- {reviewer_signature}`

Do not include any extra prose, headings, bullets, or fenced blocks before or
after that structured response. The footer AGENT_STATE must match the JSON
`state`. Do not place your signature before the AGENT_STATE footer.
Use approved only if there are no blocking issues, no Same-PR follow-ups, and
no carried-forward unresolved items left active for this round. Your response
must end with, in this exact order:

<!-- AGENT_STATE: approved -->
-- {reviewer_signature}

or:

<!-- AGENT_STATE: blocking -->
-- {reviewer_signature}
"""


def _local_test_failure_block(context: str) -> str:
    """The local-only unsuperseded-failure rerun block (issue #1999), or ``""``."""
    text = str(context or "").strip()
    return f"\n\n{text}" if text else ""


def build_followup_prompt(
    pr_number: int,
    round_number: int,
    review: str,
    config: AgentLoopConfig,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    human_requirements: Sequence[HumanReviewRequirement] | None = None,
    *,
    human_requirements_context: prompt_support.CoderHumanRequirementsPromptContext | None = None,
    reviewer_owned_requirement_ids: Sequence[str] = (),
    superseded_requirement_ids: Sequence[str] = (),
    approved_plan_context: ApprovedPlanContext | None = None,
    approved_plan_max_chars: int | None = None,
    parent_issue_context: IssueContext | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
    step_back_context: str = "",
    generalization_guidance: bool = False,
    finding_history: FindingHistoryView | None = None,
    classifiable_item_ids: Sequence[str] | None = None,
    local_test_failure_context: str = "",
    census_limitation_context: str = "",
) -> str:
    config = prompt_support._with_architecture_context(config, architecture_context)
    reviewer_name = prompt_support.format_agent_list(reviewers(config))
    coder_signature = agent_signature(config.coder, config, role="coder")
    human_requirements_context = prompt_support._coder_requirements_context(
        config, human_requirements, human_requirements_context
    )
    return f"""{reviewer_name} reviewed pull request #{pr_number} in {config.repo} and found blocking issues.

Address the review below in this local checkout. Pull/sync the PR branch if
needed, implement fixes, run relevant tests, commit, and push to the same PR.
Do not create a new PR.
{_keep_issue_open_coder_reminder(config)}{_proactive_generalization_block(_HISTORY_PHASE_PR, generalization_guidance, finding_history)}{step_back_context}{prompt_support._coder_workdir_guidance(config)}
{prompt_support._scratch_file_guidance()}
{prompt_support._coder_test_reporting_guidance(structured=True)}{prompt_support._coder_local_test_scope_guidance(config, structured=True)}{prompt_support._coder_ci_wait_guidance()}{prompt_support._coder_managed_ci_dispatch_guidance(getattr(config, "coder_ci_dispatch_guard", False))}{prompt_support._coder_documentation_guidance()}{prompt_support._coder_github_body_file_guidance()}
{_labeled_issue_context_block(parent_issue_context, label="Authoritative parent issue context")}
{_issue_context_block(issue_context)}
{_approved_plan_review_context_block(approved_plan_context, max_chars=(None if architecture_material(config.architecture_context) else approved_plan_max_chars))}
{human_requirements_context.block}{prompt_support._coder_human_requirements_guidance(human_requirements_context, response_kind="coder_followup", reviewer_owned_requirement_ids=reviewer_owned_requirement_ids, superseded_requirement_ids=superseded_requirement_ids)}
{prompt_support._architecture_impact_guidance(required=True, config=config)}
{prompt_support._architecture_context_block(config, protected_context=(human_requirements_context.block, approved_plan_context and _approved_plan_review_context_block(approved_plan_context, max_chars=None) or ""))}
{prompt_support._memory_block(memory, config, include_runtime=True)}{_local_test_failure_block(local_test_failure_context)}{_local_test_failure_block(census_limitation_context)}

{reviewer_name} review:

{review}

{_structured_coder_followup_guidance(
    reviewer_name=reviewer_name,
    human_requirements_context=human_requirements_context,
    coder_signature=coder_signature,
    include_coverage_map=coverage_map_applies(approved_plan_context),
    classifiable_item_ids=classifiable_item_ids,
)}This is round {round_number}. Use blocking to hand the updated PR back to {reviewer_name}.
If you cannot safely address the review, explain why and still use the blocking
marker so a human can intervene. Do not place your signature before the
AGENT_STATE footer. Your response must end with, in this exact order:

<!-- AGENT_STATE: blocking -->
-- {coder_signature}
"""


_SAME_PR_SMALL_CLEANUP_FRAMING = """These same-PR follow-ups are intended to be small, localized cleanup for the
current PR. Keep the change narrowly scoped to the listed items. Do not take on
larger redesigns or unrelated future work; call that out instead. The PR
remains blocked pending another review round after this cleanup.
"""


def build_same_pr_followup_prompt(
    pr_number: int,
    round_number: int,
    review: str,
    config: AgentLoopConfig,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    human_requirements: Sequence[HumanReviewRequirement] | None = None,
    *,
    human_requirements_context: prompt_support.CoderHumanRequirementsPromptContext | None = None,
    reviewer_owned_requirement_ids: Sequence[str] = (),
    superseded_requirement_ids: Sequence[str] = (),
    approved_plan_context: ApprovedPlanContext | None = None,
    approved_plan_max_chars: int | None = None,
    parent_issue_context: IssueContext | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
    step_back_context: str = "",
    generalization_guidance: bool = False,
    finding_history: FindingHistoryView | None = None,
    classifiable_item_ids: Sequence[str] | None = None,
    local_test_failure_context: str = "",
    census_limitation_context: str = "",
) -> str:
    config = prompt_support._with_architecture_context(config, architecture_context)
    reviewer_name = prompt_support.format_agent_list(reviewers(config))
    coder_signature = agent_signature(config.coder, config, role="coder")
    human_requirements_context = prompt_support._coder_requirements_context(
        config, human_requirements, human_requirements_context
    )
    scope_framing = step_back_context or _SAME_PR_SMALL_CLEANUP_FRAMING
    return f"""{reviewer_name} requested same-PR follow-ups on pull request #{pr_number} in {config.repo}.

Address the follow-up items below in this local checkout. Pull/sync the PR
branch if needed, implement fixes, run relevant tests, commit, and push to the
same PR. Do not create a new PR.
{_keep_issue_open_coder_reminder(config)}{prompt_support._coder_workdir_guidance(config)}
{_proactive_generalization_block(_HISTORY_PHASE_PR, generalization_guidance, finding_history)}{scope_framing}{prompt_support._scratch_file_guidance()}
{prompt_support._coder_test_reporting_guidance(structured=True)}{prompt_support._coder_local_test_scope_guidance(config, structured=True)}{prompt_support._coder_ci_wait_guidance()}{prompt_support._coder_managed_ci_dispatch_guidance(getattr(config, "coder_ci_dispatch_guard", False))}{prompt_support._coder_documentation_guidance()}{prompt_support._coder_github_body_file_guidance()}
{_labeled_issue_context_block(parent_issue_context, label="Authoritative parent issue context")}
{_issue_context_block(issue_context)}
{_approved_plan_review_context_block(approved_plan_context, max_chars=(None if architecture_material(config.architecture_context) else approved_plan_max_chars))}
{human_requirements_context.block}{prompt_support._coder_human_requirements_guidance(human_requirements_context, response_kind="coder_followup", reviewer_owned_requirement_ids=reviewer_owned_requirement_ids, superseded_requirement_ids=superseded_requirement_ids)}
{prompt_support._architecture_impact_guidance(required=True, config=config)}
{prompt_support._architecture_context_block(config, protected_context=(human_requirements_context.block, approved_plan_context and _approved_plan_review_context_block(approved_plan_context, max_chars=None) or ""))}
{prompt_support._memory_block(memory, config, include_runtime=True)}{_local_test_failure_block(local_test_failure_context)}{_local_test_failure_block(census_limitation_context)}

Same-PR follow-ups:

{review}

{_structured_coder_followup_guidance(
    reviewer_name=reviewer_name,
    human_requirements_context=human_requirements_context,
    coder_signature=coder_signature,
    include_coverage_map=coverage_map_applies(approved_plan_context),
    classifiable_item_ids=classifiable_item_ids,
)}This is round {round_number}. Use blocking to hand the updated PR back to {reviewer_name}.
If you cannot safely address the follow-ups, explain why and still use the
blocking marker so a human can intervene. Do not place your signature before
the AGENT_STATE footer. Your response must end with, in this exact order:

<!-- AGENT_STATE: blocking -->
-- {coder_signature}
"""


def build_merge_conflict_prompt(
    pr_number: int,
    round_number: int,
    review: str,
    config: AgentLoopConfig,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    human_requirements: Sequence[HumanReviewRequirement] | None = None,
    *,
    base_branch: str,
    head_sha: str | None,
    merge_state_detail: str,
    human_requirements_context: prompt_support.CoderHumanRequirementsPromptContext | None = None,
    reviewer_owned_requirement_ids: Sequence[str] = (),
    superseded_requirement_ids: Sequence[str] = (),
    approved_plan_context: ApprovedPlanContext | None = None,
    approved_plan_max_chars: int | None = None,
    parent_issue_context: IssueContext | None = None,
    architecture_context: ArchitectureSnapshot | ArchitecturePair | None = None,
    classifiable_item_ids: Sequence[str] | None = None,
    ci_failure_context: str = "",
) -> str:
    config = prompt_support._with_architecture_context(config, architecture_context)
    reviewer_name = prompt_support.format_agent_list(reviewers(config))
    coder_signature = agent_signature(config.coder, config, role="coder")
    human_requirements_context = prompt_support._coder_requirements_context(
        config, human_requirements, human_requirements_context
    )
    ci_failure_block = f"\n{ci_failure_context}\n\n" if ci_failure_context else ""
    head_description = f"`{head_sha}`" if head_sha else "the current PR head"
    return f"""GitHub reports that pull request #{pr_number} in {config.repo} has a merge conflict \
with its base branch `{base_branch}` ({merge_state_detail}) at {head_description}.

Resolve this conflict in this local checkout before any further review or merge \
can happen. Pull/sync the PR branch, merge `origin/{base_branch}` into it, resolve \
every conflict, run relevant tests, commit, and push to the same PR branch. Do not \
open a new PR and do not force-push over commits that are not part of this \
conflict resolution or the listed follow-up items below. Do not wait for or poll \
CI in this round -- CI and reviews are re-evaluated automatically against the new \
head after your push. You may read the logs of failed checks listed in this prompt.
{ci_failure_block}{_keep_issue_open_coder_reminder(config)}{prompt_support._coder_workdir_guidance(config)}
{prompt_support._scratch_file_guidance()}
{prompt_support._coder_test_reporting_guidance(structured=True)}{prompt_support._coder_local_test_scope_guidance(config, structured=True)}{prompt_support._coder_managed_ci_dispatch_guidance(getattr(config, "coder_ci_dispatch_guard", False))}{prompt_support._coder_documentation_guidance()}{prompt_support._coder_github_body_file_guidance()}
{_labeled_issue_context_block(parent_issue_context, label="Authoritative parent issue context")}
{_issue_context_block(issue_context)}
{_approved_plan_review_context_block(approved_plan_context, max_chars=(None if architecture_material(config.architecture_context) else approved_plan_max_chars))}
{human_requirements_context.block}{prompt_support._coder_human_requirements_guidance(human_requirements_context, response_kind="coder_followup", reviewer_owned_requirement_ids=reviewer_owned_requirement_ids, superseded_requirement_ids=superseded_requirement_ids)}
{prompt_support._architecture_impact_guidance(required=True, config=config)}
{prompt_support._architecture_context_block(config, protected_context=(human_requirements_context.block, approved_plan_context and _approved_plan_review_context_block(approved_plan_context, max_chars=None) or ""))}
{prompt_support._memory_block(memory, config, include_runtime=True)}

Other unresolved reviewer items carried into this round (address them in the same \
push if practical, alongside the conflict resolution):

{review}

{_structured_coder_followup_guidance(
    reviewer_name=reviewer_name,
    human_requirements_context=human_requirements_context,
    coder_signature=coder_signature,
    include_coverage_map=coverage_map_applies(approved_plan_context),
    classifiable_item_ids=classifiable_item_ids,
)}This is round {round_number}. Use blocking to hand the resolved PR back for review.
If you cannot safely resolve the conflict, explain why and still use the blocking
marker so a human can intervene. Do not place your signature before the
AGENT_STATE footer. Your response must end with, in this exact order:

<!-- AGENT_STATE: blocking -->
-- {coder_signature}
"""


def _render_discuss_agenda_prompt_block(agenda: ParsedDiscussAgenda) -> list[str]:
    lines: list[str] = []
    if agenda.consensus:
        lines.append("Analyzer-extracted consensus so far (not debater-confirmed):")
        lines.extend(f"- {point}" for point in agenda.consensus)
        lines.append("")
    if agenda.disagreements:
        lines.append("Open disagreements to address this round:")
        for disagreement in agenda.disagreements:
            lines.append(f"- Topic: {disagreement.topic}")
            for name, position in disagreement.positions:
                lines.append(f"  - {name}: {position}")
            lines.append(
                f"  - Question for this round: {disagreement.question_for_next_round}"
            )
        lines.append("")
    if agenda.missing_facts:
        lines.append("Missing facts or assumptions flagged by the analyzer:")
        lines.extend(f"- {fact}" for fact in agenda.missing_facts)
        lines.append("")
    if agenda.research_required and agenda.research_questions:
        lines.append(
            "Shared research brief — answer these with cited sources before "
            "restating positions, so parallel debater turns do not duplicate work:"
        )
        for index, question in enumerate(agenda.research_questions):
            target = (agenda.research_question_targets[index]
                      if index < len(agenda.research_question_targets) else "legacy/unclassified")
            suffix = f" (target: `{target}`)" if target != "legacy/unclassified" else ""
            lines.append(f"- {question}{suffix}")
        lines.append("")
    return lines


# Conservative triggers for `auto` research mode (#477). Shared verbatim between
# the debater and analyzer prompts and documented in README/docs so the policy
# cannot drift.
DISCUSS_RESEARCH_AUTO_TRIGGERS = (
    "current vendor/product behavior, pricing, quotas, model availability, "
    "laws/policies, dependency behavior, or market/tool comparisons"
)


def _discuss_research_policy_block(research_mode: str) -> str:
    if research_mode == "required":
        return (
            "Research policy: `required`. Before answering, research the decision-relevant\n"
            "implementation/design tradeoff: prior art, cost/latency, feasibility, and\n"
            "guardrails. Do not spend the budget merely validating an illustrative incident\n"
            "unless its truth is disputed or outcome-critical. State the target and concrete\n"
            "question(s) you researched before listing sourced facts. Cite a source (URL or equivalent\n"
            "reference) for every external fact via `research.sourced_facts`, and keep\n"
            "sourced facts separate from your own judgment. If research is unavailable\n"
            "or inconclusive, say so via `research.status` instead of presenting stale\n"
            "assumptions as fact."
        )
    if research_mode == "auto":
        return (
            "Research policy: `auto`. Do online research only if the question materially\n"
            f"depends on current external facts — conservative triggers: {DISCUSS_RESEARCH_AUTO_TRIGGERS}.\n"
            "When research is needed, prioritize the decision-relevant design, prior art,\n"
            "cost/latency, feasibility, and guardrails over validating an illustrative incident\n"
            "unless its truth is disputed or outcome-critical. State the target and concrete\n"
            "question(s) before listing sourced facts.\n"
            "If no trigger applies, set `research.status` to `not-needed` and use only\n"
            "repo/issue context. If you do research, cite a source (URL or equivalent\n"
            "reference) for every external fact via `research.sourced_facts`, and keep\n"
            "sourced facts separate from your own judgment. If research is unavailable\n"
            "or inconclusive, say so via `research.status` instead of presenting stale\n"
            "assumptions as fact."
        )
    return (
        "Research policy: `none`. Use only the repository and issue context; do not\n"
        "perform online research."
    )


def _render_prior_evidence_index(issue_number: int, prior_round_votes: Sequence[ParsedDiscussResponse], round_number: int) -> str:
    """A compact, analyzer-independent target index for explicit updates."""
    if round_number <= 1 or not prior_round_votes:
        return ""
    lines = ["Prior evidence index (use these stable IDs in `evidence.updates`; this is not analyzer agenda text):"]
    for vote in prior_round_votes:
        claims = list(getattr(vote, "evidence_claims", ()))
        claims.extend(
            # Legacy sourced facts are still addressable and always reported.
            type("Legacy", (), {"fact": item.fact, "status": "reported-but-unverified"})()
            for item in getattr(vote, "sourced_facts", ())
        )
        for index, claim in enumerate(claims):
            lines.append(f"- issue-{issue_number}-r{round_number - 1}-{vote.reviewer}-c{index}: [{claim.status}] {claim.fact}")
    return "\n".join(lines) + "\n"


DISCUSS_EVIDENCE_PROMPT_RULES = """Record evidence separately from your recommendation in a required `evidence` object. `claims` may be empty and each claim is `{fact, status, source?, verification_basis?}`. Status is exactly `verified`, `reported-but-unverified`, or `missing`. A source is only reported until you attest that you directly inspected it and it supports the exact claim: then use `verified` with `verification_basis` `external-source-inspected` (URL/reference) or `checkout-inspected` (repository-relative `path:line`). `missing` has no source or verification. To withdraw or replace prior evidence, add `updates` entries with `action` `retract` or `supersede`, target ID, non-empty reason, and optional `replacement_claim_index` into this response's claims. Do not infer retractions from prose."""


def build_discuss_agenda_prompt(
    issue_number: int,
    config: AgentLoopConfig,
    *,
    analyzer: AgentName,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    round_number: int = 1,
    round_history: Sequence[Sequence[ParsedDiscussResponse]] | None = None,
    prior_agenda: ParsedDiscussAgenda | None = None,
    prior_round_synthesis: ParsedDiscussRoundSynthesis | None = None,
    research_mode: str = "none",
) -> str:
    analyzer_signature = agent_signature(analyzer, config)
    round_history = tuple(tuple(votes) for votes in (round_history or ()))
    history_lines: list[str] = []
    for index, votes in enumerate(round_history, start=1):
        label = f"Round {index} debater positions"
        if index == len(round_history):
            label = f"{label} (latest round)"
        history_lines.append(f"{label}:")
        for vote in votes:
            if hasattr(vote, "position"):
                history_lines.append(f"- {vote.reviewer}: `{vote.position}`")
                if getattr(vote, "answer", None):
                    history_lines.append(f"  Answer: {vote.answer}")
            elif hasattr(vote, "outcome"):
                history_lines.append(f"- {vote.reviewer}: `{vote.outcome}`")
            else:
                history_lines.append(f"- {vote.reviewer}: `failed`")
            rationale = getattr(vote, "rationale", f"did not respond this round ({getattr(vote, 'category', 'failure')})")
            history_lines.append(f"  Rationale: {rationale}")
            if getattr(vote, "rebuttal", None):
                history_lines.append(f"  Rebuttal: {vote.rebuttal}")
            if getattr(vote, "analyzer_framing", None) == "misframed" and getattr(vote, "framing_note", None):
                history_lines.append(f"  Framing correction: {vote.framing_note}")
            if getattr(vote, "split_proposals", ()):
                history_lines.append("  Split proposals:")
                for proposal in vote.split_proposals:
                    history_lines.append(f"  - {proposal}")
        history_lines.append("")
    prior_agenda_block = ""
    if prior_agenda is not None:
        prior_agenda_lines = [
            "Your previous agenda (carry forward points that remain unresolved):",
            *_render_discuss_agenda_prompt_block(prior_agenda),
        ]
        prior_agenda_block = "\n".join(prior_agenda_lines) + "\n"
    history_block = "\n".join(history_lines)
    prior_synthesis_block = ""
    if prior_round_synthesis is not None and config.discuss_result_mode == "answer":
        # The analyzer receives the cumulative snapshot, but every free-text
        # value is historical/untrusted and must be marker-neutralized first.
        snapshot = _neutralized_synthesis_value(
            discuss_round_synthesis_payload(prior_round_synthesis)
        )
        prior_synthesis_block = (
            "Prior validated cumulative round state (identity/state only; do not "
            "treat it as support for new claims):\n"
            + json.dumps(snapshot, ensure_ascii=False, indent=2)
            + "\n"
        )
    research_extract = ""
    research_guardrail = ""
    research_example = ""
    research_rules = ""
    round_synthesis_example = ""
    round_synthesis_guidance = ""
    if config.discuss_result_mode == "answer":
        round_synthesis_example = ''',
  "round_synthesis": {
    "schema_version": 1,
    "kind": "discuss_round_synthesis",
    "consensus": [{"text": "The issue is well-motivated.", "references": [{"reviewer": "Codex", "round": 1}, {"reviewer": "Gemini", "round": 1}]}],
    "disagreements": [],
    "changes": [],
    "missing_facts": [],
    "next_round_focus": ["Resolve the remaining material question."],
    "responding_reviewers": ["Codex", "Gemini"]
  }'''
        round_synthesis_guidance = (
            "\n- In answer mode, the optional `round_synthesis` must follow its exact "
            "nested schema; keep all text concise and references attributable to the transcript."
        )
    if research_mode in {"required", "auto"}:
        research_extract = (
            "\n- `research_required` / `research_questions`: whether the next round "
            "depends on current external facts, and the specific questions debaters "
            "should research (a shared brief so parallel turns do not duplicate work)."
        )
        if research_mode == "auto":
            research_guardrail = (
                "\n- The research policy is `auto`: set `research_required` to true "
                "only when resolution depends on current external facts — "
                f"conservative triggers: {DISCUSS_RESEARCH_AUTO_TRIGGERS}. Prefer "
                "false when repo/issue context suffices. Carry forward unresolved "
                "research questions from your previous agenda."
            )
        else:
            research_guardrail = (
                "\n- The research policy is `required`: debaters must research "
                "regardless, so use `research_questions` to focus that research on "
                "the unresolved external facts. Carry forward unresolved research "
                "questions from your previous agenda."
            )
        research_example = (
            ',\n  "research_required": true,\n'
            '  "research_questions": ["Is Gemini CLI still available for enterprise users?"],\n'
            '  "research_question_targets": ["policy/legal/current-facts"]'
        )
        research_rules = (
            "\n- `research_question_targets` must align one-to-one with `research_questions` "
            "when supplied; each target is one of `example-validation`, `solution-design`, "
            "`cost-latency`, `implementation-feasibility`, or `policy/legal/current-facts`."
            "\n- `research_questions` must be non-empty when `research_required` is "
            "true, and empty or omitted when it is false."
        )
    return f"""Summarize debate round {round_number} for GitHub issue #{issue_number} in {config.repo} into a structured agenda for the next round.

You are the analyzer, not a debater. Do not vote on the issue and do not edit
files, create a branch, commit, push, or open a pull request.
{_issue_context_block(issue_context)}{prompt_support._memory_block(memory, config)}
Complete debate transcript so far, oldest round first:

{history_block}
{prior_agenda_block}
{prior_synthesis_block}
Extract from the transcript:
- `consensus`: points every debater already agrees on.
- `disagreements`: each unresolved disagreement, with every named debater's
  stated position and one specific question the next round must answer.
- `missing_facts`: facts or assumptions that are missing and block resolution.{research_extract}

Fidelity guardrails:
- Represent each debater's stated position faithfully; quote or closely
  paraphrase the transcript, and never invent positions.
- Preserve minority arguments; do not declare consensus unless every debater's
  latest position supports it.
- Distinguish persistent disagreements (repeated across rounds) from points a
  debater has already conceded or refined.
- Carry forward unresolved `missing_facts` from your previous agenda.{research_guardrail}

When answer mode is active, also emit `round_synthesis` with the latest
cumulative state. Its response references must identify the supporting debater
and round. Carry an unchanged consensus item forward exactly; use changes with
kind `introduced`, `resolved`, `reopened`, `retracted`, or `refined` for state
transitions. `responding_reviewers` must contain exactly the successful current
responders. This nested presentation state is not part of the next debater's
agenda and must not be used as evidence for itself.

Respond using this mandatory structured JSON format:

{{
  "schema_version": 1,
  "kind": "discuss_agenda",
  "consensus": ["The issue is well-motivated."],
  "disagreements": [
    {{
      "topic": "Scope of the change",
      "positions": {{"Codex": "Narrow enough to implement.", "Gemini": "Too broad; split it."}},
      "question_for_next_round": "Would splitting the API boundary into its own issue resolve the scope objection?"
    }}
  ],
  "missing_facts": ["Whether the API boundary is already specified."]{research_example}{round_synthesis_example}
}}
<!-- AGENT_PLAN_STATE: approved -->
-- {analyzer_signature}

Rules:
- `consensus`, `disagreements`, and `missing_facts` may be empty arrays.
- Each disagreement requires non-empty `topic`, `positions`, and `question_for_next_round`.
- `positions` maps each debater's display name to a short statement of its position.{research_rules}
{round_synthesis_guidance}
- The footer must always be `<!-- AGENT_PLAN_STATE: approved -->`.
- Do not include prose or code fences before the JSON object.
- Do not place your signature before the `AGENT_PLAN_STATE` footer.
- Your response must end with, in this exact order:

<!-- AGENT_PLAN_STATE: approved -->
-- {analyzer_signature}
"""


def _neutralized_synthesis_value(value: object) -> object:
    """Recursively neutralize historical text before prompt inclusion."""
    if isinstance(value, str):
        return sanitize_historical_text(value)
    if isinstance(value, list):
        return [_neutralized_synthesis_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _neutralized_synthesis_value(item) for key, item in value.items()}
    return value


def _render_answer_responses_for_synthesis(
    responses: Sequence[ParsedDiscussResponse], *, maximum_bytes: int = 12_000
) -> str:
    lines: list[str] = []
    for vote in responses:
        if is_failed_discuss_response(vote):
            continue
        name = sanitize_historical_text(getattr(vote, "reviewer", "unknown"))
        position = sanitize_historical_text(
            str(getattr(vote, "position", getattr(vote, "outcome", "failed")))
        )
        lines.append(f"- {name}: position={position}")
        for field in ("answer", "rationale", "rebuttal"):
            value = getattr(vote, field, None)
            if value:
                rendered = sanitize_historical_text(str(value))
                lines.append(f"  {field}: {rendered[:1_500]}")
        for item in getattr(vote, "unresolved_items", ()):
            lines.append(
                f"  unresolved ({sanitize_historical_text(item.status)}): "
                f"{sanitize_historical_text(item.text)[:512]}"
            )
    rendered = "\n".join(lines) or "(no successful responses)"
    return rendered[:maximum_bytes]


def build_discuss_round_synthesis_prompt(
    issue_number: int,
    config: AgentLoopConfig,
    *,
    analyzer: AgentName,
    round_number: int,
    current_responses: Sequence[ParsedDiscussResponse],
    prior_synthesis: ParsedDiscussRoundSynthesis | None = None,
) -> str:
    """Build the single bounded fallback used for a legacy agenda."""
    prior = "(none)"
    if prior_synthesis is not None:
        prior_payload = _neutralized_synthesis_value(
            discuss_round_synthesis_payload(prior_synthesis)
        )
        prior = json.dumps(prior_payload, ensure_ascii=False, separators=(",", ":"))[:16_000]
    return f"""Synthesize only the completed answer-mode responses for GitHub issue #{issue_number} in {config.repo}.

You are the configured discuss analyzer. This is a bounded fallback because the
normal agenda did not contain its optional synthesis extension. Do not use issue
prose, earlier agendas, or your own prior synthesis as support for new claims.
The prior snapshot is identity/state context only.

Completed round {round_number} responses:
{_render_answer_responses_for_synthesis(current_responses)}

Prior validated snapshot:
{prior}

Return exactly an object with all statements attributable to the listed
responses. `responding_reviewers` must exactly match the successful responses.
Here is the smallest valid empty-state shape (the reviewer list is already
filled with the successful responders for this round):
{{
  "schema_version": 1,
  "kind": "discuss_round_synthesis",
  "consensus": [],
  "disagreements": [],
  "changes": [],
  "missing_facts": [],
  "next_round_focus": [],
  "responding_reviewers": {json.dumps([sanitize_historical_text(getattr(vote, "reviewer", "unknown")) for vote in current_responses if not is_failed_discuss_response(vote)])}
}}
Use at most eight entries per collection and five next-round-focus entries;
each reference is {{"reviewer": "<listed name>", "round": <round number>}}.
<!-- AGENT_PLAN_STATE: approved -->
-- {agent_signature(analyzer, config)}
"""


# Kept as an explicit alias for callers that describe the legacy-agenda path
# as a fallback rather than a synthesis pass.
build_discuss_round_fallback_prompt = build_discuss_round_synthesis_prompt


def build_discuss_final_synthesis_prompt(
    issue_number: int,
    config: AgentLoopConfig,
    *,
    analyzer: AgentName,
    round_number: int,
    final_responses: Sequence[ParsedDiscussResponse],
    mechanical_classification: str,
    bounded_context: str = "",
) -> str:
    """Build the one bounded advisory final synthesis call."""
    context = sanitize_historical_text(bounded_context)[:2_000] or "(none)"
    reviewer_names = [
        sanitize_historical_text(getattr(vote, "reviewer", "listed reviewer"))
        for vote in final_responses
        if not is_failed_discuss_response(vote)
    ] or ["listed reviewer"]
    references = [
        {"reviewer": name, "round": round_number} for name in reviewer_names
    ]
    if mechanical_classification == "consensus":
        example = {
            "schema_version": 1,
            "kind": "discuss_final_synthesis",
            "classification": mechanical_classification,
            "agreed_conclusions": [
                {
                    "text": "Replace with one conclusion supported by every final response.",
                    "references": references,
                }
            ],
            "remaining_disagreements": [],
            "next_action": "Proceed with the agreed recommendation.",
        }
    else:
        example = {
            "schema_version": 1,
            "kind": "discuss_final_synthesis",
            "classification": mechanical_classification,
            "agreed_conclusions": [],
            "remaining_disagreements": [
                {
                    "topic": "Replace with one material residual decision.",
                    "positions": [
                        {
                            "reviewers": [reviewer_names[0]],
                            "position": "Replace with that reviewer's supported position.",
                        }
                    ],
                    "decision_needed": "Replace with the precise decision needed.",
                }
            ],
            "next_action": "State the precise next human action.",
        }
    example_json = json.dumps(example, ensure_ascii=False, indent=2)
    return f"""Analyze only these completed final-round debater responses for GitHub issue #{issue_number} in {config.repo}, then synthesize their executive conclusion.

You are an advisory analyzer. The mechanically determined classification is
`{mechanical_classification}` and cannot be changed. Do not use issue prose,
earlier rounds, prior syntheses, external information, or tools. Do not invent
agreement. Every conclusion and every named position must be supported by the
corresponding final response.

Final round {round_number} responses:
{_render_answer_responses_for_synthesis(final_responses)}

Bounded context:
{context}

Return exactly an object matching this classification-valid shape. Replace the
example text with concise statements supported by the final responses:
{example_json}
For `consensus`, include at least one agreed conclusion and no
remaining disagreements. For `near_consensus`, include at least one remaining
disagreement. For `material_deadlock`, include at least one agreed conclusion
or remaining disagreement. The placeholders above are illustrative and must
be replaced; do not emit angle-bracket placeholders.
The classification must remain exactly `{mechanical_classification}`. Use at
most eight conclusions and disagreements; each conclusion has `text` and
response `references`, and each disagreement has `topic`, grouped reviewer
`positions`, and `decision_needed`. Keep every free-text value concise.
<!-- AGENT_PLAN_STATE: approved -->
-- {agent_signature(analyzer, config)}
"""


def build_discuss_final_analysis_prompt(
    issue_number: int,
    config: AgentLoopConfig,
    *,
    analyzer: AgentName,
    round_number: int,
    final_votes: Sequence[ParsedDiscussResponse],
) -> str:
    """Ask for advisory observations about *only* the completed final round."""
    transcript_lines: list[str] = []
    for vote in final_votes:
        if isinstance(vote, ParsedDiscussAnswer):
            transcript_lines.extend(
                [f"- {vote.reviewer}: `{vote.position}`", f"  Answer: {vote.answer or '(none)'}"]
            )
            if vote.unresolved_items:
                transcript_lines.extend(
                    f"  Unresolved item ({item.status}): {item.text}"
                    for item in vote.unresolved_items
                )
        else:
            transcript_lines.append(f"- {vote.reviewer}: `{vote.outcome}`")
        transcript_lines.append(f"  Rationale: {vote.rationale}")
        if vote.rebuttal:
            transcript_lines.append(f"  Rebuttal: {vote.rebuttal}")
    transcript = "\n".join(transcript_lines)
    signature = agent_signature(analyzer, config)
    return f"""Analyze only these completed final-round debater responses for GitHub issue #{issue_number} in {config.repo}.

You are an advisory analyzer, not a debater. Do not use or infer any earlier
round, issue context, prior agenda, or external information. Do not edit files.

Final round {round_number} responses:

{transcript}

Report only observations directly supported by the responses above. Every named
position must belong to a listed debater, and every topic, position, consensus,
or missing fact must be grounded in their final-round text. This output is not a
debater-confirmed vote and must not manufacture unresolved disagreements.

Respond using this mandatory structured JSON format:

{{
  "schema_version": 1,
  "kind": "discuss_agenda",
  "consensus": ["A final-round point directly supported by every response."],
  "disagreements": [
    {{
      "topic": "A final-round unresolved topic",
      "positions": {{"Codex": "A final-round position", "Gemini": "Another final-round position"}},
      "question_for_next_round": "A question directly raised by the final responses"
    }}
  ],
  "missing_facts": ["A fact the final responses explicitly identify as missing."]
}}
<!-- AGENT_PLAN_STATE: approved -->
-- {signature}

Rules:
- `consensus`, `disagreements`, and `missing_facts` may be empty arrays.
- Do not include research fields: there is no next round.
- The footer must always be `<!-- AGENT_PLAN_STATE: approved -->`.
- Do not include prose or code fences before the JSON object.
- Your response must end with, in this exact order:

<!-- AGENT_PLAN_STATE: approved -->
-- {signature}
"""


def build_discuss_evidence_reconciliation_prompt(
    issue_number: int, config: AgentLoopConfig, *, analyzer: AgentName,
    candidates: Sequence[dict[str, object]],
) -> str:
    """Optional, evidence-only paraphrase grouper; it cannot adjudicate facts."""
    signature = agent_signature(analyzer, config)
    rendered = json.dumps(list(candidates), ensure_ascii=False, indent=2)
    return f"""Group only semantically equivalent active evidence observations for GitHub issue #{issue_number} in {config.repo}.

You are an evidence-only reconciler. Do not use issue context, debate prose,
earlier agendas, sources, or external information. Do not create, remove,
verify, retract, supersede, rank, or change the status of any claim. Return
only disjoint groups of supplied IDs with the same status; omit IDs that should
remain separate.

Bounded observations:
{rendered}

Return exactly:
{{
  "schema_version": 1,
  "kind": "discuss_evidence_reconciliation",
  "groups": [["observation-id-a", "observation-id-b"]]
}}
<!-- AGENT_PLAN_STATE: approved -->
-- {signature}
"""


def build_discuss_review_prompt(
    issue_number: int,
    config: AgentLoopConfig,
    *,
    reviewer: AgentName,
    memory: AgentMemoryContext | None = None,
    issue_context: IssueContext | None = None,
    round_number: int = 1,
    prior_round_votes: Sequence[ParsedDiscussResponse] | None = None,
    prior_round_agenda: Sequence[str] | None = None,
    analyzer_agenda: ParsedDiscussAgenda | None = None,
    research_mode: str = "none",
) -> str:
    reviewer_signature = agent_signature(reviewer, config, role="reviewer")
    prior_round_votes = tuple(prior_round_votes or ())
    prior_round_agenda = tuple(prior_round_agenda or ())
    prior_evidence_index = _render_prior_evidence_index(issue_number, prior_round_votes, round_number)
    evidence_example = (',\n  "evidence": {\n'
                        '    "claims": [{"fact": "A reported implementation fact.", "status": "reported-but-unverified"}],\n'
                        '    "updates": []\n'
                        '  }')
    if config.discuss_result_mode == "answer":
        history_lines: list[str] = []
        for vote in prior_round_votes:
            history_lines.append(
                f"- {getattr(vote, 'reviewer', 'unknown')}: position={getattr(vote, 'position', 'failed')}; "
                f"answer={getattr(vote, 'answer', None) or '(none)'}; "
                f"rationale={getattr(vote, 'rationale', getattr(vote, 'category', ''))}"
            )
            for item in getattr(vote, "unresolved_items", ()):
                history_lines.append(f"  Unresolved item ({item.status}): {item.text}")
        history = "\n".join(history_lines) or "(no prior round)"
        analyzer_context = ""
        if analyzer_agenda is not None:
            analyzer_context = (
                "\n\nAnalyzer agenda for the prior round (non-authoritative; verify it "
                "against the issue and your own reasoning):\n"
                + "\n".join(_render_discuss_agenda_prompt_block(analyzer_agenda))
            )
        rebuttal = "omit `rebuttal` in round 1" if round_number == 1 else "include a non-empty `rebuttal` directly addressing the prior round"
        research = _discuss_research_policy_block(research_mode)
        research_example = ""
        research_rules = ""
        if research_mode in {"required", "auto"}:
            status = "sourced" if research_mode == "required" else "not-needed"
            research_example = (
                ',\n  "research": {\n'
                f'    "status": "{status}"'
                + (
                    ',\n    "target": "solution-design",\n'
                    '    "questions": ["What implementation strategy and guardrails best resolve this tradeoff?"],\n'
                    '    "sourced_facts": [{"fact": "A sourced design fact.", "source": "https://example.com/source"}]\n'
                    if status == "sourced"
                    else ',\n    "sourced_facts": []\n'
                )
                + "  }"
            )
            research_rules = (
                " When research is active under the selected policy, include "
                "research.target and non-empty research.questions before sourced_facts. "
                "Use only the targets example-validation, solution-design, cost-latency, "
                "implementation-feasibility, or policy/legal/current-facts."
            )
        return f"""Evaluate GitHub issue #{issue_number} in {config.repo} as an open-ended system/design question.

Use this local checkout only to inspect context. Do not edit files, create a branch, commit, push, or open a pull request.
{_issue_context_block(issue_context)}{prompt_support._memory_block(memory, config)}
Prior round positions (the analyzer is non-authoritative; do not treat it as a vote):
{history}{analyzer_context}
{prior_evidence_index}

Produce the best consensus answer or tradeoff recommendation, not an implementation vote.
{research}
Respond with exactly this JSON object followed by the approved plan footer:
{{
  "schema_version": 1,
  "kind": "discuss_answer",
  "position": "answer",
  "answer": "A concise answer or recommendation.",
  "rationale": "Why this answer follows from the evidence.",
  "confidence": "medium",
  "unresolved_items": [],
  "rebuttal": "..."{research_example}{evidence_example}
}}
Rules: position is exactly `answer` or `needs-human`; `answer` requires a non-empty answer; `needs-human` omits `answer` and requires at least one unresolved item with status `human-decision`. Every unresolved item is exactly `{{"status": "blocker" | "human-decision" | "follow-up", "text": "..."}}`. `blocker` prevents implementation, `human-decision` requires a human choice, and `follow-up` is non-blocking. An answer may include any status, but a material status changes the final outcome. {rebuttal}.{research_rules} {DISCUSS_EVIDENCE_PROMPT_RULES}
Do not include triage fields such as outcome or split_proposals. The analyzer is not authoritative and is context only; sourced research facts must remain distinct from judgment.
<!-- AGENT_PLAN_STATE: approved -->
-- {reviewer_signature}
"""
    analyzer_rules = ""
    if round_number <= 1:
        round_context = (
            "This is round 1. Evaluate independently; do not assume other reviewers agree."
        )
        rebuttal_rule = "- `rebuttal` may be omitted in round 1."
        rebuttal_example = ""
    elif analyzer_agenda is not None:
        reviewer_name = agent_display_name(reviewer)
        own_votes = [vote for vote in prior_round_votes if vote.reviewer == reviewer_name]
        prior_lines = [
            f"This is debate round {round_number}. An analyzer agent summarized the prior "
            "round into the agenda below. The analyzer is not authoritative: it can "
            "misclassify consensus, omit minority arguments, or misframe your position.",
            "",
        ]
        prior_lines.extend(_render_discuss_agenda_prompt_block(analyzer_agenda))
        if own_votes:
            prior_lines.append("Your own prior-round position (verbatim):")
            for vote in own_votes:
                prior_lines.append(f"- Outcome: `{vote.outcome}`")
                prior_lines.append(f"  Rationale: {vote.rationale}")
                if vote.rebuttal:
                    prior_lines.append(f"  Rebuttal: {vote.rebuttal}")
                if vote.split_proposals:
                    prior_lines.append("  Split proposals:")
                    for proposal in vote.split_proposals:
                        prior_lines.append(f"  - {proposal}")
            prior_lines.append("")
        prior_lines.append(
            "For each disagreement that names your position, either concede, defend it "
            "with evidence, or refine it. If the agenda misrepresents your prior "
            "position, say so explicitly via `analyzer_framing` and `framing_note`."
        )
        round_context = "\n".join(prior_lines)
        rebuttal_rule = (
            "- `rebuttal` is required in debate rounds and must directly engage the "
            "analyzer agenda's disagreements and questions."
        )
        rebuttal_example = (
            ',\n  "rebuttal": "I considered the scope objection, but the issue is narrow'
            ' enough because the API boundary is already specified.",'
            '\n  "analyzer_framing": "accurate"'
        )
        analyzer_rules = (
            "\n- `analyzer_framing` must be `accurate` or `misframed`; set `misframed` "
            "when the analyzer agenda misrepresents your prior position."
            "\n- `framing_note` is required when `analyzer_framing` is `misframed` and "
            "must state what the analyzer got wrong."
        )
    else:
        prior_lines: list[str] = [
            f"This is debate round {round_number}. Review the complete prior round below, "
            "then either keep your position or change it.",
            "",
            "Prior round reviewer positions:",
        ]
        for vote in prior_round_votes:
            prior_lines.append(f"- {vote.reviewer}: `{vote.outcome}`")
            prior_lines.append(f"  Rationale: {vote.rationale}")
            if vote.rebuttal:
                prior_lines.append(f"  Rebuttal: {vote.rebuttal}")
            if vote.split_proposals:
                prior_lines.append("  Split proposals:")
                for proposal in vote.split_proposals:
                    prior_lines.append(f"  - {proposal}")
        if prior_round_agenda:
            prior_lines.append("")
            prior_lines.append("Orchestrator's round summary and agenda for this round:")
            prior_lines.extend(prior_round_agenda)
        round_context = "\n".join(prior_lines)
        rebuttal_rule = (
            "- `rebuttal` is required in debate rounds and must directly engage the prior "
            "round disagreement."
        )
        rebuttal_example = ',\n  "rebuttal": "I considered the scope objection, but the issue is narrow enough because the API boundary is already specified."'
    research_example = ""
    research_rules = ""
    if research_mode in {"required", "auto"}:
        example_status = "sourced" if research_mode == "required" else "not-needed"
        example_facts = (
            '[\n      {"fact": "Gemini CLI remains available for enterprise users as of'
            ' this week.", "source": "https://example.com/gemini-cli-notice"}\n    ]'
            if example_status == "sourced"
            else "[]"
        )
        research_example = (
            ',\n  "research": {\n'
            + f'    "status": "{example_status}",\n'
            + ('    "target": "solution-design",\n'
             '    "questions": ["What implementation strategy and guardrails best resolve this tradeoff?"],\n'
             if example_status == "sourced" else '')
            + f'    "sourced_facts": {example_facts}\n'
            + "  }"
        )
        research_rules = (
            "\n- The `research` object is required. `research.status` must be one of: "
            "`sourced`, `not-needed`, `unavailable`, `inconclusive`."
            "\n- `research.sourced_facts` must be non-empty when `research.status` is "
            "`sourced`; each entry needs a non-empty `fact` and `source`. Omit or use "
            "`[]` for other statuses."
            "\n- When research is active, include `research.target` and non-empty `research.questions` "
            "before the facts. Target must be one of `example-validation`, `solution-design`, "
            "`cost-latency`, `implementation-feasibility`, or `policy/legal/current-facts`."
        )
        if research_mode == "required":
            research_rules += (
                "\n- The research policy is `required`, so `research.status` must not "
                "be `not-needed`."
            )
    return f"""Evaluate GitHub issue #{issue_number} in {config.repo} and vote on whether it should be implemented.

Use this local checkout only to inspect context. Do not edit files, create a
branch, commit, push, or open a pull request during this evaluation.
{_issue_context_block(issue_context)}{prompt_support._memory_block(memory, config)}
{round_context}

{prior_evidence_index}

{_discuss_research_policy_block(research_mode)}

Vote on one of these outcomes:
- `implement` — the issue is well-defined and should be implemented as described.
- `do-not-implement` — the issue should not be implemented (duplicate, out of scope, won't fix, etc.).
- `needs-human` — the issue needs human clarification or decision before a technical verdict can be given.
- `split` — the issue is too broad and should be split into smaller focused sub-issues.

Respond using this mandatory structured JSON format:

{{
  "schema_version": 1,
  "kind": "discuss_review",
  "outcome": "implement",
  "rationale": "The feature is clearly scoped and fills a documented user need.",
  "split_proposals": []{rebuttal_example}{research_example}{evidence_example}
}}
<!-- AGENT_PLAN_STATE: approved -->
-- {reviewer_signature}

Rules:
- `outcome` must be exactly one of: `implement`, `do-not-implement`, `needs-human`, `split`.
- `rationale` is required and must be non-empty.
- `split_proposals` is required and must be non-empty when `outcome` is `split`; omit or use `[]` for other outcomes.
{rebuttal_rule}{analyzer_rules}{research_rules}
- {DISCUSS_EVIDENCE_PROMPT_RULES}
- The footer must always be `<!-- AGENT_PLAN_STATE: approved -->` regardless of your outcome.
- Do not include prose or code fences before the JSON object.
- Do not place your signature before the `AGENT_PLAN_STATE` footer.
- Your response must end with, in this exact order:

<!-- AGENT_PLAN_STATE: approved -->
-- {reviewer_signature}
"""


def build_discuss_semantic_comparison_prompt(
    issue_number: int, config: AgentLoopConfig, *, answers: Sequence[ParsedDiscussAnswer],
) -> str:
    """A bounded, advisory final-round comparator prompt (#528)."""
    answer_lines = "\n".join(f"- {item.reviewer}: {item.answer}" for item in answers)
    names = [item.reviewer for item in answers]
    return f"""Analyze only these completed final-round debater responses for GitHub issue #{issue_number} in {config.repo}; compare their answers semantically.

This is advisory only and must not create a debater consensus. Do not use web research, tools, repository inspection, or earlier discussion history. Do not decide unresolved product questions.

Final-round answers:
{answer_lines}

Return exactly this JSON object followed by the plan-state footer:
{{
  "schema_version": 1,
  "kind": "discuss_semantic_comparison",
  "classification": "equivalent",
  "shared_recommendation": "The common recommendation.",
  "remaining_decisions": [],
  "evidence": [{", ".join(json.dumps({'reviewer': name, 'supports': 'How this answer supports the classification.'}) for name in names)}]
}}
Rules: classification is exactly `equivalent`, `compatible_with_residual_decisions`, or `material_conflict`; equivalent has no remaining decisions; compatible has at least one. Evidence must contain exactly one non-empty entry for every listed reviewer.
<!-- AGENT_PLAN_STATE: approved -->
-- {agent_signature(config.discuss_analyzer, config) if config.discuss_analyzer else 'Analyzer'}
"""


def build_discuss_answer_confirmation_prompt(
    issue_number: int, config: AgentLoopConfig, *, reviewer: AgentName,
    shared_recommendation: str, remaining_decisions: Sequence[str],
) -> str:
    signature = agent_signature(reviewer, config, role="reviewer")
    decisions = "\n".join(f"- {item}" for item in remaining_decisions)
    return f"""Confirm or refine an advisory semantic comparison for GitHub issue #{issue_number}.

The comparator is not authoritative. Proposed canonical recommendation:
{shared_recommendation}

Residual decisions:
{decisions}

Do not research, use tools, or inspect the repository. Reply with exactly:
{{
  "schema_version": 1,
  "kind": "discuss_answer_confirmation",
  "reviewer": "{agent_display_name(reviewer)}",
  "decision": "confirm",
  "rationale": "Why the canonical recommendation is acceptable."
}}
For `confirm`, omit `answer`. For `refine`, include a non-empty replacement `answer`. The run converges only if every effective answer is identical after whitespace/case normalization.
<!-- AGENT_PLAN_STATE: approved -->
-- {signature}
"""


def build_triage_prompt(
    issue_context: IssueContext,
    config: AgentLoopConfig,
    *,
    agent: AgentName,
    signals_block: str,
    similar_block: str,
    signal_names: Sequence[str],
) -> str:
    """The advisory route-triage prompt (#1434).

    The deterministic signals and the retrieved outcome rows are computed by
    code; the model only reads them.  The answer never selects the route.
    """
    signature = agent_signature(agent, config, role="reviewer")
    names = ", ".join(f"`{name}`" for name in signal_names)
    return f"""Triage GitHub issue #{issue_context.number} in {config.repo} before an agent-loop run: recommend which route the work should take.

This is advisory only. The operator already chose the route, and this run continues with that route whatever you answer. Do not edit the issue, post comments, create branches, or change files. You may read the repository checkout to judge whether the change is local and its tests are specified.

Routes:
- `discuss-first`: open design questions (for example "how should ..."), edge-case lists without closed acceptance criteria, competing designs or policy choices, or a prior stalled plan for a similar subject.
- `direct`: the fix and its tests are specified and the change is local.
- `plan-first`: anything else. Set `unsure` to true when you are not confident; an unsure answer is reported as plan-first.

{format_issue_context(issue_context)}

Deterministic signals computed from the issue text and similar past issues:
{signals_block}

Similar past issues from this repository, with their measured outcomes:
{similar_block}

{prompt_support._architecture_context_block(config)}
Return exactly one JSON object and nothing else before the signature:
{{
  "schema_version": 1,
  "kind": "issue_triage",
  "route": "plan-first",
  "unsure": false,
  "reasons": [{{"signal": "open-design-question", "explanation": "Why this signal supports the route."}}]
}}
Rules: `route` is exactly one of `discuss-first`, `plan-first` or `direct`. `reasons` holds 1 to 8 entries; each names one signal from: {names}. Use `code-context` for a reason drawn from reading the code or architecture docs, and `no-signal` when no listed signal applies. Each explanation is plain text of at most 600 characters.
-- {signature}
"""
