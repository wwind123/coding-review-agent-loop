"""Protocol tests extracted from test_agent_loop.py (lines 2016–4430).

Tests for parse_agent_state, parse_plan_state, parse_review, parse_plan_review,
structured response parsing and validation, and related protocol functions.
"""

from coding_review_agent_loop import protocol_risk as _risk_owner
import dataclasses
import json

import pytest

from coding_review_agent_loop.cli import (
    AgentLoopError,
    parse_agent_state,
)
from coding_review_agent_loop.pr_loop import HUMAN_REQUIREMENTS_ACK_ITEM_ID, _validate_coder_followup_response, _validate_review_response
from coding_review_agent_loop.comment_rendering import _review_freeform_summary_text
from coding_review_agent_loop.response_validation import _validate_issue_implementation_response, _validate_plan_revision_response
from coding_review_agent_loop.plan_first_loop import _validate_plan_review_response
from coding_review_agent_loop.protocol import (
    signed_human_requirement_rejection,
    ApprovedFollowup,
    StructuredIssueImplementation,
    DeferredStage,
    _extract_structured_coder_followup_payload,
    _extract_structured_plan_review_payload,
    _extract_structured_plan_revision_payload,
    validate_structured_task_result,
    _extract_structured_pr_review_payload,
    parse_agent_unavailable,
    parse_approved_followups,
    parse_historical_structured_issue_implementation,
    parse_pr_review,
    parse_plan_item_dispositions,
    parse_plan_review,
    parse_plan_review_items,
    parse_plan_state,
    parse_structured_plan_review,
    parse_structured_pr_review,
    parse_review,
    parse_non_blocking_followups,
    parse_signed_human_requirement_body,
    parse_unresolved_item_dispositions,
    ReviewItemDisposition,
    validate_structured_issue_implementation,
    UnresolvedReviewItem,
    validate_human_requirements_acknowledgement,
    validate_structured_coder_followup,
    validate_structured_human_requirements_acknowledgement,
    validate_structured_plan_state,
    validate_structured_plan_revision,
    sanitize_architecture_impact,
)
from coding_review_agent_loop.protocol_risk import (
    parse_risk_test_matrix,
    parse_risk_test_matrix_changes,
    RISK_MATRIX_MAX_LIST_ITEMS,
    RISK_TEST_MATRIX_CHANGE_KEYS,
    RISK_TEST_MATRIX_REQUIRED_KEYS,
    RISK_TEST_MATRIX_ROW_KEYS,
    risk_test_matrix_prompt_examples,
    semantic_risk_claim_schema_text,
)
from coding_review_agent_loop.protocol_discuss_types import (
    DISCUSS_SYNTHESIS_MAX_ENTRIES,
    DISCUSS_SYNTHESIS_MAX_TEXT_BYTES,
    DISCUSS_ANALYZER_FRAMING_VALUES,
    DISCUSS_OUTCOME_VALUES,
    DISCUSS_RESEARCH_STATUS_VALUES,
    DiscussAgendaDisagreement,
    DiscussUnresolvedItem,
    DiscussSourcedFact,
    ParsedDiscussAgenda,
    ParsedDiscussReview,
)
from coding_review_agent_loop.protocol_discuss import (
    parse_canonical_discuss_round_synthesis,
    parse_structured_discuss_final_synthesis,
    parse_structured_discuss_round_synthesis,
    serialize_discuss_final_synthesis,
    serialize_discuss_round_synthesis,
    parse_structured_discuss_agenda,
    parse_structured_discuss_answer,
    parse_legacy_structured_discuss_answer,
    parse_structured_discuss_review,
    validate_structured_discuss_agenda,
    validate_structured_discuss_answer,
    validate_structured_discuss_review,
)
from coding_review_agent_loop.protocol_common import (
    _expect_string_list,
    normalize_response_file_structured_text,
    parse_human_requirements_acknowledgement,
)


def _issue_implementation_text(**overrides):
    payload = {
        "schema_version": 1,
        "kind": "issue_implementation",
        "state": "blocking",
        "summary": "Implemented the change.",
        "pr_number": None,
        "human_requirements": {
            "addressed_ids": [],
            "checked_discussion_directly": False,
        },
        "human_requirement_dispositions": [],
        "tests_run": None,
    }
    payload.update(overrides)
    return json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- Coder"


@pytest.mark.parametrize("name", ["StructuredPrReview", "StructuredPlanReview"])
def test_removed_legacy_review_carriers_stay_absent(name):
    # ParsedReview and ParsedPlanReview are the only live review carriers;
    # the uninstantiated legacy carriers were removed in #928.
    from coding_review_agent_loop import protocol

    assert not hasattr(protocol, name)


def test_issue_implementation_protocol_accepts_null_pr_and_nullable_tests():
    parsed = validate_structured_issue_implementation(_issue_implementation_text())

    assert parsed is not None
    assert parsed.pr_number is None
    assert parsed.tests_run is None


def test_issue_implementation_protocol_accepts_positive_pr_beside_blocked_requirement():
    """A PR beside a blocked signed requirement is a valid handoff (#2120)."""
    from coding_review_agent_loop.github import HumanReviewRequirement

    requirement = HumanReviewRequirement(
        source_type="Issue comment",
        author="maintainer",
        created_at="2026-01-01T00:00:00Z",
        url="https://example.test/issue-comment",
        body="Preserve the integration.",
    )
    text = _issue_implementation_text(
        summary="PR 77 exists, but the signed requirement is blocked.",
        pr_number=77,
        human_requirement_dispositions=[
            {
                "requirement_id": requirement.requirement_id,
                "disposition": "blocked",
                "evidence": "The required integration is unavailable.",
            }
        ],
    )
    result = _validate_issue_implementation_response(
        text,
        human_requirements=(requirement,), architecture_status_mode="legacy",
    )

    assert isinstance(result, StructuredIssueImplementation)
    assert result.pr_number == 77
    assert result.human_requirement_dispositions[0].disposition == "blocked"
    assert result.human_requirement_dispositions[0].evidence.endswith("unavailable.")


def test_issue_implementation_protocol_rejects_wrong_footer_state():
    text = _issue_implementation_text().replace(
        "<!-- AGENT_STATE: blocking -->", "<!-- AGENT_STATE: approved -->"
    )

    with pytest.raises(AgentLoopError, match="footer AGENT_STATE"):
        validate_structured_issue_implementation(text)


def _discuss_answer_text(payload: dict) -> str:
    return json.dumps({"schema_version": 1, "kind": "discuss_answer", **payload}) + (
        "\n<!-- AGENT_PLAN_STATE: approved -->\n-- Reviewer"
    )


def test_discuss_answer_parser_requires_answer_fields_and_is_mode_isolated():
    parsed = validate_structured_discuss_answer(
        _discuss_answer_text({
            "position": "answer",
            "answer": "Use an adapter.",
            "rationale": "It preserves a replaceable boundary.",
            "confidence": "high",
            "unresolved_items": [],
        }),
        reviewer="Reviewer",
    )
    assert parsed.answer == "Use an adapter."
    with pytest.raises(AgentLoopError, match="answer is required"):
        validate_structured_discuss_answer(
            _discuss_answer_text({
                "position": "answer", "rationale": "Reason", "confidence": "medium",
                "unresolved_items": [],
            }),
            reviewer="Reviewer",
        )
    with pytest.raises(AgentLoopError, match="kind mismatch"):
        parse_structured_discuss_answer(
            json.dumps({
                "schema_version": 1, "kind": "discuss_review", "outcome": "implement",
                "rationale": "Reason",
            }) + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- Reviewer",
            reviewer="Reviewer",
        )


def test_discuss_answer_parser_enforces_escalation_rebuttal_research_and_analyzer_rules():
    with pytest.raises(AgentLoopError, match="human-decision"):
        validate_structured_discuss_answer(
            _discuss_answer_text({
                "position": "needs-human", "rationale": "Blocked", "confidence": "low",
                "unresolved_items": [],
            }),
            reviewer="Reviewer",
        )
    with pytest.raises(AgentLoopError, match="rebuttal is required"):
        validate_structured_discuss_answer(
            _discuss_answer_text({
                "position": "answer", "answer": "Use an adapter.", "rationale": "Reason",
                "confidence": "medium", "unresolved_items": [],
            }),
            reviewer="Reviewer", round_number=2,
        )
    base = {
        "position": "answer", "answer": "Use an adapter.", "rationale": "Reason",
        "confidence": "medium", "unresolved_items": [], "analyzer_framing": "accurate",
        "rebuttal": "Addressed the objection.",
        "research": {"status": "sourced", "sourced_facts": [{"fact": "Fact", "source": "https://example.test"}]},
    }
    parsed = validate_structured_discuss_answer(
        _discuss_answer_text(base), reviewer="Reviewer", round_number=2, research_mode="required"
    )
    assert parsed.research_status == "sourced"
    intent = {**base, "research": {**base["research"], "target": "cost-latency", "questions": ["What latency cost applies?"]}}
    parsed_intent = validate_structured_discuss_answer(
        _discuss_answer_text(intent), reviewer="Reviewer", round_number=2, research_mode="required"
    )
    assert parsed_intent.research_target == "cost-latency"
    assert parsed_intent.research_questions == ("What latency cost applies?",)
    with pytest.raises(AgentLoopError, match="framing_note requires"):
        validate_structured_discuss_answer(
            _discuss_answer_text({**base, "analyzer_framing": None, "framing_note": "note"}),
            reviewer="Reviewer",
        )
    with pytest.raises(AgentLoopError, match="research.*required"):
        validate_structured_discuss_answer(
            _discuss_answer_text({k: v for k, v in base.items() if k != "research"}),
            reviewer="Reviewer", research_mode="required",
        )


def test_discuss_answer_classifies_items_strictly_and_keeps_material_answers_valid():
    material_answer = _discuss_answer_text({
        "position": "answer", "answer": "Use the existing API.", "rationale": "It is compatible.",
        "confidence": "medium", "unresolved_items": [
            {"status": "blocker", "text": "Verify the capability before rollout."},
            {"status": "human-decision", "text": "Choose the supported product tier."},
            {"status": "follow-up", "text": "Refresh the pricing appendix."},
        ],
    })
    parsed = validate_structured_discuss_answer(material_answer, reviewer="Reviewer")
    assert parsed.unresolved_items == (
        DiscussUnresolvedItem("blocker", "Verify the capability before rollout."),
        DiscussUnresolvedItem("human-decision", "Choose the supported product tier."),
        DiscussUnresolvedItem("follow-up", "Refresh the pricing appendix."),
    )
    for bad_item in (
        {"status": "unknown", "text": "Question"},
        {"status": "blocker", "text": "   "},
        {"status": "blocker", "text": "Question", "extra": True},
    ):
        with pytest.raises(AgentLoopError):
            validate_structured_discuss_answer(_discuss_answer_text({
                "position": "answer", "answer": "Answer", "rationale": "Reason",
                "confidence": "medium", "unresolved_items": [bad_item],
            }), reviewer="Reviewer")
    with pytest.raises(AgentLoopError, match="unknown field"):
        validate_structured_discuss_answer(_discuss_answer_text({
            "position": "answer", "answer": "Answer", "rationale": "Reason",
            "confidence": "medium", "unresolved_items": [], "open_questions": [],
        }), reviewer="Reviewer")


def test_discuss_answer_needs_human_contract_and_legacy_decoder_are_isolated():
    with pytest.raises(AgentLoopError, match="must be omitted"):
        validate_structured_discuss_answer(_discuss_answer_text({
            "position": "needs-human", "answer": "Do it", "rationale": "Reason",
            "confidence": "low", "unresolved_items": [
                {"status": "human-decision", "text": "Choose a policy."},
            ],
        }), reviewer="Reviewer")
    legacy = _discuss_answer_text({
        "position": "answer", "answer": "Use an API.", "rationale": "Reason",
        "confidence": "medium", "open_questions": ["Verify availability."],
    })
    with pytest.raises(AgentLoopError, match="unresolved_items"):
        validate_structured_discuss_answer(legacy, reviewer="Reviewer")
    decoded = parse_legacy_structured_discuss_answer(legacy, reviewer="Reviewer")
    assert decoded and decoded.unresolved_items == (
        DiscussUnresolvedItem("blocker", "Verify availability."),
    )
from coding_review_agent_loop.agents.gemini import PUBLIC_RESPONSE_MARKER
from coding_review_agent_loop.errors import (
    NonRepairableEvidenceRejection,
    UnknownPriorItemDispositionError,
)
from coding_review_agent_loop.discuss_loop import _detect_discuss_consensus
from coding_review_agent_loop.agent_failure import _decode_public_response_json_prefix, _failure_category, _is_transient_public_response
from coding_review_agent_loop.panel_evidence import _plan_subject
from coding_review_agent_loop.plan_first_loop import render_canonical_plan_revision
from coding_review_agent_loop.protocol_common import (
    HUMAN_REQUIREMENTS_ADDRESSED_MARKER,
)
from coding_review_agent_loop.protocol import (
    HUMAN_REQUIREMENTS_DIRECT_DISCUSSION_ACK,
)

from agent_loop_helpers import (
    FakeRunner,
    _DEFAULT_ARCHITECTURE_IMPACT,
    blocking_issues,
    make_config,
    prior_item_dispositions,
    prior_plan_item_dispositions,
    structured_coder_followup,
    structured_plan_review,
    structured_plan_revision,
    structured_plan_state,
    structured_pr_review,
)


def test_parse_agent_state_accepts_html_marker():
    assert parse_agent_state("looks fine\n<!-- AGENT_STATE: approved -->") == "approved"
    assert parse_agent_state("needs work\n<!-- agent_state: BLOCKING -->") == "blocking"


def test_parse_agent_state_uses_last_marker_as_authoritative():
    text = """
    Quoting earlier review: <!-- AGENT_STATE: blocking -->

    Final decision:
    <!-- AGENT_STATE: approved -->
    """
    assert parse_agent_state(text) == "approved"


def test_parse_agent_state_requires_marker():
    with pytest.raises(AgentLoopError):
        parse_agent_state("LGTM")


def test_parse_plan_state_uses_last_marker_as_authoritative():
    text = """
    Quoting earlier plan review: <!-- AGENT_PLAN_STATE: blocking -->

    Final decision:
    <!-- AGENT_PLAN_STATE: approved -->
    """
    assert parse_plan_state(text) == "approved"


def test_parse_plan_state_requires_plan_marker():
    with pytest.raises(AgentLoopError):
        parse_plan_state("<!-- AGENT_STATE: approved -->")


def test_parse_signed_human_requirement_body_extracts_text_before_signature():
    body = parse_signed_human_requirement_body(
        "Please use the absolute URL.\n\n-- Human Reviewer\n\n"
    )

    assert body == "Please use the absolute URL."


def test_parse_signed_human_requirement_body_rejects_trailing_text_after_signature():
    """#2028: the human signature must be the last non-blank line."""
    text = "Please use the absolute URL.\n\n-- Human Reviewer\n\nExtra text."
    assert parse_signed_human_requirement_body(text) is None
    assert signed_human_requirement_rejection(text) == (
        "content follows the standalone -- Human Reviewer signature"
    )


_ISSUE_2028_REPRO = (
    "## Fix summary\nDo X and merge.\n-- Human Reviewer\nMore text.\n"
    "<!-- AGENT_STATE: blocking -->\n-- Claude (coder)"
)


@pytest.mark.parametrize(
    "text,reason",
    [
        (_ISSUE_2028_REPRO, "content follows the standalone -- Human Reviewer signature"),
        ("Do X.\n```\n-- Human Reviewer\n```", "content follows the standalone -- Human Reviewer signature"),
        ("Do X.\n-- Human Reviewer\n-- Human Reviewer", "the comment carries more than one human signature line"),
        ("Do X.\n-- OpenAI Codex\nDo Y.\n-- Human Reviewer", "the comment carries an agent or tool signature line"),
        ("Do X. <!-- note -->\n-- Human Reviewer", "the comment carries a reserved protocol marker or record span"),
        ("Do X.\n<!-- AGENT_STATE: approved -->\n-- Human Reviewer", "the comment carries a reserved protocol marker or record span"),
    ],
    ids=["issue-repro", "fenced-signature", "two-human", "agent-earlier", "html-comment", "marker"],
)
def test_parse_signed_human_requirement_body_enforces_last_line_shape(text, reason):
    assert parse_signed_human_requirement_body(text) is None
    assert signed_human_requirement_rejection(text) == reason


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Do X.\r\n\r\n-- Human Reviewer\r\n", "Do X."),
        ("Do X.\n\n-- Human Reviewer\n\n\n", "Do X."),
        ("Do X.\n    -- Human Reviewer", "Do X."),
        ('Override:\n\n```json\n{"kind": "x"}\n```\n-- Human Reviewer', 'Override:\n\n```json\n{"kind": "x"}\n```'),
    ],
    ids=["crlf", "trailing-blank-lines", "indented", "closed-fence-then-signature"],
)
def test_parse_signed_human_requirement_body_admits_well_shaped_bodies(text, expected):
    assert parse_signed_human_requirement_body(text) == expected
    assert signed_human_requirement_rejection(text) is None


@pytest.mark.parametrize(
    "text",
    ["-- Human Reviewer", "\n-- Human Reviewer\ntrailing text", "No signature here.", "", None],
    ids=["signature-only", "empty-prefix-trailing", "unsigned", "empty", "none"],
)
def test_signed_human_requirement_rejection_ignores_unsigned_and_empty_prefix(text):
    assert parse_signed_human_requirement_body(text) is None
    assert signed_human_requirement_rejection(text) is None


def test_plain_human_comment_keeps_its_body_and_requirement_id():
    """`plain-human-admitted`: a well-shaped body yields the same text and hr-ID as before."""
    from coding_review_agent_loop.github import HumanReviewRequirement, human_requirement_id

    raw = "Please rename the helper.\n\n-- Human Reviewer"
    body = parse_signed_human_requirement_body(raw)
    assert body == "Please rename the helper."
    assert signed_human_requirement_rejection(raw) is None
    requirement = HumanReviewRequirement(
        source_type="PR comment", author="maintainer", created_at="2026-09-01T00:00:00Z",
        url="https://github.com/OWNER/REPO/pull/77#issuecomment-1", body=body,
    )
    # Pinned from the pre-#2028 parser output for the same comment.
    assert human_requirement_id(requirement) == (
        "hr-5a4cc3b429a5559c886453c721a4ee3dc9322c6c46663744f262dc681bffcd42"
    )


@pytest.mark.parametrize(
    "signature",
    [
        "-- Human Reviewer",
        "  -- Human Reviewer  ",
        "-- human reviewer",
        "-- HUMAN REVIEWER",
    ],
)
def test_parse_signed_human_requirement_body_accepts_standalone_signature_variants(signature):
    assert parse_signed_human_requirement_body(f"Required change.\n{signature}\n") == "Required change."


@pytest.mark.parametrize(
    "signature",
    [
        "-- OpenAI Codex",
        "-- Anthropic Claude",
        "-- Google Gemini",
        "-- coding-review-agent-loop",
        "Inline text -- Human Reviewer",
    ],
)
def test_parse_signed_human_requirement_body_rejects_agent_and_non_standalone_signatures(
    signature,
):
    assert parse_signed_human_requirement_body(f"Comment body.\n{signature}\n") is None


def test_parse_non_blocking_followups_extracts_bullets_only_from_section():
    review = """
    Looks good.

    ### Non-blocking follow-ups
    - Add `.agent-loop/` to `.gitignore`.
    1. Add regression coverage for stale memory refresh.
       Include multiple reviewers.

    ### Notes
    - This is not a follow-up.

    <!-- AGENT_STATE: approved -->
    -- OpenAI Codex
    """

    followups = parse_non_blocking_followups(review, reviewer="OpenAI Codex")

    assert [(item.reviewer, item.text) for item in followups] == [
        ("OpenAI Codex", "Add `.agent-loop/` to `.gitignore`."),
        (
            "OpenAI Codex",
            "Add regression coverage for stale memory refresh. Include multiple reviewers.",
        ),
    ]


def test_parse_approved_followups_extracts_same_pr_and_future_independently():
    review = """
    LGTM with cleanup.

    ### Same-PR follow-ups
    - Rename the helper for clarity.
      Keep the public behavior unchanged.

    ### Future follow-ups
    1. Add an integration fixture later.

    ### Non-blocking follow-ups
    - Legacy future item.

    <!-- AGENT_STATE: approved -->
    -- OpenAI Codex
    """

    followups = parse_approved_followups(review, reviewer="OpenAI Codex")

    assert isinstance(followups.same_pr, tuple)
    assert isinstance(followups.future, tuple)
    assert [(item.reviewer, item.text) for item in followups.same_pr] == [
        ("OpenAI Codex", "Rename the helper for clarity. Keep the public behavior unchanged.")
    ]
    assert [(item.reviewer, item.text) for item in followups.future] == [
        ("OpenAI Codex", "Add an integration fixture later."),
        ("OpenAI Codex", "Legacy future item."),
    ]


def test_parse_approved_followups_accepts_trailing_colons_on_headings():
    review = """
    LGTM with follow-ups.

    ### Same-PR follow-ups:
    - Rename the helper for clarity.

    ### Future follow-ups:
    - Add an integration fixture later.

    ### Non-blocking follow-ups:
    - Legacy future item.

    <!-- AGENT_STATE: approved -->
    -- Google Gemini
    """

    followups = parse_approved_followups(review, reviewer="Gemini")

    assert [(item.reviewer, item.text) for item in followups.same_pr] == [
        ("Gemini", "Rename the helper for clarity.")
    ]
    assert [(item.reviewer, item.text) for item in followups.future] == [
        ("Gemini", "Add an integration fixture later."),
        ("Gemini", "Legacy future item."),
    ]


@pytest.mark.parametrize(
    ("same_pr_heading", "future_heading", "legacy_heading"),
    [
        (
            "### **Same-PR follow-ups**",
            "### **Future follow-ups**",
            "### **Non-blocking follow-ups**",
        ),
        (
            "### **Same-PR follow-ups**:",
            "### **Future follow-ups.**",
            "### **Non-blocking follow-ups:**",
        ),
        (
            "### Same-PR follow-ups.",
            "### Future follow-ups.",
            "### Non-blocking follow-ups.",
        ),
    ],
)
def test_parse_approved_followups_accepts_common_markdown_heading_variants(
    same_pr_heading, future_heading, legacy_heading
):
    review = f"""
    LGTM with follow-ups.

    {same_pr_heading}
    - Rename the helper for clarity.

    {future_heading}
    - Add an integration fixture later.

    {legacy_heading}
    - Legacy future item.

    <!-- AGENT_STATE: approved -->
    -- Google Gemini
    """

    followups = parse_approved_followups(review, reviewer="Gemini")

    assert [(item.reviewer, item.text) for item in followups.same_pr] == [
        ("Gemini", "Rename the helper for clarity.")
    ]
    assert [(item.reviewer, item.text) for item in followups.future] == [
        ("Gemini", "Add an integration fixture later."),
        ("Gemini", "Legacy future item."),
    ]


def test_parse_approved_followups_stops_at_unrelated_bold_heading():
    review = """
    LGTM with follow-ups.

    ### Future follow-ups
    - Add an integration fixture later.

    ### **Notes**
    - This is not a follow-up.

    <!-- AGENT_STATE: approved -->
    -- Google Gemini
    """

    followups = parse_approved_followups(review, reviewer="Gemini")

    assert [(item.reviewer, item.text) for item in followups.future] == [
        ("Gemini", "Add an integration fixture later."),
    ]


def test_parse_approved_followups_extracts_bullets_and_prose_paragraphs():
    bullet_review = """
    Codex approves final pass.

    ### Future follow-ups
    - Refine token estimation for large review prompts.

    <!-- AGENT_STATE: approved -->
    -- OpenAI Codex
    """
    prose_review = """
    Claude approves final pass.

    ### Future follow-ups
    The `_parse_gemini_output` helper is dead production code and could be removed
    in a future cleanup.

    ### Same-PR follow-ups
    Rename the helper in this PR before merge.
    Keep the behavior unchanged.

    ### Notes
    This note is outside the follow-up sections.

    <!-- AGENT_STATE: approved -->
    -- Anthropic Claude
    """

    bullet_followups = parse_approved_followups(bullet_review, reviewer="Codex")
    prose_followups = parse_approved_followups(prose_review, reviewer="Claude")

    assert [(item.reviewer, item.text) for item in bullet_followups.future] == [
        ("Codex", "Refine token estimation for large review prompts."),
    ]
    assert [(item.reviewer, item.text) for item in prose_followups.future] == [
        (
            "Claude",
            "The `_parse_gemini_output` helper is dead production code and could be removed in a future cleanup.",
        ),
    ]
    assert [(item.reviewer, item.text) for item in prose_followups.same_pr] == [
        ("Claude", "Rename the helper in this PR before merge. Keep the behavior unchanged."),
    ]


def test_parse_approved_followups_keeps_multiline_markdown_finding_as_one_item():
    review = """
    Still blocked.

    ### Same-PR follow-ups
    #### Normalize `_plan_subject` whitespace handling

    Keep the helper from creating distinct round subjects for leading/trailing
    whitespace-only differences.

    ```python
    assert _plan_subject("x") == _plan_subject(" x ")
    ```

    The implementation should preserve the current hash format.

    ---

    #### Harden `_decode_round_metadata` exception handling

    Invalid base64 and invalid JSON should still become `AgentLoopError`
    consistently.

    ### Notes
    CI note outside the section.

    <!-- AGENT_STATE: blocking -->
    -- Anthropic Claude
    """

    followups = parse_approved_followups(review, reviewer="Anthropic Claude")

    assert [(item.reviewer, item.text) for item in followups.same_pr] == [
        (
            "Anthropic Claude",
            "\n".join(
                [
                    "#### Normalize `_plan_subject` whitespace handling",
                    "",
                    "Keep the helper from creating distinct round subjects for leading/trailing whitespace-only differences.",
                    "",
                    "```python",
                    'assert _plan_subject("x") == _plan_subject(" x ")',
                    "```",
                    "",
                    "The implementation should preserve the current hash format.",
                ]
            ),
        ),
        (
            "Anthropic Claude",
            "\n".join(
                [
                    "#### Harden `_decode_round_metadata` exception handling",
                    "",
                    "Invalid base64 and invalid JSON should still become `AgentLoopError` consistently.",
                ]
            ),
        ),
    ]


@pytest.mark.parametrize(
    "placeholder",
    [
        "None",
        "none.",
        "(none)",
        "(n/a)",
        "N/A",
        "No follow-ups",
        "No same-PR follow-ups.",
        "No future follow-ups",
    ],
)
def test_parse_approved_followups_ignores_empty_placeholders(placeholder):
    review = f"""
    LGTM.

    ### Same-PR follow-ups
    - {placeholder}

    ### Future follow-ups
    - {placeholder}

    <!-- AGENT_STATE: approved -->
    -- Google Gemini
    """

    followups = parse_approved_followups(review, reviewer="Gemini")

    assert followups.same_pr == ()
    assert followups.future == ()


def test_parse_approved_followups_ignores_prose_empty_placeholders():
    review = """
    LGTM.

    ### Same-PR follow-ups
    No same-PR follow-ups.

    ### Future follow-ups
    None

    ### Notes
    This sentence should not be captured.

    <!-- AGENT_STATE: approved -->
    -- Google Gemini
    """

    followups = parse_approved_followups(review, reviewer="Gemini")

    assert followups.same_pr == ()
    assert followups.future == ()


def test_parse_plan_review_items_extracts_structured_sections():
    review = """
    Plan looks sound with one required revision.

    ### Blocking plan issues
    - Cover how the plan avoids mixing `AGENT_STATE` and `AGENT_PLAN_STATE`.

    ### Same-plan follow-ups
    - Mention the exact docs pages to update.

    ### Future follow-ups
    - Consider a later helper to unify plan and PR disposition rendering.

    <!-- AGENT_PLAN_STATE: approved -->
    -- OpenAI Codex
    """

    items = parse_plan_review_items(review, reviewer="OpenAI Codex")

    assert [(item.reviewer, item.text) for item in items.blocking] == [
        (
            "OpenAI Codex",
            "Cover how the plan avoids mixing `AGENT_STATE` and `AGENT_PLAN_STATE`.",
        )
    ]
    assert [(item.reviewer, item.text) for item in items.same_plan] == [
        ("OpenAI Codex", "Mention the exact docs pages to update.")
    ]
    assert [(item.reviewer, item.text) for item in items.future] == [
        (
            "OpenAI Codex",
            "Consider a later helper to unify plan and PR disposition rendering.",
        )
    ]


def test_parse_plan_review_items_keeps_multiline_markdown_blocking_item_as_one_entry():
    review = """
    Plan needs one revision.

    ### Blocking plan issues
    #### Preserve multiline review items during tracking

    Do not split one reviewer-authored finding into separate ledger entries for
    paragraphs or code blocks.

    ```text
    item-2: heading
    item-3: paragraph
    ```

    ### Same-plan follow-ups
    - Mention the regression shape in the implementation plan.

    <!-- AGENT_PLAN_STATE: blocking -->
    -- OpenAI Codex
    """

    items = parse_plan_review_items(review, reviewer="OpenAI Codex")

    assert [(item.reviewer, item.text) for item in items.blocking] == [
        (
            "OpenAI Codex",
            "\n".join(
                [
                    "#### Preserve multiline review items during tracking",
                    "",
                    "Do not split one reviewer-authored finding into separate ledger entries for paragraphs or code blocks.",
                    "",
                    "```text",
                    "item-2: heading",
                    "item-3: paragraph",
                    "```",
                ]
            ),
        )
    ]


@pytest.mark.parametrize(
    "placeholder",
    [
        "None",
        "(none)",
        "(n/a)",
        "No blocking plan issues.",
        "No same-plan follow-ups",
        "No future follow-ups.",
    ],
)
def test_parse_plan_review_items_ignores_empty_placeholders(placeholder):
    review = f"""
    Looks good.

    ### Blocking plan issues
    - {placeholder}

    ### Same-plan follow-ups
    {placeholder}

    ### Future follow-ups
    - {placeholder}

    <!-- AGENT_PLAN_STATE: approved -->
    -- Google Gemini
    """

    items = parse_plan_review_items(review, reviewer="Gemini")

    assert items.blocking == ()
    assert items.same_plan == ()
    assert items.future == ()


def test_parse_plan_item_dispositions_extracts_same_plan_status():
    review = """
    Approved after the latest revision.

    ### Prior unresolved plan item dispositions
    - [item-1] resolved
    - [item-2] still blocking
    - [item-3] same-plan
    - [item-4] future follow-up: okay to track separately now

    <!-- AGENT_PLAN_STATE: approved -->
    -- OpenAI Codex
    """

    dispositions = parse_plan_item_dispositions(review, reviewer="OpenAI Codex")

    assert [(item.item_id, item.disposition, item.note) for item in dispositions] == [
        ("item-1", "resolved", None),
        ("item-2", "blocking", None),
        ("item-3", "same-plan", None),
        ("item-4", "future", "okay to track separately now"),
    ]


def test_parse_plan_item_dispositions_accepts_enriched_labels_with_trailing_arrow():
    review = """
    Approved after the latest revision.

    ### Prior unresolved plan item dispositions
    - [item-1] Same-plan follow-up from Google Gemini, round 1: keep the exact wording distinct -> same-plan: still need the mixed-reviewer case
    - [item-2] Blocking issue from OpenAI Codex, round 1: preserve public labels -> resolved

    <!-- AGENT_PLAN_STATE: blocking -->
    -- Anthropic Claude
    """

    dispositions = parse_plan_item_dispositions(review, reviewer="Anthropic Claude")

    assert [(item.item_id, item.disposition, item.note) for item in dispositions] == [
        ("item-1", "same-plan", "still need the mixed-reviewer case"),
        ("item-2", "resolved", None),
    ]


@pytest.mark.parametrize(
    "line",
    [
        "[item-1] same-plan: none",
        "[item-1] same-plan: N/A",
        "[item-1] same-plan: no same-plan follow-ups",
        "[item-1] still blocking: none",
        "[item-1] still blocking: no blocking plan issues",
        "[item-1] future follow-up: none",
        "[item-1] future follow-up: no future follow-ups",
    ],
)
def test_parse_plan_item_dispositions_rejects_contradictory_active_notes(line):
    review = (
        "Approved after the latest revision."
        + prior_plan_item_dispositions(line)
        + "\n\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="use `resolved` when nothing remains"):
        parse_plan_item_dispositions(review, reviewer="OpenAI Codex")


@pytest.mark.parametrize("line", ["[item-1] same-plan:", "[item-1] still blocking:"])
def test_parse_plan_item_dispositions_rejects_trailing_colon_syntax(line):
    review = (
        "Approved after the latest revision."
        + prior_plan_item_dispositions(line)
        + "\n\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="Invalid prior unresolved plan item disposition"):
        parse_plan_item_dispositions(review, reviewer="OpenAI Codex")


def test_parse_plan_item_dispositions_allows_resolved_none_and_substantive_same_plan():
    review = """
    Approved after the latest revision.
    """
    review += prior_plan_item_dispositions(
        "[item-1] resolved: none",
        "[item-2] same-plan: still need the mixed-reviewer case",
    )
    review += "\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"

    dispositions = parse_plan_item_dispositions(review, reviewer="OpenAI Codex")

    assert [(item.item_id, item.disposition, item.note) for item in dispositions] == [
        ("item-1", "resolved", "none"),
        ("item-2", "same-plan", "still need the mixed-reviewer case"),
    ]


def test_parse_plan_item_dispositions_ignores_parenthesized_empty_placeholders():
    review = """
    Approved after the latest revision.

    ### Prior unresolved plan item dispositions
    - (none)
    - (n/a)

    <!-- AGENT_PLAN_STATE: approved -->
    -- OpenAI Codex
    """

    assert parse_plan_item_dispositions(review, reviewer="OpenAI Codex") == ()


def test_parse_plan_review_keeps_future_followups_in_blocking_reviews():
    review = structured_plan_review(
        state="blocking",
        summary="Still blocked.",
        blocking_plan_issues=["Need clearer rollback coverage."],
        future_followups=["Do this later."],
    )

    result = parse_plan_review(review, reviewer="OpenAI Codex")
    assert [item.text for item in result.items.future] == ["Do this later."]
    assert result.items.blocking  # blocking item survives


def test_parse_plan_review_accepts_future_disposition_in_blocking_reviews():
    # Issue #1389: a carried off-scope blocker may be downgraded to `future`
    # while the review still blocks on another issue.
    review = structured_plan_review(
        state="blocking",
        summary="Still blocked.",
        blocking_plan_issues=["Need clearer rollback coverage."],
        prior_plan_item_dispositions=[
            {"item_id": "item-1", "disposition": "future", "note": "Outside this issue's scope."}
        ],
    )

    result = parse_plan_review(review, reviewer="OpenAI Codex")
    assert result.state == "blocking"
    assert [(item.item_id, item.disposition) for item in result.dispositions] == [("item-1", "future")]
    assert result.items.blocking


def test_parse_structured_pr_review_accepts_future_disposition_in_blocking_reviews():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "blocking",
                "summary": "Still blocked.",
                "blocking_items": ["Needs one more test."],
                "same_pr_followups": [],
                "future_followups": [],
                "prior_item_dispositions": [
                    {"item_id": "item-1", "disposition": "future", "note": "Off-scope hardening."}
                ],
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    result = parse_structured_pr_review(payload, reviewer="OpenAI Codex")
    assert result is not None
    assert result.state == "blocking"
    assert [(item.item_id, item.disposition) for item in result.dispositions] == [("item-1", "future")]
    assert result.blocking_items


def test_approved_reviews_still_reject_active_items_after_1389():
    pr_payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "approved",
                "summary": "Looks fine.",
                "blocking_items": [],
                "same_pr_followups": [],
                "future_followups": ["Later work."],
                "prior_item_dispositions": [
                    {"item_id": "item-1", "disposition": "blocking", "note": "Still broken here."}
                ],
            }
        )
        + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
    )
    with pytest.raises(AgentLoopError, match="Approved reviews must be fully complete"):
        parse_structured_pr_review(pr_payload, reviewer="OpenAI Codex")
    plan_review = structured_plan_review(
        state="approved",
        summary="Looks fine.",
        same_plan_followups=["Tighten step 2."],
    )
    with pytest.raises(AgentLoopError, match="Approved plan reviews must be fully complete"):
        parse_plan_review(plan_review, reviewer="OpenAI Codex")


def test_blocking_review_future_duplicate_of_blocking_item_is_still_deduped():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "blocking",
                "summary": "Still blocked.",
                "blocking_items": ["Needs one more test."],
                "same_pr_followups": [],
                "future_followups": ["Needs one more test.", "Add cross-process locking later."],
                "prior_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    result = parse_structured_pr_review(payload, reviewer="OpenAI Codex")
    assert result is not None
    assert [item.text for item in result.blocking_items] == ["Needs one more test."]
    assert [item.text for item in result.followups.future] == ["Add cross-process locking later."]


def test_parse_plan_review_rejects_contradictory_prior_plan_item_disposition():
    review = structured_plan_review(
        state="approved",
        summary="Looks good now.",
        prior_plan_item_dispositions=[
            {"item_id": "item-1", "disposition": "same-plan", "note": "none"}
        ],
    )

    with pytest.raises(AgentLoopError, match="empty placeholder"):
        parse_plan_review(review, reviewer="OpenAI Codex")


def test_parse_plan_review_rejects_approved_state_with_active_items():
    plan_review = structured_plan_review(
        state="approved",
        summary="Needs work.",
        same_plan_followups=["Add one more orchestration test."],
    )

    with pytest.raises(AgentLoopError, match="Approved plan reviews must be fully complete"):
        parse_plan_review(plan_review, reviewer="OpenAI Codex")

    with pytest.raises(AgentLoopError, match="AGENT_STATE"):
        parse_review(plan_review, reviewer="OpenAI Codex")


def test_parse_plan_review_rejects_approved_state_with_blocking_items():
    review = structured_plan_review(
        state="approved",
        summary="Needs work.",
        blocking_plan_issues=["Add one more orchestration test."],
    )

    with pytest.raises(AgentLoopError, match="Approved plan reviews must be fully complete"):
        parse_plan_review(review, reviewer="OpenAI Codex")


@pytest.mark.parametrize("line", ["[item-1] still blocking", "[item-1] same-plan"])
def test_parse_plan_review_rejects_approved_state_with_active_prior_disposition(line):
    item_id, disposition = ("item-1", "blocking") if "blocking" in line else ("item-1", "same-plan")
    review = structured_plan_review(
        state="approved",
        summary="Looks good now.",
        prior_plan_item_dispositions=[{"item_id": item_id, "disposition": disposition}],
    )

    with pytest.raises(AgentLoopError, match="Approved plan reviews must be fully complete"):
        parse_plan_review(review, reviewer="OpenAI Codex")


def test_validate_plan_review_response_rejects_duplicate_item_ids():
    review = structured_plan_review(
        state="blocking",
        summary="Still refining the plan.",
        prior_plan_item_dispositions=[
            {"item_id": "item-1", "disposition": "same-plan", "note": "keep the extra regression coverage"},
            {"item_id": "item-1", "disposition": "resolved"},
        ],
    )

    with pytest.raises(AgentLoopError, match="more than once: item-1"):
        _validate_plan_review_response(
            review,
            reviewer="OpenAI Codex",
            unresolved_items=(
                UnresolvedReviewItem(
                    item_id="item-1",
                    reviewer="Anthropic Claude",
                    source_round=1,
                    text="Keep the extra regression coverage.",
                    status="same-plan",
                ),
            ), architecture_status_mode="legacy",
        )


def test_validate_plan_review_response_unknown_item_cannot_satisfy_a_carried_item():
    # #2100: item-9 is dropped, so carried item-1 is still missing.
    review = structured_plan_review(
        state="approved",
        summary="Looks good now.",
        prior_plan_item_dispositions=[{"item_id": "item-9", "disposition": "resolved"}],
    )

    with pytest.raises(AgentLoopError, match="did not evaluate all prior unresolved plan items: item-1"):
        _validate_plan_review_response(
            review,
            reviewer="OpenAI Codex",
            unresolved_items=(
                UnresolvedReviewItem(
                    item_id="item-1",
                    reviewer="Anthropic Claude",
                    source_round=1,
                    text="Keep the extra regression coverage.",
                    status="same-plan",
                ),
            ), architecture_status_mode="legacy",
        )


def test_validate_plan_review_response_drops_unknown_item_with_empty_prior_ledger():
    review = structured_plan_review(
        state="approved",
        summary="Looks good now.",
        prior_plan_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
    )

    parsed = _validate_plan_review_response(
        review,
        reviewer="OpenAI Codex",
        unresolved_items=(), architecture_status_mode="legacy",
    )

    assert parsed.dispositions == ()
    assert parsed.ignored_prior_disposition_ids == ("item-1",)


def test_unknown_prior_item_disposition_error_message_includes_ids():
    exc = UnknownPriorItemDispositionError(
        unknown_ids=("item-15",),
        allowed_ids=("item-12", "item-17"),
        same_round_description="Same-round findings are informational only.",
    )

    message = str(exc)
    assert "item-15" in message
    assert "item-12" in message
    assert "item-17" in message


def test_validate_plan_review_response_drops_same_round_unknown_item():
    review = structured_plan_review(
        state="approved",
        summary="Looks good now.",
        prior_plan_item_dispositions=[{"item_id": "item-2", "disposition": "resolved"}],
    )
    current_round_item = UnresolvedReviewItem(
        item_id="item-2",
        reviewer="Google Gemini",
        source_round=2,
        text="Same-round finding.",
        status="same-plan",
    )

    parsed = _validate_plan_review_response(
        review,
        reviewer="OpenAI Codex",
        unresolved_items=(),
        current_round_items=(current_round_item,), architecture_status_mode="legacy",
    )

    # A same-round ID is not carried, so its disposition is dropped (#2100).
    assert parsed.dispositions == ()
    assert parsed.ignored_prior_disposition_ids == ("item-2",)


def test_validate_plan_review_response_accepts_structured_resolved_dispositions():
    review = structured_plan_review(
        state="approved",
        summary="Looks good now.",
        prior_plan_item_dispositions=[
            {"item_id": "item-1", "disposition": "resolved"},
            {"item_id": "item-2", "disposition": "resolved"},
        ],
    )

    parsed = _validate_plan_review_response(
        review,
        reviewer="OpenAI Codex",
        unresolved_items=(
            UnresolvedReviewItem(
                item_id="item-1",
                reviewer="Anthropic Claude",
                source_round=1,
                text="Keep the extra regression coverage.",
                status="same-plan",
            ),
            UnresolvedReviewItem(
                item_id="item-2",
                reviewer="Google Gemini",
                source_round=1,
                text="Clarify the fallback trigger.",
                status="blocking",
            ),
        ), architecture_status_mode="legacy",
    )

    assert [(item.item_id, item.disposition) for item in parsed.dispositions] == [
        ("item-1", "resolved"),
        ("item-2", "resolved"),
    ]


def test_validate_plan_review_response_rejects_missing_structured_dispositions():
    review = structured_plan_review(
        state="approved",
        summary="Looks good now.",
        prior_plan_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
    )

    with pytest.raises(
        AgentLoopError, match="did not evaluate all prior unresolved plan items: item-2"
    ):
        _validate_plan_review_response(
            review,
            reviewer="OpenAI Codex",
            unresolved_items=(
                UnresolvedReviewItem(
                    item_id="item-1",
                    reviewer="Anthropic Claude",
                    source_round=1,
                    text="Keep the extra regression coverage.",
                    status="same-plan",
                ),
                UnresolvedReviewItem(
                    item_id="item-2",
                    reviewer="Google Gemini",
                    source_round=1,
                    text="Clarify the fallback trigger.",
                    status="blocking",
                ),
            ), architecture_status_mode="legacy",
        )


def test_parse_unresolved_item_dispositions_extracts_structured_updates():
    review = """
    LGTM.

    ### Prior unresolved item dispositions
    - [item-1] resolved
    - [item-2] still blocking
    - [item-3] same-pr
    - [item-4] future follow-up: split this into a separate PR

    <!-- AGENT_STATE: approved -->
    -- OpenAI Codex
    """

    dispositions = parse_unresolved_item_dispositions(review, reviewer="OpenAI Codex")

    assert [(item.item_id, item.disposition, item.note) for item in dispositions] == [
        ("item-1", "resolved", None),
        ("item-2", "blocking", None),
        ("item-3", "same-pr", None),
        ("item-4", "future", "split this into a separate PR"),
    ]


def test_parse_unresolved_item_dispositions_accepts_enriched_labels_with_trailing_arrow():
    review = """
    LGTM.

    ### Prior unresolved item dispositions
    - [item-1] Same-PR follow-up from Google Gemini, round 1: require source issue reference in PR body -> same-pr: keep the body reference
    - [item-2] Blocking issue from OpenAI Codex, round 1: rename the helper -> resolved

    <!-- AGENT_STATE: blocking -->
    -- Anthropic Claude
    """

    dispositions = parse_unresolved_item_dispositions(review, reviewer="Anthropic Claude")

    assert [(item.item_id, item.disposition, item.note) for item in dispositions] == [
        ("item-1", "same-pr", "keep the body reference"),
        ("item-2", "resolved", None),
    ]


@pytest.mark.parametrize(
    "line",
    [
        "[item-1] same-pr: none",
        "[item-1] same-pr: N/A",
        "[item-1] same-pr: no same-pr follow-ups",
        "[item-1] still blocking: none",
        "[item-1] still blocking: no blocking issues",
        "[item-1] future follow-up: none",
        "[item-1] future follow up: none",
        "[item-1] future follow-up: no future follow-ups",
        "[item-1] future follow-up: no follow-ups",
    ],
)
def test_parse_unresolved_item_dispositions_rejects_contradictory_active_notes(line):
    review = "LGTM." + prior_item_dispositions(line) + "\n\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"

    with pytest.raises(AgentLoopError, match="use `resolved` when nothing remains"):
        parse_unresolved_item_dispositions(review, reviewer="OpenAI Codex")


@pytest.mark.parametrize("line", ["[item-1] same-pr:", "[item-1] still blocking:"])
def test_parse_unresolved_item_dispositions_rejects_trailing_colon_syntax(line):
    review = "LGTM." + prior_item_dispositions(line) + "\n\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"

    with pytest.raises(
        AgentLoopError,
        match=r"Invalid prior unresolved item disposition.*section `### Prior unresolved item dispositions`, line 4",
    ):
        parse_unresolved_item_dispositions(review, reviewer="OpenAI Codex")


def test_parse_unresolved_item_dispositions_allows_resolved_none_and_substantive_same_pr():
    review = """
    LGTM.
    """
    review += prior_item_dispositions(
        "[item-1] resolved: none",
        "[item-2] same-pr: rename the helper before merge",
    )
    review += "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"

    dispositions = parse_unresolved_item_dispositions(review, reviewer="OpenAI Codex")

    assert [(item.item_id, item.disposition, item.note) for item in dispositions] == [
        ("item-1", "resolved", "none"),
        ("item-2", "same-pr", "rename the helper before merge"),
    ]


def test_parse_unresolved_item_dispositions_ignores_parenthesized_empty_placeholders():
    review = """
    LGTM.

    ### Prior unresolved item dispositions
    - (none)
    - (n/a)

    <!-- AGENT_STATE: approved -->
    -- OpenAI Codex
    """

    assert parse_unresolved_item_dispositions(review, reviewer="OpenAI Codex") == ()


def test_parse_unresolved_item_dispositions_ignores_non_bullet_prose():
    review = """
    LGTM.

    ### Prior unresolved item dispositions
    These are the remaining status calls.
    - [item-1] resolved
    Closing thought after the bullets.

    <!-- AGENT_STATE: approved -->
    -- OpenAI Codex
    """

    dispositions = parse_unresolved_item_dispositions(review, reviewer="OpenAI Codex")

    assert [(item.item_id, item.disposition, item.note) for item in dispositions] == [
        ("item-1", "resolved", None),
    ]


def test_validate_review_response_accepts_structured_resolved_dispositions():
    review = structured_pr_review(
        state="approved",
        summary="LGTM.",
        prior_item_dispositions=[
            {"item_id": "item-1", "disposition": "resolved"},
            {"item_id": "item-2", "disposition": "resolved"},
        ],
    )

    parsed = _validate_review_response(
        review,
        reviewer="OpenAI Codex",
        unresolved_items=(
            UnresolvedReviewItem(
                item_id="item-1",
                reviewer="Anthropic Claude",
                source_round=1,
                text="Rename the helper.",
                status="same-pr",
            ),
            UnresolvedReviewItem(
                item_id="item-2",
                reviewer="Google Gemini",
                source_round=1,
                text="Keep the PR body issue reference.",
                status="blocking",
            ),
        ), architecture_status_mode="legacy",
    )

    assert [(item.item_id, item.disposition) for item in parsed.dispositions] == [
        ("item-1", "resolved"),
        ("item-2", "resolved"),
    ]


def test_validate_review_response_drops_unknown_item_with_empty_prior_ledger():
    # #2100: a non-carried disposition is dropped and recorded, not rejected.
    review = structured_pr_review(
        state="approved",
        summary="LGTM.",
        prior_item_dispositions=[{"item_id": "item-1", "disposition": "resolved"}],
    )

    parsed = _validate_review_response(
        review,
        reviewer="OpenAI Codex",
        unresolved_items=(), architecture_status_mode="legacy",
    )

    assert parsed.dispositions == ()
    assert parsed.ignored_prior_disposition_ids == ("item-1",)


def test_validate_review_response_rejects_ambiguous_blanket_prose():
    review = """
    LGTM.

    ### Prior unresolved item dispositions
    All prior items look resolved.

    <!-- AGENT_STATE: approved -->
    -- OpenAI Codex
    """

    with pytest.raises(AgentLoopError, match="required structured format"):
        _validate_review_response(
            review,
            reviewer="OpenAI Codex",
            unresolved_items=(
                UnresolvedReviewItem(
                    item_id="item-1",
                    reviewer="Anthropic Claude",
                    source_round=1,
                    text="Rename the helper.",
                    status="same-pr",
                ),
            ), architecture_status_mode="legacy",
        )


def test_parse_review_keeps_future_followups_in_blocking_reviews():
    review = """
    Still blocked.

    ### Same-PR follow-ups
    - Tighten the helper in this file.

    ### Future follow-ups
    - Do this later.

    <!-- AGENT_STATE: blocking -->
    -- OpenAI Codex
    """

    parsed = parse_review(review, reviewer="OpenAI Codex")

    assert parsed.state == "blocking"
    assert [item.text for item in parsed.followups.same_pr] == ["Tighten the helper in this file."]
    # Issue #1389: off-scope future follow-ups survive a blocking review.
    assert [item.text for item in parsed.followups.future] == ["Do this later."]


def test_parse_review_rejects_contradictory_prior_item_disposition():
    review = "LGTM." + prior_item_dispositions("[item-1] same-pr: none")
    review += "\n\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"

    with pytest.raises(AgentLoopError, match="use `resolved` when nothing remains"):
        parse_review(review, reviewer="OpenAI Codex")


def test_parse_review_rejects_approved_state_with_same_pr_followups():
    review = """
    LGTM.

    ### Same-PR follow-ups
    - Tighten the helper in this file.

    <!-- AGENT_STATE: approved -->
    -- OpenAI Codex
    """

    with pytest.raises(AgentLoopError, match="Approved reviews must be fully complete"):
        parse_review(review, reviewer="OpenAI Codex")


@pytest.mark.parametrize("line", ["[item-1] still blocking", "[item-1] same-pr"])
def test_parse_review_rejects_approved_state_with_active_prior_disposition(line):
    review = "LGTM." + prior_item_dispositions(line)
    review += "\n\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"

    with pytest.raises(AgentLoopError, match="Approved reviews must be fully complete"):
        parse_review(review, reviewer="OpenAI Codex")


def test_parse_review_populates_summary_from_legacy_markdown():
    review = """
    Blocking issue summary.

    ### Same-PR follow-ups
    - Rename the helper.

    <!-- AGENT_STATE: blocking -->
    -- OpenAI Codex
    """

    parsed = parse_review(review, reviewer="OpenAI Codex")

    assert parsed.summary == "Blocking issue summary."


def test_parse_review_round_trips_blocking_issues_section_without_polluting_summary():
    review = (
        "Blocking issue summary."
        + blocking_issues(
            "Cover the regression case in the PR test suite.",
            "Tighten the error assertion wording.",
        )
        + "\n\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    parsed = parse_review(review, reviewer="OpenAI Codex")

    assert parsed.summary == "Blocking issue summary."
    assert [item.text for item in parsed.blocking_items] == [
        "Cover the regression case in the PR test suite.",
        "Tighten the error assertion wording.",
    ]


def test_parse_review_dedupes_same_pr_items_that_duplicate_blocking_items():
    review = (
        "Blocking issue summary."
        + blocking_issues("`Add the missing share.html CSS update.`")
        + "\n\n### Same-PR follow-ups\n"
        + "- Add the missing share.html CSS update.\n"
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    parsed = parse_review(review, reviewer="OpenAI Codex")

    assert [item.text for item in parsed.blocking_items] == [
        "`Add the missing share.html CSS update.`"
    ]
    assert parsed.followups.same_pr == ()


def test_parse_review_prefers_same_pr_over_duplicate_future_followups():
    review = """
    Blocking on a local cleanup.

    ### Same-PR follow-ups
    - Fix the duplicated prompt wording introduced by this PR.

    ### Future follow-ups
    - `Fix the duplicated prompt wording introduced by this PR.`

    <!-- AGENT_STATE: blocking -->
    -- OpenAI Codex
    """

    parsed = parse_review(review, reviewer="OpenAI Codex")

    assert [item.text for item in parsed.followups.same_pr] == [
        "Fix the duplicated prompt wording introduced by this PR."
    ]
    assert parsed.followups.future == ()


def test_parse_review_prefers_blocking_over_duplicate_future_followups():
    review = (
        "Blocking issue summary."
        + blocking_issues("Fix the indentation in the touched `orchestrator.py` call.")
        + "\n\n### Future follow-ups\n"
        + "- fix the indentation in the touched orchestrator.py call\n"
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    parsed = parse_review(review, reviewer="OpenAI Codex")

    assert [item.text for item in parsed.blocking_items] == [
        "Fix the indentation in the touched `orchestrator.py` call."
    ]
    assert parsed.followups.future == ()


def test_parse_structured_pr_review_dedupes_exact_normalized_same_pr_duplicates():
    review = json.dumps(
        {
            "schema_version": 1,
            "kind": "pr_review",
            "state": "blocking",
            "summary": "Blocked.",
            "blocking_items": ["- Add the missing `share.html` CSS update."],
            "same_pr_followups": ["Add the missing share.html CSS update"],
            "future_followups": [],
            "prior_item_dispositions": [],
        }
    )
    review += "\n\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"

    parsed = parse_pr_review(review, reviewer="OpenAI Codex")

    assert [item.text for item in parsed.blocking_items] == [
        "- Add the missing `share.html` CSS update."
    ]
    assert parsed.followups.same_pr == ()


def test_parse_structured_pr_review_prefers_same_pr_over_duplicate_future_followups():
    review = structured_pr_review(
        state="blocking",
        summary="Blocked on local cleanup.",
        blocking_items=[],
        same_pr_followups=["Fix the duplicated prompt wording introduced by this PR."],
        future_followups=["fix the duplicated prompt wording introduced by this PR"],
    )

    parsed = parse_pr_review(review, reviewer="OpenAI Codex")

    assert parsed.blocking_items == ()
    assert [item.text for item in parsed.followups.same_pr] == [
        "Fix the duplicated prompt wording introduced by this PR."
    ]
    assert parsed.followups.future == ()


def test_parse_structured_pr_review_prefers_blocking_over_duplicate_future_followups():
    review = structured_pr_review(
        state="blocking",
        summary="Blocked.",
        blocking_items=["Fix the indentation in the touched `orchestrator.py` call."],
        same_pr_followups=[],
        future_followups=["fix the indentation in the touched orchestrator.py call"],
    )

    parsed = parse_pr_review(review, reviewer="OpenAI Codex")

    assert [item.text for item in parsed.blocking_items] == [
        "Fix the indentation in the touched `orchestrator.py` call."
    ]
    assert parsed.followups.same_pr == ()
    assert parsed.followups.future == ()


def test_parse_structured_pr_review_keeps_near_but_distinct_same_pr_items():
    review = json.dumps(
        {
            "schema_version": 1,
            "kind": "pr_review",
            "state": "blocking",
            "summary": "Blocked.",
            "blocking_items": ["Add the missing share.html CSS update."],
            "same_pr_followups": ["Add the missing share.html print CSS update."],
            "future_followups": [],
            "prior_item_dispositions": [],
        }
    )
    review += "\n\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"

    parsed = parse_pr_review(review, reviewer="OpenAI Codex")

    assert [item.text for item in parsed.blocking_items] == [
        "Add the missing share.html CSS update."
    ]
    assert [item.text for item in parsed.followups.same_pr] == [
        "Add the missing share.html print CSS update."
    ]


def test_pr_239_style_followup_classification_fixture():
    review = """
    PR #239-style cleanup classification.

    ### Same-PR follow-ups
    - orchestrator.py line 2100: subject=current_pr_subject is indented 4 extra spaces relative to sibling keyword arguments.
    - _repair_prior_item_ids_instruction duplicates the same-round warning/context in the repair prompt.

    ### Future follow-ups
    - _round_ledger_may_be_incomplete cross-subject branch could be bounded if comment history grows very large.

    <!-- AGENT_STATE: blocking -->
    -- OpenAI Codex
    """

    followups = parse_approved_followups(review, reviewer="OpenAI Codex")

    assert [item.text for item in followups.same_pr] == [
        "orchestrator.py line 2100: subject=current_pr_subject is indented 4 extra spaces relative to sibling keyword arguments.",
        "_repair_prior_item_ids_instruction duplicates the same-round warning/context in the repair prompt.",
    ]
    assert [item.text for item in followups.future] == [
        "_round_ledger_may_be_incomplete cross-subject branch could be bounded if comment history grows very large."
    ]


def test_legacy_plan_review_helpers_populate_summary_from_markdown():
    review = """
    Plan needs one more regression test.

    ### Same-plan follow-ups
    - Add a regression test matrix.

    <!-- AGENT_PLAN_STATE: blocking -->
    -- OpenAI Codex
    """

    items = parse_plan_review_items(review, reviewer="OpenAI Codex")

    assert _review_freeform_summary_text(review) == "Plan needs one more regression test."
    assert [item.text for item in items.same_plan] == ["Add a regression test matrix."]


def test_parse_plan_review_items_dedupes_plan_buckets_by_normalized_text():
    review = """
    Plan still needs cleanup.

    ### Blocking plan issues
    - Add `retry` coverage.

    ### Same-plan follow-ups
    - *add retry coverage!*
    - Add parser comment.

    ### Future follow-ups
    - ADD RETRY COVERAGE.
    - add `parser` comment
    - Add parser documentation later.

    <!-- AGENT_PLAN_STATE: blocking -->
    -- OpenAI Codex
    """

    items = parse_plan_review_items(review, reviewer="OpenAI Codex")

    assert [item.text for item in items.blocking] == ["Add `retry` coverage."]
    assert [item.text for item in items.same_plan] == ["Add parser comment."]
    assert [item.text for item in items.future] == ["Add parser documentation later."]


def test_parse_structured_pr_review_normalizes_v1_payload_with_footer_contract():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "approved",
                "summary": "Looks good after the latest fix.",
                "blocking_items": [],
                "same_pr_followups": [],
                "future_followups": ["Document cleanup for a later PR."],
                "prior_item_dispositions": [
                    {"item_id": "item-1", "disposition": "resolved"},
                    {
                        "item_id": "item-2",
                        "disposition": "future",
                        "note": "okay to split into follow-up work",
                    },
                ],
            }
        )
        + "\n<!-- HUMAN_REQUIREMENTS_RESOLVED -->\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex\n"
    )

    parsed = parse_structured_pr_review(payload, reviewer="OpenAI Codex")

    assert parsed is not None
    assert parsed.state == "approved"
    assert parsed.summary == "Looks good after the latest fix."
    assert parsed.blocking_items == ()
    assert [item.text for item in parsed.followups.future] == ["Document cleanup for a later PR."]
    assert [(item.item_id, item.disposition, item.note) for item in parsed.dispositions] == [
        ("item-1", "resolved", None),
        ("item-2", "future", "okay to split into follow-up work"),
    ]


def test_parse_structured_pr_review_tolerates_omitted_empty_collections():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "approved",
                "summary": "Looks good after the latest fix.",
                "prior_item_dispositions": [
                    {"item_id": "item-1", "disposition": "resolved"},
                ],
            }
        )
        + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex\n"
    )

    parsed = parse_structured_pr_review(payload, reviewer="OpenAI Codex")

    assert parsed is not None
    assert parsed.state == "approved"
    assert parsed.blocking_items == ()
    assert parsed.followups.same_pr == ()
    assert parsed.followups.future == ()
    assert [(item.item_id, item.disposition) for item in parsed.dispositions] == [
        ("item-1", "resolved")
    ]


def test_parse_structured_pr_review_strips_verdict_and_sections_from_json_summary():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "blocking",
                "summary": (
                    "**Review verdict:** blocking\n\n"
                    "Need one more regression test.\n\n"
                    "### Blocking issues\n"
                    "- Duplicate line that should not remain in the summary."
                ),
                "blocking_items": ["Need one more regression test."],
                "same_pr_followups": [],
                "future_followups": [],
                "prior_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex\n"
    )

    parsed = parse_structured_pr_review(payload, reviewer="OpenAI Codex")

    assert parsed is not None
    assert parsed.summary == "Need one more regression test."


def test_parse_agent_unavailable_requires_terminal_envelope():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "agent_unavailable",
                "retryable": False,
                "category": "permissions",
                "summary": "The review sandbox cannot read the assigned checkout.",
                "suggested_action": "Grant read access and rerun the reviewer.",
            }
        )
        + "\n<!-- AGENT_UNAVAILABLE -->\n-- OpenAI Codex"
    )

    parsed = parse_agent_unavailable(payload)

    assert parsed is not None
    assert parsed.retryable is False
    assert parsed.category == "permissions"
    assert parse_agent_unavailable(structured_pr_review()) is None


def test_parse_structured_pr_review_rejects_kind_mismatch():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plan_review",
                "state": "approved",
                "summary": "Wrong kind.",
                "blocking_plan_issues": [],
                "same_plan_followups": [],
                "future_followups": [],
                "prior_plan_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="kind mismatch"):
        parse_structured_pr_review(payload, reviewer="OpenAI Codex")


def test_parse_structured_pr_review_hard_fails_on_unsupported_schema_version():
    payload = (
        json.dumps(
            {
                "schema_version": 2,
                "kind": "pr_review",
                "state": "approved",
                "summary": "Wrong version.",
                "blocking_items": [],
                "same_pr_followups": [],
                "future_followups": [],
                "prior_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="Unsupported structured response schema_version: 2"):
        parse_structured_pr_review(payload, reviewer="OpenAI Codex")


def test_parse_pr_review_rejects_markdown_when_no_structured_candidate_exists():
    review = "Looks good in markdown.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"

    with pytest.raises(AgentLoopError, match="required structured format"):
        parse_pr_review(review, reviewer="OpenAI Codex")


def test_legacy_parse_review_still_parses_markdown_for_historical_display():
    review = "Looks good in markdown.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"

    parsed = parse_review(review, reviewer="OpenAI Codex")

    assert parsed.state == "approved"
    assert parsed.summary == "Looks good in markdown."


def test_parse_pr_review_rejects_invalid_structured_candidate_instead_of_falling_back_to_markdown():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "approved",
                "summary": "Missing required arrays.",
                "blocking_items": [],
                "same_pr_followups": [],
                "future_followups": [],
            }
        )
        + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="missing required field"):
        parse_pr_review(payload, reviewer="OpenAI Codex")


def test_parse_structured_pr_review_keeps_future_followups_in_blocking_reviews():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "blocking",
                "summary": "Still blocked.",
                "blocking_items": ["Needs one more test."],
                "same_pr_followups": [],
                "future_followups": ["Clean this up later."],
                "prior_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    result = parse_structured_pr_review(payload, reviewer="OpenAI Codex")
    assert result is not None
    assert [item.text for item in result.followups.future] == ["Clean this up later."]
    assert result.blocking_items  # blocking item survives


def test_parse_pr_review_rejects_structured_candidate_with_unknown_nested_keys():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "approved",
                "summary": "LGTM.",
                "blocking_items": [],
                "same_pr_followups": [],
                "future_followups": [],
                "prior_item_dispositions": [
                    # #2114: only a non-string (or protected) extra still rejects.
                    {"item_id": "item-1", "disposition": "resolved", "extra": ["nope"]},
                ],
            }
        )
        + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="unknown field"):
        parse_pr_review(payload, reviewer="OpenAI Codex")


def test_parse_pr_review_rejects_structured_candidate_with_invalid_item_id():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "approved",
                "summary": "LGTM.",
                "blocking_items": [],
                "same_pr_followups": [],
                "future_followups": [],
                "prior_item_dispositions": [
                    {"item_id": "item 1", "disposition": "resolved"},
                ],
            }
        )
        + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="must match"):
        parse_pr_review(payload, reviewer="OpenAI Codex")


def test_parse_pr_review_requires_strict_structured_disposition_enums():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "approved",
                "summary": "LGTM.",
                "blocking_items": [],
                "same_pr_followups": [],
                "future_followups": [],
                "prior_item_dispositions": [
                    {"item_id": "item-1", "disposition": "still blocking"},
                ],
            }
        )
        + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="must be one of"):
        parse_pr_review(payload, reviewer="OpenAI Codex")


def test_parse_structured_pr_review_rejects_approved_blocking_items():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "approved",
                "summary": "Almost there.",
                "blocking_items": ["Still needs a regression test."],
                "same_pr_followups": [],
                "future_followups": [],
                "prior_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="Approved reviews must be fully complete"):
        parse_structured_pr_review(payload, reviewer="OpenAI Codex")


@pytest.mark.parametrize(
    "suffix",
    [
        "\nExtra explanation after the payload.\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex",
        "\n```text\nextra block\n```\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex",
        "\n- stray bullet\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex",
    ],
)
def test_parse_structured_pr_review_rejects_trailing_content_before_footer(suffix):
    payload = json.dumps(
        {
            "schema_version": 1,
            "kind": "pr_review",
            "state": "approved",
            "summary": "LGTM.",
            "blocking_items": [],
            "same_pr_followups": [],
            "future_followups": [],
            "prior_item_dispositions": [],
        }
    )

    with pytest.raises(
        AgentLoopError,
        match="place <!-- AGENT_STATE|may not include prose between|may not include trailing prose",
    ):
        parse_structured_pr_review(payload + suffix, reviewer="OpenAI Codex")


def test_parse_structured_pr_review_rejects_footer_state_mismatch():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "approved",
                "summary": "LGTM.",
                "blocking_items": [],
                "same_pr_followups": [],
                "future_followups": [],
                "prior_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="must match the payload state"):
        parse_structured_pr_review(payload, reviewer="OpenAI Codex")


def test_parse_structured_pr_review_falls_back_when_json_is_embedded_in_markdown():
    review = """
    Here is an example:

    ```json
    {"schema_version": 1, "kind": "pr_review"}
    ```

    <!-- AGENT_STATE: approved -->
    -- OpenAI Codex
    """

    assert parse_structured_pr_review(review, reviewer="OpenAI Codex") is None
    assert parse_review(review, reviewer="OpenAI Codex").state == "approved"


def test_parse_structured_plan_review_normalizes_v1_payload():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plan_review",
                "state": "approved",
                "summary": "Plan looks good.",
                "blocking_plan_issues": [],
                "same_plan_followups": [],
                "future_followups": ["Consider a later cleanup pass."],
                "prior_plan_item_dispositions": [{"item_id": "item-1", "disposition": "resolved"}],
            }
        )
        + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"
    )

    parsed = parse_structured_plan_review(payload, reviewer="OpenAI Codex")

    assert parsed is not None
    assert parsed.summary == "Plan looks good."
    assert [item.text for item in parsed.items.future] == ["Consider a later cleanup pass."]
    assert [(item.item_id, item.disposition) for item in parsed.dispositions] == [
        ("item-1", "resolved")
    ]


def _plan_review_with_blocking(items: list[object]) -> str:
    return (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plan_review",
                "state": "blocking",
                "summary": "Plan has a blocking gap.",
                "blocking_plan_issues": items,
                "same_plan_followups": [],
                "future_followups": [],
                "prior_plan_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex"
    )


def test_parse_structured_plan_review_flattens_finding_objects_verbatim_957():
    finding = {
        "item_id": "start-limit-recovery",
        "title": "dev-deploy cannot reliably recover the unit",
        "evidence": "Step 6 uses only `systemctl start`; systemd does not reset the start limit.",
        "required_change": "Add `systemctl reset-failed` before the deploy start, without weakening boot-time limits.",
    }

    parsed = parse_structured_plan_review(
        _plan_review_with_blocking([finding, "Plain string finding."]),
        reviewer="OpenAI Codex",
    )

    assert parsed is not None
    assert [item.text for item in parsed.items.blocking] == [
        "dev-deploy cannot reliably recover the unit "
        "Evidence: Step 6 uses only `systemctl start`; systemd does not reset the start limit. "
        "Required change: Add `systemctl reset-failed` before the deploy start, "
        "without weakening boot-time limits.",
        "Plain string finding.",
    ]
    assert "start-limit-recovery" not in parsed.items.blocking[0].text


def test_parse_structured_plan_review_accepts_text_finding_object_in_every_bucket_957():
    payload = json.dumps(
        {
            "schema_version": 1,
            "kind": "plan_review",
            "state": "blocking",
            "summary": "Plan needs work.",
            "blocking_plan_issues": [{"text": "Blocking gap."}],
            "same_plan_followups": [{"text": "Same-plan cleanup."}],
            "future_followups": [{"title": "Later idea."}],
            "prior_plan_item_dispositions": [],
        }
    ) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex"

    parsed = parse_structured_plan_review(payload, reviewer="OpenAI Codex")

    assert parsed is not None
    assert [item.text for item in parsed.items.blocking] == ["Blocking gap."]
    assert [item.text for item in parsed.items.same_plan] == ["Same-plan cleanup."]


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ({"title": "x", "severity": {"level": "high"}}, "unsupported finding key"),
        ({"item_id": "only-an-id"}, "no text field"),
        ({"title": 3}, r"at index 0\.title"),
        ({"title": "  "}, r"at index 0\.title"),
        ({"item_id": 7, "title": "x"}, r"at index 0\.item_id must be a string"),
        (["nested"], "must be a string or a finding object"),
        (5, "must be a string or a finding object"),
    ],
)
def test_parse_structured_plan_review_rejects_malformed_finding_objects_957(item, message):
    with pytest.raises(AgentLoopError, match=message):
        parse_structured_plan_review(_plan_review_with_blocking([item]), reviewer="OpenAI Codex")


_ALIAS_LOGGER_1169 = "coding_review_agent_loop.protocol"
_ALLOWED_KEYS_1169 = (
    "constraint_id, constraint_ids, covered_scope_item_ids, description, evidence, finding, "
    "id, impact, issue, item_id, location, provenance, rationale, recommendation, required_change, "
    "row_id, row_ids, scope_item_id, scope_item_ids, stage_id, stage_ids, sub_items, "
    "suggested_fix, summary, text, title"
)


def test_plan_review_finding_alias_requested_change_normalized_1169():
    from coding_review_agent_loop.protocol import _normalize_plan_review_finding_key_aliases

    value = "Add X, without weakening Y."
    original = {"title": "Gap", "requested_change": value}

    parsed = parse_structured_plan_review(
        _plan_review_with_blocking([original]), reviewer="OpenAI Codex"
    )
    native = parse_structured_plan_review(
        _plan_review_with_blocking([{"title": "Gap", "required_change": value}]),
        reviewer="OpenAI Codex",
    )
    assert parsed is not None and native is not None
    assert [i.text for i in parsed.items.blocking] == [
        "Gap Required change: Add X, without weakening Y."
    ]
    assert [i.text for i in parsed.items.blocking] == [i.text for i in native.items.blocking]

    returned = _normalize_plan_review_finding_key_aliases(original, item_context="ctx")
    assert "requested_change" in original and "required_change" not in original
    assert returned is not original
    assert "required_change" in returned and "requested_change" not in returned
    assert returned["required_change"] is original["requested_change"]


def test_plan_review_finding_alias_collision_rejected_unchanged_1169():
    item = {"title": "x", "requested_change": "a", "required_change": "b"}
    with pytest.raises(AgentLoopError) as excinfo:
        parse_structured_plan_review(_plan_review_with_blocking([item]), reviewer="OpenAI Codex")
    assert str(excinfo.value).endswith(
        "at index 0.requested_change collides with a protocol or disposition field "
        "and cannot be used as a finding key."
    )


def test_plan_review_finding_alias_logs_names_not_value_1169(caplog):
    with caplog.at_level("WARNING", logger=_ALIAS_LOGGER_1169):
        parse_structured_plan_review(
            _plan_review_with_blocking([{"title": "Gap", "requested_change": "secret value"}]),
            reviewer="OpenAI Codex",
        )
    messages = [r.getMessage() for r in caplog.records if r.name == _ALIAS_LOGGER_1169]
    assert any("requested_change" in m and "required_change" in m for m in messages)
    assert not any("secret value" in m for m in messages)


@pytest.mark.parametrize("key", ["requested_fix", "severity"])
def test_plan_review_finding_unknown_key_unchanged_1169(key, caplog):
    with caplog.at_level("WARNING", logger=_ALIAS_LOGGER_1169):
        with pytest.raises(AgentLoopError) as excinfo:
            parse_structured_plan_review(
                _plan_review_with_blocking([{"title": "x", key: 3}]),
                reviewer="OpenAI Codex",
            )
    assert str(excinfo.value).endswith(
        f"has unsupported finding key(s) {key}; "
        f"use a string or an object with only: {_ALLOWED_KEYS_1169}; unknown keys with a "
        "non-empty string or string-list value are folded into the text."
    )
    assert not [r for r in caplog.records if "alias" in r.getMessage()]


def test_plan_review_finding_alias_table_integrity_1169():
    from coding_review_agent_loop.protocol import (
        PLAN_REVIEW_FINDING_ID_FIELDS,
        PLAN_REVIEW_FINDING_KEY_ALIASES,
        PLAN_REVIEW_FINDING_REFERENCE_FIELDS,
        PLAN_REVIEW_FINDING_TEXT_FIELDS,
    )

    accepted = {n for n, _ in PLAN_REVIEW_FINDING_TEXT_FIELDS} | PLAN_REVIEW_FINDING_ID_FIELDS
    accepted |= {n for n, _ in PLAN_REVIEW_FINDING_REFERENCE_FIELDS}
    accepted |= {"sub_items"}
    for alias, canonical in PLAN_REVIEW_FINDING_KEY_ALIASES.items():
        assert canonical in {n for n, _ in PLAN_REVIEW_FINDING_TEXT_FIELDS}
        assert alias not in accepted


def test_parse_plan_review_1108_shaped_requested_change_does_not_raise_1169():
    review = _plan_review_with_blocking(
        [
            {
                "title": "Plan omits a qualifier",
                "evidence": "Step 3 does not state the limit.",
                "requested_change": "State the limit, without dropping the fallback.",
            }
        ]
    )
    result = parse_plan_review(review, reviewer="OpenAI Codex")
    assert len(result.items.blocking) == 1


def test_parse_structured_plan_review_tolerates_omitted_empty_collections():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plan_review",
                "state": "approved",
                "summary": "Plan looks good.",
                "prior_plan_item_dispositions": [{"item_id": "item-1", "disposition": "resolved"}],
            }
        )
        + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"
    )

    parsed = parse_structured_plan_review(payload, reviewer="OpenAI Codex")

    assert parsed is not None
    assert parsed.items.blocking == ()
    assert parsed.items.same_plan == ()
    assert parsed.items.future == ()
    assert [(item.item_id, item.disposition) for item in parsed.dispositions] == [
        ("item-1", "resolved")
    ]


def test_parse_structured_plan_review_strips_verdict_and_sections_from_json_summary():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plan_review",
                "state": "blocking",
                "summary": (
                    "**Review verdict:** blocking\n\n"
                    "Need clearer rollback coverage.\n\n"
                    "### Same-plan follow-ups\n"
                    "- Extra duplicate text."
                ),
                "blocking_plan_issues": ["Need clearer rollback coverage."],
                "same_plan_followups": [],
                "future_followups": [],
                "prior_plan_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex"
    )

    parsed = parse_structured_plan_review(payload, reviewer="OpenAI Codex")

    assert parsed is not None
    assert parsed.summary == "Need clearer rollback coverage."


def test_parse_structured_plan_review_dedupes_same_plan_against_blocking_items():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plan_review",
                "state": "blocking",
                "summary": "Still blocked.",
                "blocking_plan_issues": ["Add `retry` coverage."],
                "same_plan_followups": [
                    "*add retry coverage!*",
                    "Add retry coverage for timeout handling.",
                ],
                "future_followups": [],
                "prior_plan_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex"
    )

    parsed = parse_structured_plan_review(payload, reviewer="OpenAI Codex")

    assert parsed is not None
    assert [item.text for item in parsed.items.blocking] == ["Add `retry` coverage."]
    assert [item.text for item in parsed.items.same_plan] == [
        "Add retry coverage for timeout handling."
    ]


def test_parse_structured_plan_review_keeps_blocking_future_followups():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plan_review",
                "state": "blocking",
                "summary": "Still blocked.",
                "blocking_plan_issues": ["Need clearer rollback coverage."],
                "same_plan_followups": [],
                "future_followups": ["Refactor the prompt later."],
                "prior_plan_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex"
    )

    result = parse_structured_plan_review(payload, reviewer="OpenAI Codex")
    assert result is not None
    assert [item.text for item in result.items.future] == ["Refactor the prompt later."]
    assert result.items.blocking  # blocking item survives


def test_validate_structured_coder_followup_accepts_v1_payload():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "Addressed the first item; one remains.",
                "addressed_items": ["item-1"],
                "remaining_items": ["item-2"],
                "human_requirement_dispositions": [],
                "human_requirements": {
                    "addressed_ids": ["Requirement 1"],
                    "checked_discussion_directly": False,
                },
                "tests_run": ["python -m pytest tests/test_agent_loop.py -k structured"],
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    parsed = validate_structured_coder_followup(payload)

    assert parsed is not None
    assert parsed.addressed_items == ("item-1",)
    assert parsed.remaining_items == ("item-2",)
    assert parsed.human_requirements.addressed_ids == ("Requirement 1",)
    assert parsed.addressed_item_notes == {}
    assert parsed.remaining_item_notes == {}


def test_semantic_matrix_claims_use_current_turn_execution_refs_only():
    payload = {
        "schema_version": 1,
        "kind": "issue_implementation",
        "state": "blocking",
        "summary": "Implemented the change.",
        "pr_number": 77,
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
        "human_requirement_dispositions": [],
        "risk_test_matrix_claims": [{
            "row_id": "row-1",
            "execution_refs": ["turn:observation-1"],
            "test_identifiers": ["test_protocol"],
            "test_locations": ["tests/test_protocol.py"],
            "workflow_path_claim": "The implementation path ran.",
            "outcome_assertions": ["The test passed."],
            "forbidden_effect_assertions": ["No evidence was invented."],
            "caveats": [],
        }],
    }
    text = json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    parsed = validate_structured_issue_implementation(
        text,
        delivered_risk_test_matrix_row_ids=["row-1"],
        execution_catalog=[{
            "execution_ref": "turn:observation-1",
            "outcome": "passed",
            "provenance": "parent-observed",
        }],
    )
    assert parsed is not None
    assert parsed.risk_test_matrix_claims is not None
    assert parsed.risk_test_matrix_claims.claims[0].execution_refs == ("turn:observation-1",)

    # #859: a cross-turn selector is dropped as a claim defect instead of
    # rejecting the envelope; it is never kept as a selectable ref.
    payload["risk_test_matrix_claims"][0]["execution_refs"] = ["other-turn:observation-1"]
    parsed = validate_structured_issue_implementation(
        json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex",
        delivered_risk_test_matrix_row_ids=["row-1"],
        execution_catalog=[{
            "execution_ref": "turn:observation-1",
            "outcome": "passed",
            "provenance": "parent-observed",
        }],
    )
    assert parsed is not None and parsed.pr_number == 77
    claim = parsed.risk_test_matrix_claims.claims[0]
    assert claim.execution_refs == ()
    assert claim.dropped_execution_refs == ("other-turn:observation-1",)


_ADMISSIBLE_CATALOG = [{
    "execution_ref": "turn:observation-1",
    "outcome": "passed",
    "provenance": "parent-observed",
}]


def _complete_semantic_claim() -> dict[str, object]:
    return {
        "row_id": "row-1",
        "execution_refs": ["turn:observation-1"],
        "test_identifiers": ["test_protocol"],
        "test_locations": ["tests/test_protocol.py"],
        "workflow_path_claim": "The implementation path ran.",
        "outcome_assertions": ["The test passed."],
        "forbidden_effect_assertions": ["No evidence was invented."],
    }


def _validate_claims_envelope(kind, claims, *, row_ids=("row-1",), catalog=None):
    payload = {
        "schema_version": 1,
        "kind": kind,
        "state": "blocking",
        "summary": "Implemented the change.",
        "human_requirement_dispositions": [],
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
        "risk_test_matrix_claims": claims,
    }
    if kind == "issue_implementation":
        payload["pr_number"] = 77
        validator = validate_structured_issue_implementation
    else:
        payload.update({"addressed_items": [], "remaining_items": []})
        validator = validate_structured_coder_followup
    return validator(
        json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex",
        delivered_risk_test_matrix_row_ids=list(row_ids),
        execution_catalog=_ADMISSIBLE_CATALOG if catalog is None else catalog,
    )


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_semantic_matrix_claim_with_only_selector_parses_with_empty_facts(kind):
    """#849/#1187: a claim with only row_id and execution_refs must not reject the envelope."""
    parsed = _validate_claims_envelope(
        kind,
        [{"row_id": "row-1", "execution_refs": ["turn:observation-1"]}],
    )

    assert parsed is not None
    if kind == "issue_implementation":
        assert parsed.pr_number == 77
    claim = parsed.risk_test_matrix_claims.claims[0]
    assert claim.row_id == "row-1"
    assert claim.execution_refs == ("turn:observation-1",)
    assert claim.test_identifiers == ()
    assert claim.test_locations == ()
    assert claim.workflow_path_claim == ""
    assert claim.outcome_assertions == ()
    assert claim.forbidden_effect_assertions == ()


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
@pytest.mark.parametrize(
    ("field", "value", "expected"),
    [
        ("workflow_path_claim", "", ""),
        ("workflow_path_claim", "   ", ""),
        ("workflow_path_claim", None, ""),
        ("test_identifiers", None, ()),
        ("test_identifiers", [], ()),
        ("test_locations", None, ()),
        ("test_locations", [], ()),
        ("outcome_assertions", None, ()),
        ("outcome_assertions", [], ()),
        ("forbidden_effect_assertions", None, ()),
        ("forbidden_effect_assertions", [], ()),
    ],
)
def test_semantic_matrix_claim_empty_fact_normalizes_to_default(kind, field, value, expected):
    claim = _complete_semantic_claim()
    claim[field] = value

    parsed = _validate_claims_envelope(kind, [claim])

    assert parsed is not None
    assert getattr(parsed.risk_test_matrix_claims.claims[0], field) == expected


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
@pytest.mark.parametrize(
    ("mutate", "path_suffix", "rule"),
    [
        (lambda c: c.update(workflow_path_claim=5), ".workflow_path_claim", "ill-typed"),
        (lambda c: c.update(workflow_path_claim=["path"]), ".workflow_path_claim", "ill-typed"),
        (lambda c: c.update(workflow_path_claim=True), ".workflow_path_claim", "ill-typed"),
        (lambda c: c.update(workflow_path_claim={"a": 1}), ".workflow_path_claim", "ill-typed"),
        (lambda c: c.update(test_identifiers="test_protocol"), ".test_identifiers", "ill-typed"),
        (lambda c: c.update(test_locations={"a": 1}), ".test_locations", "ill-typed"),
        (lambda c: c.update(outcome_assertions=[3]), ".outcome_assertions", "ill-typed"),
        (lambda c: c.update(forbidden_effect_assertions=[""]), ".forbidden_effect_assertions", "ill-typed"),
        (lambda c: c.update(workflow_path_claim="x" * 5000), ".workflow_path_claim", "exceeds the field bound"),
        (lambda c: c.update(test_identifiers=["x" * 5000]), ".test_identifiers", "exceeds the field bound"),
        (lambda c: c.update(test_identifiers=["tests/t.py::t", "tests/t.py::t"]), ".test_identifiers", "duplicated"),
        (lambda c: c.update(test_locations=["tests/t.py", "tests/t.py"]), ".test_locations", "duplicated"),
        (lambda c: c.update(outcome_assertions=["passed", "passed"]), ".outcome_assertions", "duplicated"),
        (lambda c: c.update(forbidden_effect_assertions=["none", "none"]), ".forbidden_effect_assertions", "duplicated"),
        (lambda c: c.update(caveats="one caveat"), ".caveats", "ill-typed"),
        (lambda c: c.update(caveats=[7]), ".caveats", "ill-typed"),
        (lambda c: c.update(surprise="value"), "", "unknown keys"),
        (lambda c: c.update(citations=[]), "", "unknown keys"),
        (lambda c: c.update(Status="verified"), "", "unknown keys"),
        (lambda c: c.pop("execution_refs"), ".execution_refs", "key is absent"),
        (lambda c: c.update(execution_refs=[]), ".execution_refs", "no selector"),
        (lambda c: c.update(execution_refs=["turn:observation-1", "turn:observation-1"]), ".execution_refs", "more than once"),
        (lambda c: c.update(execution_refs=[3]), ".execution_refs", "non-blank strings"),
        (lambda c: c.update(execution_refs=["   "]), ".execution_refs", "non-blank strings"),
        (lambda c: c.update(execution_refs="turn:observation-1"), ".execution_refs", "non-blank strings"),
        (lambda c: c.update(execution_refs=None), ".execution_refs", "non-blank strings"),
    ],
)
def test_semantic_matrix_claim_format_defects_drop_only_that_claim_927(kind, mutate, path_suffix, rule):
    """#927: claim-scope format, key and type defects drop the claim, not the envelope."""
    claim = {"row_id": "row-1", "execution_refs": ["turn:observation-1"]}
    mutate(claim)
    other = {**_complete_semantic_claim(), "row_id": "row-2"}

    parsed = _validate_claims_envelope(kind, [claim, other], row_ids=("row-1", "row-2"))

    claims = parsed.risk_test_matrix_claims
    assert [item.row_id for item in claims.claims] == ["row-2"]
    [record] = claims.degradations
    assert record.element_path == f"{kind}.risk_test_matrix_claims[0]{path_suffix}"
    assert rule in record.rule
    assert record.outcome == "claim-dropped"
    assert "\n" not in record.observed_preview
    assert claims.dropped_row_ids == ()


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c.update(execution_refs=["x" * 16_385]), "16384-byte bound"),
        (lambda c: c.update(workflow_path_claim="x" * 16_385), "16384-byte bound"),
        (lambda c: c.update(test_identifiers=["x" * 16_385]), "16384-byte bound"),
        (lambda c: c.update(caveats=[f"c{i}" for i in range(17)]), "16-item bound"),
        (lambda c: c.update(status="verified"), "orchestrator-owned authority"),
        (lambda c: c.update(evidence_citations=[]), "orchestrator-owned authority"),
        (lambda c: c.update(receipt_id="r-1"), "orchestrator-owned authority"),
        (lambda c: c.update(command="pytest"), "orchestrator-owned authority"),
        (lambda c: c.update(claim="current-result"), "orchestrator-owned authority"),
    ],
)
def test_semantic_matrix_claim_authority_defects_still_reject(kind, mutate, match):
    claim = {"row_id": "row-1", "execution_refs": ["turn:observation-1"]}
    mutate(claim)

    with pytest.raises(AgentLoopError, match=match):
        _validate_claims_envelope(kind, [claim])


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
@pytest.mark.parametrize("key", sorted(["status", "evidence_citations", "receipt_id", "command", "claim"]))
def test_semantic_matrix_claim_reserved_key_rejects_even_on_a_degraded_claim_927(kind, key):
    """A degradable defect on the same claim never masks a reserved authority key."""
    claim = {"row_id": "finding-3", "execution_refs": [], "notes": "x", key: "forged"}

    with pytest.raises(AgentLoopError, match="orchestrator-owned authority"):
        _validate_claims_envelope(kind, [claim])


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_semantic_matrix_claim_for_unapproved_row_is_dropped_not_rejected(kind):
    """#920: one claim citing a sibling phase's row must not discard the envelope."""
    valid = _complete_semantic_claim()
    sibling = {**_complete_semantic_claim(), "row_id": "legacy-planning-metadata-fallback"}
    other_valid = {**_complete_semantic_claim(), "row_id": "row-2"}

    parsed = _validate_claims_envelope(
        kind,
        [valid, sibling, other_valid, dict(sibling)],
        row_ids=("row-1", "row-2"),
    )

    assert parsed is not None
    if kind == "issue_implementation":
        assert parsed.pr_number == 77
    claims = parsed.risk_test_matrix_claims
    assert [claim.row_id for claim in claims.claims] == ["row-1", "row-2"]
    assert claims.dropped_row_ids == ("legacy-planning-metadata-fallback",)
    # A dropped claim is not serialized back as coverage.
    assert [item["row_id"] for item in claims.to_payload()] == ["row-1", "row-2"]


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_semantic_matrix_claim_empty_approved_set_drops_every_claim(kind):
    """#920: an explicitly empty scoped set is a restriction, not 'no restriction'."""
    parsed = _validate_claims_envelope(kind, [_complete_semantic_claim()], row_ids=())

    assert parsed.risk_test_matrix_claims.claims == ()
    assert parsed.risk_test_matrix_claims.dropped_row_ids == ("row-1",)


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
@pytest.mark.parametrize(
    ("row_id", "rule"),
    [
        (5, "not a string"),
        (None, "not a string"),
        (["row-1"], "not a string"),
        ({"id": "row-1"}, "not a string"),
        ("finding-3", "not a valid matrix-specific identifier"),
        ("hr-7", "not a valid matrix-specific identifier"),
        ("   ", "not a valid matrix-specific identifier"),
        ("x" * 200, "not a valid matrix-specific identifier"),
    ],
)
def test_semantic_matrix_claim_bad_row_id_degrades_only_that_claim(kind, row_id, rule):
    """#926: a malformed or mistyped row_id drops that claim, not the envelope."""
    bad = {**_complete_semantic_claim(), "row_id": row_id}

    parsed = _validate_claims_envelope(kind, [bad, _complete_semantic_claim()], row_ids=("row-1",))

    claims = parsed.risk_test_matrix_claims
    assert [claim.row_id for claim in claims.claims] == ["row-1"]
    assert claims.dropped_row_ids == ()
    [record] = claims.degradations
    assert record.element_path.endswith("risk_test_matrix_claims[0].row_id")
    assert rule in record.rule
    assert record.outcome == "claim-dropped"
    assert len(record.observed_preview) <= 121
    assert "\n" not in record.observed_preview


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_semantic_matrix_claim_absent_row_id_degrades_only_that_claim(kind):
    bad = _complete_semantic_claim()
    bad.pop("row_id")

    parsed = _validate_claims_envelope(kind, [_complete_semantic_claim(), bad], row_ids=("row-1",))

    claims = parsed.risk_test_matrix_claims
    assert [claim.row_id for claim in claims.claims] == ["row-1"]
    [record] = claims.degradations
    assert record.element_path.endswith("risk_test_matrix_claims[1].row_id")
    assert record.rule == "row_id key is absent"


def test_semantic_matrix_claim_row_id_beyond_hard_cap_still_rejects():
    """#926: the one reserved fatal row-ID case is unbounded input."""
    claim = {**_complete_semantic_claim(), "row_id": "x" * 16_385}

    with pytest.raises(AgentLoopError, match="16384-byte bound"):
        _validate_claims_envelope("coder_followup", [claim], row_ids=("row-1",))


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_semantic_matrix_claim_absent_row_id_wins_over_unknown_key_927(kind):
    """#927: an unknown key also degrades, so one record is kept and the row-ID rule wins."""
    bad = {"execution_refs": ["turn:observation-1"], "surprise": 1}

    parsed = _validate_claims_envelope(kind, [bad], row_ids=("row-1",))

    [record] = parsed.risk_test_matrix_claims.degradations
    assert record.rule == "row_id key is absent"
    assert parsed.risk_test_matrix_claims.claims == ()


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_semantic_matrix_claim_inadmissible_selector_still_rejects(kind):
    with pytest.raises(NonRepairableEvidenceRejection, match="not an admissible passing observation"):
        _validate_claims_envelope(
            kind,
            [{"row_id": "row-1", "execution_refs": ["turn:observation-1"]}],
            catalog=[{
                "execution_ref": "turn:observation-1",
                "outcome": "failed",
                "provenance": "parent-observed",
            }],
        )


_COMMAND_REF = "python3 -m pytest tests/test_round_transport.py -q -p no:cacheprovider"


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_semantic_matrix_claim_command_string_refs_are_dropped_not_fatal(kind):
    """#859: command-string refs are a claim defect; the envelope still parses."""
    claim = _complete_semantic_claim()
    claim["execution_refs"] = [_COMMAND_REF, _COMMAND_REF]

    parsed = _validate_claims_envelope(kind, [claim], catalog=[])

    assert parsed is not None
    if kind == "issue_implementation":
        assert parsed.pr_number == 77
    parsed_claim = parsed.risk_test_matrix_claims.claims[0]
    assert parsed_claim.execution_refs == ()
    assert parsed_claim.dropped_execution_refs == (_COMMAND_REF,)
    assert parsed_claim.test_identifiers == ("test_protocol",)
    assert parsed_claim.outcome_assertions == ("The test passed.",)
    assert len(parsed_claim.caveats) == 1
    assert _COMMAND_REF in parsed_claim.caveats[0]
    assert "agent-loop run-tests" in parsed_claim.caveats[0]
    payload = parsed_claim.to_payload()
    assert payload["execution_refs"] == []
    assert "dropped_execution_refs" not in payload


def test_semantic_matrix_claims_mix_admissible_and_dropped_refs_across_rows():
    long_ref = "y" * 1_025
    claims = [
        {"row_id": "row-1", "execution_refs": [_COMMAND_REF, "turn:observation-1", long_ref]},
        {"row_id": "row-2", "execution_refs": [_COMMAND_REF]},
    ]

    parsed = _validate_claims_envelope(
        "issue_implementation", claims, row_ids=("row-1", "row-2")
    )

    first, second = parsed.risk_test_matrix_claims.claims
    assert first.execution_refs == ("turn:observation-1",)
    assert first.dropped_execution_refs == (_COMMAND_REF, long_ref)
    assert second.execution_refs == ()
    assert second.dropped_execution_refs == (_COMMAND_REF,)
    caveat = first.caveats[-1]
    assert len(caveat.encode("utf-8")) <= 1_024
    assert "y" * 120 + "\u2026" in caveat
    assert long_ref not in caveat


@pytest.mark.parametrize(
    ("size", "in_catalog", "expected"),
    [
        (1_024, True, "kept"),
        (1_024, False, "dropped"),
        (1_025, True, "dropped"),
        (16_384, False, "dropped"),
        (16_385, False, "raised"),
    ],
)
def test_semantic_matrix_claim_selector_size_boundaries_with_catalog(size, in_catalog, expected):
    ref = "r" * size
    catalog = [{"execution_ref": ref, "outcome": "passed", "provenance": "parent-observed"}] if in_catalog else []
    claims = [{"row_id": "row-1", "execution_refs": [ref]}]

    if expected == "raised":
        with pytest.raises(AgentLoopError, match="16384-byte bound"):
            _validate_claims_envelope("coder_followup", claims, catalog=catalog)
        return
    claim = _validate_claims_envelope(
        "coder_followup", claims, catalog=catalog
    ).risk_test_matrix_claims.claims[0]
    if expected == "kept":
        assert claim.execution_refs == (ref,)
        assert claim.dropped_execution_refs == ()
        assert claim.caveats == ()
    else:
        assert claim.execution_refs == ()
        assert claim.dropped_execution_refs == (ref,)
        assert len(claim.caveats[0].encode("utf-8")) <= 1_024


def test_semantic_matrix_claim_dropped_ref_caveat_stays_bounded():
    from coding_review_agent_loop.protocol_risk import (
        SEMANTIC_RISK_CLAIMS_MAX_CAVEATS,
    )

    claim = _complete_semantic_claim()
    claim["execution_refs"] = [f"{i}-" + "zé" * 3_000 for i in range(8)]
    claim["caveats"] = [f"model caveat {i}" for i in range(SEMANTIC_RISK_CLAIMS_MAX_CAVEATS)]

    parsed = _validate_claims_envelope("issue_implementation", [claim], catalog=[])

    parsed_claim = parsed.risk_test_matrix_claims.claims[0]
    assert len(parsed_claim.dropped_execution_refs) == 8
    assert len(parsed_claim.caveats) == SEMANTIC_RISK_CLAIMS_MAX_CAVEATS
    assert parsed_claim.caveats[:-1] == tuple(
        f"model caveat {i}" for i in range(SEMANTIC_RISK_CLAIMS_MAX_CAVEATS - 1)
    )
    caveat = parsed_claim.caveats[-1]
    assert len(caveat.encode("utf-8")) <= 1_024
    assert "more)" in caveat


def test_semantic_matrix_claim_dropped_ref_caveat_neutralizes_multiline_text():
    claim = _complete_semantic_claim()
    claim["execution_refs"] = ["pytest `tests/x.py`\n  -q"]

    parsed = _validate_claims_envelope("issue_implementation", [claim], catalog=[])

    caveat = parsed.risk_test_matrix_claims.claims[0].caveats[-1]
    assert "\n" not in caveat
    assert "`pytest 'tests/x.py' -q`" in caveat


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
@pytest.mark.parametrize(
    "launch_state",
    [
        # Explicit failure.
        {"wrapper_bootstrap": "failed", "inner_exec": "started", "suite_start": "verified"},
        # Unknown or incomplete states: not authoritative, so still fatal.
        {"wrapper_bootstrap": "unknown", "inner_exec": "started", "suite_start": "verified"},
        {"wrapper_bootstrap": "verified", "inner_exec": "unknown", "suite_start": "verified"},
        {"wrapper_bootstrap": "verified", "inner_exec": "failed", "suite_start": "not-started"},
        {"wrapper_bootstrap": "verified", "inner_exec": "not-attempted", "suite_start": "not-started"},
        {"wrapper_bootstrap": "verified", "inner_exec": "started", "suite_start": "not-started"},
        # suite_start=unknown is terminal only beside another launch defect (#1659).
        {"wrapper_bootstrap": "unknown", "inner_exec": "started", "suite_start": "unknown"},
        {"wrapper_bootstrap": "verified", "inner_exec": "failed", "suite_start": "unknown"},
        # A partially supplied launch-integrity tuple leaves the rest unknown.
        {"wrapper_bootstrap": "verified"},
        {"suite_start": "verified"},
    ],
)
def test_semantic_matrix_claim_launch_integrity_failing_or_unknown_selector_still_rejects(
    kind, launch_state
):
    """#859: an in-catalog selector without authoritative launch integrity is fatal.

    It is a real broker handle, so selecting it is an authority decision and
    must not be downgraded to a dropped ref.
    """
    with pytest.raises(NonRepairableEvidenceRejection, match="launch-integrity"):
        _validate_claims_envelope(
            kind,
            [{"row_id": "row-1", "execution_refs": ["turn:observation-1"]}],
            catalog=[{
                "execution_ref": "turn:observation-1",
                "outcome": "passed",
                "provenance": "parent-observed",
                **launch_state,
            }],
        )


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_sole_unverified_suite_start_selector_is_not_rejected_before_authentication_1659(kind):
    """`no-authority-granted`: the selector is kept for the non-terminal post-auth check."""
    parsed = _validate_claims_envelope(
        kind,
        [{"row_id": "row-1", "execution_refs": ["turn:observation-1"]}],
        catalog=[{
            "execution_ref": "turn:observation-1",
            "outcome": "passed",
            "provenance": "parent-observed",
            "wrapper_bootstrap": "verified",
            "inner_exec": "started",
            "suite_start": "unknown",
        }],
    )
    [claim] = parsed.risk_test_matrix_claims.claims
    assert claim.execution_refs == ("turn:observation-1",)


@pytest.mark.parametrize(
    "environment_change, expected_state",
    [(None, "equivalent"), ("TEST_INPUT", "not-compared"),
     ("CODEX_TOOL_CALL_ID_SUFFIX", "not-compared"), ("missing-identity", "unknown")],
)
def test_reconciled_codex_rerun_matrix_admission(environment_change, expected_state):
    from coding_review_agent_loop.local_test_evidence import (
        RESTORED_CLEARANCE_REFUSED_CAVEAT,
        EnvironmentIdentityRegistry, LocalTestObservation, TreeAttribution,
        reconcile_test_observations,
    )
    from coding_review_agent_loop.protocol_risk import (
        SemanticRiskCoverageClaim,
        SemanticRiskCoverageClaims,
        derive_risk_test_matrix_evidence,
        parse_risk_test_matrix,
        risk_test_matrix_identity,
    )

    registry = EnvironmentIdentityRegistry()
    stable = {"TEST_INPUT": "one", "CODEX_TOOL_CALL_ID_SUFFIX": "one"}
    first_environment = {**stable, "CODEX_TOOL_CALL_ID": "call-one"}
    later_environment = {**stable, "CODEX_TOOL_CALL_ID": "call-two"}
    if environment_change in stable:
        later_environment[environment_change] = "two"
    observations = []
    for index, environment in enumerate((first_environment, later_environment)):
        observations.append(LocalTestObservation(
            command=("python", "-m", "pytest", "tests/test_protocol.py"),
            normalized_command="python -m pytest tests/test_protocol.py",
            outcome="passed", returncode=0, provenance="parent-observed",
            receipt_id=f"receipt-{index}", execution_ref=f"ref-{index}",
            turn_id="turn-current", timestamp=f"2026-09-10T10:0{index}:00+00:00",
            environment_state="not-compared",  # as the broker records a live run
            attribution=TreeAttribution(
                state="current-head", head="head-1", tracked_digest="tree-1", stable=True,
            ),
            environment_identity=(
                None if index == 1 and environment_change == "missing-identity"
                else registry.capture(environment)
            ),
            wrapper_bootstrap="verified", inner_exec="started", suite_start="verified",
        ))
    reconciled = reconcile_test_observations(observations, registry=registry)
    later = reconciled.observations[1]
    assert later.environment_state == expected_state
    matrix = parse_risk_test_matrix({
        "applicability": "applicable", "important_exclusions": [],
        "rows": [{
            "row_id": "codex-rerun", "label": "Codex rerun", "entry_path_or_mode": "reconciliation",
            "initial_state": "earlier receipt", "event": "passing rerun", "expected_outcome": "admitted",
            "forbidden_side_effects": ["no uncompared environment admitted"],
            "proposed_test_level": "unit", "proposed_test_location": "tests/test_protocol.py",
            "applicability": "applicable", "related_scope_item_ids": ["scope-rerun"],
            "execution_owner": "one-shot",
        }],
    })
    claim = SemanticRiskCoverageClaim(
        row_id="codex-rerun", execution_refs=("ref-1",),
        test_identifiers=("tests/test_protocol.py::test_reconciled_codex_rerun_matrix_admission",),
        test_locations=("tests/test_protocol.py",), workflow_path_claim="reconciliation",
        outcome_assertions=("passing rerun is admitted",),
        forbidden_effect_assertions=("no uncompared environment admitted",), test_level="unit",
    )
    derived = derive_risk_test_matrix_evidence(
        matrix=matrix, claims=SemanticRiskCoverageClaims((claim,)),
        observations=reconciled.observations, execution_catalog=reconciled.observations,
        invocation_id="turn-current", current_head="head-1", current_tree_digest="tree-1",
        authenticated_checkout_head="head-1", authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )
    [row] = derived.evidence.rows
    if expected_state != "unknown":
        # Issue #2290: a pass in another environment is admitted as well.
        assert row.status == "verified"
        [citation] = row.evidence_citations
        assert citation.receipt_id == "receipt-1"
        assert citation.claim == "current-result"
        assert later.caveats == (
            () if expected_state == "equivalent" else (RESTORED_CLEARANCE_REFUSED_CAVEAT,)
        )
        assert derived.diagnostics == ()
    else:
        assert row.status == "stale/unverified"
        assert row.evidence_citations == ()
        assert any(item.code == "inadmissible-execution" for item in derived.diagnostics)


def _derive_1659(observation):
    from types import SimpleNamespace

    from coding_review_agent_loop.protocol_risk import (
        SemanticRiskCoverageClaim,
        SemanticRiskCoverageClaims,
        derive_risk_test_matrix_evidence,
        parse_risk_test_matrix,
        risk_test_matrix_identity,
    )

    matrix = parse_risk_test_matrix({
        "applicability": "applicable",
        "important_exclusions": [],
        "rows": [{
            "row_id": "row-1", "label": "Behaviour", "entry_path_or_mode": "agent-loop pr",
            "initial_state": "approved plan", "event": "coder reports", "expected_outcome": "outcome",
            "forbidden_side_effects": ["none"], "proposed_test_level": "unit",
            "proposed_test_location": "tests/test_x.py", "applicability": "applicable",
            "related_scope_item_ids": ["scope-1"], "execution_owner": "one-shot",
        }],
    })
    values = dict(
        execution_ref="ref-1", receipt_id="receipt-1",
        command=("python3", "scripts/x.py"), normalized_command="python3 scripts/x.py",
        outcome="passed", provenance="parent-observed", turn_id="turn-current",
        attribution={
            "state": "current-head", "head": "head-1", "tracked_digest": "tree-1",
            "stable": True, "untracked_input": False, "caveats": [],
        },
        environment_state="not-compared", superseded_by=None, caveats=(),
        wrapper_bootstrap="verified", inner_exec="started", suite_start="unknown",
    )
    values.update(observation)
    observed = SimpleNamespace(**values)
    claim = SemanticRiskCoverageClaim(
        row_id="row-1", execution_refs=("ref-1",), test_identifiers=("tests/test_x.py::test_it",),
        test_locations=("tests/test_x.py",), workflow_path_claim="agent-loop pr",
        outcome_assertions=("holds",), forbidden_effect_assertions=("none",),
    )
    return derive_risk_test_matrix_evidence(
        matrix=matrix, claims=SemanticRiskCoverageClaims((claim,)),
        observations=(observed,), execution_catalog=(observed,), invocation_id="turn-current",
        current_head="head-1", current_tree_digest="tree-1",
        authenticated_checkout_head="head-1", authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )


def test_sole_unverified_suite_start_is_refused_after_authentication_with_runner_advice_1659():
    """`no-authority-granted`: unverified row, no citation, an explanatory diagnostic."""
    from coding_review_agent_loop.protocol_risk import (
        capture_observation_class,
    )
    from coding_review_agent_loop.test_runtime import CITABLE_TEST_RUNNERS_SUMMARY

    derived = _derive_1659({})
    [row] = derived.evidence.rows
    assert row.status == "stale/unverified"
    assert row.evidence_citations == ()
    [diagnostic] = [item for item in derived.diagnostics if item.code == "inadmissible-execution"]
    assert "suite_start=unknown" in diagnostic.message
    assert CITABLE_TEST_RUNNERS_SUMMARY in diagnostic.message
    assert "Wrap the check in a pytest test" in diagnostic.message
    assert derived.row_capture_classifications["row-1"] == {
        "class": "not-capture-limited",
        "observation_classes": ["pass-unauthoritative"],
        "disqualifiers": ["suite-start-unverified"],
    }
    assert capture_observation_class(
        {"outcome": "passed", "provenance": "parent-observed", "wrapper_bootstrap": "verified",
         "inner_exec": "started", "suite_start": "unknown",
         "attribution": {"state": "current-head", "stable": True}}
    ) == "pass-unauthoritative"


def test_other_unauthoritative_pass_keeps_the_plain_diagnostic_and_capture_class_1659():
    derived = _derive_1659({"wrapper_bootstrap": "unknown"})
    [diagnostic] = [item for item in derived.diagnostics if item.code == "inadmissible-execution"]
    assert "Citable runners" not in diagnostic.message
    assert derived.row_capture_classifications["row-1"]["class"] == "capture-limited"


def test_post_auth_unverified_suite_diagnostic_keeps_the_node_test_hint_1659():
    """A plain ``node <file>`` keeps its #1294 rerun hint, now in the non-terminal diagnostic."""
    from coding_review_agent_loop.local_test_evidence import LocalTestObservation
    from coding_review_agent_loop.protocol_risk import (
        SemanticRiskCoverageClaim,
        SemanticRiskCoverageClaims,
        derive_risk_test_matrix_evidence,
        parse_risk_test_matrix,
        risk_test_matrix_identity,
    )

    observation = LocalTestObservation(
        command=("node", "tests/test_x.js"), outcome="passed", provenance="parent-observed",
        execution_ref="ref-1", cwd="/tmp/hint-workdir",
        wrapper_bootstrap="verified", inner_exec="started", suite_start="unknown",
    )
    matrix = parse_risk_test_matrix({
        "applicability": "applicable", "important_exclusions": [],
        "rows": [{
            "row_id": "row-1", "label": "Behaviour", "entry_path_or_mode": "agent-loop pr",
            "initial_state": "approved plan", "event": "coder reports", "expected_outcome": "outcome",
            "forbidden_side_effects": ["none"], "proposed_test_level": "unit",
            "proposed_test_location": "tests/test_x.py", "applicability": "applicable",
            "related_scope_item_ids": ["scope-1"], "execution_owner": "one-shot",
        }],
    })
    claim = SemanticRiskCoverageClaim(
        row_id="row-1", execution_refs=("ref-1",), test_identifiers=("tests/test_x.js",),
        test_locations=("tests/test_x.js",), workflow_path_claim="agent-loop pr",
        outcome_assertions=("holds",), forbidden_effect_assertions=("none",),
    )
    derived = derive_risk_test_matrix_evidence(
        matrix=matrix, claims=SemanticRiskCoverageClaims((claim,)),
        observations=(observation,), execution_catalog=(observation,), invocation_id=None,
        current_head=None, current_tree_digest=None,
        authenticated_checkout_head=None, authenticated_tree_clean=True,
        expected_identity=risk_test_matrix_identity(matrix),
    )
    [diagnostic] = [item for item in derived.diagnostics if item.code == "inadmissible-execution"]
    assert "node --test tests/test_x.js" in diagnostic.message
    assert derived.evidence.rows[0].evidence_citations == ()


_FAILING_LAUNCH_CATALOG_926 = [
    *_ADMISSIBLE_CATALOG,
    {
        "execution_ref": "turn:observation-2",
        "outcome": "passed",
        "provenance": "parent-observed",
        "wrapper_bootstrap": "failed",
        "inner_exec": "started",
        "suite_start": "verified",
    },
]


def _claim_for_row_926(row_id: object, refs: list[str]) -> dict[str, object]:
    claim = _complete_semantic_claim()
    claim["row_id"] = row_id
    claim["execution_refs"] = refs
    return claim


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
@pytest.mark.parametrize(
    "degraded_row_id",
    [
        "row-1",  # duplicated approved row (the other copy is valid)
        "row-unknown",  # well-formed but unapproved
        "finding-3",  # malformed
        7,  # mistyped
    ],
)
def test_semantic_matrix_claim_row_id_degradation_keeps_selector_authority_fatal_926(
    kind, degraded_row_id
):
    """A row-ID defect must not skip the unchanged non-row-ID authority checks.

    Before #926 each of these follow-ups was rejected; a degraded row ID now
    only decides whether the claim is kept, after the selector rules ran.
    """
    claims = [
        _claim_for_row_926(degraded_row_id, ["turn:observation-2"]),
        _claim_for_row_926("row-1", ["turn:observation-1"]),
    ]
    with pytest.raises(NonRepairableEvidenceRejection, match="launch-integrity"):
        _validate_claims_envelope(
            kind, claims, row_ids=("row-1", "row-2"), catalog=_FAILING_LAUNCH_CATALOG_926
        )


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
@pytest.mark.parametrize("refs", [[], ["turn:observation-1", "turn:observation-1"]])
@pytest.mark.parametrize(
    ("degraded_row_id", "rule"),
    [
        ("row-1", "claimed more than once"),
        ("row-unknown", "outside the approved enforceable set"),
        ("finding-3", "not a valid matrix-specific identifier"),
    ],
)
def test_semantic_matrix_claim_row_id_rule_wins_over_selector_defect_927(
    kind, refs, degraded_row_id, rule
):
    """#927: selector-shape defects now degrade too, and the row-ID rule wins.

    Exactly one record is kept for the degraded claim, so an unapproved row
    keeps its ``unapproved-row-claim`` pairing.
    """
    claims = [
        _claim_for_row_926(degraded_row_id, refs),
        _claim_for_row_926("row-1", ["turn:observation-1"]),
    ]
    parsed = _validate_claims_envelope(
        kind, claims, row_ids=("row-1", "row-2"), catalog=_ADMISSIBLE_CATALOG
    )
    records = [
        record for record in parsed.risk_test_matrix_claims.degradations
        if record.element_path.endswith("[0].row_id")
    ]
    assert len(records) == 1
    assert rule in records[0].rule
    assert not any(
        record.element_path.endswith("[0].execution_refs")
        for record in parsed.risk_test_matrix_claims.degradations
    )


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_semantic_matrix_claim_duplicate_row_wins_over_fact_typing_927(kind):
    duplicate = _claim_for_row_926("row-1", ["turn:observation-1"])
    duplicate["test_identifiers"] = [7]
    claims = [duplicate, _claim_for_row_926("row-1", ["turn:observation-1"])]
    parsed = _validate_claims_envelope(
        kind, claims, row_ids=("row-1", "row-2"), catalog=_ADMISSIBLE_CATALOG
    )
    claims_carrier = parsed.risk_test_matrix_claims
    assert claims_carrier.claims == ()
    assert len(claims_carrier.degradations) == 2
    assert all("more than once" in record.rule for record in claims_carrier.degradations)


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_semantic_matrix_claim_valid_duplicates_still_degrade_926(kind):
    catalog = [
        *_ADMISSIBLE_CATALOG,
        {"execution_ref": "turn:observation-2", "outcome": "passed", "provenance": "parent-observed"},
    ]
    parsed = _validate_claims_envelope(
        kind,
        [
            _claim_for_row_926("row-1", ["turn:observation-1"]),
            _claim_for_row_926("row-2", ["turn:observation-2"]),
            _claim_for_row_926("row-1", ["turn:observation-2"]),
        ],
        row_ids=("row-1", "row-2"),
        catalog=catalog,
    )
    claims = parsed.risk_test_matrix_claims
    assert [claim.row_id for claim in claims.claims] == ["row-2"]
    assert len(claims.degradations) == 2
    assert all("more than once" in record.rule for record in claims.degradations)


def test_semantic_matrix_claim_catalog_collision_still_rejects():
    entry = {"execution_ref": "turn:observation-1", "outcome": "passed", "provenance": "parent-observed"}
    with pytest.raises(NonRepairableEvidenceRejection, match="colliding execution_ref"):
        _validate_claims_envelope(
            "issue_implementation",
            [{"row_id": "row-1", "execution_refs": [_COMMAND_REF]}],
            catalog=[entry, dict(entry)],
        )


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_semantic_matrix_claims_share_one_admissible_selector_across_rows(kind):
    # Regression for #865: one wrapper run covering several rows is valid
    # evidence for each of them and must not reject the envelope.
    catalog = [
        *_ADMISSIBLE_CATALOG,
        {"execution_ref": "turn:observation-2", "outcome": "passed", "provenance": "parent-observed"},
    ]
    parsed = _validate_claims_envelope(
        kind,
        [
            {"row_id": "row-1", "execution_refs": ["turn:observation-1"]},
            {"row_id": "row-2", "execution_refs": ["turn:observation-1", "turn:observation-2"]},
        ],
        row_ids=("row-1", "row-2"),
        catalog=catalog,
    )

    first, second = parsed.risk_test_matrix_claims.claims
    assert first.execution_refs == ("turn:observation-1",)
    assert second.execution_refs == ("turn:observation-1", "turn:observation-2")


def test_semantic_matrix_claim_duplicate_selector_within_one_row_drops_the_claim():
    """#927: a repeated selector drops the claim; it is never silently deduplicated."""
    parsed = _validate_claims_envelope(
        "issue_implementation",
        [{"row_id": "row-1", "execution_refs": ["turn:observation-1", "turn:observation-1"]}],
        row_ids=("row-1",),
    )
    assert parsed.risk_test_matrix_claims.claims == ()
    [record] = parsed.risk_test_matrix_claims.degradations
    assert record.element_path == "issue_implementation.risk_test_matrix_claims[0].execution_refs"
    assert "more than once" in record.rule


def test_semantic_matrix_claims_without_catalog_keep_selectors_verbatim():
    from coding_review_agent_loop.protocol_risk import (
        _parse_semantic_risk_coverage_claims,
    )

    parsed = _parse_semantic_risk_coverage_claims(
        [{"row_id": "row-1", "execution_refs": [_COMMAND_REF, "anything"]}],
        context="claims",
        expected_row_ids=["row-1"],
    )
    claim = parsed.claims[0]
    assert claim.execution_refs == (_COMMAND_REF, "anything")
    assert claim.dropped_execution_refs == ()
    assert claim.caveats == ()
    # #927: without a catalog an over-field-bound selector drops the claim.
    dropped = _parse_semantic_risk_coverage_claims(
        [{"row_id": "row-1", "execution_refs": ["x" * 1_025]}],
        context="claims",
        expected_row_ids=["row-1"],
    )
    assert dropped.claims == ()
    [record] = dropped.degradations
    assert record.rule == "selector exceeds the field bound without a catalog"


def test_shared_semantic_claim_example_parses_through_claim_parser():
    from coding_review_agent_loop.protocol_risk import (
        SEMANTIC_RISK_CLAIM_KEYS,
        _parse_semantic_risk_coverage_claims,
        semantic_risk_claim_example,
        semantic_risk_claim_example_json,
    )

    example = json.loads(semantic_risk_claim_example_json())
    assert tuple(example) == SEMANTIC_RISK_CLAIM_KEYS
    assert example == semantic_risk_claim_example()
    parsed = _parse_semantic_risk_coverage_claims(
        [example],
        context="example",
        expected_row_ids=[example["row_id"]],
        execution_catalog=[{
            "execution_ref": example["execution_refs"][0],
            "outcome": "passed",
            "provenance": "parent-observed",
        }],
    )
    claim = parsed.claims[0]
    assert claim.test_identifiers and claim.test_locations
    assert claim.workflow_path_claim
    assert claim.outcome_assertions and claim.forbidden_effect_assertions


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("wrapper_bootstrap", "failed"),
        ("inner_exec", "failed"),
        ("suite_start", "not-started"),
    ],
)
def test_semantic_matrix_claims_reject_known_launch_integrity_failures_before_auth(
    kind, field, value
):
    claim = {
        "row_id": "row-1",
        "execution_refs": ["turn:observation-1"],
        "test_identifiers": ["test_protocol"],
        "test_locations": ["tests/test_protocol.py"],
        "workflow_path_claim": "The implementation path ran.",
        "outcome_assertions": ["The test passed."],
        "forbidden_effect_assertions": ["No evidence was invented."],
    }
    payload = {
        "schema_version": 1,
        "kind": kind,
        "state": "blocking",
        "summary": "Implemented the change.",
        "human_requirement_dispositions": [],
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
        "risk_test_matrix_claims": [claim],
    }
    if kind == "issue_implementation":
        payload["pr_number"] = 77
    else:
        payload.update({"addressed_items": [], "remaining_items": []})
    text = json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    launch_state = {
        "wrapper_bootstrap": "verified",
        "inner_exec": "started",
        "suite_start": "verified",
    }
    launch_state[field] = value

    validator = (
        validate_structured_issue_implementation
        if kind == "issue_implementation"
        else validate_structured_coder_followup
    )
    with pytest.raises(NonRepairableEvidenceRejection, match="launch-integrity"):
        validator(
            text,
            delivered_risk_test_matrix_row_ids=["row-1"],
            execution_catalog=[{
                "execution_ref": "turn:observation-1",
                "outcome": "passed",
                "provenance": "parent-observed",
                **launch_state,
            }],
        )


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_fresh_coder_contract_rejects_model_authored_canonical_matrix_evidence(kind):
    payload = {
        "schema_version": 1,
        "kind": kind,
        "state": "blocking",
        "summary": "The implementation is complete.",
        "human_requirement_dispositions": [],
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
        "risk_test_matrix_evidence": {
            "matrix_identity": "a" * 64,
            "rows": [],
        },
    }
    if kind == "issue_implementation":
        payload["pr_number"] = 77
    else:
        payload.update({"addressed_items": [], "remaining_items": []})
    text = json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"

    validator = (
        validate_structured_issue_implementation
        if kind == "issue_implementation"
        else validate_structured_coder_followup
    )
    with pytest.raises(AgentLoopError, match="risk_test_matrix_evidence"):
        validator(text)


def test_historical_issue_implementation_parser_keeps_accepted_canonical_evidence_readable():
    payload = _issue_implementation_text(pr_number=77)
    raw, end = json.JSONDecoder().raw_decode(payload.lstrip())
    raw["risk_test_matrix_evidence"] = {
        "matrix_identity": "a" * 64,
        "rows": [],
    }
    historical = json.dumps(raw) + payload.lstrip()[end:]

    parsed = parse_historical_structured_issue_implementation(historical)

    assert parsed is not None
    assert parsed.risk_test_matrix_evidence is not None


def test_validate_structured_coder_followup_accepts_exact_test_observation_shape():
    payload = json.dumps({
        "schema_version": 1, "kind": "coder_followup", "state": "blocking",
        "summary": "Ran a focused check.", "addressed_items": [], "remaining_items": [],
        "human_requirement_dispositions": [],
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
        "test_observations": [{
            "command": "python -m pytest tests/test_protocol.py -q",
            "receipt_id": "opaque-receipt", "claim": "current-result",
        }],
    }) + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    parsed = validate_structured_coder_followup(payload)
    assert parsed is not None
    assert parsed.test_observations[0].receipt_id == "opaque-receipt"

    invalid = payload.replace(
        '"claim": "current-result"',
        '"claim": "current-result", "unexpected": true',
    )
    # #927: an item-level citation defect drops that citation with a record.
    degraded = validate_structured_coder_followup(invalid)
    assert degraded.test_observations == ()
    [record] = degraded.test_observation_degradations
    assert record.element_path == "coder_followup.test_observations[0]"
    assert record.outcome == "citation-dropped"
    assert "unexpected" in record.observed_preview


def test_validate_structured_coder_followup_accepts_optional_item_notes():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "Addressed the parser; deferred the docs.",
                "addressed_items": ["item-1"],
                "remaining_items": ["item-2"],
                "addressed_item_notes": {"item-1": "Added parsing coverage."},
                "remaining_item_notes": {"item-2": "Deferred until the docs owner weighs in."},
                "human_requirement_dispositions": [],
                "human_requirements": {
                    "addressed_ids": [],
                    "checked_discussion_directly": False,
                },
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    parsed = validate_structured_coder_followup(payload)

    assert parsed is not None
    assert parsed.addressed_item_notes == {"item-1": "Added parsing coverage."}
    assert parsed.remaining_item_notes == {
        "item-2": "Deferred until the docs owner weighs in."
    }


def test_validate_structured_coder_followup_drops_note_for_unlisted_item(caplog):
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "Addressed one item.",
                "addressed_items": ["item-1"],
                "remaining_items": [],
                "human_requirement_dispositions": [],
                "addressed_item_notes": {"item-2": "This note is stale."},
                "human_requirements": {
                    "addressed_ids": [],
                    "checked_discussion_directly": False,
                },
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    # #2114: a note keyed to an unlisted ID is dropped with a warning.
    caplog.set_level("WARNING")
    parsed = validate_structured_coder_followup(payload)
    assert parsed.addressed_item_notes == {}
    assert "item-2" in caplog.text and "not listed in coder_followup.addressed_items" in caplog.text


@pytest.mark.parametrize("bad_note", ["", "   ", 5, None])
def test_validate_structured_coder_followup_rejects_invalid_note_values(bad_note):
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "Addressed one item.",
                "addressed_items": ["item-1"],
                "remaining_items": [],
                "human_requirement_dispositions": [],
                "addressed_item_notes": {"item-1": bad_note},
                "human_requirements": {
                    "addressed_ids": [],
                    "checked_discussion_directly": False,
                },
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="coder_followup.addressed_item_notes.item-1"):
        validate_structured_coder_followup(payload)


def test_validate_structured_coder_followup_returns_none_when_no_structured_candidate_exists():
    assert (
        validate_structured_coder_followup(
            "Implemented the fix.\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
        )
        is None
    )


def test_validate_structured_coder_followup_rejects_unknown_keys_in_structured_candidate():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "approved",
                "summary": "Done.",
                "addressed_items": [],
                "remaining_items": [],
                "human_requirement_dispositions": [],
                "human_requirements": {
                    "addressed_ids": [],
                    "checked_discussion_directly": True,
                    # #2114: a non-string extra still rejects.
                    "extra": 1,
                },
            }
        )
        + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="unknown field\\(s\\): extra"):
        validate_structured_coder_followup(payload)


def test_validate_structured_coder_followup_rejects_footer_state_mismatch():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "Done.",
                "addressed_items": [],
                "remaining_items": [],
                "human_requirement_dispositions": [],
                "human_requirements": {
                    "addressed_ids": [],
                    "checked_discussion_directly": True,
                },
            }
        )
        + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="footer AGENT_STATE must match the payload state"):
        validate_structured_coder_followup(payload)


def test_validate_structured_coder_followup_rejects_trailing_prose_after_footer():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "Done.",
                "addressed_items": [],
                "remaining_items": [],
                "human_requirement_dispositions": [],
                "human_requirements": {
                    "addressed_ids": [],
                    "checked_discussion_directly": True,
                },
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex\nextra"
    )

    with pytest.raises(AgentLoopError, match="may not include trailing prose"):
        validate_structured_coder_followup(payload)


def test_validate_structured_coder_followup_accepts_disputed_items_with_evidence():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "Fixed item-1; disputing item-2 with evidence.",
                "addressed_items": ["item-1"],
                "remaining_items": [],
                "human_requirement_dispositions": [],
                "disputed_items": ["item-2"],
                "dispute_evidence": {"item-2": "Checked the official docs: $1.50/1M is correct."},
                "human_requirements": {
                    "addressed_ids": [],
                    "checked_discussion_directly": False,
                },
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    parsed = validate_structured_coder_followup(payload)

    assert parsed is not None
    assert parsed.addressed_items == ("item-1",)
    assert parsed.remaining_items == ()
    assert parsed.disputed_items == ("item-2",)
    assert parsed.dispute_evidence == {"item-2": "Checked the official docs: $1.50/1M is correct."}


def test_validate_structured_coder_followup_accepts_empty_disputed_items():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "No disputes.",
                "addressed_items": ["item-1"],
                "remaining_items": [],
                "human_requirement_dispositions": [],
                "disputed_items": [],
                "human_requirements": {
                    "addressed_ids": [],
                    "checked_discussion_directly": False,
                },
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    parsed = validate_structured_coder_followup(payload)

    assert parsed is not None
    assert parsed.disputed_items == ()
    assert parsed.dispute_evidence == {}


def test_validate_structured_coder_followup_rejects_disputed_item_also_in_addressed():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "Duplicate classification.",
                "addressed_items": ["item-1"],
                "remaining_items": [],
                "disputed_items": ["item-1"],
                "dispute_evidence": {"item-1": "Evidence provided but item also in addressed."},
                "human_requirement_dispositions": [],
                "human_requirements": {
                    "addressed_ids": [],
                    "checked_discussion_directly": False,
                },
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="listed unresolved reviewer item IDs more than once"):
        validate_structured_coder_followup(payload)


def test_validate_structured_coder_followup_drops_evidence_for_non_disputed_item(caplog):
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "Evidence for wrong item.",
                "addressed_items": ["item-1"],
                "remaining_items": [],
                "disputed_items": [],
                "dispute_evidence": {"item-1": "Evidence for an addressed item, not disputed."},
                "human_requirement_dispositions": [],
                "human_requirements": {
                    "addressed_ids": [],
                    "checked_discussion_directly": False,
                },
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    # #2114: evidence keyed to an unlisted ID claims nothing and is dropped.
    caplog.set_level("WARNING")
    parsed = validate_structured_coder_followup(payload)
    assert parsed.dispute_evidence == {}
    assert "not listed in coder_followup.disputed_items" in caplog.text


def test_validate_structured_coder_followup_rejects_disputed_item_without_evidence():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "coder_followup",
                "state": "blocking",
                "summary": "Disputing without evidence.",
                "addressed_items": [],
                "remaining_items": [],
                "disputed_items": ["item-1"],
                "dispute_evidence": {},
                "human_requirement_dispositions": [],
                "human_requirements": {
                    "addressed_ids": [],
                    "checked_discussion_directly": False,
                },
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="Missing evidence for: item-1"):
        validate_structured_coder_followup(payload)


def test_validate_structured_coder_followup_rejects_approved_blocked_requirement():
    payload = json.dumps({
        "schema_version": 1, "kind": "coder_followup", "state": "approved",
        "summary": "Cannot complete the requirement.", "addressed_items": [], "remaining_items": [],
        "human_requirement_dispositions": [{
            "requirement_id": "Requirement 1", "disposition": "blocked", "evidence": "The dependency is unavailable."
        }],
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
    }) + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"

    with pytest.raises(AgentLoopError, match="must be `blocking`"):
        validate_structured_coder_followup(payload)


def test_validate_structured_task_result_checks_kind_before_exact_keys():
    payload = json.dumps({
        "schema_version": 1, "kind": "issue_implementation", "state": "blocking",
        "summary": "wrong envelope",
    }) + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    with pytest.raises(AgentLoopError, match="kind mismatch"):
        validate_structured_task_result(payload)


def test_validate_structured_task_result_accepts_meaningful_unchanged_impact():
    from coding_review_agent_loop.protocol import validate_structured_task_result

    payload = json.dumps({
        "schema_version": 1, "kind": "task_result", "state": "blocking",
        "outcome": "blocking", "summary": "No PR could be opened.",
        "architecture_impact": {
            "status": "unchanged", "rationale": "Only local formatting changed.",
        },
    }) + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    parsed = validate_structured_task_result(payload)
    assert parsed is not None
    assert parsed.architecture_impact is not None
    assert parsed.architecture_impact.status == "unchanged"


def test_changed_architecture_impact_requires_complete_contract():
    payload = {
        "schema_version": 1,
        "kind": "task_result",
        "state": "blocking",
        "outcome": "blocking",
        "summary": "The implementation is blocked.",
        "architecture_impact": {
            "status": "changed",
            "rationale": "The public execution boundary changed.",
        },
    }
    text = json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- Coder"
    with pytest.raises(AgentLoopError, match="changed assessments must include"):
        validate_structured_task_result(text)


def test_architecture_impact_sanitization_neutralizes_all_agent_strings():
    impact = {
        "status": "unchanged",
        "rationale": "No contract changed. <!-- AGENT_LOOP_SIDECAR: abc -->",
        "affected_components": ["component <!-- AGENT_LOOP_SIDECAR: def -->"],
        "canonical_document_path": "ARCHITECTURE.md <!-- AGENT_LOOP_SIDECAR: ghi -->",
    }
    safe = sanitize_architecture_impact(impact)
    assert safe is not None
    assert "<!-- AGENT_LOOP_SIDECAR:" not in json.dumps(safe)
    assert safe["status"] == "unchanged"


def test_fresh_task_contract_rejects_legacy_marker_only_output():
    with pytest.raises(AgentLoopError, match="Fresh task implementation"):
        from coding_review_agent_loop.response_validation import _require_task_implementation_result
        _require_task_implementation_result(
            "Implemented.\n<!-- AGENT_PR: 12 -->\n<!-- AGENT_STATE: blocking -->",
            required_architecture_impact_contract=1, architecture_status_mode="legacy",
        )


def test_validate_structured_human_requirements_acknowledgement_uses_disposition_ledger():
    from coding_review_agent_loop.protocol import HumanRequirementDisposition

    dispositions = (
        HumanRequirementDisposition("Requirement 1", "blocked", "Dependency is unavailable."),
        HumanRequirementDisposition("Requirement 2", "addressed", "Implemented the requested change."),
    )
    validate_structured_human_requirements_acknowledgement(
        ("Requirement 2",), dispositions=dispositions, checked_discussion_directly=False,
        surfaced_requirement_ids=("Requirement 1", "Requirement 2"), requires_direct_discussion_ack=False,
    )

    # #2114: with dispositions present, addressed_ids is derived from them, so
    # a differing list is replaced (with a warning) rather than rejected.
    validate_structured_human_requirements_acknowledgement(
        ("Requirement 1", "Requirement 2"), dispositions=dispositions, checked_discussion_directly=False,
        surfaced_requirement_ids=("Requirement 1", "Requirement 2"), requires_direct_discussion_ack=False,
    )


@pytest.mark.parametrize(
    ("addressed_ids", "checked_discussion_directly", "surfaced_ids", "requires_direct_discussion_ack", "message"),
    [
        (
            ("Requirement 1",),
            False,
            ("Requirement 1", "Requirement 2"),
            False,
            "did not address all surfaced signed human requirement IDs",
        ),
        (
            ("Requirement 99",),
            False,
            ("Requirement 1",),
            False,
            "referenced unknown signed human requirement IDs",
        ),
        (
            (),
            False,
            (),
            True,
            "must acknowledge that the prompt omitted the detailed signed human requirements",
        ),
    ],
)
def test_validate_structured_human_requirements_acknowledgement_rejects_invalid_payloads(
    addressed_ids,
    checked_discussion_directly,
    surfaced_ids,
    requires_direct_discussion_ack,
    message,
):
    with pytest.raises(AgentLoopError, match=message):
        validate_structured_human_requirements_acknowledgement(
            addressed_ids,
            checked_discussion_directly=checked_discussion_directly,
            surfaced_requirement_ids=surfaced_ids,
            requires_direct_discussion_ack=requires_direct_discussion_ack,
        )


def test_risk_matrix_prompt_examples_match_strict_wire_key_sets():
    examples = risk_test_matrix_prompt_examples()
    applicable = examples["applicable"]
    row = applicable["rows"][0]
    change = examples["changes"][0]

    assert set(applicable) == set(RISK_TEST_MATRIX_REQUIRED_KEYS)
    assert set(row) == set(RISK_TEST_MATRIX_ROW_KEYS)
    assert set(change) == set(RISK_TEST_MATRIX_CHANGE_KEYS)
    assert parse_risk_test_matrix(applicable).is_applicable
    assert not parse_risk_test_matrix(examples["not_applicable"]).is_applicable
    assert parse_risk_test_matrix_changes(examples["changes"])


def test_validate_structured_plan_revision_accepts_v1_payload():
    payload = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plan_revision",
                "state": "blocking",
                "summary": "Revised the plan to cover rollback testing.",
                "prior_plan_item_dispositions": [
                    {"item_id": "item-1", "disposition": "resolved", "note": "Covered in the new tests."}
                ],
                "plan_steps": ["Update protocol.py.", "Add regression tests."],
            }
        )
        + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex"
    )

    parsed = validate_structured_plan_revision(payload)

    assert parsed is not None
    assert parsed.state == "blocking"
    assert [(item.item_id, item.disposition) for item in parsed.prior_plan_item_dispositions] == [
        ("item-1", "resolved")
    ]
    assert parsed.plan_steps == ("Update protocol.py.", "Add regression tests.")


def test_matrixless_plan_revision_rejects_unsolicited_generation_one_matrix():
    payload, end = json.JSONDecoder().raw_decode(structured_plan_revision())
    payload.update(
        {
            "risk_test_matrix_contract_version": 1,
            "risk_test_matrix": {
                "applicability": "not-applicable",
                "rows": [],
                "important_exclusions": [],
                "not_applicable_rationale": "The historical plan has no stateful transition surface.",
            },
            "risk_test_matrix_changes": [],
        }
    )
    revision = json.dumps(payload) + structured_plan_revision()[end:]

    with pytest.raises(AgentLoopError, match="historical matrix-less"):
        validate_structured_plan_revision(
            revision,
            reject_unsolicited_risk_test_matrix_contract=True,
        )


def test_validate_structured_plan_revision_accepts_deferred_stages():
    revision = structured_plan_revision(
        deferred_stages=[
            {"title": "Auth flow overhaul", "summary": "Split out follow-up work."}
        ],
    )

    parsed = validate_structured_plan_revision(revision)

    assert parsed is not None
    assert parsed.deferred_stages == (
        DeferredStage(title="Auth flow overhaul", summary="Split out follow-up work."),
    )


def test_validate_structured_plan_revision_defaults_deferred_stages_to_empty():
    revision = structured_plan_revision()

    parsed = validate_structured_plan_revision(revision)

    assert parsed is not None
    assert parsed.deferred_stages == ()


def test_validate_structured_plan_revision_rejects_duplicate_deferred_stage_title():
    revision = structured_plan_revision(
        deferred_stages=[
            {"title": "Auth flow", "summary": "First."},
            {"title": "auth   flow", "summary": "Second, duplicate title."},
        ],
    )

    with pytest.raises(AgentLoopError, match="duplicate stage title"):
        validate_structured_plan_revision(revision)


def test_validate_structured_plan_state_accepts_deferred_stages():
    plan_state = structured_plan_state(
        deferred_stages=[{"title": "Billing follow-up", "summary": "Out of scope for now."}],
    )

    parsed = validate_structured_plan_state(plan_state)

    assert parsed is not None
    assert parsed.deferred_stages == (
        DeferredStage(title="Billing follow-up", summary="Out of scope for now."),
    )


def test_typed_plan_categories_keep_only_child_stages_eligible_for_materialization():
    parsed = validate_structured_plan_state(
        structured_plan_state(
            child_stages=[{"title": "3A implementation", "summary": "New bounded work."}],
            external_dependencies=[{"title": "#481", "summary": "Existing external gate."}],
            deferred_work=[{"title": "Stage 4", "summary": "Future work."}],
            plan_actions=[
                {"title": "Post-approval child issue materialization", "summary": "Tracker task."}
            ],
        )
    )

    assert parsed is not None
    assert [stage.title for stage in parsed.typed_stages.child_stages] == ["3A implementation"]
    assert [stage.title for stage in parsed.typed_stages.external_dependencies] == ["#481"]
    assert [stage.title for stage in parsed.typed_stages.deferred_work] == ["Stage 4"]
    assert [stage.title for stage in parsed.typed_stages.plan_actions] == [
        "Post-approval child issue materialization"
    ]


@pytest.mark.parametrize(
    "child_stage, pattern",
    [
        ({"title": "Depend on #481", "summary": "Already exists."}, "external_dependencies"),
        (
            {
                "title": "Post-approval child issue materialization",
                "summary": "Tracker task.",
            },
            "plan_actions",
        ),
    ],
)
def test_typed_child_stages_reject_dependencies_and_tracker_actions(child_stage, pattern):
    with pytest.raises(AgentLoopError, match=pattern):
        validate_structured_plan_state(structured_plan_state(child_stages=[child_stage]))


def test_typed_plan_categories_reject_cross_category_duplicate_titles():
    with pytest.raises(AgentLoopError, match="duplicate title"):
        validate_structured_plan_state(
            structured_plan_state(
                child_stages=[{"title": "Stage 3A", "summary": "Implement."}],
                deferred_work=[{"title": "stage   3a", "summary": "Do later."}],
            )
        )


def test_validate_structured_plan_state_accepts_signed_human_requirements_before_footer():
    acknowledgement = (
        "\n<!-- HUMAN_REQUIREMENTS_ADDRESSED -->\n"
        "### Human requirements\n"
        "- Requirement 1: The plan keeps the public API unchanged."
    )
    plan_state = structured_plan_state().replace(
        "\n<!-- AGENT_PLAN_STATE: blocking -->",
        acknowledgement + "\n<!-- AGENT_PLAN_STATE: blocking -->",
        1,
    )

    parsed = validate_structured_plan_state(plan_state)

    assert parsed is not None
    assert parsed.state == "blocking"


@pytest.mark.parametrize(
    "payload",
    [
        {"kind": "plan_state", "summary": "Plan", "plan_steps": ["Add tests."]},
        {"schema_version": 1, "kind": "implementation_plan", "summary": "Plan", "plan_steps": ["Add tests."], "state": "blocking"},
    ],
)
def test_validate_structured_plan_state_requires_complete_plan_state_schema(payload):
    text = json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- Anthropic Claude"

    with pytest.raises(AgentLoopError):
        validate_structured_plan_state(text)


def test_render_canonical_plan_revision_includes_deferred_stages_section():
    revision = structured_plan_revision(
        deferred_stages=[{"title": "Auth flow overhaul", "summary": "Split out follow-up work."}],
    )
    parsed = validate_structured_plan_revision(revision)

    canonical = render_canonical_plan_revision(parsed, ())

    assert "### Deferred stages (not in this plan)" in canonical
    assert "Auth flow overhaul: Split out follow-up work." in canonical


def test_render_canonical_plan_revision_omits_deferred_stages_section_when_absent():
    revision = structured_plan_revision()
    parsed = validate_structured_plan_revision(revision)

    canonical = render_canonical_plan_revision(parsed, ())

    assert "Deferred stages" not in canonical


def _execution_plan_payload(*, strategy: str = "one-shot") -> dict:
    recommendation = {
        "strategy": strategy,
        "rationale": "The reviewed work has a bounded delivery boundary.",
        "staging_feasibility": "inseparable" if strategy == "one-shot" else "safe",
        "scope_items": [
            {
                "scope_item_id": "scope-api",
                "requirement": "Preserve the API.",
                "acceptance_criteria": ["Existing callers continue to work."],
            },
            {
                "scope_item_id": "scope-tests",
                "requirement": "Cover the behavior with tests.",
                "acceptance_criteria": ["The focused regression test passes."],
            },
        ],
        "coupling_constraints": [
            {
                "constraint_id": "couple-api-tests",
                "scope_item_ids": ["scope-api", "scope-tests"],
                "rationale": "The compatibility test must ship with the API change.",
            }
        ],
        "child_stages": [],
        "retained_parent_work": {
            "status": "none", "deliverables": [], "acceptance_criteria": [],
            "covered_scope_item_ids": [],
        },
        "final_integration_work": {
            "status": "none", "deliverables": [], "acceptance_criteria": [],
            "covered_scope_item_ids": [],
        },
        "caveats": [],
    }
    if strategy == "one-shot":
        recommendation["one_shot_delivery"] = {
            "deliverables": ["API change and regression test."],
            "acceptance_criteria": ["The API and focused test are complete."],
            "covered_scope_item_ids": ["scope-api", "scope-tests"],
        }
    else:
        recommendation["coupling_constraints"] = []
        recommendation["child_stages"] = [
            {
                "stage_id": "stage-api",
                "position": 1,
                "title": "API change",
                "summary": "Implement the compatibility-preserving API change.",
                "deliverables": ["API implementation."],
                "non_goals": [],
                "acceptance_criteria": ["The API remains compatible."],
                "depends_on_stage_ids": [],
                "dependency_notes": "This is the first stage.",
                "automation": "agent-pr",
                "rollout_risk": "low",
                "compatibility_constraints": ["Preserve existing callers."],
                "covered_scope_item_ids": ["scope-api"],
            },
            {
                "stage_id": "stage-tests",
                "position": 2,
                "title": "Regression coverage",
                "summary": "Add the focused regression test.",
                "deliverables": ["Regression test."],
                "non_goals": [],
                "acceptance_criteria": ["The focused regression test passes."],
                "depends_on_stage_ids": ["stage-api"],
                "dependency_notes": "Run after the API stage.",
                "automation": "agent-pr",
                "rollout_risk": "low",
                "compatibility_constraints": [],
                "covered_scope_item_ids": ["scope-tests"],
            },
        ]
    return {
        "schema_version": 1,
        "kind": "plan_state",
        "state": "blocking",
        "summary": "Execution strategy.",
        "plan_steps": ["Implement the reviewed plan."],
        "execution_strategy_contract_version": 1,
        "execution_recommendation": recommendation,
    }


def _execution_plan_text(payload: dict) -> str:
    payload = {
        **payload,
        "architecture_impact": dict(_DEFAULT_ARCHITECTURE_IMPACT),
    }
    return json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- Coder"


def test_generation_one_execution_strategy_accepts_one_shot_and_staged_shapes():
    one_shot = validate_structured_plan_state(
        _execution_plan_text(_execution_plan_payload()),
        require_execution_strategy_contract=1,
    )
    staged = validate_structured_plan_state(
        _execution_plan_text(_execution_plan_payload(strategy="staged")),
        require_execution_strategy_contract=1,
    )
    assert one_shot.execution_recommendation.strategy == "one-shot"
    assert staged.execution_recommendation.strategy == "staged"
    assert [stage.stage_id for stage in staged.execution_recommendation.child_stages] == [
        "stage-api", "stage-tests"
    ]


def test_generation_one_execution_strategy_rejects_missing_contract_and_mixed_legacy_children():
    payload = _execution_plan_payload()
    payload.pop("execution_strategy_contract_version")
    payload.pop("execution_recommendation")
    with pytest.raises(AgentLoopError, match="execution_strategy_contract_version"):
        validate_structured_plan_state(
            _execution_plan_text(payload), require_execution_strategy_contract=1
        )

    payload = _execution_plan_payload()
    payload["child_stages"] = [{"title": "Legacy", "summary": "Must not mix."}]
    with pytest.raises(AgentLoopError, match="cannot combine.*top-level legacy child_stages"):
        validate_structured_plan_state(
            _execution_plan_text(payload), require_execution_strategy_contract=1
        )


def test_generation_one_execution_strategy_rejects_split_coupling_and_duplicate_coverage():
    payload = _execution_plan_payload(strategy="staged")
    payload["execution_recommendation"]["coupling_constraints"] = [{
        "constraint_id": "couple-api-tests",
        "scope_item_ids": ["scope-api", "scope-tests"],
        "rationale": "Keep together.",
    }]
    with pytest.raises(AgentLoopError, match="splits coupled"):
        validate_structured_plan_state(
            _execution_plan_text(payload), require_execution_strategy_contract=1
        )

    payload = _execution_plan_payload(strategy="one-shot")
    payload["execution_recommendation"]["one_shot_delivery"]["covered_scope_item_ids"] = [
        "scope-api", "scope-api"
    ]
    with pytest.raises(AgentLoopError, match="more than once"):
        validate_structured_plan_state(
            _execution_plan_text(payload), require_execution_strategy_contract=1
        )


def test_generation_one_identity_covers_complete_recommendation_content():
    original = validate_structured_plan_state(
        _execution_plan_text(_execution_plan_payload()),
        require_execution_strategy_contract=1,
    )
    changed_payload = _execution_plan_payload()
    changed_payload["execution_recommendation"]["rationale"] = (
        "A materially different reviewed rationale."
    )
    changed = validate_structured_plan_state(
        _execution_plan_text(changed_payload),
        require_execution_strategy_contract=1,
    )

    assert original.execution_recommendation.identity() != changed.execution_recommendation.identity()


def test_unversioned_plans_keep_explicit_legacy_typed_stages_materializable():
    from coding_review_agent_loop.execution_policy import _extract_current_child_stages

    payload = _execution_plan_payload()
    payload.pop("execution_strategy_contract_version")
    payload.pop("execution_recommendation")
    payload["child_stages"] = [{"title": "Legacy split", "summary": "Existing explicit path."}]

    stages = _extract_current_child_stages(_execution_plan_text(payload))

    assert [(stage.title, stage.summary) for stage in stages] == [
        ("Legacy split", "Existing explicit path.")
    ]


def test_validate_plan_revision_response_rejects_marker_only_markdown():
    with pytest.raises(AgentLoopError, match="Plan revision did not use the required structured format"):
        _validate_plan_revision_response(
            "Revised plan.\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex", architecture_status_mode="legacy"
        )


def test_validate_plan_revision_response_drops_unknown_prior_disposition():
    revision = structured_plan_revision(
        prior_plan_item_dispositions=[
            {"item_id": "item-15", "disposition": "resolved"},
        ],
    )
    active_item = UnresolvedReviewItem(
        item_id="item-12",
        reviewer="Google Gemini",
        source_round=5,
        text="Active must-fix item.",
        status="blocking",
    )

    parsed = _validate_plan_revision_response(
        revision, unresolved_items=(active_item,), architecture_status_mode="legacy"
    )

    # #2100: dropped and recorded; plan candidates gain no completeness check.
    assert parsed.prior_plan_item_dispositions == ()
    assert parsed.ignored_prior_disposition_ids == ("item-15",)


def test_render_canonical_plan_revision_rejects_unknown_prior_disposition_without_keyerror():
    revision = validate_structured_plan_revision(
        structured_plan_revision(
            prior_plan_item_dispositions=[
                {"item_id": "item-15", "disposition": "resolved"},
            ],
        )
    )
    assert revision is not None
    active_item = UnresolvedReviewItem(
        item_id="item-12",
        reviewer="Google Gemini",
        source_round=5,
        text="Active must-fix item.",
        status="blocking",
    )

    with pytest.raises(AgentLoopError, match="Renderer encountered unknown prior item ID") as exc_info:
        render_canonical_plan_revision(revision, prior_items=(active_item,))

    assert not isinstance(exc_info.value, KeyError)


@pytest.mark.parametrize(
    ("payload", "pattern"),
    [
        (
            {
                "schema_version": 1,
                "kind": "plan_revision",
                "state": "approved",
                "summary": "Wrong state.",
                "prior_plan_item_dispositions": [],
                "plan_steps": ["Update protocol.py."],
            },
            "plan_revision.state must be `blocking`",
        ),
        (
            {
                "schema_version": 1,
                "kind": "plan_revision",
                "state": "blocking",
                "summary": "",
                "prior_plan_item_dispositions": [],
                "plan_steps": ["Update protocol.py."],
            },
            "plan_revision.summary must be a non-empty string",
        ),
        (
            {
                "schema_version": 1,
                "kind": "plan_revision",
                "state": "blocking",
                "summary": "Missing steps.",
                "prior_plan_item_dispositions": [],
                "plan_steps": [],
            },
            "plan_revision.plan_steps must contain at least 1 item",
        ),
    ],
)
def test_validate_structured_plan_revision_rejects_invalid_payload(payload, pattern):
    footer_state = payload["state"]
    text = json.dumps(payload) + f"\n<!-- AGENT_PLAN_STATE: {footer_state} -->\n-- OpenAI Codex"

    with pytest.raises(AgentLoopError, match=pattern):
        validate_structured_plan_revision(text)


def test_extract_structured_plan_review_payload_rejects_embedded_json_markdown():
    review = """
    Here is an example:

    ```json
    {"schema_version": 1, "kind": "plan_review"}
    ```

    <!-- AGENT_PLAN_STATE: approved -->
    -- OpenAI Codex
    """

    assert _extract_structured_plan_review_payload(review) is None


@pytest.mark.parametrize(
    ("builder", "extractor"),
    [
        (lambda: structured_plan_review(reviewer="Google Gemini"), _extract_structured_plan_review_payload),
        (lambda: structured_pr_review(reviewer="Google Gemini"), _extract_structured_pr_review_payload),
        (lambda: structured_coder_followup(reviewer="Anthropic Claude"), _extract_structured_coder_followup_payload),
        (lambda: structured_plan_revision(reviewer="Anthropic Claude"), _extract_structured_plan_revision_payload),
    ],
)
def test_structured_extractors_recover_leading_public_response_marker(builder, extractor):
    text = f"\n\n{PUBLIC_RESPONSE_MARKER}\n{builder()}"

    payload = extractor(text)

    assert payload is not None


def test_response_file_marker_normalization_reports_unrecoverable_marker():
    text = f"{PUBLIC_RESPONSE_MARKER}\n### Review\nLooks good."

    normalized, status = normalize_response_file_structured_text(text)

    assert normalized == text
    assert status == "leading-public-response-marker-not-recoverable"


def test_public_response_json_prefix_strips_marker_variants():
    text = "==== AGENT_LOOP_PUBLIC_RESPONSE_BELOW ====\n" + json.dumps(
        {"error": {"status": 429, "message": "quota exceeded"}}
    )

    payload = _decode_public_response_json_prefix(text)

    assert payload == {"error": {"status": 429, "message": "quota exceeded"}}
    assert _is_transient_public_response(text)


def test_failure_category_threads_public_response_expected_kind():
    text = json.dumps(
        {
            "schema_version": 1,
            "kind": "plan_review",
            "message": "quota exceeded",
        }
    )

    assert _failure_category(text, public_response=True) == "deterministic"
    assert (
        _failure_category(
            text,
            public_response=True,
            repair_expected_kind="future_structured_kind",
        )
        == "transient"
    )


def test_failure_category_does_not_reclassify_structured_model_support_content():
    text = structured_pr_review(
        summary=(
            "The implementation documents unsupported model and model availability "
            "diagnostics without triggering provider failure handling."
        ),
        reviewer="OpenAI Codex",
    )

    assert (
        _failure_category(
            text,
            public_response=True,
            repair_expected_kind="pr_review",
        )
        == "deterministic"
    )


@pytest.mark.parametrize(
    "text",
    [
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plan_review",
                "state": "approved",
                "summary": PUBLIC_RESPONSE_MARKER,
                "blocking_plan_issues": [],
                "same_plan_followups": [],
                "future_followups": [],
                "prior_plan_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- Google Gemini",
        "Some prose first.\n"
        + PUBLIC_RESPONSE_MARKER
        + "\n"
        + structured_plan_review(reviewer="Google Gemini"),
    ],
)
def test_response_file_marker_not_stripped_inside_json_or_mid_prose(text):
    normalized, status = normalize_response_file_structured_text(text)

    assert normalized == text
    assert status is None


def test_extract_structured_plan_review_payload_rejects_footer_state_mismatch():
    payload = json.dumps(
        {
            "schema_version": 1,
            "kind": "plan_review",
            "state": "approved",
            "summary": "Plan looks good.",
            "blocking_plan_issues": [],
            "same_plan_followups": [],
            "future_followups": [],
            "prior_plan_item_dispositions": [],
        }
    )
    text = payload + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex"

    with pytest.raises(AgentLoopError, match="footer AGENT_PLAN_STATE must match"):
        _extract_structured_plan_review_payload(text)


def test_extract_structured_plan_review_payload_rejects_trailing_prose_after_signature():
    payload = json.dumps(
        {
            "schema_version": 1,
            "kind": "plan_review",
            "state": "approved",
            "summary": "Plan looks good.",
            "blocking_plan_issues": [],
            "same_plan_followups": [],
            "future_followups": [],
            "prior_plan_item_dispositions": [],
        }
    )
    text = payload + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex\nextra"

    with pytest.raises(AgentLoopError, match="trailing prose"):
        _extract_structured_plan_review_payload(text)


def test_parse_plan_review_hard_fails_after_top_level_json_prefix():
    review = (
        '{"schema_version":1,"kind":"plan_review","state":"approved","summary":"Plan looks good.",'
        '"blocking_plan_issues":[],"same_plan_followups":[],"future_followups":[]}\n'
        "<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"
    )

    with pytest.raises(AgentLoopError, match="plan_review is missing required field"):
        parse_plan_review(review, reviewer="OpenAI Codex")


def test_extract_structured_plan_revision_payload_accepts_human_requirements_prefix():
    payload = json.dumps(
        {
            "schema_version": 1,
            "kind": "plan_revision",
            "state": "blocking",
            "summary": "Revised the plan.",
            "prior_plan_item_dispositions": [],
            "plan_steps": ["Update protocol.py."],
        }
    )
    text = (
        payload
        + "\n<!-- HUMAN_REQUIREMENTS_ADDRESSED -->\n\n### Human requirements\n- Requirement 1: covered in step 1.\n"
        + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex"
    )

    assert _extract_structured_plan_revision_payload(text) is not None


def test_extract_structured_plan_revision_payload_rejects_bad_footer_ordering():
    payload = json.dumps(
        {
            "schema_version": 1,
            "kind": "plan_revision",
            "state": "blocking",
            "summary": "Revised the plan.",
            "prior_plan_item_dispositions": [],
            "plan_steps": ["Update protocol.py."],
        }
    )
    text = payload + "\n-- OpenAI Codex\n<!-- AGENT_PLAN_STATE: blocking -->"

    with pytest.raises(AgentLoopError, match="AGENT_PLAN_STATE"):
        _extract_structured_plan_revision_payload(text)


def test_expect_string_list_enforces_min_length():
    with pytest.raises(AgentLoopError, match="must contain at least 1 item"):
        _expect_string_list([], context="plan_revision.plan_steps", item_context="plan_revision.plan_steps", min_length=1)


# --- discuss_review protocol tests ---


def _discuss_review(
    *,
    outcome: str = "implement",
    rationale: str = "The feature is well-scoped.",
    split_proposals: list[str] | None = None,
    rebuttal: str | None = None,
    reviewer: str = "Gemini",
    footer: str = "approved",
) -> str:
    payload: dict = {
        "schema_version": 1,
        "kind": "discuss_review",
        "outcome": outcome,
        "rationale": rationale,
    }
    if split_proposals is not None:
        payload["split_proposals"] = split_proposals
    if rebuttal is not None:
        payload["rebuttal"] = rebuttal
    return json.dumps(payload) + f"\n<!-- AGENT_PLAN_STATE: {footer} -->\n-- {reviewer}"


def _discuss_review_with_research(*, research: dict, rebuttal: str | None = None) -> str:
    payload: dict = {
        "schema_version": 1,
        "kind": "discuss_review",
        "outcome": "implement",
        "rationale": "The feature is well-scoped.",
        "research": research,
    }
    if rebuttal is not None:
        payload["rebuttal"] = rebuttal
    return json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- Gemini"


def test_parse_structured_discuss_review_accepts_implement():
    text = _discuss_review(outcome="implement")
    result = parse_structured_discuss_review(text, reviewer="Gemini")
    assert result is not None
    assert result.outcome == "implement"
    assert result.reviewer == "Gemini"


def test_parse_structured_discuss_review_accepts_do_not_implement():
    text = _discuss_review(outcome="do-not-implement", rationale="Out of scope.")
    result = parse_structured_discuss_review(text, reviewer="Gemini")
    assert result is not None
    assert result.outcome == "do-not-implement"


def test_parse_structured_discuss_review_accepts_needs_human():
    text = _discuss_review(outcome="needs-human", rationale="Needs clarification.")
    result = parse_structured_discuss_review(text, reviewer="OpenAI Codex")
    assert result is not None
    assert result.outcome == "needs-human"


def test_parse_structured_discuss_review_accepts_split_with_proposals():
    text = _discuss_review(
        outcome="split",
        rationale="Too broad.",
        split_proposals=["Sub-issue A", "Sub-issue B"],
    )
    result = parse_structured_discuss_review(text, reviewer="Gemini")
    assert result is not None
    assert result.outcome == "split"
    assert result.split_proposals == ("Sub-issue A", "Sub-issue B")


def test_parse_structured_discuss_review_accepts_rebuttal():
    text = _discuss_review(rebuttal="I considered the opposing concern.")
    result = parse_structured_discuss_review(text, reviewer="Gemini")
    assert result is not None
    assert result.rebuttal == "I considered the opposing concern."


def test_parse_structured_discuss_review_rejects_unknown_outcome():
    from coding_review_agent_loop.errors import AgentLoopError as _AgentLoopError
    text = _discuss_review(outcome="maybe")
    with pytest.raises(_AgentLoopError, match="outcome must be one of"):
        parse_structured_discuss_review(text, reviewer="Gemini")


def test_parse_structured_discuss_review_rejects_split_with_empty_proposals():
    from coding_review_agent_loop.errors import AgentLoopError as _AgentLoopError
    text = _discuss_review(outcome="split", split_proposals=[])
    with pytest.raises(_AgentLoopError, match="split_proposals must be non-empty"):
        parse_structured_discuss_review(text, reviewer="Gemini")


def test_parse_structured_discuss_review_rejects_empty_rebuttal():
    from coding_review_agent_loop.errors import AgentLoopError as _AgentLoopError
    text = _discuss_review(rebuttal=" ")
    with pytest.raises(_AgentLoopError, match="rebuttal must be a non-empty string"):
        parse_structured_discuss_review(text, reviewer="Gemini")


def test_validate_structured_discuss_review_requires_rebuttal_after_round_one():
    from coding_review_agent_loop.errors import AgentLoopError as _AgentLoopError
    text = _discuss_review()
    with pytest.raises(_AgentLoopError, match="rebuttal is required for debate rounds"):
        validate_structured_discuss_review(text, reviewer="Gemini", round_number=2)


def test_parse_structured_discuss_review_rejects_blocking_footer():
    from coding_review_agent_loop.errors import AgentLoopError as _AgentLoopError
    text = _discuss_review(footer="blocking")
    with pytest.raises(_AgentLoopError, match="approved"):
        parse_structured_discuss_review(text, reviewer="Gemini")


def test_parse_structured_discuss_review_rejects_wrong_kind():
    from coding_review_agent_loop.errors import AgentLoopError as _AgentLoopError
    payload = json.dumps({
        "schema_version": 1,
        "kind": "plan_review",
        "outcome": "implement",
        "rationale": "Looks good.",
    }) + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- Gemini"
    with pytest.raises(_AgentLoopError, match="kind mismatch"):
        parse_structured_discuss_review(payload, reviewer="Gemini")


def test_validate_structured_discuss_review_raises_when_no_marker():
    from coding_review_agent_loop.errors import AgentLoopError as _AgentLoopError
    with pytest.raises(_AgentLoopError, match="structured format"):
        validate_structured_discuss_review("No structured content here.", reviewer="Gemini")


def test_discuss_outcome_values_contains_all_four():
    assert DISCUSS_OUTCOME_VALUES == {"implement", "do-not-implement", "needs-human", "split"}


# --- _detect_discuss_consensus tests ---


def _vote(outcome: str, rationale: str = "reason", proposals: tuple[str, ...] = ()) -> ParsedDiscussReview:
    return ParsedDiscussReview(
        outcome=outcome,
        rationale=rationale,
        split_proposals=proposals,
        reviewer="Test",
    )


def test_detect_discuss_consensus_unanimous_implement():
    votes = [_vote("implement"), _vote("implement")]
    consensus = _detect_discuss_consensus(votes)
    assert consensus is not None
    outcome, proposals = consensus
    assert outcome == "implement"
    assert proposals == []


def test_detect_discuss_consensus_mixed_do_not_implement_is_not_veto():
    votes = [_vote("implement"), _vote("do-not-implement"), _vote("implement")]
    assert _detect_discuss_consensus(votes) is None


def test_detect_discuss_consensus_mixed_needs_human_is_disagreement():
    votes = [_vote("implement"), _vote("needs-human")]
    assert _detect_discuss_consensus(votes) is None


def test_detect_discuss_consensus_do_not_implement_requires_unanimity():
    votes = [_vote("needs-human"), _vote("do-not-implement")]
    assert _detect_discuss_consensus(votes) is None


def test_detect_discuss_consensus_all_split_merges_proposals():
    votes = [
        _vote("split", proposals=("Sub A", "Sub B")),
        _vote("split", proposals=("Sub B", "Sub C")),
    ]
    consensus = _detect_discuss_consensus(votes)
    assert consensus is not None
    outcome, proposals = consensus
    assert outcome == "split"
    assert "Sub A" in proposals
    assert "Sub B" in proposals
    assert "Sub C" in proposals
    assert proposals.index("Sub A") < proposals.index("Sub B") < proposals.index("Sub C")


def test_detect_discuss_consensus_mixed_returns_none():
    votes = [_vote("implement"), _vote("split", proposals=("X",))]
    assert _detect_discuss_consensus(votes) is None


# --- discuss_agenda protocol tests ---


def _discuss_agenda(
    *,
    consensus: list[str] | None = None,
    disagreements: list[dict] | None = None,
    missing_facts: list[str] | None = None,
    kind: str = "discuss_agenda",
    footer: str = "approved",
    analyzer: str = "Anthropic Claude",
    include_missing_facts: bool = True,
) -> str:
    payload: dict = {
        "schema_version": 1,
        "kind": kind,
        "consensus": consensus if consensus is not None else ["The issue is well-motivated."],
        "disagreements": disagreements
        if disagreements is not None
        else [
            {
                "topic": "Scope of the change",
                "positions": {"Codex": "Narrow enough.", "Gemini": "Too broad; split it."},
                "question_for_next_round": "Would splitting resolve the scope objection?",
            }
        ],
    }
    if include_missing_facts:
        payload["missing_facts"] = (
            missing_facts if missing_facts is not None else ["Whether the API boundary is specified."]
        )
    return json.dumps(payload) + f"\n<!-- AGENT_PLAN_STATE: {footer} -->\n-- {analyzer}"


def test_parse_structured_discuss_agenda_round_trip():
    result = parse_structured_discuss_agenda(_discuss_agenda())
    assert result is not None
    assert result.consensus == ("The issue is well-motivated.",)
    assert result.missing_facts == ("Whether the API boundary is specified.",)
    assert result.disagreements == (
        DiscussAgendaDisagreement(
            topic="Scope of the change",
            positions=(("Codex", "Narrow enough."), ("Gemini", "Too broad; split it.")),
            question_for_next_round="Would splitting resolve the scope objection?",
        ),
    )


def test_parse_structured_discuss_agenda_accepts_empty_lists():
    text = _discuss_agenda(consensus=[], disagreements=[], missing_facts=[])
    result = parse_structured_discuss_agenda(text)
    assert result == ParsedDiscussAgenda(consensus=(), disagreements=(), missing_facts=())


def test_parse_structured_discuss_agenda_missing_facts_is_optional():
    result = parse_structured_discuss_agenda(_discuss_agenda(include_missing_facts=False))
    assert result is not None
    assert result.missing_facts == ()


def test_parse_structured_discuss_agenda_rejects_kind_mismatch():
    with pytest.raises(AgentLoopError, match="kind mismatch"):
        parse_structured_discuss_agenda(_discuss_agenda(kind="discuss_review"))


def test_parse_structured_discuss_agenda_rejects_blocking_footer():
    with pytest.raises(AgentLoopError, match="must be `approved`"):
        parse_structured_discuss_agenda(_discuss_agenda(footer="blocking"))


def test_parse_structured_discuss_agenda_rejects_empty_topic():
    disagreements = [
        {
            "topic": "",
            "positions": {"Codex": "Narrow enough."},
            "question_for_next_round": "Q?",
        }
    ]
    with pytest.raises(AgentLoopError, match="topic"):
        parse_structured_discuss_agenda(_discuss_agenda(disagreements=disagreements))


def test_parse_structured_discuss_agenda_rejects_empty_positions():
    disagreements = [
        {"topic": "Scope", "positions": {}, "question_for_next_round": "Q?"}
    ]
    with pytest.raises(AgentLoopError, match="positions must not be empty"):
        parse_structured_discuss_agenda(_discuss_agenda(disagreements=disagreements))


def test_parse_structured_discuss_agenda_rejects_missing_question():
    disagreements = [{"topic": "Scope", "positions": {"Codex": "Fine."}}]
    with pytest.raises(AgentLoopError):
        parse_structured_discuss_agenda(_discuss_agenda(disagreements=disagreements))


def test_parse_structured_discuss_agenda_accepts_unknown_position_names():
    # The analyzer is non-authoritative; unknown debater names must not hard-fail.
    disagreements = [
        {
            "topic": "Scope",
            "positions": {"Some Unknown Agent": "Position."},
            "question_for_next_round": "Q?",
        }
    ]
    result = parse_structured_discuss_agenda(_discuss_agenda(disagreements=disagreements))
    assert result is not None
    assert result.disagreements[0].positions == (("Some Unknown Agent", "Position."),)


def test_validate_structured_discuss_agenda_raises_when_no_marker():
    with pytest.raises(AgentLoopError, match="required structured format"):
        validate_structured_discuss_agenda("The analyzer wrote free-form prose instead.")


def test_validate_structured_discuss_agenda_returns_parsed_agenda():
    result = validate_structured_discuss_agenda(_discuss_agenda())
    assert isinstance(result, ParsedDiscussAgenda)


# --- discuss_review analyzer-framing field tests ---


def _discuss_review_with_framing(
    *,
    analyzer_framing: str | None = None,
    framing_note: str | None = None,
    rebuttal: str = "Engages the agenda.",
) -> str:
    payload: dict = {
        "schema_version": 1,
        "kind": "discuss_review",
        "outcome": "implement",
        "rationale": "Well-scoped.",
        "rebuttal": rebuttal,
    }
    if analyzer_framing is not None:
        payload["analyzer_framing"] = analyzer_framing
    if framing_note is not None:
        payload["framing_note"] = framing_note
    return json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- Gemini"


def test_parse_structured_discuss_review_defaults_framing_fields_to_none():
    result = parse_structured_discuss_review(_discuss_review(), reviewer="Gemini")
    assert result is not None
    assert result.analyzer_framing is None
    assert result.framing_note is None


def test_parse_structured_discuss_review_accepts_accurate_framing():
    text = _discuss_review_with_framing(analyzer_framing="accurate")
    result = parse_structured_discuss_review(text, reviewer="Gemini", round_number=2)
    assert result is not None
    assert result.analyzer_framing == "accurate"
    assert result.framing_note is None


def test_parse_structured_discuss_review_accepts_misframed_with_note():
    text = _discuss_review_with_framing(
        analyzer_framing="misframed",
        framing_note="The agenda claims I opposed the feature; I only questioned scope.",
    )
    result = parse_structured_discuss_review(text, reviewer="Gemini", round_number=2)
    assert result is not None
    assert result.analyzer_framing == "misframed"
    assert result.framing_note.startswith("The agenda claims")


def test_parse_structured_discuss_review_rejects_unknown_framing_value():
    text = _discuss_review_with_framing(analyzer_framing="wrong")
    with pytest.raises(AgentLoopError, match="analyzer_framing must be one of"):
        parse_structured_discuss_review(text, reviewer="Gemini", round_number=2)


def test_parse_structured_discuss_review_rejects_misframed_without_note():
    text = _discuss_review_with_framing(analyzer_framing="misframed")
    with pytest.raises(AgentLoopError, match="framing_note is required"):
        parse_structured_discuss_review(text, reviewer="Gemini", round_number=2)


def test_parse_structured_discuss_review_rejects_note_without_framing():
    text = _discuss_review_with_framing(framing_note="Orphan note.")
    with pytest.raises(AgentLoopError, match="framing_note requires analyzer_framing"):
        parse_structured_discuss_review(text, reviewer="Gemini", round_number=2)


def test_discuss_analyzer_framing_values():
    assert DISCUSS_ANALYZER_FRAMING_VALUES == {"accurate", "misframed"}


# --- discuss_review research policy tests (#477) ---


def test_discuss_research_status_values():
    assert DISCUSS_RESEARCH_STATUS_VALUES == {
        "sourced",
        "not-needed",
        "unavailable",
        "inconclusive",
    }


def test_parse_structured_discuss_review_defaults_research_fields():
    result = parse_structured_discuss_review(_discuss_review(), reviewer="Gemini")
    assert result is not None
    assert result.research_status is None
    assert result.sourced_facts == ()


def test_parse_structured_discuss_review_research_sourced_round_trip():
    text = _discuss_review_with_research(
        research={
            "status": "sourced",
            "sourced_facts": [
                {
                    "fact": "Gemini CLI remains available for enterprise users.",
                    "source": "https://example.com/gemini-cli-notice",
                }
            ],
        }
    )
    result = parse_structured_discuss_review(text, reviewer="Gemini")
    assert result is not None
    assert result.research_status == "sourced"
    assert result.sourced_facts == (
        DiscussSourcedFact(
            fact="Gemini CLI remains available for enterprise users.",
            source="https://example.com/gemini-cli-notice",
        ),
    )


def test_parse_structured_discuss_review_research_accepts_not_needed_without_facts():
    text = _discuss_review_with_research(research={"status": "not-needed"})
    result = parse_structured_discuss_review(text, reviewer="Gemini")
    assert result is not None
    assert result.research_status == "not-needed"
    assert result.sourced_facts == ()


def test_parse_structured_discuss_review_research_rejects_unknown_status():
    text = _discuss_review_with_research(research={"status": "done"})
    with pytest.raises(AgentLoopError, match="research.status must be one of"):
        parse_structured_discuss_review(text, reviewer="Gemini")


def test_parse_structured_discuss_review_research_rejects_sourced_without_facts():
    text = _discuss_review_with_research(research={"status": "sourced", "sourced_facts": []})
    with pytest.raises(AgentLoopError, match="sourced_facts must be non-empty"):
        parse_structured_discuss_review(text, reviewer="Gemini")


def test_parse_structured_discuss_review_research_rejects_fact_without_source():
    text = _discuss_review_with_research(
        research={"status": "sourced", "sourced_facts": [{"fact": "A fact."}]}
    )
    with pytest.raises(AgentLoopError, match="missing required field"):
        parse_structured_discuss_review(text, reviewer="Gemini")


def test_parse_structured_discuss_review_research_rejects_empty_source():
    text = _discuss_review_with_research(
        research={"status": "sourced", "sourced_facts": [{"fact": "A fact.", "source": ""}]}
    )
    with pytest.raises(AgentLoopError, match="source"):
        parse_structured_discuss_review(text, reviewer="Gemini")


def test_discuss_research_intent_round_trips_and_rejects_inconsistent_metadata():
    text = _discuss_review_with_research(research={
        "status": "sourced",
        "target": "solution-design",
        "questions": ["What prior art and guardrails apply?"],
        "sourced_facts": [{"fact": "Prior art exists.", "source": "https://example.test/prior-art"}],
    })
    result = parse_structured_discuss_review(text, reviewer="Gemini")
    assert result is not None
    assert result.research_target == "solution-design"
    assert result.research_questions == ("What prior art and guardrails apply?",)
    with pytest.raises(AgentLoopError, match="target must be one of"):
        parse_structured_discuss_review(
            _discuss_review_with_research(research={
                "status": "sourced", "target": "incident", "questions": ["Why?"],
                "sourced_facts": [{"fact": "Fact", "source": "https://example.test"}],
            }),
            reviewer="Gemini",
        )
    with pytest.raises(AgentLoopError, match="supplied together"):
        parse_structured_discuss_review(
            _discuss_review_with_research(research={
                "status": "sourced", "target": "solution-design",
                "sourced_facts": [{"fact": "Fact", "source": "https://example.test"}],
            }),
            reviewer="Gemini",
        )


def test_parse_structured_discuss_review_research_rejects_facts_without_sourced_status():
    text = _discuss_review_with_research(
        research={
            "status": "unavailable",
            "sourced_facts": [{"fact": "A fact.", "source": "https://example.com"}],
        }
    )
    with pytest.raises(AgentLoopError, match="requires status `sourced`"):
        parse_structured_discuss_review(text, reviewer="Gemini")


def test_validate_structured_discuss_review_required_mode_rejects_missing_research():
    with pytest.raises(AgentLoopError, match="research is required"):
        validate_structured_discuss_review(
            _discuss_review(), reviewer="Gemini", research_mode="required"
        )


def test_validate_structured_discuss_review_required_mode_rejects_not_needed():
    text = _discuss_review_with_research(research={"status": "not-needed"})
    with pytest.raises(AgentLoopError, match="must not be `not-needed`"):
        validate_structured_discuss_review(text, reviewer="Gemini", research_mode="required")


def test_validate_structured_discuss_review_required_mode_accepts_unavailable():
    text = _discuss_review_with_research(research={"status": "unavailable"})
    result = validate_structured_discuss_review(
        text, reviewer="Gemini", research_mode="required"
    )
    assert result.research_status == "unavailable"


def test_validate_structured_discuss_review_lenient_without_research_mode():
    # Resume decoding and repair use the lenient default so transcripts started
    # under a different research policy never fail on already-posted votes.
    result = validate_structured_discuss_review(_discuss_review(), reviewer="Gemini")
    assert result.research_status is None


def test_validate_structured_discuss_review_auto_mode_accepts_missing_research():
    result = validate_structured_discuss_review(
        _discuss_review(), reviewer="Gemini", research_mode="auto"
    )
    assert result.research_status is None


# --- discuss_agenda research brief tests (#477) ---


def _discuss_agenda_with_research(
    *, research_required: bool | None, research_questions: list[str] | None
) -> str:
    payload: dict = {
        "schema_version": 1,
        "kind": "discuss_agenda",
        "consensus": [],
        "disagreements": [],
        "missing_facts": [],
    }
    if research_required is not None:
        payload["research_required"] = research_required
    if research_questions is not None:
        payload["research_questions"] = research_questions
    return json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- Anthropic Claude"


def test_parse_structured_discuss_agenda_defaults_research_fields():
    result = parse_structured_discuss_agenda(_discuss_agenda())
    assert result is not None
    assert result.research_required is False
    assert result.research_questions == ()


def test_parse_structured_discuss_agenda_research_round_trip():
    text = _discuss_agenda_with_research(
        research_required=True,
        research_questions=["Is Gemini CLI still available for enterprise users?"],
    )
    result = parse_structured_discuss_agenda(text)
    assert result is not None
    assert result.research_required is True
    assert result.research_questions == (
        "Is Gemini CLI still available for enterprise users?",
    )


def test_parse_structured_discuss_agenda_classified_questions_align():
    payload = json.loads(_discuss_agenda_with_research(
        research_required=True,
        research_questions=["What implementation strategy is safest?", "What is the latency cost?"],
    ).split("\n", 1)[0])
    payload["research_question_targets"] = ["solution-design", "cost-latency"]
    result = parse_structured_discuss_agenda(
        json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- Claude"
    )
    assert result is not None
    assert result.research_question_targets == ("solution-design", "cost-latency")
    payload["research_question_targets"] = ["solution-design"]
    with pytest.raises(AgentLoopError, match="align one-to-one"):
        parse_structured_discuss_agenda(
            json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- Claude"
        )


def test_parse_structured_discuss_agenda_accepts_explicit_no_research():
    text = _discuss_agenda_with_research(research_required=False, research_questions=[])
    result = parse_structured_discuss_agenda(text)
    assert result is not None
    assert result.research_required is False
    assert result.research_questions == ()


def test_parse_structured_discuss_agenda_rejects_required_without_questions():
    text = _discuss_agenda_with_research(research_required=True, research_questions=[])
    with pytest.raises(AgentLoopError, match="research_questions must be non-empty"):
        parse_structured_discuss_agenda(text)


def test_parse_structured_discuss_agenda_rejects_questions_without_required():
    text = _discuss_agenda_with_research(
        research_required=None, research_questions=["A question?"]
    )
    with pytest.raises(AgentLoopError, match="requires research_required"):
        parse_structured_discuss_agenda(text)


def test_parse_structured_discuss_agenda_rejects_non_bool_research_required():
    text = _discuss_agenda_with_research(research_required="yes", research_questions=["Q?"])
    with pytest.raises(AgentLoopError, match="must be a boolean"):
        parse_structured_discuss_agenda(text)


def _enriched_round_synthesis_payload() -> dict:
    return {
        "schema_version": 1,
        "kind": "discuss_round_synthesis",
        "consensus": [{
            "text": "Use an API boundary.",
            "references": [
                {"reviewer": "Codex", "round": 1},
                {"reviewer": "Gemini", "round": 1},
            ],
        }],
        "disagreements": [{
            "topic": "Pricing timing",
            "positions": [
                {"reviewers": ["Codex"], "position": "Calibrate before merge."},
                {"reviewers": ["Gemini"], "position": "Use post-deployment telemetry."},
            ],
            "decision_needed": "Choose when representative calibration occurs.",
        }],
        "changes": [{
            "kind": "introduced",
            "topic": "Pricing timing",
            "text": "Pricing timing is still unresolved.",
            "references": [{"reviewer": "Codex", "round": 1}],
        }],
        "missing_facts": ["Representative cost data."],
        "next_round_focus": ["Choose the calibration timing."],
        "responding_reviewers": ["Codex", "Gemini"],
    }


def _synthesis_response(payload: dict) -> str:
    return json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- Analyzer"


def test_parse_enriched_discuss_agenda_and_canonical_synthesis_round_trip():
    payload = json.loads(_discuss_agenda().split("\n", 1)[0])
    payload["round_synthesis"] = _enriched_round_synthesis_payload()
    text = json.dumps(payload) + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- Analyzer"

    agenda = parse_structured_discuss_agenda(text)

    assert agenda is not None
    assert agenda.round_synthesis is not None
    assert agenda.round_synthesis.responding_reviewers == ("Codex", "Gemini")
    canonical = serialize_discuss_round_synthesis(agenda.round_synthesis)
    restored = parse_canonical_discuss_round_synthesis(canonical)
    assert restored == agenda.round_synthesis


def test_discuss_synthesis_parser_enforces_exact_keys_enums_and_bounds():
    payload = _enriched_round_synthesis_payload()
    payload["extra"] = True
    with pytest.raises(AgentLoopError, match="unknown field"):
        parse_structured_discuss_round_synthesis(_synthesis_response(payload))

    payload = _enriched_round_synthesis_payload()
    payload["changes"][0]["kind"] = "ignored"
    with pytest.raises(AgentLoopError, match="must be one of"):
        parse_structured_discuss_round_synthesis(_synthesis_response(payload))

    payload = _enriched_round_synthesis_payload()
    payload["missing_facts"] = [f"Fact {index}" for index in range(DISCUSS_SYNTHESIS_MAX_ENTRIES + 1)]
    with pytest.raises(AgentLoopError, match="at most"):
        parse_structured_discuss_round_synthesis(_synthesis_response(payload))

    payload = _enriched_round_synthesis_payload()
    payload["consensus"][0]["text"] = "x" * (DISCUSS_SYNTHESIS_MAX_TEXT_BYTES + 1)
    with pytest.raises(AgentLoopError, match="UTF-8 bytes"):
        parse_structured_discuss_round_synthesis(_synthesis_response(payload))


def test_discuss_final_synthesis_parser_rejects_invalid_classification_shape():
    payload = {
        "schema_version": 1,
        "kind": "discuss_final_synthesis",
        "classification": "consensus",
        "agreed_conclusions": [],
        "remaining_disagreements": [],
        "next_action": "Proceed.",
    }
    with pytest.raises(AgentLoopError, match="must include an agreed"):
        parse_structured_discuss_final_synthesis(_synthesis_response(payload))

    payload["classification"] = "near_consensus"
    with pytest.raises(AgentLoopError, match="remaining disagreement"):
        parse_structured_discuss_final_synthesis(_synthesis_response(payload))

    payload = _enriched_round_synthesis_payload()
    final = {
        "schema_version": 1,
        "kind": "discuss_final_synthesis",
        "classification": "consensus",
        "agreed_conclusions": payload["consensus"],
        "remaining_disagreements": [],
        "next_action": "Proceed.",
    }
    parsed = parse_structured_discuss_final_synthesis(_synthesis_response(final))
    assert parsed is not None
    assert serialize_discuss_final_synthesis(parsed).startswith('{"schema_version":1')


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_semantic_claim_truncates_an_overlong_fact_list_instead_of_rejecting(kind):
    """#913: a row covering many tests must not discard a reviewed PR.

    PR #912 was approved by the primary and then lost its follow-up to
    'test_identifiers exceeds the 12-item bound'.
    """
    identifiers = [f"tests/test_mod.py::test_case_{index}" for index in range(13)]
    claims = [{
        "row_id": "row-1",
        "execution_refs": ["turn:observation-1"],
        "test_identifiers": identifiers,
        "test_locations": ["tests/test_mod.py"],
        "workflow_path_claim": "issue mode / follow-up",
        "outcome_assertions": ["Every listed test passed."],
        "forbidden_effect_assertions": ["No unauthorized evidence was accepted."],
    }]

    parsed = _validate_claims_envelope(kind, claims)

    claim = parsed.risk_test_matrix_claims.claims[0]
    assert claim.test_identifiers == tuple(identifiers[:12])
    assert any("listed 13 items" in caveat for caveat in claim.caveats)
    assert claim.test_locations == ("tests/test_mod.py",)


def _single_dropped_fact_record(claims):
    parsed = _validate_claims_envelope("coder_followup", claims)
    assert parsed.risk_test_matrix_claims.claims == ()
    [record] = parsed.risk_test_matrix_claims.degradations
    assert record.element_path == "coder_followup.risk_test_matrix_claims[0].test_identifiers"
    return record


def test_semantic_claim_drops_a_malformed_overlong_fact_list():
    """#927: a malformed over-long fact list drops the claim; truncation cannot hide it."""
    identifiers = [f"tests/test_mod.py::test_case_{index}" for index in range(12)] + [""]
    claims = [{
        "row_id": "row-1",
        "execution_refs": ["turn:observation-1"],
        "test_identifiers": identifiers,
    }]

    record = _single_dropped_fact_record(claims)
    assert "ill-typed" in record.rule


@pytest.mark.parametrize("repeat_index", [0, 11])
def test_semantic_claim_drops_a_duplicate_in_the_discarded_tail(repeat_index):
    """#913/#927: truncation must not hide a duplicate that falls past the bound."""
    identifiers = [f"tests/test_mod.py::test_case_{index}" for index in range(12)]
    identifiers.append(identifiers[repeat_index])
    claims = [{
        "row_id": "row-1",
        "execution_refs": ["turn:observation-1"],
        "test_identifiers": identifiers,
    }]

    assert "duplicated" in _single_dropped_fact_record(claims).rule


def test_semantic_claim_drops_duplicates_confined_to_the_discarded_tail():
    identifiers = [f"tests/test_mod.py::test_case_{index}" for index in range(12)]
    identifiers.extend(["tests/test_mod.py::test_tail", "tests/test_mod.py::test_tail"])
    claims = [{
        "row_id": "row-1",
        "execution_refs": ["turn:observation-1"],
        "test_identifiers": identifiers,
    }]

    assert "duplicated" in _single_dropped_fact_record(claims).rule


def test_semantic_claim_discloses_every_truncated_fact_list_and_dropped_refs():
    """#913: bookkeeping caveats must coexist with a full model caveat list."""
    claim = _complete_semantic_claim()
    claim["execution_refs"] = ["turn:observation-1", _COMMAND_REF]
    claim["test_identifiers"] = [
        f"tests/test_mod.py::test_case_{index}" for index in range(13)
    ]
    claim["outcome_assertions"] = [f"Assertion {index} held." for index in range(14)]
    claim["caveats"] = [f"Model caveat {index}." for index in range(16)]

    parsed = _validate_claims_envelope("coder_followup", [claim])

    parsed_claim = parsed.risk_test_matrix_claims.claims[0]
    assert len(parsed_claim.caveats) == 16
    assert parsed_claim.caveats[:14] == tuple(f"Model caveat {index}." for index in range(14))
    dropped_caveat, truncation_caveat = parsed_claim.caveats[-2:]
    assert _COMMAND_REF in dropped_caveat
    assert "test_identifiers listed 13 items" in truncation_caveat
    assert "outcome_assertions listed 14 items" in truncation_caveat
    assert len(truncation_caveat.encode("utf-8")) <= 1_024
    assert parsed_claim.test_identifiers == tuple(claim["test_identifiers"][:12])
    assert parsed_claim.outcome_assertions == tuple(claim["outcome_assertions"][:12])


def test_semantic_risk_claim_schema_text_states_the_fact_list_bound():
    """#913: the shared producer contract must name the per-list bound."""
    text = semantic_risk_claim_schema_text()

    assert f"most {RISK_MATRIX_MAX_LIST_ITEMS} items" in text
    assert "split broader coverage across additional" in text


# --- #925: parse-time degradation of the architecture_impact status ---------

from agent_loop_helpers import (  # noqa: E402
    structured_coder_followup as _deg_coder_followup,
    structured_issue_implementation as _deg_issue_implementation,
    structured_plan_revision as _deg_plan_revision,
    structured_plan_state as _deg_plan_state,
    structured_plan_review as _deg_plan_review,
    structured_pr_review as _deg_pr_review,
)
from coding_review_agent_loop.protocol import (  # noqa: E402
    ARCHITECTURE_IMPACT_UNDETERMINED,
    ArchitectureImpactContract,
    parse_architecture_impact,
    parse_architecture_impact_degradable,
)

_CORROBORATED_IMPACT = {
    "status": "modified",
    "rationale": "The parser gains a degraded status.",
    "affected_components": ["protocol parser"],
    "dependencies": ["repair preservation"],
    "execution_data_flows": ["response -> parser -> seam"],
    "persistence": ["round metadata degradation records"],
    "public_contracts": ["architecture_impact status"],
    "security_boundaries": ["agent payload trust boundary"],
    "canonical_document_action": "update",
    "canonical_document_path": "ARCHITECTURE.md",
    "canonical_document_rationale": "Document the degraded status.",
}


def _deg_uncorroborated(**overrides):
    impact = {
        "status": "modified",
        "rationale": "Something changed.",
        "affected_components": [],
        "dependencies": [],
        "execution_data_flows": [],
        "persistence": [],
        "public_contracts": [],
        "security_boundaries": [],
        "canonical_document_action": "no-change",
        "canonical_document_path": None,
        "canonical_document_rationale": "",
    }
    impact.update(overrides)
    return impact


def _with_impact(rendered: str, impact) -> str:
    """Replace (or remove, for None) the architecture_impact of a fixture."""
    split = rendered.index("}\n") + 1
    payload = json.loads(rendered[:split])
    if impact is None:
        payload.pop("architecture_impact", None)
    else:
        payload["architecture_impact"] = impact
    return json.dumps(payload) + rendered[split:]


def test_corroborated_modified_status_normalizes_to_changed_with_one_record():
    impact, record = parse_architecture_impact_degradable(_CORROBORATED_IMPACT)
    assert impact.status == "changed"
    assert impact.affected_components == ("protocol parser",)
    assert record is not None
    assert record.element_path == "architecture_impact.status"
    assert record.rule == "architecture_impact.status-closed-enum-near-miss"
    assert record.observed_preview == "modified"
    assert record.outcome == "normalized-to-changed"


@pytest.mark.parametrize(
    "overrides",
    [
        {},  # empty lists
        {"canonical_document_path": None, "canonical_document_action": "update",
         "canonical_document_rationale": "x", "affected_components": ["a"],
         "dependencies": ["b"], "execution_data_flows": ["c"], "persistence": ["d"],
         "public_contracts": ["e"], "security_boundaries": ["f"]},  # null path only
        {"canonical_document_action": "no-change", "canonical_document_path": "ARCHITECTURE.md",
         "canonical_document_rationale": "x", "affected_components": ["a"],
         "dependencies": ["b"], "execution_data_flows": ["c"], "persistence": ["d"],
         "public_contracts": ["e"], "security_boundaries": ["f"]},  # canonical-doc fields only
        {"affected_components": ["a"], "dependencies": ["b"], "execution_data_flows": ["c"],
         "persistence": ["d"], "public_contracts": ["e"], "security_boundaries": [],
         "canonical_document_action": "update", "canonical_document_path": "A.md",
         "canonical_document_rationale": "x"},  # one empty changed-only list
    ],
)
def test_uncorroborated_modified_status_degrades_to_undetermined(overrides):
    impact, record = parse_architecture_impact_degradable(_deg_uncorroborated(**overrides))
    assert impact.status == ARCHITECTURE_IMPACT_UNDETERMINED
    assert impact.status not in {"changed", "unchanged"}
    assert record is not None and record.outcome == "degraded-to-undetermined"


def test_key_presence_alone_does_not_corroborate_a_near_miss():
    # Every changed-only key is present, but none carries evidence.
    impact, record = parse_architecture_impact_degradable(_deg_uncorroborated())
    assert impact.status == ARCHITECTURE_IMPACT_UNDETERMINED
    assert record.outcome == "degraded-to-undetermined"


def test_declared_unchanged_with_all_changed_only_keys_is_preserved_without_record():
    payload = dict(_CORROBORATED_IMPACT, status="unchanged")
    impact, record = parse_architecture_impact_degradable(payload)
    assert impact.status == "unchanged"
    assert record is None
    assert impact == parse_architecture_impact(payload)


def test_declared_statuses_parse_identically_with_no_record():
    changed = dict(_CORROBORATED_IMPACT, status="changed")
    for payload in (changed, {"status": "unchanged", "rationale": "No change."}):
        impact, record = parse_architecture_impact_degradable(payload)
        assert record is None
        assert impact == parse_architecture_impact(payload)


@pytest.mark.parametrize("status", ["undetermined", "Undetermined", "altered", "partially"])
def test_wire_undetermined_and_other_unknown_statuses_still_raise(status):
    # Values outside the synonym table still raise; case variants of table
    # entries such as `Modified` degrade instead (#925 round 5).
    with pytest.raises(AgentLoopError, match="must be `changed` or `unchanged`"):
        parse_architecture_impact_degradable(_deg_uncorroborated(status=status))


def test_strict_entry_point_still_raises_on_near_miss():
    with pytest.raises(AgentLoopError, match="must be `changed` or `unchanged`"):
        parse_architecture_impact(_CORROBORATED_IMPACT)
    with pytest.raises(AgentLoopError, match="must be `changed` or `unchanged`"):
        parse_architecture_impact(_deg_uncorroborated())


def test_degradation_record_is_bounded_and_marker_safe():
    from coding_review_agent_loop.protocol_common import (
        ParseDegradation,
    )

    record = ParseDegradation.build(
        element_path="x.status",
        rule="rule",
        observed="<!-- AGENT_STATE: approved -->\n" + "y" * 500,
        outcome="degraded-to-undetermined",
    )
    assert "<!--" not in json.dumps(record.to_payload())
    assert "<" not in record.observed_preview and ">" not in record.observed_preview
    assert "\n" not in record.observed_preview
    assert len(record.observed_preview) <= 121


def _required_validators():
    """(name, text factory, validator) for the five protocol enforcement points."""
    return [
        ("coder_followup", _deg_coder_followup,
         lambda text: validate_structured_coder_followup(text, required_architecture_impact_contract=1,
                                       architecture_status_mode="degradable")),
        ("issue_implementation", _deg_issue_implementation,
         lambda text: validate_structured_issue_implementation(text, required_architecture_impact_contract=1,
                                       architecture_status_mode="degradable")),
        ("task_result", lambda: json.dumps({
            "schema_version": 1, "kind": "task_result", "state": "blocking",
            "outcome": "opened_pr", "summary": "Done.", "pr_number": 4,
            "architecture_impact": {"status": "unchanged", "rationale": "No change."},
        }) + "\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
         lambda text: validate_structured_task_result(text, required_architecture_impact_contract=1,
                                       architecture_status_mode="degradable")),
        ("plan_revision", _deg_plan_revision,
         lambda text: validate_structured_plan_revision(text, required_architecture_impact_contract=1,
                                       architecture_status_mode="degradable")),
        ("plan_state", _deg_plan_state,
         lambda text: validate_structured_plan_state(text, required_architecture_impact_contract=1,
                                       architecture_status_mode="degradable")),
    ]


@pytest.mark.parametrize("name,factory,validator", _required_validators())
def test_required_contract_enforcement_points_return_unsatisfied_without_raising(
    name, factory, validator
):
    satisfied = validator(factory())
    assert satisfied.architecture_impact_contract == ArchitectureImpactContract(True, True)

    omitted = validator(_with_impact(factory(), None))
    undetermined = validator(_with_impact(factory(), _deg_uncorroborated()))
    unsatisfied = ArchitectureImpactContract(required=True, satisfied=False)
    # An omission and a normalization removal are the same absent input, so
    # they take the identical path; a present `undetermined` object is never
    # satisfied merely by being non-None.
    assert omitted.architecture_impact is None
    assert omitted.architecture_impact_contract == unsatisfied
    assert omitted.architecture_impact_degradations == ()
    assert undetermined.architecture_impact.status == ARCHITECTURE_IMPACT_UNDETERMINED
    assert undetermined.architecture_impact_contract == unsatisfied
    assert len(undetermined.architecture_impact_degradations) == 1
    assert undetermined.architecture_impact_degradations[0].element_path == (
        f"{name}.architecture_impact.status"
    )


@pytest.mark.parametrize("name,factory,validator", _required_validators())
def test_required_contract_enforcement_points_still_raise_for_unrelated_defects(
    name, factory, validator
):
    text = _with_impact(factory(), None)
    split = text.index("}\n") + 1
    payload = json.loads(text[:split])
    payload["unexpected_key"] = True
    with pytest.raises(AgentLoopError):
        validator(json.dumps(payload) + text[split:])


def test_issue_implementation_pr_beside_blocked_returns_parsed_satisfied_or_not():
    text = _deg_issue_implementation(
        human_requirement_ids=["Requirement 1"],
        human_requirement_dispositions=[
            {"requirement_id": "Requirement 1", "disposition": "blocked", "evidence": "Blocked."}
        ],
    )
    # #2120: no conflict raise; a satisfied contract returns the payload.
    satisfied = validate_structured_issue_implementation(text, required_architecture_impact_contract=1)
    assert satisfied.pr_number == 77
    assert satisfied.architecture_impact_contract.satisfied is True
    parsed = validate_structured_issue_implementation(
        _with_impact(text, None), required_architecture_impact_contract=1
    )
    assert parsed.pr_number == 77
    assert parsed.architecture_impact_contract.satisfied is False


def test_non_required_parse_keeps_contract_unrequired():
    parsed = validate_structured_coder_followup(_with_impact(_deg_coder_followup(), None))
    assert parsed.architecture_impact_contract.required is False


def test_review_parsers_carry_degradation_records():
    pr = parse_structured_pr_review(
        _with_impact(_deg_pr_review(), _deg_uncorroborated()), reviewer="OpenAI Codex",
        architecture_status_mode="degradable",
    )
    plan = parse_structured_plan_review(
        _with_impact(_deg_plan_review(), _deg_uncorroborated()), reviewer="OpenAI Codex",
        architecture_status_mode="degradable",
    )
    for parsed, kind in ((pr, "pr_review"), (plan, "plan_review")):
        assert parsed.architecture_impact.status == ARCHITECTURE_IMPACT_UNDETERMINED
        (record,) = parsed.architecture_impact_degradations
        assert record.element_path == f"{kind}.architecture_impact.status"


def test_patch_replace_near_miss_is_rejected_with_route_forward_diagnostic():
    from coding_review_agent_loop.protocol import _parse_plan_patch_field_value

    with pytest.raises(AgentLoopError) as error:
        _parse_plan_patch_field_value(
            "architecture_impact", _CORROBORATED_IMPACT, context="plan_revision_patch.operations[0].value"
        )
    message = str(error.value)
    assert "`changed`" in message and "`unchanged`" in message
    assert "`modified` is not accepted in a patch" in message


def _changed_architecture_impact(status: str) -> dict[str, object]:
    return {
        "status": status,
        "rationale": "Extends an existing recovery data flow.",
        "affected_components": ["orchestrator"],
        "dependencies": [],
        "execution_data_flows": ["managed-CI recovery"],
        "persistence": [],
        "public_contracts": [],
        "security_boundaries": [],
        "canonical_document_action": "no-change",
        "canonical_document_path": None,
        "canonical_document_rationale": "",
    }


def test_plan_review_keeps_envelope_for_modified_architecture_status_916():
    from coding_review_agent_loop.protocol import parse_structured_plan_review

    payload = json.dumps({
        "schema_version": 1,
        "kind": "plan_review",
        "state": "approved",
        "summary": "Plan looks good.",
        "blocking_plan_issues": [],
        "same_plan_followups": [],
        "future_followups": [],
        "prior_plan_item_dispositions": [],
        "architecture_impact": _changed_architecture_impact("modified"),
    }) + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"

    parsed = parse_structured_plan_review(
        payload, reviewer="OpenAI Codex", architecture_status_mode="degradable"
    )

    # A fresh review degrades the uncorroborated near miss (#925) rather than
    # rejecting the round; the #916 synonym table is now the explicit legacy
    # decode for stored text, exercised below.
    assert parsed is not None
    assert parsed.architecture_impact is not None
    assert parsed.architecture_impact.status == ARCHITECTURE_IMPACT_UNDETERMINED
    (record,) = parsed.architecture_impact_degradations
    assert record.observed_preview == "modified"
    assert record.outcome == "degraded-to-undetermined"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("modified", "changed"),
        ("Changes", "changed"),
        ("change", "changed"),
        ("no-change", "unchanged"),
        ("No_Change", "unchanged"),
        ("none", "unchanged"),
        ("same", "unchanged"),
    ],
)
def test_architecture_status_synonyms_normalize_with_audit_note_916(raw, expected):
    from coding_review_agent_loop.protocol import parse_architecture_impact

    impact = parse_architecture_impact(
        _changed_architecture_impact(raw), architecture_status_mode="legacy"
    )

    assert impact.status == expected
    assert impact.uncertainty[-1].startswith("agent-loop normalized architecture_impact.status")


def test_canonical_architecture_status_adds_no_audit_note_916():
    from coding_review_agent_loop.protocol import parse_architecture_impact

    impact = parse_architecture_impact(_changed_architecture_impact("changed"))

    assert impact.status == "changed"
    assert impact.uncertainty == ()


def test_normalized_architecture_impact_reparses_idempotently_916():
    from dataclasses import asdict

    from coding_review_agent_loop.protocol import parse_architecture_impact

    first = parse_architecture_impact(
        _changed_architecture_impact("modified"), architecture_status_mode="legacy"
    )
    second = parse_architecture_impact(
        json.loads(json.dumps(asdict(first))), architecture_status_mode="legacy"
    )

    assert second == first


def test_changed_synonym_without_changed_field_set_still_fails_916():
    from coding_review_agent_loop.protocol import parse_architecture_impact

    with pytest.raises(AgentLoopError, match="must be `changed` or `unchanged`"):
        parse_architecture_impact(
            {"status": "modified", "rationale": "Something moved."},
            architecture_status_mode="legacy",
        )


@pytest.mark.parametrize("raw", ["partially", "maybe", "extended"])
def test_unmapped_architecture_status_still_fails_916(raw):
    from coding_review_agent_loop.protocol import parse_architecture_impact

    with pytest.raises(AgentLoopError, match="must be `changed` or `unchanged`"):
        parse_architecture_impact(
            _changed_architecture_impact(raw), architecture_status_mode="legacy"
        )


@pytest.mark.parametrize("raw", ["modified", "change", "none", "same"])
def test_default_strict_mode_rejects_every_synonym_925(raw):
    from coding_review_agent_loop.protocol import parse_architecture_impact

    with pytest.raises(AgentLoopError, match="must be `changed` or `unchanged`"):
        parse_architecture_impact(_changed_architecture_impact(raw))


# --- #925 round 2: explicit parser modes and the single-alias vocabulary ------


@pytest.mark.parametrize("spelling", ["updated", "change", "changes", "modifies", "modify"])
def test_degradable_mode_never_maps_a_second_changed_alias(spelling):
    impact, record = parse_architecture_impact_degradable(dict(_CORROBORATED_IMPACT, status=spelling))
    assert impact.status == ARCHITECTURE_IMPACT_UNDETERMINED
    assert record.outcome == "degraded-to-undetermined"
    assert record.rule == "status-not-in-closed-enum"
    assert impact.uncertainty == ()


@pytest.mark.parametrize("spelling", ["none", "same", "no-change", "not-changed", "unmodified"])
def test_degradable_mode_never_resolves_a_near_miss_to_unchanged(spelling):
    impact, record = parse_architecture_impact_degradable(dict(_CORROBORATED_IMPACT, status=spelling))
    assert impact.status == ARCHITECTURE_IMPACT_UNDETERMINED
    assert record.observed_preview == spelling


@pytest.mark.parametrize("alias_key", ["execution_flows", "data_flows"])
def test_flow_alias_only_modified_degrades_without_rejecting(alias_key):
    payload = dict(_CORROBORATED_IMPACT)
    flows = payload.pop("execution_data_flows")
    payload[alias_key] = flows
    impact, record = parse_architecture_impact_degradable(payload)
    assert impact.status == ARCHITECTURE_IMPACT_UNDETERMINED
    assert "execution_data_flows" in record.rule


def test_predicate_implies_every_changed_required_key():
    from coding_review_agent_loop.protocol import (
        _ARCHITECTURE_CHANGED_REQUIRED_KEYS,
        architecture_impact_near_miss_corroborated,
    )

    assert architecture_impact_near_miss_corroborated(_CORROBORATED_IMPACT)
    for key in _ARCHITECTURE_CHANGED_REQUIRED_KEYS:
        reduced = {k: v for k, v in _CORROBORATED_IMPACT.items() if k != key}
        assert not architecture_impact_near_miss_corroborated(reduced), key


@pytest.mark.parametrize("mode", ["strict", "legacy"])
def test_valid_statuses_parse_identically_in_every_mode(mode):
    for status in ("changed", "unchanged"):
        value = dict(_CORROBORATED_IMPACT, status=status)
        degradable, record = parse_architecture_impact_degradable(value)
        assert record is None
        assert parse_architecture_impact(value, architecture_status_mode=mode) == degradable


def test_structured_parsers_default_to_strict_and_accept_explicit_legacy():
    text = _with_impact(_deg_plan_state(), _changed_architecture_impact("modified"))
    with pytest.raises(AgentLoopError, match="must be `changed` or `unchanged`"):
        validate_structured_plan_state(text)
    legacy = validate_structured_plan_state(text, architecture_status_mode="legacy")
    assert legacy.architecture_impact.status == "changed"
    assert legacy.architecture_impact_degradations == ()
    assert legacy.architecture_impact.uncertainty[-1].startswith("agent-loop normalized")


def test_historical_parsers_decode_in_legacy_mode():
    from coding_review_agent_loop.protocol import parse_historical_structured_issue_implementation

    text = _with_impact(_deg_issue_implementation(), _changed_architecture_impact("modified"))
    parsed = parse_historical_structured_issue_implementation(text)
    assert parsed.architecture_impact.status == "changed"
    assert parsed.architecture_impact_degradations == ()


@pytest.mark.parametrize("spelling", ["modified", "updated", "none"])
def test_patch_replace_rejects_every_synonym_with_route_forward(spelling):
    from coding_review_agent_loop.protocol import _parse_plan_patch_field_value

    with pytest.raises(AgentLoopError) as error:
        _parse_plan_patch_field_value(
            "architecture_impact", dict(_CORROBORATED_IMPACT, status=spelling),
            context="plan_revision_patch.operations[0].value",
        )
    assert f"`{spelling}` is not accepted in a patch" in str(error.value)


@pytest.mark.parametrize(
    "spelling", ["no change", "no_change", " none ", "Same"]
)
def test_case_and_separator_variants_degrade_instead_of_rejecting_the_envelope(spelling):
    # The legacy table looked statuses up after case and separator
    # normalization; degradable mode must degrade those variants, never
    # reject the whole review envelope (#925 round 5).  Case/separator
    # variants of the declared tokens themselves (`Unchanged`) now fold to
    # the canonical token instead (#2109; see
    # tests/test_protocol_shape_normalization.py).
    from coding_review_agent_loop.protocol import parse_structured_plan_review

    payload = json.dumps({
        "schema_version": 1,
        "kind": "plan_review",
        "state": "approved",
        "summary": "Plan looks good.",
        "blocking_plan_issues": [],
        "same_plan_followups": [],
        "future_followups": [],
        "prior_plan_item_dispositions": [],
        "architecture_impact": dict(_CORROBORATED_IMPACT, status=spelling),
    }) + "\n<!-- AGENT_PLAN_STATE: approved -->\n-- OpenAI Codex"

    parsed = parse_structured_plan_review(
        payload, reviewer="OpenAI Codex", architecture_status_mode="degradable"
    )
    assert parsed.architecture_impact.status == ARCHITECTURE_IMPACT_UNDETERMINED
    (record,) = parsed.architecture_impact_degradations
    assert record.outcome == "degraded-to-undetermined"
    assert record.observed_preview == spelling.strip()
    # Strict mode still rejects every variant.
    with pytest.raises(AgentLoopError, match="must be `changed` or `unchanged`"):
        parse_structured_plan_review(payload, reviewer="OpenAI Codex")


@pytest.mark.parametrize("spelling", ["Modified", "MODIFIED", " modified "])
def test_case_variant_of_modified_honors_the_alias_when_corroborated(spelling):
    impact, record = parse_architecture_impact_degradable(dict(_CORROBORATED_IMPACT, status=spelling))
    assert impact.status == "changed"
    assert record.outcome == "normalized-to-changed"
    uncorroborated, record = parse_architecture_impact_degradable(
        {"status": spelling, "rationale": "Something moved."}
    )
    assert uncorroborated.status == ARCHITECTURE_IMPACT_UNDETERMINED
    assert record.outcome == "degraded-to-undetermined"


def test_synonym_required_contract_response_survives_as_unsatisfied():
    # #2109: `Unchanged` now folds to `unchanged`; a real synonym still degrades.
    text = _with_impact(_deg_plan_state(), dict(_CORROBORATED_IMPACT, status="no_change"))
    parsed = validate_structured_plan_state(
        text, required_architecture_impact_contract=1, architecture_status_mode="degradable"
    )
    assert parsed.architecture_impact_contract.satisfied is False
    assert [r.outcome for r in parsed.architecture_impact_degradations] == [
        "degraded-to-undetermined"
    ]


@pytest.mark.parametrize("spelling", ["Modified", "no_change", "None"])
def test_patch_replace_route_forward_covers_case_and_separator_variants(spelling):
    from coding_review_agent_loop.protocol import _parse_plan_patch_field_value

    with pytest.raises(AgentLoopError) as error:
        _parse_plan_patch_field_value(
            "architecture_impact", dict(_CORROBORATED_IMPACT, status=spelling),
            context="plan_revision_patch.operations[0].value",
        )
    assert "is not accepted in a patch" in str(error.value)


def test_every_parser_call_site_in_src_chooses_its_mode_explicitly():
    """Static classification: no parser or helper call silently takes a default."""
    import ast
    from pathlib import Path

    parsers = {
        "parse_structured_pr_review", "parse_structured_plan_review",
        "validate_structured_coder_followup", "validate_structured_issue_implementation",
        "validate_structured_task_result", "validate_structured_plan_revision",
        "validate_structured_plan_state", "parse_plan_decomposition",
        "parse_pr_review", "parse_plan_review", "parse_architecture_impact",
        "_parse_architecture_impact",
    }
    helpers = {
        "_validate_issue_implementation_response", "_require_task_implementation_result",
        "_require_plan_state_or_clarification", "_validate_plan_revision_response",
        "_validate_coder_followup_response", "_validate_review_response",
        "_validate_plan_review_response",
    }
    # Calls that deliberately forward a received mode, or omit one on purpose.
    allowed_without_keyword = {
        # Historical wrappers set legacy through kwargs.setdefault.
        ("protocol.py", "validate_structured_coder_followup"),
        ("protocol.py", "validate_structured_issue_implementation"),
        # The patch replace is intentionally strict by default (step 11).
        ("protocol.py", "_parse_architecture_impact"),
    }
    root = Path(__file__).resolve().parents[1] / "src" / "coding_review_agent_loop"
    unclassified = []
    degradable_factories = 0
    test_observation_factories = 0
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
            if name in {
                "_architecture_mode_validators",
                "_architecture_and_test_observation_mode_validators",
            }:
                degradable_factories += 1
            if name == "_architecture_and_test_observation_mode_validators":
                test_observation_factories += 1
            if name not in parsers | helpers:
                continue
            if any(k.arg == "architecture_status_mode" for k in node.keywords):
                continue
            if any(k.arg is None for k in node.keywords):
                continue
            if (path.name, name) in allowed_without_keyword:
                continue
            unclassified.append(f"{path.name}:{node.lineno} {name}")
    assert unclassified == []
    # Seven required-contract factories plus three live review factories.
    # Sequential and parallel PR reviews share _pr_review_validators.
    assert degradable_factories == 10
    # The fresh coder follow-up and both fresh issue-implementation turns
    # also carry the test_observations fallback pair (#1626).
    assert test_observation_factories == 3


# ---------------------------------------------------------------------------
# #927: degradable follow-up test-observation citations.
# ---------------------------------------------------------------------------

_VALID_CITATION_927 = {
    "command": "python -m pytest tests/test_protocol.py -q",
    "receipt_id": "known",
    "claim": "current-result",
}
_MALFORMED_CITATIONS_927 = [
    5,
    {"command": "python -m pytest -q", "receipt_id": "r-2", "claim": "reproduced"},
    {"command": "python -m pytest -q"},
    {"command": "  ", "receipt_id": "r-4", "claim": "current-result"},
    {**_VALID_CITATION_927, "extra": True},
    None,
    ["list"],
    {"command": "python -m pytest -q", "receipt_id": 7, "claim": "current-result"},
]


def _citation_response_927(kind, observations):
    payload = {
        "schema_version": 1,
        "kind": kind,
        "state": "blocking",
        "summary": "Checked receipts.",
        "human_requirement_dispositions": [],
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
        "test_observations": observations,
    }
    if kind == "issue_implementation":
        payload["pr_number"] = 77
    else:
        payload.update({"addressed_items": [], "remaining_items": []})
    return json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude"


def _validate_citations_927(kind, observations):
    from coding_review_agent_loop.protocol import validate_structured_issue_implementation

    validator = (
        validate_structured_issue_implementation
        if kind == "issue_implementation"
        else validate_structured_coder_followup
    )
    return validator(_citation_response_927(kind, observations))


def _render_927(kind, parsed):
    from coding_review_agent_loop.comment_rendering import (
        _render_public_coder_followup_comment,
        _render_public_issue_implementation_comment,
    )

    if kind == "issue_implementation":
        return _render_public_issue_implementation_comment(parsed, agent="Claude")
    return _render_public_coder_followup_comment(parsed, agent="Claude")


@pytest.mark.parametrize("kind", ["coder_followup", "issue_implementation"])
@pytest.mark.parametrize("drops", [1, 7, 8])
def test_malformed_citations_are_dropped_with_one_record_each_927(kind, drops):
    malformed = _MALFORMED_CITATIONS_927[:drops]
    observations = [_VALID_CITATION_927, *malformed]
    parsed = _validate_citations_927(kind, observations)

    assert [item.receipt_id for item in parsed.test_observations] == ["known"]
    records = parsed.test_observation_degradations
    assert len(records) == drops
    assert [record.element_path for record in records] == [
        f"{kind}.test_observations[{index}]" for index in range(1, drops + 1)
    ]
    assert all(record.outcome == "citation-dropped" for record in records)
    assert all(record.rule and record.observed_preview for record in records)
    rendered = _render_927(kind, parsed)
    assert rendered.count("### Test observation parse degradations") == 1
    for record in records:
        assert f"`{record.element_path}`" in rendered
    assert "omitted" not in rendered
    # Re-parsing the stored raw response reproduces identical records.
    assert _validate_citations_927(kind, observations).test_observation_degradations == records


@pytest.mark.parametrize("kind", ["coder_followup", "issue_implementation"])
@pytest.mark.parametrize("drops", [9, 20])
def test_citation_drops_beyond_the_render_limit_reject_the_response_927(kind, drops):
    malformed = [{"command": "x", "receipt_id": f"r-{index}", "claim": "bad"} for index in range(drops)]
    with pytest.raises(AgentLoopError, match=f"has {drops} malformed citations, beyond the 8-citation drop bound"):
        _validate_citations_927(kind, [_VALID_CITATION_927, *malformed])


def test_each_citation_rule_is_recorded_per_element_927():
    parsed = _validate_citations_927("coder_followup", _MALFORMED_CITATIONS_927[:5])
    rules = [record.rule for record in parsed.test_observation_degradations]
    assert rules == [
        "citation is not a JSON object",
        "citation claim is not current-result or base-reproduction",
        "citation keys are not exactly command, receipt_id and claim",
        "citation command or receipt_id is not a non-blank string",
        "citation keys are not exactly command, receipt_id and claim",
    ]
    previews = [record.observed_preview for record in parsed.test_observation_degradations]
    assert previews[0] == "type number"
    assert previews[1] == "reproduced"
    assert "extra" in previews[4]


@pytest.mark.parametrize("value", [None, {"command": "x"}, "text"])
def test_non_list_test_observations_counts_as_one_field_drop_927(value):
    parsed = _validate_citations_927("coder_followup", value)
    assert parsed.test_observations == ()
    [record] = parsed.test_observation_degradations
    assert record.element_path == "coder_followup.test_observations"
    assert record.rule == "test_observations is not a JSON array; no citation is kept"


def test_over_bound_dropped_citation_values_reject_927():
    from coding_review_agent_loop.protocol_risk import (
        DROPPED_VALUE_MAX_BYTES,
    )

    huge = {"command": "x" * DROPPED_VALUE_MAX_BYTES, "receipt_id": "r", "claim": "bad"}
    with pytest.raises(AgentLoopError, match="bound for a dropped value"):
        _validate_citations_927("coder_followup", [_VALID_CITATION_927, huge])
    with pytest.raises(AgentLoopError, match="bound for a dropped value"):
        _validate_citations_927("coder_followup", {"blob": "y" * DROPPED_VALUE_MAX_BYTES})


def test_citation_drop_is_monotone_in_surviving_citations_and_receipt_support_927():
    from coding_review_agent_loop.comment_rendering import _render_test_observation_citations
    from coding_review_agent_loop.local_test_evidence import bounded_evidence_for_round

    evidence = bounded_evidence_for_round({"observations": [{
        "command": ["python", "-m", "pytest", "tests/test_protocol.py", "-q"],
        "outcome": "passed", "provenance": "parent-observed", "receipt_id": "known",
        "turn_id": "current-turn", "environment": "unknown", "attribution": {"state": "current-head"},
    }]})
    malformed = {"command": "python -m pytest tests/test_protocol.py -q", "receipt_id": "known", "claim": "bogus"}
    degraded = _validate_citations_927("coder_followup", [_VALID_CITATION_927, malformed])
    removed = _validate_citations_927("coder_followup", [_VALID_CITATION_927])
    assert degraded.test_observations == removed.test_observations

    def receipts(parsed):
        return _render_test_observation_citations(
            parsed.test_observations, local_test_evidence=evidence, current_test_turn_id="current-turn"
        )

    assert receipts(degraded) == receipts(removed)
    assert "verified against the parent journal" in receipts(degraded)


# ---------------------------------------------------------------------------
# #1016: one reserved row-ID namespace rule for validation and neutralization.
# ---------------------------------------------------------------------------

import itertools  # noqa: E402

from coding_review_agent_loop import protocol as protocol_1016  # noqa: E402


def _valid_row_id_1016(value: str) -> bool:
    return _risk_owner._is_valid_risk_row_id(value)


def _neutralize_1016(value: str) -> str:
    return _risk_owner._neutralize_identifier_like(value)


def _reserved_output_spans_1016(text: str) -> list[str]:
    return [
        span for span in _risk_owner._IDENTIFIER_LIKE_SPAN_RE.findall(text)
        if _risk_owner._has_reserved_namespace(span)
    ]


@pytest.mark.parametrize(
    "row_id",
    [
        "finding-3", "Finding-3", "FINDING-3", "fInDiNg3",
        "hr-2", "HR-2", "Hr-2", "hR-x", "HR-", "HR-0abc", "hr-hr-2",
        "item-1", "Item-1", "ITEM1", "Item9",
        "blocker-2", "Blocker-2", "BLOCKER_2",
        "review-7", "Review-7", "REVIEW.7",
        "x-Finding-7", "x_ITEM.4", "x.Review9", "row-blocker_12",
        "item-item-3", "finding-3-review-4",
    ],
)
def test_reserved_row_id_namespaces_are_refused_in_every_case_1016(row_id):
    """Row namespace-boundaries: capitalization no longer bypasses the refusal."""
    assert not _valid_row_id_1016(row_id)
    with pytest.raises(AgentLoopError, match="may not resemble a reviewer finding ID"):
        _risk_owner._validate_risk_row_id(row_id, context="matrix.rows[0].row_id")
    assert _neutralize_1016(row_id) != row_id


@pytest.mark.parametrize(
    "row_id",
    [
        "subitem-3", "planreview-2", "lineitem-9", "chr-1", "thr-ee",
        "SubItem-3", "PlanReview-2", "CHR-1",
        "x-hr-2", "a.HR-2", "row_hr-7",
        "row-first", "Row-First", "Items", "item-x", "Item-X", "findings",
        "Findings-3", "reviewer-3", "Blockers_2", "HRX", "hr", "Finding",
        "x" * 128,
    ],
)
def test_legal_row_ids_pass_and_are_not_neutralized_1016(row_id):
    """Row namespace-boundaries: embedded substrings and unrelated mixed case stay legal."""
    assert _valid_row_id_1016(row_id)
    assert _risk_owner._validate_risk_row_id(row_id, context="matrix.rows[0].row_id") == row_id
    assert _neutralize_1016(row_id) == row_id


@pytest.mark.parametrize("row_id", ["-row", "bad row id", "row/1", "ïtem-3", "x" * 129, ""])
def test_row_id_syntax_and_byte_bound_are_unchanged_1016(row_id):
    with pytest.raises(AgentLoopError):
        _risk_owner._validate_risk_row_id(row_id, context="matrix.rows[0].row_id")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Finding-3", "Finding·3"),
        ("FINDING-3", "FINDING·3"),
        ("finding3", "finding·3"),
        ("HR-2", "HR·2"),
        ("HR-", "HR·"),
        ("Item9", "Item·9"),
        ("Blocker_5", "Blocker·5"),
        ("Review.2", "Review·2"),
        ("x-Finding-7", "x-Finding·7"),
        ("HR-0abc", "HR·0abc"),
        ("hr-hr-2", "hr·hr·2"),
        ("HR-Hr-3", "HR·Hr·3"),
        ("x hr-hr-2", "x hr·hr·2"),
        ("x HR-Hr-3", "x HR·Hr·3"),
        ("hr--item-3", "hr·-item·3"),
        ("item-item-3", "item-item·3"),
        ("finding-3-review-4", "finding·3-review·4"),
        ("note Finding-3", "note Finding·3"),
        ("keys Finding-3, item-2", "keys Finding·3, item·2"),
        ("(HR-2)", "(HR·2)"),
        ("`item-4`", "`item·4`"),
        ("a\nReview-1\nb", "a\nReview·1\nb"),
        ("ids subitem-3, chr-1", "ids subitem-3, chr-1"),
        ("planreview-2 lineitem-9 thr-ee", "planreview-2 lineitem-9 thr-ee"),
        ("x-hr-2 and hr-2", "x-hr-2 and hr·2"),
        ("caféhr-2", "caféhr·2"),
    ],
)
def test_neutralizer_hand_written_expectations_1016(text, expected):
    """Row preview-span-scanning: independently written expected outputs."""
    neutralized = _neutralize_1016(text)
    assert neutralized == expected
    assert _reserved_output_spans_1016(neutralized) == []
    assert _neutralize_1016(neutralized) == neutralized


def _case_variants_1016(token: str) -> list[str]:
    alternating = "".join(ch.upper() if i % 2 else ch for i, ch in enumerate(token))
    return sorted({token, token.upper(), token.capitalize(), alternating})


def _row_id_corpus_1016() -> list[tuple[str, bool]]:
    """Candidate IDs whose expected verdict follows the rule's prose, not its code."""
    corpus: list[tuple[str, bool]] = []
    boundary_prefixes = ("", "x-", "x_", "x.", "row-a-")
    embedded_prefixes = ("sub", "x", "plan", "7")
    for token in ("item", "finding", "review", "blocker"):
        for variant in _case_variants_1016(token):
            for prefix, separator, suffix in itertools.product(
                boundary_prefixes + embedded_prefixes, ("", "-", "_", "."), ("3", "42x", "x", "")
            ):
                reserved = prefix in boundary_prefixes and suffix[:1].isdigit()
                corpus.append((f"{prefix}{variant}{separator}{suffix}", not reserved))
    for variant in ("hr", "HR", "Hr", "hR"):
        for prefix, suffix in itertools.product(("", "c", "x-", "t", "a."), ("2", "ee", "", "-1")):
            # The requirement prefix is reserved only at the start of the ID.
            corpus.append((f"{prefix}{variant}-{suffix}", prefix != ""))
    return corpus


def test_generated_row_id_corpus_validation_and_neutralization_agree_1016():
    """Row neutralization-parity: neutralize(x) != x implies not valid(x), both directions."""
    corpus = _row_id_corpus_1016()
    assert len(corpus) > 500
    for row_id, expected_valid in corpus:
        valid = _valid_row_id_1016(row_id)
        neutralized = _neutralize_1016(row_id)
        assert valid == expected_valid, row_id
        if neutralized != row_id:
            assert not valid, row_id
        if valid:
            assert neutralized == row_id, row_id
        else:
            assert "·" in neutralized, row_id
        assert _reserved_output_spans_1016(neutralized) == [], row_id
        assert _neutralize_1016(neutralized) == neutralized, row_id


def test_generated_free_text_previews_neutralize_every_reserved_span_1016():
    """Row preview-span-scanning: prose wrappers, delimiters and legal IDs survive."""
    wrappers = (
        "note {}", "{}, row-first", "({})", "`{}`", "a\n{}\nb", "keys {}, subitem-3",
        "{} chr-1", "ids lineitem-9,{}", "[{}]: thr-ee",
    )
    legal_neighbours = ("row-first", "subitem-3", "chr-1", "lineitem-9", "thr-ee")
    for row_id, expected_valid in _row_id_corpus_1016():
        for wrapper in wrappers:
            text = wrapper.format(row_id)
            neutralized = _neutralize_1016(text)
            assert _reserved_output_spans_1016(neutralized) == [], text
            assert _neutralize_1016(neutralized) == neutralized, text
            for neighbour in legal_neighbours:
                if neighbour in wrapper:
                    assert neighbour in neutralized, text
            if expected_valid:
                assert neutralized == text, text
            else:
                assert neutralized != text, text


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
@pytest.mark.parametrize(
    ("row_id", "preview"),
    [
        ("Finding-3", "Finding·3"),
        ("HR-2", "HR·2"),
        ("Item9", "Item·9"),
        ("BLOCKER_2", "BLOCKER·2"),
        ("bad Finding-3", "bad Finding·3"),
        ("x HR-Hr-3", "x HR·Hr·3"),
    ],
)
def test_reserved_case_variant_claim_degrades_as_malformed_in_both_envelopes_1016(kind, row_id, preview):
    """Row claim-degradation: the reserved claim drops locally; the sibling survives."""
    claim = {**_complete_semantic_claim(), "row_id": row_id}
    other = {**_complete_semantic_claim(), "row_id": "row-2"}

    parsed = _validate_claims_envelope(kind, [claim, other], row_ids=("row-1", "row-2"))

    claims = parsed.risk_test_matrix_claims
    assert [item.row_id for item in claims.claims] == ["row-2"]
    [record] = claims.degradations
    assert record.element_path == f"{kind}.risk_test_matrix_claims[0].row_id"
    assert record.rule == _risk_owner.CLAIM_ROW_ID_MALFORMED_RULE
    assert record.observed_preview == preview
    assert claims.dropped_row_ids == ()
    assert claims.unapproved_claim_row_ids == ()


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
@pytest.mark.parametrize("row_id", ["subitem-3", "planreview-2", "lineitem-9", "chr-1", "thr-ee"])
def test_valid_embedded_unapproved_row_id_keeps_exact_preview_1016(kind, row_id):
    claim = {**_complete_semantic_claim(), "row_id": row_id}
    other = {**_complete_semantic_claim(), "row_id": "row-2"}

    parsed = _validate_claims_envelope(kind, [claim, other], row_ids=("row-1", "row-2"))

    claims = parsed.risk_test_matrix_claims
    assert [item.row_id for item in claims.claims] == ["row-2"]
    [record] = claims.degradations
    assert record.rule == "row_id is outside the approved enforceable set"
    assert record.observed_preview == row_id
    assert claims.dropped_row_ids == (row_id,)


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_unknown_key_preview_neutralizes_reserved_keys_only_1016(kind):
    claim = {**_complete_semantic_claim(), "Finding-3": "x", "subitem-3": "y"}
    other = {**_complete_semantic_claim(), "row_id": "row-2"}

    parsed = _validate_claims_envelope(kind, [claim, other], row_ids=("row-1", "row-2"))

    [record] = parsed.risk_test_matrix_claims.degradations
    assert record.rule == _risk_owner.CLAIM_UNKNOWN_KEYS_RULE
    assert record.observed_preview == "Finding·3, subitem-3"


def test_citation_key_and_claim_previews_neutralize_reserved_tokens_only_1016():
    observed = _risk_owner._citation_defect_observed(
        {"HR-2": 1, "chr-1": 2, "item-4": 3}, _risk_owner.CITATION_KEYS_RULE
    )
    assert observed == "keys HR·2, chr-1, item·4"
    observed_claim = _risk_owner._citation_defect_observed(
        {"command": "c", "receipt_id": "r", "claim": "see Review-7 and planreview-2"},
        _risk_owner.CITATION_CLAIM_RULE,
    )
    assert observed_claim == "see Review·7 and planreview-2"


# --- Human-only exact-head evidence requests (#1068) -------------------------

_EVIDENCE_REQUEST = "Attach the authenticated live-CLI suite output for this exact head"


def _evidence_review(**overrides) -> str:
    payload = {
        "schema_version": 1,
        "kind": "pr_review",
        "state": "approved",
        "summary": "The code is complete; live evidence is still required.",
        "blocking_items": [],
        "same_pr_followups": [],
        "future_followups": [],
        "prior_item_dispositions": [],
        "exact_head_evidence_requests": [_EVIDENCE_REQUEST],
    }
    payload.update(overrides)
    state = payload["state"]
    return json.dumps(payload) + f"\n<!-- AGENT_STATE: {state} -->\n-- OpenAI Codex"


def test_structured_pr_review_returns_evidence_requests_separately():
    from coding_review_agent_loop.protocol import parse_structured_pr_review

    parsed = parse_structured_pr_review(_evidence_review(), reviewer="OpenAI Codex")
    assert parsed is not None
    assert parsed.state == "approved"
    assert parsed.exact_head_evidence_requests == (_EVIDENCE_REQUEST,)
    assert parsed.blocking_items == ()
    assert parsed.followups.same_pr == ()


def test_structured_pr_review_without_evidence_field_parses_unchanged():
    from coding_review_agent_loop.protocol import parse_structured_pr_review

    legacy = json.loads(_evidence_review().split("\n", 1)[0])
    del legacy["exact_head_evidence_requests"]
    text = json.dumps(legacy) + "\n<!-- AGENT_STATE: approved -->\n-- OpenAI Codex"
    parsed = parse_structured_pr_review(text, reviewer="OpenAI Codex")
    assert parsed is not None
    assert parsed.exact_head_evidence_requests == ()
    assert parsed.state == "approved"


@pytest.mark.parametrize(
    "value",
    ["not a list", [""], ["   "], [7], [{"text": _EVIDENCE_REQUEST}]],
)
def test_structured_pr_review_rejects_malformed_evidence_requests(value):
    from coding_review_agent_loop.protocol import parse_structured_pr_review

    with pytest.raises(AgentLoopError, match="exact_head_evidence_requests"):
        parse_structured_pr_review(
            _evidence_review(exact_head_evidence_requests=value), reviewer="OpenAI Codex"
        )


@pytest.mark.parametrize("field", ["blocking_items", "same_pr_followups", "future_followups"])
def test_evidence_request_listed_as_a_finding_is_invalid_and_correctable(field):
    from coding_review_agent_loop.unresolved_items import _validate_review_response

    state = "approved" if field == "future_followups" else "blocking"
    source = _evidence_review(state=state, **{field: [_EVIDENCE_REQUEST.lower() + "."]})
    with pytest.raises(AgentLoopError, match=f"also listed in `{field}`"):
        _validate_review_response(
            source, reviewer="OpenAI Codex", unresolved_items=(), architecture_status_mode="legacy"
        )

    # A corrected resend keeps the typed request and drops the coder-routed
    # duplicate; it validates.
    corrected = _evidence_review(state=state)
    parsed = _validate_review_response(
        corrected, reviewer="OpenAI Codex", unresolved_items=(), architecture_status_mode="legacy"
    )
    assert parsed.exact_head_evidence_requests == (_EVIDENCE_REQUEST,)
    assert parsed.blocking_items == ()


def test_evidence_obligation_lifecycle_is_validated():
    from coding_review_agent_loop.protocol import UnresolvedReviewItem

    base = dict(
        item_id="item-1", reviewer="Codex", source_round=1, text="x",
        status="blocking", authority="machine", obligation_kind="human-exact-head-evidence",
        obligation_identity="human-exact-head-evidence:abc",
    )
    UnresolvedReviewItem(**base, lifecycle="evidence_deferred")
    UnresolvedReviewItem(**base, lifecycle="evidence_frozen", candidate_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee")
    with pytest.raises(ValueError, match="frozen head"):
        UnresolvedReviewItem(**base, lifecycle="evidence_frozen")
    with pytest.raises(ValueError, match="evidence lifecycle"):
        UnresolvedReviewItem(**base, lifecycle="repair_required")
    with pytest.raises(ValueError, match="only for evidence"):
        UnresolvedReviewItem(
            item_id="item-2", reviewer="GitHub PR checks", source_round=1, text="x",
            status="blocking", authority="machine", obligation_kind="github-pr-checks",
            lifecycle="evidence_deferred", failed_head_sha="6367c48dd193d56ea7b0baad25b19455e529f5ee",
        )


# --- Sub-items for conjunctive findings (#958) ------------------------------


def _sub_item_review(**overrides):
    payload = {
        "schema_version": 1,
        "kind": "pr_review",
        "state": "blocking",
        "summary": "s",
        "prior_item_dispositions": [],
    }
    payload.update(overrides)
    return json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- Codex"


def test_pr_finding_sub_items_parse_and_string_findings_are_unchanged():
    parsed = parse_structured_pr_review(
        _sub_item_review(
            blocking_items=[{"text": "conj", "sub_items": ["a", "b", "c"]}, "plain"],
            same_pr_followups=[{"text": "same", "sub_items": ["x", "y"]}],
        ),
        reviewer="Codex",
    )
    assert parsed.blocking_items[0].sub_items == ("a", "b", "c")
    assert parsed.blocking_items[1].sub_items == ()
    assert parsed.followups.same_pr[0].sub_items == ("x", "y")
    assert parsed.sub_item_degradations == ()


@pytest.mark.parametrize(
    "value",
    [["only one"], ["a", ""], ["a", 3], "not a list", ["a", "A"], [f"s{i}" for i in range(13)]],
)
def test_malformed_pr_sub_items_degrade_to_a_plain_finding(value):
    parsed = parse_structured_pr_review(
        _sub_item_review(blocking_items=[{"text": "conj", "sub_items": value}]),
        reviewer="Codex",
    )
    assert parsed.blocking_items[0].text == "conj"
    assert parsed.blocking_items[0].sub_items == ()
    (record,) = parsed.sub_item_degradations
    assert record.element_path.endswith(".sub_items") and record.outcome == "claim-dropped"


def test_sub_items_on_future_followups_are_dropped_with_degradation():
    parsed = parse_structured_pr_review(
        _sub_item_review(
            state="approved",
            future_followups=[{"text": "later", "sub_items": ["a", "b"]}],
        ).replace("blocking", "approved"),
        reviewer="Codex",
    )
    assert parsed.followups.future[0].sub_items == ()
    assert parsed.sub_item_degradations


def test_reviewer_sub_item_dispositions_parse_and_degrade():
    parsed = parse_structured_pr_review(
        _sub_item_review(
            blocking_items=["new"],
            prior_item_dispositions=[
                {
                    "item_id": "item-1",
                    "disposition": "blocking",
                    "note": "still broken on this head",
                    "sub_item_dispositions": {"item-1.s1": "resolved", "item-1.s2": "maybe"},
                },
                {"item_id": "item-2", "disposition": "resolved", "sub_item_dispositions": ["x"]},
            ],
        ),
        reviewer="Codex",
    )
    assert parsed.dispositions[0].sub_item_dispositions == (("item-1.s1", "resolved"),)
    assert parsed.dispositions[1].sub_item_dispositions == ()
    assert len(parsed.sub_item_degradations) == 2


def test_plan_review_flattens_well_formed_sub_items_and_rejects_others():
    ok = json.dumps(
        {
            "schema_version": 1,
            "kind": "plan_review",
            "state": "blocking",
            "summary": "s",
            "prior_plan_item_dispositions": [],
            "blocking_plan_issues": [{"text": "gap", "sub_items": ["first", "second"]}],
        }
    ) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- Codex"
    parsed = parse_structured_plan_review(ok, reviewer="Codex")
    assert parsed.items.blocking[0].text == "gap Sub-items: (1) first (2) second"
    bad = ok.replace('["first", "second"]', '"nope"')
    with pytest.raises(AgentLoopError):
        parse_structured_plan_review(bad, reviewer="Codex")


def _coder_followup(**overrides):
    payload = {
        "schema_version": 1,
        "kind": "coder_followup",
        "state": "blocking",
        "summary": "s",
        "addressed_items": ["item-1"],
        "remaining_items": ["item-2"],
        "disputed_items": ["item-3"],
        "dispute_evidence": {"item-3": "evidence"},
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
        "human_requirement_dispositions": [],
    }
    payload.update(overrides)
    return json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- Claude"


def test_coder_sub_item_claims_validate_against_remaining_parents():
    parsed = validate_structured_coder_followup(
        _coder_followup(
            addressed_sub_items=["item-2.s1", "item-2.s1", "item-3.s1", "item-2.s9", "item-2.s2", 4]
        ),
        expected_sub_item_ids={"item-2": ("item-2.s1", "item-2.s2"), "item-3": ("item-3.s1",)},
    )
    assert parsed.addressed_sub_items == ("item-2.s1", "item-2.s2")
    rules = {record.rule for record in parsed.sub_item_claim_degradations}
    assert "addressed_sub_items-parent-not-in-remaining_items" in rules
    assert "addressed_sub_items-unknown-or-already-resolved-sub-item" in rules
    assert "addressed_sub_items-entry-not-a-non-empty-string" in rules


def test_coder_sub_item_claims_absent_or_malformed_never_reject():
    assert validate_structured_coder_followup(_coder_followup()).addressed_sub_items == ()
    bad = validate_structured_coder_followup(_coder_followup(addressed_sub_items="item-2.s1"))
    assert bad.addressed_sub_items == () and bad.sub_item_claim_degradations


@pytest.mark.parametrize("bad", [[], {"nested": 1}, 3, None, True])
def test_non_string_sub_item_disposition_values_degrade_instead_of_crashing(bad):
    parsed = parse_structured_pr_review(
        _sub_item_review(
            blocking_items=["new"],
            prior_item_dispositions=[
                {
                    "item_id": "item-1",
                    "disposition": "blocking",
                    "note": "still broken on this head",
                    "sub_item_dispositions": {"item-1.s1": bad, "item-1.s2": "resolved"},
                }
            ],
        ),
        reviewer="Codex",
    )
    assert parsed.dispositions[0].sub_item_dispositions == (("item-1.s2", "resolved"),)
    assert len(parsed.sub_item_degradations) == 1


# --- #1110: rejections name the failing condition, command and timestamp -------

def _reject_message(observation, kind="issue_implementation"):
    with pytest.raises(NonRepairableEvidenceRejection) as excinfo:
        _validate_claims_envelope(
            kind,
            [{"row_id": "row-1", "execution_refs": ["turn:observation-1"]}],
            catalog=[{"execution_ref": "turn:observation-1", **observation}],
        )
    return str(excinfo.value)


_PASSING = {"outcome": "passed", "provenance": "parent-observed"}
_VERIFIED = {"wrapper_bootstrap": "verified", "inner_exec": "started", "suite_start": "verified"}
_CONDITION_PHRASES = {
    ("wrapper_bootstrap", "failed"): "wrapper bootstrap failed (wrapper_bootstrap=failed)",
    ("wrapper_bootstrap", "unknown"): "wrapper bootstrap was never verified",
    ("inner_exec", "not-attempted"): "inner test command was never executed (inner_exec=not-attempted)",
    ("inner_exec", "failed"): "inner test command failed to exec (inner_exec=failed)",
    ("suite_start", "not-started"): "test suite never started (suite_start=not-started)",
}


@pytest.mark.parametrize(("field", "value"), sorted(_CONDITION_PHRASES))
def test_launch_rejection_names_only_the_failing_condition(field, value):
    message = _reject_message({
        **_PASSING, **_VERIFIED, field: value,
        "command": "python -m pytest -q", "timestamp": "2026-09-30T00:00:00+00:00",
    })
    assert _CONDITION_PHRASES[(field, value)] in message
    assert message.count("(") == 1  # only the one failing condition is named
    assert "`python -m pytest -q`" in message
    assert "`2026-09-30T00:00:00+00:00`" in message
    assert "non-authoritative" in message and "launch-integrity" in message


def test_launch_rejection_lists_multiple_failures_in_fixed_order():
    message = _reject_message({
        **_PASSING, "wrapper_bootstrap": "failed", "inner_exec": "not-attempted", "suite_start": "unknown",
    })
    assert (
        message.index("wrapper_bootstrap=failed")
        < message.index("inner_exec=not-attempted")
        < message.index("suite_start=unknown")
    )


def test_launch_rejection_reports_partial_triple_as_not_recorded():
    message = _reject_message({**_PASSING, "wrapper_bootstrap": "verified"})
    assert "inner_exec was not recorded" in message
    assert "suite_start was not recorded" in message
    assert "wrapper_bootstrap" not in message.replace("wrapper_bootstrap=", "")


def test_launch_rejection_does_not_echo_unrecognized_values():
    message = _reject_message({**_PASSING, **_VERIFIED, "suite_start": "evil-value"})
    assert "suite_start has unrecognized state" in message
    assert "evil-value" not in message


def test_launch_rejection_renders_missing_command_and_timestamp():
    message = _reject_message({**_PASSING, **_VERIFIED, "suite_start": "not-started"})
    assert "command not recorded" in message
    assert "timestamp not recorded" in message


def test_launch_rejection_distinguishes_same_command_by_timestamp():
    messages = [
        _reject_message({
            **_PASSING, **_VERIFIED, "suite_start": "not-started",
            "command": "pytest -q", "timestamp": stamp,
        })
        for stamp in ("2026-09-30T01:00:00+00:00", "2026-09-30T02:00:00+00:00")
    ]
    assert messages[0] != messages[1]
    assert "01:00:00" in messages[0] and "02:00:00" in messages[1]


def test_catalog_observation_without_launch_fields_is_still_accepted():
    _validate_claims_envelope(
        "issue_implementation",
        [{"row_id": "row-1", "execution_refs": ["turn:observation-1"]}],
        catalog=[{"execution_ref": "turn:observation-1", **_PASSING}],
    )


@pytest.mark.parametrize(
    ("observation", "expected", "absent"),
    [
        ({"outcome": "failed", "provenance": "parent-observed"}, ["outcome is failed, not passed"], ["provenance is"]),
        (
            {"outcome": "passed", "provenance": "self-reported"},
            ["provenance is self-reported, not parent-observed"], ["outcome is"],
        ),
        (
            {"outcome": "passed", "provenance": "telemetry-unverified"},
            ["provenance is telemetry-unverified, not parent-observed"], ["outcome is"],
        ),
        (
            {"outcome": "failed", "provenance": "self-reported"},
            ["outcome is failed, not passed; provenance is self-reported"], [],
        ),
        (
            {"outcome": "weird", "provenance": "weird"},
            ["outcome is unrecognized", "provenance is unrecognized"], ["weird"],
        ),
    ],
)
def test_outcome_provenance_rejection_names_exact_reasons(observation, expected, absent):
    message = _reject_message({**observation, "command": "pytest -q", "timestamp": "2026-09-30T00:00:00+00:00"})
    assert "not an admissible passing observation" in message
    for fragment in expected:
        assert fragment in message
    for fragment in absent:
        assert fragment not in message
    assert "`pytest -q`" in message and "`2026-09-30T00:00:00+00:00`" in message


def test_rejection_redacts_secret_commands_for_mapping_and_projection_forms():
    from coding_review_agent_loop.local_test_evidence import redact_test_command

    argv = ["env", "SECRET_KEY=s3cr3t-value", "python", "-m", "pytest"]
    rendered = redact_test_command(argv)[0]
    assert "<redacted:" in rendered and "s3cr3t-value" not in rendered
    mapping_message = _reject_message({**_PASSING, **_VERIFIED, "suite_start": "not-started", "command": argv})
    assert rendered in mapping_message and "s3cr3t-value" not in mapping_message

    class Projected:
        outcome = "passed"
        provenance = "parent-observed"
        wrapper_bootstrap = "verified"
        inner_exec = "started"
        suite_start = "not-started"
        execution_ref = "turn:observation-1"

        def public_projection(self):
            return {"command": rendered, "timestamp": "2026-09-30T00:00:00+00:00"}

    with pytest.raises(NonRepairableEvidenceRejection) as excinfo:
        _validate_claims_envelope(
            "issue_implementation",
            [{"row_id": "row-1", "execution_refs": ["turn:observation-1"]}],
            catalog=[Projected()],
        )
    message = str(excinfo.value)
    assert rendered in message and "s3cr3t-value" not in message
    assert "`2026-09-30T00:00:00+00:00`" in message


def test_rejection_fails_closed_on_unparsable_secret_command():
    from coding_review_agent_loop.local_test_evidence import observation_from_mapping

    bad = 'env SECRET_KEY=s3cr3t-value "unterminated'
    mapping = _reject_message({**_PASSING, **_VERIFIED, "suite_start": "not-started", "command": bad})
    outcome = _reject_message({"outcome": "failed", "provenance": "parent-observed", "command": bad})
    obs = observation_from_mapping({"command": bad, "outcome": "passed", "provenance": "parent-observed"})
    for message in (mapping, outcome):
        assert "s3cr3t-value" not in message
        assert "command not recorded (unparsable)" in message
    for kwargs in ({"wrapper_bootstrap": "failed"}, {"outcome": "failed"}):
        projected = type("P", (), {
            "execution_ref": "turn:observation-1", "outcome": "passed", "provenance": "parent-observed",
            "wrapper_bootstrap": "verified", "inner_exec": "started", "suite_start": "not-started",
            "public_projection": lambda self: obs.public_projection(),
        })()
        if "outcome" in kwargs:
            projected.outcome = "failed"
        with pytest.raises(NonRepairableEvidenceRejection) as excinfo:
            _validate_claims_envelope(
                "issue_implementation",
                [{"row_id": "row-1", "execution_refs": ["turn:observation-1"]}],
                catalog=[projected],
            )
        assert "s3cr3t-value" not in str(excinfo.value)
        assert "command not recorded (unparsable)" in str(excinfo.value)


def test_rejection_keeps_truncated_projection_command_label():
    from coding_review_agent_loop.local_test_evidence import observation_from_mapping

    # 152 short flags put the 512-byte display cut inside the quoted redacted token.
    argv = ["python", "-m", "pytest"] + ["-q"] * 152 + ["SECRET_KEY=s3cr3t-value"]
    obs = observation_from_mapping({"command": argv, "outcome": "passed", "provenance": "parent-observed"})
    projected = type("P", (), {
        "outcome": "passed", "provenance": "parent-observed", "wrapper_bootstrap": "verified",
        "inner_exec": "started", "suite_start": "not-started",
        "public_projection": lambda self: obs.public_projection(),
    })()
    with pytest.raises(NonRepairableEvidenceRejection) as excinfo:
        _validate_claims_envelope(
            "issue_implementation",
            [{"row_id": "row-1", "execution_refs": ["turn:observation-1"]}],
            catalog=[_with_ref(projected)],
        )
    message = str(excinfo.value)
    assert "unparsable" not in message
    assert "<redacted:" in message
    assert "command: `python -m pytest" in message
    assert "s3cr3t-value" not in message


def _with_ref(obj):
    obj.execution_ref = "turn:observation-1"
    return obj


def _blocking_texts_1230(item, key="blocking_plan_issues"):
    payload = json.loads(_plan_review_with_blocking([]).split("\n", 1)[0])
    payload[key] = [item]
    text = json.dumps(payload) + "\n" + _plan_review_with_blocking([]).split("\n", 1)[1]
    parsed = parse_structured_plan_review(text, reviewer="OpenAI Codex")
    assert parsed is not None
    items = {
        "blocking_plan_issues": parsed.items.blocking,
        "same_plan_followups": parsed.items.same_plan,
        "future_followups": parsed.items.future,
    }[key]
    return [i.text for i in items]


def test_plan_review_finding_scope_item_ids_folded_1230():
    item = {"finding": "Gap.", "evidence": "Step 2.", "scope_item_ids": ["scope-1"]}
    review = _plan_review_with_blocking([item])
    assert len(parse_plan_review(review, reviewer="OpenAI Codex").items.blocking) == 1
    assert _blocking_texts_1230(item) == ["Gap. Evidence: Step 2. Scope items: scope-1"]


def test_plan_review_finding_single_string_reference_folded_1230():
    item = {"finding": "Gap.", "covered_scope_item_ids": " scope-2 "}
    assert _blocking_texts_1230(item) == ["Gap. Covered scope items: scope-2"]


def test_plan_review_finding_reference_order_and_sub_items_1230():
    item = {
        "row_ids": ["r1"],
        "stage_id": "stage-a",
        "scope_item_ids": ["s2", "s1", "s2"],
        "sub_items": ["one", "two"],
        "finding": "Gap.",
    }
    assert _blocking_texts_1230(item) == [
        "Gap. Scope items: s2, s1, s2 Stages: stage-a Matrix rows: r1 Sub-items: (1) one (2) two"
    ]


def test_plan_review_followup_finding_reference_folded_1230():
    from coding_review_agent_loop.protocol import _expect_plan_review_finding_list

    item = {"text": "Later.", "scope_item_ids": ["scope-3"]}
    assert _blocking_texts_1230(item, "same_plan_followups") == ["Later. Scope items: scope-3"]
    # A blocking review discards future follow-ups after parsing, so check the
    # shared list helper directly for that key.
    assert _expect_plan_review_finding_list(
        {"future_followups": [item]}, "future_followups", context="future_followups"
    ) == ("Later. Scope items: scope-3",)


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ({"finding": "x", "scope_item_ids": []}, r"scope_item_ids must be a non-empty"),
        ({"finding": "x", "scope_item_ids": [3]}, r"scope_item_ids\[0\]"),
        ({"finding": "x", "scope_item_ids": ["a", " "]}, r"scope_item_ids\[1\]"),
        ({"finding": "x", "stage_ids": {"a": "b"}}, r"stage_ids must be a non-empty"),
        ({"finding": "x", "row_id": " "}, r"row_id"),
        ({"scope_item_ids": ["scope-1"]}, "no text field"),
        ({"finding": "x", "depends_on_stage_ids": ["a"]}, "depends_on_stage_ids collides with a protocol"),
    ],
)
def test_plan_review_finding_reference_rejections_1230(item, message):
    with pytest.raises(AgentLoopError, match=message):
        parse_structured_plan_review(_plan_review_with_blocking([item]), reviewer="OpenAI Codex")


# --- plain node test script guidance (issue #1294) ----------------------------


def _node_hint_rejection(command, *, redact_first=False, cwd="/tmp/hint-workdir"):
    from coding_review_agent_loop.local_test_evidence import LocalTestObservation, redact_observation

    observation = LocalTestObservation(
        command=tuple(command), outcome="passed", provenance="parent-observed",
        execution_ref="turn:observation-1", cwd=cwd,
        # A sole suite_start=unknown is no longer terminal (#1659); the hint
        # still decorates the remaining terminal launch-integrity rejections.
        wrapper_bootstrap="unknown", inner_exec="started", suite_start="unknown",
    )
    if redact_first:
        observation = redact_observation(observation)
    with pytest.raises(NonRepairableEvidenceRejection) as raised:
        _validate_claims_envelope(
            "issue_implementation",
            [{"row_id": "row-1", "execution_refs": ["turn:observation-1"]}],
            catalog=[observation],
        )
    assert raised.value.reason == "launch-integrity"
    return str(raised.value)


@pytest.mark.parametrize("redact_first", [False, True])
def test_plain_node_test_script_rejection_names_node_test_spelling(redact_first):
    message = _node_hint_rejection(("node", "tests/test_x.js"), redact_first=redact_first)
    assert "node --test tests/test_x.js" in message
    assert "exits 0" in message


@pytest.mark.parametrize("redact_first", [False, True])
def test_plain_node_hint_shell_quotes_a_filename_with_spaces(redact_first):
    import shlex

    message = _node_hint_rejection(("node", "tests/my test.js"), redact_first=redact_first)
    assert "node --test 'tests/my test.js'" in message
    assert shlex.split("node --test 'tests/my test.js'")[2] == "tests/my test.js"


@pytest.mark.parametrize("redact_first", [False, True])
@pytest.mark.parametrize(
    "command",
    [
        ("node", "tests/my\ttest.js"),
        ("node", "tests/my\x01test.js"),
        ("node", "tests/it`s.js"),
        ("node", "tests/it's.js"),
        ("node", "tests/tëst.js"),
        ("node", "/home/user/private/tests/test_x.js"),
        ("node", "../other/tests/test_x.js"),
        ("env", "A=1", "node", "tests/test_x.js"),
        ("node", "server.js"),
        ("pytest", "tests/test_x.py"),
        ("node", "tests/" + "a" * 5000 + "_test.js"),
    ],
)
def test_plain_node_hint_is_omitted_when_it_could_be_wrong_or_leak(command, redact_first):
    message = _node_hint_rejection(command, redact_first=redact_first)
    assert "node --test" not in message
    assert "private" not in message


def test_plain_node_hint_requires_a_verbatim_projection_signal():
    message = _node_hint_rejection(("node", "tests/test_x.js"))
    assert "node --test" in message
    from coding_review_agent_loop.protocol_risk import (
        _node_test_hint,
    )

    assert _node_test_hint({"command": "node tests/test_x.js", "caveats": []}) == ""
    assert _node_test_hint({"command": "node tests/test_x.js", "command_verbatim": False}) == ""
    assert "node --test tests/test_x.js" in _node_test_hint(
        {"command": "node tests/test_x.js", "command_verbatim": True}
    )


def _reask_text(command):
    from coding_review_agent_loop.architecture_contract import _evidence_rejection_reask_prompt

    message = _node_hint_rejection(command)
    return message, _evidence_rejection_reask_prompt("PROMPT", message)


def test_plain_node_hint_is_omitted_for_a_filename_the_reask_rendering_would_alter():
    # Consecutive spaces would collapse in the re-ask prompt into a different file.
    message, rendered = _reask_text(("node", "tests/my  test.js"))
    assert "node --test" not in message and "node --test" not in rendered
    message, rendered = _reask_text(("node", "tests/my test.js"))
    assert "node --test 'tests/my test.js'" in rendered


@pytest.mark.parametrize("length", [100, 300, 400, 440, 460, 480, 500])
def test_plain_node_hint_never_reaches_the_coder_truncated_or_altered(length):
    name = "tests/" + "a" * length + "_test.js"
    message, rendered = _reask_text(("node", name))
    if "node --test" in rendered:
        # Shown only when the complete, unaltered rerun command fits the re-ask cap.
        assert f"node --test {name}" in rendered
        assert "..." not in rendered.split("test evidence")[1]
    else:
        assert "node --test" not in message


def test_plain_node_hint_is_omitted_when_the_whole_message_would_exceed_the_reask_cap():
    from coding_review_agent_loop.protocol_risk import (
        EVIDENCE_REASK_MAX_CHARS,
    )

    # A verbatim, relative, test-like path long enough that the message plus the
    # hint cannot fit the cap: no hint and no truncated rerun command.
    for length in range(380, 520, 4):
        name = "tests/" + "a" * length + "_test.js"
        message, rendered = _reask_text(("node", name))
        if f"node --test {name}" not in message:
            assert "node --test" not in rendered
            return
    pytest.fail("no length reached the cap; widen the range")


@pytest.mark.parametrize("kind", ["issue_implementation", "coder_followup"])
def test_overlong_execution_refs_normalise_without_rejection_1300(kind):
    refs = [f"turn:observation-{i}" for i in range(8)]
    refs += [refs[0], refs[1], "turn:observation-8"]
    catalog = [{**_ADMISSIBLE_CATALOG[0], "execution_ref": ref} for ref in dict.fromkeys(refs)]
    parsed = _validate_claims_envelope(
        kind, [{"row_id": "row-1", "execution_refs": refs}], catalog=catalog
    )
    [claim] = parsed.risk_test_matrix_claims.claims
    assert claim.execution_refs == tuple(refs[:8])
    assert claim.overflow_execution_refs == ("turn:observation-8", refs[0], refs[1])
    assert parsed.risk_test_matrix_claims.degradations == ()


# --- evidence_row_ids tag on pr_review blocking items (#1324) ---------------

def _tagged_review(blocking=None, same_pr=None, future=None):
    import json as _json

    payload = {
        "schema_version": 1, "kind": "pr_review", "state": "blocking", "summary": "s",
        "blocking_items": blocking or [], "same_pr_followups": same_pr or [],
        "future_followups": future or [], "prior_item_dispositions": [],
    }
    return _json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- Reviewer"


def test_evidence_row_ids_parse_on_blocking_items_only():
    from coding_review_agent_loop.protocol import parse_structured_pr_review

    parsed = parse_structured_pr_review(
        _tagged_review(blocking=[{"text": "need citations", "evidence_row_ids": ["r1", "r2"]}, "plain"]),
        reviewer="Codex",
    )
    assert [item.evidence_row_ids for item in parsed.blocking_items] == [("r1", "r2"), ()]


@pytest.mark.parametrize(
    "tag",
    [[], "r1", ["r1", "r1"], [1], [""], ["x" * 129], ["r%d" % i for i in range(33)]],
)
def test_malformed_evidence_row_ids_are_rejected(tag):
    from coding_review_agent_loop.protocol import parse_structured_pr_review

    with pytest.raises(AgentLoopError, match="evidence_row_ids"):
        parse_structured_pr_review(
            _tagged_review(blocking=[{"text": "t", "evidence_row_ids": tag}]), reviewer="Codex"
        )


@pytest.mark.parametrize("field", ["same_pr", "future"])
def test_evidence_row_ids_rejected_outside_blocking_items(field):
    from coding_review_agent_loop.protocol import parse_structured_pr_review

    with pytest.raises(AgentLoopError, match="only on `blocking_items`"):
        parse_structured_pr_review(
            _tagged_review(**{field: [{"text": "t", "evidence_row_ids": ["r1"]}]}), reviewer="Codex"
        )


def test_machine_obligations_cannot_carry_the_tag():
    from coding_review_agent_loop.protocol import UnresolvedReviewItem

    with pytest.raises(ValueError, match="cannot carry evidence_row_ids"):
        UnresolvedReviewItem(
            item_id="item-1", reviewer="Orchestrator", source_round=1, text="t", status="blocking",
            authority="machine", obligation_kind="merge-conflict", lifecycle="repair_required",
            obligation_identity="merge-conflict", evidence_row_ids=("r1",),
        )


# --- #1330: object items in architecture_impact list fields flatten deterministically ---

import logging as _logging_1330  # noqa: E402

from coding_review_agent_loop.protocol import (  # noqa: E402
    classify_architecture_status_near_miss as _classify_1330,
    parse_architecture_impact as _parse_impact_1330,
    parse_architecture_impact_degradable as _parse_degradable_1330,
    render_architecture_list_entry as _render_1330,
    sanitize_architecture_impact as _sanitize_1330,
    validate_structured_plan_state as _validate_plan_state_1330,
)
from coding_review_agent_loop.response_normalization import (  # noqa: E402
    canonicalize_architecture_near_miss_text as _canonicalize_1330,
)

_LOGGER_1330 = "coding_review_agent_loop.protocol"
_FLATTENED_1330 = "flattened architecture-impact object item to text"
_OBJECT_1330 = {"area": "x", "change": "y"}
_LIST_OBJECT_1330 = {"tags": ["a", "b"], "note": "n"}
_CHANGED_1330 = {
    "status": "changed",
    "rationale": "A typed registry replaces the ad hoc lookup.",
    "affected_components": [_OBJECT_1330],
    "dependencies": [],
    "execution_data_flows": [],
    "persistence": [],
    "public_contracts": [],
    "security_boundaries": [],
    "canonical_document_action": "update",
    "canonical_document_path": "ARCHITECTURE.md",
    "canonical_document_rationale": "Document the registry.",
}
_MODIFIED_OBJECTS_1330 = {
    "status": "modified",
    "rationale": "The parser gains a flattening step.",
    "affected_components": [{"name": "protocol parser", "change": "modified"}],
    "dependencies": [{"from": "repair_preservation.py", "to": "protocol.py", "kind": "import"}],
    "execution_data_flows": [{"flow": "response -> parser -> seam"}],
    "persistence": [{"record": "round metadata degradation records"}],
    "public_contracts": [{"contract": "architecture_impact list fields", "accepts": ["strings", "flat objects"]}],
    "security_boundaries": [{"boundary": "agent payload trust boundary"}],
    "canonical_document_action": "update",
    "canonical_document_path": "ARCHITECTURE.md",
    "canonical_document_rationale": "Document the flattening.",
}
_NON_RENDERABLE_1330 = [
    pytest.param({}, "''", id="empty-object"),
    pytest.param({"a": {"b": "c"}}, "'a'", id="nested-object"),
    pytest.param({"n": 3}, "'n'", id="number"),
    pytest.param({"ok": True}, "'ok'", id="boolean"),
    pytest.param({"x": None}, "'x'", id="null"),
    pytest.param({"x": ""}, "'x'", id="empty-string"),
    pytest.param({"x": []}, "'x'", id="empty-list"),
    pytest.param({"x": ["a", 1]}, "'x'", id="list-with-non-string"),
    pytest.param({"x": ["a", ["b"]]}, "'x'", id="list-with-nested-list"),
]


def _flatten_lines_1330(caplog):
    return [
        r.getMessage() for r in caplog.records
        if r.name == _LOGGER_1330 and _FLATTENED_1330 in r.getMessage()
    ]


def _with_impact_1330(text, impact):
    head, sep, tail = text.partition("\n")
    payload = json.loads(head)
    payload["architecture_impact"] = impact
    return json.dumps(payload) + sep + tail


def test_coder_object_item_validates_without_repair_and_logs_1330(caplog):
    text = _issue_implementation_text(architecture_impact=_CHANGED_1330)
    with caplog.at_level(_logging_1330.WARNING, logger=_LOGGER_1330):
        parsed = validate_structured_issue_implementation(
            text, required_architecture_impact_contract=1, architecture_status_mode="degradable"
        )
    assert parsed is not None
    assert parsed.architecture_impact.status == "changed"
    assert parsed.architecture_impact.affected_components == ("area: x; change: y",)
    assert parsed.architecture_impact_degradations == ()
    lines = _flatten_lines_1330(caplog)
    assert lines == [
        "issue_implementation.architecture_impact at index 0: " + _FLATTENED_1330
    ]
    # The strict parse of the same text agrees: flattening is mode-independent.
    strict = validate_structured_issue_implementation(text, required_architecture_impact_contract=1)
    assert strict.architecture_impact.affected_components == ("area: x; change: y",)


@pytest.mark.parametrize("kind", ["plan_review", "pr_review"])
def test_review_object_item_with_list_value_flattens_1330(kind, caplog):
    impact = dict(_DEFAULT_ARCHITECTURE_IMPACT, dependencies=[_LIST_OBJECT_1330])
    if kind == "plan_review":
        text = _with_impact_1330(structured_plan_review(summary="Plan is sound."), impact)
        with caplog.at_level(_logging_1330.WARNING, logger=_LOGGER_1330):
            parsed = parse_structured_plan_review(
                text, reviewer="OpenAI Codex", architecture_status_mode="degradable"
            )
    else:
        text = _with_impact_1330(structured_pr_review(summary="Review complete."), impact)
        with caplog.at_level(_logging_1330.WARNING, logger=_LOGGER_1330):
            parsed = parse_structured_pr_review(
                text, reviewer="OpenAI Codex", architecture_status_mode="degradable"
            )
    assert parsed is not None
    assert parsed.state == "approved"
    assert parsed.architecture_impact.status == "unchanged"
    assert parsed.architecture_impact.dependencies == ("tags: a, b; note: n",)
    assert parsed.architecture_impact_degradations == ()
    assert _flatten_lines_1330(caplog) == [
        f"{kind}.architecture_impact at index 0: " + _FLATTENED_1330
    ]


def test_issue_fixtures_render_in_key_order_1330():
    component = {
        "name": "core/model_registry.py",
        "change": "added",
        "description": "Typed model registry replacing the ad hoc lookup.",
    }
    dependency = {
        "from": "core/pricing.py",
        "to": "core/model_registry.py",
        "kind": "import",
        "description": "Pricing reads model metadata from the registry.",
    }
    assert _render_1330(component) == (
        "name: core/model_registry.py; change: added; "
        "description: Typed model registry replacing the ad hoc lookup."
    )
    assert _render_1330(dependency) == (
        "from: core/pricing.py; to: core/model_registry.py; kind: import; "
        "description: Pricing reads model metadata from the registry."
    )
    assert _render_1330(_OBJECT_1330) == "area: x; change: y"
    assert _render_1330(_LIST_OBJECT_1330) == "tags: a, b; note: n"
    # The renderer does not sort: the agent's own key order survives.
    assert _render_1330({"change": "y", "area": "x"}) == "change: y; area: x"
    assert _render_1330("  plain  ") == "plain"
    for value in ("", "   ", 7, None, True, ["a"], {}):
        assert _render_1330(value) is None
    parsed = _parse_impact_1330(
        {"status": "changed", "rationale": "r", "affected_components": [component],
         "dependencies": [dependency], "execution_data_flows": ["flow"], "persistence": ["p"],
         "public_contracts": ["c"], "security_boundaries": ["s"],
         "canonical_document_action": "update", "canonical_document_path": "ARCHITECTURE.md",
         "canonical_document_rationale": "Document it."}
    )
    assert parsed.affected_components == (_render_1330(component),)
    assert parsed.dependencies == (_render_1330(dependency),)


def test_plain_string_items_are_unchanged_and_silent_1330(caplog):
    impact = dict(
        _DEFAULT_ARCHITECTURE_IMPACT,
        affected_components=["parser", "  seam  "],
        dependencies=["repair preservation"],
    )
    text = _issue_implementation_text(architecture_impact=impact)
    with caplog.at_level(_logging_1330.WARNING, logger=_LOGGER_1330):
        parsed = validate_structured_issue_implementation(text)
    assert parsed.architecture_impact.affected_components == ("parser", "seam")
    assert parsed.architecture_impact.dependencies == ("repair preservation",)
    assert _flatten_lines_1330(caplog) == []


@pytest.mark.parametrize("mode", ["strict", "legacy", "degradable"])
@pytest.mark.parametrize("item,key", _NON_RENDERABLE_1330)
def test_lossy_object_items_fail_closed_in_every_mode_1330(mode, item, key, caplog):
    impact = dict(_DEFAULT_ARCHITECTURE_IMPACT, persistence=[item])
    text = _issue_implementation_text(architecture_impact=impact)
    expected = (
        "issue_implementation.architecture_impact at index 0 object item must contain "
        "only non-empty string or string-list values; got "
    )
    with caplog.at_level(_logging_1330.WARNING, logger=_LOGGER_1330):
        with pytest.raises(AgentLoopError) as info:
            validate_structured_issue_implementation(text, architecture_status_mode=mode)
    assert str(info.value).startswith(expected)
    assert str(info.value).endswith(f"for key {key}.")
    assert _flatten_lines_1330(caplog) == []


def test_non_string_key_fails_closed_1330():
    with pytest.raises(AgentLoopError, match="non-string or empty key"):
        _parse_impact_1330(
            {"status": "unchanged", "rationale": "r", "uncertainty": [{"": "x"}]},
            context="architecture_impact",
        )
    assert _render_1330({"": "x"}) is None


def test_other_string_list_fields_still_reject_objects_1330(caplog):
    text = structured_plan_state(plan_steps=["Step one.", {"step": "two"}])
    with caplog.at_level(_logging_1330.WARNING, logger=_LOGGER_1330):
        with pytest.raises(AgentLoopError, match=r"plan_state\.plan_steps at index 1 must be a string\."):
            _validate_plan_state_1330(text)
    assert _flatten_lines_1330(caplog) == []


def _modified_with_1330(key, entries):
    impact = json.loads(json.dumps(_MODIFIED_OBJECTS_1330))
    impact[key] = entries
    return impact


def test_near_miss_classification_counts_renderable_objects_1330():
    resolved, record = _classify_1330(_MODIFIED_OBJECTS_1330, context="issue_implementation.architecture_impact")
    assert resolved == "changed"
    assert record.outcome == "normalized-to-changed"
    assert record.element_path == "issue_implementation.architecture_impact.status"


@pytest.mark.parametrize(
    "entries",
    [[{}], [{"a": {"b": "c"}}], [{"n": 1}], [""]],
    ids=["empty-object", "nested", "number", "blank-string"],
)
@pytest.mark.parametrize("key", ["affected_components", "public_contracts"])
def test_near_miss_classification_rejects_non_renderable_evidence_1330(key, entries):
    resolved, record = _classify_1330(
        _modified_with_1330(key, entries), context="issue_implementation.architecture_impact"
    )
    assert resolved == "undetermined"
    assert record.outcome == "degraded-to-undetermined"
    assert record.rule.endswith(f"positive evidence missing: {key}")


def test_degradable_parse_of_corroborated_objects_is_changed_with_flat_strings_1330(caplog):
    with caplog.at_level(_logging_1330.WARNING, logger=_LOGGER_1330):
        impact, record = _parse_degradable_1330(
            _MODIFIED_OBJECTS_1330, context="issue_implementation.architecture_impact"
        )
    assert impact.status == "changed"
    assert record is not None and record.outcome == "normalized-to-changed"
    assert impact.affected_components == ("name: protocol parser; change: modified",)
    assert impact.dependencies == ("from: repair_preservation.py; to: protocol.py; kind: import",)
    assert impact.execution_data_flows == ("flow: response -> parser -> seam",)
    assert impact.persistence == ("record: round metadata degradation records",)
    assert impact.public_contracts == (
        "contract: architecture_impact list fields; accepts: strings, flat objects",
    )
    assert impact.security_boundaries == ("boundary: agent payload trust boundary",)
    assert len(_flatten_lines_1330(caplog)) == 6


@pytest.mark.parametrize(
    "entries",
    [[{}], [{"a": {"b": "c"}}], [{"n": 1}], [""]],
    ids=["empty-object", "nested", "number", "blank-string"],
)
def test_degradable_parse_with_non_renderable_entry_raises_1330(entries):
    # Classification does not short-circuit validation: the payload parser
    # still rejects the entry instead of returning an undetermined assessment.
    with pytest.raises(AgentLoopError, match=r"architecture_impact at index 0"):
        _parse_degradable_1330(
            _modified_with_1330("dependencies", entries),
            context="issue_implementation.architecture_impact",
        )


def test_degradable_parse_with_empty_evidence_is_undetermined_1330():
    impact = json.loads(json.dumps(_MODIFIED_OBJECTS_1330))
    for key in (
        "affected_components", "dependencies", "execution_data_flows",
        "persistence", "public_contracts", "security_boundaries",
    ):
        impact[key] = []
    parsed, record = _parse_degradable_1330(impact, context="issue_implementation.architecture_impact")
    assert parsed.status == "undetermined"
    assert record is not None and record.outcome == "degraded-to-undetermined"


def test_canonical_text_keeps_object_entries_and_reparses_1330():
    text = _issue_implementation_text(architecture_impact=_MODIFIED_OBJECTS_1330)
    canonical = _canonicalize_1330(text)
    head = json.loads(canonical.partition("\n")[0])
    expected = dict(_MODIFIED_OBJECTS_1330, status="changed")
    assert head["architecture_impact"] == expected
    assert canonical.endswith("\n<!-- AGENT_STATE: blocking -->\n-- Coder")
    for mode in ("degradable", "legacy", "strict"):
        parsed = validate_structured_issue_implementation(
            canonical, required_architecture_impact_contract=1, architecture_status_mode=mode
        )
        assert parsed.architecture_impact.status == "changed"
        assert parsed.architecture_impact.affected_components == (
            "name: protocol parser; change: modified",
        )
        assert parsed.architecture_impact_degradations == ()


def test_flattened_assessment_is_stored_as_plain_strings_1330():
    parsed = validate_structured_issue_implementation(
        _issue_implementation_text(architecture_impact=_CHANGED_1330),
        required_architecture_impact_contract=1,
    )
    sanitized = _sanitize_1330(parsed.architecture_impact)
    for key, value in sanitized.items():
        if isinstance(value, list):
            assert all(isinstance(entry, str) for entry in value), key
    assert sanitized["affected_components"] == ["area: x; change: y"]
    reparsed = _parse_impact_1330(sanitized, architecture_status_mode="legacy")
    assert reparsed == parsed.architecture_impact


# --- #1333: tool-owned execution_recommendation keys are dropped before validation ---

import logging as _logging_1333  # noqa: E402

from agent_loop_helpers import structured_v1_plan_state as _plan_state_text_1333  # noqa: E402
from coding_review_agent_loop.plan_assembly import (  # noqa: E402
    AuthenticatedPlanState as _AuthenticatedPlanState_1333,
)
from coding_review_agent_loop.protocol import (  # noqa: E402
    TOOL_OWNED_EXECUTION_RECOMMENDATION_KEYS as _TOOL_OWNED_1333,
    parse_plan_revision_patch as _parse_patch_1333,
    validate_structured_plan_revision as _validate_plan_revision_1333,
    validate_structured_plan_state as _validate_plan_state_1333,
)

_LOGGER_1333 = "coding_review_agent_loop.protocol"
_DROPPED_1333 = "dropped tool-owned key"
_PLAN_FOOTER_1333 = "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- Anthropic Claude"


def _dropped_lines_1333(caplog):
    return [
        r.getMessage() for r in caplog.records
        if r.name == _LOGGER_1333 and _DROPPED_1333 in r.getMessage()
    ]


def _plan_payload_1333(**recommendation_extra):
    payload = json.loads(_plan_state_text_1333().partition("\n")[0])
    payload["execution_recommendation"].update(recommendation_extra)
    return payload


def _plan_text_1333(payload):
    return json.dumps(payload) + _PLAN_FOOTER_1333


def _patch_1333(*, recommendation_extra=None, nested=None):
    """A semantic patch replacing execution_recommendation on the fixture plan."""
    base = _AuthenticatedPlanState_1333.from_plan(
        _validate_plan_state_1333(_plan_state_text_1333()), round_number=1
    )
    recommendation = _plan_payload_1333()["execution_recommendation"]
    recommendation["rationale"] = "The revised scope is one coherent delivery."
    recommendation.update(recommendation_extra or {})
    if nested is not None:
        recommendation.update(nested)
    return {
        "schema_version": 1, "kind": "plan_revision_patch",
        "semantic_patch_contract_version": 1, "state": "blocking",
        "summary": "Patch.", "prior_plan_item_dispositions": [],
        "base_round_number": 1, "base_state_identity": base.state_identity,
        "operations": [
            {"op": "replace", "field": "summary", "value": "Revised summary."},
            {"op": "replace", "field": "execution_recommendation", "value": recommendation},
        ],
    }


def test_tool_owned_key_constant_is_the_audited_set_1333():
    assert _TOOL_OWNED_1333 == frozenset({
        "topology_source", "recommendation_digest", "execution_strategy_contract_version",
    })


def test_patch_replace_with_topology_source_parses_and_logs_1333(caplog):
    with_key = _patch_1333(recommendation_extra={"topology_source": "model"})
    without_key = _patch_1333()
    with caplog.at_level(_logging_1333.WARNING, logger=_LOGGER_1333):
        parsed = _parse_patch_1333(with_key)
    assert parsed == _parse_patch_1333(without_key)
    recommendation = parsed.operations[1].value
    assert "topology_source" not in recommendation.to_payload()
    assert _dropped_lines_1333(caplog) == [
        "plan_revision_patch.operations[1].value: dropped tool-owned key "
        "`topology_source` before validation",
    ]


def test_patch_replace_drops_every_tool_owned_key_with_one_line_each_1333(caplog):
    with_keys = _patch_1333(recommendation_extra={
        "topology_source": "approved-plan-v1",
        "recommendation_digest": "0" * 64,
        "execution_strategy_contract_version": 1,
    })
    with caplog.at_level(_logging_1333.WARNING, logger=_LOGGER_1333):
        parsed = _parse_patch_1333(with_keys)
    assert parsed == _parse_patch_1333(_patch_1333())
    lines = _dropped_lines_1333(caplog)
    assert len(lines) == 3
    for key in ("topology_source", "recommendation_digest", "execution_strategy_contract_version"):
        assert (
            f"plan_revision_patch.operations[1].value: dropped tool-owned key `{key}` "
            "before validation"
        ) in lines


def test_patch_replace_with_non_tool_unknown_key_is_still_rejected_1333(caplog):
    patch = _patch_1333(recommendation_extra={"topology_source": "model", "extra_note": "x"})
    with caplog.at_level(_logging_1333.WARNING, logger=_LOGGER_1333):
        with pytest.raises(AgentLoopError, match=r"has unknown field\(s\): extra_note"):
            _parse_patch_1333(_patch_1333(recommendation_extra={"extra_note": "x"}))
    assert _dropped_lines_1333(caplog) == []
    # A tool-owned key beside a non-tool key does not rescue the rejection.
    with pytest.raises(AgentLoopError, match=r"has unknown field\(s\): extra_note"):
        _parse_patch_1333(patch)


@pytest.mark.parametrize("kind", ["plan_state", "plan_revision"])
def test_fresh_plan_with_tool_owned_key_parses_identically_and_logs_1333(kind, caplog):
    def validate(text):
        if kind == "plan_state":
            return _validate_plan_state_1333(text)
        return _validate_plan_revision_1333(text)

    def payload(**extra):
        plan = _plan_payload_1333(**extra)
        if kind == "plan_revision":
            plan["kind"] = "plan_revision"
            plan["prior_plan_item_dispositions"] = []
        return plan

    with caplog.at_level(_logging_1333.WARNING, logger=_LOGGER_1333):
        parsed = validate(_plan_text_1333(payload(topology_source="model")))
    assert parsed == validate(_plan_text_1333(payload()))
    assert "topology_source" not in parsed.execution_recommendation.to_payload()
    assert _dropped_lines_1333(caplog) == [
        f"{kind}.execution_recommendation: dropped tool-owned key `topology_source` "
        "before validation",
    ]


def test_fresh_plan_with_non_tool_unknown_key_is_still_rejected_1333(caplog):
    with caplog.at_level(_logging_1333.WARNING, logger=_LOGGER_1333):
        with pytest.raises(AgentLoopError, match=r"has unknown field\(s\): extra_note"):
            _validate_plan_state_1333(_plan_text_1333(_plan_payload_1333(extra_note="x")))
    assert _dropped_lines_1333(caplog) == []


def _staged_recommendation_1333():
    return {
        "strategy": "staged",
        "rationale": "Two stages.",
        "staging_feasibility": "safe",
        "scope_items": [
            {"scope_item_id": "scope-1", "requirement": "First.", "acceptance_criteria": ["Done."]},
            {"scope_item_id": "scope-2", "requirement": "Second.", "acceptance_criteria": ["Done."]},
        ],
        "coupling_constraints": [],
        "child_stages": [
            {
                "stage_id": "stage-1", "position": 1, "title": "First", "summary": "First stage.",
                "deliverables": ["A."], "non_goals": [], "acceptance_criteria": ["Done."],
                "depends_on_stage_ids": [], "dependency_notes": "None.",
                "automation": "agent-pr", "rollout_risk": "low",
                "compatibility_constraints": [], "covered_scope_item_ids": ["scope-1"],
                "execution_disposition": {
                    "disposition": "requires-child-planning",
                    "rationale": "Child planning follows.",
                    "unresolved_design_decisions": [],
                },
            },
            {
                "stage_id": "stage-2", "position": 2, "title": "Second", "summary": "Second stage.",
                "deliverables": ["B."], "non_goals": [], "acceptance_criteria": ["Done."],
                "depends_on_stage_ids": ["stage-1"], "dependency_notes": "After one.",
                "automation": "agent-pr", "rollout_risk": "low",
                "compatibility_constraints": [], "covered_scope_item_ids": ["scope-2"],
                "execution_disposition": {
                    "disposition": "requires-child-planning",
                    "rationale": "Child planning follows.",
                    "unresolved_design_decisions": [],
                },
            },
        ],
        "retained_parent_work": {
            "status": "none", "deliverables": [], "acceptance_criteria": [],
            "covered_scope_item_ids": [],
        },
        "final_integration_work": {
            "status": "none", "deliverables": [], "acceptance_criteria": [],
            "covered_scope_item_ids": [],
        },
        "caveats": [],
    }


@pytest.mark.parametrize("nested_path", ["child_stages[0]", "retained_parent_work", "scope_items[0]"])
def test_nested_tool_owned_key_is_still_rejected_1333(nested_path, caplog):
    recommendation = _staged_recommendation_1333()
    payload = json.loads(_plan_state_text_1333().partition("\n")[0])
    payload["execution_recommendation"] = recommendation
    assert _validate_plan_state_1333(_plan_text_1333(payload)).execution_recommendation.strategy == "staged"
    if nested_path == "child_stages[0]":
        recommendation["child_stages"][0]["topology_source"] = "model"
    elif nested_path == "retained_parent_work":
        recommendation["retained_parent_work"]["topology_source"] = "model"
    else:
        recommendation["scope_items"][0]["topology_source"] = "model"
    with caplog.at_level(_logging_1333.WARNING, logger=_LOGGER_1333):
        with pytest.raises(AgentLoopError) as error:
            _validate_plan_state_1333(_plan_text_1333(payload))
    message = str(error.value)
    assert "has unknown field(s): topology_source" in message
    assert f"plan_state.execution_recommendation.{nested_path}" in message
    assert _dropped_lines_1333(caplog) == []


# --- unknown finding keys folded into finding text (#1328) -------------------

_FOLD_LOGGER_1328 = "coding_review_agent_loop.protocol"
_COLLISION_1328 = "collides with a protocol or disposition field"


def _fold_warnings_1328(caplog):
    return [
        r.getMessage()
        for r in caplog.records
        if r.name == _FOLD_LOGGER_1328 and "folded unknown finding key" in r.getMessage()
    ]


def _parse_pr_1328(**lists):
    from coding_review_agent_loop.protocol import parse_structured_pr_review

    return parse_structured_pr_review(_tagged_review(**lists), reviewer="Codex")


def _parse_plan_1328(item):
    return parse_structured_plan_review(_plan_review_with_blocking([item]), reviewer="OpenAI Codex")


def test_plan_review_unknown_string_list_key_folds_1328(caplog):
    with caplog.at_level("WARNING", logger=_FOLD_LOGGER_1328):
        parsed = _parse_plan_1328({"finding": "Gap.", "related_rows": ["row-1"]})
    assert [item.text for item in parsed.items.blocking] == ["Gap. related_rows: row-1"]
    warnings = _fold_warnings_1328(caplog)
    assert len(warnings) == 1
    assert "related_rows" in warnings[0] and "row-1" not in warnings[0]


def test_plan_review_folded_keys_order_1328(caplog):
    item = {
        "zeta_notes": "last word",
        "finding": "Gap.",
        "sub_items": ["one", "two"],
        "alpha_refs": ["a", "b"],
        "scope_item_ids": ["scope-1"],
    }
    with caplog.at_level("WARNING", logger=_FOLD_LOGGER_1328):
        parsed = _parse_plan_1328(item)
    assert [i.text for i in parsed.items.blocking] == [
        "Gap. Scope items: scope-1 zeta_notes: last word alpha_refs: a, b "
        "Sub-items: (1) one (2) two"
    ]
    warnings = _fold_warnings_1328(caplog)
    assert len(warnings) == 1 and "zeta_notes, alpha_refs" in warnings[0]


def test_plan_review_only_folded_extras_has_no_text_field_1328():
    with pytest.raises(AgentLoopError, match="no text field"):
        _parse_plan_1328({"evidence_refs": ["row-1"], "notes": "x"})


@pytest.mark.parametrize("key", ["item_id", "id"])
def test_plan_review_identifier_labels_still_dropped_1328(key, caplog):
    with caplog.at_level("WARNING", logger=_FOLD_LOGGER_1328):
        parsed = _parse_plan_1328({key: "label-1", "finding": "Gap."})
    assert [i.text for i in parsed.items.blocking] == ["Gap."]
    assert _fold_warnings_1328(caplog) == []


@pytest.mark.parametrize("field", ["blocking", "same_pr"])
def test_pr_review_unknown_string_list_key_folds_1328(field, caplog):
    with caplog.at_level("WARNING", logger=_FOLD_LOGGER_1328):
        parsed = _parse_pr_1328(**{field: [{"text": "Gap.", "evidence_refs": ["row-1"]}]})
    items = parsed.blocking_items if field == "blocking" else parsed.followups.same_pr
    assert [item.text for item in items] == ["Gap. evidence_refs: row-1"]
    assert [item.fix_scope for item in items] == [None]
    assert [item.sub_items for item in items] == [()]
    assert [item.evidence_row_ids for item in items] == [()]
    warnings = _fold_warnings_1328(caplog)
    assert len(warnings) == 1
    assert "evidence_refs" in warnings[0] and "row-1" not in warnings[0]


def test_pr_review_evidence_row_ids_stays_typed_1328(caplog):
    with caplog.at_level("WARNING", logger=_FOLD_LOGGER_1328):
        parsed = _parse_pr_1328(blocking=[{"text": "Gap.", "evidence_row_ids": ["row-1"]}])
    assert [item.text for item in parsed.blocking_items] == ["Gap."]
    assert [item.evidence_row_ids for item in parsed.blocking_items] == [("row-1",)]
    assert _fold_warnings_1328(caplog) == []
    with pytest.raises(AgentLoopError, match="accepted only on `blocking_items`"):
        _parse_pr_1328(same_pr=[{"text": "Gap.", "evidence_row_ids": ["row-1"]}])


def test_pr_review_fix_scope_keeps_typed_handling_1328(caplog):
    with caplog.at_level("WARNING", logger=_FOLD_LOGGER_1328):
        parsed = _parse_pr_1328(blocking=[{"text": "Gap.", "fix_scope": ["src/a.py"]}])
    assert [item.text for item in parsed.blocking_items] == ["Gap."]
    assert parsed.blocking_items[0].fix_scope == ("src/a.py",)
    assert _fold_warnings_1328(caplog) == []
    # #2109: a lone-string scope is wrapped; other non-array shapes still reject.
    with pytest.raises(AgentLoopError, match="fix_scope is invalid"):
        _parse_pr_1328(blocking=[{"text": "Gap.", "fix_scope": 7}])


_NON_FOLDABLE_1328 = [{"a": "b"}, 3, 1.5, True, None, "", "   ", [], [""], ["a", 3], [["a"]]]


@pytest.mark.parametrize("value", _NON_FOLDABLE_1328)
def test_non_foldable_unknown_values_rejected_1328(value, caplog):
    with caplog.at_level("WARNING", logger=_FOLD_LOGGER_1328):
        with pytest.raises(AgentLoopError, match="unsupported finding key\\(s\\) extra"):
            _parse_plan_1328({"finding": "Gap.", "folded": "ok", "extra": value})
        with pytest.raises(AgentLoopError, match="has unknown field\\(s\\): extra"):
            _parse_pr_1328(blocking=[{"text": "Gap.", "folded": "ok", "extra": value}])
    assert _fold_warnings_1328(caplog) == []


@pytest.mark.parametrize("key", ["disposition", "state", "kind", "schema_version", "note"])
def test_reserved_keys_collide_on_both_parsers_1328(key, caplog):
    with caplog.at_level("WARNING", logger=_FOLD_LOGGER_1328):
        with pytest.raises(AgentLoopError, match=f"index 0.{key} {_COLLISION_1328}"):
            _parse_plan_1328({"finding": "Gap.", "folded": "ok", key: "resolved"})
        with pytest.raises(AgentLoopError, match=f"index 0.{key} {_COLLISION_1328}"):
            _parse_pr_1328(blocking=[{"text": "Gap.", "folded": "ok", key: "resolved"}])
    assert _fold_warnings_1328(caplog) == []


@pytest.mark.parametrize(
    "item",
    [
        {"finding": "Gap.", "depends_on_stage_ids": ["stage-1"]},
        {"finding": "Gap.", "requested_change": "a", "required_change": "b"},
        {"finding": "Gap.", "fix_scope": 7},
    ],
)
def test_plan_only_reserved_keys_collide_1328(item):
    with pytest.raises(AgentLoopError, match=_COLLISION_1328):
        _parse_plan_1328(item)


def test_plan_finding_string_fix_scope_is_dropped_2114(caplog):
    # #2114: PR scheduler metadata on a plan finding is dropped, not folded.
    with caplog.at_level("WARNING", logger=_FOLD_LOGGER_1328):
        parsed = _parse_plan_1328({"finding": "Gap.", "fix_scope": "current"})
    assert [item.text for item in parsed.items.blocking] == ["Gap."]
    assert "dropped PR-only finding field fix_scope" in caplog.text


@pytest.mark.parametrize("key", ["item_id", "id"])
def test_pr_identifier_keys_collide_1328(key):
    with pytest.raises(AgentLoopError, match=f"{key} {_COLLISION_1328}"):
        _parse_pr_1328(blocking=[{"text": "Gap.", key: "label-1"}])


def _oversized_items_1328():
    many = {"text": "Gap.", **{f"k{i}": "v" for i in range(17)}}
    return [
        (many, "more than 16 unknown finding keys"),
        ({"text": "Gap.", "refs": [f"r{i}" for i in range(33)]}, "32-entry bound"),
        ({"text": "Gap.", "refs": "x" * 2001}, "2000-character value bound"),
        ({"text": "Gap.", "refs": ["ok", "x" * 2001]}, "2000-character value bound"),
        ({"text": "Gap.", "k" * 65: "v"}, "64-character key bound"),
    ]


@pytest.mark.parametrize(("item", "message"), _oversized_items_1328())
def test_oversized_extras_rejected_on_both_parsers_1328(item, message, caplog):
    plan_item = {("finding" if k == "text" else k): v for k, v in item.items()}
    with caplog.at_level("WARNING", logger=_FOLD_LOGGER_1328):
        with pytest.raises(AgentLoopError, match=message):
            _parse_plan_1328(plan_item)
        with pytest.raises(AgentLoopError, match=message):
            _parse_pr_1328(blocking=[item])
    assert _fold_warnings_1328(caplog) == []


def test_fold_bounds_at_limit_accepted_1328():
    item = {"text": "Gap.", **{f"k{i}": "v" for i in range(14)}, "refs": ["x" * 2000] * 32}
    item["k" * 64] = "v"
    parsed = _parse_pr_1328(blocking=[item])
    assert parsed.blocking_items[0].text.startswith("Gap. k0: v")


def test_fold_helper_reuses_flat_object_helpers_1328():
    import inspect

    from coding_review_agent_loop.protocol import _fold_unknown_finding_keys

    source = inspect.getsource(_fold_unknown_finding_keys)
    assert "_flat_object_defect(" in source and "_render_flat_object(" in source


# --- Plan review finding provenance (#1505) ---------------------------------

from coding_review_agent_loop.protocol import parse_structured_pr_review  # noqa: E402


def _provenance_plan_review(blocking, *, same_plan=(), future=()):
    return (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "plan_review",
                "state": "blocking",
                "summary": "Plan has gaps.",
                "blocking_plan_issues": list(blocking),
                "same_plan_followups": list(same_plan),
                "future_followups": list(future),
                "prior_plan_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- OpenAI Codex"
    )


def test_plan_review_provenance_is_kept_and_never_folded_into_text():
    """`provenance-parse`: valid tags on every list, strings untagged."""
    parsed = parse_structured_plan_review(
        _provenance_plan_review(
            [
                {"finding": "Step 2 skips resume.", "provenance": "pre_existing"},
                "Plain string finding.",
            ],
            same_plan=[{"text": "Name the flag.", "provenance": "revision_introduced"}],
            future=[{"finding": "Later cleanup.", "provenance": "pre_existing"}],
        ),
        reviewer="OpenAI Codex",
    )
    assert [(item.text, item.provenance) for item in parsed.items.blocking] == [
        ("Step 2 skips resume.", "pre_existing"),
        ("Plain string finding.", None),
    ]
    assert [(item.text, item.provenance) for item in parsed.items.same_plan] == [
        ("Name the flag.", "revision_introduced"),
    ]
    assert parsed.items.future[0].provenance == "pre_existing"
    assert all(
        "provenance" not in item.text and "pre_existing" not in item.text
        for group in (parsed.items.blocking, parsed.items.same_plan, parsed.items.future)
        for item in group
    )
    assert parsed.provenance_degradations == ()


@pytest.mark.parametrize("bad", ["unknown", "", 3, None, ["pre_existing"], {"x": 1}])
def test_plan_review_invalid_provenance_degrades_to_untagged(bad, caplog):
    """`provenance-parse`: a bad tag drops only the tag, with a degradation record."""
    with caplog.at_level("WARNING"):
        parsed = parse_structured_plan_review(
            _provenance_plan_review(
                [{"finding": "Step 2 skips resume.", "provenance": bad}, "Other gap."]
            ),
            reviewer="OpenAI Codex",
        )
    assert parsed.state == "blocking"
    assert [(item.text, item.provenance) for item in parsed.items.blocking] == [
        ("Step 2 skips resume.", None),
        ("Other gap.", None),
    ]
    assert len(parsed.provenance_degradations) == 1
    record = parsed.provenance_degradations[0]
    assert record.element_path == "plan_review.blocking_plan_issues[0].provenance"
    assert record.rule == "provenance-not-an-allowed-value"
    assert record.outcome == "tag-dropped"
    assert any("provenance" in message for message in caplog.messages)


def test_pr_review_parsing_is_unchanged_by_plan_provenance():
    """`provenance-parse`: PR findings keep folding an unknown provenance key."""
    text = (
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pr_review",
                "state": "blocking",
                "summary": "One gap.",
                "blocking_items": [{"text": "Fix the guard.", "provenance": "pre_existing"}],
                "same_pr_followups": [],
                "future_followups": [],
                "prior_item_dispositions": [],
            }
        )
        + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"
    )
    parsed = parse_structured_pr_review(text, reviewer="OpenAI Codex")
    finding = parsed.blocking_items[0]
    assert finding.provenance is None
    assert "pre_existing" in finding.text


# ---------------------------------------------------------------------------
# #1626: decode-first, repair-first and degrade-after-repair test_observations.
# ---------------------------------------------------------------------------


def _validate_citations_1626(kind, observations, *, mode):
    from coding_review_agent_loop.protocol import validate_structured_issue_implementation

    validator = (
        validate_structured_issue_implementation
        if kind == "issue_implementation"
        else validate_structured_coder_followup
    )
    return validator(_citation_response_927(kind, observations), test_observations_mode=mode)


@pytest.mark.parametrize("kind", ["coder_followup", "issue_implementation"])
def test_valid_array_is_unchanged_in_repair_first_mode_1626(kind):
    """Matrix row `valid-array-unchanged`."""
    parsed = _validate_citations_1626(kind, [_VALID_CITATION_927], mode="repair-first")
    assert [item.receipt_id for item in parsed.test_observations] == ["known"]
    assert parsed.test_observation_degradations == ()
    assert parsed == _validate_citations_927(kind, [_VALID_CITATION_927])


@pytest.mark.parametrize("kind", ["coder_followup", "issue_implementation"])
@pytest.mark.parametrize("mode", ["repair-first", "degrade", "degrade-after-repair"])
def test_json_array_string_is_decoded_in_every_mode_1626(kind, mode):
    """Matrix row `json-string-decoded`: kept citations, one normalization record."""
    encoded = json.dumps([_VALID_CITATION_927])
    parsed = _validate_citations_1626(kind, encoded, mode=mode)

    assert [item.receipt_id for item in parsed.test_observations] == ["known"]
    [record] = parsed.test_observation_degradations
    assert record.outcome == "citations-decoded-from-string"
    assert record.element_path == f"{kind}.test_observations"
    assert record.observed_preview == "type string"
    assert not any(
        item.outcome == "citation-dropped" for item in parsed.test_observation_degradations
    )
    # The strict re-parse of the accepted text decodes identically.
    assert _validate_citations_1626(kind, encoded, mode="repair-first") == parsed
    assert _validate_citations_927(kind, encoded) == parsed


def test_decoded_array_keeps_per_item_drops_and_the_drop_bound_1626():
    malformed = _MALFORMED_CITATIONS_927[:3]
    encoded = json.dumps([_VALID_CITATION_927, *malformed])
    parsed = _validate_citations_1626("coder_followup", encoded, mode="degrade")
    outcomes = [record.outcome for record in parsed.test_observation_degradations]
    assert outcomes == ["citations-decoded-from-string"] + ["citation-dropped"] * 3
    over = json.dumps([
        {"command": "x", "receipt_id": f"r-{index}", "claim": "bad"} for index in range(9)
    ])
    with pytest.raises(AgentLoopError, match="beyond the 8-citation drop bound"):
        _validate_citations_1626("coder_followup", over, mode="degrade")


@pytest.mark.parametrize("kind", ["coder_followup", "issue_implementation"])
@pytest.mark.parametrize("value", ["The node command ran with no override; PyICU came from .venv.", {"a": 1}, 3])
def test_non_array_raises_a_repairable_shape_error_in_repair_first_mode_1626(kind, value):
    from coding_review_agent_loop.errors import TestObservationsShapeError

    with pytest.raises(TestObservationsShapeError) as raised:
        _validate_citations_1626(kind, value, mode="repair-first")
    assert raised.value.fallback_degradable is True
    assert raised.value.field_path == f"{kind}.test_observations"
    # Only the field path and a type label: never the raw value.
    assert "PyICU" not in str(raised.value)
    assert raised.value.type_label.startswith("type ")


@pytest.mark.parametrize("kind", ["coder_followup", "issue_implementation"])
def test_degrade_after_repair_records_that_repair_was_attempted_1626(kind):
    from coding_review_agent_loop.protocol_risk import (
        TEST_OBSERVATIONS_NOT_ARRAY_AFTER_REPAIR_RULE,
        TEST_OBSERVATIONS_NOT_ARRAY_RULE,
    )

    prose = "The pytest run had SECRET_KEY set; the node run passed."
    parsed = _validate_citations_1626(kind, prose, mode="degrade-after-repair")
    assert parsed.test_observations == ()
    [record] = parsed.test_observation_degradations
    assert record.outcome == "citation-dropped"
    assert record.rule == TEST_OBSERVATIONS_NOT_ARRAY_AFTER_REPAIR_RULE
    assert "format repair was attempted" in record.rule
    assert "SECRET_KEY" not in record.observed_preview
    # The default (historical / resume) mode keeps today's #927 record.
    [legacy] = _validate_citations_927(kind, prose).test_observation_degradations
    assert legacy.rule == TEST_OBSERVATIONS_NOT_ARRAY_RULE


def test_over_bound_malformed_items_raise_a_non_degradable_shape_error_1626():
    from coding_review_agent_loop.errors import TestObservationsShapeError

    malformed = [{"command": "x", "receipt_id": f"r-{index}", "claim": "bad"} for index in range(9)]
    with pytest.raises(TestObservationsShapeError) as raised:
        _validate_citations_1626(
            "coder_followup", [_VALID_CITATION_927, *malformed], mode="repair-first"
        )
    assert raised.value.fallback_degradable is False
    # Degrade modes keep today's plain fatal error.
    for mode in ("degrade", "degrade-after-repair"):
        with pytest.raises(AgentLoopError) as plain:
            _validate_citations_1626("coder_followup", [_VALID_CITATION_927, *malformed], mode=mode)
        assert not isinstance(plain.value, TestObservationsShapeError)


def test_unknown_test_observations_mode_is_rejected_1626():
    with pytest.raises(ValueError):
        _validate_citations_1626("coder_followup", [], mode="lenient")


@pytest.mark.parametrize(
    "reason, expected, absent",
    [
        ("unrecognized-launcher", "is not on the citable allow-list (the run-tests receipt line names the rejected argument)", "bootstrap probe"),
        ("probe-unavailable", "its bootstrap probe could not verify it", "not recognized"),
        (None, "an unrecognized or unverified test launcher", "bootstrap probe"),
    ],
    ids=["unrecognized", "probe-unavailable", "legacy"],
)
def test_post_auth_suite_start_diagnostic_follows_the_persisted_reason_1661(reason, expected, absent):
    """`reason-fresh-unrecognized` / `reason-probe-unavailable`: wording only; authority unchanged."""
    from coding_review_agent_loop.test_runtime import CITABLE_TEST_RUNNERS_SUMMARY

    derived = _derive_1659({"suite_start_reason": reason})
    [row] = derived.evidence.rows
    assert row.status == "stale/unverified" and row.evidence_citations == ()
    [diagnostic] = [item for item in derived.diagnostics if item.code == "inadmissible-execution"]
    assert expected in diagnostic.message
    assert absent not in diagnostic.message
    assert "suite_start=unknown" in diagnostic.message
    assert (CITABLE_TEST_RUNNERS_SUMMARY in diagnostic.message) is (reason != "probe-unavailable")
    assert derived.row_capture_classifications["row-1"] == {
        "class": "not-capture-limited",
        "observation_classes": ["pass-unauthoritative"],
        "disqualifiers": ["suite-start-unverified"],
    }


@pytest.mark.parametrize("launcher", ["agent-loop", "/opt/bin/agent-loop", "python3 -m coding_review_agent_loop.cli"])
def test_wrapped_citation_matches_only_exact_inner_journal_argv(launcher):
    import shlex
    from coding_review_agent_loop.protocol_common import (
        TestObservationCitation,
    )
    from coding_review_agent_loop.protocol_risk import (
        _citation_matches_observation,
    )
    inner = "python -m pytest 'tests/test_a.py::test_x[value with spaces]'"
    command = f"{launcher} run-tests --timeout-seconds 180 --memory-dir /private/memory -- {inner}"
    observation = {"receipt_id": "r", "command": shlex.split(inner)}
    assert _citation_matches_observation(TestObservationCitation(command, "r", "current-result"), observation)
    for citation in [
        TestObservationCitation(command + " -q", "r", "current-result"),
        TestObservationCitation(command, "unknown", "current-result"),
        TestObservationCitation(command, "r", "base-reproduction"),
        TestObservationCitation(command.replace("--timeout-seconds 180", "--unknown 180"), "r", "current-result"),
    ]:
        assert not _citation_matches_observation(citation, observation)


# --- #2009: staging_feasibility normalization and actionable enum feedback ---

from coding_review_agent_loop.protocol_common import normalize_staging_feasibility  # noqa: E402
from coding_review_agent_loop.errors import prior_item_disposition_guidance  # noqa: E402


@pytest.mark.parametrize(
    ("raw", "canonical"),
    [
        ("separable", "safe"),
        (" Separable ", "safe"),
        ("STAGEABLE", "safe"),
        ("stagable", "safe"),
        ("safe_to_stage", "safe"),
        ("Safe To Stage", "safe"),
        ("can-stage", "safe"),
        ("Safe", "safe"),
        ("safe", "safe"),
        (" Inseparable", "inseparable"),
        ("inseparable", "inseparable"),
    ],
)
def test_2009_normalize_staging_feasibility_maps_audited_aliases(raw, canonical):
    assert normalize_staging_feasibility(raw) == (canonical, True)


@pytest.mark.parametrize("raw", ["maybe", "not-separable", "unsafe", "", None, 3])
def test_2009_normalize_staging_feasibility_leaves_unknown_values_unmatched(raw):
    assert normalize_staging_feasibility(raw) == (raw, False)


def test_2009_staged_separable_plan_state_validates_as_safe_with_one_warning(caplog):
    payload = _execution_plan_payload(strategy="staged")
    payload["execution_recommendation"]["staging_feasibility"] = "separable"
    text = _execution_plan_text(payload)
    with caplog.at_level("WARNING", logger="coding_review_agent_loop.protocol"):
        parsed = validate_structured_plan_state(text, require_execution_strategy_contract=1)
    recommendation = parsed.execution_recommendation
    assert recommendation.strategy == "staged"
    assert recommendation.staging_feasibility == "safe"
    assert recommendation.to_payload()["staging_feasibility"] == "safe"
    messages = [r.getMessage() for r in caplog.records if "normalized staging_feasibility" in r.getMessage()]
    assert messages == [
        "plan_state.execution_recommendation: normalized staging_feasibility "
        "`separable` to `safe` before validation"
    ]
    # The response text itself is never rewritten.
    assert '"staging_feasibility": "separable"' in text


def test_2009_canonical_staging_feasibility_emits_no_normalization_warning(caplog):
    with caplog.at_level("WARNING", logger="coding_review_agent_loop.protocol"):
        validate_structured_plan_state(
            _execution_plan_text(_execution_plan_payload(strategy="staged")),
            require_execution_strategy_contract=1,
        )
    assert not [r for r in caplog.records if "normalized staging_feasibility" in r.getMessage()]


@pytest.mark.parametrize("raw", ["maybe", "not-separable"])
def test_2009_unknown_staging_feasibility_is_rejected_with_allowed_values(raw):
    payload = _execution_plan_payload()
    payload["execution_recommendation"]["staging_feasibility"] = raw
    with pytest.raises(AgentLoopError) as error:
        validate_structured_plan_state(
            _execution_plan_text(payload), require_execution_strategy_contract=1
        )
    message = str(error.value)
    assert "staging_feasibility must be exactly `safe` (the work can be staged" in message
    assert "`inseparable` (it cannot be staged)" in message
    assert f"got `{raw}`" in message
    assert "A staged recommendation requires `safe`." in message


def test_2009_unknown_strategy_message_names_allowed_values_and_received_value():
    payload = _execution_plan_payload()
    payload["execution_recommendation"]["strategy"] = "phased"
    with pytest.raises(AgentLoopError) as error:
        validate_structured_plan_state(
            _execution_plan_text(payload), require_execution_strategy_contract=1
        )
    message = str(error.value)
    assert "strategy must be exactly `one-shot`" in message
    assert "`staged`" in message
    assert "got `phased`" in message


def test_2009_rejected_value_echo_is_single_line_and_capped():
    payload = _execution_plan_payload()
    payload["execution_recommendation"]["staging_feasibility"] = "x`y\n" + "z" * 200
    with pytest.raises(AgentLoopError) as error:
        validate_structured_plan_state(
            _execution_plan_text(payload), require_execution_strategy_contract=1
        )
    got = str(error.value).split("got `", 1)[1].split("`", 1)[0]
    assert "\n" not in got and len(got) <= 40


def test_2009_prior_item_guidance_names_carried_ids_and_same_round_rule():
    text = prior_item_disposition_guidance(("item-1", "item-2"), ("item-8",))
    assert "take no disposition" in text
    assert "Remove ID(s) item-1, item-2 from prior_plan_item_dispositions." in text
    assert "Only these carried prior IDs may take a disposition: item-8." in text
    empty = prior_item_disposition_guidance(("item-1",), (), "prior_item_dispositions")
    assert "No prior items are carried, so prior_item_dispositions must be empty." in empty


# --- #2026: tool-owned ack record from the coder, coder-only field from a reviewer ---

_ACK = HUMAN_REQUIREMENTS_ACK_ITEM_ID
_ACK_REAL_ITEMS = tuple(
    UnresolvedReviewItem(item_id=item_id, reviewer="Codex", source_round=1, text="Fix it.", status="blocking")
    for item_id in ("item-1", "item-2", "item-3")
)


def _ack_followup(**overrides):
    return _coder_followup(**overrides)


@pytest.mark.parametrize(
    "overrides,buckets",
    [
        ({"addressed_items": ["item-1", _ACK]}, ("addressed_items",)),
        ({"remaining_items": ["item-2", _ACK]}, ("remaining_items",)),
        ({"disputed_items": ["item-3", _ACK]}, ("disputed_items",)),
        ({"addressed_items": ["item-1", _ACK, _ACK]}, ("addressed_items",)),
        (
            {"addressed_items": ["item-1", _ACK], "remaining_items": ["item-2", _ACK]},
            ("addressed_items", "remaining_items"),
        ),
        ({"addressed_items": ["item-1", f"  {_ACK} "]}, ("addressed_items",)),
        (
            {"addressed_items": ["item-1", _ACK], "addressed_item_notes": {_ACK: ""}},
            ("addressed_items",),
        ),
        (
            {"remaining_items": ["item-2", _ACK], "remaining_item_notes": {f" {_ACK}": 7}},
            ("remaining_items",),
        ),
        (
            {"disputed_items": ["item-3", _ACK], "dispute_evidence": {"item-3": "evidence", _ACK: ""}},
            ("disputed_items",),
        ),
    ],
    ids=[
        "addressed", "remaining", "disputed-no-evidence", "repeated", "across-buckets",
        "padded", "empty-note", "non-string-note", "empty-evidence",
    ],
)
def test_coder_ack_item_placement_is_stripped_and_accepted(overrides, buckets, caplog):
    text = _ack_followup(**overrides)
    caplog.set_level("WARNING")
    for parsed in (
        validate_structured_coder_followup(text),
        _validate_coder_followup_response(
            text, unresolved_items=_ACK_REAL_ITEMS, human_requirements=(),
            architecture_status_mode="legacy",
        ),
    ):
        assert parsed.dropped_ack_item_buckets == buckets
        assert parsed.ack_item_addressed is ("addressed_items" in buckets)
        for ids in (parsed.addressed_items, parsed.remaining_items, parsed.disputed_items):
            assert _ACK not in ids
        for mapping in (parsed.addressed_item_notes, parsed.remaining_item_notes, parsed.dispute_evidence):
            assert _ACK not in mapping
        assert parsed.addressed_items == ("item-1",)
        assert parsed.remaining_items == ("item-2",)
        assert parsed.disputed_items == ("item-3",)
    assert not [r for r in caplog.records if "acknowledgement record" in r.getMessage()]


def test_coder_ack_parent_sub_item_is_skipped_without_shifting_indices():
    parsed = validate_structured_coder_followup(
        _ack_followup(
            remaining_items=["item-2", _ACK],
            addressed_sub_items=[f"{_ACK}.s1", "item-9.s1", "item-2.s1"],
        ),
        expected_sub_item_ids={"item-2": ("item-2.s1",)},
    )
    assert parsed.addressed_sub_items == ("item-2.s1",)
    assert [r.element_path for r in parsed.sub_item_claim_degradations] == [
        "coder_followup.addressed_sub_items[1]"
    ]


def test_coder_without_ack_item_records_no_bucket():
    parsed = validate_structured_coder_followup(_ack_followup())
    assert parsed.dropped_ack_item_buckets == () and not parsed.ack_item_addressed


@pytest.mark.parametrize(
    "overrides,match",
    [
        ({"addressed_items": [_ACK]}, "item-1"),
        ({"addressed_items": ["item-1", "item-1", _ACK], "remaining_items": ["item-1"]}, "more than once: item-1"),
        ({"disputed_items": ["item-3", _ACK], "dispute_evidence": {}}, "Missing evidence for: item-3"),
        ({"addressed_items": ["item-1", _ACK], "addressed_item_notes": ["not", "a", "dict"]}, "addressed_item_notes"),
        ({"addressed_items": ["item-1", _ACK], "addressed_item_notes": {"item-1": ""}}, "addressed_item_notes"),
    ],
    ids=[
        "missing-required", "duplicate-across-buckets", "real-dispute-no-evidence",
        "note-map-not-dict", "real-empty-note",
    ],
)
def test_coder_other_validation_stays_fatal_alongside_ack_item(overrides, match):
    with pytest.raises(AgentLoopError, match=match):
        _validate_coder_followup_response(
            _ack_followup(**overrides), unresolved_items=_ACK_REAL_ITEMS, human_requirements=(),
            architecture_status_mode="legacy",
        )


@pytest.mark.parametrize(
    "extra_id",
    ["item-999", "item-merge-conflict", _ACK + "s"],
    ids=["unknown", "merge-conflict-not-stripped", "near-miss"],
)
def test_coder_unknown_ids_beside_ack_item_are_dropped_not_stripped(extra_id):
    # #2114: a well-formed unknown ID is dropped and recorded, never treated
    # as the tool-owned acknowledgement record.
    parsed = _validate_coder_followup_response(
        _ack_followup(addressed_items=["item-1", _ACK, extra_id]),
        unresolved_items=_ACK_REAL_ITEMS, human_requirements=(),
        architecture_status_mode="legacy",
    )
    assert parsed.dropped_unknown_items == (extra_id,)
    assert extra_id not in parsed.addressed_items


def _review_with(**extra):
    payload = {
        "schema_version": 1,
        "kind": "pr_review",
        "state": "blocking",
        "summary": "Found a defect.",
        "blocking_items": ["Close the pool."],
        "same_pr_followups": [],
        "future_followups": ["Later."],
        "prior_item_dispositions": [{"item_id": "item-1", "disposition": "resolved"}],
    }
    payload.update(extra)
    return json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- OpenAI Codex"


@pytest.mark.parametrize(
    "value",
    [
        [{"requirement_id": "hr-" + "a" * 64, "disposition": "addressed", "evidence": "x"}],
        "not-an-array",
        [{"nonsense": True}],
    ],
    ids=["well-formed", "string", "malformed-row"],
)
def test_pr_review_drops_coder_only_dispositions_field(value, caplog):
    caplog.set_level("WARNING")
    baseline = parse_structured_pr_review(_review_with(), reviewer="Codex")
    assert not caplog.records and baseline.dropped_human_requirement_dispositions is False
    parsed = parse_structured_pr_review(
        _review_with(human_requirement_dispositions=value), reviewer="Codex"
    )
    assert parsed.dropped_human_requirement_dispositions is True
    assert dataclasses.replace(parsed, dropped_human_requirement_dispositions=False) == baseline
    assert parsed.blocking_items == baseline.blocking_items
    assert parsed.dispositions == baseline.dispositions
    drops = [r.getMessage() for r in caplog.records]
    assert drops == [
        "pr_review: dropped coder-only field `human_requirement_dispositions` before validation"
    ]


# ---------------------------------------------------------------------------
# #2128: rejected-enum and entry-shape messages name the index and allowed values
# ---------------------------------------------------------------------------


def _msg2128_risk_row(**extra) -> dict:
    row = {
        "row_id": "row-1", "label": "Label", "entry_path_or_mode": "mode",
        "initial_state": "start", "event": "event", "expected_outcome": "outcome",
        "forbidden_side_effects": ["none"], "proposed_test_level": "unit",
        "proposed_test_location": "tests/test_x.py", "related_scope_item_ids": [],
        "applicability": "required", "execution_owner": "one-shot",
    }
    row.update(extra)
    return row


def test_risk_matrix_row_applicability_message_names_index_and_allowed_values():
    """`messages-allowed-values`: parse_risk_test_matrix row applicability."""
    from coding_review_agent_loop.protocol_risk import parse_risk_test_matrix

    matrix = {
        "applicability": "applicable",
        "rows": [_msg2128_risk_row(), _msg2128_risk_row(row_id="row-2", applicability="mandatory")],
        "important_exclusions": [],
    }
    with pytest.raises(AgentLoopError) as caught:
        parse_risk_test_matrix(matrix)
    assert type(caught.value) is AgentLoopError
    message = str(caught.value)
    assert "rows[1].applicability is invalid" in message
    assert "`mandatory`" in message
    assert "allowed values: applicable, not-applicable, required" in message


def test_risk_matrix_change_operation_message_names_index_and_allowed_values():
    """`messages-allowed-values`: matrix change operation."""
    from coding_review_agent_loop.protocol_risk import parse_risk_test_matrix_changes

    changes = [
        {"operation": "add", "row_ids": ["row-1"], "rationale": "New row."},
        {"operation": "insert", "row_ids": ["row-2"], "rationale": "New row."},
    ]
    with pytest.raises(AgentLoopError) as caught:
        parse_risk_test_matrix_changes(changes)
    assert type(caught.value) is AgentLoopError
    message = str(caught.value)
    assert "risk_test_matrix_changes[1].operation is invalid" in message
    assert "`insert`" in message
    assert "allowed values: add, change, merge, retire, split" in message


def test_semantic_row_applicability_message_names_allowed_values():
    """`messages-allowed-values`: semantic-op complete row."""
    from coding_review_agent_loop.protocol_risk import parse_risk_test_matrix_row

    with pytest.raises(AgentLoopError) as caught:
        parse_risk_test_matrix_row(_msg2128_risk_row(applicability="mandatory"), context="ops[3].row")
    assert type(caught.value) is AgentLoopError
    message = str(caught.value)
    assert "ops[3].row.applicability is invalid" in message
    assert "allowed values: applicable, not-applicable, required" in message


def _msg2128_association(**extra) -> dict:
    entry = {
        "requirement_id": "hr-1", "role": "code", "request": "",
        "answered_item_ids": [], "leftover_instructions": "",
    }
    entry.update(extra)
    return entry


def test_requirement_evidence_role_message_names_index_and_allowed_roles():
    """`messages-allowed-values`: requirement_evidence role."""
    from coding_review_agent_loop.requirement_evidence import parse_associations

    with pytest.raises(AgentLoopError) as caught:
        parse_associations([_msg2128_association(), _msg2128_association(role="bogus")])
    assert type(caught.value) is AgentLoopError
    message = str(caught.value)
    assert "requirement_evidence[1].role" in message
    assert "`bogus`" in message
    assert "allowed values: code, evidence-only, human-only, mixed, superseded" in message


def test_requirement_evidence_keys_message_names_index_and_missing_keys():
    """`messages-allowed-values`: requirement_evidence entry keys."""
    from coding_review_agent_loop.requirement_evidence import parse_associations

    entry = _msg2128_association(extra_key="x")
    del entry["request"]
    with pytest.raises(AgentLoopError) as caught:
        parse_associations([_msg2128_association(), entry])
    assert type(caught.value) is AgentLoopError
    message = str(caught.value)
    assert "requirement_evidence[1]" in message
    assert "missing: request" in message
    assert "unexpected: `extra_key`" in message


def test_requirement_evidence_non_object_entry_message_says_so():
    """`messages-allowed-values`: a non-object requirement_evidence entry."""
    from coding_review_agent_loop.requirement_evidence import parse_associations

    with pytest.raises(AgentLoopError) as caught:
        parse_associations(["not-an-object"])
    message = str(caught.value)
    assert "requirement_evidence[0] must be an object (got str)" in message
    assert "requirement_id, role, request, answered_item_ids, leftover_instructions" in message


def test_risk_matrix_evidence_status_message_names_index_and_allowed_values():
    """`messages-allowed-values`: evidence row status (#2128 review item-1)."""
    from coding_review_agent_loop.protocol_risk import parse_risk_test_matrix_evidence

    row = {
        "row_id": "row-1", "status": "bogus-status", "test_identifiers": [], "test_locations": [],
        "workflow_path_claim": "", "outcome_assertions": [], "forbidden_effect_assertions": [],
        "evidence_citations": [],
    }
    with pytest.raises(AgentLoopError) as caught:
        parse_risk_test_matrix_evidence({"matrix_identity": "a" * 64, "rows": [row]})
    assert type(caught.value) is AgentLoopError
    message = str(caught.value)
    assert "rows[0].status is invalid" in message
    assert "`bogus-status`" in message
    assert (
        "allowed values: blocked, failed, incomplete, missing, not-run, "
        "stale/unverified, timed-out, verified" in message
    )


# --- Plan review implementation notes (#2145) --------------------------------


def _notes_plan_review(**fields):
    from coding_review_agent_loop.protocol import parse_structured_plan_review

    payload = {
        "schema_version": 1,
        "kind": "plan_review",
        "state": "approved",
        "summary": "Plan looks sound.",
        "blocking_plan_issues": [],
        "same_plan_followups": [],
        "future_followups": [],
        "prior_plan_item_dispositions": [],
    }
    payload.update(fields)
    text = json.dumps(payload) + f"\n<!-- AGENT_PLAN_STATE: {payload['state']} -->\n-- OpenAI Codex"
    return parse_structured_plan_review(text, reviewer="Codex")


def test_plan_review_without_implementation_notes_parses_with_none():
    parsed = _notes_plan_review()
    assert parsed.implementation_notes == ()
    assert parsed.implementation_note_degradations == ()


def test_approved_plan_review_with_notes_stays_approved_and_off_the_item_lists():
    parsed = _notes_plan_review(implementation_notes=[
        "Also update the pinned inventory in tests/test_help_registry.py.",
        {"title": "Refresh the snapshot", "location": "tests/fixtures/snapshot.json"},
    ])
    assert parsed.state == "approved"
    assert [note.text for note in parsed.implementation_notes] == [
        "Also update the pinned inventory in tests/test_help_registry.py.",
        "Refresh the snapshot Location: tests/fixtures/snapshot.json",
    ]
    assert all(note.reviewer == "Codex" for note in parsed.implementation_notes)
    assert parsed.items.blocking == parsed.items.same_plan == parsed.items.future == ()
    assert parsed.dispositions == ()


def test_blocking_plan_review_keeps_notes_beside_a_same_plan_followup():
    parsed = _notes_plan_review(
        state="blocking",
        same_plan_followups=["A per-model cap of 3 cannot admit one model in all four roles."],
        implementation_notes=["Add the entry to the pinned model set.", "Refresh SIBLINGS."],
    )
    assert [item.text for item in parsed.items.same_plan] == [
        "A per-model cap of 3 cannot admit one model in all four roles."
    ]
    assert len(parsed.implementation_notes) == 2


@pytest.mark.parametrize("value", [None, "Refresh the golden file."])
def test_implementation_notes_lossless_shapes_normalize(value):
    parsed = _notes_plan_review(implementation_notes=value)
    assert [note.text for note in parsed.implementation_notes] == (
        [] if value is None else ["Refresh the golden file."]
    )


def test_a_note_duplicating_a_same_plan_item_is_dropped_with_a_degradation():
    parsed = _notes_plan_review(
        state="blocking",
        same_plan_followups=["Update the fixture inventory."],
        implementation_notes=["update the fixture inventory", "Refresh the snapshot."],
    )
    assert [note.text for note in parsed.implementation_notes] == ["Refresh the snapshot."]
    assert [record.rule for record in parsed.implementation_note_degradations] == [
        "note-duplicates-a-blocking-finding"
    ]


def test_over_limit_notes_degrade_deterministically_without_rejection():
    """Matrix row `oversized-notes`."""
    from coding_review_agent_loop.protocol import (
        IMPLEMENTATION_NOTE_TRUNCATION_SUFFIX,
        MAX_IMPLEMENTATION_NOTE_CHARS,
        MAX_IMPLEMENTATION_NOTES_PER_REVIEW,
    )

    notes = ["L" * (MAX_IMPLEMENTATION_NOTE_CHARS + 50)] + [f"Note {n}." for n in range(12)]
    first = _notes_plan_review(implementation_notes=notes)
    second = _notes_plan_review(implementation_notes=notes)

    assert first.state == "approved"
    assert first.implementation_notes == second.implementation_notes
    assert len(first.implementation_notes) == MAX_IMPLEMENTATION_NOTES_PER_REVIEW
    assert first.implementation_notes[0].text == (
        "L" * MAX_IMPLEMENTATION_NOTE_CHARS + IMPLEMENTATION_NOTE_TRUNCATION_SUFFIX
    )
    rules = [record.rule for record in first.implementation_note_degradations]
    assert rules.count("note-longer-than-1000-characters") == 1
    assert rules.count("more-than-ten-notes") == 3
    assert all(
        record.outcome in {"note-truncated", "note-dropped"}
        for record in first.implementation_note_degradations
    )


# --- plan-added criterion provenance mark (#2177) ----------------------------


def test_plan_added_prefixed_scope_items_validate_and_round_trip_verbatim_2177():
    """A `Plan-added:` mark is plain text: the existing parser keeps it verbatim."""
    from coding_review_agent_loop.prompt_support import PLAN_ADDED_CRITERION_PREFIX

    requirement = f"{PLAN_ADDED_CRITERION_PREFIX} Reject a revision ID longer than the column today."
    criterion = f"{PLAN_ADDED_CRITERION_PREFIX} The existing 40-character revision is rejected."
    recommendation = _staged_recommendation_1333()
    recommendation["scope_items"][1]["requirement"] = requirement
    recommendation["scope_items"][1]["acceptance_criteria"] = ["Done.", criterion]
    recommendation["child_stages"][1]["acceptance_criteria"] = [criterion]
    payload = json.loads(_plan_state_text_1333().partition("\n")[0])
    payload["execution_recommendation"] = recommendation
    parsed = _validate_plan_state_1333(_plan_text_1333(payload))
    round_tripped = parsed.execution_recommendation.to_payload()
    assert round_tripped["scope_items"][1]["requirement"] == requirement
    assert round_tripped["scope_items"][1]["acceptance_criteria"] == ["Done.", criterion]
    assert round_tripped["scope_items"][0]["requirement"] == "First."
    assert round_tripped["child_stages"][1]["acceptance_criteria"] == [criterion]


# --- #2156: dispositions-only hold patches ---------------------------------

from coding_review_agent_loop.protocol_risk import (  # noqa: E402
    RISK_MATRIX_MAX_CHANGES as _MAX_CHANGES_2156,
)
from coding_review_agent_loop.protocol import (  # noqa: E402
    parse_plan_revision_patch as _parse_patch_2156,
    validate_structured_plan_revision_patch as _validate_patch_2156,
)


def _hold_2156(**overrides):
    payload = {
        "schema_version": 1, "kind": "plan_revision_patch",
        "semantic_patch_contract_version": 1, "state": "blocking",
        "summary": "Hold: the blocking item is disputed.",
        "prior_plan_item_dispositions": [
            {"item_id": "item-1", "disposition": "blocking", "note": "Out of scope."}
        ],
        "base_round_number": 2, "base_state_identity": "a" * 64,
        "operations": [],
    }
    payload.update(overrides)
    return payload


def test_2156_a_zero_operation_hold_patch_parses():
    """`hold-parse`: empty operations with a disposition for the carried item."""
    patch = _parse_patch_2156(
        _hold_2156(), carried_item_ids=(frozenset({"item-1"}), frozenset())
    )
    assert patch.operations == ()
    assert [d.item_id for d in patch.prior_plan_item_dispositions] == ["item-1"]
    assert patch.to_payload()["operations"] == []
    text = json.dumps(_hold_2156()) + "\n<!-- AGENT_PLAN_STATE: blocking -->\n-- Anthropic Claude"
    assert _validate_patch_2156(text).operations == ()


@pytest.mark.parametrize(
    "operations,message",
    [
        ({"op": "replace"}, "operations must be a JSON array"),
        (None, "operations must be a JSON array"),
        ("[]", "operations must be a JSON array"),
        (
            [{"op": "replace", "field": "summary", "value": "x"}] * (_MAX_CHANGES_2156 * 2 + 1),
            "exceeds the bounded operation limit",
        ),
    ],
)
def test_2156_non_list_and_over_limit_operations_are_still_rejected(operations, message):
    with pytest.raises(AgentLoopError, match=message):
        _parse_patch_2156(_hold_2156(operations=operations))


def test_2156_a_hold_keeps_every_other_strict_check():
    """Other exact-key and identity checks are unchanged for a hold."""
    with pytest.raises(AgentLoopError):
        _parse_patch_2156(_hold_2156(base_state_identity="A" * 64))
    with pytest.raises(AgentLoopError):
        _parse_patch_2156(_hold_2156(extra_key=True))
    with pytest.raises(AgentLoopError):
        _parse_patch_2156(_hold_2156(summary=""))


# --- #2208: future follow-up filing claims (`trigger` and `impact`) ----------

from coding_review_agent_loop.protocol import (  # noqa: E402
    _flatten_plan_review_finding,
    _parse_pr_finding_entry,
    parse_structured_plan_review,
)
from agent_loop_helpers import structured_plan_review, structured_pr_review  # noqa: E402

_FILING_TEXT = "A later concern."
_FILING_TRIGGER = "An upload that returns HTTP 503 on every attempt."
_FILING_IMPACT = "The run retries forever."
_FILING_REJECTED_VALUES = ("", 5, {"nested": "x"}, "x" * 2001)


def _pr_future(entry):
    parsed = parse_structured_pr_review(
        structured_pr_review(future_followups=[entry]), reviewer="OpenAI Codex",
        architecture_status_mode="legacy",
    )
    assert parsed is not None
    (future,) = parsed.followups.future
    return future, parsed


def _plan_future(entry):
    parsed = parse_structured_plan_review(
        structured_plan_review(future_followups=[entry]), reviewer="OpenAI Codex",
        architecture_status_mode="legacy",
    )
    assert parsed is not None
    (future,) = parsed.items.future
    return future, parsed


def _filing_rules(records):
    return sorted((record.element_path.rsplit(".", 1)[-1], record.rule) for record in records)


def test_pr_future_followup_records_both_filing_claims_with_unchanged_text_2208():
    future, parsed = _pr_future(
        {"text": _FILING_TEXT, "trigger": _FILING_TRIGGER, "impact": _FILING_IMPACT}
    )
    assert future.filing_fields == ("impact", "trigger")
    # Byte-identical to the pre-change fold of unknown keys.
    assert future.text == f"{_FILING_TEXT} trigger: {_FILING_TRIGGER} impact: {_FILING_IMPACT}"
    assert parsed.sub_item_degradations == ()


def test_pr_blocking_item_trigger_is_unchanged_and_never_a_filing_claim_2208():
    parsed = parse_structured_pr_review(
        structured_pr_review(
            state="blocking",
            blocking_items=[{"text": "Fix it.", "trigger": _FILING_TRIGGER, "impact": _FILING_IMPACT}],
        ),
        reviewer="OpenAI Codex", architecture_status_mode="legacy",
    )
    (item,) = parsed.blocking_items
    assert item.text == f"Fix it. trigger: {_FILING_TRIGGER} impact: {_FILING_IMPACT}"
    assert item.filing_fields == ()
    assert parsed.sub_item_degradations == ()


def test_plan_future_followup_records_filing_claims_and_keeps_labelled_impact_2208():
    entry = {"text": _FILING_TEXT, "trigger": _FILING_TRIGGER, "impact": _FILING_IMPACT}
    future, _parsed = _plan_future(entry)
    assert future.filing_fields == ("impact", "trigger")
    assert future.text == _flatten_plan_review_finding(entry, item_context="x")
    assert future.text == f"{_FILING_TEXT} Impact: {_FILING_IMPACT} trigger: {_FILING_TRIGGER}"


@pytest.mark.parametrize("key", ["trigger", "impact"])
@pytest.mark.parametrize("value", _FILING_REJECTED_VALUES, ids=["blank", "number", "object", "overlong"])
def test_pr_future_followup_drops_a_rejected_filing_claim_2208(key, value):
    """Matrix row `malformed-field-degrades` (PR parse)."""
    other = "impact" if key == "trigger" else "trigger"
    entry = {"text": _FILING_TEXT, key: value, other: "Present."}
    future, parsed = _pr_future(entry)
    assert future.filing_fields == (other,)
    assert future.text == f"{_FILING_TEXT} {other}: Present."
    assert _filing_rules(parsed.sub_item_degradations) == sorted(
        [(key, "filing-claim-unparseable"), (key, "filing-claim-ineligible")]
    )
    assert all(r.outcome in {"claim-dropped", "claim-not-counted"} for r in parsed.sub_item_degradations)


_PLAN_REJECTED_CASES = [
    *(("trigger", value) for value in _FILING_REJECTED_VALUES),
    # A long plan `impact` is accepted by today's parser (see the kept-text test).
    *(("impact", value) for value in _FILING_REJECTED_VALUES[:3]),
    ("impact", ["first part", "second part"]),
]


@pytest.mark.parametrize(("key", "value"), _PLAN_REJECTED_CASES)
def test_plan_future_followup_drops_a_rejected_filing_claim_2208(key, value):
    """Matrix row `malformed-field-degrades` (plan parse)."""
    other = "impact" if key == "trigger" else "trigger"
    entry = {"text": _FILING_TEXT, key: value, other: "Present."}
    with pytest.raises(AgentLoopError):
        _flatten_plan_review_finding(entry, item_context="x")
    future, parsed = _plan_future(entry)
    assert future.filing_fields == (other,)
    assert future.text == _flatten_plan_review_finding(
        {"text": _FILING_TEXT, other: "Present."}, item_context="x"
    )
    assert _filing_rules(parsed.filing_claim_degradations) == sorted(
        [(key, "filing-claim-unparseable"), (key, "filing-claim-ineligible")]
    )


@pytest.mark.parametrize(
    ("flow", "key", "value"),
    [
        ("pr", "trigger", ["first part", "second part"]),
        ("pr", "impact", ["first part", "second part"]),
        ("plan", "trigger", ["first part", "second part"]),
        # Today's plan parser unwraps a one-element `impact` list (#2109).
        ("plan", "impact", ["first part"]),
    ],
)
def test_accepted_but_ineligible_string_list_claim_keeps_legacy_text_2208(flow, key, value):
    """Matrix row `accepted-ineligible-claim-kept`: string-list claims."""
    other = "impact" if key == "trigger" else "trigger"
    entry = {"text": _FILING_TEXT, key: value, other: "Present."}
    if flow == "pr":
        future, parsed = _pr_future(entry)
        records = parsed.sub_item_degradations
        expected = _parse_pr_finding_entry(
            entry, item_context="x", allow_sub_items=False, allow_evidence_row_ids=False
        )[0]
    else:
        future, parsed = _plan_future(entry)
        records = parsed.filing_claim_degradations
        expected = _flatten_plan_review_finding(entry, item_context="x")
    assert future.text == expected
    assert "first part" in future.text
    assert future.filing_fields == (other,)
    assert _filing_rules(records) == [(key, "filing-claim-ineligible")]


def test_accepted_but_ineligible_long_plan_impact_keeps_legacy_text_2208():
    """Matrix row `accepted-ineligible-claim-kept`: a plan impact over 2000 characters."""
    entry = {"text": _FILING_TEXT, "trigger": _FILING_TRIGGER, "impact": "y" * 2500}
    future, parsed = _plan_future(entry)
    assert future.text == _flatten_plan_review_finding(entry, item_context="x")
    assert "y" * 2500 in future.text
    assert future.filing_fields == ("trigger",)
    assert _filing_rules(parsed.filing_claim_degradations) == [("impact", "filing-claim-ineligible")]


def test_entry_still_invalid_without_its_claims_raises_the_original_error_2208():
    entry = {"text": _FILING_TEXT, "trigger": "", "bogus": 5}
    with pytest.raises(AgentLoopError, match=r"unknown field\(s\): bogus, trigger"):
        _pr_future(entry)
    with pytest.raises(AgentLoopError, match="bogus, trigger"):
        _plan_future(entry)


@pytest.mark.parametrize("observed", ["", "   ", "x", 5, {"a": 1}, [], None])
def test_every_built_parse_degradation_decodes_2208(observed):
    """A record built from any observation round-trips through the strict decoder."""
    from coding_review_agent_loop.protocol_common import ParseDegradation, parse_degradation_payload

    for outcome in ("claim-dropped", "claim-not-counted"):
        record = ParseDegradation.build(
            element_path="pr_review.future_followups at index 0.trigger",
            rule="filing-claim-ineligible", observed=observed, outcome=outcome,
        )
        assert parse_degradation_payload(record.to_payload()) == record
