"""Unit tests for the lightweight transient-output classifier."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from coding_review_agent_loop import transient


def test_transient_signals_are_retryable() -> None:
    assert transient.is_transient_agent_output("Error: 429 Too Many Requests")
    assert transient.is_transient_agent_output("the model is overloaded")
    assert transient.is_transient_agent_output("connection timed out")
    assert transient.is_transient_agent_output("503 Service Unavailable")
    assert transient.is_transient_agent_output("resource exhausted")


def test_non_retryable_and_clean_output_are_not_transient() -> None:
    assert not transient.is_transient_agent_output("invalid api key")
    assert not transient.is_transient_agent_output("billing problem on your account")
    assert not transient.is_transient_agent_output("the plan looks good to me")
    assert not transient.is_transient_agent_output("")


def test_non_retryable_overrides_transient_signal() -> None:
    # A non-retryable signal (auth/billing) wins even when a transient term is present.
    assert not transient.is_transient_agent_output("got 429 but the api key is unauthorized")


def test_antigravity_capacity_requires_framed_provider_failure() -> None:
    signatures = ("high traffic", "try again in a minute", "429", "overload", "no capacity")
    for text in (
        "Error: Our servers are experiencing high traffic right now, please try again in a minute.",
        "Fatal: 429 Too Many Requests; temporarily at capacity",
        '{"error": {"code": "RESOURCE_EXHAUSTED", "message": "overload: no capacity"}}',
    ):
        assert transient.classify_antigravity_capacity(
            text, returncode=1, empty_response=False, signatures=signatures
        ).is_capacity
    assert transient.classify_antigravity_capacity(
        "Reading the diff to draft the review...\n"
        "Error: Our servers are experiencing high traffic right now, please try again in a minute.",
        returncode=1,
        empty_response=False,
        signatures=signatures,
    ).is_capacity
    assert not transient.classify_antigravity_capacity(
        "The review quotes: Error: Our servers are experiencing high traffic right now, please try again in a minute.",
        returncode=1,
        empty_response=False,
        signatures=signatures,
    ).is_capacity
    assert not transient.classify_antigravity_capacity(
        "The review quotes the provider failure below:\n"
        "> Error: Our servers are experiencing high traffic right now, please try again in a minute.",
        returncode=1,
        empty_response=False,
        signatures=signatures,
    ).is_capacity
    assert not transient.classify_antigravity_capacity(
        "Error: high traffic but invalid API key", returncode=1, empty_response=False, signatures=signatures
    ).is_capacity
    assert transient.classify_antigravity_capacity(
        "quota exceeded please try again", returncode=1, empty_response=False, signatures=("quota",)
    ).is_capacity


def test_orchestrator_alias_preserves_identity() -> None:
    # orchestrator keeps the old private name as an alias to the moved implementation.
    assert agent_failure._is_transient_agent_output is transient.is_transient_agent_output


def test_backgrounded_completion_phrases_match() -> None:
    assert transient.looks_like_backgrounded_completion(
        "I'll wait for the background test run to finish."
    )
    assert transient.looks_like_backgrounded_completion(
        "Waiting for background tests to complete."
    )
    assert transient.looks_like_backgrounded_completion(
        "Waiting on the background test run and the exit-monitor; I'll continue once results arrive."
    )
    assert transient.looks_like_backgrounded_completion(
        "I started the full suite in the background; will get notified when it finishes."
    )
    assert transient.looks_like_backgrounded_completion(
        "You will be notified once the background build finishes."
    )
    assert transient.looks_like_backgrounded_completion(
        "Let me wait for the tests in the background to complete before finishing this."
    )
    assert transient.looks_like_backgrounded_completion(
        "Running the test suite in the background now."
    )


def test_unrelated_failure_text_does_not_match() -> None:
    assert not transient.looks_like_backgrounded_completion(
        "I do not have enough information to proceed."
    )
    assert not transient.looks_like_backgrounded_completion(
        "Please wait while I review the diff."
    )
    assert not transient.looks_like_backgrounded_completion("The tests passed and the PR is ready.")
    assert not transient.looks_like_backgrounded_completion("")


def test_backgrounded_completion_phrase_matches_regardless_of_embedded_markers() -> None:
    # The phrase heuristic is purely textual (#588): eligibility for a
    # completion-recovery attempt is gated separately, by the caller's own
    # terminal-result validator having already rejected the response -- not
    # by whether some other (possibly invalid-for-that-validator) marker is
    # present. An embedded AGENT_STATE: approved or a quoted AGENT_PLAN_STATE
    # marker must never exempt matching text from this detector.
    assert transient.looks_like_backgrounded_completion(
        "I'll wait for the background test run to finish.\n<!-- AGENT_STATE: approved -->"
    )
    assert transient.looks_like_backgrounded_completion(
        "As discussed in the prior round (<!-- AGENT_PLAN_STATE: blocking -->), "
        "I'll wait for the background build to finish before continuing."
    )


# --- #1236: provider-frame quota exhaustion --------------------------------

import subprocess

import pytest

from coding_review_agent_loop import agent_failure, reset_parsing
from coding_review_agent_loop.config import DEFAULT_ANTIGRAVITY_QUOTA_SIGNATURES as _SIGS

_LIVE = (
    "error: RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota).\n"
    'AGY_ERROR: {"status":"RESOURCE_EXHAUSTED","error_code":429,"retryable":true}'
)


def _classify(text: str, returncode: int = 1):
    capacity = transient.classify_antigravity_capacity(
        text, returncode=returncode, empty_response=False, signatures=_SIGS
    )
    return capacity, transient.classify_antigravity_quota_exhaustion(capacity)


def test_live_agy_sample_is_cooldown_exhaustion() -> None:
    capacity, quota = _classify(_LIVE)
    assert capacity.is_capacity and "AGY_ERROR" in capacity.frame
    assert quota is not None and quota.reset_source == "cooldown" and quota.reset_seconds is None


@pytest.mark.parametrize(
    "text",
    [
        "Review quota accounting try again in 4h\nError: high traffic",
        'quoted "quota ... try again in 4h"\nother\nstuff\nmore\nError: high traffic',
        "Error: capacity exhausted; high traffic",
        "Error: quota exceeded, try again in 2m",
        "Error: 429 too many requests",
        "429",
        "Error: high traffic, try again in a minute",
    ],
)
def test_non_exhaustion_frames_mark_nothing(text: str) -> None:
    _capacity, quota = _classify(text)
    assert quota is None


def test_auth_failure_stays_non_retryable() -> None:
    capacity, quota = _classify("Error: unauthorized, quota check failed")
    assert not capacity.is_capacity and quota is None


def test_indented_multiline_frame_parses_reset_and_blank_line_ends_frame() -> None:
    text = "Error: quota exceeded\n    a\n    b\n    try again in 4h"
    capacity, quota = _classify(text)
    assert capacity.is_capacity and quota.reset_seconds == 14400 and quota.reset_source == "parsed"
    _c, quota = _classify("Error: quota exceeded\n\nunrelated try again in 4h")
    assert quota is not None and quota.reset_seconds is None


def test_pretty_json_frame_uses_quoted_retry_delay() -> None:
    text = (
        '{\n  "error": {\n    "code": 429,\n    "status": "RESOURCE_EXHAUSTED",\n'
        '    "details": [{\n      "retryDelay": "14400s"\n    }]\n  }\n}'
    )
    capacity, quota = _classify(text)
    assert capacity.is_capacity and quota.reset_seconds == 14400 and quota.reset_source == "parsed"


def test_head_only_frame_in_long_output_is_ignored() -> None:
    head = "Error: quota exceeded, try again in 4h\n"
    text = head + ("filler line of transcript text\n" * 200) + "final answer incomplete"
    capacity, quota = _classify(text)
    assert not capacity.is_capacity and quota is None


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        ('"retryDelay": "14400s"', 14400),
        ('"retryDelay": "14400.5s"', 14400),
        ("retryDelay: '7200s'", 7200),
        ('{\n  "details": {\n    "retryDelay": "3600s"\n  }\n}', 3600),
        ("a\n  b\n  try again in 4h", 14400),
        ("Error: quota exceeded", None),
    ],
)
def test_antigravity_frame_reset_seconds(frame: str, expected) -> None:
    got = transient._antigravity_frame_reset_seconds(frame)
    assert got == expected


def test_previously_qualifying_capacity_inputs_still_qualify() -> None:
    for text in (
        "Error: failed\nquota exceeded",
        "quota exceeded please try again",
        '{"error": {"code": 429, "message": "quota"}}',
        "reviewing\nError: high traffic",
    ):
        assert _classify(text)[0].is_capacity, text


def test_reset_parsing_reexports_are_identical() -> None:
    for name in (
        "_parse_rate_limit_reset_seconds", "_parse_absolute_reset_seconds",
        "_RETRY_AFTER_SECONDS_RE", "_TRY_AGAIN_IN_RE", "_RESET_IN_RE",
        "_ABSOLUTE_RESET_TIME_RE", "_ISO_TIMESTAMP_RE",
    ):
        assert getattr(agent_failure, name) is getattr(reset_parsing, name)
    root = str(Path(__file__).parent.parent / "src")
    for order in (
        "import coding_review_agent_loop.transient, coding_review_agent_loop.agent_failure",
        "import coding_review_agent_loop.agent_failure, coding_review_agent_loop.transient",
    ):
        proc = subprocess.run(
            [sys.executable, "-c", order], env={"PYTHONPATH": root}, capture_output=True, text=True
        )
        assert proc.returncode == 0, proc.stderr


def test_sparse_newline_head_header_has_no_frame() -> None:
    text = "Error: quota exceeded, try again in 4h\n" + "x" * 3000
    capacity, quota = _classify(text)
    assert capacity.is_capacity and capacity.frame == ""
    assert quota is None


# ---------------------------------------------------------------------------
# Codex provider error channel (#1269)
# ---------------------------------------------------------------------------

import json as _json


def _ev(**kw) -> str:
    return _json.dumps(kw)


_CAP = "Selected model is at capacity. Please try a different model."
_TOOL = _ev(
    type="item.completed",
    item={"type": "command_execution", "aggregated_output": "loadHistoryList(owner = auth.captureOwner()) billing"},
)


def _stream(*lines: str) -> str:
    return "\n".join(lines)


def test_at_capacity_is_transient_text() -> None:
    assert transient.TRANSIENT_AGENT_OUTPUT_RE.search(_CAP)


def test_issue_capacity_pair_is_transient_despite_tool_output() -> None:
    raw = _stream(
        _ev(type="thread.started", thread_id="t"),
        _TOOL,
        _ev(type="error", message=_CAP),
        _ev(type="turn.failed", error={"message": _CAP}),
    )
    verdict = transient.classify_codex_failure(raw)
    assert verdict is not None
    assert verdict.category == "transient" and verdict.source == "structured"
    assert "auth" not in verdict.text and "billing" not in verdict.text


@pytest.mark.parametrize("message", ["401 Unauthorized", "invalid api key"])
def test_structured_auth_is_non_retryable(message) -> None:
    verdict = transient.classify_codex_failure(_ev(type="error", message=message))
    assert verdict.category == "non-retryable" and not verdict.billing


def test_structured_auth_beats_stderr_capacity() -> None:
    raw = _stream(_ev(type="error", message="401 Unauthorized"), "warning: model at capacity, retrying")
    assert transient.classify_codex_failure(raw).category == "non-retryable"


def test_structured_429_beats_stderr_billing() -> None:
    raw = _stream(
        _ev(type="error", message="429 Too Many Requests: rate limit reached"),
        "billing notice",
    )
    verdict = transient.classify_codex_failure(raw)
    assert verdict.category == "transient" and verdict.source == "structured"


def test_insufficient_quota_is_billing_non_retryable() -> None:
    raw = _ev(
        type="turn.failed",
        error={"message": "429 insufficient_quota: You exceeded your current quota, please check your plan."},
    )
    verdict = transient.classify_codex_failure(raw)
    assert (verdict.category, verdict.billing) == ("non-retryable", True)


def test_code_only_and_numeric_status() -> None:
    q = transient.classify_codex_failure(
        _ev(type="turn.failed", error={"code": "insufficient_quota", "message": "429 quota exceeded"})
    )
    assert (q.category, q.billing) == ("non-retryable", True)
    cap = transient.classify_codex_failure(
        _ev(type="turn.failed", error={"code": "model_capacity_exhausted", "message": "request failed"})
    )
    assert cap.category == "transient"
    for status in (503, "503"):
        v = transient.classify_codex_failure(
            _ev(type="turn.failed", error={"message": "request failed", "status": status})
        )
        assert v.category == "transient"
    v = transient.classify_codex_failure(_ev(type="turn.failed", error={"message": "request failed", "status": 401}))
    assert v.category == "non-retryable"
    v = transient.classify_codex_failure(
        _ev(type="turn.failed", error={"status": 429, "code": "insufficient_quota"})
    )
    assert (v.category, v.billing) == ("non-retryable", True)


def test_stderr_only_error_uses_legacy_order_and_ignores_items() -> None:
    raw = _stream(
        _ev(type="item.completed", item={"text": "capacity prose"}),
        "ERROR: 401 Unauthorized",
    )
    verdict = transient.classify_codex_failure(raw)
    assert verdict.source == "stderr" and verdict.text == "ERROR: 401 Unauthorized"
    assert verdict.category == "non-retryable"


_TRUNC = '{"type":"item.completed","item":{"aggregated_output":"auth.captureOwner() invalid api key timeout'


def test_truncated_item_event_is_dropped() -> None:
    verdict = transient.classify_codex_failure(_stream(_ev(type="thread.started", thread_id="t"), _TRUNC))
    assert (verdict.source, verdict.category) == ("none", "deterministic")


def test_malformed_only_capture_is_event_shaped_but_plain_text_is_not() -> None:
    verdict = transient.classify_codex_failure(_TRUNC)
    assert verdict is not None and verdict.source == "none" and verdict.category == "deterministic"
    assert transient.extract_codex_error_channel("error: unexpected argument --foo") is None


def test_no_error_events_is_deterministic() -> None:
    verdict = transient.classify_codex_failure(_stream(_TOOL, _ev(type="turn.started")))
    assert (verdict.source, verdict.category) == ("none", "deterministic")


def test_oversized_structured_errors_keep_authority() -> None:
    big = _ev(type="turn.failed", error={"message": "x" * 30000, "status": 503})
    v = transient.classify_codex_failure(_stream(big, "ERROR: 401 Unauthorized"))
    assert (v.source, v.category) == ("structured", "transient")
    many = [_ev(type="error", message=f"warning {i}: something odd " + "y" * 900) for i in range(40)]
    many.append(_ev(type="error", message="429 insufficient_quota: check your plan"))
    v = transient.classify_codex_failure(_stream(*many))
    assert (v.category, v.billing) == ("non-retryable", True)


def test_stderr_verdict_text_keeps_decisive_middle() -> None:
    stderr = "timeout " + "n" * 7000 + " 401 Unauthorized " + "n" * 7000 + " timeout"
    v = transient.classify_codex_failure(_stream(_ev(type="thread.started", thread_id="t"), stderr))
    assert (v.source, v.category) == ("stderr", "non-retryable")
    assert "401 Unauthorized" in v.text


# ---------------------------------------------------------------------------
# Authoritative Codex structured error (#1280)
# ---------------------------------------------------------------------------

_MCP_AUTH = "MCP server failed to start: authentication required"


def test_auth_warning_then_capacity_terminal_is_transient() -> None:
    raw = _stream(
        _ev(type="error", message=_MCP_AUTH),
        _ev(type="turn.failed", error={"message": _CAP}),
    )
    verdict = transient.classify_codex_failure(raw)
    assert (verdict.source, verdict.category, verdict.billing) == ("structured", "transient", False)
    assert verdict.text.startswith(f"message: {_CAP}")
    assert _MCP_AUTH in verdict.text.splitlines()[1]


def test_billing_warning_then_503_terminal_is_transient_without_billing() -> None:
    raw = _stream(
        _ev(type="error", message="billing notice: credit balance low"),
        _ev(type="turn.failed", error={"message": "request failed", "status": 503}),
    )
    verdict = transient.classify_codex_failure(raw)
    assert (verdict.category, verdict.billing) == ("transient", False)
    assert verdict.text.startswith("message: request failed")


def test_transient_warnings_then_auth_terminal_is_non_retryable() -> None:
    raw = _stream(
        _ev(type="error", message="Reconnecting... 1/5 (429 rate limit)"),
        _ev(type="error", message="Reconnecting... 2/5 (stream disconnected)"),
        _ev(type="turn.failed", error={"message": "401 Unauthorized"}),
    )
    verdict = transient.classify_codex_failure(raw)
    assert (verdict.category, verdict.billing) == ("non-retryable", False)
    assert verdict.text.startswith("message: 401 Unauthorized")


def test_transient_warnings_then_generic_terminal_is_deterministic() -> None:
    raw = _stream(
        _ev(type="error", message="Reconnecting... 1/5 (429 rate limit)"),
        _ev(type="turn.failed", error={"message": "request failed"}),
    )
    assert transient.classify_codex_failure(raw).category == "deterministic"


def test_last_of_several_turn_failed_decides() -> None:
    raw = _stream(
        _ev(type="turn.failed", error={"message": "401 Unauthorized"}),
        _ev(type="turn.failed", error={"message": _CAP}),
    )
    channel = transient.extract_codex_error_channel(raw)
    assert channel.authoritative_index == 1
    assert transient.classify_codex_failure(raw).category == "transient"
    reverse = _stream(
        _ev(type="turn.failed", error={"message": _CAP}),
        _ev(type="turn.failed", error={"message": "401 Unauthorized"}),
    )
    assert transient.classify_codex_failure(reverse).category == "non-retryable"


def test_deduplicated_terminal_keeps_authority() -> None:
    raw = _stream(
        _ev(type="error", message=_CAP),
        _ev(type="error", message="401 Unauthorized"),
        _ev(type="turn.failed", error={"type": "error", "message": _CAP}),
    )
    channel = transient.extract_codex_error_channel(raw)
    assert len(channel.structured_errors) == 2
    assert channel.authoritative_index == 0
    verdict = transient.classify_codex_failure(raw)
    assert verdict.category == "transient" and not verdict.billing
    assert verdict.text.startswith(channel.structured_errors[0].rendered)


def test_non_equal_capacity_pair_indexes_turn_failed_entry() -> None:
    raw = _stream(
        _ev(type="error", message=_CAP),
        _ev(type="turn.failed", error={"message": _CAP}),
    )
    channel = transient.extract_codex_error_channel(raw)
    assert len(channel.structured_errors) == 2
    assert channel.authoritative_index == 1
    assert transient.classify_codex_failure(raw).category == "transient"


def test_last_error_occurrence_decides_without_turn_failed() -> None:
    raw = _stream(
        _ev(type="error", message=_CAP),
        _ev(type="error", message="401 Unauthorized"),
        _ev(type="error", message=_CAP),
    )
    channel = transient.extract_codex_error_channel(raw)
    assert len(channel.structured_errors) == 2
    assert channel.authoritative_index == 0
    verdict = transient.classify_codex_failure(raw)
    assert (verdict.category, verdict.billing) == ("transient", False)
    assert verdict.text.startswith(channel.structured_errors[0].rendered)


def test_auth_warning_then_final_capacity_error_without_turn_failed() -> None:
    raw = _stream(_ev(type="error", message=_MCP_AUTH), _ev(type="error", message=_CAP))
    channel = transient.extract_codex_error_channel(raw)
    assert channel.authoritative_index == 1
    assert transient.classify_codex_failure(raw).category == "transient"


def test_authoritative_index_is_none_without_structured_errors() -> None:
    channel = transient.extract_codex_error_channel(_stream(_TOOL, _ev(type="turn.started")))
    assert channel.structured_errors == () and channel.authoritative_index is None


def test_agent_failure_uses_authoritative_codex_error() -> None:
    from coding_review_agent_loop import agent_failure
    from coding_review_agent_loop.agents.base import AgentResult

    raw = _stream(
        _ev(type="thread.started", thread_id="t"),
        _ev(type="error", message=_MCP_AUTH),
        _ev(type="turn.failed", error={"message": _CAP}),
    )
    result = AgentResult(text="", raw_output=raw, returncode=1, provider="codex")
    text, verdict = agent_failure._agent_failure_classification(result, phase="command")
    assert verdict is not None and verdict.category == "transient"
    assert agent_failure._failure_category(text, provider_verdict=verdict) == "transient"


# --- Antigravity credits-balance exhaustion (#1598) ---------------------------

from coding_review_agent_loop.config import DEFAULT_ANTIGRAVITY_QUOTA_SIGNATURES  # noqa: E402

_CREDITS_LINE = "error: Your AI credits balance is too low to continue."
_CREDITS_AGY_ERROR = (
    'AGY_ERROR: {"short_error":"RESOURCE_EXHAUSTED (code 429): Resource has been exhausted '
    '(e.g. check quota).","status":"RESOURCE_EXHAUSTED","error_code":429,'
    '"code_kind":"http","retryable":true}'
)
CREDITS_ISSUE_OUTPUT = f"{_CREDITS_LINE}\n{_CREDITS_AGY_ERROR}"
_RETRYABLE_429 = (
    'AGY_ERROR: {"status":"RESOURCE_EXHAUSTED","error_code":429,'
    '"message":"Resource has been exhausted","retryable":true}'
)


def _agy(text: str, *, returncode: int = 1) -> transient.AntigravityCapacityClassification:
    return transient.classify_antigravity_capacity(
        text,
        returncode=returncode,
        empty_response=False,
        signatures=DEFAULT_ANTIGRAVITY_QUOTA_SIGNATURES,
    )


def test_antigravity_credits_issue_output_is_capacity_with_cooldown() -> None:
    capacity = _agy(CREDITS_ISSUE_OUTPUT)
    assert capacity.is_capacity and capacity.reason == "credits"
    assert not capacity.auth_failure
    assert "credits balance" in capacity.frame and "RESOURCE_EXHAUSTED" in capacity.frame
    quota = transient.classify_antigravity_quota_exhaustion(capacity)
    assert quota is not None
    assert (quota.reset_seconds, quota.reset_source) == (None, "cooldown")


def test_antigravity_credits_with_429_text_frame_but_no_json_is_capacity() -> None:
    capacity = _agy(
        f"{_CREDITS_LINE}\nAGY_ERROR: {{RESOURCE_EXHAUSTED (code 429) truncated"
    )
    assert capacity.is_capacity and capacity.reason == "credits"


def test_antigravity_auth_beats_credits_exemption() -> None:
    for text in (
        f"{_CREDITS_LINE}\n"
        'AGY_ERROR: {"status":"UNAUTHENTICATED","error_code":401,"retryable":true}',
        f"{CREDITS_ISSUE_OUTPUT}\ninvalid api key",
        "error: invalid api key",
    ):
        capacity = _agy(text)
        assert not capacity.is_capacity and capacity.auth_failure, text
        assert transient.classify_antigravity_quota_exhaustion(capacity) is None


def test_antigravity_terminal_numeric_auth_frames_without_auth_words() -> None:
    for text in (
        'AGY_ERROR: {"status":"X","error_code":401,"message":"nope"}',
        'AGY_ERROR: {"status":"X","error_code":403,"message":"nope"}',
        'AGY_ERROR: {"error":{"code":"403","message":"nope"}}',
        "Error: request failed (code 401), timed out after 429 retries",
        "Error: HTTP 403 while contacting provider",
    ):
        capacity = _agy(text)
        assert capacity.auth_failure and not capacity.is_capacity, text


def test_antigravity_nonterminal_status_403_json_does_not_veto_capacity() -> None:
    text = "\n".join(
        [
            '{"message":"Resource not accessible","status":"403"}',
            "Reading the diff to draft the review...",
            "Checking tests next.",
            "Still drafting.",
            "Almost there.",
            "Error: RESOURCE_EXHAUSTED",
            _RETRYABLE_429,
        ]
    )
    capacity = _agy(text)
    assert capacity.is_capacity
    assert not capacity.auth_failure
    assert capacity.reason == "capacity"


def test_antigravity_dirty_checkout_beats_credits_exemption() -> None:
    capacity = _agy(f"Error: dirty checkout\n{CREDITS_ISSUE_OUTPUT}")
    assert not capacity.is_capacity
    assert not capacity.auth_failure
    assert transient.classify_antigravity_quota_exhaustion(capacity) is None


def test_antigravity_credits_without_retryable_frame_is_not_capacity() -> None:
    for text in (
        _CREDITS_LINE,
        "error: billing problem on your account\n"
        'AGY_ERROR: {"status":"FAILED_PRECONDITION","error_code":400,"retryable":false}',
        "error: billing problem on your account",
    ):
        capacity = _agy(text)
        assert not capacity.is_capacity and not capacity.auth_failure, text


def test_antigravity_transcript_only_credits_wording_gets_no_exemption() -> None:
    text = "\n".join(
        [
            "The issue quotes: Your AI credits balance is too low to continue.",
            "Reviewing the classifier next.",
            "Error: high traffic",
            _RETRYABLE_429,
        ]
    )
    capacity = _agy(text)
    assert capacity.reason != "credits"
    assert not capacity.is_capacity
    assert transient.classify_antigravity_quota_exhaustion(capacity) is None


def test_antigravity_credits_correlated_with_capacity_only_wording_is_rejected() -> None:
    capacity = _agy(f"error: credits balance too low; high traffic\n{_RETRYABLE_429}")
    assert not capacity.is_capacity


def test_antigravity_non_retryable_partition_matches_public_regex() -> None:
    samples = (
        "auth failed", "authentication required", "authorization denied", "unauthorized",
        "forbidden", "invalid api key", "AI credits balance", "credit", "billing issue",
        "dirty checkout", "dirty workdir", "dirty working tree",
        "the plan looks good", "429 rate limit", "author wrote", "authored by",
    )
    partition = (
        transient._ANTIGRAVITY_AUTH_RE,
        transient._ANTIGRAVITY_DIRTY_CHECKOUT_RE,
        transient._ANTIGRAVITY_BILLING_RE,
    )
    for sample in samples:
        assert bool(transient.NON_RETRYABLE_AGENT_OUTPUT_RE.search(sample)) == any(
            pattern.search(sample) for pattern in partition
        ), sample


def test_non_antigravity_credit_and_billing_classification_unchanged() -> None:
    assert not transient.is_transient_agent_output(CREDITS_ISSUE_OUTPUT)
    assert not transient.is_transient_agent_output("billing problem: 429 rate limit")
    assert not transient.is_transient_agent_output("your credit card was declined; timed out")
    # No Codex event stream: no structured verdict, so the text classifier decides.
    assert transient.classify_codex_failure(CREDITS_ISSUE_OUTPUT) is None
    from coding_review_agent_loop.agent_failure import _failure_category

    assert _failure_category(CREDITS_ISSUE_OUTPUT) == "non-retryable"
    billing = transient.classify_codex_failure(
        _ev(type="turn.failed", error={"message": "billing hard limit reached"})
    )
    assert (billing.category, billing.billing) == ("non-retryable", True)


@pytest.mark.parametrize(
    "frame",
    [
        '{"message":"credits balance too low","code":402,"retryable":true}',
        '{"error":{"message":"x","code":402},"retryable":true}',
        'AGY_ERROR: {"status":"FAILED_PRECONDITION","error_code":402,"retryable":false}',
    ],
)
def test_antigravity_credits_need_agy_retryable_or_429_resource_exhausted(frame) -> None:
    # Only agy's own AGY_ERROR retryable verdict, or 429 with RESOURCE_EXHAUSTED,
    # qualifies; bare JSON retryable=true alone never does.
    for text in (frame, f"{_CREDITS_LINE}\n{frame}"):
        capacity = _agy(text)
        assert not capacity.is_capacity and capacity.reason != "credits", text
        assert transient.classify_antigravity_quota_exhaustion(capacity) is None


def test_antigravity_bare_json_429_resource_exhausted_still_qualifies() -> None:
    capacity = _agy(
        f"{_CREDITS_LINE}\n"
        '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"exhausted"}}'
    )
    assert capacity.is_capacity and capacity.reason == "credits"


# --- Codex plan usage limits (#1281) -----------------------------------------

import datetime as _dt  # noqa: E402
import zoneinfo as _zi  # noqa: E402

_USAGE = (
    "You've hit your usage limit. Upgrade to Pro (https://openai.com/chatgpt/pricing), "
    "visit https://chatgpt.com/codex/settings/usage to purchase more credits or try again at 3:05 PM."
)
_USAGE_PLAIN = "You've hit your usage limit. Try again at 3:05 PM."


@pytest.mark.parametrize(
    "raw",
    [
        _ev(type="error", message=_USAGE),
        _ev(type="turn.failed", error={"message": _USAGE}),
        _stream(_TOOL, _ev(type="error", message=_USAGE), _ev(type="turn.failed", error={"message": _USAGE})),
        _ev(type="error", message=_USAGE_PLAIN),
        _ev(type="turn.failed", error={"code": "usage_limit_reached", "message": "Usage limit reached"}),
    ],
)
def test_codex_usage_limit_is_transient_not_billing(raw) -> None:
    verdict = transient.classify_codex_failure(raw)
    assert verdict.source == "structured"
    assert (verdict.category, verdict.billing) == ("transient", False)


@pytest.mark.parametrize(
    "error",
    [
        {"message": f"payment required. {_USAGE}"},
        {"message": f"insufficient_quota: {_USAGE}"},
        {"message": _USAGE, "status": 402},
        {"message": "402 usage limit exceeded"},
    ],
)
def test_hard_billing_beats_usage_limit(error) -> None:
    verdict = transient.classify_codex_failure(_ev(type="turn.failed", error=error))
    assert (verdict.category, verdict.billing) == ("non-retryable", True)


@pytest.mark.parametrize(
    "error",
    [
        {"message": _USAGE, "status": 401},
        {"message": _USAGE, "status": 403},
        {"message": f"unauthorized: {_USAGE_PLAIN}"},
        {"message": f"invalid api key; {_USAGE_PLAIN}"},
    ],
)
def test_auth_beats_usage_limit_structured(error) -> None:
    verdict = transient.classify_codex_failure(_ev(type="turn.failed", error=error))
    assert (verdict.category, verdict.billing) == ("non-retryable", False)


@pytest.mark.parametrize(
    "stderr,expected",
    [
        (f"ERROR: {_USAGE}", "transient"),
        (f"ERROR: unauthorized. {_USAGE_PLAIN}", "non-retryable"),
        (f"ERROR: invalid api key. {_USAGE_PLAIN}", "non-retryable"),
        (f"ERROR: 401 {_USAGE_PLAIN}", "non-retryable"),
        (f"ERROR: 403 {_USAGE_PLAIN}", "non-retryable"),
        (f"refusing: dirty checkout. {_USAGE_PLAIN}", "non-retryable"),
        ("ERROR: credit balance too low", "non-retryable"),
    ],
)
def test_usage_limit_stderr_path(stderr, expected) -> None:
    verdict = transient.classify_codex_failure(_stream(_ev(type="turn.started"), stderr))
    assert verdict.source == "stderr"
    assert (verdict.category, verdict.billing) == (expected, False)


@pytest.mark.parametrize(
    "message",
    ["Your credit balance is too low to access the API.", "billing hard limit has been reached"],
)
def test_plain_billing_without_usage_limit_stays_billing(message) -> None:
    verdict = transient.classify_codex_failure(_ev(type="turn.failed", error={"message": message}))
    assert (verdict.category, verdict.billing) == ("non-retryable", True)


def test_usage_limit_warning_then_deterministic_terminal_stays_deterministic() -> None:
    raw = _stream(
        _ev(type="error", message=_USAGE),
        _ev(type="turn.failed", error={"message": "model produced an invalid patch"}),
    )
    verdict = transient.classify_codex_failure(raw)
    assert verdict.category == "deterministic"
    assert _USAGE in verdict.text


def test_authoritative_text_is_only_the_authoritative_error() -> None:
    raw = _stream(
        _ev(type="error", message="rate limit; try again in 2 days"),
        _ev(type="turn.failed", error={"message": _USAGE_PLAIN}),
    )
    verdict = transient.classify_codex_failure(raw)
    assert verdict.authoritative_text == f"message: {_USAGE_PLAIN}"
    assert "try again in 2 days" in verdict.text
    stderr_only = transient.classify_codex_failure(_stream(_ev(type="turn.started"), "boom"))
    assert stderr_only.authoritative_text == ""
    none = transient.classify_codex_failure(_ev(type="turn.started"))
    assert none.source == "none" and none.authoritative_text == ""


def test_usage_limit_signal_is_narrow() -> None:
    for text in ("usage: agent-loop [options]", "line limit exceeded", "memory usage limit"):
        assert not transient._USAGE_LIMIT_RE.search(text)


def test_quota_regex_matches_usage_limit_wording() -> None:
    assert agent_failure._QUOTA_RATE_LIMIT_RE.search(_USAGE)
    assert agent_failure._QUOTA_RATE_LIMIT_RE.search("usage_limit_reached")
    suggestion = agent_failure._failure_suggestion("transient", "agent command exited with 1", "codex",
                                                  classification_text=_USAGE)
    assert "wait for quota reset" in suggestion


# --- try-again-at / day-unit reset parsing (#1281) ----------------------------

_LA = _zi.ZoneInfo("America/Los_Angeles")
_UTC = _dt.timezone.utc


def _at(text: str, now: _dt.datetime, tz=_LA):
    return reset_parsing._parse_try_again_at_seconds(text, now_utc=now, local_tz=tz)


def test_try_again_at_bare_time_later_today() -> None:
    now = _dt.datetime(2026, 10, 22, 21, 0, tzinfo=_UTC)  # 14:00 PDT
    assert _at(_USAGE, now) == 65 * 60
    assert _at("try again at 3:05 p.m.", now) == 65 * 60


def test_try_again_at_bare_time_rolls_to_next_day() -> None:
    now = _dt.datetime(2026, 10, 22, 23, 0, tzinfo=_UTC)  # 16:00 PDT
    assert _at("try again at 3:05 PM", now) == 23 * 3600 + 5 * 60


def test_try_again_at_with_day_and_month() -> None:
    now = _dt.datetime(2026, 10, 22, 21, 0, tzinfo=_UTC)
    assert _at("try again at 3:05 PM on 23 Oct.", now) == 24 * 3600 + 65 * 60


def test_try_again_at_month_ordinal_year() -> None:
    now = _dt.datetime(2026, 10, 22, 21, 0, tzinfo=_UTC)
    assert _at("try again at Oct 23rd, 2026 3:05 PM.", now) == 24 * 3600 + 65 * 60


@pytest.mark.parametrize(
    "text",
    [
        "try again at Oct 21st, 2026 3:05 PM",  # past
        "try again at 3:05 PM on 21 Oct",  # past, no year
        "try again at 13:05 PM",  # invalid hour
        "try again at 3:75 PM",  # invalid minute
        "try again at Foo 23rd, 2026 3:05 PM",  # unknown month
        "try again at 3:05 PM on 31 Feb",  # invalid day
        "try again later",
    ],
)
def test_try_again_at_fail_safe(text) -> None:
    now = _dt.datetime(2026, 10, 22, 21, 0, tzinfo=_UTC)
    assert _at(text, now) is None
    assert reset_parsing._parse_rate_limit_reset_seconds(text, now_utc=now) is None


def test_try_again_at_spring_forward_gap_is_none() -> None:
    now = _dt.datetime(2026, 3, 8, 8, 0, tzinfo=_UTC)  # 00:00 PST
    assert _at("try again at Mar 8th, 2026 2:30 AM", now) is None
    assert _at("try again at 2:30 AM on 8 Mar", now) is None


def test_try_again_at_ambiguous_fall_back_takes_earliest_future() -> None:
    before = _dt.datetime(2026, 11, 1, 8, 0, tzinfo=_UTC)  # 01:00 PDT
    assert _at("try again at 1:30 AM", before) == 30 * 60  # 1:30 PDT
    between = _dt.datetime(2026, 11, 1, 8, 45, tzinfo=_UTC)  # 01:45 PDT
    assert _at("try again at 1:30 AM", between) == 45 * 60  # 1:30 PST = 09:30Z


def test_try_again_in_days() -> None:
    parse = reset_parsing._parse_rate_limit_reset_seconds
    assert parse("try again in 2 days 3 hours") == 183600
    assert parse("try again in 2 days 3 hours 5 minutes") == 183600 + 300
    assert parse("try again in 1 day") == 86400
    assert parse("resets in 2d 1h") == 2 * 86400 + 3600


def test_legacy_reset_forms_unchanged() -> None:
    parse = reset_parsing._parse_rate_limit_reset_seconds
    now = _dt.datetime(2026, 10, 22, 21, 0, tzinfo=_UTC)
    assert parse("Retry-After: 30") == 30
    assert parse("retryDelay: '12s'") == 12
    assert parse("try again in 1h 2m 3s") == 3723
    assert parse("resets in 4 hours") == 14400
    assert parse("reset at 2026-10-22T22:00:00Z", now_utc=now) == 3600
    assert parse("resets 3pm (America/Los_Angeles)", now_utc=now) == 3600
    # Earlier forms keep precedence over the new try-again-at form.
    assert parse("retry after 7; try again at 3:05 PM", now_utc=now) == 7


_PDT_FALLBACK_NOW = _dt.datetime(2026, 11, 1, 8, 59, tzinfo=_UTC)


@pytest.mark.parametrize(
    "tz_value",
    ["America/Los_Angeles", ":America/Los_Angeles", "TZFILE", ":TZFILE"],
)
def test_production_default_uses_explicit_tz_rules(monkeypatch, tz_value) -> None:
    tzfile = Path("/usr/share/zoneinfo/America/Los_Angeles")
    if "TZFILE" in tz_value:
        if not tzfile.exists():
            pytest.skip("system tzdata not installed")
        tz_value = tz_value.replace("TZFILE", str(tzfile))
    monkeypatch.setenv("TZ", tz_value)
    consulted = []
    monkeypatch.setattr(reset_parsing, "_load_localtime_zone", lambda: consulted.append(1) or _zi.ZoneInfo("Europe/Berlin"))
    text = "try again at 2:01 AM"
    assert reset_parsing._parse_rate_limit_reset_seconds(text, now_utc=_PDT_FALLBACK_NOW) == 3720
    assert consulted == []


def test_production_default_reads_localtime_when_tz_unset(monkeypatch) -> None:
    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.setattr(reset_parsing, "_load_localtime_zone", lambda: _LA)
    assert reset_parsing._parse_rate_limit_reset_seconds(
        "try again at 2:01 AM", now_utc=_PDT_FALLBACK_NOW
    ) == 3720


@pytest.mark.parametrize("tz_value", ["PST8PDT,M3.2.0,M11.1.0", "", ":", "Not/AZone", "/nonexistent/tzfile"])
def test_unsupported_explicit_tz_returns_none_without_localtime(monkeypatch, tz_value) -> None:
    monkeypatch.setenv("TZ", tz_value)
    consulted = []
    monkeypatch.setattr(
        reset_parsing, "_load_localtime_zone",
        lambda: consulted.append(1) or _zi.ZoneInfo("Europe/Berlin"),
    )
    assert reset_parsing._host_local_zone() is None
    assert reset_parsing._parse_rate_limit_reset_seconds(
        "try again at 2:01 AM", now_utc=_PDT_FALLBACK_NOW
    ) is None
    assert consulted == []


def test_unreadable_localtime_returns_none(monkeypatch) -> None:
    monkeypatch.delenv("TZ", raising=False)
    monkeypatch.setattr(reset_parsing, "_LOCALTIME_PATH", "/nonexistent/localtime")
    assert reset_parsing._host_local_zone() is None
    assert reset_parsing._parse_rate_limit_reset_seconds(
        "try again at 2:01 AM", now_utc=_PDT_FALLBACK_NOW
    ) is None


def test_yearless_try_again_at_rolls_over_new_year() -> None:
    now = _dt.datetime(2027, 1, 1, 4, 0, tzinfo=_UTC)  # 2026-12-31 20:00 PST
    target = _dt.datetime(2027, 1, 2, 15, 5, tzinfo=_LA)
    expected = int((target - now).total_seconds())
    assert expected == 43 * 3600 + 5 * 60
    assert _at("try again at 3:05 PM on 2 Jan", now) == expected


def test_yearless_try_again_at_rollover_through_shared_parser(monkeypatch) -> None:
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    now = _dt.datetime(2027, 1, 1, 4, 0, tzinfo=_UTC)  # 2026-12-31 20:00 PST
    text = "You've hit your usage limit. Try again at 3:05 PM on 2 Jan."
    assert reset_parsing._parse_rate_limit_reset_seconds(text, now_utc=now) == _at(text, now)
    assert _at(text, now) == 43 * 3600 + 5 * 60
    # Earlier cascade forms still take precedence over the dated form.
    assert reset_parsing._parse_rate_limit_reset_seconds(
        "retry after 120. " + text, now_utc=now
    ) == 120
    assert reset_parsing._parse_rate_limit_reset_seconds(
        "try again in 2m. " + text, now_utc=now
    ) == 120


def test_yearless_past_date_beyond_horizon_stays_none() -> None:
    now = _dt.datetime(2026, 10, 22, 21, 0, tzinfo=_UTC)  # 14:00 PDT
    assert _at("try again at 3:05 PM on 21 Oct", now) is None


def test_yearless_rollover_horizon_boundary_is_inclusive() -> None:
    target = _dt.datetime(2027, 1, 2, 15, 5, tzinfo=_LA)
    at_horizon = target - reset_parsing._YEARLESS_ROLLOVER_HORIZON
    assert reset_parsing._YEARLESS_ROLLOVER_HORIZON == _dt.timedelta(days=31)
    assert _at("try again at 3:05 PM on 2 Jan", at_horizon) == 31 * 86400
    beyond = at_horizon - _dt.timedelta(minutes=1)
    assert _at("try again at 3:05 PM on 2 Jan", beyond) is None


def test_explicit_year_past_date_never_rolls_over() -> None:
    now = _dt.datetime(2027, 1, 3, 20, 0, tzinfo=_UTC)  # 2027-01-03 12:00 PST
    assert _at("try again at Dec 30th, 2026 3:05 PM", now) is None


def test_yearless_rollover_invalid_date_or_gap_is_none() -> None:
    now = _dt.datetime(2026, 12, 31, 4, 0, tzinfo=_UTC)  # 2026-12-30 20:00 PST; 2027 not leap
    assert _at("try again at 3:05 PM on 29 Feb", now) is None
    gap_day = _dt.datetime(2026, 3, 8, 8, 0, tzinfo=_UTC)  # 00:00 PST, gap day
    assert _at("try again at 2:30 AM on 8 Mar", gap_day) is None
    # A current-year date already past whose next-year wall time is valid but
    # far away also stays None rather than dodging to another year.
    after_gap = _dt.datetime(2026, 3, 9, 8, 0, tzinfo=_UTC)
    assert _at("try again at 2:30 AM on 8 Mar", after_gap) is None


def test_bare_try_again_at_in_spring_forward_gap_is_none() -> None:
    now = _dt.datetime(2026, 3, 8, 8, 0, tzinfo=_UTC)  # 00:00 PST, gap day
    assert _at("try again at 2:30 AM", now) is None


def test_bare_try_again_at_rolling_into_gap_is_none() -> None:
    now = _dt.datetime(2026, 3, 7, 11, 0, tzinfo=_UTC)  # 03:00 PST, day before the gap
    assert _at("try again at 2:30 AM", now) is None


def test_bare_try_again_at_gap_through_shared_parser(monkeypatch) -> None:
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    now = _dt.datetime(2026, 3, 8, 8, 0, tzinfo=_UTC)
    assert reset_parsing._parse_rate_limit_reset_seconds(
        "You've hit your usage limit. Try again at 2:30 AM.", now_utc=now
    ) is None


_AGY_LOG_LINE = (
    "E1022 02:03:52.215232 12345 executor.go:88] agent executor error: generating and "
    "executing: RESOURCE_EXHAUSTED (code 429): Resource has been exhausted (e.g. check quota)."
)


def test_agy_log_quota_capacity_is_cooldown_without_a_reset() -> None:
    capacity = transient.antigravity_log_quota_capacity(Path("/x/cli-20261022_020350.log"), _AGY_LOG_LINE)
    assert capacity.is_capacity and capacity.reason == "agy-log"
    assert capacity.frame == _AGY_LOG_LINE
    assert "cli-20261022_020350.log" in capacity.diagnostic
    quota = transient.classify_antigravity_quota_exhaustion(capacity)
    assert quota is not None
    assert quota.reset_source == "cooldown" and quota.reset_seconds is None
    assert quota.frame == _AGY_LOG_LINE


def test_agy_log_quota_capacity_honours_parsed_resets() -> None:
    long_reset = transient.antigravity_log_quota_capacity(
        Path("/x/cli.log"), _AGY_LOG_LINE + " retryDelay: 14400s"
    )
    quota = transient.classify_antigravity_quota_exhaustion(long_reset)
    assert quota is not None and quota.reset_source == "parsed" and quota.reset_seconds == 14400
    short_reset = transient.antigravity_log_quota_capacity(
        Path("/x/cli.log"), _AGY_LOG_LINE + " retryDelay: 30s"
    )
    assert transient.classify_antigravity_quota_exhaustion(short_reset) is None


def test_agy_log_reason_leaves_existing_reasons_unchanged() -> None:
    capacity_only = transient.AntigravityCapacityClassification(
        True, "", "Error: high traffic, try again later (RESOURCE_EXHAUSTED)"
    )
    assert transient.classify_antigravity_quota_exhaustion(capacity_only) is None
    credits = transient.AntigravityCapacityClassification(True, "", "credits too low", reason="credits")
    assert transient.classify_antigravity_quota_exhaustion(credits).reset_source == "cooldown"


def test_subagent_wait_phrases_match() -> None:
    """`regex-false-positive` (#2092/#2157): interim subagent/task waits match."""
    for text in (
        "Group C is done. Waiting for group A.",
        "subagent B is still running",
        "Waiting on the remaining subagents to report back.",
        "Two agents are still in progress; I will report when they finish.",
        "waiting for the other task group",
    ):
        assert transient.looks_like_backgrounded_completion(text), text


def test_ordinary_final_summaries_do_not_match_subagent_wait_phrases() -> None:
    for text in (
        "All groups are done.",
        "waiting for review is not required",
        "Split the deletion into three groups and committed each group.",
        "The subagent finished; every task completed and the PR is open.",
        "Please wait while I review the diff.",
    ):
        assert not transient.looks_like_backgrounded_completion(text), text


# --- OpenAI usage-policy flag (#2256) ----------------------------------------

_POLICY = (
    "Invalid prompt: your prompt was flagged as potentially violating our usage policy. "
    "Please try again with a different prompt: https://platform.openai.com/docs/guides/reasoning"
)
# The #2560 shape: item events, then the error event and turn.failed.
_POLICY_STREAM = _stream(
    _ev(type="thread.started", thread_id="t-1"),
    _ev(type="item.completed", item={"type": "agent_message", "text": "Opened PR #2581."}),
    _ev(type="error", message=_POLICY),
    _ev(type="turn.failed", error={"message": _POLICY}),
)


def test_codex_policy_flag_stream_is_its_own_category() -> None:
    verdict = transient.classify_codex_failure(_POLICY_STREAM)
    assert verdict.source == "structured"
    assert verdict.category == "policy-flag"
    assert verdict.billing is False
    assert "usage policy" in verdict.authoritative_text


def test_codex_policy_flag_stderr_only_is_policy_flag() -> None:
    raw = _stream(_ev(type="thread.started", thread_id="t-1"), f"ERROR: {_POLICY}")
    verdict = transient.classify_codex_failure(raw)
    assert verdict.source == "stderr"
    assert verdict.category == "policy-flag"


def test_bare_invalid_prompt_is_not_a_policy_flag() -> None:
    assert not transient.USAGE_POLICY_FLAG_RE.search("Invalid prompt: missing field")
    raw = _ev(type="turn.failed", error={"code": "invalid_prompt", "message": "Invalid prompt"})
    assert transient.classify_codex_failure(raw).category == "deterministic"


@pytest.mark.parametrize(
    "error, expected",
    [
        ({"message": _USAGE}, "transient"),
        ({"message": "429 Too Many Requests; rate limit"}, "transient"),
        ({"message": f"401 Unauthorized. {_POLICY}"}, "non-retryable"),
        ({"message": _POLICY, "status": 403}, "non-retryable"),
        ({"message": f"{_POLICY} Prompt: check my credit card billing"}, "policy-flag"),
        ({"message": "Selected model is at capacity; auth proxy busy"}, "transient"),
    ],
    ids=["usage-limit", "429", "401-policy", "403-policy", "echoed-billing", "capacity-auth-proxy"],
)
def test_policy_flag_tier_preserves_quota_auth_and_billing(error, expected) -> None:
    verdict = transient.classify_codex_failure(_ev(type="turn.failed", error=error))
    assert verdict.category == expected
    assert verdict.billing is False


def test_policy_flag_never_matches_quota_or_transient_patterns() -> None:
    assert not transient.TRANSIENT_AGENT_OUTPUT_RE.search(_POLICY)
    assert not transient.NON_RETRYABLE_AGENT_OUTPUT_RE.search(_POLICY)


# One auth-guarded rule for every policy channel (#2256 review item-2).
@pytest.mark.parametrize(
    "raw, expected",
    [
        (_ev(type="turn.failed", error={"message": _POLICY, "status": 403}), "non-retryable"),
        (_ev(type="turn.failed", error={"message": f"HTTP 403: {_POLICY}"}), "non-retryable"),
        (_stream(_ev(type="thread.started", thread_id="t"), f"HTTP 403: {_POLICY}"), "non-retryable"),
        (_stream(_ev(type="thread.started", thread_id="t"), f"HTTP 401: {_POLICY}"), "non-retryable"),
        (
            _stream(
                _ev(type="thread.started", thread_id="t"),
                "Reconnecting... 1/5 (429 rate limit); try again in 20m",
                f"ERROR: {_POLICY}",
            ),
            "policy-flag",
        ),
    ],
    ids=["structured-status", "structured-text", "stderr-403", "stderr-401", "stderr-mixed-429"],
)
def test_policy_flag_auth_guard_applies_to_every_codex_channel(raw, expected) -> None:
    assert transient.classify_codex_failure(raw).category == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        (_POLICY, "policy-flag"),
        (f"HTTP 403: {_POLICY}", "non-retryable"),
        (f"401 Unauthorized: {_POLICY}", "non-retryable"),
        ("Invalid prompt: missing field", None),
    ],
)
def test_classify_usage_policy_text_shared_rule(text, expected) -> None:
    assert transient.classify_usage_policy_text(text) == expected
