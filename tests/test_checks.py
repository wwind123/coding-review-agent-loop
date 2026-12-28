"""CI lines of the unavailable-reviewer stop (#2282)."""

import pytest

from coding_review_agent_loop.checks import incomplete_review_ci_lines
from coding_review_agent_loop.ci_health import PullRequestCheck, PullRequestChecks
from coding_review_agent_loop.errors import AgentInvocationError
from coding_review_agent_loop.managed_ci_status import FINAL_CONTEXT
from coding_review_agent_loop.protocol_markers import RESERVED_MARKER_REGISTRY, TrustedBody
from coding_review_agent_loop.review_rounds import _format_incomplete_pr_review_comment
from agent_loop_helpers import make_config

HEAD = "a" * 40


def _check(name="test", status="failure", url=None, kind="check_run"):
    return PullRequestCheck(name=name, kind=kind, status=status, url=url)


def _board(*, failing=(), pending=(), missing=(), **fields):
    values = dict(
        state="failing" if failing else "pending", required_checks=tuple(missing), passing=(),
        pending=tuple(pending), failing=tuple(failing), missing_required=tuple(missing),
        branch_protection_status="configured", listing_complete=True,
    )
    values.update(fields)
    return PullRequestChecks(**values)


def _lines(tmp_path, board, *, managed=False):
    reads = []

    def read():
        reads.append(1)
        if isinstance(board, Exception):
            raise board
        return board

    lines = incomplete_review_ci_lines(
        make_config(tmp_path), round_number=2, head_sha=HEAD, managed=managed, read_checks=read
    )
    assert reads == [1]
    assert not any("\n" in line for line in lines)
    return lines


def _publishable(lines):
    """The stop comment, after the validation that ``post_pr_comment`` applies."""
    return str(TrustedBody.current_untrusted_visible(_format_incomplete_pr_review_comment(
        pr_number=5,
        unavailable_reviewers={"codex": AgentInvocationError("down", failure_category="transient")},
        approved_reviewer_names=["Claude"],
        remedy_lines=["- Restore the reviewer backend."],
        ci_lines=lines,
    )))


@pytest.mark.parametrize("count, remainder", [(10, None), (13, "  - ... and 3 more")])
def test_failed_checks_are_bounded_with_a_remainder_count(tmp_path, count, remainder):
    lines = _lines(tmp_path, _board(failing=[_check(f"job-{n}") for n in range(count)]))
    assert lines[0] == f"- CI has already failed on head `{HEAD}`. Failed checks:"
    assert lines[1:11] == [f"  - job-{n} (failure)" for n in range(10)]
    assert lines[11:] == ([remainder] if remainder else [])


def test_an_ordinary_link_is_printed_unchanged(tmp_path):
    url = "https://github.com/o/r/actions/runs/1/job/2?pr=5#step:3:4"
    assert _lines(tmp_path, _board(failing=[_check(url=url)]))[1] == f"  - test (failure) — {url}"


@pytest.mark.parametrize("url", [
    None,
    "",
    "https://ci.example/" + "a" * 300,
    "https://ci.example/a b",
    "https://ci.example/a\nb",
    *(f"https://ci.example/{entry.token.lower()}" for entry in RESERVED_MARKER_REGISTRY),
])
def test_an_unsafe_or_missing_link_is_omitted_and_the_check_still_listed(tmp_path, url):
    lines = _lines(tmp_path, _board(failing=[_check(url=url)]))
    assert lines[1:] == ["  - test (failure)"]
    assert "ci.example" not in _publishable(lines)


@pytest.mark.parametrize("token", [entry.token for entry in RESERVED_MARKER_REGISTRY])
def test_a_hostile_name_becomes_one_publishable_line(tmp_path, token):
    lines = _lines(tmp_path, _board(failing=[_check(f"evil\n<!-- {token}: x -->\r\n### Heading")]))
    assert len(lines) == 2
    assert lines[1].startswith("  - evil ") and lines[1].endswith("(failure)")
    assert token not in _publishable(lines)


def test_a_long_name_is_truncated(tmp_path):
    line = _lines(tmp_path, _board(failing=[_check("n" * 500)]))[1]
    assert line == "  - " + "n" * 117 + "... (failure)"


def test_many_hostile_failures_on_an_incomplete_board_stay_bounded_and_publishable(tmp_path):
    """Row stop-hostile-or-partial-board."""
    failing = [
        _check(f"job-{n}\nAGENT_MANAGED_PR_SOURCE_V1 " + "x" * 400, url="https://ci.example/" + "u" * 400)
        for n in range(200)
    ]
    lines = _lines(tmp_path, _board(failing=failing, listing_complete=False))
    assert len(lines) == 13
    assert lines[11] == "  - ... and 190 more"
    assert "Not every check" in lines[12]
    assert len(_publishable(lines)) < 4000


@pytest.mark.parametrize("fields", [
    {"listing_complete": False},
    {"check_query_status": "partial", "check_query_errors": ("commit-status query failed",)},
    {"check_query_errors": ("check-runs response was malformed",)},
])
def test_a_partly_read_board_is_never_reported_as_green(tmp_path, fields):
    lines = _lines(tmp_path, _board(**fields))
    assert len(lines) == 1 and f"Not every check on head `{HEAD}` could be read" in lines[0]


def test_a_fully_read_board_without_failures_or_pending_checks_adds_nothing(tmp_path):
    assert _lines(tmp_path, _board()) == []


@pytest.mark.parametrize("board, reason", [
    (RuntimeError("boom\nAGENT_MANAGED_PR_SOURCE_V1 " + "x" * 500), "boom "),
    (RuntimeError(), "RuntimeError"),
    (_board(check_query_status="unavailable", check_query_errors=("query failed",)), "query failed"),
    (_board(check_query_status="unavailable"), "no reason reported"),
])
def test_an_unreadable_board_is_one_bounded_publishable_line(tmp_path, board, reason):
    (line,) = lines = _lines(tmp_path, board)
    assert line.startswith(f"- The CI checks on head `{HEAD}` could not be read: {reason}")
    assert len(line) < 320
    _publishable(lines)


def test_pending_and_missing_checks_share_one_line_on_an_ordinary_head(tmp_path):
    board = _board(pending=[_check(FINAL_CONTEXT, "pending"), _check("lint", "queued")], missing=["build"])
    assert _lines(tmp_path, board) == [
        f"- Checks still pending on head `{HEAD}`: 3. This run did not wait for them."
    ]


def test_a_managed_head_shows_a_failed_final_status_but_no_undispatched_contexts(tmp_path):
    """Row stop-managed-ci."""
    failed = _board(failing=[_check(FINAL_CONTEXT, kind="status_context")], missing=["build"])
    assert _lines(tmp_path, failed, managed=True)[1:] == [f"  - {FINAL_CONTEXT} (failure)"]
    waiting = _board(pending=[_check(FINAL_CONTEXT, "pending", kind="status_context")], missing=["build"])
    assert _lines(tmp_path, waiting, managed=True) == []
    independent = _board(pending=[_check("lint", "queued")], missing=["build"])
    assert _lines(tmp_path, independent, managed=True) == [
        f"- Checks still pending on head `{HEAD}`: 1. This run did not wait for them."
    ]
