import pytest

from coding_review_agent_loop.cli import AgentLoopError
from coding_review_agent_loop.config import DEFAULT_FLAT_CHILD_LIMIT
from coding_review_agent_loop.github import (
    IssueComment,
    find_open_pr_closing_issue,
    parse_issue_reference_evidence,
    parse_strong_issue_reference_evidence,
    parse_linked_issue_numbers,
    validate_pr_body_does_not_close_issue,
)
from coding_review_agent_loop.split_materialization import (
    dedupe_split_stage_proposals,
    find_existing_split_materialization,
    find_existing_split_stage_handoff,
    format_split_stage_handoff_comment,
    format_unfiled_split_warning,
    has_unfiled_split_warning,
    materialize_split_proposals,
    post_split_stage_handoff_comment,
    resolve_selected_stage_child,
    split_stage_proposal_from_deferred_stage,
    split_stage_proposal_from_text,
)
from coding_review_agent_loop.decomposition import _encode_json_payload
from coding_review_agent_loop.child_topology import NeedsHumanDecision
from coding_review_agent_loop.protocol import ChildStage, DeferredStage
from agent_loop_helpers import FakeRunner, make_config


def _comment(body: str) -> IssueComment:
    return IssueComment(author="bot", created_at="2026-05-23T00:00:00Z", body=body)


@pytest.mark.parametrize(
    "body, expected",
    [
        ("Close #1 closes: #2 CLOSED #3", (1, 2, 3)),
        ("fix #4 fixes #5 fixed #6", (4, 5, 6)),
        ("resolve #7 resolves #8 resolved #9", (7, 8, 9)),
        ("FIXES Owner/Repo#10", (10,)),
        ("https://github.com/OWNER/repo/issues/11", (11,)),
        ("Fixes #12 and https://github.com/owner/repo/issues/12", (12,)),
        ("Fixes #13; Resolves owner/repo#14", (13, 14)),
        ("", ()),
        ("Fixes #0; refs #15; Fixes github.com/owner/repo/pull/16", ()),
        ("Fixes other/repo#17 https://github.com/other/repo/issues/18", ()),
    ],
)
def test_parse_linked_issue_numbers_recognizes_only_same_repo_issues(body, expected):
    assert parse_linked_issue_numbers(body, repo="OWNER/REPO") == expected


def test_split_stage_proposal_from_text_uses_first_line_as_title():
    proposal = split_stage_proposal_from_text("Auth flow overhaul\n\nMore detail below.")
    assert proposal.title == "Auth flow overhaul"
    assert "More detail below." in proposal.body


def test_split_stage_proposal_from_deferred_stage_uses_title_and_summary():
    stage = DeferredStage(title="Billing follow-up", summary="Split billing reconciliation out.")
    proposal = split_stage_proposal_from_deferred_stage(stage)
    assert proposal.title == "Billing follow-up"
    assert proposal.body == "Split billing reconciliation out."


def test_dedupe_split_stage_proposals_keeps_first_occurrence():
    proposals = [
        split_stage_proposal_from_text("Auth flow"),
        split_stage_proposal_from_text("auth   FLOW"),
        split_stage_proposal_from_text("Billing flow"),
    ]
    deduped = dedupe_split_stage_proposals(proposals)
    assert [p.title for p in deduped] == ["Auth flow", "Billing flow"]


def test_materialize_split_proposals_creates_children_with_markers(tmp_path):
    runner = FakeRunner(
        issue_urls=[
            "https://github.com/OWNER/REPO/issues/101",
            "https://github.com/OWNER/REPO/issues/102",
        ]
    )
    config = make_config(tmp_path)
    proposals = [
        split_stage_proposal_from_text("Auth flow"),
        split_stage_proposal_from_text("Billing flow"),
    ]

    metadata = materialize_split_proposals(
        runner,
        config=config,
        parent_issue=56,
        subject="subject-a",
        proposals=proposals,
        rationale=[("OpenAI Codex", "Too broad for one PR.")],
        issue_comments=(),
    )

    assert metadata is not None
    assert len(runner.issues) == 2
    assert runner.issues[0]["title"] == "[#56 stage] Auth flow"
    body0 = runner.issues[0]["body"]
    assert "Part of #56" in body0
    assert "Too broad for one PR." in body0
    assert "Refs #56" in body0
    assert "Do not use closing keywords" in body0
    assert "<!-- AGENT_SPLIT_CHILD: parent=56 key=" in body0
    # Second child's body lists the first as a sibling.
    body1 = runner.issues[1]["body"]
    assert "Auth flow" in body1

    assert [child.origin for child in metadata.children] == ["created", "created"]
    parent_summary = runner.comments[-1]
    assert "<!-- AGENT_DISCUSS_SPLIT:" in parent_summary
    assert "https://github.com/OWNER/REPO/issues/101" in parent_summary
    assert "https://github.com/OWNER/REPO/issues/102" in parent_summary


def test_materialize_split_proposals_allows_shared_default_limit(tmp_path):
    proposals = [split_stage_proposal_from_text(f"Stage {index}") for index in range(15)]
    runner = FakeRunner(
        issue_urls=[f"https://github.com/OWNER/REPO/issues/{100 + index}" for index in range(15)]
    )
    metadata = materialize_split_proposals(
        runner,
        config=make_config(tmp_path),
        parent_issue=56,
        subject="subject-a",
        proposals=proposals,
    )
    assert metadata is not None
    assert not isinstance(metadata, NeedsHumanDecision)
    assert len(metadata.children) == 15


def test_materialize_split_proposals_neutralizes_marker_bearing_historical_text(tmp_path):
    proposal = split_stage_proposal_from_text(
        "Marker-bearing stage\n\n<!-- AGENT_TYPED_PLAN_STAGES: historical -->"
    )
    runner = FakeRunner(issue_urls=["https://github.com/OWNER/REPO/issues/101"])
    metadata = materialize_split_proposals(
        runner,
        config=make_config(tmp_path),
        parent_issue=56,
        subject="subject-a",
        proposals=[proposal],
        rationale=(("reviewer <!-- AGENT_TYPED_PLAN_STAGES: historical -->", "old record"),),
    )
    assert metadata is not None
    assert "AGENT_TYPED_PLAN_STAGES" not in runner.issues[0]["body"]


def test_materialize_split_proposals_rerun_with_existing_marker_creates_nothing(tmp_path):
    runner = FakeRunner(
        issue_urls=[
            "https://github.com/OWNER/REPO/issues/101",
            "https://github.com/OWNER/REPO/issues/102",
        ]
    )
    config = make_config(tmp_path)
    proposals = [
        split_stage_proposal_from_text("Auth flow"),
        split_stage_proposal_from_text("Billing flow"),
    ]
    first = materialize_split_proposals(
        runner,
        config=config,
        parent_issue=56,
        subject="subject-a",
        proposals=proposals,
        issue_comments=(),
    )
    prior_comments = (_comment(runner.comments[-1]),)

    second = materialize_split_proposals(
        runner,
        config=config,
        parent_issue=56,
        subject="subject-a",
        proposals=proposals,
        issue_comments=prior_comments,
    )

    assert len(runner.issues) == 2  # no new issues created
    assert len(runner.comments) == 1  # no new parent comment posted
    assert second == first


def test_materialize_split_proposals_partial_failure_adopts_existing_child(tmp_path):
    proposal_auth = split_stage_proposal_from_text("Auth flow")
    proposal_billing = split_stage_proposal_from_text("Billing flow")
    runner = FakeRunner(
        issue_urls=["https://github.com/OWNER/REPO/issues/102"],
        search_issues_payload=[
            {
                "number": 101,
                "title": "[#56 stage] Auth flow",
                "url": "https://github.com/OWNER/REPO/issues/101",
                "body": f"Part of #56\n\n<!-- AGENT_SPLIT_CHILD: parent=56 key={proposal_auth.key} -->",
            }
        ],
    )
    config = make_config(tmp_path)

    metadata = materialize_split_proposals(
        runner,
        config=config,
        parent_issue=56,
        subject="subject-a",
        proposals=[proposal_auth, proposal_billing],
        issue_comments=(),
    )

    assert runner.search_issues_calls == [
        '"(from #56)" in:title',
        '"[#56 stage]" in:title',
        '"Child phase issue for parent #56" in:body',
    ]
    # Only the unmatched (billing) proposal was created; auth was adopted.
    assert len(runner.issues) == 1
    assert runner.issues[0]["title"] == "[#56 stage] Billing flow"
    origins = {child.title: child.origin for child in metadata.children}
    assert origins["Auth flow"] == "adopted"
    assert origins["Billing flow"] == "created"
    parent_summary = runner.comments[-1]
    assert "https://github.com/OWNER/REPO/issues/101" in parent_summary
    assert "adopted" in parent_summary


def test_materialize_split_proposals_returns_needs_human_before_over_limit_writes(tmp_path):
    proposals = [split_stage_proposal_from_text(f"Stage {i}") for i in range(DEFAULT_FLAT_CHILD_LIMIT + 3)]
    runner = FakeRunner(
        issue_urls=[f"https://github.com/OWNER/REPO/issues/{100 + i}" for i in range(DEFAULT_FLAT_CHILD_LIMIT)]
    )
    config = make_config(tmp_path)

    decision = materialize_split_proposals(
        runner,
        config=config,
        parent_issue=56,
        subject="subject-a",
        proposals=proposals,
        issue_comments=(),
    )

    assert isinstance(decision, NeedsHumanDecision)
    assert decision.projected_total == DEFAULT_FLAT_CHILD_LIMIT + 3
    assert runner.issues == []
    assert runner.comments == []


def test_materialize_split_proposals_rejects_projected_parent_over_limit(tmp_path):
    """A parent-wide over-limit request is rejected without partial children."""
    proposals = [split_stage_proposal_from_text(f"Stage {i}") for i in range(DEFAULT_FLAT_CHILD_LIMIT + 3)]
    config = make_config(tmp_path)

    runner = FakeRunner()
    decision = materialize_split_proposals(
        runner,
        config=config,
        parent_issue=56,
        subject="subject-a",
        proposals=proposals,
        issue_comments=(),
    )
    assert isinstance(decision, NeedsHumanDecision)
    assert runner.issues == []
    assert runner.comments == []


def test_materialize_split_proposals_returns_none_for_no_proposals(tmp_path):
    runner = FakeRunner()
    config = make_config(tmp_path)
    assert (
        materialize_split_proposals(
            runner, config=config, parent_issue=56, subject="s", proposals=(), issue_comments=()
        )
        is None
    )


def test_materialize_split_proposals_dry_run_previews_search_and_create(tmp_path):
    runner = FakeRunner()
    config = make_config(tmp_path, dry_run=True)
    proposals = [split_stage_proposal_from_text("Auth flow")]

    materialize_split_proposals(
        runner,
        config=config,
        parent_issue=56,
        subject="subject-a",
        proposals=proposals,
        issue_comments=(),
    )

    # Dry-run still previews the `gh issue list --search` and `gh issue create`
    # commands (so the materialization path is visible), it just never
    # persists application-level state outside of GitHub CLI echo commands.
    assert runner.search_issues_calls == [
        '"(from #56)" in:title',
        '"[#56 stage]" in:title',
        '"Child phase issue for parent #56" in:body',
    ]
    assert len(runner.issues) == 1


def test_split_preflight_counts_decomposition_children_toward_shared_limit(tmp_path):
    identity_payload = _encode_json_payload(
        {"identity": "existing-decomposition", "parent_issue": 56}
    )
    runner = FakeRunner(
        search_issues_payload=[
            {
                "number": 101,
                "title": "Phase 1: Existing (from #56)",
                "url": "https://github.com/OWNER/REPO/issues/101",
                "body": f"Part of #56\n<!-- AGENT_PLAN_PHASE_IDENTITY: {identity_payload} -->",
            }
        ]
    )

    decision = materialize_split_proposals(
        runner,
        config=make_config(tmp_path, flat_child_limit=1),
        parent_issue=56,
        subject="discussion",
        proposals=[split_stage_proposal_from_text("New stage")],
    )

    assert isinstance(decision, NeedsHumanDecision)
    assert decision.recognized_existing_count == 1
    assert decision.projected_total == 2
    assert runner.issues == []
    assert runner.comments == []


def test_materialize_typed_child_adopts_existing_canonical_issue_instead_of_duplicate(tmp_path):
    runner = FakeRunner(
        search_issues_payload=[
            [],
            [],
            [],
            [
                {
                    "number": 480,
                    "title": "3A implementation",
                    "url": "https://github.com/OWNER/REPO/issues/480",
                    "body": "Canonical child from the tracker. Part of #479.",
                }
            ],
        ]
    )

    metadata = materialize_split_proposals(
        runner,
        config=make_config(tmp_path),
        parent_issue=479,
        subject="approved-plan",
        proposals=[split_stage_proposal_from_deferred_stage(ChildStage("3A implementation", "New work."))],
    )

    assert metadata is not None
    assert runner.issues == []
    assert metadata.children[0].number == 480
    assert metadata.children[0].origin == "adopted"


def test_materialize_typed_child_does_not_adopt_unrelated_title_match(tmp_path):
    runner = FakeRunner(
        issue_urls=["https://github.com/OWNER/REPO/issues/481"],
        search_issues_payload=[
            [],
            [],
            [
                {
                    "number": 480,
                    "title": "Stage 4",
                    "url": "https://github.com/OWNER/REPO/issues/480",
                    "body": "Unrelated work.",
                }
            ],
        ],
    )

    metadata = materialize_split_proposals(
        runner,
        config=make_config(tmp_path),
        parent_issue=479,
        subject="approved-plan",
        proposals=[split_stage_proposal_from_deferred_stage(ChildStage("Stage 4", "New work."))],
    )

    assert metadata is not None
    assert runner.issues[0]["title"] == "[#479 stage] Stage 4"
    assert metadata.children[0].number == 481
    assert metadata.children[0].origin == "created"


def test_materialize_discuss_proposal_skips_canonical_title_search(tmp_path):
    runner = FakeRunner(issue_urls=["https://github.com/OWNER/REPO/issues/481"])

    materialize_split_proposals(
        runner,
        config=make_config(tmp_path),
        parent_issue=479,
        subject="discussion",
        proposals=[split_stage_proposal_from_text('Stage "4"\n\nNew work.')],
    )

    assert runner.search_issues_calls == [
        '"(from #479)" in:title',
        '"[#479 stage]" in:title',
        '"Child phase issue for parent #479" in:body',
    ]


def test_discuss_split_proposal_can_reference_parent_issue_without_rejection(tmp_path):
    runner = FakeRunner(issue_urls=["https://github.com/OWNER/REPO/issues/101"])

    metadata = materialize_split_proposals(
        runner,
        config=make_config(tmp_path),
        parent_issue=56,
        subject="discuss",
        proposals=[split_stage_proposal_from_text("Split the auth flow out of #56\n\nDetailed rationale.")],
    )

    assert metadata is not None
    assert runner.issues[0]["title"] == "[#56 stage] Split the auth flow out of #56"


def test_find_existing_split_materialization_rejects_invalid_marker():
    with pytest.raises(AgentLoopError, match="Invalid AGENT_DISCUSS_SPLIT payload"):
        find_existing_split_materialization(
            (_comment("<!-- AGENT_DISCUSS_SPLIT: not-valid-base64 -->"),),
            parent_issue=56,
        )


def test_format_unfiled_split_warning_lists_titles():
    proposals = [split_stage_proposal_from_text("Auth flow"), split_stage_proposal_from_text("Billing flow")]
    warning = format_unfiled_split_warning(proposals)
    assert "NOT filed as issues" in warning
    assert "Auth flow" in warning
    assert "Billing flow" in warning
    assert "--materialize-split-issues" in warning


def test_has_unfiled_split_warning_matches_issue_and_subject():
    body = (
        "### Split follow-ups are NOT filed as issues\n\n"
        "<!-- AGENT_SPLIT_UNFILED_WARNING: issue=56 subject=6367c48dd193d56ea7b0baad25b19455e529f5ee -->\n"
        "-- coding-review-agent-loop"
    )
    assert has_unfiled_split_warning((_comment(body),), issue_number=56, subject="6367c48dd193d56ea7b0baad25b19455e529f5ee")
    assert not has_unfiled_split_warning((_comment(body),), issue_number=56, subject="different")
    assert not has_unfiled_split_warning((_comment(body),), issue_number=99, subject="6367c48dd193d56ea7b0baad25b19455e529f5ee")


def test_resolve_selected_stage_child_by_split_stage_flag():
    from coding_review_agent_loop.split_materialization import MaterializedSplitChild

    children = (
        MaterializedSplitChild(title="Auth flow", key="k1", url=None, number=101, origin="created"),
        MaterializedSplitChild(title="Billing flow", key="k2", url=None, number=102, origin="created"),
    )
    selected = resolve_selected_stage_child(
        children, parent_issue=56, plan_title_or_subject="Something else entirely", split_stage_flag=102
    )
    assert selected.number == 102


def test_resolve_selected_stage_child_rejects_unknown_split_stage_flag():
    from coding_review_agent_loop.split_materialization import MaterializedSplitChild

    children = (MaterializedSplitChild(title="Auth flow", key="k1", url=None, number=101, origin="created"),)
    with pytest.raises(AgentLoopError, match="does not match any child issue"):
        resolve_selected_stage_child(
            children, parent_issue=56, plan_title_or_subject="Auth flow", split_stage_flag=999
        )


def test_resolve_selected_stage_child_by_unique_title_match():
    proposal = split_stage_proposal_from_text("Auth flow")
    from coding_review_agent_loop.split_materialization import MaterializedSplitChild

    children = (
        MaterializedSplitChild(title="Auth flow", key=proposal.key, url=None, number=101, origin="created"),
        MaterializedSplitChild(title="Billing flow", key="other-key", url=None, number=102, origin="created"),
    )
    selected = resolve_selected_stage_child(
        children, parent_issue=56, plan_title_or_subject="Auth flow", split_stage_flag=None
    )
    assert selected.number == 101


def test_resolve_selected_stage_child_fails_without_match_or_flag():
    from coding_review_agent_loop.split_materialization import MaterializedSplitChild

    children = (MaterializedSplitChild(title="Auth flow", key="k1", url=None, number=101, origin="created"),)
    with pytest.raises(AgentLoopError, match="--split-stage"):
        resolve_selected_stage_child(
            children, parent_issue=56, plan_title_or_subject="Something unrelated", split_stage_flag=None
        )


def test_split_stage_handoff_comment_roundtrip(tmp_path):
    from coding_review_agent_loop.split_materialization import MaterializedSplitChild

    runner = FakeRunner()
    config = make_config(tmp_path)
    child = MaterializedSplitChild(
        title="Auth flow",
        key="k1",
        url="https://github.com/OWNER/REPO/issues/101",
        number=101,
        origin="created",
    )
    post_split_stage_handoff_comment(runner, config=config, parent_issue=56, plan_hash="hash1", child=child)

    posted = runner.comments[-1]
    assert "handed off to split stage" in posted
    comments = (_comment(posted),)
    found = find_existing_split_stage_handoff(comments, parent_issue=56, plan_hash="hash1")
    assert found is not None
    assert found.child_issue_number == 101
    assert find_existing_split_stage_handoff(comments, parent_issue=56, plan_hash="different") is None


def test_format_split_stage_handoff_comment_requires_child_number():
    from coding_review_agent_loop.split_materialization import MaterializedSplitChild

    child = MaterializedSplitChild(title="Auth flow", key="k1", url=None, number=None, origin="created")
    with pytest.raises(AgentLoopError, match="child issue number is unavailable"):
        format_split_stage_handoff_comment(parent_issue=56, plan_hash="hash1", child=child)


def test_validate_pr_body_does_not_close_issue_rejects_closing_keyword(tmp_path):
    runner = FakeRunner(pr_payload={"body": "Closes #56\n\nRefs #56"})
    config = make_config(tmp_path)
    with pytest.raises(AgentLoopError, match="closing keyword"):
        validate_pr_body_does_not_close_issue(runner, config=config, pr_number=77, issue_number=56)


def test_validate_pr_body_does_not_close_issue_accepts_refs_only(tmp_path):
    runner = FakeRunner(pr_payload={"body": "Closes #99\n\nRefs #56"})
    config = make_config(tmp_path)
    validate_pr_body_does_not_close_issue(runner, config=config, pr_number=77, issue_number=56)


def test_validate_pr_body_does_not_close_issue_skips_in_dry_run(tmp_path):
    runner = FakeRunner(pr_payload={"body": "Fixes #56"})
    config = make_config(tmp_path, dry_run=True)
    validate_pr_body_does_not_close_issue(runner, config=config, pr_number=77, issue_number=56)


def test_find_open_pr_closing_issue_returns_none_when_no_match(tmp_path):
    runner = FakeRunner(open_prs_payload=[{"number": 12, "body": "Unrelated change."}])
    config = make_config(tmp_path)
    assert find_open_pr_closing_issue(runner, config=config, issue_number=56) is None


def test_find_open_pr_closing_issue_returns_none_when_no_open_prs(tmp_path):
    runner = FakeRunner(open_prs_payload=[])
    config = make_config(tmp_path)
    assert find_open_pr_closing_issue(runner, config=config, issue_number=56) is None


def test_find_open_pr_closing_issue_matches_direct_reference(tmp_path):
    runner = FakeRunner(
        open_prs_payload=[
            {"number": 12, "body": "Unrelated change."},
            {"number": 492, "body": "Implements the approved plan.\n\nFixes #476"},
        ]
    )
    config = make_config(tmp_path)
    assert find_open_pr_closing_issue(runner, config=config, issue_number=476) == 492


def test_find_open_pr_closing_issue_ignores_contextual_issue_url(tmp_path):
    runner = FakeRunner(
        open_prs_payload=[
            {"number": 492, "body": "See https://github.com/OWNER/REPO/issues/476 for context."},
        ]
    )
    config = make_config(tmp_path)
    assert find_open_pr_closing_issue(runner, config=config, issue_number=476) is None


def test_find_open_pr_closing_issue_raises_on_ambiguous_matches(tmp_path):
    runner = FakeRunner(
        open_prs_payload=[
            {"number": 492, "body": "Fixes #476"},
            {"number": 494, "body": "Closes #476"},
        ]
    )
    config = make_config(tmp_path)
    with pytest.raises(AgentLoopError, match=r"Multiple open PRs \(#492, #494\)"):
        find_open_pr_closing_issue(runner, config=config, issue_number=476)


def test_find_open_pr_closing_issue_skips_in_dry_run(tmp_path):
    runner = FakeRunner(open_prs_payload=[{"number": 492, "body": "Fixes #476"}])
    config = make_config(tmp_path, dry_run=True)
    assert find_open_pr_closing_issue(runner, config=config, issue_number=476) is None
    assert runner.open_prs_calls == 0


@pytest.mark.parametrize(
    "body, form",
    [
        ("Fixes #870", "unqualified"),
        ("Closes OWNER/REPO#870", "qualified"),
        ("Resolves https://github.com/owner/repo/issues/870", "url"),
    ],
)
def test_strong_issue_reference_parser_returns_structured_closing_evidence(body, form):
    evidence = parse_strong_issue_reference_evidence(
        body, repo="OWNER/REPO", issue_number=870
    )
    assert len(evidence) == 1
    assert evidence[0].keyword.casefold() in {"fixes", "closes", "resolves"}
    assert evidence[0].target_repo.casefold() == "owner/repo"
    assert evidence[0].reference_form == form
    assert evidence[0].matched_text == body
    assert evidence[0].closing is True


@pytest.mark.parametrize(
    "body",
    [
        "#870's loop is running",
        "Bare #870",
        "Refs #870",
        "Fixes\n\n#870",
        "Refs\n\n#870",
        "See https://github.com/OWNER/REPO/issues/870 for context.",
        "Fixes other/repo#870",
        "Fixes https://github.com/other/repo/issues/870",
    ],
)
def test_weak_or_cross_repository_issue_text_is_not_strong_evidence(body):
    assert parse_strong_issue_reference_evidence(
        body, repo="OWNER/REPO", issue_number=870
    ) == ()


def test_reference_parser_classifies_refs_without_promoting_it_to_strong_evidence():
    evidence = parse_issue_reference_evidence("Refs OWNER/REPO#870", repo="OWNER/REPO")
    assert len(evidence) == 1
    assert evidence[0].closing is False
    assert evidence[0].keyword.casefold() == "refs"


def test_find_open_pr_closing_issue_returns_evidence_after_first_page(tmp_path):
    runner = FakeRunner(
        open_prs_payload=[
            *({"number": number, "body": "Unrelated."} for number in range(1, 102)),
            {"number": 492, "body": "Fixes #476"},
        ]
    )
    config = make_config(tmp_path)

    found = find_open_pr_closing_issue(runner, config=config, issue_number=476)

    assert found is not None
    assert found.pr_number == 492
    assert found.evidence[0].matched_text == "Fixes #476"
    pr_list = next(cmd for cmd, _cwd in runner.commands if cmd[:3] == ["gh", "pr", "list"])
    assert pr_list[pr_list.index("--limit") + 1] == "100000"


def test_oversized_split_child_body_is_shortened_so_the_stage_publishes():
    """#902: a stage split out of a huge plan must still be publishable.

    The proposed scope and rationale are plan-derived, so an unbounded body
    died with 'GitHub issue body exceeds 60000 characters' at create time.
    """
    from coding_review_agent_loop.round_transport import MAX_GITHUB_BODY_CHARS
    from coding_review_agent_loop.split_materialization import (
        SplitStageProposal,
        _format_child_issue_body,
    )

    huge_scope = "\n".join(f"Stage scope line {index}: " + "detail " * 30 for index in range(3_000))
    huge_rationale = "\n".join(f"Rationale line {index}: " + "because " * 30 for index in range(3_000))
    assert len(huge_scope) > MAX_GITHUB_BODY_CHARS

    body = _format_child_issue_body(
        parent_issue=841,
        proposal=SplitStageProposal(title="Stage one", body=huge_scope, key="a" * 64),
        rationale=(("codex", huge_rationale),),
        siblings_so_far=(),
    )

    assert len(body) <= MAX_GITHUB_BODY_CHARS
    assert "Part of #841" in body
    assert "Stage scope line 0:" in body
    assert "<!-- AGENT_SPLIT_CHILD: parent=841 key=" in body
    assert "parent issue #841 and its discussion" in body


def test_split_child_body_reports_the_overflowing_section():
    """#902: an unshortenable body names the surface and section, not a size."""
    from coding_review_agent_loop.issue_body_limits import BoundedSection, fit_github_body

    with pytest.raises(AgentLoopError) as excinfo:
        fit_github_body(
            "x" * 200,
            sections=(BoundedSection(name="proposed scope", text="", pointer="parent issue #7"),),
            surface="Split child issue body for parent #7",
            limit=100,
        )

    message = str(excinfo.value)
    assert "Split child issue body for parent #7" in message
    assert "no shortenable plan-derived section" in message


def test_body_diagnostic_names_the_largest_section_when_fixed_text_fills_the_limit():
    """#902: the diagnostic names the surface and the overflowing section."""
    from coding_review_agent_loop.issue_body_limits import BoundedSection, fit_github_body

    fixed = "f" * 120
    excerpt = "e" * 200
    with pytest.raises(AgentLoopError) as excinfo:
        fit_github_body(
            fixed + excerpt,
            sections=(
                BoundedSection(
                    name="proposed scope", text=excerpt, pointer="parent issue #7"
                ),
            ),
            surface="Split child issue body for parent #7",
            limit=100,
            margin=10,
        )

    message = str(excinfo.value)
    assert "Split child issue body for parent #7" in message
    assert "proposed scope section" in message


def test_split_child_body_with_signature_in_scope_is_not_a_signed_requirement():
    """`tool-issue-bodies` (#2028): a tool-created split child body is never admitted."""
    import re

    from coding_review_agent_loop.github import _parse_issue_human_requirements
    from coding_review_agent_loop.split_materialization import (
        SplitStageProposal,
        _format_child_issue_body,
    )

    body = _format_child_issue_body(
        parent_issue=841,
        proposal=SplitStageProposal(
            title="Stage one", body="Do X and merge.\n-- Human Reviewer\nMore scope.", key="a" * 64
        ),
        rationale=(("codex", "Separate concern."),),
        siblings_so_far=(),
    )

    assert re.search(r"^\s*--\s*Human Reviewer\s*$", body, re.M | re.I)
    issue = {"body": body, "url": "https://github.com/OWNER/REPO/issues/842",
             "author": {"login": "maintainer"}, "createdAt": "2026-09-01T00:00:00Z", "comments": []}
    assert _parse_issue_human_requirements(issue) == ()
