import coding_review_agent_loop.salvage as salvage_module
from coding_review_agent_loop.github import IssueComment
from coding_review_agent_loop.salvage import (
    RemoteSalvageRecord,
    SalvageContext,
    capture_salvage_artifacts,
    find_latest_remote_salvage,
    latest_salvage_context,
    post_salvage_comment,
    render_remote_salvage_summary,
)
from agent_loop_helpers import FakeRunner, make_config
from coding_review_agent_loop.decomposition import approved_plan_hash
from issue_loop_test_helpers import _write_salvage_summary
from coding_review_agent_loop.salvage import latest_salvage_summary

CLEAN_PATCH = (
    "diff --git a/file.txt b/file.txt\n"
    "--- a/file.txt\n"
    "+++ b/file.txt\n"
    "@@ -1 +1 @@\n"
    "-old\n"
    "+new\n"
)


def _capture(tmp_path, *, patch_text=CLEAN_PATCH, context=None, subdir="checkout"):
    checkout = tmp_path / subdir
    checkout.mkdir(parents=True, exist_ok=True)
    runner = FakeRunner(
        git_diff=patch_text,
        git_status=" M file.txt\n",
        git_diff_stat=" file.txt | 2 +-\n",
        git_diff_check="",
    )
    context = context or SalvageContext(
        repo="OWNER/REPO",
        issue_number=56,
        scope="issue-implementation",
        agent="claude",
        run_id="run-1",
        approved_plan_hash="hash-1",
    )
    artifacts = capture_salvage_artifacts(
        runner,
        checkout=checkout,
        log_dir=tmp_path / "logs",
        context=context,
        failure_category="transient",
        failure_reason="agent failed",
        required_marker="<!-- AGENT_PR: <number> -->",
        result=None,
    )
    assert artifacts is not None
    return runner, artifacts, context


def _comments_from_runner(runner):
    return [
        IssueComment(author="bot", created_at=raw["createdAt"], body=raw["body"])
        for raw in runner.issue_comments
    ]


def test_post_salvage_comment_round_trips_metadata_fields(tmp_path):
    runner, artifacts, context = _capture(tmp_path)
    config = make_config(tmp_path)

    posted = post_salvage_comment(
        runner,
        config=config,
        artifacts=artifacts,
        context=context,
        failure_category="transient",
        failure_reason="agent failed",
    )

    assert posted is True
    assert len(runner.issue_comments) == 1
    body = runner.issue_comments[0]["body"]
    assert "<!-- AGENT_SALVAGE:" in body

    record = find_latest_remote_salvage(
        _comments_from_runner(runner),
        repo="OWNER/REPO",
        issue_number=56,
        scope="issue-implementation",
        approved_plan_hash="hash-1",
    )
    assert record is not None
    assert record.repo == "OWNER/REPO"
    assert record.issue_number == 56
    assert record.scope == "issue-implementation"
    assert record.agent == "claude"
    assert record.run_id == "run-1"
    assert record.approved_plan_hash == "hash-1"
    assert record.failure_category == "transient"
    assert record.failure_reason == "agent failed"
    assert record.patch_included is True
    assert record.patch_text == CLEAN_PATCH


def test_patch_omitted_when_over_size_limit(tmp_path):
    oversized_patch = CLEAN_PATCH + ("+padding line\n" * 5000)
    runner, artifacts, context = _capture(tmp_path, patch_text=oversized_patch)
    config = make_config(tmp_path, salvage_comment_patch_max_bytes=100)

    post_salvage_comment(
        runner,
        config=config,
        artifacts=artifacts,
        context=context,
        failure_category="transient",
        failure_reason="agent failed",
    )

    record = find_latest_remote_salvage(
        _comments_from_runner(runner),
        repo="OWNER/REPO",
        issue_number=56,
        scope="issue-implementation",
        approved_plan_hash="hash-1",
    )
    assert record.patch_exists is True
    assert record.patch_included is False
    assert record.patch_text is None
    assert "local-only" in runner.issue_comments[0]["body"]


def test_patch_omitted_when_binary(tmp_path):
    binary_patch = CLEAN_PATCH + "GIT binary patch\n1234 bytes of nonsense\n"
    runner, artifacts, context = _capture(tmp_path, patch_text=binary_patch)
    config = make_config(tmp_path)

    post_salvage_comment(
        runner,
        config=config,
        artifacts=artifacts,
        context=context,
        failure_category="transient",
        failure_reason="agent failed",
    )

    record = find_latest_remote_salvage(
        _comments_from_runner(runner),
        repo="OWNER/REPO",
        issue_number=56,
        scope="issue-implementation",
        approved_plan_hash="hash-1",
    )
    assert record.patch_included is False
    assert record.patch_text is None


def test_patch_omitted_when_secret_pattern_detected(tmp_path):
    secret_patch = CLEAN_PATCH + "+aws_key = AKIAABCDEFGHIJKLMNOP\n"
    runner, artifacts, context = _capture(tmp_path, patch_text=secret_patch)
    config = make_config(tmp_path)

    post_salvage_comment(
        runner,
        config=config,
        artifacts=artifacts,
        context=context,
        failure_category="transient",
        failure_reason="agent failed",
    )

    record = find_latest_remote_salvage(
        _comments_from_runner(runner),
        repo="OWNER/REPO",
        issue_number=56,
        scope="issue-implementation",
        approved_plan_hash="hash-1",
    )
    assert record.patch_included is False
    assert record.patch_text is None


def test_post_salvage_comment_skips_ineligible_scopes(tmp_path):
    runner, artifacts, context = _capture(
        tmp_path,
        context=SalvageContext(
            repo="OWNER/REPO",
            issue_number=56,
            scope="pr-followup",
            agent="claude",
        ),
    )
    config = make_config(tmp_path)

    posted = post_salvage_comment(
        runner,
        config=config,
        artifacts=artifacts,
        context=context,
        failure_category="transient",
        failure_reason="agent failed",
    )

    assert posted is False
    assert runner.issue_comments == []


def test_post_salvage_comment_skips_when_disabled_or_dry_run(tmp_path):
    runner, artifacts, context = _capture(tmp_path)

    disabled_config = make_config(tmp_path, salvage_comments=False)
    assert (
        post_salvage_comment(
            runner,
            config=disabled_config,
            artifacts=artifacts,
            context=context,
            failure_category="transient",
            failure_reason="agent failed",
        )
        is False
    )

    dry_run_config = make_config(tmp_path, dry_run=True)
    assert (
        post_salvage_comment(
            runner,
            config=dry_run_config,
            artifacts=artifacts,
            context=context,
            failure_category="transient",
            failure_reason="agent failed",
        )
        is False
    )
    assert runner.issue_comments == []


def test_post_salvage_comment_swallows_posting_failure(tmp_path, monkeypatch, capsys):
    runner, artifacts, context = _capture(tmp_path)
    config = make_config(tmp_path, quiet=False)

    def boom(*args, **kwargs):
        raise salvage_module.AgentLoopError("gh unavailable")

    monkeypatch.setattr(salvage_module, "post_issue_comment", boom)

    posted = post_salvage_comment(
        runner,
        config=config,
        artifacts=artifacts,
        context=context,
        failure_category="transient",
        failure_reason="agent failed",
    )

    assert posted is False
    assert "salvage comment posting failed" in capsys.readouterr().err


def test_render_remote_salvage_summary_includes_patch_verbatim_when_included():
    record = RemoteSalvageRecord(
        created_at_ns=1,
        repo="OWNER/REPO",
        issue_number=56,
        scope="issue-implementation",
        agent="claude",
        run_id="run-1",
        approved_plan_hash="hash-1",
        failure_category="transient",
        failure_reason="agent failed",
        changed_files=" M file.txt",
        diff_stat=" file.txt | 2 +-",
        local_directory="/tmp/some/old/workdir/salvage/run-1-claude-issue-implementation",
        patch_exists=True,
        patch_included=True,
        patch_text=CLEAN_PATCH,
    )

    summary = render_remote_salvage_summary(record)

    assert "recovered from a GitHub issue comment" in summary
    assert CLEAN_PATCH in summary
    assert "local-only" not in summary


def test_render_remote_salvage_summary_omits_patch_block_when_not_included():
    record = RemoteSalvageRecord(
        created_at_ns=1,
        repo="OWNER/REPO",
        issue_number=56,
        scope="issue-implementation",
        agent="claude",
        run_id="run-1",
        approved_plan_hash=None,
        failure_category="transient",
        failure_reason="agent failed",
        changed_files=" M file.txt",
        diff_stat=" file.txt | 2 +-",
        local_directory="/tmp/some/old/workdir/salvage/run-1-claude-issue-implementation",
        patch_exists=True,
        patch_included=False,
        patch_text=None,
    )

    summary = render_remote_salvage_summary(record)

    assert "local-only" in summary
    assert "```diff" not in summary


def test_latest_salvage_context_merge_prefers_newer_remote(tmp_path, monkeypatch):
    counter = iter([100, 200])
    monkeypatch.setattr(salvage_module.time, "time_ns", lambda: next(counter))

    runner, artifacts, context = _capture(tmp_path)
    config = make_config(tmp_path)
    post_salvage_comment(
        runner,
        config=config,
        artifacts=artifacts,
        context=context,
        failure_category="transient",
        failure_reason="remote is newer",
    )

    summary = latest_salvage_context(
        tmp_path / "logs",
        _comments_from_runner(runner),
        repo="OWNER/REPO",
        issue_number=56,
        scope="issue-implementation",
        approved_plan_hash="hash-1",
    )
    assert summary is not None
    assert "recovered from a GitHub issue comment" in summary
    assert "remote is newer" in summary


def test_latest_salvage_context_merge_ties_prefer_local(tmp_path, monkeypatch):
    monkeypatch.setattr(salvage_module.time, "time_ns", lambda: 100)

    runner, artifacts, context = _capture(tmp_path)
    config = make_config(tmp_path)
    post_salvage_comment(
        runner,
        config=config,
        artifacts=artifacts,
        context=context,
        failure_category="transient",
        failure_reason="remote failure reason",
    )

    summary = latest_salvage_context(
        tmp_path / "logs",
        _comments_from_runner(runner),
        repo="OWNER/REPO",
        issue_number=56,
        scope="issue-implementation",
        approved_plan_hash="hash-1",
    )
    assert summary is not None
    assert "recovered from a GitHub issue comment" not in summary
    assert "The claude agent failed before producing a valid public response" in summary


def test_find_latest_remote_salvage_filters_plan_hash_scope_repo_issue(tmp_path):
    runner, artifacts, context = _capture(tmp_path)
    config = make_config(tmp_path)
    post_salvage_comment(
        runner,
        config=config,
        artifacts=artifacts,
        context=context,
        failure_category="transient",
        failure_reason="agent failed",
    )
    comments = _comments_from_runner(runner)

    assert find_latest_remote_salvage(
        comments, repo="OWNER/OTHER", issue_number=56, scope="issue-implementation", approved_plan_hash="hash-1"
    ) is None
    assert find_latest_remote_salvage(
        comments, repo="OWNER/REPO", issue_number=99, scope="issue-implementation", approved_plan_hash="hash-1"
    ) is None
    assert find_latest_remote_salvage(
        comments, repo="OWNER/REPO", issue_number=56, scope="approved-plan-implementation", approved_plan_hash="hash-1"
    ) is None
    assert find_latest_remote_salvage(
        comments, repo="OWNER/REPO", issue_number=56, scope="issue-implementation", approved_plan_hash="different-hash"
    ) is None
    assert find_latest_remote_salvage(
        comments, repo="OWNER/REPO", issue_number=56, scope="issue-implementation", approved_plan_hash="hash-1"
    ) is not None


def test_find_latest_remote_salvage_skips_malformed_markers():
    comments = [
        IssueComment(author="bot", created_at="2026-01-01T00:00:00Z", body="<!-- AGENT_SALVAGE: not-valid-base64!! -->"),
        IssueComment(author="bot", created_at="2026-01-01T00:00:01Z", body="<!-- AGENT_SALVAGE: aGVsbG8= -->"),
    ]

    assert find_latest_remote_salvage(
        comments, repo="OWNER/REPO", issue_number=56, scope="issue-implementation", approved_plan_hash=None
    ) is None


def test_latest_salvage_summary_filters_approved_plan_hash(tmp_path):
    config = make_config(tmp_path)
    plan_hash = approved_plan_hash("Plan:\n- Current.")
    _write_salvage_summary(
        config,
        name="old-plan",
        summary="stale approved-plan summary",
        created_at_ns=5,
        scope="approved-plan-implementation",
        approved_plan_hash_value=approved_plan_hash("Plan:\n- Old."),
    )
    _write_salvage_summary(
        config,
        name="current-plan",
        summary="current approved-plan summary",
        created_at_ns=4,
        scope="approved-plan-implementation",
        approved_plan_hash_value=plan_hash,
    )

    summary = latest_salvage_summary(
        config.log_dir,
        repo=config.repo,
        issue_number=56,
        scope="approved-plan-implementation",
        approved_plan_hash=plan_hash,
    )

    assert summary == "current approved-plan summary"


def test_terminal_and_historical_renderers_use_existing_category(tmp_path):
    for category in ["valid-terminal-stop", "transient"]:
        config = make_config(tmp_path / category)
        runner = FakeRunner(git_diff=CLEAN_PATCH, git_status="M  file.txt\n")
        context = SalvageContext(repo=config.repo, issue_number=56, scope="issue-implementation", agent="claude")
        artifacts = capture_salvage_artifacts(
            runner, checkout=config.claude_dir, log_dir=config.log_dir, context=context,
            failure_category=category, failure_reason="stop reason", required_marker="", result=None,
        )
        assert artifacts
        assert post_salvage_comment(runner, config=config, artifacts=artifacts, context=context,
                                    failure_category=category, failure_reason="stop reason")
        record = find_latest_remote_salvage(_comments_from_runner(runner), repo=config.repo,
                                           issue_number=56, scope=context.scope)
        assert record
        for text in [artifacts.summary, runner.issue_comments[0]["body"], render_remote_salvage_summary(record)]:
            if category == "valid-terminal-stop":
                assert "valid terminal response" in text
                assert "failed before producing" not in text
                assert "present but failed validation" not in text
                assert "missing or invalid" not in text
            else:
                assert "failed before producing a valid public response" in text


# --- #2255: committed but unpushed work is salvaged, never reported as "no diff" ---

import json as _json  # noqa: E402

import pytest  # noqa: E402

import coding_review_agent_loop.workdirs as _workdirs  # noqa: E402
from coding_review_agent_loop.salvage import (  # noqa: E402
    SalvageCaptureError,
    _record_from_payload,
    capture_terminal_salvage,
)
from salvage_git_helpers import GitRunner, commit_change, git, make_issue_repo  # noqa: E402

_NO_DIFF = "No eligible tracked/staged diff"


def _ctx_2255():
    return SalvageContext(
        repo="OWNER/REPO", issue_number=2598, scope="issue-implementation",
        agent="codex", run_id="run-2255",
    )


def _capture_2255(runner, checkout, log_dir, *, base="main"):
    return capture_salvage_artifacts(
        runner, checkout=checkout, log_dir=log_dir, context=_ctx_2255(),
        failure_category="invalid-response", failure_reason="coder response invalid",
        required_marker="", result=None, base_branch=base,
    )


def _terminal_2255(tmp_path, monkeypatch, checkout, runner, **overrides):
    config = make_config(tmp_path / "cfg", base=overrides.pop("base", "main"), **overrides)
    monkeypatch.setattr(_workdirs, "active_workdir", lambda _config: checkout)
    diagnostic = capture_terminal_salvage(
        runner, config=config, context=_ctx_2255(), reason="coder stopped without a PR",
    )
    return config, diagnostic


def test_terminal_salvage_preserves_committed_unpushed_work(tmp_path, monkeypatch):
    checkout = make_issue_repo(tmp_path / "repo")
    sha = commit_change(checkout, "new\n", "Implement the fix")
    runner = GitRunner()

    config, diagnostic = _terminal_2255(tmp_path, monkeypatch, checkout, runner)

    assert _NO_DIFF not in diagnostic
    assert "1 unpushed commit(s) ahead of main on issue-2598-work were preserved" in diagnostic
    (artifacts_dir,) = (config.log_dir / "salvage").iterdir()
    patch = (artifacts_dir / "partial.patch").read_text(encoding="utf-8")
    assert "+new" in patch and "-old" in patch
    bundle = artifacts_dir / "unpushed.bundle"
    git(checkout, "bundle", "verify", str(bundle))
    assert sha in (artifacts_dir / "unpushed-commits.txt").read_text(encoding="utf-8")
    metadata = _json.loads((artifacts_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["unpushed_commit_count"] == 1
    assert metadata["unpushed_commits"] == [{"sha": sha, "subject": "Implement the fix"}]
    assert metadata["base_branch"] == "main" and metadata["branch"] == "issue-2598-work"
    assert metadata["bundle"] == str(bundle)
    # Nothing was pushed and no PR was opened.
    assert not any(call[1] == "push" for call in runner.git_calls)
    assert not any(cmd[:3] == ["gh", "pr", "create"] for cmd, *_ in runner.commands)
    assert "issue-2598-work" not in git(checkout, "ls-remote", "origin")


def test_committed_and_uncommitted_changes_share_one_patch(tmp_path):
    checkout = make_issue_repo(tmp_path / "repo")
    commit_change(checkout, "new\n", "Committed part")
    (checkout / "other.txt").write_text("x\n", encoding="utf-8")
    git(checkout, "add", "other.txt")

    artifacts = _capture_2255(GitRunner(), checkout, tmp_path / "logs")

    patch = artifacts.patch_path.read_text(encoding="utf-8")
    assert "+new" in patch and "other.txt" in patch
    assert artifacts.diff_base == git(checkout, "rev-parse", "origin/main").strip()


def test_no_unpushed_commits_and_clean_tree_keeps_no_diff_result(tmp_path, monkeypatch):
    checkout = make_issue_repo(tmp_path / "repo")

    assert _capture_2255(GitRunner(), checkout, tmp_path / "logs") is None
    assert not (tmp_path / "logs" / "salvage").exists()
    config, diagnostic = _terminal_2255(tmp_path, monkeypatch, checkout, GitRunner())
    assert _NO_DIFF in diagnostic
    assert not (config.log_dir / "salvage").exists()


def test_commits_already_on_a_remote_ref_are_not_unpushed(tmp_path):
    checkout = make_issue_repo(tmp_path / "repo")
    commit_change(checkout, "new\n", "Pushed work")
    git(checkout, "push", "-q", "origin", "HEAD:refs/heads/issue-2598-work")
    git(checkout, "fetch", "-q", "origin")

    assert _capture_2255(GitRunner(), checkout, tmp_path / "logs") is None


def test_mixed_pushed_and_unpushed_commits_report_only_unpushed(tmp_path):
    checkout = make_issue_repo(tmp_path / "repo")
    commit_change(checkout, "pushed\n", "Pushed work")
    git(checkout, "push", "-q", "origin", "HEAD:refs/heads/issue-2598-work")
    git(checkout, "fetch", "-q", "origin")
    unpushed = commit_change(checkout, "local\n", "Local only", name="local.txt")

    artifacts = _capture_2255(GitRunner(), checkout, tmp_path / "logs")

    assert artifacts.unpushed_commits == ((unpushed, "Local only"),)
    assert "1 unpushed commit(s)" in artifacts.summary
    assert "Pushed work" not in artifacts.unpushed_commits_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("failing", ["log", "rev-parse"])
def test_probe_failure_with_clean_tree_is_a_capture_failure(tmp_path, monkeypatch, failing):
    checkout = make_issue_repo(tmp_path / "repo")
    commit_change(checkout, "new\n", "Committed work")

    with pytest.raises(SalvageCaptureError, match="could not determine whether unpushed commits exist"):
        _capture_2255(GitRunner(fail_git=(failing,)), checkout, tmp_path / "logs")

    config, diagnostic = _terminal_2255(
        tmp_path, monkeypatch, checkout, GitRunner(fail_git=(failing,))
    )
    assert diagnostic.startswith("\nTerminal salvage capture failed")
    assert "preserving the original terminal reason" in diagnostic
    assert _NO_DIFF not in diagnostic


def test_probe_failure_with_dirty_tree_captures_head_diff_with_note(tmp_path):
    checkout = make_issue_repo(tmp_path / "repo")
    commit_change(checkout, "new\n", "Committed work")
    (checkout / "file.txt").write_text("dirty\n", encoding="utf-8")

    artifacts = _capture_2255(GitRunner(fail_git=("log",)), checkout, tmp_path / "logs")

    assert artifacts is not None
    assert artifacts.probe_error and "simulated probe failure" in artifacts.probe_error
    assert "+dirty" in artifacts.patch_path.read_text(encoding="utf-8")
    assert "committed work may be missing" in artifacts.summary
    metadata = _json.loads(artifacts.metadata_path.read_text(encoding="utf-8"))
    assert "simulated probe failure" in metadata["unpushed_probe_error"]


def _publish_and_resume(tmp_path, checkout, *, patch_max_bytes=200_000):
    runner = GitRunner()
    config = make_config(tmp_path / "cfg", base="main", salvage_comment_patch_max_bytes=patch_max_bytes)
    context = _ctx_2255()
    artifacts = capture_salvage_artifacts(
        runner, checkout=checkout, log_dir=config.log_dir, context=context,
        failure_category="invalid-response", failure_reason="coder response invalid",
        required_marker="", result=None, base_branch="main",
    )
    assert post_salvage_comment(
        runner, config=config, artifacts=artifacts, context=context,
        failure_category="invalid-response", failure_reason="coder response invalid",
    )
    comments = _comments_from_runner(runner)
    # A rerun on another host: no local record, only the breadcrumb.
    remote = latest_salvage_context(
        tmp_path / "empty-logs", comments, repo="OWNER/REPO", issue_number=2598,
        scope="issue-implementation",
    )
    # A rerun on the same host: the newer-or-equal local record wins ties.
    local = latest_salvage_context(
        config.log_dir, comments, repo="OWNER/REPO", issue_number=2598,
        scope="issue-implementation",
    )
    return artifacts, runner.issue_comments[0]["body"], remote, local


def test_resume_context_names_unpushed_commits_with_empty_net_diff(tmp_path):
    checkout = make_issue_repo(tmp_path / "repo")
    first = commit_change(checkout, "new\n", "Change")
    second = commit_change(checkout, "old\n", "Revert change")

    artifacts, body, remote, local = _publish_and_resume(tmp_path, checkout)

    assert artifacts is not None
    assert artifacts.patch_path.read_text(encoding="utf-8") == ""
    assert artifacts.bundle_path is not None and artifacts.bundle_path.is_file()
    for text in (remote, local):
        assert "2 unpushed commit(s) ahead of `main`" in text
        assert "`issue-2598-work`" in text
        assert first[:12] in text and second[:12] in text
        assert str(artifacts.bundle_path) in text
        assert f"git fetch {artifacts.bundle_path} HEAD" in text
    assert "Host-local bundle" in body
    # The bundle itself is never uploaded.
    assert "unpushed.bundle" in body
    assert "PACK" not in body


def test_resume_context_names_unpushed_commits_when_patch_omitted_by_policy(tmp_path):
    checkout = make_issue_repo(tmp_path / "repo")
    commit_change(checkout, "new\n" * 200, "Large change")

    artifacts, body, remote, _local = _publish_and_resume(tmp_path, checkout, patch_max_bytes=10)

    marker = salvage_module.AGENT_SALVAGE_MARKER_RE.search(body)
    payload = salvage_module._decode_json_payload(marker.group("payload"))
    assert payload["patch_included"] is False and "patch_text" not in payload
    assert payload["schema_version"] == 1
    assert payload["unpushed_commit_count"] == 1
    assert "1 unpushed commit(s) ahead of `main`" in remote
    assert str(artifacts.bundle_path) in remote


def test_secret_flagged_commit_subjects_are_dropped_from_breadcrumb(tmp_path):
    checkout = make_issue_repo(tmp_path / "repo")
    commit_change(checkout, "new\n", "add password=hunter2 fixture")

    _artifacts, body, remote, _local = _publish_and_resume(tmp_path, checkout)

    assert "hunter2" not in body
    assert "hunter2" not in remote
    assert "1 unpushed commit(s)" in remote


def test_legacy_breadcrumb_without_unpushed_fields_still_parses():
    legacy = {
        "schema_version": 1, "created_at_ns": 5, "repo": "OWNER/REPO", "issue_number": 7,
        "scope": "issue-implementation", "agent": "claude", "failure_category": "transient",
        "failure_reason": "x", "changed_files": "", "diff_stat": "", "local_directory": "/d",
        "patch_exists": True, "patch_included": False,
    }

    record = _record_from_payload(legacy)

    assert record is not None
    assert record.unpushed_commit_count == 0 and record.unpushed_commits == ()
    assert "Unpushed Commits" not in render_remote_salvage_summary(record)


def test_payload_commit_list_is_bounded(tmp_path):
    checkout = make_issue_repo(tmp_path / "repo")
    for index in range(55):
        commit_change(checkout, f"v{index}\n", f"step {index} " + "s" * 400)
    artifacts = _capture_2255(GitRunner(), checkout, tmp_path / "logs")

    payload = salvage_module._build_salvage_payload(
        artifacts=artifacts, context=_ctx_2255(), failure_category="invalid-response",
        failure_reason="r", patch_max_bytes=100_000,
    )

    assert payload["unpushed_commit_count"] == 55
    assert len(payload["unpushed_commits"]) == 50
    assert all(len(entry["subject"]) <= 200 for entry in payload["unpushed_commits"])
    record = _record_from_payload(payload)
    assert "5 more not listed" in render_remote_salvage_summary(record)



_LONG_SECRET = "password=" + "Zq9" * 120  # the prefix falls outside a 200/500-char tail


@pytest.mark.parametrize(
    "field, overrides",
    [
        ("commit subjects", {"unpushed_commits": (("a" * 40, _LONG_SECRET),)}),
        ("commit subjects", {"unpushed_commits": (("a" * 40, "short"), ("b" * 40, _LONG_SECRET))}),
        ("branch", {"branch": "issue-" + _LONG_SECRET}),
        ("base branch", {"base_branch": "main-" + _LONG_SECRET}),
        ("probe error", {"probe_error": "fatal: " + _LONG_SECRET + " " + "x" * 600}),
    ],
)
def test_breadcrumb_scans_original_text_before_truncating(tmp_path, field, overrides):
    values = {
        "base_branch": "main", "branch": "issue-x", "diff_base": "c" * 40,
        "unpushed_commits": (("a" * 40, "ordinary subject"),),
    }
    values.update(overrides)
    missing = tmp_path / "missing"
    artifacts = salvage_module.SalvageArtifacts(
        directory=missing, patch_path=missing / "p", changed_files_path=missing / "c",
        diff_stat_path=missing / "d", diff_check_path=missing / "k",
        summary_path=missing / "s", metadata_path=missing / "m", summary="", **values,
    )

    payload = salvage_module._build_salvage_payload(
        artifacts=artifacts, context=_ctx_2255(), failure_category="invalid-response",
        failure_reason="r", patch_max_bytes=100_000,
    )
    body = salvage_module._render_clamped_salvage_comment(payload)
    rendered = render_remote_salvage_summary(_record_from_payload(payload))

    secret_tail = "Zq9" * 20
    for text in (_json.dumps(payload), body, rendered):
        assert secret_tail not in text
    assert field in payload["unpushed_commits_note"]
    assert payload["unpushed_commit_count"] == len(values["unpushed_commits"])
