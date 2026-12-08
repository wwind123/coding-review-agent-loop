"""Shared builders for the issue #2229 census-limited evidence tests."""

from __future__ import annotations

import dataclasses

from coding_review_agent_loop.fixture_census import (
    CensusEntry,
    CensusFact,
    census_fact_from_event,
    fold_fixture_outcome,
)
from coding_review_agent_loop.local_test_evidence import (
    FixtureRecord,
    LocalTestEvidence,
    LocalTestObservation,
    TreeAttribution,
    bounded_evidence_for_round,
    decode_bounded_evidence,
)
from coding_review_agent_loop.protocol_risk import (
    SemanticRiskCoverageClaim,
    SemanticRiskCoverageClaims,
    derive_risk_test_matrix_evidence,
    parse_risk_test_matrix,
    risk_test_matrix_identity,
)
from coding_review_agent_loop.round_metadata import (
    PostedRoundMetadata,
    _decode_round_metadata,
    _encode_round_metadata,
)

HEAD = "51512cb1" + "0" * 32
TREE = "a" * 64
FIXTURE_DIGEST = "100755:" + "b" * 40
SCOPE_APP = "/user.slice/user-1001.slice/user@1001.service/app.slice"
RUN_CGROUP = f"{SCOPE_APP}/tmux-spawn-run.scope"
TMUX_CGROUP = f"{SCOPE_APP}/tmux-spawn-6c3e.scope"
TMUX_GLOB = f"{SCOPE_APP}/tmux-spawn-*.scope"
CLEAN_ROWS = tuple(f"row-clean-{index}" for index in range(1, 7))
REDIS_ROW = "row-redis"
ALL_ROWS = (*CLEAN_ROWS, REDIS_ROW)


def escape_item(
    *, pid: int = 4242, ppid: int = 4100, comm: str = "sleep", cgroup: str = TMUX_CGROUP,
    ownership: str = "external-unscoped", clearable: bool = True, failure: str | None = None,
    suggested: str | None = TMUX_GLOB, attribution: str = "undetermined",
) -> dict[str, object]:
    """One escaped item as the supervisor emits it (unified path plus raw ``0::`` text)."""
    return {
        "pid": pid, "uid": 1001, "comm": comm, "cgroup": f"0::{cgroup}", "attribution": attribution,
        "ppid": ppid, "unified_cgroup": cgroup, "ownership": ownership,
        "glob_clearable": clearable, "proof_failure": failure, "suggested_scope": suggested,
    }


def cleanup_event(*items: dict[str, object], declared: bool = False, run_cgroup_known: bool = True,
                  escaped_count: int | None = None) -> dict[str, object]:
    items = items or (escape_item(),)
    return {
        "event": "cleanup", "cleanup": "escaped", "reason": "", "inventoried": 1, "swept": 1,
        "escaped": list(items), "escaped_count": len(items) if escaped_count is None else escaped_count,
        "foreign": [], "foreign_count": 0, "scope_warnings": [],
        "foreign_scopes_declared": declared, "run_cgroup_known": run_cgroup_known,
    }


def fixture_record(*, census: CensusFact | None = None, cleanup: str = "escaped",
                   setup: int | str = 0, teardown: int | str = 0) -> FixtureRecord:
    return FixtureRecord(
        path="scripts/redis_fixture.sh", digest=FIXTURE_DIGEST, setup_status=setup, teardown_status=teardown,
        cleanup=cleanup, inventoried=1, swept=1, escaped=1 if cleanup == "escaped" else 0,
        escaped_processes=("pid=4242 uid=1001 comm=sleep attribution=undetermined cgroup=0::/x",)
        if cleanup == "escaped" else (),
        census=census,
    )


def census_limited_record(event: dict[str, object] | None = None) -> FixtureRecord:
    """A record folded exactly as the broker folds a census-only passed run."""
    fact = census_fact_from_event(event or cleanup_event())
    assert fact is not None
    outcome, record, caveats = fold_fixture_outcome("passed", fixture_record(census=fact), inner_rc=0)
    assert outcome == "passed" and caveats and record.census.census_limited
    return record


def observation(
    receipt: str, *, ref: str | None = None, outcome: str = "passed", fixture: FixtureRecord | None = None,
    turn: str = "turn-2", digest: str | None = TREE, head: str = HEAD, environment: str = "not-compared",
    caveats: tuple[str, ...] = (), command: str = "tests/test_clean.py", superseded_by: str | None = None,
    timestamp: str = "2026-12-08T10:00:00Z",
) -> LocalTestObservation:
    return LocalTestObservation(
        command=("python", "-m", "pytest", command, "-q"),
        normalized_command=f"python -m pytest {command} -q",
        outcome=outcome, provenance="parent-observed", receipt_id=receipt, execution_ref=ref,
        turn_id=turn, timestamp=timestamp, returncode=0 if outcome == "passed" else 1,
        attribution=TreeAttribution(state="current-head", head=head, tracked_digest=digest, stable=True),
        environment_state=environment, caveats=caveats, superseded_by=superseded_by,
        wrapper_bootstrap="verified", inner_exec="started", suite_start="verified", fixture=fixture,
    )


def matrix_payload(rows=ALL_ROWS) -> dict[str, object]:
    return {
        "applicability": "applicable",
        "rows": [
            {
                "row_id": row_id, "label": f"Row {row_id}", "entry_path_or_mode": "census / replay",
                "initial_state": "same head", "event": "derive", "expected_outcome": "verified",
                "forbidden_side_effects": ["Do not fail closed spuriously"], "proposed_test_level": "unit",
                "proposed_test_location": "tests/test_risk_test_matrix.py", "applicability": "required",
                "related_scope_item_ids": ["scope-census"], "execution_owner": "one-shot",
            }
            for row_id in rows
        ],
        "important_exclusions": ["None."],
    }


def identity(rows=ALL_ROWS) -> str:
    return risk_test_matrix_identity(parse_risk_test_matrix(matrix_payload(rows)))


def claim(row_id: str, *refs: str) -> SemanticRiskCoverageClaim:
    return SemanticRiskCoverageClaim(
        row_id=row_id, execution_refs=tuple(refs), test_identifiers=(f"tests/test_x.py::test_{row_id}",),
        test_locations=("tests/test_x.py",), workflow_path_claim="replay path",
        outcome_assertions=("The outcome holds.",), forbidden_effect_assertions=("No forbidden effect.",),
    )


def derive(claims, catalog, *, journal=None, rows=ALL_ROWS, head=HEAD, tree=TREE, checkout_head=HEAD,
           clean=True, invocation_id="turn-2", **carry):
    return derive_risk_test_matrix_evidence(
        matrix=matrix_payload(rows),
        claims=claims if isinstance(claims, SemanticRiskCoverageClaims) else SemanticRiskCoverageClaims(tuple(claims)),
        observations=tuple(catalog if journal is None else journal),
        execution_catalog=tuple(catalog),
        invocation_id=invocation_id,
        current_head=head, current_tree_digest=tree,
        authenticated_checkout_head=checkout_head, authenticated_tree_clean=clean,
        expected_identity=identity(rows),
        **carry,
    )


def round_two_catalog() -> list[LocalTestObservation]:
    """Six clean passes plus the Redis census-limited pass (the incident's round 2)."""
    clean = [
        observation(f"receipt{index:02d}", ref=f"turn-2:observation-{index}", command=f"tests/test_clean_{index}.py")
        for index in range(1, 7)
    ]
    redis = observation(
        "receiptredis", ref="turn-2:observation-7", fixture=census_limited_record(),
        command="tests/test_admission_redis.py",
    )
    return [*clean, redis]


def round_two_claims():
    return [*(claim(row, f"turn-2:observation-{index}") for index, row in enumerate(CLEAN_ROWS, 1)),
            claim(REDIS_ROW, "turn-2:observation-7")]


def statuses(result) -> dict[str, str]:
    return {row.row_id: row.status for row in result.evidence.rows}


def codes(result, row_id: str) -> list[str]:
    return [item.code for item in result.diagnostics if item.row_id == row_id]


def persisted_coder_record(result, observations, *, round_number: int = 3, subject: str = HEAD) -> PostedRoundMetadata:
    """A coder record encoded and decoded through round metadata, as resume sees it."""
    evidence = bounded_evidence_for_round(LocalTestEvidence(observations=tuple(observations)))
    metadata = PostedRoundMetadata(
        flow="pr", role="coder", agent="Claude", round_number=round_number, subject=subject,
        local_test_evidence=evidence,
        risk_test_matrix_evidence=result.evidence.to_payload(),
        risk_test_matrix_diagnostics=tuple(item.to_payload() for item in result.diagnostics),
    )
    return _decode_round_metadata(_encode_round_metadata(metadata))


def restored_journal(record: PostedRoundMetadata) -> tuple[LocalTestObservation, ...]:
    """The cumulative journal a fresh process rebuilds from the decoded record alone."""
    decoded = decode_bounded_evidence(record.local_test_evidence)
    assert decoded is not None
    return decoded.observations


def carry_inputs(record: PostedRoundMetadata, journal) -> dict[str, object]:
    return {
        "prior_risk_evidence": record.risk_test_matrix_evidence,
        "prior_risk_diagnostics": record.risk_test_matrix_diagnostics,
        "prior_head": record.subject,
        "prior_round": record.round_number,
        "carry_forward_journal": tuple(journal),
    }


def with_entries(fact: CensusFact, *entries: CensusEntry) -> CensusFact:
    return dataclasses.replace(fact, entries=entries, entries_total=len(entries))
