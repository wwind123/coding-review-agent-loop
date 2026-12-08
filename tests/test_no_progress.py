"""The single record-derived no-progress detector (#2097, stage 1 of #2067)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from coding_review_agent_loop import no_progress as np
from coding_review_agent_loop import review_step_back as sb
from coding_review_agent_loop.errors import parse_human_decision
from coding_review_agent_loop.no_progress import (
    NO_PROGRESS_PREFIX_TEXT,
    NoProgressObservation as Obs,
    blocking_item_ids,
    defers_to_evidence_stall,
    no_progress_decision,
    pr_no_progress_observations,
    render_no_progress_item_lines,
    render_no_progress_message,
)
from coding_review_agent_loop.protocol import UnresolvedReviewItem
from coding_review_agent_loop.round_closure import (
    ROUND_CLOSED_INCOMPLETE_PHASE,
    build_round_closure_payload,
)
from coding_review_agent_loop.round_metadata import PostedRoundMetadata, PostedRoundRecord

H = "a" * 40
H2 = "b" * 40
IDS = frozenset({"item-1", "item-2"})
SRC = Path(__file__).resolve().parents[1] / "src" / "coding_review_agent_loop"


# --- the pure decision --------------------------------------------------------


def _window(*subjects_and_ids, start=1):
    return [
        Obs(start + offset, subject, frozenset(ids))
        for offset, (subject, ids) in enumerate(subjects_and_ids)
    ]


def test_k_identical_completed_rounds_matching_the_live_candidate_stop():
    """`pr-k-unchanged` (unit)."""
    decision = no_progress_decision(
        _window((H, IDS), (H, IDS), (H, IDS)), live_subject=H, live_blocking_ids=IDS, k=3,
    )
    assert decision == np.NoProgressDecision(H, IDS, (1, 2, 3), 3)
    assert no_progress_decision(
        _window((H, IDS), (H, IDS), (H, IDS)), live_subject=H, live_blocking_ids=IDS, k=3,
        through_round=3,
    ) is not None


@pytest.mark.parametrize(
    "case",
    ["ids-gain", "ids-lose", "subject-change", "empty", "too-few", "gap", "through-round"],
)
def test_any_change_inside_the_window_means_no_stop(case):
    """`pr-ids-change`: an ID gained or lost on the same head never stops."""
    window = _window((H, IDS), (H, IDS), (H, IDS))
    live_ids = IDS
    through = None
    if case == "ids-gain":
        window[1] = Obs(2, H, IDS | {"item-3"})
    elif case == "ids-lose":
        window[2] = Obs(3, H, frozenset({"item-1"}))
        live_ids = frozenset({"item-1"})
    elif case == "subject-change":
        window[0] = Obs(1, H2, IDS)
    elif case == "empty":
        window = _window((H, ()), (H, ()), (H, ()))
        live_ids = frozenset()
    elif case == "too-few":
        window = window[:2]
    elif case == "gap":
        window[2] = Obs(4, H, IDS)
    elif case == "through-round":
        through = 4  # round 4 completed but is not an observation
    assert no_progress_decision(
        window, live_subject=H, live_blocking_ids=live_ids, k=3, through_round=through,
    ) is None


@pytest.mark.parametrize(
    "live_subject,live_ids",
    [(H2, IDS), (H, frozenset({"item-1"})), (None, IDS)],
    ids=["moved-head", "changed-ids", "unknown-head"],
)
def test_a_live_candidate_that_differs_from_the_window_never_stops(live_subject, live_ids):
    """`pr-head-moves` (unit): the unreviewed live candidate is compared, never counted."""
    window = _window((H, IDS), (H, IDS), (H, IDS))
    assert no_progress_decision(
        window, live_subject=live_subject, live_blocking_ids=live_ids, k=3,
    ) is None
    # The live candidate is not appended: K-1 rounds plus a matching live
    # candidate are still too few.
    assert no_progress_decision(
        window[:2], live_subject=H, live_blocking_ids=IDS, k=3,
    ) is None


def test_k_one_stops_on_one_completed_round_and_k_below_one_never_does():
    window = _window((H, IDS))
    assert no_progress_decision(window, live_subject=H, live_blocking_ids=IDS, k=1) is not None
    for k in (0, -1, True):
        assert no_progress_decision(window, live_subject=H, live_blocking_ids=IDS, k=k) is None


def test_only_the_last_k_observations_count():
    window = _window((H2, IDS), (H, IDS), (H, IDS), (H, IDS))
    decision = no_progress_decision(window, live_subject=H, live_blocking_ids=IDS, k=3)
    assert decision is not None and decision.rounds == (2, 3, 4)


# --- blocking semantics -------------------------------------------------------


def _item(item_id, status="blocking", **changes):
    return UnresolvedReviewItem(
        item_id=item_id, reviewer="Codex", source_round=1, text=f"text of {item_id}",
        status=status, **changes,
    )


def test_blocking_ids_exclude_future_inert_and_machine_items():
    items = [
        _item("item-1"),
        _item("item-2", status="same-pr"),
        _item("item-3", status="future"),
        _item("item-4", status="resolved"),
        _item("item-5", status="converted", evidence_row_ids=("row-a",), converted_row_ids=("row-a",)),
        _item(
            "item-6", authority="machine", obligation_kind="human-exact-head-evidence",
            lifecycle="evidence_frozen", candidate_head_sha=H, obligation_identity="request-6",
        ),
    ]
    assert blocking_item_ids(items) == frozenset({"item-1", "item-2"})


def test_evidence_deferral_requires_every_item_tagged_with_unsatisfied_rows():
    """`pr-evidence-owned` (unit)."""
    rows = frozenset({"row-a", "row-b"})
    assert defers_to_evidence_stall({"item-1": ("row-a",), "item-2": ("row-b",)}, rows)
    assert not defers_to_evidence_stall({"item-1": ("row-a",), "item-2": ()}, rows)
    assert not defers_to_evidence_stall({"item-1": ("row-c",)}, rows)
    assert not defers_to_evidence_stall({"item-1": ("row-a",)}, None)
    assert not defers_to_evidence_stall({}, rows)


# --- observation derivation from durable records -------------------------------


def _review(index, round_number, subject, *, agent="Codex"):
    return PostedRoundRecord(
        index=index,
        metadata=PostedRoundMetadata(
            flow="pr", role="reviewer", agent=agent, round_number=round_number,
            subject=subject, state="blocking",
        ),
        body="",
    )


def _coder(index, round_number, subject, *, dispatch=H, items=None, **changes):
    return PostedRoundRecord(
        index=index,
        metadata=PostedRoundMetadata(
            flow="pr", role="coder", agent="Claude", round_number=round_number,
            subject=subject, followup_dispatch_head=dispatch,
            prior_items=tuple(items if items is not None else (_item("item-1"), _item("item-2"))),
            **changes,
        ),
        body="",
    )


def _history(rounds=3, *, dispatch=H):
    """Sequential default mode: review N, then the coder record numbered N+1."""
    records = []
    for n in range(1, rounds + 1):
        records.append(_review(10 * n, n, H))
        records.append(_coder(10 * n + 5, n + 1, H, dispatch=dispatch))
    return records


def test_observations_come_from_the_coder_record_after_each_round():
    """`pr-sequential-default-observations` (unit): no reconciliation summary needed."""
    observations = pr_no_progress_observations(_history())
    assert observations == tuple(Obs(n, H, IDS) for n in (1, 2, 3))
    assert no_progress_decision(
        observations, live_subject=H, live_blocking_ids=IDS, k=3, through_round=3,
    ) is not None


def test_historical_records_without_a_dispatch_head_fall_back_to_the_reviewed_head():
    """`pr-sequential-default-observations`: pre-#1034 coder records."""
    observations = pr_no_progress_observations(_history(dispatch=None))
    assert [o.subject for o in observations] == [H, H, H]
    ambiguous = [*_history(1, dispatch=None), _review(12, 1, H2, agent="Gemini")]
    ambiguous.sort(key=lambda record: record.index)
    assert pr_no_progress_observations(ambiguous) == ()


def test_the_dispatch_site_adds_the_just_settled_round_from_memory():
    records = _history(2)
    current = Obs(3, H, IDS)
    observations = pr_no_progress_observations(records, current=current)
    assert observations[-1] == current and len(observations) == 3


def _closed_incomplete(index, round_number):
    payload = build_round_closure_payload(
        flow="pr", round_number=round_number, subject=H, published=[("Codex", None)],
        unreplayable=[("Codex", "published review could not be replayed")],
        item_number_high_water=2,
    )
    return PostedRoundRecord(
        index=index,
        metadata=PostedRoundMetadata(
            flow="pr", role="summary", agent="Orchestrator", round_number=round_number,
            subject=H, phase=ROUND_CLOSED_INCOMPLETE_PHASE, round_closure=payload,
        ),
        body="",
    )


def _unvalidated_closure(index, round_number):
    return PostedRoundRecord(
        index=index,
        metadata=PostedRoundMetadata(
            flow="pr", role="summary", agent="Orchestrator", round_number=round_number,
            subject=H, phase=ROUND_CLOSED_INCOMPLETE_PHASE,
        ),
        body="",
    )


@pytest.mark.parametrize(
    "breaker",
    ["closed-incomplete", "unvalidated-closure", "no-coder-record",
     "dispatch-head-mismatch", "no-review", "non-contiguous"],
)
def test_an_incomplete_closed_or_unmatched_round_breaks_the_window(breaker):
    """`pr-incomplete-round-breaks-window` (unit), never raising on a missing record."""
    records = _history(3)
    if breaker == "closed-incomplete":
        records.append(_closed_incomplete(32, 3))
    elif breaker == "unvalidated-closure":
        records.append(_unvalidated_closure(32, 3))
    elif breaker == "no-coder-record":
        records = [r for r in records if not (r.metadata.role == "coder" and r.metadata.round_number == 4)]
    elif breaker == "dispatch-head-mismatch":
        records = [
            _coder(r.index, 4, H, dispatch=H2)
            if r.metadata.role == "coder" and r.metadata.round_number == 4 else r
            for r in records
        ]
    elif breaker == "no-review":
        records = [r for r in records if not (r.metadata.role == "reviewer" and r.metadata.round_number == 3)]
    elif breaker == "non-contiguous":
        records = [
            r for r in records if r.metadata.round_number not in {2, 3} or r.metadata.role == "coder"
        ] + [_review(30, 4, H), _coder(35, 5, H)]
        records = [r for r in records if not (r.metadata.role == "coder" and r.metadata.round_number in {3, 4})]
    records.sort(key=lambda record: record.index)
    observations = pr_no_progress_observations(records)
    through = 4 if breaker == "non-contiguous" else 3
    assert no_progress_decision(
        observations, live_subject=H, live_blocking_ids=IDS, k=3, through_round=through,
    ) is None


def test_inert_reviewer_records_of_a_closed_round_never_count_as_its_review():
    records = sorted(
        [*_history(3), _closed_incomplete(32, 3)], key=lambda record: record.index
    )
    # The coder record numbered 4 follows the closed round, but round 3's only
    # review is inert, so round 3 is no observation and the window breaks.
    assert 3 not in {o.round_number for o in pr_no_progress_observations(records)}


def test_a_replacement_review_after_a_closed_round_must_complete_before_it_counts():
    records = [*_history(2), _review(30, 3, H), _closed_incomplete(32, 3)]
    observations = pr_no_progress_observations(records)
    assert [o.round_number for o in observations] == [1, 2]
    # The replacement round 4 completes and the window refills only from it.
    records += [_review(40, 4, H), _coder(45, 5, H), _review(50, 5, H), _coder(55, 6, H),
                _review(60, 6, H), _coder(65, 7, H)]
    decision = no_progress_decision(
        pr_no_progress_observations(records), live_subject=H, live_blocking_ids=IDS, k=3,
        through_round=6,
    )
    assert decision is not None and decision.rounds == (4, 5, 6)


# --- legacy step-back fields are inert -------------------------------------------


_LEGACY_ENTRY = {
    "phase": "pr", "reviewer": "Codex", "trigger_round": 2, "trigger_head": H,
    "anchor": {"path": "src/a.py", "start": 1, "end": 5},
}


def _with_legacy(records, variant):
    if variant == "absent":
        return records
    out = []
    for record in records:
        if record.metadata.role == "coder" and record.metadata.round_number == 3:
            if variant == "valid":
                record = _coder(record.index, 3, H, step_back_entries=(_LEGACY_ENTRY,))
            else:
                record = _coder(record.index, 3, H, step_back_status="invalid")
        out.append(record)
    return out


def test_legacy_entries_absent_valid_or_malformed_yield_identical_decisions():
    """`pr-resume-legacy` (unit): observations, decisions and derived triggers agree."""
    reference = None
    for variant in ("absent", "valid", "invalid"):
        records = _with_legacy(_history(3), variant)
        observations = pr_no_progress_observations(records)
        decision = no_progress_decision(
            observations, live_subject=H, live_blocking_ids=IDS, k=3, through_round=3,
        )
        triggers = sb.derived_pr_trigger_rounds(
            records, "Codex", k=3, window=40,
            mapper=lambda f, t, p, s, e: sb.AnchorMapping(sb.OUTCOME_SHIFTED, p, p, s, e),
        )
        outcome = (observations, decision, sorted(triggers))
        assert reference is None or outcome == reference, variant
        reference = outcome


_DECISION_SOURCES = ("pr_loop.py", "pr_loop_support.py", "no_progress.py")
_FORBIDDEN_ATTRIBUTES = frozenset({"step_back_entries", "step_back_status"})
_FORBIDDEN_HELPERS = frozenset(
    {"pr_step_back_history", "pr_sweep_entries", "pr_step_back_approach_alternative"}
)


def _legacy_decision_reads(source: str) -> list[str]:
    """Attribute loads of legacy step-back fields and uses of the entry readers.

    A ``step_back_entries=`` keyword in a record constructor is an
    ``ast.keyword``, not an attribute load, so the audit writer is allowed.
    """
    found = []
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and node.attr in _FORBIDDEN_ATTRIBUTES | _FORBIDDEN_HELPERS
        ):
            found.append(f"{node.lineno}:{node.attr}")
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_HELPERS:
            found.append(f"{node.lineno}:{node.id}")
        elif isinstance(node, ast.ImportFrom):
            found.extend(
                f"{node.lineno}:{alias.name}" for alias in node.names
                if alias.name in _FORBIDDEN_HELPERS
            )
    return found


@pytest.mark.parametrize("name", _DECISION_SOURCES)
def test_no_pr_decision_path_reads_legacy_step_back_fields(name):
    """`pr-resume-legacy` (static guard): decision reads are forbidden."""
    assert _legacy_decision_reads((SRC / name).read_text(encoding="utf-8")) == []


def test_the_static_guard_catches_a_planted_read_and_allows_the_audit_writer():
    planted = "def decide(metadata):\n    return metadata.step_back_entries\n"
    assert _legacy_decision_reads(planted) == ["2:step_back_entries"]
    helper = "from .review_step_back import pr_sweep_entries\nx = _sb.pr_step_back_history(r, 'a')\n"
    assert len(_legacy_decision_reads(helper)) == 2
    writer = "record = Metadata(step_back_entries=entries)\n"
    assert _legacy_decision_reads(writer) == []
    # The real loop still writes the audit record history export counts.
    loop = (SRC / "pr_loop.py").read_text(encoding="utf-8")
    assert "step_back_entries=step_back_entries" in loop


# --- the approach-alternative excerpt ---------------------------------------------


def _proposal(index, round_number, subject, summary):
    return PostedRoundRecord(
        index=index,
        metadata=PostedRoundMetadata(
            flow="pr", role="coder", agent="Claude", round_number=round_number,
            subject=subject, raw_structured_coder_response=json.dumps({"summary": summary}),
        ),
        body="",
    )


def test_the_excerpt_is_the_newest_proposal_at_the_head_even_after_later_reviews():
    """`pr-approach-alternative-no-stop` (unit)."""
    records = [
        _proposal(10, 4, H2, "Approach alternative: drop the guard."),
        _review(20, 4, H2), _coder(25, 5, H2, dispatch=H2), _review(30, 5, H2),
    ]
    assert sb.pr_approach_alternative_at_head(records, head_sha=H2) == (4, "drop the guard.")
    # No section when no coder record at the head carries the prefix.
    assert sb.pr_approach_alternative_at_head(records, head_sha=H) is None
    plain = [_proposal(10, 4, H2, "Generalization: one rule.")]
    assert sb.pr_approach_alternative_at_head(plain, head_sha=H2) is None


# --- the single message -----------------------------------------------------------


def _message(**sections):
    return render_no_progress_message(
        lead="PR #77: ", subject_label="head", subject=H, k=3, rounds=(2, 3, 4),
        item_lines=render_no_progress_item_lines(IDS, {"item-1": "first\nsecond", "item-2": ""}),
        **sections,
    )


def test_the_message_names_the_items_head_and_k_in_three_parts():
    message = _message()
    assert message.startswith(
        f"PR #77: {NO_PROGRESS_PREFIX_TEXT}3 consecutive completed round(s): rounds 2-4 "
        f"ended with the same head `{H}` and the same blocking items (--no-progress-rounds 3)."
    )
    assert "- [item-1] first\n- [item-2] (no text recorded)" in message
    parts = parse_human_decision(message)
    assert parts is not None and parts.safe_to_automate is False
    assert "--max-rounds" in parts.what and "signed-requirement path" in parts.what


def test_item_lines_are_sorted_bounded_and_truncated():
    ids = [f"item-{n:02d}" for n in range(25)]
    lines = render_no_progress_item_lines(ids, {"item-00": "x" * 500 + "`tick`"})
    assert len(lines) == 21 and lines[-1] == "- and 5 more"
    assert lines[0].startswith("- [item-00] ") and len(lines[0]) < 270 and lines[0].endswith("…")
    assert lines[1] == "- [item-01] (no text recorded)"


@pytest.mark.parametrize(
    "section,present",
    [
        ({"route": "If the blocking finding requires re-planning the child plan, rerun."},
         "If the blocking finding requires re-planning the child plan, rerun."),
        ({"evidence": " The latest local test evidence still holds receipts."},
         "Latest coder turn evidence: The latest local test evidence still holds receipts."),
        ({"citation_diagnosis": np.citation_diagnosis_sentence(SimpleNamespace(
            non_array_drop=True, repair_attempted=False, uncited_receipts=2))},
         "(same-agent re-asks attempted: no); 2 run-tests receipt(s)"),
        ({"approach_alternative": (4, "drop the guard.")},
         "Step-back approach alternative proposed at round 4 (excerpt): drop the guard."),
        ({"pr_size": "3 files changed, 9 insertions(+)"},
         "Total PR size (a scope-growth signal; compare it with the issue's suggested "
         "direction): 3 files changed, 9 insertions(+)"),
    ],
    ids=["route", "evidence", "citation", "approach-alternative", "pr-size"],
)
def test_each_optional_section_appears_only_when_present(section, present):
    """`pr-planning-child-route`, `pr-size-diagnostic` (unit)."""
    assert present in _message(**section)
    assert present not in _message()


def test_absent_sections_leave_no_placeholder():
    message = _message(route="", evidence="", citation_diagnosis="", pr_size=None)
    for fragment in ("unavailable", "Latest coder turn evidence", "Total PR size",
                     "approach alternative", "child plan", "Diff growth"):
        assert fragment not in message
    assert np.citation_diagnosis_sentence(None) == ""
    assert np.citation_diagnosis_sentence(SimpleNamespace(non_array_drop=False)) == ""


# --- PR glue: size measurement and the error the loop raises ----------------------


class _GitRunner:
    def __init__(self, *, merge_base="e" * 40, shortstat=" 2 files changed, 5 insertions(+)\n",
                 returncode=0, error=None):
        self.merge_base, self.shortstat = merge_base, shortstat
        self.returncode, self.error, self.calls = returncode, error, []

    def run(self, args, *, cwd, check=False, **_kwargs):
        self.calls.append(list(args))
        if self.error is not None:
            raise self.error
        stdout = f"{self.merge_base}\n" if args[1] == "merge-base" else self.shortstat
        return SimpleNamespace(returncode=self.returncode, stdout=stdout)


def _support_config(tmp_path):
    from agent_loop_helpers import make_config

    return make_config(tmp_path, reviewer=("codex",))


@pytest.mark.parametrize(
    "runner_kwargs,expected",
    [
        ({}, "2 files changed, 5 insertions(+)"),
        ({"shortstat": "\n"}, "no change"),
        ({"returncode": 1}, None),
        ({"shortstat": "garbage\n"}, None),
        ({"merge_base": "not-a-sha"}, None),
        ({"error": OSError("git missing")}, None),
    ],
    ids=["measured", "empty", "non-zero", "unparseable", "bad-merge-base", "oserror"],
)
def test_the_pr_size_measurement_never_raises(tmp_path, runner_kwargs, expected):
    """`pr-size-diagnostic` (unit)."""
    from coding_review_agent_loop.pr_loop_support import _pr_size_measurement

    config = _support_config(tmp_path)
    runner = _GitRunner(**runner_kwargs)
    assert _pr_size_measurement(runner, config, current_head=H, base_branch="main") == expected
    assert _pr_size_measurement(runner, config, current_head=H, base_branch=None) is None


@pytest.mark.parametrize("route", ["", "If the blocking finding requires re-planning the child plan, post it."])
def test_the_pr_error_carries_the_route_only_when_bound(tmp_path, route):
    """`pr-planning-child-route` (unit): no route text without a binding."""
    from coding_review_agent_loop.errors import HumanDecisionRequiredError
    from coding_review_agent_loop.pr_loop_support import _pr_no_progress_error

    decision = no_progress_decision(
        pr_no_progress_observations(_history(3)), live_subject=H, live_blocking_ids=IDS, k=3,
    )
    error = _pr_no_progress_error(
        _GitRunner(error=OSError("no git")), _support_config(tmp_path), pr_number=77,
        decision=decision, records=_history(3), items=[_item("item-1"), _item("item-2")],
        route=route, base_branch="main",
    )
    assert isinstance(error, HumanDecisionRequiredError) and error.EXIT_CODE == 4
    message = str(error)
    assert "- [item-1] text of item-1" in message and "Total PR size" not in message
    assert ("child plan" in message) == bool(route)


def test_the_dispatch_round_never_counts_when_its_number_is_closed():
    """A replacement review that reuses a closed round number counts neither
    live (as ``current``) nor durably, so both sites agree."""
    record = _closed_incomplete(32, 3)
    records = sorted([*_history(2), _review(30, 3, H), record], key=lambda r: r.index)
    observations = pr_no_progress_observations(records, current=Obs(3, H, IDS))
    assert [o.round_number for o in observations] == [1, 2]
    assert no_progress_decision(
        observations, live_subject=H, live_blocking_ids=IDS, k=3, through_round=3,
    ) is None


# --- the citation diagnosis comes from the durable coder record (#1626) ---------


def _bounded(*receipts):
    from coding_review_agent_loop.local_test_evidence import (
        EnvironmentIdentityRegistry, EvidenceScope, LocalTestObservation, TreeAttribution,
        bounded_evidence_for_round, reconcile_test_observations,
    )

    registry = EnvironmentIdentityRegistry()
    rows = [
        LocalTestObservation(
            command=("python3", "-m", "pytest", "tests/test_x.py"), outcome="failed",
            provenance="parent-observed", scope=EvidenceScope("unknown", ()),
            receipt_id=receipt, turn_id=turn, cwd="/checkout", returncode=4,
            attribution=TreeAttribution(state="current-head", head=H, stable=True),
            environment_identity=registry.capture({"PATH": "/usr/bin"}),
        )
        for receipt, turn in receipts
    ]
    return bounded_evidence_for_round(reconcile_test_observations(rows, registry=registry))


def _degradation(rule):
    from coding_review_agent_loop.protocol_common import ParseDegradation
    from coding_review_agent_loop.protocol_risk import CITATION_DROPPED_OUTCOME

    return ParseDegradation.build(
        element_path="coder_followup.test_observations", rule=rule,
        observed="not an array", outcome=CITATION_DROPPED_OUTCOME,
    )


@pytest.mark.parametrize("after_repair", [False, True])
@pytest.mark.parametrize("persisted", [0, 3, None], ids=["zero", "three", "historical"])
def test_the_citation_diagnosis_is_read_back_from_the_newest_coder_record(after_repair, persisted):
    """`pr-planning-child-route` (unit): live and resumed stops read the same record.

    The count is the persisted tool-owned value, never inferred from the
    bounded evidence (which may hold other turns' rows or be evicted).
    """
    from coding_review_agent_loop.pr_loop_support import durable_citation_diagnosis
    from coding_review_agent_loop.protocol_risk import (
        TEST_OBSERVATIONS_NOT_ARRAY_AFTER_REPAIR_RULE,
        TEST_OBSERVATIONS_NOT_ARRAY_RULE,
    )

    rule = TEST_OBSERVATIONS_NOT_ARRAY_AFTER_REPAIR_RULE if after_repair else TEST_OBSERVATIONS_NOT_ARRAY_RULE
    earlier = _coder(15, 2, H, local_test_evidence=_bounded(("old-1", "turn-1")))
    latest = _coder(
        25, 3, H, test_observation_degradations=(_degradation(rule),),
        local_test_evidence=_bounded(("old-1", "turn-1"), ("new-1", "turn-2"), ("repair-1", "turn-3")),
        uncited_acquisition_receipts=persisted,
    )
    diagnosis = durable_citation_diagnosis([earlier, latest])
    assert diagnosis is not None and diagnosis.non_array_drop
    assert diagnosis.repair_attempted is after_repair
    assert diagnosis.uncited_receipts == persisted
    sentence = np.citation_diagnosis_sentence(diagnosis)
    if persisted is None:
        assert "receipts went uncited (count not recorded)" in sentence
    else:
        assert f"; {persisted} run-tests receipt(s) from that turn went uncited" in sentence
    assert durable_citation_diagnosis([earlier]) is None
    assert durable_citation_diagnosis([]) is None


def _followup_with(observations):
    from coding_review_agent_loop.protocol import validate_structured_coder_followup

    payload = {
        "schema_version": 1, "kind": "coder_followup", "state": "blocking", "summary": "Re-ran.",
        "addressed_items": [], "remaining_items": [],
        "human_requirements": {"addressed_ids": [], "checked_discussion_directly": False},
        "human_requirement_dispositions": [],
        "test_observations": observations,
    }
    return validate_structured_coder_followup(
        json.dumps(payload) + "\n<!-- AGENT_STATE: blocking -->\n-- Anthropic Claude",
        test_observations_mode="degrade-after-repair",
    )


@pytest.mark.parametrize(
    "catalog,expected",
    [((), 0), (("a",), 1), (tuple(f"r-{n}" for n in range(40)), 40)],
    ids=["empty-acquisition", "one", "beyond-evidence-cap"],
)
def test_the_persisted_count_comes_from_the_frozen_acquisition_catalog(catalog, expected):
    """Only the acquisition's own catalog counts: a repair turn's receipt is not in
    it, and the bounded evidence cap never trims it."""
    from coding_review_agent_loop.pr_loop_support import acquisition_uncited_receipts

    dropped = _followup_with("pytest passed locally")
    assert acquisition_uncited_receipts(dropped, catalog) == expected
    # A well-formed (empty) citation list records no drop, so no count is persisted.
    assert acquisition_uncited_receipts(_followup_with([]), catalog) is None
    assert acquisition_uncited_receipts(object(), catalog) is None


def test_the_persisted_count_round_trips_and_is_omitted_when_absent():
    from coding_review_agent_loop.round_metadata import (
        _decode_round_metadata, _encode_round_metadata,
    )

    with_count = _coder(1, 2, H, uncited_acquisition_receipts=40).metadata
    without = _coder(1, 2, H).metadata
    assert _decode_round_metadata(_encode_round_metadata(with_count)).uncited_acquisition_receipts == 40
    assert _decode_round_metadata(_encode_round_metadata(without)).uncited_acquisition_receipts is None
    # Historical records encode unchanged: the field is omitted when None.
    from coding_review_agent_loop.round_transport import decode_mapping

    assert "uncited_acquisition_receipts" not in decode_mapping(_encode_round_metadata(without))
    assert decode_mapping(_encode_round_metadata(with_count))["uncited_acquisition_receipts"] == 40


# --- the plan loop (#2098, stage 2 of #2067) ----------------------------------

from coding_review_agent_loop.no_progress import (  # noqa: E402
    PLAN_BLOCKING_STATUSES,
    plan_no_progress_observations,
)
from coding_review_agent_loop.plan_review_scheduling import (  # noqa: E402
    surfaced_requirement_id_digest,
)

P = "c" * 64
P2 = "d" * 64
DIGEST = "0123456789abcdef"
NO_REQUIREMENTS = surfaced_requirement_id_digest(())
WITH_REQUIREMENT = surfaced_requirement_id_digest(("Requirement 1",))


def _plan_item(item_id, status="blocking", **changes):
    return UnresolvedReviewItem(
        item_id=item_id, reviewer="Codex", source_round=1, text=f"text of {item_id}",
        status=status, **changes,
    )


def _plan_review(index, round_number, subject=P, *, key_digest=None, agent="Codex"):
    key = (
        {"subject": subject, "surfaced_requirement_id_digest": key_digest}
        if key_digest is not None else None
    )
    return PostedRoundRecord(
        index=index,
        metadata=PostedRoundMetadata(
            flow="plan", role="reviewer", agent=agent, round_number=round_number,
            subject=subject, state="blocking", plan_candidate_key=key,
        ),
        body="",
    )


def _planner(index, round_number, prior_subject=P, *, issue_digest=DIGEST, items=None):
    return PostedRoundRecord(
        index=index,
        metadata=PostedRoundMetadata(
            flow="plan", role="coder", agent="Claude", round_number=round_number,
            subject=prior_subject, prior_plan_subject=prior_subject,
            plan_issue_digest=issue_digest,
            prior_items=tuple(
                items if items is not None
                else (_plan_item("item-1"), _plan_item("item-2", status="same-plan"))
            ),
        ),
        body="",
    )


def _plan_history(rounds=3, **review_kwargs):
    records = []
    for n in range(1, rounds + 1):
        records.append(_plan_review(10 * n, n, **review_kwargs))
        records.append(_planner(10 * n + 5, n + 1))
    return records


def _observe(records, *, requirements=False, issue_digest=DIGEST, reset_floor=0):
    return plan_no_progress_observations(
        records,
        current_issue_digest=issue_digest,
        current_requirement_digest=WITH_REQUIREMENT if requirements else NO_REQUIREMENTS,
        requirements_surfaced=requirements,
        reset_floor_round=reset_floor,
    )


def _plan_decision(records, **kwargs):
    return no_progress_decision(
        _observe(records, **kwargs), live_subject=P, live_blocking_ids=IDS, k=3,
        through_round=3,
    )


def test_plan_statuses_count_same_plan_and_keep_the_pr_default_unchanged():
    items = [_plan_item("item-1"), _plan_item("item-2", status="same-plan"),
             _plan_item("item-3", status="same-pr"), _plan_item("item-4", status="future")]
    assert blocking_item_ids(items, statuses=PLAN_BLOCKING_STATUSES) == IDS
    assert blocking_item_ids(items) == frozenset({"item-1", "item-3"})


def test_plan_observations_come_from_the_planner_record_after_each_round():
    """`plan-k-unchanged` (unit): no scheduler record or candidate key is needed."""
    observations = _observe(_plan_history())
    assert observations == (Obs(1, P, IDS), Obs(2, P, IDS), Obs(3, P, IDS))
    assert _plan_decision(_plan_history()) == np.NoProgressDecision(P, IDS, (1, 2, 3), 3)


def _break_window(records, breaker):
    if breaker == "phase-advance":
        # Reviewer-only round 2: no planner record numbered 3.
        return [r for r in records if not (r.metadata.role == "coder" and r.metadata.round_number == 3)]
    if breaker == "closure":
        payload = build_round_closure_payload(
            flow="plan", round_number=2, subject=P, published=[("Codex", None)],
            unreplayable=[("Codex", "published review could not be replayed")],
            item_number_high_water=2,
        )
        return [*records, PostedRoundRecord(
            index=26, metadata=PostedRoundMetadata(
                flow="plan", role="summary", agent="Orchestrator", round_number=2,
                subject=P, phase=ROUND_CLOSED_INCOMPLETE_PHASE, round_closure=payload,
            ), body="",
        )]
    if breaker == "no-review":
        return [r for r in records if not (r.metadata.role == "reviewer" and r.metadata.round_number == 2)]
    if breaker == "issue-edit":
        return [
            _planner(r.index, 3, issue_digest="fedcba9876543210")
            if r.metadata.role == "coder" and r.metadata.round_number == 3 else r
            for r in records
        ]
    if breaker == "other-subject":
        return [
            _plan_review(r.index, 2, P2)
            if r.metadata.role == "reviewer" and r.metadata.round_number == 2 else r
            for r in records
        ]
    raise AssertionError(breaker)


@pytest.mark.parametrize(
    "breaker", ["phase-advance", "closure", "no-review", "issue-edit", "other-subject"]
)
def test_a_non_observation_round_breaks_the_plan_window(breaker):
    """`plan-window-broken`: phase advance, closure, missing planner record, issue edit."""
    records = _break_window(_plan_history(), breaker)
    assert 2 not in {observation.round_number for observation in _observe(records)}
    assert _plan_decision(records) is None


def test_an_undigested_legacy_planner_record_still_observes():
    records = [
        _planner(r.index, r.metadata.round_number, issue_digest=None)
        if r.metadata.role == "coder" else r
        for r in _plan_history()
    ]
    assert len(_observe(records)) == 3


@pytest.mark.parametrize(
    "key_digest,requirements,observed",
    [
        (None, False, True),                 # keyless, nothing surfaced: counts
        (NO_REQUIREMENTS, False, True),      # keyed empty set, nothing surfaced
        (WITH_REQUIREMENT, False, False),    # bound to a requirement since withdrawn
        (None, True, False),                 # keyless legacy round, requirement surfaced
        (NO_REQUIREMENTS, True, False),      # reviewed before the requirement existed
        (WITH_REQUIREMENT, True, True),      # affirmative matching evidence
    ],
)
def test_requirement_binding_is_conservative(key_digest, requirements, observed):
    """`plan-requirement-change` (unit): a newly signed requirement restarts the window."""
    observations = _observe(_plan_history(key_digest=key_digest), requirements=requirements)
    assert (len(observations) == 3) is observed
    assert (_plan_decision(_plan_history(key_digest=key_digest), requirements=requirements)
            is not None) is observed


def test_the_reset_floor_drops_earlier_rounds_in_any_phase():
    """`plan-reset-window` (unit): rounds below the newest reset checkpoint are dropped."""
    records = _plan_history(5)
    assert [o.round_number for o in _observe(records, reset_floor=3)] == [3, 4, 5]
    assert no_progress_decision(
        _observe(records, reset_floor=4), live_subject=P, live_blocking_ids=IDS, k=3,
        through_round=5,
    ) is None


def test_plan_legacy_step_back_entries_never_change_the_observations():
    """`plan-resume-legacy` (unit): absent, valid and malformed entries are inert."""
    from dataclasses import replace as dc_replace

    base = _plan_history()

    def with_entries(**fields):
        return [
            PostedRoundRecord(index=r.index, metadata=dc_replace(r.metadata, **fields), body="")
            if r.metadata.role == "coder" else r
            for r in base
        ]

    valid = ({"phase": "plan", "reviewer": "Codex", "trigger_round": 1},)
    decisions = {
        name: (_observe(records), _plan_decision(records))
        for name, records in (
            ("absent", base),
            ("valid", with_entries(step_back_entries=valid)),
            # A malformed entry decodes as an invalid status with no entries.
            ("malformed", with_entries(step_back_status="invalid")),
        )
    }
    assert decisions["absent"] == decisions["valid"] == decisions["malformed"]


@pytest.mark.parametrize("name", ("plan_first_loop.py", "review_step_back.py", "panel_evidence.py"))
def test_no_plan_decision_path_reads_legacy_step_back_fields(name):
    """`plan-resume-legacy` (static guard)."""
    assert _legacy_decision_reads((SRC / name).read_text(encoding="utf-8")) == []


@pytest.mark.parametrize("present", [True, False])
def test_the_plan_message_names_the_plan_hash_and_size_only_when_given(present):
    """`plan-k-unchanged` (unit): plan size and the step-back alternative are optional."""
    message = render_no_progress_message(
        lead="", subject_label="plan", subject=P, k=3, rounds=(2, 3, 4),
        item_lines=render_no_progress_item_lines(IDS),
        plan_size="1200 characters" if present else None,
        approach_alternative=(3, "split the parser.") if present else None,
    )
    assert message.startswith(
        f"{NO_PROGRESS_PREFIX_TEXT}3 consecutive completed round(s): rounds 2-4 ended with "
        f"the same plan `{P}` and the same blocking items (--no-progress-rounds 3)."
    )
    assert ("Plan size: 1200 characters" in message) is present
    assert ("Step-back approach alternative proposed at round 3" in message) is present
    assert "Total PR size" not in message


# --- plan content identity as the observation subject (#2156) ---------------

C = "e" * 64  # a plan content identity, distinct from every rendered subject


def _planner_with_identity(index, round_number, prior_subject, identity):
    record = _planner(index, round_number, prior_subject)
    return PostedRoundRecord(
        index=record.index,
        metadata=PostedRoundMetadata(
            **{
                **{
                    name: getattr(record.metadata, name)
                    for name in (
                        "flow", "role", "agent", "round_number", "subject",
                        "prior_plan_subject", "plan_issue_digest", "prior_items",
                    )
                },
                "prior_plan_content_identity": identity,
            }
        ),
        body="",
    )


def _hold_history(subjects, identities):
    """Each round reviews its own rendered subject; planner N+1 binds both."""
    records = []
    for n, (subject, identity) in enumerate(zip(subjects, identities), start=1):
        records.append(_plan_review(10 * n, n, subject))
        records.append(_planner_with_identity(10 * n + 5, n + 1, subject, identity))
    return records


def test_hold_rounds_observe_the_content_identity_and_stop():
    """`resume-same-decision` (unit): rendered subjects differ, content repeats."""
    subjects = ("1" * 64, "2" * 64, "3" * 64)
    records = _hold_history(subjects, (C, C, C))
    observations = _observe(records)
    assert observations == (Obs(1, C, IDS), Obs(2, C, IDS), Obs(3, C, IDS))
    decision = no_progress_decision(
        observations, live_subject=C, live_blocking_ids=IDS, k=3, through_round=3
    )
    assert decision == np.NoProgressDecision(C, IDS, (1, 2, 3), 3)
    # The same records decide the same way on every read: no in-memory state.
    assert _observe(list(records)) == observations


def test_reviews_stay_bound_to_the_exact_rendered_subject():
    """A review of another rendered plan still breaks the window."""
    subjects = ("1" * 64, "2" * 64, "3" * 64)
    records = _hold_history(subjects, (C, C, C))
    records[2] = _plan_review(20, 2, "9" * 64)
    assert 2 not in {observation.round_number for observation in _observe(records)}


def test_a_legacy_planner_record_observes_its_rendered_subject():
    """`legacy-mixed-window`: no content identity is inferred for old records."""
    observations = _observe(_plan_history())
    assert {observation.subject for observation in observations} == {P}
    assert all(
        record.metadata.prior_plan_content_identity is None
        for record in _plan_history() if record.metadata.role == "coder"
    )


def test_a_window_mixing_legacy_and_content_identity_records_never_fires():
    """`legacy-mixed-window`: the two kinds of subject never collide."""
    records = _hold_history((P, P, P), (None, C, C))
    observations = _observe(records)
    assert [observation.subject for observation in observations] == [P, C, C]
    for live in (P, C):
        assert no_progress_decision(
            observations, live_subject=live, live_blocking_ids=IDS, k=3, through_round=3
        ) is None


def test_a_free_form_plan_uses_the_rendered_subject_for_both_sides():
    """`freeform-fallback`: no sidecar, so no content identity anywhere."""
    from coding_review_agent_loop.plan_assembly import sidecar_content_identity

    assert sidecar_content_identity(None) is None
    records = _hold_history((P, P, P), (None, None, None))
    live = sidecar_content_identity(None) or P
    assert no_progress_decision(
        _observe(records), live_subject=live, live_blocking_ids=IDS, k=3, through_round=3
    ) == np.NoProgressDecision(P, IDS, (1, 2, 3), 3)


# --- #2215: the evidence-only section -----------------------------------------


def _board(**changes):
    from coding_review_agent_loop.github import PullRequestCheck, PullRequestChecks

    fields = dict(
        state="passing", required_checks=(), passing=(), pending=(), failing=(),
        missing_required=(), branch_protection_status="unavailable", branch_protection_note=None,
        check_query_status="ok", check_query_errors=(),
    )
    if changes.pop("failing_check", False):
        fields["failing"] = (PullRequestCheck(name="test", kind="check_run", status="failure"),)
        fields["state"] = "failing"
    if changes.pop("stalled_check", False):
        fields["infrastructure_stalls"] = (PullRequestCheck(name="test", kind="check_run", status="queued"),)
    fields.update(changes)
    return PullRequestChecks(**fields)


@pytest.mark.parametrize(
    ("board", "expected"),
    [
        (None, None),
        ({}, True),
        ({"failing_check": True}, False),
        ({"stalled_check": True}, False),
        ({"check_query_status": "partial"}, None),
        ({"check_query_status": "unavailable"}, None),
        ({"state": "unavailable"}, None),
        ({"check_query_errors": ("check-runs read failed",)}, None),
        ({"check_query_status": "partial", "failing_check": True}, None),
    ],
    ids=["none", "clean", "failing", "stalled", "partial", "query-unavailable", "state-unavailable",
         "query-errors", "partial-failing"],
)
def test_only_an_authoritative_clean_board_counts_as_clean_2215(board, expected):
    """`stop-check-board-unavailable` (unit): empty lists from a non-authoritative read are not clean."""
    value = np.authoritative_clean_check_board(None if board is None else _board(**board))
    assert value is expected
    assert np.evidence_only_blockers(
        [_item("item-1", evidence_row_ids=("row-a",))], {"row-a"}, value,
    ) is (expected is True)


def _ci_obligation():
    return UnresolvedReviewItem(
        item_id="item-9", reviewer="Orchestrator", source_round=1, text="CI failed",
        status="blocking", source_status="blocking", resolution_owners=("Orchestrator",),
        owner_states=(("Orchestrator", "pending"),), authority="machine",
        obligation_kind="github-pr-checks", lifecycle="repair_required", failed_head_sha=H,
        obligation_identity="github-pr-checks",
    )


@pytest.mark.parametrize(
    ("items", "unsatisfied", "expected"),
    [
        ([_item("item-1", evidence_row_ids=("row-a",))], {"row-a"}, True),
        ([_item("item-1", evidence_row_ids=("row-a",)), _item("item-2")], {"row-a"}, False),
        ([_item("item-1", evidence_row_ids=("row-b",))], {"row-a"}, False),
        ([_item("item-1", evidence_row_ids=("row-a",)), _ci_obligation()], {"row-a"}, False),
        ([_item("item-1", evidence_row_ids=("row-a",))], set(), False),
        ([_item("item-1", evidence_row_ids=("row-a",))], None, False),
        ([_item("item-1", status="future", evidence_row_ids=("row-z",))], {"row-a"}, False),
    ],
    ids=["tagged-unsatisfied", "untagged-finding", "tag-names-satisfied-row", "ci-obligation",
         "no-rows", "unreadable-rows", "no-mandatory-finding"],
)
def test_evidence_only_ledger_classification_2215(items, unsatisfied, expected):
    """`stop-with-code-blocker` (unit): any code blocker or other obligation keeps today's stop."""
    assert np.evidence_only_ledger(items, unsatisfied) is expected


def test_evidence_only_message_section_is_optional_and_today_text_is_unchanged_2215():
    kwargs = dict(
        lead="PR #77: ", subject_label="head", subject=H, k=3, rounds=(1, 2, 3),
        item_lines=("- [item-1] text",), evidence=" Some evidence.",
    )
    today = render_no_progress_message(**kwargs)
    assert render_no_progress_message(**kwargs, evidence_only=None) == today
    assert render_no_progress_message(**kwargs, evidence_only="  ") == today
    with_section = render_no_progress_message(**kwargs, evidence_only="Remaining blockers are evidence only: x")
    assert with_section.replace("Remaining blockers are evidence only: x\n", "") == today
    assert with_section.startswith("PR #77: " + NO_PROGRESS_PREFIX_TEXT)


def test_evidence_only_section_names_each_row_with_its_latest_diagnostic_2215():
    section = np.render_evidence_only_section(
        {"row-b": "canonical-status:stale/unverified, inadmissible-execution", "row-a": "canonical-status:missing, missing-claim"},
        [
            {"row_id": "row-b", "code": "head-mismatch", "message": "older"},
            {"row_id": "row-b", "code": "inadmissible-execution",
             "message": "Execution selector `turn:observation-3` is not an admissible passing receipt."},
        ],
        environment_cause="a scratch interpreter",
    )
    lines = section.splitlines()
    assert lines[0].startswith("Remaining blockers are evidence only")
    assert lines[1] == "- `row-a` (canonical-status:missing): no diagnostic recorded"
    assert lines[2] == (
        "- `row-b` (canonical-status:stale/unverified): inadmissible-execution — Execution selector "
        "'turn:observation-3' is not an admissible passing receipt."
    )
    assert lines[3] == "Likely environment cause: a scratch interpreter"


# The real section builder, from durable records.

_ROWS_2215 = ("row-a", "row-b")


def _plan_context_2215():
    from coding_review_agent_loop import execution_policy
    from coding_review_agent_loop.comment_rendering import render_risk_test_matrix_section
    from coding_review_agent_loop.protocol_risk import parse_risk_test_matrix, risk_test_matrix_identity

    matrix = parse_risk_test_matrix({
        "applicability": "applicable", "important_exclusions": [],
        "rows": [{
            "row_id": row_id, "label": f"Behaviour {row_id}", "entry_path_or_mode": "agent-loop pr",
            "initial_state": "approved plan", "event": "coder reports", "expected_outcome": "outcome",
            "forbidden_side_effects": ["none"], "proposed_test_level": "unit",
            "proposed_test_location": "tests/test_x.py", "applicability": "applicable",
            "related_scope_item_ids": ["scope-1"], "execution_owner": "one-shot",
        } for row_id in _ROWS_2215],
    })
    identity = risk_test_matrix_identity(matrix)
    context = execution_policy.make_approved_plan_context(
        "Approved plan.\n\n" + render_risk_test_matrix_section(matrix),
        source_locator="test approved plan", risk_test_matrix_contract_version=1,
        risk_test_matrix_payload=matrix.to_payload(), risk_test_matrix_changes_payload=(),
        risk_test_matrix_identity=identity, risk_test_matrix_boundary_digest=identity,
    )
    return matrix, context


def _evidence_records_2215(*, identity_override=None, absent=False, subject=H, local=None):
    from coding_review_agent_loop.protocol_risk import derive_risk_test_matrix_evidence, risk_test_matrix_identity

    matrix, context = _plan_context_2215()
    derived = derive_risk_test_matrix_evidence(
        matrix=matrix, claims=(), observations=(),
        expected_identity=identity_override or risk_test_matrix_identity(matrix),
    )
    record = _coder(
        15, 2, subject,
        risk_test_matrix_evidence=None if absent else derived.evidence.to_payload(),
        risk_test_matrix_diagnostics=tuple(item.to_payload() for item in derived.diagnostics),
        local_test_evidence=local,
    )
    return [_review(10, 1, H), record], context


def _section_2215(records, context, items, board=_board(), reader=None):
    from coding_review_agent_loop.pr_loop_support import _pr_evidence_only_section

    config = SimpleNamespace(quiet=True)
    return _pr_evidence_only_section(
        config, records, H, context, items, pr_checks=board, read_checks=reader,
    )


def test_partial_conversion_uses_the_residual_tag_and_omits_the_converted_row_2215():
    """`stop-partial-conversion`: tagged A,B with A converted names only B."""
    from coding_review_agent_loop.unresolved_items import apply_residual_row_conversion, _upsert_converted_evidence_obligation

    records, context = _evidence_records_2215()
    identity = context.risk_test_matrix_identity
    ledger = [_item("item-1", evidence_row_ids=_ROWS_2215)]
    ledger, obligation, _minted = _upsert_converted_evidence_obligation(
        ledger, item_number=2, row_id="row-a", matrix_identity=identity, head_sha=H,
        owners=("Codex",), source_round=1, explanation="capture limited",
    )
    ledger, _converted = apply_residual_row_conversion(ledger, {"row-a": obligation.item_id})
    assert ledger[0].residual_evidence_row_ids == ("row-b",)
    section = _section_2215(records, context, ledger)
    assert section is not None
    assert "- `row-b` (canonical-status:missing): missing-claim" in section
    assert "row-a" not in section


@pytest.mark.parametrize("variant", ["absent", "identity-mismatch", "no-head-bound-record"])
def test_unreadable_head_bound_evidence_omits_the_section_2215(variant):
    """`stop-evidence-unreadable` (unit): the section is omitted, never raised."""
    if variant == "absent":
        records, context = _evidence_records_2215(absent=True)
    elif variant == "identity-mismatch":
        records, context = _evidence_records_2215(identity_override="0" * 64)
    else:
        records, context = _evidence_records_2215(subject=H2)
    assert _section_2215(records, context, [_item("item-1", evidence_row_ids=("row-a",))]) is None


def test_code_blocker_omits_the_section_without_reading_the_board_2215(tmp_path):
    """`stop-with-code-blocker` (unit): today's message, and no stop-time board read."""
    from coding_review_agent_loop.pr_loop_support import _pr_no_progress_error

    records, context = _evidence_records_2215()

    def reader(_head):
        raise AssertionError("the board is read only after the ledger qualifies")

    items = [_item("item-1", evidence_row_ids=("row-a",)), _item("item-2")]
    assert _section_2215(records, context, items, board=None, reader=reader) is None
    assert _section_2215(records, context, [_item("item-1", evidence_row_ids=("row-a",)), _ci_obligation()],
                         board=None, reader=reader) is None
    decision = no_progress_decision(
        pr_no_progress_observations(_history(3)), live_subject=H, live_blocking_ids=IDS, k=3,
    )
    kwargs = dict(
        pr_number=77, decision=decision, records=_history(3),
        items=[_item("item-1"), _item("item-2")], base_branch="main",
    )
    config = _support_config(tmp_path)
    today = str(_pr_no_progress_error(_GitRunner(error=OSError("no git")), config, **kwargs))
    assert str(_pr_no_progress_error(
        _GitRunner(error=OSError("no git")), config, **kwargs, evidence_only=None,
    )) == today
    assert "Remaining blockers are evidence only" not in today


@pytest.mark.parametrize("board", [None, {"check_query_status": "partial"}, {"failing_check": True}])
def test_a_qualifying_ledger_still_needs_an_authoritative_clean_board_2215(board):
    records, context = _evidence_records_2215()
    items = [_item("item-1", evidence_row_ids=("row-a",))]
    assert _section_2215(records, context, items, board=None if board is None else _board(**board)) is None
    assert _section_2215(records, context, items) is not None
    # The stop-time reader supplies the board when none was given.
    read = []
    assert _section_2215(records, context, items, board=None, reader=lambda head: read.append(head) or _board())
    assert read == [H]


def test_failed_receipt_names_the_likely_environment_cause_2215():
    """`stop-evidence-only-dispatch` (builder): a failed receipt on the head-bound record."""
    records, context = _evidence_records_2215(local=_bounded(("receipt-fail-1", "turn-1")))
    section = _section_2215(records, context, [_item("item-1", evidence_row_ids=("row-a",))])
    assert section is not None
    cause = section.splitlines()[-1]
    assert cause.startswith("Likely environment cause: The latest local test evidence still holds")
    assert "receipt-fail-1" in cause
    # When the base stop already shows the same receipts, the line points to them instead.
    from coding_review_agent_loop.local_test_evidence import unsuperseded_receipts_sentence
    from coding_review_agent_loop.pr_loop_support import _pr_evidence_only_section

    local = _bounded(("receipt-fail-1", "turn-1"))
    pointed = _pr_evidence_only_section(
        SimpleNamespace(quiet=True), records, H, context,
        [_item("item-1", evidence_row_ids=("row-a",))], pr_checks=_board(),
        base_evidence=unsuperseded_receipts_sentence(local),
    )
    assert pointed.splitlines()[-1] == (
        "Likely environment cause: the failed or flagged receipts listed under "
        "'Latest coder turn evidence' below."
    )


# --- #2217: evidence-only stops advertise the operator evidence waiver -------------


def _assert_waiver_hint(message, *, head, rows):
    import json as _json

    assert "Operator evidence waiver: a trusted human reviewer" in message
    block = message.split("```evidence-waiver\n", 1)[1].split("\n```", 1)[0]
    payload = _json.loads(block)
    assert payload["pr_number"] == 77 and payload["head"] == head and payload["row_ids"] == list(rows)
    assert payload["reason"] == "<reason>"
    # The signature is described inline; no notice line is a standalone signature.
    assert not any(line.strip() == "-- Human Reviewer" for line in message.splitlines())
    assert "end the comment with a line containing exactly `-- Human Reviewer`" in message
    from coding_review_agent_loop.errors import parse_human_decision as _parse

    assert _parse(message) is not None


def test_evidence_only_no_progress_stop_carries_the_waiver_hint_2217(tmp_path):
    """`stop-hint` (no-progress / #2215 human-decision notice)."""
    from coding_review_agent_loop.cli import run_pr_loop
    from coding_review_agent_loop.errors import HumanDecisionRequiredError
    from test_pr_loop_evidence_stall import _config, _plan_context, _unchanged_evidence_runner

    runner = _unchanged_evidence_runner(3, 2)
    with pytest.raises(HumanDecisionRequiredError) as stopped:
        run_pr_loop(runner, pr_number=77, config=_config(tmp_path, pr_evidence_stall_rounds=0),
                    approved_plan_context=_plan_context("row-a"))
    message = str(stopped.value)
    assert "Remaining blockers are evidence only" in message
    _assert_waiver_hint(message, head=runner.pr_payload["headRefOid"], rows=["row-a"])
    posted = [c["body"] for c in runner.pr_payload["comments"] if "PR review scheduling diagnostic (" in c["body"]]
    assert posted and "```evidence-waiver" in posted[-1]  # the posted human-decision notice


def test_evidence_stall_decision_carries_the_waiver_hint_2217(tmp_path):
    """`stop-hint` (evidence-stall decision, the primary stop in freeze mode)."""
    from coding_review_agent_loop.cli import run_pr_loop
    from coding_review_agent_loop.errors import HumanDecisionRequiredError
    from agent_loop_helpers import FakeRunner
    from test_pr_loop_evidence_stall import _coder, _config, _plan_context, _review, _tagged

    runner = FakeRunner(
        claude_outputs=[_coder(1), _coder(1)],
        codex_outputs=[_review([_tagged()]), _review(carried=["item-1"]), _review(carried=["item-1"])],
    )
    with pytest.raises(HumanDecisionRequiredError) as stopped:
        run_pr_loop(runner, pr_number=77, config=_config(tmp_path),
                    approved_plan_context=_plan_context("row-a", "row-b"))
    message = str(stopped.value)
    assert "is stalled on evidence only" in message
    _assert_waiver_hint(message, head=runner.pr_payload["headRefOid"], rows=["row-a", "row-b"])


def test_stall_decision_hint_groups_failing_rows_and_lists_already_waived_rows_2217():
    """`stop-hint`, `per-row-failure-ack`, `journal-failure-record-wide` (notice groups)."""
    from coding_review_agent_loop import evidence_waiver as ew
    from coding_review_agent_loop.pr_loop_support import render_evidence_stall_decision

    head = "a" * 40
    rows = {"r2": "canonical-status:stale/unverified", "r3": "canonical-status:incomplete",
            "r4": "canonical-status:stale/unverified", "r5": "canonical-status:missing"}
    categories = {"r2": ew.PER_ROW_FAILURE, "r3": ew.JOURNAL_FAILURE, "r5": ew.UNCLASSIFIED}
    ew.activate(ew.WaiverProjection(head=head, waived_row_ids=frozenset({"r9"})))
    try:
        message = render_evidence_stall_decision(77, head, "f" * 64, rows, 2, waiver_categories=categories)
    finally:
        ew.activate(ew.EMPTY_PROJECTION)
    _assert_waiver_hint(message, head=head, rows=["r2", "r3", "r4", "r5"])
    lines = message.splitlines()
    per_row = next(line for line in lines if line.startswith("- Per-row authoritative failures"))
    journal = next(line for line in lines if line.startswith("- Rows flagged by a record-wide journal failure"))
    unclassified = next(line for line in lines if line.startswith("- Unclassified rows"))
    assert "`r2`" in per_row and "`r3`" not in per_row
    assert "`r3`" in journal and "unsuperseded failed or timed-out run" in journal
    assert "`r5`" in unclassified
    assert not any("`r4`" in line for line in (per_row, journal, unclassified))
    assert "Already waived at this head: `r9`" in message
    assert '"acknowledged_failing_row_ids": []' in message


def test_a_partial_waiver_keeps_the_evidence_only_section_and_hint_for_the_rest_2217():
    """`mixed-finding`: with r1 waived the stop still renders for r2."""
    from coding_review_agent_loop import evidence_waiver as ew
    from coding_review_agent_loop.no_progress import evidence_only_ledger
    from coding_review_agent_loop.protocol import UnresolvedReviewItem

    head = "b" * 40
    item = UnresolvedReviewItem(item_id="item-1", reviewer="Codex", source_round=1, text="evidence",
                                status="blocking", evidence_row_ids=("r1", "r2"))
    assert evidence_only_ledger([item], {"r2"}, {"r1"})
    ew.activate(ew.WaiverProjection(head=head, waived_row_ids=frozenset({"r1"})))
    try:
        hint = ew.hint_for_items(77, head, [item], {"item-1"}, {})
    finally:
        ew.activate(ew.EMPTY_PROJECTION)
    assert '"row_ids": ["r2"]' in hint and "Already waived at this head: `r1`" in hint


# --- #2229: census-limited naming ---------------------------------------------------

import fnmatch as _fnmatch_2229  # noqa: E402

import census_2229_helpers as c2229  # noqa: E402
from coding_review_agent_loop.config import validate_fixture_foreign_scopes as _validate_scopes_2229  # noqa: E402
from coding_review_agent_loop.fixture_census import (  # noqa: E402
    census_cause_clause,
    census_limitation_lines,
    census_stall_text,
)
from coding_review_agent_loop.local_test_evidence import (  # noqa: E402
    LocalTestEvidence as _Evidence2229,
    bounded_evidence_for_round as _bounded2229,
    unsuperseded_receipts_sentence as _generic_sentence_2229,
)
from coding_review_agent_loop.pr_census_stop import census_limitation_context  # noqa: E402
from coding_review_agent_loop.no_progress import render_evidence_only_section  # noqa: E402

_PACKAGEKIT_2229 = c2229.escape_item(
    pid=812, ppid=1, comm="packagekitd", cgroup="/system.slice/packagekit.service",
    clearable=False, failure="pid1-or-delegated-parent", suggested=None,
)


def _census_coder_record_2229(*receipts):
    evidence = _bounded2229(_Evidence2229(observations=tuple(receipts)))
    return PostedRoundMetadata(
        flow="pr", role="coder", agent="Claude", round_number=3, subject=c2229.HEAD, local_test_evidence=evidence,
    )


def _census_receipt_2229(receipt="receiptredis", *items):
    record = c2229.census_limited_record(c2229.cleanup_event(*(items or (c2229.escape_item(), _PACKAGEKIT_2229))))
    return c2229.observation(receipt, fixture=record)


def test_census_naming_prints_a_proof_backed_glob_or_a_no_glob_reason_2229():
    """Matrix row `stop-names-glob` (naming from a raw supervisor event)."""
    metadata = _census_coder_record_2229(_census_receipt_2229())
    text = census_limitation_context(metadata, head_sha=c2229.HEAD)
    assert text.startswith("Census-limited local evidence:")
    assert f"comm=sleep pid=4242 ppid=4100 cgroup={c2229.TMUX_CGROUP}" in text
    flag = f"--fixture-foreign-scope '{c2229.TMUX_GLOB}'"
    assert flag in text
    assert _validate_scopes_2229((c2229.TMUX_GLOB,)) == (c2229.TMUX_GLOB,)
    assert _fnmatch_2229.fnmatchcase(c2229.TMUX_CGROUP, c2229.TMUX_GLOB)
    assert "0::" not in text
    assert "comm=packagekitd pid=812 ppid=1" in text
    assert "no --fixture-foreign-scope glob can clear it: pid1-or-delegated-parent" in text
    assert "--rerun" not in text
    # Another head or no census receipt renders nothing.
    assert census_limitation_context(metadata, head_sha="f" * 40) == ""
    plain = _census_coder_record_2229(c2229.observation("receipt-clean"))
    assert census_limitation_context(plain, head_sha=c2229.HEAD) == ""


def test_census_naming_is_bounded_with_omitted_counts_2229():
    many = tuple(
        c2229.escape_item(pid=5000 + index, comm=f"proc{index}") for index in range(5)
    )
    receipts = [_census_receipt_2229(f"receipt{index}", *many) for index in range(5)]
    lines = census_limitation_lines(_bounded2229(_Evidence2229(observations=tuple(receipts))))
    assert "- and 2 more census-limited receipt(s) not listed" in lines
    assert sum("and 2 more escaped process(es) not listed" in line for line in lines) == 3
    assert sum(line.strip().startswith("- comm=") for line in lines) == 9


def test_stop_texts_name_the_census_cause_not_only_the_generic_clause_2229():
    """Matrix row `stop-names-glob` (evidence-only and evidence-stall stop text)."""
    from coding_review_agent_loop.pr_loop_support import render_evidence_stall_decision

    evidence = _census_coder_record_2229(_census_receipt_2229()).local_test_evidence
    clause = census_cause_clause(evidence)
    assert clause and clause != _generic_sentence_2229(evidence)
    assert "operator-only remedy" in clause and c2229.TMUX_GLOB in clause
    section = render_evidence_only_section(
        {c2229.REDIS_ROW: "stale/unverified"},
        [{"row_id": c2229.REDIS_ROW, "code": "census-limited-execution", "message": "census limited"}],
        environment_cause=clause,
    )
    assert "Likely environment cause: census-limited fixture receipts" in section
    assert "comm=sleep" in section
    stall = render_evidence_stall_decision(
        77, c2229.HEAD, "a" * 64, {c2229.REDIS_ROW: "canonical-status: stale/unverified"}, 2, evidence=evidence,
    )
    assert census_stall_text(evidence).strip() in stall
    assert f"--fixture-foreign-scope '{c2229.TMUX_GLOB}'" in stall
    assert census_cause_clause(None) == "" and census_stall_text("not json") == ""


@pytest.mark.parametrize("order", ["carried-first", "census-first"])
def test_evidence_only_section_shows_the_substantive_census_diagnostic_2229(order):
    """Matrix row `early-stop-not-triggered` (row display under a later stop)."""
    carried = {"row_id": c2229.REDIS_ROW, "code": "carried-forward-claim", "message": "carried"}
    census = {"row_id": c2229.REDIS_ROW, "code": "census-limited-execution", "message": "census limited",
              "receipt_id": "receiptredis"}
    diagnostics = [carried, census] if order == "carried-first" else [census, carried]
    section = render_evidence_only_section(
        {c2229.REDIS_ROW: "stale/unverified", "row-clean-6": "missing"},
        [*diagnostics, {"row_id": "row-clean-6", "code": "missing-claim", "message": "No claim."}],
    )
    assert f"`{c2229.REDIS_ROW}` (stale/unverified): census-limited-execution — census limited" in section
    assert "carried-forward-claim" not in section
    only_informational = render_evidence_only_section({c2229.REDIS_ROW: "verified"}, [carried])
    assert ": no diagnostic recorded" in only_informational
