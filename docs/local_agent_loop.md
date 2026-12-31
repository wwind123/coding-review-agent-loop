# Local Coding Review Agent Loop

`coding-review-agent-loop` is a local CLI that orchestrates coding agents through a GitHub pull request review loop. Its main advantage is account reuse: it shells out to locally authenticated `claude`, `codex`, `gemini`, and `gh` CLIs instead of calling model APIs directly. If your local agent CLIs are backed by existing AI subscriptions or authenticated developer accounts, the review loop can use those existing entitlements rather than requiring separate model API keys.

**Claude billing note:** Anthropic had announced that non-interactive `claude` usage — including `claude -p` as used by this tool — would move from your subscription's rate limits to a separate monthly Agent SDK credit. As of June 15, 2026 that change has been **postponed**: `claude -p` / Agent SDK usage continues to draw from your existing Claude subscription as before, with no separate credit, and Anthropic has said it will give advance notice before any future change. See [Anthropic's support article](https://support.claude.com/en/articles/15036540-use-the-claude-agent-sdk-with-your-claude-plan) for the latest.

The default flow is:

1. A coder agent creates or updates a PR.
2. One or more reviewer agents review the PR.
3. If any reviewer finds blockers, the coder fixes the PR.
4. The loop repeats until every reviewer approves in the same round or `--max-rounds` is reached (default: 10).

### Reviewed execution strategy contract

New planning and plan-revision turns must emit generation 1 with an
`execution_recommendation`. Its scope ledger gives every requirement a stable
ID and acceptance criteria; coupling constraints keep inseparable work in one
delivery. A `one-shot` recommendation has one exact-once delivery and explicit
`none` retained-parent and final-integration allocations. A `staged`
recommendation has ordered enriched child stages plus independent retained and
final-integration allocations, with exact-once coverage and at least two real
allocations. It also records automation, dependencies, rollout risk,
compatibility constraints, and caveats.

The recommendation is executable only through an explicit policy compatible
with its canonical strategy. `one-shot` permits `implement-one-shot`; `staged`
permits `decompose-only` or `implement-by-phase`. The opt-in `auto` policy is
resolved only after approval: `one-shot` selects `implement-one-shot`, while
`staged` selects `implement-by-phase`. Legacy-undecided plans stop with an
actionable request for a reviewed revision, and incompatible explicit pairs
fail closed before approval-bound writes. A compact execution decision records the approved
plan identity and full recommendation digest, while the complete recommendation
and any bounded transport sidecars remain the recovery source. A decision is
bound to its approved plan hash, so a second decision under a different hash
normally fails closed. A plan-first re-approval may supersede an old decision
when its work is absent or positively verified terminal: child issues are CLOSED,
PRs are CLOSED or MERGED, and the reserved `agent-loop/managed-<issue>` branch
is absent. CLOSED unmerged PRs permit retirement but do not prove delivery.
Every child search and the all-state PR inventory must be readable and complete;
unknown states, unresolved comment references, open work and uncertain branch
reads block before execution writes. A leftover managed branch blocks even after
merge: verify its work is finished, then delete the branch manually and retry.
The loop never deletes it automatically.

The new decision names the retired hashes in its existing `retires_plan_hashes`
field; prior work remains on the thread as history. Retirement is per record,
so A/B/A plan-hash recurrence preserves the newest A. Plan-first entry may defer
a fully authenticated terminal canonical handoff until approval, but that grants
no execution authority. The same plan still refuses terminal recovery; a different
plan requires proven retirement. Direct issue mode keeps its terminal refusal.
On restart, current-plan records first attribute their own children and PRs.
Only verified terminal, unclaimed history is excluded from routing, including
hash-less split records and closed parent-linked children. Reopened history,
unattributed open work and ambiguous ownership block. Fresh topology
summaries, child identities, and handoffs are keyed by strategy `staged`, source
`approved-plan-v1`, contract version, digest, ordinal, and stable stage ID;
legacy records keep their exact historical mode/source lookup and serializer.
Plan-only retains its existing approved-follow-up audit record, explicit split
materialization, and unfiled-scope warning, but creates no fresh decision,
canonical topology, phase-child handoff, or dispatch. Old unversioned comments and two-field
typed stages remain legacy-undecided. Mechanical normalization can only reformat a
complete recoverable v1 source; missing or partial strategy data requires a new
planner turn.

### Plan-growth gate

`--plan-execution-mode auto` takes the one-shot or staged choice from the
planner's recommendation. Reviewers can then drive detail into a one-shot plan
round after round until it no longer fits a comment (#871). The plan-growth
gate (#886) measures every generation-1 candidate plan deterministically and
routes a grown one-shot plan back to a choice: restructure as staged, or carry
a reviewed justification.

**Signals.** A signal crosses when its measurement reaches its threshold:

| Signal | Measurement | Flag (default) |
| --- | --- | --- |
| `rendered-size` | Characters of the candidate's canonical plan text (the text the approved-plan hash covers, before round metadata, the compact digest or sidecar spill) | `--plan-growth-max-chars` (120000, twice the 60000-character comment limit) |
| `scope-items` | Distinct `execution_recommendation` scope item IDs | `--plan-growth-max-scope-items` (12) |
| `matrix-rows` | Risk-matrix rows | `--plan-growth-max-matrix-rows` (18) |
| `revision-count` | Authenticated planner-authored plan candidates, including this one | `--plan-growth-max-revisions` (6) |

The size comparison is a heuristic for "this plan carries too much design
detail", not a transport check; transport overflow is handled separately. The
canonical text carries the recommendation and matrix both rendered and as
encoded records, so it runs about twice the visible plan: approved plans in
this repository measured about 21k characters for a three-scope-item plan and
50-85k for ordinary five- or six-item plans, while plans that outgrew one
delivery measured 120-195k.
Revision count is only a combining signal: it crosses only while the plan is at
least half the size threshold. Reviewer-only phase-advance rounds and resumed
replays never count as revisions, and reviewer finding counts are never a
signal. Non-positive thresholds are rejected. The defaults sit well above
ordinary plans, so small work keeps the one-shot path unchanged.

**Gate.** With `--plan-growth-gate enforce` (the default), a v1 one-shot plan
that crosses any signal must carry `one_shot_growth_justification` with exactly
`crossed_signals` (the signals it crosses, no more and no fewer) and a
`rationale` of at most 2000 characters. The field is part of the canonical plan
payload and therefore of the plan identity reviewers approve. Every candidate is
self-checked against its own measurements before any reviewer turn: a missing
or incomplete justification, a leftover justification on a plan that no longer
crosses anything, or any justification on a staged plan is a correctable
validation failure fed back to the planner. A revision may also answer the
notice by shrinking below every threshold. A semantic patch writes the field
with `replace`; `replace` with `null` removes it. When a candidate recovered from
history fails the gate, an all-approved round (or, under primary-then-panel, a
primary approval that would otherwise schedule the panel advance) starts a
planner revision carrying an orchestrator growth notice instead of approving;
the notice is not a reviewer item. Resume, carried approvals and managed-CI
authorization re-apply the same check and fail closed. Legacy unversioned plans
are never gated, and `--plan-growth-gate off` disables the gate while still
logging measurements.

**Handoff verdict (#1074).** The approved-plan handoff record that binds an
issue to its implementation PR carries the gate's approval-time verdict: the
gate mode in force, the thresholds, the crossed signals, and a status of
`compliant`, `non-compliant` or `not-applicable` (a legacy or free-form plan
the gate exempts). The status is computed whatever the mode, so a plan approved
with the gate off still records whether it would have passed. Handoff-backed
resume (managed-CI fresh authorization, ordinary managed resume and ordinary PR
recovery) re-validates against that recorded verdict, never against today's
thresholds: a plan judged compliant when approved stays compliant after the
thresholds are lowered, and a recorded `non-compliant` verdict refuses while the
gate is enforced; `--plan-growth-gate off` still accepts it. A closing-ID
superset keeps its plan's verdict, and a signed rebind records the replacement
plan's own verdict. **Compatibility rule:** a handoff record without a verdict
predates it and is accepted as legacy. This is intended: such a plan crossed the
approval boundary before its gate state was recorded, and re-judging it now
would force a re-plan of in-flight work that no reviewer can fix inside the PR.

**Reviewer lever.** Plan reviewers may block with a finding that says "this
detail belongs in a child plan; restructure as staged" rather than pushing more
detail into the parent. They evaluate any growth justification as a semantic
claim like any other. The planner answers with a staged recommendation or a
justification. When staging, the parent keeps scope, stage boundaries,
interfaces between stages and acceptance criteria; per-stage design goes to
`requires-child-planning` children.

**Scope ledger.** A revision that converts a v1 one-shot plan to staged must
keep every prior scope item's ID, requirement text and acceptance criteria
(whitespace-normalized; added criteria and new items are allowed). Make
intentional scope edits in a separate non-converting revision so reviewers see
them as an ordinary scope change. This rule applies even with the gate off.

**Rebind advisory.** When a signed re-plan rebinds an existing PR to a one-shot
replacement plan that crosses a structural signal, the rebind comment carries an
informational growth advisory, independent of the contract-expansion notice. It
lists the crossed signals and the reviewed justification (or states that none
exists) and never blocks the rebind.

**Costs.** Staged work costs more: child issues, handoffs and a managed-CI
cycle per child. A parent that is too thin under-specifies its children, and a
child that itself recommends staging still stops for human handling (#720). The
gate asks for a reviewed choice; it does not force staging.

### Child execution dispositions

Every child in a fresh staged generation-1 recommendation has a reviewed
execution disposition. The planner makes the semantic choice and plan
reviewers approve or block it. `agent-pr` stages use
`direct-implementation` when the approved parent slice is a complete contract,
or `requires-child-planning` when design choices remain. `human-action` and
`manual-close` stages use `human-owned`. The orchestrator validates only the
typed declaration, internal consistency, direct-readiness fields, and
provenance; it does not infer readiness from issue size, file count, or prose.

Direct readiness requires no unresolved design decisions and non-empty
non-goals, dependency notes, compatibility constraints, and rationale. A
direct child records its handoff and implements from the approved parent phase
without a duplicate plan review. A planning-required child records a planning
handoff before any planning agent runs, then runs
`agent-loop issue <child> --plan-first --plan-execution-mode auto`. Only after
that child plan is reviewed may a one-shot child recommendation reach an
implementation coder. If the child itself recommends a staged topology, the
run stops for human handling under #720 before persisting nested topology work.

The effective route is deterministic. A recorded handoff wins and is
reconciled first. Without one, one valid signed override may select the route;
otherwise the reviewed phase declaration is used. Missing legacy metadata or
an unsupported topology source fails closed to child planning. Direct routing
always reuses the reviewed parent phase's readiness evidence—override metadata
cannot supply it. Human-owned stages remain a stop. Plain issue mode cannot
switch a planning route, and `--plan-first` cannot switch a direct route.

Signed overrides are durable JSON records in a comment signed by a human
reviewer. They identify the parent issue, approved plan hash, stable stage ID,
new disposition, and rationale. Discovery first rejects misaddressed or
out-of-topology records, then scopes, deduplicates, and conflict-checks records
for the routed stage. Conflicting records never use latest-wins ordering. The
handoff stores the canonical record digest; every resume and PR validation
must rediscover that exact record. Deleting, editing, adding after dispatch, or
superseding an applied record causes a fail-closed human-repair stop.

PR provenance follows the reconciled route. A direct child's PR binds to the
approved parent phase plan hash. A child-planned PR binds to the child's own
reviewed plan hash while retaining and validating its parent identity,
decomposition summary, and inherited risk-matrix obligations. Reruns reuse the
checkpoint, handoff, child plan, implementation handoff, and canonical PR, so
the route cannot change because context was truncated or the command was run
again.

A child plan does not have to reproduce its inherited rows byte for byte. For
each inherited row it must keep the row ID, never lower applicability
(`not-applicable` < `applicable` < `required`), copy every parent forbidden side
effect exactly (case and whitespace included; additions and reordering are
fine), and keep the text of the entry path or mode, initial state, event, and
expected outcome verbatim, adding refinements after it. The label, scope links,
and execution owner are free, child-local rows may be added, and the proposed
test level and location may change. Every admissible difference other than
label, scope links, and ordering is shown to the child plan reviewers as a
parent-versus-child coverage delta, and reviewers block any extension or test
placement change that narrows the inherited coverage.

The child planner and reviewers are shown the inherited rows in full in every
plan prompt form, in exactly the form the validator compares. The check runs
during child planning, before a candidate plan is posted: a candidate that
weakens an inherited row is never published or reviewed, and the planner is
re-invoked with a diagnostic naming each row and field, at most two times per
planning round. If every candidate is rejected, one authenticated diagnostic
record is posted and the run stops before any reviewer or implementation turn;
rerunning the same `--plan-first` command feeds that record to the next planner
turn. Neither prompt block is ever truncated: inherited rows too large to show
losslessly stop child planning with a sizing diagnostic that points at the
parent plan, and a child whose deltas are too large to show is replanned. PR
validation applies the same comparison on parent dispatch and direct child
invocation, so an already approved child plan that satisfies
these rules resumes PR review without replanning.

#### Relaunch commands and staged order

The approved-plan-v1 decomposition summary on the parent, and the parent's
decompose-only and implement-by-phase stdout, list one relaunch command per
child, derived from that child's reviewed disposition:

- `direct-implementation`: `agent-loop issue <child>` (there is no `--direct`
  flag).
- `requires-child-planning`, or a legacy-ambiguous child without a recorded
  disposition: `agent-loop issue <child> --plan-first --plan-execution-mode auto`.
- `human-owned` stages: no agent-loop command; close the child once the work
  is done.

The commands reflect the reviewed disposition at decomposition time; a signed
override posted before dispatch changes the route. Append your own reviewer,
model and permission flags. The `--implementation-coder*` flags require
`--plan-first`, so they apply only to planning children.

Staged children are started in recorded order. Before direct child entry
posts any handoff or invokes a coder or planner, it checks every earlier stage
of the recorded order, not only the declared `depends_on_stage_ids`. It uses
the parent's own staged-progress rules, read-only: an agent stage counts only
with an authenticated MERGED canonical PR, and a child left open after an
integration-branch merge counts only when that merge passes the same base and
trust verification the parent's closure uses. A human-owned stage counts once
its child is closed. The first undelivered stage stops the run with
`dependency #M (stage k) is not merged`, a recovery line for each undelivered
stage, and the command to rerun. A stage that was never started gets its own
relaunch command. Broken dependency provenance (a declared stage missing from
the summary, or a child without an issue number) is an ordinary failure
(exit code 1).

#### Issue command exit codes

`agent-loop issue` exits with:

| Code | Meaning |
| --- | --- |
| 0 | The run finished. |
| 1 | An orchestration failure; read the diagnostic and repair before rerunning. |
| 2 | Argument errors, a worker-budget refusal, or a staged outcome that needs a human decision (printed as JSON). |
| 3 | A rate-limit reset is beyond the auto-retry threshold; retry later. |
| 4 | The run reached a human decision boundary. |
| 5 | A decomposition prerequisite is not merged: an earlier stage of this child's parent topology is not delivered yet. Finish that stage, then rerun. |

Every human-decision stop exits 4. This includes malformed or misplaced signed
reviewer-board amendments, child-disposition overrides and child-plan
supersession records, and the plan no-progress stop. The
message after the `agent-loop: HUMAN DECISION REQUIRED` header always has
three parts:

```text
<what happened; may span several lines>
To clear: <the one command or action that clears the stop>
Safe to automate: yes|no - <why>
```

Nothing follows the `Safe to automate` line. A queue runner can therefore treat
exit 4 as "needs a person" and read the last two lines to decide whether it may
take the clearing action itself. Most signed-record stops say `no`: the clearing
action edits signed human input, which an automation must not author or delete.
The staged outcome printed as JSON keeps exit code 2.

These codes apply to the `issue` command. `agent-loop run-tests` passes through
the wrapped command's own exit status, so pytest's exit code 5 (no tests
collected) can appear there with a different meaning.

### Re-planning an approved child plan

The planning-time check above prevents a *new* child plan from being approved
while it weakens inherited rows. A plan approved earlier, for example before the
contract tightened, is a historical artifact that can still fail the check. It
is never grandfathered and the comparison is never relaxed; instead the failure
names one of two supported routes.

**Before any implementation handoff.** When a resumed, fully approved child
plan fails the check, the loop posts one plain audit comment (keyed by the plan
hash, so a rerun does not repeat it) and runs an enforced revision turn: the
planner receives the field-level diagnostic attributed to the orchestrator, no
reviewer item is invented, the revision is mechanically rechecked before it is
published (at most two replans, with the usual persisted diagnostic on
exhaustion), and the next round runs the complete reviewer board with no
approval carried from the superseded plan. If the round budget is already
spent, the run stops with a message naming `--max-rounds`. No signed record is
needed here, because nothing downstream is bound to the plan.

**After a handoff, with an open PR.** Issue mode judges the handed-off plan
before it resolves the canonical PR. If the plan is inadmissible and no signed
record matches, the run stops before any agent turn or write, printing the
weakening diagnostic, this record pre-filled for the child, and the rerun
command:

````markdown
Child plan supersession:

```json
{
  "child_issue": 925,
  "kind": "child-plan-supersession",
  "parent_issue": 924,
  "rationale": "Approved before the inherited-matrix contract tightened.",
  "schema_version": 1,
  "stage_id": "stage-1",
  "superseded_plan_hash": "<16-hex plan hash printed by the diagnostic>"
}
```
-- Human Reviewer
````

The record is read only from the child issue and only from a comment carrying
the standalone human reviewer signature. Malformed or unsigned records are
reported and ignored. A signed record naming another child, parent, or stage
stops for a human decision. Identical duplicates collapse; records for different
superseded hashes coexist (one per historical re-plan); two distinct records for
the same superseded hash always stop for a human decision.

The record is consulted for every handed-off plan, not only an inadmissible
one: admissibility asks whether the plan is broken, the signed record asks
whether a human authorized replacing it. An admissible plan with no matching
record resumes its PR unchanged; an admissible plan with a matching record (a
deliberate re-plan such as an authorized scope reduction) reopens planning
exactly like an inadmissible one. In that case the planner receives the
record's rationale as the revision instruction, and a resumed approval of the
superseded plan runs the revision instead of approving and rebinding the plan
the human asked to replace.

With exactly one matching record and an open canonical PR, planning reopens:

- The record's digest is written into the round metadata of every planner round
  of the re-plan. Only a plan whose planner rounds start from the superseded
  plan, chain to each other without a gap, all carry that digest, were posted
  after the signed comment, and resolve to one discoverable signed record is
  treated as produced by the authorized re-plan. A later plan that predates or
  bypasses the authorization, a round bound to another record, a gap, or a
  deleted record fails closed before any agent runs.
- When the revision is approved, the existing PR is re-authenticated (open, same
  number) and rebound by **one** issue comment containing the superseding
  issue-to-PR handoff record and a rebind audit record (child, PR, both plan
  hashes, digest, first re-plan round, approved round). The PR-side closing
  contract is never rewritten, so an interruption leaves either the old binding
  (the rerun performs the rebind only) or the new one (the rerun resumes the
  PR). The write is skipped when it already exists. A plan-only invocation
  stops after approval; the next rerun performs only the rebind.
- Before that rebind comment is written, the superseded and replacement plans
  are compared on their structural contract: plan steps (full text), every
  field value of each risk/test matrix row (keyed by row ID), every field
  value of the execution recommendation (scope items, coupling constraints,
  allocations, and every stage field including summary, order, dependencies,
  notes, risk, and execution disposition), and its strategy. When the
  replacement has a step whose text is not in the superseded plan (even at the
  same step count), adds a row, adds or changes a value in an existing row or
  in the recommendation, or changes the strategy, a log line records it and a
  bounded notice section in the same rebind comment names what grew and notes
  that the PR's implementation predates it, so the operator can decide whether
  to decompose. Each named item is bounded but shows its changed part: lines
  of a multi-line item are joined, and a long prefix shared with the
  superseded item is elided. Because it shares the rebind comment, an
  interruption cannot
  leave a rebind without its notice. The notice is informational only: it
  never stops the run, a failure to compare is only logged, quoted plan text is
  escaped, an equivalent plan adds nothing, and it is not repeated later.
- The PR-side closing contract keeps authenticating against the closing-contract
  lineage base: the most recent issue-side handoff record that is not a same-PR
  equal-ID plan replacement. The plan hash comes from the latest record. The
  closing-ID contract digest never identifies a plan replacement, since every
  unchanged-ID rebind shares it.
- Every path on which a replacement plan can become a PR's plan context, issue
  entry, `agent-loop pr <n>` entry, and mid-run adoption at a qualification
  gate, runs one verifier: the rebind audit record must be in the same comment
  and agree with the handoff, the digest-bound rounds, and a discoverable signed
  record, and the replacement plan must itself pass the inherited check.
  Otherwise the run stops with a human-repair diagnostic and posts nothing.
  The verifier follows the most recent plan-changing handoff record, so a
  closing-issue superset recorded after a rebind never hides it. How the
  current plan became the binding is verified before a new signed record for
  that plan is accepted: an unverified replacement cannot be re-planned away,
  while a verified plan that a later contract tightening made inadmissible can
  be superseded again with its own signed record.
- The round that reviews the revision runs the complete reviewer board under
  staged planning, including when the run restarted right after the revised
  plan round was posted; the requirement is recomputed from the issue history.
  PR reviewer approvals are keyed by plan hash and subject, so none recorded
  before the rebind counts under the new plan.
- The execution decision record the original planning run left under the
  superseded plan hash stays on the issue as history. After a rebind, issue
  mode walks the live PR's plan-changing handoff transitions back from the
  latest one. Each transition must carry its own rebind audit record and a
  verified signed re-plan lineage, and a standalone audit record with no
  transition counts for nothing. A decision bound to a plan hash that the
  chain replaced is skipped, and the resumed run
  records the decision for the rebound plan. A decision under any other plan
  hash is still a competing topology and fails closed. An issue that got
  stuck on this conflict before the fix recovers by rerunning the same
  issue-mode command, with no manual edit.
- The managed-CI authorization records on the PR that name the superseded
  plan hash likewise stay as history. The explicit fresh authorization
  (`--managed-ci-fresh`) uses the same verified chain: an actor-owned record
  whose only difference is a plan hash the chain replaced is not a conflict,
  and the new grant is bound to the rebound plan. A rebind does not move the PR
  head, so a retired-plan grant at the live head is accepted as the new grant's
  predecessor without a descendant proof; any other predecessor still needs
  GitHub to prove the live head descends from it. Ordinary managed resume and
  PR qualification carry the same verified set, so later runs resolve the
  rebound grant and skip the retired ones instead of failing on them. A record
  that differs in any other field, or names a plan hash no verified transition
  replaced, still refuses. A PR stuck on this conflict recovers by rerunning
  the fresh authorization command the ordinary path recommends.

`agent-loop pr <n>` never re-plans or rebinds; it prints the issue-mode route.
That includes an admissible bound plan with a pending matching signed record:
PR mode stops before any reviewer runs rather than reviewing the PR against a
scope no approved plan contains, since a PR-mode coder turn cannot produce the
replacement plan. The same check runs again on the freshly fetched child issue
at qualification and before every approval or merge, under every review
policy and with or without `--auto-merge`. A record posted while reviewers
were running therefore stops the run before it approves or merges.
Keep the signed record on the child issue after the rebind. Re-planning
continues the child's round numbering, so a higher `--max-rounds` may be needed.
Not supported: abandoning or replacing the PR, re-planning direct-implementation
or non-child issues, parent-plan revision, rewriting the PR-side contract, and
any unsigned or flag-only bypass once a handoff exists.

**Migration note.** A tightened inherited-matrix contract makes children
approved under the looser contract inadmissible the next time the loop touches
them. Both routes above are the intended migration path.

### Removing an unavailable reviewer from an in-flight run

When a required PR reviewer becomes unavailable (or its response is still
rejected after its re-asks, or it reports an incomplete review) while another
reviewer blocked in the same round, the round continues to the coder: the
failed reviewer's carried items stay unchanged, the round's reconciliation
comment names it as failed, and it is invoked again in the next round (#2129).
Plan review rounds follow the same rule. A failed reviewer is never counted as
approving.

Otherwise, when a required PR reviewer becomes unavailable and the board has
more than one reviewer, the PR run stops in the round where it is detected
(#1129), after the other reviewers finish that round and before any evidence
terminal record, coder turn, CI wait, qualification, or merge. This applies
when every other reviewer approved, in an evidence pass, in the final allowed
round, on a quota reset, and when no must-fix item remains. The `AgentLoopError` and an incomplete-review PR comment name the
reviewer, its failure category, the detection round, the healthy and blocking
reviewers, and the open must-fix count. The remedy depends on the policy:
restore the backend and rerun unchanged (every policy); for scheduler-contract
policies, a signed amendment (printed only after a dry run accepts it) plus a
rerun with the original board; for `all-reviewers`, a rerun with the reviewer
dropped from the `--reviewer` flags, except on strict managed-CI issue-created
PRs where only restoring the backend works. When the board cannot be reduced
(the primary or last secondary), only prose guidance is given. A stopped
evidence pass is repeated in full on rerun. The PR comment never contains the
amendment JSON.

The error and the comment also report what CI already shows on the reviewed
head (#2282), so a broken build is visible before the reviewer is restored.
The checks are read once, without waiting: failed checks are listed with their
links (at most 10, then a count), pending checks take one line, and a note
says when some or all checks could not be read. Nothing is added when every
check was read and none failed or is pending. The report does not change when
the run stops, and no coder turn is started for a failed check.

If one reviewer's backend becomes unavailable, for example because its quota is
exhausted, rerunning without that reviewer is a recorded board change, on a PR
(#1376) and in planning (#1377), unless it takes the board below
`--min-reviewers` or `--min-distinct-providers`. The planning policy stays
immutable for the run. A below-floor refusal prints a filled-in **signed
reviewer-board amendment** record. A human operator posts it
to record a deliberate, audited reduction of the board:

````markdown
Reviewer board amendment:

```json
{
  "effective_from_round": 3,
  "flow": "plan",
  "issue": 942,
  "kind": "reviewer-board-amendment",
  "original_required_reviewers": [
    "Codex",
    "Claude",
    "Antigravity"
  ],
  "policy": "primary-then-panel",
  "pr_number": null,
  "primary_reviewer": "Codex",
  "rationale": "Antigravity weekly quota exhausted.",
  "reason": "backend-unavailable",
  "removed_reviewers": [
    "Antigravity"
  ],
  "schema_version": 1
}
```
-- Human Reviewer
````

- **Where to post it.** Post a `plan` record (`issue` set, `pr_number` null)
  on the issue being planned. Post a `pr` record (`pr_number` set, `issue`
  null) on the PR itself, including standalone `agent-loop pr` runs. A record
  on the wrong surface, a record naming another issue or PR, and a `pr` record
  on the owning issue all stop for a human decision.
- **Choosing `effective_from_round`.** Use the round number the drift error
  prints. That is the round the resume re-enters, whether the round is only
  partly recorded or already reconciled, and it is not always the latest
  visible round number. Any other value stops before any agent turn or comment
  and prints the corrected template. A reconciled round counts even when every
  approval in it was carried over unchanged. For a PR, a template is printed
  only for a round the amendment can resume: the round is reconciled, nobody
  has published in it yet, or the amendment removes every reviewer that would
  otherwise need a fresh turn beside a review already published in that round.
  A reviewer needs no fresh turn only when its published review in that round
  still passes the resume checks (including panel qualification under a staged
  policy), or when the round did not select it and its latest review of the
  same head is an approval from an earlier round that the run would carry
  (including the architecture contract when architecture context is enabled),
  with no force-full board and no pending finding of its own. When that cannot be confirmed, the
  reviewer counts as needing a fresh turn.
  When no such round exists, or the round cannot be determined, the notice says
  that no safe amendment round can be determined yet and prints no round or
  template; restore the reviewer backend or inspect the PR's round records.
- **Which board to rerun with.** Posting the record is what removes the
  reviewer. For a PR run, keep the original reviewer board configured
  (recommended); the run derives the amended board from the signed record and
  never selects, invokes, or requires the removed reviewer, including under an
  automatic force-full latch. The reduced board is also accepted, except on an
  issue-created strict managed-CI PR, where the approved plan is re-verified
  against the flags you supply and the original board is required. Planning
  reruns use the reduced board. A different board stops while the signed record
  is still pending, and becomes a recorded board change once the record has
  taken effect. If you posted a record and still see a refusal, the record was
  not recognized, so look for an ignored-record diagnostic in the log.
- **Record format.** Line endings may be LF or CRLF (a lone CR is not
  supported). A comment that consists only of one fenced block naming the
  record kind but not written as a ```` ```json ```` fence is reported as an ignored
  record and is never applied.
- **Records posted under an unread amendment.** If a run posted scheduler
  records after an amendment comment it could not read, those records are never
  reinterpreted. The drift error then tells you to delete the unread amendment
  comment and post a fresh signed record with the printed `effective_from_round`.
  On a PR, no round is printed when the re-entered round cannot be determined,
  or when it is open and partly published beside a reviewer that would need a
  fresh turn. The notice then says that no safe effective round can be
  determined yet.
- **Named plan boards.** Under `all-reviewers`, named plan rounds persist the
  bound board even though they do not schedule a subset. Signed plan amendments
  can remove every seat on an unavailable backend and restore them in a later round.
- **Retroactive use.** The record rescues runs whose contract was persisted
  before this feature existed. Earlier rounds are never rewritten. Inside the
  re-entered round, reviews already posted by the remaining reviewers are
  reused, and the removed reviewer is never invoked again.
- **What stays immutable.** `policy` and `primary_reviewer` must match the
  persisted contract. The primary cannot be removed, and a `primary-then-panel`
  board must keep at least one secondary. Re-adding a removed reviewer by
  changing the reviewer flags alone is a recorded board change, on a PR and in
  planning; a signed restoration (see below) also works. Every scheduler record posted after the amendment carries the
  amended board and the record's digest; any other contract fails closed, and
  at PR qualification it refuses the merge. Amendments can chain, with each
  record's `original_required_reviewers` equal to the previous amended board.
  Two different records that amend the same board always stop for a human
  decision.
- **Findings and approvals.** An active finding whose only pending owner was
  removed is reassigned to the primary, or to every remaining reviewer when
  there is no primary. It stays blocking until a new owner clears it; nothing
  is auto-cleared. Approvals the removed reviewer already gave remain in the
  history but are no longer required. The run posts one audit comment naming
  the record, the activation round, and every reassignment. Scheduler audits,
  completion messages, and (for PR runs, on every completion path including
  managed CI) one plain completion comment on the PR note that the run
  finished on a reduced board. The activation round always posts a fresh
  scheduler checkpoint carrying the amended board and digest, even when every
  remaining reviewer's review is reused. When the activation round was already
  reconciled and a reviewer now needs a fresh turn, that checkpoint selects
  nobody and the fresh turns open the next round.
- Unsigned or malformed records are ignored with a logged diagnostic. A comment
  that contains only the record is not treated as a signed human requirement.
  All-reviewers PR runs and the non-staged plan path persist no contract, so
  there you change the reviewer flags directly and must not post a record.

**Restoring a recovered reviewer (#984).** The same signed record can restore a
reviewer through the optional `restored_reviewers` key (a non-empty list of
unique names). A restoration-only record has an empty `removed_reviewers` list
and `reason` `backend-recovered`; a removal-only record keeps `reason`
`backend-unavailable` for a shared outage. A PR removal of one or more named
seats whose model chains independently fail uses `seat-unavailable`; other seats
on their backends remain required. A shared outage must remove all active seats
on that backend in one record. For mixed shared outages and independent seat
failures, use `mixed-unavailable` and start the rationale with a line such as
`shared_outage_backends=antigravity`. Resume validates that every active seat
of each listed backend was removed. A name may not be
both removed and restored. Records without `restored_reviewers` keep the exact
#943 key set and digest. When a rerun's configured board adds reviewers back to
the persisted board, the drift error prints a filled-in restoration template.

- **Bounded by the chain.** Every restored name must appear in the
  `removed_reviewers` of an earlier link in the validated chain and must not be
  on the board being amended. A restoration therefore never exceeds the C0
  board and cannot introduce a new reviewer mid-run. The amended board is
  original − removed + restored, in C0 order.
- **Same machinery.** A restoration uses the same signed fence, the same
  `effective_from_round` activation rule, the same digest binding, and the same
  fail-closed handling as a removal. Because a board can recur
  (remove → restore → remove), two records may name the same
  `original_required_reviewers` at different chain positions. Links must be
  posted in chain order, so the earliest matching record is the next link. A
  record that matched the same board and is not consumed later in the chain is
  still a conflict that stops for a human decision.
- **Obligations.** The restoration does not re-open anything. Findings reassigned
  while the reviewer was off the board were persisted with explicit new owners,
  and they stay with those owners, whether pending or cleared. The ledger view
  only reassigns reviewers that are *still* removed. From the effective round
  on, the restored reviewer owns the new findings it raises.
- **Re-approval.** The restored reviewer is required from its effective round.
  Its reviews from earlier rounds, including approvals of an identical plan key
  or PR head, are not carried as qualifying approvals. That applies to the plan
  scheduler, the canonical plan-approval gate, and the PR exact-head approval
  set. It therefore has to approve the current artifact before completion. The
  audit comment and scheduler summaries name each restored reviewer and its
  round. A run whose board is back to C0 posts no reduced-board completion note.

**Lineage rules.** Only scheduler records that carry a contract are compared:
the plan `scheduler-prelaunch` checkpoint and PR scheduler records written under
a selective policy. Coder, reviewer, and phase-advance records are never
compared and never carry the digest. The base contract is the one on the
earliest contract-bearing record. Each record is judged by exactly one link of
the amendment chain: the latest amendment whose comment precedes the record and
whose `effective_from_round` is at or before the record's round. The record must
carry that link's board and digest exactly. A record that precedes every
amendment carries the original board and no digest. Plan resume, PR startup, and
the PR qualification gate all use this one resolver, and the gate re-reads the
amendments from the same fresh PR comment fetch as the scheduler records.

**Ledger view.** Persisted `prior_items` inside a round are never rewritten.
The reassignment is a derived view that the scheduler, disposition
reconciliation, and completion check recompute from the record on every run.
The ledger handed to the next round is built from that view, so from then on
the persisted items carry explicit owners that exclude the removed reviewer.

### Risk-based mode and transition matrices

For planning work involving multiple modes, lifecycle transitions,
persistence/restart, authorization, or recovery/failure paths, the generation-1
planning contract can require a bounded structured matrix. Applicable rows use
stable matrix-local IDs and record the entry path or mode, initial state, event,
expected outcome, forbidden side effects, proposed test level/location, related
scope IDs, and one execution owner. The planner also records important
exclusions. Narrow local work may provide a non-empty not-applicable rationale
instead of rows; the matrix is not a mandatory Cartesian product.

The matrix is a review aid until implementation evidence maps each delivered row
to an actual workflow test and existing receipt. Evidence keeps missing,
not-run, failed, timed-out, stale/unverified, and helper-only or earlier-guard
caveats visible. The structured payload and its identity are authoritative in
round metadata and the bounded sidecar; rendered tables are derived output.
Recovery tolerates renderer wording changes, while payload corruption or a
matrix-only rendering/hydration problem reports zero enforceable matrix rows
without invalidating an otherwise verified plan hash and subject. Legacy records
without a matrix remain resumable without fabrication.

The default coder is Claude and the default reviewer is Codex. Reverse the direction with `--coder codex --reviewer claude`, or use Gemini with `--coder gemini` / `--reviewer gemini`. Repeat `--reviewer` to require multiple reviewer approvals.

PR and issue-plan reviewer seats have a configuration preflight. Declare each seat
with `--reviewer-seat ID=BACKEND` and at least one `--seat-model ID=MODEL`.
Only Antigravity accepts repeated seat models as a fallback chain. Codex and
Claude seats may use `--seat-effort ID=EFFORT`; `--seat-dir ID=PATH` assigns a
checkout. Seat IDs use lowercase ASCII letters, digits, and hyphens and cannot
impersonate backend or orchestrator identities. Model overlap on one backend
and checkout collisions are rejected before dispatch. Named Antigravity and
Gemini seats are refused under sandboxed permissions because those providers
have no read-only grant. A legacy Codex, Claude, or Gemini reviewer sharing a
backend with a named seat needs an explicit reviewer model, since its implicit
CLI default cannot be checked for overlap. Backend-wide model and effort flags
require an active coder or explicit legacy reviewer for that backend; use
`--seat-model` and `--seat-effort` for named seats. Named-only PR boards suppress
the implicit Codex reviewer; an explicit `--reviewer` adds a legacy default
seat. `--primary-reviewer-seat ID` selects the named PR primary; use
`--primary-plan-reviewer-seat ID` for issue-plan `primary-then-panel` review.
The PR, task, managed PR, plain issue PR, and issue `--plan-first` paths use
seat IDs for scheduling, response validation, artifacts, approval, and resume.
Saved plan and PR records bind seat IDs to backends and model chains. On a PR,
changing a seat's model chain, effort or backend is a recorded board change (see
[Changing the PR reviewer board mid-run](#changing-the-pr-reviewer-board-mid-run)).
In planning, changing a chain invalidates old approvals and response
checkpoints, preserves verified open seat-owned findings, and starts a fresh
review round; a backend change is refused. `discuss` continues to reject named
seats.

The PR board is chosen per invocation. A plan approved by one board can be
reviewed as a PR by another: plain `--reviewer` flags or different named seats,
backends, or models. The approved plan stays verified against the board that
approved it, including on managed-CI recovery and strict qualification. That
check validates the plan's whole seat-binding history. An approval recorded
before a later seat model or effort change does not count, even if the model
was later switched back. Malformed plan scheduling history fails closed. If the
PR command repeats the plan's original or signed-amended seat set, the PR board
is the plan's amended board, so a signed plan removal carries over. Any other
board is an operator reconfiguration. When the PR board differs from the plan's
effective board, the orchestrator posts one board-change audit record on the PR
before round 1 and continues without a signature. The record lists the old and
new seats with their backends and models, effective round 1, and the reason
`operator-reconfigured`. Reruns do not repeat it. Every PR reviewer must approve
the PR's exact head; plan approvals never count as PR approvals.

`--min-reviewers N` and `--min-distinct-providers N` (on `issue`, `pr`, and
`managed-pr`) set an optional floor for the effective board. Two seats on one
backend count as one provider. The floor is checked after history is read and
before any workdir setup, managed-CI activation, agent run, or comment post. That
covers issue start, `managed-pr` (before its branch and draft PR exist), and PR
start or handoff. It also runs before a retained managed label is removed from a
ready PR. That check uses the board of the exact approved plan bound to the PR,
including for a standalone `agent-loop pr` run. A board below the floor is refused unless a validated signed
reviewer-board amendment lowered that measure. The amended board's own counts
and recorded bindings bound that exception. An unamended plan board, a
reconfigured board, or a backend swap on an inherited seat set gets no
exception. Without these flags nothing changes.
Legacy `--reviewer agy` and `--antigravity-models` still describe one fallback
reviewer. Same-account Antigravity seats share quota state and take turns under
the host settings lock, which every agy turn on the host (any repository) holds
for its whole turn. A waiting turn logs who holds the lock (PID, run ID, seat,
role and advertised turn bound, or `unknown holder`) and waits that holder's
advertised turn bound plus a 180s margin, falling back to its own turn bound
(the larger of `--antigravity-print-timeout-seconds`, the repair timeout and the
turn timeout) plus the margin for an unknown holder, and never less than 120s.
A `semantic-dedupe` holder advertises its resolved per-call timeout
(`--semantic-followup-timeout-seconds`, 120s by default for antigravity),
because the runner enforces that timeout; every other role advertises the
role-independent bound above, and a waiter's own fallback for an unknown holder
stays that role-independent bound whatever its role.
The window restarts for each new holder, under an overall cap of three times
the largest allowance seen. An expired wait is a transient, seat-local failure:
the validated turn retries the wait once in place (without spending
`--agent-max-retries` or advancing the model chain), and if that also expires
only the waiting seat is affected, never every Antigravity seat as a backend
outage. In a parallel PR round the other seats' reviews stay withheld in the
private round spool, so rerunning once the lock is free replays them and runs
only the contended seat; a sequential round reports just that seat unavailable
and a rerun completes it.

### Changing the PR reviewer board mid-run

The PR board is chosen per invocation under every review policy, including the
default `all-reviewers` policy. Rerun `agent-loop pr N` (or the issue command)
with a different board: add a `--reviewer`, drop one, swap a named seat to
another backend, or change its `--seat-model` or `--seat-effort`. When the board
differs from the PR's current board, the orchestrator posts one
**board-change record** on the PR and continues. No signature is needed. The
record lists the previous and new boards, the added, removed and rebound
reviewers, the round the change takes effect from, and the reason
`operator-reconfigured`. A rerun with the same board posts nothing new.

- **Approvals.** Added and rebound reviewers, and any seat whose primary or
  secondary role changed, must approve the current head; their earlier
  approvals do not count. Removed reviewers' approvals stop counting.
- **Findings.** A removed reviewer's unresolved findings stay open and are
  reassigned to the primary, or to every remaining reviewer without a primary.
  They block until the remaining board gives them a disposition. Findings
  already resolved stay resolved, and findings and evidence requests the
  removed reviewer raised in the round it last published are carried forward.
- **Rounds.** The change takes effect from the round after the latest recorded
  round, so final decisions of earlier rounds are never reinterpreted. If a run
  stops right after posting the record, the next run with the same board picks
  it up without posting it again.
- **Primary changes.** Under `primary-then-panel`, a new primary, or a model or
  backend change on the primary seat, restarts the primary phase on the current
  head. Open findings owned by secondaries stay open with their owners, and the
  panel reopens at the same head after the new primary approves. This holds
  through repeated primary changes too.
- **Evidence freezes.** A board change while the PR is frozen awaiting
  human-only evidence keeps the freeze. Signed evidence posted for that head is
  answered by the new board. A request whose reviewer left the board then needs
  every remaining reviewer to resolve it.
- **The floor.** With `--min-reviewers` or `--min-distinct-providers`, the new
  board is checked before the record is posted, at every round, and at
  qualification. A board below the floor is refused before any agent runs or
  comment is posted, and the error prints a filled-in signed reviewer-board
  amendment for a removal. A signed reduction stays authorized through later
  board changes, but never authorizes a further unsigned reduction.
- **What stays fixed.** Changing `--pr-review-policy` or the broad-path rules is
  still contract drift. Board-change records are accepted only from the
  orchestrator's own GitHub account; any other comment carrying one stops the run
  and the qualification gate. Planning boards change the same way; see
  [Changing the plan reviewer board mid-run](#changing-the-plan-reviewer-board-mid-run).
- **History from older versions.** A PR whose history predates board-change
  records needs nothing. The first run under this version records the board
  identity on its round records and posts a record only for a real change. For
  plain boards, models were never recorded, so the first run adopts the
  configured models; later model changes are recorded.

**Issue-created PRs with named seats (#1365).** An issue, `--plan-first` or task
run hands off to its PR with an initial coder record that carries no seat binding
and no board root. That record documents the hand-off; it does not fix the PR
board. The first reviewer round stamps the handoff board as the PR's root on
every later record, and later board changes are board-change records as above.
The `--min-reviewers` and `--min-distinct-providers` floors apply unchanged.

Before a named board adopts PR history that has no board root yet, the PR loop
runs an authenticated entry check. It runs on every such entry, with or without
floor flags, signed amendments or board-change records, and before any comment,
label change, managed-CI write, workdir setup or agent run. The check reads the
PR, and its owning issue when there is one, through the REST API under the
authenticated GitHub account. The owning issue is the issue being run, else the
PR's contract record's primary issue, else the single issue the PR body links.
Every coder, reviewer and summary round record on the PR must be written by that
account. The latest issue-to-PR handoff record naming the PR must be the latest
one that account wrote, with the same comment, PR number, URL and contract hash.
Anything else stops with `Human decision required` and posts nothing. A plain
board, a PR whose history already carries a board root, and an empty PR history
skip the check. Task PRs have no handoff record, so only the PR side is checked.

**Recovering a PR stopped before #1375.** Older versions could stop such a PR
with `Named PR reviewer board cannot adopt an unbound historical recovery record
(coder, authoritative)`, as on PR #1364. Rerun `agent-loop pr N` (or resume the
issue) with the named seats. No metadata backfill is needed and none is offered;
historical comments are never edited. The rerun:

- passes the authenticated entry check above;
- verifies the approved plan's board on the owning issue, as for any
  plan-bound PR;
- adopts the coder record only when its head is the PR's live head. Reviewers
  then review that head without rerunning the coder. A coder record for another
  head is not the current round's coder output; the live head is reviewed as an
  unrecorded head advance.

If the rerun's board differs from the approved plan's board while the PR still
has only the coder record, the change happens at the issue-to-PR handoff. The
orchestrator posts one handoff board-change audit record (reruns do not repeat
it) and no PR board-change record, and the floors apply to the new board. Once
reviewer rounds have recorded a board root, a different board posts a PR
board-change record instead. Mixed history, where unbound and seat-bound records
appear without a board root, still fails closed.

### Changing the plan reviewer board mid-run

Plan review (`agent-loop issue N --plan-first`) chooses its board per
invocation too, under every planning policy, including the default
`all-reviewers` policy (#1377). Rerun with a different board: add a
`--reviewer`, drop one, swap a named seat to another backend, change its
`--seat-model` or `--seat-effort`, or change the primary plan reviewer. When the
board differs from the plan's current board, the orchestrator posts one **plan
board-change record** on the issue before any agent runs, and continues. No
signature is needed. A rerun with the same board posts nothing new.

- **Approved plans are never reopened.** If the current plan is already
  completely approved, a rerun with a different board, or with different
  planning flags, posts no record and runs no planner or plan reviewer. An
  implementation run then uses your board as the PR board, under the handoff
  board rule. Approval is judged from the plan's history alone. Old plain
  `all-reviewers` history without an implementation handoff for the current
  plan cannot prove completion, so it resumes as before.
- **Approvals.** Added and rebound reviewers, and a reviewer whose role
  changed, must approve the current plan revision; their earlier approvals do
  not count. Removed reviewers' approvals stop counting.
- **Findings.** A removed reviewer's unresolved findings stay open, reassigned
  to the primary or to every remaining reviewer. Settled findings stay settled.
- **Rounds.** The change takes effect from the round after the latest recorded
  plan round. That round is a reviewer-only round on the unchanged plan. A
  record posted just before a crash is picked up by the next run, which never
  posts it again.
- **Primary changes.** Under `primary-then-panel`, a new primary plan reviewer
  restarts the primary-only phase on the current plan. The old primary's
  blocking reviews do not count towards the plan no-progress window, and
  open secondary findings keep their owners until the panel reopens.
- **The floor.** With `--min-reviewers` or `--min-distinct-providers`, the plan
  board is checked before the record is posted and at every planning round. A
  board below the floor is refused before any agent runs or comment is posted.
  The error prints a filled-in signed plan amendment, and posting it
  authorizes the reduction.
- **What stays fixed.** Changing `--plan-review-policy` is still contract drift.
  Plan board-change records are accepted only from the orchestrator's own
  GitHub account. The approved plan is verified against the board that
  approved it, after any recorded changes, at the issue-to-PR handoff, in
  managed-CI recovery and at strict qualification.
- **Requirement evidence.** Plan review records now store the exact plan key
  under every planning policy, as evidence that an approval covered the
  current signed requirements. Default full-board planning does not use it to
  choose reviewers.

### Sub-items for conjunctive review findings

A PR-review `blocking_items` or `same_pr_followups` finding that bundles several
separately checkable obligations may declare them as an ordered `sub_items`
array (2 to 12 distinct statements) on the finding object:
`{"text": "...", "sub_items": ["first obligation", "second obligation"]}`. The
loop mints stable IDs `item-N.s1`..`item-N.sK`. A reviewer then dispositions
carried sub-items with an optional `sub_item_dispositions` object on the
item's `prior_item_dispositions` entry (`{"item-1.s1": "resolved",
"item-1.s2": "unresolved"}`), and the coder classifies open sub-items of its
`remaining_items` with an optional `addressed_sub_items` array. Coder entries
are advisory claims that the next reviewer verifies; only reviewer
dispositions change sub-item status. A finding without `sub_items` behaves
exactly as before, and malformed `sub_items` degrade to a plain finding with a
visible record instead of rejecting the review.
A PR finding object accepts `text`, `fix_scope`, `sub_items` and, on
`blocking_items`, `evidence_row_ids`; any other key follows the
[unknown finding key rule](#unknown-finding-keys-1328).

While any sub-item is open, keep the item-level `blocking`/`same-pr` with the
usual actionable note. When the last open sub-item is resolved, send item-level
`resolved`; a `blocking` entry that resolves every remaining sub-item is also
treated as resolved and needs no note. Another reviewer or pending owner who
keeps the item open defers that completion, and the item notes explain why.

Progress is reported as counts (`item-1: 3/4 sub-items resolved`) in reviewer
and coder prompts, the coder follow-up comment, and one orchestrator
`### Sub-item progress` comment per round that cleared or newly stalled a
finding. The report warns when no sub-item of a finding closes for
`--no-progress-rounds` rounds (default 3; the retired `--sub-item-stall-rounds`
was removed in #2162 and is an unrecognized argument), and the max-rounds message
includes a converging/stalled summary per finding. The signal is advisory: it
never changes `--max-rounds`.

### Machine obligations and resumable qualification

The review ledger distinguishes reviewer-owned findings from machine-owned
obligations. Managed exact-head CI, ordinary GitHub checks, Alembic migration
validation, merge conflicts, and human-requirement acknowledgement each have a
stable authority kind. Repeated failures for one kind update the existing
obligation, while authoritative success clears only obligations of that same
kind.
The human-requirement acknowledgement obligation is not cleared by a new head:
its stop message asks for every required reviewer to acknowledge the in-scope
signed requirements at the current head, or for valid coder
`human_requirement_dispositions`. Under `--pr-human-evidence freeze`, human-only
and evidence-only signed requirements are outside that scope and remain the
deferred exact-head evidence barrier.

After any CI failure, its exact failed head remains ineligible for
requalification. The coder must produce a strictly different repair head.
That transition is scope-less and therefore selects the broad full reviewer
board under `selective-intermediate`; reviewer approval of the correction is
advisory evidence and cannot substitute for CI success. Only the source-specific
fresh result, correlated to the required head/base and provenance, clears the
obligation. Failed, pending, skipped, absent, stale, intermediate-filtered, or
uncorrelated checks never satisfy the final gate.

Before dispatch or a watcher, the loop records a qualification checkpoint in
round metadata. It contains the obligation identity and lifecycle, failed and
candidate heads, base and review/plan/requirement/scheduler identities,
qualification attempt identity, and the independent one-shot allowances: one
failure-repair extension and one head-change re-review extension. The effective
ceiling is therefore at most `max_rounds + 2`. An in-process round reuses its
own correlated attachment for the candidate head. A fresh process never adopts
a prior generation's attempt: a `qualifying` managed checkpoint whose review
identities (approvals, plan, requirements, reviewer acquisition and ledger)
still match, and whose freshly activated contract owns no attempt and names no
other head, resumes as `qualification_ready` without redispatching reviewers and
dispatches a fresh exact-head attempt under the new generation. Absent,
malformed, stale, drifted, contradictory, or other-head checkpoints force safe
reconstruction and full review.

At the round limit, diagnostics identify the actual next action: a named
reviewer-owned blocker, a CI obligation awaiting a repair head, a reviewed
correction awaiting qualification, migration or mergeability validation, an
unknown persisted obligation, or external infrastructure recovery. The loop
does not describe a unanimous reviewer board as blocking when only CI remains.

### Exact-head human evidence mode (`--pr-human-evidence`)

`--pr-human-evidence freeze|advisory|off` (on `issue`, `task`, `pr` and the
other run commands; default `advisory`) decides how the PR loop treats
reviewers' `exact_head_evidence_requests`:

- `advisory` (default): every request is collected into one non-blocking
  **Human checks requested** list. There is no evidence freeze, no head binding
  of evidence, no signed-source classification, no evidence stall and no
  risk-matrix row conversion. When the reviewers approve, the run still does the
  final live-head and signed-input reads and `_ensure_finalization_ready`, then
  posts the list once per head (a resumed run at the same head does not repost
  it). With `--auto-merge` and a non-empty list the PR is left approved and
  **unmerged**, the run prints one notice line naming the list
  (`PR #N approved but not merged: K human check(s) requested; see the 'Human
  checks requested' comment ...`) and exits 0. Without `--auto-merge`, or with an
  empty list, the usual approval and merge paths run unchanged. Under ordinary
  recovery the hold leaves the PR a draft, and the notice says so (`PR #N
  approved but not merged and still a draft: ...`): a human who decides to merge
  must mark it ready first.
  Reviewers see the current list in their prompt, each check under a stable
  `human-check-<id>` ID with its requester (or risk-matrix row), round and head.
  They are told not to re-request a listed check. A reviewer can withdraw its
  own entry, for example one requested at an earlier head that is now stale, by
  listing the ID in the optional `withdrawn_human_checks` review field. A
  withdrawal that empties the list lets `--auto-merge` merge through the normal
  exact-head path. Converted risk-matrix rows and other reviewers' entries
  cannot be withdrawn this way. Withdrawals survive restarts, and the same
  reviewer can request the check again later.
- `off`: requests are dropped with a log line (`dropped K exact-head evidence
  request(s)`) and finalization proceeds as if there were none.
- `freeze`: the blocking exact-head evidence freeze described below, unchanged.
  Signed-source classification, the evidence-only stall and row conversion run
  only in this mode, and `--pr-convert-evidence-rows` is refused unless
  `--pr-human-evidence freeze` is set.

In `advisory` and `off`, signed human requirements stay ordinary coder-owned
requirements: reviewers are not asked for `requirement_evidence`, a stray or
malformed one is ignored rather than re-asked, and persisted classifications do
not route a signed source away from the coder. Signed-comment author
verification (`--human-reviewer-trusted-actor`) is unchanged. Screenshot
coverage requests are a separate channel: they keep their own gate and freeze in
every mode and never move to the advisory list.

The advisory list lives on the orchestrator's PR round records and on the human
checks comment, each entry keeping the complete ledger item it replaced, so it
survives restarts. The list is never truncated; the posted comment shows the first 50 checks and names how many more its round metadata holds. Under ordinary recovery the list is posted only after recovery CI passes with an authoritative check board. **Migration:** a PR whose latest evidence boundary is an
evidence freeze, resumed in `advisory` or `off`, gets a release record with
reason `advisory-mode` at the frozen head. Its native items move to the list (or
are dropped), and the run continues from that release on the carried approvals
without re-running reviewers. Signed input added after the freeze still triggers
a same-head refresh before approval. A failing check or merge conflict at the
frozen head still takes the machine-gate release, and a freeze that still holds
screenshot obligations is not released by the mode change. Resuming in `freeze`
after an advisory run restores each listed check as its original evidence
obligation (a converted row keeps its row identity and owners), except one
already cleared at the current head. Older tool versions do not recognize the
`advisory-mode` release reason.

### Exact-head human evidence freeze

This section describes `--pr-human-evidence freeze`.

Some approved-plan contracts require evidence that no agent session can
produce, such as an authenticated live-CLI run at the exact PR head. Reviewers
report it in the optional `exact_head_evidence_requests` list of the structured
`pr_review` response, separately from `blocking_items`. A request is never a
code finding and is never sent to the coder. Listing the same text as both a
request and a finding is invalid and is re-asked to the same reviewer, whose
corrected response must keep the typed request.

Reviewers link signed requirements using the optional `requirement_evidence`
entries in their structured review. A `human-only` entry names the original
signed ID and one of that reviewer's evidence requests. The requirement remains
pending at the evidence barrier; it does not require coder acknowledgement and
cannot by itself dispatch a coder. Ordinary code requirements still do.

A signed source that a later signed source from the same author replaces, such
as an older exact-head approval or a note saying it does not cover later heads,
is classified `superseded` (#2101), with `request` `""`, `answered_item_ids` `[]`
and `leftover_instructions` `""`. The orchestrator accepts the role only when a
strictly newer signed source from the same author is surfaced. A superseded
source creates no coder work, no acknowledgement obligation and no evidence
request, and prompts list its ID as inert. A reviewer that emitted no exact-head
evidence requests that turn is never offered `human-only` in a re-ask; the
message names superseded, evidence-only with its own item IDs, or code.

For a signed answer, the requester records `evidence-only` or `mixed`, with its
answered prior item IDs. Evidence-only sources create no coder acknowledgement
obligation. A mixed source keeps its original signed ID. The coder receives the verbatim
signed source plus every reviewer's `leftover_instructions`, each attributed to
its reviewer; accepting human evidence is never coder work. Reviewers agree on a
source by role, so different leftover wording is not a conflict. If reviewers
still disagree on the role after one continuation, the run stops, names each
reviewer's role, and asks for a new follow-up signed comment that separates
exact-head evidence answers from code requirements. Post a new comment rather
than editing the existing signed comment: an edit changes that source's digest
(a withdrawal plus an addition), which resume still refuses. Whether a
signed source is added, edited or withdrawn, the next resume closes the
partially published round with a closed-incomplete record and opens a fresh
review round against the live signed set, with no comment to delete (see the
partial-round notes). Classification alone cannot clear evidence. The requester
must also attest adequacy through live signed citations and exact-head binding,
before or after a freeze. Missing classification triggers one real reviewer
continuation when evidence is involved; absent or conflicting classification
cannot silently discard instructions. Neither mechanical normalization nor a
re-ask supplies these roles, links or leftover instructions.

Each request becomes a `human-exact-head-evidence` obligation owned by the
reviewer that asked for it. Its identity comes from the normalized request text
and that reviewer, so repeating the request updates one obligation. The request
is persisted on the reviewer's own round record, so it survives a restart even
when the run stops cleanly for pending checks.

Repeated native requests from the same reviewer also update one obligation when
only recognized commit references change, with or without a word such as `head`.
References are complete hexadecimal tokens of 7–40 characters that uniquely
prefix the current full head or an admitted historical PR head. Unrecognized or
ambiguous tokens and complete image/manifest digests (including 64-character
values sharing a commit prefix) remain significant. For explicit consolidation,
use an affirmative clause such as “Consolidate item-3 and item-5 into this existing
human-only obligation.” Every target must be that requester's open native
obligation. The earliest item ID and persisted identity survive; historical item
IDs and identities remain aliases. Foreign-owner, converted-row and screenshot
requests cannot be consolidated this way.

Signed acceptance may arrive **before a freeze**. For example, a human can post
“Screenshots accepted for b7d37cf2; manifest and image digests verified”, ending
with `-- Human Reviewer`. In the current round at that head, the requester can
resolve its carried native item with `evidence_requirement_ids` listing the
surfaced signed requirement ID. That disposition attests the evidence is adequate
for the reviewed head; merely mentioning a commit or voting resolved without a
citation cannot authorize early acceptance. A full head or an unambiguous
reference of at least seven characters is required (six is insufficient).

After all normal gates, the finalization gate re-reads the head and signed input.
It accepts only still-live, unchanged citations actually surfaced to the requester
this round. New or edited input triggers the existing same-round refresh. If all
requests qualify, one evidence-cleared release is published without an initial
freeze or a second human comment. Partial acceptance is persisted with the
remaining freeze; one requester cannot waive another's request. When a requester
has left the board, every current reviewer must resolve with eligible citations.
A later push invalidates acceptance: evidence for H cannot finalize H2.
Converted matrix rows and screenshot coverage retain their separate rules.

The obligation is a final barrier:

1. **Deferred.** While any reviewer finding, same-PR follow-up, CI, migration,
   merge-conflict, or acknowledgement obligation remains, the evidence stays
   deferred. Coder rounds proceed normally, heads change, and no evidence is
   requested. Clean-stop messages for pending checks name the deferred
   evidence as the remaining barrier.
2. **Frozen.** At the point the loop would otherwise finalize (after the check
   snapshot and wait, migration validation, mergeability, and managed
   exact-head qualification), the loop re-reads the live head and the signed
   human requirements. It then posts one freeze comment that names the head and
   each request, and stops at the human decision boundary with exit code 4. The
   comment's round metadata is the only persistence of the freeze. If the post
   fails, no freeze exists and a rerun tries again.
3. **Answered.** While frozen, the loop never pushes. A rerun first takes one
   check snapshot and one mergeability reading at the frozen head. A failing
   check or merge conflict releases the freeze with one release comment, and
   the repair runs as the next round. With no new signed input the rerun exits
   with the same diagnostic, invokes no agent, and posts one best-effort audit
   diagnostic without rewriting the freeze record or budgets. New signed
   input is detected by signed-requirement identity, not by timestamps. An
   edited signed comment counts as new input and a deleted one does not.

To supply or withdraw evidence, post a PR comment for exactly the frozen head
whose last line is `-- Human Reviewer`, then rerun `agent-loop pr <number>`.
The full board re-reviews the same head without advancing the round, so these
passes never consume the round budget. Only the requesting reviewer can clear
its request, by disposing it `resolved`. Other reviewers' dispositions are
notes. If the requester has left the board, every configured reviewer must
resolve it. The pass then ends with one of three records:

- **Cleared.** An `evidence-cleared` release record is posted. The loop
  re-checks the live head and signed input once more and proceeds to
  approval, qualification, or merge at the same head.
- **Kept.** A still-frozen record is posted and the run exits again.
- **New findings.** The findings release the freeze. The evidence returns to
  deferred and the coder repairs the findings.

Signed input posted after reviewers ran but before a freeze or approval
triggers a same-head refresh pass inside the current round, so no signed
comment is approved past unseen.

If someone pushes while the PR is frozen, the next run posts a notice that the
freeze was broken, returns the evidence to deferred, and reviews the new head
in full. Evidence for the old head never carries forward. Freeze and release
records carry the round budget (`allowed_rounds` and both watcher extensions)
under the same bound as qualification checkpoints. A freeze record whose only
defect is its budget stays in effect with the conservative defaults and is
re-persisted once. Any other malformed evidence record becomes a non-bypassable
`unknown` obligation.

**Converted risk-matrix rows (#1325).** A risk-matrix row whose evidence the
coder could not capture can be converted into a `human-exact-head-evidence`
obligation that rides this same lifecycle (see
[PR evidence-only stall stop](#pr-evidence-only-stall-stop) for when that
happens). Its identity is keyed by the row ID and the approved matrix identity
(`human-exact-head-evidence:row:<digest>`), separate from the text-and-reviewer
identities of reviewer requests, which are unchanged. Its owners are the
reviewers whose open evidence-only finding named the row; when none did
(operator conversion), the whole configured board owns it. Every stored owner
still on the board must resolve it at the frozen head; if no stored owner
remains on the board, every configured reviewer must, so a board change can
never strand it.

When the owners clear a converted row after new signed input, the orchestrator
mints a signed-evidence reference bound to the matrix identity, the row, the
frozen head, the newly surfaced signed-requirement IDs (the set surfaced to the
response pass minus the freeze record's set), the clearing reviewers and the
round. No reference is minted without newly surfaced signed input. The
cumulative reference set rides on every terminal record of the pass (a
re-published freeze, a release for findings, or an evidence-cleared release)
and on conversion records, so neither a partial clearance nor a clearance that
also raised a code finding loses a reference. The evidence-cleared release
comment labels each such row `verified (operator-signed at <head>)`.

A cleared converted obligation is kept in the ledger as a tombstone with the
same item ID and identity. Live-head reconciliation runs at every round start
(after the resumed ledger is assigned) and again inside the finalization gate.
A tombstone is satisfied only by an admitted reference for the live head, or by
tool-captured evidence bound to the live head that verifies the row (the
obligation is then tombstoned as superseded by tool evidence). Any other
tombstone, or a freeze at another head, reopens in place as deferred, so the
answer for one head never satisfies another. After full review of an external
push that breaks a converted-row freeze, the coder gets one bounded opportunity
to capture the approved rows through the normal captured-test evidence pipeline.
This can accompany real code fixes and requires no invented finding or conversion
reversal. A causally bound completed coder publication consumes the opportunity,
even with failed, missing or subset evidence, an unchanged head, or a coder push.
The bound is reconstructed from admitted conversion audits, the source freeze,
and ordered coder dispatch/result records, including their carried ledger.
A coder push alone cannot create another opportunity. An independently broken
later terminal freeze starts a new boundary. Interrupted unpublished turns use
normal recovery; execution before publication is not guaranteed exactly once.
Missing legacy bindings, ambiguous head advances or unavailable authority history
grant no retry or evidence authority. Optional recovery capture is skipped when
no coder follow-up fits the restored effective round ceiling, including existing
authorized watcher allowances. It consumes no opportunity in that case; a clean
reviewed head reaches the normal exact-head evidence freeze and human-decision
stop. Ordinary code blockers still stop at the round limit. Unverified rows
retain their IDs, owners and conversion fallback, reaching a clean final freeze
after normal review and machine gates; a same-head rerun stays frozen. Native
human-only evidence never starts a coder capture turn. A converted obligation
missing from the ledger but recorded in an admitted conversion audit is
restored with its audit item ID and owners; conversion state that no admitted
audit backs (for example a ledger adopted from a record whose audit was
rejected) is dropped, so the row is treated as unconverted. That drop happens
only when the authority history was fully read: when an identity read fails
or leaves a record uncovered, every converted obligation already in the ledger
is kept, and conversions this process posted are always trusted, so an
unavailable reread can never remove an established evidence barrier. A reviewer-board
change never reassigns a converted obligation's stored owners; the clearance
rule above already falls back to the whole current board.

Gemini CLI consumer access (free / Google AI Pro / Ultra) is retiring on June 18, 2026; personal-account `gemini` users should migrate to the Antigravity CLI (`agy`) with `--coder antigravity` / `--reviewer antigravity` (pick a single model via `--antigravity-model`, or an ordered fallback chain via `--antigravity-models`; default chain `gemini-4-hydrogen-high` → `claude-opus-5-5-medium`, stable agy model ids resolved to agy's current display labels; see [Quota groups and fallback](#quota-groups-and-fallback)). Enterprise / API-key Gemini CLI paths may remain available for organizations that still have access, so the `gemini` backend is retained for those users. Direct Gemini CLI support is best-effort: maintainers without enterprise Gemini CLI access need reporter-provided `.agent-loop-logs/*gemini.log` output, response-file contents, CLI version, and any sharable account/access context to debug live `gemini` failures. Antigravity turns are single-shot (no cross-round session resume) and report estimated usage.


### Quota groups and fallback

The default Antigravity chain is `gemini-4-hydrogen-high` → `claude-opus-5-5-medium` (agy's stable model ids; see **Model ids and names** below). The Gemini entry uses the Gemini quota; the Claude entry is served on a separate one, so it is reached only when Gemini cannot serve.

- **Model ids and names.** Each `--antigravity-models` / `--antigravity-model` entry may be an agy model id (for example `gemini-4-hydrogen-high`), an exact display label (`Gemini Hydrogen (High)`), or a label that differs only in case or whitespace from exactly one catalog row. Before invoking agy, agent-loop resolves the entry against `agy models` and passes the label agy currently prints, because agy accepts only an exact label and renames labels without notice while ids stay fixed. A successful `agy models` query is cached for the logical run (shared by reviewer threads and later rounds), and a failed one is retried once, so a run makes at most two queries per agy command. Each query runs under a private agy `HOME`, so it never rewrites your `settings.json`. agent-loop logs `Antigravity model "<entry>" resolved to "<label>" via agy models` once per entry when the label differs. Version or tier changes are never guessed: `Gemini 4 Hydrogen (High)` does not resolve to `Gemini Hydrogen (High)`, and High never resolves to XHigh; a form that matches several rows is treated as unknown. The configured entry stays the model identity everywhere: quota groups, `--antigravity-quota-group` overrides, invalid-model memory, `model_used`, usage records and signatures. If `agy models` fails (nonzero exit, timeout, no parseable rows), agent-loop logs `Antigravity model catalog unavailable (<reason>); passing configured model names to agy unchanged; will retry the query once` and passes the configured names through. The retry runs the next time a model must be resolved: on a later attempt or turn, or as soon as agy rejects a name that was sent unresolved (see **Invalid model**). Reviewer threads waiting on the same failing query share that failure and leave the retry available. If the retry fails too, the same line ends with `for the rest of this run` and no further query is made.
- **Unknown model.** An entry that `agy models` does not offer is skipped before agy is dispatched, with no retry and no quota jump, logging `Antigravity model "<entry>" is not offered by agy models; closest current models: <id> = <label>, ...; skipping it for the rest of this run`. It then follows the **Invalid model** rules below: the turn moves forward, later turns skip it, and the fallback, chain-exhausted, all-invalid (`unsupported_model`) and `Antigravity unavailable on all models` messages list the closest current ids and labels. Callers that run one model directly (semantic dedupe, triage, implementation-model overrides) also resolve ids; for an unknown entry they pass it to agy unchanged and log the same candidate line once per run.
- **Groups.** Each chain entry belongs to a quota group derived from its name: names starting with `Gemini` form the `gemini` group, names starting with `Claude` the `claude` group, and any other name is its own group. `--antigravity-quota-group MODEL=GROUP` (repeatable) overrides the derivation; `MODEL` must be in the configured chain. Groups are a **skipping heuristic, not a guarantee of independent quota**: agy can fail every model for an account-wide limit.
- **Exhaustion is read from the provider's own error frame only** (the `Error:` line plus its indented continuation lines, a JSON error object, or agy's `AGY_ERROR:` line), taken from the raw output, never from transcript text. Capacity-only wording (`high traffic`, `capacity exhausted`), short resets (300 s or less), bare `429` and auth/billing failures are never exhaustion.
- **Credits exception.** agy's `credits balance is too low` error is billing wording, but the balance belongs to a model family, not the account. It counts as quota exhaustion (the group cools down and the chain falls back, logging `Antigravity model "<failed>" out of credits; falling back to "<next>"`) only when the credits wording sits in a terminal provider frame that shows `429` with `RESOURCE_EXHAUSTED` or an `AGY_ERROR` JSON `"retryable": true`, or in the provider error line immediately before that frame. Credits wording elsewhere in the transcript never qualifies. Auth words (`unauthorized`, `forbidden`, `invalid api key`, `authentication`), a numeric 401/403 in a terminal provider frame, and dirty-checkout failures take precedence: they are non-retryable with no retry or fallback, even when the same output also has timeout or `429` wording, unless a typed runner retry decision (a target executable mid self-update, capture diagnostics or replacement stability) applies. Codex and Claude billing classification is unchanged. When every group is exhausted, the stop is the transient `Antigravity unavailable on all models` error, not a billing failure.
- **Silent quota failure.** agy sometimes ends a quota-exhausted turn with no output at all: no response file, and stdout empty or holding only its own `run ended with no output and no recorded error` warning. For such an attempt agent-loop reads agy's own CLI log, `~/.gemini/antigravity-cli/log/cli-<YYYYMMDD_HHMMSS>.log`. It uses only a log this attempt created: the log directory is listed under the shared agy settings lock just before agy starts, and only a name absent from that list qualifies. The candidate must also have a name stamp within 2s before to 10s after the spawn, be a regular file (not a symlink), and have an mtime from 1s before the spawn to 2s after exit. The candidates are also listed under that lock, after agy exits and before the lock is released, so a log written by another agent-loop agy turn can never be a candidate; agy runs started by hand outside agent-loop do not take the lock and are guarded only by the exactly-one-candidate rule. Exactly one such log must exist; none or several means no lookup result, and an older log is never used. When that log has an error-severity `agent executor error` / `generating and executing` line with `RESOURCE_EXHAUSTED` and `429`, the attempt counts as quota exhaustion for the attempted model's group, with no re-ask, and logs `Antigravity printed no output; agy log <file> shows RESOURCE_EXHAUSTED (code 429); treating as quota exhaustion`. The group cooldown, fallback and `Antigravity unavailable on all models` stop then apply as for a printed quota error. agy's start-up auth and credits-refresh log lines are never classified. A missing, unreadable, ambiguous or older log, or one without that line, keeps the ordinary format-failure path. A located log's path is recorded as `agy_log_path` in the usage record, and every log located during the turn is named as `agy log: <path>` in whichever terminal error ends it: the ordinary failure, the `Antigravity unavailable on all models` stop, or a parsed quota-reset stop.
- **On exhaustion** the whole group is skipped: there are no same-model retries, no sleeps and no sibling walk. The turn jumps once to the first entry of another group. A second verified exhaustion in the same turn is treated as a shared limit and stops the turn; further groups are not tried.
- **Run-scoped memory.** An exhausted group is remembered for the logical run (shared by nested loops and reviewer threads, dropped when the run ends) until its parsed reset, or, with no parsed reset, for `--antigravity-quota-cooldown-seconds` (default 600, max 3600). Later turns skip a cooling group and re-probe it afterwards; each transition is logged once. Nothing is latched for the rest of the run. Memory is not persisted across processes, so a rerun rediscovers exhaustion once.
- **Early stop.** When every group in the chain is cooling down, the turn stops without invoking agy: `Antigravity unavailable on all models`, naming the last frame, the models tried and when groups become eligible again. `QuotaResetExceededError` is raised only when every group has a parsed long reset; unverified text never stops an Antigravity turn. With `--wait-for-quota-reset`, that verified stop (including the shared-limit stop) waits for the earliest group reset instead when every reset is within DURATION (see [Waiting for a quota reset](#waiting-for-a-quota-reset)). Transient capacity failures (`high traffic`) still retry the same model, then fall back. Each capacity failure logs its attempt duration.
- **Invalid model.** When agy exits nonzero with `invalid model selection` in its own terminal error frame (or as its only output line), with no answer and no refused tool action, the model is one agy no longer offers. Transcript or tool text quoting the phrase never counts, and a printed quota, capacity or auth frame keeps its own path. agent-loop logs `` Antigravity model "<m>" rejected by agy (invalid model selection); skipping it for the rest of this run; check `agy models` `` once per model and moves the turn forward to the next eligible later chain entry, using no retry and no quota jump. If the entry was sent unresolved because `agy models` had failed, agent-loop first uses the one catalog retry: when the entry now resolves to a different name, it logs `<entry> was sent to agy unresolved; retrying it as "<label>"` and sends the same entry again, marking nothing invalid and using no retry or quota jump. An entry the turn already left is not redispatched in that turn. Later turns in the same run skip the model before invoking agy; the set is keyed by model, not quota group, and is not persisted across processes. Quota groups that contain only rejected models are ignored when computing resets, waits and re-eligibility. If the remaining entries are all cooling down, the quota wait or `Antigravity unavailable on all models` stop applies, and its message lists the rejected models. If no later entry remains but an earlier one is still valid, the turn ends with the ordinary transient failure. When agy has rejected every chain model, the turn stops with a non-retryable `unsupported_model` error naming them and telling you to check `agy models`. agy rejecting a label that `agy models` just offered (a rename race) takes this same path. Model prose that quotes the phrase in a successful or answered turn is never classified.
- **Re-asks.** A rejected response is re-asked on the model that produced it; same-agent re-asks never advance the chain and neither read nor mark quota memory (#2066).
- **Format fallback.** A model that still answers in chat prose instead of the required structured response after its two same-agent re-asks, with no recoverable review payload, also moves the turn along the chain. After two such failures on one model, or one failure when no retries remain, the turn moves to the next eligible model without using a retry and logs `<agent>: <model> produced no recoverable structured payload N times; falling back to <next>`. The seat is marked agent-unavailable only when the last model in the chain fails too. Auth, billing and other provider-definitive failures never trigger this fallback.
- **Independence trade-off.** With the default board (Codex, Claude Code on `claude-opus-5-5`, Antigravity), an Opus fallback means two reviewers run the same model in different harnesses and may share blind spots. The round reconciliation summary and log then state, for example, `note: Claude and Antigravity both reviewed with claude-opus-5-5` (only for reviews made in that round). To keep models distinct, pass your own chain, for example `--antigravity-models gemini-4-hydrogen-high gemini-4-neon-high "Claude Sonnet 5.5 (Medium)"` (ids and labels may be mixed). Refusing same-model panels is an operator policy choice and is not enforced.

### Structured output

When the installed `agy` advertises `--output-format`, structured turns ask agy for its JSON envelope with `--output-format json`. These are PR and plan reviews, plan state and revisions, coder follow-ups, issue implementations and task results. No request schema is sent: agy's `--json-schema` channel keeps only the properties the schema declares in `structured_output`, which stripped every review field (#2049), so `structured_output` is never used as the answer. agent-loop takes the answer in this order: a non-empty response file; otherwise exactly one JSON object of the expected kind (or `agent_unavailable`), bare or in a single ```json fence, in the envelope's `response` text; otherwise the stdout marker in that text. A recovered object gets its footer marker (carrying the object's own state) and signature appended in code, so a model that writes its payload only in chat still yields a usable response; an object without a state is never given one and falls back to the marker text. Candidates are counted over the whole `response`, before the stdout marker is considered. Two or more top-level objects (including one before and one after the marker), a single object of another kind or without a kind, or a state footer outside the object that contradicts it is a format failure: no object is picked, and the failure is classified only from a tool-authored diagnostic, so it counts toward the format fallback to the next chain model. agent-loop's own validators stay authoritative. A reviewer payload carrying only `schema_version`, `kind` and `state` is never accepted as a review. A non-`SUCCESS` envelope is treated as an operational failure reported by agy, and no payload is recovered from its prose. Its decoded error is classified as the final provider line, so model narration cannot hide it. Auth and billing errors stop without retry or fallback, and quota or capacity errors take the quota path. A fallback response that then fails validation is never counted as a format failure. A turn that must carry content outside the JSON keeps the response-file channel. Such turns include those with signed human requirements to acknowledge, a required direct-discussion acknowledgement, or a reviewer's resolved-requirements marker. Classification and discuss turns also keep it.

If agy or the provider still rejects agent-loop's structured request (an `INVALID_ARGUMENT` that names a request schema, reported in a non-`SUCCESS` envelope, in stdout outside the envelope, or in the silent attempt's own agy CLI log), agent-loop logs a warning and replays that turn once without the JSON flags. The replay uses the same prompt and model, consumes no retry, is not a format failure; a failed replay is classified normally. The next turn tries structured output again. Model prose that quotes such an error never triggers the replay. Use `--antigravity-structured-output off` to disable the channel persistently.

The capability is probed once per agy command with `agy --help`. A probe that fails, an older agy, or `--antigravity-arg` values that already set `--output-format` or `--json-schema` keep the legacy channel. `--antigravity-structured-output off` (default `auto`) disables the JSON envelope explicitly. When a prompt is too large for argv, the short `--print` directive names the response file (or asks for exactly one JSON object as the final answer) and tells the model not to answer in chat.

Every `agy --print` call passes `--print-timeout` from
`--antigravity-print-timeout-seconds` (default `600`, i.e. ten minutes), which
overrides `agy`'s own five-minute print-mode default so long turns are not
cut short. Override it per run, e.g. `--antigravity-print-timeout-seconds
1800`.

### Restricted reviewer turns

Antigravity reviewer turns run on a stock `agy` under a restricted per-turn
policy (#2220). The reviewer gets `toolPermission: request-review`, the
Default agent mode (`agentMode: ""`; headless agy otherwise runs Auto mode),
`allowNonWorkspaceAccess: false`, a shell allow list of `ls`, `cat`, `head`
and `agent-loop-review-git`, and `write_file`/`edit_file` deny rules for every
root a reviewer could reach: `/`, `/tmp`, the temp directory, `HOME`, the
checkout (configured and resolved), its git common directory, the response
root and the wrapper's launcher directory. Strict mode is not used for
reviewers because it refuses native file reads. Coder turns get no policy and
keep `--dangerously-skip-permissions`; `semantic-dedupe` keeps the strict
empty-allowlist policy.

- **Per-run settings.** When `agy --help` advertises `--settings` (probed once,
  sharing the structured-output help cache), the policy is passed as one inline
  `--settings` JSON object, so a reviewer takes neither the host-wide settings
  lock nor a `settings.json` rewrite. `semantic-dedupe` passes its strict
  policy the same way on such an agy (falling back to the locked rewrite only
  when an operator `--settings` value cannot be merged), so agent-loop never
  writes the shared file there. A per-run turn also runs agy with a private
  `HOME`: a fresh 0700 directory holding byte copies (never links) of the
  operator's `antigravity-oauth-token`, `installation_id` and `settings.json`,
  with agy's self-update disabled. agy rewrites its settings file at start-up
  when it holds a value agy drops (the 1.5.20 probe saw `agentMode: "auto"`
  removed), but only the copy is touched, so the operator's
  `~/.gemini/antigravity-cli/settings.json` stays byte- and mtime-identical.
  The turn's agy log, which the silent-quota lookup reads, is kept beside the
  agent log as `<agent log>.agy.log`, and the private directory is removed
  after the turn. agy never writes the operator's settings file. If it cannot
  be created the turn fails before launch with
  `antigravity_reviewer_setup_failed`.
  - **Stale private homes (#2222).** Each private `HOME`
    (`$TMPDIR/coding-review-agent-loop/agy-home/turn-*`) holds an exclusive
    `flock` on its `.owner.lock` for as long as its owner needs it; the
    kernel drops the lock when the process dies, even on SIGKILL or a host
    crash. The lock file is locked under a temporary name and only then
    renamed into place, so a published lock is always held while its owner
    lives, and credentials are copied only after that. Before each new
    private home is created, a best-effort sweep removes `turn-*` homes
    whose lock is free (dead owner) and homes with no lock file that are
    older than a 24-hour grace period (the older layout, or an interrupted
    creation). It leaves live, symlinked, non-directory and foreign-owned
    entries alone, and a sweep error never fails the turn. When the attempt
    log cannot be copied and the home is kept for this turn's log lookup,
    its `antigravity-oauth-token` and `installation_id` copies are deleted
    at once; the home stays locked (one open descriptor) until the process
    exits, and a later sweep removes it.

  An
  operator `--antigravity-arg=--settings` must be a
  single inline JSON object: it is merged underneath the policy, with
  `toolPermission`, `agentMode`, `allowNonWorkspaceAccess` and `permissions`
  replaced whole (logged). A file path, non-JSON, non-object or repeated value,
  or any operator `--settings` on an agy without the flag, refuses the turn
  before launch. Operator `--mode` and `--dangerously-skip-permissions` are
  removed from reviewer argv.
- **Fallback.** On an agy without `--settings`, the reviewer or
  `semantic-dedupe` policy is merged into the shared `settings.json` under the
  exclusive settings lock and the original is restored (or the file removed
  when it did not exist) in a `finally` path.
- **Setup failure.** When the read-only git wrapper or the private agy
  `HOME` cannot be set up, the turn fails before agy starts with the
  non-retried category `antigravity_reviewer_setup_failed`; no policy without
  the wrapper is built and agy never falls back to the operator's state.
- **Git reads.** Reviewers read diffs through `agent-loop-review-git`, a
  content-addressed launcher outside the checkout that runs the tool's own
  module with `python -I`. It accepts only `diff`, `show`, `log` and `status`
  with a fixed option set (no `--output`, external diff, textconv, signature
  or `-c`/`--git-dir`/`-C` forms) and runs git through the confined local git
  runner with `--no-optional-locks`. Anything else exits 2 with the allowed
  forms. The reviewer prompt names `agent-loop-review-git diff
  origin/<base>...HEAD`, the native file read tool, `ls`, `cat` and `head`.
- **Answer channel.** A reviewer has no response file (every write is
  denied); it answers on stdout after the response marker, or in the
  structured envelope.
- **Denied actions.** When agy refuses a tool (envelope `denied_actions`, or
  its headless "auto-denied" text) and the turn produced no answer, the turn
  fails with category `antigravity_tool_denied`. Unlike an empty response it is
  a format failure: it retries the same model, then moves along the chain
  through the [format fallback](#quota-groups-and-fallback), with no re-ask
  and no repair. Timeout, quota, capacity, auth and runner retry signals
  (including capture diagnostics, at any exit status) take precedence. agy's
  denial text is not an answer, so a denial-only attempt still reads its own
  agy log, and an executor `429` there takes the quota path.
- **Turn registry and log attribution.** Every agy turn registers in a
  host-wide `settings.json.turns.d/` directory before spawn and leaves it
  after exit. The silent-quota log lookup claims a log only for a turn that
  was alone at registration and saw no other turn by exit; an overlapping turn
  is logged as `unattributable: overlapping agy turn` and keeps the ordinary
  path. A failed registration (`antigravity_turn_registry_unavailable`)
  prevents launch and is retried once in place.
- **Probe.** `scripts/agy_reviewer_policy_probe.py` runs the reviewer and
  `semantic-dedupe` policies against the installed agy with the same private
  `HOME` arrangement, made from three stand-in operator directories (clean,
  with a permissive settings file, and operator-shaped), and records reads
  that must succeed and writes, deletes, helpers and chained shell forms that
  must be refused, in `tests/fixtures/agy_policy_probe/probe.json`. Each case
  names its exact operation (tool and command line or target path). A refused
  case passes only when that very call was refused by agy itself: a
  permission-check error or the wrapper's refusal as the call's own tool
  result, or the call left unanswered with a matching `denied_actions` entry,
  after a clean start (exit 0, `SUCCESS` envelope, a transcript). A different
  call, an orphan refusal or a call that ran is `inconclusive` or `failed`;
  a case needing a native tool agy lacks (native search on 1.5.20) is
  `unavailable`, not a refusal. Any change to the stand-in operator
  `settings.json` fails the case. A failed or inconclusive case makes the
  probe exit nonzero. Rerun it after an agy upgrade.

## Architecture

The canonical [architecture overview](../ARCHITECTURE.md) describes component
ownership, lifecycle and CI flows, GitHub/local persistence, and trust boundaries. This guide remains the detailed reference for
commands, protocol schemas, and recovery contracts.

The tool shells out to authenticated agent and GitHub CLIs. Durable round,
plan, handoff, and CI metadata is recorded on GitHub; response files, subprocess
logs, salvage, and advisory memory are local. The orchestrator validates agent
responses, re-asks a rejected response to the same agent, and revalidates live state before
qualification or merge. See [state and recovery](architecture/round-state-and-resume.md).

### Architecture context

The default architecture context discovers `ARCHITECTURE.md`, or the path
specified by `--architecture-path`. Lookup is literal and repository-local:
the implementation reads a regular blob from committed Git objects, enforces
size and UTF-8/binary limits, and never follows worktree symlinks or remote
document links. `--no-architecture-context` keeps legacy prompt behavior.
Per-snapshot and aggregate caps bound the overview; omissions and truncations
are labeled and do not claim complete coverage. PR reviews receive separate
immutable base and candidate snapshots; candidate edits are proposals and
cannot replace an unavailable or deleted baseline. Architecture text is
advisory and untrusted, not a permission channel or correctness waiver.
Use `--architecture-read-size`, `--architecture-snapshot-max-chars`, and
`--architecture-aggregate-max-chars` to tune bounded reads and rendering.
`--managed-context-max-chars` applies the active architecture prompt budget;
an explicitly restrictive value fails before invocation if protected context
cannot fit. The default expands as needed for the bounded architecture block.

#### Architecture set, layout and size budget

`--architecture-path` names the root of the **architecture set**: the root
document plus every repository-relative Markdown file under a detail directory
(`--architecture-detail-dir`, default `docs/architecture/`) that the root links
to, minus excluded history (`--architecture-exclude`). Inline links count, as
do full, collapsed and shortcut reference links; a reference definition counts
only when a reference outside code uses its label. Links inside code, external
URLs, non-`.md` targets, targets outside every detail directory, targets inside
an exclusion, and escapes above the repository root are ignored. Links are
followed one level only, so links inside detail docs and unlinked files under a
detail directory are never members; agents may still open them, and excluded
history, on demand from the checkout. Every member is
read from the same immutable revision as the root, in bounded batches.
Links are read with a CommonMark parser (`markdown-it-py`, a runtime
dependency), so membership follows rendered Markdown: fenced and indented
code, code spans, raw HTML blocks and comments, images (including links inside
an image description), escaped brackets and reference links whose label is
undefined never count, while escapes and
character references in destinations are decoded. If the parser cannot be
imported, the root is treated as unscanned: membership is unknown, validation
is skipped and the PR set change is `unavailable`. The member first-heading
index and the oversized root's section index use the parser's headings too
(ATX, indented ATX and Setext), so example headings inside code or HTML are
never listed.

Recommended layout:

- **Root (`ARCHITECTURE.md`)**: a short overview injected whole, at most about
  10k characters: what the system is; a component map with one row per
  component (role, main source paths, detail doc); system-wide invariants; the
  main flows in a few lines each; and an index of the detail docs. No issue
  history.
- **Detail docs (`docs/architecture/*.md`)**: one per component or group of
  related decisions, about 10–30k characters each. Each opens with a short
  summary and the source paths it covers, and ends with a "Decisions" section
  that holds only a link to its decision log.
- **Decision logs (`docs/architecture/decisions/<same-name>.md`)**: one per
  detail doc, recording what was chosen, why, and which issue. Each entry is
  `- **Title.** What was chosen; why; rejected alternatives. (#N, YYYY-MM-DD)`
  and restates no current values (counts, timeouts, flag lists); it points to
  the body section instead. Entries are append-only, migrated ones included: a
  replaced entry gets `Superseded by #M: <clause>.` appended and is never
  rewritten or deleted. Record decisions in the log, keep the detail doc's body
  current, and read the log before changing a component's behaviour so a
  rejected alternative is not proposed again. The logs are not architecture-set
  members: the root names `docs/architecture/decisions/` only as inline code and
  never links into it, so the logs are never injected into prompts. The
  default `*/decisions/` exclusion keeps them out even if a link is added.

This layout is the recommended default, not a requirement. Its layers are a
short root index, detail docs that are set members, deeper docs linked on
demand, and a decision log or ADRs kept out of the set. The root follows
matklad's `ARCHITECTURE.md` (a short map of the codebase); history follows the
ADR practice of recording decisions apart from the current design; and the
summarized detail-doc index is the same idea as an `AGENTS.md` or `llms.txt`
index, where each entry carries a one-line description so an agent can choose
what to open.

Pointing the tool at an existing convention:

| Flag | Effect |
| --- | --- |
| `--architecture-path PATH` | Root document (default `ARCHITECTURE.md`). |
| `--architecture-detail-dir DIR` | Repeatable. Directories whose root-linked `.md` files are members. Giving it replaces the default `docs/architecture/`; repeat that value to keep it. |
| `--architecture-exclude DIR` | Repeatable. History directory that is never a member, even when linked. A leading `*/` matches it at any depth. Adds to the defaults `*/decisions/`, `doc/adr/` and `docs/adr/`. |
| `--no-default-architecture-excludes` | Drop the default exclusions; only `--architecture-exclude` values apply. |

Values must be normalized repository-relative POSIX directories (one optional
trailing `/`); absolute paths, `.`/`..` components, URI schemes, backslashes,
control characters and glob syntax other than the exclusion's leading `*/` are
rejected with an error naming the flag. At most 16 detail directories and 32
exclusions are accepted. An exclusion always wins over a detail directory, and
a detail directory that an exclusion covers entirely is rejected before any
agent runs, rather than silently producing an empty set. For example, a
repository with component docs in `docs/design/` and adr-tools records in
`doc/adr/` runs with `--architecture-detail-dir docs/design`; its root may link
ADRs freely because `doc/adr/` is excluded by default.

An explicit directory list was chosen over "any repository-relative `.md`
linked from the root": the default set, and so its identity, stays exactly as
before, and a stray root link to a README or changelog never becomes a member
that invalidates approvals. Membership stays one level deep; a deeper walk
would change the identity and is not supported. The policy itself is not part
of the architecture identity, only the resulting member paths and blobs are, so
a repository using the default layout keeps the same identity. A repository
whose root already links into an excluded directory loses those members once,
which changes its identity once.

Size budget: `--architecture-read-size` (default 64 KiB) applies to the root
and to each member. When the set has detail docs, the prompt carries the root
overview followed by a detail-doc index: path, first heading and the first
sentence of the doc's first paragraph after that heading (link targets, images
and raw HTML removed), bounded to 200 characters. Summaries are dropped first,
before any entry, section index or overview text is lost; then the overview
truncates before the index, and the index collapses to a member count under a
tight budget. Summaries are never part of any identity. A root larger than the read size is still injected as identity,
size and a bounded heading index (never prose), with a diagnostic that the
document is too large to inject and should be split into a short root overview
plus detail docs under the first configured detail directory (by default
`docs/architecture/*`). The root is scanned for headings and
links up to a 2 MiB ceiling; above it, or when the root is not valid UTF-8
text, the prompt says set membership is unknown. A repository with only a root
document under the read size gets exactly the same prompts and round-metadata
identity as before.

Coders' `architecture_impact.canonical_document_path` must be null or a member
of the set. The value is normalized as a repository-relative path (surrounding
whitespace and `./` or `.` segments are accepted) only for the membership
decision; the reported string is kept unchanged. A detail doc the coder created
and linked from the root in the same turn is accepted. An out-of-set path gets
one bounded re-ask naming the members, within the existing retry budget, and
fails closed when retries are exhausted. Validation is skipped when no root
exists or its membership is unknown. Update the detail doc that owns the changed
component, and update the root only when the component map, invariants or main
flows change.

PR comparison covers the whole set: a PR that changes only a detail doc reports
`Architecture set change: modified` and names the changed members, while the
injected text stays limited to the base and candidate root documents. A
member lookup that failed or a root that could not be scanned reports the set
change as `unavailable`, never `unchanged`. Member blob identities are part of
the PR architecture identity, so a detail-doc edit invalidates prior approvals
exactly once.

#### Degraded architecture-impact assessments

Fresh coder and reviewer turns must return an `architecture_impact` whose
`status` is `changed` or `unchanged`. A response that uses a near-miss spelling
is not discarded:

- `modified` is read as `changed` only when the payload corroborates a change.
  The payload must list non-empty affected components, dependencies,
  `execution_data_flows`, persistence, public contracts and security
  boundaries, and name a canonical-document action, path and rationale.
- Any other spelling, such as `updated`, `none` or `same`, and an uncorroborated
  `modified`, is treated as undetermined. It never counts as `unchanged`.

When a response is accepted, the posted text is rewritten into its canonical
form. The status becomes `changed`, or an undetermined optional review
assessment is dropped. The text therefore always parses strictly afterwards.
Stored plans, checkpoints and earlier posted rounds are still decoded exactly
as before.

An omitted or undetermined required assessment leaves the contract
unsatisfied. The turn is refused with a message naming `architecture_impact`
and its accepted values and re-asked to the same agent (at most twice), whose
prompt repeats that message, including when it arrives as a response-file
artifact or from completion recovery. When the re-asks run out, the refused
response is kept for the operator. No other model ever adds an assessment the
agent did not supply. Each degradation is listed under **Parse degradations** in the
round summary. A decomposition reports its degradations in a separate
parent-issue comment, whether it was accepted or refused. Its topology
checkpoint is unchanged. A semantic plan patch that replaces
`architecture_impact` with any near-miss spelling is rejected with a message
telling the planner to use `changed` or `unchanged`.

## Agent Backends

Currently supported local agent CLIs:

- Claude Code via `claude`
- OpenAI Codex CLI via `codex`
- Gemini CLI via `gemini` (best-effort support for users whose organization or API-key setup still has access)
- Antigravity CLI via `agy` (first-class backend; also the Gemini CLI migration path)

### Startup replacement evidence and replay

The Gemini and Antigravity backends classify executable replacement only from
attempt-local evidence. The launcher identity must change between the pre-spawn
and post-exit observations, the exit must be an integer, capture must not report
an interruption, timeout, or PTY read failure, and no non-empty public response
file, public-response marker, structured payload, or ordinary narration may be
present. Gemini's residual output is limited to empty output and recognized
startup, Node-loader, or updater diagnostics. Antigravity additionally permits
recognized `agy` version/model startup chrome; unknown lines are treated as
progress and suppress replay. A valid response-file artifact is accepted before
this gate, even for a failed or timed-out command; a malformed artifact follows
normal validation and the same-agent re-ask.

Gemini takes a read-only `HEAD` and exact `git status --porcelain` snapshot
immediately before `run_with_log`, then lazily takes the after snapshot only for
an otherwise eligible candidate. Antigravity takes the before snapshot after
acquiring both the settings lock and the exclusive `GEMINI.md` lock, before
tool-owned injection. The settings-lock holder publishes a best-effort holder
record beside the lock (`settings.json.lock.holder`) right after acquiring it
and removes it, only if the record still carries its own token, after settings
restoration and before unlocking. It invokes the backend, removes the injected prefix in a
`finally` path, parses the candidate, and takes the after snapshot before
releasing either lock. Reviewer and coder paths therefore cannot observe a peer's
injected prompt as worktree activity. Isolated `role=semantic-dedupe`
invocations skip Git probes, replacement metadata, and replay eligibility (the
former `repair` role was removed with the repair pass, #2162). The
snapshots are read-only evidence gates and cannot guarantee that a backend had no
other external side effects.

When the gate succeeds, Gemini and Antigravity wait for one bounded executable
stability window and may make one fresh full-timeout replay using the
`executable-replacement-attempt2` log suffix. Gemini allows
`agent_max_retries + 2` total slots; Antigravity allows
`len(antigravity_models) + agent_max_retries + 1`. The dedicated replay is outside
ordinary retry accounting. Antigravity replays the same singleton model without
advancing `retries_remaining`, `model_index`, or `attempts`; only a later ordinary
failure may retry or fall back. A failed stability wait keeps ordinary retry and
fallback eligibility, while changed or unavailable snapshots retain diagnostic
refusal metadata without triggering stability waiting.

### Agent CLI auto-updates during long runs

Claude Code, Codex, and `agy` can update themselves while a run is in progress.
The update replaces the installed binary non-atomically, so for a moment an exec
of the command can fail with `ENOENT` (not found), `ETXTBSY` (text file busy),
or `ENOEXEC` (exec format error). If the failing command was resolved by this
run's startup preflight, that failure is treated as transient on both the
contained and the uncontained launch paths, for bare and absolute commands. The
answer does not depend on whether the command resolves again by the time the
decision is made. The uncontained spawn retries within its fixed spawn-attempt
budget. A contained launch is reported as a `transient` failure, waits up to six
seconds for the executable to stabilize, and then relaunches within the ordinary
`agent_max_retries` budget. Once those budgets are exhausted, the failure keeps
the `transient` category. A command that preflight never resolved, such as a
misconfigured `--<agent>-cmd`, still fails at once with the existing
missing-command message. Other exec errors, such as `EACCES`, are not retried.

Unattended runs, such as long overnight staged drives, should disable the CLIs'
auto-updaters so they do not spend that retry budget. Set
`DISABLE_AUTOUPDATER=1` for Claude Code and `AGY_CLI_DISABLE_AUTO_UPDATE=true`
for `agy` in the environment that launches `agent-loop`.

## Prerequisites

- `gh` is installed and authenticated for the target GitHub repository.
  Where GitHub GraphQL is refused (for example Claude Code cloud sessions), install the `agent-loop-gh` shim as `gh` ahead of the real one and grant the agents write access to the response directory; see [Running where GitHub GraphQL is refused](../README.md#running-where-github-graphql-is-refused).
- `claude` is installed and authenticated if either side uses Claude.
- `codex` is installed and authenticated if either side uses Codex.
- `gemini` is installed and authenticated if either side uses Gemini. For individual Google accounts after the consumer cutoff, prefer `agy`; direct Gemini CLI support is best-effort for enterprise/API-key users who can provide logs when issues are not locally reproducible.
- Use separate clones or worktrees for each active agent to avoid local file conflicts. If you omit `--claude-dir`, `--codex-dir`, or `--gemini-dir` for an active agent, the tool keeps one shared clone (the *store*) under `/tmp/coding-review-agent-loop/OWNER-REPO/{agent}/repo` and gives each run its own detached `git worktree` under `/tmp/coding-review-agent-loop/OWNER-REPO/{agent}/runs/<run-token>`.

  **Default checkouts (#1162).** Store operations (clone, fetch, fast-forwarding the local base branch, adding, pruning and removing worktrees) are serialized by a short host lock that is never held across an agent turn. A run's worktree is created at the base SHA pinned under that lock, and every later base or PR sync checks out a pinned SHA, so concurrent runs never move each other's checkouts. The worktree is removed when the run ends, on success or failure, before its claim is released. At startup a run prunes worktrees of runs that are gone (owner record matches and the claim lock is free), including dirty ones left by a killed run; anything it cannot positively identify under `runs/` is logged and left untouched. Concurrent default-dir runs on one repository therefore both proceed. Run artifacts (the default `.agent-loop-logs`, salvage patches, usage summaries) are written under `<user cache>/coding-review-agent-loop/run-artifacts/OWNER-REPO/<run-token>/` so they survive worktree removal and are not deleted with it.

  **Linking untracked environment (#1176).** Optional `--worktree-link PATH` (repeatable, off by default) symlinks (never copies) an untracked repository-relative path from the shared store, for example `.venv`, into each per-run worktree. The path must exist in the store (otherwise the run fails, naming the shared clone and suggesting `--worktree-setup` or creating the path there) and its parent directories must be tracked. Explicit `--<agent>-dir` checkouts ignore it. The link is exempted from checkout verification, sync cleaning and test-evidence attribution by agent-loop's in-process registry only (no git ignore state is written); a removed, retargeted, staged or committed link is refused. Linked state is shared and mutable across concurrent runs. Keep every link ignored with a root-anchored pattern without a trailing slash, for example `/.venv` or `/node_modules` in `.gitignore` or the store's `.git/info/exclude` (shared by every worktree); a dir-only `.venv/` or `node_modules/` rule does not match a symlink. agent-loop warns, and never writes ignore state, when a created link is not ignored. See [Test dependencies in per-run worktrees](#test-dependencies-in-per-run-worktrees). `.venv/bin/python` works through the link; bare `python` reaches the linked venv only if the agent environment activates it.

## Usage

### Test dependencies in per-run worktrees

Per-run worktrees start with no untracked environment, so a Python or Node
project has no in-checkout interpreter or `node_modules` unless the operator
provides one. `--worktree-setup CMD` (operator CLI only, never read from
repository configuration) builds it once in each active agent's shared clone
(`/tmp/coding-review-agent-loop/OWNER-REPO/<agent>/repo`), and `--worktree-link`
then symlinks it into every per-run worktree. Repeatable
`--worktree-setup-key PATH` names the repository-relative files whose Git
entries at the pinned base commit key the setup.

Python:

```bash
agent-loop issue 123 --repo OWNER/REPO \
  --worktree-setup "python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" \
  --worktree-setup-key requirements.txt \
  --worktree-link .venv
```

Node:

```bash
agent-loop issue 123 --repo OWNER/REPO \
  --worktree-setup "npm ci" \
  --worktree-setup-key package-lock.json \
  --worktree-link node_modules
```

- The command runs via `/bin/sh -c` in the shared clone, as the operator with
  full privileges and the operator environment, outside any agent sandbox,
  under the store lock and bounded by `--worktree-setup-timeout SECONDS`
  (operator CLI only, requires `--worktree-setup`, default 3600). The limit is
  independent of `--coder-test-command-timeout-seconds`, so a slow `npm ci` or
  `pip install` is not cut short by the test-gate ceiling; a timeout stops the
  run with a message naming the flag. Managed-CI recovery commands keep it.
- It runs again only when the command string or a key entry at the newly
  pinned base commit changes, when a `--worktree-link` source is missing or
  is a dangling symlink, when source health is damaged/stale/unknown, or when agent-loop (re-)creates the clone. Without
  keys it runs once per clone lifetime unless source health requires recovery. Setup is rechecked at every base pin,
  including the base sync just before implementation; PR-head checkouts keep
  the base environment.
- The store lives under `/tmp` and is wiped on reboot; the next run simply
  sets it up again.
- A nonzero exit or timeout stops the run with the output tail and leaves no
  setup record, so the next run retries. A success record is kept per clone
  under the private host lock root, outside the repository.
- When the command ends, any background process it left in its process group is
  killed before the store lock is released. Hosts without `os.waitid` refuse
  `--worktree-setup` before running anything.
- Before a required setup, tracked files in the shared clone (including
  initialized submodules) must match the base commit: any locally modified,
  staged or deleted tracked file, and any index entry flagged
  `assume-unchanged` or `skip-worktree`, stops the run without overwriting it.
  Untracked and ignored content there is operator-trusted.
- An untracked file at a `--worktree-setup-key` path that is absent at the
  base commit also stops a required setup, because the digest does not cover
  it. A setup command may create such a file itself: `npm install` writes
  `package-lock.json` when the repository tracks none. After a successful
  setup agent-loop records the SHA-256 of each such generated key file in a
  private ledger next to the success record, and later setups in the same
  clone accept it while its bytes are unchanged and it is still a regular
  file. The ledger survives a failed or timed-out setup and is deleted when
  agent-loop re-creates the clone. An edited, replaced or symlinked generated
  file, a file a failed setup created, and any file the operator placed there
  still stop the run; the message names the path and says the file may have
  been created by the setup command itself. Remove it after confirming, or
  track it in the repository. A generated file that a later setup reads (npm
  reusing its own lockfile) is an input the digest does not cover.
- When a new base commit starts tracking a generated key file, agent-loop
  removes it before the checkout only if its bytes still match the ledger,
  re-verified just before the removal. Any other untracked file at that key
  path, ignored or not, stops the run before the record is touched or the
  setup runs, and is left unchanged.
- The shared-clone checkout never overwrites ignored files
  (`--no-overwrite-ignore`): an ignored file or directory, for example
  `node_modules`, at a path a new base commit starts tracking stops the run
  with Git's checkout error instead of being silently replaced. Remove it in
  the shared clone and rerun.
- Linked environments are shared and mutable across concurrent runs; a rerun
  of setup changes them under other runs' turns.
- Keep each link ignored as a symlink: `/.venv` or `/node_modules`, without a
  trailing slash.
- When neither `--worktree-setup` nor `--worktree-link` is given and the base
  tree has `requirements*.txt`, `pyproject.toml`, `setup.py`, `Pipfile.lock`,
  `poetry.lock`, `uv.lock`, `package-lock.json`, `yarn.lock` or
  `pnpm-lock.yaml`, agent-loop logs one hint per run. It never installs
  anything on its own.
- Without `--worktree-setup-pr-local`, a PR that changes a key file still runs
  against the base environment; see
  [Dependency changes inside a PR](#dependency-changes-inside-a-pr).
- Without `--worktree-link`, a run-tests launch failure in a per-run worktree
  (a missing `.venv/bin/python`, or an interpreter without pytest), a coder
  test-gate launch failure and a refused out-of-checkout test executable add
  one line naming `--worktree-link` and `--worktree-setup`, chosen from the
  orchestrator's own configuration. The line is advice only; classification,
  outcome, evidence identity and exit codes are unchanged.
- A replaced or removed link is still refused; the message names the link
  source in the shared clone and says that dependency changes inside a PR need
  `--worktree-setup-pr-local` or an explicit `--<agent>-dir` checkout. When an
  issue run stops after the coder pushed its branch and its checkout became
  untrusted (a checkout refusal or a terminal result with no PR), the stop also
  prints `agent-loop managed-pr --head <branch> --expected-closing-issue N` as
  the resume and the manual `git -C <store> worktree remove --force <run-worktree>`
  cleanup; agent-loop never removes that worktree itself.

#### Shared source integrity and recovery

Shared link sources now require nonempty directory outputs. Agent-loop records
bounded structural health in private `link-health.json` beside `setup.json`,
binding the store identity, configured links, source identities, generation,
selected probes and stale reason. Publication is atomic, mode 0600 and fsynced.
Startup and the second store-lock hold before worktree creation check health;
every checked backend attempt checks still-shared sources before launch. The
post-turn check inspects the original sources even after link replacement,
reconciliation failure or sticky checkout poison. Under the store lock it
revalidates current health, preserving healthy newer setup generations, and
re-inspects a refusal exactly once before deciding whether to publish stale state.
A healthy retry succeeds without writes. Only the same structural source/probe
loss against the same valid generation/configuration on both inspections
newly invalidates setup and publishes stale state, retaining the generated-key
ledger. The single exception is actual health-record absence confirmed twice
for a generation-bound registration: this publishes the existing pending
setup-backed recovery record, preventing bootstrap on restart. Publication
preconditions are checked under the lock; reappearing or newer records are
never overwritten using absence evidence. Unknown, inconsistent, invalid and
already-stale results still refuse before launch or poison after the turn
without new shared-state writes. No lock spans
an agent turn. A poisoned run remains poisoned after source repair.

A refused turn check performs at most two inspections; budgets apply per
inspection. Checks read no dependency-file contents: at most 64 selected directory counts,
128 children per count (8192 entries total), 128 saved path/type witnesses and
probe depth 4 (counted children can reach depth 5). The scan payload is at most
32 KiB and complete record at most 64 KiB. Roots reserve counts first; optional
probes use breadth-first selection. Large healthy trees reduce coverage and
log limitations instead of being refused. Baselines are never resampled on
reuse. Additions and content/mtime changes do not rebase counts. Counts capped
at 128 detect decreases only below their recorded value. Unselected/deeper
deletion, same-count substitution, overwritten bytes and damage behind interior
symlinks exceed the guarantee. Interior symlinks and substituted probe ancestors
are not traversed. Unsafe, unreadable, unstable or malformed required health
refuses reuse; more than 64 directory roots is a configuration error.
Structural loss includes count decreases, witness type/loss and root binding
changes, absent or unsupported roots, and ENOENT/ENOTDIR/ELOOP from opening
saved probes. EACCES/EIO, enumeration churn and opening/post-yield stability
checks remain unknown, even when a stability check reports a missing path.
Persistent formats, startup bootstrap policy and recovery commands are unchanged.

Legacy setup-backed stores rebuild once to establish health. Inspectable,
nonempty manually managed sources bootstrap with a warning: historical partial
damage cannot be proven absent. Empty sources, damaged health and durable stale
state force operator setup even if the setup digest matches. Without setup,
agent-loop refuses before creating a worktree or launching an agent, naming the
absolute clone/source, relative link and reason. Rerun once with a trusted
`--worktree-setup CMD` that reinstalls or validates from the named clone root;
for node_modules use `--worktree-setup 'npm ci'`. After manual repair use a real
validating command that exits nonzero for incomplete dependencies. Do not use a
no-op command or delete health records. Only successful setup with validated
nonempty outputs clears stale state; setup success is published last and must
match the health generation before setup-backed sources can be reused. Pending
recovery records retain store/configuration identity but cannot authorize reuse. Failed or
interrupted recovery retains health history and generated-key protections.

Shared symlinks still permit write-through. Same-user chmod/symlinks cannot
provide per-turn isolation, and permissive backend launches have no common
read-only mount boundary. Agent-loop does not recursively chmod dependencies or
install mount infrastructure. Use `--worktree-setup-pr-local` for opt-in writable
per-run dependencies. Already-running consumers can observe damage before the
next check. Bounded post-turn lock waits and intentionally empty shared caches
remain future work. Explicit directories and dry-run retain their behavior;
private paths are excluded from shared-source attribution.

#### Dependency changes inside a PR

`--worktree-setup-pr-local` (operator CLI only, never read from repository
configuration; requires `--worktree-setup`, at least one `--worktree-setup-key`
and at least one `--worktree-link`) gives per-run worktrees private dependency
environments, so a PR may change `package-lock.json` or `requirements.txt`:

```bash
agent-loop issue 123 --repo OWNER/REPO \
  --worktree-setup "npm ci" \
  --worktree-setup-key package-lock.json \
  --worktree-link node_modules \
  --worktree-setup-pr-local
```

- Every writable per-run worktree (the coder's, and every worktree of a run
  that is not `--agent-permissions sandboxed`) gets a private environment
  before its first agent turn: agent-loop removes its links without following
  them (a symlink is unlinked, never its target) and runs the setup command
  inside the worktree. An install during a turn therefore changes only that
  worktree, never the shared clone. This costs one full install per writable
  worktree per run, plus one per committed key change; the private environment
  is removed with the worktree.
- After each turn and each sync, agent-loop compares the digest of the
  `--worktree-setup-key` entries at the worktree's committed HEAD with the
  digest its environment was built for. A difference removes the private paths
  (or links) and rebuilds them with the setup command, then logs
  `PR-local dependency environment: rebuilt ...`; the next coder prompt names
  the rebuilt paths and HEAD. Returning the keys to the base digest rebuilds
  privately again; it never re-links.
- During a key-changing turn, tests use the previous private build until the
  rebuild at the end of the turn, and test evidence from before a rebuild does
  not count for the rebuilt environment: the evidence snapshot binds each
  result to one concrete environment (registration nonce, generation and
  digest).
- Setup reads only committed bytes. Any uncommitted, staged or index-hidden
  (`assume-unchanged`, `skip-worktree`) tracked change, a dirty or drifted
  initialized submodule, or an untracked or ignored file at a key path absent
  from HEAD defers the rebuild; nothing is removed and the remedy names the
  paths. An untracked key file is never exempted here, even one an earlier
  setup created; the deferral message says it may have been created by the
  setup command itself.
- Each PR-local rebuild is bounded by `--worktree-setup-timeout` too.
- Deleting or replacing a private environment, or a link, without a committed
  key change is still refused, as is staging or committing it.
- Read-only worktrees of a sandboxed run (agents that hold only CLI-enforced
  read-only roles) keep the shared links and move to a private environment
  only on a sync whose HEAD changes a key; the read-only grant is what keeps
  their turns from writing through the links.
- Trust boundary: with the flag on, the setup command runs on PR-controlled
  key files and their install scripts as the operator, unsandboxed, with the
  same privilege as the test gate running PR code. That is why it is opt-in.
  A setup failure or timeout poisons the checkout with the output tail and
  stops the next turn; the shared clone is never touched.

### Process-tree containment

Every standalone CLI agent invocation and every `agent-loop run-tests` gate is
admitted through the same per-user aggregate policy. The default `auto` mode
preflights a systemd 253+ user manager with unified cgroup v2 and, when all
requested properties are accepted, launches a unique foreground scope under
`agent-loop.slice`. It uses the exact form
`systemd-run --user --scope --quiet` and intentionally omits `--wait`,
`--service`, and `--pipe`. `MemoryHigh`, `MemoryMax`, `MemorySwapMax`, and
`TasksMax` are applied to the aggregate and to the `coder`, `reviewer`, or
`test-gate` child profile. A child profile is never above the
effective aggregate, including when another process holds a stricter lease.

Use `containment-preflight` before a live run to see the resolved policy,
systemd version, scope probe result, and supported cgroup counters. Values may
be bytes (`512MiB`), percentages of physical memory (`70%`), or `max` where a
finite limit is not requested. The defaults reserve 25% of physical memory
for the OS and unrelated services. Independent agent-loop processes coordinate
through crash-recoverable runtime leases keyed by boot ID and PID start
identity, so one process cannot weaken another's live slice ceiling.

`auto` visibly falls back to process-group TERM/KILL on macOS, non-systemd
Linux, unavailable user managers, non-unified cgroups, or failed property
probes. That fallback guarantees deterministic termination but makes no memory
ceiling claim. `required` fails closed instead. Optional files such as
`memory.peak`, PSI, and swap counters are capability-tracked and rendered as
`not collected on this host` when absent; only previously observed evidence
that disappears unexpectedly is indeterminate. OOM, hard memory/swap, and
`TasksMax` termination is `resource-exhausted`, while `MemoryHigh` and PSI are
pressure diagnostics and do not by themselves claim to have killed a process.

Each scope contains a target-start/target-exec-error shim. A missing shim
report means launcher or unit creation failure regardless of the numeric
systemd exit status. A target-start report binds numeric statuses, including 1
and 203, to the target. Timeouts retain the `returncode is None` wall-clock
convention, salvage a valid response file when available, terminate the full
scope, confirm emptiness, and only then permit a retry or replacement replay.

Supervision runs in both directions. The shim inherits the read end of a
supervisor pipe (`--supervisor-fd`) whose write end is non-inheritable and
held only by the orchestrator's invocation handle. When that write end closes
-- the orchestrator exits, is killed, or has its own scope stopped -- the shim
SIGKILLs every process in the scope with no graceful wind-down, so the
unsupervised turn stops with its work uncommitted rather than publishing it.
The watch runs in its own thread from the moment the target starts, before any
report write, so a stalled filesystem cannot suspend it. Only after the scope is empty does it try to write a `supervisor-lost` report,
so a failed or stalled report write cannot delay the kill. The shim empties
the scope with a member sweep over `cgroup.procs`. If the sweep cannot prove
the scope empty, the shim escalates through `cgroup.kill` and
`systemctl --user kill`, which also kill the shim. If neither works it keeps
sweeping rather than exiting. Any shim failure after the target starts takes
the same path. The watch also cannot end early: when the direct target exits,
the shim empties the scope of background or new-session descendants before it
exits itself. The check fails closed: a missing, invalid, non-pipe, or
already-closed descriptor, or a shim not running in the scope named by
`--unit`, means the target is never started (`target-exec-error`, shim exit
125). The process-group fallback has no
shim and does not provide this guarantee.

The managed test wrapper also locks a lane by canonical cwd, normalized argv,
and `AGENT_LOOP_INVOCATION_ID`, using a non-inherited advisory descriptor.
Same-lane duplicates are rejected before spawn with exit 125 and do not enter
runtime learning. Intentional parallel reviewer workers have distinct lanes.
An unwrapped command cannot be deduplicated from free-form logs when no
structured tool hook exists; it is still contained when it is a descendant of
an agent scope. The aggregate is per user manager, not a
cross-user host isolation boundary.

Parallel test workers are budgeted against these limits; see
[Parallel test-worker budget](#parallel-test-worker-budget).

### Parallel test-worker budget

Parallel test workers multiply memory, so every loop derives an explicit
test-worker budget from the containment that actually applies, exports it to
coder and repair agents as `AGENT_LOOP_TEST_WORKERS` (with the enforcement mode
in `AGENT_LOOP_TEST_WORKER_ENFORCEMENT`), and enforces it for pytest-xdist in
`agent-loop run-tests`.

**Derivation.** `workers = min(cpu_term, mem_term)`, never below 1.

- The CPU term uses `os.sched_getaffinity` where it exists and returns a
  non-empty set, then `os.cpu_count()`, then 1, so derivation never raises on
  macOS or other hosts without affinity support. It is further capped by
  `ceil(quota / period)` of every `cpu.max` quota in the process's own cgroup
  ancestry. `CPUWeight` is proportional sharing, not a cap, and is not used.
- The memory ceiling is the minimum of a candidate set: usable host memory
  (physical memory minus `--containment-os-headroom-percent`, always a
  candidate when readable), the admitted child and aggregate `MemoryHigh`
  (else `MemoryMax`) when the backend is the managed `systemd-cgroup-v2`
  scope, and every `memory.high`/`memory.max` in the orchestrator's own cgroup
  ancestry (for example an operator's outer
  `systemd-run --user --scope -p MemoryHigh=9G`). A limit above physical
  memory therefore never raises the ceiling.
  `mem_term = floor((ceiling - 1 GiB reserve) / per-worker estimate)`, with a
  1 GiB default per-worker estimate (`--test-worker-memory SIZE`).
- With containment `off`, a process-group fallback, macOS, or non-systemd
  hosts, the finite default policy values are advisory and ignored. If no
  memory candidate is readable, the budget is `max(1, cpu_term // 2)` with
  limiting factor `memory-unknown`. Preflight and prompts say
  `no agent-loop memory ceiling enforced` unless a managed or ancestry limit
  exists.
- Only `/proc/self/cgroup`, host memory, and `cpu.max`, `memory.high` and
  `memory.max` in the process's own cgroup ancestry are read; missing or racing
  files are skipped.

**Per-path sizing and timing.** Coder and repair budgets are derived *after*
containment admission from the admitted handle, including a stricter live
aggregate lease held by another agent-loop process, and the same value is
exported to the agent and handed to its test broker. Broker tests attach to
the requesting coder/repair scope, so they use that budget. A broker-unavailable
`run-tests` inside a coder/repair scope inherits the exported value and may only
lower it (child flags, ancestry limits). Only a genuinely standalone managed
`run-tests` (no invocation ID) sizes from the admitted `test-gate` limits: it
admits the scope first and binds the launcher to the effective command under
the same lease. The prompt shows a preliminary pre-admission estimate; the
launch-time environment value is authoritative. `containment-preflight` prints
a preliminary budget with its source, limiting factor, backend and whether a
ceiling is enforced.

**Precedence.** In loop flows (`issue`, `pr`, ...) and standalone `run-tests`,
`--test-workers N` replaces the derivation (raising or lowering it) and
`--test-worker-enforcement {clamp,refuse,off}` sets the mode (default `clamp`).
A `run-tests` with a parent (an inherited `AGENT_LOOP_TEST_WORKERS` or a broker)
may only lower the budget and only tighten the mode (`off < clamp < refuse`);
unparseable inherited values fail closed to 1 worker. The three flags are also
accepted by the managed-command parser in both `--flag value` and
`--flag=value` forms, so flagged wrappers keep workdir validation, evidence
extraction and normalization.

**Enforcement.** In `clamp` and `refuse` the wrapper injects a stdlib-only,
in-process pytest plugin (`_agent_loop_worker_cap`, shipped as package data)
through `PYTHONPATH` and `PYTEST_PLUGINS`, plus a wrapper-private
`AGENT_LOOP_WORKER_CAP_SPEC`. A direct pytest command (after `env`, `timeout`,
`nice`, `stdbuf`, `nohup`, `time` or `command` prefixes) also gets
`-p _agent_loop_worker_cap` after its entry point; that later argv token
re-enables the plugin even if config or `PYTEST_ADDOPTS` disables it. Every
other command (make, scripts, tox, nox, npm, go, cargo, ...) keeps its argv
unchanged, including any `env -i`/`-u` prefix, and receives the same inert
environment; it is enforced whenever that environment reaches a pytest process
and is recorded `not-observed` otherwise (for example tox without `passenv` for
both variables, or an `env -i make test` prefix). `off` injects nothing. For a
direct pytest, inline `env` segments cannot remove or forge the controlled
variables: `-i`, `-u` and assignments are rewritten so the plugin, spec and (in
clamp) the auto cap survive. The plugin requires pytest >= 8 (new-style pluggy wrappers); on
older pluggy it defines no hooks and the run is reported unverified.

The plugin acts on pytest's own final resolved options, whatever supplied them
(any config file chosen by pytest's rootdir rules, `-c`, TOML or INI,
`-o addopts`, `PYTEST_ADDOPTS`, argv, or a repository
`pytest_xdist_auto_num_workers` hook):

1. A pre-yield `pytest_cmdline_main` wrapper runs before xdist resolves
   `-n`. When the wrapper marked the run for a **budget default** (below), it
   first sets `-n <budget>` if nothing resolved a worker choice. Clamp lowers an over-budget integer (budget 1 becomes serial) and caps
   `--maxprocesses` for `auto`/`logical`. Refuse judges
   `min(value, maxprocesses)`, so `pytest -n 8 --maxprocesses=2` under budget 2
   runs.
2. A `pytest_xdist_auto_num_workers` wrapper takes the winning result
   (xdist's or the repository's) and returns `min(result, budget)` in clamp; a
   lower result is kept exactly. In clamp the wrapper also lowers the caller's
   `PYTEST_XDIST_AUTO_NUM_WORKERS`; refuse leaves it untouched so the plugin can
   refuse the real request.
3. A tryfirst `pytest_xdist_setupnodes` wrapper trims the expanded spec list
   (and `--tx`) to the budget, or refuses, after session-start and inner
   setupnodes changes. Every gateway type counts (`popen`, `socket`, `ssh`,
   ...); clamp keeps the first specs in order. An explicit `--tx` list needs
   `--dist`/`-d` to distribute at all. It then writes the pre-creation
   **decision** record: the enforced plan, not an observed count.
4. `pytest_xdist_newgateway` counts the gateways NodeManager actually creates.
5. A `pytest_runtestloop` wrapper writes the **confirmation** record before any
   test runs, with the observed gateway count (`effective`), remote gateways,
   and action `clamped`, `unchanged` or `exceeded`. Worker-restart gateways are
   not counted. A first-test **executed** marker is informational only.

**Budget default (issue #1073).** The plugin only caps xdist; on its own it
never enables it, so a coder's plain `pytest` ran serially however large the
budget. In clamp and refuse with a budget above one, the wrapper therefore
marks a direct pytest for a default of `budget` workers when its argv names no
worker or xdist choice (`-n`, `--numprocesses`, `--maxprocesses`, `--tx`,
`--dist`, `-d`, `-p no:xdist`, or the serial-only `--pdb`, `--trace`,
`--looponfail`, `--collect-only`) and the repository declares xdist support (the same bounded
detection that drives the coder prompt, run from the nearest `.git` ancestor
of the working directory). The plugin applies the default only when xdist is
active and pytest's full resolved argument list (argv with `PYTEST_ADDOPTS`
and ini or `-o` `addopts` prepended, captured in
`pytest_load_initial_conftests`) and parsed options still name none of those
choices; otherwise the run keeps its own choice. The argument list matters
because an explicit `--dist no` parses to the same value as the default. For a
command the wrapper would give the default, the coder prompt's timeout
recommendation takes the larger watchdog of the parallel and serial cohorts,
because the run still goes serial when xdist is missing or addopts say
`--dist no`. It uses the wrapper's repository-root detection, and a
remembered cohort that differs from the expected one is also folded into the
maximum. When xdist is not installed or is disabled, the
run stays serial and the plugin prints a one-line notice. The confirmation
record carries `defaulted`. Pass `-n 0` or `-p no:xdist` to keep a focused run
serial.

Every refusal writes its refused record first and then raises a usage error,
so pytest exits 4 before any gateway or test exists. Report writes are best
effort: a write failure prints one stderr line and never changes pytest's exit
status. xdist worker processes never enforce or write. Each top-level
`pytest.main` in a process claims the spec for its own Config and reports under
its own session; configs nested inside an active claim (pytester,
`pytest.main` in a test) and child processes that inherit the environment are
never enforced. Enforcement and observation are top-level only: for the whole
of every claimed session the plugin withdraws its own
`PYTEST_PLUGINS` entry from the process environment (keeping any caller
entries), so a test that launches a nested `python -m pytest` — including one
with a replaced `PYTHONPATH` that could not import the plugin — neither loads
nor fails on it, and stays unobserved. The entry is restored when a claim ends,
and is never touched by a `pytest.main` that fails before claiming (for example
a usage error), so a launcher script's later sequential `pytest.main` still
loads the plugin. A
nested session that loads the plugin explicitly (`-p _agent_loop_worker_cap`)
writes only a best-effort nested marker.

The enforcement contract is deliberately narrow. A repository tryfirst
`pytest_xdist_setupnodes` wrapper registered after the plugin can add gateways
after the trim; the plugin cannot prevent that, reports `exceeded` with a
warning, and never labels such a run enforced. A repository can also unregister
the plugin. The plugin is a safety net against prompt slips, **not a sandbox**:
cgroup memory limits remain the hard boundary.

**Verification and evidence.** After a clamp/refuse run the wrapper reads the
report. Evidence is suppressed only when it proves no test ran: a direct pytest
whose single session wrote only a refused record (and no nested marker) exits
with the wrapper configuration status 2, records no runtime observation or
launcher-health row, and the broker returns `worker-budget-refused`. The only
pre-spawn refusal is an argv `-p no:_agent_loop_worker_cap` in refuse mode (in
clamp it is stripped with a notice). Every other report containing a refused
record, for example a script running several pytest sessions, keeps the
command's own exit status and evidence with caveat
`worker-budget-refused-session`, because a missing report line never proves that
no test ran. A direct pytest with no valid report is recorded with
`worker-budget-unverified` whatever its exit status, including 4. Other caveats
are `worker-budget-not-observed`, `-mixed`, `-partial-observation`, `-nested-session`,
`-remote-gateways`, `-exceeded` and `-descendants-terminated`.

**Broker boundary.** The parent-owned budget passed to the broker is
authoritative. The broker takes the stricter of the parent and the client's
requested values, overwrites the spec, control variables, plugin environment
and (in clamp) the auto cap in the spawned environment, and applies its own
effective mode to a plugin-disabling argv token. Results carry the executed
argv, the report-derived cohort and the enforcement status; the journal keeps
the requested argv plus a worker-budget caveat. The local fallback trusts the
inherited environment and is advisory by comparison.

**One command at a time.** In clamp and refuse the budget is a simultaneous
ceiling for the whole invocation. Only the process that spawns the target (the
broker handler or the local fallback) takes the command lane and a
non-blocking per-invocation worker-budget lock, never the `run-tests` client.
A second concurrent test command in the same invocation, including a nested
`run-tests` launched from inside a running test command, gets
`worker-budget-busy` (exit 125, nothing recorded). The lock lives in a
uid-owned directory (`/run/user/<uid>/agent-loop/worker-budget`, else
`/tmp/coding-review-agent-loop-<uid>/worker-budget`) that no caller environment
can choose; an unsafe directory fails closed. The command lane is keyed on the
requested command with worker-selection tokens removed and no budget or mode,
so every worker spelling of one command shares a lane in every mode. After the
target exits, its process group is terminated before the lock is released:
the group is always signalled with `killpg` (SIGTERM, then SIGKILL after a
short grace), independently of `/proc`, and the lock is released only once no
live member remains. If a member survives the bounded wait after SIGKILL, a
warning is printed and a small detached watcher inherits the lock and holds it
until the group is gone, so the next command of the invocation keeps getting
`worker-budget-busy` until then. Processes that escape into a new session (`setsid`, double fork) are outside
the ceiling and bounded only by cgroup limits. Off mode takes no worker-budget
lock and terminates nothing. Test suites that exercise `run-tests` itself must
give the inner call its own environment (clear `AGENT_LOOP_INVOCATION_ID` and
run from its own cwd), as this repository's `tests/conftest.py` does.

**Shared host capacity.** The lock above is per invocation, so without more
accounting two loops on one host would each size themselves against the same
CPUs and memory. In clamp and refuse, after taking its per-invocation lock a
command reserves its workers in a host-wide capacity record: one reservation
file per invocation lock, in the same uid-owned lock directory, written and
counted under a short accounting mutex that never blocks for the length of a
test command. Each reservation records its worker count, its per-worker
memory cost and the loop's view of host capacity, computed from host facts
only (usable CPUs, and usable host memory minus the reserve), not from the
loop's own cgroup caps or `--test-workers`. When no other live reservation
exists the full budget is granted, so a single-loop host behaves as before.
Otherwise the grant must fit both pools: the CPU pool less the workers already
reserved, and the memory pool less each holder's workers times its own
per-worker cost, where the strictest capacity any live holder recorded
applies, so loops with different headroom or `--test-worker-memory` settings
cannot overcommit memory together.

Admission is **exclusive with a bounded wait** (issue #1108). A run requests
its full configured budget; while any other live reservation exists it waits
(even when both budgets would fit on the host) by polling the capacity record,
never holding the accounting mutex across a sleep, so a waiter cannot delay a
holder's release. The bound is `AGENT_LOOP_TEST_WORKER_HOST_WAIT_SECONDS`
(default 1200 s, clamped to `[0, 7200]`; `0` degrades immediately; an invalid
value falls back to the default with a notice). The wait does not count against
the command's own timeout, and capacity is held only around the test command,
never across an agent turn. On timeout the run degrades to the workers that are
free, or to one oversubscribed worker when none are free, and exits with the
target's own status; the same fallback applies when the accounting mutex is
held elsewhere past the bound. Host capacity therefore never produces
`worker-budget-busy` or exit 125; only a second concurrent command in the same
invocation does. A fallback grant only lowers launched workers (including
`-n auto` and `--tx` gateways) after the configured-budget judgement: a request
within the configured budget is lowered to the grant instead of being refused in
refuse mode, a request above it is still refused, targets observe
`AGENT_LOOP_TEST_WORKERS` equal to the grant, and the plugin report still
records the configured budget. Through the test broker, clients receive an
empty heartbeat output frame every 2 s while a request waits, so a long wait
never trips the client's receive timeout; stopping the broker cancels pending
admission, no target launches after the owning turn ends, and a target that
had already started is recorded as run but unattributed. Every broker send is
bounded, so a client that stops reading cannot stall admission or shutdown.
The wait notice says that the command holds this run's test lane while it
waits; let it finish rather than killing it. A killed, disconnected or
non-reading `run-tests` client is cancelled by the broker (issue #1653): the
client acknowledges every heartbeat, and EOF, a reset, a stream send that
wedges (10 s) or no acknowledged progress for 30 s marks it lost. A lost
client's request that is still waiting for host capacity, probing or in
fixture setup is cancelled without launching anything (a fixture supervisor
that already started gets its graceful teardown), and its command lane,
worker-budget lock and host reservation are released, so the identical command
can run again at once. A lost client's running target is stopped like a
watchdog expiry: the whole process group, including a descendant that ignores
SIGTERM, is confirmed gone before the lane is released (if it cannot be
confirmed, both the lane and the worker budget stay held until it is), a
fixture's teardown and sweep finish before either lock is released, and the run is
journaled as a `telemetry-unverified` `incomplete` row with the caveat
`run-tests client disconnected; target stopped by the broker`, which is never
an authoritative failure. A client that does not announce acknowledgements
(an older `agent-loop`) gets a visible no-test refusal (exit 125) that names
the run's pinned executable, before any lock is taken and with no local
fallback. Every no-test refusal (`overlap-rejected`, `worker-budget-busy`,
`worker-budget-refused`, `cancelled`) is streamed to the client and printed
again after the receipt line as `agent-loop: no test ran (<outcome>):
<reason>`; a lock held by another request of the same broker is named with
its command, phase and age.
In a per-run worktree with `--worktree-link` paths, the broker checks every
registered link (and every private environment rebuilt under
`--worktree-setup-pr-local`) before it reserves or launches anything (#2036).
A replaced, moved, retargeted or removed link is refused with
`` agent-loop: no test ran (cancelled): agent-loop: worktree link `<name>` was replaced, moved or retargeted; it is shared operator infrastructure. Restore it or report the problem; nothing was run (not evidence) ``.
The pre-check never poisons the checkout and does not change the checkout
guard; a lookup error falls through to the existing snapshot and guard.
Coder prompts for such a checkout name its registered links as shared
operator infrastructure that must not be replaced, moved, copied over or
deleted.
A receipt whose inner command started but whose suite start was never verified
(`suite_start=unknown`) can never be cited, so `run-tests` says so right after
the receipt line (#1659). The broker persists why the suite start stayed
unknown as a diagnostic-only `suite_start_reason` on the result and its
journaled observation (#1661): `unrecognized-launcher` or `probe-unavailable`.
It never changes admission, citability or a disqualifier. For a launcher the
inner-probe recognizer does not accept (for example `python scripts/x.py`,
reason `unrecognized-launcher`) it prints
`agent-loop: this receipt is not citable evidence: unrecognized test launcher, so suite start was not verified (suite_start=unknown). Citable runners: <runners>. Wrap the check in a pytest test to make it citable; you may still report it in tests_run.`
When the launcher family is citable but one of its arguments or its context is
rejected (#2036), the notice names the cause instead of calling the launcher
unrecognized, for example
`` agent-loop: this receipt is not citable evidence: `playwright test` is a citable runner, but `-g` is a short alias, which the citable allow-list does not accept; spell it `--grep=pat` (value options are citable only in `--name=value` form). Suite start was not verified (suite_start=unknown); you may still report it in tests_run. ``
The static explainer covers `playwright test` (including `npx` and a local
`node_modules/.bin/playwright`), `node --test` and package scripts that
resolve to them. It names short aliases and detached values (`-g pat`,
`--grep pat`, `-j 4`, `-x`) with their citable `--name=value` spelling,
code-loading options (`--config`/`-c`, including a scratch config outside the
checkout, `--tsconfig`, custom reporters: never citable), zero-test and
interactive options, the `--` separator, unknown options, a non-empty
`NODE_OPTIONS`/`PW_TEST_REPORTER`, a missing local Playwright binary for
`npx playwright`, and a package script with a `pre`/`post` hook or shell
syntax. A rejected argument appended with `npm run <script> -- ...` is named as
appended, with the advice to cite the unfiltered `npm run <script>` run and
report the filtered run in tests_run. Unknown or unresolvable commands keep
the generic text above. The explainer is advisory only: the allow-list, the
persisted reason and citability are unchanged.
For a recognized launcher whose bootstrap probe could not verify it (reason
`probe-unavailable`, for example unavailable probe containment) it prints
`agent-loop: this receipt is not citable evidence: the test launcher is recognized, but its bootstrap probe could not verify it in this run, so suite start was not verified (suite_start=unknown). Rerunning the same command may make it citable; you may still report it in tests_run.`
The post-authentication `inadmissible-execution` diagnostic uses the same
reason. Without a reason (an older broker or a legacy row) the client
classifies the launcher statically as before (package scripts are resolved,
nothing is spawned) and a recognized launcher gets the shorter
`agent-loop: this receipt is not citable evidence: suite start was not verified (suite_start=unknown); you may still report it in tests_run.`
No notice is printed for no-test refusals or pre-collection launch failures,
and the notice changes no exit code, observation, timing row or launcher
health. The fixture path prints the same notice.
Every reservation has its own record, so a
share left behind by an earlier command of the same invocation keeps counting.
The reservation is anchored to the target atomically at launch: the spawned
child inherits the per-invocation lock, writes its own pid (its process-group
id) to the reservation's anchor file, and only then drops the lock and execs,
so a wrapper killed at any point after `fork` cannot free the share, even for
a command that replaces its environment. A reservation keeps counting while
its holder's per-invocation lock is held (including by the survivor watcher),
while any member of the anchored target process group is alive, or while any
process launched with its `AGENT_LOOP_WORKER_RESERVATION` token survives. The
same check runs when a command finishes: a share whose target group or
token-carrying descendants (for example a worker that escaped into a new
session) are still alive, or whose target outlived a post-spawn failure, is
kept rather than dropped. Once none of those holds, the next command that does
the accounting reclaims the entry, so a crashed loop cannot deadlock the host. Set
`AGENT_LOOP_TEST_WORKER_HOST_SHARING=off` in the wrapper's environment to opt
out and keep the per-invocation-only behavior.

**Reservation telemetry.** To measure how often loops actually contend for the
pool, every test command that obtains its command lane appends one JSON line
(`record: attempt`) to `<cache root>/telemetry/worker-reservations.jsonl`;
each owning run loop also appends `run-start` and `run-end` lines carrying its
`run_id`. Set `AGENT_LOOP_WORKER_TELEMETRY_LOG` to an absolute path to move the
file, or to `off` to disable it. An attempt records `requested_at`,
`reserved_at` (the grant; null when nothing was reserved), `released_at`,
`retained` (the reservation file still existed when the wrapper returned),
`workers_requested`/`workers_granted`, `capacity` plus `others_count` and
`others_workers` (other live reservations at decision time),
`reservation_wait_seconds`, `wait_bound_seconds`, `wait_timed_out`,
`oversubscribed` and `accounting_unavailable` (the wait, #1108; interrupted or
cancelled waits keep their elapsed wait), `outcome`
(`granted`, `degraded`, `oversubscribed`, `cancelled`, `invocation-busy`,
`unshared` or `error`; `refused` appears only in records written before #1108),
`target_started_at`, `command_seconds` (target spawn to exit), `test_outcome`,
and `repo`/`run_id`/`issue_number`/`pr_number` with `attribution_source`
(`runner` for the broker lane, where the orchestrator supplies attribution;
`environment` or `none` for the standalone `run-tests` fallback, which is
self-reported). Duty cycle: `worker_telemetry.run_duty_cycles(load_records(path))`
holds from `reserved_at`, so wait time is excluded, clips every interval to the
run's `[run-start, run-end]` window and returns `duty_low`/`duty_high` (they
differ only when a share was retained after the wrapper returned) plus the
per-run counters `waits`, `wait_timeouts`, `oversubscribed` and
`wait_seconds_total` (older records without the wait fields count as zero).
`run_intervals` gives the clipped interval unions; `overlap_seconds` on two
runs' unions is their overlap. Appends are best-effort, unlocked and never
rotated, so the file is a disposable measurement artifact that grows by
kilobytes per day: delete it with `rm` when done. It changes no grant, lock or
threshold.

**Runtime cohorts.** `test-runtime.json` cohorts are keyed on
`(normalized command, environment fingerprint, workers)`. The normalized
command never includes the injected plugin token. In clamp and refuse the
`workers` label comes only from the plugin report: `serial` or a count needs a
direct pytest with exactly one confirmed session with no remote gateways, action
`clamped` or `unchanged`, and no nested marker. It describes the top-level
runner only: a child pytest that a test launches with a filtered environment is
unobservable test-body workload. Everything else, including every `other`
command, is `unknown`. Off-mode runs and legacy rows are `serial` only when the
direct-pytest argv ends xdist loading with `-p no:xdist`, and `unknown`
otherwise (including `-n 0`, `-n N` and `--tx`), because `--maxprocesses` from
any source or a repository `pytest_configure` can change the gateway count.
Unknown rows are retained but never feed serial or explicit-count
recommendations, so after upgrade most legacy commands restart timeout
learning. Use clamp or refuse with direct pytest for learned parallel timings.

**Concurrent loops and containment tiers.** Different invocations (for example
two loops on different repositories in separate capped user scopes) never
contend for the worker-budget lock; each sizes from its own scope's limits and
memory governs. Coder and repair budgets come from their own admitted child
profiles, reviewer turns get no budget, and the `test-gate` profile only sizes a
standalone managed `run-tests`.

### Local test evidence

Inside an agent session, invoke the exported pinned executable explicitly:
`"$AGENT_LOOP_EXECUTABLE" run-tests -- <recognized test command>`, including
`--fixture <script>` when needed. This remains bound to the orchestrator's
physical release even if a shell startup file changes PATH or a `current`
release symlink moves. The interpreter directory and absolute import paths are
frozen; the final `bin/python` name is retained to preserve virtualenv identity.
If pin installation fails, the existing warning and inherited-PATH fallback
remain visible; fallback is not a successful pin.

Test guidance uses `"${AGENT_LOOP_EXECUTABLE:-agent-loop}" run-tests` when the executable pin may be unavailable. With no exported pin this uses the unpinned inherited PATH command; the launcher warning and receipt mismatch diagnostics still apply.


Test commands are also subject to the
[parallel test-worker budget](#parallel-test-worker-budget).

Coder and repair turns start an invocation-local test broker when the managed
wrapper is available. The broker uses a fresh mode-0700 runtime directory and
an authenticated Unix socket. Requests use the `local-test-broker-v1` schema
with a bound turn ID, fresh nonce, argv, timeout, absolute cwd, and complete
environment snapshot. Frames are capped at 128 KiB; argv is capped at 256
entries/32 KiB total/8 KiB per entry, cwd at 4 KiB, and the environment at 256
entries/64 KiB total/128 bytes per name/8 KiB per value. Invalid UTF-8, NULs,
duplicate JSON keys, unknown fields, unsafe timeouts, bad capabilities, and
replayed nonces with different requests are rejected. Raw requests,
capabilities, and environments are not logged.

The client snapshots its actual cwd and environment after startup. The broker
removes exactly the transport control variables
`AGENT_LOOP_TEST_BROKER_ENDPOINT`, `AGENT_LOOP_TEST_BROKER_CAPABILITY`,
and `AGENT_LOOP_TEST_BROKER_PROTOCOL`, plus the broker-owned
`AGENT_LOOP_FIXTURE_STATE_DIR`, before launching the target, then supplies the
authenticated `AGENT_LOOP_INVOCATION_ID`. A request may add one optional
`fixture` field; see
[Multi-process fixtures](#multi-process-fixtures-run-tests---fixture). All other variables, including
`PATH`, virtual-environment, locale, inline-assignment, and test variables,
remain comparison-bearing. Environment identity bytes are retained only in
trusted memory within one orchestrator process. A restart therefore renders
old observations `identity-unknown`; protected cross-process environment
comparison is intentionally not supported by this same-user implementation.
A restored failure can still be superseded by qualifying current-head receipts
under the gated rule in
[Failures restored across a restart](#failures-restored-across-a-restart),
which never compares environments.

The broker pins the assigned checkout, opens a validated directory handle, and
uses handle-based `fchdir` confinement. Traversal, outside paths, final
symlinks, root replacement, and intermediate symlink escapes are context
failures. Safe subdirectories and intermediate symlinks that remain inside
the checkout are permitted. Managed process groups and cgroup handles are
registered to the requesting turn for timeout, interruption, and teardown;
containment-off mode still tears down the process group but makes no cgroup
claim. Target output is streamed live, only the evidence copy is bounded, and
the target exit code is preserved; wrapper statuses are reserved for
infrastructure or context failures.

If the broker channel is unavailable or rejects a request, `run-tests` reports
that telemetry is unverified and executes the command locally in the coder's
inherited scope. Both broker and fallback executions continue feeding the
bounded runtime-timing sidecar when `--memory-dir` is supplied.

Each observation records a typed outcome (`passed`, `failed`, `timed_out`,
`interrupted`, `incomplete`, or overlap rejection), provenance, scope, opaque
receipt/turn identities, and tracked-tree attribution. A later pass supersedes
a live failure only when it is parent-observed and has the same normalized
command, scope, stable tracked tree, and live in-process environment, or an
environment that only adds variables under the rule in
[Failures caused by a missing environment variable](#failures-caused-by-a-missing-environment-variable). A failure
restored from an earlier run follows the separate gated rule in
[Failures restored across a restart](#failures-restored-across-a-restart). A passing subset,
superset mismatch, changed head, environment difference, unknown identity,
partial output, and unsupported or unverified baseline remain visible. Legacy
`tests_run` entries are parsed with shell-aware tokenization and labeled
self-reported/capture-limited; direct shell execution cannot claim complete
capture. Base reproduction requires a clean, stable checkout at the base
commit and never performs a dangerous checkout mutation or live-service test.

An explicitly unstable (`stable=false`) parent-observed live failure also
allows a narrow exception (#1753): a later passing receipt must match the
normalized command, fixture and scope, have equivalent live environment
identities (or satisfy the added-variable rule below), and be stably attributable to the authenticated current head and
tracked digest. A complete, stable, clean current snapshot must positively
confirm that head and digest, without untracked-input uncertainty on the pass.
The failure's uncertain head and digest need not match. Its original unstable
attribution and caveats stay visible, with a link to the passing receipt;
it is never promoted to stable or classified as historical just for being
unstable. Without a qualifying pass it remains authoritative. Missing or
unknown stability does not select this exception; base reproduction,
out-of-checkout context and non-evidence launch exclusions remain in effect.

#### Exact reruns of unsuperseded failures (`run-tests --rerun`)

Only an identical rerun clears a live failure (issue #1999): it must pass, be
parent-observed, run at the current head and tracked tree, and run in an
equivalent environment, with the same normalized command, fixture and scope.
The only relaxation of the environment check is described in
[Failures caused by a missing environment variable](#failures-caused-by-a-missing-environment-variable).
A broader, narrower or otherwise different selection never supersedes a
failure, however many tests it passes.

The redacted command in public text cannot be copied back, because a
redacted `-k` value or other hashed argument is not the original argument. So
the parent offers an exact replay instead:

```bash
agent-loop run-tests --rerun <receipt-id>
```

The runner keeps one private, in-memory rerun catalog per invocation. Every
per-turn test broker shares it, so a failure recorded in one coder turn can be
replayed in a later turn of the same invocation. For each parent-observed,
in-checkout failure that is not a non-evidence launch failure, the catalog
records the raw argv, the checkout-relative working directory, the fixture
path and the validated request environment, bound to the canonical checkout
root. It holds at most 64 entries and evicts the oldest first. It is never
projected, journaled into round evidence, logged, put in a prompt or
persisted.

`--rerun` makes the broker replay that recipe through the normal launch,
worker-policy, containment, attribution and environment-identity path.
Broker-owned transport, turn and acknowledgement controls, and the names
excluded from the environment identity, come from the current request. A
temporary environment assignment from the original run is therefore
reproduced without being retyped. `--timeout-seconds`, `--memory-dir` and the
containment options still apply; a replayed fixture keeps the 30-second
floor. The new row carries `rerun_of` (the failure receipt), which is
projected only when set. The wrapper prints the new receipt, the redacted
replayed command and the citation spelling
`agent-loop run-tests --rerun <receipt-id>`. That citation is verified only
against the current-acquisition row whose `rerun_of` names the same failure.
`rerun_of` never grants supersession: the replay clears the failure only
through the unchanged rules above. A replay after the tracked tree changed
runs but does not supersede. A replay uses the recorded environment, so when a
missing variable caused the failure it fails again.

A variable that you set or change for the `--rerun` call itself is therefore
ignored, and the wrapper says so with names only (issue #2292):

```text
agent-loop: variable(s) ignored by --rerun, which replays the recorded environment: NAME; values are never shown; to use them, run NAME=... agent-loop run-tests -- <same command>
```

Names refreshed from the current request, the per-process directory that Codex
puts on `PATH` and Claude Code's per-session `CLAUDE_CODE_CHILD_NOTES_DIR` are
left out, and a recorded variable that is now unset is not mentioned. At most 16
names are listed; the rest are counted.

These requests are refused before anything runs, with a not-evidence message,
and record nothing:

- `--rerun` together with an inner command, `--fixture` or `--preflight`, or
  with a malformed receipt id (exit 2);
- no test broker (exit 1); there is never a local fallback;
- a receipt the catalog cannot resolve for this checkout:
  `rerun-receipt-unknown` (unknown, evicted, restored from an earlier
  invocation, passing, a launch failure or out of checkout);
  `rerun-catalog-unavailable`, `rerun-cwd-invalid` and
  `rerun-fixture-timeout-below-floor` (exit 2).

Coder follow-up prompts carry a local-only block that is never posted. For
each unsuperseded failure, the first 8 get its receipt id, outcome, redacted
command, exact rerun handle and the latest rejection reason; then a
receipt-to-handle line covers every failure. A handle is printed only when
the catalog can resolve it. A failure restored from an earlier invocation, or
evicted from the catalog, is listed with `no exact rerun handle in this
invocation` and the reason: raw argv and environment are never persisted.

**Why a rejected pass did not supersede.** Every supersession rejection
branch returns a stable reason from a closed vocabulary, such as `command
differs`, `fixture identity differs`, `scope differs`, `tracked tree changed`,
`environment identity is <comparison>`, `pass not later than the failure`,
`base-reproduction row` or `out-of-checkout context`. Reasons never contain
argv or environment values. Reconciliation keeps, per unsuperseded failure,
the 2 earliest rejected passes, the latest one (marked `(latest)`) and one
summary count, as lines of the form
`<failure> retained against <pass>: <reason>`. Self-reported `tests_run`
declarations are never recorded as rejected passes, and the latest line names
the latest parent-observed rejected pass whenever one exists, so an
unverified later pass cannot hide the rule that really blocked an exact
rerun. Round evidence appends these
diagnostics only into the capacity left after the transported rows are fixed.
Latest lines come first, in the order the stop sentence lists failures, with
at most 12 lines and 2048 bytes and one
`<N> further supersession caveat(s) omitted` line when anything was skipped.
They never cause row eviction, compaction or a capacity stop. Decoding
restores them from their fixed shapes, so publication re-canonicalization
treats them the same way, and the encoder keeps them only when strict
re-canonicalization reproduces the same rows, references and authoritative
failures. Near the cap they shrink or disappear; the coder prompt still gets
every latest reason from live state. The no-progress stop's receipt sentence names
each listed failure by receipt id and latest reason and points to
`run-tests --rerun <receipt>`.

**Superset supersession is rejected.** A pass whose selection merely looks
like a superset of the failed one never supersedes it. Containment cannot be
proven from recorded data: no parent-observed set of collected tests exists
for either run (the per-test digests described below are live-only, cover only
failed or only passed tests, and are read only for the identical command), the
recorded identifiers come from argv redaction and are
cleared by transport compaction, and a `-k`/`-m` expression or a
parametrization can select differently under another fixture or environment.
Inferring containment from argv is exactly what the rule forbids, so the
exact rerun is the path.

#### Failures caused by a missing environment variable

A test can fail only because a variable, such as a service address, was unset.
An exact rerun replays that environment and fails again, even when the variable
is set on the `--rerun` call, which only prints that it was ignored. Instead, set the
variable on the `run-tests` process and repeat the same command (issue #2268):

```bash
NAME=... agent-loop run-tests -- <same command>
```

Do not put the assignment inside the inner command: that changes the command
identity. Add nothing else to the environment, and never put the value in a
citation.

Such a pass supersedes a live failure in a different environment only when all
of these hold, after every other check (parent observation, command, fixture,
scope, head, tracked tree, stability and chronology) has passed unchanged:

- Every variable recorded for the failure is present with an equal value, and
  at least one variable is new. A changed or removed variable is still rejected
  with `environment identity is different`. A variable recorded as an empty
  string and later set is a changed value.
- The failure exited 1 with at least one failed test, and every test that
  failed is recorded as run and passed in the later run. A test that was
  skipped, deselected (for example through `PYTEST_ADDOPTS`), xfailed or
  xpassed does not count. The rejection reason is `variables were added and the
  failed tests did not all run and pass in the later run`.
- Every added name is a plain identifier, and all the names fit in one caveat.
  Otherwise the failure stays, with `environment identity is different`.

The per-test proof comes from the pytest plugin that `run-tests` already
injects for the worker budget. It writes SHA-256 digests of the failed or
passed test node ids to the private report, and the parent reads them strictly.
Test output and agent text are never parsed for this. The digests stay in
process memory and are never projected, logged, prompted or persisted.

When the digests are missing, malformed, over 50,000 tests or inconsistent with
the exit code, the failure stays with `variables were added and per-test results
are unavailable for one of the runs`. That is always the case for:

- commands that are not a direct pytest run, or that start several sessions;
- worker enforcement `off`, or pluggy older than 1.2;
- timeouts, interruptions and other exit codes;
- any run with a collection error, even one that exits 1 because other tests
  still ran (under pytest-xdist or `--continue-on-collection-errors`), because
  nothing shows that the uncollected part ran later.

When a run's environment differs from an earlier live run of the same command,
`run-tests` (also with `--fixture` or `--rerun`) names the variables on stderr
after the receipt line (issue #2280):

```text
agent-loop: environment differs from earlier run <receipt> of the same command; variable name(s): A, B; values are never shown
```

The orchestrator prints the same line once in its own stderr. At most 16 names
are listed; further names, and names that are not plain identifiers, are only
counted. Values are never shown. The names are not added to PR comments, round
metadata or reviewer prompts, and a new orchestrator process cannot name
variables from runs of an earlier one. The line is a diagnostic: it changes no
verdict, and a pass stays usable as matrix evidence when it only differs from an
earlier run (issue #2290). Such a pass carries the caveat `ran with other
variables than an earlier run of the command; cannot clear a failure restored
after a restart`, which names no variables and has only the effect it states.
Unset the variable and repeat the command if the difference was not intended.

The failed receipt keeps its `failed` outcome and carries `superseded by a run
with added environment variable(s): NAME, ...`. PR comments list it, cited or
not, as `failure superseded by receipt <id>; environment variable(s) added:
<names>`. Values are never recorded. A live pass that a still-open live failure
refused because its environment differs carries the label `effective target
environment differs`, even when the pass repeats the environment of an earlier
run. A labelled pass is not matrix evidence. The clearing pass carries neither
this label nor the caveat above, so it stays usable as matrix evidence and after
a restart, unless a live failure that is still open refused it on environment or
per-test grounds. After a restart the environments and digests are gone, so the
cross-restart rule below decides, refuses every pass that carries the label or
the caveat, and shows its own caveat.

Known limits:

- Adding or changing `--fixture` is not covered. A setup program can change more
  than the environment, so the fixture identity check still refuses the pass,
  and a service that can only be provisioned through a fixture remains a gap.
  When both runs use the same fixture, the rule applies normally.
- A test body that returns early because a variable is set is reported by pytest
  as passed and cannot be detected. The recorded names let reviewers judge that.
- Matrix evidence only accepts runs of the current coder turn and compares
  environments within that turn. Whether a pass that differs from an earlier run
  of the turn is labelled is still decided from every live run of the process, so
  the failure may come from an earlier turn. A refused pass that is the first run
  of its command in its turn has nothing to be compared with there, so it carries
  no label; this gap predates the rule.
- A pass that skipped the failed test becomes usable as matrix evidence once
  another pass has cleared that failure, because only open failures label a pass.

#### Pre-collection launch failures

A direct-pytest run that exits before any test could run (a pytest argument
error such as `unrecognized arguments: -n 0`, or an interpreter without pytest)
says nothing about the change, so a failed receipt for it must not need a
passing rerun of the identical command. The broker and the `run-tests` fallback
therefore classify such a run deterministically, and only from positive
parent-observed provenance:

- **Lifecycle probe.** For a validated launcher (a native Python interpreter
  with `-m pytest`, or a standard generated `pytest` console script whose
  interpreter is native, non-script and not `-I`/`-E`, and that passes a
  preflight import of the probe through the same invocation) the parent injects
  the stdlib-only `_agent_loop_lifecycle_probe` plugin ahead of every other
  plugin and records its private report. The report must show that pytest
  never finished option parsing, that no file matching the resolved
  `python_files` patterns or an explicitly selected path was opened, compiled,
  executed or imported before that point, and a clean closing `final` record.
  Shell shims, trampolines, script interpreters, non-template scripts, `@file`
  and `--pyargs` invocations are not injected or not classified.
- **Independent importability check.** For a `-m pytest` run that exits 1 with
  `No module named pytest`, the parent separately confirms with a short
  `find_spec` run on the same validated interpreter that pytest is absent.
  The launcher bootstrap probe that runs before the target reaches the same
  verdict: a failed bootstrap whose diagnostic ends `No module named pytest` is
  classified only when the parent's own check confirms pytest is absent from the
  validated interpreter. Console scripts must match the generated template
  exactly, an `env` shebang must name the system `env` binary, and
  pathname-style `python_files` patterns are matched like pytest does.
- **Vetoes.** A whole-stream output scan (any collection or result marker, or
  more than 60 lines) and a claimed worker-plugin session can only prevent
  classification; the absence of a marker is never proof.

Anything missing, blocked, corrupt or unreadable fails closed and the run stays
an ordinary authoritative failure. A classified run is recorded as a visible
`launch-failed` row whose first caveat is `pre-collection launch failure; not
evidence`: it is never an authoritative failure, never needs supersession, is
evicted first from the private journal, keeps that status through persistence
and restore, and is labelled `pre-collection launch failure (not evidence)` in
PR comments. It writes no timing or launcher-health memory and the command
keeps its failing exit code. The caveat grants nothing on any other outcome.
The supersession rule above is unchanged for every real failure: only a
parent-observed pass of the same command, scope, tree and environment clears
it. The configured test gate keeps its existing routing. Receipts persisted
before this behaviour carry no probe provenance and are not reclassified. When
the loop stops because the head stayed unchanged while unsuperseded failure
receipts remain, the stop message names them so it is not read as the coder
failing to act.

#### Failures at an obsolete tracked tree

A failure recorded at an earlier tracked tree is history, not an outstanding
obligation (issue #1329). Its environment identity is process-scoped, so once
the tree changes or the process restarts no same-environment pass could ever
supersede it. Every reconcile therefore labels such a failure with
`superseded_by` = `superseded-by-tree-change`; the row stays visible in the
journal and renders in PR comments as `historical failure at an obsolete tree
(not an outstanding obligation)`. Only a failure at the current tracked digest
needs a later parent-observed passing rerun of the same command; reviewers
must not require supersession of historical receipts, but may still require
current-tree evidence on the merits.

The label is applied only to a parent-observed failure (not a pre-collection
launch failure or out-of-checkout context run) that was stably attributed to a
non-empty tracked digest different from the current one, and only when the
current tracked digest is positively known from a complete, stable, clean
snapshot whose head matches the authenticated PR head. It fails closed: an
unknown, incomplete, unstable or dirty snapshot, a head mismatch, a failure
without a stable tracked digest, or equal digests leave the failure blocking.
Base-reproduction rows, recognised at entry by attribution state or claim, are
never labelled, and the existing attribution loops are unchanged. Live and
restored rows are treated alike, so a restored failure without environment
identity at an obsolete digest is historical too. A restart at an unchanged
digest is handled only by the gated rule in
[Failures restored across a restart](#failures-restored-across-a-restart).

The label is re-derived on every reconcile and never trusted as input: each
reconcile clears an earlier tree-change label (genuine receipt supersession is
kept), and the default decode of bounded round evidence drops labels. Bounded
round evidence carries `superseded_by` so that retention evicts superseded and
historical rows before unresolved failures, and only display consumers (PR
comment rendering, the no-progress stop's receipt sentence and canonicalization)
restore it.

#### Failures restored across a restart

Environment identity is process-scoped and is never persisted, so a failure
restored from an earlier run could never meet the live supersession rule
(issue #1633). A later parent-observed pass may supersede such a failure only
through a separate cross-restart rule. Every check below must hold, and a
persisted state or caveat never satisfies one on its own:

- The current tracked tree is positively known: the authenticated current head
  is set, and a complete, stable, clean snapshot with a tracked digest has
  that head.
- Both rows have `current-head` attribution in this reconcile, at the current
  head, stable, at the snapshot's tracked digest, and without untracked input.
  A restored row reaches `current-head` only when its own persisted head and
  stable tracked digest match; an `untracked-input-unverified` row never takes
  part. Restored rows that do not match keep the existing stale and
  tree-change handling, and legacy or broker-failure rows are never refreshed.
- Both rows carry the same `restart_command_digest`, scope and fixture
  identity. Command identity across a restart is this digest, not the display
  command, which redaction rewrites. The broker computes it when it records
  the row, as a length-prefixed SHA-256 over the checkout-relative cwd and the
  raw argv. Its only rewrite substitutes the exact checkout-root string, so the
  same relative command under another worktree root matches, while commands
  that redact identically, differ in dot components or root spelling, or run
  from another subdirectory do not. Rows without a digest fail closed: every row
  persisted before this rule, any argv whose redacted form exceeds the argv
  cap, and any cwd that is not under the exact root string. A fixture path at
  or over the transport bound fails closed too. Head eligibility uses the head
  each row was recorded at, never the head the handoff promotion rewrites; a
  live row whose recorded head is rewritten also loses its digest, so the
  rewritten head cannot make it eligible after a restart.
- The pass carries neither the persisted `effective target environment differs`
  label nor the caveat `ran with other variables than an earlier run of the
  command; cannot clear a failure restored after a restart` (issue #2290). Both
  are ranked so that the caveat cap and repeated transport keep them. To clear
  the failure, repeat the command unchanged: that pass equals its predecessor and
  carries neither.

For a restored parent-observed failure whose stability is explicitly false,
only the failure-side tree attribution, refresh and recorded-head checks above
are waived (#1753). The pass still needs its recorded entry head to equal the
current authenticated head, stable current-head attribution at the positively
known current tracked digest, no untracked input, and either a live identity
or a restored attribution refreshed in this reconcile. The command digest,
fixture, scope, chronology and context checks remain mandatory. A pass with a
known-different environment state or either of the two caveats above is
rejected. Restart recovery follows the existing policy for unavailable
identities; it never claims recovered live environment equivalence.

Stored supersession links are discarded and eligibility is recomputed after
every decode, including for previously cleared unstable failures. An absent
or incompatible pass leaves the failure authoritative. An old passing entry
head, a stripped command digest or an unrefreshed restored pass cannot become
eligible through persistence or a prior supersession link. Stable-failure
and historical-tree handling are unchanged.

The superseded failure, never the pass, carries the visible caveat
`superseded across a restart; environment not compared`. It stays journaled and
renders in PR comments as `failure superseded across a restart by receipt
<id>; environment not compared`. The caveat is derived by each reconcile: a
persisted copy is stripped on input. A live row is never environment-compared
against a restored row, so a live pass whose only same-key predecessors are
restored keeps `not-compared` and its receipt-pass authority. A restored pass
from an earlier run can re-derive the supersession on a later restart. Live
failures keep the live rules above: a pass whose environment changes or removes
a variable, or a restored pass, never supersedes them. Nothing environment-derived and no raw
command token is persisted; the only new persisted field is the 32-hex
`restart_command_digest`, an unkeyed hash in the same exposure class as the
existing per-secret redaction digests.

Durable metadata contains only bounded, sanitized projections: at most 32
detailed observations and 16 KiB, with unresolved failures retained longest.
Receipts cited by the current acquisition are never evicted. When they do not
fit at full size (issue #1995), they are compacted instead of stopping the
handoff: first only diagnostic fields (identifiers, the escaped-process list,
the suite-start reason and a tool identity without a diagnostic) are dropped;
then cited **passing** receipts, largest first, move into a
`cited_receipt_references` list that keeps the receipt id, turn, timestamp,
outcome, provenance, return code and fixture cleanup state. Cited payloads are
sized for their decoded form, whose environment labels are longer, so
publication-time canonicalization never evicts a citation; if it ever would,
publication stops instead. A cited failure,
timeout, interruption or incomplete run always stays a full observation, so
its failure obligation survives the next round and a restart. A reference
renders as `passed (details compacted for transport)`, never as an unknown
citation, but it is display only: it is not reconciliation or supersession
input and not a restored pass, so a restart must re-collect that pass. If even
the compacted form cannot fit, the handoff stops with the cited count, the
full and compacted byte sizes and the cap, so the coder can cite fewer
receipts.
Paths, credentials, DSNs, environment-assignment values, unknown positional
arguments, parametrized identifiers, ANSI/control data, and diagnostics are
redacted or hashed before persistence. Oversized or failed journal/sidecar
capture degrades to explicit incomplete-capture caveats. Evidence is advisory
history for coders and reviewers, including same-head and changed-head resume;
it cannot replace GitHub CI, override configured gates, or turn every
historical intermediate failure into a permanent blocker.

#### Managed receipts and evidence the loop cannot produce

Reviewer prompts treat a managed `agent-loop run-tests` receipt as the
captured form of the exact command it ran (issue #1568). A repository or plan
rule such as "run pytest directly" or "no wrapper" refers to the test command
itself, not to the loop's capture runner, so a receipt is never rejected only
because its outer command is `agent-loop run-tests`. Evidence the loop cannot
produce by construction (a capture of a command run without the capture
runner, a reviewer-side test run when reviewers may not execute commands) is
never blocking: reviewers accept the closest producible form or record the
gap as a non-blocking note for a human, and an accurate coder dispute on that
basis is dispositioned `resolved` or `future`. A missing or failing receipt
the loop can produce keeps the existing rules, and in PR review, human-only
evidence that an approved contract requires at the exact reviewed head still
goes only in `exact_head_evidence_requests`. Planner prompts phrase
verification rows that need captured evidence as
`agent-loop run-tests -- <command>`.

#### Agent-loop executable pin and receipt tool identity

Every agent subprocess (coder, reviewer, repair, planner) resolves the
orchestrator's own install when it runs `agent-loop`, whatever its inherited
`PATH` holds (#1632). The orchestrator installs a private launcher named
`agent-loop` under `<scratch>/agent-loop-exe/<digest>/`. The launcher
re-executes the running interpreter in isolated mode (`-I`) with the
orchestrator's import path frozen, so `PYTHONPATH`, the cwd and user-site
installs cannot select another `coding_review_agent_loop`. Its directory goes
first on each agent's `PATH` (only that directory, so `python` and `pytest`
still resolve as before), and the agent environment carries:

- `AGENT_LOOP_EXECUTABLE`: the absolute launcher path. Scripts and prompts can
  run `"$AGENT_LOOP_EXECUTABLE" run-tests -- <command>` to name the install
  explicitly.

The pin composes with the managed-CI coder `gh` guard; the read-only inspector
keeps its own closed `PATH`. The launcher is also the only run-tests wrapper
the sandboxed coder grant and the rendered invocation guidance use. If it
cannot be installed (for example an unwritable scratch root), agents keep
their inherited `PATH`, a warning is logged, no wrapper is granted or
rendered, and the turn proceeds. At startup, `issue`, `task`, `pr`, `discuss`
and `managed-pr` warn, naming both paths, when the agent-visible `agent-loop`
is not this install, and log an informational line when the inherited `PATH`'s
`agent-loop` is a different file. Neither line blocks the run, and the
preflight writes nothing: the first agent launch installs the launcher.

Each `run-tests` client reports its own tool commit, dirty flag and package
path to the broker through the reserved environment entries
`AGENT_LOOP_RUN_TESTS_TOOL_COMMIT`, `AGENT_LOOP_RUN_TESTS_TOOL_DIRTY` and
`AGENT_LOOP_RUN_TESTS_TOOL_PACKAGE`. The request schema is unchanged. The
broker removes the entries before launching the target and excludes them from
the environment identity. Every brokered observation carries a bounded
`tool_identity` record: the client commit, dirty flag and package digest
beside the orchestrator's, plus a status.

| Status | Meaning |
| --- | --- |
| `match` | Both commits are known and equal (a dirty flag alone never mismatches). |
| `mismatch` | Both commits are known and differ, or a commit is unknown (for example a wheel install) and the package digests differ. |
| `unidentified` | The client sent no identity, as an older install does. |
| `unknown` | Not enough was known to compare. |

A `mismatch` renders `run-tests-tool-mismatch: receipt produced by agent-loop
<client>, orchestrator is <orchestrator>`, naming short commits (with
`dirty`) or package digests. An `unidentified` client renders
`run-tests-tool-unidentified: run-tests client did not report its agent-loop
identity (likely an older install)`. The diagnostic appears beside the
affected receipt in the coder follow-up's receipts section, in the
no-progress stop and in the evidence-stall decision. Raw package paths
appear only in the orchestrator's own log.

The policy is flag, not reject. The broker, not the client, executes the
target, so a flagged receipt stays parent-observed. `tool_identity` never
changes provenance, supersession or the evidence gate. It is unauthenticated
diagnostic data, and historical receipts are never reclassified. Standalone
(broker-less) `run-tests` rows in `test-runtime.json` additionally record
`tool_commit`, `tool_dirty` and `tool_package_digest` and stay
telemetry-unverified.

#### Multi-process fixtures (`run-tests --fixture`)

Some suites need long-lived helper processes, such as a web server, a worker,
a private Redis or an edge proxy. A wrapper script that owns those processes is
an unrecognized launcher, so its runs are never citable. Instead, declare the
helpers in a tracked fixture script and keep the recognized test command as the
inner command:

```bash
agent-loop run-tests --timeout-seconds 600 --fixture scripts/test-fixture.sh -- \
  python -m pytest tests/test_share.py -q
```

**Argv and state contract.** The broker runs `<fixture> setup`, then the
unchanged inner command, then `<fixture> teardown`, all in one broker request.
The inner command runs only after setup exits 0. Teardown is attempted whenever
setup started, including after a setup failure, an inner timeout, an exception
or a broker stop. Setup, the inner command and teardown all see
`AGENT_LOOP_FIXTURE_STATE_DIR`: one private, mode-0700 directory per request,
created by the broker outside the checkout and removed after cleanup. Use it to
pass ports and PID files from the fixture to the tests. A client-supplied value
for this variable is discarded. The fixture is never probed or recorded as a
launcher. Launch integrity, launcher health and runtime timing describe only
the inner command, which still has to be a recognized launcher to be citable.

**Provenance refusals.** Before anything launches, the broker returns an error
frame `fixture refused: <code>` and journals at most a telemetry-unverified
capture-failure row for these codes:

| Code | Cause |
| --- | --- |
| `fixture-outside-checkout`, `fixture-missing` | The path does not resolve inside the assigned checkout. |
| `fixture-symlink`, `fixture-not-regular-file` | A path component is a symlink, or the path is not a regular file. |
| `fixture-untracked`, `fixture-ignored` | The path is not exactly one tracked index entry. |
| `fixture-gitlink`, `fixture-not-executable`, `fixture-unsupported-mode` | The tracked mode is not `100755`. |
| `fixture-modified`, `fixture-not-in-head` | The raw worktree bytes differ from the `HEAD` blob. They are hashed with `git hash-object --no-filters`, so EOL, `ident` or clean/smudge attributes cannot hide a difference. |
| `fixture-tree-dirty` | The tracked tree is not clean, or untracked input is present. |
| `fixture-timeout-below-floor` | The timeout is below 30 s. The CLI also refuses it before dispatch. |
| `fixture-scope-unsupported` | The broker cannot prove that it sees the whole host process table (see below). |

The recorded digest is `<mode>:<HEAD blob id>`. A fixture that edits a tracked
file is caught by the ordinary before and after tree snapshots. Its row is
journaled with unknown attribution after teardown and is never citable.

**Timeout split.** The request deadline is fixed when the broker accepts the
request, after the before snapshot. The teardown bound is
`min(55, max(5, 0.1 × timeout))` seconds, followed by a separate 5 s allowance
for the sweep and the census. The inner deadline is the request deadline minus
that reserve, so the 30 s floor leaves a 5 s teardown bound and a 5 s sweep
allowance. The inner deadline bounds host worker admission, the probes, setup,
the inner watchdog and the output drain. Setup starts only after host
admission, and only when at least 10 s remain before the inner deadline;
otherwise the row is `timed_out` with setup `not-run`. The supervisor gets
absolute monotonic deadlines. Setup is stopped 2.5 s before the inner deadline
so that its termination grace still ends by that deadline. If the supervisor
becomes ready only after that point, setup never starts and the row is
`timed_out` with setup `timed_out`. The supervisor itself rechecks the setup deadline
when it receives the go-ahead, so a late go-ahead never starts setup either.
The inner watchdog fires early enough that the SIGTERM grace, SIGKILL and the
output drain also end by the inner deadline. The same cutoff bounds every
other blocking step: probe and lifecycle-preflight timeouts leave room for
their process-tree cleanup, a held managed-scope child is released only while
its termination allowance still fits and after the launcher identity is
re-checked once more, a directly spawned target is never launched once its
termination allowance no longer fits, the optional pytest import check used
for pre-collection classification is skipped when it cannot fit, worker-budget
cleanup of the target's process group shortens its SIGTERM grace (escalating
straight to SIGKILL when needed) so its kill confirmation ends by the cutoff, and forwarding output to a client that
stopped reading never blocks past the cutoff.
Teardown is bounded so that the sweep allowance still fits before the request
deadline, but it always keeps a positive bound. The broker waits for cleanup
only until the request deadline plus 1 s of reporting slack, then forces
termination. The launcher and
lifecycle probes run after setup, bypass the per-invocation probe cache and
are cut off at the inner deadline. A truncated probe never spawns the target
and journals `timed_out` with `inner_exec=not-attempted`. Any other verdict
that is not `verified` never spawns it either: an unrecognized launcher or
unavailable probe containment is journaled as `launch-failed` with
`inner_exec=not-attempted`, and teardown still runs. If the launcher
identity changes between the post-setup probe and the spawn, the target is not
spawned and the row is a non-citable `launch-failed` row with the caveat
`launcher changed after authentication`. The before and after snapshots run
outside the deadline as declared overhead, so the client's socket bound for a
fixture request is the timeout plus twice the 30 s snapshot cap plus 10 s. The
inner command's worker reservation is held while setup runs; fixture processes
are not counted against the worker budget.

**Supervision and cleanup authority.** A Linux supervisor runs as
`python -I` with `PR_SET_CHILD_SUBREAPER` and `PR_SET_NO_NEW_PRIVS`, so no
fixture descendant can gain another uid through setuid binaries. It reads
phase output in bounded batches. A phase, or a descendant holding its output
pipe, that floods the log can therefore never delay the deadline, the teardown
command or the inventory. It
inventories every descendant while setup runs and before teardown. After
teardown it sweeps the owned tree (SIGTERM, a short wait, SIGKILL, reap).
Cleanup is `confirmed` only when both of these hold:

- the owned tree is empty and every inventoried `(pid, start time)` is gone;
- a census of `/proc`, reading both `stat` and `status` for every
  process, finds no live non-kernel process, of any uid, that the run could
  own and that started at or after the supervisor's start, other than the
  supervisor itself and the owned inventory (attribution rules below). An entry that has already exited and only awaits
  reaping is not a live process and is skipped: both `stat` and the `status`
  `State:` line must report the same zombie or dead state (`Z`, `X` or `x`)
  and `status` must report `Threads: 1`. The `status` state is the single
  character in the second whitespace-separated field of the line keyed by
  exactly `State:` (for example `State:\tZ (zombie)` gives `Z`); any other
  shape, such as a multi-character value, a parenthesised description in that
  position, a missing value or a prefix-only key such as `StateX:`, is
  unparsable and keeps the entry flagged.

A zombie thread-group leader whose other threads are still running
(`Threads:` above 1), an entry with a missing or unparsable `State:` or
`Threads:` line, and an entry whose `stat` and `status` states disagree are
still flagged.

A process can also exit while the census is classifying it. When a flagged
process's cgroup cannot be read, the census reads its `stat` and `status` once
more and drops it only if that exact `(pid, start time)` is gone or has become
a dead entry that the rules above skip. If it is still alive, or its entry is
present but cannot be read, it stays flagged. If a new process has taken the
PID, only the old one is dropped and the new one is classified on its own. As a
result, a leaked process that exits by itself during the census is not
reported (issue #2291).

**Run attribution (issue #1995).** After the broker attaches the supervisor to
the coder cgroup, the supervisor reads its own cgroup-v2 path as the *run
cgroup* and records the broker's `(pid, start time)`. Every in-window process
is then classified:

- `run`: it sits in or below the run cgroup, or its parent chain reaches the
  supervisor, the broker or an owned `(pid, start time)` identity (including a
  child that moved to another cgroup). Identities are always compared with
  the start time, so a recycled PID never counts.
- `undetermined`: anything else, unless a declared scope clears it as
  described under `foreign`. Without a matching declaration this includes work delegated to `systemd-run --user`, a session manager, cron, a
  container shim or any process reparented to PID 1, a process whose nearest
  pre-window ancestor sits in a different cgroup, a local daemon's worker in
  its own cgroup, and any process whose cgroup or ancestry cannot be read
  consistently (an unreadable cgroup file of a process that has not exited, no
  `0::` line, a `..` path, a missing parent, a cycle, an ancestry deeper than
  4096 steps, a parent that started after its child, or an identity that
  changes while it is read).
- `foreign`: nothing outside the run is foreign by structure alone. A process
  is foreign only when its cgroup matches an operator-declared foreign scope
  and one of two rules clears it. Which rule applies depends on where the
  process sits relative to the run user's own part of the cgroup tree,
  `/user.slice/user-UID.slice`, where UID is the user the run executes as:
  - *Outside that part* (issue #2293), for example a system service or another
    user's container: the declaration is enough when the parent chain is
    complete up to init and never touches the run, and a second read finds the
    same cgroup, start time and parent. The parent may be PID 1 or a container
    shim. An unprivileged run cannot move a process out of its own part by
    itself.
  - *Inside that part*, for example a tmux scope or a user service: every
    in-window ancestor must share the cgroup, the nearest pre-window ancestor
    must not be PID 1 and must share it too, and every identity of that chain
    must be re-read unchanged after its cgroup was read. A process reparented
    to PID 1 there stays `undetermined` even when a pattern matches it.

  The second rule also decides everywhere when the first one cannot be used:
  the run executes as root or its user IDs differ, the run's own cgroup is
  outside `/user.slice/user-UID.slice` (for example when agent-loop runs from a
  system service), or the parent chain is incomplete. A process that changes
  between the two reads of the first rule is cleared by neither rule: it is
  `run` if it is now in the run cgroup, and `undetermined` otherwise.

`run` and `undetermined` processes yield `cleanup=escaped`; they are printed
to stderr with their PIDs, uids, command names, cgroups and attribution, and
recorded (bounded) on the fixture record. Foreign processes are listed as
`foreign process (declared foreign scope)` diagnostics and never change
cleanup. These diagnostics, the foreign-scope warnings below and a hint to
declare a scope when undetermined processes remain travel in the broker's
response beside the fixture record (never inside it) and `run-tests` prints
them as `agent-loop fixture:` lines. No flagged or foreign process is killed.

An ordinary `--fixture` run and a `--rerun` print the same lines (issue #2292).
The first 8 escaped processes each get one line, and a second one when a scope
would clear them:

```text
agent-loop fixture: escaped process pid=4242 uid=1000 comm=sleep attribution=undetermined reason=external-unscoped (no declared foreign scope covers it) cgroup=/user.slice/user-1000.slice/user@1000.service/tmux-spawn-6c3e.scope
agent-loop fixture: suggested scope for pid 4242: --fixture-foreign-scope '/user.slice/user-1000.slice/user@1000.service/tmux-spawn-*.scope' (operator option on the orchestrator command)
```

`reason` says why the process could not be proved unrelated. `cgroup` is the
full unified path. The output is limited to 24 lines of 480 bytes, and anything
left out is stated: a cgroup that does not fit ends with `[cgroup cut short;
read /proc/PID/cgroup]`, a pattern that does not fit is only said to exist, and
omitted processes and lines are counted. When scopes are declared and
undetermined processes remain, a `for information` line names the declared
patterns that matched no flagged or foreign process. That is not an error: the
pattern may have had nothing to match in this run. The lines are diagnostic
only and are not stored.

When the run cgroup or the broker identity cannot be read (for example without
cgroup v2) the census stays host-wide: every in-window process is flagged as
before and nothing is foreign. An unreadable `/proc` entry, a census that
exceeds its bound (including during classification, which never returns a
partial result), or a host-authority check that fails again at census time
yields `cleanup=unconfirmed`. Both states are never citable.

**Declaring foreign scopes.** On a shared host, other sessions' long-lived
processes that start during the window are `undetermined` until the operator
declares their scope. Declare it on the orchestrator command (`issue`, `task`,
`pr`, `managed-pr`, `discuss`), never on `run-tests`.

Do not copy a path from this page, because the layout differs between hosts.
Use the pattern that `run-tests` suggests, or copy the `cgroup=` path it prints
for the process. For a process that is still running you can also read
`/proc/PID/cgroup` and drop the leading `0::`. On some hosts a tmux scope sits
under `app.slice`, on others directly under `user@UID.service`:

```bash
# Scope under app.slice:
agent-loop pr 123 --fixture-foreign-scope '/user.slice/user-1000.slice/user@1000.service/app.slice/tmux-spawn-*.scope'
# Scope directly under user@UID.service:
agent-loop pr 123 --fixture-foreign-scope '/user.slice/user-1000.slice/user@1000.service/tmux-spawn-*.scope'
```

`--fixture-foreign-scope GLOB` is repeatable and is matched with `fnmatch`
against the full unified cgroup path. It reaches the test broker from the
parent's configuration only; a `run-tests` client request, its environment
and the fixture can never supply or widen it. At supervisor start a pattern
that matches a strict ancestor of the run cgroup (for example
`.../app.slice`) is discarded with a warning, because it would cover the
run's own subtree. A pattern that matches the run cgroup itself is kept with
a warning: run attribution always wins, so when the loop itself runs in a
`tmux-spawn-A.scope` without managed containment, a sibling session in
`tmux-spawn-B.scope` is foreign while a leak left in `tmux-spawn-A.scope` is
still `escaped` as `run`. Declaring a scope asserts that nothing the run asks
for executes in it: do not declare a tmux scope when the fixture itself uses
tmux, or a service scope the fixture delegates to.

A system service or another user's containers can be declared the same way:

```bash
# One system service:
agent-loop pr 123 --fixture-foreign-scope '/system.slice/packagekit.service'
# Everything that belongs to user 1001:
agent-loop pr 123 --fixture-foreign-scope '/user.slice/user-1001.slice/*'
```

For these scopes the declaration replaces the ancestor proof, so the check
gives something up: if the fixture asks a declared service to start something
and leaves it running, the leak is **not reported**. Do not declare a service or
container scope that the fixture itself uses. That includes indirect use, such
as containers started through a system-wide container daemon, cron jobs, or
commands run through `sudo` as another user. A process that descends from the
run is still `run`, whatever is declared.

A system container usually has a cgroup of its own, such as
`/system.slice/docker-ID.scope`, so its exact path does not match the next
container. Write a wider pattern such as `/system.slice/docker-*.scope` only
when the fixture does not use that container daemon. Avoid `/system.slice/*`,
which covers every system service. There is no default list of unrelated
services or users.

**Census-limited passes.** When the only problem with a fixture run is
escaped processes the census cannot attribute, and each sits in a cgroup
outside the run with no structural tie to it (`external-unscoped`), the
receipt keeps outcome `passed` but is marked census-limited. This applies only
when the inner command, setup and teardown all exited 0, the run cgroup was
readable and the escaped list is complete. A census-limited receipt is still
not citable and never supersedes a failure. `run-tests` says so in an
`agent-loop fixture: this receipt is census-limited` line, and a `--rerun` then
omits its citation advice. Its risk-matrix row is reported as
`census-limited-execution` with the receipt id, and the PR loop stops for a
human decision at the first review where such rows are the only remaining
blockers, instead of waiting for `--no-progress-rounds`. The stop names each
escaped process (`comm`, `pid`, `ppid`, cgroup) and a suggested
`--fixture-foreign-scope`. Inside the run user's own part of the cgroup tree, a
generalized `<prefix>-*.scope` pattern is suggested when it would survive the
start-up scope checks, and otherwise the exact cgroup. Outside it, the
suggestion is `/user.slice/user-N.slice/*` for another user's process and the
exact cgroup for anything else; a scope name such as `docker-ID.scope` is never
generalized there. Every suggestion is checked by dry run against the escape's
own cgroup with the same rules as a declared scope, and a process that changes
during that check gets none. Before declaring a suggested service or container
scope, make sure that the fixture does not use it.
Declare the scope, waive the rows, or stop the other processes, then rerun the
same command. A process whose ownership cannot be proved structurally (an
unreadable cgroup, an incomplete ancestry, or a tie to the run) stays a plain
`escaped` failure.

While the head and tracked tree are unchanged, a coder follow-up that cites no
new receipts keeps the prior turn's verified and census-limited rows (shown
with the informational `carried-forward-claim` diagnostic) instead of
reporting them missing. Any unsuperseded failed or timed-out receipt in the
journal, including one captured during a semantic-correction turn, blocks the
carry, even when that correction turn failed or returned an invalid response.
A row the follow-up tried to re-claim is never carried, even if that claim was
dropped as malformed and a later semantic correction left the row out.

The cleanup authority covers the local host's process table. Work requested
from a daemon on another machine over the network is outside it.

**Host gate.** `--fixture` is refused with `fixture-scope-unsupported` unless
the broker proves all of the following with checks an unprivileged process can
make. It never reads `/proc/1/ns`.

1. `/proc/self/ns/pid` has the initial PID namespace inode (`0xEFFFFFFC`) on
   the nsfs device.
2. `NS_GET_PARENT` fails with `EPERM`.
3. `/proc/self/stat` names the caller's own PID.
4. The `/proc` mount is `proc` without `hidepid` or `subset=pid`.
5. `PR_SET_CHILD_SUBREAPER` is available and `/proc/1/stat` is readable.

Containers, nested `unshare --pid --mount-proc` environments and hidepid hosts
are therefore refused before setup, even when their local PID 1 is readable
and `NSpid` has a single entry.

**Observation and citation.** A fixture row's observation, the broker
response, the public projection and bounded round evidence carry an optional
`fixture` record: the path, the digest, the setup and teardown statuses and
durations, the sha256 digests of their bounded and redacted log tails (a phase
that ran with no output still gets the digest of the empty tail; a phase that
never started gets none), the
cleanup state, and inventoried, swept and escaped counts. The redacted log
excerpts stay in the private journal row only. Fixture-less rows have no
`fixture` key. The observation key and the runtime-memory timing cohort include
the fixture identity (path and digest), so a fixture run never supersedes, or
is superseded by, a run with another fixture or none. A malformed persisted
record decodes as `cleanup=unconfirmed` with the caveat
`fixture record unreadable`. A fixture row is `verified` only when setup and
teardown exited 0, cleanup is `confirmed`, and every ordinary launch-integrity
and attribution check passes. Otherwise:

| Event | Journaled row |
| --- | --- |
| Setup fails or hits its bound | `failed`, `inner_exec=not-attempted`, caveat `fixture setup failed` |
| Inner pass, then teardown fails | `failed`, caveat `fixture teardown failed` |
| Inner pass, cleanup escaped or unconfirmed | `failed`, caveat `fixture cleanup escaped` or `fixture cleanup unconfirmed` |
| Inner timeout | `timed_out` |
| Broker stop after the supervisor launched | `interrupted`, attribution `unattributed: broker shutdown`; the client receives the cancelled frame |

On a broker stop, a running setup is interrupted and teardown runs. Each
supervisor gets its reserve before it and every inventoried PID are killed.

**Client behaviour and exit codes.** `--fixture` needs a non-empty inner
command and cannot be combined with `--preflight`. It never falls back to a
local run. With no broker, or when connecting or sending fails before the
request frame is fully written, the client prints
`agent-loop: --fixture requires the test broker; nothing was run (not evidence)`
and exits 1. When the response is lost after dispatch, it prints
`agent-loop: broker result unknown after dispatch; the broker owns this fixture run, its teardown and its journal; not retried locally (not evidence)`
and exits 1. Neither case records runtime memory or launcher health. On a
result, one stderr line reports `setup=… teardown=… cleanup=…`. The exit code
is 0 only when the outcome is `passed`, setup, the inner command and teardown
all exited 0, cleanup is `confirmed`, and the reply is a result frame.
Otherwise it is the first that applies:

| Rule | Exit code |
| --- | --- |
| Outcome `interrupted` or `cancelled`, or a cancelled frame | 130 |
| Numeric non-zero setup status | that status |
| Setup `timed_out` | 124 |
| Setup `not-run` or `cancelled`, or `inner_exec=not-attempted` | 1 |
| Non-zero inner return code; inner timeout without one | that code; 124 |
| Numeric non-zero teardown status; teardown `timed_out` | that status; 124 |
| Cleanup other than `confirmed` | 1 |
| Anything else | 1 |

#### Semantic matrix claims and derived evidence

When an approved plan has an applicable risk matrix, implementation and
follow-up responses submit only bounded `risk_test_matrix_claims`. Each claim
uses an approved `row_id`, one or more opaque `execution_ref` selectors from
the current broker turn, actual test identifiers and locations, semantic
workflow/outcome/forbidden-effect assertions, and optional caveats. Selectors
are unique to the live invocation and repeated commands receive different
selectors; they are not receipt IDs and are never durable authority.

After the issue PR is authenticated at its exact pushed head, or after a
follow-up head is fetched and reconciled, the orchestrator's shared builder
derives the canonical `risk_test_matrix_evidence`. It supplies the approved
matrix identity and rows, deterministic ordering, receipt citations, and
statuses from the closed selector catalog plus the complete authoritative
journal. Only an authoritative passing observation bound to the current
invocation and exact eventual head/tree can verify a row. Failed, timed-out,
stale, cross-turn, wrong-tree, unbound, and restart-limited observations stay
uncited with explicit non-verified caveats; a passing subset cannot erase an
unsuperseded broader failure. Every enforceable row is retained, while
not-applicable rows create no coder obligation.

The same pass records a structured capture classification for every
enforceable row (#1325), built beside the diagnostics from each selected
observation's outcome, launch integrity, head/tree attribution and capture
completeness, never from diagnostic codes. A row is `capture-limited` only when
its claim is complete and every selected observation is an incomplete,
interrupted, launch-failed or overlap-rejected run, a pass that is not an
authoritative receipt, an authoritative pass without a receipt ID, or an
unknown, cross-turn or dropped selector (an empty selection also qualifies).
An authoritative failed or timed-out observation, head, tree or checkout
mismatch, an unsuperseded parent-observed failed or timed-out journal entry, a
semantic-claim defect, a selected pass whose only launch defect is
`suite_start=unknown` (disqualifier `suite-start-unverified`, #1659: the coder
can capture it as a pytest test, so it is never auto-converted to a human
obligation), or a verified row makes it `not-capture-limited`. The
classification is persisted on each coder record as
`risk_test_matrix_capture_classification`, bound to that record's head and
evidence identity.

Canonical rows carry provenance. A row verified by receipts is
`tool-captured`, and that payload is byte-identical to the earlier shape (the
`evidence_source` key is emitted only for operator-signed rows, and a payload
without it decodes as `tool-captured`). An `operator-signed` row is produced
only by the orchestrator's overlay from an admitted signed-evidence reference
for the row, matrix identity and current head; it is verified without
receipts. The persisted coder evidence is never rewritten: the overlay is
applied for the stall classification, reviewer context, and public comments.
Agents can never emit `evidence_source` or `signed_evidence_reference`: in a
semantic claim they are reserved authority keys that reject the response, and
canonical-evidence parsing refuses either key unless the caller supplies
trusted references, which then must match the row, matrix and expected head.

The derived object and bounded diagnostics are carried through public comments,
review context, round metadata, retry, and idempotent replay. Execution
selectors are not persisted as receipt authority. Missing or malformed claims
trigger bounded semantic correction that preserves the committed work and
authenticated PR; it never asks a model to recreate rows, identities, receipts,
mappings, statuses, or an evidence envelope. If correction is exhausted or a
head race occurs, the same PR remains resumable with complete non-verified
evidence. Planned tests and unverified command text remain non-evidence.

The claim-row keys come from one machine-owned schema: `row_id`,
`execution_refs`, the five semantic facts (`test_identifiers`,
`test_locations`, `workflow_path_claim`, `outcome_assertions`,
`forbidden_effect_assertions`), and optional `caveats`. The fresh
implementation prompt, the follow-up prompt, the post-authentication correction
prompt, and every re-ask show the same key list and complete example row. Before
authentication, a claim whose semantic facts are missing, `null`, or empty
(including a blank `workflow_path_claim`) is accepted rather than rejecting the
whole envelope, so an otherwise valid pushed PR still reaches authentication and
handoff. After authentication such a row is recorded as unverified with empty
facts (never the approved row's planned text), carries an
`incomplete-semantic-claim` diagnostic naming the missing fields, and triggers
the single bounded correction continuation. A correction that is still
incomplete leaves the row unverified; there is no second correction.

Each fact list is bounded to twelve items. A longer list is a claim defect
rather than an envelope defect (#913): the first twelve entries are retained,
the claim gains one bounded caveat naming every truncated field and how many
items it listed, and after authentication the row is unverified with a
`truncated-semantic-claim` diagnostic naming those fields, which triggers the
same single bounded correction continuation. The shared claim schema text
states the bound on every producer surface, so coverage that does not fit in
one row should be split across additional approved rows.

`execution_refs` must be the opaque selectors printed by `agent-loop run-tests`
in the same turn. Tests run directly, outside the wrapper, belong in `tests_run`
only and cannot verify a row; with no selector, omit the claim rather than
inventing one. Refs that cannot resolve to a current-turn handle are a claim
defect, not an envelope defect (#859). Command strings, cross-turn or restored
handles, and refs between 1,024 and 16,384 bytes are dropped before
authentication. The claim keeps its facts and gains one bounded caveat naming
the dropped refs (sanitized and truncated). After authentication each dropped
ref yields an `unknown-execution-ref` diagnostic, the row is unverified with no
citations, and the same single correction continuation runs. The same dropped
command string may appear in several rows.

One admissible selector may also appear in several rows (#865): a single
wrapper run commonly executes the tests for more than one row, and each row is
still verified only on its own semantic facts and the shared passing receipt.
Within one claim a selector may be listed at most once.

Other claim-scope defects drop only the offending claim before authentication
(#926, #927). Each dropped claim keeps one bounded parse-degradation record,
and after authentication it yields a `degraded-row-claim` diagnostic while the
row reads `missing`. The dropped defects are:

- a missing, malformed, mistyped, unapproved, or duplicated `row_id`;
- a claim that is not a JSON object, or a `risk_test_matrix_claims` value that
  is not an array, which keeps no claim;
- a missing, empty, or ill-typed `execution_refs` (#855), or an admissible
  selector listed twice within one claim;
- an unknown key, or an ill-typed, duplicated, or over-bound fact;
- without an execution catalog, a selector over the 1,024-byte field bound;
- an `execution_refs` list longer than eight is not rejected (#1300): it is
  de-duplicated and trimmed to its first eight distinct selectors, with a
  caveat naming the dropped ones. The trim also runs before authority checks
  when the claim is dropped for a mistyped item, so selectors past the bound
  are never evaluated. The discarded raw occurrences are still bounded by the
  dropped-value cap. A selector repeated within a list of eight or fewer still
  drops the claim. Dropped selectors are never cited, but an unsuperseded
  journal failure among them still makes the row incomplete.

When one claim has several defects, exactly one record is kept, and the
row-ID rules win.

These cases still reject the envelope, because they forge or decide execution
authority or are unbounded input:

- a claim key that names orchestrator-owned verification authority: `status`,
  `evidence_citations`, `receipt_id`, `command`, or `claim`;
- more than 24 claims or 16 caveats, any value over the
  16,384-byte hard cap, or a dropped value whose compact JSON exceeds that
  bound;
- a colliding catalog;
- an in-catalog selector that is not a passing parent-observed observation, or
  whose supplied launch-integrity state is failing or unknown (wrapper
  bootstrap, inner exec, and suite start must all be authoritative). It is a
  real broker handle, so selecting it is an authority decision, not a format
  defect. The exception (#1659) is a passing parent-observed selector whose
  only launch defect is `suite_start=unknown`: it does not reject the
  response, and post-authentication derivation leaves the row unverified with
  an `inadmissible-execution` diagnostic naming the citable runners;
- legacy canonical evidence fields in a fresh response.

A malformed `test_observations` citation in a follow-up or implementation
result is dropped with its own record, and the round summary lists every
dropped citation. More than eight malformed citations reject the response.

A wrongly shaped `test_observations` field is fixed before anything is dropped
(#1626):

- A string that holds a JSON array is decoded and used as that array. The
  round summary shows one `citations-decoded-from-string` line ahead of any
  drop records.
- In a fresh follow-up or implementation, a value that is still not an array
  (prose, an object, a number), or more than eight malformed citations, is
  re-asked to the same coder first, with the validator message.
- If the re-asks still return a non-array value, it falls back to the single
  field drop, recorded with the historical rule `test_observations is not a
  JSON array; format repair was attempted and did not produce one; no citation
  is kept`. No agent retry is spent. More than eight malformed citations still
  reject the response.
- Resumed runs and other re-parses of responses that were already posted keep
  the earlier drop record and never become fatal.

Catalog collisions and non-passing or non-authoritative in-catalog selectors
cannot be fixed by reformatting. They go back to the same coder through the
shared same-agent re-ask budget (#2066): a non-passing selector, missing launch
integrity or an outside-checkout receipt command gets the fresh-evidence
re-ask, which asks the coder to rerun the covering test through the wrapper,
and any other cause gets the resend-only re-ask. The same applies when the
rejection appears only after envelope normalization. No other model runs. When
both re-asks are spent, the run reports `Failure category:
semantic-evidence-rejection` with the selector named (#990, #999).

A PR review that leaves a carried prior item without a disposition is missing a
judgement, not a format, so only the reviewer can supply it. The same reviewer
is re-asked within the same worker, with the same frozen prompt and session
plus a short note naming the omitted item IDs, under the existing round
publication barrier. The re-ask uses the shared same-agent re-ask budget (at
most two per turn, #2066), neither the retry budget nor the Antigravity model
fallback. An omission that survives both re-asks stops as before (#1167).
A disposition for an ID that is not carried never counts toward a carried
item: it is dropped (#2100), so the carried item is still reported missing.

The same re-ask covers a required reviewer judgement field. When a fresh
`plan_review` or `pr_review` has an absent, null, blank, non-string, or
out-of-enum `architecture_impact.status` and that is the only defect in the
assessment, the same reviewer is re-asked once with the frozen prompt and
session plus a note naming the field and its allowed values
(`changed | unchanged`). It shares the same two-re-ask budget with every
other validation failure of the turn. After the budget is spent the turn ends
as a reviewer failure: no model other than the reviewer supplies the
reviewer's decision. Malformed structure is re-asked the same way, and
near-miss aliases still normalize or degrade as before (#1185).

#### Risk-matrix coverage map (#1290)

For an applicable matrix the approved-plan implementation prompt renders every
enforceable row as a checklist item (row ID, behaviour, required level, proposed
location, forbidden side effects); read-only pending rows keep their one-line
form and are labelled as outside the turn's checklist. Plans with no,
not-applicable, or unavailable matrices are unaffected: their prompts, parsing,
and round comments are unchanged.

Claims may declare `test_level` (`unit`, `integration`, or `workflow`; invalid
values degrade to undeclared with a caveat) and a response may carry an optional
top-level `risk_test_matrix_coverage_gaps` array of `{row_id, reason,
proposed_correction}` objects for a row that genuinely cannot be tested as
specified. Malformed, unknown-row, and duplicate gap entries are dropped with
parse-degradation records, never rejecting the envelope. Neither field is
persisted as authority, and a re-ask must resend both unchanged unless the
validator message requires a change.

`risk_coverage_map.py` is a pure completeness check, distinct from canonical
evidence. The required level is classified from the row's free-text
`proposed_test_level` by keyword precedence: workflow (`workflow`, `orchestrat`,
`end-to-end`, `e2e`), then integration, then unit (`unit`, `protocol`, `parser`,
`helper`), otherwise unclassified (completeness and path checks only). The
deficiency codes, in matrix-row order, are `missing-row`, `ambiguous` (claimed
and gapped), `missing-test-reference`, `missing-assertion-claim`,
`nonexistent-test-path`, `no-test-file-path`, `missing-level`, and
`under-level`. Every `test_locations` entry and every `path::name` identifier
must name a committed file. An identifier without `::` may be a bare test title,
as `node --test` and Playwright use, so it is never reported as a missing file.
A claim with only such identifiers gets `no-test-file-path`, unless one of them
is itself the path of a committed file: add the test file to `test_locations`
(issue #2280). A declared gap
satisfies its row. Every probe for one assessment is pinned to one resolved
commit SHA via `git ls-tree` and accepts only regular-file blobs (mode 100644 or
100755); directories, symlinks, gitlinks, and uncommitted files do not exist.
The check never runs tests and does not judge whether a cited test exercises its
row: it guarantees completeness and well-formedness only, and that semantic
accuracy stays with the reviewer.

The gate runs once, after `run_validated_agent` has accepted the implementation
response through any acceptance path (normal, envelope normalization, a same-agent
re-ask, an authoritative artifact, completion recovery) and after the reported PR has
passed every read-only identity, managed-CI authorization, issue-reference, and
closing-contract guard, but before any publication. It assesses the PR's pushed
head, so a locally committed but unpushed test is a deficiency. On deficiencies
the coder is re-asked exactly once in the same session, with the frozen prompt
plus a section naming the deficient rows and codes. This re-ask is separate from
the same-agent re-ask budget and does not consume `agent_max_retries`. A same-PR response is adopted; a null-PR, clarification,
different-PR, or recoverably failed re-ask is discarded and the first response is
kept. After the re-ask returns, the PR is refreshed and its read-only guards
re-run before authorization and handoff records are published, so no record binds
a pre-re-ask head. A map that is still incomplete does not fail the run.

After post-authentication semantic correction a final assessment is recomputed
from the final claims and the original gaps against the authenticated PR head
(unverified, never complete, when that commit is not available locally) and
rendered as a `### Risk-matrix coverage map` section in the implementation
round comment, and reaches the first reviewer through the round's coder
context. Coder follow-up round comments carry the same section computed at the
follow-up head, with no coverage re-ask on follow-ups. The section is display
only: persisted round metadata and canonical evidence schemas do not change.

Broader handoff atomicity for other envelope failures after a PR is pushed is
owned by #827 and #828.

Fix a GitHub issue:

```bash
agent-loop issue 56 --repo OWNER/REPO
```

Issue mode includes the issue title, body, and comments in the coder prompt and
issue-origin review prompts. Comments are ordered oldest to newest so later
discussion can refine or supersede the original body.

The issue implementation coder uses the structured `issue_implementation`
contract. It reports a non-blank summary, a positive `pr_number` or `null`, an
exact signed-human-requirement disposition ledger, and optional `tests_run`
command strings. The orchestrator validates supplied commands inside the
assigned checkout. A null-PR result is posted as a readable issue-level
terminal comment and stops before PR operations. If a signed requirement is
blocked after a PR was opened (for example a human-only step), the coder keeps
the real positive `pr_number` and marks the requirement `blocked` with a
concrete reason. The run hands off to the PR loop as usual, and the blocked
requirement is carried to review as the human-requirements acknowledgement
item with the coder's reason. An invalid ledger (missing or unknown
requirement IDs) still stops before handoff. Accepted created-PR results are rendered for GitHub and retain the
raw structured payload in round metadata so resume can restore the typed result.

Run issue mode as plan-first discussion before implementation:

```bash
agent-loop issue 56 --repo OWNER/REPO --plan-first
```

With `--plan-first`, the coder writes an implementation plan without editing
code, pushing a branch, or opening a PR. Reviewers critique that plan on the
issue using `AGENT_PLAN_STATE` markers until every reviewer approves in the
same planning round. Plan reviews use explicit sections:

```md
### Blocking plan issues
### Same-plan follow-ups
### Future follow-ups
### Implementation notes (non-blocking; for the implementer)
```

### Implementation notes

Plan reviewers may list non-blocking `implementation_notes` (#2145). A
finding qualifies only if it is in scope under the blocking-scope criteria,
needs no change to the plan's design, steps or acceptance criteria, and would
be found anyway by building the change or running the tests: an exact-list
or inventory update in a test or fixture, a snapshot or golden-file refresh,
or another file that must change in step with one the plan names. A plan need
not enumerate every such file. Design, correctness, requirement coverage and
risk concerns still go in `blocking_plan_issues` or `same_plan_followups`;
when in doubt, the finding blocks.

- Notes never block. A review with only notes may be `approved`, and notes are
  allowed in blocking reviews too. They are not carried items and do not make
  the planner revise the plan.
- Each review keeps at most 10 notes of at most 1000 characters; extras are
  dropped or truncated with a logged degradation, never a rejection.
- On approval the orchestrator collects the notes of every round in the
  approved planning scope, de-duplicated with merged reviewer attribution and
  bounded to 20 notes and 6000 characters. The plan approval comment lists
  them. They are never filed as issues, even with `--approved-followups issue`.
- The implementer and the PR reviewers receive the same bounded
  `Implementation notes from plan review` section as non-binding context,
  including after a PR-loop restart. A note the implementer did not address is
  an ordinary PR review finding, not an automatic block.
- A direct-implementation child of a staged plan receives its parent plan's
  notes, labeled with their origin; a child that runs its own plan review sees
  only its own notes.
- When identical plan text is reapproved in a new planning scope (after an
  issue edit or `--reopen-approved-plan`), the original announcement is not
  repeated; one notes-only supplement lists the current scope's notes.
- If the plan history cannot be authenticated, the section says the notes are
  unavailable and why; the run continues.
- Older plan review records without notes read as an empty list.

### Persisted planning-validation diagnostics

An exhausted deterministic validator failure is represented by a bounded
planning-validation audit record, not by rewriting the rejected plan into
canonical state. The immutable record carries only pre-post values: issue and
repository, planning generation, target coder round, prior plan subject when
revising, contract versions, expected producer login and immutable ID, failure
attempt, candidate digest, category, and a sanitized diagnostic. The diagnostic
is capped at 4096 characters, including the truncation suffix, and excludes
candidate bodies, provider output, credentials, environment data, and active
reserved syntax.

The issue API response and live recovery provide a separate transport wrapper
with the numeric comment ID, authoritative creation time, exact live body, and
producer identity. The writer verifies those fields against one invocation-
scoped authenticated actor before accepting the record. On a later run, each
wrapper is checked again; same-context records select the unique highest
payload attempt, never the newest timestamp or comment. Duplicate transport
objects are deduplicated, conflicting highest attempts fail closed, and stale
or actor-mismatched records cannot constrain planning.

The selected diagnostic is rendered as a clearly labeled trusted orchestration
correction block in fresh, full-revision, compact-revision, and parallel-review
planner prompts. It is not issue prose, reviewer feedback, or a signed human
requirement, and validation remains authoritative. A verified canonical coder
plan comment semantically supersedes matching diagnostics; history is never
deleted or edited. A failed diagnostic write preserves the original validator
cause and adds only a bounded not-persisted note. Non-deterministic provider,
timeout, quota, marker-safety, and containment failures do not create this
record.

If earlier blocking or same-plan items are still open, reviewers encode prior
item dispositions in the JSON `prior_plan_item_dispositions` array using
`"resolved"`, `"blocking"`, `"same-plan"`, or `"future"` (with a `"note"`).
The orchestrator renders a `### Prior unresolved plan item dispositions` section
in the public GitHub comment; reviewers do not add that section themselves. Use
`"same-plan"` for required current-plan refinements. `"future"` dispositions and
new `future_followups` are accepted in both approved and blocking plan reviews
(#1389): a blocking review may park off-scope hardening there instead of
blocking on it. Future items never become planner work; they stay in the plan
ledger and are reconciled with the final approved plan instead of reopening
planning. Plan reviewers also put a finding that is in scope but satisfiable
within the current plan's design (a small addition with no new mechanism) in
`same_plan_followups` rather than `blocking_plan_issues`; step-back and stall
counting is unchanged. In `--approved-followups=issue` and `fix-and-issue` modes,
when implementation will continue after approval, plan-stage future follow-ups
are filed as separate issues before implementation starts. Future follow-ups
are only for independent later work that survives the merge of this change;
advice for the implementer goes in implementation notes, and a planning future
follow-up whose normalized text matches an implementation note delivered by the
same approval is listed as delivered and not filed (#2192). If implementation
continues but issue filing is disabled, they are summarized inline with a note
that they are not carried into PR review. Planning `item-*` IDs visible in issue
history are not PR prior review items unless they appear in the active PR
unresolved-item ledger. By default the loop posts an approved consensus summary
to the issue and stops without filing follow-up issues. Add
`--implement-after-approval` to continue into the normal
implementation and PR review loop using the approved plan:

```bash
agent-loop issue 56 --repo OWNER/REPO --plan-first --implement-after-approval
```

For larger plans, choose the post-approval behavior explicitly with
`--plan-execution-mode`:

```bash
agent-loop issue 56 --repo OWNER/REPO --plan-first --plan-execution-mode plan-only
agent-loop issue 56 --repo OWNER/REPO --plan-first --plan-execution-mode decompose-only
agent-loop issue 56 --repo OWNER/REPO --plan-first --plan-execution-mode implement-one-shot
agent-loop issue 56 --repo OWNER/REPO --plan-first --plan-execution-mode implement-by-phase
agent-loop issue 56 --repo OWNER/REPO --plan-first --plan-execution-mode auto
```

The modes are:

- `plan-only`: post the approved plan summary and stop. This is the default.
  It cannot satisfy the phased-delivery guard for a **staged** plan, because
  approval creates no tracked child issues. For work that may be staged use
  `decompose-only`, the review-before-implementation mode: it creates tracked
  stage issues and implements nothing. See "Staged plans under plan-only and
  implement-one-shot" below.
- `decompose-only`: use typed `child_stages` directly when present; otherwise
  ask the coder to decompose the approved plan. Create one child issue per
  selected phase, post a parent summary, and stop. Typed stages are the
  approved plan's remainder; its primary scope remains owned by the parent.
- `implement-one-shot`: keep the existing post-approval implementation handoff.
  This is also what `--implement-after-approval` selects for compatibility.
- `implement-by-phase`: create/link every phase issue, then implement the
  *current* phase - the first phase that is not yet complete - and stop after
  that PR review loop. A parent rerun advances: once a phase's child issue is
  closed and its canonical implementation PR is merged, the next rerun
  dispatches the following phase with its own `phase_index` and handoff record.
  While a phase's child is still open the rerun names it and prints the exact
  command to resume it. Once every phase is complete the rerun reports a
  terminal state instead - one line per stage, plus any retained-parent and
  final-integration obligations - and dispatches nothing. The same terminal
  state is also written back to the parent as a completion comment
  (`AGENT_PLAN_STAGED_COMPLETION`) naming each stage, its child issue, and its
  merged PR and merge commit, so the parent's newest record no longer announces
  the last dispatched phase. The child run whose auto-merge delivers the last
  phase writes it immediately; otherwise the next parent rerun does. It is
  written once per plan identity: an existing record counts only when it was
  authored by the authenticated GitHub actor (login and immutable user ID) and
  records exactly the delivered stages. Existing records are looked up in the
  parent's complete REST comment history, which carries the numeric author ID
  and older comments the `gh issue view` projection omits. Nothing is posted
  while any merge commit or that history is unreadable, so a later run can
  still write the complete record. It
  states that agent-loop leaves the parent open for the operator to verify and
  close. Completion evidence
  is authenticated: a closed child whose PR evidence is missing, unreadable or
  unmerged, an open child whose canonical PR is closed without merging, and a handoff
  recorded for a later phase while an earlier one is incomplete all stop the run
  with a diagnostic rather than skipping or re-dispatching a phase.
  Staged-parent resume also repairs a child GitHub left open after its
  authenticated canonical PR merged into the live default branch. It verifies
  the same-repository merge, recorded-base agreement, affirmative child-closing
  reference in the live PR body and merge commit, then closes the child as
  completed with a comment naming the PR and full merge SHA. Only confirmed
  closure allows advancement; unreadable evidence or failed closure stops the
  parent, and rerunning retries from live state without replaying the merge.
  The exact child/PR just-merged asynchronous-close tolerance remains; read-only
  prerequisite checks never perform this repair, and dry runs resolve no child
  state. A
  `human-action` or `manual-close` phase completes when its child issue is
  closed: that closure is the operator's attestation that the required work and
  remark are done. Older decomposition summaries without a handoff marker are
  treated as not yet handed off, so the first child handoff is recorded once.
- `auto`: after approval, resolve a fresh reviewed recommendation to
  `implement-one-shot` or `implement-by-phase`. A legacy-undecided plan is
  refused, and the CLI rejects `--materialize-split-issues` and `--split-stage`
  because neither topology is known before approval. With `--dry-run`, the
  resolved action and normalized staged topology are previewed without a
  decision record, child issue, handoff, coder, PR, or follow-up mutation.

`decompose-only` and `implement-by-phase` already select one detailed child
topology. The CLI rejects `--materialize-split-issues` with either mode before
any GitHub write, and rejects both split flags with `auto` before planning.

At the approval boundary, routing follows this matrix:

| Requested policy | Fresh one-shot recommendation | Fresh staged recommendation | Legacy-undecided plan |
| --- | --- | --- | --- |
| `plan-only` | Stop without execution | Stop without execution | Stop without execution |
| `implement-one-shot` | Implement one shot | Reject before mutation | Use the historical explicit path only |
| `decompose-only` | Reject before mutation | Decompose and stop | Use the historical explicit path only |
| `implement-by-phase` | Reject before mutation | Create topology and dispatch the current (first incomplete) phase | Use the historical explicit path only |
| `auto` | Resolve to `implement-one-shot` | Resolve to `implement-by-phase` | Stop and request a reviewed revision |

For a non-dry run, read-only recovery and expected-closing validation complete
before the durable execution decision is posted. Follow-ups, split or phase
children, handoffs, coder dispatch, and PR work occur only after that decision.
The same identity checks apply when resuming a decision, partial topology,
handoff, or PR association; a mismatch fails closed. `--dry-run` resolves and
reports `auto` using the same checks, but persists no decision and performs no
approval-bound mutation.

Direct `agent-loop issue <n>` mode (no `--plan-first`) first refuses an issue
that planning already decided, the same way it refuses a decomposition child
whose disposition requires child planning. The refusal fires on an approved
planning review in the plan round records, a plan-approval announcement, an
execution decision bound to the issue, or an approved-plan implementation
handoff. The error names what it found and the resume command
`agent-loop issue <n> --plan-first`, and no agent runs. Only records authored by
the authenticated agent-loop actor count. When the capped `gh issue view`
projection shows no planning record and is not full, the check stops there.
Otherwise it reads the complete REST comment history, so older records are not
missed and a foreign comment can neither fabricate nor hide a decision. The
check runs again on the fresh issue snapshot taken just before the coder is
dispatched, so an approval posted by a concurrent plan-first run in between
also refuses.

Before invoking a coder for an issue — in direct `agent-loop issue <n>` mode or
approved-plan implementation alike — the orchestrator resolves the canonical
`AGENT_ISSUE_PR_HANDOFF` record: an authoritative, machine-readable comment
posted once an implementation PR passes validation, recording the PR number,
URL, head SHA, flow (`issue-implementation` or `approved-plan-implementation`),
and (for plan-first runs) the approved-plan hash. If a valid record names a
still-open PR, the rerun resumes PR review on that PR directly instead of
invoking the coder again. A record whose PR is merged or otherwise
unresolvable fails safely with an actionable message rather than falling back
to a fresh implementation; fix or select the correct PR and rerun
`agent-loop pr <number>` directly.

**Closed-unmerged handoff PR in direct mode (#2212).** When a human closes the
handoff PR without merging it, a direct (`--no-plan`) rerun of
`agent-loop issue <n>` treats that PR as abandoned. No flag is needed: the live
closed-unmerged state is the evidence. Before any coder runs, the orchestrator
posts a handoff-retirement record on the issue naming the closed PR. The rerun
then starts a fresh implementation, and the new PR's handoff record becomes
canonical. A later rerun resumes the new PR. A rerun that crashed between the
retirement and the new handoff does not post a second retirement record: it
resumes an orphan fresh PR through the closing-reference fallback described
below, or runs the coder. Issue mode never resumes or adopts a retired PR
again:

- If the retired PR is reopened before a newer handoff exists, the rerun
  refuses. Close it again to continue the fresh attempt, or review it with
  `agent-loop pr <number>`.
- Once a newer handoff exists, that handoff stays canonical even if the retired
  PR is reopened.
- If the closing-reference fallback finds a reopened retired PR, the rerun
  refuses instead of adopting it.

With `--managed-ci`, the fresh attempt needs the reserved
`agent-loop/managed-<n>` branch. If that branch still exists from the retired
PR, or its existence cannot be read, the rerun refuses before posting the
retirement record or running the coder. Delete the branch (for example
`git push origin --delete agent-loop/managed-<n>`) and rerun. The orchestrator
never deletes or rewrites the branch itself. A merged handoff PR still refuses
as before, and plan-first reruns keep their existing behaviour for closed and
merged handoff PRs and post no retirement record.

Approved-plan propagation is a separate PR-bound channel. The implementation
handoff's plan hash selects the canonical raw plan record (including its
subject, source locator, current scope, and deferred work); it is never
reconstructed from bounded issue history or compact PR context. Full and
compact reviewer prompts, merge-conflict prompts, and coder follow-ups receive
the same plan context. A missing, ambiguous, or mismatched record stops with a
diagnostic instead of silently reviewing stale prose. Direct `agent-loop pr`
resume uses the PR contract's primary issue and requires the matching
issue-side handoff; ordinary PRs without planning provenance remain supported.

Approved-plan reconciliation is explicit in both full and compact PR review
prompts. Reviewers classify a concern as implementation noncompliance or an
ordinary defect to fix within the plan, an evidence-backed correctness,
security, compatibility, or test defect in an approved decision that may block
and proposes a plan correction, or a discretionary scope/policy request that
names the incompatible approved decision, evidence, and proposed change. The
existing finding text and carried-item disposition notes carry the explanation;
no protocol fields, model call, semantic classifier, or automatic arbitration
is added. Plan conformance never defeats a legitimate defect, signed human
instruction, original issue authority, or safety constraint.

Coder follow-ups use `disputed_items` and `dispute_evidence` for a factually
incorrect claim or a verified plan conflict, with decision-bearing evidence for
the latter. They must fix ordinary defects and evidence-backed defects, and may
not park a verified plan conflict in `remaining_items`. The existing behavior
re-reviews a disputed item once and terminates visibly for human resolution if
the reviewer maintains it as blocking. The stop notice lists only the item IDs,
their dispute times and the recovery steps. To answer it, post a signed
`-- Human Reviewer` decision on the PR and rerun. The rerun releases every
carried dispute whose time is earlier than a signed requirement's creation
time, so the item goes back to the coder (with a pointer line naming the newer
`hr-` IDs) and to the reviewers, and a PR that has fallen behind its base can
reach merge-conflict routing again. Release never approves or merges. If the
coder disputes the item again, the newer dispute re-arms the stop until a
still newer signed decision exists. A dispute whose time cannot be read from
the coder's round record stays stopped. When canonical plan text is omitted for
provider budget, the source locator must be fetched and verified before a plan
decision is enforced or challenged; if that fails, no approved decision is
enforceable or disputable, but ordinary defects remain reviewable. Unavailable,
mismatched, legacy, and direct-PR contexts must not cause a decision to be
invented.

For staged work, child and authoritative parent issue contexts are labeled
separately. Resume validates the generated split/decomposition identity and
the parent handoff selecting the exact child before recovering the plan. Parent
and child signed instructions are merged by chronological precedence under
stable IDs; planning `item-*` records and plan future-work entries never enter
the PR unresolved-item ledger.

### Durable marker trust boundary

All durable protocol records are registered in
`src/coding_review_agent_loop/protocol_markers.py`. The registry owns each
record's outer grammar, canonical codec, safe historical label, strictness, and
allowed GitHub surfaces. Trusted producers compose immutable `TrustedBody`
segments, and writers verify a one-to-one match between every visible
occurrence and its authorized canonical segment before posting.

The workflow transaction record (#827) stays registered as a reserved,
PR-comment-only record. No module reads or writes it (the staged rewrite it
was reserved for was abandoned); the only effect is that look-alike text in
untrusted prose or agent output is neutralized like any other reserved record.

Naming a reserved record in issue or pull-request prose is safe. Untrusted
GitHub text — an issue title or body, a pull-request title or body, a comment,
or the body of a signed human requirement, which is itself an ordinary
comment — that merely names a token is rendered into prompts with every
reserved name replaced by the registry's stable descriptive label, for every
strictness class. The run logs once which surface named it. This matters
because the cases where naming a record is legitimate are exactly the ones
where the work concerns the protocol. A name in untrusted text never carries
authority, is never parsed as a record, and cannot satisfy provenance: prompt
text is prose for a model, not an input to any record parser.

Rejection is deliberately narrower than neutralization, and applies at the
surfaces that actually gate authority:

- The **pull-request body** is checked before an unauthenticated resumption or
  handoff is accepted. A span there that claims the record grammar — shaped
  like the record rather than naming it — is rejected as a forgery attempt,
  and the diagnostic names the surface that carried it and what to do.
- A **current untrusted agent response** that emits a complete, parseable
  record is rejected the same way.
- A **tool-owned publication** is validated against its authorized canonical
  segments, so an unexpected token in a body the tool is about to publish
  fails closed.

Issue bodies and ordinary issue or pull-request comments are *not* rejected
for containing record-shaped text; they are neutralized for prompts. Authority
on those surfaces comes only from the typed record parsers, which apply their
own canonical-encoding, scope, and surface checks before a record is believed,
and which never read the rendered prompt text.

The loop distinguishes current prose from orchestrator-re-rendered history.
When a prior ledger item is projected into a later public comment, only
reserved spans are replaced with stable descriptive labels before the item is
normalized or truncated. Item IDs, reviewer, round, source status,
disposition, and disposition notes remain separate fields. The same
transformation is used during initial rendering and resume reconstruction.

Encoded or compressed payload values such as salvage patches and round-state
copies are opaque at their outer occurrence: codec, size, integrity,
decompression, secret/binary, and hydration checks still apply. If such a
value is later projected into visible current prose it goes through current
marker validation; if it becomes historical ledger prose it goes through the
deterministic sanitizer.

Surface policy is fail-closed. Issue comments carry issue-flow records, PR
comments carry PR contracts and managed-CI audits, child issue bodies carry
only the split-child record, and managed PR bodies carry only the managed
origin record plus the invocation-correlated override trailer. Missing,
duplicate, malformed, non-canonical, wrong-surface, stale, or uncorrelated
records are never inferred from finished-body text or payload equality.

Issues that predate this marker (or crashed before it could be posted) fall
back to the legacy check: searching GitHub directly for an already-open PR
that already references the target issue, independent of any handoff marker.
This closes the same crash window as before: if implementation created a PR
but the run aborted afterward — before any handoff comment could be posted —
a rerun still resumes PR review on that PR instead of invoking the coder again
and creating a duplicate, and backfills a canonical handoff record so later
reruns take the fast path. If more than one open PR references the issue, the
orchestrator raises an error instead of guessing which one to resume; close or
merge the extra PR and rerun `agent-loop pr <number>` directly.

`--implement-after-approval` is a compatibility alias that requests
`--plan-execution-mode implement-one-shot`. It requires `--plan-first`; fresh
approval-bound compatibility is resolved against the reviewed recommendation,
so a staged recommendation stops actionably before mutation rather than being
silently routed as one-shot. If `--plan-execution-mode` is supplied as well, the
alias is accepted only with `implement-one-shot`; combining it with
`plan-only`, `decompose-only`, or `implement-by-phase` is rejected before
recommendation recovery or any approval-bound write.

Approved-plan implementation can switch to a different coder after planning:

```bash
agent-loop issue 56 --repo OWNER/REPO --plan-first --implement-after-approval \
  --coder claude \
  --implementation-coder codex \
  --implementation-coder-model gpt-5.5 \
  --implementation-codex-reasoning-effort high
```

Planning and plan revisions always use `--coder`; the `--implementation-*`
flags apply only after reviewers approve the plan and the run enters
implementation. `--implementation-coder` accepts the same values as `--coder`.
`--implementation-coder-model` sets that implementation coder's model for
the approved-plan implementation and subsequent PR follow-ups. When `--implementation-coder-model` is set
without `--implementation-coder`, implementation keeps using `--coder` but with
the implementation model. `--implementation-codex-reasoning-effort` can
only be used when the implementation coder is Codex, either explicitly via
`--implementation-coder codex` or implicitly via `--coder codex`. The matching
`--implementation-claude-effort` option is restricted to Claude. An effort
override does not require an explicit model: an observed model may be unknown,
and the signature will report `unknown model` with the selected effort.

Codex and Claude effort are resolved independently for the provider executing
each turn. The precedence is the matching reviewer or implementation role override, provider-wide
option (`--codex-reasoning-effort` or `--claude-effort`), then agent-loop's
explicit `medium` default. The default is passed to the provider CLI rather
than inherited from local CLI configuration. Codex accepts `minimal`, `low`,
`medium`, `high`, and `xhigh`; Claude accepts `low`, `medium`, `high`, `xhigh`,
and `max`. Use `xhigh` explicitly when a demanding Codex/Luna implementation
run needs more effort. A Claude invocation receives both `--effort` and the
matching `CLAUDE_CODE_EFFORT_LEVEL` environment value. If an installed Claude
CLI rejects the explicit flag, agent-loop reports a non-retryable tooling
diagnostic and never retries without the requested effort. Antigravity model
tiers remain embedded in model selection and are not replaced with `medium`.

#### Independent Reviewer Selection

Codex and Claude can use different models and efforts as coder and reviewer,
in both `issue` and `pr` commands. For example, plan with Sol, implement and
address PR feedback with Luna/xhigh, and review with Sol/medium:

```bash
agent-loop issue 123 --repo OWNER/REPO \
  --coder codex --reviewer claude --reviewer codex \
  --plan-first --implement-after-approval \
  --codex-model gpt-5.6-sol --codex-reasoning-effort medium \
  --implementation-coder-model gpt-5.6-luna \
  --implementation-codex-reasoning-effort xhigh \
  --reviewer-codex-model gpt-5.6-sol \
  --reviewer-codex-reasoning-effort medium
```

`--claude-model` selects the Claude model to run and stamp in the signature; it
is mutually exclusive with `--claude-arg --model`.

Use `--reviewer-claude-model` and `--reviewer-claude-effort` for the equivalent
Claude reviewer overrides. Models and efforts are selected independently:

- Reviewer model: reviewer option, then the current provider-wide model.
- Reviewer effort: reviewer option, provider-wide effort, then `medium`.
- Coder: existing provider-wide settings, with implementation overrides activated
  after plan approval. Reviewer options never change the coder's selection.

Reviewer options also apply to discussion participants, but not the discussion
analyzer. They do not change workdir or permission policy.
Without reviewer overrides, behavior is unchanged: an implementation model
switch also becomes that provider's default reviewer model during the handoff.
Effort-only overrides do not switch models, and model-only overrides do not
reset efforts. Raw provider model/effort arguments cannot override these options.

The configuration survives an in-process issue-to-PR handoff. A separate `pr`
resume command must repeat the desired settings (see the README PR example);
the tool does not reconstruct them from previous signatures. In `pr` mode,
use the normal provider-wide options for the coder, not issue-only
`--implementation-*` flags.

If the plan narrows scope (via `deferred_stages` or a prior discuss `split`
consensus), see [Split issue materialization](#split-issue-materialization)
below for how those follow-up stages are filed (or warned about) and how
`implement-one-shot` targets the correct stage instead of the whole parent. If
you are deciding between that mechanism and `decompose-only` /
`implement-by-phase`, read [Phased decomposition versus split
materialization](#phased-decomposition-versus-split-materialization) first.

Generated child issues are self-contained: each body includes the parent issue
link, the relevant approved parent-plan slice, constraints/invariants,
dependency notes, scope and non-goals, rollout risk, validation/soak
requirements, automation classification, and explicit instructions for either
`agent-loop issue <N>` execution or human remark/closure. Dependency links are
filled in after earlier child issue numbers or URLs are known.

Automation classification is required for every phase. `agent-pr` means the
phase is expected to be implemented through a child issue and PR.
`human-action` and `manual-close` phases are still created as child issues, but
their titles, bodies, and parent summary call out that a human must perform the
work or checkpoint, add the required remark/update, and close the issue. If
`implement-by-phase` selects a human-owned phase whose child issue is still
open, it stops instead of recording an implementation handoff; closing that
child is the attestation that lets a later rerun advance to the next phase.

Flat child topology allows 15 children by default; override it with
`--flat-child-limit`. The count is shared by decomposition and split
materialization, preflighted before a checkpoint or create, and never silently
truncated. An over-limit result creates no children and returns a structured
human decision to consolidate or use the hierarchical design tracked in #720.
This limit is independent of `--approved-followups`, whose issue mode still
caps approved-review future follow-up issues separately. Decomposition also rejects
duplicate phase titles, invalid automation classes, unknown dependencies,
self-dependencies, and forward dependencies; `depends_on` may reference only
earlier phase titles. Parent decomposition metadata
(`AGENT_PLAN_DECOMPOSITION`) and phase handoff metadata
(`AGENT_PLAN_PHASE_IMPLEMENTATION`) make reruns idempotent. The decomposition
metadata payload is `v1_`-prefixed zlib-compressed URL-safe base64, like the
topology checkpoint; summaries published in the earlier plain-base64 form
remain readable. While an
`implement-by-phase` child is still open, rerun the parent to resume that child,
or run the child issue directly with its recorded route. Once it is closed with
a merged PR, rerun the parent to advance to the next phase.

Implement a free-form task:

```bash
agent-loop task "Add a /healthz endpoint that returns 200 OK." \
  --repo OWNER/REPO
```

Review an existing PR:

```bash
agent-loop pr 123 --repo OWNER/REPO
```

Evaluate a GitHub issue without writing any code:

```bash
agent-loop discuss 123 --repo OWNER/REPO
```

### Open-ended answer results

The legacy implementation-triage contract remains the default. For system and
design questions, use `--discuss-result-mode answer`:

```bash
agent-loop discuss 123 --repo OWNER/REPO \
  --reviewer codex --reviewer claude \
  --discuss-result-mode answer
```

Debaters return `kind: "discuss_answer"` with `position: "answer"` or
`"needs-human"`, plus `answer`, `rationale`, `confidence`, and
`unresolved_items`. Each item has exactly a non-empty `text` and a `status` of
`blocker`, `human-decision`, or `follow-up`. `position: "answer"` requires an
answer and may include any classification; for example, an otherwise useful
answer with a pricing `blocker` is valid but cannot conclude successfully.
`position: "needs-human"` omits `answer` and requires at least one
`human-decision` item.

The final complete round is authoritative: later rounds can clear or
reclassify earlier concerns. Final precedence is `human-decision` (Needs Human
Decision), then `blocker` (Deadlock), then answer convergence; follow-ups alone
remain non-blocking. Summaries list Blockers, Human decisions, and Non-blocking
follow-ups separately. Legacy persisted transcripts that use `open_questions`
are accepted only while resuming: old `needs-human` questions map to
`human-decision`, while old asserted-answer questions map conservatively to
`blocker`. New live responses must use `unresolved_items`.
Analyzer observations remain non-authoritative and cited research remains a
separate sourced-facts section. Re-asks and resume preserve the selected mode;
transcripts cannot mix answer and triage responses.

Answer-mode presentation is intentionally executive-first. When a configured
discuss analyzer returns the optional enriched agenda, each completed interim
comment leads with `Current consensus`, `Active disagreements`, `Changes this
round`, `Missing facts`, and `Next-round focus`; the final comment leads with
`Outcome`, `Agreed conclusions`, `Remaining disagreements`, and `Next action`.
The state is cumulative: a resolved item appears in the change record and does
not return to the active list unless a later response explicitly reopens it.
The raw table, analyzer audit, and bounded excerpts are collapsed below the
state, while each per-agent comment remains the complete authoritative audit.

Only the configured discuss analyzer can synthesize. A normal enriched agenda
adds no call, a valid legacy agenda permits one bounded same-analyzer fallback,
and exact-text, semantic-equivalent, or debater-confirmed final artifacts are
adapted directly without another synthesis call. Other complete or partial
final paths use at most one bounded final synthesis call; partial finalization
is always mechanically `material_deadlock`. The mechanical classification is
never changed by advisory text. Analyzer absence, malformed or unsupported
claims, failed fidelity checks, marker-like text, corrupt resume metadata, and
sidecar hydration problems fail closed to the existing rendering. Canonical
snapshots and visible synthesis text are bounded to 16,000 UTF-8 bytes; answer
excerpts are limited per responder and in aggregate, and large audit payloads
spill to transport sidecars. Resume consumes a stored snapshot only while a
discuss analyzer is configured, preserving analyzer gating when configuration
changes.

To enable semantic comparison for differently worded final answers, configure
an independent `--discuss-analyzer`. There is no reviewer fallback when it is
unset. The analyzer receives final-round answers only and is prohibited from
research or repository work; its output is advisory and recorded separately in
the summary. Equivalent answers may converge. Compatible answers receive one
bounded, budget-exempt confirmation phase: each original debater confirms the
canonical recommendation or supplies a refinement, and only exact normalized
agreement among those effective answers finalizes. Invalid comparator output,
comparison failure, failed confirmation, or material conflict safely remains a
deadlock. A successful debater-confirmed recommendation reuses the recorded
semantic comparison audit and does not invoke a second final-observations pass
over the same final answers; that advisory comparison remains distinct from the
authoritative debater confirmation. This makes resumed finalization idempotent
once a final summary is recorded.

Discuss mode sends the issue title, body, and comments to all configured
reviewers and asks each to return a `discuss_review` response with a single
outcome vote. Instead of collapsing a round into one orchestrator comment,
discuss mode posts a transcript to the issue, similar to how PR review mode
posts a comment per reviewer per round:

1. Each configured reviewer ("debater") posts its own issue comment with its
   structured vote and rationale, tagged with round metadata.
2. Once every reviewer has posted for the round, the orchestrator posts a
   separate round-summary comment identifying consensus or disagreement.
3. If the round is not the final one, the summary comment also lists the
   agenda for the next round (each reviewer's held position). Unresolved
   disagreement carries this agenda plus the prior round's comments into the
   next round's prompts, and requires each reviewer to include a non-empty
   `rebuttal` that engages the disagreement.
4. The final consensus/deadlock result is always its own round-summary
   comment, separate from the per-reviewer comments and from any interim
   round summaries.

A two-round debate transcript looks like:

```text
Round 1: Codex position
Round 1: Antigravity position
Round 1: Orchestrator summary (agenda for round 2)
Round 2: Codex rebuttal
Round 2: Antigravity rebuttal
Round 2: Orchestrator final consensus/deadlock
```

The four possible votes are:

| Vote | Meaning |
|------|---------|
| `implement` | Reviewer recommends proceeding with the issue as written. |
| `do-not-implement` | Reviewer recommends not implementing the issue. |
| `needs-human` | Reviewer cannot decide without more information from a human. |
| `split` | Reviewer recommends breaking the issue into smaller sub-issues and may include sub-issue proposals. |

After each round, the orchestrator checks for same-round unanimity. Agreement in
round 1 is marked `unanimous`; agreement after debate is marked `converged`.
By default, the orchestrator runs up to two debate rounds after round 1. Set
`--discuss-max-rounds 0` to post a human-needed deadlock immediately after an
initial disagreement, or increase the value to allow more debate.

If no consensus is reached after the configured debate rounds, the final
round-summary comment is a `deadlock` comment with the `needs-human` outcome,
each final reviewer position, and the core disagreement. `split` proposals
from multiple reviewers are merged in first-seen order only when all reviewers
in the same round agree on `split`. Discuss runs are idempotent and resumable:
the final round-summary comment includes an
`<!-- AGENT_DISCUSS_CONSENSUS: <subject-hash> -->` marker derived from the issue
title, body, and non-round comment bodies, and every posted comment carries an
`<!-- AGENT_LOOP_META: ... -->` marker the orchestrator decodes to reconstruct
completed rounds — including a round that only partially posted before a
crash — from the public comment thread on the next run, without relying on one
aggregate comment. A re-run on an unchanged issue with a final result posts no
second transcript; posting a new human comment on the issue invalidates the
cached result and triggers a fresh evaluation from round 1. If a resumed run's
next round would exceed a `--discuss-max-rounds` value that was lowered since
the prior run, the orchestrator immediately posts a final `deadlock` summary
from the last completed round instead of silently exiting without a result;
if no completed round exists to finalize from, it raises instead of exiting
silently.

`AGENT_LOOP_META` uses a `v1_` prefix followed by zlib-compressed URL-safe
base64 data (legacy plain-base64 markers remain readable). If metadata cannot
fit in one GitHub comment, the loop posts `AGENT_LOOP_SIDECAR` transport comments
before the metadata-bearing anchor. Sidecars carry machine-readable overflow
data for the following agent-loop comment; they are not independent agent
responses. Each sidecar starts with a deterministic visible label giving its
position and total, for example `Agent-loop review attachment 1/3
(machine-readable overflow: canonical_reviewer_response)`. The label says plan,
plan review, or review only when the round metadata's flow and role establish
it, and uses neutral `Agent-loop attachment` wording otherwise. The hidden
marker and its payload are unchanged, and older marker-only sidecars (which
GitHub renders as "No description provided.") remain valid. Keep those
sidecars with the anchor: resume fails loudly if one is missing or corrupt, at
which point restore the sidecars or remove the incomplete anchor and rerun.

Two review-state fields grow with use rather than with the change under
review: the accumulated review items (`prior_items`) and the canonical
risk/test-matrix evidence (`risk_test_matrix_evidence`). They are the last
fields considered for spilling, so they move into sidecars only when the anchor
would still overflow after every other spillable field has moved; a comment
that fits is posted byte-for-byte as before. Matrix evidence never spills
without the review items also spilling, and neither field ever spills in a
discuss round. Resume needs these sidecars like any other.

An older agent-loop binary never treats one of these spill references as data,
but it does not always fail with an error either:

- Resume and round-record extraction raise an invalid round-metadata error.
- The plan-candidate existence check skips the record as absent.
- Managed-CI continuity cannot see a merge-conflict obligation carried in
  spilled review items, so it declines a conflict-only head transition (one with
  no blocking-review record) instead of granting it. Transitions with a
  reviewer pair are unaffected.
- Discuss comments never carry these spills, so older discuss classification is
  unchanged.

Downgrading across such a comment is unsupported: upgrade the binary before
resuming. Before this change such a comment could not be posted at all.

The visible risk/test-matrix evidence section of coder comments is collapsed
under a `<details>` summary and, on PR coder follow-ups, shows only the rows
whose status, assertions, citations (ignoring receipt IDs) or caveats changed
since the previous coder round, followed by a line such as `21 rows unchanged
since round 26; full matrix in round 23.` The full row list is rendered in the
issue-implementation comment, in the first follow-up that carries evidence,
whenever the matrix identity or row set changes, and whenever the previous
round's evidence or its recorded full-matrix round cannot be used. That round is
kept in the optional `risk_test_matrix_evidence_full_round` round-metadata field;
records written before this change are treated as having rendered the full list
themselves. The canonical `risk_test_matrix_evidence` in `AGENT_LOOP_META` and
the matrix sidecar still carry every row, so resume and reviewer prompts are
unaffected.

Sidecars carry metadata only. When the visible text of a structured plan comment
(`plan_state` or `plan_revision`) would still push the comment over the
60,000-character budget, the loop posts a **compact plan digest** instead of the
full plan prose. This typically affects a separately planned child that must
reproduce many inherited risk-matrix rows verbatim. The digest is chosen only
for that size overflow and logs one line when selected; a plan that fits is
posted exactly as before, and any other transport error still aborts
publication.

- The digest starts with a "Compact plan digest" notice and shows a bounded
  summary: the plan summary, then plan steps, prior item dispositions, additional
  closing issues, deferred stages and structured scope categories, each cut off
  at a fixed share with a line such as `... 212 more of 300 omitted; complete
  list in the authenticated attachments`. These sections together never exceed
  12,000 characters.
- Still visible in the comment: the risk/test matrix and execution
  recommendation sections with their records (their payloads may be carried as
  authenticated references, as before), the signed-requirements acknowledgement,
  the plan-state footer, the signature and `AGENT_LOOP_META`. Signed requirement
  IDs are never omitted or count-summarized; only their evidence text is
  shortened, and the digest is revalidated against the surfaced IDs before it is
  posted.
- Only in authenticated metadata: the deferred-stage, typed-stage and
  expected-closing records, along with every omitted entry. The complete plan
  lives in `canonical_plan` and the assembled plan sidecar inside
  `AGENT_LOOP_META` and its attachments. Resume, reviewer prompts, plan hashes
  and child-plan validation read that complete plan, never the digest, so keep
  the attachments with the anchor.

Free-form (unstructured) plans cannot be compacted. If a comment still cannot
fit, nothing is posted and the error explains where the size is, for example:

```text
Round comment exceeds 60000 characters even after metadata spill; shorten the
visible response or metadata. Size attribution: visible body outside round
metadata 52120 characters; residual encoded round metadata 9544 characters;
largest unspilled metadata fields (encoded characters): architecture_impact=891, ...
```

**Bounded coder follow-up comments.** A PR-loop coder follow-up whose
ordinary comment would not fit is posted in bounded form instead of ending the
run (the coder's commit is already pushed, so a failed post would lose its
round record). A comment that fits is posted byte-for-byte as before. Otherwise
the loop re-renders the visible body at increasing bound levels and posts the
first one that fits, measured with the same transport preparation that posts
it:

1. Item labels, per-item notes, test commands and human-requirement evidence
   are cut to short excerpts, and the summary is capped.
2. Repeated native human-only exact-head evidence requests (the same request
   identity, repeated across reviewers or heads) also collapse into one line
   that lists every item ID. Head SHAs in the request are matched against every
   admitted PR head from the authenticated round history, so the same request
   quoting different heads still groups. The line reuses the item's own display label, so
   a deferred request's text is still published only by the freeze notice.
   Row-converted obligations, screenshot requests, code findings and a request
   that appears only once keep their own lines.
3. Item notes are dropped (each item keeps its ID under its disposition
   heading, and an evidence group line lists only its item IDs). Tests run, out-of-checkout runs, test citations, sub-item progress
   and matrix evidence become one count line each, the risk-matrix coverage map
   uses a compact one-line-per-row form, and the parse-degradation sections
   become one indicator line per kind under `### Parse degradations (bounded)`.
4. The count lines are dropped too, the coverage map uses a minimal form
   (per-kind row counts and the non-claim row IDs), and the summary is capped
   to a short length.

Every level keeps the `## Coder follow-up` heading, a `Head:` line, a note that
the comment was shortened, every addressed, remaining and disputed item ID
under its heading, and the signature. The compact and minimal coverage maps keep
the heading and the verbatim status line, so resume still extracts them. The
complete structured response, test evidence, matrix evidence and every parse
degradation record stay in round metadata and its sidecars, as usual. For a
free-form coder response the loop keeps whole leading lines (cutting the first
line at a character boundary when even that line is too long), adds an
omission note and the signature, and stores the complete original text in the
round metadata, so resume reads it as the coder output. Reviewer and other
round comments keep the transport behaviour described above.

If even the most compact coder comment cannot fit (the round metadata, or a
ledger whose item IDs alone exceed the budget), the loop posts a claim-free
orchestrator-synthesized coder record instead of stopping (#2086): old and new
head, a capped diffstat, and the carried item IDs listed as not claimed up to a
fixed budget with an omitted-count line. The full ledger still rides the round
metadata, nonessential metadata is omitted, and the review round runs on the
new head.

When the round-metadata marker alone, with its framing and an empty visible
body, would exceed the budget, the message says so instead: `the derived round
metadata alone needs N characters, so shortening the visible response cannot
fix it.` The same size attribution follows. The attribution lists field names
and sizes only, never their content.

Discuss mode accepts `--reviewer` the same way as PR mode — repeat the flag to
require multiple reviewers:

```bash
agent-loop discuss 123 --repo OWNER/REPO \
  --reviewer codex --reviewer antigravity \
  --discuss-max-rounds 2
```

### Optional analyzer-guided debate agenda

Pass `--discuss-analyzer <agent>` (`claude`, `codex`, `gemini`, or
`antigravity`; it may coincide with a `--reviewer`) to add an analyzer agent
borrowed from the analyzer/debater pattern:

```bash
agent-loop discuss 123 --repo OWNER/REPO \
  --reviewer codex --reviewer antigravity \
  --discuss-analyzer claude
```

After each non-final round, the analyzer receives the complete multi-round
vote history (every completed round's outcomes, rationales, rebuttals, and any
framing corrections, oldest first) plus its own previous agenda, and returns a
structured `discuss_agenda` response:

```json
{
  "schema_version": 1,
  "kind": "discuss_agenda",
  "consensus": ["The issue is well-motivated."],
  "disagreements": [
    {
      "topic": "Scope of the change",
      "positions": {"Codex": "Narrow enough.", "Antigravity": "Too broad; split it."},
      "question_for_next_round": "Would splitting the API boundary resolve the scope objection?"
    }
  ],
  "missing_facts": ["Whether the API boundary is already specified."]
}
```

In analyzer mode, the next debate round's prompt is agenda-focused: it renders
only the structured agenda plus the target debater's own prior position
verbatim. Other debaters' full rationales and rebuttals are omitted and reach
each debater only through the analyzer's summarized `positions`. Each debater
must concede, defend with evidence, refine its position, or set
`analyzer_framing: "misframed"` with a `framing_note` correcting the agenda;
framing corrections are rendered in the debater's public comment.

Guardrails — the analyzer is never authoritative:

- Consensus detection stays vote-only; the analyzer never decides the outcome.
  An agenda claiming consensus while the votes differ is forwarded, but the
  votes rule and the divergence stays visible in the summary.
- The agenda is rendered in the non-final round summary ("Agenda for round
  N+1 (analyzer: ...)"), so it is auditable on the issue.
- After the final debater responses arrive, the analyzer gets a separate
  best-effort pass over only those successful final-round responses. A valid
  result is rendered as "Final analyzer observations (not debater-confirmed)"
  after the authoritative debater vote table. It is rejected if it names a
  non-debater or asserts a position, topic, consensus, disagreement, or missing
  fact unsupported by the final-round text. The exception is a successful
  answer-mode compatible-answer confirmation: its semantic comparison already
  analyzed those final answers, so the recorded comparison is reused instead
  of making a duplicate advisory pass. Debater confirmation is still the
  authoritative finalization step.
- If an agenda from the preceding non-final round exists, the final summary
  renders it separately as "Agenda before final round." This is explicitly
  historical and is never presented as current disagreements. If final analysis
  fails validation, the observations are omitted while the answer/vote table
  and mechanical outcome remain available. For a partial round, any retained
  observations are grounded only in its successful final-round responses.
- If the analyzer invocation fails even after the same-agent re-asks, the orchestrator logs a warning and falls back to the plain mechanical
  agenda for that round (and full prior positions in the next debate prompt)
  instead of aborting the run.

The raw agenda rides in the round summary's `AGENT_LOOP_META` metadata, so a
resumed run restores the structured agenda for the next debate round. Legacy
summaries without an analyzer payload resume in plain mode. With
`--discuss-max-rounds 0`, there is no non-final agenda pass, but a configured
analyzer still receives the final-only pass after the initial final round.
Omitting `--discuss-analyzer` keeps plain #465-style direct deliberation
unchanged.

### Discuss research policy

`--discuss-research none|required|auto` (default: `none`) controls whether
debaters may use current external facts:

```bash
agent-loop discuss 123 --repo OWNER/REPO \
  --reviewer codex --reviewer antigravity \
  --discuss-analyzer claude \
  --discuss-research auto
```

For design issues, round-one research focuses on the decision under debate
(solution design, prior art, cost/latency, feasibility, or guardrails), not just
verification of an illustrative incident. Example validation is appropriate
when the example is disputed or outcome-critical. Active research records a
target and concrete questions. Allowed targets are `example-validation`,
`solution-design`, `cost-latency`, `implementation-feasibility`, and
`policy/legal/current-facts`.
New active responses and research-required agendas should include these fields;
older transcripts may omit them and remain resumable as legacy, unclassified
research.

- `none`: prompts explicitly forbid online research; plain discuss mode and
  analyzer mode remain usable without network-dependent behavior. Best for
  internal design questions.
- `required`: every debater must research before answering. The structured
  `discuss_review` must include a `research` object; its `status` must be
  `sourced`, `unavailable`, or `inconclusive` (`not-needed` is rejected), and a
  `sourced` status requires non-empty `sourced_facts` of `{"fact", "source"}`
  pairs. Validation enforces this (with the same-agent re-asks as
  fallback), so the user can force research instead of relying on automatic
  detection.
- `auto`: debaters self-decide using conservative triggers — current
  vendor/product behavior, pricing, quotas, model availability, laws/policies,
  dependency behavior, or market/tool comparisons — and report
  `status: "not-needed"` when no trigger applies.

With an analyzer and a non-`none` policy, the analyzer's `discuss_agenda` may
add a shared research brief:

```json
{
  "research_required": true,
  "research_questions": ["Is Gemini CLI still available for enterprise users?"],
  "research_question_targets": ["policy/legal/current-facts"]
}
```

The orchestrator forwards those questions and their aligned classifications to the next round's debater prompts
("Shared research brief") so parallel or repeated debater turns do not
duplicate work, and carries unresolved questions forward between rounds. In
`auto` mode the analyzer is told to set `research_required: true` only when a
conservative trigger applies, so it can decide research is unnecessary.

Rendering keeps sourced facts distinct from judgment:

- Each debater comment shows a `Research:` status line and a "Sourced facts"
  list (`fact — source`).
- The final summary adds a "Research" section with the policy, each debater's
  research status, and all cited sourced facts. Gap cases are explicit: it
  states when all debaters deemed research unnecessary, when a debater
  reported research `unavailable`/`inconclusive`, and when a debater reported
  no research status — in each case telling the reader to treat the related
  claims as judgment, not sourced fact.
- The research policy in effect also rides in each posted comment's
  `AGENT_LOOP_META` metadata. Resume decoding of already-posted votes is
  lenient, so rerunning a transcript that was started under a different
  research policy never fails on old comments; enforcement applies only to
  newly invoked debaters.

### Reconciled final evidence

New discuss responses include an `evidence` object with `claims` and `updates`
(both arrays may be empty). Claims use `verified`, `reported-but-unverified`,
or `missing`. A verified claim requires an agent attestation that it inspected
the exact supporting source: `external-source-inspected` with a non-empty
reference, or `checkout-inspected` with repository-relative `path:line`.
`missing` cannot carry a citation. Legacy `research.sourced_facts` are retained
as reported-but-unverified; citations alone never promote a claim.

For later rounds, prompts show stable observation IDs. Debaters retract or
replace an earlier claim only through `updates`, for example
`{"action":"supersede","target_observation_id":"issue-123-r1-Codex-c0","reason":"direct inspection disproved it","replacement_claim_index":0}`.
This works without `--discuss-analyzer`; exact normalized fact/source matches
combine attribution deterministically. Paraphrase grouping is optional
evidence-reconciler behavior and never changes a status, invents an unknown, or
revives an agenda. The existing #529 rule still applies: the final analyzer
gets final-round debater text only.

Final comments render separate Verified evidence, Reported but unverified,
Missing facts, and Retracted or superseded history sections. Reconciliation
input is bounded to 64 observations / 24,000 UTF-8 bytes (fact/reason fields
clip to 512 bytes and sources to 256); the final ledger is bounded to 50
entries / 16,000 bytes. Selection is newest-first within updates/targets,
final-round claims, verified, reported, missing, and old history. Omitted
counts and a digest point to the complete per-round comments and replay
metadata, which remain the audit trail.

A `checkout-inspected` claim's `path:line` is mechanically cross-checked
against the reviewer's assigned checkout: the path must resolve inside that
checkout (no absolute paths, `..` traversal, or symlink escapes), exist as a
file, and the line number must fall within its current line count, or the
loop raises and fails the turn/resume/recovery outright. This is a bounded,
structural guarantee only — it confirms the referenced line exists, not that
it actually supports the claimed fact. The check always runs against
whatever is on disk in the assigned checkout *right now*, at live, re-ask,
resume, and legacy split-proposal-recovery time alike; there is no persisted
historical snapshot to compare against, so a claim can stop resolving later
if the checkout's contents have since changed. A default (tool-managed)
reviewer checkout is kept at the current base-branch tip by the same
`ensure_agent_workdirs` sync used everywhere else, so it can drift past a
debater's persisted claim as the base branch advances. An explicit reviewer
checkout (e.g. `--codex-dir`) must be an existing Git checkout of the
repository: `validate_explicit_workdir` refuses a non-Git or empty directory
at startup with `<option> is not a git checkout`, and checks cleanliness and
remote for a real checkout. Its contents are then validated live against the
persisted claim like any other checkout. Between turns agent-loop also
verifies that the checkout still matches what it last left there (see
[Pre-turn checkout verification](#pre-turn-checkout-verification)).

### Parallel debater execution

`--discuss-parallel` runs same-round debaters concurrently instead of one
after another:

```bash
agent-loop discuss 123 --repo OWNER/REPO \
  --reviewer codex --reviewer antigravity --reviewer claude \
  --discuss-analyzer claude \
  --discuss-parallel \
  --discuss-debater-timeout 1800 \
  --discuss-on-debater-failure partial
```

Execution model:

- Every pending debater's prompt is built up front from shared pre-round state
  (issue context, prior-round votes, the analyzer agenda), then all pending
  turns are submitted to a thread pool. Debater comments are posted only after
  every turn settles — from the main thread, in configured `--reviewer`
  order — so same-round debaters never see each other's in-progress output.
- The analyzer, consensus detection, and the round summary run only after that
  debater synchronization point.
- Resume works unchanged: already-posted round votes are reused without
  re-invoking their debaters, and when every configured debater's vote resumes
  from comments, no thread pool is constructed at all.
- Log files are isolated per turn: debater logs end in
  `-<agent>-discuss-r<N>.log` and analyzer logs in
  `-<agent>-discuss-analyzer-r<N>.log`. Claude logs additionally include an
  attempt suffix such as `-attempt1` or `-self-update-attempt2`; response
  files already use a per-invocation UUID.
- Parallel mode requires a distinct workdir per debater and rejects the run
  otherwise — deliberately not bypassed by `--allow-shared-dir`, because
  concurrent git/tool activity in a single worktree can corrupt it. The
  analyzer (or the coder) may still share a debater's directory since it runs
  only after the synchronization point.
- Ctrl-C kills all in-flight debater process groups, waits for the workers to
  settle, and re-raises, so no agent subprocesses are orphaned.
- Sequential execution remains the default; prefer it when concurrent
  quota/API pressure across providers is a concern.

Two companion flags apply in both sequential and parallel discuss runs:

- `--discuss-debater-timeout SECONDS` (default: none) bounds each debater
  turn's wall-clock time. On expiry the agent's whole process group is killed
  (SIGTERM, then SIGKILL after a short grace); the turn is classified with
  failure category `timeout` and is never retried as transient, since a kill
  deadline is not a provider hiccup.
- `--discuss-on-debater-failure fail|partial` (default: `fail`) is the
  failure/timeout policy:
  - `fail` aborts the run after in-flight debaters settle. Successful votes
    are posted first so a rerun resumes them instead of re-invoking.
  - `partial` continues the round when at least two debaters produced votes
    (otherwise the run aborts as with `fail`). The failed debater appears in
    the round summary under "Debater failures" with its failure category, is
    recorded in the summary's `AGENT_LOOP_META` metadata (so resume treats the
    missing comment as accounted for and reconstructs an internal `failed`
    placeholder in the round history), and gets a fresh turn in the next
    round. A partial round never declares final consensus — the placeholder
    vote can never match real outcomes — so a partial final round ends in a
    `needs-human` deadlock, with the failures noted in the summary.

### Parallel plan/PR reviewer execution

`--review-parallel` (#594) runs same-round plan or PR reviewers concurrently
instead of one after another. It is accepted by `issue`, `pr`, and `task`
only — `discuss` rejects it with a usage error since it has its own
`--discuss-parallel`, which this flag does not change:

```bash
agent-loop pr 456 --repo OWNER/REPO \
  --reviewer codex --reviewer antigravity \
  --review-parallel
```

Execution model:

- Every pending reviewer's prompt is built up front from the same pre-round
  plan/PR state (current plan or PR diff, prior unresolved items, PR checks
  snapshot), then all pending turns are submitted to a thread pool. Same-round
  reviewers never see each other's in-progress output.
- Reviewer bodies are withheld until every reviewer in the round has
  returned; the main thread then posts each validated healthy review in
  completion order. Publishing a finished review while a peer is still running
  would put it on the PR/issue the slower reviewer can read mid-turn (a
  tool-enabled reviewer could echo it), so agreement across the panel would no
  longer be independent (#1025). Each provisional publication checkpoint is
  durable, so resume avoids duplicate comments even if the next run is
  sequential. No reviewer is ever invoked while a same-round peer's body is
  public:
  - Before the first post, every settled outcome (validated response, or a
    failure that settles the reviewer as unavailable) is written to a private
    per-round spool under the repo cache
    (`<agent-memory-dir>/../private/review-round-spool/`, whose ancestors
    are not listable). A round left at the pre-#1560 location
    (`<agent-memory-dir>/../review-round-spool/`) is moved into it on first use;
    if both locations hold the round, the run stops and names both paths. The
    spool must not overlap the response directory, any agent checkout, any
    reviewer seat workdir, or the repository checkout agent-loop runs from, so a
    relative `--agent-memory-dir` that resolves inside an explicit checkout is
    refused at invocation start, before any coder turn, and the placement is
    re-checked at every review round. A repository checkout that is exactly the
    home directory (a dotfiles work tree) is exempt, so the default `~/.cache`
    spool still works there (#1565). If the run stops between two
    posts, a rerun -- with or without `--review-parallel` -- replays the
    unpublished outcomes through the same validator instead of re-invoking
    those reviewers. The spool is deleted once every post succeeds.
  - If a reviewer fails fatally or returns an incomplete review, so a rerun
    must invoke it again, nothing is posted: the healthy reviews stay in the
    spool, the failure is raised, and the rerun replays them while only the
    failed reviewer runs, with no peer body visible.
  - A round that still holds spooled outcomes is always finished through this
    withhold-then-publish path, even when the rerun omits `--review-parallel`
    (reviewers that need a fresh turn then run one at a time), so a sequential
    rerun never posts a replayed review before a retried reviewer runs.
  - If a same-round peer is already public -- including a posted review that
    resume rejected, for example after the requirements changed -- and a
    reviewer's spooled outcome is missing or no longer validates (for example,
    a rerun on another host), that reviewer is never invoked beside it. A peer
    is every reviewer verdict of the same round and subject posted after the
    round's latest coder record, whatever scheduler phase it was published
    under (#1156): a panel review published under `secondary-audit` is still a
    peer when the rerun lands in `final-secondary-sweep`. One record is not a
    peer: the primary's approved review that gates the current
    `secondary-audit` or `final-secondary-sweep` launch under a
    primary-approval panel opening, which the panel is designed to read. It is
    judged against this invocation's own scheduler checkpoint, so a primary
    interrupted before reconciliation and resumed into a same-round panel
    opening still launches the panel.
  - Instead of stopping, the run closes such a round (#2064): when an
    unreconciled round holds any published review and any configured reviewer
    would need a fresh turn in it, resume posts one tool-owned
    `round-closed-incomplete` record before any scheduler checkpoint, spool
    preflight or reviewer launch, then reviews again in the next round with the
    full board. A published review is any same-round peer as defined above,
    whatever scheduler phase it was published under, and it counts whether
    resume accepted it or rejected it (for example after the signed requirement
    set changed, or a review recorded before any qualified panel opening). A
    sequential round's reviews are not peers of each other, so an interrupted
    sequential round still resumes in the same round. A spool record whose
    publication began (it is marked just before the first post, so it may be
    partly public), a record from an older release with unknown publication
    progress, or a malformed spool record also counts as a publication, and
    such a record is never resumed: its reviewer is unreplayable. A reviewer whose own published
    review was rejected always takes its fresh turn in the next round, even
    when its spool still holds a valid response. The record names the
    published reviewers (with comment IDs) and the unreplayable reviewers (with
    a short cause: no spooled outcome on this host, an outcome that no longer
    validates, a malformed spool record, a publication that already began, or a
    rejected own review). It carries the round's ledger, built from every
    completed review of the round: prior items stay open,
    the published reviews' findings become prior items of the next round under
    fresh, never-reused item IDs (re-parsed from each stored response exactly as
    resume would, following the published verdict), and published exact-head
    evidence requests stay open obligations. A stored response the parser
    cannot read stops the run retryably instead, with nothing posted. A finding
    carried forward from a review recorded before any qualified panel opening
    is a carried obligation in the next round: the primary reviews first and
    the panel rechecks it, with no `--pr-review-force-full`. The published reviews stay on
    GitHub as history and never count toward approval. A rerun after the record
    resumes in the next round without a second record; the next round uses one
    round of `--max-rounds`, and at the limit the record is posted first and the
    ordinary round-limit stop names the next round, so a higher limit resumes
    there. Nothing is deleted and no comment needs to be deleted, so managed-CI
    qualification records and their authorization binding stay intact.
  - A round with no published review is not closed: an unreplayable reviewer
    simply takes its ordinary fresh turn in that round.
  - A failed GitHub comment or identity read while deciding this, and an
    evidence-conversion record that could not be admitted as a trusted
    boundary, stop retryably:
    nothing is posted, no closure record is written, the spool is kept, and a
    rerun once reads succeed continues. Inside a recovery, conflict, evidence or
    conversion pass, which keep their own routes, a reviewer that would face a
    public peer stops the run fail-closed instead, with nothing posted and no
    deletion advice. A reconciled round with a blocking review recorded before
    any qualified panel opening keeps its pre-panel safety stop
    (`--pr-review-force-full`). Signed-input growth (#2054) now takes the same
    closure. The legacy reader for the older `signed-input-supersession`
    record was removed in #2191: a leftover record is an unvalidated closure
    summary that neither closes nor settles its round.
  - This closure is the only remedy for a partially published round (#2064).
    There is no comment-deletion recovery list, no resume of a partly public
    publication, and no classification-only resume: a posted review whose
    signed-source classification never completed (#2035) is rejected by resume
    like any other, so its round closes and the reviewer reviews again in the
    next round. Nothing needs deleting and no `--managed-ci-fresh` is
    required.
  - This closure covers only a round that was interrupted before its
    reconciliation. A PR round whose reconciliation is posted is closed
    (#1553): when a rerun needs a fresh reviewer turn there (for example, a
    new signed human requirement invalidates the primary's carried approval,
    or a reviewer's verdict was lost), the run settles that round's ledger from
    its reconciliation record and opens the next round instead, within
    `--max-rounds`. A reviewer the scheduler paused in the closed round is
    therefore never treated as a missing withheld outcome. Scheduler
    checkpoints an older version posted into an already reconciled round are
    ignored, so such a PR resumes as it is, with no comments to delete. An
    operator `--pr-review-force-full` latch recorded only on an amendment
    activation in a reconciled round is still kept across resume (#1559).
- The orchestrator still waits for every reviewer to settle before shared state
  changes: it aggregates outcomes, numbers unresolved items, and may begin
  coder work only in configured `--reviewer` order. It then posts a neutral
  reconciliation checkpoint; this summary is not a reviewer verdict and is
  excluded from reviewer/approval selection. On resume, settled `new_items`
  from that reconciliation checkpoint remain authoritative; provisional
  publication checkpoints do not cause those items to be numbered again.
- A fatal failure is raised -- a quota-reset failure takes priority; otherwise
  the first failure in configured `--reviewer` order -- after the healthy
  outcomes are spooled but before any is posted, so a rerun replays them
  instead of re-invoking them. When every launched reviewer failed, there is
  nothing to withhold and the round settles as before.
- Existing per-reviewer policies are unchanged and isolated per turn: retry,
  same-agent re-asks, the unavailable-reviewer / incomplete-review
  distinction, and the PR flow's single-reviewer-fatal rule. One reviewer's
  failure never cancels a healthy concurrent reviewer's turn.
- For PR review, a reviewer's pre-launch `sync_reviewer_pr_before_review` is
  attempted for every pending reviewer before any turn launches; a sync
  failure only removes that reviewer from the launch set and is classified
  (fatal or unavailable) alongside turn failures after the round settles, so
  the remaining reviewers still launch. A single shared PR-checks snapshot is
  used for every concurrently launched reviewer's prompt in the round,
  instead of one fetch per reviewer as sequential mode does.
- Resume works in either mode: already-posted parallel publication checkpoints
  are reused without re-invoking or reposting their reviewers, and when every configured reviewer's review
  resumes from comments (or a round is entirely skipped, e.g. head-advance
  recovery routing), no thread pool is constructed at all.
- Parallel mode requires a distinct workdir per reviewer and rejects the run
  otherwise — deliberately not bypassed by `--allow-shared-dir`, the same
  guardrail `--discuss-parallel` uses, because concurrent git/tool activity in
  a single worktree can corrupt it. The coder may still share a reviewer's
  directory since it only runs after the reviewer synchronization point.
- The coder is never parallelized with reviewers, and review rounds never
  overlap with each other.
- Sequential execution remains the default; prefer it when concurrent
  quota/API pressure across providers is a concern.

### Selective intermediate PR review

PR review defaults to `all-reviewers`, which preserves the historical behavior
of invoking every configured reviewer on every candidate head. The opt-in
`--pr-review-policy selective-intermediate` policy separates intermediate fix
verification from the final independent review:

1. The initial candidate runs the full required board.
2. For a repository-observed narrow transition, only pending resolution owners
   and conservative co-owners are invoked. Reviewers with a valid approval are
   paused, not waived; their approval remains bound to the old SHA.
3. After active obligations clear, a final exact-head sweep invokes each
   required reviewer missing a qualifying approval for the unchanged head.

The reviewer may attach an exact `fix_scope` path list to a blocking or Same-PR
finding. Paths must be normalized repository-relative POSIX files, with no
globs, directories, traversal, duplicates, or oversized payloads. The
classifier uses repository-observed ancestry and the complete Git diff. Any
missing/invalid/disputed scope, unavailable history, rename/copy/deletion,
binary or mode change, out-of-scope path, or configured broad path is
conservative and reactivates the full board. Default broad rules cover workflow,
dependency/lock, build/packaging, schema/migration, and repository-policy or
configuration files. Repeat `--pr-review-broad-rule` to provide an explicit
rule list. `--pr-review-force-full` latches the full board for the remainder
of the run.

Resolution owners are stored with the canonical finding ledger. A non-owner
blocking or Same-PR disposition adds that reviewer as a pending owner; a
non-owner resolved disposition is evidence only. Every owner must provide its
own valid clearing disposition. If all remaining owners are unavailable, the
run records an incomplete review and stops without another coder turn, CI,
qualification, or merge. More generally, any unavailable required reviewer
stops the run with an incomplete review in the round where it is detected,
whatever the obligation ownership (#1129).

Scheduler checkpoints are written before reviewer launch and after
reconciliation. They persist the immutable reviewer/policy/rule contract,
head pair, selected/paused reviewers, reasons, final-sweep and force-full
state, phase/primary/owner identities, exact-head approval evidence, and
cumulative scheduler-policy calls avoided. Derived approvals and
obligations continue to come from reviewer records and the canonical ledger.
Missing, malformed, contradictory, or legacy scheduler metadata selects the
full board (under `primary-then-panel` before a qualified panel opening it
instead re-invokes only the primary; see below). A changed reviewer set, policy, or broad-rule digest stops rather
than weakening an in-flight run. Issue-mode implementation handoffs carry the
same PR policy; planning and discussion scheduling are intentionally outside
this feature.

#### Primary-then-panel

`primary-then-panel` is opt-in and requires `--primary-reviewer` plus at least
one other unique `--reviewer`. The primary must be on the configured board.
The scheduler phases are `primary`, `secondary-audit`, `remediation`,
`final-secondary-sweep`, and `full-board`:

1. `primary`: the primary is the only reviewer. When it blocks and the coder
   makes a narrow fix, the primary alone rechecks its own findings; this stays
   in the primary phase until it approves the exact head.
2. `secondary-audit`: after exact-head primary approval, every secondary
   receives the complete base-to-head diff and approved-plan/human context
   independently from a common snapshot. It does not merely validate the
   primary's findings.
3. `remediation`: after a secondary finding, a safe narrow descendant invokes
   every active finding owner together with the primary.
4. `final-secondary-sweep`: owner/primary clearance is followed by a mandatory
   complete-diff sweep of every secondary without qualifying approval on the
   new head, before any CI or merge gate.
5. `full-board`: after a qualified panel opening, any active finding whose
   change is broad, out of scope, non-textual, missing scope, disputed, or
   unreconstructible, any unsafe head change, or the automatic latch selects
   the complete board. The operator force-full latch selects it in any phase.

**Strict pre-panel fallback.** Until the primary first approves an exact head,
the phase is strictly primary-only. The same uncertainties that would reopen the
board after the panel instead re-invoke only the primary with full context:
broad or out-of-scope changes, missing or ambiguous scope, and scope-less
Orchestrator/CI/machine obligations. So do automatic recovery reasons: an invalid
or stale qualification checkpoint, an architecture identity change,
obligation-digest drift, and scheduler-metadata recovery for legacy,
phase-less, malformed, or subject-contradictory records. These reasons apply to
the current decision only. They are recorded with `scheduler_force_full: false`,
and the audit reason is prefixed `strict pre-panel fallback:`. A strict
fallback turn is a complete current-head review, and an older-head primary
approval is never carried. When the primary holds the exact-head approval, the
panel opens (`secondary-audit`) for every available secondary lacking a
qualified approval. It opens even if a CI or machine obligation remains; the
reason lists those obligations, and the later coder repair follows post-panel
rules.

**Qualified panel evidence.** Whether the panel has opened is derived from
comment-ordered history, never from a phase checkpoint alone. A qualified
opening is either a scheduler record with `scheduler_force_full: true` and
`scheduler_force_full_source: operator`, or a `secondary-audit` record for head
S that lists the primary as approved and is preceded by the primary's approved
review of S. Every record after the first qualified opening is post-panel
state. Anything that only looks like a panel before it is an unqualified
premature-panel artifact and is ignored (the audit notes it): secondary
reviews, `full-board`/`remediation` checkpoints, and automatic or legacy
unattributed force-full latches. A secondary approval counts toward carried
approvals, resume, and the exact-head barrier only when its record comes after
the first qualified opening. Premature secondary approvals are therefore neither
resumed nor carried, and they never shrink the first `secondary-audit`. An
operator opening qualifies only records written after it, for every reviewer.

**Post-panel fallback.** After a qualified opening, owner-scoped remediation and
the conservative full board behave as before, and their audit reasons are
prefixed `post-panel fallback:`. A post-panel full-board decision (an unsafe
broad, ambiguous, or out-of-scope transition) and every automatic recovery
reason raise the monotonic durable latch, persisted with
`scheduler_force_full_source: automatic`, so a later narrow head keeps the
complete board. On resume, automatic latches and legacy latches without a source are
restored only when they come after the qualified opening. A legacy latch that
predates any qualified opening is ambiguous between operator intent and the
pre-#840 escalation, so it is not honored. The audit reason says to rerun with
`--pr-review-force-full` to restore the complete board.

**Diagnostic stop and operator override.** The run stops with a plain
`PR review scheduling diagnostic` comment, and no reviewer, coder, CI,
qualification, or merge step runs, when pre-panel safety cannot be established
without the panel. That covers three cases: an active finding pending on a
configured secondary (required reviewers minus the primary) with no qualified
opening; an interrupted round's premature secondary review that is blocking or
carries new items; and scheduler history that cannot be decoded. The last case
is checked at startup and at every round boundary. It stops even with
`--pr-review-force-full`, because resume, approval, ledger, and qualification
accounting all depend on that history; restore the missing round-metadata
records or sidecars (or remove the incomplete record) and rerun. The diagnostic
never fires for Orchestrator, CI, machine, or human-requirement obligations.
For the first two cases `--pr-review-force-full` is the escape hatch. It is durable for the run and
every resume, recorded with source `operator`, and itself a qualified opening.
Under the override, a premature blocking secondary review is superseded. It is
excluded from resume, approval, ledger, and ownership accounting. The operator
opening's audit comment lists it by reviewer, round, head, and item IDs. The
same secondary is then freshly invoked with its earlier claims supplied only in
a non-authoritative "superseded pre-panel review context" prompt block. Only the
post-opening review establishes findings, ownership, and approval.

**Quota versus safety.** Pre-panel uncertainty costs one extra primary turn
rather than N secondary turns. No safety is lost, because the panel's first
invocation is always a complete, independent base-to-head review, and every
configured reviewer must still approve the exact final head. Post-panel
uncertainty stays conservative. The diagnostic stop trades availability for
quota in rare contradictory-history cases, and the operator override restores
the full board.

A secondary that has never reviewed is not a "returning" reviewer: its first
invocation always receives the complete diff, so only reviewers with a prior
record need reconstructible span history.
Any failure, timeout, unavailability, incomplete output, or head mutation
remains blocking and invalidates nonmatching approvals; the settled results of
healthy parallel reviewers are recorded while the failed reviewer stays
outstanding in the required barrier.

The offline `review-evaluation` command consumes local frozen JSON artifacts and
reports unique and severity-weighted marginal findings, process/call/token/time
metrics, CI/escape outcomes, false positives, withdrawals, disagreements, and
unavailable measurements. It never invokes a reviewer or mutates GitHub:

```bash
agent-loop review-evaluation docs/evaluation/frozen_review_artifacts.json \
  --format text
```

Each run in the artifact carries `flow`, `policy`, `run_id`, `findings`,
optional `metrics`, `rounds`, `primary_reviewer`, and approval-round fields, plus
provenance: a run-level `provenance` object (`{"source": ..., "verified":
true}`) covering metrics, round snapshots, and approval rounds; a
`label_provenance` object covering the finding `valid` labels; and optional
per-metric overrides in `metric_provenance`. Every finding must carry an
explicit boolean `valid` label. A measurement is reported as `verified` only
when its provenance is verified; unlabeled findings, missing provenance, or
`verified: false` are reported as `unavailable` with a reason rather than
estimated. Finding `severity` labels must be one of `critical`, `high`,
`medium`, `low`, or `info` (case-insensitive); any other label is rejected at
load time rather than silently weighted as zero, and a valid finding with no
severity label makes the severity-weighted row `unavailable`, naming the
finding, instead of dropping it from the comparison. Every finding must also
carry `contributors`: a non-empty array of nonblank reviewer identities that
raised it. Absent, wrong-typed, empty, or partially invalid contributor data is
rejected at load time and by direct evaluation, so a valid finding is never
silently dropped from unique, marginal, or severity-weighted coverage while the
row still reports `verified`. Finding IDs are namespaced
by run, so identical IDs across runs never collide; two records with the same
`flow`, `policy`, and `run_id` are rejected so distinct findings can never be
collapsed into one.

`flow` is `pr` or `plan` and defaults to `pr` only when the key is absent, so
PR-only artifacts written before the flow dimension keep loading unchanged and
produce byte-identical PR rows. An explicitly present `"flow": null` is a
labeled run whose label is missing, not a legacy record, and is rejected rather
than assigned to the PR rows. Run identity is unique per `(flow, policy, run_id)`,
and aggregation and report titling are per flow. The text report prints a
section titled `Frozen PR review policy evaluation` and one titled
`Frozen plan review policy evaluation`, and the JSON report carries
`flows.pr` and `flows.plan`
(with the historical `policies` key still naming the PR rows). PR review and
issue plan review share the `all-reviewers` and `primary-then-panel` policy
names, so this separation is what keeps a planning run's calls, tokens,
latency, reviewer overlap, findings, and escaped plan defects out of the PR
rows and the reverse. `selective-intermediate` is PR-only and is rejected on a
planning run rather than producing an always-empty planning row. Marginal-beyond-primary rows are `not-applicable` for policies whose
runs declare no primary; a historical full-board run may declare a hypothetical
`primary_reviewer` to measure what the other reviewers would have added; the
frozen full-board planning run does exactly that, so reviewer overlap and
severity-weighted marginal findings are comparable across both planning
policies. Runs
using `primary-then-panel` must declare their primary. Primary-to-panel
approval regressions are a whole-policy measurement: if any primary-bearing run
lacks either approval-round endpoint or verified run provenance, the row is
`unavailable` naming those runs rather than a partial list of the complete
runs. The checked-in
`docs/evaluation/frozen_review_report.json` is regenerated from the fixture
artifact and asserted by `tests/test_review_evaluation.py`.

#### Review contract comparison

Each run may also carry a `review_contract` label naming the reviewer prompt
contract every review round of that run used. There are exactly two values:
`first-finding-permitted`, the historical contract under which a reviewer could
return after substantiating a single blocking defect, and `exhaustive`, the
contract introduced with the reviewer exhaustiveness rule (see
[Protocol](#protocol)). An absent key
defaults to `first-finding-permitted`, mirroring the absent-`flow` default, so
artifacts frozen before this dimension keep loading with an unchanged artifact
hash. An explicitly present null, non-string, blank, or unknown value is
rejected at load time and by direct evaluation, naming the run and the field,
and the CLI exits non-zero without writing a report. The label is not part of
run identity: duplicates are still detected per `(flow, policy, run_id)`.

`review_contract_provenance` is an optional `{"source": ..., "verified": ...}`
object recording the evidence for the label. A malformed object is rejected
like any other provenance, and the object is rejected on a run that names no
`review_contract`, because evidence cannot vouch for a label nobody wrote down.

The JSON report gains an additive section per flow,
`flows.<flow>.review_contracts.<contract>.policies.<policy>`. Runs are
partitioned by flow, then review contract, then scheduling policy; both
contracts and every policy the flow can run are always enumerated, so the shape
is stable. Each `(flow, review_contract, policy)` cell carries `run_count`, the
summed `review_rounds`, `reviewer_calls`, `coder_followup_rounds`, and
`escaped_defects`, and the derived `review_rounds_per_run`,
`reviewer_calls_per_run`, and `escaped_defects_per_run`. A cell value is
`verified` only when every run in the cell has both the verified underlying
measurement and verified `review_contract_provenance`. A run whose label was
defaulted, or whose label provenance is absent or `verified: false`, makes
every value of its cell `unavailable` with a reason naming the runs, so a
mislabelled or unevidenced run can never yield a verified comparison. A cell
with no runs is `unavailable` with the reason `no frozen runs for this review
contract and policy`; nothing is estimated and an empty cell is never divided.
The existing `flows.*.policies` rows and the top-level `policies` alias are
unchanged by this section.

The text report prints a `Review contract comparison (within scheduling
policy)` block after each flow's policy rows. For every policy it lists the
`first-finding-permitted` and `exhaustive` per-run values side by side, and it
states that the before/after comparison is unavailable for that policy when
either contract lacks a fully verified cell under it.

Two reading rules apply:

- Read the effect of the contract only within the same flow and the same
  scheduling policy. Policies differ in reviewer calls, rounds, and escapes by
  design, so comparing an `exhaustive` cell under one policy with a
  `first-finding-permitted` cell under another would attribute a scheduling
  effect to the prompt contract. For the same reason no pooled contract figure
  is produced: there is no per-flow or cross-policy contract rollup.
- Read rounds per run and reviewer calls per run together with escaped defects
  per run. Fewer rounds are an improvement only if they were not bought with
  missed defects.

There are two checked-in artifact pairs, and they never mix:

- `docs/evaluation/frozen_review_artifacts.json` with
  `docs/evaluation/frozen_review_report.json` is the synthetic regression
  fixture. Its runs are unlabeled, so they count in the
  `first-finding-permitted` cell of their own policy with `unavailable` values.
  It is never extended with real runs, so fixture records can neither pool into
  a real baseline cell nor count toward its run minimum, and real data can
  never break the fixture's pinned test values.
- `docs/evaluation/review_contract_runs.json` with
  `docs/evaluation/review_contract_report.json` is reserved for real
  review-contract runs. It ships with an empty `runs` list, whose report has
  every contract cell `unavailable`. `tests/test_review_evaluation.py` asserts
  that the report equals regeneration and checks per-run invariants without
  pinning any metric value, so data-only additions need no test edit.

#### Freezing a real run

Follow this procedure when adding a completed agent-loop run to
`docs/evaluation/review_contract_runs.json`. It is a data-only change: do not
edit the regression fixture, its report, the evaluator, or the tests.

1. **Eligibility.** Freeze only completed runs. Every real run carries an
   explicit `review_contract`; never rely on the absent-key default. A run
   whose review rounds straddle the prompt change (for example a PR resumed
   after the tool was upgraded) belongs to neither contract and must not be
   frozen under either label.
2. **Metrics.** Take the figures from the run's own records, not from memory:
   `review_rounds` is the number of review rounds the orchestrator ran for the
   PR or plan, as recorded by its per-round review comments and round
   metadata; `reviewer_calls` is the number of reviewer invocations across
   those rounds, one per reviewer log under `.agent-loop-logs/` (see
   [Logs](#logs)), which under a selective policy is fewer than rounds times
   reviewers; `coder_followup_rounds` is the number of coder follow-up turns
   between reviews. Record `flow`, `policy`, and, for `primary-then-panel`,
   `primary_reviewer` as the run was configured.
3. **Metric and finding provenance.** Set the run-level `provenance` to
   `{"source": "<where the figures were read>", "verified": true}` only when
   the figures were checked against those records; otherwise set `verified:
   false` or leave the run out. Never upgrade a run that could not be
   verified. Set `label_provenance` the same way for the maintainer-triaged
   finding `valid` labels. Provenance sources starting with `frozen-fixture:`
   are reserved for the synthetic fixture and are rejected by the real-run
   test.
4. **Contract label evidence.** Record the evidence in
   `review_contract_provenance.source`: either the tool commit used for every
   review round of the run relative to the commit that merged the
   exhaustiveness rule, or the captured reviewer prompt in the per-run agent
   log showing the presence or absence of the rule in every round. Mark it
   `verified: true` only when that evidence covers every review round.
5. **Escaped defects.** Use a fixed escaped-defect observation window of 14
   days after the run's PR merge, identical for both contracts. For a plan-flow
   run the window is measured from the merge of the implementation PR produced
   from the plan. Count only defects reported inside the window and traced to
   the run's merged change, for historical baselines as well as new runs, so a
   longer-exposed baseline is truncated to the same window and a just-merged
   run is not credited with an unobserved zero. Always give the metric its own
   `metric_provenance.escaped_defects` entry, whose `source` records the merge
   date, the window end date, the observation date, and where defects were
   searched (issues and PRs referencing the merged change); the real-run test
   rejects a run that carries `escaped_defects` with only run-level
   provenance. `escaped_defects` may be frozen as `verified: true` only after
   the window has closed. Before that, either wait or freeze the entry with
   `verified: false`, which the per-metric override reports as `unavailable`
   and which makes only that cell's escaped-defect values unavailable while
   rounds and calls stay verified. Do not report a comparison while the window
   is still open for any run counted toward either contract.
6. **Regenerate and check.**

   ```bash
   agent-loop review-evaluation docs/evaluation/review_contract_runs.json \
     --output docs/evaluation/review_contract_report.json
   python3 -m pytest tests/test_review_evaluation.py -q -p no:cacheprovider
   ```

A frozen run looks like this:

```json
{
  "run_id": "pr-<number>",
  "flow": "pr",
  "policy": "primary-then-panel",
  "primary_reviewer": "<reviewer>",
  "review_contract": "exhaustive",
  "review_contract_provenance": {
    "source": "tool commit <sha> (after the rule merged in <sha>) for all review rounds",
    "verified": true
  },
  "provenance": {"source": "PR <number> round metadata and .agent-loop-logs", "verified": true},
  "label_provenance": {"source": "maintainer triage <date>", "verified": true},
  "metric_provenance": {
    "escaped_defects": {
      "source": "merged <date>; window end <date>; observed <date>; searched issues and PRs referencing the merge",
      "verified": true
    }
  },
  "metrics": {"review_rounds": 0, "reviewer_calls": 0, "coder_followup_rounds": 0, "escaped_defects": 0},
  "findings": []
}
```

The zeros above are placeholders for the shape only; never freeze an invented
or estimated measurement.

The policy remains non-default until a separate frozen-history review shows
severity-weighted marginal coverage justifies its latency and cost tradeoff.

Returning reviewers receive fresh full context and an orchestrator-computed
diff summary since their previous review, while still being instructed to
inspect the complete base-to-head diff themselves. Before migration
validation, managed CI, qualification, and merge, the live head and current
requirements/plan contract are re-read. Same-head approvals are reusable only
when they match the exact head, approved-plan or handoff identity, surfaced
requirements, and current acquisition contract. Thus selective scheduling
changes reviewer call selection only; CI health, branch protection,
qualification, auto-merge, and the all-reviewers compatibility behavior remain
unchanged.

Example: with Claude, Codex, and Antigravity required, Codex can own a
`src/worker.py` blocker. After a narrow fix, only Codex is called to clear it;
Claude and Antigravity are paused. Once Codex clears the obligation, the final
sweep calls Claude and Antigravity on the new exact head. Savings count only
the calls avoided by selective scheduling after same-head carries, recovery
skips, and unavailable reviewers have been removed from eligibility, so the
example does not double-count the paused approvals.

### Edited issues during planning (#1390)

A plan-first resume checks whether the issue title or body changed since the
current plan was written. Every planner round record carries a digest of the
normalized issue title and body it was planned against. Comments never count,
so a new comment, including a signed human requirement, is not an edit: the
plan resumes and the requirement is handled as before.

When the issue was edited and the plan is not yet approved, the run logs:

```text
Planning issue #N: issue title/body changed since plan round R (recorded digest A, current digest B)
```

By default it then starts a fresh plan in a new planning scope:

- It first checks the plan reviewer board floor at the new scope start, so a
  refused board posts nothing.
- It posts one orchestrator-authored planning-scope boundary comment that names
  both digests, the archived round R and the new scope start round R+1.
- It starts a fresh plan at round R+1, with no prior plan and no carried
  findings. Round numbers keep increasing, so the earlier rounds and their board
  history stay valid.
- The `--max-rounds` budget restarts at the scope start. With `--max-rounds 5`
  and a scope starting at round 4, planning stops after round 8.
- The earlier plan and its reviews stay in the issue history, but they no longer
  feed the planner or reviewer prompts. They also no longer feed resume, the
  no-progress window, step-back state, force-full replay or approval checks.
  Reviewer-board changes and signed board amendments still apply.

Only a boundary comment written by the authenticated orchestrator account
counts. A lookalike from any other account is ignored and logged. If the run
stops after posting the boundary but before the fresh plan is published, the
next run reopens the same scope without posting a second boundary. An approved
plan is never reopened by an edit, and neither is a plan already handed off for
implementation: a signed child-plan supersession re-plans that plan in place.

For a typo-level edit, pass `--plan-resume-keep-on-issue-edit` to keep the
existing plan:

```bash
agent-loop issue 123 --repo OWNER/REPO --plan-first --plan-resume-keep-on-issue-edit
```

The run still logs both digests, then logs `keeping the existing plan` and
resumes the recorded round with its carried findings. The flag applies to that
invocation only. Child planning and rendered recovery commands never carry it.
The next planner record stores the new digest, so a later run without the flag
does not see the edit again.

#### Reopening an approved plan (#2010)

An approved plan is never reopened implicitly, even after an issue edit (an
edit after approval stops the run instead; see
[edited issue after plan approval](#edited-issue-after-plan-approval-2138)). When
an approved plan can no longer be implemented as written (for example a cost
guard stopped the coder, and you narrowed the issue), rerun with
`--reopen-approved-plan`:

```bash
agent-loop issue 123 --repo OWNER/REPO --plan-first --reopen-approved-plan
```

Before issue recovery runs, and whether or not a reviewer floor is configured,
the run checks whether the approved plan was already handed off. Any of these
counts as a hand-off and refuses the reopen:

- an issue-PR handoff record or a one-shot implementation handoff (any PR
  state);
- a decomposition summary, phase implementation handoff, split-stage handoff or
  split materialization for the issue;
- an open PR that strongly closes the issue for this plan, or an open closing PR
  whose plan cannot be resolved;
- a child issue that already carries the plan's identity, even when the parent
  summary was never posted.

A refusal names the hand-off, posts nothing and invokes no agent. A GitHub
lookup failure also refuses (`cannot verify that plan <hash> was not handed
off`): it is never treated as "not handed off". That includes a child-issue
search or open pull request listing that fails, returns output that is not a
JSON list, has a malformed entry, or may be truncated. An execution decision or topology checkpoint whose
children and PR were never created does not count. When the new plan is
approved for implementation, its execution decision retires those unrealized
records, whatever their plan hash and even with no earlier decision, so they
are never adopted and never block the new topology. This also holds when the
new planner writes byte-identical plan text.

Otherwise the run floor-checks the plan board at the new scope start, posts one
orchestrator-authored planning-scope boundary that says the approved plan
`<hash>` was superseded by operator request, and starts a fresh plan against
the current issue body. "Round 1 of the new scope" is the first round after the
boundary: round numbers keep increasing (an approved round 3 plan reopens at
round 4), and the `--max-rounds` budget restarts there. The earlier approval and
approving board never carry over, even if the new planner writes byte-identical
plan text: the new scope needs its own approvals. The issue does not have to be
edited first.

- With no approved plan in the current scope (no plan, an unapproved plan, or
  the new scope right after a reopen) the flag logs that it has no effect, and
  the usual edited-issue behaviour applies. A rerun never posts a second
  operator-reopen boundary.
- Under `--dry-run` the issue context is synthetic, so the flag only logs
  `dry run; --reopen-approved-plan performs no reopen check and posts nothing`.
- The flag applies to that invocation only. Child planning and rendered
  recovery commands never carry it, and it cannot be combined with
  `--plan-resume-keep-on-issue-edit`.
- Without the flag, an issue edit after approval stops the run unless the plan
  was already handed off or you pass `--keep-approved-plan`; see
  [edited issue after plan approval](#edited-issue-after-plan-approval-2138).
  When the run continues, the `planning is not reopened` log line names both
  digests and suggests `--reopen-approved-plan` (or says the plan was already
  handed off).

The boundary record uses schema version 2 with reason `operator-reopen`.
Releases before #2010 ignore a version 2 record as malformed and would resume
the superseded plan, so take care when rolling back after a reopen.

#### Edited issue after plan approval (#2138)

If the issue title or body changed after its plan was approved, and the plan has
not been handed off yet, a plan-first relaunch stops before implementation. It
invokes no agent, exits with code 4 (an operator decision), and posts one short
comment on the issue. The stop message and the comment give the recorded and
current issue digests and name the two ways forward:

- `--reopen-approved-plan` starts a fresh planning scope, so the plan reviewers
  see the change (see [above](#reopening-an-approved-plan-2010)).
- `--keep-approved-plan` continues with the approved plan as before, for edits
  that do not change scope (typo fixes, added links). The run logs that it kept
  the plan and posts nothing.

```bash
agent-loop issue 123 --repo OWNER/REPO --plan-first --keep-approved-plan
```

The check runs before issue recovery, so it applies whichever route recovery
would take. "Handed off" here means a hand-off record in the issue's own
comments: an issue-PR handoff, a one-shot implementation handoff, a
decomposition summary, a phase or split-stage handoff, or a split
materialization. A child created before its parent's summary, or a legacy
closing PR without a handoff record, is not seen by this check, so the run
stops conservatively; `--keep-approved-plan` clears that stop. A hand-off
record that cannot be read also stops the run.

- **Already handed off.** The run continues as before, but posts a note on the
  issue that it changed after approval and that the pull request or child
  stages may now disagree with the edited body. This applies on every recovery
  route, including a relaunch that resumes the existing PR directly.
- **Unknown or unchanged digest.** Nothing changes: no stop and no comment.
  Planning histories without a recorded digest cannot detect an edit.
- **Dry run.** The issue context is synthetic, so the run only logs
  `dry run; the edited-approved-plan check performs no check and posts nothing`.
- **Child issues.** The same check runs when a parent run plans or resumes a
  child issue. Child planning never inherits `--keep-approved-plan`, so an
  edited child whose plan is approved stops the parent run. To continue, rerun
  the child issue directly with `--keep-approved-plan` or
  `--reopen-approved-plan`.

Each comment is posted once: a relaunch that finds the same comment from the
orchestrator account does not post it again. `--keep-approved-plan` applies to
that invocation only, requires `issue --plan-first`, is never carried into
child planning or rendered recovery commands, and cannot be combined with
`--reopen-approved-plan`. It can be combined with
`--plan-resume-keep-on-issue-edit`, which governs plans that are not yet
approved.

Planning histories written before this release carry an issue digest only on
`primary-then-panel` scheduler checkpoints. An all-reviewers history from before
the upgrade has no recorded digest, so an edit to it cannot be detected; the
run logs that and resumes as before.

### Staged issue plan review

Issue plan review has its own scheduling policy, selected independently of
`--pr-review-policy`:

```bash
agent-loop issue 123 --repo OWNER/REPO --plan-first \
  --plan-review-policy primary-then-panel \
  --primary-plan-reviewer codex \
  --reviewer codex --reviewer claude --reviewer gemini \
  --max-rounds 10
```

`--plan-review-policy` accepts `all-reviewers` (the compatibility default) and
`primary-then-panel`. `--primary-plan-reviewer` is required by the staged
policy, must be on the configured `--reviewer` board, and needs at least one
secondary. `--plan-review-force-full` is the operator override, and
the plan no-progress detector bounds the primary phase (see
[Plan no-progress stop](#plan-no-progress-stop)). All of them
validate independently of `--pr-review-policy`, `--primary-reviewer`, and
`--pr-review-force-full`, so a run may stage planning with full-board PR review
or the reverse. Omitting them preserves today's full-board planning behavior
byte-for-byte: no planning scheduler metadata is written and no reviewer is
paused.

#### Candidate key and generation-1 requirement

Every staged planning decision is bound to one canonical *exact-plan candidate
key*: the ordered tuple of the plan subject, aggregate plan identity,
execution-strategy identity, risk-test-matrix identity, and a deterministic
digest of the surfaced planning-requirement IDs in force for the round. The same
key is used by scheduler records, carried approvals, panel-opening evidence, and
resume. A legacy unversioned plan has no execution-strategy or risk-matrix
identity, so the key cannot be formed; staged planning is refused with an
actionable message instead of degrading silently.

#### Phases and the reviewer-only phase advance

1. `primary`: only the primary plan reviewer is invoked. It rechecks its own
   plan findings on each revision until it approves the exact candidate key.
2. `secondary-audit`: an exact-key primary approval opens the panel. Every
   available secondary without a qualified exact-key approval is invoked with
   the complete issue context and the byte-identical candidate plan the primary
   approved.
3. `remediation`: a narrow revision after the opening invokes the active finding
   owners from the canonical ledger plus the primary.
4. `final-secondary-sweep`: every required reviewer still missing a qualifying
   approval of the unchanged candidate key is invoked.
5. `full-board`: a broad revision after a qualified opening, the automatic
   latch, and the operator override.

`secondary-audit` and `final-secondary-sweep` run as *reviewer-only rounds*: the
loop posts a `plan-phase-advance` record, increments the round number, and
invokes the reviewers against a byte-identical candidate plan with no planner
turn. **Round budget:** each advance costs a round, so staged planning always
consumes more rounds than full-board planning for the same plan. Raise
`--max-rounds` when enabling it. Exhausting the budget while an advance is still
pending reports that cause distinctly from "reviewers still reported blocking
plan issues", naming the outstanding phase and reviewers. Both the advance
record and that diagnostic name the phase that is still *pending* — the panel
audit after a primary approval, the final sweep after a remediation round — not
the phase of the board that just finished.

#### Transition classifier

The planning flow has no diff, so the classifier uses authenticated data only
and never attributes a patch operation to a finding or an owner. It reports
`recheck` when the candidate key is unchanged or differs only in the surfaced
requirement digest (a new signed comment on an unchanged plan); `narrow` when the revision is an
authenticated `semantic-patch-v1` bound to the immediately preceding base
identity whose operations touch only `summary`, `plan_steps`, `deferred_work`,
`plan_actions`, `external_dependencies`, and risk-matrix row add/edit
operations, while the execution-recommendation identity, human-requirement
dispositions, `additional_closing_issue_ids`, and architecture-impact status are
all unchanged; and `broad` for everything else, including a full-state rewrite,
a missing or unbindable sidecar, and an unreconstructible ledger. A routine
remediation revision that edits plan steps and matrix rows therefore stays
narrow and does not latch the complete board on the first revision. A
requirement-digest-only transition raises no automatic latch, but every stored
approval is still bound to the exact key, so each required reviewer re-approves
the identical plan under the new requirement set. A later genuine plan revision,
such as the one that adds the new requirement's disposition, keeps the existing
broad and latch rules. When the unchanged plan also lacks dispositions for the
new requirement set, reviewing it first is skipped: the round invokes no
reviewer and posts nothing, and the orchestrator's disposition blocker goes
straight into a planner revision (with any plan-growth or
`--plan-narrow-staged` directive), whose result the normal scheduler then
reviews. Every required reviewer still freshly approves the final exact plan.
The skip round counts against `--max-rounds`; on the last round the run stops
with a requirement-change budget message instead. An interrupted skip round
reruns idempotently with the same single blocker item. A round that already
holds a reconciliation, withheld parallel outcomes, failed-seat retry state, or
a review that is not bound only to the previous requirement set keeps its
existing path, as does the `all-reviewers` policy. Ownership
always comes from the canonical finding ledger, never from the patch: an active
planning obligation is a `blocking` **or** `same-plan` finding, so a Same-plan
panel follow-up keeps its durable owner and routes the next round to
`remediation` rather than falling through to a final sweep.

The *execution-recommendation identity* the classifier compares is a
contract identity, not a digest of the whole object. It digests the whole
execution recommendation minus only its non-executable narrative: the top-level
`rationale`, the top-level `caveats`, and the `rationale` inside each coupling
constraint. Everything else stays in the identity, including scope-item
requirements and acceptance criteria, `one_shot_delivery`, every child-stage
field, both allocations, and any unknown key, because those are copied into
execution and child-issue data. A semantic patch that replaces
`execution_recommendation` is therefore `narrow` only when the contract
identity is unchanged, which means a narrative-only edit. A same-ID acceptance-criteria
edit is still `broad`. When the recommendation causes a broad classification,
the reason names the changed components and IDs, for example
`cross-cutting plan contract(s) changed: execution_recommendation_identity
(scope_items, scope_items[scope-report])`. The exact-plan candidate key is
unchanged and still digests the full recommendation, so any byte change,
narrative included, invalidates carried approvals.

Before a qualified panel opening, classification changes only the audit
reason, never the board. Broad and narrow transitions both select the primary
alone; a broad one is labelled `strict pre-panel fallback:`. Only an exact-key
primary approval opens the panel.

#### Plan no-progress stop

Under every plan review policy the plan loop shares the PR loop's single
no-progress detector (#2098, stage 2 of #2067; see
[PR no-progress stop](#pr-no-progress-stop)). Before scheduling a round, and
before any scheduler checkpoint or agent turn, the loop derives one observation
per completed planning round from durable records: the plan hash that round
reviewed and the blocking item IDs (`blocking` and `same-plan`) the planner was
then asked to fix. When the `--no-progress-rounds` K (default 3) most recent
completed rounds share the same plan hash and the same non-empty set of
blocking IDs, and the current plan and blocking IDs still match, the run stops
for a human decision (exit 4). It posts one `Plan review scheduling diagnostic`
that names the unchanged items, the plan hash, K, the plan size and, when one
exists, the newest step-back alternative summary, and it writes no round record.
The panel is never convened automatically.

The window restarts, so no stop follows, when the plan or its blocking IDs
change, at a reviewer-only phase advance, a closed-incomplete round, an issue
edit, or a newly signed planning requirement (a round counts only with
affirmative evidence that it was reviewed under the same requirement set, so
keyless legacy rounds do not count once a requirement is surfaced). Degraded
`primary-then-panel` history (`absent`, `invalid`, or `contradictory-key`)
skips the detector with a log line. The plan hash compared here is the plan's
content identity, which ignores the planner's per-round disposition notes and
matrix audit (free-form plans and older records use the rendered plan hash).
Matrix plans are always revised through semantic patches. When the planner
disputes or cannot address the blocking items, it returns a dispositions-only
hold (`"operations": []`) that keeps the plan unchanged, so repeated holds
fill the window (#2156). A planner that keeps rewording an unchanged design is
still bounded only by `--max-rounds`. To continue after the stop:

- rerun with a larger `--no-progress-rounds` (the run stays bounded by
  `--max-rounds`);
- narrow the scope with a signed human decision, or edit the issue title or
  body (by default the next run starts a fresh plan in a new planning scope, see
  [Edited issues during planning](#edited-issues-during-planning-1390));
- under `primary-then-panel`, rerun with `--plan-reset-stall-streak`
  (one-shot). It skips the detector for that invocation's first staged round
  and stamps that round's prelaunch checkpoint, in whichever phase (primary or
  post-panel), as a durable window boundary, so rounds numbered below it never
  count again, also on later flagless reruns. Child planning, isolated
  providers, and rendered recovery commands never carry the flag; or
- rerun with `--plan-review-force-full` to authorize the complete board.

Because the decision is recomputed from durable records, rerunning with unchanged
flags stops again at the same point before any agent turn. The retired
`--plan-primary-stall-rounds`, `--plan-step-back-rounds`,
`--plan-step-back-escalation-rounds` and `--plan-sweep-rounds` were removed in
#2162: argparse rejects one as an unrecognized argument (exit 2, #2191); use `--no-progress-rounds`. History
export labels the
stop `plan-no-progress` and keeps the `plan-primary-stall` and `plan-step-back`
labels for older comments.

**Upgrade note:** planning runs that stopped at the primary stall (default 8) or
the step-back escalation now run until K identical plan rounds or
`--max-rounds`.

#### Plan step-back turn

A run can deadlock when the plan has grown past a plan-growth signal and the
primary raises a **new** edge case every round: each planner revision patches
that one case and the plan grows. Under `--plan-review-policy primary-then-panel`
the loop acts on that pattern with a prompt; it never stops the run. The trigger
is code; the content of the alternative stays with the planner and the reviewers.

When the current one-shot plan has crossed a plan-growth signal and the primary
has blocked two consecutive rounds on **new** mandatory findings since the
crossing (an internal threshold), the next planner turn is a dedicated
simplify-or-re-scope revision. It must not patch the newest finding: it proposes
a materially simpler alternative design (or, when `--plan-execution-mode` is
`auto`, `plan-only`, or `implement-by-phase`, a split into stages, with
scope-ledger preservation still enforced), states the trade-offs, and says which
prior findings the alternative dissolves or defers. Under `implement-one-shot` a
split cannot become staged execution in the same run, so the planner offers a
simpler one-shot design or an explicit caveat recommending that the issue be
re-filed as staged work. Reviewers of that candidate are told to judge the
alternative on its merits, and the revision goes to review like any other. Blocks
that only repeat an unresolved finding, and findings classified as future
follow-ups, do not count. A step-back already pending from earlier rounds is
granted on any blocking primary review, repeat-only included.

The step-back episode is re-derived by replaying the primary reviews, never from
recorded entries. While an episode is open no second step-back is requested; a
primary approval of the step-back candidate, a panel opening, a reset, or an
issue edit ends the episode and re-arms the trigger from fresh blocks. The
approval-time plan-growth gate is unchanged: a crossed one-shot plan still cannot
be approved without a reviewed `one_shot_growth_justification`.

**Episode anchor (#1278).** While a step-back episode is active, the simplified
design stays the anchor. The orchestrator derives it from the step-back
candidate's recorded structured response: the dissolved items are its resolved
prior-item dispositions (notes starting `dissolved:` are preferred, which the
step-back turn asks for; a candidate without that prefix falls back to every
resolved entry) and the trade-offs are its `summary`. Every planner revision
prompt in the episode, whatever the revision kind (the narrowing revision under
`--plan-narrow-staged` included), says to address the findings
within the simplified design. Growth-guard, inherited-guard and supersession
revisions follow a primary approval, which closes the episode, so they carry no
anchor. Reversing a dissolution needs a line
`reintroduces dissolved item <ID>: <why the simpler design cannot meet the
requirement otherwise>` in the summary or a disposition note. Primary-phase
reviewer prompts, the step-back candidate's review included, list the dissolved
items and trade-offs and ask whether each blocking finding `requires reversing
dissolved item <ID>` or is `satisfiable within the simplified design`. That is
the reviewer's judgement only; findings are never filtered or reclassified on
it. Prompts show notes for the first 12 dissolved IDs and bare IDs up to 100, but
matching and reporting always use the complete ID set. A reset round's reviewer
prompts carry no anchor, and the anchor ends with the episode. Detection of a
reversal depends on the declaration: a silent reintroduction is not detected.

The state is derived from durable review records by replay, so a fresh run and a
resumed run request the same step-back. Legacy `step_back_entries` on old planner
records are still decoded but never read, and no longer written; a malformed
legacy entry no longer suppresses anything.

#### Plan sweep trigger and finding provenance

The step-back arms only after a one-shot plan crosses a plan-growth signal, so a
primary that raises new findings round after round on a plan that stays below
the signals is never reached by it (#1505). Under `--plan-review-policy
primary-then-panel` the sweep addresses that pattern. It never stops a run.

- The sweep request (an internal threshold of two; the retired
  `--plan-sweep-rounds` was removed in #2162). Once the primary has
  blocked two consecutive primary-phase rounds with new mandatory findings, its
  next review prompt carries a sweep request. The request lists the finding
  classes it already raised (the newest 12 IDs and first lines, with an
  `and N more` line for the rest) and asks for one exhaustive pass over the
  whole plan that reports every remaining in-scope defect, including siblings
  of the listed classes, in that review. The blocking-scope rules, the
  same-plan/future classification and the approval rules are unchanged. The
  request is repeated on every later primary round while the streak continues.
  It is independent of the plan-growth gate and of the step-back; when both
  apply in one round the reviewer sees the step-back notice and the sweep
  request. The planner and the
  secondary panel never see it, and it stops once the panel opens.
- `--plan-sweep-reasoning-effort LEVEL` (off by default). Runs only the
  primary's sweep turn at this effort, in a fresh provider session, and its
  signature reports that effort. Every other turn keeps its configured effort.
  The value must be supported by the primary's backend (Codex or Claude) and is
  rejected before any agent turn otherwise; a Gemini or Antigravity primary
  ignores it with a log line.

`--plan-sweep-reasoning-effort` requires `--plan-review-policy primary-then-panel`
when set, and child-planning cycles inherit it. The same applies to
`--plan-provenance-baseline-max-chars`, described under finding provenance
below.

A review counts toward the sweep streak when the primary blocked and at least one of its new
`blocking`/`same-plan` items counts. Future follow-ups never count, and neither
does a new finding whose normalized text repeats a carried unresolved item: the
orchestrator marks it at minting with `repeat_of` (the duplicate stays an
ordinary finding for the planner). On a review after the primary's first, a
finding tagged `revision_introduced` does not count; untagged findings do, so
omitting the tag cannot suppress the trigger. On the primary's first review
every mandatory finding counts whatever its tag. A repeat-only, future-only,
approved or unresolvable review ends the streak, and so does a round with no
counted primary review. The streak uses the step-back's retirement rules: an
issue edit, a `--plan-reset-stall-streak` checkpoint (the reset round itself
gets no sweep), a panel opening, a phase-advance or invalid scheduler record, or
a review without its same-round primary checkpoint retires it. The decision is
derived from durable round records, so a resumed run asks for the same sweep.
The orchestrator records `plan_sweep: true` on the swept primary review record.

**Finding provenance.** Under `primary-then-panel`, each plan review prompt
after the reviewer's first carries a previous-plan baseline against the plan
that reviewer last reviewed, resolved from the durable planner record by plan
subject and hash. It is rebuilt from GitHub records by a deterministic
selector, so compact prompts, fresh sessions and resumed runs get the same
baseline, and it always sits in the volatile per-round part of the prompt,
never in the cacheable stable prefix. The selector tries four forms in order
(#1516):

1. `diff`: the unified line diff (3 context lines), when it fits the diff
   budget.
2. `compact-diff`: a sentence-level diff. Lines are matched first. A replaced
   line shows only its changed sentences or table cells (split after `.`, `!`,
   `?` or `;` and on ` | `), with one unchanged unit of context. A changed unit
   longer than 600 characters shows only its changed words, with 12 words of
   context. Wholly added or removed lines are shown in full. Long canonical
   plan lines (a single step or table row can reach 18k characters) make the
   unified diff larger than the plan itself after a one-word edit; the compact
   diff shows only the edit. It must also fit the diff budget.
3. `full-baseline`: the full text of the previous reviewed plan, fenced and
   labelled as baseline data, not instructions, for the reviewer to compare
   with the current plan. It must fit the hard budget.
4. `unavailable`: the reviewer is told to omit `provenance` rather than guess.
   This is kept only for an unrecoverable previous plan, a disabled budget, or
   a previous plan over the hard budget.

The diff budget is max(12000, half the current plan's characters), capped by
the hard budget `--plan-provenance-baseline-max-chars N` (default 120000, `0`
disables the baseline so every later review gets the unavailable notice). A
diff over half the plan costs nearly as much as the full baseline and is
harder to read. Below a 24k-character plan the 12000 floor keeps the #1505
behaviour. Like the sweep flags, a non-default value requires
`--plan-review-policy primary-then-panel`, and child-planning cycles inherit
it. A first review and an identical plan keep their own notices. Each round
logs one line per invoked reviewer,
`Planning round R: <reviewer> provenance baseline: form=<form> chars=<n> plan_chars=<n> from_round=<k>`,
where `chars` is the payload size (the diff or the previous plan, without
framing). Payload text that resembles a `BEGIN`/`END` fence line (three or
more hyphens before `BEGIN` or `END`) is escaped with a backslash before its
hyphens, after the diff marker in the diff forms, so planner-authored text
cannot appear to close the baseline data early; the block then says so, and
`chars` counts the escaped payload. The orchestrator records the same form and size on that reviewer's
round record as `provenance_baseline: {"form": ..., "chars": ...}`; the field
is omitted when no baseline applies, and a malformed stored value decodes as
absent.

Reviewers tag each new
`blocking_plan_issues` and `same_plan_followups` finding object with
`"provenance": "revision_introduced"` (a change shown by the baseline
introduced it) or `"pre_existing"` (it was already in the plan they last
reviewed). A first review, an unavailable baseline, and future follow-ups
carry no tag. The tag is advisory telemetry: it never changes classification or
approval, it is persisted on the minted item as `provenance`, and each plan
round logs, per reviewer, its new mandatory findings by provenance with the
repeat count, the first-review flag and the sweep flag. The
[outcome history export](#outcome-history-export) reports the counts.

#### Proactive generalization guidance and finding history

The step-back trigger above is reactive. Independently of it, every planner
revision prompt and every coder fix prompt (PR fix loop, same-PR follow-up, and
CI repair; not the merge-conflict prompt) carries standing guidance: compare the
newest finding with earlier rounds of this run, fix the whole class at its root
with one parametrized test, state it as `Generalization: this generalizes the fix
for [<item-id>]: <rule>`, and keep any broader refactor as a future follow-up.
The prompt also lists a bounded history (#1273): earlier rounds' findings,
resolved ones included, with their `path:line` references and open, deferred, or
resolved status read from the live ledger, plus the agent's own previous fix
summaries. Findings first raised in the current review round are not repeated.
The history keeps at most the newest 6 rounds and 6000 characters (whole oldest
rounds are dropped and the omitted count is reported). If it cannot be built the
prompt says it is unavailable and the guidance stays. A response that declares a
generalization is logged as `declared a generalization (proactive|step-back-directed)`;
nothing is persisted and the step-back trigger is unchanged.

#### PR no-progress stop

One detector replaces the PR step-back sibling, non-convergence,
approach-alternative and unchanged-head stops (#2097, stage 1 of #2067).
`--no-progress-rounds K` (default 3, minimum 1; `0` or a negative value is
rejected, so the detector cannot be turned off and `--max-rounds` stays the
outer bound) stops the PR fix loop at the human-decision boundary (exit code 4)
when the K most recent completed rounds ended with the same head SHA and the
same non-empty set of blocking item IDs, and the live candidate (the current PR
head and the current blocking IDs) still equals that repeated observation.

- **Observations.** Round N is observed through the newest PR coder record
  numbered N+1, which already carries the settled round-end ledger and the head
  the follow-up was dispatched from; a historical record without a dispatch
  head falls back to the round's single reviewed head. This works in every
  review mode, including the default sequential all-reviewers mode, which
  writes no reconciliation summary. A round is not an observation, and breaks
  the window, when it has a closure boundary (closed-incomplete) or an
  unvalidated closure summary, has no
  complete review, has no follow-up coder record, or was dispatched from a
  different head. Round numbers in the window must be contiguous.
- **Blocking IDs.** Blocking and same-PR findings count. Future items, inert
  converted findings and tombstones, and machine or human exact-head
  obligations (CI failures, evidence requests) do not. An empty set never
  stops.
- **Where it runs.** At the coder dispatch, after the round's reconciliation
  and before the round-limit exit, using the durable history plus the
  just-settled round; and at round start, before any reviewer is prompted,
  using durable history only. The second site catches a resume after K
  completed rounds. A head that moved after the last review (a coder push, an
  external push or a rebase) never matches the window, so the new head is
  always reviewed first. The stop writes no round metadata; a fresh run and a
  resumed run reach the same decision for the same history.
- **Evidence-stall precedence.** When every unchanged item is a finding tagged
  with risk-matrix rows still unsatisfied at the dispatch head, the stop is
  deferred so the [evidence-only stall](#pr-evidence-only-stall-stop) decides
  first at the same dispatch. If the evidence stall stops, it wins and no
  no-progress message is posted; otherwise the deferred stop fires before any
  coder turn (or before the round-limit exit and merge-conflict handling,
  where that decision is not evaluated). Round start applies the same test,
  so a tag naming an already verified row, or a head without usable matrix
  evidence, still stops there; only such an evidence-owned window is left to
  the dispatch.

**Stop message.** One message names the head, K, the round range and the
sorted unchanged item IDs with each item's first line (the first 20, then
`and N more`). Optional sections appear only when available: the total PR size
from the merge base with the base branch (a scope-growth signal), the newest
coder record's unsuperseded run-tests receipts and run-tests tool identity,
the non-array `test_observations` citation diagnosis read back from that
record, so a resumed stop shows it too (`The coder's test_observations were not a JSON array (same-agent
re-asks attempted: yes|no); N run-tests receipt(s) from that turn went
uncited, so the blocker may be a tool format problem rather than a code
defect.`), the newest step-back `Approach alternative:` excerpt at that head,
and, for a PR bound to a planning child issue, the child-plan supersession
route (post the signed supersession record on the child issue and rerun the
child resume command). It offers: (1) continue with a larger
`--no-progress-rounds`, bounded by `--max-rounds`; (2) accept a stated
limitation or narrow the scope with a signed human decision that resolves or
defers the items, then rerun; (3) redesign or push a change and rerun (a new
head starts a new window).

**Posted diagnostic.** The stop also posts one plain
`PR review scheduling diagnostic (round N): ...` comment, so it is visible in PR
history and in the [outcome history export](#outcome-history-export) as
`pr-no-progress`. A message over 40,000 characters is cut to its first line and
as many following whole lines as fit, then an omission note, while the CLI
output keeps the full text. It is audit text only: resume re-derives the stop
from round records, and a rerun that stops again posts one more. Posting is
best-effort: a failure is logged as a warning and the run still stops with
exit code 4 and the same message.

**Retired flags.** `--pr-step-back-rounds`, `--pr-step-back-line-window`,
`--pr-non-convergence-rounds` and `--sub-item-stall-rounds` were removed in
#2162 after one release as ignored no-ops. Since #2191 argparse rejects one,
with or without a value, as an unrecognized argument (exit 2); use
`--no-progress-rounds`. The advisory
sub-item stall report now uses the `--no-progress-rounds` window. Legacy
`step_back_entries` and stall fields in old round records still decode and are
ignored by every stop and routing decision; new coder records keep writing
`step_back_entries` only as an audit record that the history export's
`step_backs` metric counts.

#### PR step-back turn and reviewer sweep

Step-back stays a prompt technique and never stops the run by itself. When a
tracked reviewer (each configured reviewer, or only the primary under
`primary-then-panel`) has blocked 3 consecutive rounds with **new** mandatory
findings whose `path:line-range` references cluster on one file span (gaps of
at most 40 lines), the next coder turn is a step-back: do not patch only the
newest finding, and choose one of two answers. Either name the common root,
fix the whole class with one rule, add a parametrized test covering every
branch, and begin the `summary` with `Generalization:` and the rule; or, when
the approved approach itself generates this class, begin the `summary` with
`Approach alternative:` and name a materially smaller alternative (for example
removing or relaxing an existing check) without redesigning beyond the plan.
Either revision goes to review like any other; an `Approach alternative:`
proposal is reviewed normally and is quoted in a later no-progress message if
one fires at that head. Repeats of an unresolved finding, future follow-ups,
findings without a line reference, and blocks on unrelated files do not count.
Several reviewers triggering at once share one coder turn.

The trigger is derived only from the reviewer's per-head review records, never
from recorded step-back entries, so a live run and a resumed run route
identically. Windows do not overlap: after a trigger at round t, the next one
needs 3 fresh qualifying reviews after t. References are projected from the
finding text, its `fix_scope`, and every sub-item statement, and are mapped to
the head the coder follow-up was dispatched from through `git diff` hunks, so
the coder's own pushes do not hide or invent members. A location is `SHIFTED`,
`REWRITTEN` (replaced within the window), or `UNMAPPABLE` (deleted, moved, a
rewrite that spilled beyond the window, or an unreadable diff); unmappable
locations never contribute.

The review of the head that follows a trigger, and only that review, asks each
triggering reviewer for a **sweep**: enumerate every remaining instance of the
pattern with a `path:line` reference, as no finding (none left), a plain
finding (one), one finding with sub-items (2-12), or several findings of at
most 12 sub-items each (more). A new finding in the same cluster after the
step-back is reviewed and fixed like any other; persistent lack of progress is
the no-progress stop's concern.

**Unattainable evidence.** Both PR review prompts tell reviewers that evidence no
available agent session or configured CI runner can produce (for example a run on a
platform with no runner, a real external service, or specific hardware) is
human-only: it belongs only in `exact_head_evidence_requests`, never in
`blocking_items`, even when the same review also has code findings. The evidence
freeze then routes it to a human instead of the coder.

#### PR evidence-only stall stop

A risk-matrix citation obligation can only be satisfied by tool-captured test
observations. When the coder cannot capture admissible evidence (repeated
`capture_incomplete`, a launcher the probe does not recognise), a PR can spend many
rounds on evidence bookkeeping while CI is green and the diff is clean. The flag
`--pr-evidence-stall-rounds K` (default 2, `0` disables; a negative value is
rejected like `--pr-evidence-capture-attempts`) stops that loop at the human-decision
boundary (exit code 4) before the next coder turn.

**Tag.** A `pr_review` `blocking_items` entry may be an object with an optional
`evidence_row_ids` array: `{"text": "...", "evidence_row_ids": ["row-id"]}`. It marks a
finding whose sole demand is admissible citation evidence for those approved
risk-matrix rows. The tag is accepted only on `blocking_items` and only when the
approved plan has an applicable matrix; row IDs must be unique and name enforceable
approved rows. Unknown IDs, duplicates, or a tag without a matrix are rejected and re-asked
to the same reviewer, whose corrected response keeps each valid tag verbatim. The
tag is fixed when the orchestrator mints the item and stays on that stable item
through ordinary `unresolved` dispositions (no re-declaration, no duplicate item); a
reviewer who raises a new blocking item gives it its own tag. It is persisted on the
item in round metadata, and a malformed stored tag degrades to an ordinary finding.

**Classification.** The unsatisfied-row set is derived only from orchestrator-written
state: the canonical `risk_test_matrix_evidence` and diagnostics on the coder record
whose resulting head equals the current PR head, bound to the currently approved matrix
identity. Enforceable rows whose canonical status is not `verified` are unsatisfied.
Each row's explanation starts with `canonical-status:<status>` followed by the sorted
row-specific diagnostic codes (for example `capture_incomplete`, `launch-integrity`,
`checkout-head-mismatch`, `semantic-correction-exhausted`), so no row is listed with an
empty explanation and no code is invented. A tag naming a verified row makes the item an
ordinary finding; evidence for a different matrix identity, absent matrix evidence, or a
head with no bound coder record never qualifies.

A review round qualifies only when every open mandatory reviewer item carries a tag
that is a subset of the unsatisfied rows, the only open machine obligations are
`human-exact-head-evidence`, no check on the head is failing or infrastructure-stalled,
and no evidence freeze is live. Failing checks are observed on the dispatch path after
the existing post-review check snapshot and CI reconciliation, so a failure with no
earlier CI obligation still disqualifies the round.

**Window and stop.** Each coder follow-up record carries an `evidence_stall` snapshot
(`review_round`, `review_head`, `matrix_identity`, `qualifies`, sorted
`unsatisfied_row_ids`, sorted `reasons`) classifying the review that preceded it; the
coder record is numbered one past the review round, so the snapshot's `review_round`
must equal the record number minus one, and the snapshot must be internally
consistent: `qualifies` is true exactly when `reasons` is empty, every reason belongs to
the closed reason set, row IDs are unique, and a qualifying snapshot names its head,
matrix identity, and at least one row. A snapshot that fails these checks decodes as
invalid. The stop fires when K consecutive review rounds
qualify with an identical unsatisfied-row set under the same matrix identity. A round
with a code finding, a failing check, another machine obligation, a changed row set or
matrix, or a missing or invalid snapshot resets the window, so a code-finding round
followed by one evidence-only round never stops the run. Snapshots are written even when
K is `0`, so re-enabling the stop evaluates history deterministically. Nothing is taken
from agent output, so a resumed run (or a rerun after the stop) reaches the same
decision from posted records; the stop attempts one bounded best-effort GitHub
audit diagnostic before re-raising the full human-decision exception.

**Stop message.** It names the PR, the exact head, the approved matrix identity prefix,
K, and each unsatisfied row with its explanation, then offers: (1) continue so the
coder retries capture (rerun with `--pr-evidence-stall-rounds 0` or a larger K);
(2) convert the rows to the operator evidence freeze, by rerunning with
`--pr-convert-evidence-rows <rows>` (the message names the exact row list);
(3) override with a signed human decision through the existing signed-requirement path.

**Automatic conversion (#1325).** `--pr-evidence-capture-attempts N` (default 2, `0`
disables automatic conversion) converts a row into a converted-row evidence obligation
(see [Exact-head human evidence freeze](#exact-head-human-evidence-freeze)) once N
consecutive coder attempts were capture-limited for it. Each review snapshot records
`bound_attempt_round`, the round of the coder record whose evidence that review bound,
so every attempt is paired with the review that judged it; the first attempt is the
issue-implementation record, which has no snapshot of its own. An attempt counts for a
row only when its review qualified, the row was in that review's unsatisfied set, and
the bound record's classification is `capture-limited` for the same matrix identity and
head. A verified, absent or not-capture-limited attempt, a legacy snapshot without
`bound_attempt_round`, or a review that re-judged the same coder record ends the run and
the count restarts. Aggregate diagnostic codes never qualify a row: the same
`inadmissible-execution` code converts for an incomplete capture and never for an
authoritative failure.

Conversion is evaluated and persisted before the stall window. With the defaults K=2
and N=2, a row that was capture-limited for both attempts converts instead of stopping.
The conversion writes one `evidence-conversion` summary record before any dispatch,
carrying the post-conversion ledger, an audit (`source`, matrix identity, head, and per
row the obligation identity and item ID, owners, converted finding IDs and attempt
rounds), the review's stall snapshot, and the round of the repeat. The coder is not
dispatched and no coder follow-up record is posted: the complete configured board
re-reviews the same head inside the same round (the round number and budget do not
advance), every reviewer is invoked fresh with the converted obligation in its prompt,
an approval recorded before the conversion is never carried, and no signed-input
response semantics apply. A restart between the conversion record and the repeated
reviews resumes the repeat; a reviewer that already reviewed after the conversion is
resumed normally. The conversion record is a same-round visibility boundary (#1664):
reviews posted before it belong to the pre-conversion pass, so they never make the
repeat a partially published round and are never resumed as repeat reviews. A reviewer
whose withheld pre-conversion outcome is still spooled is invoked fresh, because staging
the repeat discards that spool. Within the repeat the partial-publish guard is unchanged:
once one repeat-pass review is public, a reviewer that still needs a fresh turn stops the
run fail-closed (the repeat keeps its own route), with no deletion advice. A
conversion record not authored by the authenticated orchestrator account, or whose
audit is rejected, sets no boundary. A review that raises nothing new is evidence-only and approving, so
the run reaches the final freeze; a new code finding dispatches the coder instead.
Converted rows leave the stall window's unsatisfied set and never re-mint.

**Residual tags.** A finding keeps its original `evidence_row_ids` as provenance and
gains the converted subset. The residual (tags minus converted rows) is what the stall
classification and further conversions read, so a finding
tagged A,B with only A converted still demands B, and B can convert later. Only when no
residual remains does the finding move to the terminal `converted` status, which is
never mandatory, never counted as resolved, and hidden from reviewer prompts. A new tag
naming a converted row is an ordinary finding.

**Operator conversion.** `agent-loop pr N --pr-convert-evidence-rows ROW[,ROW...]`
converts the named rows before any reviewer or coder runs in that invocation. Every
named row must be in the unsatisfied set derived from the coder record bound to the
live head and not already converted (pending or cleared); any other ID, a duplicate, a
missing applicable matrix, an unbound head or an active freeze fails the whole list.
This validation is read-only and runs before any startup comment or activation
(board-change link, plan-handoff audit, recovery handoff) and before any agent runs, so
nothing is posted for an invalid list. On the ordinary `agent-loop pr N` path it runs
right after the PR-bound approved plan is recovered read-only from the linked issue's
handoff. The conversion is persisted in the same audit record
(`source: operator`), and every reviewer then reviews fresh. The flag is one-shot:
rendered rerun commands never replay it. A run interrupted after the operator
conversion record but before the repeat finished resumes as the same full-board
repeat without the flag: the admitted operator record names its round, so the board
is not narrowed and no approval from before the conversion is carried (#1664). As with
an automatic conversion, reviews posted in the round before the conversion record are
not same-round peers of the repeat.

**Authority.** Conversion audits, signed-evidence references, capture classifications
and `bound_attempt_round` are admitted only from comments authored by the authenticated
orchestrator actor. A resume that finds any of them hydrates comment identities over
REST and resolves the actor, and an incomplete read stops before any agent runs; a
mid-run reread leaves an uncovered record unadmitted. A foreign-authored or
unauthenticated record keeps its ordinary content but grants no conversion,
restoration, operator-signed status or counted attempt, and a foreign conversion
record is not used as a resume handoff. In dry-run, history grants no such authority.

**Precedence.** The existing evidence freeze, approval and finalization, round limit,
and merge-conflict handling run first and unchanged; the stall
decision runs only on the ordinary path to a coder dispatch, makes no check API call of
its own, and is not evaluated on a merge-conflict round. On the final allowed round the
round-limit exit wins. The tag is reviewer-declared: the orchestrator verifies that the
named rows are unsatisfied at the head, but cannot prove that a reviewer did not fold a
code concern into a tagged item.

**Unchanged-head follow-ups.** A follow-up that leaves the PR head where it was can still
produce verified citations. Evidence is authenticated against the current head alone,
whether or not the follow-up moved it; the orchestrator does not classify the addressed
items to guess whether a push was expected. A selected receipt is admissible only when
the assigned checkout head equals the current PR head, which also rejects unpushed
commits as `checkout-head-mismatch`; the tracked tree is clean, which rejects uncommitted
edits; the tree digest matches; the execution selector is in the current turn catalog;
and the receipt is attributed to the current head, which rejects a receipt from an older
head as `head-mismatch`. Whether test evidence alone answers a code finding is the
reviewer's decision in the next round. An unchanged head is re-reviewed like
any other; the [no-progress stop](#pr-no-progress-stop) fires only once K
completed rounds end with the same head and the same blocking items. Evidence
progress that makes a reviewer resolve an item changes the item set and so
restarts that window; the per-head evidence-progress grant of the retired
unchanged-head limit (#1626) no longer exists.

#### Operator evidence waivers

When the only blocker is a risk-matrix evidence row the loop cannot verify
(for example a row that stays `stale/unverified` with `inadmissible-execution`
although the tests behind it exist and passed), a trusted human can accept that
row's evidence at one exact head (#2217). Post a PR conversation comment that
holds exactly one fenced code block whose info string is `evidence-waiver`, and
end the comment with a standalone `-- Human Reviewer` line with nothing after
it:

````
Accepting the evidence for estimate-ownership at this head.

```evidence-waiver
{"schema_version": 1, "pr_number": 2458, "head": "<full 40-character head SHA>",
 "row_ids": ["estimate-ownership"], "reason": "<why the unverified evidence is acceptable>"}
```

-- Human Reviewer
````

Rules:

- **Who.** Only an author live-verified against `--human-reviewer-trusted-actor`
  (login and numeric ID) can waive. Without configured trusted identities every
  waiver fails closed with a diagnostic. A PR review, an issue comment, an agent
  response, an orchestrator notice, or a comment whose complete body carries an
  agent signature, a protocol marker or anything after the human signature never
  waives.
- **Format.** Exactly the keys `schema_version` (1), `pr_number`, `head`,
  `row_ids` (unique enforceable approved-matrix rows) and a non-empty `reason`
  (no `<...>` placeholder), plus optional `acknowledged_failing_row_ids`. Any
  defect (duplicate or unknown keys, a different PR, an unknown row, two blocks)
  rejects the whole block, and the rows keep blocking.
- **Failing rows need acknowledgement.** Read from the capture classification
  of the coder record bound to the head, a row with a per-row authoritative
  failure (failed or timed-out status, or a failed/timed-out selected receipt),
  every row of a record whose test history holds an unsuperseded failed or
  timed-out run (record-wide journal failure), and a row with no decodable
  classification (unclassified) can be waived only when it is also listed in
  `acknowledged_failing_row_ids`. Capture-limited rows need nothing.
- **Head scope.** The waiver applies only at the named head; any new commit
  lapses it and the row blocks again. Nothing is stored locally: every round,
  including a resumed run, re-derives the waiver from the live comment, so a
  deleted or edited comment changes the outcome.
- **Effect.** The row is shown as `accepted by operator (waived)`, never as
  verified. A converted-row obligation for it, and an evidence-tagged finding
  whose remaining rows are all waived, stop blocking for every reviewer. Code
  findings, findings that still name an unwaived row, other rows and CI keep
  blocking, and reviewers still review the code. The coder is not asked to
  classify a waived finding, the coder's published matrix shows the row as
  waived (with its canonical status), and under `--pr-human-evidence advisory`
  a waived converted row is not a human check that holds the merge. A PR
  stopped by the no-progress
  gate, or frozen on a fully waived converted row, resumes at the same head
  (the freeze releases with reason `operator-waived`).
- **Visibility.** Each round posts an "Operator evidence waivers" record listing
  the applied waivers (row, login, head, reason, source) and any lapsed, rejected
  or ignored ones; the reconciliation summary, a stop notice, the merged or
  merge-ready record and an advisory "Human checks requested" hold repeat it. Evidence-only no-progress and evidence-stall
  stops print a pre-filled template with the blocking rows and the
  acknowledgement groups.

#### Qualified panel evidence

A qualified panel opening is derived from comment order: an operator-sourced
planning force-full record, or a `secondary-audit` planning scheduler record for
candidate key K that lists the primary as approved and is preceded by the
primary's own approved plan review of K. Premature secondary plan reviews,
`full-board`/`remediation` checkpoints, and unattributed or automatic latches
recorded before an opening are unqualified artifacts: they are listed in the
audit, excluded from approval, ownership, and resume accounting, and supplied to
a re-invoked secondary only as non-authoritative superseded context.

#### Degraded planning history and the diagnostic stop

Degraded planning history is partitioned into exactly four disjoint classes with
one outcome each, so the same durable history can never both continue and stop:

| Class | Condition | Outcome |
| --- | --- | --- |
| A `absent` | The record carries no scheduler fields at all (every legacy and full-board planning comment). | Conservative fallback; continue. |
| B `invalid` | Scheduler fields extracted but are partial, malformed, or internally contradictory. | Conservative fallback; continue. |
| C `contradictory-key` | The record decodes valid but a persisted plan component (subject, aggregate plan, execution-strategy or risk-matrix identity, or key generation) contradicts the canonical plan. A difference only in the surfaced requirement digest is a requirement change, not a contradiction, and keeps the history intact. | Conservative fallback; continue. |
| D transport failure | The planning round-metadata record set cannot be extracted at all. | Stop with the planning diagnostic. |

Before a qualified opening the fallback re-invokes only the primary with full
context under a `strict pre-panel fallback:` reason and latches nothing; after
one it selects the complete board under a `post-panel fallback:` reason and
raises the durable `automatic` latch.

Degradation is scoped to the current *recovery boundary*: the latest valid
planning scheduler checkpoint. An invalid record written before that checkpoint
stays listed in the audit but grants no phase authority and no longer degrades
later rounds, so a class-B fallback costs one round and then the run advances on
its next exact-plan primary approval instead of repeating the primary-only turn
until `--max-rounds` is exhausted.

The persisted planning policy is immutable for the run, and that is checked
under **both** policies. Restarting an issue that already carries a staged
planning contract with the compatibility default stops with an actionable
message naming the persisted contract instead of silently continuing on a
different one. A different primary or reviewer board is a recorded plan board
change instead (#1377), unless the plan is already completely approved.

The run stops with a plain `Plan review scheduling diagnostic` comment, and no
reviewer and no planner turn, in exactly four cases: an active plan finding
pending on a configured secondary with no qualified opening; an interrupted
round holding a premature blocking secondary plan review; the primary-phase
stall stop; and the class-D transport extraction failure.
`--plan-review-force-full` recovers the first three
only. It can never recover class D, because approval, ownership, and
qualification accounting all depend on a readable record set — restore the
missing planning round-metadata records and rerun instead.

When the override authorizes the complete board, each superseded pre-panel
secondary plan review is named in the posted audit, excluded from approval and
ownership accounting, and replayed to its own author — and to no other
reviewer — as an explicitly non-authoritative `Superseded pre-panel plan review
context` block in that reviewer's fresh plan review prompt. The block is
bounded, states that the earlier claims are not findings, not plan-item
dispositions, and not approvals, and instructs the reviewer to re-raise any
concern that still holds as a new finding of the fresh review rather than
dispositioning it as a prior plan item.

#### Carried approvals and signed human requirements

An exact-key approval is carried across rounds only when the stored record
matches every component of the current candidate key *and* itself carried
`HUMAN_REQUIREMENTS_RESOLVED` for exactly the currently surfaced
planning-requirement ID set. Plan reviewer records persist those IDs only when
the approval actually carried the acknowledgement, so a carried approval can
never satisfy the signed-requirement gate vacuously. Any plan revision, and any
added, edited, replaced, or withdrawn signed requirement, changes the
requirement-digest component of the key and invalidates every carried approval.
The final gate evaluates every required reviewer, carried and current alike; a
carried approval that fails the key or acknowledgement comparison blocks
approval and re-invokes that reviewer rather than being repaired in place. Plan
item numbering, disposition reconciliation, deferred stages, child-stage
topology, and decomposition decisions are never changed by scheduling.

At the approval-to-implementation boundary the loop re-reads the issue, and the
authoritative parent issue when there is one, and stops whenever the surfaced
signed requirement set differs at all from the set the plan was reviewed
against. An addition and a withdrawal are equally disqualifying: every plan
review and every carried approval was bound to the earlier requirement digest,
so the message names the added and withdrawn IDs and you re-run planning rather
than carrying the plan into implementation.

#### Exclusions

Discussion-mode scheduling always invokes the full board, enforced by
configuration reset rather than by convention: the semantic-dedupe isolated
provider configuration resets the planning policy, primary, and force-full
fields. A child-planning cycle inherits the operator's `--plan-review-policy`
and `--primary-plan-reviewer`, because they express how plan review is
conducted across the run, but no parent scheduling state crosses the boundary:
the child configuration resets the force-full latch and uses the `auto`
execution mode, since the child plan is a fresh artifact that no parent
approval covers. When the parent run was given `--plan-review-force-full`, the
child cycle logs once that the override is not inherited. PR-flow
scheduling, qualification, managed CI, branch protection, and merge behavior are
unchanged. The staged planning policy remains non-default until a flow-separated
frozen evaluation justifies the latency and cost tradeoff. That comparison is
now available: `review-evaluation` carries a `flow` dimension, and
`docs/evaluation/frozen_review_artifacts.json` contains full-board and staged
planning runs whose calls, tokens, latency, reviewer overlap, unique and
severity-weighted marginal findings, and escaped plan defects are reported in
the `plan` flow, separately from the PR rows. A measurement the frozen run
never recorded, such as escaped plan defects on the staged run or the
full-board run's absent primary-to-panel transition, is reported as
`unavailable` with a reason rather than borrowed from the other run, so
changing the default still needs runs whose provenance covers the measurement
the decision rests on.

### Phased decomposition versus split materialization

Rerunning a staged parent resumes its first incomplete safely routed agent child,
including an existing child PR. For example, rerun `agent-loop issue 1927
--plan-first --plan-execution-mode auto` after an interrupted stage. The parent
reuses the child's handoff and returns the child's exact exit status, including
managed-CI timing stops. Exit zero retains the child's usual meaning; it does
not promise that the child merged or every parent obligation is delivered.
Planning children use the same plan and PR recovery checks as direct child
`--plan-first` entry. Only the current phase runs: rerun the parent again after
delivery to advance to the next phase. Human stages and non-executing modes
keep their existing stops, and unsafe recovery still fails closed.

#### Staged plans under plan-only and implement-one-shot

`plan-only` and `implement-one-shot` apply the phased-delivery guard: a plan that
defers implementation to later PRs cannot be approved usefully, because neither
mode creates tracked child issues. When the candidate plan carries a staged v1
execution recommendation under either mode, the run therefore stops for a human
decision at the start of the first such round, before any reviewer or planner
revision turn, under every `--plan-review-policy`. The stop posts a plain
diagnostic (no checkpoint, approval, or panel-opening record) naming the remedies:

- rerun with `--plan-execution-mode decompose-only` (tracked stage issues, nothing
  implemented, review still precedes implementation) or `implement-by-phase`
  (`auto` also works under `implement-one-shot`'s diagnostic);
- or rerun with `--plan-narrow-staged` (requires `--plan-first` and a guard-active
  mode). The orchestrator then delivers a one-time narrowing directive to the
  planner instead of stopping. It overrides approval and any reviewer-only panel
  advance for that round, is not a reviewer finding, and is delivered once per
  invocation; if the revision is still staged, the next round stops with the
  diagnostic. Independent remaining scope goes in the typed `deferred_work`
  category, which the guard accepts when the one-shot deliverable is complete
  without it. `deferred_work` is **recorded only**: it is never materialized
  (`--materialize-split-issues` does not file it), and the plan-only approval
  output lists its titles so the operator can file follow-up issues manually.

A plan with no v1 execution recommendation (a legacy plan) is never treated as
staged. Every plan prompt (issue plan, review, and revision, including the compact
and semantic-patch forms) states the current execution mode and what approval does
as an authoritative runtime fact. Planning round records and scheduler checkpoints
record the mode. Resuming under a different mode adds a "changed from X to Y" notice
to the prompts. A mode change does not restart the plan no-progress window by
itself; rerun with `--plan-reset-stall-streak` after changing the mode to restart
it.

Decomposition modes and split materialization select one child-issue path.
They share a parent-wide flat cap; decomposition modes reject the split flag
before any write. Pick the row that matches your situation:

| Situation | Correct mechanism |
| --- | --- |
| Approved detailed staged plan with phase contracts | `--plan-execution-mode decompose-only` |
| Same plan, but implement the current phase now (rerun the parent to advance) | `--plan-execution-mode implement-by-phase` |
| Approved plan you want implemented as a single PR, no phase breakdown | `--plan-execution-mode implement-one-shot` (or `--implement-after-approval`) |
| Approved plan whose reviewed recommendation should choose the topology | `--plan-execution-mode auto` |
| Review before implementation for work that may be staged | `--plan-execution-mode decompose-only` (not `plan-only`) |
| Plan review only for a one-deliverable plan, no implementation, no detailed child issues | `--plan-execution-mode plan-only` (the default) |
| Discuss `split` consensus, or plan-only deferred work with no detailed phase decomposition | `--materialize-split-issues` |

**Do not combine `--materialize-split-issues` with `--plan-execution-mode
decompose-only`, `implement-by-phase`, or `auto`.** The CLI rejects the combination
before a checkpoint or child create. `decompose-only` uses typed child stages
directly when present and otherwise invokes one model decomposition; it never
materializes a competing topology.

What each mechanism produces and where the run stops:

- **`plan-only`** (default): posts the approved-plan summary and stops. No
  implementation, no detailed child issues. One nuance: if
  `--materialize-split-issues` is also passed, generic split children are
  still filed even in `plan-only`, because that materialization step runs
  before the mode is dispatched — `plan-only` only skips decomposition and
  implementation, not legacy split materialization. A fresh v1 staged
  recommendation owns its complete topology, so it remains inert at that
  legacy seam; a fresh v1 one-shot recommendation preserves the historical
  split-materialization behavior.
- **`decompose-only`**: uses typed `child_stages` directly when present;
  otherwise it validates one model decomposition. The complete topology is
  checked against the shared default cap of 15 (override with
  `--flat-child-limit`) before any checkpoint or child create. An over-limit
  result creates nothing and returns a structured decision to consolidate or
  use hierarchical decomposition tracked in #720. Typed stages remain the
  parent-owned plan remainder and are represented in the parent summary.
- **Fresh v1 recommendation**: uses the reviewed staged allocation directly;
  it preserves every enriched field and exact automation class, records a
  compact canonical execution decision before child creation, and reuses the
  same summary when a later explicit staged policy resumes. A one-shot
  recommendation cannot be sent through a decomposition policy, and a staged
  recommendation cannot be sent through one-shot implementation. `auto` maps
  these strategies to their compatible concrete actions after approval.
- **`auto` dry-run**: performs read-only reconciliation and prints the resolved
  action. Staged previews list the normalized children, first-phase eligibility,
  remaining work, and retained/final-integration obligations; one-shot previews
  state that implementation would be selected. It does not persist approval,
  file follow-ups or children, create handoffs, invoke a coder, or open/update a
  PR. A later non-dry run performs the persistence-first path once.
- **`implement-by-phase`**: creates every phase child issue, records a
  per-phase `AGENT_PLAN_PHASE_IMPLEMENTATION` handoff, then implements the
  current (first incomplete) `agent-pr` phase and stops after that phase's PR
  review loop. Rerunning the parent advances to the next phase once the current
  phase's child is closed with a merged PR, and reports a terminal delivery
  report once every phase is complete, recording it on the parent as an
  `AGENT_PLAN_STAGED_COMPLETION` comment. If the selected phase is `human-action`
  or `manual-close` and its child is still open, the run stops without
  implementing anything. Rerun the parent to resume its in-progress agent child
  and return that child's result; after delivery a later rerun advances to the
  next phase. Direct child entry with its recorded route remains supported.
- **`--materialize-split-issues`**: files one linked child issue for discuss
  `split` proposals or plan-only/one-shot deferred work. Use
  `external_dependencies` for existing `#N`, issue URL, or
  `owner/repo#N` references; `deferred_work` and `plan_actions` are recorded
  only. Legacy `deferred_stages` are record-only and are never auto-filed.
  idempotent (tracked by the parent's `AGENT_DISCUSS_SPLIT` marker), capped by
  the same 15-child parent budget, and files nothing from free-form prose
  narrowing alone — only from the two structured signals above. It never
  truncates; over-limit materialization returns the same structured decision.

Copyable commands, one per workflow, each stopping where noted:

```bash
# Detailed staged plan: create phase children, stop (review/resume each child separately)
agent-loop issue 123 --repo OWNER/REPO --plan-first --plan-execution-mode decompose-only

# Same plan, but also implement the current phase now; stops after that phase's PR review loop.
# Rerun the same command after that phase's child closes with a merged PR to advance to the next
# phase, and again once every phase is delivered to get the terminal report.
agent-loop issue 123 --repo OWNER/REPO --plan-first --plan-execution-mode implement-by-phase

# Discuss-mode split consensus: file generic linked children, stop (no implementation in discuss mode)
agent-loop discuss 123 --repo OWNER/REPO --materialize-split-issues

# Plan-only run whose deferred_stages should still be filed as generic children; stops after plan approval
agent-loop issue 123 --repo OWNER/REPO --plan-first --plan-execution-mode plan-only --materialize-split-issues

# Pick work back up on a child that is still open
agent-loop issue <child-issue-number> --repo OWNER/REPO
```

Anti-example — do not run this; it duplicates children:

```bash
# WRONG: decompose-only already creates one child per phase; --materialize-split-issues
# creates an unrelated, overlapping set of generic children for the same deferred work.
agent-loop issue 123 --repo OWNER/REPO --plan-first \
  --plan-execution-mode decompose-only --materialize-split-issues
```

Two worked examples:

1. **Plan-first staged master issue.** Run `--plan-first` with reviewers
   until the plan is approved, then run `--plan-execution-mode decompose-only`
   to create the phase children and drive each one with
   `agent-loop issue <child>`. With `implement-by-phase` instead of
   `decompose-only`, the same parent command also runs the work: each parent
   rerun selects the first phase that is not yet complete, dispatches it, and
   stops after that phase's PR review loop. A phase counts as complete once its
   child issue is closed and its implementation PR is merged (for a
   `human-action` or `manual-close` phase, once its child issue is closed), so
   the sequence is: run the parent, finish the child it names, rerun the
   parent. When every phase is delivered the parent rerun prints a terminal
   report naming each stage and any operator-owned retained-parent or
   final-integration work, and dispatches nothing further; it does not close
   the parent for you. That report is also posted to the parent once as a
   completion record - by the child run that auto-merges the last phase, or
   by the next parent rerun. `--materialize-split-issues` is not used anywhere in
   this flow — the phase children already are the detailed decomposition.
2. **Discuss-mode split consensus.** Run
   `agent-loop discuss 123 --repo OWNER/REPO --materialize-split-issues` to
   get a `split` consensus filed as generic linked child issues, then plan or
   implement each child separately with `agent-loop issue <child>`. A later
   `agent-loop issue 123 --repo OWNER/REPO --plan-first --implement-after-approval`
   run on the parent resolves which specific child the approved plan covers
   via a unique title match, or `--split-stage <child>` when the match is
   ambiguous or missing.

`--implement-after-approval` (the `implement-one-shot` alias) combined with
`--materialize-split-issues` is not the failure mode above — it is the
supported split-stage handoff flow described in [Split issue
materialization](#split-issue-materialization) below. The warning here is
scoped to `decompose-only` and `implement-by-phase` specifically, since only
those two modes already create detailed per-phase children. It cannot be
combined with `auto`.

### Split issue materialization

By default, a discuss `split` consensus or a plan-first plan that narrows
scope leaves its proposed follow-up stages as text in issue comments — easy to
miss, especially when `--implement-after-approval` proceeds straight into
implementing one stage. Pass `--materialize-split-issues` (on `discuss` or
`issue`) to file each remaining stage as its own linked child GitHub issue
instead:

```bash
agent-loop discuss 467 --repo OWNER/REPO --materialize-split-issues
agent-loop issue 467 --repo OWNER/REPO --plan-first --implement-after-approval \
  --materialize-split-issues
```

Default is off. Whether or not the flag is set, the orchestrator always warns
explicitly when split follow-ups would otherwise go unfiled — in the discuss
final summary, the plan-approval summary, and the CLI log — so the gap can't
hide in a neutral listing.

Two structured signals drive materialization; free-form prose narrowing is
never enough to auto-create issues:

- **Discuss `split` proposals.** When every debater's final vote is `split`,
  the merged `split_proposals` from that round are the remaining stages (a
  discuss run implements nothing, so every proposal is unfiled/unimplemented).
- **Plan `deferred_stages`.** A coder's structured `plan_revision` or initial
  `plan_state` response may declare an optional `deferred_stages` array of
  `{"title", "summary"}` objects for scope the plan intentionally leaves out.
  Declared stages render into the canonical plan under a `### Deferred stages
  (not in this plan)` heading, so they carry into subject hashing, stored plan
  state, reviewer prompts, and resume. In `--plan-first` mode, the stage the
  approved plan actually covers is never filed as a child — only the
  `deferred_stages` (plus any not-yet-covered discuss split proposals from an
  earlier `discuss` run on the same issue) are remaining stages.
- If neither signal is present but the approved plan's text still looks like
  it narrows scope (mentions "stage 1 of", "first stage", "out of scope",
  "separate issue", or "follow-up issue"), the orchestrator posts a
  heuristic-only warning. It never files issues from this signal alone.

Each child issue is created with a deterministic title
(`[#<parent> stage] <proposal title>`), a `Part of #<parent>` first line, the
proposal text, the split rationale from the debaters who voted `split` (when
available), links to sibling stages already materialized, and execution
instructions to run `agent-loop issue <child>` and never use a closing keyword
against the parent. Every child body carries a durable
`AGENT_SPLIT_CHILD: parent=<N> key=<hash>` HTML-comment marker.

Materialization is idempotent and crash-safe:

- The parent issue accumulates a single `<!-- AGENT_DISCUSS_SPLIT: ... -->`
  marker recording every known child (title, key, issue number/URL, and
  whether it was `created` or `adopted`); a rerun that finds every current
  proposal already covered by that marker performs zero GitHub writes.
- If a prior run crashed after creating some child issues but before posting
  the marker, the next run searches existing issues
  (`gh issue list --search '"[#<parent> stage]" in:title'`) before creating
  anything, adopts any match into the metadata instead of duplicating it, and
  files only the remaining stages.
- Proposals are deduplicated by a normalized-title key across the whole
  parent, not just within one run, so subject-hash drift between a discuss
  consensus and a later plan-first run never refiles the same stage twice.
- Materialization uses the shared default cap of 15 child issues per parent;
  every desired stage is counted before mutation, and an over-limit request is
  returned without a checkpoint, issue, warning, or partial topology.
- Exact child identities and decomposition checkpoints make reruns adopt open
  or closed children after a create-before-summary failure. Weak cross-workflow
  title matches are open-only and require an explicit parent link; authorship
  alone never makes a protocol record canonical.
- `--dry-run` previews `gh issue create`/`gh issue list --search` commands
  without writing any state.

When a parent's proposals were already fully materialized into child issues
(from an earlier `discuss` run, or a prior `--plan-first` run on the same
issue), a later `issue --plan-first --implement-after-approval` run on that
parent must resolve which child stage the approved plan implements before
handing off implementation — it never implements the parent as a monolith in
that case. Resolution is a unique normalized-title match between the plan and
a child's title, or an explicit `--split-stage <child-issue-number>` flag when
the match is ambiguous or missing:

```bash
agent-loop issue 467 --repo OWNER/REPO --plan-first --implement-after-approval \
  --split-stage 480
```

The resolution is recorded in an `<!-- AGENT_SPLIT_STAGE_HANDOFF: ... -->`
parent comment marker so reruns reuse it instead of re-resolving. The staged
implementation prompt then instructs the coder to use `Closes #<child>` plus
`Refs #<parent>` in the PR body — never a closing keyword against the parent —
and `validate_pr_body_does_not_close_issue` rejects a PR body that uses
`Fixes`/`Closes`/`Resolves` against the parent while other stages remain
unfiled or unimplemented, with an actionable error to edit the PR body and
rerun `agent-loop pr <n>`.

### Issue-to-PR association and recovery

Issue mode first trusts a validated `AGENT_ISSUE_PR_HANDOFF` marker. Its schema,
issue, case-insensitive repository/PR URL, PR number, and current open state are
checked against GitHub; the recorded head SHA is historical handoff evidence
and may change after review commits. In direct mode a closed-unmerged canonical PR is
retired with a handoff-retirement record and a fresh attempt starts (see
above); a PR named by such a record is never adopted again. Canonical records resume across direct and
plan-first invocations, including `implement-by-phase` child PRs, regardless of
the producer flow stored in the marker.

Without canonical metadata, crash-window recovery scans all open PR pages and
accepts only one same-repository closing reference such as `Fixes #123`,
`Closes owner/repo#123`, or `Resolves https://github.com/owner/repo/issues/123`.
Bare `#123`, `Refs #123`, contextual URLs, discussion prose, titles, branch
names, and cross-repository references are not candidates. Pagination covers
the full open-PR list. Multiple strong candidates stop with their PR numbers
and matched closing evidence, plus cleanup and `agent-loop pr <number>`
guidance. A sole candidate must also carry one or more identical, complete
`Agent-Issue-Provenance` Git commit trailers for the exact repository, issue,
flow, and (for plan-first recovery) approved-plan hash. Missing, malformed,
conflicting, stale, or unstable commit history fails closed. This trailer is
an unauthenticated convention that reduces accidental adoption, not an
authentication boundary, because contributors can copy it.

New direct and approved-plan PRs must contain a closing phrase for their issue
before a handoff marker is posted. A staged child closes the child, includes
non-closing `Refs #<parent>`, and never closes the parent. Existing canonical or
plan-handoff PRs retain their validated provenance and do not need a closing
phrase added retroactively; staged-parent no-close safety still applies.

Plan-first reruns reconstruct persisted plan state from comments before memory
preparation or agent calls. A matching approved-plan hash resumes without
planning; a definite mismatch stops with the PR and both hashes and directs the
operator to `agent-loop pr <number>` or handoff cleanup. If no plan round can be
reconstructed, a valid canonical record resumes with a warning and its recorded
hash. A metadata-free legacy candidate is stopped rather than assigned invented
plan provenance, while direct mode can backfill only a matching trailer-backed
candidate. Metadata-free recovery is retired: pre-trailer PRs and
`agent-loop managed-pr --head` PRs without a trailer require direct resume with
`agent-loop pr <number>`. Squash or rebase removal of the trailer matters only
before a canonical handoff exists; newly created PRs receive an advisory
warning and still complete their authoritative handoff.

Logs identify canonical marker versus legacy closing-reference evidence. To
recover from a false handoff, edit or delete the latest canonical marker and,
only if present, remove the unrelated PR's accidental closing phrase or close
that PR. Removing a marker alone is sufficient when the PR has only an
incidental mention or contextual URL: that text cannot recreate the handoff.
`agent-loop pr <number>` remains the explicit operator path for a known PR.

### Expected closing issue contracts

Use the repeatable `--expected-closing-issue POSITIVE_ID` option when a single
PR intentionally completes multiple issues. Issue mode starts with the actual
implementation issue and unions CLI additions with the approved plan's
`additional_closing_issue_ids`; the plan field is optional, and an explicit
empty list is different from omission. Direct `pr` and `managed-pr` use the
explicit CLI IDs as the complete contract. Direct `pr` without a declaration or
recovered contract remains contract-unknown and does not infer expected issues
from linked-issue prose, `Refs`, or related URLs.

On public `pr --managed-ci` recovery of an authenticated issue-created PR, the
issue scope (and any authenticated approved-plan additions) supplies the
immutable contract when no PR-side record exists. The current PR body is then
checked for unexpected same-repository closing references before managed-CI
activation can apply its suppression label; body text remains evidence for this
validation, never the source of the expected set.

The normalized set is persisted in the schema-version-1 issue handoff and in a
canonical PR-side `AGENT_PR_EXPECTED_CLOSING_ISSUES` record. Recovery requires
the issue and PR records to agree, while a validated one-sided write or
supersession crash window can be completed idempotently. Omission on a rerun
reuses the recovered set. A changed explicit declaration must match exactly;
`--supersede-expected-closing-contract` is available only on `issue` and `pr`,
requires a full declaration, and permits only a proper superset. The new record
stores its contract hash and supersession hash, so narrowing or replacement is
not silently accepted.

After PR creation, and again after every body-edit round and immediately before
reviewer dispatch, qualification, or merge, the loop fetches the current body
and checks every expected ID. Each ID needs its own case-insensitive GitHub
closing keyword (`Close(s|d)`, `Fix(es|ed)`, or `Resolve(s|d)`) paired with a
same-repository `#N`, `OWNER/REPO#N`, or canonical issue URL. A keyword does not
carry over to later bare targets, so `Closes #847, #848` satisfies only #847.
`Refs`, cross-repository references, incidental links, comments, and code
examples are not affirmative closure evidence. Blockquotes and nested list
items remain active Markdown evidence because GitHub linkifies them.

Staged and materialized topology is single-PR scoped: a child contract may
include the child and child-scoped additions, but excludes the unfinished
parent. The body must close the child and use non-closing `Refs #<parent>`; any
parent closing keyword is rejected. Parent-scoped additions are rejected before
child creation, stage handoff, or coder invocation, and the operator must rerun
the actual child with its contract.

If validation reports missing IDs, edit the existing PR description so every
listed issue has its own closing keyword/reference pair, then resume with
`agent-loop pr <number>`. No second PR is created. The reserved marker names
may appear in ordinary coder or reviewer prose, but only an exactly well-formed
canonical marker is trusted; such a forged marker aborts before the first
durable write.

#### Keeping the source issue open

`agent-loop issue N --keep-issue-open` is for a run whose plan covers only part
of issue N. The PR only refers to the issue, so the issue stays open after the
merge:

- The coder is told to write `Refs #N` and to use no closing keyword for N in the
  PR title, the PR body or any commit message. Reviewers are told not to ask for
  `Fixes #N`.
- The run stops when the PR body has any closing keyword for N, even in a code
  sample or an HTML comment, or has no `Refs #N`. This is checked at startup, in
  every review round and right before an automatic merge. Fix the PR description and
  rerun the same command; no second PR is needed.
- Only the PR body is checked. GitHub also closes an issue for a closing keyword
  in a commit message that reaches the default branch, so check the squash or
  merge message if you write one by hand.
- `--expected-closing-issue M` and the plan's `additional_closing_issue_ids`
  still work for other issues. The recorded set may then be empty or `#M`. The PR
  body must keep a closing reference for each of them; this is checked at the same
  times, including right before an automatic merge.
- On success the run prints that issue N stays open. A merge into a trusted
  integration base does not close it either.

The flag is the only way to ask for this: `Refs #N` in the plan text has no
effect. The choice is saved in both the issue-side and the PR-side record, so
later `agent-loop issue N` and `agent-loop pr P` runs apply it without the flag.
**Repeat the flag until the issue-to-PR handoff is recorded.** If a run stops
after the PR is created but before that, a rerun with the flag finds the PR by its
commit provenance trailer and continues it; without the flag, a `Refs`-only PR is
not recognized and another PR may be created. Repeat `--expected-closing-issue`
as well.

The recorded choice cannot be changed, not even with
`--supersede-expected-closing-contract`:

- If the recorded contract already closes N, `--keep-issue-open` is refused.
  Either close that PR unmerged and start a fresh attempt with the flag (only
  `agent-loop issue N` without `--plan-first` supports this), or merge it and
  reopen the issue by hand. A fresh attempt is a new contract, so pass the flag
  again there if you want it.
- If N is recorded as kept open, declaring N as an expected closing issue is
  refused. If the PR turns out to finish the issue, close it by hand.

`--keep-issue-open` is refused with a plan-only `--plan-first` run, with
`decompose-only` and `implement-by-phase`, with `--split-stage` and
`--materialize-split-issues`, for a staged child issue, and when the approved
plan resolves to staged delivery. In staged delivery the parent already stays
open. A plan-only run records nothing about the PR, so pass the flag to the run
that implements the plan.

After the kept-open PR merges, `agent-loop issue N` still stops because the
recorded PR is merged, as for any other merged handoff. Track the remaining work
in a new issue. Older releases reject the new records, so do not resume such a PR
with a version that lacks this flag.

If `--repo` is omitted, the tool runs `gh repo view` from the current working
directory, or from `--codex-dir` when that flag is provided, and uses the
detected `OWNER/REPO`. Pass `--repo` explicitly when running outside the target
repository.

Reverse the direction so Codex creates/fixes and Claude reviews:

```bash
agent-loop task "Refactor the cache layer" \
  --repo OWNER/REPO \
  --coder codex \
  --reviewer claude
```

Use Gemini as the coder. Gemini is invoked in headless mode with `gemini --prompt`:

```bash
agent-loop task "Improve validation errors" \
  --repo OWNER/REPO \
  --coder gemini \
  --reviewer codex
```

Use Gemini as one reviewer:

```bash
agent-loop pr 123 \
  --repo OWNER/REPO \
  --reviewer codex \
  --reviewer gemini
```

Require both reviewers to approve. The coder may also be listed as a reviewer
when you want the same agent to work in separate coding and review passes:

```bash
agent-loop pr 123 \
  --repo OWNER/REPO \
  --reviewer codex \
  --reviewer claude
```

### Outcome history export

`agent-loop history export` builds one outcome row per issue from the round
records and plain stop diagnostics that the authenticated GitHub actor posted on
the issue and on the PRs GitHub links to it as closing PRs. It is read-only: it
reads comments, edit history and PR state, posts nothing, starts no agent and
makes no model call.

```bash
agent-loop history export --repo OWNER/REPO --output history.json
agent-loop history export --repo OWNER/REPO --issue 1337 --format csv
agent-loop history export --repo OWNER/REPO --since 2026-10-01 \
  --usage-summaries ~/.agent-loop/logs
```

Options: `--repo` (required), `--output PATH` (stdout when omitted),
`--format json|csv` (default `json`), `--issue N` (repeatable; explicit issues
always produce a row, otherwise issues with no agent-loop history are skipped),
`--since YYYY-MM-DD` (issues created on or after that UTC date),
`--usage-summaries DIR` with optional `--run-attribution-log PATH`, and
`--gh-cmd`.

Rows use `schema_version` 1. Only comments whose author user ID equals the
authenticated actor contribute; a byte-identical record from anyone else is
ignored and only counted in `ignored_foreign_records`. Each row reports:

- `route_taken` / `route`: `plan-first` when plan-flow records exist, `discuss`
  when discuss records exist, `direct` when a linked PR has PR-flow records and
  the issue has no plan records; combinations are ordered by first record, for
  example `discuss then plan-first`. Labels and prose never select a route.
- `plan_rounds`, `step_backs`, `human_decision_stops`, `final_plan_size`
  (characters of the newest canonical plan), `pr_rounds`, `merged` and
  `tool_commit` as `{"value": ..., "evidence": "verified"|"unavailable"}`
  pairs. `verified` needs a recognized terminal state that bounds the history:
  an accepted plan, settled (merged or closed) linked PRs, a
  closed issue, or a recognized stop as the newest workflow event (operator
  comments from the same account are not workflow events). Without one, the
  value is `null`, never a zero.
- `plan_findings_pre_existing`, `plan_findings_revision_introduced` and
  `plan_findings_untagged` (#1505) count the new mandatory plan findings each
  reviewer raised on its non-first plan reviews (the latest record per reviewer
  and round), by their `provenance` tag. First reviews are excluded, since
  nothing they raise can have been drip-fed, and so are future follow-ups and
  findings marked `repeat_of`. Unlike the sweep trigger, `revision_introduced`
  findings are counted in their own column. `plan_sweep_reviews` counts the
  reviews whose record carries `plan_sweep: true`. All four follow the
  `plan_rounds` evidence rule; the three finding counts are `unavailable` when a
  provisional publication record has no later reconciliation.
- `plan_baselines_diff`, `plan_baselines_compact_diff`, `plan_baselines_full`
  and `plan_baselines_unavailable` (#1516) count the same non-first latest
  reviewer records by the provenance baseline form recorded on them (`diff`,
  `compact-diff`, `full-baseline`, `unavailable`). First reviews, identical-plan
  reviews and records without the field (written before #1516, or under the
  all-reviewers policy) count in no column. They follow the `plan_rounds`
  evidence rule.
- `step_backs` classifies each counted round. A round is in the step-back era
  when one of its records carries step-back data or a field that postdates
  step-back recording. It is pre-feature when every record comment of the
  round was both created and last edited on GitHub before the step-back
  feature cutoff, 2026-10-04T00:00:00Z (step-backs arrived with #1264 and
  #1265 that day). The export decodes a comment's current body, so a comment
  edited after the cutoff, or one with no known edit time, is not proof. Any
  other round is uncovered. For a bounded history, `step_backs` is
  `{"value": 0, "evidence": "not-applicable-pre-feature"}` when every counted
  round of every flow is pre-feature, and `verified` when every round is
  covered and at least one is in the era: a mixed flow counts its era
  step-backs and its pre-feature rounds add 0. It stays `unavailable` when
  the history is unbounded or any counted round is uncovered, such as a
  post-cutoff round without era evidence, a round whose records straddle the
  cutoff, or a pre-cutoff comment edited after the cutoff. Missing era fields
  alone never prove pre-feature.
- A plan counts as accepted only when the orchestrator recorded its own
  post-approval record for the newest planner candidate: the plan-approval
  announcement every approved plan-first round posts (including `plan-only`
  runs), the issue-to-PR implementation handoff, a staged decomposition
  summary or a phase implementation handoff whose plan hash matches. Reviewer
  votes alone never settle a plan, because the planning loop can still reject
  a unanimous board (no panel opening, a stale carried approval, the
  plan-growth gate, an unsettled reconciliation).
- Expected reviewer seats for a round are the seats a valid scheduler
  checkpoint selected, otherwise the recorded plan or PR board identity (or
  the scheduler contract's required reviewers), otherwise every seat seen; a
  seat that never posted is still expected.
- Human-decision stops are the planning scheduling diagnostics that carry the
  plan no-progress (`plan-no-progress`) text or the legacy step-back or
  primary-stall human-decision text, and the PR scheduling
  diagnostics that carry the PR no-progress (`pr-no-progress`), evidence-stall
  (`pr-evidence-stall`), evidence-freeze (`pr-evidence-freeze`) or census-only
  (`pr-census-only`) text, plus the
  retired PR step-back sibling (`pr-step-back-sibling`), non-convergence
  (`pr-non-convergence`) and approach-alternative
  (`pr-step-back-approach-alternative`) text that older comments carry; step-back
  entries alone never count as stops. A rerun that stops again at the same head
  posts another diagnostic, so the count is per invocation. Recognition is anchored
  to the first message line. Audit comments never authorize work or restore freeze
  state; failed posts and historical stderr-only stops cannot be backfilled.
- `infrastructure_failures` lists recognized agent-unavailable comments
  (classified as `auth-expiry`, `quota`, `settings-lock`, `backend-outage`,
  `billing`, `environment` or `agent-unavailable-<category>`, including
  completion-recovery terminal comments), the incomplete-PR-review stop (one
  entry per missing reviewer with its recorded failure category), discussion
  debaters recorded as failed on a round summary, and CI infrastructure-stall
  comments and stops. Each entry carries its `source` and whether it was
  `terminal`. Terminal ones end a workflow like a stop but never count as
  human-decision stops. A round is listed in `infrastructure_rounds` and
  excluded from the round counts when a failure interrupted it and the failed
  or missing seats never posted afterwards; a later healthy peer does not
  complete it. `missing_reviewer_records` names reviewer (and debater) seats
  missing from a round, with the explaining failure category, `unknown`, or
  `pending` for the newest round of an unbounded history;
  `infrastructure_coverage` is `partial` when any entry is `unknown` or
  `pending`.
- `outcome_complete` is true only when the issue is closed, or the newest
  workflow event is a recognized stop, and no linked PR is open.
  `outcome_available_at` is the latest of every authenticated comment's
  creation and edit time, linked PR merge/close times and the issue close time.
- `snapshot` is the title and body the run received. When the first planner
  record carries the issue-text digest (a later run's digest never applies), the versions rebuilt from GitHub edit
  history are matched against it: one distinct match is `digest-verified` (raw
  text); several normalization-equivalent matches are `digest-normalized`
  (normalized text only). Otherwise the status is `never-edited`,
  `time-inferred` (the version in effect at the earliest record; not exact) or
  `unavailable` (no text) when edit history is missing or nothing matches.
  `run_started_at` is the earliest authenticated record.

Tool commits are not stored on GitHub. With `--usage-summaries DIR`, a row's
tool commit comes from local `*-usage-summary.json` files whose run ID has a
`run-start` attribution record for the same repository and the issue or one of
its linked PRs (the worker telemetry log by default). Anything else is
`unavailable`.

### Advisory issue triage

`agent-loop issue N --triage` asks one model which route the issue should take,
`discuss-first`, `plan-first` or `direct`, and posts the answer on the issue.
The recommendation is advisory: the run always continues with the route you
selected (`--plan-first` or not, with the same execution mode and policy).

```bash
agent-loop issue 123 --repo OWNER/REPO --plan-first --triage
agent-loop issue 123 --repo OWNER/REPO --triage --triage-history history.json
agent-loop issue 123 --repo OWNER/REPO --triage --triage-model gpt-5.5
```

- **When it runs.** Triage runs immediately before the run's first agent turn,
  so every startup guard and refusal comes first; a refused run makes no
  triage call and posts nothing. In a parallel first reviewer batch, the other
  reviewers wait until triage finishes. Dry runs, staged children with a
  recorded or reviewed route, and runs that resume an existing PR skip triage,
  and the log says the recorded route wins.
- **Backend and model.** The primary plan reviewer when one is set
  (`--plan-review-policy primary-then-panel`), else the first configured codex
  reviewer, else the first configured reviewer. The model is that reviewer's
  configured reviewer model (a named seat keeps its seat model);
  `--triage-model` overrides only the model. The log and the comment name the
  backend, model and selection reason.
- **Inputs.** The issue text and comments, the architecture context, read-only
  access to the reviewer's checkout, and deterministic signals computed by
  code: open design questions (`how should ...`), edge-case lists without closed
  acceptance criteria, competing designs or policy choices, a prior stalled plan
  (in the issue text or among similar issues), named local files, specified
  behavior, and closed acceptance criteria. With `--triage-history PATH` (an
  [outcome history export](#outcome-history-export) JSON file), up to 5 similar
  issues from the same repository are added with their outcome rows. A row is
  eligible only when its outcome was complete and available before the triage
  time and its run-start snapshot is usable and dated before it, so a run that
  finished later never leaks in. Without the file, triage says it retrieved
  zero similar issues.
- **Answer.** A strict JSON object: `route`, `unsure`, and 1 to 8 reasons that
  each name a listed signal. `unsure: true` or an unrecognized route is
  reported as plan-first.
- **Failures.** A backend failure, an answer that stays invalid after its re-asks,
  or a failed comment post is logged; the run continues unchanged and no
  recommendation is posted.
- **Record.** The comment carries a tool-owned triage record (recommended
  route, operator route, signals, similar issues, backend and model). Only a
  copy written by the authenticated orchestrator actor carries authority.
  Triage never edits the issue.

### Offline triage backtest

`agent-loop triage backtest` measures a triage provider against outcomes that
already happened. It reads only the [outcome history export](#outcome-history-export)
JSON files you pass, runs your provider command once per labeled issue, and
writes one report. It makes no GitHub call, starts no agent, posts nothing and
never changes routing: `agent-loop issue --triage` stays advisory whatever the
report says.

```bash
agent-loop history export --repo OWNER/REPO --output history.json
agent-loop triage backtest --history history.json \
  --provider-command "python3 /abs/path/my_provider.py --model local" \
  --output backtest.json
agent-loop triage backtest --history a.json --history b.json \
  --provider-command ./provider.sh --output backtest.md --format markdown
```

Options: `--history FILE` (required, repeatable), `--provider-command CMD`
(required), `--output PATH` (required), `--format json|markdown` (default
`json`), `--repo OWNER/NAME` (only evaluate targets from this repository),
`--provider-timeout S` (seconds per call, 1 to 600, default 60),
`--discuss-min-plan-rounds N` (default 4, minimum 2),
`--direct-max-pr-rounds N` (default 2), `--hybrid-target-accuracy X` (in
(0, 1], default 0.9) and `--hybrid-min-support N` (default 10). Every value is
checked before the first provider call.

- **Corpus.** Rows are keyed by repository and issue number. A row repeated
  byte-for-byte across files collapses to one; two different rows for the same
  issue are refused, so each issue is evaluated once.
- **Outcome labels (label spec v1).** Labels come only from verified measured
  counts, never from `route`, `route_taken`, `terminal_states` or a triage
  record. In order: no label when `outcome_complete` is not true
  (`outcome-incomplete`), when infrastructure coverage is not complete
  (`infrastructure-coverage-partial`), or when one of `human_decision_stops`,
  `step_backs`, `plan_rounds`, `pr_rounds` or `merged` is unavailable
  (`count-unavailable:<column>`; an unavailable count is never read as zero).
  A `step_backs` pair with `not-applicable-pre-feature` evidence and value 0
  counts as 0. That evidence on any other column or with any other value,
  and every other non-verified evidence, is still `count-unavailable`.
  Then `discuss-first` for any human-decision stop or step-back, or at least
  `--discuss-min-plan-rounds` plan rounds; no label for an unmerged outcome
  (`no-delivery-outcome`); `direct` for a merged outcome with at most one plan
  round and at most `--direct-max-pr-rounds` PR rounds; otherwise
  `plan-first`. The thresholds are a heuristic, not ground truth; the report
  echoes them and counts unlabeled rows by reason.
- **Targets and leak-free requests.** A labeled row is sent only when its
  run-start snapshot is usable and has title and body, `run_started_at`
  parses, and the snapshot is dated at or before the run start. Otherwise it is
  counted as excluded (`no-usable-snapshot`, `no-run-start`, `snapshot-undated`
  or `snapshot-after-run-start`; the last covers a snapshot matched after an
  issue edit that came after the first record). The cutoff `T` is the run
  start. Similar issues use the same retrieval as advisory triage: same
  repository, outcome complete and available strictly before `T`, snapshot
  dated before `T`. The request never carries the target's own outcome or
  label.
- **Splits.** Targets are ordered by `T`, repository and issue; the first half
  (rounded up) is `calibration` and the rest is `holdout`. Each issue is in
  exactly one split.

The request on stdin is one JSON object:

```json
{
  "schema_version": 1,
  "kind": "triage_backtest_request",
  "repo": "OWNER/REPO",
  "issue_number": 1337,
  "cutoff": "2026-09-01T00:00:00+00:00",
  "title": "run-start title",
  "body": "run-start body",
  "signals": [{"name": "open-design-question", "route_hint": "discuss-first", "evidence": ["..."]}],
  "similar_issues": [{"issue_number": 1300, "score": 0.42, "title": "...", "body": "...",
                      "snapshot_status": "never-edited", "snapshot_as_of": "...", "outcome": {"...": "..."}}],
  "routes": ["discuss-first", "plan-first", "direct"],
  "reason_signals": ["open-design-question", "..."],
  "answer_shapes": ["issue_triage", "issue_triage_probability"]
}
```

The answer on stdout is either the [advisory triage](#advisory-issue-triage)
route answer (`kind: issue_triage`, validated exactly as live triage does) or a
probability answer with an explicit abstain, for classifiers such as TypeSafe
System One:

```json
{"schema_version": 1, "kind": "issue_triage_probability",
 "probabilities": {"discuss-first": 0.7, "plan-first": 0.2, "direct": 0.1},
 "abstain": false}
```

The probability answer must have exactly these keys and nothing after the
object; each probability is a finite number in [0, 1] and they sum to 1 within
0.001. The prediction is the most likely route and its probability is the
confidence.

- **Abstain and invalid answers.** `unsure: true` (or an unrecognized route),
  `abstain: true` (`provider-abstained`) and an exact tie for the top
  probability (`probability-tie`) are well-formed abstains. A timeout, stdout
  over 64 KiB, a launch failure (`launch-failed:<errno>`, never a path), a
  nonzero exit (`exit-<code>`), non-UTF-8 output or a validation failure
  (`invalid-answer: ...`, including output the JSON decoder cannot handle,
  such as very deep nesting or huge numbers) is invalid. Both count as abstain
  with the reason recorded per target; one failed call never stops the
  backtest. Every abstain has null confidence.
- **Metrics.** For calibration, holdout and all targets: per-route support,
  predictions, precision and recall, coverage, accuracy on covered targets and
  the invalid count. A zero denominator is `null` (`n/a` in Markdown). The
  `abstain_excluded` view leaves abstains unpredicted; the `as_deployed` view
  maps well-formed abstains to plan-first, as live triage does, and leaves
  invalid answers abstained, as live triage posts nothing. A majority baseline
  (the most frequent calibration label; ties prefer plan-first, then
  discuss-first, then direct) is scored on every split.
- **Hybrid routing finding.** Only committed probability answers (not
  abstains or ties) count. For each threshold 0.50, 0.55, ..., 0.95 the report
  gives, per split, the answers at or above it, their accuracy and their
  coverage. The first matching rule decides: `not-applicable` when the
  provider returned no valid probability answer; `insufficient-data` when
  either split has fewer than `--hybrid-min-support` committed answers;
  `not-supported` when no threshold reaches the support and
  `--hybrid-target-accuracy` on calibration; otherwise `supported` or
  `not-supported` by whether holdout also reaches them at that threshold.
  `decided_by` names the rule. This is a measurement only; adopting hybrid
  routing would need a separate change.
- **Execution limits.** The command line is split without a shell. Only a
  relative executable path (the first word, such as `./provider.sh`) is
  resolved against your working directory; pass every other file argument,
  such as a script given to `python3`, as an absolute path. The provider runs
  in a fresh temporary directory, in its own process group, with `GH_TOKEN`,
  `GITHUB_TOKEN`, `GH_ENTERPRISE_TOKEN` and `GITHUB_ENTERPRISE_TOKEN` removed.
  stderr is drained and only its first 16 KiB are kept (`stderr_truncated`
  marks more); its first 200 characters go to the log for a failed call. After
  every call the whole process group is sent SIGTERM, then SIGKILL, and the
  temporary directory is removed. A process that leaves the group itself
  (`setsid`) is not contained.
- **Report.** JSON (sorted keys, no timestamps, the provider recorded only as
  its executable name and an argv hash) or Markdown rendered from the same
  data, written atomically. The same corpus and provider answers give a
  byte-identical report. The exit code is 0 whenever the report is written,
  even when every answer is invalid; a one-line summary goes to stderr.
- **Data handling.** The provider receives issue titles, bodies and similar
  issues. Running it against an external service is an operator decision that
  needs approval for which repositories' text may be sent. Tests use fixture
  corpora and a local fixture provider only.

## Workdirs

### Checkout claims

Each run claims every agent checkout it uses (`required_agents`) before any
clone, reset, clean or dispatch, and releases the claims when the outermost run
scope ends (`cli.main`, a `run_*` loop, or a standalone `ensure_agent_workdirs`).
Claims live in `<lock root>/workdir-claims/` (`/run/user/<uid>/agent-loop/` or
`/tmp/coding-review-agent-loop-<uid>/`), keyed by the resolved checkout path and
independent of `TMPDIR`; nothing is written inside the checkout. A claim is an
`flock` plus a JSON holder record (pid, run id, repo, command, number, target,
agent, start time).

A live holder causes a refusal such as:

```text
Agent checkout /tmp/.../claude/repo (claude) is already claimed by another agent-loop run: pid 1234, run_id ..., repo OWNER/REPO, command issue, target issue #958, started ...; lock file: ...
```

Targets are `issue #N`, `PR #N`, `discuss #N`, `task`, `managed-pr from <head>`
or `library`. Unreadable holder metadata is reported as an unidentified holder.
A holder that crashed leaves a free lock, so the next run takes it over. Pass an
explicit `--{agent}-dir` per run to work concurrently. `--allow-shared-dir` is
intra-run only. Default-dir runs claim their own per-run worktree rather than
the shared store, so they no longer refuse each other; only explicit-dir
runs (or an older agent-loop) that claim a path still do.

Explicit `--claude-dir`, `--codex-dir`, and `--gemini-dir` values are used
exactly as provided. Missing explicit directories are still created for
backwards compatibility.

When an active agent directory is omitted, the default checkout path is scoped
by repo and agent:

```text
/tmp/coding-review-agent-loop/OWNER-REPO/claude/repo
/tmp/coding-review-agent-loop/OWNER-REPO/codex/repo
/tmp/coding-review-agent-loop/OWNER-REPO/gemini/repo
```

The tool prints the selected default workdirs. If a default checkout does not
exist, it initializes an empty checkout with the operator-selected origin.
It privately fetches the resolved base commit, imports its pack, verifies the
object, and fast-forwards the local branch under a checkout lock. An existing
clean checkout follows the same sync path. In `pr` mode the base defaults to the PR's base branch,
then the repository default branch; in `issue` and `task` modes it defaults to
the repository default branch. An explicit `--base` overrides these defaults.
Default checkouts are tool-owned and disposable; if one
is dirty, the tool logs the cleanup, runs `git reset --hard` and `git clean -fd`,
then syncs the configured base branch. If a default checkout points at another
repo or is not a git checkout, the command fails clearly instead of overwriting
local work.

Explicit workdirs remain conservative. A dirty explicit git checkout fails
clearly, and an explicit checkout whose origin does not match `--repo` is
rejected.

The exact GitHub HTTPS or SSH destination is derived from `--repo`; checkout
URL rewrites and origin suffix matches are not accepted. An operator using a
local fixture or offline origin must pass `--trusted-local-origin` with an
absolute path, which must match the checkout origin after resolution. Private
HTTPS fetches use a token from trusted `gh auth token` context only in the
private transport process; missing authentication fails in bounded time.
Checkout-side Git never fetches or pulls. The private transport exports the
fetched commit's reachable objects as a pack; the confined checkout imports
and verifies them before a compare-and-swap tracking-ref update. Default
linked worktrees hold `store_lock` during that import and ref move. Creation
writes the minimal detached administrative link under the lock, then populates
it with a separate confined `reset --hard`; only a verified, clean worktree
is recorded as ready. This sequence avoids a child Git process that current
Git versions start even for `worktree add --no-checkout`.

Every agent-loop-owned local Git process has a closed environment, pinned
executable, command settings that neutralize executable Git features, and
command-time denial of child execution and network access. Linux verifies a
preload/seccomp guard; macOS verifies a preload/Seatbelt guard, including a
same-path Git relaunch canary; Windows verifies a suspended-process Job Object
with a one-process limit. If the host lacks a verified backend, the first
checkout Git probe fails before reading checkout state. Filters or helpers
required by hostile checkout configuration may make a sync fail; they do not
run under agent-loop's privileges.

Coder prompts name the active assigned checkout as an absolute path and set
`AGENT_LOOP_WORKDIR` to that same path for the agent subprocess. Implementation,
inspection, tests, commits, and pushes are expected to stay in that checkout
unless the user explicitly authorizes another path. Coder prompts also ask the
agent to run `pwd` and `git status --branch --short` before tests or commits,
and to avoid sibling, home, deployment, or duplicate clones such as `~/REPO` or
`~/claude-code/REPO`.
Every coder `gh` body must be written to a temporary file outside the checkout
and passed with `--body-file`.

The orchestrator validates coder-reported test commands before posting normal
coder progress. For `Tests:` reports and structured `tests_run` entries, it is
role-aware rather than pattern-only: an explicit working directory (`cd
<path>`, `-C <path>`, `--directory[=]<path>`, `--chdir[=]`, `--cwd[=]`,
`--rootdir[=]<path>`) is always validated, and so is any ordinary target,
checkout, or artifact path (a positional test path, a redirect target, an
`--rootdir` value, and so on). The values of the explicitly recognized report
flags `--output`, `--output-dir`, `--output-file`, `--report`, and
`--report-file` are the narrow exception: they are treated as report
destinations and may name paths outside the checkout. This exemption is
flag-gated only; a shell redirect to an outside path such as `pytest tests/ >
/tmp/out.log` is still rejected. An absolute interpreter, runner, or package-manager
executable in *program position* -- for example `/usr/bin/python3`, a venv's
`.venv/bin/pytest`, or a wrapper like `sudo`/`env` in front of one -- is not
treated as a test location, and neither is the value of a narrow set of
interpreter-valued flags/env-vars (`--python`, `PYTHONPATH=`, and similar).
The supported wrappers are parsed only far enough to locate their nested
program: `timeout`, `sudo`, `nohup`, `nice`, `time`, `stdbuf`, `command`,
`env`, and `xargs`. GNU `timeout` consumes one duration after its options
(including bare, suffixed, and fractional values); value-taking wrapper options
are likewise consumed only for their defined options such as `timeout -k`/`-s`,
`sudo -u`/`-g`, `nice -n`, `stdbuf -i`/`-o`/`-e`, `env -u`/`-C`, and
`xargs -n`/`-P`/`-I`. These exemptions
are gated on command position or on a specific interpreter-valued construct,
not on path components: wrapper operands, option values, workdirs,
test/script targets, unrecognized outputs, remote targets, malformed commands,
and arbitrary `/tmp` paths receive no blanket exemption, so a toolchain-shaped path
used as an ordinary argument (`pytest /outside/bin/tests/test_foo.py`) still
fails containment. In narrative execution phrases, the parser may skip one
optional determiner, leading `VAR=VALUE` assignments, and basename-normalized
wrapper paths before resolving the effective head; a direct HTTP(S) URL at that
head is treated as the target. If a recognized wrapper prefix is malformed,
recovery may promote a later command-shaped token only when it occurs before
the governing boundary, and never promotes an otherwise unattached URL.
Wrapper traversal stops only at the next execution verb. Malformed recovery in
both verb-adjacent and verbless narrative clauses, as well as prose
prepositional attachment, stops at governing negation or the next execution
verb. After a command head is successfully resolved or recovered, its target
span runs through the end of the clause. Package acquisition (`pip install ...`,
including the `python -m pip install ...` form) is exempted from the separate
live-target check described below, but never from path containment.
A URL is rejected as a live remote target when it appears in command syntax
(a structured entry, or backtick-quoted command text in a `Tests:` report) or
is reported as the target of an affirmative execution phrase in prose (`ran
curl https://...`, `hit https://...`, `ran the suite against https://...`).
The whole execution phrase is scanned for the attached URL, so an earlier
non-URL prepositional object does not hide the real target (`ran the suite
against the production environment at https://...` is still rejected); the
phrase ends at a negation word or at the next execution verb. A negated
execution phrase (`Did not run curl https://...`, `ran the suite against the
local stub and never against https://...`) and unattached URL-like prose
(deployment notes, session-cookie mentions) are accepted, and
this narrower prose latitude does not extend to command syntax.

The one exception, in command syntax as well as prose, is a URL whose host is
a loopback address: `localhost`, an IPv4 address in `127.0.0.0/8`, or the IPv6
loopback `::1` (for example `http://localhost:8765`, `http://127.0.0.1:8765`,
`http://127.42.0.9:8765`, `http://[::1]:8765`). Coders commonly need to stand
up a local server and drive an E2E client such as Playwright or Node against
it inside the assigned checkout; a loopback target reported as a test command
is accepted while every other host -- including non-loopback private/LAN
addresses such as `0.0.0.0` or `192.168.x.x` -- is still rejected. This
exemption is host-classification only, not a blanket exemption for the
clause: a loopback target reported alongside a live remote target in the same
command (`... && curl https://live.example`) still fails on the live target.
Authority syntax that a browser or Node client could parse differently than
the loop's own classifier -- for example a backslash inside the URL, which
WHATWG URL parsers treat as a path separator and could resolve to a different
host than a strict URL parse reports -- is never treated as loopback, even if
it superficially contains `localhost` or a loopback IP; it is rejected as an
unverifiable live target instead. A structured `tests_run` entry whose only
problem is a test location outside the assigned checkout -- for example an
honestly reported baseline run on a clean copy of the base branch -- does not
reject the hand-off (#991). The orchestrator moves it out of `tests_run`, so it
never becomes a self-reported evidence row, and renders it in a separate
"Out-of-checkout context runs (not evidence)" section; the next reviewer's
handoff context applies the same classification. Only an entry proven to test
nothing but outside targets is context. An entry that names an outside path
but may also test the checkout -- mixed operands, an outside config or ignore
path, or a working directory the guard cannot track -- is refused with a
message telling the coder to report the in-checkout run and the baseline as
separate commands. A read-only measurement of outside paths tests nothing and
is out-of-checkout context too, for example
`du -sk /tmp/coding-review-agent-loop/scratch/<dir>` (#2052). The rule is a
narrow allowlist that never models the shell: the program, bare or after
`agent-loop run-tests [--timeout-seconds N] --`, must be one of `du`, `ls`,
`wc`, `stat`, `find`, `sha256sum`, `md5sum`, `file` or `df`; every option must
be a listed flag that takes no value (for `find`, only `-type <letter>`,
`-maxdepth <n>`, `-mindepth <n>`, `-print`, `-print0`, `-empty`, `-o`, `-a`
and `-not`); and every operand must be a plain absolute path outside the
checkout, not an ancestor of it, and with no `..`. No word may contain
`$`, a backtick, `~`, a quote, a backslash, a glob or brace character, `=`,
`::` or a shell operator, and nothing (no `cd`, `-C`, assignment or wrapper)
may precede the program. Paths are compared as written and canonicalised, so
an outside symlink into the checkout is never accepted. The allowlist is the
only route to context for an entry that names one of those programs anywhere
(including after a wrapper, in `sh -c`, or beside a test runner): such an entry
that fails the rule is refused. It is kept as an in-checkout entry only when
it has the same allowlist shape with every operand a plain path inside the
checkout, or no operand at all (`du -sk`, `du -sk tests`); so `du -sk "$DIR"`,
`du -sk ../scratch`, `du -sk *`, an unbalanced quote, or a measurement chained
after a test runner is refused and re-asked even though it records no outside
path. The launcher variable is exempt only as the leading launcher. Entries
without a measurement program keep the existing classification above.
A refused
`tests_run` entry earns the coder's single semantic-evidence re-ask: the
re-ask quotes the refusal and asks for a corrected `tests_run`, and a second
refusal stops the turn. A managed-broker run whose
test operands point outside the assigned checkout is likewise excluded from
the selectable execution catalog and the journal used for risk-matrix
evidence, so it can never back a verified row. On the failure side the
classification is fail-safe: only a run with positive evidence that every test
target lies outside the checkout counts as context. Any other positional
operand, such as a relative path, a bare directory like `tests`, or a node ID,
is an in-checkout target, and so is the current directory of a test command
with no operand. Relative operands resolve through a resolvable absolute
`cd`/`pushd` and real working-directory options such as `-C`, but not through
pytest's `--rootdir`. After `popd`, `cd -`, a relative or unresolvable `cd`, a
subshell or command substitution, or the end of the `sh -c` script that moved
it, the directory is unknown and a relative or implicit target keeps the run
authoritative. An outside path after a value-taking or unknown option (a
config, report, or ignore path) is never a target; an inside path there still
is, and every token after `--` is an operand. A mixed run, or one whose only
outside path is an option value, therefore keeps its failures authoritative. In
the public local test journal a pure outside run carries an out-of-checkout
context caveat that survives
round metadata; it never counts as an authoritative failure, cannot supersede
or be superseded by an in-checkout run, and renders as "out-of-checkout
context (not evidence)" instead of "uncited authoritative". When the journal
is trimmed for transport, context rows yield to every in-checkout row. A broker
run the guard cannot validate is never a selectable execution ref, but its
failure still counts against risk-matrix rows.

Structured test reports accept non-execution option values confined both lexically
and canonically to `scratch_root() / "scratch"` for display (#1738). Generic
options such as `--input`, `--baseline`, and `--sarif` support separate and equals
forms, including managed wrappers and nested shells. Traversal and symlink
escapes fail closed; repository stores and run checkouts under the shared root
are excluded. Each occurrence is checked: targets, operands after `--`, programs,
working directories, and execution-affecting config/ignore options retain their
guards. Fresh handoffs and resumed reviewer context share this display policy.
It grants no receipt or matrix authority. Strict citations, freeform reports,
and failure reconciliation retain their existing checkout requirements.

On PR follow-ups, structured partition and strict citation workdir refusals run
inside validated acquisition and go back to the same coder through the shared
same-agent re-ask budget (at most two per turn) with re-askable selector
refusals. The budget is independent of ordinary retries and shared across
direct and normalized responses. Correction resumes
the rejected acquisition's session when available, keeps the original task and
bounded sanitized feedback, and validates against its own closed catalog before
publication or finding settlement. A scratch-input receipt remains inadmissible;
replacement evidence must not hide failing observations. Repeated refusals stop
with existing rejection recording and pushed-head recovery. Initial handoffs
receive the display classification without any new retry policy. Operational
and authorization failures retain their existing handling.

Test-observation receipt
citations remain strict, and so do freeform `Tests:` reports that are not
converted to a structured result: if an explicit
test location is outside the assigned checkout there, or a live remote target
is detected anywhere (including in a structured `tests_run` entry), the guard refuses the report. After any available PR follow-up correction,
an uncorrected refusal stops with an `AgentLoopError` naming the offending
command/URL and assigned checkout. When that failure happens after a PR was
already created or detected, the error also confirms the PR state and tells
the user to continue with `agent-loop pr <number>` instead of rerunning
implementation and creating a duplicate PR. For initial issue, task, and
approved-plan implementations, the loop also checks that the assigned checkout
`HEAD` advanced when the coder reports a PR; unchanged `HEAD` is rejected
before the coder PR comment is posted.

These temporary checkouts may disappear after reboot or `/tmp` cleanup. Large
projects and long-lived agent setups should use explicit persistent workdirs to
avoid repeated clone, dependency setup, and indexing costs.

## Agent Memory

Agent memory is enabled by default. Before an agent prompt is built, the loop
creates or refreshes advisory repo memory in a durable, repo-scoped user cache
directory. On Linux the default is:

```text
~/.cache/coding-review-agent-loop/repos/OWNER-REPO/memory
```

If `$XDG_CACHE_HOME` is set on Linux, the root is
`$XDG_CACHE_HOME/coding-review-agent-loop`. On macOS the default root is
`~/Library/Caches/coding-review-agent-loop`; on Windows it is
`%LOCALAPPDATA%/coding-review-agent-loop/Cache`.

The memory cache includes a repo summary, architecture map, module index,
execution/test profile, toolchain facts, and changed files since the previous
memory commit. This context is included in coder and reviewer prompts as
orientation only. The prompt explicitly tells agents that cached memory may be
stale and that correctness, security, and behavior claims must come from the
actual source files and PR diff. The cache is local-only, but it can contain
repo structure, local paths, test command notes, and advisory summaries.

Use these flags to control it:

```bash
agent-loop pr 123 --repo OWNER/REPO --no-agent-memory
agent-loop pr 123 --repo OWNER/REPO --refresh-agent-memory
agent-loop pr 123 --repo OWNER/REPO --refresh-test-profile
agent-loop pr 123 --repo OWNER/REPO --agent-memory-dir "$HOME/.cache/agent-loop-memory/OWNER-REPO/memory"
```

The review-round spool lives beside the memory directory, under
`<agent-memory-dir>/../private/review-round-spool/`. agent-loop therefore
refuses, with an error naming the overlapping path, any memory directory whose
spool would lie inside an agent checkout, a reviewer seat workdir, the
repository checkout agent-loop runs from, or the response directory (#1560):
a reviewer working in that tree could otherwise read the withheld round
results. The check runs at invocation start for `issue`, `task`, `pr` and
`managed-pr` (before any agent turn, and before any directory is created) and
again at each review round (#1565); `discuss` never creates a spool and is not
checked. A repository checkout that is exactly the home directory (a dotfiles
work tree) is exempt from the repository-checkout member, so the default
`~/.cache` memory directory keeps working; a nested repository under home, or
a provider checkout or seat workdir at home, is still refused. Use an absolute
path outside every checkout, as in the example above.

Relative `--agent-memory-dir` values are resolved inside the active coder
checkout when that checkout is an explicit directory, so with an explicit
`--claude-dir`/`--codex-dir` checkout a relative value lands inside that
checkout and is refused at invocation start, before any coder turn. For a default per-run
worktree, relative values resolve under the repo-keyed user cache
(`<user cache>/coding-review-agent-loop/repos/OWNER-REPO/<value>`), outside
every checkout, so they keep working and memory survives worktree removal. Use
`--no-agent-memory` or a custom short-lived `--agent-memory-dir` for sensitive
repositories where local cache retention is undesirable. If a custom memory
directory outside every checkout uses an `.agent-loop` parent, that parent is
ignored automatically so generated memory files are not accidentally
committed. If the previous memory commit cannot be diffed against
the current commit, the loop logs the git failure and treats all tracked files
as changed for that refresh.

## Real Example

This project uses `agent-loop` to improve itself. This command asked Codex to
review existing issue and PR feedback, with both Claude and Gemini reviewing
the result. The work became PR #13:
https://github.com/wwind123/coding-review-agent-loop/pull/13

```bash
~/tools/coding-review-agent-loop/.venv/bin/agent-loop task \
  "Please go over all issue and PR reviews again and see if any future follow-ups are still worth addressing but have not been addressed." \
  --repo wwind123/coding-review-agent-loop \
  --coder codex \
  --reviewer claude \
  --reviewer gemini \
  --dangerous-agent-permissions
```

Read a task from a file or stdin:

```bash
agent-loop task --task-file task.md --repo OWNER/REPO
cat task.md | agent-loop task --task-file - --repo OWNER/REPO
```

## Clarification

Task mode is non-interactive by default. If the coder agent decides the task is too ambiguous and emits `<!-- AGENT_CLARIFY -->`, the command exits with the agent's questions. You can add detail and rerun.

To allow interactive clarification:

```bash
agent-loop task "Add caching to the recent-debates endpoint." \
  --repo OWNER/REPO \
  --interactive \
  --max-clarification-rounds 3
```

In interactive mode, answer the questions on stdin. Finish with a single `.` line or Ctrl+D.

## Auto-Merge

Auto-merge is disabled by default. Enable it explicitly:

```bash
agent-loop pr 123 \
  --repo OWNER/REPO \
  --auto-merge
```

For repositories without the managed exact-head CI contract, auto-merge always
uses the full-board watcher. A merge permit requires a reliable, non-empty
current-head board: the check query and branch protection must be available,
there must be no pending or missing required checks, and all reported checks
must pass. Partial or unavailable snapshots remain fail-closed and are polled;
an otherwise reliable empty board is bounded startup, not success. The live
head is re-read immediately before an exact-head merge proof is sent to GitHub.

`--no-watch-pending-ci` remains parseable for compatibility, but does not
disable the ordinary auto-merge gate; an explicit use with auto-merge emits a
warning. One timeout and attempt budget is shared across watcher polls,
coder-failure rounds, and head-change rounds.
Auto-merge timeout, bounded-startup, and already-exhausted-budget stops retain
their resumable diagnostics and return a non-zero exit. An explicit manual
`--watch-pending-ci` run keeps the same watcher outcomes but stops cleanly
without merging.
Local `--test-command` is an additional local gate, not a replacement for CI.
By default, `--test-command` also runs after coder-created or coder-updated
changes before reviewer rounds, so reviewers are less likely to spend rounds
on code that already fails the configured local test command. Use
`--no-pre-review-tests` to keep `--test-command` as a post-approval gate only.

Failing GitHub checks always block approval and can route back to the coder. Pending or unavailable GitHub checks are treated as an external wait state rather than actionable coder feedback: if every reviewer approves the code and only GitHub checks are pending/unavailable, the loop posts a comment and stops with a clear message instead of erroring or starting another coder/reviewer round. If those checks later pass, manual merge is fine and rerunning is optional unless you want agent-loop to re-check or automate the final step. With `--auto-merge`, the loop instead keeps watching until checks resolve before merging. With active `--managed-ci`, the informational comment is retained but the loop falls through to dispatch the final exact-head workflow; ordinary pending/unavailable checks are not qualification.

Managed exact-head qualification is approval-gated. Reviewers approve a
repaired candidate when no code-level blocker remains even though the managed
qualification job has not run; that approval advances the orchestrator to the
authoritative dispatch. A reviewer disposition cannot itself clear the durable
machine obligation, and the missing post-approval dispatch is not a reason to
withhold code approval.

### Managed exact-head CI

#### Installed repository contract

The checked-in workflow for `wwind123/coding-review-agent-loop` is the
base-branch security boundary for managed CI. It declares the literal
`AGENT_LOOP_MANAGED_CI_V2`,
`AGENT_LOOP_MANAGED_CI_UNLABELED_RECOVERY_V1`,
`AGENT_LOOP_MANAGED_CI_VISIBLE_INTENT_V1`, and
`AGENT_LOOP_MANAGED_CI_HOST_FOOTER_V1` capabilities and subscribes to
exactly `opened`, `synchronize`, `reopened`, and `unlabeled` pull-request
activities. A trusted same-repository draft on `main` with a reserved
`agent-loop/managed-*` head may suppress the opening matrix before its label is
visible; synchronization and reopening additionally require the active
`agent-loop-managed` label. `unlabeled` always selects ordinary CI. Forks,
non-drafts, wrong authors or branches, missing trust configuration, and
malformed or unavailable event data fail open to the Python 3.12 full suite.
No label-addition, readiness, draft-conversion, or arbitrary existing-PR
adoption event is part of this installed route.

The manual dispatch inputs are `protocol_version`, `pr_number`,
`expected_head_sha`, and `managed_nonce`. A managed dispatch is named
`managed-ci-v2 nonce=<managed_nonce>`; ordinary runs use the workflow name.
All four empty inputs mean ordinary manual CI; partial inputs are rejected. The base workflow resolves
`AGENT_LOOP_MANAGED_ACTOR` to the live authenticated identity and requires the
initiating and re-run actors to agree. It then validates the live repository,
open draft, trusted author, reserved branch, managed label, `main` base, exact
head, current workflow revision, and exactly one fresh generation-scoped
handoff record in one of the paired dispatch-requested, attached, or completed
states. Prepared-only, duplicate, ambiguous, stale, foreign, and drifted
records are rejected. The base runner checks `created_at` against its current
epoch time: the record may be at most 15 minutes old and at most 5 minutes in
the future for clock skew. A completed no-status retry is accepted only when
it names the immediately preceding terminal attempt of the same Actions run.

Validation alone exposes the expected SHA. The exact-head job checks out that
SHA, verifies `git rev-parse HEAD`, installs `.[dev]` on Python 3.12, and runs
`python -m pytest` once, split into six repository-selected shard legs named
`Test validated exact head (shard k/6)`. The aggregate job keeps the original
`Test validated exact head` name and fails unless every shard succeeded and
the shard manifests prove exactly-once coverage of the collection; the
publisher reads only that aggregate. The ordinary suite is likewise
`Python 3.12 full suite (shard k/6)` legs plus a `Python 3.12 full suite`
aggregate (skipped when routing suppresses CI, as before). After
"Re-run failed jobs" the verifier uses the highest-attempt manifest per shard;
if a manifest is missing (for example expired artifacts) it asks for "Re-run
all jobs". The partition uses `tests/.test_durations`. A test without an entry
is weighted at the mean of the known durations, so new tests are always
scheduled and drift affects balance only, never coverage. Feature PRs do not
refresh `tests/.test_durations`: a full refresh, with
`PYTHONPATH=ci/managed${PYTHONPATH:+:$PYTHONPATH} CI_SHARD_STORE_DURATIONS=tests/.test_durations CI_SHARD_STORE_DURATIONS_MODE=replace python -m pytest -p ci_shard_plugin -n auto` (the plugin is not loaded automatically), belongs in a dedicated
maintenance PR (see #1551). Timing drift alone must not block CI or review:
missing timings affect balance only, while exactly-once coverage and real test
failures remain blocking. Optional maintenance can add only missing entries with
`PYTHONPATH=ci/managed${PYTHONPATH:+:$PYTHONPATH} CI_SHARD_STORE_DURATIONS=tests/.test_durations CI_SHARD_STORE_DURATIONS_MODE=add-missing python -m pytest -p ci_shard_plugin -n auto`; `CI_SHARD_STORE_DURATIONS_MODE=add-missing` keeps every existing entry
unchanged, writes nothing when no entry is missing, and fails with a usage
error rather than overwrite a store that is not a JSON object.

The validator, exact-head shards, aggregate and publisher live in the reusable
workflow `.github/workflows/managed-ci.yml` (`on: workflow_call`), and the
read-only ordinary suite in `.github/workflows/managed-ci-ordinary.yml`; this
repository's `ci.yml` is a thin caller with two jobs. `ci` (push,
`pull_request`, all-empty manual dispatch) calls the ordinary workflow with
`contents: read` only, so fork runs request no write scope. `managed` (a
dispatch with any non-empty managed input) calls the managed workflow with
`actions`, `contents`, `issues` and `pull-requests` read plus `statuses: write`;
each callee job declares its own narrower permissions and only the publisher
holds `statuses: write`. The caller keeps `run-name`, the `workflow_dispatch`
input declarations and the readiness markers, and forwards the four managed
inputs; the callee requires each forwarded value to equal the dispatch event's
own input, so a caller cannot validate one tuple and test another. Callee
inputs are limited to project parameters (`test_command`, `install_command`,
`python_version`, `shards`, `durations_file`); the trusted actor comes from the
caller repository's `AGENT_LOOP_MANAGED_ACTOR` variable and the default branch
from the live repository API, so no input can weaken a check. The dispatch must
execute from `refs/heads/<default branch>` and the intent's `workflow_revision`
is bound to that branch's head. Sharding is portable: the callee checks out
`ci/managed` from `job.workflow_repository` at `job.workflow_sha` (an empty
context fails closed), and every leg runs `ci/managed/run_shard.py`, which
injects `ci_shard_plugin` with `-p`. With `shards: 1` the command runs unchanged
and only the literal result gate applies. The reusable jobs surface as
`ci / ...` and `managed / ...` checks, so a branch-protection rule that
requires the old bare check names must be updated at rollout. The default
branch now is the reusable workflow's caller, so the stage-A transition shims
(`tests/_ci_shard.py`, `tests/ci_shard_verify.py`) are gone: the plugin is only
ever injected by `ci/managed/run_shard.py`. The publisher writes `final-ci/exact-head` only for
that validated SHA and correlates its terminal description and Actions URL to
the managed nonce, run ID, and current attempt. It writes nothing when
authorization fails before a target exists, and publishes failure when
checkout or tests fail. Pushes to `main` and ordinary manual dispatch remain
full-suite paths.

#### Coder turns cannot dispatch CI before approval (#1366)

While a managed draft waits for review, its skipped or neutral
`pull_request`/`synchronize` check is the expected approval-gated state. Coder
turns and their same-agent re-asks on that PR therefore cannot dispatch ordinary CI to get
a green check:

- **Prompt.** Every coder prompt says that a skipped check is expected, that
  the managed `agent-loop run-tests` receipt is the evidence before approval,
  that the orchestrator dispatches correlated exact-head qualification after
  every required reviewer approves the current head, and that a wish for early
  CI belongs in `remaining_items` for a human operator to decide.
- **`gh` guard.** For those turns agent-loop puts a guard executable named `gh`
  first on the agent's `PATH`. It refuses `gh workflow run`, `gh run rerun`, and
  `gh api` POSTs to `.../dispatches`, `.../rerun`, `.../rerun-failed-jobs`, or
  `.../jobs/<id>/rerun`. A POST counts whether it is explicit (`-X POST`,
  `--method POST`) or implicit through `-f`, `-F`, `--field`, `--raw-field`, or
  `--input`. Arguments are decoded the way `gh` itself parses them, so
  attached (`-XPOST`), equals (`-X=POST`, `--method=POST`) and grouped
  (`-iX POST`, `-if ref=main`) shorthand spellings are refused too. A refused command exits non-zero with an explanation and never
  reaches the real `gh`. Every other command, including `gh pr checks`,
  `gh run view`, and GET `gh api`, is executed unchanged by the configured `gh`
  (`--gh-cmd`).
- **Post-turn audit.** After a guarded turn's last coder continuation
  (a same-agent re-ask or the semantic-evidence correction) the orchestrator lists
  `workflow_dispatch` runs on the PR branch created since the turn started, and
  every known head. This also covers the direct-issue first turn, once the
  created PR is authenticated. A non-managed run found there, for example one
  started through an absolute `gh` path, `curl`, or the web UI, is prepended to
  the coder's round comment as a non-authoritative diagnostic. It is never
  qualification and never cancelled. If the turn is rejected (for example,
  the re-asks fail, a report is invalid, or the checkout fails during
  semantic correction), the same audit still runs and posts its note as a
  separate orchestrator comment before the rejection is raised. In issue and
  approved-plan implementation this applies once the created managed draft is
  authenticated. On a rejected turn a lookup failure is only logged. A
  lookup failure adds only a diagnostic note and never blocks the round.
  The orchestrator's own managed dispatch is not reported: a v2 run is
  recognized by its run name, and a v1 run by the dispatch this process
  recorded (workflow, head, branch and time window) when exactly one listed
  run matches it (#1414). When the match cannot be confirmed (several
  matching runs, one run matching several dispatches, or an unavailable
  listing for the dispatched head), the in-turn matching runs are listed in a
  separate "attribution undetermined" section with that reason, without
  naming a creator.

The guard and the prompt text share one invocation-scoped decision. In the PR
loop that decision is the live managed-CI state for the turn: explicit managed
CI, or implicit `--auto-merge` with an activated contract. Activation fallback
and a revalidation drop turn it off. In issue and approved-plan implementation
the decision is the managed creation intent. Validated-agent retries, same-agent
re-asks, and the semantic-evidence correction that resumes that coder session
inherit the decision, prompt guidance included. Reviewer, planner, and
step-back launches, and their re-asks, never carry it. Orchestrator-owned
GitHub calls, including the post-approval managed dispatch, never pass through
the guard.

The guard is defense in depth, not a sandbox. If the launcher cannot be
installed, the turn continues with prompt-only protection. The guard sets these
variables:

| Variable | Meaning |
| --- | --- |
| `AGENT_LOOP_CODER_CI_DISPATCH_GUARD=managed` | The guard refuses CI triggers. |
| `AGENT_LOOP_CODER_GUARD_TARGET_GH` | The downstream `gh`, resolved against the `PATH` from before the guard was added. |
| `AGENT_LOOP_CODER_GUARD_DIR` | The guard's private directory. The guard removes it from `PATH` before `exec`, so nothing downstream can resolve back into the guard. |

When the downstream target is the `agent-loop-gh` REST shim, an ambient
`AGENT_LOOP_REAL_GH` is preserved unchanged. Without one, agent-loop sets it to
the real `gh` found on the pre-guard `PATH`. The shim therefore keeps its own
real-gh resolution, and read-only passthrough and emulated reads such as
`gh pr view --json` keep working.

**Operator early-CI path.** A human who wants GitHub CI before approval runs
`gh workflow run ci.yml --ref <branch>` with empty inputs from their own shell.
agent-loop reports that run under "Excluded ad hoc workflow_dispatch checks
(operator diagnostics, not PR checks)" and never counts it as final
qualification. Final qualification remains the orchestrator's correlated
exact-head dispatch after approval. The workflow and its `unlabeled` recovery
event are unchanged.

#### Split layout: validate, caller-owned test jobs, publish

The single-job `managed-ci.yml` and `managed-ci-ordinary.yml` workflows above
remain supported and unchanged. Adopters whose tests need more than
`test_command` (service containers, apt or Node setup, a routed matrix, a
separate admission run) can instead compose three stages in their
default-branch workflow, using the reusable entry points
`managed-ci-validate.yml` and `managed-ci-publish.yml` and the
`managed-ci-attest` composite action. A reusable workflow cannot call back into
a caller-supplied test workflow (`uses:` must be a literal), so the caller owns
the test jobs and `publish` verifies them.

1. `validate` runs today's dispatch validation, read-only, and outputs
   `target_sha`, `pr_number`, `nonce`, `run_id` and `attempt`.
2. Caller-owned test jobs (`needs: validate`, `contents: read` only). Each
   starts with a literal `actions/checkout` of `needs.validate.outputs.target_sha`
   and a `git rev-parse HEAD` assertion before any install or test step, and
   ends with the `managed-ci-attest` action.
3. `publish` has a read-only `verify` job and a status-only job. The status job
   is the only job anywhere in the layout with `statuses: write`.

Every `uses` (including `actions/checkout`) is pinned to a full 40-hex commit
SHA with the release tag only as a trailing comment; the attest action rejects
any other ref.

Install the caller as `.github/workflows/ci.yml`. The driver reads only that
file for readiness, so it must keep the literal `AGENT_LOOP_MANAGED_CI_*`
declarations, the `final-ci/exact-head` context, the `agent-loop-managed`
label, the `expected_head_sha` input, the `pull_request` triggers including
`unlabeled`, and the nonce-correlated `run-name`; the driver finds the
dispatched run by that name. Referencing the reusable workflows does not supply
their text to those checks. The PostgreSQL service needs `POSTGRES_PASSWORD`
and a health check, and the test step must use matching connection settings.

```yaml split-caller-template
name: CI

# These declarations are intentionally literal.  The local driver reads them
# from ci.yml as readiness gates (the label agent-loop-managed and the status
# context final-ci/exact-head are also required literals).
env:
  AGENT_LOOP_MANAGED_CI_V2: enabled
  AGENT_LOOP_MANAGED_CI_UNLABELED_RECOVERY_V1: enabled
  AGENT_LOOP_MANAGED_CI_VISIBLE_INTENT_V1: enabled
  AGENT_LOOP_MANAGED_CI_HOST_FOOTER_V1: enabled
  AGENT_LOOP_MANAGED_CI_TRUSTED_BASES_V1: enabled

on:
  push:
    branches: [main]
  pull_request:
    types: [opened, synchronize, reopened, unlabeled]
  workflow_dispatch:
    inputs:
      protocol_version: {required: false, default: ''}
      pr_number: {required: false, default: ''}
      expected_head_sha: {required: false, default: ''}
      managed_nonce: {required: false, default: ''}

# The driver discovers the dispatched run by this nonce-correlated name.
run-name: ${{ github.event_name == 'workflow_dispatch' && inputs.managed_nonce != '' && format('managed-ci-v2 nonce={0}', inputs.managed_nonce) || github.workflow }}

jobs:
  # Ordinary CI for pushes, all-empty manual dispatch and PRs that are not a
  # complete trusted managed draft; a managed draft is qualified by the split
  # jobs below instead.
  ordinary:
    if: >-
      github.event_name == 'push' ||
      (github.event_name == 'workflow_dispatch' &&
       inputs.protocol_version == '' && inputs.pr_number == '' &&
       inputs.expected_head_sha == '' && inputs.managed_nonce == '') ||
      (github.event_name == 'pull_request' &&
       (github.event.action == 'unlabeled' ||
        !(github.event.pull_request.base.ref == github.event.repository.default_branch &&
          github.event.pull_request.base.repo.full_name == github.repository &&
          github.event.pull_request.head.repo.full_name == github.repository &&
          startsWith(github.event.pull_request.head.ref, 'agent-loop/managed-') &&
          github.event.pull_request.draft == true &&
          vars.AGENT_LOOP_MANAGED_ACTOR != '' &&
          github.event.pull_request.user.login == vars.AGENT_LOOP_MANAGED_ACTOR &&
          (github.event.action == 'opened' ||
           ((github.event.action == 'synchronize' || github.event.action == 'reopened') &&
            contains(github.event.pull_request.labels.*.name, 'agent-loop-managed'))))))
    runs-on: ubuntu-latest
    permissions:
      contents: read
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2
      - run: python -m pip install -e '.[dev]'
      - run: python -m pytest tests -q

  validate:
    if: >-
      github.event_name == 'workflow_dispatch' &&
      (inputs.protocol_version != '' || inputs.pr_number != '' ||
       inputs.expected_head_sha != '' || inputs.managed_nonce != '')
    uses: wwind123/coding-review-agent-loop/.github/workflows/managed-ci-validate.yml@0123456789abcdef0123456789abcdef01234567 # managed-ci-split-v1
    permissions:
      actions: read
      contents: read
      issues: read
      pull-requests: read
    with:
      protocol_version: ${{ inputs.protocol_version }}
      pr_number: ${{ inputs.pr_number }}
      expected_head_sha: ${{ inputs.expected_head_sha }}
      managed_nonce: ${{ inputs.managed_nonce }}

  services:
    needs: validate
    if: needs.validate.result == 'success'
    name: services
    runs-on: ubuntu-latest
    permissions:
      contents: read
    services:
      postgres:
        image: postgres:16
        env:
          POSTGRES_PASSWORD: postgres
        ports: ['5432:5432']
        options: >-
          --health-cmd "pg_isready -U postgres"
          --health-interval 5s --health-timeout 5s --health-retries 10
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2
        with:
          ref: ${{ needs.validate.outputs.target_sha }}
          fetch-depth: 1
      - name: Verify exact checkout
        env:
          EXPECTED_HEAD_SHA: ${{ needs.validate.outputs.target_sha }}
        run: test "$(git rev-parse HEAD)" = "$EXPECTED_HEAD_SHA"
      - name: Install dependencies
        run: python -m pip install -e '.[dev]'
      - name: Run tests
        env:
          DATABASE_URL: postgresql://postgres:postgres@localhost:5432/postgres
        run: python -m pytest tests/integration -q
      - uses: wwind123/coding-review-agent-loop/.github/actions/managed-ci-attest@0123456789abcdef0123456789abcdef01234567 # managed-ci-split-v1
        with:
          target_sha: ${{ needs.validate.outputs.target_sha }}
          attestation_id: services
          job_name: services

  unit:
    needs: validate
    if: needs.validate.result == 'success'
    name: unit (${{ matrix.cell }})
    runs-on: ubuntu-latest
    permissions:
      contents: read
    strategy:
      fail-fast: false
      matrix:
        cell: [a, b]
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683 # v4.2.2
        with:
          ref: ${{ needs.validate.outputs.target_sha }}
          fetch-depth: 1
      - name: Verify exact checkout
        env:
          EXPECTED_HEAD_SHA: ${{ needs.validate.outputs.target_sha }}
        run: test "$(git rev-parse HEAD)" = "$EXPECTED_HEAD_SHA"
      - name: Install dependencies
        run: python -m pip install -e '.[dev]'
      - name: Run tests
        run: python -m pytest tests -q -k ${{ matrix.cell }}
      - uses: wwind123/coding-review-agent-loop/.github/actions/managed-ci-attest@0123456789abcdef0123456789abcdef01234567 # managed-ci-split-v1
        with:
          target_sha: ${{ needs.validate.outputs.target_sha }}
          attestation_id: unit-${{ matrix.cell }}
          job_name: unit (${{ matrix.cell }})

  publish:
    needs: [validate, services, unit]
    if: >-
      always() && github.event_name == 'workflow_dispatch' &&
      (inputs.protocol_version != '' || inputs.pr_number != '' ||
       inputs.expected_head_sha != '' || inputs.managed_nonce != '')
    uses: wwind123/coding-review-agent-loop/.github/workflows/managed-ci-publish.yml@0123456789abcdef0123456789abcdef01234567 # managed-ci-split-v1
    permissions:
      actions: read
      contents: read
      statuses: write
    with:
      protocol_version: ${{ inputs.protocol_version }}
      pr_number: ${{ inputs.pr_number }}
      expected_head_sha: ${{ inputs.expected_head_sha }}
      managed_nonce: ${{ inputs.managed_nonce }}
      target_sha: ${{ needs.validate.outputs.target_sha }}
      nonce: ${{ needs.validate.outputs.nonce }}
      validation_result: ${{ needs.validate.result }}
      validation_run_id: ${{ needs.validate.outputs.run_id }}
      validation_attempt: ${{ needs.validate.outputs.attempt }}
      needs_results: ${{ toJSON(needs) }}
      expected_attestations: >-
        [{"attestation_id":"services","job_name":"services","needs_key":"services"},
         {"attestation_id":"unit-a","job_name":"unit (a)","needs_key":"unit"},
         {"attestation_id":"unit-b","job_name":"unit (b)","needs_key":"unit"}]
```

The template matches the fixture caller `tests/fixtures/managed_ci/split_caller.yml`,
and a docs test keeps the two in step. Replace the placeholder SHA with the
commit SHA the release tag resolves to.

**Security contract.**

- The trust root is the default-branch caller. Managed dispatch executes it, so
  a PR cannot change the composition. The caller declares four things
  literally: (a) each expected test job's first steps check out
  `needs.validate.outputs.target_sha` and assert `git rev-parse HEAD` equals it
  before any install or test step; (b) the expected-attestation set; (c)
  `needs` on `validate` and every expected job; (d) the permissions (test jobs
  `contents: read`).
- Only the `publish` status job holds `statuses: write`. `validate`, `verify`
  and every caller test job are read-only; PR-controlled test code never runs
  with write permission, and the status job runs no repository code and
  downloads nothing.
- Pass/fail authority is the Actions jobs API conclusion of each expected job
  name in the current attempt, plus the caller-evaluated `toJSON(needs)`
  results. PR code can influence neither.
- An attestation is an **untrusted correlation claim**. It is written inside a
  runner that has executed PR-head code, so PR code can forge, alter or
  suppress it; it does not prove that the pinned writer ran or that `head_sha`
  is true. `publish` uses it only for correlation and accounting: a declared
  identity reached its final step in this run and attempt naming the validated
  target. A missing, duplicate, extra or mis-bound record fails the run, which
  mainly catches misconfiguration (a wrong ref, a missing attest step, a stale
  artifact). Trust rests on the default-branch literal checkout plus HEAD check
  and the API job conclusion. As in the single-job model, PR-controlled tests
  can still exit 0.
- The status job runs its own correlation guard before building a status: the
  forwarded inputs, `target_sha` and `nonce` must equal the dispatch event
  inputs and `validation_result` must be `success`; otherwise it writes no
  status. Once the guard passes, any verify failure, skip or cancellation
  publishes `failure` on the validated target, and only a fully verified run
  publishes `success`. The one exception is infrastructure: when the verify
  job failed only because its own jobs-API listing stayed unreadable after
  bounded retries (`api_status=unavailable`), the publisher posts `error`
  (description `…;result=error`) instead. See
  [GitHub API retry and outcomes](#managed-ci-github-api-retry-and-outcomes).
  The status context, description tokens and target URL are the same as the
  single-job publisher's.
- The expected set is a **literal** in the default-branch caller; it is never
  computed from job outputs. An empty, malformed, duplicated or oversized set
  fails closed.

**Reruns.** The only supported in-run recovery is the driver-authorized
no-status retry: the intent must be at most 15 minutes old and the retry must be
the next attempt of the same run. Re-run **every** expected job (`Re-run all
jobs`). `publish` selects only current-attempt attestations, so retained
earlier-attempt artifacts are ignored, and a retry that carries over an
expected job from the earlier attempt fails as missing. Every other rerun
(after a published status, with a stale intent, or with an unmatched attempt) is
rejected by `validate` and writes no status. Recover with a fresh managed
dispatch.

#### Managed-CI GitHub API retry and outcomes

Every GitHub API read in the managed-CI workflows and every
`final-ci/exact-head` status POST goes through one inline helper, the
`MANAGED_CI_HTTP_RETRY` block (#1476). This covers the validate step in both
`managed-ci.yml` and `managed-ci-validate.yml`, the split verify job's
jobs-API listing, and both publishers. The block is byte-identical in all five
places and is pinned by `tests/fixtures/managed_ci/http_retry.py` and its
`Source block SHA-256`. It sits outside the pinned publisher, guard and
validator blocks, which are unchanged.

- **Retry policy.** Up to 4 attempts, with exponential backoff of 2, 4 and
  8 seconds plus up to one second of jitter. A `Retry-After` header is honoured
  up to 60 seconds. Opening the request, reading the body and parsing JSON all
  happen inside each attempt.
- **Retried:** network and transport errors (including `IncompleteRead` and
  `RemoteDisconnected`), timeouts, 5xx, 429, a rate-limited 403, and an empty
  or truncated JSON body.
- **Not retried:** 401, 404, 422, a 403 that is not a rate limit, and any other
  4xx. These raise `GitHubApiRejected` after exactly one call.
- **Infrastructure versus rejection.** Only exhausted transient failures count
  as infrastructure (`GitHubApiUnavailable`). A definitive HTTP answer from
  GitHub is a rejection. Error messages name the method, URL, last HTTP status
  and attempt count, and never contain the token.

Outcomes:

| Situation | Status written | Job outcome |
| --- | --- | --- |
| Validation cannot read the API (retries exhausted) | none (stays pending) | Fails (exit 2), annotated `managed-ci infrastructure` |
| Validation rejects the request, including a definitive API 4xx such as a 404 for the PR or actor, or a 401 | none | Fails, annotated `managed-ci validation rejected` with the reason, or with the method, URL and status |
| Split verify jobs listing exhausted after the target was authorized | `error` (`result=error`) on the correlated target | Verify fails; publish succeeds |
| Split verify jobs listing rejected with a 4xx, or a semantic attestation or test failure | `failure` | Verify fails; publish succeeds |
| Status POST exhausted or rejected | none | Publish fails, annotated `managed-ci status publish failed` with the URL and HTTP status |

When validation cannot read the API, `pending` is the only safe outcome.
Validation never produced a validated, correlated target SHA. Writing any state
there, `error` included, would break the rule that an uncorrelated or forged
tuple never receives a status. The job therefore fails loudly with its own
annotation, so it is never a silent pending. The driver's existing completed-run
no-status confirmation and authorized retry path then takes over. Having the
loop's CI watch label this case, and the split `error` status, as
infrastructure rather than a test failure is the companion loop-side issue.

The correlation guard is unchanged. A rejected correlation or authorization
still exits before the retry helper runs, with zero HTTP calls. In the split
publisher, `error` is chosen only after the guard and the builder have accepted
the tuple, and only when the verify result is `failure` and `api_status` is
exactly `unavailable`. `api_status` is an output of the reusable workflow's own
verify job, not a caller input. Retrying a status POST is idempotent: the same
state and description go to the same context, and the latest status wins.

**Migration note for repositories that inline the v2 workflow.** Some
repositories inline the v2 validator or publisher instead of calling the
reusable entry points, for example llm-dialectic. They do not pick up this fix
automatically. Choose one of these:

- Copy the `MANAGED_CI_HTTP_RETRY` block byte-for-byte, together with the new
  call sites: `api_json`/`api_pages` on `github_request`, the classified
  `validate_dispatch` call, and the retried POST.
- Move to the split entry points, `managed-ci-validate.yml` and
  `managed-ci-publish.yml` (#1383 / PR #1406), which carry the fix.

**Migration notes: a routed matrix plus a separate admission run
(llm-dialectic).** llm-dialectic routes a `suite` (docs-contract, smoke, full or
none) at run time and runs a separate Redis-admission job against service
containers. Because the expected set is literal, a route that omits or skips a
declared cell during managed qualification makes `publish` fail closed: safe,
but it blocks qualification. Avoid this by making a managed dispatch always
route to a fixed, declared set of cells, with the expected list matching that
set exactly. PR code cannot widen or narrow either side, because both live in
the default-branch caller. Keep services (`postgres`, `redis`), apt, ICU, Node
and docs checks in the caller-owned jobs, and give the admission run its own
job, attestation id and `needs_key`:

```yaml split-routed-matrix-example
  route:
    needs: validate
    if: needs.validate.result == 'success'
    runs-on: ubuntu-latest
    outputs:
      matrix: ${{ steps.route.outputs.matrix }}
    steps:
      - id: route
        run: |
          # A managed dispatch always runs the full, fixed cell set.
          echo 'matrix=[{"suite":"docs-contract"},{"suite":"smoke"},{"suite":"full"}]' >> "$GITHUB_OUTPUT"
  test:
    needs: [validate, route]
    name: test (${{ matrix.suite }})
    strategy:
      matrix:
        include: ${{ fromJSON(needs.route.outputs.matrix) }}
    # ...checkout of the validated SHA, HEAD check, setup, tests, then attest with
    # attestation_id: test-${{ matrix.suite }} and job_name: test (${{ matrix.suite }})
  redis-admission:
    needs: validate
    name: redis-admission
    # ...services: redis, checkout, HEAD check, pytest -m redis, then attest
  publish:
    needs: [validate, route, test, redis-admission]
    with:
      expected_attestations: >-
        [{"attestation_id":"test-docs-contract","job_name":"test (docs-contract)","needs_key":"test"},
         {"attestation_id":"test-smoke","job_name":"test (smoke)","needs_key":"test"},
         {"attestation_id":"test-full","job_name":"test (full)","needs_key":"test"},
         {"attestation_id":"redis-admission","job_name":"redis-admission","needs_key":"redis-admission"}]
```

Whenever the route job changes, update the expected list in the same change; a
docs test compares the two in this example. The `route` job itself is not
attested, but it must appear in `needs`, so its result is checked by the
`needs_results` rule. Confirm the rendered job names of matrix cells with the
cross-repo probe before relying on them.

#### Trusted integration bases (`AGENT_LOOP_TRUSTED_BASES`)

Risky multi-PR work can run on an integration branch with the full managed-CI
guarantees (CI only after every reviewer approved, exact-head testing, the
trusted `final-ci/exact-head` gate for auto-merge), not only PRs into the
default branch. The repository owner declares the allowed integration bases in
the `AGENT_LOOP_TRUSTED_BASES` Actions variable: whitespace- or
comma-separated entries, each an exact branch name (`refactor/1181`) or a
`prefix/*` pattern (`refactor/*`, which matches `refactor/1181` and
`refactor/a/b` but not `refactor` or `refactorx/1`). Anything else (`*`, `**`,
embedded wildcards, invalid ref names) makes the whole variable invalid. An
unset or invalid variable trusts the default branch only, which is the behavior
without the variable.

```bash
gh variable set AGENT_LOOP_TRUSTED_BASES --repo OWNER/REPO --body 'refactor/*'
```

Trust model:

- The workflow always executes from the default branch, and the intent's
  `workflow_revision` stays bound to the default-branch head. The tool reads
  `ci.yml`, the workflow revision and the dispatch ref from the default branch
  whatever `--base` is; the signed intent records the PR's real base in
  `base_ref`.
- The validator accepts a dispatch only when the live PR base equals the
  intent's `base_ref` and that base is the default branch or matches
  `AGENT_LOOP_TRUSTED_BASES`. The variable is read by the called workflow from
  repository settings, never from a workflow input, so a PR cannot edit it or
  the reusable workflow to qualify itself.
- `--base` that is neither the default branch nor trusted is refused at startup
  (and by `agent-loop managed-ci preflight --base X`) with a message naming
  `AGENT_LOOP_TRUSTED_BASES`, before any agent or review cycle. An unreadable
  variable, or a default-branch workflow without the
  `AGENT_LOOP_MANAGED_CI_TRUSTED_BASES_V1` marker, also refuses a non-default
  base; neither affects default-branch runs.
- Auto-merge and manual qualification re-read the live repository, base and
  head and re-check trust before readying the PR, before publishing a manual
  qualification record and before merging. A retarget, revoked allow-list entry
  or moved head refuses, releases the qualified label and requires
  re-qualification. Residual race: GitHub's merge API guards only the head SHA,
  so a retarget between the final check and the merge call is narrowed but not
  excluded atomically.
- GitHub closes a closing-referenced issue only on a default-branch merge, so
  after a confirmed merge into a trusted non-default base agent-loop closes the
  child issue with a comment naming the PR and base. If the merge succeeded but
  the close was interrupted, a later run (or the staged parent's
  `phase_progress`) authenticates the MERGED PR and retries the closure without
  replaying the merge, and reports unresolved closure instead of claiming the
  stage complete.

Known limitation: the workflow comes from the default branch, so CI-level
changes that exist only on the integration branch (new jobs or steps in
`ci.yml`) do not apply to its PRs until they land on the default branch. Test
code and test infrastructure at the PR head do apply, because the workflow
checks out and runs the exact head. Ordinary `pull_request` CI for an
integration-base PR is not suppressed and is never the trusted gate.

Adopting the reusable workflow in another project: copy the complete caller
below (triggers, `run-name`, routing conditions and permissions), pinned to a
commit SHA (put the tag in a comment, tags are mutable), and set
`AGENT_LOOP_MANAGED_ACTOR` and, for integration branches,
`AGENT_LOOP_TRUSTED_BASES`. The `if:` conditions are part of the contract: the
`ci` job must not run for managed dispatches or for a managed default-base
draft (that suppression is what makes CI run only after approval), and the
`managed` job, which holds `statuses: write`, must not exist for push,
`pull_request` or all-empty dispatch events.

```yaml
name: CI
env:  # literal readiness markers the driver checks
  AGENT_LOOP_MANAGED_CI_V2: enabled
  AGENT_LOOP_MANAGED_CI_UNLABELED_RECOVERY_V1: enabled
  AGENT_LOOP_MANAGED_CI_VISIBLE_INTENT_V1: enabled
  AGENT_LOOP_MANAGED_CI_HOST_FOOTER_V1: enabled
  AGENT_LOOP_MANAGED_CI_TRUSTED_BASES_V1: enabled
on:
  push:
    branches: [main]
  pull_request:
    types: [opened, synchronize, reopened, unlabeled]
  workflow_dispatch:
    inputs:
      protocol_version: {description: Managed-CI protocol version, required: false, default: ''}
      pr_number: {description: Pull request being qualified, required: false, default: ''}
      expected_head_sha: {description: Exact pull request head SHA, required: false, default: ''}
      managed_nonce: {description: Fresh generation nonce, required: false, default: ''}
run-name: ${{ github.event_name == 'workflow_dispatch' && inputs.managed_nonce != '' && format('managed-ci-v2 nonce={0}', inputs.managed_nonce) || github.workflow }}
jobs:
  ci:
    if: >-
      github.event_name == 'push' ||
      (github.event_name == 'workflow_dispatch' &&
       inputs.protocol_version == '' && inputs.pr_number == '' &&
       inputs.expected_head_sha == '' && inputs.managed_nonce == '') ||
      (github.event_name == 'pull_request' &&
       (github.event.action == 'unlabeled' ||
        !(github.event.pull_request.base.ref == github.event.repository.default_branch &&
          github.event.pull_request.base.repo.full_name == github.repository &&
          github.event.pull_request.head.repo.full_name == github.repository &&
          startsWith(github.event.pull_request.head.ref, 'agent-loop/managed-') &&
          github.event.pull_request.draft == true &&
          vars.AGENT_LOOP_MANAGED_ACTOR != '' &&
          github.event.pull_request.user.login == vars.AGENT_LOOP_MANAGED_ACTOR &&
          (github.event.action == 'opened' ||
           ((github.event.action == 'synchronize' || github.event.action == 'reopened') &&
            contains(github.event.pull_request.labels.*.name, 'agent-loop-managed'))))))
    permissions:
      contents: read
    uses: wwind123/coding-review-agent-loop/.github/workflows/managed-ci-ordinary.yml@<sha> # v1
    with:
      test_command: python -m pytest -n auto
  managed:
    if: >-
      github.event_name == 'workflow_dispatch' &&
      (inputs.protocol_version != '' || inputs.pr_number != '' ||
       inputs.expected_head_sha != '' || inputs.managed_nonce != '')
    permissions:
      actions: read
      contents: read
      issues: read
      pull-requests: read
      statuses: write
    uses: wwind123/coding-review-agent-loop/.github/workflows/managed-ci.yml@<sha> # v1
    with:
      protocol_version: ${{ inputs.protocol_version }}
      pr_number: ${{ inputs.pr_number }}
      expected_head_sha: ${{ inputs.expected_head_sha }}
      managed_nonce: ${{ inputs.managed_nonce }}
      test_command: python -m pytest -n auto
```

Both pinned reusable workflows, `managed-ci-ordinary.yml` and `managed-ci.yml`,
expose optional numeric `shard_timeout_minutes`, default **30**. This is the
runner job's `timeout-minutes` for every test shard, including the default
single-shard suite. Repository `ci.yml` callers omit the input and use that
default. External consumers must update the pinned callee revision to a commit
containing this input before using it. For a legitimate single-shard suite
that needs a longer budget, add the following to **both** caller routes' `with`
blocks (ordinary `ci` and `managed`), coordinating their pinned revisions:

```yaml
      shards: 1
      shard_timeout_minutes: 60
```

The selected shard job budget is independent of the local CI watch. The
local ordinary and managed watch defaults to **2400 seconds** (40 minutes),
covering the 30-minute default with ten minutes for validation,
queueing, setup, aggregation and publication. Watch expiry does not cancel hosted CI.
This is not a guarantee under arbitrary queue delays. Explicit positive
shorter overrides such as `--ci-timeout-seconds 1200` are preserved, as are
longer overrides such as `--ci-timeout-seconds 2400` or
`--ci-timeout-seconds 4200`. Larger consumer budgets need a correspondingly
longer watch plus overhead. Startup timeout and opt-in ordinary watching are
unchanged.

Managed v2 watching can report a failed test shard while siblings are still
running and the final status is absent or pending. Only completed non-plumbing
jobs with `failure` or `timed_out` count, from a complete paginated jobs listing
for the authenticated run's exact current positive attempt. The watcher
rechecks live attempt, head, base and authority after reading jobs. Ambiguous,
stale or unreadable evidence continues the bounded watch. An allowed test
failure takes precedence over sibling infrastructure stalls; `cancelled`,
`startup_failure` and `action_required` alone retain existing infrastructure
recovery or bounded watching. Legacy managed CI keeps status-based watching.

Early failure creates the existing repair obligation without cancelling jobs,
publishing status or rerunning plumbing. Coder handoff freshly authenticates
the original audit reference and job evidence, both in-process and on restart.
Lost authority or an advanced attempt retains the checkpoint and stops before
consuming a coder round. The active intent remains attached for the in-flight
publisher. On same-head resume, the exact terminal baseline settles through
correlated terminal status or the bounded terminal-without-status confirmation;
a newer attempt cannot be stamped as that baseline. Historical clearance still
requires a completed record, a later completed successful attempt, correlated
status and a complete board. After a coder head change the old attachment is
historical. A fresh same-head invocation can queue behind unfinished baseline
shards; explicit longer watch budgets may be needed.

A failed per-test timeout or a shard job timeout reaches the always-evaluated
aggregate, whose literal all-shards-success gate fails before the coverage
verifier. For an authorized managed dispatch, the existing publisher then
posts failure for the validated exact head. Whole-run cancellation, runner loss
and status API failure can prevent publication; use the existing managed-CI
recovery guidance for those cases. Local workflow harnesses check the wiring
and simulated outcomes, not GitHub-hosted timeout enforcement.

An integration-base PR is deliberately not suppressed (the expression only
suppresses when the base is the default branch), so its ordinary CI stays
informational and is never the trusted gate.

The callee takes no trusted-bases or actor input.

For this sole-maintainer repository, install and qualify the workflow before
using managed CI: set `AGENT_LOOP_MANAGED_ACTOR` to `wwind123`, authenticate
`gh` as that account, run the read-only preflight, and pass
`--managed-ci-trusted-actor wwind123 --allow-unprotected-managed-ci` on every
applicable issue-created invocation while `main` is unprotected. The waiver is
never implicit, does not weaken other repositories' defaults, does not enable
existing-PR adoption, and does not replace a head-guarded merge. Keep the
serial queue on ordinary CI until live qualification proves suppression,
exact-head status publication, ordinary recovery, and post-merge `main` CI.

For a plan-first issue implementation, the complete invocation is:

```bash
agent-loop issue <issue-number> --repo wwind123/coding-review-agent-loop \
  --plan-first --implement-after-approval --auto-merge --managed-ci \
  --managed-ci-trusted-actor wwind123 --allow-unprotected-managed-ci
```

#### Read-only readiness preflight and unprotected override

Run this before starting agents or creating a PR:

```bash
agent-loop managed-ci preflight --repo OWNER/REPO --base main --trusted-actor LOGIN
```

The command only reads repository, identity, Actions-variable, workflow, branch
protection, and ruleset APIs. It reports visibility, the authenticated and
configured actors, workflow/recovery completeness, and whether GitHub can
independently enforce `final-ci/exact-head`. Its deterministic exit values are
`0` (strict-ready), `10` (known non-ready, ordinary fallback, invalid contract,
or override-eligible), and `11` (ambiguous API/probe failure). A private-GitHub
Free protection API response that says to upgrade or make the repository public
is reported as a plan limitation, not as a missing actor permission.

Strict means either classic required-status protection includes
`final-ci/exact-head` *and* enforces administrators, or an active applicable
ruleset requires that context without bypass actors. Context-only classic rules
with admin bypass, evaluate/disabled rulesets, and rulesets with bypass actors
are voluntary rather than strict. Existing-PR adoption always requires strict,
non-bypassable enforcement.

For an otherwise eligible authenticated plan-first issue-created or
pre-creation `managed-pr` v2 invocation, `--allow-unprotected-managed-ci` may
waive only that protection prerequisite.
It must be written on every invocation; an old label, audit trailer, or
`--dangerous-agent-permissions` never re-enables it. The coder records the
override nonce in the PR body and agent-loop warns locally. This is not suitable
for shared repositories or unattended automation: GitHub cannot prevent a
manual merge, another automation, a compromised credential, or an agent-loop
defect from bypassing the voluntary gate. The flag is rejected for adoption and
does not waive identity, workflow, nonce, exact-head qualification, or
`--match-head-commit` merge checks.

##### Unreadable Actions variable or classic protection (cloud sessions)

Some hosts, such as Claude Code cloud sessions, refuse two of these reads with
HTTP 403 (#1040). Only gh's own trailing stderr status line, for example
`gh: Resource not accessible by integration (HTTP 403)`, counts as a 403. Text
in the response body, a mid-line mention, and conflicting status lines never
do.

- **`AGENT_LOOP_MANAGED_ACTOR` is refused.** `--managed-ci-trusted-actor`
  stands in for the variable at every identity check. The authenticated login
  must still equal it. The run logs that the actor is asserted, unverified
  locally, and enforced by the workflow, and preflight prints
  `variable=<login> (asserted; unverified locally, enforced by workflow)`.
  This fails safe: the workflow compares against the real
  `vars.AGENT_LOOP_MANAGED_ACTOR`, so a wrong assertion leaves ordinary PR CI
  unsuppressed and fails managed dispatch validation. A readable variable that
  differs still refuses. A `404` and every other error behave as before.
- **Classic branch protection is refused.** agent-loop then reads the
  effective branch rules and rulesets. An active ruleset that requires exactly
  `final-ci/exact-head` is still strict, but only when its `bypass_actors` list
  is visible and empty. GitHub hides bypass actors from tokens without
  write/admin access to the ruleset, and hidden bypass actors do not prove
  enforcement. When the rules were fully inspected and show no strict
  enforcement (an empty list, gh's strict `404`/`422` no-rules response, or
  only bypassable, evaluate-mode, or hidden-bypass rulesets), protection is
  `unreadable`. Malformed rule or ruleset data, and a rules read that failed
  any other way, remain `indeterminate`, which no waiver can override.

`unreadable` is a separate state from `voluntary`. Preflight exits `10` for it
and names both flags. It is waived only by
`--allow-unprotected-managed-ci --allow-unreadable-protection` together, on
every invocation. `--allow-unreadable-protection` is rejected without its
companion flag, and so it is also rejected for adoption. Its merge-safety
meaning is the same as voluntary protection: GitHub is not shown to enforce
the exact-head gate. Authorization records persist the waiver as
`allow-unreadable-protection`, the override audit record carries
`protection=unreadable`, and resume commands keep both flags. A later
`agent-loop pr` or `issue` rerun recovers the persisted state from the
actor-authored creation authorization. It refuses without changing the PR
when the flags are missing, when the records disagree, or when the live
assessment differs from the persisted state, including when the base has
since become strictly protected. A missing-flag refusal prints a resume
command that adds the missing flags. One disagreement is reconciled rather
than refused: a PR authorized where protection was `unreadable` resumes, with
both flags, on a host that reads the base as `voluntary`. The PR keeps its
persisted `unreadable` state, and the new resume audit record carries it.
Every other refusal that no flag can resolve, such as a different live
disagreement, authorization records that disagree with each other, or a
record that does not match the PR, says that no resume flag reconciles it and
prints no command. A missing-flag refusal whose records also disagree is
reported as that disagreement. Only a transient GitHub read failure offers a
retry of the same command, and it is labeled as a retry.

This intentionally tightens the issue-created v2 path for workflows that can
suppress `pull_request` CI. A repository that previously ran that v2 flow
without non-bypassable GitHub protection now uses ordinary CI unless the
operator supplies the explicit waiver for that invocation. If activation later
cannot prove readiness, a later waiver is omitted, or the authorization
checkpoint cannot be written, agent-loop removes `agent-loop-managed` and
waits for the workflow's `unlabeled` recovery CI instead of treating a
`no_checks` board as mergeable.

The explicit fresh issue-created command is printed only for an authenticated
issue-created missing or stale authorization whose issue scope is known and
whose invocation includes the unprotected waiver. It is not a remedy for an
unreadable or foreign label event, a missing waiver/protection prerequisite, a
tuple or publication race, an intent-ledger failure, or an adopted/source-managed
PR; those states report the failed prerequisite and require that state to be
restored.

Issue-created unprotected authorization is persisted independently of coder
test evidence. After the live PR number and opening tuple are authenticated,
agent-loop writes one versioned authorization record as an actor-authored PR
comment before validating `tests_run` or test-observation locations. The PR
body nonce remains only an opening-handshake input; PR-body copies, issue
comments, malformed records, coder-authored comments, and mismatched actor,
repository, issue, base, label event, or exact-head fields never authorize
managed CI. A rejected post-PR test report therefore stays rejected without a
handoff or approval, while the same authorized head remains resumable.

Initial and coverage-reask implementation reports receive one shared semantic
correction allowance for report-workdir and selector refusals, including
normalized candidates. Correction resumes the rejected session when
available and must use correction-turn observations. A second refusal exhausts
acquisition; it does not start another coverage re-ask.

If initial correction is exhausted, structured validation fails before a PR
number is accepted or authenticated. No creation authorization, handoff, coverage
continuation or confirmed-PR recovery diagnostic is synthesized from rejected
output. A remote unconfirmed PR may already exist: inspect the issue's open PRs
and the reserved branch before rerunning, and use the same PR recovery path
rather than creating a replacement. Exhausted coverage correction instead
discards that response, falls back to the initial result and re-authenticates
the original PR, including any head pushed during the failed acquisition.
Post-authentication failures retain their authorization audit and confirmed-PR
recovery guidance. Checkout and authorization errors gain no semantic retry.
Recovery
depends on the live protection assessment. For a voluntary or plan-limited
base, a later issue-mode recovery uses the explicit fresh grant:

```bash
agent-loop issue <issue-number> --managed-ci --managed-ci-fresh \
  --managed-ci-trusted-actor <login> --allow-unprotected-managed-ci
```

When entering from PR mode, the issue scope must be explicit:

```bash
agent-loop pr <number> --managed-ci --managed-ci-fresh \
  --managed-ci-issue <issue-number> \
  --managed-ci-trusted-actor <login> --allow-unprotected-managed-ci
```

This is a new operator authorization, not recovered creation provenance. It
requires the authenticated actor, same-repository open PR, reserved issue
branch, selected base, live exact head, expected issue association, an
actor-owned managed-label history, and the canonical approved-plan scope when
one applies. PR mode fetches the issue and its canonical plan comments from
GitHub and requires a server-observed issue timeline association to the PR;
PR-body closing text is corroboration, not authority. Identical retries reuse
an existing valid creation, fresh, or continuity authorization at that exact
head instead of publishing a competing grant; conflicting records,
ambiguous provenance, or changed live state fail closed before labels,
readiness, review dispatch, qualification, or merge writes.
The one exception is accumulated unbound history (#1065): prior grants that
differ from the live grant only in their recorded protection (for example,
grants written by earlier resume attempts on a host that read the base as
unreadable), or compatible grants whose heads GitHub cannot prove are
ancestors of the live head. Neither kind reaches the live head. Rather than
refusing on the conflict it exists to clear, the fresh grant then retires every prior actor-owned authorization record for the PR: it
publishes one superseding record that names the retired comment IDs, and
every later reader (fresh reuse, ordinary recovery, the resume audit, and the
plan-binding check) treats those records as history. Nothing is deleted. A
record whose base, actor, managed-label provenance, or approved plan (other
than a verified retired plan) differs still refuses and is never superseded.
Ordinary resumes retire the same history as they go (#1069), so an
interrupted run does not require the fresh grant. When a continuity record is
published for an orchestrator-produced head, it names in the same act every
earlier record of this actor for the PR that is otherwise compatible (same
base, actor, actor-owned managed-label event, approved plan, and the
protection of the chain being extended) but cannot reach the new head because
GitHub cannot prove its head is an ancestor. That includes a continuity child
of the same predecessor left by an interrupted attempt whose head the branch
has since discarded; a child that can still reach the new head remains a fork
and refuses. The continuity record's own predecessor chain is never retired,
and a failed ancestry comparison keeps the record rather than retiring it.
Records whose recorded protection differs are not retired on the ordinary
path: recovery and the resume audit refuse on them before any round runs,
because which protection state governs the PR is for the fresh grant to
adjudicate. Records that differ in base, actor, label provenance, or plan are
likewise left for the existing checks to refuse.
The grant records the live voluntary or plan-limited protection assessment,
and the PR tuple, managed-label event, and authorization-comment set are read
again immediately before publication. Managed issue recovery from a legacy
association does not backfill a canonical handoff for a response whose report
was rejected; authorization and coder evidence remain separate checkpoints.

Both managed-CI recovery branches — the fresh authorization above and the
ordinary same-PR resume — refresh the child issue snapshot and the
authoritative in-process parent issue snapshot before reading either one's
comments, so a caller-supplied snapshot that predates plan approval cannot
defeat recovery. A staged decomposition child normally carries only its
issue-to-PR handoff record, with the approved plan round living on its parent
issue, so when the child recovery is unavailable and reports no matching
candidate the canonical plan may be recovered from that refreshed parent
snapshot. That predicate is exactly what the recovery model reports, and it is
broader than "the child has no record with the handoff hash": a legacy
free-form child record that does carry the hash but is rejected on its own
derived plan subject also leaves no surviving candidate, and the fallback is
deliberately permitted in that case because the subject-rejected record is
never adopted and the handoff plan hash still has to match whatever the parent
yields. Only divergent accepted child records — several records that match the
hash but disagree on the plan text — report a matching candidate, and those
keep failing closed without consulting the parent. The fallback is hash-only,
passes no expected subject, and reaches the parent solely because the child's
authenticated fresh-phase identity named it; the handoff plan hash remains the
only binding. Documentation never excuses an implementation defect; the source
remains authoritative.

`agent-loop pr <number>` has no caller-supplied parent, so in PR mode both
branches derive it before recovery (#1662). Only a child whose own issue carries
a fresh-phase identity qualifies: its generated staged-parent marker names the
parent, which is fetched once and used only after the child's fresh provenance
authenticates against it. Invalid or conflicting identity fails closed before
recovery. PR body text and handoff-record fields never select the parent. A
non-fresh (split-materialized, hand-created, or legacy) staged child triggers no
extra fetch, and its parent-held plan is still recovered only by
`agent-loop issue <child>`, which supplies the inferred parent. When recovery
still refuses, the message keeps its leading sentence and adds the issues it
searched and the issue-scoped resume command: `agent-loop issue <child>`, or the
`--plan-first --plan-execution-mode auto` form for a planning-routed fresh
child.

Fresh managed resume reauthenticates the raw PR body, repository, branch, base,
head, actor and admitted lifecycle against two independent REST reads.
Opening-tuple refusals name each changed field, its expected source and whether
it failed first or second validation. String values use length/digest summaries;
the body and authorization nonces are never printed. Resolve or recheck the
reported discrepancy before retrying the suggested command. An unavailable or
malformed observation instead names its endpoint and read phase (including the
preceding lifecycle classification). Recheck GitHub availability or the malformed
state; an unreadable response is not evidence that the PR was changed.

When an issue-created managed run is interrupted and the suppression label is
retained, the log line names the resume command. With an authenticated or
explicit issue scope it is the same command the decomposition relaunch list
prints for that child. It adds "or equivalently `agent-loop pr <number>`" only
when PR mode can recover that scope: an unstaged issue, or a fresh child
authenticated against the already-loaded parent. A non-fresh staged child gets
the issue command alone. Without an issue scope the line names
`agent-loop pr <number>`. The hint reads only already-loaded state, performs no
network I/O, and cannot mask the interrupting error.

For a strictly protected base, no unprotected authorization record is needed
and `--managed-ci-fresh` is not a valid remedy. If the response was rejected
before its PR number was accepted, use the ordinary same-PR issue/PR discovery
and managed-CI resume path instead; it reauthenticates the strict PR tuple and
does not rerun implementation. A strict draft/unlabeled re-entry additionally
requires an actor-owned historical `agent-loop-managed` label event before it
reapplies the label. The strict path never mints or accepts a waiver nonce
merely because `--allow-unprotected-managed-ci` was supplied.

To retry an interrupted issue-created managed draft on an unprotected
repository and preserve automatic merging, use the explicit per-invocation
PR-mode command:

```bash
agent-loop pr <number> --auto-merge \
  --managed-ci-trusted-actor <login> --allow-unprotected-managed-ci
```

For a manual-merge resume, replace `--auto-merge` with `--managed-ci`; that
mode publishes a fresh SHA-bound qualification and never calls the merge API.
This is supported resume, not retroactive adoption. The live PR must still be
open, a draft, same-repository, authored by the authenticated trusted actor
(login and immutable ID), on the reserved `agent-loop/managed-*` ref, with the
same live base/head and an active `agent-loop-managed` timeline event applied
by that actor. A prior actor-owned override audit is only provenance; its
editable body nonce never grants authority or gets reused. The audit's
repository/base fields must match, and missing, malformed, ambiguous, or raced
audit/timeline data fails closed to deliberate ordinary release.

The preferred recovery for a canonical issue handoff is to rerun the original
`agent-loop issue <number>` command. That preserves its planning and
implementation shape and reuses the authenticated issue-to-PR association;
`agent-loop pr <number>` is the direct fallback when the PR is already known.
A ready PR that still carries `agent-loop-managed` from a successful explicit
manual qualification is first returned to ready/unlabeled at PR-loop entry,
so the rules below apply to it unchanged.
An authenticated ready/unlabeled issue-created or `managed-pr` PR may be
reconstructed only when the new invocation has an explicit `--managed-ci`.
An implicit `--auto-merge` invocation leaves that state ready and unlabeled,
prints the exact flow-preserving retry, and performs no label, body, comment,
dispatch, or readiness write. Draft/labeled and ready/unlabeled are the normal
accepted lifecycle states; an explicit `--managed-ci` retry may also re-admit
the draft/unlabeled state left by a failed explicit managed run. On a strict
base, that state is reauthenticated from the strict PR tuple plus the
actor-owned historical label event; it does not require or create the
unprotected authorization record. Other mixed states stop before agents run.

A failed managed-CI activation reports what it measured rather than what it
assumes (#1067). Before any label, draft, or readiness write, an authenticated
managed PR must be exactly `open` with labels and draft state that parse
strictly; otherwise activation stops and makes no write. PRs that are not
authenticated managed candidates keep the ordinary or adoption route. Every
activation failure that follows a mutation by this run (a label release
attempt, including the preflight releases, a ready-to-draft conversion, or a
label POST attempt) carries one measured before/now report: the entry state,
the live state re-read after the failure (or "could not be re-read"), this
run's acknowledged or unconfirmed requests, what was restored and why or why
not, and the rendered resume command. The rules are:

- A failed activation never reapplies `agent-loop-managed`. Releasing it is the
  deliberate fail-closed return to ordinary CI; reapplying it would suppress
  ordinary CI on an unqualified head and mint a new label event. The report
  says ordinary CI can resume only when the PR is measured strictly unlabeled
  and the base workflow has the unlabeled recovery route.
- Readiness is restored automatically only when this run's own ready-to-draft
  conversion was acknowledged, no label-ownership integrity failure was
  recorded, the PR is measured draft and strictly unlabeled, and the full entry
  tuple (head repository, head ref, head SHA, base ref, author login and id,
  open state) is unchanged. The restoration is verified by a second read and
  claims no qualification for the head.
- A manual readiness command is printed only for a strictly unlabeled,
  tuple-unchanged draft, after a confirmation command that reads the same REST
  `pulls/{n}` fields as the run's own snapshot, including the numeric author
  id. A failure report never tells you to remove the label, because no label
  event can be attributed to this run. Otherwise only a non-mutating inspection
  and the resume command are printed.
- On a base without the unlabeled recovery route, the run makes no further
  change and reports its recorded requests.
- A dispatch-time release outside activation keeps its behavior and reports
  only the measured current state.

Base resolution records whether the value came from an explicit `--base`, the
repository default, or live PR metadata. This base provenance crosses the
issue-to-PR boundary unchanged. If an inherited repository default differs
from the live PR base, the run stops before workdir setup and prints a retry
with the live base explicitly supplied. An operator-provided `--base` remains
authoritative. Recovery commands replay parser-valid invocation tokens,
including repeated common options and shell metacharacters, and remove only
options that the target subcommand cannot accept. Historical audit records and
old qualification ledgers are provenance only: recovery mints fresh authority
and never asks the operator to delete durable records.

A successful resume records a fresh audit, nonce, and invocation intent
generation. Earlier ledger entries and attached workflow runs remain history:
even a queued, successful, failed, or rejected prior run is logged as the
previous invocation's outcome and is never adopted by the new dispatch. If
safe managed resume is unavailable, agent-loop selects ordinary recovery only
when the base workflow proves an unlabeled pull-request route. It baselines
current-head run IDs before label release, retains the draft, and observes
startup for at most `--ci-startup-timeout-seconds` (default 120). A missing,
queued-only, or jobless run is never success: the draft remains unmerged and
the local terminal prints a deterministic shell-quoted PR resume command. A
new post-`unlabeled` run must complete successfully and the exact head must
have a non-empty complete passing board. It does not accept pre-release green
checks, an empty rollup, or a different SHA. Only the invocation-owned fallback draft
can be made ready, and only an auto-merge invocation can take this
deliberate ordinary-recovery path; explicit managed manual mode fails closed
instead. Unrelated or intentional drafts remain drafts. Agent-loop checks the
exact head before and after `gh pr ready`, then performs one final live-head
read before merging with `--match-head-commit`; if that guarded merge fails,
the PR remains ready and unmerged for a safe retry.

Suppression-capable v2 workflows must additionally advertise
`AGENT_LOOP_MANAGED_CI_UNLABELED_RECOVERY_V1` and subscribe their
`pull_request` trigger to `unlabeled`; when a managed label is released,
ordinary CI must emit a new check on the current head. Agent-loop refuses to
merge a managed-labeled PR on a `no_checks` board.

#### v2 authenticated opening and exact-head provenance

V2 is an explicit opt-in migration that prevents the opening-event matrix race.
Set the base repository Actions variable `AGENT_LOOP_MANAGED_ACTOR` and pass
the same login with `--managed-ci-trusted-actor`. Agent-loop verifies both that
variable and the authenticated `gh api user` login/ID, reads the workflow from
the resolved base ref, and requires its `AGENT_LOOP_MANAGED_CI_V2` marker.
Missing/mismatched trust disables v2 suppression; marker-free repositories use
ordinary CI and complete v1 workflows keep their post-open label handoff.

Participating repositories must make the v2 workflow contract literal and
complete. The committed `.github/workflows/ci.yml` must contain all of these
feature markers exactly: `AGENT_LOOP_MANAGED_CI_V2`, `workflow_dispatch`,
`managed_nonce`, and `final-ci/exact-head`. Its `workflow_dispatch` inputs must
be named `protocol_version`, `pr_number`, `expected_head_sha`, and
`managed_nonce`. The dispatched workflow must set this exact run name (where
`managed_nonce` is the input):

```yaml
run-name: managed-ci-v2 nonce=${{ inputs.managed_nonce }}
```

The final publisher must post the `final-ci/exact-head` commit status to
`expected_head_sha`, with a semicolon-delimited description containing these
exact tokens (in any order):

```text
nonce=<managed_nonce>;run_id=<github.run_id>;attempt=<github.run_attempt>
```

Its `target_url` path must end in `/actions/runs/<github.run_id>` (the host may
be github.com or a GitHub Enterprise Server hostname). Agent-loop
matches each token and the final URL path segment exactly; a matching prefix,
another run, or an earlier rerun attempt is not accepted. The publisher should
run under `github-actions[bot]` (or the configured trusted actor when posting
through that account).

For auto-merge issue work, a v2 preflight gives the coder an atomic creation
intent: create or verify `agent-loop-managed`, use the reserved
`agent-loop/managed-<issue>` branch, then run `gh pr create --draft --label
agent-loop-managed --body-file <path> --base <base>`, naming the configured base
explicitly so a non-default `--base` is honoured. The workflow can suppress later
reopened/synchronize matrices only for the complete tuple: same-repository
head, trusted REST author, reserved branch, draft, and label. The opening event
is necessarily evaluated before GitHub's separate label write and therefore
uses the same tuple without the label; agent-loop must apply the label before
continuing.
A contributor-editable label, branch, or body alone is never trusted. Forks
and ordinary PRs retain regular CI unless they are explicitly adopted as
described below.

For an unprotected override, the coder carries the preflight-minted nonce in
one canonical body record containing only that nonce; it must not add another
reserved body record. During the same issue-created handoff, agent-loop checks
the draft's repository/base/head/branch/label/author tuple and one issue
closing reference, re-reads it to catch races, then publishes the richer
actor-authored PR-comment authorization record before post-PR report checks.
That record has its own versioned schema and binds the repository, issue, PR,
actor login and immutable ID, base, exact head, waiver, nonce, and managed-label
event. It is the only durable source for unprotected issue-created resume.

When an orchestrator-dispatched coder repair advances the PR, automatic
authority movement is allowed only through one unique, gap-free chain of
actor-authored continuity comments. Each continuity record binds the
predecessor authorization comment, predecessor head, new exact head, and the
durable review/coder round metadata identities. The referenced records are
re-parsed, must postdate the predecessor authorization, and must order the
blocking review for the predecessor head before the immediately following
coder record for the new head; unrelated or
malformed metadata and authorization-comment fallbacks are rejected. A push,
branch name, PR body, author, label, draft state, missing link, fork, or race cannot extend
authority; recovery prints the explicit fresh-authorization command instead.

Two reviewer-less rounds are the only exceptions. A merge-conflict resolution
round is the first, because it runs no reviewer. When the head conflicts with the base branch, agent-loop skips the
board and routes the round to the coder, so continuity accepts that head move on
the tool-owned merge-conflict obligation instead of a review pair: exactly one
actor-authored coder round metadata record for the new exact head, newer than
the predecessor authorization, carrying the orchestrator-minted merge-conflict
obligation that no agent response can add or classify. The continuity record
binds that one record, and resume re-parses and rechecks the same shape. This
removes the second `--managed-ci-fresh` grant that an ordinary base-branch move
used to require, without widening what counts as an approval.

An exact-head CI repair round is the second exception. When managed exact-head
CI fails on a head the whole board already approved, the failure did not come
from a reviewer, and the run logs `repairing failed CI` for that coder round.
Continuity accepts the resulting head move on the tool-minted CI obligation
instead of a review pair: exactly one actor-authored coder round metadata record
for the new exact head, newer than the predecessor authorization, carrying the
orchestrator-minted `managed-exact-head-ci` or `github-pr-checks` obligation in
`awaiting_current_head_review`, bound to the failed predecessor head and the new
candidate head. No agent response can introduce that obligation or set its
heads. The run therefore repairs a post-approval CI failure and continues to
re-review, qualification, and merge in one invocation instead of stopping for a
PR-mode resume (#1024). An older binary resuming such a chain cannot
reauthenticate the link and stops rather than granting anything.

A rejected-coder recovery across a fresh grant is the third exception, and it
keeps a real reviewer (#1367). Since #2087 such chains are only read from
history: a pushed rejection now posts a coder record, so no new one is written. When a coder follow-up for round R pushes a
stranded head and its response is rejected, a PR-mode resume needs
`--managed-ci-fresh`, which mints a fresh grant at the stranded head after the
blocking review. The fresh grant records an immutable link to the original
authorization at the reviewed head. The predecessor cutoff is not relaxed:
continuity binds the round-R blocking review of the original head only when it
is newer than that original authorization. The chain must be, in strict
comment order: the seat-bound blocking reviews of the original head; exactly one
rejected-follow-up record (attempt 1, from the original head, observed at the
stranded head); the fresh grant; exactly one attempt-2 recovery coder-dispatch
record on the stranded head for round R+1; and exactly one round R+1 coder
record for the new head. Every rejected or dispatch record of the round-R
dispatch (or for round R or R+1), and every round R+1 coder record, counts toward
"exactly one" wherever it sits and whatever its fields, so an extra, misplaced or
malformed one fails closed rather than being skipped; only the original attempt-1
dispatch of the original head is exempt, and it must precede the rejected record. Both recovery
records must pass their structural checks, including a valid round budget and
rejection reason. The heads must be
exact: the review and the rejected record's origin are the original
authorization's head, the fresh grant and both recovery records name the
stranded head, and the new head differs from both. Under a named reviewer board
every bound review must carry that board's seat binding; otherwise all bound
reviews must carry one identical binding. Every authorization on the chain,
including the original authorization's whole ancestry, must pass the same
per-record and per-link authentication on the current approved plan only:
actor, repository/issue/PR/base scope, waiver, protection waivable under this
invocation, and an actor-owned managed-label event. A recovery across a signed
plan rebind is therefore refused and needs an operator re-review. Publication,
resume and plan binding re-authenticate the identical chain, and any missing,
foreign, malformed, reordered, duplicated, unbound or mismatched link still
fails closed: the PR stays draft and unmerged and no approval is synthesized. A
fresh grant that superseded earlier records has no predecessor link and stays
fail-closed. An older binary cannot re-authenticate such a chain and stops.

A correlated, successful exact-head qualification also retires a carried
ordinary `github-pr-checks` obligation at the qualified head (#1117). The
managed workflow requalifies the head and may skip the ordinary job, so the
former failing check need not reappear. The obligation clears only when the
full board at that head is complete and free of query errors, `final-ci/exact-head`
succeeded, nothing required is failing, pending, or missing, no same-name
observation the board display collapses is failing or pending, and every
observation of a required check is a real success. When branch protection is
unreadable (HTTP 403), the same-head `CLEAN` merge state is required; a draft
reports `DRAFT`, so the run stops before any side effect. Grant the token read
access to branch protection and resume; do not mark the PR ready by hand.
Otherwise the run refuses with `cannot finalize`, naming the unsatisfied
predicate. The refusal appends a `Blocking obligations:` list with one line per
machine obligation: kind, item id, lifecycle, candidate and failed heads, and
either a predicate derived from the ledger or an observation made in this run.
The same lines are logged to stderr, never posted. A `qualifying` predicate means
no authoritative success was recorded, not that CI failed. Observations are
in-memory only, so a resumed run falls back to the ledger predicate.
`repair_required` items at their own failed head, migration,
evidence, and unknown obligations are never cleared this way. A repository that
disagrees should not enable managed CI for that check. When the managed wait
times out with the final context successful and a non-final check failing at
the exact head, the failure is routed to repair like any CI failure; pending or
missing required contexts are named in the timeout error.

A head advance with none of an ordered review/coder pair, the merge-conflict
obligation, or a CI obligation bound to exactly that transition still fails
closed, and the board must still approve the exact final head before
qualification or merge.

#### Creating a managed PR from an existing branch

When code is already pushed to the repository but no PR exists, use the
pre-creation mode instead of creating an ordinary PR and adopting it later:

```bash
agent-loop managed-pr \
  --repo OWNER/REPO \
  --head fix/prepared-change \
  --base main \
  --title "Fix prepared change" \
  --body-file /path/to/pr-body.md \
  --managed-ci \
  --managed-ci-trusted-actor LOGIN \
  --reviewer claude \
  --reviewer agy \
  --review-parallel
```

The command resolves the exact SHA of `--head`, rejects a source SHA that
already has an open PR, and runs managed-CI readiness before creating anything.
It then creates a unique `agent-loop/managed-direct-*` alias at that SHA, opens
a draft, applies `agent-loop-managed`, and publishes and reads back its creation
override audit on a waived base before entering the PR review loop. Failure
to publish or verify this authority closes the partial draft and removes its
reserved alias; incomplete cleanup is reported explicitly.
Use `--managed-ci` to leave a successfully qualified PR ready for the printed
head-guarded manual merge, or replace it with `--auto-merge` to merge the
qualified head automatically.
If the source moves during handoff or draft labeling fails, the partial draft
is closed and the reserved alias is removed. The original source branch is
never changed or deleted.

`--body-file -` reads the PR body from stdin; omitting `--body-file` creates an
otherwise empty body with only the hidden source audit marker. On a repository
whose preflight reports `override_eligible`, add
`--allow-unprotected-managed-ci` to this invocation. Its nonce is embedded in
the newly created body and bound to the actor-authored creation audit. First
activation reuses that root; it does not publish a competing creation root.
The waiver is safe only under the same single-operator constraints documented
above. `managed-pr` never adopts an already-open PR and does not weaken the
strict-only `--managed-ci-adopt-existing-pr` path.

A later process can resume a source-managed PR directly:

```bash
agent-loop pr N --repo OWNER/REPO --base main --managed-ci \
  --managed-ci-trusted-actor LOGIN --allow-unprotected-managed-ci
```

Supply the currently applicable waiver on every invocation; unreadable
protection requires its separate waiver. Resume authenticates the same-repository
managed-direct alias, trusted PR author and active label owner, source record,
opening nonce and verified creation audit. The original source branch's current
tip is not authority. At a later coder head, every accepted transition must have
an actor-owned continuity audit linked to authenticated blocking-review/coder
round metadata, or an eligible conflict/CI obligation, in one gap-free chain.
Every restart creates a fresh resume nonce and intent generation. Explicit
managed re-entry from an unlabeled state authenticates provenance before
changing draft or label state. At PR-loop entry, an open ready PR first releases
a retained managed label, preserving manual qualification re-entry on both strict
and waived bases. Direct low-level ready/labeled mixed-state refusals require
operator restoration to draft/labeled; unknown states require a successful fresh read
before choosing recovery. Refusal itself makes no lifecycle writes.

Historical drafts without a verified creation audit, including drafts interrupted
before publication in older releases, cannot acquire authority from their editable
bodies. Advanced heads without continuity also refuse. Correct unrelated issue
association or body blockers, verify the managed label is absent (respecting
label ownership), and verify an available unlabeled workflow route. Restore that
route if necessary and explicitly ready the draft if ordinary CI requires it.
Then run ordinary review with `agent-loop pr N --repo OWNER/REPO`, omitting
managed-CI, waiver, fresh-authorization, adoption and auto-merge options. A label
DELETE acknowledgement alone does not establish that CI resumed. Issue-created
fresh grants and strict-only adoption do not repair source-managed provenance.

#### Optional adoption of an existing PR

Existing same-repository PRs, whether draft or ready and regardless of their
author, may be adopted only when all of the following are true:

```bash
agent-loop pr <number> --auto-merge \
  --managed-ci-trusted-actor <trusted-login> \
  --managed-ci-adopt-existing-pr
```

This is a distinct opt-in capability. The base-ref workflow must contain the
literal `AGENT_LOOP_MANAGED_CI_V2_PR_ADOPTION` marker in addition to the normal
complete v2 markers. Its absence never changes issue-created v2 drafts; an
adoption attempt simply retains ordinary CI. Agent-loop reads this workflow
from the live base ref, rejects forks, base/head races, closed PRs, and a PR
with `agent-loop-managed-opt-out`.

Before it applies or trusts `agent-loop-managed`, agent-loop must be able to
inspect the base branch's required-status-check protection and find
`final-ci/exact-head`. It publishes a pending `final-ci/exact-head` guard on
the live SHA before suppression and repeats that guard after each adopted head
change. Missing, inaccessible, malformed, or ambiguous protection is
unsupported: no label mutation occurs. This keeps every suppressed adopted
head non-mergeable until nonce/run/attempt-correlated qualification.

The workflow is the security boundary. For every adoption evaluation on
`opened`, `reopened`, `labeled`, `unlabeled`, `synchronize`,
`ready_for_review`, and `converted_to_draft`, it must query the complete issue
event timeline from the base workflow and suppress only if the currently active
managed-label application's actor login and immutable ID match the actor named
by `AGENT_LOOP_MANAGED_ACTOR`. It must also require no opt-out label. API,
pagination, or provenance failures, or a collaborator relabeling the PR, must
fail open to the ordinary matrix. This prevents triage/write collaborators from
suppressing CI by manipulating labels.

The handshake records the active label event ID. A trusted existing label is
reused and never removed by that invocation; a label created by the invocation
is removed only if its exact application is still current on a terminal
unqualified exit (max rounds, agent/reviewer error, interrupt, ordinary
non-zero exit, or head movement). A relabel race is left untouched and ordinary
CI resumes. After qualification/merge the label is retained.

To opt out durably, apply `agent-loop-managed-opt-out` and remove
`agent-loop-managed`: this immediately restores current-head CI and prevents a
later explicit adoption. Removing only `agent-loop-managed` also restores CI
immediately, but a later explicit adoption may apply it again.

V2 dispatches `ci.yml` at the base ref with protocol version, PR, exact SHA,
and a random nonce. The workflow run name, checkout verification, per-PR/SHA
concurrency group, and always-running publisher must carry those inputs. Its
`final-ci/exact-head` status description includes nonce, run ID, and attempt,
and targets that run. Agent-loop persists one actor-owned hidden
`AGENT_MANAGED_CI_INTENT_V2` comment, rediscovers it after interruption, and
converges same-nonce duplicate dispatches to the newest surviving run. It
accepts neither green nor red same-context statuses unless publisher, nonce,
attached run, and latest attempt all correlate. A failure is reported from the
validated run's failing jobs, not base-ref PR checks.

The workflow fullmatches the whole stripped intent comment body, so a trusted
comment can never carry prose or a second record alongside the authorization.
When the base workflow also advertises
`AGENT_LOOP_MANAGED_CI_VISIBLE_INTENT_V1`, its envelope additionally admits one
fixed visible line ahead of the hidden record, exactly
`Managed CI authorization for exact head <sha>.` followed by a blank line, and
the workflow rejects the record when that SHA differs from the payload's
`expected_head_sha`. Agent-loop emits that line only for a base workflow that
advertises the capability; against an older workflow, which accepts only the
bare record, the comment stays marker-only. The bare form remains accepted by
the current workflow for this transition.

##### Host comment footer (#1043)

Claude Code cloud sessions append one fixed footer to every comment they
post, whoever wrote the text: a blank line, `---`, and the line
`_Generated by [Claude Code](https://claude.ai/code)_`, with no trailing
newline. Agent-loop tolerates exactly that suffix, once, and nothing else:

- **Read-back.** A trusted comment write is accepted when the stored body
  equals the posted body, or equals it followed by exactly one footer. Any
  other difference still fails with "returned a different body". Each write
  also reports whether the footer was seen and the read-back's server
  `updated_at`. The comment's `created_at` is never used as a write time,
  because it is the creation time of a possibly older comment. An issue record
  written this way returns the posted canonical body, never the footered one.
- **Strip once, at ingestion.** The footer is removed exactly once, where a raw
  GitHub comment body enters a strict protocol reader. There are three such
  boundaries: authenticated comment envelopes
  (`read_authenticated_protocol_comments`), the managed-CI comment readers,
  and plan-validation diagnostic recovery from issue comments. Strict parsers
  and decoders never strip. A doubled, misplaced, near-miss, or
  whitespace-variant footer therefore still reaches them with foreign text
  attached, and is rejected. The managed-CI issue authorization record is
  authenticated against its complete canonical rendering, or the historical
  marker-only rendering byte for byte, so any extra prose is rejected.
- **Intent envelope.** A base workflow that advertises
  `AGENT_LOOP_MANAGED_CI_HOST_FOOTER_V1` also admits the bare or visible-line
  intent record followed by exactly the footer. That form is matched against
  the raw, unstripped comment body, so no whitespace or second footer can ride
  along. Agent-loop's intent rediscovery uses the same envelope and gates the
  footered form on the same capability.
- **Older base workflows.** Against a base workflow without the capability,
  observing the footer on an intent write is a terminal error. Before dispatch
  (the intent create, or the dispatch-requested update) no run is dispatched.
  After dispatch, the existing run is left in place and not cancelled, no new
  run is dispatched, and no qualification or success is claimed from it. A
  run counts as dispatched only once agent-loop issued the dispatch call or
  attached a run; the `dispatch-requested` state alone is not evidence of a
  dispatch. Merge the updated `ci.yml` into the base branch, then resume.
- **Logging.** The first observation of the footer in an invocation is logged
  once. The latch resets with each owned usage context, so each direct issue,
  task, PR, or discuss run logs at most once, and a nested PR run shares the
  outer run's latch.

PR bodies are not covered: the footer has been observed only on comments.

##### Agent-side mirror of the workflow's intent decision

Rediscovery and dispatch reuse the workflow's decision rather than a looser
parser. The intent page is read unfiltered: a non-object entry reaches the
check instead of collapsing to an unreadable page. A transport failure or a
non-list response keeps the generic "could not inspect" error. The mirror
has two parts:

- A nonce-independent scan that fails the page for every nonce, including a
  freshly minted one: a non-object entry, any comment with a malformed author,
  a trusted login with a drifted actor ID, a trusted non-text body, or an
  envelope-matching trusted comment whose payload is malformed JSON, not an
  object, or not version 2.
- A per-nonce classifier with three outcomes. `authorized` means the workflow
  would accept the record. `recoverable` means a lone valid `prepared` record,
  which the producer may advance. `fail` covers everything else, including
  duplicate same-nonce records and any schema or binding failure.

Adoption is scoped to the invocation's intent generation. A lone valid record
of the current generation is adopted in place, whatever its age. Records from
an earlier generation are superseded and never adopted. A fatal page or a
`fail` verdict stops before anything is adopted, posted, or dispatched.
Differing candidate nonces keep the existing competing-intents error.

The dispatch-requested update that directly precedes a dispatch renews the
record's `created_at` in place. It keeps the same comment, nonce, and
generation. Agent-loop then re-reads the page and requires `authorized` for
its own comment. It also checks the renewed `created_at` against the update's
server `updated_at`, or local time when that is absent. The allowed window is
at most five minutes in the future and at most the workflow's 15-minute age
limit minus a five-minute start margin. Other dispatch-requested updates,
which may attach an existing run instead of dispatching, leave `created_at`
unchanged.

Ledger, freshness, and footer-incompatibility errors are terminal: they are
never routed to ordinary recovery. Their messages name the operator action:
repair or delete the named intent comment, correct the local clock, or merge
the updated workflow. Then resume.

The v2 intent lifecycle is deliberately limited to `prepared`,
`dispatch-requested`, `attached`, and `completed`. `prepared` and
`dispatch-requested` always serialize `run_id: null` and `run_attempt: null`,
including when an earlier invocation or round had an attachment. Minting a
fresh nonce clears all attachment and terminal fields while retaining only the
authenticated contract and invocation-generation provenance. Same-nonce
retries retain a non-excluded attachment even when a workflow-runs read is
temporarily empty; the waiter refreshes that run and no second dispatch is
issued. Only an explicitly excluded terminal attempt may be cleared for
replacement.

After correlated success, auto-merge applies the short-lived
`agent-loop-exact-head-qualified` label, marks the PR ready, rechecks its head,
and merges with `--match-head-commit`. Explicit `--managed-ci` never applies
that bare label and never calls the merge API. It keeps `agent-loop-managed`,
verifies before readiness and again before the audit comment that the active
label event is still the one this run authenticated (same event ID and trusted
actor), marks an issue-created draft ready (an adopted PR must already be
exactly non-draft), writes a SHA-bearing `AGENT_LOOP_MANAGED_CI_QUALIFIED_V2`
audit comment, and prints:

```bash
gh pr merge <number> --repo OWNER/REPO --merge --match-head-commit <qualified-sha>
```

The label stays on the ready PR on purpose. Removing it would fire
`unlabeled`, which always runs the ordinary suite, so the qualified head would
be tested a second time. On a ready PR the label suppresses nothing: routing
suppresses only a draft on an `agent-loop/managed-*` branch. Removing the label
by hand still restores ordinary CI.

Exception: under `--pr-human-evidence advisory`, if an advisory human check is
still in effect at the qualified head (not waived at that head and not
withdrawn), publication leaves an issue-created PR as a draft instead of
marking it ready. The label, both provenance checks, the audit comment and the
head guards are unchanged, and the read-back after publication must show the
exact head, a draft, and the label. The human-checks comment, the audit
comment and the terminal summary all say that the PR is still a draft. Once
the checks are done, mark it ready (`gh pr ready <number> --repo OWNER/REPO`)
or rerun `agent-loop pr <number> --managed-ci`; a rerun at a head with no
effective advisory check readies it on the normal path. Then run the
head-guarded merge command. An adopted PR is never re-drafted, and
`--auto-merge` still stops at the human-checks hold.

If publication fails at any step (head check, guard, either provenance check,
readiness, verification after readiness, the audit write, or the final head
check), the label is released before the error is reported. This happens
whether the PR is still draft or already ready, even for issue-created and
`managed-pr` runs, whose other interruptions keep the label. The release
follows these rules:

- A labels list that proves the label is absent: nothing is written.
- A label owned by this run's event: removed.
- A present label whose event history cannot be read: removed anyway
  (fail-open).
- A readable label event from someone else: left in place, and the error says
  to remove it manually if it is stale.
- A PR that cannot be read: a removal is attempted, and HTTP 404 counts as
  already absent.

If the removal itself fails, the error names the manual label removal.

The PR stays open for a human. A later head change invalidates the result.
Every later agent-loop invocation on that PR, explicit or implicit, first
removes a retained label from an open ready PR at PR-loop entry. That happens
before any managed-CI authentication or workdir setup. The run then follows the
ready/unlabeled contract below, exactly as for a PR qualified before labels were
retained. Drafts, closed PRs, and unlabeled PRs are not touched. If the removal
or its read-back fails, the run stops before any other work and asks you to
remove the label manually. A rerun of a successful issue-created manual result
therefore costs one ordinary run at entry, then makes the PR draft again,
suspending the earlier manual command. If that re-entered run is interrupted
before publication, it is kept draft/labeled for exact resume, like any other
interrupted managed run. If reconstruction fails, rerun managed qualification
or restore readiness manually, and use the old guarded command only after
confirming that exact SHA is still live. Residual: if a human converts a
qualified PR back to draft and pushes, the retained label suppresses ordinary
CI for that push, as for any draft/labeled managed PR. Strict protection still
blocks merging the new head without `final-ci/exact-head`. Remove
`agent-loop-managed` to restore ordinary CI. For an explicitly unprotected run,
the audit and terminal warning state that GitHub cannot force the human to use
the qualified SHA after agent-loop exits. Explicit mode requires complete v2;
it rejects v1 instead of silently claiming qualification.
When known human-only requests (effective advisory human checks or pending
human-evidence obligations) remain at the qualified head, the manual-qualification
summary says the PR still awaits human action, names each request, and gives the
head-guarded merge command only for after that action is done. If publication
kept the PR as a draft because advisory checks remain, the summary says so and
tells you to mark it ready or rerun agent-loop before that merge command.

A v2 issue-created PR has zero billed routing jobs at opening, zero hosted
minutes per intermediate revision, one final matrix, and one rounded
publisher/aggregate minute—about 11–14 minutes for a 10–13 minute matrix.
Because a successful manual qualification keeps the label, no second
ordinary run follows it on the qualified head.
`agent-loop pr <n>` has already paid the ordinary opening matrix and remains
roughly the earlier 20–25-minute shape plus recovery work. Keep routing,
aggregate, and qualification telemetry separate for billing comparisons.

For the legacy v1 contract only, under `--auto-merge`, agent-loop automatically detects a same-repository PR
whose `.github/workflows/ci.yml` advertises the `agent-loop-managed`,
`final-ci/exact-head`, and `expected_head_sha` contract. It applies the managed
label before iterative review, allowing that repository to suppress full
hosted test matrices on intermediate heads. Repositories without those markers
retain the ordinary CI behavior above; a partial contract fails closed.

During managed rounds, the intentionally pending final aggregate and missing
hosted matrix contexts are not presented as actionable review failures.
Actually observed non-final failures remain visible. If a configured
pre-review `--test-command` passes, agent-loop also publishes the non-required
`agent-loop/round-readiness` status on that head; it never publishes readiness
without running that command. Because nothing gates on it, a refused status write
(for example on a host whose proxy forbids commit-status writes) is logged as a
warning and the round continues.

After every required reviewer approves one live head, agent-loop dispatches the
repository's `CI` workflow with the PR number and that exact expected SHA. In
v2 it polls the exact-head status and the validated nonce/run/attempt together.
A correlated terminal status is authoritative; a completed workflow without
that publisher status is confirmed by an immediate re-read and one bounded
subsequent poll, then stops resumably without synthesizing a status. This
applies to every workflow conclusion, including cancellation, timeout,
action-required, success, neutral, skipped, failure, and unknown values—workflow
success alone never qualifies the head. A real correlated failure routes back
to the coder, and a moved head restarts review. A passing aggregate is merged
with `--match-head-commit`, so a different head cannot inherit the approval or
CI result. The terminal-without-status stop records the router-compatible
`state=completed` plus a separate `terminal_outcome: "no-status"` round field,
the exact run attempt, and accumulated excluded-attempt history; it never
publishes the unsupported `terminal-no-status` lifecycle. A later
higher-attempt rerun is accepted when the excluded attempt is known; if the
attempt is missing, the entire run ID remains excluded and only a different
fresh run ID can be correlated. An unchanged head can also dispatch a fresh
same-nonce run. If an adopted PR stops this way, its
invocation-owned managed label is released and the next invocation
re-adopts/reapplies managed mode. A corrected head requires a fresh exact-head
review. The managed route is selected independently of `--watch-pending-ci`;
neither that flag nor `--no-watch-pending-ci` replaces exact-head
qualification with ordinary full-board watching.

Historical authorization records are not rewritten. A pre-existing record
with an unsupported lifecycle value can still block an older router that
validates every trusted record before nonce filtering; remediate that consumer
or preserve its strict validation when rolling out the compatible producer.
The supported nonce-scoped router validates only the requested nonce's
lifecycle, so unrelated historical generations cannot deadlock a fresh
dispatch. Neither behavior infers qualification from `completed` or workflow
success: only a correlated exact-head status with all required checks passing
can reach the merge path.

#### Managed-CI GitHub CLI compatibility

The managed-CI API calls use the GitHub CLI 2.45-compatible pagination
behavior. Paginated array endpoints are decoded as one flat JSON array;
concatenated object pages (such as workflow jobs) are decoded page by page. A
malformed page or entry is unavailable and is never treated as an empty or
absent timeline. The managed-label timeline is therefore unreadable-is-not-absent,
and every ownership, readiness, and merge gate fails closed when it cannot be
revalidated.

Ordinary fallback is authorized only by the centralized release path. Before
removing the managed label it records the IDs of existing workflow runs for
the exact head. Recovery accepts only a newly observed `pull_request` run for
that same head, together with a passing and complete ordinary check board.
There is deliberately no local-clock or timestamp ordering claim: GitHub run
IDs and the exact-head check are the available provenance, and no run observed
is not treated as a successful recovery.

Reconstructed reserved drafts require the authenticated user, the configured
CLI trusted actor, and the current `AGENT_LOOP_MANAGED_ACTOR` repository
variable to agree. Readiness and merge remain fail-closed, with `gh pr ready`
and `--match-head-commit` guarded by a fresh exact-head and inactive-label
provenance check. The workflow must advertise the `pull_request: unlabeled`
recovery trigger for this path.

### Watch pending CI

For repositories not using managed exact-head CI, ordinary `--auto-merge`
always enters the full-board watcher, regardless of the effective
`--watch-pending-ci` value. `--no-watch-pending-ci` remains parseable for
compatibility and produces a warning when explicitly supplied with auto-merge;
it does not weaken that gate. An explicit
`--watch-pending-ci` without `--auto-merge` watches ordinary checks after
approval and reports merge-ready without merging. It does not activate
suppression or replace managed exact-head qualification; when `--managed-ci` is
active it is inert for that managed route, which always waits for
`final-ci/exact-head` itself.

When active, it foreground-polls the full PR check/status/required-check board
using the existing timeout and poll interval controls. It does not call
reviewers or the coder while checks remain pending. A completed actionable
failure resumes the normal coder loop with the check name, conclusion, and
URL. A merge permit requires a reliable, non-empty current-head board with no
pending or missing required checks, and all reported checks passing. Unavailable
or partial queries, unavailable protection, pending checks, and missing
required checks remain fail-closed polling states; only a reliable empty board
uses the bounded `not_started` startup outcome. A new head is re-reviewed, and
the final-round CI-failure path receives one bounded extra round.

One total of `--ci-timeout-seconds` and one poll-attempt budget are shared
across all watcher entries in an invocation, including rounds caused by a CI
failure or head change. Only time inside the watch counts, including the single
plumbing rerun and the polls after it; coder and reviewer time between watches
does not. A new round or a new head does not refill the budget. If the attempts
are already exhausted, the loop records that no fresh poll occurred.
Auto-merge timeout, `not_started`, and pre-poll exhaustion retain resumable
diagnostics and exit non-zero; explicit manual watch-only runs stop cleanly
with exit zero. A passing board is consumed immediately by the exact-head merge
proof, so it does not enter a second CI wait.

The watch runs synchronously with interruptible `sleep` subprocesses, so Ctrl-C
and restarts leave no hidden worker. Timeout and transient API snapshots remain
bounded and print a shell-quoted rerun command only locally; GitHub comments do
not repeat invocation arguments. Dry-run previews the watch without polling,
sleeping, resuming agents, or merging. `--no-watch-pending-ci` does not disable
the ordinary auto-merge watcher.

#### Default decision and end-of-run hint

`--watch-pending-ci` stays off by default without `--auto-merge`. Turning it
on would make every non-auto-merge run block in the foreground for up to
`--ci-timeout-seconds`, which would change behaviour for existing scripted
callers. Instead, when an ordinary non-auto-merge run stops because checks are
pending or unavailable and no watch was active, the stop comment and the
printed message add this hint: "Rerun with --watch-pending-ci to watch CI
(bounded by --ci-timeout-seconds) and re-run plumbing-only failures
automatically." The hint is not emitted when the watch was active, under
`--auto-merge`, or on the managed route. Managed CI (`--managed-ci`) always
waits for `final-ci/exact-head` after approval through its own qualification
wait, with or without `--auto-merge`; it never takes the ordinary pending stop.

#### Final `final-ci/exact-head` state

Terminal watch reports name the observed `final-ci/exact-head` state whenever
that context is on the board, required, or expected by the managed route. The
state is one of `success`, `failure`, `pending`, `stuck-pending` or `absent`.
These reports are the merge-ready message, failing-CI comments, timeout
details, plumbing infrastructure stops and the managed manual-merge message. A
managed timeout whose board is not authoritative for the approved head (a
partial query or another head) keeps the plain timeout refusal, because
that observation is not final-state evidence.

#### Plumbing failures and the rerun-once rule

Some CI jobs publish statuses, route or attest rather than test. When only
those fail, the coder cannot fix the failure. The plumbing catalog is defined
once, in `managed_ci.py` next to `FINAL_CONTEXT`, and contains the exact
managed workflow job names `Validate managed exact-head dispatch`, `Verify
split attestations` and `Publish final exact-head status`, plus the
`final-ci/exact-head` status context. A contract test pins each job name to
the managed workflows. Callers add their own job or status names with the
repeatable `--ci-plumbing-check NAME` option (for example a caller job named
`route`). Matching compares the whole check name, or the final ` / `-separated
segment of a reusable-workflow check name, exactly. It never matches a
substring, so `router` is not `route`.

Before the coder is resumed, every post-approval failure is classified. This
applies both to failures found by the watcher and to failures already visible
in the approval snapshot:

- **Test failure.** Any failing non-plumbing check keeps today's behaviour:
  the failing-checks comment, a `github-pr-checks` obligation and a coder
  round. Test failures take precedence over plumbing failures and stuck
  statuses.
- **Completeness prerequisite.** A board is classified plumbing-only only
  when the check query is `ok`, the listing is complete, branch protection is
  `configured` or `not_found`, and no required check is missing. A partial or
  unavailable board keeps today's routing.
- **Plumbing-only.** Every failing (or confirmed stuck) check is plumbing and
  every test check passed, with nothing skipped. The loop re-runs the failed
  jobs once (`gh run rerun <run_id> --failed`), posts an audit comment, and
  keeps watching under the same time and attempt budget. The run ID is
  resolved from the check run's `check_suite_id`, or from a status context's
  Actions target URL. All observations must resolve to one completed run whose
  `head_sha` is the approved PR head and whose event is not
  `workflow_dispatch`. That run's complete latest-attempt job listing must
  show at least one failed job, every one of them plumbing; otherwise the
  rerun would retry nothing, or something that is not plumbing, and the loop
  stops on infrastructure instead. The rerun is never issued in dry-run, and
  never once the shared watch budget (attempts or deadline) is spent: a
  rerun nothing would observe is a timeout, not a write. Both rerun helpers
  recheck the deadline after their verification reads, immediately before the
  write. Approval-snapshot
  and watcher failures share one rerun budget per head; evidence from before
  that rerun keeps watching, fresh evidence stops on infrastructure.
- **Plumbing awaiting tests.** If plumbing failed while test checks are still
  running, the watcher holds and keeps polling. It reruns once if the tests
  then pass, and resumes the coder if a test fails. If the budget expires, it
  takes the timeout path, never a coder obligation. Without a watch, the
  approval snapshot takes the pending stop with the hint. A confirmed stuck
  status whose run has no failed job is held the same way while any other
  check is still pending: the infrastructure stop applies only once they
  settle, and a test that fails during the hold still reaches the coder.
- **Stale evidence.** After the rerun, failures from the earlier attempt are
  polled through: the same failed check-run IDs, or the same status context,
  run and `created_at`. Only a fresh-attempt plumbing failure counts as the
  second failure. A fresh test failure still reaches the coder at once.
- **Infrastructure stop.** The loop stops with an infrastructure message that
  names the run URL, the plumbing checks and the `final-ci/exact-head` state.
  This happens when plumbing fails again after the single rerun, or when the
  rerun cannot be performed safely (the run is unresolvable, its head does
  not match, the actions write is denied, or `gh run rerun` fails). No coder
  obligation is recorded and no merge is attempted. Like the
  infrastructure-stall stop, it exits zero and is resumable. Without a watch,
  a plumbing-only approval snapshot stops this way and names
  `--watch-pending-ci`.

The rerun budget is one per approved head per invocation and is not
persisted, so each operator rerun of the command may spend one rerun. A head
change during or after the rerun keeps the existing re-review path.

#### Stuck pending statuses

A required status (or a catalogued plumbing status) that stays `pending` after
its producing workflow run completed is a plumbing failure by cause, not
"still running", whatever its name. For a pending status whose target URL
names an Actions run, the watcher reads the run. When the same (context, run,
attempt) reads `completed` on two consecutive polls, the status is
`stuck-pending`. A status whose run is still in progress, whose run or job
listing is unreadable, or that has no Actions run URL stays ordinary pending.
A stuck status feeds the classification above, decided from the run's job
listing, never its aggregate conclusion. A failed non-plumbing job keeps test
precedence and resumes the coder. The loop re-runs once when the run's failed
jobs are all plumbing, and stops on infrastructure when the run has no failed
job, because a `--failed` rerun would do nothing.

#### Managed route

A managed run that completes without publishing its correlated
`final-ci/exact-head` status (terminal without status) gains the same
rerun-once rule. The run's complete job listing must show only plumbing jobs
failing and every test job successful, and the counted PR-head board must be
authoritative and complete (nothing pending or missing except
`final-ci/exact-head` itself), with every non-plumbing board check
successful: a skipped test did not pass. The managed wait and the rerun
decision share one monotonic deadline as well as the poll budget, so a rerun
is never issued once `--ci-timeout-seconds` has elapsed. A failing test, on
the board or in the run's jobs, takes precedence: the loop records the managed CI obligation and
resumes the coder, also when the run ended without publishing a status (for
example a fresh test failure in the rerun attempt). The loop re-reads the authenticated
audit record and requires the completed `no-status` transition for the run's
current attempt N, which the dispatch validator accepts for attempt N+1. It
then verifies the attached run against the contract (workflow revision, run
name and nonce, trusted actor) and requires the authenticated `gh` user to be
the trusted actor. Only then does it issue one full `gh run rerun <run_id>`
without `--failed`. The split publisher deliberately rejects a validation job
carried over from an earlier attempt, so the managed rerun is full and
validation runs again. The qualification wait then ignores attempt N until
attempt N+1 is observed. A second plumbing failure, or a refused rerun, stops
on infrastructure.

When a managed test failure has left a same-head repair checkpoint, an operator
rerun that actually publishes a correlated later-attempt success can settle that
checkpoint on `agent-loop issue N` or `agent-loop pr N` resume. The loop checks
again before each repair handoff, so a completed rerun can also prevent another
unchanged-head coder turn during an invocation. The result must belong to the
recorded nonce, run, target head and base, come from the trusted workflow and
publisher, and have a complete passing check board. A green context by itself
is insufficient. This recovery consumes existing evidence; it does not request
or authorize a rerun. A later failure still follows the repair path, while
pending or unreadable evidence leaves the obligation unresolved and stops
before consuming another coder turn.

When the authenticated original baseline is still `in_progress` without a
conclusion or correlated terminal status, repair handoff waits locally using
`--ci-poll-interval-seconds` and `--ci-timeout-seconds`. A finite poll budget and
monotonic deadline include API time and cap each sleep to the remaining time.
Every observation rechecks the original audit record, advertised actor, strict
workflow provenance, explicit same-attempt identity and target head. Completion
or terminal publication ends waiting and applies the existing failure checks;
success cannot authorize repair. Authenticated live failed-job evidence still
permits immediate repair. Queued/waiting originals and pending newer attempts
retain their existing refusal behavior. Timeout keeps the checkpoint, managed
label and spent budget without dispatching a coder or CI; resume the original
issue or PR command when evidence is available. The run log records the wait:
one line when it starts (run, attempt, timeout and poll interval), then one line
when failure evidence arrives or the wait times out, with the elapsed seconds.

The baseline failure can authorize repair during the publication race: the
strictly authenticated live run must be `in_progress` with no conclusion and
explicitly report a positive integer attempt equal to the recorded failed
attempt. A matching authenticated failure status must bind the nonce, run,
attempt and target head to the HTTPS GitHub repository/run URL. Missing or
malformed live attempt identity cannot use the effective snapshot fallback to
authorize this exception. Both actor and triggering-actor login/ID validation
remain strict. Later attempts still require completion before failure can
justify repair. This exception retains the obligation and spent budget; it
neither settles success nor authorizes a rerun, dispatch or merge. Resume and
each coder handoff revalidate live evidence.

The observed historical result is carried separately from the new invocation's
dispatch authority. Automatic merge remains head-guarded. Manual qualification
publishes the observed run, attempt, nonce, original generation and source audit
reference, retaining the normal readiness and label rules. Current reviewer,
plan, requirement, architecture and evidence gates still apply. Older repair
checkpoints recover only when authenticated history uniquely establishes the
failed-run binding; if it does not, recovery stays unresolved rather than
selecting an arbitrary green run. A restart revalidates recorded settlement
against live GitHub evidence.

A managed run that published a failure status although only plumbing jobs
failed leaves a plain `completed` audit record, which the validator rejects
for N+1. The loop therefore stops on infrastructure without a rerun or a
record rewrite. Rerunning the command on the same head reattaches the same
failed run and reaches the same stop. Recovery needs a new head commit on the
PR, which re-enters current-head review and mints a fresh head-scoped managed
intent and dispatch, or the managed resume and ordinary-recovery options in
this guide.

### External CI infrastructure stalls

GitHub-hosted runner capacity incidents can leave a check-run `queued` indefinitely with no job ever starting, or cause it to be cancelled before execution because a runner could not be acquired. Left unhandled, a coder round could otherwise run an unbounded `gh run watch` and consume an entire session without producing a result.

Two independent, complementary mechanisms bound this instead:

- **Detection and classification.** Every `get_pr_checks` fetch classifies each check-run against `--ci-queued-grace-seconds` (default 1200): a check still `queued`/`pending` with no job started past the grace period is `queued_too_long`; a check-run cancelled (or `startup_failure`) with no real start is `runner_unavailable`. A check is only ever treated as a full stop when the *whole* check board is wholly infrastructure-blocked — every failing/pending check is a classified stall, no required check is missing, and branch protection and the check query both succeeded. A single genuinely failing test, a never-reporting required check, or a partial API failure never takes this exit; it falls back to ordinary pending/failing handling instead. When the whole board is wholly blocked, the loop posts a comment explaining that no code change is required and no merge was attempted, and stops in a state that is safe to resume later — rerun the same command once GitHub Actions runners recover. With `--auto-merge`, the same predicate governs whether the CI wait loop exits early with that message instead of merging.
- **Bounded coder observation policy.** Independent of classification, every coder prompt forbids `gh run watch`, `gh pr checks --watch`, or any other unbounded CI wait. A coder may take at most 3 status snapshots, spaced at least 30 seconds apart, for at most 120 seconds of total CI observation per turn; past that bound it must return its terminal blocking response immediately, naming the affected check/run and noting that work should resume once GitHub Actions runners recover. This applies even if a reviewer's finding is not recognized as a canonical stall-only item, so a coder round can never wait indefinitely on GitHub Actions infrastructure.

Reviewers see the same classification (an "External CI infrastructure stalls" section in the PR checks context) and are instructed not to record a classified stall as a blocking code item; any other failing or never-reporting check remains ordinary review work.

### PR-checks gate scope: ad hoc workflow_dispatch runs

The PR-checks gate counts the current-head board **minus** check runs from ad hoc `workflow_dispatch` runs, so a deliberately failing operator dispatch (for example a plan-required negative hosted test) does not become an unclearable PR-checks blocking item.

- **Predicate.** A check run is excluded only when it was created by the GitHub Actions app, its own `check_suite.id` belongs to a same-repository `workflow_dispatch` run on the PR head whose name does not start with `managed-ci-v2 nonce=`, and any URL-derived run id agrees. Everything else counts: `pull_request`/`push` runs, non-Actions apps, the managed qualification run, unjoined or conflicting checks, and every commit status context including `final-ci/exact-head`.
- **Rebuild.** When an exclusion candidate exists, the board is rebuilt from the complete paginated `filter=all` history so an excluded newer dispatch cannot hide an older counted failure. Only fully identified same-suite reruns are collapsed; conflicting or identity-less observations stay independent and reach `shadowed`, so managed qualification stays strict. A required check reported only by an excluded run is still missing (pending).
- **Fail closed.** If the dispatch lookup fails nothing is excluded (a note is recorded). If a candidate exists but the history is unavailable or inconsistent, nothing is excluded and the board is non-authoritative: partial query, `unavailable` unless a check is positively failing, so it can neither pass the gate nor qualify managed success.
- **Reporting.** `PullRequestChecks.excluded` and `exclusion_notes` name each run id and head SHA; reviewer/coder context and gate details show an "Excluded ad hoc workflow_dispatch checks" section, and the run log records the exclusion.
- **Cost.** One extra read per live fetch whenever Actions check runs are present; the history read only when a candidate exists.
- **Caveat.** Merge-time protection handling is unchanged: under an unreadable (403) classic protection the merge state may be UNSTABLE while a failing dispatch run exists, and the loop stops fail-closed.

### Merge conflicts

GitHub's own mergeability computation, not just the current-head CI check, is
evaluated before spending reviewer time or an auto-merge CI wait: a PR whose
branch has drifted out of sync with its base can otherwise pass every
reviewer round only to fail to merge, or run CI against a head that stops
being relevant the moment the base advances.

- **When it's checked.** The loop probes `gh pr view --json
  mergeable,mergeStateStatus,headRefOid,baseRefName` at the start of every
  review round (before any reviewer is invoked) and again right before
  fetching GitHub PR checks / attempting `--auto-merge` (the "merge gate").
  `--auto-merge`'s CI wait also re-checks mergeability on every poll, so a
  conflict that appears mid-wait stops the wait immediately instead of
  polling a check on a head that can no longer merge.
- **Classification.** A `mergeStateStatus` of `DIRTY` or a `mergeable` of
  `CONFLICTING` is a confirmed conflict, checked first so it wins even if the
  other field is null. A `mergeable` of `MERGEABLE` is mergeable. Everything
  else — including GitHub's own `UNKNOWN` (still computing), a non-zero `gh`
  exit, or unparsable output — is `unknown` and is treated exactly like
  `mergeable`: it never triggers a coder round on its own. An explicit
  `UNKNOWN` is retried up to `--mergeability-poll-attempts` times (default 3),
  `--mergeability-poll-interval-seconds` apart (default 5), before settling as
  `unknown`.
- **What happens on a confirmed conflict.** Reviewers are skipped for that
  round, and no CI wait or `gh pr merge` is attempted. The coder is
  dispatched with a dedicated prompt naming the observed base branch and head SHA, instructed to sync the branch, merge
  `origin/<base>`, resolve every conflict, run relevant tests, commit, and
  push to the same PR — never opening a new PR, never waiting on CI, and
  never force-pushing over unrelated work. Any other genuinely unresolved
  reviewer items are carried into the same round.
- **CI failures already reported on the conflicted head.** The loop reads the
  checks once, just before the conflict prompt, and adds any completed failures
  (name, status and link) to it, marked as observed on the pre-merge head and
  possibly out of date. The coder looks at them after resolving the conflict and
  fixes those that still apply. This is context only: it creates no blocking
  item or PR comment, and CI on the pushed head still decides. Pending, missing
  and infrastructure-stalled checks are left out. If the read fails, the loop
  logs it and continues the conflict round without the context.
- **After a resolution push.** The next round re-probes mergeability from
  scratch; once GitHub reports `mergeable` (or `unknown`), the synthetic
  conflict item clears itself and normal reviewer/CI flow resumes against the
  new head — prior approvals and checks from the old head are never reused
  for merging. If the head is still unchanged the next time a conflict round
  would be dispatched (the coder made no progress), the loop stops cleanly
  with an explanatory comment instead of looping.

### Unchanged-head follow-ups

A PR follow-up coder turn that leaves the PR head
unchanged is counted. After two consecutive such turns the loop stops with a
human-review error instead of starting another review of the same diff, which
could only repeat the same verdict until `--max-rounds` ran out. A turn that
moves the head resets the count, and the count belongs to one head: a round
that starts on a different head, for example after an external push, starts
from zero. For a planning child, the error also names the
signed child-plan supersession route and the issue-mode rerun command, because
a finding that requires re-planning can never be satisfied by a PR-mode coder
turn.

### Focused, bounded local test selection

A same-PR follow-up scoped to a wording correction in two files does not
justify pulling in a `tests/test_server.py`-class suite (hundreds of
unmarked FastAPI/database/SSE tests) or a `pytest tests/ --ignore=...` list
that amounts to nearly the whole repository. A coder that does this and then
backgrounds the run and polls it — via a shell loop watching a process ID or
a task-output file — consumes the session for many minutes with no visible
progress and leaves manual interruption as the practical recovery path. This
is distinct from [External CI infrastructure
stalls](#external-ci-infrastructure-stalls): that section bounds waiting on
*GitHub Actions* infrastructure; this one bounds the *local* test command a
coder chooses to run and how it runs it.

Every coder prompt built by `coding_review_agent_loop.prompts` requires:

- **Proportionate selection.** Tests must be chosen for the files actually
  changed and the reviewer item being addressed, preferring the repository's
  verified focused test command from the execution profile when one covers
  the change. When the change is narrow, the coder must give a one-line
  rationale for each selected test module tying it to a changed file or
  reviewer item.
- **A breadth prohibition with an escape hatch.** No whole-`tests/` run, no
  `--ignore` list that is effectively the whole suite, and no broad
  server/database/integration/end-to-end suite — unless the change actually
  touches those surfaces, focused tests demonstrably do not cover it, or a
  human or the issue explicitly asked for full-suite verification. Normal
  full-suite verification for a genuinely broad change stays available; only
  the unnecessary or mis-targeted case is prohibited.
- **Foreground execution under a bounded timeout.** Required completion
  tests run in the foreground with visible output, bounded by the wrapper's
  whole-command watchdog, which is no greater than the configured finite
  run-level ceiling (1,800 seconds by default). Coders omit `--timeout-seconds`
  for a command with no timing history and never pass a value below a rendered
  recommendation (#2246). This is a maximum allowance for one individually justified
  command, not a default reason to choose a broad suite. Coders must not launch pytest in the background or
  spawn auxiliary shell loops that poll process IDs, `ps`/`kill -0`/`wait`,
  or task-output files to learn whether a test finished.
- **A valid terminal path on timeout.** If a required test exceeds its
  bound, the coder terminates the run and returns a valid terminal response
  immediately, naming the exact command and the timeout, rather than
  silently waiting or retrying with a broader selection. The one exception is
  a self-chosen cap below the rendered recommendation (or the ceiling) whose
  output was still making progress: that command gets exactly one rerun with
  `--timeout-seconds` omitted, described under the `run-tests` wrapper.
  `build_task_prompt`
  and `build_task_clarification_prompt` document a no-PR `AGENT_STATE:
  blocking` result for exactly this case, so a free-form task turn that must
  stop after a bounded timeout has an ordinary terminal path instead of
  being forced into an `agent_unavailable` report reserved for genuine
  environment/tooling failure.

This per-command coder policy is separate from the three-snapshot,
120-second GitHub CI observation limit and from the orchestrator's optional
`--test-command` parsing and execution path; it does not change either one.
When `antigravity` is the coder, configure
`--antigravity-print-timeout-seconds` above the selected command watchdog plus
`max(300s, 20%)`, and leave additional budget for analysis, edits, reporting,
and other turn work. The run-level ceiling can be raised for a justified long
suite with `--coder-test-command-timeout-seconds`; the default 600-second
whole-invocation deadline may be too short for that selection. Apply the same
headroom principle to any other backend-imposed whole-turn deadline.

The completion-recovery prompt (sent once, when a prior implementation turn
ended without a valid terminal marker and its text suggested deferring to
background work) instructs the coder not to poll or wait on that old job —
no PID watching, no `ps`/`kill -0`/`wait` loop, no tailing its log or
task-output file — but to terminate a known process once if needed and
re-run the command it actually needs in the foreground under the bound.

## Agent Permission Flags

By default, this standalone package does not pass permission-bypass flags to either agent. This is safer for open-source use, but some CLIs may prompt or fail in non-interactive mode unless you provide suitable flags.

For trusted local automation, opt into permission bypasses explicitly:

```bash
agent-loop issue 56 \
  --repo OWNER/REPO \
  --dangerous-agent-permissions
```

This applies:

| Agent | Flag |
|-------|------|
| `claude` | `--dangerously-skip-permissions` |
| `codex exec` | `--dangerously-bypass-approvals-and-sandbox` |
| `gemini` | `--yolo --skip-trust` |

Dangerous permissions do not relax the assigned-checkout rule. They make it
more important: the CLI may allow cross-checkout mutation, but the prompt and
response validation still require coder work to remain in `AGENT_LOOP_WORKDIR`.

You can also provide exact per-agent replacements. Repeat once per token:

```bash
agent-loop issue 56 \
  --repo OWNER/REPO \
  --claude-arg=--permission-mode --claude-arg=acceptEdits \
  --codex-arg=--sandbox --codex-arg=workspace-write --codex-arg=--ask-for-approval --codex-arg=never \
  --gemini-arg=--approval-mode --gemini-arg=auto_edit
```

### Sandboxed role permissions

`--agent-permissions {default,sandboxed,dangerous}` selects the mode;
`--dangerous-agent-permissions` is an alias for `dangerous` and conflicts with
any other mode. `default` and `dangerous` produce exactly the argv above.
`sandboxed` builds CLI-enforced grants for each Claude and Codex invocation from
its role (implemented in `agent_permissions.py`):

- Only the exact `coder` role gets the coder grant. Every other role,
  including role-less planner turns and unknown roles, fails closed to
  read-only. Every committing turn (direct and plan-first issue
  implementation, task implementation, PR fixes) therefore passes the `coder`
  role explicitly; a role-less implementation turn would get the read-only
  grant and could neither edit nor commit.
- A Claude coder gets `--permission-mode acceptEdits`, `--setting-sources
  user` (so checkout `.claude/settings*.json` cannot widen later grants),
  path-scoped `Write`/`Edit` rules for its assigned checkout (the configured
  path and, when it differs, its resolved path), `Write`/`Edit` rules and
  `--add-dir` for its own per-turn response directory only, `Bash(git *)`, the gh subcommands coder prompts use, the read-only inspector,
  and one exact, wildcard-free rule for the resolved `agent-loop run-tests`
  invocation, which is the same string the coder prompt shows. The invocation
  uses `--test-command`, else the first verified test-profile command, and the
  preflight-verified, virtualenv-preserving wrapper. The only wrapper candidate
  is the running install's pinned launcher (see
  [Agent-loop executable pin and receipt tool identity](#agent-loop-executable-pin-and-receipt-tool-identity));
  an ambient-`PATH` `agent-loop` or an unpinned `python -m
  coding_review_agent_loop.cli` spelling is never granted. When nothing
  resolves the test rule is omitted and a warning is logged.
- A Claude non-coder gets `--restricted`, `--tools
  Read,Grep,Glob,Write,Edit,Bash`, an empty `--strict-mcp-config`,
  `--permission-mode dontAsk`, `--permission-prompts none`, `Write`/`Edit`
  rules for the turn's own per-turn response directory only, and one Bash rule: the pinned
  `agent-loop inspect` prefix. It also gets `--disallowedTools` for `git` and
  `gh`: Claude Code auto-approves some read-only commands (`git status` among
  them) whatever the allow list says, so omitting a program does not refuse it,
  and a bare `git` in the shared checkout would run a planted `.git/config`.
  The deny rules are declared before the allow rules so neither variadic option
  absorbs the other, and they do not cover the inspector prefix. See the
  README's [inspector reference](../README.md#sandboxed-role-permissions).
- Agent-loop-owned Git uses a closed child environment in every permission
  mode. Inherited `GIT_TRACE*`, `GIT_CONFIG_COUNT`, `GIT_EXTERNAL_DIFF`,
  alternate repository variables, and executable lookup paths do not reach
  those commands. The caller's environment is unchanged.
  In sandboxed mode, agent-loop also overrides inherited `GIT_TRACE*` and
  `GIT_CONFIG_COUNT` to `0` in its own process and its agent children, and
  removes `GIT_EXTERNAL_DIFF` there, so an inherited external-diff hook never
  runs while plain `git diff` still produces patches.
  Host prerequisites: on Linux, a root-owned Git (`/usr/bin/git`, `/bin/git`
  or `/usr/local/bin/git`), a root-owned C compiler (`/usr/bin/cc` or
  `/usr/bin/clang`), the Linux UAPI headers (`linux-libc-dev` or
  `kernel-headers`), and an x86_64 or aarch64 host. On macOS, the first
  root-owned, preloadable Git among `/opt/homebrew/bin/git`,
  `/usr/local/bin/git` and `/usr/bin/git` is pinned; untrusted candidates
  are skipped. A missing prerequisite fails with `Unsupported Git
  confinement: ...` before the first checkout Git probe.
  Guard source files and the Windows launcher must match identities already
  loaded by the controller; changed helper bytes are refused before use.
  A fresh default checkout uses HTTPS unless the operator selects
  `--trusted-origin-protocol ssh`; that setting chooses the pinned SSH origin
  before any fetch and requires the operator's SSH identity. The pinned SSH
  client runs with `-F /dev/null`; on POSIX, agent-loop itself reads only
  `IdentityFile`, `HostName`, `IdentitiesOnly`, one `UserKnownHostsFile`, and
  `Port` (when the URL has none) from `~/.ssh/config` `Host` blocks for the
  origin host and passes them as explicit options. `User`, `Match`, `Include`,
  `ProxyCommand`, `ProxyJump`, `LocalCommand` and `KnownHostsCommand` are
  ignored, nothing in the config is executed, and `ssh -G` is never used. A
  value is used only if, after `~/` expansion and symlink resolution, it is a
  plain path or name (`A-Z a-z 0-9 . _ / + , : @ -`, no leading `-`); other
  values are skipped with a warning. The config, identity and known-hosts files
  must be regular files. Every component traversed while resolving them,
  including each intermediate symlink and its target's directories, must be
  owned by the operator or root and not group- or world-writable, and no
  selection path or traversed component may lie inside an agent checkout,
  store or run directory. An untrusted config is ignored entirely.
  `--git-ssh-identity PATH` (or `AGENT_LOOP_GIT_SSH_IDENTITY`; the option wins)
  takes precedence over config identities and offers only that key; an
  untrusted key is an error. `StrictHostKeyChecking=yes` is pinned, so the host
  key must already be known; there is no prompt. Default identity files and
  `SSH_AUTH_SOCK` remain available. Failures print a fixed class (`remote not
  found`, `host-key failure`, `network or timeout`, `authentication failure`,
  `unclassified`) and never Git's stderr; SSH authentication failures suggest
  `--git-ssh-identity`. No HTTPS fallback is attempted. On Windows the config
  is not read and the override is refused. SSH transport on Windows is
  untested (no Windows CI runner; only command construction is covered;
  tracked in #1371). Same-UID agents that race agent-loop while it runs are
  outside this boundary and need OS-level isolation (#1371).
- A Codex non-coder gets `--sandbox read-only` and `approval_policy="never"`,
  and `--output-last-message` points at the pre-created public response file,
  so failed-exit salvage reads it as usual. It has no network.
- A committing Codex coder (issue implementation, plan-first `auto` or
  implementation modes, `pr`, `managed-pr`, `task`), any Gemini or Antigravity
  selection (including the default semantic-followup backend), and
  every `--<agent>-arg` are rejected before any agent runs;
  `run_agent_result` refuses an unsupported agent as a runtime backstop.
  Antigravity stays refused because `agy` offers no per-invocation,
  CLI-enforced read-only grant (#1079). Observed live with agy 1.2.11,
  `agy --sandbox` confines only its terminal tool: shell writes to the
  workspace fail as a read-only file system, but its file-writing tool still
  writes the checkout, and a bare `git status` there runs a planted
  `core.fsmonitor`. Its allow rules (`permissions.allow`) exist only in the
  shared per-user settings file, and headless mode ends the whole turn with no
  output at the first tool it cannot prompt for. The refusal therefore names
  the trade: a sandboxed review board has only Claude and Codex reviewers. The
  live suite's Antigravity case asserts these premises, so a change in agy's
  sandbox fails it and prompts revisiting the refusal.
- At startup the response root is created one private component at a time,
  checked to be real directories owned by you that are not group- or
  world-writable, and checked not to overlap any agent checkout or the
  repository checkout agent-loop runs from, in either direction. Immediately
  before every sandboxed spawn those components, every recorded checkout's
  resolved target and device/inode (for a not-yet-created checkout, the
  location its nearest existing ancestor resolves to), and the overlap are
  re-verified, and the per-invocation `response.md` is created with
  `O_CREAT|O_EXCL|O_NOFOLLOW` (exactly 0600) inside a fresh 0700 per-turn
  directory. Before every read-only Claude spawn
  the inspector's interpreter, package files, and pinned git and gh are
  re-fingerprinted. Any mismatch reports agent-unavailable (`environment`)
  without spawning.

The opt-in live enforcement suite `tests/test_sandboxed_permissions_live.py`
runs the real Claude and Codex CLIs against these grants when
`AGENT_LOOP_LIVE_PERMISSION_TESTS=1` is set; it is skipped by default.

Providing any `--claude-arg`, `--codex-arg`, or `--gemini-arg` replaces that agent's default entirely. Claude and Gemini prompts include a tool-owned response-file path under `/tmp/coding-review-agent-loop/responses/`; when the file exists and is non-empty, the loop validates and posts that file instead of stdout so CLI diagnostics and tool narration do not leak into GitHub comments. Gemini still supports stdout marker filtering as a fallback. If you pass `--gemini-arg=--output-format --gemini-arg=json`, the loop extracts the JSON `response` field before parsing markers when no response file was written. Fallback stdout is never posted unless the required protocol marker validates.

### Missing or stale PR head refs

Pre-review sync tries `refs/pull/N/head` first. A `remote ref missing` failure
names the validated requested ref. A successful fetch whose SHA differs from the
advertised PR head is a stale pull ref and uses the same recovery policy.
For an open same-repository PR only, the loop
can recover once through the head branch after a fresh API read confirms the
repository identities, branch and expected review SHA. The fetched branch must
still equal that SHA before publication. Forks, moved branches, API uncertainty
and other transport failures stop the sync; retry with current review metadata
only after resolving the underlying issue. No credential or stderr text is
included in the diagnostic. An unrecoverable stale-ref sync exits nonzero with
`stale pull ref: refs/pull/N/head at X, PR head Y` and the recovery reason.
Even if every reviewer fails sync, that terminal error remains visible; healthy
parallel peer results are retained for resume. An earlier child-work summary
describes the execution topology and does not indicate successful review.

### Pre-merge transport smoke check

**Required before merging any change to `git_transport.py`, `secure_git.py`
or the checkout sync path** (`config._sync_base_branch`, `ensure_temp_checkout`
and the `run_worktrees` import paths). Run it with your real protocol and
credentials against the PR head:

```bash
scripts/transport_smoke.sh --repo OWNER/REPO [--trusted-origin-protocol ssh] \
    [--git-ssh-identity PATH] [--base BRANCH] [--gh-cmd GH]
```

Both `--repo OWNER/REPO` and `--repo=OWNER/REPO` are accepted; a missing or
empty `--repo` exits 2 before any venv is created.

Why it exists (#1383): the #1380 regression from PR #1364, where the trusted
SSH transport ignored the `IdentityFile` in `~/.ssh/config`, reached `main`
because the network tests wrapped `_transport_env` with a fixture that supplied
the key, CI checks out over HTTPS, and the agent-loop release driving the PR
predated the new transport. The new code therefore first ran for real after
merge. `tests/test_git_transport_network.py` now also drives the unwrapped
`_transport_env` against a local `sshd` with a config-selected, non-default key.
That test still cannot cover your real host, keys and remote.

The script builds the checkout it lives in (override with
`AGENT_LOOP_SMOKE_SOURCE`) non-editably into a temporary venv (`mktemp -d`,
removed on exit), using `AGENT_LOOP_SMOKE_PYTHON` or `python3`. It then runs
that build's `agent-loop transport-check` with your arguments. That subcommand
fetches the default branch once through the production `import_ref` path
into a fresh scratch repository in a private temporary directory, which is
removed afterwards; your checkouts are never touched. `--trusted-origin-protocol`
accepts `https` (default) and `ssh`. `--git-ssh-identity` and
`AGENT_LOOP_GIT_SSH_IDENTITY` work as in the loop commands.

Output is exactly one line, and the exit status is 0 on pass and 1 on fail:

- `transport-check: pass`
- `transport-check: fail (<class>)`, where the class is one of `configuration`,
  `remote not found`, `remote ref missing`, `host-key failure`, `network or timeout`,
  `authentication failure`, `local import` or `unclassified`.

Either line may end with ` [ssh-config-warning]` when the transport ignored a
refused `~/.ssh/config` value during this check. Run any loop command to read
the fixed warning text; the check itself prints no warnings, Git or SSH
output, usage text, tracebacks, URLs, key paths or tokens.

- `configuration` means a local preflight failed before any network access
  (repository identity, `--base`, SSH identity, scratch repository, SSH client),
  or the default-branch lookup through `gh` failed. Bad arguments also report
  `configuration` without echoing them. Without `--base`, the check makes one
  GitHub metadata request through `gh` before fetching, so pass `--base` where
  `gh` is not authenticated.
- `local import` means the fetch succeeded and only the local pack import into
  the scratch repository failed.
- An HTTPS fetch whose `gh` token retry is unavailable reports the original
  fetch class, typically `authentication failure`, not `local import`.

The script itself prints `transport-smoke: build failed` and exits 3 when the
venv or the install fails, with their diagnostics suppressed. It exits 2,
creating nothing, when `--repo` is missing.

**Optional CI job.** `.github/workflows/transport-smoke.yml` runs the same
script with `--trusted-origin-protocol ssh` and `--base` set to the
repository's default branch. It uses a read-only deploy key stored in the
`AGENT_LOOP_TRANSPORT_DEPLOY_KEY` Actions secret, selected through a fresh
`~/.ssh/config`, and GitHub's SSH host keys pinned in the workflow (no
`ssh-keyscan`). It has `contents: read` only. Without the secret (forks,
unconfigured repositories) it logs a skip and succeeds. To enable it, a
repository admin adds a read-only deploy key and the secret. If GitHub rotates
its host keys, update the pinned keys; until then the job fails closed with
`host-key failure`. The CI job covers only SSH with a deploy key. It does not
replace the local check for operators who use HTTPS with a `gh` token or their
own SSH configuration.

## Protocol

Agent responses are parsed using HTML comment markers:

```text
<!-- AGENT_PR: 123 -->
<!-- AGENT_STATE: approved -->
<!-- AGENT_STATE: blocking -->
<!-- AGENT_PLAN_STATE: approved -->
<!-- AGENT_PLAN_STATE: blocking -->
<!-- AGENT_CLARIFY -->
```

`AGENT_PR` is required after a coder creates a PR and must be a positive base-10
integer. `0`, negative, empty, and malformed identifiers are rejected before
any GitHub lookup; a final explicit invalid marker is authoritative and is not
rescued by an incidental PR URL. An issue implementation that cannot safely
continue may instead end with `AGENT_STATE: blocking` or a final
`AGENT_CLARIFY`; it stops without PR review and surfaces that state. Review/fix
responses must include a final `AGENT_STATE` marker. Plan-first coder/reviewer
responses use `AGENT_PLAN_STATE` instead. If a response quotes older markers,
the final matching marker is treated as authoritative.

Structured-response runs follow this fallback order:

1. Structured JSON payloads in agent output are authoritative when present.
2. `AGENT_LOOP_META` on orchestrator-posted comments is the canonical resume
   source for the active structured-response round. It carries the current
   ledger, reviewer dispositions, and item-number allocation.
3. Markdown parsing is a compatibility fallback for comments that do not have a
   structured payload or active-round metadata.

Mixed histories are normal during rollout. A thread may contain old raw
markdown comments, newer orchestrator-rendered comments, or both. When
`AGENT_LOOP_META` exists for the current PR head or plan subject, resume uses
that metadata-backed ledger and ignores stale visible item IDs from older heads,
superseded plans, or replayed rounds.
If the PR head advanced without a current-head coder metadata comment, resume
uses metadata-backed active `blocking` and `same-pr` items from the latest
recorded head and sends them to the coder for a structured follow-up before
reviewers run again.
So when a later run finds the PR head advanced by a commit without coder
metadata, such as a manual push, and active prior review items can be
recovered, it routes those items through a coder recovery round before the
full-board review; the coder is told the external head may or may not satisfy
each item and must check them one by one. If that round leaves the PR head
unchanged, the follow-up comment and the next reviewer context record the items
as claimed already present at that head rather than as fixes made by the turn.
A head change observed while the run is still watching checks restarts review
instead of starting a recovery round.

### Rejected coder follow-ups and legacy recovery records (#1292, #2087)

A coder turn can push and then be rejected by the post-response validators
(for example a test run against a live remote target). The rejection discards
the response but not the push.

**Degraded and synthesized coder records (#2086).** When a rejected coder
follow-up moved the head, the loop posts a coder record for the new head and
continues straight to the review round, with no second coder turn:

- **Degraded record.** The final rejected candidate is revalidated against its
  own acquisition's receipts after dropping each failing field and every claim
  that depends on it: unknown item IDs, citations or risk-matrix selectors that
  select no passing receipt of that acquisition, `tests_run` entries run outside
  the assigned checkout or against a live target, and a malformed
  `architecture_impact`. Missing or invalid `human_requirement_dispositions`
  become `blocked` dispositions with fixed orchestrator evidence, so no signed
  requirement counts as addressed and the acknowledgement obligation stays
  open; a missing direct-discussion acknowledgement is recorded as not
  acknowledged. A visible "Orchestrator degradation notes" section names every
  drop.
- **Synthesized record.** If nothing parses, or the rejection names no
  droppable field, the record is built from git: old head, new head, a bounded
  diffstat, and every carried item listed as not claimed. It carries no coder
  claims.

Dropped fields never count as claims, reviewers still review the exact head,
and a later invocation resumes from the record with a review of the current
head. A quota, human-decision or interrupt stop after a push posts a
synthesized record best-effort and then stops as before, and so does any other
failure raised after an accepted turn pushed but before its coder record was
posted. If the coder record cannot be posted the original coder error is
reported. A rejection that did not move the head posts nothing and reports the
original error, as before.

**No coder-recovery records (#2087).** The orchestrator no longer writes a
`coder-dispatch` record before a coder turn, a `coder-followup-rejected` record
after a rejection, or a `head-review-recovery` handoff before a head review.
There is no recovery round budget, no consecutive-attempt limit and no
resume refusal that an operator has to override. Nothing force-pushes, resets
the branch or writes a coder-role record on the coder's behalf.

**Legacy records migrate on resume.** PRs that earlier releases left mid-recovery
resume without operator action:

- When the latest admitted record (ignoring later scheduler and qualification
  checkpoints) is a legacy `coder-dispatch`, `coder-followup-rejected` or
  `head-review-recovery` record, resume is an ordinary review round of the
  current head with that record's active items and round: no coder turn, the
  full board, and no new record. This holds whether or not the head moved, at
  any recorded attempt, and for a structurally malformed legacy record, which
  no longer stops resume. A legacy record with no active items starts an
  ordinary first review of the head. A legacy round budget is not restored;
  `--max-rounds` and its extensions apply as for any round.
- Legacy records are admitted only when the authenticated GitHub actor
  authored them. PR comment projections carry no numeric author IDs, so the
  identities come from the REST comment history merged into the projection and
  are fetched only when admission is needed (a legacy recovery record or
  evidence authority exists, or the head has no records of its own). An
  incomplete or empty REST read, or an unresolvable actor, stops with a clear
  error before any agent call. A legacy record written by another account is
  never a ledger source: resume uses the admitted history as if it were absent.
- A legacy `head-review-recovery` record followed by reviewer publications on
  its head stays a boundary: records published before it are not replayed into
  the round, and earlier qualification checkpoints on the head stay superseded.
- A PR stranded on a pre-handoff qualification-checkpoint summary (the
  #1370 shape), authored by the authenticated actor, resumes at the
  checkpoint's own round (never rewound) as an ordinary review of the current
  head with its active items; one with no active items gets a full fresh review.

**Unrecorded head advance with no coherent handoff.** A head that advanced
without a record still routes through the existing readers (a coder round for
a manual push after a reviewed round, the evidence-boundary and closure
readers). When none of them can reconstruct a coherent handoff, resume no
longer refuses: it runs an ordinary review round of the current head from the
latest admitted ordinary ledger (scoped records never own it), with no coder
turn. The moved-head fact is kept, so a release boundary is still not
revalidated against its old baseline. Reviewing is never approval: every
required reviewer must still approve the exact head.

**`--review-unrecorded-head` is removed.** The option was a no-op for one
release and was removed in #2162. Since #2191 argparse rejects it as an
unrecognized argument (exit 2); an unrecorded head already resumes as a review
of the current head.

Reviewer responses should use structured JSON first. A PR review starts with:

```json
{
  "schema_version": 1,
  "kind": "pr_review",
  "state": "approved",
  "summary": "short reviewer summary",
  "blocking_items": [],
  "same_pr_followups": [],
  "future_followups": ["future work after approval"],
  "prior_item_dispositions": [
    {"item_id": "item-1", "disposition": "resolved"}
  ]
}
```

A plan review uses `kind: "plan_review"`, `blocking_plan_issues`,
`same_plan_followups`, `future_followups`, and
`prior_plan_item_dispositions`. The JSON state must match the final
`AGENT_STATE` or `AGENT_PLAN_STATE` footer. Blocking reviews may list
off-scope independent work in `future_followups` and may disposition a carried
item as `future`, but must not hide current-round work there; approved reviews
must not contain active blocking, Same-PR, Same-plan, or carried-forward active
items.

### Reviewer blocking scope

Plan and PR reviewer prompts state the blocking criteria (#1389). A blocking
finding (a blocking or same-plan/same-PR entry, or a carried item kept active)
must concern one of:

1. a stated requirement or acceptance criterion of the issue, or a signed human
   requirement;
2. a regression or correctness bug in behaviour the change touches that is
   reachable today with the current code, inputs, data, and callers; the
   finding must name the concrete current trigger (the input, call path, or
   state that fails today); or
3. a security or data-loss risk introduced by the change.

Reviewers decide this scope eligibility first. Hardening, robustness, or
lifecycle edge cases beyond it (cross-process concurrency, signal or
cancellation paths, crash recovery, new permission or deploy gates the issue
did not ask for) go in `future_followups` or are omitted, unless the finding
explicitly argues which criterion it meets. A trivially small off-scope
suggestion stays optional and never becomes same-plan or same-PR work. The
exhaustiveness rule and "missing edge cases" wording are scoped to the issue.

Robustness against hypothetical future inputs, data, config, markers, or
callers ("a future edit to X could break Y", "if a second entry is added",
"values above N that do not exist today") is hardening, not a criterion-2 bug
(#2164). It goes in `future_followups` or is omitted, unless the issue or a
signed human requirement asks for that robustness, in which case the finding
cites it under criterion 1. A carried item whose only remaining concern is
such a hypothetical is dispositioned `future` (or `resolved`). A real defect
in the new code that is reachable today (wrong output, a crash, a test that
fails today) still blocks however small it is.

Plan-added criteria (#2177). A requirement that goes beyond the issue text and
any signed human requirement becomes a plan acceptance criterion only if it
guards an input, state, or caller that exists today (named in the criterion)
or a security or data-loss risk. Planners prefix such criteria and scope-item
requirements with `Plan-added:`; an unmarked criterion claims to trace to the
issue or a signed requirement. The scope-item schema is unchanged: the mark is
plain text. Plan reviewers route a beyond-issue proposal that names no current
trigger or security/data-loss risk to `future_followups` (or omit it), not to
`implementation_notes`, and may ask for a missing mark or a demotion as a
same-plan follow-up. In PR review, criterion 1 is narrowed: a requirement only
the plan added (marked `Plan-added:`, or otherwise not traceable to the issue
or a signed requirement, which covers plans approved before this rule) supports
a blocker only when the finding also names a trigger reachable today, or a
security or data-loss risk; otherwise it goes in `future_followups` or is
omitted. Issue-derived and signed human requirements block as before. A
carried item whose only support is a plan-added criterion plus a hypothetical
input is dispositioned `future` (or `resolved`). The approved-plan
reconciliation guidance's implementation-noncompliance category cross-references
this narrowing (#2180), so missing a plan-added criterion is not a separate
route to a blocker; ordinary defects reachable today still block.

### Operator-declared out of scope

An issue body or a signed human comment may include an `## Out of scope` or
`## Non-goals` section (any heading level `#`..`######`; `Out-of-scope`,
`Non goals`, a trailing colon, and a suffix such as `for this issue` are also
accepted). The section runs until the next heading of the same or higher level;
headings inside fenced code blocks are ignored, and empty sections are skipped.
Each declared section is rendered, with its source, as an
`Operator-declared out of scope (binding):` block in the planner prompt (fresh,
full and compact revision, and semantic-patch revision) and in every plan- and
PR-review prompt. Reviewers must downgrade a block that only concerns a
declared area to a future follow-up unless it is also a regression or an
introduced security/data-loss risk. A later signed human instruction overrides
the declaration. There is no deterministic out-of-scope classifier; the rule is
enforced through the reviewer prompt. Issues without such a section get
unchanged prompts.

Each plan-review finding entry is normally a string. A reviewer may instead
emit a finding object using only the keys `title`, `text`, `issue`, `finding`,
`description`, `summary`, `location`, `evidence`, `rationale`, `impact`,
`required_change`, `recommendation`, `suggested_fix`, and the reviewer-local
labels `item_id`/`id` (#957). The parser flattens such an object mechanically,
in that fixed key order, into one finding string that keeps every prose value
verbatim (labelled values such as `Evidence:` and `Required change:` keep their
label); the local labels are dropped. No re-ask is needed for this shape, so a
container-type mismatch can no longer discard a well-grounded review.
Non-string values of these keys are still rejected; unknown keys follow the
fold rule below.

A finding object may also cite the plan IDs the plan renderer shows reviewers
(#1230): `scope_item_ids`/`scope_item_id` (label `Scope items`),
`covered_scope_item_ids` (`Covered scope items`), `stage_ids`/`stage_id`
(`Stages`), `constraint_ids`/`constraint_id` (`Coupling constraints`) and
`row_ids`/`row_id` (`Matrix rows`). Each value is one non-empty string or a
non-empty array of non-empty strings. They are folded losslessly, in that order
after the text fields and before `Sub-items:`, as lines such as
`Scope items: scope-1, scope-3`. IDs are not checked against the scope ledger,
so unknown IDs never fail. A finding with only reference keys still has no text
field and is rejected. `depends_on_stage_ids` is deliberately not accepted
(it is a stage-to-stage relation; use `stage_ids`).

A finding object may also carry an optional `provenance` key (#1505) with
exactly `revision_introduced` or `pre_existing`. It is never folded into the
finding text. Any other value, or a non-string, drops only the tag (the finding
stays, untagged) with a logged parse degradation; it never rejects the review.
PR review findings do not accept it. See
[plan sweep trigger and finding provenance](#plan-sweep-trigger-and-finding-provenance).

#### Unknown finding keys (#1328)

A reviewer may copy a field name from the PR or plan under review into its
finding object, so no allow-list can anticipate every key. Both the plan-review
finding parser and the PR-review finding parser (`blocking_items`,
`same_pr_followups`, `future_followups`) therefore fold an unknown key whose
value is a non-empty string or a non-empty array of non-empty strings into the
finding text as a labelled part such as `evidence_refs: row-1, row-7`, in the
reviewer's own key order, and log one warning that names the folded keys (never
their values). No re-ask is needed. On a plan finding the folded parts follow
the text fields and reference lines and precede `Sub-items:`; on a PR finding
they are appended to `text`. Folded parts never count as a text field, so an
object with only extras is still rejected with `no text field`.

The fold is deliberately narrow:

- An unknown key with any other value (object, number, boolean, null, empty
  string, empty array, or an array with a non-string or empty entry) is
  rejected with the parser's existing unknown-key error.
- Keys that carry protocol meaning are reserved and rejected as a collision
  (`collides with a protocol or disposition field`): review envelope keys
  (`schema_version`, `kind`, `state`, the finding and disposition list names,
  `architecture_impact`, `exact_head_evidence_requests`), disposition keys
  (`disposition`, `note`, `sub_item_dispositions`, `requirement_id`,
  `requirement_label`), the scheduler field `fix_scope`, alias spellings such
  as `requested_change` (when `required_change` is also present), and
  `depends_on_stage_ids`. `summary` is not reserved: it is a plan-finding text
  field. A parser's own documented keys keep their typed handling, so PR
  `fix_scope` is still validated as a path list.
- Identifier labels: plan findings still accept and drop `item_id`/`id`
  (#957); PR findings reject both as collisions.
- `evidence_row_ids` stays the typed, strictly validated #1324 tag on PR
  `blocking_items` and is still rejected on the other PR lists; it is never
  folded on PR reviews. On plan findings it is an ordinary unknown key and
  folds.
- Bounds: at most 16 folded keys per finding, keys of at most 64 characters,
  at most 32 array entries, and at most 2000 characters per string or entry.
  Exceeding any bound rejects the finding; nothing is truncated.

The former repair-side handling of folded extras tracked in #1337 no longer
applies: no repair model rewrites a review any more (#2066), so a folded extra
is kept or rejected only by the rules above.

When a structured response is recognized but fails schema validation, the
terminal error leads with the validation reason and reports `Failure category:
schema-validation`: the rejection is deterministic for that output, but model
output varies between runs, so re-running the same command may succeed.

Reviews are exhaustive. The full and compact PR review prompts and the full and
compact plan review prompts share one static rule: report every defect that can
be independently substantiated on the reviewed head or plan, not only the
first; substantiating one blocking defect does not end the review; and when a
defect is found in a function, code path, or plan step, re-read that whole
function or path and enumerate every other independently evidenced defect
there as separate entries in the same response. Each entry still needs its own
evidence, and speculation or padding with items the reviewer cannot evidence
is forbidden. When a defect genuinely prevents the reviewer from evaluating
the code or plan content behind it, the reviewer says so in that entry's text
and in `summary`, naming what could not be evaluated, so the coder knows
another round is expected; masking must not be claimed merely to stop early.
The rule changes no response schema: masking is conveyed through the existing
finding text and `summary`. Coder, discuss, and decomposition prompts
do not carry it. Its effect on rounds per run is measured with the
[review contract comparison](#review-contract-comparison).

Published prior-item dispositions put the current status immediately after the
item ID, before evidence and the original finding:

```text
- [item-3] RESOLVED
  - Original finding: Blocking issue from Anthropic Claude, round 1: Add coverage.
- [item-16] SAME-PR: The error diagnostic still needs correction.
  - Original finding: Same-PR follow-up from Anthropic Claude, round 2: Preserve diagnostics.
```

`BLOCKING`, `SAME-PR`, and `SAME-PLAN` remain active dispositions; `RESOLVED`
and `FUTURE FOLLOW-UP` have their existing meanings. These are the publishing
reviewer's dispositions, not a substitute for the aggregate reviewer gate.
The original finding retains its historical severity and attribution; it does
not override the status at the start of the bullet.
There is deliberately no colon immediately after the bracketed ID: Markdown
can interpret `[item-3]: RESOLVED` as a hidden link-reference definition.

Coder follow-up and plan-revision rounds are structured too. A PR follow-up
response must classify every carried reviewer item exactly once:

```json
{
  "schema_version": 1,
  "kind": "coder_followup",
  "state": "blocking",
  "summary": "Implemented the requested fix.",
  "addressed_items": ["item-1"],
  "remaining_items": [],
  "addressed_item_notes": {"item-1": "Updated the parser and added regression coverage."},
  "remaining_item_notes": {},
  "human_requirement_dispositions": [],
  "human_requirements": {
    "addressed_ids": [],
    "checked_discussion_directly": false
  },
  "tests_run": ["python -m pytest tests/test_agent_loop.py -k followup"]
}
```

`human_requirement_dispositions` is an auditable ledger: include exactly one
entry for each surfaced signed requirement, with disposition `addressed`,
`blocked`, or `not-applicable` and non-blank evidence. It must be empty when
no signed requirements were surfaced. In structured coder follow-ups,
`human_requirements.addressed_ids` contains exactly requirements whose
disposition is `addressed`; omit `blocked` and `not-applicable` requirements.
A blocked disposition requires `state: "blocking"`, while not-applicable may
appear in an approved response. Legacy markdown acknowledgements still list
every surfaced requirement.

In the PR loop, signed requirements that reviewers classified as evidence-only
or human-only are reviewer-owned exact-head evidence, not coder work. The coder
prompt lists them read-only. They never belong in either coder ledger, and
naming one fails validation with an out-of-scope message. Reviewers accept them
only through their own exact-head evidence path.

A plan revision uses:

```json
{
  "schema_version": 1,
  "kind": "plan_revision",
  "state": "blocking",
  "summary": "Updated the plan for the reviewer feedback.",
  "prior_plan_item_dispositions": [
    {"item_id": "item-3", "disposition": "resolved", "note": "Covered in step 2."}
  ],
  "plan_steps": ["Update the parser.", "Add focused tests."]
}
```

Structured payloads must be the first content in the response, not fenced in
markdown, and may not have prose between the JSON and the required footer. The
only trailing content after the footer is the standalone agent signature. Plan
revisions are rendered into canonical markdown for stored plan state, reviewer
prompts, subject hashing, and resume; public comments render human-readable
sections and omit raw JSON.

Coder PR follow-ups use a deliberately narrower item namespace. Only the
human-requirements acknowledgement record and the merge-conflict record have
dedicated non-classifiable prompt paths. Ordinary reviewer findings and every
other repair-required machine obligation — including managed exact-head CI,
ordinary GitHub checks, migration validation, and conservative unknown
obligations — remain visible in `addressed_items`, `remaining_items`, or
`disputed_items`. The acknowledgement record is shown separately with its
stored validation diagnostic, and its internal ID must never be placed in
those reviewer-item fields. Merge conflicts retain their dedicated conflict
resolution prompt. Coder classifications are evidence of intent only: they
cannot clear a CI or other source-authoritative machine gate before that
authority revalidates the repaired head.

In PR review, human-only signed requirements are routed to linked deferred
evidence, while signed answers classified as evidence-only have no separate
coder acknowledgement obligation. Mixed answers retain the original source ID
for their explicit remaining code instructions. This projection preserves the
full signed source for reviewer context and final live-input validation. See
[the exact-head evidence freeze](#exact-head-human-evidence-freeze).

Signed human reviewer comments are requirements when the comment body ends with
a standalone `-- Human Reviewer` signature. Issue comments become signed
planning or implementation requirements; PR comments become signed PR-review
requirements. They override AI reviewer preferences unless they are unsafe,
impossible, or superseded by a later signed human instruction. Unsigned
comments, issue acceptance criteria, reviewer item IDs, reviewer comments, and
labels are never signed requirements, so a plain comment is silently not read
as one by design.

The signature must be the comment's last non-blank line. A comment with text
after the signature, a second `-- ` signature line, an HTML comment (`<!--`),
or a reserved protocol marker is not a signed requirement, and neither is a
reviewer-board amendment, child-disposition override or child-plan supersession
shaped that way. The run logs one warning naming the comment URL and the reason,
so an edited comment that stopped counting is visible; post a corrected comment
to restore it (#2028).

**Adding instructions to an approved PR.** Signed PR comments are not limited to answering a **Human decision required**
(exit status `4`) boundary. They are also the operator path for adding
instructions to a PR that every reviewer has already approved at its head.
Without one, `agent-loop pr <number>` on that head finds no coder blocker,
prints `PR #<number> approved by ...`, and exits without invoking an agent;
`--pr-review-force-full` does not change that, because it selects reviewers and
creates no coder obligation. To reopen the PR:

1. Post a PR comment with the instructions, ending with a line containing
   exactly `-- Human Reviewer`.
2. Rerun `agent-loop pr <number>`.

The new requirement ID is absent from every carried or resumed approval's
recorded requirement coverage, so those approvals no longer count and each
reviewer is re-invoked at the same head. A reviewer that finds the requirement
unmet blocks, which dispatches the coder in the same PR; the coder must
disposition the requirement and reviewers must mark it resolved before the loop
approves again. The approval message and `agent-loop pr --help` name this path.

Only a human may sign. An agent must never add the signature on its own
initiative; when an operator instructs an agent to relay their decision, the
comment must disclose the relay.


Reviewer-board amendments use a stricter author policy than ordinary signed
requirements: only the authenticated invocation account and configured human
LOGIN:ID pairs are eligible. With no trusted humans configured, only the
invocation account can amend a board. To replay amendments posted by a separate
human account, configure that account with `--human-reviewer-trusted-actor`;
unconfigured historical amendments are ignored and logged. Human admission
never authorizes round metadata or sidecars sharing that comment.

**Who may sign: trusted human reviewer identities.** By default nothing
verifies who wrote a signed comment. The signature is an honour-system
convention, and anyone with write access to the repository (including the
agent accounts, which often run with dangerous permissions) can create an
approval-critical requirement. Coder and reviewer prompts say so: every
requirement is shown with `Author verification: unverified`, and the authority
wording says the author was not verified. Every surfaced requirement must still
be dispositioned, and the reviewer approval gate is unchanged.

To make the signature an attestation that agent-loop checks, configure the
identities whose signed comments count:

```bash
agent-loop pr 99 \
  --human-reviewer-trusted-actor maintainer:1234567 \
  --human-reviewer-trusted-actor relay-bot:7654321
```

Each value is `LOGIN:ID`: a GitHub login and that account's immutable numeric
user ID (`gh api users/LOGIN --jq .id`). The option is repeatable and is
accepted by `issue`, `pr`, and `managed-pr`. Startup fails on a malformed entry:
a missing colon, a blank login, a non-positive or non-numeric ID, or one ID
listed with two different logins. Recovery and CI-rerun commands that
agent-loop prints repeat every entry.

With a trust set configured, agent-loop reads each signed candidate's live REST
record: issue and PR conversation comments from `issues/{n}/comments`, the
issue body from `issues/{n}`, and PR reviews from `pulls/{n}/reviews`. It joins
each candidate to its REST record only by exact locator: the comment or issue
URL, or the review node ID, since `gh`'s review projection has no URL. It never
joins by timestamp or body. A candidate is admitted as `verified`, with its
numeric author ID recorded as provenance, only when the REST login matches an
entry (case-insensitively; an app's `slug` and `slug[bot]` spellings are one
identity) and the numeric user ID equals that entry's ID. Every other candidate
is excluded, and a diagnostic is logged naming the source, URL, observed
login/ID, and reason:

- no verifiable record locator;
- the locator is absent from the complete REST read;
- the REST record has no numeric author ID;
- the login matches an entry but the ID differs (a renamed or reused login);
- the ID matches an entry but the login differs;
- the author is not in the trusted set.

Excluded comments are not approval-critical. They never reach the requirement
sections, surfaced IDs, disposition validation, or requirement gates, and they
remain visible only as ordinary untrusted discussion. No GitHub comment is
posted about an exclusion. The following fail closed with an error instead of
admitting or silently dropping a requirement: a failed or incomplete REST read,
two REST records that share one locator, or a REST record whose current body,
signature, or author differs from the loaded context. In the last case the
record changed during verification, so rerun the command. Requirement IDs do
not depend on verification, so configuring or changing the trust set never
renames a requirement. It can change which requirements are surfaced; a
requirement excluded on resume is simply no longer required.

This verification covers signed human requirements only. Reviewer-board
amendments, child-disposition overrides, and child-plan supersessions still use
the textual signature check alone and remain honour-system.

When signed requirements are present, legacy coder markdown acknowledgement
responses must include:

```md
<!-- HUMAN_REQUIREMENTS_ADDRESSED -->

### Human requirements
- Requirement hr-<digest>: explain how it was addressed or why it cannot be satisfied safely.
```

Structured coder follow-ups acknowledge requirements only in
`human_requirement_dispositions` and
`human_requirements.addressed_ids` / `checked_discussion_directly`; they do
not include the legacy marker or a Markdown section, and no prose may appear
between their JSON object and footer. If the prompt says detailed requirements
were omitted to stay bounded, the coder must check the GitHub discussion
directly and acknowledge that fact in those JSON fields instead of listing
requirement IDs. Initial and revised planning responses retain their distinct
post-JSON marker-and-section placement rule. Stable IDs are content-derived and
survive insertion or reordering; edited instructions receive new IDs, and
legacy positional replies require a fresh acknowledgement instead of being
mapped onto the current set. The orchestrator creates or retains a synthetic
`item-human-requirements-acknowledgement` obligation only for a dedicated
acknowledgement/disposition failure, not for a generic schema, footer, or
layout failure. Reviewers must include
`<!-- HUMAN_REQUIREMENTS_RESOLVED -->` in an approved review before the loop
treats signed requirements as resolved. A PR or plan reviewer that approves
without the marker while in-scope signed requirements were surfaced to it is
asked once more in the same turn, before its review is published: it must either
verify each in-scope requirement and include the marker, or return blocking. The
log says `Codex approved without HUMAN_REQUIREMENTS_RESOLVED; asking it once more
before its review is published`. The tool never adds the marker itself. If the
second answer still lacks it, or the second call fails, the synthetic item is
carried into the next round even if the visible review says approved, and that
round's log names the reviewer, for example `Round 5: Antigravity must be asked
again; approved round 4 without HUMAN_REQUIREMENTS_RESOLVED`. A
qualification-checkpoint fallback caused by the missing approval names it too.
Under `--pr-human-evidence freeze`, human-only, evidence-only and superseded
requirements never trigger the question.

The loop validates required markers before posting agent output to GitHub. If
an agent exits unsuccessfully or returns only diagnostics, it first checks the
uniquely assigned public response file for that invocation. A non-empty
artifact that passes the normal schema and role validation is accepted and
posted even after a timeout or nonzero exit. Stdout remains diagnostics only
and is never salvaged as a public response. Empty, stale, malformed, and
wrong-role artifacts continue through the normal retry/failure path; accepted
failed exits record their outcome and return code in resume metadata.

Coder prompts explicitly forbid launching any work in the background and
ending the turn early: tests, builds, commits, pushes, PR creation, other shell
commands, and subagents or Agent/Task tool calls must all run in the foreground
and finish before the coder responds. Parallel subagents are allowed only when
the turn waits for every one of them before writing its terminal response.
Claude coder turns also run with `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`
(reviewers and other read-only roles are unchanged). If a Claude
implementation turn still ends this way — no valid `AGENT_PR`/`AGENT_STATE`/
`AGENT_CLARIFY` marker, and text like "I'll wait for the background test run
to finish", "you'll be notified when it's done" or "Waiting for group A." —
the loop performs one
bounded `claude --resume <session>` completion-recovery pass instead of
failing immediately. The resume turn is told to inspect the existing checkout,
finish only foreground work, and either complete the PR or end with a real
terminal marker. Its result is validated exactly like a normal implementation
response: a valid PR, a no-PR `AGENT_STATE: blocking`, or `AGENT_CLARIFY` is
accepted and posted like any other outcome. If the resume turn instead
declares `AGENT_UNAVAILABLE` itself, or if the resume command fails or still
does not produce a valid terminal response, the loop first applies the same
per-invocation response-file rule. A valid artifact is accepted with the
failed-exit diagnostic preserved in resume metadata; otherwise the loop renders
(or reuses the agent's own verbatim) protocol-valid `AGENT_UNAVAILABLE` text,
persists it to that attempt's own response file, and posts it to the GitHub
issue before failing locally with `AgentLoopError` and the usual salvage
artifacts — there is never more than one resume attempt, regardless of what
the agent's own response says about retrying. A genuine, non-recovery no-PR
`AGENT_STATE: blocking` or `AGENT_CLARIFY` result is likewise posted to the
issue, matching how a successful PR-creating implementation is already posted.

For structured plan reviews, plan revisions, PR reviews, and coder follow-ups,
a present but malformed structured response is re-asked to the same agent under
the same-agent re-ask rule described under [Logs](#logs); no second model
reformats it (#2066). If the re-asks still fail, the original validation
failure remains local and nothing is posted to GitHub.

A reviewer response that, after its re-asks, still carries no review substance
is a reviewer availability failure, never a verdict (#2029). A `plan_review` or
`pr_review` response carries substance only when a JSON object is mechanically
recoverable from it and that object either declares the expected reviewer kind
with more than envelope keys or, when it carries no `kind` at all, carries a
field unique to that review schema (`blocking_plan_issues`,
`same_plan_followups`, or `prior_plan_item_dispositions` for a plan review;
`blocking_items`, `same_pr_followups`, or `prior_item_dispositions` for a PR
review). A `kind` that is present but is not exactly the expected reviewer kind
carries no substance. Fields shared with other schemas (`summary`, `state`,
`schema_version`, `future_followups`, `human_requirement_dispositions`,
`architecture_impact`) are never substance, so narration, tool-use
diagnostics, a bare protocol state footer and a kindless object carrying only a
generic state and summary all qualify. Such a turn is classified
`agent-unavailable` with the ordinary retry and Antigravity format fallback: no
reviewer comment is posted and no carried ledger item is numbered for that
reviewer. An empty reviewer response keeps its existing `empty-response` path.
A reviewer output whose own diagnostics already name a definitive provider
condition (an auth, billing, or credit failure, an unsupported model or effort,
an exhausted resource, or an indeterminate containment result) keeps that
classification and its operator suggestion.

Earlier releases instead sent a malformed response to a separate repair model
and checked its output with a content-preservation guard and a reviewer
grounding check. Those passes no longer run; historical failure categories such
as `repair-provider-failure` still parse on resume. No re-ask can certify that
an agent's underlying code or test claims are true.

Known transient agent/model failures are retried before local failure. A
structurally recognized response rejected by schema, item-classification,
acknowledgement, footer, or content validation is classified from that trusted
validation context, not from vocabulary inside the response's prose. Thus a
rejected response that happens to mention authentication, credit, billing, or a
dirty tree remains a deterministic protocol failure without credential or
billing advice. A failed same-agent re-ask remains secondary to that
originating validation category; genuine provider and command diagnostics keep
their normal classifications. The
default is two retries with bounded backoff; tune this with
`--agent-max-retries` and `--agent-retry-backoff-seconds`. Retry matching is
narrow and intended for stream/tool-call failures, empty responses, network
timeouts/resets, and provider 5xx errors. Auth, credit, quota, dirty workdir,
and normal missing-marker responses are not retried.

Claude and Codex have a separate, evidence-gated post-spawn executable
replacement path. The runner samples the resolved command entry, symlink target,
and executable identity for the successful spawn attempt and again after exit.
A replay is considered only when direct identity-change or disappearance evidence
falls within the invocation window. Codex has no elapsed-time cap, but it may be
replayed only when its failed `--json` stream parsed as empty or as exactly one
setup-only `thread.started` dictionary. Any other dictionary event—including
item, tool, command, error, or `turn.completed` activity—means work may have
started and prevents a fresh replay. A public response file or last-message
artifact suppresses replacement classification even when metadata changes after
completion; a malformed present artifact remains on ordinary validation.

The Codex stability wait is independent and bounded to six seconds. Once stable,
the loop performs at most one fresh `codex exec` replay with the full configured
timeout (or no timeout when unconfigured), without consuming ordinary retry
budget. Ordinary Codex invocation and discuss-round log names are unchanged; only
the dedicated replay uses `executable-replacement-attempt2`. An unstable or
exhausted path retains a specific Codex executable-replacement diagnostic. Bare
commands compare PATH entry, symlink, and target identities; an absolute override
requires direct evidence that its exact entry or target changed or disappeared.
Claude's existing 30-second eligibility cap, updater diagnostics, deadline-
bounded stability wait, remaining-time replay, and `self-update-attempt2` suffix
remain unchanged, with one additional read-only workdir gate. Immediately before
each Claude invocation the backend runs exactly `git rev-parse HEAD` and `git
status --porcelain` in the assigned checkout. A zero exit with nonblank stripped
HEAD is available; a zero exit with blank HEAD is unavailable. Status is available
on zero exit even when stdout is empty, because empty porcelain output is the
valid clean-worktree state. Non-empty porcelain output is preserved exactly, so
unchanged dirty snapshots are replayable just like unchanged clean snapshots.

The after snapshot is lazy and is taken only after the existing failure, elapsed,
artifact, session, and parseable-JSON progress exclusions leave positive updater
or managed-command identity evidence. Claude replay is accepted only when both
snapshots are available and identical. Changed HEAD, changed status, and before
or after probe unavailability fail closed for replay. Claude tolerates an
`AgentLoopError` or `OSError` from these probes by recording structured
unavailability; the separate PR HEAD-advance guard uses strict exception
behavior, while ordinary nonzero or blank HEAD results still map to an
unavailable observation.

Replay refusal details are attempt-specific diagnostics only. They are recorded
with the failed call's log path, do not set accepted executable-replacement
evidence, do not trigger stability waiting or the dedicated replay, and do not
change provider-derived retry eligibility, reviewer availability, or failure
category. Terminal annotations are added once, with accepted replacement context
before the latest refusal context and the underlying failure last. This remains
a read-only guard: local HEAD and porcelain status cannot observe byte-identical
external effects such as pushes, pull-request creation, or comments, so it
reduces replay risk without eliminating it.

Codex remains unchanged because its JSONL stream already supplies setup-versus-
progress evidence and retains its separate fresh-timeout replacement replay. If
a genuine long quota reset occurs after replacement context was recorded, quota
remains primary and exit code 3 is preserved with the earlier replacement detail
appended.

Unsupported model/provider-auth compatibility errors are reported separately
with failure category `unsupported_model`. These diagnostics name the agent and
requested model when available and suggest choosing a compatible model or
provider/auth mode instead of treating the failure as a deterministic protocol
or code issue.

When `--approved-followups` is set to `summarize`, `issue`, or a `fix-and-*`
mode, approved and blocking reviewer responses may also include optional
future-work items under a dedicated heading:

```md
### Future follow-ups
- Add a follow-up test.
```

Reviewers should use this section only for substantial work that is better
handled in a separate issue or PR. The legacy heading
`### Non-blocking follow-ups` is still accepted as future work for
compatibility.

When `--approved-followups` is set to a `fix-and-*` mode, approved reviewers
can request small, localized, low-risk cleanup that should land in the current
PR by returning a blocking review and putting those items under:

```md
### Same-PR follow-ups
- Rename a helper before merge.
```

Same-PR follow-ups are sent back to the coder in the existing PR and require a
new review round before approval can finalize. They should stay narrowly scoped
to files already touched by the PR or directly adjacent code; larger redesigns
and independent work belong under Future follow-ups. Approved reviews may not
include Same-PR follow-ups, blocking items, or carried-forward items that remain
`blocking` or `same-pr`. Approved future follow-ups remain in the
round-to-round ledger so later reviewers can explicitly confirm they are still
future work, resolved, or should be promoted back to same-PR or blocking
status. The final summary or issue creation uses the remaining future items
from that ledger. Future follow-ups from a blocking review (#1389) are recorded
and published at approval exactly like approved-review ones and are never sent
to the coder. In compact PR context, a carried item downgraded to `future` on a
blocking round leaves the ledger; the loop holds it in a publication-only
pending set, rebuilt on resume by replaying the posted round records, so it is
still published once at the final approval unless a later review resolves or
re-promotes it. Without a `fix-and-*` mode, reviewers should mark same-PR
cleanup blocking instead.

By default, `--approved-followups=ignore` asks reviewers not to include these
sections in any review state and to omit off-scope hardening rather than block
on it. Reviewers should mark the review blocking instead when cleanup should
be fixed before merge.

`--approved-followups` accepts:

- `ignore`: ignore approved follow-up sections. This is the default.
- `summarize`: post future follow-ups as a grouped PR comment.
- `issue`: create GitHub issues for up to three future follow-ups, then comment with the created issue links.
- `fix-and-summarize`: send same-PR follow-ups to the coder for another review round, then summarize future follow-ups after final approval.
- `fix-and-issue`: send same-PR follow-ups to the coder for another review round, then create issues for future follow-ups after final approval and comment with the created issue links.

In `issue` and `fix-and-issue` modes the orchestrator decides filing per note
(#2208). A future follow-up is filed only when the reviewer who raised it gave
both filing claims on its structured entry:

```json
{
  "text": "Bound the retry loop in the uploader.",
  "trigger": "An upload that returns HTTP 503 on every attempt.",
  "impact": "The run retries forever and never posts its summary."
}
```

`trigger` is an input or sequence that reaches the case in the current code,
and `impact` is what goes wrong. A claim counts when it is a non-empty string
of at most 2000 characters. A note missing either claim, a legacy prose note,
and a carried item downgraded to `future` through a prior-item disposition are
not filed. They never reach the semantic matcher, the tracker search or issue
creation, and the PR or plan-approval summary lists them under
`Not filed (summary only)` with the reason (`no reachable trigger`,
`no impact`, or `no reachable trigger or impact`), so an operator can file any
of them by hand. The summary is posted even when no note was fileable. A
current-round note that repeats a carried `future` item is still folded into
that carried item, so it is summarized rather than filed even when it carries
both claims. Claim values that the finding parser would reject (for example an
empty string or a number) are dropped with a parse degradation instead of
rejecting the review. The claims are recorded on the ledger item and survive
resume; records written before #2208 decode as not fileable. `summarize`,
`fix-and-summarize` and `ignore` are unchanged: claim keys stay folded into the
note text as before.

Issue-filing modes use a conservative two-stage reconciliation. Deterministic
normalization, headings, identifiers, paths, and topic overlap run first. The
publisher then searches open follow-up trackers in the configured repository
with at most five focused queries, twenty results per query, and fifty unique
candidates per publication. Parent issue, approved-plan hash, PR, and related
links are preferred before a bounded repository-wide topic query. Search
results are repository/identity checked and the selected tracker is
revalidated as open immediately before reuse; closed or cross-repository
results never suppress a new issue. Search indexing is eventually consistent,
and there is no atomic repository-wide lock, so a create-then-interruption
window is recovered by bounded rediscovery on a later invocation.

For ambiguous in-batch groups and narrowed existing trackers, an optional cheap
semantic classifier receives only bounded excerpts and must return strict JSON
with `duplicate_of`, `confidence`, and a non-empty `reason`. Only `high`
confidence equivalence of the actual deliverable suppresses or merges work.
Medium/low confidence files normally with a sanitized possible-duplicate note;
provider failures, invalid output, timeouts, and local budget exhaustion fall
back to deterministic behavior. A quota-reset exhaustion is different: it is
propagated so the orchestration run can stop without filing or publishing a
success audit record. Configure the classifier with
`--semantic-followup-backend`, `--semantic-followup-model`,
`--semantic-followup-timeout-seconds`, `--semantic-followup-max-calls`,
`--semantic-followup-max-candidates`, and
`--semantic-followup-prompt-char-limit`; use
`--no-semantic-followup-dedupe` for deterministic-only operation.

The default classifier backend is `antigravity`. It uses
`--semantic-followup-model` when set, otherwise the first
`--antigravity-models` entry, a cheap Flash model. `gemini`, `claude` and
`codex` remain selectable. When `--semantic-followup-timeout-seconds` is not
given, the per-call timeout is 120 seconds for `antigravity` (agy startup alone
can approach the generic bound) and 30 seconds for the other backends; an
explicit value always wins, whichever backend is selected.

The Antigravity classification turn (`semantic-dedupe` role) runs in an
isolated empty temporary directory. It gets a minimal
no-tools `GEMINI.md`, the strict empty-allowlist settings injection for the
turn, a GEMINI lock beside the temporary directory, and no checkout snapshot.
Its prompt carries no response-file, protocol-marker or footer contract: agy
prints the output marker and then the bare JSON object, and only stdout after
that marker is the answer. A response file is never read for this role. One
surrounding `` ```json `` fence and surrounding whitespace are stripped before
strict JSON validation.

Before any publication write, the matcher checks that the selected backend's
CLI (`--claude-cmd`, `--codex-cmd`, `--gemini-cmd` or `--antigravity-cmd`)
resolves on `PATH`. When it does not, semantic matching is skipped for that
publication with exactly one log line:

```text
Approved follow-up semantic dedupe skipped: antigravity CLI 'agy' is not configured (not found on PATH; pass --antigravity-cmd, choose --semantic-followup-backend, or use --no-semantic-followup-dedupe); using deterministic matching
```

No provider is invoked, no semantic budget is consumed, deterministic matching
continues, and the run does not fail. The helper backend is deliberately not
part of the required agent-command preflight.

Publication summaries distinguish created issues, reused trackers, uncertain
matches, and cap-skipped work. The three-new-issue cap is applied after all
groups have been checked for reuse, so reusing an existing tracker does not
consume a creation slot. Candidate titles, excerpts, retained reviewer/planning
context, and model reasons are sanitized before entering a GitHub body or
comment, while the expected publish-once audit record remains the only
authorized protocol record in those bodies.

For plan-first runs that continue into implementation, issue-filing modes apply
twice at different lifecycle points: planning-stage future follow-ups are filed
before implementation begins, while PR-stage approved-review future follow-ups
are filed only after final PR approval.

Bullets and prose paragraphs inside the `Same-PR follow-ups`, `Future follow-ups`,
and legacy `Non-blocking follow-ups` sections are parsed; each section ends at
the next heading, HTML marker, or agent signature. The same parsing is used
when creating follow-up issues. The issue cap keeps one approved review from
creating a large batch of low-value issues.

The remaining legacy compatibility surface is intentionally narrow:

- Markdown plan/review parsing stays enabled for agents that do not emit
  structured JSON.
- The legacy heading `### Non-blocking follow-ups` is still treated as future
  work.
- Marker-only markdown paths are still parsed where supported, but structured
  JSON is the documented format for new reviewer, coder follow-up, and plan
  revision responses.
- Resume reconstruction should rely on `AGENT_LOOP_META` instead of reparsing
  old prose whenever metadata exists for the active round.

### Tool-owned protocol records

Beyond the round transport, agent-loop publishes protocol records whose payload
lives in a hidden marker. Each of these comments now opens with one bounded,
deterministic visible line naming the record and its role, for example:

```text
Agent-loop managed-CI authorization record (machine-readable). Binds issue #868
to pull request #877 at head e75771c. Not an agent response; keep this comment.
```

The labelled record types are:

- the managed-CI issue authorization record, with distinct wording for the
  creation, fresh re-authorization, and head-continuity kinds;
- the managed-CI exact-head intent record, which also names its lifecycle
  state;
- the managed-CI unprotected-override audit and the resume-provenance audit;
- the managed-CI qualified-head record;
- the plan-validation diagnostic record.

The issue-to-PR handoff and the PR expected-closing contract already render
their own visible prose and are unchanged. All of these records are
machine-readable and must be kept: deleting one can cost resume continuity,
recovery context, or an audit trail. The label sits outside the marker span, so
the marker grammar, payload, trust boundary, parsing, and recovery are
unchanged, and older marker-only copies (which GitHub renders as "No
description provided.") remain valid and still parse. Because each label is a
pure function of the already-authenticated record, a retry produces a
byte-identical body; every one of these writes is then verified by comparing
the server's stored body and the producing identity against what was posted.

### Carried item identity

Every unresolved item has an immutable canonical claim (`text`) and accumulated
reviewer/coder evidence (`notes`). Review prompts show these separately as
**Original claim** and **Updates/evidence**. Legacy records that appended
`Update from ...` lines to the claim are split only when displayed; the stored
record and resume signatures remain unchanged.

When reviewing a carried item, reviewers must evaluate its original predicate.
More specific evidence for the same defect may keep the same ID. If the old
predicate is accepted but a materially different defect is found, resolve the
old item and add the different concern as a new `blocking_items` or
`same_pr_followups` entry (or `blocking_plan_issues` / `same_plan_followups`
for a plan review) in the same response. Those arrays contain new findings
only; an active carried claim appears only as a `blocking`, `same-pr`, or
`same-plan` disposition plus its note. Each explicit new finding receives a
fresh stable ID.

New PR review responses must supply a non-empty, actionable `note` for every
carried `blocking` or `same-pr` disposition. Explain what remains wrong on the
reviewed head, the relevant evidence, and the change or test needed. Missing
notes and bare status restatements are rejected; this structural check cannot
guarantee the quality of the explanation. Resolved dispositions may omit notes.
Older saved reviews still parse and resume; a missing active-item explanation
is explicitly labeled in the ledger rather than invented.

The CLI coder follow-up also includes the latest available reviewer summaries
as separate, attributed review-level context, including on resumed rounds and
when compact PR review prompts are used. Summaries do not receive item IDs,
replace original claims, or become another reviewer's item-specific evidence.
A re-ask resends the reviewer's own response: it may not invent missing
rationale or discard the original summary.

In the other direction, CLI reviewers receive the latest structured coder
summary, reported tests (including caveats), addressed/remaining item notes,
and dispute evidence as a separate block. It is labeled with the saved coder,
review round, and PR head, and is included in full and compact prompts for
serial, parallel, and resumed rounds. Compact prompts put this changing block
in the volatile tail. Old-head explanations are omitted with an explicit
notice; missing legacy structured details are not invented. These are coder
claims to verify, not resolutions or proof that tests passed. The original
item ledger and reviewer disposition requirements remain unchanged.

Reconciliation remains conservative for a genuine same-claim disagreement: a
valid active disposition still outweighs another reviewer's `resolved` vote.
An active carried disposition is actionable even without a new-finding array,
so it is neither classified as an incomplete review nor converted from summary
prose into a duplicate new item. Summary fallback remains available only when
there is no explicit new finding and no active carried disposition.

Fresh findings do not inherit coder-dispute lineage because semantic
equivalence cannot be inferred safely. If a disputed claim is improperly
re-filed as a fresh item, the coder gets one additional dispute on that new ID
before the existing continued-blocking escalation applies.

## Transient GitHub failures

`src/coding_review_agent_loop/github_retry.py` holds one shared, bounded
policy for transient `gh` failures (#510, stage 1 of #1257). Agent-subprocess
retries in `transient.py` are unchanged, and arbitrary shell commands are never
retried.

- **Classification.** A failure is transient only for HTTP 500/502/503/504
  (including `non-200 OK status code: 50x`, `Bad Gateway`, `Service
  Unavailable`, `Gateway Timeout`), the GraphQL "couldn't respond to your
  request in time" error, and transport failures (connection reset/refused,
  `i/o timeout`, `TLS handshake timeout`, `unexpected EOF`). Any 4xx marker,
  validation, `Resource not accessible`, authentication, billing, or rate-limit
  text forces "permanent" even when a transient phrase also appears. HTTP 429
  and secondary rate limits are deliberately not retried.
- **Budget.** Three total attempts with exponential backoff (about 2s then 5s,
  base delays `2, 5, 15`) and 25% jitter. The sleep is injectable so tests never
  wait.
- **Read-only retry.** `run_gh_read` retries only commands the caller asserts
  are read-only (issue/PR views, lists, check polling, `gh api` GETs and
  `--paginate` reads). No write is routed through it; a test guards this. A
  permanent failure is attempted once and keeps the original `Command failed with
  exit` message.
- **Diagnostics.** Exhaustion with `check=True` raises
  `GitHubTransientExhaustedError` (an `AgentLoopError`) carrying the final
  stderr and one line per attempt. `check=False` callers receive a
  `RetriedCommandResult` (a `CommandResult` subclass with `attempts` and
  `exhausted`), and the public read paths that raise on a failed read include the
  same history in their message.
- **Dry run** bypasses the policy entirely.
- **Writes.** No other write is replayed blindly either. Comment writes,
  issue creation, labels, ready transitions and merge each reconcile live state
  first; see the sections below and the per-operation table at the end of this
  chapter.

### Comment writes: reconciliation before every replay

A comment create that fails transiently may still have reached GitHub, so it is
never replayed blindly (#1258, stage 2 of #510). Every comment writer shares one
path: ordinary and trusted `gh pr|issue comment`, the verified trusted PR and
issue protocol records, the expected-closing contract record, round sidecars and
anchors, and the managed-CI audit comments.

- **Baseline.** Before the first attempt, a complete listing of the surface
  (windowed to the last ten minutes) records the authenticated actor's comments
  that already carry this exact body. A pre-existing identical comment is
  therefore never adopted, and an intentionally repeated publication is never
  suppressed. If the baseline cannot be read, the write still proceeds once, but
  a transient failure on it is reported as ambiguous and not replayed.
- **Complete listing.** `read_complete_comment_listing` pages the thread
  exhaustively and fails closed: a failed (after read retry), malformed,
  non-list, oversized or self-contradictory page yields `Unknown`, which never
  authorizes a replay. `actor=False` returns every author's comments with the
  same rules.
- **Decision after every transient failure.** Exactly one new, unclaimed comment
  by the authenticated actor (immutable user ID) with the exact stored body (the
  known host footer tolerated) created inside the window is adopted as success;
  verified seams still return their `WrittenProtocolComment` / `IssueComment`
  wrapper, read back by ID. No candidate on a complete listing backs off and
  replays. Several candidates, or an unreadable listing, raise
  `GitHubAmbiguousWriteError` with the attempt history. Exhaustion raises
  `GitHubTransientExhaustedError`. Both state whether the last attempt is
  verified absent or unknown, name the surface and body index, and say that a
  rerun never re-invokes the round's reviewers: an unposted spooled outcome is
  replayed, and a begun publication closes the round as incomplete (#2064).
- **Round transport.** Bodies are posted strictly in order; reconciliation runs
  inside each body, so a sidecar accepted despite a 5xx is recovered before the
  next body, and adopted IDs are claimed so two identical bodies cannot match
  one comment.
- **Updates.** A PATCH is idempotent by comment ID: after a transient failure the
  comment is re-read, a stored body equal to the target is success, an unequal
  one is replayed, and an unreadable comment fails closed.
- **Temp body file.** One file serves every attempt and is removed after success
  or terminal failure. Dry run bypasses all of it.

### Resuming a spooled review publication

A parallel review round keeps each reviewer's validated response in a private
local spool (#1025). Just before its first post, that reviewer's record is
marked as begun (a local mark only; nothing is frozen or listed). A begun
publication is never resumed (#2064):

- Every existing record is checked first, before a new scheduler checkpoint and
  before any reviewer launches. A record whose publication began, a record from
  an older release with unknown publication progress, a spool file that exists
  but cannot be decoded, a `publication` field that is null or not a mapping, or
  a record carrying publication state whose schema or identity (for example the
  subject) is damaged may be partly public, so it is never treated as absent,
  replayed or re-posted. Unless resume already admitted that reviewer's public
  anchor (the publication completed and the stale record is discarded), its
  reviewer is unreplayable and the unreconciled round closes with a
  closed-incomplete record and rolls over to the next round, with nothing else
  posted and no reviewer launched in the closed round.
- A record whose publication never began is replayed through the normal
  validation of the spooled response; whether a reviewer needs a fresh turn is
  decided from validated replayability: a not-yet-public reviewer whose spooled
  response is readable but no longer validates counts as a fresh turn.
- Older releases froze the prepared bodies and resumed a missing suffix; those
  frozen records are read as begun publications, so the round closes instead.
  No comment needs to be deleted.
- A reconciled planning round is closed history: necessary fresh reviews
  advance to the next round within the configured round budget, without
  another planner turn.

### Issue creation, labels, ready transitions and merge

The remaining writes complete the shared rule (#1259, stage 3 of #510): a
transient failure is never a licence to replay; live state is re-read, and only
a complete, unambiguous answer decides between "it landed" and "replay".

| Operation | Baseline | After a transient failure |
| --- | --- | --- |
| `gh issue create` (follow-up, decomposition phase, split child) | The body's creation identity record and a window start (ten minutes before the first attempt). | `recover_created_issue` pages the authenticated creator's issues through the REST list (never the search index) and drops pull-request objects. Exactly one issue with the actor's immutable user ID, created inside the window, carrying the identity record, **and** the exact title and exact stored body (known host footer tolerated) is returned and no second issue is created. No identity match replays. Every non-PR issue envelope must carry its creator id, timestamp, title and a `body` key (an explicit null is a valid empty body), otherwise the listing is unreadable. An identity match whose title or body differs, several identity matches, or an unreadable listing raise `GitHubAmbiguousWriteError` and nothing is adopted or replayed. A body without an identity record is never replayed. Exhaustion raises `GitHubTransientExhaustedError`. |
| Label add (`agent-loop-managed`, `agent-loop-exact-head-qualified`) | The latest `labeled`/`unlabeled` event of that exact label. If this read fails, the add is a single attempt. | The exact label's event history is re-read (every label transition must be well formed and strictly increasing, otherwise it is unreadable), and the live PR labels must agree with it before any replay. A newer `labeled` event by the authenticated actor ID is success and its event ID is returned. A newer foreign or `unlabeled` event, an unexpected present label, or unreadable history fails closed through the caller's existing refusal path. No newer event with the label absent replays. |
| Label remove | The owned `labeled` event ID the caller already holds; without one, the exact label's latest `labeled` event is captured before the first DELETE, and a removal with no readable baseline is a single attempt. | A newer `unlabeled` by the actor is success. The label still present with the owned event ID replays. A replacement `labeled` event (same actor or foreign), a foreign unlabel, or unreadable history is never replayed against, so a replacement application is never deleted. Activation and adoption keep the recovered event ID, refuse to claim a different application observed afterwards, and fresh-check it before any cleanup DELETE (unreadable or replaced ownership refuses the cleanup and leaves the label untouched). Failed label and ready outcomes carry the final diagnostic and attempt history into the callers' refusal messages. |
| Label definition (`repos/OWNER/REPO/labels`) | None. | The label is re-read; present is success. |
| `gh pr ready` / `--undo` | The head the caller verified before the write. | Draft state and `headRefOid` are re-read. The desired state at the expected head is success. A changed head or an unreadable PR leaves the failed result for the caller's existing fail-closed path (no replay, never ready on an unexpected head). The undesired state at the same head replays. The existing post-write verification still runs. |
| `gh pr merge --match-head-commit` | The expected exact head. | The merge is **never replayed in-process**. State, `mergedAt`, head and merge commit are re-read. Merged at the expected head is success. Open at the same head, open at another head, closed unmerged, merged at another head, or an unreadable PR raise an error naming the observed state; for open-at-same-head the message says a rerun re-executes every source-specific gate (full-board CI authority, supersession, evidence freeze, managed qualification, ordinary-recovery capability) before any new attempt. Without an expected head the merge stays a single unreconciled attempt. |

Follow-up issues carry a stable hidden creation-identity record, the first line
of the body and outside every bounded section so body bounding cannot remove it.
It is a `sha256` over the repository, the source kind and number (PR number for a
review-derived follow-up; issue number plus plan hash for a plan-derived one) and
the group's normalized text. Decomposition and split materialization already
carry a phase identity record and a split-child record, which serve as their
creation identity. After a failed create, the follow-up publisher consults only
this strict lookup, never search results: a unique actor-created exact match is
adopted, a copy created by another account is not, duplicates fail closed, and no
match re-raises the original error. An ambiguity or exhaustion error is never
overridden.

Ordinary pre-creation semantic deduplication, managed-CI label ownership rules
and the exact-head merge requirement are unchanged. Ambiguous-write
reconciliation is distinct from cross-invocation spool replay: the first decides
whether one write landed within an invocation, the second republishes a
preserved review acquisition on a later run.

## Logs

Agent stdout/stderr is written to `.agent-loop-logs/` under the active coder
checkout by default. If that coder directory was omitted, the relative default
log path instead resolves under the durable per-run artifact root
`<user cache>/coding-review-agent-loop/run-artifacts/OWNER-REPO/<run-token>/`,
outside the per-run worktree that is removed at run end. The CLI prints heartbeat messages with the log path while
agents run:

```text
[agent-loop 12:00:31] Claude still running (30s); log: /path/to/.agent-loop-logs/20260425-120001-claude-attempt1.log
```

Use `tail -f` on the displayed path to see live output. Logs are diagnostic
output and may include CLI status text or tool narration. For Claude and
Gemini, prompts also include a public response-file path under
`/tmp/coding-review-agent-loop/responses/`; when that file exists and is
non-empty, the loop validates and posts the file contents to GitHub instead of
stdout. Each turn gets its own `turn-<uuid4 hex>/response.md` in a 0700
directory that is removed after the turn is validated; the shared
`responses/`, repository and agent or seat directories are mode `0300`, so an
agent cannot list peer reviewers' responses (#1560). Before any agent starts,
and at each review round, agent-loop re-modes every such directory, including
ones older versions left; if one stays listable (for example a symlink to a
listable directory, or a directory owned by someone else) the run refuses
with the exact `chmod 0300` fix. In default mode a group-writable directory
an older release left is re-moded too; sandboxed mode still refuses it. Under
root the mode bits hide nothing and a warning is logged. Gemini's git-dir response root is hidden the same
way; agent-loop restores owner access on it just before removing a worktree
or stale checkout, so recursive deletion still works. Codex also receives a response-file instruction, and separately uses
`--output-last-message` so the loop can fall back to the last Codex message
instead of raw JSON event logs. Gemini response files live inside Gemini's git
directory because Gemini can only write trusted workspace paths; Gemini stdout
also supports the `=== AGENT_LOOP_PUBLIC_RESPONSE_BELOW ===` marker and, when
`--output-format json` is used, extraction of the JSON `response` field.
Fallback stdout is still validated before posting. The log directory gets its
own `.gitignore` on first use.

When an agent appears stuck, inspect the heartbeat log path first and then the
printed response-file path. The log shows CLI narration, tool output, provider
diagnostics, and whether the subprocess is still making progress; the response
file is the public answer the orchestrator will validate and post. Empty
response files, missing markers, or diagnostics-only stdout fail locally instead
of being posted to GitHub.

Active subprocess captures default to a unique directory under the agent-loop
cache, outside managed checkouts. `--subprocess-log-dir` selects an explicit
capture root; relative values are resolved from the primary agent directory,
and paths equal to or beneath a managed checkout are rejected.
Invocation directories hold a lifetime lease; cleanup removes only old,
unlocked directories on a best-effort basis.

`--subprocess-log-retention-days N` (or the
`AGENT_LOOP_SUBPROCESS_LOG_RETENTION_DAYS` environment variable; the flag wins)
sets how many days old capture directories are kept. The default is 14 days;
`0` or `never` disables pruning entirely. Negative, fractional, non-numeric or
empty values are rejected at startup, before any capture directory is touched.
Pruning is gated on the path layout, not on whether the capture root is the
default: it runs only when the invocation directory's path follows the
`subprocess-logs/<slug>/<invocation>/` layout. That covers the default cache
location and also an explicit `--subprocess-log-dir` whose grandparent
directory is named `subprocess-logs`, whose sibling invocation directories are
then swept too. Explicit roots outside that layout are never pruned. A sweep
only touches real (non-symlink) directories that carry the capture marker, are older than the
retention period, and are not leased by a live invocation. Such a directory is
removed whole, including subdirectories, without following symlinks; the marker
and lease file are removed last, so a partially failed removal is retried by a
later sweep. Pruning is a no-op on platforms without `fcntl`.

The setting governs only this tool's own pruning. Operators who want long-term
retention should archive the captures elsewhere, for example with a separate
scheduled job that copies them to private storage. Captures can contain
anything an agent read or printed, including secrets from files or command
output, so restrict access to both the cache and any archive. Directories left
behind by the pruner before #1572 lost their capture marker when only their
top-level files were removed; they are deliberately not removed automatically,
and an operator may delete them manually once they are no longer needed.

`--log-dir` remains the legacy
root for usage summaries and salvage artifacts, and old checkout-resident logs
are not migrated or rediscovered as active captures.

When a mutating coder implementation run reaches a terminal failure or valid
terminal no-PR stop with a
non-empty tracked diff, the orchestrator writes local salvage artifacts under
`<log_dir>/salvage/<run>-<agent>-<scope>/`. That directory contains
`partial.patch`, `changed-files.txt`, `diff-stat.txt`, best-effort
`diff-check.txt`, `salvage-summary.md`, and `metadata.json`. The run log and
local error point to the artifact directory. These artifacts are incomplete
partial recovery context only: they are not posted as a successful response, and a
later rerun injects only the latest matching salvage summary into the coder
prompt so the next attempt can cherry-pick or ignore it selectively. The
orchestrator never auto-applies the patch.

For `issue-implementation` and `approved-plan-implementation` scopes (the two
whose rerun prompts consume a salvage summary), the orchestrator also posts a
best-effort GitHub issue comment with a hidden `<!-- AGENT_SALVAGE: ... -->`
marker alongside the local artifacts. This makes salvage durable across a
different coder, workdir, or machine: a rerun with an empty local `--log-dir`
can still discover the latest matching comment (filtered by repo, issue,
scope, and approved-plan hash) and inject it into the coder prompt, noting
that the referenced local artifact paths may not exist on this machine. Local
and remote salvage are merged deterministically by timestamp, with ties
preferring the local copy. The partial patch is embedded in the comment only
when it is under `--salvage-comment-patch-max-bytes` (default 20000), has no
`GIT binary patch` section, and does not match a conservative secret scan
(private keys, AWS key ids, `ghp_`/`github_pat_` tokens, bearer/authorization
headers, `password=`/`secret=`-style assignments); otherwise the comment notes
the patch is local-only. `AGENT_SALVAGE` breadcrumb comments are excluded from
the raw issue-comment context sent to the coder (they are consumed only
through the parsed salvage summary above) so they cannot bloat or displace
real discussion when the issue-context prompt is truncated. Posting failures
are logged and never mask the
original agent failure. Use `--no-salvage-comments` to keep salvage entirely
local (matching prior behavior).

Valid terminal stops include issue and approved-plan no-PR results, plus task blocking results
and clarification exits. Successfully answered task clarification continues without
terminal capture. Capture or publication failure never replaces the original stop.
Task salvage stays local-only; there is no automatic task restart discovery.

Default managed checkouts are removed when the run ends. Explicit checkouts keep
their existing lifecycle. Stage intended new files before required tests: capture
uses tracked/staged `git diff HEAD --binary`, including staged new files, and
intentionally omits untracked contents (also on mixed checkouts). Clean and
untracked-only checkouts create no patch or breadcrumb. Do not run recovery
commands after a required test watchdog expires; return the terminal response
immediately and let terminal handling attempt preservation.

Default relative log directories are isolated per run. Automatic local issue
salvage discovery requires reuse of a stable absolute `--log-dir`. Distinct
default directories rely on an eligible posted breadcrumb. If posting fails,
comments are disabled, or publication is skipped (including dry-run), no summary
is automatically injected on a default rerun: the printed patch path is the only
recovery route. Artifact persistence does not imply automatic discovery or access
from another machine. Inspect the summary and patch before manually reusing work.

If strict structured-response validation fails, the response goes back to the
same agent (#2066). The log shows `<agent>: response rejected (<validator
message>); re-asking the same agent (1/2; resuming session)`. The re-ask uses
the same agent, the model that produced the response (an Antigravity chain is
not advanced) and the response's own session when there is one; otherwise it
resends the full original prompt. The prompt adds a bounded, marker-free copy
of the validator message and asks for the complete corrected response only.
A turn gets at most two re-asks. They spend neither `--agent-max-retries` nor
the Antigravity model fallback, and transient, provider, quota, timeout and
unsupported-model failures keep their own retry paths. When both re-asks fail,
the turn fails as before, with the message prefixed by `response rejected after
2 same-agent re-asks; last validator message:`.

A re-asked coder is told not to modify, commit or push the checkout, and the
checkout head is read before and after the re-ask. A moved head ends the turn
with an error naming both heads and the re-asked response is never accepted;
the PR loop then records the pushed head as it does for any rejected
follow-up that pushed. A re-ask that resumes the coder's session also says that
background work the previous turn started (subagents, Agent/Task tools, shell
commands) may still be running: the coder may wait for that existing work
through its own result or wait mechanism, but must not start new work, edit,
commit, push or finish unfinished work, and reports the real final state with
unfinished work as remaining items (#2157). A session-less re-ask is a fresh
turn and keeps the plain resend-only wording. When the rejection says a cited test observation is not
citable (a non-passing selector, missing launch integrity or an outside-checkout
receipt command), the re-ask instead asks the coder to rerun the covering test
through the test wrapper and cite the new observation; commits and pushes stay
forbidden. Only that kind of re-ask can bring new run-tests receipts into the
turn; every other re-ask keeps the receipts of the turn that ran the tests.

Purely mechanical fixes never call a model: envelope trimming (fences,
reversed footer and signature), lone-string risk-matrix list fields and the
semantic-patch `rationale` alias.

A plan revision (semantic patch or full state), plan review or PR review that
gives dispositions to item IDs that are not carried is not rejected. Those
entries are dropped, the rest of the response is accepted, and no re-ask or
replan follows (#2100). The published comment names the dropped IDs in an
`### Ignored prior-item dispositions` note, for example `Ignored dispositions
for non-carried IDs: item-1, item-2`. When the list is too long for the note,
it shows a count and points to the round metadata, which always holds the
complete list. The bounded plan digest shows only the count. The dropped
entries are also removed from the stored response text, so resume and
publication see the same dispositions as live validation.

The visible-defects review (`--review-images-*`) follows the same rule: it must
still give an explicit disposition to every assigned visual finding, but an
extra disposition for an ID it was not assigned is dropped and named in the
same note instead of rejecting the visual review (#2113). A disposition repeated
with identical entries is kept once; a carried item disposed twice with
different entries (even only a different note) is still rejected as conflicting
(#2117).

`--repair-backend`, `--repair-model`, `--repair-reasoning-effort`,
`--repair-timeout-seconds` and `--containment-repair-*` were removed in #2162
after one release as no-ops. Since #2191 argparse rejects one as an
unrecognized argument (exit 2). No repair pass exists: a rejected structured
response is re-asked to the same agent.

Long reset or quota responses can exit early with guidance to rerun after the
reset or switch keys/models. Narrower transient stream, tool-call, network
reset, timeout, empty-response, provider 5xx, and first-attempt marker
near-miss failures retry according to `--agent-max-retries` and
`--agent-retry-backoff-seconds`. Authentication, billing, dirty workdirs, and
normal missing-marker responses are treated as non-retryable configuration or
protocol failures. One exception: an Antigravity credits-balance failure
correlated with a retryable `429 RESOURCE_EXHAUSTED` provider frame is quota
exhaustion and falls back (see [Quota groups and fallback](#quota-groups-and-fallback)).

A provider usage-policy rejection (OpenAI's `your prompt was flagged as
potentially violating our usage policy`) is its own failure category,
`policy-flag`. It is read only from text the provider owns: the Codex error
stream, Codex stderr lines beside that stream, or a typed Antigravity provider
error. Agent-written text that quotes the phrase does not count. The flag is
not a quota or session limit and is often transient, so a turn that exits
nonzero or returns an empty response is retried exactly once, whatever
`--agent-max-retries` says, and that retry neither spends nor extends the
ordinary retry allowance. It never waits for a quota reset. A second flag
fails the turn with `Failure category: policy-flag` and a plain-words
suggestion. One exception: an Antigravity turn that exits zero but reports a
failed turn, and whose fallback response is invalid, keeps the `policy-flag`
category but gets no dedicated retry. As with any failed exit, a valid response file that the agent wrote
to its assigned path before the failure is still validated and accepted
(recorded as `accepted_nonzero_exit`), so a PR it opened goes on to review.

#### Waiting for a quota reset

By default a usage limit whose parsed reset is more than 300 s away stops the
run with `QuotaResetExceededError` and exit code 3 ("Rerun when quota
resets..."). `--wait-for-quota-reset DURATION` (off by default) waits instead
when the reset fits. DURATION accepts plain seconds or `h`/`m`/`s` units, for
example `3600`, `90m`, `6h` or `1h30m`. It must be positive and no longer than
`24h`.

- **When it waits.** A Codex, Claude or Gemini turn waits when the failure has a
  parsed reset (for example Claude's `429 usage_limit_reached ... resets
  1:30am (America/Los_Angeles)` or Codex's `try again at <time>`). The wait
  lasts until the reset plus a 60 s margin. The turn then replays the exact
  invocation that hit the limit: the same effective prompt, session ID, timeout
  and settings. That includes a corrective re-ask's prompt and session. A wait
  is neither a new round nor an ordinary retry: it never consumes
  `--agent-max-retries`, and it has its own attempt slots.
- **Yearless dates.** A dated Codex reset without a year (`try again at <time>
  on <day> <month>`) is read in the current local year, or in next year when
  that instant is within 31 days; otherwise it has no parsed reset.
- **When it stops as today.** The run stops when the reset is beyond the
  remaining budget, when there is no parsed reset (quota wording without a time
  keeps the ordinary bounded retry path), and for short resets (300 s or less,
  which already retry).
- **Bounds.** A logical run waits at most 2 times and at most DURATION in total.
  Nested loops and parallel reviewer or debater threads share this budget. A
  limit that keeps returning therefore stops the run.
- **Status.** Before sleeping the run logs `<agent> quota exhausted; waiting
  until <local time> (<duration>) for reset (wait N of 2)`, and after it logs
  `<agent> quota reset wait finished; retrying the same turn`. The wait happens
  between agent invocations, so it holds no agent subprocess and no Antigravity
  settings lock, and it posts nothing to GitHub.
- **Antigravity.** A turn waits only when every quota group in the chain
  carries a parsed, unexpired reset and the latest of them is within DURATION.
  It sleeps until the earliest group reset. A stop before any dispatch (every
  group already exhausted) waits and then builds the intended invocation
  normally, keeping any pending re-ask. A stop after a failed invocation (no
  fallback group left, or the shared-limit stop after a fallback) replays that
  invocation on the group that becomes eligible. A chain with an untried
  group or a cooldown-only group (no parsed reset) stops as today.
- **Interrupts.** SIGINT or SIGTERM during a wait stops the run cleanly as a
  quota stop: `<agent> quota reset wait interrupted; rerun to resume ...` with
  exit code 3, so the run can be resumed. This also applies to waits in parallel
  reviewer or debater threads. Waits request slices of at most one second so
  a pending signal missed by the blocking wait is observed after a short slice.
  Main-thread reviewer and discuss executor observation also polls at the same
  interval, so worker slices cannot leave the main thread in an unbounded wait.
  Empty polls do not fail a turn or impose an overall execution deadline;
  reviewer completion collection and the discuss publication barrier are retained.
  Once the main thread handles the interrupt, it cancels waiting workers,
  terminates active agent processes, and then exits. Scheduling and executor
  cleanup add overhead; the slice limit is not an absolute one-second
  wall-clock shutdown guarantee. With the option set, the
  CLI installs its SIGTERM handler for the duration of the command and restores
  the previous handler afterwards. A SIGTERM that arrives when no wait is active
  keeps its previous behaviour, as does every other interrupt.

Each top-level run also writes `<run-id>-usage-summary.json` in the same
directory. That sidecar aggregates usage by call, by agent, and for the full
run, including retries and marker-near-miss attempts. Backend-provided token
counts are normalized as `exact` when the counters are complete or `partial`
when only some counters are available. When a backend exposes no usable usage
data, the orchestrator records an `estimated` fallback based on prompt and
public-response size, along with raw character and byte counts. `--dry-run`
does not invent token usage records.

### Tool provenance and startup timing

`agent-loop` is usually installed editable from one shared checkout, so a run
records which tool commit it started on. When a loop command (`issue`, `task`,
`pr`, `discuss`, `managed-pr`) finishes config construction, the process captures
the loaded package's checkout HEAD once, before workdir claims, sandbox setup or
base-branch resolution, and logs one line (suppressed by `--quiet`):

- `agent-loop tool commit <sha> (clean) from <root>`
- `agent-loop tool commit <sha> (DIRTY: N changed paths) from <root>`
- `agent-loop tool commit <sha> (cleanliness unknown: <error>) from <root>`
- `agent-loop tool commit unknown (<error>)`

`<run-id>-usage-summary.json` gains `tool_provenance` (`package_path`,
`checkout_root`, `commit`, `dirty`, `dirty_paths_sample`, `error`, `captured_at`,
`process_started_at`; plus `dirty_count`, the total number of changed paths, when
status was read, and `untrusted_git`, the refused Git path, when the Git location
was refused) and `timing` (`process_started_at`, `run_started_at`,
`first_agent_dispatch_at`, `startup_gap_seconds`). The end-of-run
`Usage summary written to ...` line ends with `tool_commit=<sha7> clean|dirty|dirty=unknown`
or `tool_commit=unknown`. `dirty: null` beside a commit means the cleanliness
was not read. Error labels: `git-unavailable`, `git-timeout`,
`git-untrusted-location` (the Git executable lies inside an agent checkout or the
response root), `config-gate-refused`, `not-a-git-checkout`,
`package-not-in-repository` (the package is not tracked by the enclosing
repository), `git-status-failed`, and `capture-failed: <ExceptionType>` (an
unexpected exception, caught so the run continues). The
`commit unknown (git-untrusted-location)` log line ends with `: refused <path>`
naming the refused Git executable. A commit is recorded only after the
package files are confirmed tracked in that repository.

All Git reads go through the hardened inspect path and share one overall
deadline (10 seconds), so capture adds at most about 10 seconds, and only when
Git hangs. `first_agent_dispatch_at` is stamped before the first primary agent
call, including under `--dry-run`. `process_started_at` is taken at package
import; a launcher's sleep before the process spawns cannot be observed.

Guarantee boundaries: the log line appears for every loop-command process that
completes config construction, unless `--quiet` is set. The summary fields
appear for every run that reaches its owning entry, including runs that fail
inside it. A failure between capture and the owning entry (a claim conflict or
sandbox setup error) leaves only the log line; an argument or config-construction
failure leaves no record; under `--quiet` the summary is the only record.
Movement of the checkout after capture is not detected.

## Runtime-aware local test timeouts

Repository pytest runs default to 600 seconds per test with
`timeout_method = signal`, covering fixture setup, call and teardown together.
On Linux this raises a normal named failure in serial pytest and xdist workers,
so the log identifies the hung test. The 600-second limit gives conservative
headroom over legitimate slow tests (committed timings approached 181 seconds).
A short `--timeout` override can diagnose a hang without waiting ten minutes.
Signal requires SIGALRM and the main thread; pytest-timeout falls back to the
thread method outside the main thread. On platforms without SIGALRM, explicitly
select `--timeout-method=thread`: it dumps stacks and aborts the process rather
than producing a normal failure, and xdist may restart the worker. Do not disable
timeout protection to hide hangs. This per-test policy is distinct from the
whole-command watchdog and the hosted shard job budget described above.

Pytest's built-in `faulthandler_timeout = 300` adds a SIGALRM-independent,
non-terminating stack diagnostic after 300 seconds, before the existing
600-second signal failure limit and default 30-minute shard ceiling.
Override it with `-o faulthandler_timeout=<seconds>`; coordinate shorter consumer
shard budgets explicitly so the diagnostic has time to reach the log.
It covers a hang in setup, call or teardown when no earlier phase of that test
raised. Pytest's exception-interaction hook unconditionally cancels the diagnostic
timer on ordinary phase exceptions: an early setup or call failure followed by a
teardown hang may produce no dump. Nested in-process pytest sessions share the
process-global faulthandler timer; an inner test failure can cancel the outer
timer even with inner `faulthandler_timeout = 0`. Timer rearming and refactoring
nested sessions are outside this diagnostic's scope.
Stacks identify active Python test/fixture frames, without guaranteeing full
parametrized node IDs. There is no attribution guarantee for startup/collection
hangs, external subprocess internals, disabled faulthandler, runner loss or
cancellation before the threshold. The diagnostic does not terminate the test
or replace existing timeout and shard failure gates.

The run-level command ceiling is configured with
`--coder-test-command-timeout-seconds SECONDS` and defaults to 1,800 seconds.
It is separate from a framework's per-test timeout and from the backend's
whole-turn timeout. A backend turn must exceed the selected whole-command
watchdog with headroom for analysis, edits, and reporting; Antigravity's print
timeout should exceed it by `max(300s, 20%)`.

The backend-neutral wrapper is `agent-loop run-tests [--timeout-seconds N]
[--memory-dir DIR] -- COMMAND...`. The scalar is the chosen watchdog for that
invocation. Omitted values inherit
`AGENT_LOOP_CODER_TEST_TIMEOUT_CEILING_SECONDS`, falling back to the 1,800-second
default outside agent-loop. Positive finite values at or below the ceiling are
accepted; malformed or over-ceiling values are rejected before child spawn.
A learned sub-ceiling recommendation applies only when an agent passes it
explicitly; agents must still select focused tests and may split or shard long
browser, integration, or end-to-end matrices.

Coders omit `--timeout-seconds` for a command with no rendered timing history,
so the wrapper uses the ceiling, and pass it only to use a rendered
recommendation. They never pass a value below that recommendation or, when no
recommendation is rendered, below the ceiling (#2246). A timeout is normally an
immediate terminal stop, with one exception. If all three of these hold, the
coder reruns the same command exactly once with `--timeout-seconds` omitted:

1. The watchdog fired at a cap the coder passed itself that was below the
   rendered recommendation, or below the ceiling when none was rendered.
2. The output was still making progress, for example tests were passing.
3. The run is not already that retry.

Every other timeout is terminal: at the ceiling, at the rendered
recommendation, with no progress, or on the retry. The prompt and the
sub-ceiling timeout advisory share the same clause text.

### Running a long or full suite

A full-suite obligation must be attainable inside one coder turn. Two things
used to make it unattainable: the coder ran a system `python3` without
pytest-xdist (PEP 668 blocked installing it), so the suite ran serially; and the
backend's per-call shell limit killed the `run-tests` client before the suite
could finish. Five mechanisms address this. None of them is test evidence, and
none changes a run's argv, environment, watchdog, exit code, classification or
journal row.

- **`--test-python PATH`.** The operator names an interpreter that has the
  repository's dev extras. It must be an absolute path whose realpath is an
  existing executable regular file; a relative, missing, directory or
  non-executable value is a configuration error, and there is no PATH or
  `.venv` discovery. The lexical path is stored, exported to every coder as
  `AGENT_LOOP_TEST_PYTHON`, invoked and granted exactly as given, because two
  virtualenv `bin/python` symlinks can share one executable while exposing
  different site-packages. At each coder-prompt render the parent really
  imports `pytest` and then `xdist.plugin` with it, through a process-tree
  bounded probe. Guidance recommends the interpreter for broad and full-suite
  runs only when both imports succeed (exit 0), and says only that they were
  importable. Exit 3 or 4 names the module that failed; an inconclusive check
  does not recommend it. Nothing is ever installed into any interpreter. In
  sandboxed mode the coder's single test grant becomes the wrapped
  `<test-python> -m pytest` invocation and the guidance names that exact
  string; an explicit `--test-command` keeps its precedence.
- **Missing-xdist advisory.** For a `<python> [validated flags] -m pytest`
  module launch in a repository that declares pytest-xdist, `run-tests` checks
  in the command's own launch context (interpreter, environment and cwd)
  whether xdist imports, before host-capacity admission. Only when it cannot
  is an advisory printed: it states that the import failed and that pytest may
  run serially, reject worker options with a usage error, or fail while
  loading the plugin, without predicting which. Console scripts, prefixed
  commands, package scripts, non-pytest commands, non-declaring repositories
  and argv that explicitly asks for serial execution or disables xdist
  (`-n 0`, `--numprocesses=0`, `-p no:xdist`, `--dist no`) are never checked.
  The check's elapsed time is excluded from the target's watchdog.
- **Pre-launch foreground-budget notice.** Every `run-tests` invocation prints
  and flushes one line before it dispatches the command. It names the whole
  foreground lifetime: the target watchdog, the host-capacity admission wait
  (when host sharing is on), fixed parent overhead and headroom of
  `max(300s, 20%)`. If the shell's per-command limit is shorter, the shell can
  kill the client first, and a required suite stopped that way must be
  reported as not run, never as passed. The notice is flushed before dispatch,
  so it survives a kill during admission or before the watchdog; a broker-run
  target keeps running under parent observation to its own watchdog. It is
  suppressed only when `AGENT_LOOP_SHELL_CAP_MS` is an integer of at least the
  whole budget in milliseconds. The orchestrator sets that fact per backend:
  Claude coder turns carry their effective default Bash limit, and every other
  backend and read-only role carries `unknown`, overriding any ambient value.
  `BASH_MAX_TIMEOUT_MS` is never trusted for suppression. A standalone run
  outside the orchestrator trusts an operator-set value.
- **Timeout advisory.** A command that reaches its watchdog gets one more
  stderr line naming the chosen watchdog and the policy ceiling, with the
  report-as-not-run rule. When the watchdog was below the ceiling, the line
  also says it came from an explicit `--timeout-seconds` and repeats the
  single-retry clause from the coder prompt.
- **Claude shell-limit sizing.** In Claude Code, `BASH_MAX_TIMEOUT_MS` is only
  the largest timeout the model may request; a Bash call without a timeout
  runs under `BASH_DEFAULT_TIMEOUT_MS`, about two minutes by default. For the
  exact `coder` role, `agents/claude.py` sets both to the foreground budget in
  milliseconds: `1000 * (ceiling + host-wait bound + 4 * 30s snapshot + 2 *
  10s import check + 2s broker send + max(300s, 20% of ceiling))`. A larger
  operator value of either is kept, the maximum is never below the default,
  and `AGENT_LOOP_SHELL_CAP_MS` is the effective default. The coder prompt
  tells a Claude coder to omit the Bash timeout parameter or pass at least the
  budget, never a smaller value. Reviewers and planners are
  read-only and keep both variables unchanged. The `run-tests`
  watchdog ceiling itself is unchanged, and admission wait is never counted
  against the target.

`AGENT_LOOP_TEST_PYTHON`, `AGENT_LOOP_SHELL_CAP_MS`, `BASH_DEFAULT_TIMEOUT_MS`,
`BASH_MAX_TIMEOUT_MS` and `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS` are exact-name
environment-identity exclusions, so a Claude coder's numeric cap and
background-tasks switch and another backend's `unknown` produce the same
identity. Changing interpreters changes the command argv, so a failure under
one interpreter is not superseded by a pass under another; use one interpreter
consistently.

Per-process, per-session and per-tool-call agent and systemd variables
(`CLAUDE_PID`, `CLAUDE_CODE_MESSAGING_SOCKET`, `CLAUDE_CODE_MESSAGING_TOKEN`,
`CLAUDE_CODE_BRIDGE_SESSION_ID`, `CODEX_SESSION_ID`, `CODEX_THREAD_ID`,
`CODEX_TOOL_CALL_ID`, `INVOCATION_ID`, `JOURNAL_STREAM` and `SYSTEMD_EXEC_PID`)
are also exact-name exclusions, so a fresh coder process, session, tool call or
systemd invocation running the same command keeps the same identity and a later
same-command pass can supersede an earlier failure. No prefix matching is used:
a look-alike name such as `CLAUDE_CODE_MESSAGING_OTHER` or
`CODEX_TOOL_CALL_ID_SUFFIX` still changes the identity.

agent-loop's own run labels (`AGENT_LOOP_RUN_REPO`, `AGENT_LOOP_RUN_ID`,
`AGENT_LOOP_RUN_ISSUE` and `AGENT_LOOP_RUN_PR`) are exact-name exclusions too.
They only label worker telemetry lines, and `AGENT_LOOP_RUN_PR` is unset until
the PR exists, so the same command keeps the same identity in the
implementation turn and in later PR turns. `run-tests --rerun` takes these
labels from the current request, not from the recorded run.

Broker-owned detached runs (submit, then wait across several shell calls) are
deferred: they need a new authenticated request type, pending receipts and
turn-end semantics. Until then a serial suite that exceeds the watchdog
ceiling, or a non-Claude shell limit shorter than the foreground lifetime,
stays unattainable without a parallel-capable interpreter, and the coder
reports it as not run.

### Launcher preflight and health memory

`run-tests --preflight` is a bounded, non-mutating wrapper probe. It checks one
candidate, the running install's pinned `agent-loop` launcher (see
[Agent-loop executable pin and receipt tool identity](#agent-loop-executable-pin-and-receipt-tool-identity)),
once per invocation, with a five-second watchdog. An ambient-`PATH`
`agent-loop` and the unpinned `-m coding_review_agent_loop.cli` spelling are
no longer candidates (#1632). Recognized inner launcher probes are separately
limited to six distinct candidate identities per invocation. Inner probes use
the effective target environment, including ambient values merged with a
partial overlay. Candidates are executed directly, including the
console script's own shebang interpreter. A fixed `agent-loop preflight:
verified` response proves startup; a non-start, timeout, or explicit import /
bootstrap failure is unhealthy, while ambiguous output remains unknown. The
probe does not run remembered test argv, install packages, access live
databases, cross the assigned checkout, or alter the operator's configured
command. Probe cleanup is process-tree aware: POSIX probes use a dedicated
process group, while Windows probes use a kill-on-close Job Object. If the
Windows owning boundary cannot be created or assigned, the probe is not
launched and remains unknown. The candidate cache includes executable,
shebang, interpreter,
package-origin, virtualenv, and invocation identity so repair or replacement
causes a fresh probe.

For the recognized inner forms direct `pytest`/`py.test`, exactly
`<python> -m pytest`, and Node's built-in test runner (`node`/`nodejs` with
`--test` before any positional argument, and every other option on a fixed
allow-list with values only in `--name=value` form, so print-and-exit options
such as `--version`, `--help`, `--check`, or `--eval` stay unrecognized;
startup-code options (`--import`, `--require`, loaders, `--test-global-setup`,
`--env-file`, custom `--test-reporter` modules) and a non-empty `NODE_OPTIONS`
also stay unrecognized because a preload can exit 0 before any test runs),
and the Playwright CLI (a direct `playwright` launcher such as
`node_modules/.bin/playwright`, with the `test` subcommand as the first
argument and every other option on a fixed allow-list with values only in
`--name=value` form, so `--list`, `--help`, `--version`, zero-test-success
flags such as `--pass-with-no-tests`, `--only-changed`, `--last-failed`, and `--shard`,
interactive `--ui`/`--debug`, `--config`/`--tsconfig`/global-setup options,
custom `--reporter` modules, and a non-empty `NODE_OPTIONS` or
`PW_TEST_REPORTER` stay unrecognized; `npx [--no-install|--no] playwright test`
resolves to the local binary when it exists, and `npm run <script> [-- args]`,
`pnpm run <script>` and `yarn [run] <script>` are recognized by statically
resolving `<cwd>/package.json` to a single recognized command with no
`pre`/`post` script, so the resolved command, not the package manager, is probed
and launched; a plain `node <file>` must be run as `node --test <file>`, which
counts as one runner test that passes only on exit 0), agent-loop
performs a fixed `--version` bootstrap probe
under the same five-second bound. Other launchers are never classified from
stderr or an exit code. Results carry independent `wrapper_bootstrap`,
`inner_exec`, and `suite_start` states plus the existing suite outcome. Direct
exec failure and a containment `target-exec-error` are launch failures;
overlap rejection is coordination; collection/configuration errors, ordinary
failing tests, timeout, and interruption after startup are suite results.
Python identity is established without executing an untrusted candidate: the
running interpreter and symlinks to it are trusted, and a conventional
`pyvenv.cfg` interpreter is trusted only when it is a byte-for-byte copy of
the running interpreter. Name-only scripts and arbitrary ELF/MZ binaries stay
unknown and are never spawned by preflight.

The schema-v1 runtime sidecar keeps suite timing in `observations` and stores
bounded launcher health separately in `launcher_health`. Health rows include
repository slug, a SHA-256 assigned-checkout identity, environment fingerprint,
candidate identity, UTC timestamp, state, provenance, and a whitespace-collapsed
diagnostic of at most 240 characters. External executable/interpreter/source
paths are reduced to checkout-relative paths or basenames; only the exact
canonical managed-wrapper path is retained. Rows are independently validated,
locked, atomically written, capped at eight records per scoped identity and 100
identities, deduplicated, and expired after 24 hours. A successful matching
probe removes prior failures immediately. Scope or identity changes—including
wrapper reinstall, interpreter/dependency changes, virtualenv recreation,
checkout changes, and environment changes—permit a fresh probe.

Coder and PR-resume prompts load health separately from timing memory. Timing
rows remain the only source of timeout recommendations and remembered command
discovery. The configured command is always retained and a missing inner
launcher is annotated rather than removed. Managed invocation guidance is
emitted only from a wrapper verified in the current invocation; otherwise the
prompt gives an actionable repair diagnostic without claiming tests passed or
forbidding manual repair. Wrapper/parent observations are authoritative only
for their boundary, direct agent shell failures are not comprehensively
observable, and agent-reported diagnostics are labelled advisory and cannot
alone suppress a command. The finite foreground watchdog, containment,
assigned-cwd checks, and operator configuration remain in force.

Managed-wrapper recognition also traverses supported execution prefixes, using
the canonical managed-wrapper traversal shared by receipt citations and report
validation. Examples include
`env -u AGENT_LOOP_INVOCATION_ID /absolute/agent-loop run-tests -- pytest` and
`pwd && timeout 1800 env MODE=inline /absolute/agent-loop run-tests -- pytest`.
The conservative prefix contract supports `env` unsets/assignments/empty
environment, `timeout`, `nice`, `stdbuf`, `nohup`, `time -p`, and `command -p`.
Value-taking options must also have executable syntax: timeout durations and
signals, integer nice adjustments, valid stdbuf modes, and nonempty env names
without `=` are checked before the managed-launcher exemption is granted.
Numeric operands must use ASCII digits and fit conservative conversion bounds;
overflowing values do not qualify for the exemption.
Their executables and prefix values still undergo path and live-target checks;
only the managed launcher and its memory output receive the special exemption.
Unknown options, `env -S`, cwd-changing prefixes (`env -C`/`--chdir`), `sudo`,
`xargs`, and lookup-only `command -v`/`-V` do not qualify. This is not a general
shell interpreter and does not evaluate substitutions or infer rewritten argv.

Test-report location validation recognizes the managed wrapper both as a
standalone invocation and in parsed shell clauses such as
`pwd && git status --branch --short && /absolute/path/agent-loop run-tests -- python3 -m pytest tests/test_api.py`.
Only the exact wrapper executable and its memory-output option receive the
special exemption. The inner command, leading assignments, and surrounding
clauses still undergo the existing path and live-target checks. Malformed
wrapper options receive no special exemption. This validates reported command
text; it does not execute the report or provide a shell sandbox.

#### Recognized launcher spellings for reported command text

Agents report the launcher spelling they actually typed, which is often a bare
PATH command name rather than the absolute path the prompt renders. Report-side
recognition therefore accepts three launcher spellings: the absolute
`agent-loop` console entry, the absolute interpreter's
`-m coding_review_agent_loop.cli` fallback, and a separator-free PATH command
name in either of those positions (`agent-loop run-tests ...` and
`python3 -m coding_review_agent_loop.cli run-tests ...`). Accepting the bare
spelling is what keeps the wrapper's own `--memory-dir` and `--timeout-seconds`
values, which point at an agent-memory directory outside the checkout by
design, from being scanned as reported test locations.

The four report-side consumers that adopt this recognition are checkout
validation of reported test commands, risk-matrix citation-to-receipt
projection, public comment rendering of reported commands, and referenced-path
projection for local test evidence. They adopt it consistently so a spelling
accepted by one gate cannot fail a later one or leak wrapper plumbing into a
published comment.

The wrapper's `--fixture PATH` option is the one exception, and only checkout
validation recognizes it. There the fixture script is checked as a path inside
the checkout, never as a scratch input or an output, and the wrapped command
after `--` is checked as its own clause, so a scratch-root `--option VALUE`
inside it is accepted on the same terms as a bare command. Comment rendering,
risk-matrix receipt projection, local-evidence projection and evidence
admissibility keep failing closed on a `--fixture` wrapper, so no projection
can silently drop the fixture. Temporary sockets, fixture data, outputs and
collection directories belong under the confined scratch directory; a bare
`/tmp` path is still refused, and the refusal names the scratch directory.

Path-shaped spellings such as `../agent-loop`, `./agent-loop`, or
`bin/agent-loop` do not qualify: a bare command name cannot name a location,
whereas a relative path can, so extending the exemption to it would widen the
containment boundary. Recognition is opt-in per call site: the shared parser's
default remains absolute-only, and actual command execution is unchanged, since
`run-tests` parses its own argv through argparse and never consults this
parser. Malformed, duplicate, or unknown wrapper options still fail closed
under every launcher spelling, and the inner command after `--` is always
validated.

Explicit `sh`, `bash`, and `zsh` command-string invocations (`-c`, including
simple combinations such as `-lc`) are validated as nested commands. An
external virtualenv interpreter is checked separately from its test paths;
the quoted command string is not treated as one filesystem path. Launcher
arguments, inner test targets, working directories, and live URLs remain
subject to the existing checks. Nested shells are bounded to eight levels;
common strict-mode forms such as `-euo pipefail` and operand-free login/profile
options are parsed, while unsupported options before `-c` and multi-word shell
operands without `-c` are rejected because their contents cannot be validated
safely. Unsupported short-option clusters containing `c` are likewise rejected
rather than risking an uninspected command-string operand.

Command-string tokenization recognizes control operators adjacent to commands
or arguments, while quoted operator characters remain ordinary argument text.
This does not evaluate shell substitutions or certify arbitrary shell programs.

With writable agent memory, measured wrapper/gate outcomes are stored in the
versioned `test-runtime.json` sidecar. It records elapsed time, attempted cap,
outcome, commit, input hashes, and a privacy-preserving local environment
fingerprint. Successful samples produce conservative median/p95 recommendations;
timeouts are lower-bound evidence, never successes. Samples are retained up to
20 per command/fingerprint cohort and 200 cohorts, and stale after 30 days or
relevant lockfile, configuration, target, or fixture changes. Persistence is
best-effort and uses an advisory lock plus atomic replacement.

Rows carry `launch_integrity`. A `run-tests` wrapper row is `verified` only
when `wrapper_bootstrap` is `verified`, `inner_exec` is `started`, and
`suite_start` is `verified`; a configured local/pre-review gate row (which has
no wrapper to bootstrap) is `verified` only when `inner_exec` is `started` and
`suite_start` is `verified`. An `unverified` row is the same launch the
evidence gate refuses as an `execution_refs` selector, so it is kept only as
non-evidence: `recommend_timeout` skips it and prompt rendering never lists it
as a remembered command. Legacy rows without the field fail closed the same
way, because argv alone cannot prove the suite start was authenticated, so
unauthenticated wrappers already in history stop being recommended.

New rows also persist `wrapper_bootstrap`, `inner_exec` and `suite_start`
(out-of-vocabulary values are stored as the fail-closed default) so the reason
for an `unverified` verdict is recoverable. They are diagnostic only and never
decide evidence; the gate's `wrapper_bootstrap` is recorded but is not one of
its conditions, and legacy rows lack the fields and stay non-evidence. A
refused `execution_refs` selector's rejection names each failing launch
condition (or the failing outcome/provenance), the secret-redacted bounded
command and the observation timestamp.

### Semantic revision assembly

The phase-1 semantic planning foundation separates model decisions from wire
serialization. A `plan_revision_patch` v1 carries only a response summary,
prior-item dispositions, an authenticated base round/identity, and bounded
semantic operations. Whole-field replacements require complete generation-1
values. Matrix edits require complete rows; additions declare their final
position; splits declare ordered targets; and merges declare their complete
lineage. Derived metadata, audit entries, ordering, identities, sidecars, and
protocol markers are not writable operation targets.

The deterministic assembler hydrates an authenticated blocking base, validates
all operations before mutation, and then emits the existing generation-1
`plan_revision` object. Matrix operations are simultaneous and independent of
patch-array order. Unchanged fields and rows remain sourced from the
authenticated canonical JSON, audits are normalized in fixed operation-class
order, and an empty complete matrix scope is represented by the `matrix`
sentinel. Metadata coverage does not hide precise row-operation entries.

The assembled canonical JSON, aggregate identity, response form, base binding,
and raw patch provenance can be carried in round metadata. The canonical
sidecar is the restart authority; raw patch text cannot be reparsed as state.
Fresh validated full-state planning and newly produced legacy-form full-state
revisions are seeded at publication with an authenticated sidecar and
aggregate identity. The first eligible unapproved revision is pinned to
`semantic-patch-v1`; the pin survives full/compact prompts, retries, and
restart. The model receives the canonical plan as read-only context and emits
only bounded semantic decisions. Publication hydrates the sidecar, assembles
the generation-1 object, validates it, and renders the existing Markdown
surface.

Historical and already-started legacy rounds remain pinned to their original
form. Matrix-less history does not acquire fabricated matrix obligations, and
old records are never backfilled with sidecars. Missing, partial, conflicting,
or identity-mismatched hydration fails closed before prompting, assembly, or
publication. Normalization is limited to envelope presentation before assembly and
must preserve the semantic patch, rationale, operation ordering, and base
binding exactly.

One planner-response shape needs no normalization at all: a fresh plan or a
`replace` operation on `execution_recommendation` whose object copies a
tool-owned key the rendered plan prints next to the recommendation
(`topology_source`, `recommendation_digest`, or
`execution_strategy_contract_version`). The strict parser drops those keys
before its exact-key check and logs one normalization line per dropped key,
naming the key and the context path (for a patch,
`plan_revision_patch.operations[N].value`), because the tool recomputes each
of them after acceptance. The response text is never rewritten, so the
byte-for-byte pinning of a semantic patch holds, and the assembled record and
rendered section carry only the tool's `topology_source`. Any other unknown key
in the recommendation or its nested objects is still rejected with the
existing `has unknown field(s)` diagnostic and, for a semantic patch, still
routes to the bounded replan (#1333).


## Pre-turn checkout verification

Before every agent turn, between-turn sync and real test gate, agent-loop
verifies that the assigned checkout still has the branch, HEAD, staged content
and dirty-path contents it last recorded, and refuses (naming the observed
branch/HEAD and each unexpected path) instead of starting the turn. It never
resets, cleans or deletes foreign changes. Explicit `--*-dir` values must be
existing git checkouts of the repository; a leftover agent-loop `GEMINI.md`
injection from a killed run is recognised by its ownership header and removed
automatically, while operator-authored `GEMINI.md` content is reported as an
unexpected change. See `ARCHITECTURE.md` for the full contract.

### Removing stopped private directory trees

Response ancestors and private caches deliberately use mode `0300` while in
use. Normal completion can leave shared ancestors non-listable; interrupted
runs can also leave their private directories behind. Do not automatically
release a shared root on normal exit: concurrent invocations may still use it.

Select a trusted tree and stop **all invocations and other writers using that
tree** before releasing it. With `path` set to that selected directory, use:

```sh
python -c 'import sys; from coding_review_agent_loop.agent_permissions import release_unlistable_tree; release_unlistable_tree(sys.argv[1])' "$path"
```

Use the Python interpreter belonging to the installed agent-loop package. For a
virtualenv or isolated installation (including pipx or uv tool), replace
`python` with that environment's `bin/python`; the system Python may not have
the package installed. This best-effort helper recursively adds owner access to
real owned directories, without following symlinks, changing files, or deleting
retained evidence. Repeated release and missing paths are harmless. It is for
trusted, stopped trees, not hostile concurrent path replacement.

Deletion is a separate explicit operator step, for example `rm -r -- "$path"`.
Keep its errors visible: release is best-effort and does not certify deletion.

The regression investigation for issue #1688 observes existing successful and
blocking PR-loop cases from a parent after their real repository fixtures
finish. Ordinary fixture restoration already handles these cases. The shared
fixture now verifies its post-condition and releases after dependent resource
finalizers, including late re-hardening. Generated projects lacking the
repository conftest and processes killed before teardown need cleanup by a
surviving enclosing harness; no function finalizer can run after SIGKILL.
The historical debris's receipts and original generated `test_probe0` producer
could not be recovered from current source, so its precise cause remains
uncertain. The regressions reproduce those concrete lifecycle classes using
isolated response roots, without sweeping host debris.

### Evidence-only review after converted recovery capture

When a recovery capture verifies converted rows at an already code-approved
head, agent-loop requests semantic review from the configured primary under
`primary-then-panel`, or each row's first active requesting owner under the other
PR policies. Several rows can select several reviewers. The prompt includes the
assigned row requirements, claims, captured citations and related findings even
in compact or summary-only contexts. Reviewers keep the no-execution policy.

These verdicts accept capture evidence only. They cannot supply complete code
approval, open the secondary panel, satisfy a required code sweep, clear machine
obligations or settle unrelated findings. Invalid or unknown durable scope fails
closed. Published matching acceptance survives restart and identical evidence;
changed claims, citations or governing inputs require fresh acceptance. Private
unpublished checkpoints never count. Existing code approval remains a separate
exact-head gate before CI qualification or merge.

Operator `--pr-review-force-full`, missing code approvals, uncertain ownership,
changed code heads and unrelated code findings retain ordinary policy review.
Partial or failed captures preserve unresolved evidence barriers and the existing
capture-attempt limits. This behavior adds no flag or plan-review mode.

## GitHub PR head lags its tracked branch

A GitHub PR-head desync diagnostic reports the full PR-record SHA A, descendant
branch tip B and actual head repository/ref after three observations two seconds
apart. Review, qualification and merge stop. Verification failures instead mean
that GitHub could not provide coherent, valid observations; they are never
reported as unchanged coder progress.

Recheck current remote PR and branch state first: lag may have cleared. If it
persists, preserve B under a safe reference and verify remote state before an
operator force-pushes the tracked branch back to A, then normally fast-forward
re-pushes saved B. This is a manual recovery requiring preservation of the work.
Rerun only once the PR record and tracked branch agree. agent-loop never performs
this repair or treats B as the authoritative PR head.

For an authenticated issue-created managed PR, this rewind invalidates managed
continuity; normal stop cleanup may remove the managed label. Resume using fresh
issue-scoped authorization (`--managed-ci-fresh --managed-ci-issue N`) with the
authenticated owning issue N. Without authenticated origin/scope, this advice is
conditional and N must not be guessed. Ordinary PRs need no managed flags.
Source-managed and adopted PRs retain their existing origin-specific recovery;
issue-created/source-managed suppression and adopted-label release are unchanged.

### Risk-matrix execution ownership

Before publication, fresh plans, full revisions, and assembled semantic revisions
validate matrix owners against their own execution recommendation. Invalid owners
return to the planner through bounded deterministic correction, without publication
or envelope normalization changing the topology. Exhaustion identifies ownership validation
and preserves the diagnostic for the next invocation.

Published unapproved plans are checked before review as well. An ownership failure
skips fresh reviewer calls and reviewer-only phase advancement, and sends the
diagnostic and existing review obligations directly to planner correction. No new
approvals are published for that invalid candidate, so interruption or correction
exhaustion cannot turn it into an approved shortcut on rerun. At the round limit,
raise `--max-rounds` and rerun to continue correction. Historical completely approved
plans retain their approval reuse and post-approval guard.

Human-only checks in staged plans use a `human-action` child stage and its actual
stage id. One-shot checks use `one-shot` with exact-head human evidence at the final
head through the existing evidence and reviewer mechanisms. Roles and person names
belong in descriptive context, not execution owners.

Completely approved resumes retain approval reuse and the post-approval ownership
guards. To correct an invalid approved plan, post a new signed human requirement
requesting a corrected plan, then rerun. The reopened plan enters the unapproved
round-start correction path. An ordinary issue edit or rerun alone does not retire
approvals. Compatible legacy plans without recommendations keep their existing route.


## Internal image reviewer transport (library only)

Issue #1794 supplies the internal transport APIs used by the opt-in
[visual defect review](#visual-defect-review) lifecycle. For library callers, first
call `review_images_capabilities.preflight_images(config, selection)` with one
configured named or legacy reviewer; omission requires the configured primary.
The immutable reviewer invocation view fixes model, effort, permissions and
containment. All model-chain entries must have a concrete admitted contract.
Local executable/version probes make no paid call. Unknown versions, aliases,
backends, binaries and passthrough overrides refuse before model dispatch.

Consume a capture `SnapshotSet` with
`review_images_transport.acquire_images(snapshot, capability, head_sha=...,
config_digest=..., snapshot_digest=...)` inside its context manager. It validates
and owns duplicated sealed read-only descriptors; the capture caller may close
its original handles. It never reopens manifest paths. Use
`review_images_prompts.build_visual_prompt(inputs, diff)` to construct a bounded,
untrusted-content-aware visible-defects prompt. Pass optional `image_inputs` to
`agents.registry.run_agent_result` or the validated turn, with role `reviewer` and
an explicit bounded timeout at most 1800 seconds. No session resume is permitted.
Both direct and validated calls close their acquired descriptors on every exit.

The catalog currently admits concrete Codex 0.166.0 / `gpt-6.1-sol`, Codex
0.168.0 / `gpt-6.1-sol` and `gpt-6.2-sol`, and Claude 2.1.316 /
`claude-sonnet-4-6` executable contracts, including executable hashes. Versions
and models are exact, with no alias or minimum-version expansion. The Codex
proof also requires the session record's `cli_version` to equal the release
bound to the sealed acquisition's contract.
Inputs are bounded PNGs at most 768 pixels per dimension and 2 MiB each.
Claude receives structured base64 blocks without new filesystem grants; Codex's
native loader receives exact owned parent descriptor paths without expanding
agent-shell permissions. Claude image turns disable user/project settings and
preserve the sandboxed reviewer tool grant exactly once. Actual tool use is
rejected. Changed or unobservable inventories fail closed.

Model identity is CLI-record evidence, not provider attestation. Codex uses the
current-turn session record behind `_detect_codex_model`; Claude uses current-turn
reported `model`/`modelUsage` events, including fresh-session init metadata. Codex
checks all current-turn and fresh-session metadata containers. Reasoning/thinking
is permitted without tool use; only final generated text becomes the result.
Any differing model, or no current-turn model,
makes an image turn unsuccessful. Configured-model labels alone are insufficient.
A server-side substitution the CLI does not record is an accepted limitation,
as for text review today. This does not weaken independent actual-request image
proof: clean final text or an acknowledgement alone cannot establish delivery.

All image acceptance, including timeout/nonzero completion and deterministic text
envelope normalization, requires original immutable proof. Normalization receives only generated
text and retains the original frozen proof out of band; it cannot reassess images.
No semantic re-ask, completion resume, provider fallback or post-submission replay
is supported. Uncertain completion remains unsuccessful. Text-only calls retain
their existing warning and recovery behavior. No screenshot clearance, code
approval or scheduler authority is introduced by the transport itself. The
visual lifecycle below handles scoped findings and durable per-head dispatch;
requester-owned screenshot coverage is described below; operator rollout remains deferred under #1796.

Pinned-release conformance is opt-in: set `IMAGE_CONTRACT_CODEX` and
`IMAGE_CONTRACT_CLAUDE` to the pinned executables, then run
`agent-loop run-tests --timeout-seconds 240 -- python -m pytest -q -p no:cacheprovider -n 0 tests/test_review_images_transport.py --run-image-cli-contract -m image_cli_contract`.
The harness requires Linux bubblewrap network isolation, inert credentials and
isolated configuration, runs production preflight and adapters with real role
permissions in both modes, exercises reasoning and multiple messages, inspects
actual loopback-only model requests and refuses
missing prerequisites rather than skipping. Each case is parametrized over every
model the catalog admits for its provider, and the harness takes that model as
an argument. One run qualifies the single release named by
`IMAGE_CONTRACT_<PROVIDER>`, and a model with no contract for that release fails
explicitly instead of skipping. To qualify Codex alone, add `-k codex`. Default collection deselects this
marker before managed sharding, including direct file selection. Replay tests
remain in ordinary CI. See `tests/fixtures/review_images/README.md` for provenance.

## Visual defect review

This experimental first slice of #1795 works within one uninterrupted issue or
PR invocation. It is **not ready for rollout until #1795 and #1796 finish**.
It requires the existing Linux capture isolation and pinned image CLI admission;
it does not launch a browser or select a different model automatically.

| Option | Default / meaning |
| --- | --- |
| `--review-images-cmd COMMAND` | Operator-owned capture command; required when globs enable capture |
| `--review-images-paths GLOB` | Repeatable literal Git-path glob; no globs disables all image activity |
| `--review-images-seat SEAT` | Exactly one configured reviewer; omission requires an explicit primary |
| `--review-images-runtime-grant PATH` | Repeatable absolute offline runtime grant; nonempty when enabled |
| `--review-images-timeout SECONDS` | Capture only, 300 seconds; positive finite, maximum 1800 |
| `--review-images-max-images N` | 16 logical entries; positive integer, maximum 16 |
| `--review-images-max-bytes N` | 67108864 aggregate referenced PNG bytes, including baselines; positive integer, maximum 67108864 |
| `--review-images-max-pixels N` | 64000000 aggregate referenced pixels, including baselines; positive integer, maximum 64000000 |

**Run-time opt-in (#2070).** Visual review runs only in an invocation that
supplies at least one of the eight `--review-images-*` options above. Any one
option opts in, even at its default value (for example
`--review-images-timeout 300`). With none of them, the PR loop runs no visual
lifecycle code. Visual records become plain prose before decoding, so it does
not read, authenticate, validate or write visual lifecycle records. It leaves old visual records and carried visual findings out
of the ledger, deferred follow-ups and finding history, and never stops on
malformed or unresolved visual metadata. Item IDs used by recorded visual
findings stay reserved. Requester screenshot obligations stay authenticated and
pending. An opted-in invocation keeps the full contract below, and the globs
still decide whether capture runs.

The visual reviewer has a separate fixed **300-second acquisition timeout**,
independent of capture and ordinary reviewer timeouts. Each PNG remains bounded
by 768 pixels per dimension and 2 MiB. Viewport metadata may describe a larger
original viewport (up to 16000 per dimension).

Grants come only from the operator's CLI settings, never repository content,
manifest data, agent output or dependency discovery. Explicitly cover the
worker's `/usr/bin/python3`, the `/bin/sh` target, Python stdlib/extensions,
native loader/libraries and capture assets. Grant only root-owned, nonwritable,
canonical system runtime paths without overlapping grants. Validator mounts are
narrowed from the same allowlist; missing dependencies or isolation prerequisites
produce failed evidence without broadening mounts or weakening isolation.

Added, modified, renamed (both names) and deleted paths participate without
filesystem existence checks. Complete, stable changed-file listings are required.
A matching head receives at most one durable assessment, after bounded
CI-start observation. Ordinary CI need not finish; absent/unavailable CI is
diagnosed, and managed final CI remains approval-gated. Capture uses the immutable
head, and the prompt contains sealed images, manifest and a bounded pinned diff.

Only verified delivery of every image can produce a visual verdict. Visible
findings use stable normal blocking, same-PR and future follow-up rules; they
supply no code approval, panel opening, sweep completion, requester screenshot
clearance, CI qualification or merge permission. An image-less code turn cannot
clear a visual finding, even when performed by the same seat. Capture, transport,
validation and reviewer failures are failed evidence; ordinary review continues.
Cancellation propagates after resource cleanup; unconfirmed cleanup stops work.

A carried visual blocker that cannot obtain a verified disposition preserves its
ID and owner obligation and routes to a human decision after permitted ordinary
work, before merge or another futile coder turn. This includes a coder dispute
or nothing-to-change result at an unchanged head whose visual attempt is spent.
It also includes a successful pass by a different visual seat that cannot
disposition the carried blocker; the stop names the owner and current seat.
A fresh successful visual pass or explicit human resolution is required.
The invocation-local guard suppresses repeated pre-intent work at the same head.
Restart may retry capture only when no durable intent exists. An authenticated,
verified intent is written before model launch; a crash before or after launch
leaves the head spent, with unknown completion and no inferred acceptance.
Verified results recover without another coder opportunity. Unresolved visual
blockers then require a new head with changed images and explicit dispositions,
or an explicit human decision.

Every new eligible head is freshly captured. Equal image content, relevant
metadata and operator settings under the same complete reviewer contract may
reuse only the latest authenticated successful assessment or its validated skip
chain. The skip records the new head's capture and original result provenance;
it preserves findings and owner shares, including blockers raised by the source.
It grants no dispositions, coder opportunity, code approval or screenshot credit.
Changed contracts, uncovered owner shares, invalid provenance and failed/unknown
attempts cannot supply reuse. Malformed current-head lifecycle history or
incomplete authentication stops applicable visual review for a human; foreign
records grant no authority. Older-head lifecycle corruption disables reuse while
allowing normal admission of a new unspent head. Shared transport decode failures
and missing sidecars retain their existing run-wide stop in every mode.
Disabled, dry-run and nonmatching heads gain no new lifecycle corruption stop;
freeze and qualification recovery never open execution merely because images
were enabled on rerun. Requester coverage and separate usage reporting extend this lifecycle below;
browser scripts, live cost measurement and rollout belong to #1796.


### Requester-owned screenshot coverage

The existing image options and defaults above are unchanged. No globs means the
feature remains disabled, including typed screenshot authority. With image review
enabled, ordinary full and compact reviewers may emit `screenshot_requests`:

```json
[{"request_id":"mobile-home","kind":"screenshot","description":"Show the mobile home view"}]
```

Each list has at most 16 entries. Request IDs are at most 128 characters and
descriptions at most 4096 bytes. Identity binds repository, PR, originating seat
and request ID; model, effort and board contracts are provenance rather than
identity. Reusing an ID with a changed description is refused. A different view
needs a new ID. Duplicate typed, legacy and finding concerns are refused. Legacy
`exact_head_evidence_requests` strings remain human-only and are never converted.
Matrix evidence-only turns and the visible-defects assessment cannot create typed
requests or acceptances.

An authenticated successful assessment (including one reporting visible defects)
can establish coverage for unrelated requested views. This never clears its
visible findings. A compatible digest skip needs a fresh head-bound coverage
attachment; it never inherits screenshot clearance. Reports lacking an attachment,
verified delivery, validated lineage or available private artifacts cannot clear
screenshots. The prompt exposes escaped assessment/head/snapshot bindings, image
IDs and viewport/locale/state metadata, with a fixed 48 KiB aggregate ceiling.
It exposes neither host paths nor image payloads. Overflow refuses context rather
than truncating authority bindings.

An ordinary requesting reviewer can explicitly accept a view using
`screenshot_coverage_acceptances`:

```json
[{"request_id":"mobile-home","assessment_id":"<report assessment ID>","head_sha":"<exact head>","snapshot_digest":"<report snapshot digest>","image_ids":["mobile-home"]}]
```

Bindings must equal the available current-head report, and image IDs must be a
nonempty unique subset of that manifest. A clean image verdict, free text or the
absence of findings is never requester acceptance. Missing views and requests
requiring direct inspection remain pending. Ordinary acceptance uses ordinary
review usage accounting.

At the existing evidence gates, after machine checks and any required response
to new signed input, the loop can batch pending requests into a dedicated
text-only requester turn. Paused requesters and carried code approvers can
participate without a code review or panel opening. If a requester left the board,
every current-board reviewer must vote. An unavailable voter keeps coverage open.
Each seat has one dedicated attempt per repository/PR/head, and each request/voter
assignment is spent at reservation. Contract changes, late requests, timeouts,
invalid output, uncertain completion and restart cannot reset that budget. Late
requests need an already-required ordinary requester review, human evidence or a
new head. The dedicated acquisition timeout is 300 seconds. Decisions require the original
per-acquisition response artifact; stdout diagnostics cannot supply them. No retries, fallback,
completion recovery or second image assessment are introduced.

The loop writes and reads back coverage intent before acquisition, and outcome
and resolution receipts afterward. Full satisfaction writes a verified coverage
release, retaining signed baselines and budgets, then resumes actual same-head
CI/qualification/finalization with valid code reviews. Partial coverage and mixed
human obligations retain the freeze. Failing machine gates precede new coverage
spend. Coverage supplies no code, panel, sweep, managed-CI, merge, signed-human or
risk-matrix authority.

A private host-local coverage-evidence cache under the tool scratch root retains
bounded sealed screenshot/baseline bytes after disposable capture cleanup. Cache
names are generated; writes are exclusive and no-follow; permissions are private;
reads accept bounded regular files and recompute digests. An inventory is published
only after all artifacts exist. Authenticated GitHub attachments are authority;
private files alone are not. Missing or corrupt artifacts reopen coverage without
repeating image or dedicated acquisitions. Retain the cache when resuming on the
same host. No automatic garbage collection is performed. Cross-host execution
retains the existing single-writer constraint and cannot assume local availability.
Publication uncertainty permits original-outcome publication recovery only.
Normalization preserves the presence and complete decoded values of both typed fields,
including list order, and cannot invent acceptance. Dedicated output is a strict
versioned decision set with no code verdicts, findings or requests.

Usage summaries have a separate visual line and JSON groups for image assessment
and text-only requester coverage. Actual acquisitions account once at validation,
including proof/validation failures and interrupted calls. Bounded provider usage
is preferred; otherwise text estimates are labeled and omit unknown image payload
cost. Unreported interrupted usage stays unknown. Spawn failures invent no tokens.
Preflight, capture, digest skips and publication-only replay create no provider
charge. Accounting never establishes delivery or screenshot acceptance. External
capture scripts, live cost measurement and automatic target rollout remain outside
this stage.

## Required post-merge obligations

Use `post_merge_obligations` in a PR review for required evidence that can only
exist after merge and deploy. Each declaration supplies `requirement`,
`rationale`, `owner` and `tracker_url`. The owner is non-empty free text; the
loop does not validate accounts or assign issues. The tracker must already be
an open issue in the same repository, outside the PR's closing issue set.
Manually create or select a tracker before retrying a rejected request. The loop
never creates, closes, reopens or assigns trackers.

An existing evidence request can be rescheduled by its resolution owners using
the same fields plus `target_kind: "evidence-item"`, its exact `target_id`, and
`source_requirement_text` equal to the full requirement. Every resolution owner
must consent to the identical payload. If an owner has left the board, the
complete current board must consent. Scheduling changes timing; it never
certifies fulfillment or turns required work into an optional future follow-up.

A configured trusted operator can schedule evidence, converted risk rows or
signed requirement timing by posting exactly one fenced JSON block labeled
`post-merge-schedule` in a signed PR comment. The live comment must match both
the configured login and numeric actor ID. For example (replace the identity
with the exact target printed by the freeze notice):

````markdown
```post-merge-schedule
{
  "obligations": [{
    "target_kind": "evidence-item",
    "target_id": "EXACT_TARGET_FROM_FREEZE_NOTICE",
    "source_requirement_text": "Verify production alert firing.",
    "requirement": "Verify production alert firing.",
    "rationale": "Production deploys merged main only.",
    "owner": "Operations on call",
    "tracker_url": "https://github.com/OWNER/REPO/issues/123"
  }]
}
```
-- Human Reviewer
````

Converted rows use `target_kind: "converted-row"`, the row ID as `target_id`,
and the exact approved `matrix_identity`. Signed requirements use
`target_kind: "signed-requirement"` and their full requirement ID and text.
Reviewers and response normalization cannot manufacture operator authority. A comment
saying “the operator approved this” is rejected as authority, as are unverified
signatures, duplicate keys or targets, multiple scheduling blocks, unknown
fields, stale identities, mismatched full text, and missing or ineligible
trackers. The complete operator block is validated before any transition.
Surrounding signed instruction prose remains a separate requirement.

Rejected requests retain their pre-merge barriers and show a target-bound
reason and remedy in reviewer context and stop/freeze output. Supply an eligible
tracker and owner through an authorized request and rerun. CI, conflict,
migration and acknowledgement gates cannot be scheduled. New code approval and
CI always bind to the final head. Admitted scheduling survives head changes and
restart; changing its requirement, owner or destination requires new admission.

Admission is published durably on the PR before it changes blocker eligibility.
After confirmed merge, the loop publishes authenticated tracking comments with
the source PR, obligation identity, requirement, owner, provenance, merged head
and merge commit. `scheduled`, `tracking-pending` and `tracked` describe timing
and publication, never evidence fulfillment. A tracker closed after admission
retains its obligation and produces a diagnostic; it is never reopened.

For manual merges, deleted branches, interrupted publication or
merged-but-tracking-pending failures, run:

```bash
agent-loop pr 77 --repo OWNER/REPO --reconcile-post-merge-obligations
```

This completion-only mode requires a confirmed merged PR and authenticated
admission history. It performs no branch-tip reads, worktree setup, agent turns,
CI dispatch or merge attempts. Open and closed-unmerged PRs are rejected, and
execution options cannot be combined with this mode. `--dry-run` reads history
and reports missing publication without writing. Normal PR entry continues to
reject merged PRs. Repeated reconciliation verifies existing authenticated
records and retries missing work; ambiguous writes are read back before retry.
Publication failures report that merge succeeded with tracking still pending
and the recovery command. The loop never rolls back a merge or claims that
publication fulfilled the obligation.
