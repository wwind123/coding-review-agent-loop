# System boundaries and components

What agent-loop controls and what it delegates to agent CLIs, Git and GitHub; how the sandboxed permission mode and the read-only inspector enforce the role split; and the full per-module ownership table behind the root component map, including the `orchestrator.py` re-export facade and its acyclic module chain.

Source paths: `src/coding_review_agent_loop/agent_permissions.py`, `src/coding_review_agent_loop/inspect_tool.py`, `src/coding_review_agent_loop/orchestrator.py`, `src/coding_review_agent_loop/`, `tests/test_orchestrator_split.py`, `tests/conftest.py`.

## System Boundaries

```mermaid
flowchart LR
    User[Operator] --> CLI[CLI and configuration]
    CLI --> Orch[Lifecycle orchestrator]
    Orch --> Context[Prompts and advisory memory]
    Context --> Backends[Agent backend adapters]
    Backends --> Runner[Subprocess runner and containment]
    Runner --> Agents[Claude / Codex / Antigravity / Gemini CLIs]
    Agents --> Checkout[(Assigned Git checkouts)]
    Agents --> Response[Response files and output]
    Response --> Validate[Acquisition and protocol validation]
    Validate --> Orch
    Orch --> State[Review ledger and resume metadata]
    State --> GH[GitHub operations via gh]
    Orch --> CI[CI qualification and merge gates]
    CI --> GH
    GH <--> Remote[(GitHub issues / PRs / comments / checks)]
    Orch --> Local[(Logs / salvage / usage / test evidence)]
```

- The operator supplies roles, model/effort overrides, permissions, workdirs,
  and execution limits. Agents use their own CLI authentication and quotas.
- The coder can edit and test the assigned repository, commit, push, and create
  a PR. The orchestrator validates the reported result and owns normal review
  publication, handoff, scheduling, and finalization.
- Reviewers are instructed to inspect the verified checkout without modifying
  code or running tests. In `default` and `dangerous` permission modes this is
  a command policy, not a universal read-only filesystem sandbox; actual
  enforcement depends on backend permissions and the execution environment.
- `--agent-permissions sandboxed` (`agent_permissions.py`) turns the role split
  into CLI-enforced permission classes built per invocation: only the exact
  `coder` role gets the coder grant (Claude only; a committing Codex coder is
  rejected because its sandbox keeps `.git` read-only), and every other or
  missing role fails closed to read-only. Claude non-coders run with
  `--restricted`, writes limited to the turn's own response directory, and a single shell
  grant, `agent-loop inspect`; Codex non-coders run in the read-only sandbox,
  with no network, and the Codex CLI writes their response. Gemini and
  Antigravity, and every pass-through `--<agent>-arg`, are rejected at config
  time, with a `run_agent_result` guard as backstop.
- The sandboxed response root is a physically validated boundary: created as
  private, non-symlink components, checked not to overlap any agent checkout in
  either direction, and re-verified (components, checkout identities, overlap)
  immediately before every sandboxed spawn. The per-invocation file is
  `response.md` (exactly 0600) inside a fresh, exclusively created per-turn
  directory (exactly 0700); neither is ever followed through a symlink. Every
  sandboxed Claude `--add-dir` and response-path Write/Edit rule names only that
  per-turn directory, never the shared root or a peer's directory. The
  re-verification re-modes an ancestor that regained the owner read bit and
  refuses one that gained group or other bits.
- Reviewers judge independently, so peer responses are not discoverable by
  listing (#1560). In every permission mode each agent turn writes into its own
  `turn-<uuid4 hex>` directory (0700), and the shared ancestors (`responses/`,
  `<repo>/` and every provider or seat directory) are mode 0300: writable and
  searchable by the owner, never listable. Before any agent of an invocation
  spawns, and again at each review-round start, every immediate child of the
  repo response root (including seats this run does not configure and
  directories older versions created) is re-moded to 0300; a child still
  listable afterwards, judged from inode mode bits and ownership rather than
  `os.access`, refuses the launch. Every backend invocation runs through
  `run_agent_result`, which scopes its per-turn directories: inside a validated
  agent turn they are removed once acceptance, re-asks, completion recovery and
  diagnostics are done with them, and a direct invocation (evidence
  correction, semantic dedupe) removes its own once the backend has captured
  the response text; a cleanup failure is only logged. Legacy flat response
  files stay readable by known path but are hidden, not swept. Gemini's
  git-dir response root (`<git dir>/agent-loop/responses/`) gets the same
  hardening, except that its git-owned parent keeps its mode; before worktree
  removal, `git worktree prune` of an orphaned admin directory, or any
  recursive deletion of a directory an agent ran in (a stale checkout or store,
  the semantic-dedupe isolated workdir), agent-loop restores owner access on
  that tree (`remove_checkout_tree`) so the recursive delete can list it. Residual: mode bits stop incidental discovery (`ls ..`,
  `find`, globbing) by a same-UID agent, not a deliberate one that re-modes the
  ancestors, and give no protection under euid 0, where a run proceeds with one
  warning; real isolation needs an OS-level filesystem sandbox.
- Operators can explicitly call `agent_permissions.release_unlistable_tree` on
  a trusted stopped tree before separate deletion (see the CLI guide). All
  writers must have stopped: completed and interrupted runs can leave shared
  ancestors non-listable, and normal exit never releases those ancestors
  automatically because another invocation may still use them. Release is
  best-effort, restores owner access to real owned directories without following
  symlinks, and preserves files and evidence. Tests wrap `tmp_path` so dependent
  resource finalizers finish before restoration and an independent verification
  walk reports path-specific teardown failures. Pure PR stop diagnostics and
  reconciliation-disposition indexing live in `pr_loop_support.py`, re-exported
  from `pr_loop.py` to preserve existing imports.
- `agent-loop inspect` (`inspect_tool.py`, standard library only) is the
  read-only git/gh boundary for Claude non-coders. Its argument allowlist,
  forced git config, closed environment allowlist with a `PATH` built from the
  startup-pinned git and gh directories, and repository-config compatibility gate stop
  inherited environment, `PATH` entries, coder-controlled git config
  (filters, diff drivers, gpg programs, includes, aliases, hooks, trace
  targets), and `.gitattributes` from making an inspection run a program or
  write a file. Submodule recursion is forced off (`--ignore-submodules=all`
  plus `-c` overrides), because a populated submodule's own local config lies
  outside the gate. The Git child also enters the command-time execution
  boundary described in [execution and concurrency](execution-and-concurrency.md). agent-loop's own workdir snapshot around a sandboxed
  Claude turn uses the same pinned, gated, hardened git, so it cannot run
  coder-planted config either. Its interpreter (`-I`), package files, and the pinned git and
  gh are fingerprinted at startup and re-verified before each read-only Claude
  spawn; a mismatch is reported as agent-unavailable without spawning.
- Residual: sandboxed coders run tests and `git` (including their own hooks,
  aliases, and checkout-local binaries) as the same OS user. The mode prevents
  accidental and prompt-driven checkout mutation by non-coders and detects or
  refuses between-turn tampering with inspector code, pinned binaries, git
  configuration, and the response root; it is not OS-level isolation from a
  deliberately hostile coder, which could, for example, write to a
  user-writable directory holding a pinned binary between the check and the
  turn. In `default` mode command policy remains the only control.
- Model responses propose verdicts and actions. They are not authoritative Git
  state, CI results, or permission grants.
- The tool publishes reviews as PR conversation comments, not native GitHub
  approving reviews. Model signatures do not create separate GitHub identities
  or satisfy native required-review branch protection.

## Component Map

Source paths below are relative to
[`src/coding_review_agent_loop/`](../../src/coding_review_agent_loop/).

| Responsibility | Main source files | Boundary |
| --- | --- | --- |
| Entry points and effective configuration | `cli.py`, `config.py` | Parse modes; resolve role-specific models, effort, base, and policy before invocation. |
| Lifecycle facade | `orchestrator.py` | Import/re-export facade only: a docstring plus import statements that keep the historical `coding_review_agent_loop.orchestrator` surface (used by `cli.py` and tests) bound to the owning modules below; it defines nothing itself. Together with the rows below it composes planning, implementation, review, recovery, and finalization; control decisions are never delegated to free-form agent prose. |
| Agent failure classification | `agent_failure.py`, `reset_parsing.py` | Validated agent response types, rate-limit reset parsing (the pure parsers live in the stdlib-only leaf module `reset_parsing.py`, which `agent_failure` re-exports and `transient` imports, so `transient` never imports `agent_failure`), transient/unsupported-model classification, structured-candidate recovery, and failed-run diagnostics. |
| Architecture-impact contract | `architecture_contract.py` | Prompt-architecture freezing, PR architecture identity revalidation, and accepted-candidate carriers for the architecture-impact contract. A reviewer whose `architecture_impact.status` is the sole defect in the assessment (absent, null, blank, non-string, or out of enum) is re-asked once with the frozen prompt and session through the single re-ask slot shared with the carried-disposition re-ask, outside retries and Antigravity fallback. After exhaustion the turn fails as a reviewer failure; no further re-ask runs. |
| Validated agent turn | `validated_agent.py`, `quota_wait.py` | Run telemetry and usage contexts, same-agent re-asks, completion recovery, and the validated agent turn shared by every role. `quota_wait.py` holds the opt-in run-scoped quota reset wait budget, the interruptible wait and its waiter registry, and the CLI SIGTERM hook. |
| Response validation | `response_validation.py` | Coder and plan response validators, human-requirement checks, and post-PR test/observation validation. |
| Panel evidence | `panel_evidence.py` | PR/plan panel evidence, board-amendment notes, plan primary streak, and plan-growth gates. |
| PR head observation | `pr_head_sync.py` | Read-only PR/REST/branch coherence, bounded convergence, strict descendant classification and operator recovery; never grants authority or mutates branches. |
| Evidence stall | `evidence_stall.py` | Pure evidence-only stall classification: derives the unsatisfied risk-matrix rows from persisted canonical evidence bound to the head and approved matrix identity, classifies a review round (closed reason set), and walks the K-round window; it performs no I/O. The dispatch-path decision and stop message live in `pr_loop_support.py`. |
| Evidence conversion | `evidence_conversion.py` | Pure risk-matrix evidence conversion: decodes the per-attempt capture classification, decides automatic conversion from N consecutive capture-limited attempts paired with their review snapshots, validates operator row lists, encodes and strictly decodes the conversion audit, and reconciles converted obligations to the live head (restore from audit, reopen, tool supersession). It performs no I/O; the dispatch-path conversion, operator path, reference minting and authenticated comment access live in `pr_loop_support.py`. |
| Census-only stop | `pr_census_stop.py` | Census-only evidence stop (#2229): when every unsatisfied risk-matrix row at the head's only substantive diagnostic is `census-limited-execution` and the evidence-only ledger and an authoritative clean board qualify, it builds the exit-4 human decision naming the escaped processes and suggested `--fixture-foreign-scope`, at the first qualifying review and independent of `--pr-human-evidence`; it also renders the coder prompt's census section from the persisted head-bound coder record. A predicate error is logged and keeps today's path. It is outside the orchestrator split registry, is imported only by `pr_loop.py` and never imports `pr_loop` or `pr_loop_decisions`. |
| Review step-back | `review_step_back.py` | Pure, history-derived step-back bookkeeping: classifies each primary review from its historical record as `new-finding`, `repeat-only`, or `approved`; derives the trigger streak and replays the plan step-back episodes from review records alone (never from `step_back_entries`; #2098); derives the episode anchor (dissolved items and trade-offs from the step-back candidate record) with the planner and reviewer anchor blocks and the declaration-based list of reintroduced dissolved items, and renders the step-back planner guidance and the step-back reviewer notice; step-back never stops a run. It also derives the growth-independent plan sweep streak through the counted-review walk it shares with the step-back, the shared sweep/export eligibility filter, the sweep request text, and each reviewer's previous-plan provenance baseline (#1505) with its tiered form selector (`select_provenance_baseline`: unified diff, sentence-level compact diff, full previous plan as baseline data, or unavailable, under a plan-relative diff budget and the `--plan-provenance-baseline-max-chars` hard budget; #1516). For the PR fix loop it also projects finding locations, maps anchors across heads from supplied diff text (`SHIFTED`/`REWRITTEN`/`UNMAPPABLE`), clusters findings, applies the shared `in_cluster` membership rule, derives non-overlapping step-back trigger rounds from review records alone (never from recorded entries), and renders the coder step-back and reviewer sweep text; the git reads happen in `pr_loop_support.py`. It performs no I/O. |
| No-progress detector | `no_progress.py` | Pure, record-derived no-progress stop (#2097, #2098): derives one observation (head, blocking IDs) per completed PR round from the coder record that follows it, and one (plan subject, blocking IDs) per completed planning round from the planner record that follows it, with window breaks, issue-digest and requirement binding and the reset floor, decides when the K most recent contiguous completed rounds and the live candidate agree, decides evidence-stall deferral, and renders the single exit-4 message with optional route and diagnostic sections. Fresh reads, PR-size measurement and the two PR loop sites live in `pr_loop_support.py`; the plan site lives in `plan_first_loop.py`. It performs no I/O. |
| Finding history | `finding_history.py` | Advisory, bounded per-run history of earlier rounds' findings (resolved ones included, each with its `path:line` references; CI failures as instances keyed by obligation identity plus failed head) and the agent's own previous fixes. A per-loop in-memory `FindingHistoryLedger` is seeded once from round records the loop already extracted (deferral outcomes replayed read-only by `round_state.canonical_history_item_outcomes`) and updated from the authoritative post-reconciliation ledger; status is never inferred from historical votes. Renders the standing proactive-generalization guidance (always present) plus at most 6 rounds / 6000 characters of history into every planner revision prompt and coder fix prompt (not the merge-conflict prompt), before any step-back text, and logs a declared `Generalization:` tagged proactive or step-back-directed. A failure inside the history degrades to an unavailable notice, never a stop; it performs no I/O and persists nothing. |
| Review rounds | `review_rounds.py` | Review outcome classification, round-ledger helpers, parallel reviewer-turn launch, spool replay, and the partial-round invariant that signals round closure. |
| Round closure writer | `round_closure_writer.py` | Round-wide closed-incomplete decision, the record writer, the shared published-review reconstruction and minting helpers, and the closure and read-failure signals (#2064). |
| Discuss loop | `discuss_loop.py` | The discuss mode entry point and its consensus and split-proposal analyzers. |
| Execution policy | `execution_policy.py` | Execution-policy resolution, child routing and provenance, staged reporting, typed plan-stage extraction, and fresh-topology preflights. |
| Execution retirement | `execution_retirement.py` | Complete terminal-work inventory, current-plan ownership partition and invocation-scoped history routing; covered by [retirement regressions](../../tests/test_execution_decision_retirement.py). |
| Child plan binding | `child_plan_binding.py` | Inherited-matrix replan state, child-plan rebind and supersession, and structured plan-round assembly. |
| PR loop support | `pr_loop_support.py` | Exact-head merge proof, finalization, evidence freeze, qualification snapshot, and PR transition observation; evidence conversion and signed-evidence references, read through the one authenticated comment accessor `authenticated_pr_comments`. |
| PR loop decisions | `pr_loop_decisions.py` | Pure reviewer prelaunch classification, round-ledger settlement and CI plumbing routing, rerun-budget decisions and observation formatting; explicitly re-exported by `pr_loop.py`. |
| PR review loop | `pr_loop.py` | The PR review loop entry point (`run_pr_loop`), patch-sensitive lifecycle callers and effectful managed-plumbing routing. The decision-helper extraction preserves execution, persistence and trust contracts. |
| Approved-plan implementation | `issue_implementation.py` | Approved-plan implementation handoff and plan decomposition. |
| Plan-first loop | `plan_first_loop.py`, `plan_execution.py` | Candidate review and scoped board stamps in the driver; approved-plan execution and child dispatch in a separate owner, with recursive planning passed as a callback. |
| Issue and task loops | `issue_loop.py` | The issue and task loop entry points. |
| Checkout identity | `workdirs.py`, `workdir_guard.py`, `workdir_claims.py`, `checkout_verification.py` | Prepare assigned checkouts and validate repository/head and reported test locations. `workdir_claims.py` holds a run-scoped cross-process claim on each required checkout (plus a claim probe and run-end finalizers); cleanup and reset happen only under this run's claim. `worktree_link_integrity.py` persists bounded shared-source baselines and stale health, gating startup and checked turns with operator setup recovery. `run_worktrees.py` creates, prunes and removes the per-run worktrees over the shared store. `checkout_verification.py` is the in-process pre-turn gate: it verifies that an assigned checkout still matches what agent-loop last left in it. |
| Agent-facing context | `prompts.py`, `prompt_support.py`, `prompt_context.py`, `memory.py` | `prompt_context.py` renders issue/plan/human/feedback context; `prompts.py` builds role-specific agent prompts and retains matrix-budget guidance; `prompt_support.py` owns shared context types and architecture, memory, runtime/test, workdir, human-requirement and reviewer guidance; `memory.py` supplies advisory repository orientation. |
| Provider invocation | `agents/base.py`, `agents/registry.py`, provider adapters | Translate a common invocation into backend-specific commands and return `AgentResult` with output, provenance, usage, and failure evidence. |
| Process execution | `runner.py`, `containment.py`, `agents/replacement.py`, `review_images_config.py`, `review_images_worktree.py`, `review_images_capture.py`, `review_images_isolation.py`, `review_images_host.py`, `review_images_worker.py`, `review_images_cgroup.py`, `review_images_channel.py`, `review_images_mounts.py`, `review_images_manifest.py`, `review_images_png.py` | Provide the internal exact-head capture/snapshot service; capture subprocess output, enforce supported process-tree limits, and support bounded evidence-based startup recovery. |
| Response contracts and re-asks | `protocol.py`, `protocol_common.py`, `protocol_discuss.py`, `protocol_risk.py`, `protocol_discuss_types.py`, `response_reask.py`, `response_normalization.py`, `risk_coverage_map.py` | `protocol_discuss_types.py` is a stdlib-only leaf for discussion records, constants and aliases, imported directly by discussion consumers; `protocol_common.py` owns shared scalar/list validation, envelopes, footer consumption and degradation/citation primitives; `protocol_discuss.py` owns discussion parsing and synthesis serialization and imports discussion types directly. Consumers import support and discussion symbols from their definition owners; `protocol_risk.py` owns matrix records, identities/revisions, semantic claims/gaps, citation decoding and canonical evidence derivation. `protocol.py` keeps response-composition adapters and only the risk imports those adapters use; all risk consumers import from `protocol_risk.py` directly. The sibling owners never import `protocol.py`. Validate structured responses; accept bounded semantic coverage claims; derive canonical implementation evidence after head authentication. A deterministic validation failure goes back to the same agent through `response_reask.py` (at most twice); purely mechanical normalization runs in `response_normalization.py` with no model call. `risk_coverage_map.py` is the pure, deterministic coverage-map completeness check (every enforceable row claimed or declared a gap, cited test paths are regular files in one pinned commit, declared `test_level` meets the required level), run once by the approved-plan implementation seam with a single pre-review coverage re-ask. A `plan_review`/`pr_review` response that still carries no recoverable payload of the expected kind after its same-agent re-asks is a reviewer unavailability, never a synthesized verdict; no model other than the reviewer supplies its verdict, findings, carried dispositions or `architecture_impact.status` (#2066). The derivation also records a structured per-row capture classification, and `apply_signed_evidence_references` is the only producer of `operator-signed` rows; canonical-evidence parsing refuses provenance keys unless the orchestrator supplies trusted references bound to the row, matrix and head. |
| Finding identity and scheduling | `unresolved_items.py`, `review_scheduling.py`, `plan_review_scheduling.py`, `failed_seats.py` | Carry stable findings/dispositions and decide which reviewers must inspect a head or a candidate plan. |
| Declared scope | `scope_declarations.py` | Pure extraction and rendering of operator-declared `Out of scope` / `Non-goals` heading sections from the issue body and signed human comments into a binding-scope prompt block. |
| Scheduler metadata codecs | `round_state_scheduler.py` | Own `_decode_execution_mode`, `_decode_common_scheduler_lists`, `_decode_plan_scheduler_fields`, `_decode_scheduler_fields` and the five scheduler key sets (`_SCHEDULER_METADATA_KEYS`, `_PLAN_ONLY_SCHEDULER_KEYS`, `_SCHEDULER_AUXILIARY_KEYS`, `_PLAN_SCHEDULER_METADATA_KEYS`, `_PR_ONLY_SCHEDULER_KEYS`), imported directly by their consumers. Decode PR and plan scheduler checkpoints with unchanged validation, legacy defaults and trust contracts. |
| Durable review transport | `round_state.py`, `round_metadata.py`, `round_transport.py`, `comment_rendering.py`, `issue_body_limits.py` | Split metadata types, codecs, diagnostics and board stamp contexts into `round_metadata.py`, with transcript admission and replay in `round_state.py`; import scheduler codecs directly from `round_state_scheduler.py`, persist authenticated structured plan/matrix payloads in bounded sidecars, and render readable comments from semantic data. Optional plan telemetry fields (#1505) ride the same records and are omitted when unset: `provenance` and `repeat_of` on minted review items, `plan_sweep` on the swept primary reviewer record, and the `provenance_baseline` form and size (#1516) on plan reviewer records; a malformed value decodes as absent. `issue_body_limits.py` bounds tool-created issue bodies that embed plan-derived text, shortening those sections against a pointer to the canonical source and failing with a surface- and section-specific diagnostic when a body still does not fit. Structured plan coder comments additionally have a bounded visible digest, selected only when the full comment overflows the body budget (see [Compact-on-overflow plan presentation](plan-context-and-presentation.md#compact-on-overflow-plan-presentation)). The visible coder matrix-evidence section is collapsed and, on PR coder follow-ups, projected as a delta against the previous coder round, while canonical evidence stays complete (see [Delta matrix-evidence presentation](plan-context-and-presentation.md#delta-matrix-evidence-presentation)). |
| GitHub and protocol trust | `github.py`, `github_changed_paths.py`, `github_issue_references.py`, `protocol_markers.py` | Fetch live state and perform controlled writes; separate untrusted text from tool-owned protocol records. Trusted issue-created managed-CI authorization is PR-comment-only. `protocol_markers.py` also owns the deterministic visible-label invariant for tool-owned records, and `github_issue_references.py` owns pure issue-reference parsing and evidence types, explicitly re-exported from `github.py`; GitHub I/O, authorization, provenance decisions and patched-name callers remain in `github.py`. `github.py` owns the shared write read-back verifier, which tolerates exactly one known host comment footer. Its re-exported `get_pr_changed_paths` reader enumerates bounded REST pages, checks the authoritative count and unique names, refuses the API ceiling and rechecks the head/count; unavailable results expose no partial changes. Pure image eligibility normalizes copied/changed statuses, matches both rename names and separates literal Git names from confined artifact paths: unusual nonmatches remain inert, matching unsupported paths refuse. The reader grants no dispatch or evidence authority. |
| Outcome history export | `history_export.py` | Read-only `agent-loop history export`: one versioned (`schema_version` 1) outcome row per issue, derived purely from `github.read_authenticated_protocol_comments` views of the issue and its GitHub-linked closing PRs (only the authenticated actor's comments count), the `round_metadata` decoders, and plain stop/infrastructure diagnostics recognized through render-side template constants (`PLAN_SCHEDULING_DIAGNOSTIC_TEMPLATE`, `PR_SCHEDULING_DIAGNOSTIC_TEMPLATE`, `NO_PROGRESS_PREFIX_TEXT` (`plan-no-progress` inside planning diagnostics, `pr-no-progress` after the PR lead), the legacy `PLAN_STEP_BACK_HUMAN_DECISION_PREFIX` and `PLAN_PRIMARY_STALL_PREFIX`, the CI infrastructure headlines, the `review_rounds.INCOMPLETE_PR_REVIEW_*` pieces of the incomplete-review stop, and the agent-unavailable envelope) plus discuss `failed_debaters` on round summaries and classified with the `agent_failure`/`transient` classifiers. Counts are `{value, evidence}` pairs that are `verified` only when a recognized terminal state bounds the history; `step_backs` alone may also be `not-applicable-pre-feature` with value 0 when every counted round's record comments were created and last edited before the step-back feature cutoff (`STEP_BACK_FEATURE_CUTOFF`), while a round that is neither pre-feature nor carries era evidence keeps it `unavailable`; the plan finding provenance columns, `plan_sweep_reviews` (#1505) and the `plan_baselines_*` form columns (#1516) use the `plan_rounds` evidence rule and `review_step_back.eligible_new_mandatory_items`; the run-start snapshot matches `panel_evidence.plan_issue_text_digest_for` against title/body versions rebuilt from GitHub edit history. The GitHub reads (`list_repository_issues`, `read_issue_outcome_history`) live in `github.py`; the command posts nothing, starts no agent and makes no model call. |
| Advisory issue triage | `triage.py`, `usage.py` | `agent-loop issue --triage`: deterministic route signals, leak-free same-repository retrieval over a local `history export` file (outcome complete and snapshot dated before the triage time), default backend selection (primary plan reviewer, else first codex reviewer, else first reviewer; `configured_model_for(..., role='reviewer')` unless `--triage-model`), one validated turn (`prompts.build_triage_prompt`, `response_validation.parse_triage_response`) and an issue comment carrying the orchestrator-only `AGENT_ISSUE_TRIAGE` record. `run_issue_loop` only arms a one-shot `RunUsageContext` hook at its fresh-dispatch point (never for dry runs, fresh decomposition children or existing-PR resumption); `note_agent_dispatch` claims it under `_lock`, runs it outside the lock, lets the owner thread's nested dispatch pass through, and makes sibling dispatchers wait on a completion `Event` set in a `finally`. Triage never reads or changes a routing argument, and every failure is logged and ignored. |
| Offline triage backtest | `triage_backtest.py` | Offline, report-only `agent-loop triage backtest`: reads only local `history export` files (`triage.load_triage_history`; identical duplicate rows collapse, conflicting ones are refused), derives versioned outcome labels from verified measured counts only (`human_decision_stops`, `step_backs`, `plan_rounds`, `pr_rounds`, `merged`; a `step_backs` value of 0 with `not-applicable-pre-feature` evidence also counts, no other column accepts it; gated on `outcome_complete` and complete infrastructure coverage; never `route`, `route_taken` or `terminal_states`), builds one leak-free request per labeled issue at `T = run_started_at` with `triage.retrieve_similar_issues` and `triage.extract_signals` (the target's own snapshot must be dated at or before `T`), and splits issues chronologically into calibration and holdout. The operator's provider command runs once per target without a shell, in a fresh temp directory and its own process group, with GitHub token variables removed, a timeout and stdout/stderr caps; the whole group is terminated on every exit path. Answers are a stage-2 `issue_triage` route answer (`response_validation.parse_triage_response`) or an `issue_triage_probability` answer with explicit abstain; invalid or failed calls count as abstain with a recorded reason. The report (per-route precision/recall in `abstain_excluded` and `as_deployed` views, coverage, majority baseline, hybrid confidence-threshold finding) is written atomically to `--output`; it makes no GitHub call, starts no agent and never changes routing. |
| Issue/PR association | `issue_pr_handoff.py`, `issue_pr_provenance.py`, `pr_contract.py`, `expected_closure.py`, `managed_pr.py` | Bind the intended issue set, approved plan, and canonical PR; distinguish creation, recovery, and explicit adoption. |
| CI and repository gates | `checks.py`, `ci_health.py`, `managed_ci.py`, `managed_ci_types.py`, `managed_ci_api.py`, `managed_ci_protection.py`, `managed_ci_authorization.py`, `managed_ci_recovery_commands.py`, `managed_ci_intent_validation.py`, `migrations.py`, `coder_ci_guard.py` | Interpret the check board, classify infrastructure stalls, qualify exact heads, and validate migration topology. `managed_ci_recovery_commands.py` owns pure recovery command rendering; `managed_ci_intent_validation.py` owns pure workflow-mirrored intent validation. `managed_ci_types.py` owns shared records/constants; `managed_ci_api.py` owns read probes, actor reads, label history and the single thread-local list-failure state/decorator; `managed_ci_protection.py` owns protection assessment and waiver reconciliation. Consumers import these support bindings from their owners; the driver retains only support imports used internally, plus activation, dispatch and qualification. `managed_ci_authorization.py` owns issue-created authorization formatting, chain validation, continuity publication, fresh resume, recovery and record matching; consumers import authorization and extracted helper symbols directly from their owners, and the driver retains only internally used imports. Symbol-specific import/patch guards protect this ownership. Support owners never import the driver or authorization owner. Recovery-command, intent-validation, tuple/result, reconciliation, status and failure helpers also have direct owners without compatibility-only driver exports. `coder_ci_guard.py` is the turn-scoped `gh` guard that stops managed-CI coder turns from dispatching CI before approval. |
| Optional workflow branches | `decomposition.py`, `child_topology.py`, `split_materialization.py`, `followups.py`, `semantic_dedupe.py`, `evidence_reconciliation.py` | Materialize typed child work, reconcile follow-ups, and support discussion evidence. A deterministic isolated-clone configuration defect in semantic follow-up dedupe is preflighted before publication and propagates as a run failure, while provider and environmental failures keep the deterministic fallback. The default classifier backend is Antigravity; when the selected backend CLI does not resolve on `PATH`, preflight marks the matcher unavailable and logs one skip line, and both call sites keep deterministic matching without a provider call (#1472). The Antigravity classification turn (`semantic-dedupe` role, the only isolated no-tools role since #2162) is isolated: an empty temporary directory, a no-tools `GEMINI.md`, the strict empty-allowlist settings, no response-file or footer contract, and a stdout-marker JSON answer. Its per-call timeout is resolved at use time by `effective_semantic_followup_timeout_seconds` (120 s for Antigravity, 30 s otherwise, unless set explicitly). Issue-mode filing is decided per note by code (#2208): the PR and plan parsers read optional `trigger` and `impact` filing claims on `future_followups` legacy-first (an entry today's parser accepts keeps its text byte for byte; only claim values that make it reject are dropped, with a parse degradation), record the valid ones as `filing_fields` on the minted ledger item, and round metadata persists them as an optional key that decodes fail-closed to `()`. `followups.py` partitions notes before semantic dedupe, tracker search or issue creation; a note without both claims is listed in the issue-mode summary as not filed with its reason. That includes a carried item downgraded to `future`, and a current-round repeat of one, which `response_validation` folds into the carried item. Summarize modes are unchanged. |
| Local evidence and diagnostics | `test_runtime.py`, `local_test_evidence.py`, `environment_addition.py`, `local_test_rerun.py`, `salvage.py`, `usage.py`, `tool_provenance.py`, `logging.py`, `worker_telemetry.py` | Record invocation-local test selectors and authoritative observations, preserve partial work, and account for calls without treating estimates or self-reports as verified success; `tool_provenance.py` validates the Git executable's location and reads the tool checkout only through `run_hardened_git` to record the running commit; runtime rows persist the launch triple (`wrapper_bootstrap`, `inner_exec`, `suite_start`) as diagnostics beside `launch_integrity`; launched run-tests observations whose suite start stayed `unknown` may also persist a diagnostic-only, closed-set `suite_start_reason` (`unrecognized-launcher` or `probe-unavailable`) that selects operator wording and never decides admission or citability; `worker_telemetry.py` appends a disposable host-scoped worker-reservation log whose broker-lane attribution comes from the runner while standalone `run-tests` attribution is self-reported. `lifecycle_probe.py` and the `_agent_loop_lifecycle_probe` pytest plugin (beside the worker-cap plugin) give a direct-pytest run positive parent-observed lifecycle provenance, and with the parent importability check let `test_runtime.py` classify a run that exited before any test could run as a persisted non-evidence `launch-failed` row (pre-collection caveat first) that every authoritative-failure consumer excludes. `test_runtime.run_exit_code_probe` bounds every interpreter probe and tears down its process tree on every exit path; `run-tests` prints a pre-launch foreground-budget notice (suppressed only by the orchestrator-authored `AGENT_LOOP_SHELL_CAP_MS`), a pre-admission missing-xdist advisory for module launches and a timeout advisory, none of which is evidence. `fixture_runtime.py` and the standard-library `fixture_supervisor.py` implement `run-tests --fixture`: a provenance gate (tracked `100755` blob equal to `HEAD`, clean tree) and a host-process-authority gate before launch, a child-subreaper supervisor that runs the fixture's setup and teardown around the unchanged inner command under one absolute request deadline, a graceful teardown handshake on broker shutdown, and a run-scoped census before cleanup is confirmed: in-window processes in the run cgroup or descended from the supervisor, broker or an owned identity are `run`, everything else is `undetermined` and fails the receipt unless its cgroup matches an operator-declared `--fixture-foreign-scope` (parent config only, never a run-tests request) and one shared decision clears it, which makes it a diagnostic-only `foreign` entry: outside the unprivileged run user's `/user.slice/user-UID.slice` the declaration, a complete ancestry that never touches the run and an unchanged second read are enough (#2293), elsewhere or when those inputs are unknown a bounded, re-verified same-cgroup ancestry proof is required, and the suggestion dry run uses the same decision; without a readable run cgroup the census stays host-wide; a candidate whose cgroup cannot be read is re-read once and dropped only when that exact `(pid, start)` identity has exited (#2291). Round evidence compacts current-acquisition cited receipts that exceed the 16 KiB cap (diagnostic fields first, then passing rows to display-only `cited_receipt_references` that never become observations) and stops with counts and byte sizes only when even that cannot fit; the optional fixture record on the observation feeds the citation gate, which requires a clean fixture lifecycle. `fixture_census.py` (#2229) folds a census-only escape (inner, setup and teardown 0, a known run cgroup, an untruncated list, every item `undetermined` with `external-unscoped` ownership) into a `passed` receipt carrying a persisted, strictly decoded `census` fact with `census_limited=True`; the record stays unclean, so the receipt is never citable and never supersedes, and the supervisor records each item's structural ownership and a glob dry-run-checked suggested scope. Risk derivation reports such a row as `census-limited-execution` with its receipt id, and at an unchanged head and tree carries the prior coder record's verified and census-limited rows forward through the cumulative reconciled journal (`carried-forward-claim`, informational and non-actionable) unless an unsuperseded authoritative failure exists. A row the response tried to re-claim is never carried, even when the parser dropped that claim, and a dropped claim naming no row carries nothing; after a semantic-correction turn the journal is rebuilt so receipts that turn captured veto the carry. |

`orchestrator.py` is a thin re-export facade over the lifecycle modules listed
above, which were extracted from it by pure moves. The frozen historical
`EXTRACTED_MODULES` registry preserves extraction order: registered modules may
import only earlier entries and retain facade binding-coherence checks. New
package modules do not require registration. Automatic discovery covers nested
modules and subpackages; ordinary modules must import alone in a fresh
interpreter without loading the facade. Only the facade itself and `cli.py`,
its intentional entry-point consumer, are exempt from facade protection.
The fixed standalone helpers `git_windows_launcher.py` (module-level Windows
API initialization) and `inspect_git_subprocess.py` (module-level caller-supplied
argument access), plus `review_images_worker.py` (executed as sealed source
with sibling imports under `/trusted`), instead receive static no-facade import
checks at every nesting level. They retain facade protection without being executed as ordinary imports.
[tests/test_orchestrator_split.py](../../tests/test_orchestrator_split.py)
enforces these rules and that the facade stays docstring-and-imports only. Tests patch the owning
extracted modules directly, since a facade patch would not reach them, and a
static guard in [tests/test_orchestrator_split.py](../../tests/test_orchestrator_split.py) rejects test imports
and patch targets of the facade outside that file and its guard helper. The table describes code ownership, not a
decomposition into independently deployed services. Shared data types live
alongside their owning modules rather than in one central model package.

### Names of differing environment variables (#2280)

`EnvironmentIdentity.compare` returns only a verdict and stores nothing.
`reconcile_test_observations` remembers which earlier row each row differs from:
the nearest earlier comparable row, otherwise the still-open failure that
refused the pass. It fills the live-only
`LocalTestEvidence.environment_differences` with `(receipt, earlier receipt,
line)` for those rows, labelled or not, and leaves out a pass that cleared a
failure by adding variables and lost its marks. No branch reads that field to
decide a verdict.

A difference from the nearest earlier row sets no label, because that row may
have passed or belong to an older tree (#2290). A passed row gets
`RESTORED_CLEARANCE_REFUSED_CAVEAT` instead. Its text avoids every word that
`_receipt_passes_core` refuses, so the pass stays matrix evidence, while
`_can_supersede_across_restart` refuses it like the `different` label. It is a
persisted caveat because the refusal must also hold after a second restart.

`describe_environment_difference` in `environment_addition.py` is a pure
formatter over the two canonical byte strings. It lists at most 16 names in at
most 1024 bytes and never a value; names that are not plain identifiers are only
counted, and malformed bytes give a line without names.

The line has two consumers, both local stderr:

- The broker reconciles the finished run with the journal and with the live rows
  of earlier turns (`prior_observations`, which never enter the journal or the
  selectable catalog) and sends the line as the optional
  `environment_difference` result field. `run-tests` prints it. Any error omits
  the field and leaves the run unchanged.
- `Runner.render_local_test_evidence` prints it to the orchestrator's stderr,
  once per pair of receipts.

Observation projections, catalogs, journals, bounded evidence, round metadata,
prompts and public comments never carry these names, and a restart cannot
recover them. Verdicts, exclusions and supersession authority are unchanged.

## Exact reruns and supersession diagnostics (#1999)

`local_test_rerun.py` holds the `RerunCatalog`. The runner creates one per
invocation, beside its execution-reference and environment registries, and
passes it to every per-turn `TestBrokerServer` as parent configuration, never
from a request. The catalog therefore outlives each broker: a failure
journaled by one coder turn's broker can be replayed by the next turn's
broker. Each entry is keyed by receipt id and holds the raw argv, the
checkout-relative cwd, the fixture path, the validated request environment
and the canonical checkout root it was recorded under. `resolve` and
`contains` succeed only for the same canonical root. The catalog is
thread-safe, bounded to 64 entries (oldest evicted) and memory-only: its
argv and environment values are in the same privacy class as
`execution_ref` and `executed_command`. They are never projected, journaled
into bounded evidence, logged, prompted or persisted. A broker registers only
parent-observed, in-checkout failures that are not non-evidence launch
failures.

A `rerun_of` request field, exclusive with `argv` and `fixture`, makes the
broker rebuild the request from the catalog. The recorded argv, revalidated
cwd, fixture and environment are used, and only the broker-owned
transport, turn and acknowledgement controls and the identity-excluded names
are refreshed from the current request. Execution then follows the normal
path. An unresolvable receipt, a missing catalog, an invalid cwd or a
fixture timeout below the floor gets a closed-set no-test refusal frame
before any reservation, so nothing runs or is recorded and the client never
falls back to a local run. The replay row carries the display and citation
field `rerun_of`, projected only when set and strictly decoded as a safe
identifier, so existing projections stay byte-identical. A replay response
returns only redacted argv. `parse_rerun_citation` in `test_runtime.py`
recognizes `agent-loop run-tests --rerun <id>`. The authoritative
risk-matrix matcher, comment rendering and receipt-progress checks accept such
a citation only for the current-acquisition row whose `rerun_of` names the
same failure.

Before the broker replaces the request it calls
`local_test_rerun.ignored_rerun_variables`, which compares the current request
environment with the rebuilt one and returns a names-only line (#2292). The line
travels in the optional response field `rerun_ignored_variables`, never in the
rebuilt request, whose digest identifies the replay. It leaves out Codex's
per-process `PATH` directory and Claude Code's per-session
`CLAUDE_CODE_CHILD_NOTES_DIR` for this message only; the environment identity
still compares both in full.

Every supersession rejection branch returns a closed-vocabulary reason.
`LocalTestEvidence` carries two `repr=False` fields that never appear in
`to_dict` or projections. The live-only `supersession_rejections` map holds,
per unsuperseded failure, the latest rejected pass, its first blocking reason
and the rejected count; it feeds the local coder-prompt block that
`local_test_rerun.unsuperseded_failure_rerun_block` renders. The structured
`supersession_diagnostics` hold the bounded `<failure> retained against
<pass>: <reason>` lines (2 earliest, the latest marked, one summary).
Self-reported declarations are never recorded as rejections, and the latest
entry prefers the latest parent-observed rejected pass. They
are kept apart from generic caveats. `bounded_evidence_for_round` fixes rows,
references and the capacity decision without them, then appends them only into
leftover capacity (latest first in stop-sentence order, at most 12 lines and
2048 bytes, plus an omission line). `decode_bounded_evidence` restores them
from their anchored fixed shapes. A fixed-point check, which skips nested
verification, keeps them only when strict publication re-canonicalization
reproduces the same rows, references and authoritative failures; otherwise
the diagnostics-free encoding is published. Supersession authority is
unchanged: `_can_supersede` never reads `rerun_of`, and superset supersession
is rejected because no parent-observed collected-node-id set is recorded.

## Fixture process-check output (#2292)

The supervisor's cleanup event carries live-only facts for each reported
process: up to 4096 characters of cgroup text with a cut flag, the ownership,
the proof failure and the suggested scope. It also lists the effective declared
scopes that matched no flagged or foreign process. `fixture_census.py` renders
them, `FixtureSupervisor.diagnostics()` orders them under the 24-line and
480-byte limits, and the `fixture_diagnostics` response field carries them
beside the record. `cli.py` prints them through one helper for `--fixture` and
`--rerun`, and falls back to the record's short strings for an older broker. The
persisted fixture record, the `census` fact, outcomes, exit codes and
admissibility do not depend on any of these lines.

## Clearance by added environment variables (#2268)

`environment_addition.py` is a leaf module that owns the one relaxation of the
live environment check. It also holds `ENVIRONMENT_EXCLUSIONS`, the exact names
left out of the comparison, including agent-loop's own run labels (#2288);
`local_test_evidence.py` re-exports it and `--rerun` takes those names from the
current request. The `_agent_loop_worker_cap` plugin registers a recorder
on the claimed Config only and writes one `outcomes` record to the private
worker report: the exit code plus SHA-256 digests of the failed (exit 1) or
passed (exit 0) node ids, and no digests after a failed collect report. The
runner calls `read_test_outcomes` beside `analyze_worker_report`, before the
report directory is removed. The strict reader returns `None` for any doubt. The
result travels as `ForegroundTestResult.test_outcomes` to the live-only
`LocalTestObservation.test_outcomes`, in the same privacy class as
`executed_command`.

`_can_supersede` runs every other check first. For a `different` comparison,
`judge_different_environment` allows only added variables with every failed
digest in the pass's passed set and every name recordable; otherwise it returns
a closed-vocabulary reason. The cleared failure carries a names-only caveat that
each reconcile strips and derives again. `reconcile_test_observations` judges
live failures first, then settles labels, then judges restored failures. The
settle step withdraws the #2290 caveat and any `different` label from a pass that
cleared a failure this way. If a still-open live failure refused it on
environment or per-test grounds, the caveat becomes the label instead, because
the cross-restart rule compares no environments and relies on these marks. It
then puts `different` on every live pass that a still-open parent-observed
failure refused for an observed environment difference, even when the pass
equals its nearest earlier row (#2269). An unknown comparison or a failure
cleared in the same reconcile adds no label. Matrix validation in
`response_validation.py` selects only from the current turn, but `apply_clearing_verdicts` takes the label of a pass that the
turn's own comparison marked from a reconcile that also includes the live rows
of earlier turns, so an open failure of an earlier turn still refuses it. Those
rows are never selectable and are frozen before a semantic correction. The [CLI guide](../local_agent_loop.md#failures-caused-by-a-missing-environment-variable)
lists the limits.

## Unstable local test attribution (#1753)

`local_test_evidence.py` retains an explicitly unstable parent-observed failure
until a later qualifying pass supersedes it. Live reconciliation requires the
same normalized command, fixture and scope, equivalent live environment
identities (or the added-variable rule above), and stable passing attribution confirmed against a complete,
stable, clean snapshot at the authenticated current head and tracked digest,
without untracked-input uncertainty. The failure's unreliable tree is never
promoted to stable or classified as historical because it is unstable.

After bounded receipt transport, the same exception waives only the restored
unstable failure's attribution, refresh and recorded-head gates. Restart
command digests, fixture and scope keys, chronology, provenance and context
exclusions still apply. The pass must retain its recorded current head and
stable current tracked digest, have no untracked input, and have a live
identity or be refreshed in this reconcile. Known-different passing
environments and their persisted caveat are rejected; unavailable identities
follow the existing bounded restart policy, without asserting equivalence.
Persisted supersession links never authorize recovery: every reconcile after
decode independently checks receipts. Missing or unknown failure stability
never selects the exception, and without a qualifying pass the failure stays
authoritative. Both receipts and the original unstable attribution remain
visible. Stable-failure rules, journal schema, environment privacy and PR
approval gates are unchanged. See the [CLI guide](../local_agent_loop.md#failures-restored-across-a-restart)
for the full receipt eligibility contract.


## Internal image transport components

The image transport foundation (#1794) is owned by
`review_images_transport.py` (sealed input ownership),
`review_images_capabilities.py` (seat and executable/model admission),
`review_images_adapter.py` and `review_images_proof.py` (native delivery and proof),
`review_images_validation.py` (single-acquisition acceptance), and
`review_images_prompts.py` (bounded visual scope). Optional inputs pass through
`agents/base.py`, `agents/registry.py`, both supported adapters and
`validated_agent.py`. See [Execution and concurrency](execution-and-concurrency.md#internal-image-transport-1794).

The opt-in `review_images.py` lifecycle connects public configuration, complete
head-bound changed-path eligibility, bounded CI-start observation, trusted Git
imports and immutable bounded diffs to capture and proof-checked acquisition.
The configured seat receives one durably admitted finite visual turn per head.
`review_images_state.py` owns authenticated lifecycle reduction, comparison
identities, reviewer compatibility and original-assessment skip provenance.
`github.py` verifies intent writes and terminal round anchors before adoption. `review_scope.py`
classifies bound visible-defects records separately from code/evidence authority;
visual findings retain their origin in the ordinary ledger. This experimental
durability slice of #1795 remains unavailable for rollout pending #1795
and #1796.

The read-only entry board-floor check `_enforce_pr_board_floor` lives in
`pr_board_entry.py` and is re-exported by `pr_loop.py`.

## Decisions

[Decision log](decisions/components.md)
