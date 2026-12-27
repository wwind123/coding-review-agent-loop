# Planning and implementation — decisions

Decision log for [Planning and implementation](../planning.md). Entries are append-only: a
replaced entry gets a `Superseded by #M: <clause>.` note appended and is
never rewritten or deleted. The detail doc describes the current design.

- Implementation claims may declare `test_level` and coverage gaps, and one post-acceptance gate checks the coverage map against the pushed head with at most one same-session re-ask, never through repair or the retry budget (#1290).
- Row-ID defects in matrix claims are claim defects, dropped with one degradation record instead of rejecting the envelope, and every copy of a duplicate is dropped so no arbitrary copy becomes coverage (#920, #926).
- The remaining claim-scope defects also drop the claim with one record, while authority violations and hard bounds stay fatal and are checked first (#927). Superseded by #1300: an over-long `execution_refs` list is no longer a fatal hard bound; it is de-duplicated and trimmed with a caveat.
- An `execution_refs` list of more than eight well-typed refs is de-duplicated and trimmed to its first eight distinct selectors with a caveat, rather than being fatal (#1300).
- Catalog-authority rejections never route to structured repair, since reformatting cannot change them; the run stops once as a `semantic-evidence-rejection` (#990). Superseded by #1240: the approved-plan implementation hand-off first gets one coder re-ask for a non-passing or non-authoritative selector rejection, and only a second rejection stops.
- The approved-plan implementation hand-off gets exactly one coder re-ask for non-passing or non-authoritative selector rejections, and a local `npx playwright test` spelling is recognized only when the local binary exists, which is then launched directly (#1240).
- Package-script resolution reads `package.json` statically and adopts only a single simple command the recognizer already accepts; package.json logic is never executed (#1294).
- Hierarchical execution, where a planning child recommends another staged topology, is owned by #720, so such a child stops before decision persistence or decomposition (#720).
- Direct child entry checks every earlier phase in the recorded order, not only declared dependencies, because the parent's ordered-prefix rule rejects any out-of-order handoff; completion reuses the parent's staged-progress resolution read-only, and an undelivered phase stops with exit code 5 before any handoff or agent turn (#1331).
- Planner prompts require a `Smallest alternative:` plan step and plan reviewers block on a missing or weakly rejected one; enforcement is the reviewer flag rather than a schema field, so legacy and approved plans stay valid (#1628, 2026-10-24).
- A passing selector whose only launch defect is `suite_start=unknown` is refused non-terminally at post-authentication with the `suite-start-unverified` capture disqualifier, instead of stopping the run as a `semantic-evidence-rejection`; the evidence rule is unchanged, and `run-tests` and the coder prompts say which runners are citable (#1659, 2026-10-25).

- PR follow-up report partition and citation workdir refusals use the existing single shared semantic-evidence correction allowance inside validated acquisition (#1738).

- Semantic refusals exposed by the post-repair test-observations fallback use the same shared correction allowance and terminal classification as direct and repaired candidates (#1738).

- Initial and coverage-reask implementation acquisitions share the PR-follow-up typed report/selector correction policy, one allowance per acquisition; initial exhaustion stops before PR authentication, while coverage exhaustion discards the candidate and refreshes the original PR with post-authentication audit and recovery safeguards (#1768).

- Re-approved plans may retire terminal execution history using complete inventories and resolved references; plan-first terminal handoffs defer to post-approval checks, and restart partitions current work before verified history without deleting durable records or branches (#1792, 2026-10-30).

- Terminal-retirement recovery attributes post-decision split records through approved split keys and subject, retains retired split keys when filtering prior discuss proposals, and restores the pre-write canonical barrier for legacy plans without recommendations (#1792).

- Plan-only approval after an authenticated terminal canonical handoff skips split materialization and unfiled-scope warnings; entry deferral does not grant split-writing authority (#1792).

- Terminal retirement verifies historical child implementation PRs through complete PR inventories and authenticated child handoffs, including closed children whose PRs remain open (#1792).

- Historical child retirement authenticates every handoff lineage, preserving same-PR contract supersession while checking earlier PRs for reopened or unreadable work on each restart (#1792).

- Retirement assessment owns its strict listing reader and receives approved split ownership as a caller-supplied policy function, preserving the acyclic module layering enforced by the extraction registry (#1792).

- Planning startup, refreshed probes and partial-round recovery admit complete issue observations before decoding; child overrides and supersessions use the configured human control policy, while digest-bound coder lineage and rebind audits remain invocation-only (#1965).

- Historical child retirement admits each complete child observation before handoff lineage validation and endpoint enumeration; human trust cannot authorize loop-published handoffs (#1965).

- 2026-11-08: Final integration records per-family admission ownership and historical replay consequences, with recursive reader inventory review and repeated lifecycle restart regressions; existing author sets and root invariants remain unchanged (#1976, #1959).

- 2026-11-21: A refused `tests_run` display-partition entry gets its own `tests-run-workdir` reason and a `tests_run`-specific re-ask inside the shared single allowance, because the citation-only wording left the coder resubmitting the same entry; a non-eligible evidence rejection logs its first refusing term (#2052).

- 2026-11-21: Context classification requires every shell expansion of an operand to lie provably outside, and a measurement clause must launch a PATH-named or toolchain-directory program without operand-supplying wrappers, so a clause-local invalid program cannot be masked by another clause's outside target (#2052).

- 2026-11-21: Outside-only classification trusts only shell-literal tokens (no `$`, backtick or leading `~` anywhere in a clause) and applies `path::name` selector syntax only to pytest, replacing per-case expansion patches with one rule (#2052).

- 2026-11-21: Scope amendment: out-of-checkout measurement context is a fixed allowlist (program, flag-only options, plain absolute outside operands, no shell syntax) that never models the shell; the earlier per-case expansion, selector and cwd handling is removed and test-runner classification is back to its prior behaviour. A wrong refusal is recovered by the single `tests_run` re-ask; a wrong acceptance must not happen (#2052).

- 2026-11-21: The measurement allowlist is mandatory, not an alternative: an entry naming a measurement program anywhere is context only through it, never through the test-runner predicate, and one with a variable, substitution or unbalanced quote is refused even when it records no path; real test runners keep their prior handling (#2052).

- 2026-11-21: A measurement entry is kept in-checkout only through a mirror allowlist (same shape, every operand a plain in-checkout path), replacing a deny-list of unresolved-operand patterns; relative paths leaving the checkout, globs and launcher variables used as operands are refused and re-asked (#2052).

- 2026-11-22: Semantic evidence rejections no longer have an opt-in single coder re-ask beside a repair route; they share the turn's two same-agent re-asks, and a non-citable observation (non-passing selector, launch integrity, outside-checkout receipt command) makes that re-ask's dispatch the active acquisition while every other cause keeps it, so fresh receipts survive later resend-only corrections and resend-only receipts are never admitted (#2066, #2091).

- 2026-11-30: The post-authentication `inadmissible-execution` message names the selector's failing receipt condition, and the row's last such diagnostic gains a bounded remediation sentence listing admissible selections, receipt IDs and same-command reruns. It says dropping or replacing the selectors would verify the row only when a read-only predicate holds: no claim defect, no other invalid selection, and no unsuperseded journal failure. Relaxing the guard that every selected execution must be admissible was rejected because it makes rows easier to pass. A new diagnostic code was rejected because the stall, conversion and history readers key on codes (#2215).

- 2026-11-30: The inadmissible-execution remediation sentence degrades within the re-ask text budget instead of being dropped when it does not fit. It omits optional same-command reruns first, then lists fewer items with a count, then falls back to a count-only sentence. Dropping the whole hint was rejected because production-length selectors and receipt IDs exceed the cap with only six selected refs, leaving the coder without the receipt IDs (#2215).

- 2026-11-30: Plan-first execution retirement treats a hash-less issue-to-PR handoff as history when a later invocation-actor direct-mode retirement record matches the handoff lineage of the comments before it, using the same predicate as the direct-mode resolver. This lets a restart past the retiring decision route around a retired, closed direct PR on the reserved branch. A reopened retired PR still blocks with a retired-and-reopened message, hash-bearing ownership and the ambiguous-ownership refusal are unchanged, and the retirement record stays visible so direct mode never re-adopts the PR. Relaxing the hash-less-after-boundary guard for any closed PR was rejected because it would let unexplained closed handoffs bypass attribution (#2213).

- 2026-12-21: Receipt admission accepts confined scratch values of known output-only options and verified npm-forwarded script options; generic scratch inputs stay display-only (#2255).

- 2026-12-27: A merge-conflict round takes one context-only check snapshot for the coder prompt, kept apart from the ordinary dispatch board. Removing the conflict guards from the ordinary snapshot block was rejected because that block creates a `github-pr-checks` obligation, posts a failing-checks comment and feeds the decisions that stay skipped while conflicted (#2278).
