---
name: ptodsl-coordinate
description: Coordinate exact CCE-to-PTODSL instance migrations across native-contract analysis, generation, compiler integration, conversion tests and numerical testcases.
---

# Coordinate an instance migration

Read [team instructions](../../../AGENTS.md), the coordinator role and
[reading index](../../../READING.md) if not already loaded. Open the relevant
task/instance record; search coordinator history rather than preload it. For source discovery use
[source-map.md](../../../references/source-map.md); for completion use the mandatory evidence contract; consult guide section 13
only for unresolved details.

1. Resolve exact native symbols from the request and native source. Inventory
   existing support on the assigned branch. Read scope decisions, find current
   entry/ABI, and separate missing implementation from missing verification.
2. Create a bounded task record using [the template](../../../templates/task.md).
   Record native semantic contract and native-supported baseline requirements,
   source/test owners, build/install owner, dependencies, runtime budget and
   required gates. Default implementation work includes necessary focused
   builds/tests; do not insert a separate approval checkpoint for routine work.
3. For requested team execution, give workers a role path, objective, exact
   symbols, checkout/revision, owned files, dependencies, checks and evidence
   expectations. Use available tools/slots and serialize shared writers.
   Without delegation tools execute sequentially, with the same handoffs.
4. Establish contract/test baselines; coordinate generator and integration on
   exact export and ABI. A missing runtime/toolchain does not prevent useful
   independent source/compile work, but never waive the missing validation claim.
5. Gather specialist evidence, inspect the final diff and reconcile completed
   gates against current source/resource hashes. Reuse applicable evidence;
   after new changes rerun the affected checks, not every unrelated suite.
6. Update instance/task state and apply the learning skill. Finish with concrete
   results and limits; list failed, skipped or unrun gates and next actions.

A handoff includes changed paths, exact symbols/resource/ABI, commands and four
revisions, expected/observed case sets, numerical/selection/body evidence,
fallback dependencies, remaining work and note paths. Do not create fictional
worker progress or count a proposed command as an executed check.

