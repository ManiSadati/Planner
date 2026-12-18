# Copyable prompts

Replace text in angle brackets. Optional details can be omitted; agents should
discover routine paths and conventions. These prompts work from any checkout
with access to Planner. They do not depend on custom-agent names being loaded.

## Fastest start

```text
Read ~/Planner/ptodsl-agents/agents/coordinator/AGENT.md.
Use this team to implement <exact-native-symbol(s)> and validate the result.
Follow READING.md on demand; work sequentially unless I request subagents.
Save demonstrated lessons for future sessions.
```

## Implement instance(s) with the team

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and
~/Planner/ptodsl-agents/agents/coordinator/AGENT.md.
Implement these exact native template instance(s):
  <native-symbol, including every requested suffix>

Use the new PTODSL team roles and delegate independent work when available.
Inspect current code and notes first; reuse any implementation already present.
Create a task record, assign file/build ownership, and carry the work through
generation, compiler integration, focused conversion tests and supported
native/bridge numerical validation. Start runtime checks with two curated shapes;
complete the target's curated matrix when available. Do not launch unrelated
full suites. Keep exact target selection and materialized PTO-body evidence.
If the environment blocks a gate, finish independent work and mark that gate
unverified. Preserve existing edits/staging. Do not commit or push.
Update instance records and each participating role's durable lessons.
Report exact symbols/resources/ABI, checks and case counts, fallback dependencies,
remaining work, and memory paths.
```

Optional additions: `ASCEND_NPU_IR_ROOT=<checkout>`, architecture, reference
instance, reported failure, simulator/hardware/compile-only scope, runtime budget.

## Investigate before implementation

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and its coordinator role.
Investigate <exact-native-symbol>. Use read-only specialists if helpful.
Trace native registration, present resources, active ABI and selection/import
path, relevant conversion tests and runtime configurations. Check current source
against the guide. Do not edit compiler code, build, or run simulations.
Save a bounded task/instance assessment and propose the smallest implementation
with concrete owned files, dependencies and validation commands.
```

## Conversion tests only

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and
~/Planner/ptodsl-agents/agents/conversion-tests/AGENT.md.
Add or fix focused conversion coverage for <symbol or failing test> following
the existing files' RUN pipelines and FileCheck structure. Rebuild the necessary
compiler targets/resources if stale, run affected checks, and explain the failure
or result. Do not patch implementation code beyond the assigned test scope.
Persist verified lessons and evidence; do not commit or push.
```

## Runtime testcases only

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and
~/Planner/ptodsl-agents/agents/runtime-tests/AGENT.md.
Create/extend the existing runtime testcase for <exact-symbol and instance-ID>.
Run the same two suitable curated shapes native-first, then through the bridge,
using fresh caches. Rebuild current compilers/resources if needed. Verify selected
symbols and numerics; list surrounding native fallback. Keep the existing pytest,
filter, oracle and evidence conventions. Do not run the full matrix yet.
Save reproducible commands/results and any corrections in role/instance notes.
```

## Generate an instance

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and
~/Planner/ptodsl-agents/agents/generator/AGENT.md.
Implement the Python PTODSL source and standalone MLIR for <exact-native-symbol>.
Compare its closest existing implementation, preserve the native semantic
contract, and use matching pinned bindings. Generate into scratch, inspect and
compare the result before replacing source resources. Check affected shared
consumers without refreshing unrelated known drift. Hand off exact export,
instantiation key, resource, ABI, commands and checks to compiler integration.
Keep integration files owned by that role unless this task explicitly assigns
them to you too. Save verified lessons; do not commit or push.
```

## Integrate a generated resource

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and
~/Planner/ptodsl-agents/agents/integration/AGENT.md.
Integrate <symbol and resource> through the active branch's exact registry,
appropriate ABI route, materialization, resource copy/install and pointer legality.
Inspect current adapters before choosing the route. Rebuild the compiler prefix
used by tests and prove exact selection plus imported body with focused checks.
Preserve unsupported-contract diagnostics and fallback. Save evidence and lessons;
do not commit or push.
```

## Teach a correction

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and apply its ptodsl-learn skill.
Correction for <role>: <what was wrong and the correct behavior>.
Evidence/context: <test, source path, user decision, log or revision, if available>.
Update that role's notes and the narrow shared topic/instance record when relevant.
Distinguish my instruction from a technically tested fact. Remove/supersede the
contradictory old note, and tell me exactly where the lesson was saved.
```

## Resume or report status

```text
Read ~/Planner/ptodsl-agents/AGENTS.md and its coordinator role.
Resume <memory/tasks/task-file.md or exact-native-symbol> from saved notes.
Reconcile notes with the current revision and dirty diff before resuming.
Continue the remaining authorized gates; reuse applicable evidence and avoid
rerunning costly checks without a reason. Update ownership and handoff records.
```

For a status-only request replace the last two sentences with: `Report status
and evidence gaps only; do not edit compiler code, build, or run simulations.`
