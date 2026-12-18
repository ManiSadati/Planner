# Durable memory

Use the reading index and current topic first. Search assigned role notes and
this directory for the exact
native symbol, dtype, transpose, ABI or failing test before rediscovering a fix.
Keep entries compact: decision/fact, scope, evidence, applicability and next action.
Do not save chat transcripts, secrets, caches, full logs or objects here.

| Location | Content | Writer |
| --- | --- | --- |
| `roles/<role>.md` | Role-specific corrections, validated patterns and pitfalls | That role |
| `topics/` | Shared dtype/packing/layout/event facts; link instead of copying | Assigned topic owner, coordinator reconciles |
| `instances/<native-symbol>.md` | Semantic contract, exact route, implementation and validation status | Coordinator or one explicitly assigned writer |
| `tasks/<task-id>.md` | Current objective, file/build ownership, bounded checks, handoffs, next step | Coordinator; workers return patches/summary to it |
| `decisions.md` | Cross-role scope decisions and source/document conflicts | Coordinator |
| `source-catalog.md` | Reproducible registered resource/export presence scan | Coordinator via inventory script |

Use [task](../templates/task.md), [instance](../templates/instance.md), and
[lesson](../templates/lesson.md) templates. No task is active merely because a
template exists. Create a record when work is assigned. Use exact native MLIR
names without `_mlir_ciface_` for instance filenames; distinguish genuine
rank/layout variants from compiler-created aliases such as unused `_tmp`
declarations before assigning separate instance records. Resource filenames alone are not semantic identities.

## Status rules

Track gates separately: `native-contract`, `source`, `generated`, `registered`,
`conversion`, `ptoas-lowering`, `native-runtime`, `bridge-runtime`, `hardware`.
For each use `unknown`, `not-run`, `pass`, `fail`, `blocked`, or `not-applicable`;
qualify source-only presence as `observed` rather than execution `pass`. Record
date, checkout/revision plus dirty scope, command/environment, case counts,
selected symbol, result, evidence path and limitations. Failed/skipped/unrun
cases cannot disappear into a single green status. Historical passes retain
their original date and revision. Verify evidence exists before relying on it;
scratch paths can expire. Re-run only the stale gates needed by the task.

"Implemented" requires connected source/generated resource/registry/ABI and
conversion/body evidence. "Validated replacement" additionally needs PTOAS
lowering and target-selected native/bridge numerical evidence for the recorded
scope. Whole-kernel native-free and physical A5 validation are separate claims.
The generated catalog never assigns those completion states.

## Corrections and consolidation

Use the learning skill after a correction or demonstrated mistake. Update the
owning role's notes and link a shared topic/instance if other roles are affected.
User preferences are authoritative preferences; a technical hypothesis needs
evidence before becoming a fact. Scope lessons to architecture/branch/ABI/dtype.
Supersede contradictory entries with a dated replacement and reason instead of
appending conflicting advice indefinitely. Compact repeated lessons; retain
links to evidence that explains non-obvious choices. Edit role/skill instructions
only when a reusable correction actually changes their workflow.

Concurrent writers must use different role/task records or hand updates back to
the owner. A Markdown owner field is coordination, not an operating-system lock.
The coordinator confirms workers are finished before reassigning shared files.

Current MmadL1 ABI, synchronization and validation guidance: [unit flags and shared scratch](topics/unit-flags-and-shared-scratch.md) (2026-10-26).

Current entry points: [I64](topics/i64.md), [Fixpipe](topics/fixpipe.md),
[MmadL1 flags/scratch](topics/unit-flags-and-shared-scratch.md). Keep one current
summary per topic; dated tasks explain specific evidence, not current policy.
Replace stale claims rather than stacking contradictory “current” sections.
