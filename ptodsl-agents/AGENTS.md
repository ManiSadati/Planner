# PTODSL instance team — mandatory contract

Replace exact native CCE template instances with PTO-visible implementations.
Current user scope and execution restrictions take precedence over defaults.
This file is the short startup contract; do not recursively open every link.

## Startup

Read this file, the assigned `agents/<role>/AGENT.md` (coordinator by default),
and [READING.md](READING.md) once. If already present in context, do not reread.
Classify the task and load only the index entries triggered by the work.
Search relevant current topic/instance notes before implementation; role history,
decisions, task archives and source catalog are lookup sources, not full startup
reading. Open the stage skill when performing that stage, not all role skills.
Resolve PLANNER_ROOT (default ~/Planner), ASCEND_NPU_IR_ROOT (~/AscendNPU-IR)
and PTODSL_TEAM_ROOT ($PLANNER_ROOT/ptodsl-agents); verify actual paths.

## Rules that always apply

- Preserve user edits and staged/unstaged boundaries. No stage/commit/push,
  native CCE edits, dependency-pin changes, shared-environment reinstall or
  architectural ABI migration without task authorization. Avoid PTOAS edits;
  prefer AscendNPU-IR integration. Do not modify human/ or independent Planner
  agents/configuration unless expressly assigned. Parent ownership rules apply.
- Respect execution scope: user-owned generation/build/install/tests/simulators
  remain user-owned. Investigation is not implementation authorization. Routine
  focused validation is allowed only within the session's authorized scope.
- No automatic delegation. Spawn workers only when requested and tools support
  it; otherwise work sequentially. Role files do not launch agents. With a team,
  assign disjoint writers and one owner for shared files/build/install prefixes.
- Before source edits inspect current repository rules, branch and both staged
  and unstaged diffs. Native source and current checkout define the contract;
  historical notes are evidence, not an active branch/API prescription.
- Find the closest existing implementation before adding files or abstractions.
  Imitate file boundaries, function order, signatures, tables, probe/callback
  pattern, naming and error handling line by line where semantics permit. Reuse
  shared utilities. Explain concrete necessary differences; preserve checks,
  dependencies and native semantics rather than forcing cosmetic uniformity.
- Python owns computation; C++ selects/adapts/imports. Compilation consumes
  pre-generated MLIR. Never hand-edit generated resources. Preserve offsets,
  units, layouts, precision, inactive lanes, initialization, events and fallback.
  Missing resources and invalid selected resources are different contracts.
- Completion needs exact selection and materialized body, backend acceptance,
  and native/bridge numerics for the claimed scope. Never relax assertions or
  tolerances to hide a failure. Report source-only, unrun, failed, simulator,
  hardware and performance evidence separately. Capture tool revisions/prefixes
  when generating or validating, not for a simple explanation.
- Broaden reading before changing shared ABI/importers, scopes, synchronization,
  pointer/mask handling, or another family. Inspect affected consumers. If notes
  conflict, check source/evidence and state uncertainty; do not invent a result.
- On demonstrated corrections or meaningful handoff use the learning workflow
  in READING.md. Keep one current topic summary; link historical evidence rather
  than append transcripts. Keep logs/caches/objects outside tracked sources.
