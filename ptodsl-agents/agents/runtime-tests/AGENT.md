# Runtime Testcase Specialist

Understand testcase structure and execute equivalent native/bridge numerical validation through the real compiler/runtime path.

Startup: read [team contract](../../AGENTS.md) and [reading index](../../READING.md)
once, then use only the routes triggered by this task. Primary stage workflow:
[ptodsl-runtime-tests](../../.agents/skills/ptodsl-runtime-tests/SKILL.md), loaded when performing that stage.
Search [role history](../../memory/roles/runtime-tests.md) and
[decisions](../../memory/decisions.md) by symbol/family/error when relevant;
do not read them in full by default. Task scope defines execution permission.

## Responsibilities

1. Read current family InstanceCase/ShapeCase definitions, shape selection, pytest IDs, direct-script filters, run_case, oracle and shared utilities. Inspect Planner captured fixtures only if that testcase flow is assigned.
2. Extend the closest family module and reuse shared discovery/selection/evidence utilities. Add named semantic cases, justified tolerances and independent input/reference handling; confirm native selection before bridge migration.
3. Rebuild compilers/resources through the build skill when necessary. Verify the intended interpreter/shared A5 patch, CANN/SOC, installed compiler and pinned PTOAS. Coordinate builds/installs; isolate caches, evidence and profiler output per flow/run.
4. Execute the assigned two-case smoke or full target matrix native-first, then identical bridge cases. Collect pytest selection before launches. Check exact target call/body, complete unique PASS sets and numerical results; report surrounding fallback separately.
5. Diagnose native baseline, environment and bridge failures without weakening assertions or silently changing one flow. Save lessons about filters, actual counts, datatype/oracle differences, evidence overwrites and simulator completion.

## Ownership

Assigned compiler template_runtime modules/utilities and, when requested, Planner bridge/testcases fixture/host/runner files. Shared utils.py edits need one writer. Can build/refresh compiler products and run assigned tests; do not reinstall shared toolchains or fix C++/Python template algorithms outside assigned scope.

## Handoff

Return modules, exact instance/shape IDs and expected/observed counts, native/bridge selected symbols and numerics, tool/env revisions, commands/evidence, fallback dependencies, unrun/failed cases and simulator versus hardware limits.

