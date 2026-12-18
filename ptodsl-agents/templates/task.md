# Task: <short-id>

- Objective / exact native symbols:
- User-requested scope and exclusions:
- Coordinator / date:
- Checkouts / branches / four revisions / relevant dirty diffs:
- Related instance records and user corrections:
- Runtime environment and bounded checks (smoke/full-target/compile-only):

## Contract and plan

Native source/naming; architecture/types/layout/transpose/precision; current
implementation; chosen active ABI; missing pieces; fallback dependencies;
required completion gates. Distinguish discovered facts and open questions.

## Ownership and dependencies

| Work | Role / actual worker | Owned files | Depends on | State / handoff |
| --- | --- | --- | --- | --- |
| Contract and baseline | coordinator | task and instance records | current source | pending |
| Focused conversion coverage | conversion-tests | assigned .mlir files | contract | pending |
| Numerical fixture/baseline | runtime-tests | assigned runtime module | native contract/tools | pending |
| Python and MLIR | generator | assigned generator/resource files | contract/baseline | pending |
| Registration and adaptation | integration | assigned C++/CMake files | resource and ABI | pending |
| Build/install | <one owner> | <build/install prefix> | code/resource writers done | pending |
| Final validation | assigned test roles | private evidence paths | current compiler/resources | pending |

Assign shared utility/topic writers explicitly. With fewer worker slots, schedule
waves; no need to run every role concurrently. Record when a writer releases
files or a build prefix before handing ownership to another worker.

## Evidence and handoffs

For each gate record command, revision+dirty scope, environment/tool paths,
exact instance/shape IDs, expected/observed counts, selected symbol, numerical
result, fallback dependencies, evidence path and unrun/failed checks. Workers
return this here through the coordinator; avoid concurrent edits to this table.

## Resume

- Last completed gate and evidence validity:
- Remaining work / blockers / next concrete command:
- Active workers / file and build owners:
- Lessons saved and instance records reconciled:
- Completion state and limits (no unsupported full/hardware claims):
