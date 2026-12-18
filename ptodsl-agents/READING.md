# Read only what the task requires

This is a routing index, not a checklist to open every link. Mandatory startup:
team AGENTS.md + assigned role + this index. Then select the rows below.
Do not reread already loaded files. No worker starts merely by reading a role.

## Route by task and stage

| Trigger | Load now | Defer until needed |
| --- | --- | --- |
| Explain a function or supplied IR | Exact source/caller and relevant topic section | Build recipes, all role histories, unrelated tests |
| Implement/extend an instance | Relevant family topic below; existing exact-instance/task record if present; [source map](references/source-map.md); native definition and closest complete sibling route | Other family history and entire source catalog |
| Write/restructure Python or emit MLIR | [generation skill](.agents/skills/ptodsl-generate/SKILL.md), [generation/integration reference](references/generation-integration.md), closest probe/emitter/resource | Build/runtime workflow until preparing execution |
| Change registry/import/adapter/ABI | [integration skill](.agents/skills/ptodsl-integrate/SKILL.md), generation/integration reference, actual pipeline and consumers | Numerical matrix until defining/running validation |
| Edit conversion fixtures | [conversion skill](.agents/skills/ptodsl-conversion-tests/SKILL.md), [conversion reference](references/conversion-tests.md), nearest tests/RUN pipelines | Whole conversion directories |
| Edit runtime tests/diagnose selection | [runtime skill](.agents/skills/ptodsl-runtime-tests/SKILL.md), [runtime reference](references/runtime-tests.md), family catalog/oracle/assertions | Other families' matrices |
| Diagnose a reported failure | Actual log/IR, implicated source, relevant topic's known gaps; search exact error/symbol in history | Rebuild/retest until stale tools or changed code justify it |
| Generate/build/install/run or provide commands | [build skill](.agents/skills/ptodsl-build/SKILL.md), relevant sections of [build reference](references/build-run.md), actual wrappers/cache/prefix and task permissions | Installer history unless diagnosing setup |
| Coordinate a multi-stage implementation | [coordination skill](.agents/skills/ptodsl-coordinate/SKILL.md); [task template](templates/task.md) when creating a record | Other role files unless taking that work or explicitly delegating |
| Status/resume | Assigned task + relevant current topic/instance, evidence paths and current dirty scope | Unrelated logs; do not rerun costly checks just for status |
| Correction or meaningful handoff | [learning skill](.agents/skills/ptodsl-learn/SKILL.md), relevant section of [memory rules](memory/README.md) | Whole archive |

## Route by family / semantic hazard

| Work touches | Current entry point / required caution |
| --- | --- |
| I64 arithmetic, conversion, DMA, predicates or fallback | [I64](memory/topics/i64.md): ABI3, retained helpers/scopes, vdups selection gap, modulo failures, output-store mask limits |
| MMADL1 flags, sequences, shared state or generated resources | [flags/scratch](memory/topics/unit-flags-and-shared-scratch.md): imported globals and event pairing must survive |
| Fixpipe destination/layout/dtype/controls | [Fixpipe](memory/topics/fixpipe.md): read current introduction, then only dated sections for assigned variant; output dtype and native control guards matter |
| ND2NZ | [ND2NZ](memory/topics/nd2nz.md): explicit helper naming, layout and fallback |
| Packing/type/layout/events | Relevant sections of [types](memory/topics/types.md) and [layout/events](memory/topics/layout-and-events.md), plus native/current source |
| New family with no topic | Source map and nearest existing family; search memory by native symbol/dtype/ABI; report absent knowledge rather than assume no hazards |

## Search before loading history

Use rg -n with exact symbols, family, error or ABI in memory/roles/<role>.md,
memory/decisions.md and memory/tasks/. Read matching sections and explicit
superseding entries only. Current topics route known hazards; they do not replace
native semantics or current source. Load source-catalog only for inventory work;
its resource presence is not proof of execution. Read the original implementation
guide by relevant section only when current references leave a question open.

Escalate scope before shared changes: inspect callers, generated signatures,
registration/collection, native boundary, tests and affected existing consumers.
Architecture/policy/upstream-sensitive work additionally needs relevant parent
Planner/human/bridge/explorer documents; routine typed siblings do not need the
whole high-level overview or planning index. Honor any already-loaded parent
rules. An index cannot waive applicable instructions or execution permissions.

Stop reading when the native contract, closest precedent, affected route,
known hazards and appropriate validation are established. Resume reading if a
new dependency, contradictory evidence or wider edit appears. Do not stop at an
arbitrary token limit that would omit a necessary semantic contract.
