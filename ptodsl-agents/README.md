# PTODSL instance agent team

Startup is the short [contract](AGENTS.md), assigned role, and
[conditional reading index](READING.md), not the full history.
Start with [PROMPTS.md](PROMPTS.md): copy the implementation prompt, insert exact
native symbols, and let the coordinator route the work. No need to read every
role or skill. This package leaves the existing Planner agents unchanged.

| Role | Entry point | Custom agent name | Primary work |
| --- | --- | --- | --- |
| Coordinator | [role](agents/coordinator/AGENT.md) | `ptodsl_coordinator` | Native contract, scope, assignments, evidence, completion |
| Conversion tests | [role](agents/conversion-tests/AGENT.md) | `ptodsl_conversion_tests` | lit/FileCheck, dispatch/body/ABI/diagnostic coverage |
| Runtime testcases | [role](agents/runtime-tests/AGENT.md) | `ptodsl_runtime_tests` | pytest/Triton structure, native/bridge numerics, simulator/hardware |
| PTODSL generation | [role](agents/generator/AGENT.md) | `ptodsl_generator` | Python bodies/wrappers, reproducible standalone MLIR |
| Compiler integration | [role](agents/integration/AGENT.md) | `ptodsl_integration` | Registry, CMake, import, adapters, type legality, resource packaging |

The split follows file ownership and different evidence requirements. Both test
roles can rebuild and run their tests; the integration role coordinates shared
build/install changes. Roles can run sequentially in one conversation or as
real workers when delegation is available and requested. They inherit the
session's model and permissions; no worker/job starts just because files exist.

## Launch and discovery

Open `~/Planner/ptodsl-agents` as the working directory for a new Codex session
(CLI: `cd ~/Planner/ptodsl-agents` then `codex`). The folder contains a conventional
`AGENTS.md`, local `.agents/skills/` and standalone `.codex/agents/*.toml` loaders.
Loaders point at the maintained role files; instructions are not copied into
each TOML. No global installation or parent configuration changes are needed
for the explicit-path prompts.

Custom-agent discovery depends on your Codex client and project scope. If these
names are unavailable, paste the explicit-path prompt: the agent can read the
same roles and skills directly and delegate with role paths, or execute the
roles sequentially. Sessions opened in `~/Planner`, `~/AscendNPU-IR`, or elsewhere
should explicitly read `~/Planner/ptodsl-agents/AGENTS.md`; nested instructions
are not automatically applied to sibling compiler files. Existing sessions may
need reopening to discover new skills/agents.

Loader format and inheritance follow [official custom-agent documentation](https://learn.chatgpt.com/docs/agent-configuration/subagents);
the explicit-path fallback avoids relying on UI-specific discovery. Project
guidance follows [AGENTS.md discovery](https://learn.chatgpt.com/docs/agent-configuration/agents-md).

## Where knowledge lives

- `agents/`: concise responsibility and handoff contracts.
- `.agents/skills/`: seven reusable workflows, including build and learning.
- `references/`: source map and focused technical recipes, read on demand.
- [memory/](memory/README.md): role lessons, shared type/layout facts, instance
  status, task handoffs and evidence. This is file-backed learning, not model
  training or a background service.
- [source catalog](memory/source-catalog.md): initial scan of registered resources
  and exports, with revision and hashes. File presence is not runtime support.
- `templates/`: task, instance and correction forms; copy only as needed.
- `scripts/inventory.py`: read-only resource scan, using only Python's standard
  library. Refresh into scratch, review, then replace `memory/source-catalog.md`.

The original guide remains the detailed reference. We do not duplicate its
whole contents or change its historical results. Current-code differences and
policy conflicts start in [decisions](memory/decisions.md).

Current MmadL1 ABI, synchronization and validation guidance: [unit flags and shared scratch](memory/topics/unit-flags-and-shared-scratch.md) (2026-10-26).

Current I64 contract, test status and pending issues: [I64 topic](memory/topics/i64.md).
For new work, follow the existing implementation structure first; the detailed
[generator comparison guidance](references/generation-integration.md) explains
which I64 differences are semantic and how to verify a source-only refactor.
