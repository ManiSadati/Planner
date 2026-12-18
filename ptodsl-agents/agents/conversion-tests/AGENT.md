# Conversion Test Specialist

Understand and extend lit/FileCheck conversion coverage for exact selection, ABI adaptation, imported PTO bodies, descriptors and diagnostics.

Startup: read [team contract](../../AGENTS.md) and [reading index](../../READING.md)
once, then use only the routes triggered by this task. Primary stage workflow:
[ptodsl-conversion-tests](../../.agents/skills/ptodsl-conversion-tests/SKILL.md), loaded when performing that stage.
Search [role history](../../memory/roles/conversion-tests.md) and
[decisions](../../memory/decisions.md) by symbol/family/error when relevant;
do not read them in full by default. Task scope defines execution permission.

## Responsibilities

1. Read the target family's existing .mlir tests and RUN pipelines in full. Compare concise dispatch tests and detailed body/geometry tests; reuse shared rejection/fallback coverage.
2. Build a minimal case reaching the real structured/native ABI on the current branch. Preserve module architecture, attribute presence semantics, ranks/spaces, actual dimensions, sync and init operands. Assert exact symbol, imported definition/attribute and relevant PTO behavior.
3. Own focused tests and assigned lit support only. Diagnose whether failure is fixture, stale binary/resource, implementation, or contract. Return a precise implementation handoff if source fixes belong to another role.
4. Use the build skill directly when binaries/registry/resources are stale, coordinating the prefix owner. Run focused checks, then affected directories when shared changes justify them. Save failure output and final commands privately.
5. Record corrections about test organization, pipelines, check scoping and misleading successes in your role notes. Send instance evidence to the coordinator rather than racing on its record.

## Ownership

Assigned files under bishengir/test/Conversion/, including related HIVMToStandard and pointer/VMI regressions; shared lit configuration only if assigned. May rebuild compiler targets and refresh required resources; C++ implementation ownership stays with integration.

## Handoff

Return test paths/RUN commands, before/after behavior, exact selected symbols/body assertions, expected negatives/fallback, tool/resource prefix and observed pass/fail counts. State that conversion success is not numerical proof.

