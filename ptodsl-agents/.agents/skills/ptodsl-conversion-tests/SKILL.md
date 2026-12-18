---
name: ptodsl-conversion-tests
description: Author and run focused AscendNPU-IR lit/FileCheck tests for PTODSL selection, imported bodies, descriptor adaptation, ABI errors and native fallback.
---

# Verify compiler conversion behavior

Read [conversion-tests.md](../../../references/conversion-tests.md) when choosing
or editing tests, [source-map.md](../../../references/source-map.md) to trace
the source path, and [ptodsl-build](../ptodsl-build/SKILL.md) when freshness or
execution is needed. Search the conversion role's notes for relevant errors/instances before editing;
read matching sections only.

Trace the exact instance and active route; inspect neighboring tests and their
RUN lines. Extend the smallest appropriate file rather than duplicating generic
negative tests. The expected behavior follows native semantics/current route,
not whatever output a broken implementation emits.

Cover the newly introduced behavior with exact call/definition/attribute and
materialized PTO checks. Add descriptor/transpose/precision/event assertions
only where the change requires them. Preserve missing-resource fallback and
selected-invalid-resource diagnostics. Distinguish a structured helper alias
from an exact native-ABI resolver entry.

Run the focused file with the configured llvm-lit and rebuilt tools/resources
as needed. If it fails, isolate the matching pipeline without FileCheck and
inspect IR/diagnostics; do not patch unrelated implementation files under a
test-only assignment. Broaden to affected directories when justified.

Return exact commands, tool/resource provenance, selected symbols/body checks,
observed counts and failure cause. Save meaningful role corrections with
[ptodsl-learn](../ptodsl-learn/SKILL.md). Conversion evidence cannot replace
PTOAS lowering or numerical evidence.

