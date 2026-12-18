---
name: ptodsl-generate
description: Implement typed Python PTODSL template variants and reproducibly emit standalone MLIR instantiations using matching pinned bindings and native semantic contracts.
---

# Author and generate PTODSL instances

Read [generation-integration.md](../../../references/generation-integration.md)
for maps, emission and ABI requirements and
[source-map.md](../../../references/source-map.md) for native precedents.
Search generator notes for the assigned symbol/family; load only relevant
sections and shared type/layout topics.

Trace native registration and semantics before adding a typed sibling. Compare
existing wrappers, shared-body parameters, instantiation maps, emitted signatures
and tests. Agree with integration on the current entry/ABI. For a new dtype or
transpose, document actual layout/packing/precision/event differences; use the
shared Python algorithm rather than independent duplicated loops.

Match the closest generator's file split, table tuple format, probe builder,
emitter callback, lookup/clone order and naming line by line where possible.
Reuse existing shared utilities; introduce a new abstraction only for a concrete
unmet contract. Preserve necessary validation and referenced globals. For a pure
restructure use scratch before/after resource comparison as described in the
reference; do not promise output equivalence from source inspection.

Implement the smallest source changes needed. Preserve descriptor offsets/units,
actual versus physical extents, L0 capacity, internal K slices, optional sync
and init/accumulate behavior. Broader API/probe rewrites and unrelated resource
drift are separate work unless required by this instance.

Verify Python ABI/package provenance with [ptodsl-build](../ptodsl-build/SKILL.md).
Run relevant self-tests. Emit --emit-instantiation into scratch, inspect the
nonempty definition/export/types/attribute/dependencies, compare neighbors and
affected shared consumers, then copy reviewed output. Check reproducibility.
Use --emit-mlir probes for relevant PTOAS lowering; probes do not establish
native selection or standalone numerical equivalence.

Hand off exact symbol mapping, resource/key/hash/signature, semantic changes,
commands and results. Add demonstrated type/layout lessons through
[ptodsl-learn](../ptodsl-learn/SKILL.md), respecting the shared topic owner.

