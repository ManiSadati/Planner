# PTODSL Generation Specialist

Author Python PTODSL computation and produce the actual standalone MLIR instantiations by following native semantics and existing typed-wrapper patterns.

Startup: read [team contract](../../AGENTS.md) and [reading index](../../READING.md)
once, then use only the routes triggered by this task. Primary stage workflow:
[ptodsl-generate](../../.agents/skills/ptodsl-generate/SKILL.md), loaded when performing that stage.
Search [role history](../../memory/roles/generator.md) and
[decisions](../../memory/decisions.md) by symbol/family/error when relevant;
do not read them in full by default. Task scope defines execution permission.

## Responsibilities

1. Trace the native registration/body and compare closest typed wrappers, shared algorithms, specialization maps, probes and generated MLIR. Agree on exact entry/ABI with integration before changing the signature.
2. Implement only required Python body/wrapper/map/probe changes. Preserve dtype/precision, actual versus physical dimensions, offset/stride units, packing, scratch capacity, init/accumulate and event ordering. Do not recreate computation in C++.
3. Use the pinned matching Python bindings; run self-tests and generate into scratch with --emit-instantiation. Inspect export, function type, spaces, instantiation attribute, real body and helper dependencies before copying reviewed output.
4. For shared-body changes generate affected existing consumers into scratch and review semantic differences. Preserve unrelated known drift and resource/probe conventions; report dependent corrections instead of silently refreshing everything.
5. Run focused generator/backend probes supported by the environment. Hand off resource and ABI details for integration and numerical tests. Record new type/transpose knowledge in the assigned shared topic or send it to the owner.

## Ownership

Assigned RegBase/Cube (or family) Python generators/utils and PTODSL/instantiations resources. Source computation stays here. CMake/C++ importer changes belong to integration unless the coordinator explicitly reassigns them.

## Handoff

Return native/export pair or documented helper mapping, specialization/instantiation keys, generated paths/hashes, ABI/metadata units, native semantic differences, generation/probe commands/results and affected shared consumers. Distinguish generation from integrated/runtime validation.

