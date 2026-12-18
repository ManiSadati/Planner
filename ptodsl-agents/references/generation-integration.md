# Generation and integration contracts

Read the active wrapper signatures and C++ route together. On setup branch
`celine/ptoas-bridge` after the October 26 rebase/local updates, structured
MmadL1 uses 39 arguments (the previous 38 plus trailing i8 unit_flag); FP8 ND2NZ has a six-argument pointer helper.
Another branch documented in Planner migrates to native descriptor expansion.
Never port one branch's signature from notes without checking the checkout.

## Python and generated resources

For MmadL1 follow `cube_ptodsl_utils.py::SPECIALIZATIONS`, typed wrappers in
`mmadl1_ptodsl.py`, `_mmadl1_body`, `MMAD_TEMPLATES`,
`EXPLICIT_INSTANTIATIONS`, and `make_probe_kernel`. ND2NZ/Fixpipe use separate `nd2nz_ptodsl.py` and `fixpipe_ptodsl.py`
with shared emission in `cube_ptodsl_utils.py`. Read tuple
consumers and existing transpose/dtype variants before adding a field.

Use matching pinned PTOAS bindings and Python ABI. Run generator `--help` and
`--self-test`. Generate `--emit-instantiation <key>` to scratch, verify nonempty
valid MLIR, correct symbol/types/spaces/attribute and body/dependencies, then
compare against the closest resource. Only copy successful reviewed output.
Redirecting onto a tracked file before success risks truncation. `--emit-mlir`
is a compound probe, not the standalone resource. Probe success does not prove
native dispatch or numerical correctness of its NN-oriented staging caller.

For shared edits generate affected existing consumers into scratch and inspect
diffs; preserve unrelated existing resources and deferred drift. Fix a shared
consumer only when required by the assigned change or separately requested.
Record drift rather than silently refreshing every resource. Review generator
and emitted files together; current compilation never executes Python.

## Registry, ABI and materialization

Trace native naming -> exact registry -> eligibility -> adaptation -> import ->
call -> PTO body. For structured paths inspect `MmadL1TemplateSelection.cpp`,
`MmadL1PTODSLAdapter.cpp`, `MatmulRegionToPTO.cpp`, Cube
`PTODSLTemplateImporter.{h,cpp}` and `HIVMTemplatesToPTO.cpp`. Registration of
a pattern and collection/import of its helper are separate steps. Current Cube
explicit import and generic recursive dependency import have different behavior;
inspect them before generating a resource that calls other functions.

Add resources to `PTOAS_PTODSL_CUBE_RESOURCES` (or appropriate domain) in the
conversion CMake file. CMake scans `func.func.*@__pto_` declarations for the
compiled registry and copies/installs those files. Keep an indexed declaration
on one line; duplicate exports are errors. Do not edit generated `.inc` files.
Update explicit importer constants/table/count only if the chosen route uses
them; fixed historical counts in the guide are not current instructions.

The generic native-call resolver requires an exact function type matching the
native library declaration. A pointer helper with the right name is not a
native-memref adapter. Keep incompatible selected entries diagnostic. FP8 ND2NZ
currently deliberately maps native `nd2nz_float8_e4m3_t` to the `_gm_l1` helper
through `lookupPTODSLND2NZTemplate`; do not rename it merely for uniform spelling.

Preserve effective offsets once, source stride bytes versus element counts,
parent destination pitch, actual dimensions and synchronization. Surrounding
dtype legality/zero-fill changes need their own focused regression coverage.
Rebuild registry/binaries and refresh the tested executable's resource prefix
before interpreting selection results. Details are in [build-run.md](build-run.md).

## Unit flags and scratch state

Read [the current contract](../memory/topics/unit-flags-and-shared-scratch.md)
before changing MmadL1 signatures/resources. Update wrapper, probe caller,
capability attribute, C++ adaptation and tests together. Preserve the imported
shared scratch global; the legacy bank seed is no longer its source of truth.

## Structural precedent and refactor verification (2026-11-23)

Use Cube's emitter as the comparison baseline: table entries hold
`(logical_name, symbol_name, specialization)`; family entry points provide
`make_module(name, specialization)`; a separate probe builder returns a JIT
probe; the shared emitter finds, clones, renames and privatizes the helper.
I64 now uses this organization too. Its extra struct wrapper and physical-PTO
validation preserve its own contract. Cube additionally copies referenced LLVM
globals. Do not remove dependency handling or duplicate detection just to make
functions textually identical. A probe is generation scaffolding, not the
standalone resource or a runtime correctness test.

For generator-only reorganization, save existing resources and emit every
affected instance to a separate scratch directory; compare byte-for-byte.
Unchanged resources mean no changed compiler/runtime artifact and no rebuild,
install or simulator rerun for that refactor alone. Syntax checks do not prove
output equivalence. If output differs, inspect semantic versus naming/location
changes before replacing resources and choosing dependent checks. Existing
coverage gaps remain even when output is identical. Never hand-edit MLIR.

For I64 structure, native semantics and known failures use the single
[current I64 topic](../memory/topics/i64.md), not older ABI-1/2 handoffs.
Minimize AVE-to-VMI edits; prefer selection/argument adaptation in
HIVMTemplatesToPTO and explain each unavoidable downstream legality allowance.
No native CCE or PTOAS dependency changes are implied by adding an instance.
