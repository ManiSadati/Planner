# Runtime testcases and numerical proof

The primary implementation-validation fixtures live in the compiler repository:
`bishengir/test/Integration/PTOASBridge/template_runtime/a5/Cube/`.
Read `MmadL1/native-instances/test_mmadl1_native_instances.py`,
`Nd2Nz/native-instances/test_nd2nz_native_instances.py`, the corresponding Fixpipe
module when relevant, and shared `template_runtime/utils.py` before editing.

Follow `InstanceCase`, `ShapeCase`, `INSTANCE_CASES`, shape-selection function,
`TEST_CASES`, pytest parameter IDs and `run_case`. Reuse seeded input creation,
minimal Triton launch, synchronization, CPU oracle and shared selection utility.
The native symbol describes accumulator type; Fixpipe may store another dtype.
FP8 references use values AFTER FP8 quantization and floating zero masked-load
padding. Preserve existing tolerances; integer/exact-dyadic cases can be exact.

Read the current shape-selection code. The general matrix has 12 cases; current
F16/BF16 TA exact-dyadic cases have 13 (including internal split-K), and INT8-TB
has three until its native multi-K library dependency is resolved. The guide's
blanket 12-case counts are historical. Do not invent a Cartesian product or
silently shrink unsupported blocks. Record exact IDs and collected counts.
Runtime axes are M/N/K; generator axes are M/K/N. Caller K loops and helper
internal K splitting require different evidence.

Direct script execution honors `MMADL1_INSTANCE_FILTER` /
`MMADL1_SHAPE_FILTER` / `MMADL1_SEQUENCE_FILTER` and `ND2NZ_INSTANCE_FILTER` / `ND2NZ_SHAPE_FILTER` inside
`__main__`; pytest builds its cases at import and uses `-k` or explicit node IDs.
Collect before launching pytest. The direct script honors the simulator clean
exit workaround; pytest does not execute that `__main__` branch.

Run the native flow first, then identical inputs/configurations through PTODSL
in separate fresh caches/dump/evidence/profile directories. Start with two
curated cases. A native failure is a baseline/dependency problem until shown
otherwise. Do not alter the kernel or clamp dimensions only for one flow.
Targeted full matrices belong to the coordinator's assignment; broad Q2/Q3
and hardware/performance suites need a relevant request/budget.

Inspect current `expected_template_symbol()` and `assert_expected_template()`:
at setup revision `39052909`, target fallback is already rejected and FP8 ND2NZ
expects `__pto_nd2nz_float8_e4m3_t_gm_l1`. Do not apply the guide's historical
fallback-tolerant helper description as current behavior. Save selection IR
per instance/shape; some non-FP8 paths omit an evidence tag and overwrite files.
Use separate case evidence directories if necessary. Check imported PTO body
or its verified inlined provenance as well as the selected call.

Require all expected unique PASS case IDs and numerical comparisons, not only
`msprof`'s return status. Count selection evidence and explain skipped/missing
cases. `FALLBACK=1` may cover surrounding families; enumerate them. Strict
`FALLBACK=0` establishes a native-free complete kernel only when it succeeds.
Simulator numbers are distinct from A5 hardware/runtime/performance claims.

Planner's `bridge/testcases/<case>/` are separate captured end-to-end fixtures:
Python, `input.mlir`, CMake, `main.cpp`, `launch.cpp`, `gen_data.py`, `compare.py`,
simulator/fatobj/hardware runners and optional shared matmul host utilities.
Read that case's README and common files if assigned to maintain one. Prefer
the compiler's native-instance module for an incremental instance; do not embed
the legacy comparison runner inside pytest or regenerate unrelated captured IR.
The runtime role also owns these fixture files when explicitly assigned.

## October 26 sequence and flag coverage

See [unit flags and shared scratch](../memory/topics/unit-flags-and-shared-scratch.md)
for sequence fields, runtime behavior, FP8 NN's restored five sequence cases,
selection-coverage gaps and evidence limits. Shapes and sequences are separate
suites; leaving both filters unset runs both groups, a shape filter runs shapes only, a sequence
filter runs sequences only; setting both is rejected. Unset both to run all.
Sequence filters use config names (`enabled`, `disabled`, `split-k`, `caller-k`,
`caller-k-once`), not legacy printed IDs such as `nn-single`. These environment
filters apply to direct script execution, not pytest collection. The script
stops on first failure. Check all expected unique PASS records, not process exit
or a grep summary alone. Preserve command status with pipefail.

The previously undefined `F32_TRANSPOSE_SHAPE_CASES = SHAPE_CASES + (...)` was
corrected to `FLOAT_SHAPE_CASES + (...)`. An import-time NameError prevents all
cases from running, even when filtering to an unrelated FP8 instance.

## I64 selection and mask lessons

Use [the current I64 topic](../memory/topics/i64.md) for catalogs/results/gaps.
Family tests live together under a5/Vector/I64, not Arithmetic/native-instances.
A test label or selected_symbol string is not proof: assert the actual symbol,
exact marker and body, reject target fallback, and establish relevant dataflow.
Runtime scalar tl.full selected vbr, so it did not validate vdups. The new
constant-zero fill candidate needs selection validation, and its checker tracks
expected constant -> requested helper -> store rather than runtime-scalar flow.
Do not weaken checks to accept equivalent vbr or unrelated initialization.
Store masks, including runtime-gate, do not prove arithmetic partial predicates.
Simulator wall time includes compilation/profiling and multiple launches; it is
not kernel performance. Check case logs and leftover processes before diagnosing
hangs; runner process groups do not prove all descendants exited.
