# CCE to PTODSL template implementation guide

This is an implementation and testing runbook for agents migrating individual
NPU-IR CCE template instances to the PTODSL compilation flow. Start with one
exact native symbol, preserve its semantics and descriptor contract, generate
its standalone MLIR implementation, connect dispatch and argument adaptation,
and prove both selection and numerical correctness.

The worked examples are `mma_tile_float8_e4m3_t_to_float` and
`nd2nz_float8_e4m3_t`. The reusable process currently focuses on A5 MmadL1 and
ND2NZ. Section 13 explains how to extend it to other families.

For the F16/BF16 NN, TA, TB, and TA+TB variants and F32 IEEE/HF32, see
[section 6.5](#65-reference-status-for-the-ten-f16bf16f32-instances).
The FP8 E4M3 TA follow-up is recorded in
[section 6.11](#611-fp8-e4m3-ta-implementation-2026-10-19).
A [copy-and-fill implementation prompt](#133-copy-and-fill-user-prompt) is
provided at the end; only the target native symbol list is required.

**Evidence baseline:** inspected on 2026-10-19 in `~/AscendNPU-IR`, branch
`master`. The 18 implementation files originally reviewed as staged changes
are now committed in `77f981ba6529fcc33b8d76e3418ff27daf48877f`
(`Added implementations for mma_tile_float8_e4m3_t_to_float and nd2nz_float8_e4m3_t`).
The accompanying generator comments and parameter-label edits are committed in
`51e347d86398f683254070c3df5e673ede6e6d44` (`Added comments to generator files`).
This is a snapshot of an active migration, not a claim that every committed
path passes. Section 12 records the original audit results, including the
ND2NZ dispatch and shared INT8 resource issues; those checks were not rerun
for this commit-reference update.

## Contents

1. [Project model and non-negotiable contracts](#1-project-model-and-non-negotiable-contracts)
2. [Source map and original CCE implementations](#2-source-map-and-original-cce-implementations)
3. [Environment and working-tree preparation](#3-environment-and-working-tree-preparation)
4. [Step 1: identify the exact native instance](#4-step-1-identify-the-exact-native-instance)
5. [Step 2: add conversion and runtime coverage](#5-step-2-add-conversion-and-runtime-coverage)
6. [Step 3: implement the PTODSL source](#6-step-3-implement-the-ptodsl-source)
7. [Step 4: generate and inspect standalone MLIR](#7-step-4-generate-and-inspect-standalone-mlir)
8. [Step 5: register, adapt, rebuild, and install](#8-step-5-register-adapt-rebuild-and-install)
9. [Step 6: run conversion and PTOAS lowering checks](#9-step-6-run-conversion-and-ptoas-lowering-checks)
10. [Step 7: run native and bridge numerical tests](#10-step-7-run-native-and-bridge-numerical-tests)
11. [Debugging and fixes to preserve](#11-debugging-and-fixes-to-preserve)
12. [Audited state of the FP8 example](#12-audited-state-of-the-fp8-example)
13. [Completion checklist and extending this guide](#13-completion-checklist-and-extending-this-guide)

## 1. Project model and non-negotiable contracts

### 1.1 Where the replacement happens

The relevant pipeline is implemented in
`bishengir/lib/Tools/bishengir-compile/regbase/PassPipeline.cpp`:

```text
Triton / higher-level IR
  -> NPU-IR layout, placement, decomposition, buffering, synchronization
  -> hivm-mark-disable-load and related finalization
  -> select-hivm-ptodsl-templates                 [PTODSL mode]
  -> convert-hivm-templates-to-pto                [structured adapters]
  -> convert-hivm-to-std / convert-hivmave-to-std  [remaining native calls]
  -> resolve-hivm-ptodsl-template-calls            [exact-name resolver]
  -> expand-strided-metadata / lower-affine
  -> convert-hivmave-to-ptoas-vmi
  -> PTOAS lowering, device object, runtime execution
```

MmadL1 replacement happens while structured HIVM operands, layouts, actual
M/K/N, init state, and sync operands remain available. The generated PTODSL
body owns L1-to-L0 staging, L0 capacity planning, K splitting, synchronization,
and MAD sequencing. Replacing the whole template with one bare matrix
instruction loses these semantics.

Keep instruction sequences in shared Python PTODSL sources. C++ owns contract
validation, dispatch, argument adaptation, and importing resources. Do not
duplicate the kernel algorithm in C++ for every new datatype or shape.

### 1.2 Identity is the exact native symbol

The dispatch rule is:

```text
native symbol:     mma_tile_float8_e4m3_t_to_float
PTODSL symbol:    __pto_mma_tile_float8_e4m3_t_to_float
resource filename: may be a shorter stable instantiation name
```

`getOpLibraryCallName()` is the native authority. CMake indexes exported
`@__pto_...` function names from registered MLIR resources. There is no separate
datatype/transpose `StringSwitch` to extend for MmadL1 name selection.

A generated file, an importer-table entry, and a matching datatype are not
enough: the exported symbol must match the exact lookup key. This matters for
ND2NZ: native `nd2nz_float8_e4m3_t` implies
`__pto_nd2nz_float8_e4m3_t`, whereas the committed helper exports
`__pto_nd2nz_float8_e4m3_t_gm_l1`. Those are different identities.
Section 6.12 records the explicit structured adapter between them; that helper
is not an alias for the native two-memref ABI.

### 1.3 There are two distinct ABIs

| Route | Entry contract | Adaptation owner |
|---|---|---|
| Existing structured MmadL1 adapter | PTO pointers, control scalars, physical rank-4 metadata | `Cube/MmadL1PTODSLAdapter.cpp` |
| Structured FP8 ND2NZ adapter | Two PTO pointers, rows, columns, source row bytes, destination loop-3 stride | `Cube/MatmulRegionToPTO.cpp` |
| Generic resolver after native call materialization | Function type identical to the native library declaration, including memrefs and mode operands | The instance author must supply a compatible entry/wrapper or a deliberate structured adapter |

`resolvePTODSLTemplateCalls()` compares function types before importing. It does
not automatically turn native memrefs into the pointer/scalar ABI used by
existing Cube helpers. Renaming an ND2NZ pointer helper to its exact native name
does not solve this ABI mismatch.

Choose the route explicitly. For a new family, a native-ABI entry can extract
descriptors and invoke an internal PTO helper. If extending a structured
adapter, ensure exact eligibility, helper materialization, call adaptation,
and diagnostics are all connected. Keep the generic resolver's ABI check.

### 1.4 Fallback and proof of implementation

In PTODSL mode, absent exact resources leave native calls for compatibility.
An exact selected MmadL1 resource whose structured contract fails must produce
a diagnostic. It must not quietly fall back.

`FALLBACK=0` is the default: unresolved native calls fail at PTOAS object
compilation. `FALLBACK=1` permits required native bitcode and its dependencies
to be linked. It may be needed while surrounding ND2NZ/Fixpipe instances are
still native. Always report which tested template was PTODSL and which other
calls used fallback.

The runtime helper `assert_expected_template()` currently accepts either the
expected exact PTODSL call or a native fallback call in PTODSL mode. A green
runtime test therefore does **not** by itself prove migration of the targeted
instance. Check the returned/printed `selected_symbol` and the saved VMI.

### 1.5 Keep instance changes narrow

The user's preference is to preserve existing working behavior and minimize
the patch. Before editing, trace the current implementation, callers,
selection/import path, and existing conversion tests. Identify the specific
missing behavior and reuse existing helpers, adapters, and test coverage.

- Follow existing implementation patterns before introducing a new one.
  Search for the same feature or a close equivalent and read how it was
  implemented, registered, generated, and tested. For a new `_ta`, `_tb`, or
  `_ta_tb` instance, compare existing transpose variants; for a new dtype,
  examine how other dtypes were introduced through the same route. Reuse
  verified shared implementations and imitate their code structure, naming,
  argument order, registration, and test organization where applicable.
  Compare the proposed implementation with those precedents line by line:
  either justify each difference using the native contract, architecture,
  layout, packing, or synchronization requirements, or align it with the
  established pattern. Verify equivalence rather than copying assumptions
  between different operand layouts or dtypes.
- Change shared code only when the requested instance requires it. Keep
  existing defaults and branches intact; confirm unaffected emitted helpers
  match the baseline. Useful metadata such as `transpose_a` does not by itself
  justify rewriting existing probe packing or TB behavior.
- Avoid incidental renaming, formatting, general API options, and unrelated
  resource refreshes. Record pre-existing drift or bugs separately; fix them
  when they are necessary dependencies or the user requests that correction.
  The INT8 resource drift is deferred; the ND2NZ follow-up below was explicitly
  requested after a clean-HEAD rebuild reproduced its conversion failure.
- Read existing tests before adding coverage. Reuse generic ABI-rejection,
  sync-rejection, and missing-resource tests when their logic is unchanged.
  Prefer extending a relevant test with a case for new behavior. A new
  datatype/suffix alone does not require duplicating generic negative tests.
- Explain why each retained change is needed. Review the final diff for scope,
  preserve user edits and staging boundaries, and distinguish historical test
  evidence from results on the final implementation.

## 2. Source map and original CCE implementations

Paths below are relative to `~/AscendNPU-IR` unless stated otherwise. Define
`CUBE` and `CONV` as in section 3 to shorten commands.

### 2.1 Native implementation: read these first

| Path under `bishengir/lib/Template/lib/RegBase/Cube/` | What to learn |
|---|---|
| `LocalMmad.cpp` | `mma_tile_core`, `Catlass::Gemm::L1Mmad`, exported registration macros, TA/TB/HF32/bias variants, K splitting, events, effective addresses |
| `include/catlass/arch/arch.hpp` | A5 memory capacities: L0A and L0B are each 64 KiB |
| `include/catlass/gemm/tile/copy_l1_to_l0a_a5.hpp` | Source and destination layout/stride controls for A |
| `include/catlass/gemm/tile/copy_l1_to_l0b_a5.hpp` | B8 handling for INT8/FP8, aligned versus segmented B transfers, physical transpose |
| `include/catlass/gemm/tile/tile_mmad.hpp` | MAD dispatch and datatype/precision behavior |
| `nd2nz.cpp` | Includes the compatibility implementation and registers FP8 E4M3/E5M2 and bias variants |
| `compat/DMA/Cbuf/nd2nz.cpp` | ND2NZ descriptor interpretation, offsets, narrow one-byte/bias special cases, large-row-stride fallback |
| `include/DMA/ND2NZ.h` | Native exported names, A5 descriptor packing, intrinsic operand units |
| `Fixpipe.cpp`, `include/DMA/NZ2ND.h`, `set2d.cpp` | Output/writeback and initialization dependencies surrounding the target |

The A5 MmadL1 implementation here is `RegBase/Cube/LocalMmad.cpp`, not an older
architecture's similarly named implementation under `lib/Cube/`. Do not use
`GlobalMmad.cpp` or `LocalMmadMx.cpp` as substitutes for ordinary MmadL1; they
describe different contracts. MX scaling, bias, TA, and TB are separate instances.

Native macros export C interface names such as
`_mlir_ciface_mma_tile_float8_e4m3_t_to_float`. The corresponding MLIR library
call omits `_mlir_ciface_`; PTODSL dispatch prefixes that MLIR name with
`__pto_`.

### 2.2 PTODSL source, registration, and conversion

| Path | Responsibility |
|---|---|
| `bishengir/lib/Template/lib/RegBase/Cube/mmadl1_ptodsl.py` | Typed MmadL1 wrappers, `_mmadl1_body`, `MMAD_TEMPLATES`, `EXPLICIT_INSTANTIATIONS`, CLI/self-test |
| `bishengir/lib/Template/lib/RegBase/Cube/nd2nz_fixpipe_ptodsl.py` | Typed ND2NZ/Fixpipe wrappers, shared transfer bodies, template/instantiation dictionaries, CLI/self-test |
| `bishengir/lib/Template/lib/RegBase/Cube/cube_ptodsl_utils.py` | `SPECIALIZATIONS`, probe construction, generation/extraction, conditional events |
| `bishengir/lib/Template/lib/RegBase/Cube/PTODSL/instantiations/` | Checked-in standalone generated helper modules |
| `bishengir/lib/Conversion/HIVMTemplatesToPTO/CMakeLists.txt` | Resource copy/install list and generated exact-symbol registry |
| `bishengir/lib/Conversion/HIVMTemplatesToPTO/PTODSLTemplateRegistry.cpp` | Exact lookup, dependency import, native-call ABI validation |
| `bishengir/lib/Conversion/HIVMTemplatesToPTO/Cube/MmadL1TemplateSelection.cpp` | Reuses native naming, records selected native/PTODSL names |
| `bishengir/lib/Conversion/HIVMTemplatesToPTO/Cube/MmadL1PTODSLAdapter.cpp` | Effective pointers, rank-4 metadata, scratch bases and control arguments |
| `bishengir/lib/Conversion/HIVMTemplatesToPTO/Cube/MatmulRegionToPTO.cpp` | Structured Cube matching and rewrites, ND2NZ/Fixpipe adaptation, L1 zero-fill |
| `bishengir/lib/Conversion/HIVMTemplatesToPTO/Cube/PTODSLTemplateImporter.{h,cpp}` | Existing helper symbol constants, explicit import table, instantiation validation |
| `bishengir/lib/Conversion/HIVMTemplatesToPTO/HIVMTemplatesToPTO.cpp` | Materialization and conversion pass orchestration, selected-contract diagnostics |
| `bishengir/lib/Conversion/HIVMAVEToPTOASVMI/HIVMAVEToPTOASVMI.cpp` | Pointer/type legality and surrounding VMI lowering; FP8 preflight support |

Compiler resources are loaded relative to the executable:
`../lib/bishengir/ptodsl/cube/`. Python runs during deliberate regeneration,
not during normal kernel compilation. These helpers are functions, not kernel
launch entry points.

### 2.3 Tests and planning references

Conversion tests:

- `bishengir/test/Conversion/HIVMTemplatesToPTO/mmadl1-specializations-ptodsl.mlir`
- `bishengir/test/Conversion/HIVMTemplatesToPTO/cube-tail-descriptor-strides-ptodsl.mlir`
- `bishengir/test/Conversion/HIVMAVEToPTOASVMI/preflight-pointer-cast-cube-fp8.mlir`
- Other tests under both conversion directories: inspect their names and `RUN:`
  lines for exact dispatch, descriptor, negative-contract, and fallback examples.

Runtime tests:

- `bishengir/test/Integration/PTOASBridge/template_runtime/a5/Cube/MmadL1/native-instances/test_mmadl1_native_instances.py`
- `bishengir/test/Integration/PTOASBridge/template_runtime/a5/Cube/Nd2Nz/native-instances/test_nd2nz_native_instances.py`
- `bishengir/test/Integration/PTOASBridge/template_runtime/utils.py`
- `bishengir/test/Integration/PTOASBridge/README.md`

Planner references:

- [Template dispatch and inventory](ptodsl-template-dispatch-and-inventory.md)
- [Native instance classification](../inventory/npuir-template-instance-classification.md)
- [Per-instance test triage](../inventory/ptodsl-template-test-triage.md)
- [Python environment setup](common-python-environment-installation.md)
- [Simulator workflow](../../NPUIR/coding-guide/simulator-workflow.md)
- [Hardware runner](../hardware-benchmark-runner.md)

Some older planning/readme files mention `nd2nz_mmadl1_64_ptodsl.py`,
`mmadl1_64_ptodsl.py`, old `__pto_mmadl1_*` symbols, a fixed 64x64 helper,
or a 256 KiB L0 half-buffer. The current split Python files, exact native-name
dispatch, and native A5 32 KiB half-banks supersede those details. Confirm any
historical instruction against current source before applying it.

## 3. Environment and working-tree preparation

### 3.1 Preserve the user's work and record the baseline

```bash
export ASCEND_NPU_IR_ROOT="$HOME/AscendNPU-IR"
export PLANNER_ROOT="$HOME/Planner"
export NPUIR_BUILD="$ASCEND_NPU_IR_ROOT/build"
export PTOAS_BUILD="$ASCEND_NPU_IR_ROOT/build-ptoas"
export CUBE="$ASCEND_NPU_IR_ROOT/bishengir/lib/Template/lib/RegBase/Cube"
export CONV="$ASCEND_NPU_IR_ROOT/bishengir/lib/Conversion/HIVMTemplatesToPTO"
export INST="$CUBE/PTODSL/instantiations"
export RUNTIME="$ASCEND_NPU_IR_ROOT/bishengir/test/Integration/PTOASBridge/template_runtime"
export MMAD_RUNTIME="$RUNTIME/a5/Cube/MmadL1/native-instances/test_mmadl1_native_instances.py"
export ND_RUNTIME="$RUNTIME/a5/Cube/Nd2Nz/native-instances/test_nd2nz_native_instances.py"
export LIT="$NPUIR_BUILD/bin/llvm-lit"
export GUIDE_WORK="$(mktemp -d /tmp/ptodsl-instance.XXXXXX)"
cd "$ASCEND_NPU_IR_ROOT"
git status --short
git diff --cached --stat
git diff --cached
git diff
```

Read applicable `AGENTS.md` files. Distinguish staged from unstaged edits; do not
reset, unstage, reformat, or overwrite unrelated work. During the original audit,
`cube_ptodsl_utils.py` and `nd2nz_fixpipe_ptodsl.py` had additional unstaged
edits explaining probes and renaming several ND2NZ parameter labels. Those
edits are now committed in `51e347d8`; they do not establish a different operand
meaning.

### 3.2 Python for generation

Use a Python interpreter matching the PTOAS binding ABI and packages from the
same pinned checkout/build. On this machine the following was verified:

```bash
export PTO_PYTHON="$HOME/.venv/npuir-sim-system/bin/python3"
export PTOAS_BIN="$PTOAS_BUILD/tools/ptoas/ptoas"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PTOAS_BUILD/python:$ASCEND_NPU_IR_ROOT/third-party/ptoas/ptodsl${PYTHONPATH:+:$PYTHONPATH}"
"$PTO_PYTHON" -c 'import sys, ptodsl; from ptoas.mlir import ir; print(sys.executable); print(ptodsl.__file__); print(ir.__file__)'
```

The package paths should identify this build/checkout, not an unrelated PTOAS
installation. An editable install can intercept imports despite `PYTHONPATH`:
the separate `~/llvm-workspace/PTOAS_Markham/.venv` did so during this audit.
Resolve the environment before regenerating resources. Current local PTOAS
bindings use CPython 3.10; do not reuse them in a 3.11 process.

Generation and lit tests do not require an NPU launch. Runtime tests additionally
need CANN, PyTorch, `torch_npu`, Ascend Triton, and either A5 hardware or the
operator simulator. See section 10 for that setup. A missing `libhccl.so` during
`torch_npu` import usually means CANN runtime libraries have not been sourced.

## 4. Step 1: identify the exact native instance

Create an instance record before editing:

```text
Native MLIR symbol:
CCE source and registration macro:
Target architecture:
Input / accumulator / output dtypes:
Logical transpose and precision flags:
Memory spaces, ranks, layouts:
Logical dimensions versus physical descriptor sizes/strides:
Init, optional events, bias/scaling/unit flags:
PTODSL entry symbol and generated filename:
Chosen ABI route and argument adaptation:
Conversion test / runtime test:
Expected surrounding native fallback dependencies:
```

Useful source searches:

```bash
rg -n 'float8_e4m3_t|REGISTER_MMA_TILE|mma_tile_core|L1Mmad' "$CUBE/LocalMmad.cpp"
rg -n 'ND2NZ|nd2nz|strides|offset|MAX_LEN' \
  "$CUBE/nd2nz.cpp" "$CUBE/compat/DMA/Cbuf/nd2nz.cpp" "$CUBE/include/DMA/ND2NZ.h"
rg -n 'getOpLibraryCallName|mma_tile_|nd2nz_' \
  "$ASCEND_NPU_IR_ROOT/bishengir/lib/Dialect/HIVM" \
  "$ASCEND_NPU_IR_ROOT/bishengir/lib/Conversion/HIVMToStandard"
```

For the FP8 example, distinguish these four spellings:

| Layer | Type |
|---|---|
| Native CCE | `float8_e4m3_t` |
| MLIR | `f8E4M3FN` |
| PTODSL | `pto.f8e4m3` |
| PyTorch | `torch.float8_e4m3fn` |

FP8 has one byte per element, C0 is 32 elements, the inner M fractal is 16,
and accumulation is f32. Its B transfer follows the B8 path shared with INT8;
this does not make FP8 an integer arithmetic specialization.

Confirm actual native dispatch from a minimal compiled Triton testcase. The
runtime utility can recompile its `bcmlir` (or `ttadapter`) with the bridge
disabled and inspect IR after `convert-hivm-to-std`. TA/TB, IEEE/HF32, bias,
MX, and datatype suffixes are distinct identities: do not infer them solely
from a Python test label.

## 5. Step 2: add conversion and runtime coverage

### 5.1 Conversion tests

Add the smallest structured operation exercising the instance to an existing
relevant `.mlir` file. Follow that file's `RUN:` line; a bare
`--convert-hivm-templates-to-pto` invocation does not test the PTODSL resource
route unless the appropriate option/pipeline is enabled.

For MmadL1, the committed FP8 test uses:

- A5 module target `Ascend950PR_9579`.
- A/B `memref<5x5x16x32xf8E4M3FN, #cbuf>` and C
  `memref<5x5x16x16xf32, #cc>`; outer extents deliberately differ from 64x64.
- `already_set_real_mkn`, `normalized_in_L0C`, and
  `fixpipe_for_result_already_inserted = true`.
- Init `i1`, actual M/K/N as index values, seven disabled sync operands `-1`.
- Checks for the exact call, absence of the old `hivm.hir.mmadL1`, the imported
  definition and instantiation attribute, and typed `pto.mad` operations.

For a completed implementation, also check accumulation (`pto.mad_acc`),
resource reuse for repeated calls, and the relevant rejection boundaries.
Use or extend existing tests for dynamic actual extents, descriptor offsets,
tail/parent strides, unsupported flags, missing resources, and ABI mismatch.
Do not weaken those checks to admit unrelated contracts.

The FP8 pointer regression is separate: rank-4
`hivm.hir.pointer_cast` must become `!pto.ptr<f8E4M3FN, l1>` with no residual
HIVM pointer cast or address-space attribute.

For ND2NZ, cover non-contiguous source rows and destination parent pitch. The
committed `16x9`, source row stride 17, destination `1x1x16x32` case reaches the
narrow one-byte regime. Its currently failing expected call must not be
treated as passing coverage; see section 12.

Run the focused test before implementation and record the expected failure.
Do not reinterpret an environment failure as a useful red test.

### 5.2 Runtime test entries

Extend `INSTANCE_CASES` in the family runtime module; reuse its minimal Triton
kernel, seeded input generation, CPU oracle, launch, synchronization, and
numerical comparison. Tests launch kernels directly; they must not invoke the
whole `run_comparison_flow.sh` workflow internally.

The FP8 additions are:

```python
# MmadL1
InstanceCase("f8e4m3-nn", "mma_tile_float8_e4m3_t_to_float",
             torch.float8_e4m3fn, torch.float32, False, False)
# ND2NZ
InstanceCase("f8e4m3", "nd2nz_float8_e4m3_t",
             torch.float8_e4m3fn, torch.float32, False)
```

Thread `is_fp8` as a `tl.constexpr` launch option and use
`other=0.0 if is_fp8 else 0` in masked loads, including transpose branches.
The floating zero preserves floating-point padding behavior; integer zero
can lead to a different cast/padding path before the template is reached.

Compute the oracle from inputs **after conversion to FP8**, then convert those
quantized values to f32 for CPU matmul. Comparing against pre-quantized random
f32 inputs would include input quantization error in the compiler test.

Keep existing numerical tolerances unless a measured reason supports changing
them. Current non-BF16 floating runtime checks use `atol=0.15, rtol=0.02`;
integer checks are exact. MmadL1's BF16-output check uses `atol=0.5, rtol=0.02`.

### 5.3 Shape matrix

Use the existing curated matrix rather than a full Cartesian product:

| Global M/N/K | Block M/N/K |
|---|---|
| 13/17/9 | 16/16/16; 64/64/64 |
| 63/65/67 | 16/32/16; 32/16/32; 32/64/64 |
| 64/64/64 | 64/64/64 |
| 257/257/257 | 64/64/64; 128/128/128; 128/256/128; 256/128/64; 64/128/128; 128/64/64 |

These 12 cases cover masked tails, asymmetric blocks, K iteration, large Triton
tile decomposition, and varied grids. Grid size is
`ceil(M/BLOCK_M) * ceil(N/BLOCK_N)`, not a separate matrix axis. `num_ctas`
is distinct and remains at the Ascend default.

Triton dimensions are M/N/K; the MmadL1 helper and generator CLI are explicitly
M/K/N. Do not silently swap N and K. Large Triton tiles do not necessarily
produce large helper operands: inspect actual lowered calls. To prove
helper-internal K splitting or a rare descriptor branch, add a targeted probe
or conversion/runtime case that actually reaches it.

## 6. Step 3: implement the PTODSL source

### 6.1 MmadL1 edit checklist

1. Add the `SPECIALIZATIONS` tuple in `cube_ptodsl_utils.py`:
   `(input_dtype, accumulator_dtype, element_bytes, C0, a_transpose, b_transpose, tf32_mode)`.
   FP8 NN is `(pto.f8e4m3, pto.f32, 1, 32, False, False, None)`;
   FP8 TA sets only the A-transpose field to true.
2. Add a typed `@pto.func(returns=None)` wrapper in `mmadl1_ptodsl.py`, using
   the existing ABI order below. Delegate the sequence to `_mmadl1_body`.
3. Register its logical Python name in `MMAD_TEMPLATES`.
4. Register `(logical_name, exact_exported_symbol, specialization_key)` in
   `EXPLICIT_INSTANTIATIONS`. For this example the key is
   `mmadl1_f8e4m3_f32_nn` and the symbol is
   `__pto_mma_tile_float8_e4m3_t_to_float`.
5. Add the `make_probe_kernel()` selection branch, including matching ND2NZ,
   output dtype, and Fixpipe pre-quantization choice. FP8 uses f32 output and
   no output pre-quantization.
6. For FP8 call `_mmadl1_body(..., element_bytes=1, elements_per_c0=32,
   b_transpose=False, int8_b8=True)`. The historical `int8_b8` parameter names
   shared one-byte transfer behavior; it also applies to FP8.

The existing wrapper ABI contains **38 arguments**:

| Positions, zero-based | Values |
|---|---|
| 0–4 | A L1 pointer, B L1 pointer, C L0C pointer, A L0A scratch base, B L0B scratch base |
| 5 | `init: i1` |
| 6–8 | Actual M, K, N as i64 |
| 9–12 | Wait L1A, wait L1B, release L1A, release L1B events as i64 |
| 13 | Initial L0 ping-pong event/bank as i64 |
| 14–21 | A sizes[0..3], then A strides[0..3] |
| 22–29 | B sizes[0..3], then B strides[0..3] |
| 30–37 | C sizes[0..3], then C strides[0..3] |

`mat/acc/left/right` in PTODSL pointer annotations correspond to
`l1/l0c/l0a/l0b` in printed MLIR. All 24 metadata fields remain in the ABI,
even where a wrapper currently consumes only A/B `size_1` for physical pitch.
Do not remove unused parameters or assume Python `*args` is supported by the
typed PTODSL frontend. Signature cleanup is a separate task.

### 6.2 Preserve the shared MmadL1 algorithm

- Derive effective A/B/C pointers from actual memrefs. Offsets are already
  included in those pointers; do not add descriptor offsets twice.
- Earlier layout passes establish fractal layout validity. The adapter checks
  rank, type agreement, spaces, and static strided metadata without imposing
  one fixed whole-tile shape.
- Use 32 KiB half-banks in each 64 KiB L0A/L0B buffer. Convert byte capacity
  to element capacity before pointer offsets and K planning.
- Compute the K capacity from aligned actual M and N, use the minimum A/B
  capacity, and fall back to a full 64 KiB buffer when half capacity is zero.
- Wait for scratch reuse; wait for L1 input only on the first internal K slice;
  release L1 after the final copy; order MTE1 and M; initialize only when
  `init && first_internal_slice`; otherwise accumulate; signal scratch reuse.
- Optional events use negative values to mean disabled. Omitted sync lists
  normalize to seven `-1` values. Current structured support requires the final
  three explicit native sync operands to be `-1`.
- Logical B transpose is distinct from transfer `transpose`. NN commonly
  emits `pto.mte_l1_l0b {transpose = true}` to realize L0B packing; TB takes a
  different source-layout path.
- HF32 uses its explicit round-even mode. IEEE uses absence of `tf32_mode`.

### 6.3 B8 transfer correction from the committed FP8 work

For aligned physical N, the B8 L0B transfer must count complete C0-sized K
groups. The committed shared-body correction is:

```python
k_c0_blocks = (k_actual + c0 - one) // c0
m_step = k_c0_blocks * (c0 // fractal)  # 2 * ceil(k_actual / 32) for B8
```

Using `ceil(k_actual / 16)` instead is insufficient for a partial 32-element
group, such as actual K=16. Preserve the separate segmented branch when the
16-column physical N extent is not aligned to C0=32. That branch advances
the destination by one packed K group and copies with `m_step=2`.

This earlier shared change also affects INT8 NN. The audit found the checked-in
INT8 resource still contained the old aligned-N expression; see section 12.
The FP8 TA follow-up preserves that existing resource at the user's request;
its regeneration is deferred to a separate correction. Do not claim all
existing resources reproduce from Python while this known drift remains.

### 6.4 ND2NZ edit checklist and descriptor semantics

Add a typed wrapper in `nd2nz_fixpipe_ptodsl.py`, register it in
`ND2NZ_TEMPLATES`, add its explicit instantiation, and wire probe selection.
The current six-argument pointer helper ABI is:

```text
src GM pointer, dst L1 pointer, rows, columns,
source row stride IN BYTES, destination loop-3 stride
```

The common body emits:

```python
pto.mte_gm_l1_frac(
    src_gm, dst_l1, pto.FractalMode.ND2NZ,
    shape=(rows, cols),
    src_layout=(src_row_stride_bytes,),
    dst_group=(1, 1, dst_loop3_stride, 0),
    ctrl=(0, False),
)
```

The current structured adapter computes source row bytes as
`src.stride[0] * element_bytes`, and destination pitch as
`dst.stride[0] / dst.stride[2]`. Tail views retain their parent allocation's
physical pitch. For example, `1024 / 16 = 64` must survive even for a view
containing just one logical row. Do not reconstruct this pitch from current
tail extents or treat it as an arbitrary padded-column count.

Read the native special cases before expanding support: native ND2NZ uses
destination stride 1 for bias or one-byte inputs with columns <32, and uses
per-row transfers when source row stride reaches `MAX_LEN_UNIT16` (65535).
The simple shared PTO body/current adapter does not independently encode all
those branches. Preserve their behavior through a verified lowering or implement
and test them; do not claim full native equivalence from a typed wrapper alone.

The ND2NZ matcher currently also requires result-free, decomposed,
`dst_continuous` GM rank-2 to L1 rank-4 with equal element types, explicit source
sizes, and compatible static strides. Padding/init forms require separate
handling. Defining a correct instruction body still leaves exact-name dispatch,
entry ABI, and materialization to finish.

### 6.5 Reference status for the ten F16/BF16/F32 instances

The following was checked against the native registrations, current PTODSL
source/resource lists, structured matcher, and runtime cases at commit
`51e347d8`. Every listed native variant has a CCE implementation in
`LocalMmad.cpp` and a runtime case. **Working native execution or execution
through enabled fallback is separate from having a PTODSL implementation.**

| Exact native symbol | Runtime instance ID | Current explicit PTODSL resource |
|---|---|---|
| `mma_tile_bfloat16_t_to_float` | `bf16-nn` | `mmadl1_bf16_f32_nn.mlir` |
| `mma_tile_bfloat16_t_to_float_ta` | `bf16-ta` | Absent; native fallback path |
| `mma_tile_bfloat16_t_to_float_ta_tb` | `bf16-ta-tb` | Absent; native fallback path |
| `mma_tile_bfloat16_t_to_float_tb` | `bf16-tb` | `mmadl1_bf16_f32_tb.mlir` |
| `mma_tile_half_to_float` | `f16-nn` | `mmadl1_f16_f32_nn.mlir` |
| `mma_tile_half_to_float_ta` | `f16-ta` | Absent; native fallback path |
| `mma_tile_half_to_float_ta_tb` | `f16-ta-tb` | Absent; native fallback path |
| `mma_tile_half_to_float_tb` | `f16-tb` | `mmadl1_f16_f32_tb.mlir` |
| `mma_tile_float_to_float` | `f32-ieee-nn` | `mmadl1_f32_f32_ieee_nn.mlir` |
| `mma_tile_float_to_float_hf32` | `f32-hf32-nn` | `mmadl1_f32_f32_hf32_nn.mlir` |

The PTODSL export for each implemented row is exactly `__pto_` plus the native
symbol. There is no `_ieee` suffix on the exported F32 IEEE symbol, even though
its filename and Python specialization key include `ieee`.

The integration README records prior 12-shape simulator passes for the six
implemented rows: F16 NN/TB, BF16 NN/TB, and F32 IEEE/HF32 (72 configurations).
It also records a fallback-based F16 TA `small-b16` pass. These are historical
runtime reports, not new runtime results from this documentation update.
The source/resource mapping above was rechecked directly, and these five lit
tests were run successfully for this update:

```bash
"$LIT" -v \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/mmadl1-specializations-ptodsl.mlir" \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/mmadl1-f16-f32-nn-ptodsl.mlir" \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/mmadl1-native-fallback-ptodsl.mlir" \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/mmadl1-selection-general-ptodsl.mlir" \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/mmadl1-selected-template-failure-ptodsl.mlir"
```

### 6.6 What NN, TA, TB, and TA+TB mean

The mathematical result always has logical shape MxN with reduction K. The
runtime testcase stores transposed operands in different physical GM shapes,
loads them, and uses `tl.trans` to recover the logical operands:

| Variant | Physical GM A | Physical GM B | Logical multiplication | Native L1 A/B tags | L1-to-L0 A/B transfer transpose flags |
|---|---|---|---|---|---|
| NN | MxK | KxN | A @ B | `zN` / `zN` | false / true |
| TA | KxM | KxN | A_physical.T @ B | `nZ` / `zN` | true / true |
| TB | MxK | NxK | A @ B_physical.T | `zN` / `nZ` | false / false |
| TA+TB | KxM | NxK | A_physical.T @ B_physical.T | `nZ` / `nZ` | true / false |

The transfer flags in this table describe the native non-B8 paths used by F16
and BF16; TA entries are instructions to reproduce from CCE, not claims of
existing PTODSL support. L0A remains `zN`, L0B remains `nZ`, and L0C keeps its
accumulator layout. A logical transpose changes the source L1 layout and how
the transfer reads it; it does not mean swapping the logical M/K/N arguments
or adding the same transpose flag to both transfers.

The source of these rules is:

- `LocalMmad.cpp::TransToTag`: false -> `zN`, true -> `nZ`.
- `include/catlass/gemm/tile/copy_l1_to_l0a_a5.hpp`: `zN -> zN` versus
  non-B8 `nZ -> zN` specializations.
- `include/catlass/gemm/tile/copy_l1_to_l0b_a5.hpp`: non-B8 `zN -> nZ` versus
  `nZ -> nZ` specializations.
- `include/catlass/detail/tag_to_layout.hpp` and
  `include/catlass/gemm/helper.hpp`: physical layout and alignment definitions.

The A header's non-B8 TA specialization has a misleading comment mentioning
"B8"; its `enable_if` explicitly excludes INT8/FP8/packed FP4. Read the actual
type constraints and layout tags, not only that comment.

Native dimension reconstruction in `mma_tile_core` also changes with transpose:

```text
l1M = TA ? A.size[0] * A.size[3] : A.size[1] * A.size[2]
l1K = TA ? A.size[1] * A.size[2] : A.size[0] * A.size[3]
l1N = TB ? B.size[1] * B.size[2] : B.size[0] * B.size[3]
```

These are physical allocation dimensions used for the L1 layouts, not a
replacement for actual runtime M/K/N. Equal square extents can conceal a wrong
interpretation; use distinct physical extents and non-symmetric inputs.

Native symbol naming is implemented in
`bishengir/lib/Dialect/HIVM/IR/LibraryFunctionOpInterface/LibraryFunctionOpInterfaceImpl.cpp`,
in `NoMaxRankExternalModel<MmadL1Op>::getOpLibraryCallName`. Suffixes are
appended in order `_ta`, `_tb`, `_hf32`. The naming code checks optional
attribute presence; mirror real lowered unit attributes and omit inactive
ones rather than inventing explicit false attributes in hand-written tests.

### 6.7 Reusing the implemented F16/BF16 NN and TB paths

Both input families occupy two bytes per element, have C0=16, and accumulate
into f32 L0C. Their typed wrappers use the same control flow and transfer
geometry; BF16 must still use BF16 pointers/MAD operands, not reinterpret the
data as F16.

For NN, the existing A transfer reads `zN` without transpose, and the B
transfer reads `zN` into `nZ` with transpose. For TB, only the B source-layout
branch changes in the current shared body:

```text
A: m_start=0, k_start=k_offset/C0,
   m_step=ceil(M/16), k_step=ceil(k_actual/C0), transpose=false

B NN: m_start=ceil(k_offset/16), k_start=0,
      m_step=ceil(k_actual/16), k_step=ceil(N/C0), transpose=true

B TB: m_start=0, k_start=k_offset/C0,
      m_step=ceil(N/16), k_step=ceil(k_actual/C0), transpose=false
```

The expressions above describe the existing non-B8 controls, with source pitch
from the physical descriptor and destination pitch from the L0 layout. They
are not byte offsets. Preserve event order and the 38-argument ABI while
adding typed siblings; do not put a second complete loop in each wrapper.

`_mmadl1_body` already accepts `b_transpose`, so TB is selected with
`b_transpose=True` in the wrapper and a corresponding `SPECIALIZATIONS` entry.
The implemented references are `mmadl1_f16_f32_tb` and
`mmadl1_bf16_f32_tb`; their exact native names end in `_tb`.

The runtime modules currently store F16 results to F16 GM and BF16 results to
BF16 GM, even though their native symbol ends in `_to_float`. That symbol
describes the f32 accumulator, not the final Fixpipe output dtype. Input type,
accumulator type, and output-store type must be considered separately.

### 6.8 Implementing the missing TA and TA+TB PTODSL paths

This is an implementation recipe for future work; this guide update does not
add these compiler implementations.

1. Start with F16 or BF16 NN for TA, and the matching TB helper for TA+TB.
   Add distinct exact symbols ending in `_ta` or `_ta_tb`; do not redirect
   them to the unchanged NN/TB helper.
2. Extend shared-body specialization to represent A transpose explicitly. At
   the reviewed baseline, `SPECIALIZATIONS` had only a B-transpose field.
   The FP8 TA implementation now adds an explicit A-transpose field and B8
   staging (section 6.11); F16/BF16 still need their non-B8 A path. Update
   all tuple consumers, wrappers, and probe selection consistently.
3. Implement the native non-B8 A `nZ -> zN` transfer. Its source logical tile
   coordinate is still `(0, k_offset)`, but the load controls exchange the
   coordinate roles: `m_start=ceil(k_offset/16)`, `k_start=0`,
   `m_step=ceil(k_actual/16)`, `k_step=ceil(M/C0)`, `transpose=true`.
   Derive source pitch from the native `nZ` row stride and destination pitch
   from the `zN` L0A column stride. Trace them through the actual rank-4 view;
   do not assume unchanged NN descriptor interpretation.
4. TA leaves the existing NN B transfer in place. TA+TB combines the new TA
   A transfer with the already implemented TB B transfer. Preserve actual
   M/K/N, f32 accumulation, init semantics, bank selection, and events.
5. Honor native alignment helpers in capacity planning: A's M alignment is
   16 for `zN`, C0 for `nZ`; B's N alignment is C0 for `zN`, 16 for `nZ`.
   F16/BF16 have C0=16, so these numbers happen to match. They differ for
   F32 and FP8; a future generic A-transpose change must not hardcode that
   coincidence.
6. Add wrappers, dictionaries, generated resources, importer entries, and
   CMake registration using the normal workflow. Then extend the exact
   A-transpose specialization guard in `matchMmadL1Contract` (currently only
   FP8 E4M3 TA) with support for the newly implemented contracts. Removing the guard
   without implementing A staging is not sufficient.
7. Update fallback tests deliberately. The existing
   `mmadl1-native-fallback-ptodsl.mlir` uses F16 TA specifically because its
   resource is absent. Once implemented, that case should check successful
   exact import or move to an appropriate positive test; preserve fallback
   coverage using another genuinely absent native instance.
8. Test TA and TA+TB independently with asymmetric actual dimensions,
   distinguishable data, physical descriptors, tails, and multiple K blocks.
   Check the imported A and B transfer controls plus `mad`/`mad_acc`, then
   require exact PTODSL selection during the numerical tests.

Do not add a GM transpose kernel or unplanned L1/UB scratch merely to emulate
TA/TB: the native path performs the layout conversion during L1-to-L0 staging.
If a different implementation becomes necessary, document its memory policy
and verify it against the native contract.

**Probe caveat:** `make_probe_kernel()` retains its original NN-oriented ND2NZ
staging and rank-4 metadata, including when it selects a transpose helper.
Its caller is used for generation/extraction and is discarded from standalone
resources. Generation/extraction and PTOAS acceptance do not establish
numerical correctness of this caller. The minimal Triton runtime module
constructs the physical inputs and computes the oracle independently.
`SPECIALIZATIONS` retains explicit logical A/B transpose fields; adding those
fields does not require changing the existing probe's packing behavior.

### 6.9 F32 IEEE versus HF32

Both use f32 inputs, f32 accumulation/output, four bytes per element, and C0=8.
That C0 differs from the 16-element inner M fractal. Preserve full-control
MTE operands and source descriptor pitch rather than copying a 16-bit helper
and changing only the pointer types.

- `mma_tile_float_to_float` maps to `mmadl1_f32_f32_ieee` with no `tf32_mode`
  on either MAD form. Runtime ID `f32-ieee-nn` uses `input_precision="ieee"`.
- `mma_tile_float_to_float_hf32` maps to `mmadl1_f32_f32_hf32`, passing
  `pto.Tf32Mode.ROUND_EVEN` to the shared body. Runtime ID `f32-hf32-nn` uses
  `input_precision="hf32"`. Native CCE enables HF32 mode before its loop and
  disables it afterward; the PTODSL sequence expresses the mode on MAD ops.
- The two exported names and resources remain distinct. Keep tests that
  verify HF32 presence for HF32 and absence for IEEE, including accumulation.
  Do not make IEEE silently use HF32 or infer precision solely from dtype.
- Current explicit PTODSL F32 coverage is NN. Native F32 transpose variants
  exist but require separate resources and the corresponding layout support.
  F16/BF16 TA instructions are not evidence that F32 TA already works.

The current runtime tests compare against CPU f32 matmul with their established
floating tolerance and use small-magnitude random inputs. That is useful
integration coverage, but it is not a bit-exact HF32 rounding oracle. For a
precision-mode change, add appropriately sensitive values and a reference
that models the intended precision, without loosening existing comparisons.

### 6.10 Selecting these variants for runtime validation

After the environment setup in section 10, direct script filters can select all
ten native cases:

```bash
export MMADL1_INSTANCE_FILTER=bf16-nn,bf16-ta,bf16-ta-tb,bf16-tb,f16-nn,f16-ta,f16-ta-tb,f16-tb,f32-ieee-nn,f32-hf32-nn
export MMADL1_SHAPE_FILTER=small-b16,native-b64
```

Run that same selection through the native and bridge commands in section 10
with separate caches. The two-shape subset produces 20 PASS lines per flow;
with the shape filter unset it produces 120. At the documented baseline,
four TA/TA+TB instance IDs need native fallback. For numerical regression of
the six already implemented PTODSL targets, use:

```bash
export MMADL1_INSTANCE_FILTER=bf16-nn,bf16-tb,f16-nn,f16-tb,f32-ieee-nn,f32-hf32-nn
unset MMADL1_SHAPE_FILTER
```

That selection has 72 cases per flow. Check the exact PTODSL selected symbol
for each target and keep unrelated ND2NZ/Fixpipe fallback visible. For pytest,
use `-k` instead of these environment filters; collect the selection first:

```bash
python3 -m pytest --collect-only -q "$MMAD_RUNTIME" \
  -k '(f16 or bf16 or f32)'
python3 -m pytest --collect-only -q "$MMAD_RUNTIME" \
  -k '(f16 or bf16 or f32) and not (f16-ta or bf16-ta)'
```

### 6.11 FP8 E4M3 TA implementation (2026-10-19)

`mma_tile_float8_e4m3_t_to_float_ta` is registered by
`REGISTER_MMA_TILE_TA(cbuf, cc, 4, float8_e4m3_t, float, float)` in
`LocalMmad.cpp`. The implementation uses AtlasA5 (native arch 3510/5102),
f8E4M3FN inputs, f32 accumulation, no bias/I4/unit flag, L1 A=`nZ`, L1 B=`zN`,
L0A=`zN`, and L0B=`nZ`. Both hardware transfers use `transpose=true`.

The typed wrapper `mmadl1_f8e4m3_f32_ta` exports exactly
`__pto_mma_tile_float8_e4m3_t_to_float_ta` in
`PTODSL/instantiations/mmadl1_f8e4m3_f32_ta.mlir`. It uses the existing
**structured 38-argument pointer/scalar ABI**. The generic resolver's native
memref ABI check remains strict; a late native call to this exact symbol
cannot bypass its structured adapter. Exact registry, CMake copy/install,
explicit importer and selected-call materialization all include this entry.

The B8 A path must follow `copy_l1_to_l0a_a5.hpp`, not the non-B8 TA recipe:

- Capacity planning rounds M to C0=32; L0A destination pitch still uses
  `ceil(M/16)`. Actual M/K/N are independent of physical descriptor extents.
- For even `ceil(M/16)`, copy `2*ceil(k_actual/32)` 16-wide K units,
  starting at `ceil(k_offset/16)` with k-start zero.
- For odd `ceil(M/16)`, loop over `ceil(k_actual/32)` packed K groups,
  copy m-step 2 and advance the destination by `ceil(M/16)*16*32` elements.
  Native `MakeLayout` pads L0K to 32, so a partial K group still needs both
  16-wide units. A transfer with `ceil(k_actual/16)` loses this property.
- A/B source pitch is physical descriptor `stride[0]/512`, where a B8 fractal
  has 16*32 elements. Effective pointers retain descriptor offsets once.
  Tail views must not replace parent pitch with their current `size[1]`.
- Keep native split-K capacity, 32 KiB ping-pong banks, first-slice waits,
  final-slice releases and `init && first_slice` MAD initialization. For TA,
  retain native per-operand order: wait A, copy A, release A on its final
  slice, then wait B on its first slice, copy B, release B on its final slice.
  Hoisting B wait before A copy/release changes the event dependency contract.

`mmadl1-specializations-ptodsl.mlir` contains the concise dispatch check for
the exact TA instance. `mmadl1-fp8-ta-ptodsl.mlir` keeps the detailed ABI,
descriptor offset/parent pitch, packed transfer geometry, event order, and
typed MAD checks together; its aligned partial-K and K=1025/M=48 cases cover
the other distinct geometry conditions. The odd-M parent-pitch case is shared
between the ABI and geometry pipelines instead of duplicated in a second file.
`nd2nz-fp8-e4m3-ptodsl.mlir` groups the E4M3 ND2NZ helper and fallback cases;
the general cube-tail descriptor test remains focused on its original F16 and
Fixpipe coverage.
Existing `mmadl1-selected-template-failure-ptodsl.mlir` and
`native-call-resolver-abi-error.mlir` retain generic sync and ABI rejection;
`mmadl1-native-fallback-ptodsl.mlir` retains missing-resource fallback.
The scope review removed duplicate FP8 TA negative tests and an extra fallback
case. Adding this entry does not implement TA+TB or other TA types.

The runtime ID is `f8e4m3-ta`, with all 12 curated shapes. Its bridge assertion
requires the exact PTODSL symbol. MmadL1 evidence filenames now include the
shape ID. After the scope reduction below, all eight existing MmadL1 resources
remain byte-identical to HEAD. The new FP8 TA helper regenerates exactly;
the previously documented INT8 NN generator/resource drift remains deferred.

For numerical reproduction, use section 10 with
`MMADL1_INSTANCE_FILTER=f8e4m3-ta` and no shape filter (12 cases per flow).
Use fresh native/bridge caches. The original broader audit also ran FP8 NN
and INT8 NN, but the retained TA implementation leaves their emitted bodies
unchanged. The deferred INT8 resource correction is a separate regression
task; do not expand every TA follow-up into unrelated dtype matrices.
At the initial TA validation, the target's remaining native calls in VMI
are `nd2nz_float8_e4m3_t` and
`fixpipe_nz2nd_float_to_float_4d_to_2d_gm`; L1 zero-fill already lowers to PTO.
A strict `FALLBACK=0` object-emission check rejects exactly these two native
calls. The numerical kernel therefore needs `FALLBACK=1`; the TA helper
itself is PTODSL.

The INT8 NN regression kernel retains native `nd2nz_int8_t`,
`set_l1_2d_int8_t`, and
`fixpipe_nz2nd_int32_t_to_int32_t_4d_to_2d_gm`. Its MmadL1 calls are exactly
`__pto_mma_tile_int8_t_to_int32_t`; these three surrounding native families
still require `FALLBACK=1`.

Three target PTOAS probes use `--specialization f8e4m3_f32_ta` with
M/K/N `32/16/32`, `13/33/9`, and `64/1025/32 --accumulate`. Emit with
`--emit-mlir` and lower with section 9.2's pinned PTOAS command. These prove
backend acceptance, including internal K splitting, **not** numerical
execution of the standalone probe or internal-split fixture.

Validation used compiler source baseline `51e347d8`, pinned PTOAS
`d36100d03255e5e8a858c497a4277708d8b889c9`, the CPython 3.10 simulator venv,
and CANN 9.1.0-beta.3 / Ascend950PR_9589. Compiler targets were rebuilt and the
`bishengir-publish-products` component refreshed before the final bridge run.
The following table records validation before the 2026-10-20 scope reduction.
The TA standalone resource is unchanged by that reduction; the INT8 refresh
and standalone caller packing changes used in those checks were reverted.

| Check | Actual result |
|---|---|
| MmadL1 and ND2NZ/Fixpipe generator self-tests | Both PASS |
| MmadL1 standalone regeneration | 9/9 byte-identical to final resources |
| PTOAS A5 VPTO lowering | 3 TA probes + FP8 NN/INT8 NN partial-K probes PASS |
| Both focused conversion directories | 83/84 PASS; only the pre-existing FP8 ND2NZ dispatch failure remains |
| FP8 TA native curated matrix | 12/12 numerical PASS, exact native TA symbol |
| FP8 TA bridge curated matrix | 12/12 numerical PASS, exact PTODSL TA call and no native TA call in all 12 per-shape evidence files |
| FP8 NN regression matrix | 12/12 native + 12/12 bridge numerical PASS, exact symbols verified |
| Strict `FALLBACK=0` on final TA VMI | Expected rejection of ND2NZ/Fixpipe, with no MmadL1 fallback |
| Source/build/install MmadL1 resources | All 9 match |
| Hardware; standalone-probe numerical execution; internal-split numerical execution | Not run; compile/IR checks above do not establish these numerical results |

Evidence, caches, profiles and build logs are outside tracked sources at
`/tmp/ptodsl-fp8-ta.EvSs9R/`. Final target evidence is in
`native-matrix/evidence/` and `bridge-target-matrix-v2/evidence/`; regression
bridge evidence is in `bridge-regression-matrix/evidence/`. Each matrix
requires the complete set of PASS lines as well as exact call inspection.

**Scope reduction (2026-10-20):** retain `transpose_a` in `SPECIALIZATIONS`,
but restore the original probe ND2NZ dimensions, pitches, and rank-4 metadata.
The probe packing edits were not required for standalone helper extraction.
Also revert the unrelated INT8 NN resource refresh and its paired assertion.
The TA transfer body, exact registration, adapter ABI, generated resource,
and target tests are retained. Existing typed helpers emitted by the current
generator match the baseline generator byte-for-byte; all eight asymmetric
existing compound probes match the baseline after normalizing generated
symbol hashes. The prior INT8 bridge numerical evidence applies to the
refreshed resource, not the restored resource. Cleanup check artifacts are in
`/tmp/ptodsl-fp8-ta-cleanup.fgrh6L/`.

After cleanup, both generator self-tests, all six focused conversion tests,
and three A5 VPTO lowering checks (FP8 TA, F16 TB, BF16 TB; M/K/N=13/33/9)
pass. `bishengir-opt` and `bishengir-compile` were rebuilt and the publish
component reinstalled; all nine source/build/install MmadL1 resources match.
The installed optimizer also passes the target dispatch/body FileCheck.
Numerical matrices were not rerun for this cleanup: the TA resource is
byte-identical to the version used for its earlier 12 native/12 bridge passes.

The subsequent scope review kept only the two new TA conversion files:
selection/import/body and folded geometry. Existing generic rejection and
fallback tests remain unchanged. The shared-body source parameter names were
restored, the generalized runtime symbol-override option was removed, and
evidence filename changes are limited to the two migrated FP8 targets. The
ND2NZ runtime expectation names its existing structured helper explicitly.

Reproduction pitfalls found during this implementation:

- Disable Python bytecode writes with `PYTHONDONTWRITEBYTECODE=1`; direct
  generator/import and pytest collection otherwise leave caches beside source
  files. Set pytest's `cache_dir` to scratch as well.
- `msprof` rejects group-writable output directories. Use a fresh scratch
  directory with `umask 077` / `chmod 700` before starting it.
- Simulator socket creation is unavailable in the restricted Codex sandbox;
  execute numerical runs with the required external execution permission.
- This configured ccache writes temporary files under `/run/user/1058`;
  sandbox builds fail there before compiling. Use the approved build context
  (or configure a writable ccache temporary directory in a new environment).
- Existing F16/BF16 row-split Fixpipe resources differ from their generator
  only in placement/reuse of the constant 1.0. They are unrelated to this
  MmadL1 body change and were left untouched. The same differences reproduce
  with the three generator sources extracted from baseline commit `51e347d8`
  into an isolated scratch directory, using the same pinned bindings.


### 6.12 FP8 ND2NZ adapter correction and scope review (2026-10-20)

A requested clean-HEAD comparison stashed all compiler changes, rebuilt
`bishengir-opt` and `bishengir-compile`, ran both conversion directories, then
restored every file and staging boundary and rebuilt again. The baseline
passed 79/80 tests and the restored tree passed 83/84: both failed only
`cube-tail-descriptor-strides-ptodsl.mlir`. Evidence is in
`/tmp/ptodsl-stash-baseline.PhARP3/`. The user then requested the ND2NZ fix.

Reuse the existing `nd2nz_f8e4m3_gm_l1.mlir` resource and six-argument helper;
do not rename it to the native entry or relax the generic resolver's ABI check.
`lookupPTODSLND2NZTemplate()` explicitly matches only native
`nd2nz_float8_e4m3_t`, excluding bias and other dtypes, and locates
`__pto_nd2nz_float8_e4m3_t_gm_l1`. Both the materialization scan and the existing
ND2NZ rewrite use that lookup. Register the ND2NZ rewrite in
`populateHIVMCubeTemplatesToPTOPatterns()` as well: the earlier implementation
defined the pattern but did not populate it. Name lookup alone was insufficient.

The existing adapter retains source/destination offsets, actual source sizes,
source row bytes, and parent destination pitch `stride[0]/stride[2]`. Match the
native B8 rule: columns below 32 use loop-3 stride 1, including dynamic subview
sizes. Preserve native fallback for unsupported padding/init forms, layouts,
and the native per-row workaround at row stride >=65535. Other dtypes and
Fixpipe retain their existing paths. The runtime expectation identifies the
structured helper explicitly and rejects native fallback for the FP8 target.

Extend the existing descriptor-stride test with narrow/wide FP8 transfers,
offsets, dynamic subview columns, and fallback boundaries. No new ND2NZ test
file or generated resource is needed. After the scope review in section 1.5,
only the two TA-specific positive/geometry files remain new; generic negative
and missing-resource tests are reused unchanged.

Final evidence:

| Check | Result |
|---|---|
| Conversion suites | 19/19 HIVMTemplatesToPTO + 63/63 HIVMAVEToPTOASVMI PASS |
| Generator self-tests | MmadL1 and ND2NZ/Fixpipe PASS |
| Existing emitted MmadL1 helpers | All 8 match baseline generator byte-for-byte |
| Existing checked-in MmadL1 resources | All 8 unchanged from HEAD; known INT8 drift remains deferred |
| TA and ND2NZ resource generation | TA reproduces exactly; existing ND2NZ resource unchanged and reproduces exactly |
| Source/build/install resources | All 9 MmadL1 copies match; compiler targets rebuilt and publish component refreshed |
| FP8 ND2NZ curated simulator matrix | 12/12 native + 12/12 bridge numerical PASS; complete shape/grid sets and exact per-shape calls verified |
| FP8 TA affected-caller bridge regression | `small-b16` and `boundary-b32-16-32`: 2/2 numerical PASS, both exact TA and ND2NZ PTODSL calls |
| Strict `FALLBACK=0` on bridge VMI | Rejects only `fixpipe_nz2nd_float_to_float_4d_to_2d_gm`; no native ND2NZ dependency |
| Hardware | Not run |

Numerical/PTOAS evidence is in `/tmp/ptodsl-nd2nz-fix.vfOpWc/`, including
`verified-numerical.json`. Final review, generation comparisons, conversion
logs, and TA caller evidence are in `/tmp/ptodsl-scope-review.m3wF8F/`.
The ND2NZ runtime kernel also exercises the existing FP8 NN MmadL1 helper.
All numerical runs use fresh caches and `FALLBACK=1` for the surrounding
Fixpipe call. The earlier full TA 12/12 matrix in section 6.11 predates this
ND2NZ follow-up; the post-fix TA regression covers the two named cases.

## 7. Step 4: generate and inspect standalone MLIR

### 7.1 Run generator checks

```bash
"$PTO_PYTHON" "$CUBE/mmadl1_ptodsl.py" --self-test
"$PTO_PYTHON" "$CUBE/nd2nz_fixpipe_ptodsl.py" --self-test
"$PTO_PYTHON" "$CUBE/mmadl1_ptodsl.py" --help
"$PTO_PYTHON" "$CUBE/nd2nz_fixpipe_ptodsl.py" --help
```

The self-tests generate registered instances and check source-contract facts.
They do not run kernels, compare against checked-in resources, prove exact
compiler dispatch, or validate numerical correctness.

### 7.2 Emit into scratch before replacing checked-in files

```bash
"$PTO_PYTHON" "$CUBE/mmadl1_ptodsl.py" \
  --emit-instantiation mmadl1_f8e4m3_f32_nn \
  > "$GUIDE_WORK/mmadl1_f8e4m3_f32_nn.mlir"
"$PTO_PYTHON" "$CUBE/nd2nz_fixpipe_ptodsl.py" \
  --emit-instantiation nd2nz_f8e4m3_gm_l1 \
  > "$GUIDE_WORK/nd2nz_f8e4m3_gm_l1.mlir"
```

Use `--emit-instantiation`, not `--emit-mlir`, for checked-in resources.
`--emit-mlir` constructs a temporary launchable probe that calls the helpers;
generation extracts the desired `pto.ptodsl.logical_name`, clones it into a
standalone module, renames it, makes it private, and records
`pto.ptodsl.instantiation`. Probe generation does not execute the kernel.

Inspect before copying:

```bash
rg -n 'func.func|pto.ptodsl|pto.mte_l1_l0|pto.mad|pto.mad_acc|tf32_mode' \
  "$GUIDE_WORK/mmadl1_f8e4m3_f32_nn.mlir"
cat "$GUIDE_WORK/nd2nz_f8e4m3_gm_l1.mlir"
diff -u "$INST/mmadl1_f8e4m3_f32_nn.mlir" "$GUIDE_WORK/mmadl1_f8e4m3_f32_nn.mlir"
diff -u "$INST/nd2nz_f8e4m3_gm_l1.mlir" "$GUIDE_WORK/nd2nz_f8e4m3_gm_l1.mlir"
```

For a new instance, diff against its closest supported neighbor instead.
Check symbol, argument order/types, address spaces, instantiation attribute,
runtime dimensions, transfer controls, both MAD modes, and precision attributes.
Generated output must have a real body, not just a declaration or probe entry.
If it contains calls, confirm their definitions are available to the importer;
the existing Cube explicit importer only clones the selected helper, whereas
the generic registry imports dependencies recursively.

After successful emission and review, copy the files to `INST`. Avoid redirecting
directly onto an existing resource: a failed generator would truncate it.

```bash
cp "$GUIDE_WORK/mmadl1_f8e4m3_f32_nn.mlir" "$INST/mmadl1_f8e4m3_f32_nn.mlir"
cp "$GUIDE_WORK/nd2nz_f8e4m3_gm_l1.mlir" "$INST/nd2nz_f8e4m3_gm_l1.mlir"
```

For shared-body edits, regenerate affected existing instances into scratch too.
Review semantic differences before updating them. File generation is not a
request to rename all historical files or reorganize the resource tree.

## 8. Step 5: register, adapt, rebuild, and install

### 8.1 Registration and call adaptation

For the existing Cube importer path:

1. Add a symbol constant in `Cube/PTODSLTemplateImporter.h`.
2. Add `(file, symbol, instantiation)` to `kTemplateResources` in the `.cpp`;
   update its `std::array` size. It was 17 in the committed baseline and
   becomes 18 with the FP8 TA entry.
3. Add the source MLIR file to `PTOAS_PTODSL_CUBE_RESOURCES` in CMake.
4. Confirm the existing MmadL1 selection accepts the exact native symbol through
   the registry and its structured adapter supports the actual operation.
   Add datatype legality/adaptation only where needed; avoid a second naming
   implementation.
5. For ND2NZ, complete the chosen entry route. The committed type branch in
   `PTODSLND2NZToCall` is insufficient by itself: its initial exact lookup fails,
   and pass orchestration currently materializes only selected MmadL1 Cube
   helpers. A completed structured ND2NZ route must import its helper before
   calling it. Alternatively, supply a native-ABI exact entry for the generic
   resolver. Renaming without adapting arguments is insufficient.

CMake scans registered MLIR lines matching `func.func.*@__pto_` and builds
`PTODSLTemplateRegistry.inc`. Keep the exported entry name on the function
declaration line. Duplicate exported symbols are configure-time errors. The
generated registry is a build artifact; do not edit it manually.

### 8.2 Surrounding dtype support

For FP8, the committed implementation also extends pointer legality in
`HIVMAVEToPTOASVMI.cpp::isSupportedPtrElementType()` with
`type.isFloat8E4M3FN()`. This allows Cube pointer handling; it is not a claim
that all FP8 vector arithmetic is supported.

The L1 zero-fill rewrite in `MatmulRegionToPTO.cpp` now admits f16 and
`f8E4M3FN`, computes bytes from element width, and retains the positive
multiple-of-32-byte guard. Do not hardcode `num_elements * 2` for new dtypes.

Keep such surrounding fixes focused and add the appropriate regression test.
The large VMI diff in `77f981ba` contains substantial formatting churn; reproducing
that churn is not part of adding a template instance.

### 8.3 Rebuild and refresh the correct resource tree

Use the existing configured build; do not casually reconfigure LLVM or rebuild
the native CCE libraries for a Python template edit.

```bash
cmake --build "$NPUIR_BUILD" --target bishengir-opt bishengir-compile -j2
```

Changing CMake or a `configure_file` input normally triggers regeneration in the
existing Ninja build. The exact registry embeds symbols into C++, so a new
entry needs a rebuild even if no handwritten C++ changed. If diagnosing missing
resource refresh, explicitly regenerate the **existing** configuration:

```bash
cmake -S "$ASCEND_NPU_IR_ROOT/third-party/llvm-project/llvm" -B "$NPUIR_BUILD"
cmake --build "$NPUIR_BUILD" --target bishengir-opt bishengir-compile -j2
```

That source directory is the current build's `CMAKE_HOME_DIRECTORY`; verify it
in `CMakeCache.txt` before reusing the command on a different checkout.

Check source/build equality and the registry:

```bash
cmp "$INST/mmadl1_f8e4m3_f32_nn.mlir" \
  "$NPUIR_BUILD/lib/bishengir/ptodsl/cube/mmadl1_f8e4m3_f32_nn.mlir"
cmp "$INST/nd2nz_f8e4m3_gm_l1.mlir" \
  "$NPUIR_BUILD/lib/bishengir/ptodsl/cube/nd2nz_f8e4m3_gm_l1.mlir"
rg -n 'float8_e4m3' \
  "$NPUIR_BUILD/tools/bishengir/bishengir/lib/Conversion/HIVMTemplatesToPTO/PTODSLTemplateRegistry.inc"
```

If runtime uses `build/install/bin`, refresh installed compiler products too:

```bash
cmake --install "$NPUIR_BUILD" --component bishengir-publish-products
cmp "$INST/mmadl1_f8e4m3_f32_nn.mlir" \
  "$NPUIR_BUILD/install/lib/bishengir/ptodsl/cube/mmadl1_f8e4m3_f32_nn.mlir"
```

Alternatively use the build-tree compiler deliberately. Keep binary and
resources from the same prefix; a new `build/bin/bishengir-opt` lit pass does
not establish that an older `build/install/bin/bishengir-compile` has the change.

Rebuild PTOAS only if its frontend/bindings/backend actually changed:
`cmake --build "$PTOAS_BUILD" -j2`. Regenerating a helper with an already
supported dtype does not itself require a PTOAS rebuild.

## 9. Step 6: run conversion and PTOAS lowering checks

### 9.1 Focused lit commands

```bash
"$LIT" -v \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/mmadl1-specializations-ptodsl.mlir" \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/cube-tail-descriptor-strides-ptodsl.mlir" \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/mmadl1-fp8-ta-ptodsl.mlir" \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/nd2nz-fp8-e4m3-ptodsl.mlir" \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMAVEToPTOASVMI/preflight-pointer-cast-cube-fp8.mlir"
```

To inspect the failing ND2NZ pipeline without FileCheck:

```bash
"$NPUIR_BUILD/bin/bishengir-opt" \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/nd2nz-fp8-e4m3-ptodsl.mlir" \
  --convert-hivm-templates-to-pto='use-ptodsl-template=true' \
  --convert-hivm-to-std --resolve-hivm-ptodsl-template-calls \
  -o "$GUIDE_WORK/cube-tail.converted.mlir"
rg -n 'call @|func.func private' "$GUIDE_WORK/cube-tail.converted.mlir"
```

After focused checks pass, run affected directories:

```bash
"$LIT" -v "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO"
"$LIT" -v "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMAVEToPTOASVMI"
```

For substantial shared compiler changes, run the broader repository check when
appropriate: `cmake --build "$NPUIR_BUILD" --target check-bishengir -j2`.
Record pre-existing failures separately. Do not claim a green suite when only
one test ran or when a new failure was excluded.

### 9.2 Compile a probe through PTOAS

Generate a launchable compound probe to test the PTODSL/PTOAS backend path:

```bash
"$PTO_PYTHON" "$CUBE/mmadl1_ptodsl.py" \
  --emit-mlir --specialization f8e4m3_f32_nn --m 13 --k 17 --n 9 \
  > "$GUIDE_WORK/fp8-probe.mlir"
"$PTO_PYTHON" "$PTOAS_BIN" \
  --pto-arch=a5 --pto-backend=vpto --pto-level=level3 --emit-vpto \
  "$GUIDE_WORK/fp8-probe.mlir" -o "$GUIDE_WORK/fp8-probe.vpto.mlir"
test -s "$GUIDE_WORK/fp8-probe.vpto.mlir"
```

Use `--accumulate` and targeted shapes for additional changed branches. The
probe validates generated PTO and backend acceptance, but bypasses NPU-IR
exact selection/adapter behavior and does not execute numerically. Both it and
the compiler conversion tests are necessary evidence.

## 10. Step 7: run native and bridge numerical tests

### 10.1 Runtime setup

Use the established runtime venv and CANN installation; paths below assume the
current local build layout. Select `CANN_ROOT` from the actual installation
(`set_env.sh` must exist), rather than copying an unrelated host's SDK path.

```bash
export CANN_ROOT="${CANN_ROOT:-${ASCEND_HOME_PATH:-}}"
test -f "$CANN_ROOT/set_env.sh"
source "$PLANNER_ROOT/NPUIR/tools/source_npuir_simulator_env.sh"
export TRITON_NPU_COMPILER_PATH="$NPUIR_BUILD/install/bin"
export BISHENG_INSTALL_PATH="$CANN_ROOT/tools/bishengir/bin"
export TRITON_PTOAS_PATH="$PTOAS_BIN"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export PYTEST_ADDOPTS="-o cache_dir=$GUIDE_WORK/pytest-cache ${PYTEST_ADDOPTS:-}"
export TRITON_ALWAYS_COMPILE=1
export TRITON_DEBUG=1
python3 -c 'import sys, torch, torch_npu, triton; print(sys.executable); print(triton.__file__)'
```

The setup script defaults to `~/.venv/npuir-sim-system`, target
`Ascend910_9589`, disabled FFTS, and `TRITON_SIMULATOR_CLEAN_EXIT=1`. It expects
installed NPU-IR products. Hardware hosts can use their established compatible
venv/CANN setup instead; the hardware runner reference describes a separate
Python 3.11 installation, which is not interchangeable with these PTOAS 3.10
bindings without rebuilding/installing the matching packages.

If PTOAS or the simulator cannot find shared libraries, follow
`configure_ptoas_env()` in the repository bridge runner. Relevant local paths:

```bash
export LD_LIBRARY_PATH="$PTOAS_BUILD/lib:$PTOAS_BUILD/python/ptoas/mlir/_mlir_libs:$ASCEND_NPU_IR_ROOT/build-ptoas-llvm/lib:${LD_LIBRARY_PATH:-}"
```

For simulator launches, put its runtime libraries first (as the existing runner
does); this avoids unintentionally selecting a real-device runtime stub:

```bash
export SIM_SOC=Ascend950PR_9589
export LD_LIBRARY_PATH="$CANN_ROOT/tools/simulator/$SIM_SOC/lib:$CANN_ROOT/runtime/lib64/stub:$CANN_ROOT/lib64:$LD_LIBRARY_PATH"
```

Do not use that simulator-specific library override for a real hardware run.

### 10.2 Select cases correctly

For **direct Python execution**, environment filters are honored by `__main__`:

```bash
export MMADL1_INSTANCE_FILTER=f8e4m3-nn
export ND2NZ_INSTANCE_FILTER=f8e4m3
export MMADL1_SHAPE_FILTER=small-b16,native-b64
export ND2NZ_SHAPE_FILTER=small-b16,native-b64
```

Use this smoke subset first; unset the shape filters to run all 12 shapes for
the selected instance. The filters accept comma-separated names and reject
unknown names. The older README example `boundary-b64` is not a current shape
ID; consult `SHAPE_CASES`.

For **pytest**, environment filters do not narrow collection because the
parameter matrix is created at module import time. Use pytest selectors:

```bash
python3 -m pytest --collect-only -q "$MMAD_RUNTIME" -k f8e4m3
python3 -m pytest -q -s "$MMAD_RUNTIME" -k f8e4m3
python3 -m pytest -q -s "$ND_RUNTIME" -k f8e4m3
```

Direct script execution includes the simulator clean-exit workaround after
all cases finish. Pytest does not execute that `__main__` cleanup branch.

### 10.3 Native baseline, then identical bridge cases

Run the default NPU-IR path first with fresh cache/output directories:

```bash
export NATIVE_RUN="$GUIDE_WORK/native"
mkdir -p "$NATIVE_RUN"/{cache,dump,evidence,logs,profile}
export TRITON_CACHE_DIR="$NATIVE_RUN/cache"
export TRITON_DUMP_DIR="$NATIVE_RUN/dump"
export TEMPLATE_TEST_EVIDENCE_DIR="$NATIVE_RUN/evidence"
export ASCEND_PROCESS_LOG_PATH="$NATIVE_RUN/logs"
export TRITON_ASCEND_COMPILE_FLOW=npuir
unset BISHENGIR_ENABLE_PTOAS_BRIDGE BISHENGIR_PTOAS_BRIDGE_MODE
set -o pipefail
msprof op simulator --kernel-name='*' --soc-version="$SIM_SOC" --core-id=0 \
  --output="$NATIVE_RUN/profile/mmadl1" python3 "$MMAD_RUNTIME" \
  2>&1 | tee "$NATIVE_RUN/mmadl1.log"
msprof op simulator --kernel-name='*' --soc-version="$SIM_SOC" --core-id=0 \
  --output="$NATIVE_RUN/profile/nd2nz" python3 "$ND_RUNTIME" \
  2>&1 | tee "$NATIVE_RUN/nd2nz.log"
```

Then run the identical cases through the PTODSL bridge in a separate cache:

```bash
export BRIDGE_RUN="$GUIDE_WORK/ptodsl"
mkdir -p "$BRIDGE_RUN"/{cache,dump,evidence,logs,profile}
export TRITON_CACHE_DIR="$BRIDGE_RUN/cache"
export TRITON_DUMP_DIR="$BRIDGE_RUN/dump"
export TEMPLATE_TEST_EVIDENCE_DIR="$BRIDGE_RUN/evidence"
export ASCEND_PROCESS_LOG_PATH="$BRIDGE_RUN/logs"
export TRITON_ASCEND_COMPILE_FLOW=ptoas
export BISHENGIR_ENABLE_PTOAS_BRIDGE=1
export BISHENGIR_PTOAS_BRIDGE_MODE=ptodsl
export FALLBACK=1
export PTOAS_AICORE_LL_MODULE="$NPUIR_BUILD/install/lib/meta_op.aic.c310.bc"
msprof op simulator --kernel-name='*' --soc-version="$SIM_SOC" --core-id=0 \
  --output="$BRIDGE_RUN/profile/mmadl1" python3 "$MMAD_RUNTIME" \
  2>&1 | tee "$BRIDGE_RUN/mmadl1.log"
msprof op simulator --kernel-name='*' --soc-version="$SIM_SOC" --core-id=0 \
  --output="$BRIDGE_RUN/profile/nd2nz" python3 "$ND_RUNTIME" \
  2>&1 | tee "$BRIDGE_RUN/nd2nz.log"
```

`FALLBACK=1` above deliberately permits surrounding unconverted instances; it
does not relax proof for the target. For AIV fallback, PTOAS normally derives
the sibling `.aiv.` bundle; `PTOAS_AIVECTOR_LL_MODULE` can override it. Repeat
with `FALLBACK=0` once the complete tested kernel is intended to be native-free.
If strict mode fails on a different missing family, record that dependency.

On A5 hardware, omit `msprof op simulator` and execute the same Python modules
or selected pytest cases in each configured flow. Verify the target device and
use the hardware CANN libraries.

### 10.4 Evidence and acceptance

The scripts print `PASS instance=... selected_symbol=...` after numerical
comparison. With the two-shape smoke filters above, require two PASS lines per
script/flow; with shape filters unset, require 12. `msprof` can return zero
even when its child fails or does not finish, so its exit status alone is
insufficient.

```bash
rg '^PASS instance=' "$NATIVE_RUN/mmadl1.log" "$BRIDGE_RUN/mmadl1.log"
rg '^PASS instance=' "$NATIVE_RUN/nd2nz.log" "$BRIDGE_RUN/nd2nz.log"
rg -n 'func.call @(__pto_)?(mma_tile_float8_e4m3_t_to_float|nd2nz_float8_e4m3_t)\(' \
  "$BRIDGE_RUN/evidence"
```

For completed MmadL1 migration, require
`selected_symbol=__pto_mma_tile_float8_e4m3_t_to_float` in every selected case.
For completed exact ND2NZ migration, require
`selected_symbol=__pto_nd2nz_float8_e4m3_t`. A native selected symbol is
compatibility evidence only. Do not change the expected spelling to fit a
legacy helper merely to make this assertion green.

MmadL1 selection evidence files include the native symbol and shape ID;
its runtime caller now supplies `evidence_tag=shape.name`. ND2NZ still uses
the native symbol alone and overwrites evidence for later shapes. Use a
separate evidence directory per ND2NZ case when durable per-shape proof is
needed. Triton dumps/caches retain additional artifacts.

After smoke passes, unset `MMADL1_SHAPE_FILTER` and `ND2NZ_SHAPE_FILTER`, create
fresh run directories, and repeat the full selected-instance matrix. Rerun
existing instances affected by shared changes, especially INT8 for B8 edits.
Broad Q2/Q3 tests follow focused validation when relevant; they do not replace
it.

## 11. Debugging and fixes to preserve

| Symptom | Investigate / action |
|---|---|
| Python import/binding failure | Print interpreter and package paths; match CPython ABI; check editable-install redirects and pinned PTOAS build |
| Generator self-test passes, runtime still old | Regenerate MLIR, refresh CMake copies/registry, rebuild compiler, install products if used, use a fresh Triton cache |
| Resource exists but operation stays native | Compare exact exported name with `__pto_` + actual native symbol; inspect compiled registry and executable-relative file availability |
| `incompatible native call ABI` | Generic resolver found the exact resource but its entry does not match the native declaration; supply an adapter, not a looser ABI check |
| Structured call emitted but helper absent | Connect pass materialization/import for that family; importer table membership alone does not run an import |
| `missing pre-generated PTODSL resource` | Check the selected compiler prefix, `lib/bishengir/ptodsl/cube`, source/build/install equality, and CMake list |
| Wrong `pto.ptodsl.instantiation` | Align generated attributes with importer tuple and intended resource; regenerate from source |
| Selected MmadL1 rejects contract | Inspect rank, static strided metadata, actual M/K/N, init, TA/bias/I4/unit flags, and sync operands; preserve unsupported-contract diagnostics |
| FP8 fails before template conversion | Confirm floating masked-load padding, FP8 pointer legality, L1 zero-fill dtype/byte count, and the pointer preflight regression |
| Tiny FP8/INT8 K or N produces wrong values | Check C0=32, aligned B8 `m_step`, segmented B transfers, narrow ND2NZ behavior, and actual padded descriptor values |
| Tail view writes into the wrong L1 region | Preserve parent physical pitch and source row bytes; compare strides and offsets rather than only logical extents |
| First K block correct, later blocks fail | Inspect init/accumulate branch, outer K iterations versus internal K slices, effective input offsets, event ordering, ping-pong reuse |
| Simulator stalls | Examine producer/consumer events, optional `-1` guards, bank reuse, and AIC/AIV participation; do not remove waits to force progress |
| Runtime passes with a native target symbol | `assert_expected_template` accepted fallback; tighten target evidence, not the numerical tolerance |
| Native testcase fails too | Fix/understand the native fixture or dependency first; this is not established PTODSL regression evidence |
| INT8-TB multi-K native link fails on `_mlir_ciface_vadd_1d_int32_t` | Existing native C310 library gap; retain the explicitly reduced INT8-TB matrix and record the dependency |

For synchronization bugs, distinguish intra-block AIC/AIV events from FFTS
cross-core synchronization. Historical bridge work found different meanings
for similarly named `pto.sync.*` operations across vendored and current PTOAS
contracts. Check the pinned dialect/backend before changing event operations.

For dtype conversion bugs, keep rank-4 Cube signed/signless byte pointers
distinct from vector byte-carrier conventions. An unsigned-to-signed pointer
cast cannot always be repaired by treating all one-byte types identically.

## 12. Audited state of the FP8 example

These are results from the existing local tools on 2026-10-19. No compiler
source, staged content, or generated checked-in resource was changed while
writing this guide. No compiler rebuild, simulator run, or hardware run was
performed for the audit.

| Check | Observed result |
|---|---|
| `mmadl1_ptodsl.py --self-test` | PASS |
| `nd2nz_fixpipe_ptodsl.py --self-test` | PASS |
| Regenerate `mmadl1_f8e4m3_f32_nn` into scratch | Byte-identical to checked-in resource |
| Regenerate `nd2nz_f8e4m3_gm_l1` into scratch | Byte-identical to checked-in resource |
| Irregular FP8 probe, M=13/K=17/N=9, PTOAS A5 VPTO lowering | PASS; non-empty VPTO output |
| `mmadl1-specializations-ptodsl.mlir` with existing `build/bin` tools | PASS |
| `preflight-pointer-cast-cube-fp8.mlir` | PASS |
| `cube-tail-descriptor-strides-ptodsl.mlir` | FAIL: expected FP8 PTODSL ND2NZ call remains native |
| Regenerate `mmadl1_i8_i32_nn` into scratch | Differs: checked-in resource retains old aligned-N B8 `m_step` |
| FP8 simulator/hardware matrix | Not rerun for this documentation task |

### 12.1 ND2NZ dispatch gap: do not repeat the false-positive path

The originally audited chain was:

1. Native dispatch names the operation `nd2nz_float8_e4m3_t`.
2. Exact lookup asks for `__pto_nd2nz_float8_e4m3_t`.
3. The committed resource exports `__pto_nd2nz_float8_e4m3_t_gm_l1` instead.
4. `PTODSLND2NZToCall` fails its initial lookup before reaching the new dtype
   branch. Native lowering creates a two-memref call to
   `@nd2nz_float8_e4m3_t`.
5. The generic resolver cannot find an exact entry, so the native call stays.
6. With fallback enabled, the runtime assertion permits that native call.

The failing lit output confirmed this exact native call. A future fix must
address name, ABI, and import together. A six-argument pointer helper cannot
simply replace the two-memref native declaration. The pass's Cube import scan
also currently collects MmadL1 rather than ND2NZ resources. Preserve these
facts when choosing the final adapter design. The explicitly requested
structured-adapter correction in section 6.12 now closes this gap while
preserving the native ABI guard and unsupported-form fallback.

### 12.2 Shared INT8 resource drift

The new FP8 wrapper uses the shared B8 implementation, whose aligned-N transfer
was corrected in Python. Regenerating `mmadl1_i8_i32_nn.mlir` shows exactly the
same correction is missing from its existing generated body. This is a concrete
example of why source self-tests and a new resource passing are insufficient:
normal compilation reads checked-in/copied MLIR, not the latest Python body.
Handle that regeneration and affected INT8 regressions as a separate correction;
do not silently regenerate it as part of a documentation-only task.

**Implementation follow-up:** the FP8 TA work initially refreshed this resource
and added a focused assertion. Both were reverted on 2026-10-20 at the user's
request to keep unrelated existing instances unchanged. The discrepancy remains
the same as the baseline audit; section 6.11 implements only the FP8 TA instance.

## 13. Completion checklist and extending this guide

### 13.1 Definition of done for one instance

- [ ] Exact native name and source registration are recorded.
- [ ] Architecture, dtype, transpose/precision, layout, metadata, sync, and
      initialization contracts are understood.
- [ ] A native runtime testcase reaches the requested instance and passes.
- [ ] Shared PTODSL source implements the native behavior needed by the contract.
- [ ] Generator dictionaries, typed wrapper, and probe selection are connected.
- [ ] Standalone MLIR is generated, inspected, and reproducible.
- [ ] All affected existing resources are regenerated/reviewed after shared edits.
- [ ] CMake resource list, exact registry, and applicable importer agree.
- [ ] Entry ABI is correct; argument adaptation is implemented in the chosen route.
- [ ] The running binary and its build/install resource directory are current.
- [ ] Focused conversion tests verify exact selection and helper body; relevant
      negative/descriptor tests remain valid.
- [ ] PTOAS accepts the generated path through VPTO/object lowering as applicable.
- [ ] Identical native/bridge runtime cases pass numerically; target selection
      evidence proves PTODSL rather than accepted native fallback.
- [ ] Full curated target matrix and affected shared consumers were exercised,
      or explicit unexecuted cases/blockers are recorded.
- [ ] Unrelated native fallback dependencies are listed; strict `FALLBACK=0`
      results are recorded when the full kernel is meant to be native-free.
- [ ] Documentation/inventory state reflects the evidence, not just file presence.
- [ ] User changes and staging boundaries are preserved; generated caches, logs,
      objects, and profiles are not added to source control.

Review both index and worktree, because the user may already have staged work:

```bash
git -C "$ASCEND_NPU_IR_ROOT" diff --check
git -C "$ASCEND_NPU_IR_ROOT" diff --cached --check
git -C "$ASCEND_NPU_IR_ROOT" status --short
git -C "$ASCEND_NPU_IR_ROOT" diff --stat
git -C "$ASCEND_NPU_IR_ROOT" diff --cached --stat
```

Report the exact implemented symbol, resource, ABI route, tests and shape counts,
fallback symbols, and any unrun or failing checks. Do not describe a helper as
complete solely because generation succeeded.

### 13.2 Adding another family

Reuse the process, not MmadL1's specific argument list:

1. Locate the original native source, registration macro, and real dispatch name.
2. Trace the operation at the structured conversion boundary and native-call ABI.
3. Choose a native-ABI exact entry or a deliberate structured adapter.
4. Share the algorithm across typed wrappers while retaining one exact entry per
   native instance. Keep architecture/precision/layout differences explicit.
5. Generate standalone MLIR, register resources, wire import and adaptation.
6. Add focused dispatch/body/rejection tests and native-first numerical tests.
7. Vary the family's semantic axes: DMA rank/extents/strides/chunks; reductions
   rows/width/chunks; elementwise extents/vector widths/program count; attention
   sequence/head dimensions and query/key blocks.
8. Extend this guide with source paths, concrete commands, descriptor units,
   observed failures, and fixes demonstrated by tests.

The Planner inventory proposes semantic directories and per-native-name file
addresses. Current Cube resources still use shorter specialization filenames
in a shared instantiation directory. Follow the active code layout for an
incremental instance; coordinate any broader layout migration separately.

### 13.3 Copy-and-fill user prompt

Copy the prompt below into a new agent conversation. Fill in the exact native
symbol list; all other blanks are optional. An empty optional field means
"inspect the repository and use the guide's defaults," not "ask the user to
research it." Specify every requested suffix explicitly when requesting more
than one instance.

```text
Implement new PTODSL template instance(s) in the compiler repository.

REQUIRED
Exact native CCE/MLIR template symbol(s), including any _ta/_tb/_ta_tb/_hf32:
  ________________________________________________________________
  ________________________________________________________________

OPTIONAL CONTEXT (discover from source when left blank)
Compiler repository [default: ~/AscendNPU-IR]: _____________________
Planner repository [default: ~/Planner]: __________________________
Architecture [default: the guide's A5 workflow]: __________________
Native source/registration, if known: _____________________________
Closest implemented reference instance: ___________________________
Input / accumulator / output types: ______________________________
Transpose, precision, bias, scaling, or other required flags:
  ________________________________________________________________
Required layouts, shapes, strides, tails, or reported failing case:
  ________________________________________________________________
Existing conversion test / runtime module and instance IDs:
  ________________________________________________________________
Available runtime environment [hardware / simulator / compile only]:
  ________________________________________________________________
Known dependencies, failures, or constraints to preserve:
  ________________________________________________________________
Related issues, logs, or previous work:
  ________________________________________________________________

Read <Planner repository>/bridge/planning/
cce-to-ptodsl-template-implementation-guide.md before implementation.
Read applicable AGENTS.md files and inspect the current git status, staged
diff, and unstaged diff. Preserve existing work and staging boundaries.

Do the implementation, including the following work where applicable:
1. Confirm each exact native symbol, registration, architecture, descriptor
   contract, layouts, init/accumulation, and synchronization semantics.
2. Check whether it already has a PTODSL resource or only native fallback.
   Reuse verified shared implementations and finish the missing pieces.
3. Add or extend focused conversion/import tests and a minimal numerical
   runtime testcase. Validate the native testcase before the bridge path.
4. Implement typed PTODSL wrappers and shared-body changes. Preserve actual
   dimensions, effective offsets, physical pitch, packing, precision, and
   events. For TA/TB, follow sections 6.5–6.10; do not equate the native
   suffix with the same hardware transpose flag on both operands.
5. Generate standalone MLIR using the matching pinned PTOAS Python bindings.
   Inspect it and regenerate affected existing resources after shared edits.
6. Wire exact-symbol registration, CMake copying/install, importer entries,
   argument adaptation, materialization, and required surrounding dtype
   support. An exact-name entry must have the ABI required by its route.
7. Rebuild the affected compiler targets and refresh installed resources if
   that is the compiler prefix used by tests. Use fresh test caches.
8. Run generator checks, focused lit tests, PTOAS lowering, and the same
   native/bridge curated numerical matrix supported by the environment.
   Verify the target's exact __pto_<native-symbol> call; the runtime helper
   accepting a native fallback call is not proof of migration.
9. Exercise affected existing instances and preserve rejection/fallback
   coverage. Identify unrelated native dependencies; use strict FALLBACK=0
   when the complete kernel is expected to be native-free.
10. Update this guide with any new reproducible pitfalls and fixes, and
    update relevant instance/test tracking based on actual evidence.

Make routine implementation choices from the native source and this guide.
If a required runtime/toolchain is unavailable, finish independently testable
work and clearly report what remains unverified; do not claim numerical passes.
Keep generated logs, caches, profiles, and objects outside tracked sources.
Do not commit or push unless I separately request it.

In the final report, include:
- Exact instances implemented and their generated resources/ABI routes.
- Tests run, selected symbols, numerical shape counts, and results.
- Native fallback dependencies, failing or unrun checks, and remaining work.
```

For example, to request the currently missing F16 A-transpose variants, fill
the required symbols with `mma_tile_half_to_float_ta` and
`mma_tile_half_to_float_ta_tb`, and optionally use
`mma_tile_half_to_float` / `mma_tile_half_to_float_tb` as references and
`f16-ta` / `f16-ta-tb` as runtime IDs. The prompt requests actual implementation
of those instances; the notes in this guide alone do not implement them.
