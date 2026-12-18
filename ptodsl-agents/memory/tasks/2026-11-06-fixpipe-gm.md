# GM FP32 NZ2ND Fixpipe

Objective: exact `fixpipe_nz2nd_float_to_float_4d_to_2d_gm` on current structured adapter architecture.
User authorizes delegated source implementation and fixture changes; user owns ALL generation, builds, conversion/runtime test execution. No dependency edits or runner changes.

Checkout: ~/AscendNPU-IR, celine/merge-new-templates, 26b97628e731bcc9c92a10b9c70c404e9b6eb784. Preexisting dirty: untracked files in third-party/ptoas.
Revisions: Ascend LLVM 95c4693447af2473be62bdee19522cbe596f9e96; PTOAS 5ce40f710f7f83b8d1fb2d8c36647bb811236a49; PTO LLVM fa2fd1f75d742fec91ecf40d98c9c7961647ec42.

Ownership: generator worker owns fixpipe_ptodsl.py and instantiations README; integration worker owns CMake/importer/adapter/pass; tests worker owns conversion and runtime fixtures; coordinator owns task/instance/shared-topic records and final static review. User is sole build/install owner.

Contract: native RegBase/Cube/compat/Fixpipe/Fixpipe.cpp GM NZ2ND core; GM rows/cols from destination sizes (no UB max(cols,stride)), source pitch stride0/stride2, destination row stride, effective pointers include offsets, zero-size destination returns before transfer. Existing supported controls intended quant0/15, relu0/1 and unit flags0/2/3; unsupported controls remain errors. New body follows typed wrapper -> GM rank dispatcher -> GM layout core -> GM transfer.

Gates: source work in progress. Generation, registration build, conversion, PTOAS lowering, native runtime, bridge runtime, hardware all not-run. New resource intentionally absent until user generation. No numerical pass inferred from fixtures.

## Source handoff

Workers completed disjoint source changes and role lessons. Coordinator reviewed generator/adapter/registration/runtime diffs; git diff --check clean. Five new GM conversion fixtures cover descriptors/empty extents, flags, controls, unsupported controls, strict native ABI rejection. Fallback family fixture now uses absent float->half GM. Runtime GM18cases/flow =12shapes+2sequences+4controls, preserving UB18. No runner edits. Check-only2->clear3 numerical runtime remains unimplemented; conversion covers flags2/3. All execution gates remain not-run. Source is ready for generation and validation; no generated resource/materialized-body/numerical success claimed.

## User commands (in order)

```bash
export ASCEND_NPU_IR_ROOT="$HOME/AscendNPU-IR"
export CUBE="$ASCEND_NPU_IR_ROOT/bishengir/lib/Template/lib/RegBase/Cube"
export PYTHONPATH="$ASCEND_NPU_IR_ROOT/build-ptoas-selected/python:$ASCEND_NPU_IR_ROOT/third-party/ptoas/ptodsl"
"$HOME/.venv/npuir-sim-3.6-bridge-support/bin/python" \
  "$CUBE/fixpipe_ptodsl.py" \
  --emit-instantiation fixpipe_nz2nd_float_to_float_4d_to_2d_gm \
  > "$CUBE/PTODSL/instantiations/fixpipe_nz2nd_float_to_float_4d_to_2d_gm.mlir"
# Continue only after successful generation.
cmake --build "$ASCEND_NPU_IR_ROOT/build-selected-template-commits" --target bishengir-opt bishengir-compile -j2
cmake --install "$ASCEND_NPU_IR_ROOT/build-selected-template-commits" --component bishengir-publish-products
"$ASCEND_NPU_IR_ROOT/build-selected-template-commits/bin/llvm-lit" -v \
  "$ASCEND_NPU_IR_ROOT"/bishengir/test/Conversion/HIVMTemplatesToPTO/fixpipe-*.mlir \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/native-fallback-families.mlir"
export FIXPIPE_BUILD_DIR="$ASCEND_NPU_IR_ROOT/build-selected-template-commits"
export FIXPIPE_COMPILER_DIR="$ASCEND_NPU_IR_ROOT/build-selected-template-commits/install/bin"
export FIXPIPE_PTOAS_BUILD_DIR="$ASCEND_NPU_IR_ROOT/build-ptoas-selected"
export FIXPIPE_PTOAS="$ASCEND_NPU_IR_ROOT/build-ptoas-selected/install/bin/ptoas"
bash "$HOME/Planner/bridge/tools/run_fixpipe_parallel.sh" --flow npuir --instances nz2nd-f32-f32-gm --jobs 2
bash "$HOME/Planner/bridge/tools/run_fixpipe_parallel.sh" --flow ptoas --instances nz2nd-f32-f32-gm --jobs 2
```

Generation interpreter is from build-ptoas/CMakeCache.txt. Source generator is fixpipe_ptodsl.py (old combined filename in user example obsolete). Resource must exist before CMake regeneration. Actual install prefix confirmed build/install. Direct runner commands bypass .bashrc selected-build wrappers deliberately to use the compiler just rebuilt; runner retains its existing CANN/runtime setup. Same commands with --instances nz2nd-f32-f32-ub provide UB regression coverage. No need to rebuild PTOAS for these source changes.

## Structural follow-up

User requested GM functions resemble UB functions. Coordinator updated only fixpipe_ptodsl.py: matching docstring structure, m_size/n_size/dst_D aliases, native-style comments, transfer argument grouping and explicit unimplemented NZ2DN dispatcher branch. GM empty guard, actual columns, GM instruction,11arg ABI and control subset retained. Independent generator worker reviewed required native differences read-only. git diff --check clean; no generation/build/tests. Same generation/build/install/test commands above apply; generation equivalence is unverified.

## PTOAS path clarification

User confirmed PTOAS source is AscendNPU-IR/third-party/ptoas, never the standalone PTOAS_Markham checkout for this task. All source edits/reads and PYTHONPATH/tool commands use the submodule and AscendNPU-IR/build-ptoas. The generation command's PTOAS_Markham/.venv/bin/python3 selects only the interpreter recorded by that build's CMake cache, not standalone source/bindings/tools. CMAKE_HOME_DIRECTORY confirms submodule source. No environment or compiler configuration changed.

## Active build correction (user, 2026-11-06)

Supersedes earlier build/ and build-ptoas/ handoff assumptions: active compiler build is AscendNPU-IR/build-selected-template-commits; PTOAS build is AscendNPU-IR/build-ptoas-selected. Cache confirms both install/ prefixes and selected PTOAS Python ~/.venv/npuir-sim-3.6-bridge-support/bin/python. Source remains third-party/ptoas. Use existing fixpipe() shell function or its CANN9.2 wrappers for runtime; they target these selected installs and preserve established runtime setup. Prior instruction to bypass wrappers is superseded. Commands above updated for generation/build/lit; for runtime prefer fixpipe --flow npuir/ptoas --instances nz2nd-f32-f32-gm --jobs 2. No commands executed for generation/build/tests.

## User generation failure — scalar import

User generation stopped at ImportError: ptodsl does not export scalar. Inspected submodule and selected build packages: current scalar public surface is pto.*, including pto.max. Corrected fixpipe_ptodsl.py import to `from ptodsl import pto` and UB scalar.max call to pto.max. No dependency edits. Diff whitespace clean; generation/build/tests not run by agents. User command also lacked shell `>` before resource output path; corrected handoff uses redirection. This import failure precedes GM body generation and establishes no lowering/numerical result.

## User conversion run: 11/13 pass, two FileCheck failures

User ran selected-build llvm-lit on fixpipe-*.mlir and native-fallback-families.mlir:13total,11pass,2fail. GM dynamic and unit-flag fixtures expected arith scalar ops; generated selected-build helper contains pto.cmpi/pto.floordiv. Corrected checks to current PTO scalar syntax, retained signed comparisons and exact operands, added constant3/2 checks for flag branches and pto.max exclusion for GM width. Source algorithm unchanged. Dynamic fixture's second VMI RUN was not reached in user failure; updated its division expectation consistently, pending user rerun. git diff --check clean. No agent test/build/generation execution. Other eleven user passes retained as reported evidence; runtime/lowering still unverified.
