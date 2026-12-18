# Task: dual F32 UB NZ2ND Fixpipe

- Exact native symbol: `fixpipe_nz2nd_dual_float_to_float_4d_to_2d_ubuf`.
- User requested implementation like prior instances, careful token use. User retains generation, build, conversion and runtime execution; none run by agents.
- Checkout: `/home/c50066216/AscendNPU-IR`, branch `celine/merge-new-templates`. Active NPU-IR build `build-selected-template-commits`; PTOAS build `build-ptoas-selected`, source `third-party/ptoas`. Existing submodule untracked content is unrelated and untouched.

## Contract and ownership

Native `compat/Fixpipe/Fixpipe.cpp::copy_matrix_cc_to_ubuf_nz2nd_4d_to_2d_core` chooses hardware ROW/COLUMN split only with no quantization, no ReLU, no channel split, and aligned split geometry. Otherwise `copy_matrix_cc_to_ubuf_split` issues two single transfers, second source pointer offset and subblock 1. F32 supports NO_QUANT and QF322F32_PRE, ReLU0/1; current adapter rejects channel split and ReLU payload modes.

Helper ABI: ACC F32 pointer, UB F32 pointer, rows, cols, outer source stride, fractal source stride, destination row stride (all i64), dual mode i8, unit flag i8, pre-quant i64, scale f32, pre-ReLU i64. Row=1, column=2.

- Generator/coordinator: `fixpipe_ptodsl.py` helper and probe. Generated `.mlir` resource intentionally awaits user execution.
- Integration agent: conversion CMake, importer, exact dispatch and adapter.
- Tests agent: conversion fixtures and focused runtime case.
- Build/install and every test: user.

## Handoff

User preference: no additional testing file. Executed-instruction verification now lives directly in the existing Planner `run_fixpipe_parallel.py`; the proposed `verify_fixpipe_trace.py` file was removed. The runner still records dual-trace.json evidence and fails missing/mismatched instructions. Syntax review only; execution remains user-owned.

Runtime coverage follow-up: dedicated dual shape/control tuples now carry dimensions. COLUMN_SPLIT hardware/scale/ReLU cases use a transposed vector consumer to propagate binding to N; call-operand assertions require mode2, so heuristic selection of ROW_SPLIT fails rather than silently passing. New pure-Python `verify_fixpipe_trace.py` is invoked after msprof completion by Planner's `run_fixpipe_parallel.py`. It decodes executed FIX_L0C_TO_DST XT bits [17:16] for mode and bit18 for subblock, requiring expected hardware mode or paired single transfers to subblocks0/1. Missing evidence fails; results saved as dual-trace.json. New runtime cases and runner integration have syntax/diff review only; user owns execution. Earlier saved native/PTOAS runs had matching hardware ROW_SPLIT XT0x80000010040 and fallback single0/1 XT values. COLUMN_SPLIT runtime is still unverified.

Source edits and static review only; no generation, build, conversion, runtime, PTOAS lowering, or numerical evidence yet. Generate the exact resource before building. New split calls use literal Python subblock `0`, required by pinned PTOAS `_mte_l0c_ub_dst_mode`. Recheck all gates after user executes commands. Do not claim runtime or full native equivalence from source review alone.

Both public single and dual wrappers pass through `_fixpipe_ub_4d_to_2d_body` into `_fixpipe_ub_nz2nd_4d_to_2d_body`, which dispatches to distinct single and dual NZ2ND bodies. This keeps each body close to its native specialization while sharing the outer transform dispatcher and transfer helper. CCE's public dual wrapper branches on a uint8 mode before calling a template-specialized core; the PTODSL adapter supplies its mode as a constant i8 to the dual body, which branches on that argument. The dual core checks hardware eligibility and either calls `_fixpipe_ub_transfer` directly or `_fixpipe_ub_dual_split` for two transfers, matching CCE's `4d_to_2d_core -> nz2nd_core -> (hardware intrin | split -> two intrin)` chain. The split helper uses native half sizes, offsets, and subblocks 0/1. No generation or tests were run after this refactor.

Structural reconciliation: shared UB core now computes source pitch/M/N/destination stride first, then follows the CCE mode geometry, quantization, hardware eligibility and fallback order. Static Python branch keeps existing single-instance emission; runtime row/column branch is required by this helper's i8 ABI. GM already followed native outer/core/intrin hierarchy; source pitch moved ahead of its empty-view guard to match native statement order, and two conversion FileChecks were updated accordingly. The pinned PTOAS unit-flag/ReLU attributes still require branching inside transfer helpers. These are source edits only; regenerate resources and run user-owned gates before validation claims.
