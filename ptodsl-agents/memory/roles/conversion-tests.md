# Conversion-test lessons

Seeded 2026-10-23 from current tests and guide 5.1/6.11/6.12; not newly run.

- Read each RUN pipeline: a bare template pass can bypass the intended PTODSL
  route. Body/ABI/geometry tests and concise dispatch tests serve different
  purposes; extend the closest case and reuse generic negative coverage.
- Current `nd2nz-fp8-e4m3-ptodsl.mlir` expects the explicit `_gm_l1` helper and
  includes unsupported-native cases. Guide descriptions of exact native-name
  FP8 ND2NZ expectations predate that structured adapter correction.
- F16/BF16 TA resources now exist. A historical TA missing-resource example may
  no longer test fallback. Inspect current test content and registry first.
- Use the build skill yourself when tools/resources are stale; coordinate the
  prefix owner. A lit pass with build/bin says nothing about stale install/bin.

Future corrections use [the lesson form](../../templates/lesson.md).

## 2026-10-23 — FP8 TB physical descriptors and build handoff

- Kind: verified source/fixture fact; A5 structured 38-argument MmadL1 ABI.
- Mistake: copying FP8 TA's B physical shape into TB keeps a zN descriptor
  while the native TB contract expects nZ. Attribute-only compile matching can
  hide that mismatch.
- Correction: for actual M=13/K=33/N=9, non-TA A and TB B have packed view
  `2x1x16x32`; TA A has `1x3x16x32`. Preserve parent stride[0]/512 independently
  of the view's size[1]. Split TA+TB M48/K1025/N32 uses B `33x2x16x32`.
- Evidence: native `copy_l1_to_l0b_a5.hpp` nZ-to-nZ specialization (409ff),
  current `mmadl1-fp8-tb-ptodsl.mlir` parse check on NPU-IR `39052909` plus
  task dirty changes; numerical validation belongs to the task record.
- Future check: derive physical shapes from logical transpose and C0 before
  adapting a nearby test. Wait for the build owner's completion signal before
  executing tools: during relink `bishengir-opt` can temporarily be zero-length
  and non-executable, causing a misleading `Permission denied` lit failure.
- Final validation after build-owner handoff: the focused test and all 106
  affected conversion tests pass. This source/test correction was verified
  with exact-body and inlined-geometry pipelines; logs and materialized IR
  live in `~/tmp/fp8-tb-task/integration/`. Both suffixes also assert native
  A release before B wait and B release after copy (LocalMmad171–194).

## 2026-10-23 — IEEE F32 transpose fixture handoff (source review only)

- New IEEE TA/TB/TA+TB fixtures use C0=8 (128 elements per fractal),
  distinct physical extents/parent strides, and explicit native per-operand
  events. A-release precedes B-wait; IEEE MAD operations omit `tf32_mode`.
- The old missing-resource example `mma_tile_float_to_float_ta` becomes a
  supported selection; fallback coverage now requests the distinct absent
  `mma_tile_float_to_float_ta_hf32`. Always recheck fallback fixtures when
  adding an exact registry entry.
- Evidence: source contract in `Cube/LocalMmad.cpp` and A5 non-B8 copy headers;
  fixtures `mmadl1-f32-transpose-ptodsl.mlir`,
  `mmadl1-specializations-ptodsl.mlir`, `mmadl1-native-fallback-ptodsl.mlir`.
  Builds/generation/lit were deliberately NOT RUN at user request; these are
  reviewed expectations, not conversion passes.

## 2026-10-23 — HF32 transpose fixture follow-up (source review only)

- Supersedes the preceding fallback choice: HF32 TA/TA+TB/TB now have source
  support. The missing-resource fixture uses native-supported
  `mma_tile_with_float_bias_float_to_float_ta` instead; native registration is
  `LocalMmad.cpp::REGISTER_MMA_TILE_BIAS_TA(..., float, float, float)`.
- `mmadl1-f32-hf32-transpose-ptodsl.mlir` mirrors IEEE C0=8 geometry and native
  per-operand events, but checks `tf32_mode(round_even)` on MAD/MAD_ACC and
  enables `enable_HF32` in every structured input. Exact symbol suffix order
  is `_ta_hf32`, `_ta_tb_hf32`, `_tb_hf32` (transpose before precision).
- Existing IEEE changes were staged at task start. New edits remain unstaged;
  no build, generation or test execution was performed under user direction.

## 2026-10-23 — ND2NZ typed structured dispatch (source review only)

- Native `nd2nz_half`, `nd2nz_bfloat16_t`, `nd2nz_float` map to existing
  six-operand `__pto_nd2nz_{f16,bf16,f32}_gm_l1` helpers. Exact native names
  identify the migration; helper exports intentionally use typed pointer ABI.
- Non-B8 narrow columns retain destination `stride[0]/stride[2]`; only B8
  overrides it to one. Preserve parent pitch independently of tail dimensions,
  apply descriptor offsets once, and convert source stride elements to bytes.
- Scope now includes native source-element-stride threshold65535 row workaround:
  boundary65534 uses direct DMA;65535 uses one-row DMA with packed destination
  increment C0 and `dst_group=(1,0,parentPitch,0)`. New source expectations in
  `nd2nz-f16-bf16-f32-ptodsl.mlir` require regenerated resources, not old ones.
- `nd2nz-l1-zero-fill-ptodsl.mlir` covers zero fills for F16/BF16/F32 and rejects
  nonzero BF16/F32 fills. Obsolete half-native fallback became INT32 fallback;
  tail-descriptor F16 coverage now expects its structured helper.
- All assertions above are source-reviewed expectations; no builds, generation,
  parsing, lit, lowering or runtime runs were performed at user request.

## 2026-10-23 — One native ND2NZ body across existing dtypes (source only)

- User correction supersedes dtype-scoped large-stride handling: all existing
  wrappers F16/BF16/F32/I8/FP8 share `_nd2nz_body` with the native direct/row-loop
  branch. Regenerate all five resources; old byte resources also need refresh.
- FP8 conversion coverage now selects the helper at65535 instead of fallback,
  checks65534 direct geometry and a narrow large-stride pitch-one row loop.
  `nd2nz-i8-helper-ptodsl.mlir` imports the existing typed pointer helper to
  check its body; it deliberately does not migrate native INT8 dispatch.
- No generation/build/lit was run. Prior note preserving FP8 large-stride
  rejection was an earlier scope choice and no longer describes this source.

## 2026-11-06 — GM Fixpipe uses actual columns and no sub-block ABI operand

- Source inspection: native RegBase Cube compat/Fixpipe/Fixpipe.cpp GM NZ2ND core uses destination sizes[1], while UB uses max(cols,rowStride). GM helper has11arguments (UB12minus subblock); flag/quant/scale/ReLU indices7/8/9/10. Tests cover dynamic descriptors, nonzero offsets and parent pitches, empty rows/columns, controls, flags and incompatible native-call ABI. Missing-resource fallback fixture now uses F32-to-half GM.
- All generator/build/lit/lowering/runtime execution is user-owned and not-run. Assertions are source expectations pending generated GM resource. Future check: preserve GM actual-column semantics, guards and exact imported mte_l0c_gm body rather than accepting generic native fallback.

## 2026-11-06 — Selected PTODSL emits PTO scalar operations

User GM conversion run11/13passed; GM dynamic/unit-flag checks failed because copied UB expectations assumed arith.cmpi/divsi while newly generated GM contains pto.cmpi gt/eq ... signed and pto.floordiv ... signed. Match generated operation dialect explicitly; do not infer scalar syntax from an older UB resource. Keep exact flag constants/operands and empty-view guards asserted. Corrected source checks only; user owns rerun and second dynamic VMI RUN remains unverified. See task2026-11-06-fixpipe-gm.md.

## 2026-11-06 — BF16 GM Fixpipe conversion fixtures (source only)

- Exact native identity is fixpipe_nz2nd_float_to_bfloat16_t_4d_to_2d_gm; HIVM F322BF16 is16 (HIVMAttrs.td:990). It retains GM11operand adapter ABI with destination BF16 and static f32_bf16 PTO conversion. Quant scale is not a BF16 scaling mode. New fixtures cover dynamic metadata/tails/empty extents, unit flags, ordinary conversion/ReLU, selected-invalid controls and native-ABI rejection.
- Source checks use pinned PTO scalar syntax pto.cmpi and pto.floordiv. All generation/build/lit/lowering gates remain not-run under user execution ownership. Future check: require exact BF16 export, BF16 GM pointer and f32_bf16 body; F32 GM or vector casts cannot substitute.

## 2026-11-06 — BF16 UB and I32 GM/UB batch fixtures (source only)

- New exact single instances use a combined positive split-module fixture for dynamic metadata/tails, flags and ReLU, plus combined selected-invalid-control diagnostics. Existing generic native-ABI regressions remain sufficient; avoid copying five per-instance fixtures when shared contracts suffice. New helper-body expectations use pinned pto.floordiv/pto.max/pto.cmpi scalar syntax.
- BF16UB supports F322BF16=16; I32GM/UB support NO_QUANT=0. Destination addresses and source integers must retain BF16/i32 pointer signatures. All generation/build/lit/runtime gates remain user-owned and not-run.

## 2026-11-06 — Audit all cases in existing fallback fixtures

User batch run18/20pass: row-split fixture also contained a singleBF16UB native fallback expectation. New exact BF16UB support invalidated it; earlier review missed this later function. Review every case, not just filename/first functions, when changing registration. New unit-flag checks also assumed dst_mode and nz2nd adjacent, overlooking quant/ReLU options. Allow intervening options or assert individual fields; preserve exact target/body/flag checks. Fixed both fixtures source-only; rerun user-owned. See batch task.
