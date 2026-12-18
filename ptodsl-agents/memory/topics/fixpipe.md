# Fixpipe structure and contract lessons

Current navigation update: 2026-11-23. The dated sections below are historical
source handoffs, not a present support/validation matrix. Their commands/counts
and ABI details must be checked against the active checkout. Old claims that
only one typed wrapper exists and a proposed 25-body hierarchy were removed:
current source has normal CBUF, GM/UB conversion, and dual NZ2ND/NZ2DN variants.
Do not implement speculative placeholders from an old roadmap.

## Reuse the existing hierarchy

`fixpipe_ptodsl.py` and `nd2nz_ptodsl.py` are separate families sharing
`cube_ptodsl_utils.py`; the combined generator is obsolete. Native references:
Cube/Fixpipe.cpp, compat/Fixpipe/Fixpipe.cpp, include/Fixpipe/FixpipeUtils.h.
Start with the closest destination/rank/layout/dual/dtype wrapper. Preserve
native responsibilities: typed wrapper -> destination/rank dispatcher -> layout
body -> transfer, plus native-required dual split/eligibility handling. Do not
copy a sibling's descriptor calculation blindly: normal CBUF is size-driven,
NZ2ND/NZ2DN use layout-specific stride/pitch rules; UB max/subblock behavior is
not GM actual-column behavior. Current normal CBUF F32/BF16 shares an adapter;
dual F32 and I32 siblings reuse UB structure. Exact maps/guards are source facts,
not general support for every quant/ReLU/channel-split combination.

Imitate table, probe, callback/emitter and importer structure line by line where
possible. Only add semantic differences needed by the native contract. Follow
[generator guidance](../../references/generation-integration.md); preserve
imported shared globals/unit flags and selected-invalid diagnostics.
Collection/materialization and rewrite eligibility must both recognize a new
instance; resource packaging alone does not activate it.

Runtime must assert actual caller control values and correct output dtype,
not just a branch in an imported helper. Ordinary Triton arithmetic does not
necessarily select exact Fixpipe controls: earlier control tests deliberately
used explicit IR and must be labelled accordingly. No full-control or hardware
parity claim follows from registration or successful generation. Current
coverage is in source test catalogs; dated tasks retain bounded evidence.

## Historical handoffs (read only for the assigned variant)

## 2026-11-02 — Partial native control support, source only

- User requested all native controls for the exact single FP32 NZ2ND UB instance.
  Source now appends pre_quant:i64, quant_scale:f32, pre_relu:i64 after the
  existing nine helper arguments; sub-block and unit flag remain at 7 and 8.
  Regeneration is required before rebuilding the importer resources.
- Adapter accepts NO_QUANT/QF322F32_PRE and NO_RELU/NORMAL_RELU. Scale defaults
  to 1.0 and promotes f16/bf16 to f32 as native lowering does. Python masks
  FP32 scale bits with 0xffffe000 to match native set_pre_quant_scale, then
  emits qf322f32_pre_scalar. ReLU uses normal_relu. Combinations branch in
  Python because PTO mode attributes are static.
- Full requested equivalence remains incomplete: local PTO verifier only
  allows channel split with NZ2NZ; native NZ2ND permits an independent bit.
  Scalar/vector ReLU require payload operands and lower register setup,
  whereas the native helper forwards pre_relu without supplying that state.
  Do not invent an alpha or scaling-buffer address. LEAKY_RELU, P_RELU and
  channel_split remain explicit adapter errors. No PTO dependency edits.
- Positive controls conversion fixture updated; new unsupported-controls
  negative fixture; dynamic/flag ABI checks updated. Python AST and diff
  whitespace checked only. No generation, builds or tests executed. Existing
  runtime cases do not numerically exercise the new scaling/ReLU paths.

## 2026-11-02 — Current controls and focused test additions (supersedes partial-control notes)

- Dependency edits from an attempted raw-intrinsic route were reverted. User
  prohibits third-party/ptoas changes; dependency checkout remains clean.
  Current source accepts quant 0/15, ReLU 0/1; helper ABI is original nine
  arguments plus pre_quant:i64, quant_scale:f32, pre_relu:i64. Adapter masks
  FP32 scale bits [31:13]; PTODSL has no public scalar bitcast in pinned source.
  Quant selection and loop3 preparation belong to NZ2ND body; transfer helper
  encodes ReLU/unit flags and emits structured mte_l0c_ub.
- Channel split is incompatible with this NZ2ND instance. Do not describe it
  simply as a missing valid UB NZ2ND feature. Native forwarding alone does
  not establish valid hardware combinations. General UB channel-split claims
  differ between public documentation versions; scope conclusions to NZ2ND.
- Added four runtime ControlCase entries (scale-half, scale-truncated,
  normal-relu, scale-relu) with explicit HIVM Fixpipe in bcmlir override.
  Use same SIMD workspace/grid ABI as cube_dotproduct/input.mlir and Triton's
  ir_override option; final vector add retains UB destination. Actual caller
  quant/ReLU/unit/subblock constants are checked with function-local SSA
  scopes plus exact instance/body selection and two numerical launches.
- Rationale: InlineFixpipe scaling fusion requires traceDownStoreOpWithSingleChain,
  which stops at HIVM vector consumers. A generic Triton multiply+add cannot
  be counted as evidence for scaling in this exact UB instance.
- Updated positive conversion controls and old ABI checks; new negative
  leaky/PReLU/channel checks. Runner now accepts --controls. Existing runtime
  check-only->clear and explicit subblock1 coverage remain missing; conversion
  tests cover them only. No new numerical/lowering pass claimed: AST syntax
  and diff whitespace only; user owns generation/build/test execution.

## 2026-11-02 — Negative scaling + normal ReLU reference correction

User native run 2026-11-02_14-39-40_j294dm50 passed 17/18; only
control-scale-relu failed exact output comparison (238/256, max abs 0.625),
after all AIC/AIV blocks completed. Our CPU reference incorrectly used
clamp(x * scale, 0). Native combined mode selects M1 for original x>=0 and
M2 for x<0; with Normal ReLU, M1=scale and M2=0. Thus for this finite FP32
test reference is clamp(x,0)*scale, then the vector +0.25. Negative scale
-0.5 intentionally distinguishes these semantics; retain it and exact checks.
Reference order corrected only; no CCE/PTODSL change. No rerun by agent.
Source: https://asc.gitcode.com/api/SIMD-API/c_api/cube_datamove/cube_store_key_features/accompanying_quantization_and_relu_scenario_combination.html
(table2 + original-sign note). Earlier conversational scale-then-ReLU
examples are incorrect for this fused hardware mode. Correction still needs
user native/bridge rerun confirmation.

## 2026-11-06 — GM source implementation (execution deferred to user)

Added exact single FP32 `fixpipe_nz2nd_float_to_float_4d_to_2d_gm` source wrapper -> `_fixpipe_gm_4d_to_2d_body` -> `_fixpipe_gm_nz2nd_4d_to_2d_body` -> `_fixpipe_gm_transfer` -> `pto.mte_l0c_gm`. Actual GM columns (no UB max), empty rows/cols guard, element stride0/stride2, sid/cache0 and loop3ones. Structured ABI11 = UB12 minus subblock. Quant0/15, ReLU0/1, flags0/2/3; channel split and payload ReLU modes rejected. Compiler adapter/import/packaging and focused fixtures added; generated MLIR deliberately absent until user generation. All build/conversion/lowering/runtime gates not-run. See [task](../tasks/2026-11-06-fixpipe-gm.md); do not interpret source registration as validated migration.

## 2026-11-06 — FP32 to BF16 GM source extension

Exact fixpipe_nz2nd_float_to_bfloat16_t_4d_to_2d_gm now has wrapper/map/probe and structured GM11 adapter/import/packaging. Native HIVM F322BF16=16 maps to pinned PTO f32_bf16 with bf16(1.0) syntax payload; ordinary conversion does not scale. Static conversion_mode specialization reuses GM dispatcher/layout/transfer and preserves F32 path. ReLU0/1 and flags0/2/3 supported subset; channel split/payload ReLU rejected. BF16 rounding fixtures include both signs and halfway values; execution entirely user-owned. Resource absent until generation; no conversion/numerical success claimed. See task2026-11-06-fixpipe-bf16-gm.md.

## 2026-11-06 — BF16 UB and I32 GM/UB source extension

Added exact BF16UB and I32GM/UB wrappers/maps/probes and compiler integration using existing destination hierarchy and UB12/GM11 ABI. BF16 mode16 uses f32_bf16 payload; I32mode0 emits no pre_quant. ReLU0/1 and flags0/2/3 subset; native UB max/subblock versus GM actual-cols/empty guard preserved. Prior staged BF16GM changes retained. User owns all generation/build/tests; resources absent until generated. BF16 UB bitwise typed consumer proves conversion placement; I32 tests require integer accumulation and K>=32. See task2026-11-06-fixpipe-bf16ub-i32.md.
