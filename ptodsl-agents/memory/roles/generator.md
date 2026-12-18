# Generator lessons

Seeded 2026-10-23 from guide 6–7 and its scope reductions; not new runtime proof.

- `--emit-instantiation` emits the checked-in helper; `--emit-mlir` emits a
  compound probe. NN-oriented probe staging can be sufficient for extraction
  without proving the probe numerically correct for transpose helpers.
- Generate to scratch before replacing resources. A shared generator self-test
  can pass while checked-in MLIR drifts. Inspect affected consumers without
  silently refreshing unrelated deferred drift (shared decision record).
- New TA/TB support is a native layout/staging change; hardware B transpose is
  already true for many NN paths. Read B8/non-B8 implementations separately.
  Shared [type](../topics/types.md) and [layout](../topics/layout-and-events.md)
  notes collect the cross-role facts.
- Typed signatures, specialization tuple consumers, maps and probe branches
  must agree with integration's active ABI. Do not freeze the guide's argument
  count as a rule for another branch/family.

Persist demonstrated corrections here and link their shared topic/instance.

## 2026-10-23 — FP8 E4M3 TB and TA+TB share existing B8 body

- Assumption to avoid: logical TB requires the B8 segmented transpose path.
  On A5 it selects native `nZ` L1B -> `nZ` L0B, with hardware transfer
  `transpose=false`; only TA+TB's A movement uses the existing B8 aligned /
  segmented `transpose=true` branch. Reuse `_mmadl1_body` unchanged.
- New typed wrappers keep the existing 38-argument structured ABI and supply
  parent pitches as `a_stride_0 // 512`, `b_stride_0 // 512` (16*32 FP8
  elements per fractal), following FP8 TA's physical metadata convention.
- Evidence: `LocalMmad.cpp` and `copy_l1_to_l0b_a5.hpp`, NPU-IR `39052909`
  plus this task's new wrappers/resources; generator self-test passes, both
  resources reproduce exactly, and TB/TA+TB PTOAS VPTO probes at 13x17x9 and
  48x2240x64 pass (4/4). Logs: `~/tmp/fp8-tb-task/generator/`.
- All 13 prior MmadL1 resources were generated into scratch: 12 identical,
  known INT8 NN drift retained untouched. Future prevention: compare native
  logical layout and hardware transpose independently, and require runtime
  evidence separately from these compile probes. Coordinator task record:
  [FP8 TB task](../tasks/2026-10-23-fp8-tb.md).

### Follow-up review — preserve native per-operand events for new TB

- Review found that reusing the existing B8 NN event branch for TB waited for
  both operands before loading/releasing A. Native `LocalMmad.cpp:171–195`
  waits/copies/releases A before waiting/copying/releasing B, allowing producer
  dependencies between operands.
- Corrected only event guards to `int8_b8 and (a_transpose or b_transpose)`;
  A movement keeps its original `a_transpose and int8_b8` guard. Existing
  resources remain identical (same deferred INT8 NN drift); TA+TB also remains
  identical. The new TB resource SHA256 is
  `f33659b31425f0b6f4e6ec1186533aee602c1cc0e3c2da1c132fe1d9e22ae216`.
- MmadL1 self-test and new-resource reproducibility pass after correction;
  both TB PTOAS probes also pass again (all four were rerun). Evidence:
  `~/tmp/fp8-tb-task/generator/{generation,probes}-after-events.log`. Future
  checks must assert event order as well as movement transpose controls;
  normal numerical fixtures may make both operands ready simultaneously and
  conceal this scheduling difference.

## 2026-10-23 — F32 IEEE transpose source and user-owned generation

- Source inspection at NPU-IR `cbe6ffee`: float TA uses the non-B8
  `copy_l1_to_l0a_a5.hpp` nZ-to-zN path; TB uses
  `copy_l1_to_l0b_a5.hpp` nZ-to-nZ. Hardware transfer flags are TA=true,
  TB=false; C0=8, 128 elements per physical fractal. New structured wrappers
  derive parent pitches from stride0/128 and omit `tf32_mode` for IEEE.
- New wrappers enable scoped `ordered_l1_events` to preserve native
  `LocalMmad.cpp` A wait/copy/release before B wait/copy/release. Existing
  wrappers retain their prior static event branch; source equivalence only,
  resource reproducibility remains unrun.
- User explicitly reserves generation, builds and all tests for themselves.
  Source review is not generation/lowering/numerical evidence. This checkout's
  emitter is `mmadl1_ptodsl.py`; the older user example filename
  `nd2nz_mmadl1_64_ptodsl.py` is absent. Give the current emitter path and all
  three `mmadl1_f32_f32_ieee_{ta,ta_tb,tb}` keys at handoff.

## 2026-10-23 — HF32 transpose suffixes and precision

- Source-only continuation of F32 transpose: `LocalMmad.cpp` registers
  `mma_tile_float_to_float_{ta,ta_tb,tb}_hf32` using the same float core with
  `HF32=true`; `SetHF32Mode` toggles the native HF32 control bit. Reuse the
  existing HF32-NN `pto.Tf32Mode.ROUND_EVEN` mapping on both MAD branches.
- Resource/wrapper keys place precision before transpose,
  `mmadl1_f32_f32_hf32_{ta,ta_tb,tb}`, while native exports place `_hf32`
  last. Keep these map entries explicit; do not derive export spelling by
  concatenating the resource key. Movement, parent pitches, structured ABI
  and ordered events match the IEEE transpose wrappers.
- Added source only, preserving the staged IEEE work; generation/build/tests
  remain user-owned and unrun. Future review should check precision on both
  `pto.mad` and `pto.mad_acc` after generation, not only input pointer types.

## 2026-10-23 — Ordinary B16/B32 ND2NZ helper reuse and large strides

- Source contract at NPU-IR `596d11e`: exact native identities
  `nd2nz_half`, `nd2nz_bfloat16_t`, `nd2nz_float` use documented structured
  adapters to existing typed `__pto_nd2nz_{f16,bf16,f32}_gm_l1` helpers; six
  pointer/scalar operands are not the native descriptor ABI. Avoid redundant
  exact-name exports with incompatible signatures.
- Native `compat/DMA/Cbuf/nd2nz.cpp` uses actual source rows/cols, source
  rowstride in elements and destination stride0/stride2 as loop3 pitch.
  Only B8 forces pitch one for cols<32; B16/B32 retain parent pitch.
- Added scoped B16/B32 large-stride branch (source element stride>=65535),
  matching native per-row pointers src+row*stride, dst+row*C0 and one-row
  transfers. `dst_group` order is groupCount,loop2,loop3,loop4, so native
  ndNum=1,dstNzNStride=0 maps to `(1,0,parentPitch,0)`; source byte stride
  becomes zero within each transfer. Confirm via `MteGmL1FracOp::build` and
  `ExpandCubeLoadFracPattern` in pinned PTOAS; byte helper source unchanged.
- Padding/init is separate: ND2NZ decomposition emits optional-conditioned
  VBrc then fresh ND2NZ without pad/init operands. Do not add fill semantics
  inside movement helpers. Regenerate three resources before builds; source
  review only, user owns all generation/build/tests in this session.

## 2026-10-28 — E5M2 reuses ordinary B8 geometry

- Source fact at NPU-IR `d0fecc026` plus this task: native LocalMmad registers E4M3 and E5M2 together for NN/TA/TB/TA+TB; A5 copy specializations list both types. E5M2 wrappers retain one-byte elements, C0=32, F32 accumulation, the 39-operand/unit-flag ABI and shared scratch body. Transpose parent pitches use stride0/512.
- New E5M2 NN opts into existing `ordered_l1_events=True` because native waits/loads/releases A before waiting for B; transpose E5M2 already gets that order from the B8 guard. Existing E4M3 wrappers/resources remain untouched.
- Typed E5M2 ND2NZ is required both by the extraction probe and structured compiler dependency: key `nd2nz_f8e5m2_gm_l1`, export `__pto_nd2nz_float8_e5m2_t_gm_l1`. Reuse the current shared DMA body; do not infer support from older large-stride notes.
- User owns generation/build/all tests for this task; none executed. Before building, emit four `mmadl1_f8e5m2_f32_{nn,ta,tb,ta_tb}` resources plus the ND2NZ resource using configured binding Python and PYTHONPATH. No source-only review establishes lowering or numerical success. See [task](../tasks/2026-10-28-fp8-e5m2.md).

## 2026-10-29 — ND2NZ exact names and movement-only extraction

- Supersedes October23/28 export naming guidance: user requested exact __pto_<native> ND2NZ exports; `_gm_l1` remains only in resource keys/files. Signedness and current shared-body contract are in [ND2NZ topic](../topics/nd2nz.md).
- Five wider/unsigned integer ND2NZ types require a standalone extraction probe; the older compound probe also builds matmul and cannot represent all legal movement types. This follows existing dedicated Fixpipe probe precedent. Probe arguments are examples used only for extraction, never executed numerical validation.
- Use installed matching binding Python/PYTHONPATH/LD_LIBRARY_PATH and atomic .tmp generation commands. Bare python3 previously caused ModuleNotFoundError and empty files from redirection. User owns execution.

## 2026-10-30 — Separate ND2NZ and Fixpipe modules

- Current generation entry files are `Cube/nd2nz_ptodsl.py` and `Cube/fixpipe_ptodsl.py`; `nd2nz_fixpipe_ptodsl.py` was removed at user request. Use unchanged --emit-instantiation keys, generated filenames/exports/ABI. Existing generated resources need no refresh for pure module split. Shared Cube probe lazily imports ND2NZ_TEMPLATES from nd2nz_ptodsl. See [split record](../tasks/2026-10-30-split-nd2nz-fixpipe.md).
- Current starting checkout b3265a36b only has prior6 ND2NZ instances; the recently discussed5integer additions were not in that checkout. Do not reintroduce them during a structural split without user direction.

## 2026-10-30 — Fixpipe body ownership and naming roadmap

- Follow the current [Fixpipe hierarchy plan](../topics/fixpipe.md). Typed wrapper -> destination/rank dispatcher -> layout-specific calculation body -> destination transfer; UB optional hardware eligibility/software splitting shared across layouts. Only exactsingleFP32 UB implemented now; don't restore removed legacy wrappers or add empty future families. Preserve kind-based outer probe selection AND inner instance-specific argument guard/return for future signatures. Scope9argument helper currently NO_QUANT/NO_RELU/nochannelsplit; reject unimplemented controls rather than dropping them.


## 2026-11-06 — Single FP32 GM Fixpipe source contract

- Source inspection: native `RegBase/Cube/compat/Fixpipe/Fixpipe.cpp` GM NZ2ND
  core uses actual destination columns and returns for zero-size destination
  views. UB's max(columns,row-stride) rule and sub-block operand do not apply.
- Pinned `ptodsl/_ops_mte.py::mte_l0c_gm` takes sid and L2 cache control;
  native sid=0 and `FIXPIPE_XT1_ARG_LIST_TO_GM` cache default=0 are preserved.
  New helper uses 11-operand ABI (UB minus sub-block), quant0/15, ReLU0/1,
  flags0/2/3. Exact export is `__pto_fixpipe_nz2nd_float_to_float_4d_to_2d_gm`.
- Prevention: compare destination instruction operands, clipped-size behavior
  and pitch calculations before sharing a UB transfer/body with GM. User owns
  generation, builds and all tests; no emitted-resource or numerical pass is
  established by this source implementation. See coordinator GM task record.


## 2026-11-06 — BF16 GM Fixpipe requires static conversion specialization

- Native `get_quant_mode` supports plain F322BF16; HIVM enum is 16
  (`HIVMAttrs.td`). Pinned `ptodsl` GM precedent uses scalar `pto.bf16(1.0)`
  and `f32_bf16`; this mode converts without a scaling operation. Do not infer
  native scaled BF16 support from broader PTO mode availability.
- Shared GM body uses a Python conversion selector so BF16 helpers emit only
  BF16-compatible modes. A runtime mode16 branch alongside F32 mode15/none
  would materialize invalid datatype/mode combinations before optimization.
- BF16 wrapper keeps GM11 ABI, actual cols/stride ratio, empty-view guard and
  flags/ReLU paths. F32 default specialization and UB stay intact. Source
  inspection only; user owns all generation/build/tests, none executed here.


## 2026-11-06 — BF16 UB and I32 GM/UB share destination hierarchies

- Source contract: BF16 UB uses F322BF16=16, I32 GM/UB use NO_QUANT=0.
  Static conversion selectors emit BF16 `f32_bf16` or I32 no-conversion,
  preventing invalid floating quantization branches in integer helpers.
- Pinned `VPTOStructuredAcc.cpp::verifyStructuredPreRelu` accepts NormalRelu
  without payload/type restriction; typed I32 transfer retains ReLU0/1 and
  flag0/2/3 branches. GM11/UB12 retain f32 scale ABI although inert for these
  types. Probe source dtype must also select I32, not only destination dtype.
- Preserve UB max(cols,stride)/subblock versus GM actual cols/empty guard.
  No generation/build/tests/collection executed; user owns execution. Existing
  staged predecessor sources/resources and dependency checkout stay preserved.
## 2026-11-09 — Dual UB split mode uses a literal default subblock

- Mistaken assumption: passing an SSA `pto.const(0)` as `sub_blockid` is interchangeable with the default when `split=M/N` is set.
- Correction: pinned PTOAS `ptodsl/_ops_mte.py::_mte_l0c_ub_dst_mode` checks the Python value before IR generation and requires a literal `0` or `None` for split mode. Pass literal `0` on hardware dual split calls; retain SSA subblock 0/1 for two-transfer fallback.
- Scope: dual L0C-to-UB PTODSL generation. Source review only; generated resource and lowerings still need user execution. See [dual Fixpipe task](../tasks/2026-11-09-fixpipe-dual-f32-ub.md).
## 2026-11-09 — Follow native Fixpipe helper hierarchy

- Mistake: placing all dual UB logic ahead of a separate single path inside a shared NZ2ND function only matched the call names, not the CCE core's order.
- Correction: compute common descriptor geometry first, apply mode-specific dimensions, then quantization and hardware eligibility; route hardware directly to the transfer helper and fallback through the two-transfer split helper. Keep the outer 4D-to-2D dispatcher and one NZ2ND core for both exact UB instances. CCE's public dual wrapper itself receives a uint8 mode and branches to template-specialized cores; PTODSL receives a constant i8 from the adapter and branches inside one helper.
- Applicability: future Fixpipe PTODSL instances. Native `compat/Fixpipe/Fixpipe.cpp` lines 534-590 and 931-945 define the source hierarchy. PTOAS static transfer attributes require control branches inside the lowest helper, and this dual ABI requires runtime row/column mode dispatch. Structural source review only; generation and tests remain unrun. See [dual Fixpipe task](../tasks/2026-11-09-fixpipe-dual-f32-ub.md).

## 2026-11-23 — Structural similarity is an explicit user requirement

Earlier I64 work duplicated import/generation machinery and varied established
file/table/probe patterns unnecessarily. Start with the closest existing source
and match organization line by line where behavior permits; reuse shared tools.
Explain required semantic deviations rather than inventing a parallel framework.
See [generation guidance](../../references/generation-integration.md) and
[current I64 status](../topics/i64.md). Generator-only refactors need scratch
output comparison; do not claim syntax checks prove identical MLIR or rerun a
full simulator matrix solely for proven unchanged resources.
