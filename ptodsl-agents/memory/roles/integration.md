# Integration lessons

## 2026-10-29 — INT8 transpose uses the existing structured route

- Added TA/TB/TA+TB resources, constants and importer entries using exact native exports; no new adapter/selection branch is needed. Current matcher uses exact registry lookup and rank-4 static metadata rather than dtype-specific suffix gates.
- Native B8 transpose copy specializations group INT8 with FP8 E4M3/E5M2. Preserve the generator's C0=32/fractal512 geometry and TA strip path; do not add C++ shape restrictions without a native contract requirement.
- Source-only changes: resource generation, build/install and conversion/runtime validation remain user-owned and unrun. New resource files must be generated before CMake configure (both configure_file and registry file(STRINGS) read them).

Seeded 2026-10-23 from current CMake/registry and guide 6.12/8; not newly tested.

- Trace naming, registry, eligibility, pattern population, materialization and
  imported body independently. FP8 ND2NZ historically failed because lookup
  and an unpopulated rewrite/materialization path were disconnected; an importer
  entry alone is insufficient.
- A pointer helper is not native-memref ABI-compatible just because its export
  is renamed. Keep generic resolver type validation. Current structured ND2NZ
  intentionally maps the native instance to an explicit `_gm_l1` helper.
- CMake indexes exported declarations into compiled C++ and copies resources.
  New exports need rebuild as well as files; never edit the generated registry.
  Check source/build/install equality for the exact prefix runtime resolves.
- Guide importer array sizes and older ABI instructions are snapshots, not
  current constants. Consult [shared decisions](../decisions.md) before adapting
  files from a differently migrated branch.

Persist route/build corrections here; shared topics need a single writer.

## 2026-10-23 — FP8 TB and TA+TB reuse the structured route

- Kind: verified source and conversion fact on `celine/ptoas-bridge` at
  NPU-IR `39052909` plus FP8 TB task changes; structured 38-argument ABI.
- Do not assume each suffix needs a new adapter or eligibility branch.
  Native naming already appends TA/TB, registry lookup prefixes `__pto_`, and
  pass orchestration collects the exact selected symbol for materialization.
  These two instances need resource packaging plus explicit importer entries
  and constants; the established adapter already preserves metadata/control.
- Evidence: `mmadl1-fp8-tb-ptodsl.mlir` passes exact call/definition/source,
  parent pitch, transpose, event order and split-K assertions. Final build/bin
  affected conversion run: 106/106 (28 TemplatesToPTO, 63 AVEToPTOASVMI,
  15 HIVMToStandard), logs `~/tmp/fp8-tb-task/integration/*-lit-final.log`.
- Future check: trace native naming -> registry -> selected collection ->
  importer -> adapter -> body before adding new C++ logic. Simulator numerical
  and installed-prefix evidence remain separate gates in the coordinator's
  [task record](../tasks/2026-10-23-fp8-tb.md).

## 2026-10-23 — F32 transpose source handoff before generation

- Kind: source observation and user-directed execution boundary; NPU-IR
  `cbe6ffee`, structured 38-argument ABI, IEEE F32 TA/TA+TB/TB.
- Native naming already appends transpose suffixes and the existing selection,
  helper collection and adapter accept these instances. Extend CMake resources
  and explicit Cube importer entries without adding another C++ computation.
- User explicitly owns generation/build/tests for this task. CMake uses
  `configure_file` and `file(STRINGS)` at configuration, so generate all three
  `mmadl1_f32_f32_ieee_{ta,ta_tb,tb}.mlir` resources before building; source
  registration alone cannot establish selection or materialization success.
- Evidence: source review of `MmadL1TemplateSelection.cpp`,
  `MatmulRegionToPTO.cpp`, `HIVMTemplatesToPTO.cpp`,
  `MmadL1PTODSLAdapter.cpp` and conversion CMake; no executed validation.
- Future check: preserve the user's generation-first handoff order and report
  all unrun conversion, lowering and numerical gates explicitly.

## 2026-10-23 — HF32 transpose naming and runtime handoff

- Kind: source fact and user direction; same branch/38-argument ABI as above.
  HF32 transpose keys are `mmadl1_f32_f32_hf32_{ta,ta_tb,tb}`, while native
  exports put precision last: `mma_tile_float_to_float_{ta,ta_tb,tb}_hf32`.
  Native naming (`LibraryFunctionOpInterfaceImpl.cpp`) already implements this
  order; existing structured selection/adapter require no new dispatch logic.
- Added CMake resources and explicit importer entries, 28→31. Prior IEEE edits
  were staged by the user; preserve their index and leave new edits unstaged.
- Generate all new resources before CMake build. Runtime additionally needs
  rebuilt/installed `bishengir-compile` and matching resource copies in the
  actual runtime prefix; an optimizer-only build does not refresh that prefix.
- User owns generation/build/tests; no executed validation is claimed. Check
  unsupported fallback fixtures whenever a previously unsupported symbol gains
  support, including the prior F32 TA HF32 fallback.

## 2026-10-23 — Ordinary ND2NZ structured helper mapping

- Kind: source review at NPU-IR `596d11ec` plus task changes, not executed
  validation. Native `nd2nz_half`, `nd2nz_bfloat16_t`, `nd2nz_float` map to
  existing `__pto_nd2nz_{f16,bf16,f32}_gm_l1` helpers through the structured
  six-argument adapter; keep generic native-call ABI validation unchanged.
- Native `compat/DMA/Cbuf/nd2nz.cpp` restricts cols<32 loop3=1 override to
  byte types. B16/B32 always retain destination stride0/stride2 parent pitch.
- Requested typed helpers implement native source stride>=65535 row workaround
  in Python; C++ permits large strides only for F16/BF16/F32. FP8/I8 behavior
  remains scoped out. Padding stays in separate zero-fill; extend zero-only
  static L1 fill legality to BF16/F32 without changing byte-count guards.
- Regenerate these three existing resources before configuring/building, then
  rebuild/install the runtime compiler and resources in the actual prefix.
  User owns all generation, build and validation commands for this task.
- Prevention: review byte versus element stride units, effective offsets once,
  parent pitch and native descriptor field-width workaround before activating
  an already present typed helper. Source presence is not a numerical pass.

## 2026-10-28 — E5M2 dependency legality and user-owned validation

- Source-only at NPU-IR `d0fecc026` plus task edits: four ordinary E5M2 MmadL1 variants reuse exact native naming, the 39-operand structured adapter and existing materialization. Register resources/importer entries; retain generic ABI checks.
- A complete E5M2 caller also needs typed ND2NZ mapping, zero L1 fill, pointer element legality and rank-4 B8 pointer-cast eligibility. Extend E4M3 conditions specifically to E5M2; preserve ND2NZ large-row-stride/nonunit-column native fallback.
- E5M2 NN deliberately follows native A wait/load/release then B wait/load/release, unlike the existing E4M3 NN resource. Unit-flag fixture covers all four new helpers with shared scratch and internal MAD flag branches.
- User owns all generation/build/conversion/lowering/runtime execution. New resources must be generated before CMake configure/build; optimizer-only refresh cannot validate the installed runtime compiler. See [task](../tasks/2026-10-28-fp8-e5m2.md). No executable checks run.

- Superseded static-review assumption: `_shared_scratch_bank` emits addressof inside the conditional in raw generator output, but conversion hoists that pure address operation before the K loop. User's 2026-10-28 lit log reported 35/36 pass, with all four E5M2 unit-flag checks failing on the assumed nested address placement. Corrected checks capture the address before scf.for, then require load/toggle/store inside the double-buffer conditional. Preserve the store-free full-bank branch. Prevention: derive conversion expectations from converted IR, distinguishing it from raw generated resources. Fix not rerun by agents; user retains test ownership.


## 2026-11-06 — GM Fixpipe needs structured selection and collection

- Source fact for the current exact F32 NZ2ND migration: GM exports
  `__pto_fixpipe_nz2nd_float_to_float_4d_to_2d_gm`, with an 11-operand
  structured pointer ABI (UB's metadata/control ABI minus sub_block_id).
  The exact native name encodes ranks, dtypes, NZ2ND and destination; runtime
  controls still need adapter validation. GM pointer space must be GM.
- Extend both the early exact Fixpipe adapter branch in MatmulRegionToPTO.cpp
  and helper collection plus selected-invalid diagnostics in HIVMTemplatesToPTO.cpp.
  Packaging/importer registration alone would leave the native path active.
- Source-only handoff: quant0/15 and relu0/1 accepted, channel split rejected;
  generator owns GM dimensions, zero-size behavior, transfer and flags. Generic
  native-call ABI checks remain strict. User owns all generation/build/test
  execution, and the new resource must exist before configure/build.
- Prevention: trace selection -> collection -> adapter -> import before claiming
  source integration. Rebuild/install compiler and resources in the actual runtime
  prefix after generation; no fresh executable or numerical pass claimed.


## 2026-11-06 — BF16 GM Fixpipe reuses the structured GM adapter

- Source observation at NPU-IR `4b5e38ae6` plus this task: exact
  `fixpipe_nz2nd_float_to_bfloat16_t_4d_to_2d_gm` uses the same eleven
  metadata/control operands as F32 GM, with a BF16 GM destination pointer.
  Extend collection and selected-invalid diagnostics as well as importer and
  packaging; generic native-call ABI checks remain unchanged.
- HIVMAttrs.td defines F322BF16=16; native FixpipeUtils.h preserves that mode.
  Accept only F322BF16 for this BF16 target, plus ReLU0/1 and no channel split.
  Do not accept F32's NO_QUANT/QF322F32_PRE modes merely because the symbol's
  datatype matches. The generator uses the pinned f32_bf16 conversion mode.
- The shared adapter still forwards default/promoted scale but truncates scale
  bits only for F32 scaling mode15; plain BF16 conversion does not apply that
  scaling mode. User owns generation/build/test execution. All executable
  validation remains unrun; generate the new resource before configuring.


## 2026-11-06 — Single BF16 UB and I32 GM/UB Fixpipe extensions

- Source-only extension reuses the existing single NZ2ND structured adapter:
  BF16 UB uses F32 source, BF16 destination and F322BF16=16; I32 GM/UB use
  I32 source/destination and NO_QUANT=0. Keep the 12-operand UB and 11-operand
  GM ABIs, including the inert F32 scale operand for these plain modes.
- Pinned VPTOStructuredAcc.cpp verifyStructuredPreRelu accepts normal_relu
  without a floating element constraint; relu0/1 remains accepted for I32.
  Generator emits no_convert transfer for I32 without unreachable F32 scaling
  branches. This is source eligibility, not numerical hardware evidence.
- The dormant BF16 SingleUB importer constant used a short legacy helper name;
  new exact structured selection requires its native export
  __pto_fixpipe_nz2nd_float_to_bfloat16_t_4d_to_2d_ubuf. Extend exact dispatch,
  helper collection and invalid-selected diagnostics together with packaging.
- Existing BF16 GM work was staged before this task; new work remains unstaged
  and staging boundaries were preserved. User owns generation/build/tests;
  all new resources must be generated before CMake configuration/build.

## 2026-11-09 — Normal F32 CBUF Fixpipe adapter

Source-only integration: normal4d4d CBUF derives pitches from descriptor sizes, unlike NZ2ND/NZ2DN stride-driven adapters. Keep computation in Python; adapter forwards src sizes0..3 and dst sizes1..2 with offset-aware pointers. HIVMDMAOps.td documents c0_pad_en as int8 channel-merge tail control, absent for F32->F32, so accept either value in this specialization; channel_split remains rejected. Added separate strict normal adapter, exact resource, helper collection and selected failure path. No build/generation/tests run.

Correction for Normal F32 CBUF: chained-matmul auto enables channel_split=true, unlike UB native limitation. Adapter ABI extended to13args with trailing i64 channel_split; accept both flags. Python selects C0=8/16 and maps split to NZ2NZ operand. Earlier rejection guidance superseded. Source-only pending execution.

## 2026-11-10 — BF16 normal CBUF uses existing descriptor adapter

Source-only extension: exact normal float_to_bfloat16_t 4D-to-4D CBUF shares F32 adapter13args; destination type BF16 and quant16 F322BF16 only. Native Cube/Fixpipe.cpp registers exact instance; native core computes same C0 stride, but automatic shouldEnableChannelSplit only enables for F32 (BF16 normally split0). Explicit bool remains forwarded to match native. No new shared-pass changes needed. C0 padding documented integer merge effect irrelevant to F32/BF16. Registry/CMake/import/materialization/error dispatch all extended; no build/generation/test performed.

## 2026-11-23 — Structural similarity is an explicit user requirement

Earlier I64 work duplicated import/generation machinery and varied established
file/table/probe patterns unnecessarily. Start with the closest existing source
and match organization line by line where behavior permits; reuse shared tools.
Explain required semantic deviations rather than inventing a parallel framework.
See [generation guidance](../../references/generation-integration.md) and
[current I64 status](../topics/i64.md). Generator-only refactors need scratch
output comparison; do not claim syntax checks prove identical MLIR or rerun a
full simulator matrix solely for proven unchanged resources.
