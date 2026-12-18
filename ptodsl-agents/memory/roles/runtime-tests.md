# Runtime-test lessons

Seeded 2026-10-23 at `39052909` by source inspection; no new numerical runs.

- `utils.py::assert_expected_template` now rejects target native fallback;
  FP8 ND2NZ explicitly expects `_gm_l1`. Guide 1.4 is historical. Preserve
  strict target selection and record surrounding fallback separately.
- Current ordinary matrix = 12, F16/BF16 exact-dyadic TA matrix = 13, INT8-TB
  matrix = 3. Inspect `shape_cases_for` and collect actual cases before reporting
  totals; do not use the guide's old ten-instance/120-case calculation.
- Direct-script filters execute only in `__main__`; pytest uses import-time
  parameterization and -k/node IDs. The direct clean-exit branch is absent in
  pytest. Verify complete PASS IDs, because msprof may return zero on child failure.
- Shape evidence tags are conditional; separate case directories prevent
  overwritten selection evidence. Trace current code before assuming every
  family writes durable per-shape artifacts.
- Use the project's newer shared-A5 3.6 environment preference, explicitly
  overriding older source-script defaults; verify package/patch provenance.

Commands and fixture distinctions: [runtime reference](../../references/runtime-tests.md).

## 2026-10-23 — Resolve the actual compatible shared-A5 environment

- Kind: verified environment fact, this server only.
- The historical `npuir-sim-3.6-candidate` path is absent here. The existing
  `~/.venv/npuir-sim-3.6-shared-a5` has compatible shared native/bridge A5
  compilation, with provenance at `~/tmp/triton36-shared-a5-20261022/`.
  Its manifest explicitly calls it a local adaptation to reference `461aa8f0`,
  rather than an exact published-branch installation. Current compiler.py,
  utils.py and libtriton.so hashes match `verification.json`; no reinstall or
  shared environment modification is needed.
- Evidence: task `2026-10-23-fp8-tb`, runtime `native-smoke-private/imports.txt`
  and `hashes.txt` under `~/tmp/fp8-tb-task/runtime/`; pytest collection selected
  24 new FP8 TB/TA+TB cases from 187 total.
- Prevention: verify paths and manifest hashes before launch. Set `umask 077`
  before creating profiling directories: this msprof rejects group-writable
  output directories before running any child testcase.
- Runtime status and numerical evidence belong in the coordinator's task and
  instance records; environment compatibility alone is not a numerical pass.
- Do not edit an executing shell runner: Bash can resume at an invalid file
  offset after the child exits. The FP8 native smoke child completed4/4 but
  its edited wrapper exited126 afterward. Keep active runners immutable and
  create a separate resume script; distinguish wrapper status from completed
  per-case assertions and profiler finalization.

## 2026-10-23 — F32 transpose runtime matrix (not run)

- Add random F32 IEEE TA, TA+TB and TB cases without `exact_dyadic`: dyadic
  inputs alone cannot expose reduced operand precision. Preserve established
  tolerances and strict target selection; retain per-shape selection evidence.
- New `F32_TRANSPOSE_SHAPE_CASES` has the existing 12 cases plus
  `internal-split-k-b64-64-256`: M=N64,K129,blockK256. Native 4-byte/C0=8
  storage gives half-bank capacity128, forcing helper split-K and bank rotation.
  Three new instances therefore declare 39 additional cases; collection and
  native-supported execution are unverified.
- User explicitly reserves builds, generation, conversion and runtime runs for
  themselves to conserve tokens. No new runtime/native-baseline pass is claimed.
  Use `MMADL1_INSTANCE_FILTER=f32-ieee-ta,f32-ieee-ta-tb,f32-ieee-tb` for direct
  scripts, or pytest `-k 'f32-ieee-ta or f32-ieee-tb'`; filters differ as above.

## 2026-10-23 — Uniform MmadL1 selection evidence

- User correction: apply shape-specific evidence and explicit exact PTODSL-symbol checks to every instance, not a recent-migration allowlist.
- Source inspection: `template_runtime/utils.py::assert_expected_template` already rejects native target fallback for every bridge instance (lines 113–119); prior local comment claiming compatibility allowance was stale. Earlier conversational explanation overstated the allowlist's enforcement effect.
- Changed MmadL1 fixture: removed TARGET_EVIDENCE_INSTANCES; always pass evidence_tag=shape.name and assert exact __pto_ symbol whenever using_ptodsl_bridge(). Evidence writes remain conditional on TEMPLATE_TEST_EVIDENCE_DIR. No shape/tolerance changes; no tests run.
- Prevention: inspect current shared helper before explaining or duplicating its checks. See task 2026-10-23-f32-transpose.

## 2026-10-23 — HF32 transpose runtime source additions (not run)

- Add random F32 `f32-hf32-ta`, `f32-hf32-ta-tb`, `f32-hf32-tb` with
  `input_precision="hf32"`. Reuse all 12 ordinary shapes plus the F32 internal
  split-K shape: 39 new declared cases, 265 declared overall; no collection,
  native baseline or bridge run establishes those counts/passes yet.
- Preserve the user's uniform evidence correction: every instance passes
  `evidence_tag=shape.name` and every bridge case asserts its exact PTODSL
  symbol. Do not reintroduce a migration-specific allowlist. Tolerances and
  CPU oracle remain unchanged.
- Direct runtime filter:
  `MMADL1_INSTANCE_FILTER=f32-hf32-ta,f32-hf32-ta-tb,f32-hf32-tb`; pytest uses
  `-k 'f32-hf32-ta or f32-hf32-tb'` rather than the direct-script environment.

## 2026-10-23 — ND2NZ helper mapping and uniform evidence (not run)

- Existing F16/BF16/F32 instances already declare the full12-shape matrix:
  36 requested cases,48 including preserved FP8. No cases were added/removed.
- `utils.expected_template_symbol` now explicitly maps their exact native names
  to typed structured GM/L1 helpers. ND2NZ now records shape-specific evidence
  and asserts the expected mapped helper for every bridge instance, preserving
  the user's all-instance requirement. Avoid a literal `__pto_<native>` check
  where structured adapters intentionally use different exports.
- Seeds, reference, tolerances and all shapes are unchanged. Large source row
  stride is covered by proposed conversion boundaries only; no runtime/native
  baseline, collection, bridge or hardware result is claimed.
- Direct filter `ND2NZ_INSTANCE_FILTER=f16,bf16,f32` scopes user wrappers
  `nd2nz_npuir` / `nd2nz_ptoas`; pytest requires its own `-k`/node selection.
- Scope check at handoff: unrelated INT8 ND2NZ remains disabled. Do not enable
  an existing commented instance while adding helper assertions unless its
  mapping/selection and native baseline are explicitly part of the task.

## 2026-10-23 — Bounded ND2NZ stride-boundary runtime fixtures (not run)

- The prior12 ordinary shapes never approach source-element stride65535 and
  cannot exercise the native per-row workaround. Added two13x17x9/block16
  shapes at strides65534/65535 without dropping existing shapes or changing
  seeds, independent CPU reference, tolerances or all-instance evidence.
- `ShapeCase.source_row_stride` defaults to zero. Sparse cases populate a CPU
  strided view of contiguous backing, transfer that backing and create a device
  strided metadata view. This avoids an unrelated strided device-copy kernel
  (especially FP8) and prevents a generic transfer from compacting GM layout.
  The kernel indexes actual A/B row strides. User runs must inspect emitted
  stride/row-loop body evidence; fixture intent alone does not prove selection.
- Four active instances now declare14 cases each=56 total, including42 for
  requested F16/BF16/F32;8 boundary cases were added. INT8 remains disabled.
  Allocation/runtime support and branch selection are unverified until user
  native-first/bridge execution; no test/collection/build/generation was run.

## 2026-10-28 — E5M2 fixture source coverage and evidence tagging (not run)

- Source-only additions on `celine/new-templates` at `d0fecc026` plus local edits:
  four `f8e5m2-{nn,ta,tb,ta-tb}` cases use `torch.float8_e5m2`, F32 output,
  seeded random inputs quantized to E5M2 BEFORE independent CPU F32 matmul.
  Preserve existing tolerances and floating zero masked-load padding for both FP8 types.
- Each new instance declares the existing12 floating shapes plus
  `internal-split-k-b64-64-1024` (M=N64,K513,BLOCK_K1024), then five existing
  exact-dyadic unit-flag/reuse sequences:18 each,72 total. The shape targets
  byte-input half-bank capacity512; the existing sequence named `split-k`
  uses K512 and does not itself establish internal FP8 splitting at M=N64.
- All four require the exact selected PTODSL helper and materialized `pto.mad`
  body. Existing unrelated coverage is unchanged. Shape evidence tags and
  instance/sequence tags prevent overwriting same-symbol records.
- Static inspection found shared `assert_expected_template` referenced
  `evidence_tag` without defining an argument. Added optional `evidence_tag=None`
  under coordinator-approved shared-file ownership; previous evidence-enabled
  invocation would fail before selection assertions. No execution reproducer run.
- User reserves ALL generation, builds, collection and tests to conserve tokens.
  Counts are source-derived; native baseline, numerical bridge, lowering and
  hardware remain unrun. Direct filter:
  `MMADL1_INSTANCE_FILTER=f8e5m2-nn,f8e5m2-ta,f8e5m2-tb,f8e5m2-ta-tb`.
  Use the same filter with `mmadl1_npuir` then `mmadl1_ptoas`; leave shape and
  sequence filters unset for all72. See task `2026-10-28-fp8-e5m2`.

## 2026-10-29 — Private A5 crash trace configuration (not executed)

- Installed CANN9.1 beta3 A5 `1982_cloud_config.toml` enables instruction logs
  but omits register logs and sets `sigabrt_flush=false`. Private trace config
  adds `.reg_log`, `.vreg.rd_log`, `.vreg.wr_log`, sets file/flush level0 and
  `sigabrt_flush=true`; preserve all-core mask because crash need not be core0.
- Static binary evidence: simulator `libstars.so::get_config_file_path` calls
  `get_config_from_env` with `CAMODEL_CONFIG_PATH`; the helper splits colon
  separated directories and searches requested filenames. `libpem_davinci.so`
  contains `reg_log`, `vreg.rd_log`, `vreg.wr_log`, and LOG signal/level controls.
  `msopprof` embedded help limits simulator `--dump` to A2/A3; do not assume it
  enables A5 instruction/register dumps.
- Private adapter `~/local-template-test-runs/mmadl1-debug/msprof-with-trace`
  prefixes profiler `--application` with `/usr/bin/env` overrides for private
  config and per-job `$PWD/raw-trace`. This avoids shared toolchain/protected
  runner edits and profiler environment overrides; other runner args forward.
- Configuration, decoded log production and crash flushing are unexecuted.
  User owns all simulator execution; static inspection is not a verified trace.

## 2026-10-29 — ND2NZ runtime scope versus copy probes

- Existing ND2NZ native-instances fixture tests via tl.dot: INT8 works in this design, wider/unsigned integer copy types cannot all be added as matmul inputs. New integer source/conversion support is not numerical runtime evidence. A copy-only readback harness is still needed; see [ND2NZ topic](../topics/nd2nz.md).
- Current six supported matrix-backed ND2NZ types have15shapes each (12original+3explicit row strides65534/65535/65536),90cases/flow, strict exact helper/materialized body assertions. Stride cases require actual strided NPU buffers and kernel stride inputs; these changes add boundary coverage, not implementation prerequisites. User prefers minimal diffs; explain optional test-infrastructure expansion before broad changes.

## 2026-10-30 — Parallel runner location

- User explicitly moved all nine parallel runner/shell/unit-test files out of AscendNPU-IR/build-tools into ~/Planner/bridge/tools. This supersedes older command examples; new calls use bash "$HOME/Planner/bridge/tools/run_{mmadl1,nd2nz,fixpipe}_parallel.sh". Python root is ASCEND_NPU_IR_ROOT or ~/AscendNPU-IR; shell exec locates Python runner beside itself, test modules import sibling runner. All overrides/case filters/results locations retained. Source syntax and one-case --list for all3 passed; no simulator/unit tests run.

## 2026-11-06 — GM Fixpipe fixture destination selection (source only)

- New nz2nd-f32-f32-gm fixture stores dot accumulator directly; UB retains vector +0.25. Shared sequence/control helpers choose the corresponding destination and exact body op. GM control override materializes controlled Fixpipe directly into output; no vector consumer. Each instance exposes12shapes+2sequences+4controls=18cases/flow; check-only2->clear3 remains conversion-only.
- Parent requested no generation/build/test/collection execution; all runtime gates remain not-run. Existing parallel runner metadata extraction needs self-contained selector functions. Use direct ~/Planner/bridge/tools/run_fixpipe_parallel.sh with explicit build/install overrides because current .bashrc fixpipe alias can select a different build.

## 2026-11-06 — BF16 Fixpipe rounding and control baseline (source only)

- New nz2nd-f32-bf16-gm fixture exposes12shapes+2flag sequences+2controls=16cases/flow. Direct GM stores select exact BF16 instance; CPU oracle computes FP32 product then casts to BF16, after ReLU where requested. BF16 input generation uses half-representable lattice /32 with larger mantissas; explicit controls force positive/negative BF16 midpoint ties with even/odd retained mantissas. This avoids the earlier F32 fixture's mostly exact BF16 lattice.
- Explicit BF16 control bcmlir changes only Fixpipe output/result and output memory to BF16, keeping L0C accumulator FP32. Controls use F322BF16=16; no unsupported BF16 scaling is assumed. No generation/build/test/collection executed; numerical correctness remains user-run. Existing runner metadata extraction supports the self-contained selectors and *_CONTROL_CASES tuple.

## 2026-11-06 — Typed UB consumers and INT8 dot fixture constraints

- BF16UB shape/sequence fixtures explicitly convert to BF16 then bitcast i16/XOR1/bitcast BF16 to preserve a typed vector consumer; a float add can let the compiler transfer FP32 instead. BF16UB controls use explicit BF16 Fixpipe and BF16 vadd, CPU reference casts before the add. Exact target assertions remain authoritative; source-only fixture design is not native-selection evidence.
- I32GM/UB fixtures use INT8 operands, I32 dot, exact INT64 CPU product cast to I32; UB XOR0x35, GM direct store. Triton INT8 reduction tile minimum32 requires per-instance block_k=max(original,32) and sequenceK32. Keep shape names and logical tails; script/pytest obtain physical configs through shape_cases_for. Integer sequences use an I32 sentinel instead of NaN.
- Added BF16UB16cases/flow (12shapes+2sequences+2controls). The initial I32GM/UB14case scope omitted integer runtime controls; user corrected this below, and current I32 instances each have16cases including plain/ReLU controls. No generation/build/test/collection executed.

## 2026-11-06 — Minimal diffs must retain supported integer controls

- User correction: minimal changes does not authorize skipping necessary integer control coverage. The earlier conversion-only I32 ReLU scope was insufficient; implement compactly in the shared fixture instead. Current I32GM/UB each have16cases/flow:12shapes+2flag sequences+2controls (no-quant, normal-ReLU).
- Integer control launch stub uses I8 inputs and I32 dot with K32, avoiding float dot/scale expressions for integer operands before bcmlir override. Shared IR builder uses A16x32/B32x16, I32 linalg.fill/matmul/Fixpipe/output, inert F32 scale ABI, GM direct output or typed I32 UB vadd53. Oracle uses signed INT64 product, verifies positive/negative values, applies ReLU before consumer, then converts to I32. Integer controls use INT_MIN sentinel and exact caller/body checks with two launches.
- Source-reviewed only; no template generation, build, test, collection or runtime execution. Future check: cover supported control branches while minimizing duplicated infrastructure; report missing execution separately from missing fixtures.

## 2026-11-09 — CBUF needs a cube consumer
Source-only CBUF test design: ordinary dot->vector/store tests select UB/GM. Chained FP32 dot with first accumulator reused in a second dot requests L1; InlineFixpipe automatically channel-splits F32 from C0=16 to8 (Utils.cpp shouldEnableChannelSplit, InlineFixpipe convertNz2NdFixpipeToNz2Nz). Dedicated CBUF cases require exact normal4d4d CBUF symbol/body, not only chained numerics. Quant controls need explicit Fixpipe plus cube consumer and scale dependency assertion, since op reconstruction formerly dropped quant_scale. All runtime/build/generation unrun by user direction.

## 2026-11-10 — BF16 normal CBUF rounding and chained oracle
Source-only test extension: cast F32 intermediate to BF16 before second dot; final Gram output staysF32. Dedicated signed halfway inputs1.00390625/1.01171875 produce bounded BF16 values whose tile Gram sums are FP32-exact for N<=128. First/last K nonzero halves exercise separated reduction steps. Sequence magnitude1/2/4 avoids sign-only Gram invariance hiding stale round reuse. Config16 ignores scale; controls cover conversion/scaleignored/normalReLU.12shapes+3controls+2sequences=17 perflow. AST/diff checks only; no execution evidence.
