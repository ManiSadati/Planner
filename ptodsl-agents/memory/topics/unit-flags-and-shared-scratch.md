# MmadL1 unit flags and shared scratch (2026-10-26)

Scope: ordinary A5 structured PTODSL MmadL1 on `celine/ptoas-bridge`,
`8c3bd7df` plus local generator/resource/test edits. This supersedes the
2026-10-23 38-argument descriptions for the migrated helpers; verify the active
checkout before applying to other branches. See the [handoff](../tasks/2026-10-26-unit-flags.md).

## Interface and semantics

- Current MmadL1 wrappers/resources have 39 operands: the previous 38 plus a
  trailing `unit_flag: pto.i8` (`%arg38`). FP8 NN is included by local changes.
  A successful generator probe must pass the final i8 for every specialization.
- Generated helpers advertise `pto.ptodsl.unit_flag`. The C++ structured adapter
  checks that capability and appends `op.getUnitFlagModeLibValue(rewriter)`.
  An i8 parameter alone does not establish connected compiler support.
- Incoming 0 disables flag handling. Native LocalMmad treats incoming 2/3 as
  enabled; the shared Python body follows that behavior rather than forwarding
  the incoming number unchanged to every internal MAD.
- With flags enabled, intermediate internal K slices use
  `pto.MadUnitFlagMode.CHECK_ONLY`; the final slice uses `CHECK_AND_SET`.
  Initialization still applies only to the first internal slice when requested.
- Fixpipe's single F32 NZ2ND L0C-to-UB helper gains a ninth operand (i8): 0 is
  disabled, 2 is `CHECK_ONLY`, 3 is `CHECK_AND_CLEAR`.
- Conceptually L0C hardware block state 0 allows matrix writes; 1 allows Fixpipe
  reads. Producer check-and-set publishes readiness; consumer check-and-clear
  releases storage. Check-only waits for the appropriate state without changing
  it. These are modes on MAD/movement instructions, not a Python ready-state
  variable. Preserve producer/consumer pairing and the native synchronization
  contract. Other operand-transfer events still serve separate dependencies.

Sources in AscendNPU-IR: `bishengir/lib/Template/lib/RegBase/Cube/` files
`LocalMmad.cpp`, `mmadl1_ptodsl.py`, `cube_ptodsl_utils.py`,
`nd2nz_ptodsl.py`, `fixpipe_ptodsl.py`; conversion files
`Cube/{MatmulRegionToPTO,MmadL1PTODSLAdapter,PTODSLTemplateImporter}.cpp`.

## Shared scratch is a second change, without another argument

MmadL1 uses shared LLVM global
`_ZZN7Catlass4Gemm19getL1MmadPingPongIdEvE10pingPongId`, matching native
LocalMmad's non-templated selector across types, callers and fallback. Retain
its linkonce_odr definition and import it with each helper, deduplicating
compatible globals. `l0_pingpong_event` remains in the ABI but does not drive a
private `(seed + slice) % 2` bank sequence. Full-bank mode must not advance the
shared selector. L0A/L0B each have 64 KiB, split into 32 KiB half-banks.

## What tests prove

- Generator self-test verifies all standalone helpers, 39-operand ABI, trailing
  i8, capability attribute, shared global, unused legacy seed and flag-mode
  producer branches. This is source-contract evidence, not execution.
- Conversion fixtures `mmadl1-unit-flag-ptodsl.mlir`,
  `mmadl1-all-unit-flags-ptodsl.mlir`, and
  `fixpipe-single-f32-unit-flag-ptodsl.mlir` check adaptation/body modes.
- Runtime shape cases and sequence cases are added, not crossed. A sequence
  carries `(name,M,N,K,BLOCK_K,unit_flag,rounds=3)`; one program performs rounds
  of independent matmuls and a vector consumer (+0.25 float/+1 integer).
  Each sequence launches twice with fresh output and exact CPU comparisons.
- `enabled`/`disabled` toggle the compiler option; `split-k` exercises internal
  splitting; `caller-k` issues three caller-side dot operations per round;
  `caller-k-once` uses one outer round. Floating cases also cover FP8/F32;
  actual internal split sizes depend on dtype and aligned dimensions.
- Current source inspected for this handoff has removed FP8 NN's `return ()`
  exclusion: FP8 NN now receives five sequences, plus its 12 shape cases
  (17 cases, not 60). The old explanatory comment remains stale. This is
  source observation, not a fresh numerical pass. Recollect counts after edits.
- `PTODSL_INSTANCE_IDS` still omits the nine newly added FP8-transpose and
  F32-IEEE/HF32-transpose instances. Explicit materialized-body requirements
  are therefore weaker for those entries; inspect the selection utility's
  actual rejection behavior rather than assuming fallback is accepted.
- `unit_flag=True` requests eligibility, not guaranteed insertion. Prove
  nonzero producer/consumer call arguments and their runtime conditions;
  presence of flag branches inside a helper is insufficient. Disabled callers
  can reach zero even when helper definitions contain all flag modes.
  Executed decoded simulator instructions establish simulated path coverage;
  generated IR establishes compilation only. Physical hardware needs a device
  run and suitable trace. No decoded trace or physical-device proof was obtained
  in this session.

## Rebase and failure triage

October 26 rebase onto `071fee64` brought unit flags, shared scratch and broader
bridge changes (memory/strides, broadcasts/casts, layernorm, host separation,
PTOAS pin). The four FP8/F32 transpose commits were replayed branch work.
For the structured MmadL1 helper interface, unit_flag is the only added operand.

Fresh source with stale binaries/resources produces misleading failures:

| Symptom | Check first |
| --- | --- |
| unsupported result or unit flag contract / Fixpipe rejects flags | stale conversion binary |
| 8-operand call to 9-operand Fixpipe helper | binary/resource ABI mismatch |
| addressof references undefined scratch global | old importer omits globals |
| runtime IR lacks scratch global and uses 38-operand helper | stale installed resource |
| FileCheck expects `%arg37: i64)` | update expected ABI to `%arg37: i64, %arg38: i8)` and capability |
| FileCheck expects `disable_gemv :` | tolerate printed operand attribute dictionary, retaining mode checks |

Build BOTH bishengir-opt and bishengir-compile; lit uses build/bin while runtime
usually uses build/install/bin. The importer resolves resources relative to the
executable under ../lib/bishengir/ptodsl/cube. Regenerating Python output alone
changes neither installed resources nor compiler binaries. See
[build recipe](../../references/build-run.md).
