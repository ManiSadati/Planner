# Instance: mma_tile_float8_e4m3_t_to_float_ta_tb

> 2026-10-26 update: this record's 38-operand ABI and pre-rebase coverage/status
> describe its historical review. Current migrated MmadL1 helpers use a final
> i8 unit_flag (39 operands) and shared scratch state. See the
> [current contract](../topics/unit-flags-and-shared-scratch.md) and
> [dated validation handoff](../tasks/2026-10-26-unit-flags.md). Do not infer new
> per-instance numerical or hardware passes from the conversion-suite result.


- Reviewed 2026-10-23 by coordinator; task [FP8 TB](../tasks/2026-10-23-fp8-tb.md).
- Checkout: `celine/ptoas-bridge`, NPU-IR `390529097ac684bbc2fec6c1ec8b686ecef9c412`
  plus task implementation. Four revisions and dirty ownership are in the task.
- Native: RegBase/Cube `LocalMmad.cpp` ordinary A5 registration and
  `mma_tile_core`; MLIR identity excludes `_mlir_ciface_`.
- Inputs f8E4M3FN / CCE float8_e4m3_t / PTODSL f8e4m3, f32 accumulator/output;
  C0=32 elements, 512-byte physical fractal. L1 A=nZ, B=nZ;
  L0A=zN and L0B=nZ. TB B transfer has hardware transpose=false.
- Actual M/K/N remain distinct from physical extents. Wrapper uses parent
  `stride_0 / 512` pitches. Structured adapter applies effective pointer offsets.
- Existing 38-argument pointer/control/rank4-metadata ABI retained. Native naming
  selects `__pto_mma_tile_float8_e4m3_t_to_float_ta_tb`; existing adapter and
  explicit importer materialize the Python-generated body.
- Resource/key `mmadl1_f8e4m3_f32_ta_tb`, authoring source `mmadl1_ptodsl.py`;
  CMake and importer register its `.mlir` file.
- Native event order: first A wait, A copy, final A release, first B wait,
  B copy, final B release; initialization applies only to first internal slice.
  Capacity uses 32KiB half-banks / 64KiB full L0A/B.
- Test: `mmadl1-fp8-tb-ptodsl.mlir`; runtime MmadL1 native-instances module,
  instance `f8e4m3-ta-tb`. Curated matrix is ordinary 12 shapes, matching FP8 TA
  (the exact-dyadic 13-case TA matrix is for F16/BF16).

| Gate | State / scope |
| --- | --- |
| Native contract/source | Observed against current native source |
| Generation | Pass: self-test, reproducibility, existing-resource drift review |
| PTOAS lowering | Pass: probes M/K/N=13/17/9 and 48/2240/64 |
| Build/registration/conversion | Pass: build/install equality for resources, installed selection/body check, 106/106 affected conversion tests |
| Native numerics | Pass: small-b16, small-b64, native-b64, boundary-b16-32-16 (4/12); eight unfinished |
| Bridge numerics | Pass: small-b16 and native-b64 (2/12); remaining ten not run |
| Physical A5 / strict native-free kernel | Not run |

Evidence: `~/tmp/fp8-tb-task/generator/`; final per-gate reconciliation follows
in the task. See [layout/event lessons](../topics/layout-and-events.md).

Simulator smoke evidence: `~/tmp/fp8-tb-task/runtime/{native-smoke-private,bridge-smoke}/`.
Bridge exact target call/body is confirmed; surrounding native fallback is
`fixpipe_nz2nd_float_to_float_4d_to_2d_gm`. Input quantization precedes CPU oracle,
existing atol=0.15/rtol=0.02 retained. This is simulator evidence, not hardware.

Native extra two passed in `runtime/native-remaining/`. Testing stopped on user
request; boundary-b32-16-32 was interrupted without PASS and is unfinished.
Use `runtime/resume.sh` for remaining cases. Supplemental internal split-K
numerics remain unrun; conversion/lowering cover split geometry.
