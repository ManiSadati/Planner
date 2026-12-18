# Instance: mma_tile_float_to_float_ta_tb_hf32

> 2026-10-26 update: this record's 38-operand ABI and pre-rebase coverage/status
> describe its historical review. Current migrated MmadL1 helpers use a final
> i8 unit_flag (39 operands) and shared scratch state. See the
> [current contract](../topics/unit-flags-and-shared-scratch.md) and
> [dated validation handoff](../tasks/2026-10-26-unit-flags.md). Do not infer new
> per-instance numerical or hardware passes from the conversion-suite result.


- Reviewed 2026-10-23; coordinator source review only. Checkout `~/AscendNPU-IR`, `celine/ptoas-bridge`, NPU-IR `cbe6ffee` plus prior staged IEEE work and new unstaged HF32 changes.
- Native source: RegBase/Cube/LocalMmad.cpp REGISTER_MMA_TILE_TA_TB_HF32; same float core with HF32=true. Ordinary A5, f32 operands/accumulator; no bias/scaling. Transpose flags follow exact suffix.
- Export `__pto_mma_tile_float_to_float_ta_tb_hf32`; key/resource `mmadl1_f32_f32_hf32_ta_tb` / `mmadl1_f32_f32_hf32_ta_tb.mlir`.
- Python wrapper `mmadl1_f32_f32_hf32_ta_tb` and probe specialization `f32_f32_hf32_ta_tb`. C0=8; parent pitches stride0/128; 38-operand structured adapter; ordered operand events, split-K and init preserved. Both MAD paths use existing HF32 NN `pto.Tf32Mode.ROUND_EVEN` mapping.
- CMake resource list and explicit importer source connected; generated file intentionally absent until user generation.
- Runtime ID `f32-hf32-ta-tb`, input_precision=hf32, seeded random f32, 13 shapes (all 12 SHAPE_CASES plus internal split-K), unchanged tolerance and all-instance target/evidence checks.

| Gate | State |
| --- | --- |
| Native/source contract | observed |
| Generation / embedded registry materialization | not-run |
| Conversion / PTOAS lowering | not-run |
| Native / bridge numerics / hardware | not-run |

See [task](../tasks/2026-10-23-hf32-transpose.md) for full provenance and commands. User owns generation/build/tests. Surrounding native ND2NZ/Fixpipe dependencies remain out of scope. Presence is not validated replacement evidence.
