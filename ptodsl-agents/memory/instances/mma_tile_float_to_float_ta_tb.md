# Instance: mma_tile_float_to_float_ta_tb

> 2026-10-26 update: this record's 38-operand ABI and pre-rebase coverage/status
> describe its historical review. Current migrated MmadL1 helpers use a final
> i8 unit_flag (39 operands) and shared scratch state. See the
> [current contract](../topics/unit-flags-and-shared-scratch.md) and
> [dated validation handoff](../tasks/2026-10-26-unit-flags.md). Do not infer new
> per-instance numerical or hardware passes from the conversion-suite result.


- Reviewed 2026-10-23 by coordinator; source only on `celine/ptoas-bridge` at `cbe6ffee` plus task changes.
- Native: RegBase/Cube/LocalMmad.cpp REGISTER_MMA_TILE_TA_TB, ordinary A5 IEEE f32 inputs/accumulator, no bias/scaling. Transpose flags follow native suffix.
- Export `__pto_mma_tile_float_to_float_ta_tb`; key/resource `mmadl1_f32_f32_ieee_ta_tb` / `.mlir`.
- Cube `mmadl1_ptodsl.py`, specialization/probe in `cube_ptodsl_utils.py`, 38-operand structured adapter. C0=8; 128-element physical fractal; parent pitches stride0/128; native per-operand wait/load/release sequence, initialization and split-K retained.
- CMake resource list and explicit importer source wired; generated resource absent until user generation. Existing exact selection/adaptation reused.
- Runtime ID `f32-ieee-ta-tb`, 13 random f32 cases including internal split-K. Expected 13 native + 13 bridge executions, none executed.

| Gate | Status |
| --- | --- |
| Native contract / source wiring | observed |
| Generation / embedded resource / ABI materialization | not-run |
| Conversion / PTOAS lowering | not-run |
| Native / bridge numerical / hardware | not-run |

See [task](../tasks/2026-10-23-f32-transpose.md) for full revisions, ownership and next actions. User owns all generation/build/testing. Surrounding native ND2NZ/Fixpipe dependencies are outside this scope. Source presence is not a replacement validation claim.
