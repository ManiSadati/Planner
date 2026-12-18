# Instance: mma_tile_float8_e4m3_t_to_float_ta

> 2026-10-26 update: this record's 38-operand ABI and pre-rebase coverage/status
> describe its historical review. Current migrated MmadL1 helpers use a final
> i8 unit_flag (39 operands) and shared scratch state. See the
> [current contract](../topics/unit-flags-and-shared-scratch.md) and
> [dated validation handoff](../tasks/2026-10-26-unit-flags.md). Do not infer new
> per-instance numerical or hardware passes from the conversion-suite result.


- Reviewed 2026-10-23 during team setup; source inspection only.
- Baseline/revisions: [shared decisions](../decisions.md), `celine/ptoas-bridge`
  at `39052909`, clean at inspection.
- Native source: RegBase/Cube `LocalMmad.cpp`, FP8 TA registration; native MLIR
  identity omits `_mlir_ciface_` and includes `_ta`.
- A5, f8E4M3FN inputs, f32 accumulator; A=`nZ`, B=`zN`, L0A=`zN`, L0B=`nZ`.
  See [packing/layout notes](../topics/layout-and-events.md) and guide 6.11.
- Export: `__pto_mma_tile_float8_e4m3_t_to_float_ta`.
- Python: `mmadl1_ptodsl.py`; instantiation/resource
  `mmadl1_f8e4m3_f32_ta` / `mmadl1_f8e4m3_f32_ta.mlir`.
- Setup route: structured pointer/scalar/metadata adapter; inspect current
  signature before editing on a different branch.
- Conversion examples: `mmadl1-fp8-ta-ptodsl.mlir`,
  `mmadl1-specializations-ptodsl.mlir`; runtime ID `f8e4m3-ta` in the MmadL1 module.

| Gate | Current evidence state |
| --- | --- |
| Source/resource/export registration | Observed; see source catalog for hashes |
| Reproducibility/build/install equality | Not run during setup |
| Conversion/PTOAS/native/bridge runtime | Not run during setup |
| A5 hardware | Not run during setup |

Historical evidence: guide 6.11 records 12/12 native and bridge cases, then a
scope reduction; 6.12 records two post-ND2NZ-fix caller regressions. Those dates,
resources and surrounding dependencies matter. They are not current-branch
passes. Next assignment: recheck current semantics/ABI and reuse evidence only
where provenance applies; do not reimplement an already-present resource.
