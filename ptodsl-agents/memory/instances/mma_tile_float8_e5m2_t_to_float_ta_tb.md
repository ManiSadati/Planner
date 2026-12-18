# Instance: mma_tile_float8_e5m2_t_to_float_ta_tb

Reviewed by coordinator, 2026-10-28. Checkout celine/new-templates at d0fecc02695018c784950065889cb395ed0f5a77 plus task changes. See [task](../tasks/2026-10-28-fp8-e5m2.md) for four revisions, owners, execution commands and exclusions.

- Native contract: ordinary A5 LocalMmad.cpp E5M2 registration; one-byte inputs, F32 accumulator, no bias/scaling/HF32. Variant: ta_tb.
- Export: __pto_mma_tile_float8_e5m2_t_to_float_ta_tb.
- Instantiation key: mmadl1_f8e5m2_f32_ta_tb; resource: Cube/PTODSL/instantiations/mmadl1_f8e5m2_f32_ta_tb.mlir.
- Source: Cube/mmadl1_ptodsl.py typed wrapper, cube_ptodsl_utils.py specialization/probe. Existing shared B8 body, C0=32, parent descriptor pitch in transpose paths. Native ordered A wait/load/release then B wait/load/release; E5M2 NN explicitly enables ordered_l1_events.
- Existing structured MmadL1PTODSLAdapter/importer: 39 operands, final i8 unit flag, capability attribute, shared native linkonce_odr scratch global. Preserve actual M/K/N, init/accumulate and internal-K last-slice check-and-set.
- CMake/import table registered in source; executable-relative ../lib/bishengir/ptodsl/cube resources must be generated and build/install refreshed by user.
- Dependency: new typed __pto_nd2nz_float8_e5m2_t_gm_l1 (six-operand structured adapter); existing F32 Fixpipe. Surrounding native calls/strict native-free status unverified.
- Runtime ID: f8e5m2-ta-tb; 13 shapes +5 sequences declared per variant, source-derived counts only. References quantize CPU inputs to E5M2 before F32 matmul; assertions/tolerances retained.

## Evidence by gate

| Gate | State |
| --- | --- |
| Native contract | observed from source |
| Python implementation / registration / ABI wiring | observed from source; static review only |
| Generated resource / reproducibility | not-run; user owns generation |
| Conversion / materialized PTO body | not-run |
| PTOAS lowering | not-run |
| Native / bridge numerical | not-run |
| Strict native-free kernel / physical A5 | not-run |

Generation, builds and tests intentionally left to user. Do not infer a validated replacement from source presence. Next action: execute task recipe, then inspect exact target selection and numerical results.
