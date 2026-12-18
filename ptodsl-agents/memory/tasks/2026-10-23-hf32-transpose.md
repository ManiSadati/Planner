# Task: HF32 MmadL1 transpose

- Requested exact natives: `mma_tile_float_to_float_ta_hf32`, `mma_tile_float_to_float_ta_tb_hf32`, `mma_tile_float_to_float_tb_hf32`.
- Root coordinator; 2026-10-23. User explicitly owns generation, builds and all test execution; all workers informed. Source review and whitespace checks only.
- Checkout `~/AscendNPU-IR`, branch `celine/ptoas-bridge`, NPU-IR `cbe6ffee3fddf470fc136b18436d7c036de3007a`; Ascend LLVM `8ce9217f83f3376970d10428de4e2d1c15039e08`; PTOAS `d36100d03255e5e8a858c497a4277708d8b889c9`; PTO LLVM `fa2fd1f75d742fec91ecf40d98c9c7961647ec42`.
- Prior IEEE transpose changes/resources/tests staged at task start; preserve index exactly. New changes unstaged only. No staging/commits.

## Contract and ownership

Ordinary A5 LocalMmad HF32 registrations; f32 inputs/accumulators, C0=8, transpose geometry/pitch/event contract inherited from IEEE transpose; HF32 mode must match native round-to-nearest. Active 38-operand structured adapter unchanged.

| Work | Owner | Files | State |
| --- | --- | --- | --- |
| Python wrappers/maps/probes | generator | Cube Python only | assigned |
| Registry/import packaging | integration | HIVMTemplatesToPTO C++/CMake only | assigned |
| Conversion/runtime coverage | tests | bishengir/test only | assigned |
| Task/instance/source reconciliation | coordinator | team memory | active |
| Generation/build/install/validation | user | resource/build/install prefixes | reserved; not-run |

Expected keys `mmadl1_f32_f32_hf32_{ta,ta_tb,tb}`. Existing fallback fixture uses HF32 TA and must move to an unsupported exact instance. Preserve all-instance evidence and exact target selection; full standard shape matrix plus split-K for new variants. No tolerance weakening.

## Gates and resume

All new generated resources pending user generation; registration cannot materialize until generated. Generation must precede CMake build. Runtime requires bishengir-compile rebuild plus bishengir-publish-products install, not opt-only rebuild. Prior ModuleNotFoundError prevention: use configured binding Python and PYTHONPATH including build-ptoas/python and third-party/ptoas/ptodsl.

Native contract/source under review. Generation, conversion, PTOAS lowering, native/bridge numerical and hardware gates all not-run. No historical IEEE results imply HF32 passes.

## Source handoff and static evidence

Generator/integration released files. Python adds three wrappers/maps/probes using existing `_mmadl1_body` unchanged, ordered events, C0=8 and parent pitch stride0/128. Both MAD and MAD_ACC inherit ROUND_EVEN, matching existing HF32 NN generated resource `tf32_mode(round_even)`. Integration adds three resource constants/table rows/CMake paths, table 28→31, no adapter changes.

Conversion: new `mmadl1-f32-hf32-transpose-ptodsl.mlir` checks exact definitions/38 operands, nontrivial parent pitches/C0=8 load steps, event order and rounding on both MAD paths. `mmadl1-specializations-ptodsl.mlir` adds three exact dispatches. Missing-resource fixture now uses `mma_tile_with_float_bias_float_to_float_ta`, since HF32 TA becomes supported. Native naming/shape adaptation reviewed in source.

Runtime adds `f32-hf32-ta`, `f32-hf32-ta-tb`, `f32-hf32-tb`, each input_precision=hf32 and 13 shapes including ALL standard SHAPE_CASES plus split-K. Expected 39 new cases per backend; none run. Existing tolerances and global strict target selection/evidence retained.

Coordinator static diff/contract review completed; `git diff --check` and cached whitespace checks clean. Prior staged work preserved; new source edits unstaged, new focused fixture untracked. No generation/build/import/collection/test executed. No generated HF32 resource hashes or numeric results exist yet.

Next user actions: set PYTHONPATH and configured binding Python; generate `mmadl1_f32_f32_hf32_{ta,ta_tb,tb}` using `Cube/mmadl1_ptodsl.py`; build bishengir-opt AND bishengir-compile -j2; run focused lit files; install component bishengir-publish-products; then run native/bridge wrappers with HF32 filter. Generation must finish before CMake build, runtime install refresh must finish before runtime. No completion claim beyond source readiness.
