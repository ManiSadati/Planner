# Task: 2026-10-26 unit-flag knowledge handoff

- Objective: persist the session's unit-flag/shared-scratch changes, validation,
  and failure lessons under ptodsl-agents only; no source/build/runtime changes
  authorized by this documentation task.
- Owner: coordinator, solo; documentation ownership released on completion.
- Checkout: ~/AscendNPU-IR, celine/ptoas-bridge,
  `8c3bd7df0b471f6229494f61058d8051b42da406` plus staged/unstaged Python,
  generated MmadL1 resources, runtime and conversion-test changes; PTOAS dirty.
- Ascend LLVM: `8ce9217f83f3376970d10428de4e2d1c15039e08`.
- PTOAS: `5ce40f710f7f83b8d1fb2d8c36647bb811236a49`.
- PTO LLVM (third-party/ptoas-llvm-project):
  `fa2fd1f75d742fec91ecf40d98c9c7961647ec42`.

## Changes and evidence from the preceding session

- Probe now supplies final i8 for FP8 NN; generator adds its capability and
  self-test expects 39 operands for every emitted MmadL1 specialization.
  Executed generator self-test passed using build-ptoas/install Python bindings.
- Fixed F32_TRANSPOSE_SHAPE_CASES's undefined SHAPE_CASES reference to
  FLOAT_SHAPE_CASES. Module import passed with 280 shapes/105 sequences at that
  earlier point. Those counts predate FP8 NN's later inclusion in sequences;
  they are not the current collected count.
- User simulator logs showed an old installed 38-operand FP8 helper without
  shared scratch. No numerical run passed in that captured failed launch.
- After rebuilding bishengir-opt, six failures remained from stale FileCheck
  ABI/printed-attribute expectations. Updated FP8 TA/TB, F32 IEEE/HF32 transpose,
  single/all-unit-flag fixtures, retaining flag-mode checks and adding capability
  assertions. Executed `build/bin/llvm-lit -v
  bishengir/test/Conversion/HIVMTemplatesToPTO`: 37/37 pass. Evidence:
  `/tmp/mmadl1-conversion-lit.log` (ephemeral, revalidate if absent).
- Current runtime source inspection during this documentation task shows FP8 NN
  exclusion removed, despite stale comment: all instances now receive five
  sequence configs. This was observed, not introduced by this docs task and
  not numerically validated here. PTODSL_INSTANCE_IDS still omits nine recently
  added transpose instances; selection/body proof must be audited.

## Gates and remaining work

| Gate | Status / scope |
| --- | --- |
| Generator source contract | pass, preceding session |
| Conversion | pass, 37/37 preceding session, dirty checkout |
| Installed binaries/resources | must verify before runtime; no install claimed here |
| PTOAS acceptance / native and bridge numerics for all new instances | not-run in this handoff |
| Executed unit-flag instruction trace / physical hardware | not-run |

No broad runtime completion claim. Next work: verify installed prefix,
recollect runtime cases, require intended replacement/body for new instances,
run matched native/bridge shapes and sequences, trace call-mode conditions and
executed flag operands when claiming actual path coverage.

## Durable locations

Shared contract: [unit flags and shared scratch](../topics/unit-flags-and-shared-scratch.md).
Recipes: references generation-integration, runtime-tests, conversion-tests,
build-run. Existing instance notes retain historical gates with a dated
supersession pointer rather than inheriting unrun numerical passes.
