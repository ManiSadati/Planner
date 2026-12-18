# INT8 sequence native Fixpipe selection assertion

User authorized assertion fix and requested behavior explanation. Coordinator owns template_runtime/utils.py, MmadL1/native-instances/test_mmadl1_native_instances.py and this record. No tests/build/generation run; three excluded build-tools runner files preserved.

Read existing exact callers: Fixpipe, ND2NZ, MmadL1 shapes/sequences. Default assertion policy remains strict about exact PTODSL selection in bridge mode; require_ptodsl controls additional definition/body checks. New keyword allow_native_fallback=False independently permits exact native calls only when explicitly requested and returns their native identity. Mutually exclusive with require_ptodsl=True. Only integer sequence Fixpipe consumer opts in; producer and floating consumers retain strict checks. Removed unreachable duplicate expected-call check. Native-flow behavior/evidence output unchanged.

Evidence: user bridge run ~/local-template-test-runs/mmadl1-parallel/2026-10-28_17-05-22_06rl2rdo has five sequence logs with native Fixpipe rejection before launch. Native run reported17/17 pass. Bridge reported9pass/8fail; three shape failures are RV_VLD alignment assertions, unrelated to this fix's scope. No numerical pass for the five sequences may be inferred from accepting compilation.

Validation: git diff --check clean; all executable checks not-run by user direction. No MLIR regeneration/compiler rebuild needed for Python-only changes. User can rerun sequence cases using --flow ptoas --instances i8-nn --sequences enabled,disabled,split-k,caller-k,caller-k-once --jobs8 with existing runner. Result pending. Shared lessons saved in coordinator role notes.
