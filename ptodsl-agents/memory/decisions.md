# Shared decisions and applicability

## 2026-10-23 — Separate team and evidence baseline

User request: create a new specialized agent system; leave existing Planner
agents unchanged. This folder is self-contained and does not install anything
globally. Source inspection only was performed to seed it; no compiler build,
conversion test, simulator or hardware validation was performed by this setup.

Observed checkout: `~/AscendNPU-IR`, branch `celine/ptoas-bridge`, clean at
`390529097ac684bbc2fec6c1ec8b686ecef9c412`. Dependencies observed:

- Ascend LLVM: `8ce9217f83f3376970d10428de4e2d1c15039e08`.
- PTOAS: `d36100d03255e5e8a858c497a4277708d8b889c9`.
- PTO LLVM: `fa2fd1f75d742fec91ecf40d98c9c7961647ec42`.

These are provenance, not branch-selection instructions. Preserve current user
work; check actual branch/revisions for every implementation assignment.

## 2026-10-23 — ABI direction conflict: inspect before applying

Planner's planning index describes `mani/uniform-template-abi` as an active
follow-up, while older role/guide instructions defer uniform ABI. The observed
checkout retains structured pointer helpers and strict generic native-call ABI
comparison. Do not choose an architectural migration from stale notes. Trace
the assigned checkout and keep its established route; surface the policy
conflict when it affects a requested change. Routine per-instance work can
proceed on its existing architecture without requesting a redesign.

Sources: `../bridge/planning/README.md` and guide sections 1.3, 6.11, 8
(paths relative to Planner; use [planning index](../../bridge/planning/README.md)).
Source evidence: `PTODSLTemplateRegistry.cpp::resolvePTODSLTemplateCalls`,
`Cube/MmadL1PTODSLAdapter.cpp`, generated MmadL1 signatures at setup revision.

## 2026-10-23 — Current code supersedes historical support counts

The current runtime utility rejects target native fallback; guide section 1.4
describes an older tolerant implementation. The utility explicitly maps FP8
ND2NZ to its existing `_gm_l1` helper. F16/BF16 TA and TA+TB resources and runtime
cases now exist; sections 6.5–6.10 describing them as absent are historical.
Current TA exact-dyadic shape selection has 13 cases; INT8-TB has three, versus
the general 12. These observations do not establish fresh numerical passes.

Sources: current `template_runtime/utils.py`, MmadL1 module's `INSTANCE_CASES`,
`TRANSPOSE_A_SHAPE_CASES` and `shape_cases_for`, registered resources in the
conversion CMake file. The source catalog records observed exports/hashes.

## 2026-10-23 — Preserve scope around shared generator drift

The guide section 6.11 scope reduction records the user's request to retain
existing resources, including deferred INT8 drift. Generate shared consumers
into scratch to assess impact, but do not refresh unrelated resources merely
because they differ. Determine whether drift still exists in the active checkout;
the historical note is not a current failing-test result. Necessary dependencies
belong in the task scope; unrelated corrections remain separate.

## 2026-10-26 — Rebase unit flags, shared scratch and evidence boundaries

The pre-rebase 38-operand MmadL1 description is historical. Current migrated
helpers have a trailing i8 unit_flag (39 operands), capability metadata and
shared scratch global; FP8 NN's interface was brought into alignment locally.
Read [the shared contract](topics/unit-flags-and-shared-scratch.md) and [handoff](tasks/2026-10-26-unit-flags.md) before implementation.
Build both optimizer and compiler, refresh the actual executable's resources,
and distinguish source-contract/conversion passes from numerical execution and
actual enabled flag paths. Current source includes FP8 NN sequences; old
exclusion statements are superseded. Scope facts to the recorded dirty checkout.

## 2026-11-06 — PTOAS source is the AscendNPU-IR submodule

User reaffirmed: use `$ASCEND_NPU_IR_ROOT/third-party/ptoas`, not a standalone PTOAS_Markham checkout, for this bridge work. Use the matching AscendNPU-IR build-ptoas bindings/tools. Confirmed build-ptoas/CMakeCache.txt CMAKE_HOME_DIRECTORY points to this submodule. That cache separately records a Python interpreter under ~/llvm-workspace/PTOAS_Markham/.venv; this is an interpreter environment path only, not the PTOAS source or tool selection. Do not infer a standalone checkout dependency from its name or silently replace the interpreter without checking binding ABI. Historical standalone checkout guidance does not override this source choice.

## 2026-11-06 — Active selected build directories (user correction)

Use AscendNPU-IR/build-selected-template-commits for NPU-IR and AscendNPU-IR/build-ptoas-selected for PTOAS, with their install/ prefixes. PTOAS source remains third-party/ptoas. Selected PTOAS cache records ~/.venv/npuir-sim-3.6-bridge-support/bin/python; use its python/ bindings plus submodule ptodsl in PYTHONPATH for generation. Existing fixpipe() uses these builds through ~/tmp/npuir-selected-cann92 compiler/PTOAS wrappers; retain that runtime setup. This supersedes the preceding task-specific build/ and build-ptoas/ command recommendations and their interpreter choice. No build/environment modification performed.
