# INT8 vector-accumulation alignment investigation (read-only)

User asks cause, case specificity and fix route for three bridge crashes. No builds, generation, runtime tests or source edits authorized/executed for this investigation. Preserved existing assertion-fix edits and the three excluded runner files. Coordinator and independent generator/integration workers inspected existing artifacts and source only.

## Evidence

Saved bridge run: ~/local-template-test-runs/mmadl1-parallel/2026-10-28_17-05-22_06rl2rdo. Native counterpart2026-10-28_16-45-16_6m970o32 reports17/17pass. Bridge9/17pass: five sequences rejected native I32 Fixpipe before launch (separate assertion fix), three runtime shape crashes.

- Failing0008 large-b128,0010 large-b256-128-64,0011 large-b64-128-128 have block N128, vector half-rows64/128/32, inner column loop0..128 step64 (two iterations).
- Passing0007large-b64,0009large-b128-256-128,0012large-b128-64-64 have block N64/256/64, inner chunk counts1/4/1. This is correlation, not proven causality.
- All failed PC0x164d90110; pc_start_addr0x164d8e000; relative offset0x2110. ELF symbol table places outlined_vf_0.vector.thread at0x2100, size48. Saved IR defines vf_0 as INT32 UB partial-sum vector addition, not MAD.
- Failed addresses0x2001fe/0x8001fe/0x801fe are not even4-byte aligned. Pattern equals512*halfRows^2+510; do not infer root from this arithmetic coincidence.
- IR row/column expression is base+(row*128+column)*4, with second-input buffer_index*8192*4 and aligned UB bases65536/0. Calls pass buffer index0/1. Source inspection found no wrong offset/memref mapping. PTOAS addptr/load lowering scales i32 element offsets by4; bounded IV narrowing restores index correctly. Optional soft-postupdate is disabled in saved invocation.
- Matching float IEEE NN and E5M2 NN large-b128 saved IR retains L0C accumulation and writes via GM Fixpipe, without this outlined integer vector-add path. Native INT8 saved npuir IR includes the same outlined sum calls and passes numerically; the difference is downstream bridge/backend compilation.

## Bounded hypotheses / next diagnostics

1. Two-trip nested VF loop downstream instruction selection/count/postincrement is the strongest shape-correlated hypothesis, not demonstrated root cause. A semantics-preserving experiment is unrolling only constant inner vector loops with tripcount2 before downstream LLVM/vendor lowering; compare original three failing cases, a passing INT8 case, and native baseline. No patch written or workaround claimed working.
2. Ascend source already has FinalizePTOASVMIBridgePass with private vector helper inlining, but Tools regbase emit-vmi pipeline and installed Triton ptoas_vmi_to_npubin do not invoke it. Saved public/no_inline helpers therefore do not prove stale binaries. Wiring finalization is a separate candidate, not proof of root; do not combine candidates and lose attribution.
3. User can generate lower-level snapshot with pinned ptoas --pto-backend=vpto --pto-arch=a5 --emit-vpto-llvm-ir <saved kernel.ptovmi.mlir> -o /tmp/i8-large-b128.llvm.mlir. Compare vf address arguments/loop IV before vendor code generation. Agent must not execute generation.
4. CANN llvm-objdump default/-d/--mcpu=dav-c310[-vec]/--disassemble-aicore prints <not available>; ELF symbols/PC mapping usable, decoded register producer not yet available. No instruction/register proof obtained.

Conclusion: bad-address root cause remains unresolved. Existing observations isolate integer vector accumulation and a shape-dependent downstream lowering pattern; do not claim MAD arithmetic, event ordering, small-matrix barrier, native Fixpipe correctness or a particular compiler pass caused the crash without evidence. No source fix or successful rerun claimed.

## User-generated LLVM snapshots reviewed

User generated vector-address-debug.ll in cases0008(fail) and0009(pass). Both contain vector then cube LLVM modules. Coordinator and independent generator review found VF0 differs only in constants8192/16384 slice elements,128/256 row pitch,128/256 column loop bound. Function ABI24 flattened descriptor/index arguments, descriptor construction, PHIs and scope metadata are otherwise identical. Checked every read descriptor field initialized; caller supplies aligned accum65536/131072, partial UB0, index0/1. Row0..63, column0/64 (or0/64/128/192) generate256-byte-aligned load addresses. No demonstrated erroneous pointer, loop recurrence, undef field or scaling in these snapshots.

Fault is localized beyond the inspected LLVM semantics, but vendor intrinsic interpretation/optimization/codegen versus execution state/simulator cannot yet be distinguished. Do not claim a proven vendor compiler bug. Next artifact: CANN-generated assembly from extracted vector module, retaining recorded O2/arch/compiler options. Agents did not run generation/build/tests and made no source edits. Two-iteration unrolling remains only an unvalidated hypothesis/workaround.

## User authorization and attempted backend diagnostics

User explicitly authorized running the proposed assembly-generation commands (superseding generation restriction for these diagnostics only; builds/runtime tests remain user-owned). Both driver -S and save-temps/via-file-asm reject device-side -S. Tried direct cc1 using exact command captured from verbose driver; -S rejected there too. Machine pass dumps reject print-after/print-after-all; cc1 optimized text rejects emit-llvm. Both installed Bisheng and CCEC objdump show not available for vector instructions. Verbose standalone vector-module object generation also aborts with stack smashing; not original runtime failure and not a proven root cause. Diagnostic logs saved alongside original cases0008/0009 (assembly-driver/backend, machine-address-debug, optimized-driver). Source unchanged, no tests/builds run. Earlier proposed -S recipe was unsupported on installed toolchain; do not hand it off as known working. Need supported decoded simulator instruction/register trace or controlled workaround experiment to resolve downstream cause.

## Concrete next diagnostic prepared: crash-surviving A5 register trace

Runtime worker prepared ~/local-template-test-runs/mmadl1-debug/msprof-with-trace and trace-config/ TOML copies. Private config enables scalar/vector register logs, immediate flushing and sigabrt_flush; leaves all cores enabled. CANN libstars get_config_file_path static inspection confirms CAMODEL_CONFIG_PATH directory search semantics. Wrapper injects config and per-job CAMODEL_LOG_PATH=$PWD/raw-trace inside --application, preserving profiler child launch behavior. No installed CANN/protected-script changes. No simulator run; actual trace production pending user execution.

Correct reproduction: bash "$ASCEND_NPU_IR_ROOT/build-tools/run_mmadl1_parallel.sh" --flow ptoas --instances i8-nn --shapes large-b128 --jobs 1 --msprof "$HOME/local-template-test-runs/mmadl1-debug/msprof-with-trace" --output "$HOME/local-template-test-runs/mmadl1-debug/int8-trace". Preserve intended existing CANN_ROOT; do not switch to other installation based on worker example. Need raw trace around PC0x164d90110 and preceding address-register producer, identify core/output tile if recorded. This is evidence collection, not a fix or a validated tracing recipe until executed.

## Breakthrough: user trace shows call-clobbered live arguments

Trace run2026-10-29_11-44-43_7m4yvyu6 private raw logs available. Use instr_log (completed execution), not instr_popped_log (load destination values can still be old).

core1.veccore1.instr_log: scalar helper d00 loads dynamic buffer index X2=64 instead0/1; d08 loads UB base X3=0x200000001fe instead0. Caller f024 stores X8=64 via STP to SP-0x758, second half SP-0x750; caller f034 stores packed X7 via STP to SP-0x790. Callee d00 encoded IMM0x8b0 is signed12 -0x750; d08 IMM0x870 is signed12 -0x790, matching caller arg slots. First call initialized index/base0. Callee d14/d18 overwrites X7 with packed setup constant0x200000001fe and d20/d24 overwritesX8=64. After return caller reuses these changed registers to prepare next call without restoring intended live values. This is generated caller/callee live-register preservation failure; not demonstrated frame overlap or arithmetic bug in PTODSL.

Then d28 shifts wrong index64 by15 giving0x200000; d2c adds wrong base0x200000001fe giving0x200002001fe; d34 truncates to32bits0x2001fe; value packed into VF arguments before RV_VLD at relative0x2110. This explains observed exact badaddr. Full backend pass responsible still unidentified; do not assign specific register-allocator defect beyond demonstrated codegen/calling-boundary violation.

Candidate Ascend-side correction: ensure existing outlined vector helper inlining/finalization executes before exporting PTOAS VMI, removing this faulty call boundary; alternatively correct downstream compiler calling convention/live-register handling. Shape dependence plausibly different generated helper scratch-register use; only traced failing128 case confirmed.

## Follow-up: narrow bridge-side fix added, awaiting user build/runtime validation

User asked how to fix failing cases. Re-ran the existing installed `bishengir-opt` finalizer on the user-provided failing saved VMI (generation/inspection only, no test/build/runtime):

```sh
run="$HOME/local-template-test-runs/mmadl1-debug/int8-trace/2026-10-29_11-44-43_7m4yvyu6/0001-i8-nn-shape-large-b128"
vmi=$(find "$run/dump" -name kernel.ptovmi.mlir -print -quit)
"$HOME/AscendNPU-IR/build/bin/bishengir-opt" "$vmi" \
  --finalize-ptoas-vmi-bridge -o /tmp/i8-nn-large-b128-finalized.mlir
```

In output the `outlined_vf_0` function body is inlined in the caller loop and its `func.call` is gone. This is direct evidence that call-boundary removal is possible for the faulty helper, not evidence that runtime passes afterward.

Added a focused pass, `inline-ptoas-vector-helpers`, which reuses only existing relax-and-inline logic (not the broader VMI finalizer canonicalizations), and inserted it immediately after HIVMAVE-to-VMI conversion in bridge compilation. Files changed: `bishengir/include/bishengir/Conversion/Passes.td`, `bishengir/include/bishengir/Conversion/HIVMAVEToPTOASVMI/HIVMAVEToPTOASVMI.h`, `bishengir/lib/Conversion/HIVMAVEToPTOASVMI/HIVMAVEToPTOASVMI.cpp`, `bishengir/lib/Tools/bishengir-compile/regbase/PassPipeline.cpp`. `git diff --check` only; no build/tests run per user instruction. This edits bridge lowering for all private vector helpers and needs user rebuild plus runtime comparison/rerun to validate and detect any side effects. Do not call it a proven fix until runtime validation.
