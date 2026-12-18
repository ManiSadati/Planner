# INT8 MmadL1 transpose instances

Scope: implement mma_tile_int8_t_to_int32_t_ta, _tb, _ta_tb using existing native B8 transpose templates and ABI39, no native source/dependency/protected runner edits. User owns generation/build/conversion/runtime runs. Source/diff review only.

Coordinator owns cube_ptodsl_utils.py specialization/probe dispatch and task notes. int8_generator owns MmadL1 generator (mmadl1_ptodsl.py); int8_integration owns conversion C++/CMake registration/selection; int8_tests owns conversion fixtures and runtime native-instances module (preserve pre-existing user diff). Build/install owner: user. No generated MLIR files authored by agents.

Revisions: AscendNPU-IR 329b10ebcf9ecda33263d1eecc833bcf3d807dee; Ascend LLVM 8ce9217f83f3376970d10428de4e2d1c15039e08; PTOAS d36100d03255e5e8a858c497a4277708d8b889c9; PTO LLVM fa2fd1f75d742fec91ecf40d98c9c7961647ec42. Initial dirty tracked scope: native-instances runtime module. Three protected runner scripts untracked; do not edit.

Pending: native layout/transpose contract reconciliation, worker diffs, generation instructions, unrun validation handoff. Previous i8-nn user report PTOAS17/17, NPUIR16/17 plus isolated retry passed; evidence applies only to NN.

## Source implementation handoff

All three wrappers reuse existing B8 transpose paths with i8 input/i32 accumulator, C0=32, stride0/512 parent pitches, 39 operands and trailing unit flag. Native A5 copy templates explicitly group INT8 with FP8 E4/E5. TA uses physical transpose and per-K-group odd-M packing; TB nZ-to-nZ movement does not set physical transpose. Existing generic selection/structured adapter needs no logic changes. Added SPECIALIZATIONS/probe dispatch, explicit maps, importer constants/entries and CMake resource paths only. Generated resources remain user-owned: use `Cube/mmadl1_ptodsl.py --emit-instantiation <key>` with exact keys `mmadl1_i8_i32_ta`, `mmadl1_i8_i32_tb`, `mmadl1_i8_i32_ta_tb`; same filenames under PTODSL/instantiations. No old combined generator script in this checkout.

Two new conversion fixtures: `mmadl1-int8-ta-ptodsl.mlir`, `mmadl1-int8-tb-ptodsl.mlir` (TB+TATB). Coverage includes exact exports, ABI39/unit flags, materialized bodies, parent pitches, odd-M packed copy loop, internal slicing/accumulate. Runtime adds i8-ta and i8-ta-tb; makes all three transpose variants strict PTODSL; 13 shapes+5 sequences=18 per variant/54 total. Reuses integer exact oracle and native Fixpipe consumer allowance. Previous runtime module user edits preserved. All native/bridge numerical and conversion gates remain unrun; only static source/diff review. User must generate resources before CMake/build, then rebuild optimizer/compiler and install products. Protected runners unchanged.

Generation handoff correction: bare python3 lacked ptodsl; failed redirects created zero-byte files for all three resources. Reuse earlier E5M2 environment: PTO_PYTHON=$HOME/llvm-workspace/PTOAS_Markham/.venv/bin/python3, PYTHONPATH=$ASCEND_NPU_IR_ROOT/build-ptoas/install, LD_LIBRARY_PATH=$HOME/llvm-workspace/llvm-project/build-shared/lib:$ASCEND_NPU_IR_ROOT/build-ptoas/lib plus existing value. Generate to .tmp and move only after successful exit, with set -e; never present bare python3 as working setup. No generation executed by agents.
