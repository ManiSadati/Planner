# FP32 to BF16 GM NZ2ND Fixpipe

Exact native symbol: fixpipe_nz2nd_float_to_bfloat16_t_4d_to_2d_gm. Source implementation authorized; user owns ALL generation/build/conversion/runtime execution. No dependency or runner changes.
Checkout ~/AscendNPU-IR celine/merge-new-templates at4b5e38ae6; initial dirty only untracked third-party/ptoas. Prior F32 GM work committed. Active builds build-selected-template-commits and build-ptoas-selected; PTOAS source third-party/ptoas.
Owners: generator fixpipe_ptodsl.py/README; integration conversion CMake/importer/adapter/pass; tests conversion/runtime fixtures; coordinator task/instance/topic and review. All execution gates not-run; generated resource intentionally absent pending user generation.
Contract: same native GM NZ2ND descriptor geometry, actual cols, empty guard,11arg structured ABI; BF16 destination and native conversion mode. Preserve existing F32 GM/UB bodies. Supported controls to be reconciled from native and pinned PTOAS; no claim of complete all-mode equivalence.

Compiler/source review: shared GM11 adapter now accepts BF16 destination only with F322BF16=16, ReLU0/1; exact symbol collection/import and packaging connected. Generator static conversion_mode specialization reuses GM hierarchy; pinned PTO syntax requires bf16(1.0) payload for f32_bf16, plain conversion ignores scale. Existing F32 branch preserved. No generated resource, execution or numerical claims. Revisions: Ascend LLVM95c4693447af2473be62bdee19522cbe596f9e96; PTOAS5ce40f710f7f83b8d1fb2d8c36647bb811236a49; PTO LLVMfa2fd1f75d742fec91ecf40d98c9c7961647ec42.

## Source handoff

Three workers completed assigned source/README/compiler/conversion/runtime files and saved role lessons. Coordinator reviewed shared GM specialization, adapter eligibility, materialization, generated-signature expectations and BF16 reference/rounding cases; git diff --check clean. Five new conversion fixtures. Runtime nz2nd-f32-bf16-gm has16cases/flow:12shapes+2sequences+2controls including signed halfway ties. No tests/collection/generation/build/install executed. Check-only2->clear3 runtime remains uncovered. Dynamic strides/offset/empty guards have conversion fixtures, not numerical evidence.

## User commands

```bash
export ASCEND_NPU_IR_ROOT="$HOME/AscendNPU-IR"
export NPUIR_BUILD="$ASCEND_NPU_IR_ROOT/build-selected-template-commits"
export PTOAS_BUILD="$ASCEND_NPU_IR_ROOT/build-ptoas-selected"
export CUBE="$ASCEND_NPU_IR_ROOT/bishengir/lib/Template/lib/RegBase/Cube"
export PYTHONPATH="$PTOAS_BUILD/python:$ASCEND_NPU_IR_ROOT/third-party/ptoas/ptodsl"
"$HOME/.venv/npuir-sim-3.6-bridge-support/bin/python" \
  "$CUBE/fixpipe_ptodsl.py" \
  --emit-instantiation fixpipe_nz2nd_float_to_bfloat16_t_4d_to_2d_gm \
  > "$CUBE/PTODSL/instantiations/fixpipe_nz2nd_float_to_bfloat16_t_4d_to_2d_gm.mlir"
# Continue only after successful generation.
cmake --build "$NPUIR_BUILD" --target bishengir-opt bishengir-compile -j2
cmake --install "$NPUIR_BUILD" --component bishengir-publish-products
"$NPUIR_BUILD/bin/llvm-lit" -v \
  "$ASCEND_NPU_IR_ROOT"/bishengir/test/Conversion/HIVMTemplatesToPTO/fixpipe-*.mlir \
  "$ASCEND_NPU_IR_ROOT/bishengir/test/Conversion/HIVMTemplatesToPTO/native-fallback-families.mlir"
fixpipe --flow npuir --instances nz2nd-f32-bf16-gm --jobs 2
fixpipe --flow ptoas --instances nz2nd-f32-bf16-gm --jobs 2
```
Existing .bashrc fixpipe function targets selected builds through established CANN wrappers. No PTOAS rebuild required. Existing F32 GM and UB runtime filters may be rerun for regression after shared source change; no unrelated resource refresh requested.
