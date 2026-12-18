# fixpipe_nz2nd_int32_t_to_int32_t_4d_to_2d_ubuf

Task: [batch source extension](../tasks/2026-11-06-fixpipe-bf16ub-i32.md).
Export __pto_fixpipe_nz2nd_int32_t_to_int32_t_4d_to_2d_ubuf; same-name .mlir resource. Structured ABI12, pre_quant=0; ReLU0/1, flags0/2/3. Native destination geometry preserved: UB width max and subblock; GM actual columns and empty guard. Static conversion selector avoids invalid quantization branches. Channel split/payload ReLU rejected.
Source/registration observed; new generated resource absent pending user generation. Generation/build/conversion/PTOAS lowering/native runtime/bridge runtime/hardware all not-run. Integer plain/normal-ReLU runtime fixtures are now present; execution remains not-run. Check-only2->clear3 runtime remains unverified; descriptor dynamic/offset behavior covered by conversion fixtures only.
