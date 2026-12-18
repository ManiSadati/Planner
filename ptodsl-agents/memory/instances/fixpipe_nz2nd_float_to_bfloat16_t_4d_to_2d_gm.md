# fixpipe_nz2nd_float_to_bfloat16_t_4d_to_2d_gm

Task: [source extension](../tasks/2026-11-06-fixpipe-bf16-gm.md).
Native exact symbol exported as __pto_fixpipe_nz2nd_float_to_bfloat16_t_4d_to_2d_gm, same-name .mlir resource. Native GM descriptor semantics: actual cols, element stride0/stride2 pitch, offsets included, skip empty extents. GM11 ABI same F32 helper except BF16 GM destination. pre_quant16 F322BF16, scale inert, ReLU0/1, flags0/2/3. Static Python conversion specialization emits f32_bf16 with bf16(1.0) payload required by pinned syntax. No dependency changes.
Source/registration observed. Generated resource intentionally absent. Generation/build/conversion/PTOAS lowering/native runtime/bridge runtime/hardware all not-run. Fixtures16cases/flow:12shapes+2sequences+2controls, BF16 references and signed halfway cases. Check-only2->clear3 runtime and numerical dynamic-offset/empty-view coverage remain gaps.
