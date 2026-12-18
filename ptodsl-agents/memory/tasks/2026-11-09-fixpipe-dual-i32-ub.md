# Dual I32 UB Fixpipe
Implemented source registration, structured 12-argument adapter, typed PTODSL wrapper and static no_convert dual specialization, reusing F32 geometry. quant0 only; ReLU0/1. Hardware row/column and two-store software fallback retained.
Owners: coordinator generator/README/local runner; integration agent conversion sources; tests agent conversion/runtime fixtures. Build/install/generation/tests owned by user, all unrun.
Runtime instance nz2nd-dual-i32-i32-ub: three shapes and four row/column plain/ReLU controls. Existing parallel runner verifies executed dual mode/subblock instructions for this instance.
Lesson: specialize quant dispatch statically for integer resources so invalid floating quant operands never materialize. no_convert still performs DMA transfer. Syntax parsing and diff whitespace only checked; no numerical or lowering success claimed.

User conversion run: 22/23 passed, including dual-i32 positive fixture. Negative quant fixture expected adapter failure but HIVM type verifier rejects QF322F32_PRE on i32 first. Corrected expected diagnostic; rerun pending. Other two negative splits produced expected errors. Future negative fixtures must distinguish operation-verifier rejection from selected-template conversion rejection.
