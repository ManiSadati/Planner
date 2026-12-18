# fixpipe_nz2nd_dual_float_to_float_4d_to_2d_ubuf

Task: [2026-11-09 dual F32 UB](../tasks/2026-11-09-fixpipe-dual-f32-ub.md).
Export `__pto_fixpipe_nz2nd_dual_float_to_float_4d_to_2d_ubuf`; resource is native name plus `.mlir`.

Supported source subset: row/column dual destination; F32 ACC to F32 UB, NZ2ND rank4 to rank2; quant0/15; ReLU0/1; unit flag0/2/3. Channel split and payload ReLU rejected by adapter. Hardware path uses split M/N. Quantized or ReLU cases use two single transfers and native source offsets/subblocks. The helper also has a NO_DUAL branch, but exact dual adapter selects only row/column.

Generated resource, compiler build/install, conversion tests, PTOAS lowering and both native/bridge runtime flows are unrun. User owns execution.
