# NZ2DN dual F32 UB
Symbol fixpipe_nz2dn_dual_float_to_float_4d_to_2d_ubuf, __pto_ export, existing 12arg dual ABI. Coordinator owns generator/docs/local runner; integration worker conversion sources; tests worker conversion/runtime. User owns generation/build/install/tests; unrun.
Native contract Cube/compat/Fixpipe/Fixpipe.cpp NZ2DN core: descriptor rows=n_size, cols=m_size; row doubles m, column doubles n and maxes m with dst pitch. canEnableHWDualDst(...false) always rejects hardware; final unsplit intrinsic is unreachable for accepted dual modes. Shared split row pads both halves to dst pitch but source offset uses unpadded ceil half*16; column source offset half_n*src_stride. NZ2DN source DN stride1.
Generator hierarchy public -> UB dispatcher -> NZ2DN core -> shared dual split -> UB intrinsic wrapper. Static transform_mode preserves existing NZ2ND behavior. Quant0/15, relu0/1. Native assumptions retained; no hardware-dual promise for NZ2DN.
Lessons: read allow_hw_dual_for_transform argument before interpreting native final intrinsic; final zero dual mode is not evidence of enabled hardware split.

Coverage added: three transposed dual shape cases + eight controls = 11 per flow; positive and unsupported-control conversion fixtures. Runtime transpose fusion/auto-binding selection unrun, exact-symbol assertions reject wrong selection. Local parallel runner checks software subblock0/1 executed instructions. Static AST parsing and git diff --check passed only. Existing staged I32 work preserved.

User structural correction: NZ2DN now mirrors NZ2ND shared dispatcher -> separate dual core. Unimplemented single core call is commented out with explicit NotImplementedError. Dispatcher forwards subblock and optional conversion/mode arguments. Transfer computation unchanged; no regeneration/build/test performed.

User generation failed: NZ2DN unit_flag verifier uses m_ConstantInt and did not recognize pto.constant1 loop0 stride. Generator now emits arith.ConstantOp i64 1 for NZ2DN layout operand (existing MmadL1 raw arith precedent), preserving unit flags. Syntax/diff checked, generation rerun pending; no PTOAS source change.
