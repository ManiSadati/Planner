# Normal F32 4D-to-4D CBUF Fixpipe
Exact fixpipe_normal_float_to_float_4d_to_4d_cbuf, __pto_ export; source source_n1,m1,m0,n0 and destination m1,m0 passed as six i64 plus ptracc/ptrmat, flagi8,quanti64,scalef32,relui64 plus trailing channel_split i64 (13args).
Ownership coordinator generator/docs; integration agent conversion sources; tests agent test files. User owns generation/build/install/tests, unrun.
Native Cube/compat/Fixpipe/Fixpipe.cpp normal4d4d cbuf core: srcM=src1*src2; srcN=src0*src3; dstM=dst1*dst2; srcStride=srcM, dstStride=dstM*(channel_split ? 8 : 16). Size-based contiguous assumption retained. Channel split supported, quant0/15 relu0/1. c0_pad docs HIVMDMAOps.td limit to integer merge tail, irrelevant F32.
Hierarchy public wrapper -> cbuf4d4d dispatcher -> normal core -> cbuf transfer. PTO layout None defaults NZ2ND, so explicitly use ('nz2nz',channel_split) for native NORMAL, no loop3 (PTO forbids). No dependency source edits.
Runtime needs second dot consumer forcing L1, ordinary dot/vector/store fixture cannot prove CBUF selection. All runtime selection/numerical gates pending.

Source review found chained F32 dot uses channel splitting; implemented native C0 width choice and trailing channel_split ABI instead of rejecting required runtime path. Existing unrelated helpers unchanged.

InlineFixpipe required fix: conversion to normal/channel-split previously dropped scale, C0pad and unit flag metadata. Scoped replacement now forwards them via full builder. Regression source test added by tests worker. Runtime dedicated chained-dot tests pending, not claimed passing. Provenance NPU-IR1279b5997, AscendLLVM95c4693447af2473be62bdee19522cbe596f9e96, PTOAS5ce40f710f7f83b8d1fb2d8c36647bb811236a49; recursive submodule status blocked by preexisting missing mapping 3rdparty/VfSimulator.

Final test scope: 7runtime cases per flow (3shapes,4controls), exact symbol/body, quant/relu/flags and runtime scale dependency assertions; no sequence fixture for CBUF. Three conversion fixtures normal-f32-cbuf positive/unsupported/native-ABI; focused regression test Dialect/HIVM/Regbase/inline-fixpipe-enable-fixpipe-nz2nz.mlir. All execution gates unrun. Python AST and whitespace checks passed.

2026-11-10 user scope correction: remove shared InlineFixpipe semantic changes from migration. Restored InlineFixpipe.cpp and regression fixture to HEAD, preserving removed diff in deferred-inline-fixpipe-controls.patch. This supersedes earlier inclusion. Scaling runtime tests still require native-baseline investigation because rewrite may discard explicit scale; no failures observed yet and no pass asserted. Do not weaken assertions or change shared CCE behavior to make bridge migration pass.

2026-11-10 shape expansion supersedes 3-shape coverage: CBUF_SHAPE_CASES aliases all12 SHAPE_CASES, plus4controls=16 runtime cases/flow. Masked tiled K-loop producer; each M/N program writes disjoint full padded blockM*blockM Gram of its intermediate tile. CPU reference mirrors tile-local Gram (not full global Gram). Exact symbol/body and zero tolerance retained. Static source review/AST/whitespace only; runtime selection/resource limits including128x128 final accumulator unrun. No shared-pass change restored.

User old7case run Nov10 09:42: three old shapes pass both flows; controls fail parse linalg.transpose due invalid trailing result type arrow. Removed arrow in explicit_cbuf_control_ir matching repository linalg.transpose examples. Thus these failures do not test scale-loss hypothesis. Rerun pending; no build/generation needed for fixture-only edit.

Nov10 user authorized minimal InlineFixpipe fix after both native/bridge scaling failures. Changed only quantScale capture/forwarding (custom builder c0pad nullptr retains prior behavior), added scale-only regression in existing inline-fixpipe-enable-fixpipe-nz2nz.mlir. Broader deferred patch remains deferred. No build/test/generation performed.

User correction: correctness coverage must include CBUF unit flags, earlier sequence omission inadequate. Added enabled/disabled CBUF sequence fixture via tests worker,3 rounds2 launches with exact consumer flags. Minimal InlineFixpipe preservation extended to explicit unit_flag_cond/mode/group via full builder, c0pad still prior nullptr for scoped F32 no-op. Regression checks scale and dynamic explicit flag/group7. Execution pending; no blanket full correctness claim.

Final new count18 per flow:12shapes4controls2CBUF sequences. Sequences static-unroll3 rounds, two fresh-sentinel launches, require >=3 exact CBUF calls and flags3/0 with per-function constant resolution. Runtime/compile execution remains user-owned, unrun. No resource regeneration required for these pass/test edits.

Rebase audit correction: duplicate contradictory fallback expectations were already in origin/master, not introduced solely by user conflict resolution. Reconciled native-fallback-families.mlir to only unsupported fixpipe_nz2nd_float_to_half_4d_to_2d_gm, since ND2NZ and F32 UB copy have materialized resources. Whitespace only checked; user owns conversion rerun.
