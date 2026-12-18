# Layout, transpose, descriptor and event lessons

Seeded from guide sections 6.2–6.12 on 2026-10-23. Verify against the active
native source and generated helpers before modifying these contracts.

- Logical NN/TA/TB/TA+TB select native suffixes and physical L1 layouts. For
  non-B8 paths, A/B L1-to-L0 transfer transpose flags are respectively
  false/true, true/true, false/false, true/false. NN B movement can already use
  hardware transpose. B8 TA has its own segmented/aligned controls.
- Actual M/K/N differ from physical rank-4 extents. Tail views keep parent
  pitch. Effective pointer offsets must be applied once. ND2NZ source row
  stride is in bytes; destination pitch derives from physical strides.
- FP8 ND2NZ narrow columns (<32) use destination stride 1; wider cases retain
  parent pitch. Unsupported layout/init/padding and native large-row workaround
  forms must keep their documented fallback/rejection boundaries.
- A5 L0A/L0B capacities are each 64 KiB with 32 KiB ping-pong half-banks.
  Convert bytes to elements before offsets/capacity; choose K limits using
  actual aligned M/N and packing. Large caller blocks do not prove internal
  helper K splitting was executed.
- Keep init on the first internal slice only, accumulate thereafter, first
  input waits, final input releases, scratch-reuse events and operand ordering.
  Optional negative event IDs mean disabled. Do not remove waits to bypass a
  stall. Intra-block events and FFTS cross-core synchronization are different.
- Equal square tensors or symmetric data can hide a transpose/stride error.
  Use distinct physical extents, offsets and non-symmetric numerical inputs.

For a new transpose/layout, record logical math, physical GM and L1 A/B shapes,
layout tags, transfer controls, metadata units, capacity alignment, effective
offsets, init/event order and concrete discriminating tests. Link the instance
record so each role can reuse the evidence without duplicating the algorithm.

## 2026-10-23 — FP8 TB and TA+TB

On `celine/ptoas-bridge` at `39052909` plus the FP8-TB task, native
`LocalMmad.cpp:171–195` orders A wait/copy/release before B wait/copy/release.
New TB now joins existing B8-TA event scheduling through
`int8_b8 and (a_transpose or b_transpose)`; copy geometry keeps its separate
`a_transpose and int8_b8` condition. This preserves prior generated resources
(known INT8-NN drift is unrelated and untouched). Verify ordering, not merely
presence of wait/set operations. Conversion assertions cover event operands.

FP8 TB uses L1B=nZ and L0B=nZ with hardware transpose=false. Both new wrappers
derive parent physical pitches from stride0/512 (16x32 one-byte fractal).
Parent-pitch/offset conversion fixtures prove adapter/body behavior; they are
separate from numerical native/bridge evidence because native reconstruction
uses descriptor sizes. See [task/evidence](../tasks/2026-10-23-fp8-tb.md).

## 2026-10-23 — ordinary ND2NZ B16/B32 descriptors (source review)

Native Cube/compat/DMA/Cbuf/nd2nz.cpp: ordinary half/bfloat16/float destination loop3 stride is dst.stride0/dst.stride2 even for columns<32. The pitch1 exception applies only to byte elements (or separate bias templates). Source row field threshold65535 counts elements, while PTO source stride counts bytes. At/above threshold use row-by-row src+row*elementStride, dst+row*C0, shape(1,cols),src_layout0,dst_group(1,0,parentPitch,0), matching pinned MteGmL1Frac builder/expansion operand order. Scope: ordinary A5 ND2NZ, not bias/FP8 changes. Source-only; generation/lowering/numerics not run. See [task](../tasks/2026-10-23-nd2nz-b16-b32.md).

## 2026-10-23 — One native-style ND2NZ body for all existing typed wrappers

- User direction supersedes prior scoped-body choice: keep minimal original-file changes and use one shared `_nd2nz_body` for f16/bf16/f32/i8/f8e4m3, with element_bytes supplied by typed wrappers. Removed `_nd2nz_with_large_stride_body`; ordinary grouped DMA and >=65535-element per-row workaround now live together as native does.
- Earlier notes saying I8/FP8 bodies remain unchanged or FP8 large-stride native fallback is retained are superseded for this change. FP8 now eligible for large source row strides; INT8 generated helper gains branch but native INT8 dispatch/runtime remains outside migration scope.
- One generated resource per dtype contains both paths, selected by the source row stride argument at execution (constant folding may simplify at compile time). No second instantiation needed. Refresh all five existing ND2NZ resources; no ABI/key/export change.
- Test coverage must distinguish source assertions from execution: standard contiguous runtime matrix never reaches65535 row elements. Add bounded explicit-stride cases at65534/65535; keep full existing shapes/tolerances. Generation/build/tests remain user-owned and unrun.
