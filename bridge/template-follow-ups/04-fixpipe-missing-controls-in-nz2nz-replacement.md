# Fixpipe: controls lost when replacing NZ2ND with NZ2NZ

## Issue

`convertNz2NdFixpipeToNz2Nz` in
[InlineFixpipe.cpp](/home/c50066216/AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/InlineFixpipe.cpp)
replaces a Fixpipe operation when the L1 destination requires channel split or
merge. The replacement preserves the quantization mode and ReLU mode, but does
not forward `quant_scale`, `unit_flag_cond`, `unit_flag_mode`, or
`unit_flag_group_id`.

The local preservation change was reverted at the user's request because
changes to this pass are outside the permitted scope. This note records the
remaining behavior. The associated preservation regression was also removed.

## Concrete code path

When neither channel split nor merge is required, the pass updates the existing
operation in place:

```cpp
if (!channelSplit && !shouldEnableChannelMerge(tensorType)) {
  rewriter.modifyOpInPlace(op, [&]() {
    op.setDmaModeAttr(FixpipeDMAModeAttr::get(rewriter.getContext(),
                                          FixpipeDMAMode::NZ2NZ));
  });
  return op;
}
```

That branch retains existing operands and attributes. The other branch builds a
new operation using this shorter builder:

```cpp
auto preQuant = op.getPreQuantAttr();
auto preRelu = op.getPreReluAttr();
// ... create the fractal destination tensor ...
auto newOp = rewriter.replaceOpWithNewOp<FixpipeOp>(
    op, /*result_tensor=*/fixpipeInit.getType(), src, fixpipeInit,
    FixpipeDMAModeAttr::get(rewriter.getContext(), FixpipeDMAMode::NZ2NZ),
    dualDstMode, subBlockIdx, preQuant, preRelu,
    rewriter.getBoolAttr(channelSplit));
```

The builder call has no arguments carrying the original scale or explicit
unit-flag controls. Once the original operation is replaced, those values and
attributes are no longer attached to its replacement.

## Scaling example and observed impact

Consider an F32 accumulator consumed by a second matrix multiply, with an
explicit Fixpipe between them:

```text
mmad0 -> Fixpipe(NZ2ND, QF322F32_PRE, quant_scale=0.5) -> L1 -> mmad1
```

For an F32 channel-split L1 destination, the replacement retains `QF322F32_PRE` but loses the `0.5` scale.
The native/template adaptation path can then supply the default scale `1.0`.
For an accumulator element of `8.0`, the requested intermediate value is `4.0`,
whereas scale `1.0` leaves `8.0`. A following matrix multiply observes that
changed intermediate value.

The `normal-f32-f32-cbuf` runtime controls `scale-half`, `scale-truncated`, and
`scale-relu` failed in recorded native CCE and PTOAS runs before the local
preservation change. Shape cases and the normal-ReLU-only case passed. These
observations are consistent with loss of the scale operand; they do not imply
that every normal CBUF configuration fails.

## Explicit unit-flag example

An input operation can carry:

```mlir
unit_flag_group_id = 7 : i64
// ...
quant_scale = %scale : f32
unit_flag_mode([#hivm.unit_flag<ENABLED_WITH_UPDATE>])
unit_flag_cond(%enable)
```

The replacement above forwards none of these controls. A removed regression
used a `16x16` F32 destination, rewritten to the channel-split
`tensor<2x1x16x8xf32>`, and checked that the scale, condition, mode, and group ID
survived before the second `hivm.hir.mmadL1`.

Sequence tests with automatic unit-flag generation can still pass because
later synchronization passes may assign flags after this replacement. Such
passes do not demonstrate preservation of controls already present on the
original operation. No runtime failure was isolated specifically to loss of
these explicit unit-flag fields.

## Scope and current status

This rewrite precedes native versus PTODSL template selection, so both flows
can encounter it. The in-place NZ2NZ update is unaffected; the loss occurs in
the operation-replacement branch. Unrelated unit-flag group-state limitations
are documented separately in
[follow-up 02](02-mmadl1-fixpipe-missing-unit-flag-group-coordination.md).

The pass now uses its upstream implementation. Scaling control failures remain
an expected limitation for the affected replacement path. Builds and tests were
not run as part of this revert.
