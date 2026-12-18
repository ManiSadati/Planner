# PTOAS alignment proof for the I32 permuted UB-to-GM store test

The PTOAS run of `store_ubuf_to_gm_2d_int32_t-contract-permuted-layout`
failed during VPTO emission. The rejected store belongs to the UB vector
permutation that prepares the DMA source. The kernel did not reach its
numerical check.

The saved kernel IR shows a base pointer with `pto.alignment = 32`, an
element offset of `%arg2 * 8`, and an additional index of zero. Each I32
element is four bytes, so every resulting address is the aligned base
plus a multiple of 32 bytes. The store uses the `PAT_VL4` mask.

PTOAS reports that the destination alignment cannot be proven during
`pto.vmi.masked_store` lowering. The aligned lowering should accept this
address while preserving the mask. The existing unaligned prefix path
has a separate contract.

The prior Fixpipe case had the same diagnostic. Its bridge workaround
split the store across the two branches of an `arith.select` so PTOAS
could see both aligned bases. This case instead has an aligned base
followed by a dynamic scaled offset. The same branch split does not apply.
A possible temporary workaround is to specialize or unroll the affected
loop so the offset becomes a compile-time multiple of eight elements.
That workaround has not been tested.

For a PTOAS regression, retain a 32-byte-aligned I32 UB base, a dynamic
index multiplied by eight, and the masked store. Check that the aligned
lowering accepts the address and preserves the four active lanes. Keep
genuinely unaligned addresses subject to the existing checks.

Evidence is under
`~/local-template-test-runs/load-gm-to-ubuf-2d-parallel/2026-11-27_12-02-16_315exu5h/0050-store_ubuf_to_gm_2d_int32_t-contract-permuted-layout/`.
See `run.log:43` and the saved `dump/*/kernel.ptovmi.mlir:46-58`.
