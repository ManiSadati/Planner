# A5 SET2D current contract

Current source task: [2026-12-02 exact instance migration](../tasks/2026-12-02-set-l1-2d.md).

`hivm.hir.vbrc` with L1 destination uses `set_l1_2d_<native-type>`
and native library max rank 1. The A5 Cube definitions are in
`bishengir/lib/Template/lib/RegBase/Cube/compat/DMA/Cbuf/set2d.cpp`
and `Cube/include/DMA/SET2D.h`. The scalar precedes the destination
descriptor. The descriptor contributes the aligned pointer plus its element
offset and `sizes[0]`. The native fill uses one repeat of
`ceil(sizeof(T) * sizes[0] / 32)` contiguous 32-byte blocks. Its CPU trace
checks even size, 32-byte address alignment, and unit stride. Callers must
reserve storage for the rounded footprint.

The resolver uses the exact native symbol with an `__pto_` prefix and passes
`(scalar: T, dst: !pto.ptr<T, l1>, count: i64)`. This shares the Cube
pointer view and the exact native-call import route used by DMA. With the
resource present, a rank-one half zero fill proceeds through the resolver
instead of the old inline fill. Higher-rank inline handling is independent.
The unimplemented FP8 instances have no new registration.

| Native suffix | Resource key / file stem |
| --- | --- |
| `bfloat16_t` | `set_l1_2d_bf16` |
| `float` | `set_l1_2d_f32` |
| `half` | `set_l1_2d_f16` |
| `int8_t` | `set_l1_2d_i8` |

Status is source inspection only. Before treating this as a validated
replacement, generate all four resources with the current bindings, refresh
the build and executable-relative resource prefixes, run the conversion
fixture and PTOAS lowering, and pass the exact native and bridge runtime
cases with their numerical and guard assertions.

The typed PTODSL bodies use `pto.raw_fill_l1`. BF16 and half preserve
their 16-bit payloads. F32 follows the native half narrowing and widens
the rounded value for the 32-bit write. Signed INT8 follows the low 16
bits of the native pack, `(signedValue << 8) + signedValue`; for
`-2` the resulting word is `0xfdfe`. The observer uses INT8 ND2NZ,
identity INT8 MMADL1, and INT32 Fixpipe to expose all L1 bytes and check
the exterior GM guards. The four finite scalar patterns and two geometries
are planned coverage. F32 edge payload behavior and hardware are unverified.
