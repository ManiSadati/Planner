# Types, packing and precision

Seeded from guide sections 4, 6.3, 6.7, 6.9 and inspected typed wrappers on
2026-10-23; see [baseline](../decisions.md). These are scoped A5 Cube notes,
not claims that every variant has runtime validation.

| Family | CCE / MLIR / PTODSL | Bytes per element | C0 | Accumulator / distinction |
| --- | --- | --- | --- | --- |
| F16 | `half` / `f16` / `pto.f16` | 2 | 16 | f32; final Fixpipe output may differ |
| BF16 | `bfloat16_t` / `bf16` / `pto.bf16` | 2 | 16 | f32; never reinterpret as half |
| INT8 | `int8_t` / `i8` / typed byte pointer | 1 | 32 | i32; B8 transfer packing |
| FP8 E4M3 | `float8_e4m3_t` / `f8E4M3FN` / `pto.f8e4m3` | 1 | 32 | f32; B8 movement is not integer arithmetic |
| F32 | `float` / `f32` / `pto.f32` | 4 | 8 | f32; IEEE and HF32 distinct exact names/modes |

HF32 round-even belongs on MAD and MAD_ACC; IEEE has no `tf32_mode`. `_hf32`
is a native suffix, `_ieee` can be only a filename/key. Do not derive export
names from the filename. New types require separate pointer legality, zero-fill
byte count, packing and numerical-oracle analysis. Rank-4 Cube byte pointers
and vector signed/signless byte carriers have different lowering constraints.

When adding a type, record native/MLIR/PTODSL/PyTorch spellings, element width,
C0/alignment, legal spaces/ranks, input/accumulator/output types, native source,
precision, affected wrappers/resources/tests and evidence. Do not generalize
these rows to FP4, MX, bias or another architecture without tracing its source.
