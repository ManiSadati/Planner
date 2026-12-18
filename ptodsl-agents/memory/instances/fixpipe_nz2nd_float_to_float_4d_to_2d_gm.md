# fixpipe_nz2nd_float_to_float_4d_to_2d_gm

Task: [2026-11-06](../tasks/2026-11-06-fixpipe-gm.md). Checkout/revisions/ownership there.
Exact export: __pto_fixpipe_nz2nd_float_to_float_4d_to_2d_gm; resource same native name plus .mlir.
Structured ABI: source ACC pointer, destination GM pointer, rows/cols/source outer/source fractal/destination row stride:i64, unit flag:i8, pre_quant:i64, quant_scale:f32, pre_relu:i64. Effective pointers include view offsets. Strides in elements; source transfer pitch outer/fractal. GM actual column count and zero-size guard match native GM core.
Accepted source subset quant0/15, ReLU0/1, flags0/2/3; reject channel split/payload ReLU. Python owns transfer body; C++ adapts metadata and masks scale. No dependency edits.
Source and registration observed; generated resource absent pending user execution. Conversion, PTOAS lowering, native runtime, bridge runtime, physical hardware all not-run. Runtime source adds18 cases (12 shapes,2 sequences,4 controls); check-only2->clear3 numerical sequence remains outside fixture.
