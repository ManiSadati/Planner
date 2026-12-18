# Normal F32-to-BF16 4D-to-4D CBUF
Exact fixpipe_normal_float_to_bfloat16_t_4d_to_4d_cbuf __pto_ export; same13arg CBUF descriptor ABI destination ptrbf16mat.
Coordinator generator/docs; integration agent conversion sources; tests agent test files. User owns all generation/build/install/tests, unrun.
Native Cube/Fixpipe.cpp registers BF16 CBUF normal at108. Shared geometry unchanged; static f32_bf16 selector emits bf16(1.0) payload, quant16 only, ignores quant_scale native. ReLU0/1 flags0/2/3. No new shared-pass changes requested. Automatic BF16 L1 path does not channel-split, explicit native control remains shared.
Source status only, execution gates pending.

Coverage17cases/flow=12shared shapes+3BF16 controls(conversion,ignored scale,normalReLU)+2flag sequences3rounds2launches. BF16 intermediate explicit cast before second dot, final resultFP32. Signed even/odd halfway inputs bounded so tile Gram FP32 exact; reference includes BF16 conversion. Three conversion fixtures positive/unsupported/nativeABI. Static AST/source/whitespace reviewed; no execution. Existing normalF32 generation unaffected by static default selector, only new resource needs generation.
