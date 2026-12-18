# PTODSL source catalog

Observed UTC date: 2026-10-23. Branch: `celine/ptoas-bridge`.
NPU-IR: `390529097ac684bbc2fec6c1ec8b686ecef9c412`.

- ascend_llvm: `8ce9217f83f3376970d10428de4e2d1c15039e08`.
- ptoas: `d36100d03255e5e8a858c497a4277708d8b889c9`.
- pto_llvm: `fa2fd1f75d742fec91ecf40d98c9c7961647ec42`.

Dirty status: M bishengir/lib/Conversion/HIVMTemplatesToPTO/CMakeLists.txt
 M bishengir/lib/Conversion/HIVMTemplatesToPTO/Cube/PTODSLTemplateImporter.cpp
 M bishengir/lib/Conversion/HIVMTemplatesToPTO/Cube/PTODSLTemplateImporter.h
 M bishengir/lib/Template/lib/RegBase/Cube/cube_ptodsl_utils.py
 M bishengir/lib/Template/lib/RegBase/Cube/mmadl1_ptodsl.py
 M bishengir/test/Integration/PTOASBridge/template_runtime/a5/Cube/MmadL1/native-instances/test_mmadl1_native_instances.py
?? bishengir/lib/Template/lib/RegBase/Cube/PTODSL/instantiations/mmadl1_f8e4m3_f32_ta_tb.mlir
?? bishengir/lib/Template/lib/RegBase/Cube/PTODSL/instantiations/mmadl1_f8e4m3_f32_tb.mlir
?? bishengir/test/Conversion/HIVMTemplatesToPTO/mmadl1-fp8-tb-ptodsl.mlir.

Source files and literal CMake lists only; no build, import, ABI, lowering or runtime validation.

Exports follow the current CMake line-scanning convention; this is not an MLIR parser.
A helper suffix is not automatically a native identity. Record explicit mappings in instances/.

CMake source: `bishengir/lib/Conversion/HIVMTemplatesToPTO/CMakeLists.txt`.
CMake SHA256: `c870a717d8cf93030309d0822517e9444793490e06a1a89159103518b09ca3c9`.

| Domain / resource filename | CMake registered | Observed exports | SHA256 |
| --- | --- | --- | --- |
| cube/`fixpipe_nz2nd_f32_bf16_row_split_ub.mlir` | yes | `__pto_fixpipe_nz2nd_f32_bf16_row_split_ub` | `b78785b1aaf06d7be59562273839c498780690540d3362514bfa587e875da1a6` |
| cube/`fixpipe_nz2nd_f32_bf16_single_ub.mlir` | yes | `__pto_fixpipe_nz2nd_f32_bf16_single_ub` | `6ecc4ce14e2875c4f746b9e01942edb634b00e9114e0c8858855b5d9a485ed1e` |
| cube/`fixpipe_nz2nd_f32_f16_row_split_ub.mlir` | yes | `__pto_fixpipe_nz2nd_f32_f16_row_split_ub` | `b1738389795ff91375d11d741b876e83ad5c77fd00645bb058019c33b17ba623` |
| cube/`fixpipe_nz2nd_f32_f32_row_split_ub.mlir` | yes | `__pto_fixpipe_nz2nd_f32_f32_row_split_ub` | `ade4ca9b6b48db39f0ec784d774d50e115a6d70a35e9e0bc69ae7e2c15878b70` |
| cube/`fixpipe_nz2nd_float_to_float_4d_to_2d_ubuf.mlir` | yes | `__pto_fixpipe_nz2nd_float_to_float_4d_to_2d_ubuf` | `feb0e3dc8e3f95cbe5755ce240aa87647645d44777e3564c4dbc41646dca74dd` |
| cube/`mmadl1_bf16_f32_nn.mlir` | yes | `__pto_mma_tile_bfloat16_t_to_float` | `e7ef6b63b0eec59c19625dbac4adfae769a7801a86e876c2cdcb2d60901b54ae` |
| cube/`mmadl1_bf16_f32_ta.mlir` | yes | `__pto_mma_tile_bfloat16_t_to_float_ta` | `525101cb03b28c3022dfade74e89c3c51c25ba0b59c994532ec047b046f6434c` |
| cube/`mmadl1_bf16_f32_ta_tb.mlir` | yes | `__pto_mma_tile_bfloat16_t_to_float_ta_tb` | `cc2b67295a8a599023ea151e474cd6b01dc1bae5571dd907000afc30a9e9028c` |
| cube/`mmadl1_bf16_f32_tb.mlir` | yes | `__pto_mma_tile_bfloat16_t_to_float_tb` | `23836de4d8f44c417c43993236e2ea87cd945c6ca906aeae90418633e3374c44` |
| cube/`mmadl1_f16_f32_nn.mlir` | yes | `__pto_mma_tile_half_to_float` | `dac0961cedffe7ed2eeec15f3cbaf66bdea6408bff3a71858f838a8104de2138` |
| cube/`mmadl1_f16_f32_ta.mlir` | yes | `__pto_mma_tile_half_to_float_ta` | `f7108e25ace315859c53c4da75997c5ef3040d4fa7d9ad6673708c15529c629c` |
| cube/`mmadl1_f16_f32_ta_tb.mlir` | yes | `__pto_mma_tile_half_to_float_ta_tb` | `6374992f7cdd54b239e1f44f92358b356fdbebba5ccce916c907f14daefe8aec` |
| cube/`mmadl1_f16_f32_tb.mlir` | yes | `__pto_mma_tile_half_to_float_tb` | `d7dc465d98422e92f4d4274861fb10cc830ff028829b9ed83e455b25eedf523f` |
| cube/`mmadl1_f32_f32_hf32_nn.mlir` | yes | `__pto_mma_tile_float_to_float_hf32` | `86357e69be2c3baa975591489df9758510a2aa81d479c55da47fb8ebf14d79af` |
| cube/`mmadl1_f32_f32_ieee_nn.mlir` | yes | `__pto_mma_tile_float_to_float` | `d967dc12ae7d3bea5be459ac429d32a651901a78f479438d12918d629ce06039` |
| cube/`mmadl1_f8e4m3_f32_nn.mlir` | yes | `__pto_mma_tile_float8_e4m3_t_to_float` | `aa632bfe815ce3dd44106829899674a5f41e019a529eda6169627958d9cf6c20` |
| cube/`mmadl1_f8e4m3_f32_ta.mlir` | yes | `__pto_mma_tile_float8_e4m3_t_to_float_ta` | `9f2498b8a49c3307a549a37f9132bd665e6ddde8e4557262bb50040bbfa39e8b` |
| cube/`mmadl1_f8e4m3_f32_ta_tb.mlir` | yes | `__pto_mma_tile_float8_e4m3_t_to_float_ta_tb` | `b343b27f570636514e99934bd46f1748a2f0a3c50e3bd18db8e416ed767e3349` |
| cube/`mmadl1_f8e4m3_f32_tb.mlir` | yes | `__pto_mma_tile_float8_e4m3_t_to_float_tb` | `f33659b31425f0b6f4e6ec1186533aee602c1cc0e3c2da1c132fe1d9e22ae216` |
| cube/`mmadl1_i8_i32_nn.mlir` | yes | `__pto_mma_tile_int8_t_to_int32_t` | `cb6c425d283f90b2ca1db7ae85980baff154611b58fec68543fe41ea33d8d7c0` |
| cube/`nd2nz_bf16_gm_l1.mlir` | yes | `__pto_nd2nz_bf16_gm_l1` | `cbb85ee323a273f254eac9baeb9e76114eb2687f57d3b5f083c026e060c89984` |
| cube/`nd2nz_f16_gm_l1.mlir` | yes | `__pto_nd2nz_f16_gm_l1` | `c67c403d8bbce094463c796c8b368c8711b863158c84f2c325e7819ed53f7bb0` |
| cube/`nd2nz_f32_gm_l1.mlir` | yes | `__pto_nd2nz_f32_gm_l1` | `56fa0cce1de396985b1af5d83fa8d2579ac92417fd498888f77164c2654e041a` |
| cube/`nd2nz_f8e4m3_gm_l1.mlir` | yes | `__pto_nd2nz_float8_e4m3_t_gm_l1` | `894c5000ae28d2d4917d4872aa33cb11990a98966cd83fbcb8ba3d7bde163ffc` |
| cube/`nd2nz_i8_gm_l1.mlir` | yes | `__pto_nd2nz_i8_gm_l1` | `7d3ec076edbcfd48a03467f0dec01cb08534dab775a21b30a92541d7da8fb3f3` |
| vector/`copy_ubuf_to_cbuf_2d_half.mlir` | yes | `__pto_copy_ubuf_to_cbuf_2d_half` | `1b6e57d1f629a549bb280dff8e0f98d3137cd6011a900644ac46510c59617565` |
| vector/`cumsum_2d_f32_dim0.mlir` | yes | `__pto_cumsum_2d_f32_dim0` | `b7baabde6c9cdfcae1307a3d5959c0228d52a7776f336370945fefcafccdd141` |
| vector/`load_gm_to_ubuf_2d_half.mlir` | yes | `__pto_load_gm_to_ubuf_2d_half` | `a32b26bb48ad45958afa23b6dea16be345e9b83bf7a1c2e1beb7404ab7d59db9` |
| vector/`store_ubuf_to_gm_2d_half.mlir` | yes | `__pto_store_ubuf_to_gm_2d_half` | `365591de547d23595fdd89a884089c9565cb46ce3479137aebf5d70fd908e671` |

29 source resources observed; 29 registered in CMake.
No execution gates were run by this scan.

Refresh from the team root into scratch, inspect it, then copy the reviewed output:

```bash
python3 scripts/inventory.py --root "${ASCEND_NPU_IR_ROOT:-$HOME/AscendNPU-IR}" --format markdown > /tmp/ptodsl-source-catalog.md
```

Use `--format json` for full source paths and structured fields.
