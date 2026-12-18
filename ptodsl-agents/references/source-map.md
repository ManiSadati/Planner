# Source map and first comparison

Paths in this file are relative to `ASCEND_NPU_IR_ROOT`. Case matters:
`RegBase`, not `Regbase`. Inspect the current checkout; paths are navigation
starting points, not a requirement to keep obsolete files alive.

| Concern | Source / reference to read |
| --- | --- |
| Native symbol spelling | `bishengir/lib/Dialect/HIVM/IR/LibraryFunctionOpInterface/LibraryFunctionOpInterfaceImpl.cpp`, `getOpLibraryCallName`; `HIVMToStandard` call construction |
| Ordinary A5 MmadL1 | `bishengir/lib/Template/lib/RegBase/Cube/LocalMmad.cpp`; `include/catlass/gemm/tile/copy_l1_to_l0{a,b}_a5.hpp`, `tile_mmad.hpp`, layout helpers |
| ND2NZ native | Cube `nd2nz.cpp`, `compat/DMA/Cbuf/nd2nz.cpp`, `include/DMA/ND2NZ.h` |
| Output/init dependencies | Cube `Fixpipe.cpp`, `set2d.cpp`, `include/DMA/NZ2ND.h` |
| Python authoring | Cube `mmadl1_ptodsl.py`, `nd2nz_ptodsl.py`, `fixpipe_ptodsl.py`, `cube_ptodsl_utils.py` |
| Offline resources | Cube `PTODSL/instantiations/*.mlir` (also RegBase/Vector for vector families) |
| Exact registry and packaging | `bishengir/lib/Conversion/HIVMTemplatesToPTO/{CMakeLists.txt,PTODSLTemplateRegistry.cpp}` |
| Selection/ABI | Conversion `Cube/MmadL1TemplateSelection.cpp`, `MmadL1PTODSLAdapter.cpp`, `MatmulRegionToPTO.cpp` |
| Explicit imports | Conversion `Cube/PTODSLTemplateImporter.{h,cpp}`; filename on disk is not `PTODSLImporter.cpp` |
| Materialization/pass orchestration | Conversion `HIVMTemplatesToPTO.cpp`; `bishengir/lib/Tools/bishengir-compile/regbase/PassPipeline.cpp` |
| Surrounding pointer/VMI support | `bishengir/lib/Conversion/HIVMAVEToPTOASVMI/HIVMAVEToPTOASVMI.cpp` |
| Compile tests | `bishengir/test/Conversion/{HIVMTemplatesToPTO,HIVMAVEToPTOASVMI,HIVMToStandard}/` |
| Runtime | `bishengir/test/Integration/PTOASBridge/template_runtime/`, especially `utils.py`, `a5/Cube/*/native-instances/` |

For each new instance compare one or two close existing implementations across
native registration, wrapper/shared-body parameters, generated export/ABI,
resource registry/import, conversion checks and runtime cases. Explain semantic
differences rather than copying by dtype alone. `GlobalMmad.cpp`, MX variants,
and older architecture templates do not define ordinary A5 MmadL1 semantics.

The [original guide](../../bridge/planning/cce-to-ptodsl-template-implementation-guide.md)
sections 2 and 4 contain deeper source details. For new families reuse the
investigation process, not the MmadL1 signature.

## Classify symbols before making an instance inventory

A func.func/llvm.func is a definition or declaration, not by itself a template
use; count reachable calls separately. Kernel-specific _attn_/_binned_ names
and *_outlined_vf_* usually identify generated containers. Inspect bodies:
hivm_regbaseintrins.intr.* operations are intrinsic operations, not library
calls. _mlir_ciface_ is a calling-interface convention, not proof of template
identity. Match native registration/implementation and the capture stage.

`vload_BRC_B64_int64_t_rank0_tmp` is an intermediate ABI declaration created
in HIVMAVEToStandard; FixTempFuncCallPattern replaces calls with the real
struct-output rank0 helper. An unused _tmp declaration is not another instance.
Do not generalize suffix-stripping to all names without tracing their creation.

SIMT classification requires context, not naming: div_magic_shift/mul helpers
can execute in scalar setup before launch_func; umulhi calls inside a function
marked simt_entry execute in the SIMT body (simt_callable marks its callee).
thread_id_x and launch target establish the boundary. In current Sin.cpp,
sin_fp32_simt_1d takes UB src/table/dst descriptors and internally async_invoke's
an __simt_vf__ worker. simt_sin_float is a separate scalar-return entry, not a
buffer wrapper or a thread launch. Kernel SIMD/MIX metadata alone cannot rule
out SIMT inside a native callee. Source evidence is not a runtime execution trace.

I64 navigation and status: [current topic](../memory/topics/i64.md).
