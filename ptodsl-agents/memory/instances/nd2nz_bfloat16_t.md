# Instance: nd2nz_bfloat16_t

- Coordinator source review 2026-10-23; `~/AscendNPU-IR`, `celine/ptoas-bridge`, HEAD `596d11ec` plus prior staged HF32 and new unstaged ND2NZ changes. Full pins in linked task.
- Native source: Cube/compat/DMA/Cbuf/nd2nz.cpp normal registrations; rank2 GM→rank4 L1, effective aligned+offset pointers; source row stride elements converted to bytes; destination loop3 pitch stride0/stride2. C0=16; no byte-only narrow pitch override. Bias native symbols excluded.
- Documented structured helper mapping `nd2nz_bfloat16_t`→`__pto_nd2nz_bf16_gm_l1`; existing six operands (src,dst,rows,cols,source row bytes,destination parent pitch). Existing resource/key `nd2nz_bf16_gm_l1`. Generic native descriptor ABI remains unchanged; helper is not a native-ABI alias.
- Python `nd2nz_fixpipe_ptodsl.py`: normal grouped copy below65535 source row elements; native per-row workaround at/above65535, dst+=row*C0, src+=row*sourceStrideElements, shape1xcols, source stride0, destination group(1,0,parentPitch,0). I8/FP8 bodies unchanged.
- `MatmulRegionToPTO.cpp`: exact native lookup, typed byte-only narrow rule, large-stride eligibility; BF16/F32 zero-fill enabled under existing zero-only decomposed-padding guards. Raw ND2NZ helper does not fill implicitly. Existing resource registry/import entries reused.
- Unsupported structured forms: nonunit source columns, incompatible/dynamic pitches, noncontinuous or undecomposed padding/init remain existing diagnostics/fallback behavior. All ordinary static positive row strides now eligible for requested types.
- Runtime existing ID `bf16`, full12 SHAPE_CASES, existing tolerances. Every ND2NZ instance gets shape evidence and exact mapped-helper assertion. Runtime uses matmul to observe copies, not direct full padded-storage comparison.

| Gate | State |
| --- | --- |
| Native/source mapping and computation | observed |
| Regeneration/current resource body | not-run; old resource stale for new branch |
| Build/install/conversion/PTOAS lowering | not-run |
| Native/bridge numerical/hardware | not-run |

See [task](../tasks/2026-10-23-nd2nz-b16-b32.md). User owns regeneration/build/tests. Regenerate existing resource, then rebuild opt/compiler and install products before runtime. No validated replacement claim yet.

### 2026-10-23 shared-body correction

Supersedes preceding scoped-body/FP8 large-stride exclusion notes: one `_nd2nz_body` now implements native grouped and >=65535-element per-row paths for all existing typed ND2NZ wrappers; FP8 adapter upper-stride restriction removed. Existing key/ABI retained; regenerate resource before validation. Boundary runtime fixtures added, not executed. See current task for user-owned gates.
