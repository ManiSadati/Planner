# Coordinator lessons

Historical lookup file: search by task symbol/family/error; do not preload.
Use [the reading index](../../READING.md) and current family topics first.
Search [shared decisions](../decisions.md) for applicable decisions. Seed date: 2026-10-23;
setup source observations are not new implementation/test results.

- Current branches can be ahead of the original guide: inspect resource/ABI and
  runtime assertions before assigning a "missing" instance. See the shared
  branch/ABI conflict and source catalog.
- Own shared task/instance records; workers return evidence and role lessons.
  Generator/integration may work independently only after agreeing on ABI and
  disjoint files. A shared install remains shared across worktrees.
- Completion needs per-gate evidence. Preserve native-blocked, not-run, failed,
  fallback-only, simulator and hardware distinctions. Do not restart expensive
  checks merely to reconstruct a status report.

Append/supersede scoped corrections here through ptodsl-learn.

## 2026-10-23 — Review event scheduling independently of copy geometry

- Verified fact, ordinary A5 FP8 TB/TA+TB on existing structured ABI.
- A new typed wrapper reused correct B8 movement but inherited wait-both-first
  scheduling. Native `LocalMmad.cpp:171–195` requires A release before B wait.
- Independent generator review found it; the scoped event guard and conversion
  ordering assertions corrected the new TB resource without changing existing
  resources. See [task](../tasks/2026-10-23-fp8-tb.md) and
  [shared layout/event note](../topics/layout-and-events.md).
- Prevention: compare native event operands and order alongside load controls;
  recheck old emitted resources after any shared conditional change.

## 2026-10-23 — User-directed runtime handoff

- User direction for the FP8-TB task: after implementation and substantial
  validation, stop token-heavy test monitoring and provide commands for the
  user to run remaining tests, with exact completed coverage to avoid repeats.
- Preserve partial per-case evidence; hand off a runnable environment wrapper
  and filters for only missing cases. Do not claim the full matrix completed.
- Future check: when long simulator matrices dominate a session, surface a
  concrete resumable command and current verified coverage early.

## 2026-10-23 — F32 transpose user-owned execution

- User direction: for this implementation session, delegate source work but run no builds, generation, conversion tests or runtime tests; provide commands for the user. This supersedes routine team validation defaults for this task.
- Save each execution gate as not-run, including absent generated resources; CMake registration alone is not implemented/validated materialization.
- Source fact: this branch uses `Cube/mmadl1_ptodsl.py`, not the legacy generator filename from the prompt. New F32 transpose resources must be generated before CMake builds.
- Evidence and resume: [task](../tasks/2026-10-23-f32-transpose.md). Future check: repeat this execution boundary to every delegated worker and distinguish static review from passing tests.

## 2026-10-23 — Generation handoff must include binding environment

- User's generation failed with `ModuleNotFoundError: ptodsl` because the handoff omitted PTODSL/PTOAS PYTHONPATH. No generator body was reached.
- Correction: include `build-ptoas/python` and `third-party/ptoas/ptodsl`, and select the configured binding interpreter rather than bare python3. Current build-ptoas CMake cache records `~/llvm-workspace/PTOAS_Markham/.venv/bin/python3`.
- Applicability: this checkout/build only; inspect CMake cache and extension ABI before reusing elsewhere. No generation/test rerun by agent; user retains execution ownership.

## 2026-10-23 — Uniform MmadL1 selection evidence

- User correction: apply shape-specific evidence and explicit exact PTODSL-symbol checks to every instance, not a recent-migration allowlist.
- Source inspection: `template_runtime/utils.py::assert_expected_template` already rejects native target fallback for every bridge instance (lines 113–119); prior local comment claiming compatibility allowance was stale. Earlier conversational explanation overstated the allowlist's enforcement effect.
- Changed MmadL1 fixture: removed TARGET_EVIDENCE_INSTANCES; always pass evidence_tag=shape.name and assert exact __pto_ symbol whenever using_ptodsl_bridge(). Evidence writes remain conditional on TEMPLATE_TEST_EVIDENCE_DIR. No shape/tolerance changes; no tests run.
- Prevention: inspect current shared helper before explaining or duplicating its checks. See task 2026-10-23-f32-transpose.

## 2026-10-23 — Runtime install prefix stale after opt-only rebuild

- User runtime TA and TA+TB runs failed exact-selection assertions: target native calls remained. These are selection failures before numerical execution, not numerical mismatches.
- Read-only inspection: all three new source resources match build/lib resource hashes; all three are missing in build/install/lib/bishengir/ptodsl/cube. Both build/bin and build/install/bin bishengir-compile predate resource generation. Logs invoke build/install/bin/bishengir-compile.
- Correction: after opt-only conversion validation, build bishengir-compile and install component bishengir-publish-products before runtime. Copying resources alone does not refresh compiled registry. Previous handoff omitted concrete runtime refresh commands.
- User retains build/test ownership. No agent execution of build/generation/runtime. TA/TATB user logs recorded as failed selection; remaining numerical/other cases unrun. Re-run target filters only after refresh, forcing compilation to avoid stale kernel artifacts if needed.

## 2026-10-23 — HF32 transpose follows established compute-mode mapping

- Source-only fact: requested HF32 transpose variants use ordinary float LocalMmad with HF32=true. Reuse IEEE transpose movement/events and HF32 NN ROUND_EVEN on MAD and MAD_ACC; no C++ computation or ABI migration needed.
- Exact suffix ordering is `<ta|ta_tb|tb>_hf32`; resource keys use `f32_f32_hf32_<ta|ta_tb|tb>`.
- Newly supporting HF32 TA invalidates its missing-resource fallback fixture; retain fallback coverage with a distinct absent native instance (F32 bias TA).
- Preserve staged predecessor work, full SHAPE_CASES coverage plus split-K, uniform evidence/strict symbol assertions, and user-owned execution. Handoff must include binding environment AND runtime build/install refresh.
- Evidence/limits: [task](../tasks/2026-10-23-hf32-transpose.md); all execution gates not-run.

## 2026-10-23 — ND2NZ helper presence is not native dispatch

- Source-only: six-operand typed F16/BF16/F32 ND2NZ resources existed, but exact structured native lookup selected FP8 only. Enable native→existing-helper mapping without incompatible native-ABI aliases or generic ABI relaxation.
- Native `<32 columns => destination pitch1` applies only to byte elements. B16/B32 retain descriptor stride0/stride2 even on narrow tails.
- Native source row stride>=65535 elements uses per-row transfers; shared Python workaround must compare element units, retain destination parent pitch, and set destination loop2 stride0. Keep I8/FP8 unchanged when scoped to requested types.
- Padding/init decomposes separately; extend zero-only L1 fill legality to BF16/F32 rather than silently adding fill inside raw ND2NZ.
- User owns generation/build/tests; regenerate changed existing helpers, refresh runtime install, retain full matrix and uniform evidence. See [task](../tasks/2026-10-23-nd2nz-b16-b32.md); execution gates not-run.

## 2026-10-23 — One native-style ND2NZ body for all existing typed wrappers

- User direction supersedes prior scoped-body choice: keep minimal original-file changes and use one shared `_nd2nz_body` for f16/bf16/f32/i8/f8e4m3, with element_bytes supplied by typed wrappers. Removed `_nd2nz_with_large_stride_body`; ordinary grouped DMA and >=65535-element per-row workaround now live together as native does.
- Earlier notes saying I8/FP8 bodies remain unchanged or FP8 large-stride native fallback is retained are superseded for this change. FP8 now eligible for large source row strides; INT8 generated helper gains branch but native INT8 dispatch/runtime remains outside migration scope.
- One generated resource per dtype contains both paths, selected by the source row stride argument at execution (constant folding may simplify at compile time). No second instantiation needed. Refresh all five existing ND2NZ resources; no ABI/key/export change.
- Test coverage must distinguish source assertions from execution: standard contiguous runtime matrix never reaches65535 row elements. Add bounded explicit-stride cases at65534/65535; keep full existing shapes/tolerances. Generation/build/tests remain user-owned and unrun.

## 2026-10-26 — Rebase unit flags, shared scratch and evidence boundaries

The pre-rebase 38-operand MmadL1 description is historical. Current migrated
helpers have a trailing i8 unit_flag (39 operands), capability metadata and
shared scratch global; FP8 NN's interface was brought into alignment locally.
Read [the shared contract](../topics/unit-flags-and-shared-scratch.md) and [handoff](../tasks/2026-10-26-unit-flags.md) before implementation.
Build both optimizer and compiler, refresh the actual executable's resources,
and distinguish source-contract/conversion passes from numerical execution and
actual enabled flag paths. Current source includes FP8 NN sequences; old
exclusion statements are superseded. Scope facts to the recorded dirty checkout.

## 2026-10-28 — E5M2 source work and user-owned validation

- User direction for this task: delegate independent implementation, but execute no generation, builds, conversion/runtime tests or collection; preserve the three run_mmadl1_parallel scripts. Static source/diff review remains permitted. Repeat these boundaries to each worker.
- Source fact: ordinary A5 E5M2 uses the existing B8/C0=32 movement contract; typed pointers, specialization/probe maps, resource/import registration, ND2NZ dependency, zero L1 fill and pointer preflight must all connect. E5M2 NN opts into the existing ordered_l1_events flag to preserve native A release before B wait without changing E4M3 resources.
- Source fixtures: four variants each declare 13 shapes plus five sequences. K=513 in one 1024-wide caller tile exercises byte-input internal splitting beyond 512 elements at M=N64; the existing K512 sequence alone cannot establish that boundary.
- Completion boundary: generated files intentionally absent; source registration causes configure_file to require generation before build. Use current split generator filenames, installed binding environment, then rebuild both compiler/optimizer and install runtime products. All execution gates remain not-run.
- Evidence/resume: [task and commands](../tasks/2026-10-28-fp8-e5m2.md); per-symbol records under instances/. No numerical or hardware pass claimed.

## 2026-10-28 — Explicit native dependency allowance in selection assertions

- User INT8 run: native17/17 pass, bridge9/17 pass. Saved bridge logs show five sequences fail before execution because assert_expected_template rejects native I32 Fixpipe despite fixture require_ptodsl=False. Three other cases abort on RV_VLD32-byte alignment; do not attribute those to this assertion or inferred MAD synchronization defects.
- Correction: require_ptodsl=False skips strict body checks but historically still rejects fallback. Added separate allow_native_fallback=False argument; only the integer sequence consumer opts in. Allowed fallback returns the exact native symbol; missing/wrong calls still fail. Conflicting require_ptodsl=True plus allow_native_fallback=True raises ValueError. Default target checks stay unchanged.
- No compiler/fallback policy, generated resource, numerical oracle/tolerance or protected-runner changes. Static diff check clean; user owns all execution and the five sequences still need running. See task 2026-10-28-int8-dependency-assertion.md.

## 2026-10-29 — INT8 transpose scope and minimal implementation

- Native A5 movement groups INT8 with FP8 for B8 TA/TB, so new i8/i32 wrappers reuse existing transpose body; no shared movement rewrite, extra shape selection gate, or backend changes required. Existing generic importer/adapter handles symbol suffixes once resources registered.
- User owns template generation, builds and all conversion/runtime tests; keep source-complete versus runtime-validated explicit. This checkout uses `mmadl1_ptodsl.py` directly, not the obsolete combined filename. Generate three resource files before CMake attempts to read them.
- Three variants now expose source fixtures for18 cases each,54 total, with strict target bodies and existing native integer Fixpipe allowance. No fresh native transpose baseline or bridge pass claimed. See task `2026-10-29-int8-transposes.md`.

## 2026-10-29 — ND2NZ naming, probes, scope and staging

- Current [ND2NZ topic](../topics/nd2nz.md) supersedes legacy suffix guidance and records adapter ABI, signedness and runtime limits. Task records already describe source changes/unrun gates; role handoffs must also surface reusable facts.
- User prefers minimal implementation changes; distinguish required compiler/probe work from optional runtime boundary infrastructure. Never imply generator probes provide numerical validation.
- User asked to separate most recent integer batch from prior staged six-type ND2NZ work. Git has no add-operation history. Compared index/worktree with known task scope; five new integer resources and ONLY new generator additions unstaged, earlier body/naming changes retained in index, other latest C++/tests already unstaged. Preserved working-file hashes and index backup. Shared files can hold staged earlier changes and unstaged latest changes; don't restore entire index paths and lose previous selection. Plain git commit respects this split; -a/add-all does not.

## 2026-10-30 — Fixpipe hierarchy roadmap

- [Fixpipe topic](../topics/fixpipe.md) records the agreed CCE-style dispatcher -> layout core -> transfer hierarchy, all future UB/GM/L1 rank families, UB software splitting and eligibility, and current single-instance scope. It supersedes incomplete earlier diagrams. Implement only needed branches, preserve user minimal-diff preference and kind-based probe argument dispatch. Current unsupported controls and tests are explicitly tracked; do not confuse source scaffolding/resource existence with completed instance coverage.

## 2026-11-06 — GM Fixpipe source handoff and runner prefixes

- User owns all generation/build/conversion/runtime execution for this assignment. Delegated generator, integration and tests with disjoint file ownership; source/diff review only.
- GM NZ2ND uses actual destination columns and skips empty views. UB's max(cols,row-stride) must not be copied. GM pointer helper ABI omits UB subblock (11 operands). Sources: native RegBase/Cube/compat/Fixpipe/Fixpipe.cpp GM core and pinned PTODSL mte_l0c_gm.
- Current .bashrc fixpipe() uses build-selected-template-commits through ~/tmp/npuir-selected-cann92 wrappers. Rebuilding build/ does not refresh that executable. Handoff commands explicitly choose build/install compiler/resources through direct runner; preserve shell helpers.
- Generated GM resource intentionally absent; generate before CMake configure/build. See task 2026-11-06-fixpipe-gm.md. No generation or runtime claim.

## 2026-11-06 — Match sibling Fixpipe presentation

User correction: new GM functions should follow UB structure as closely as native semantics permit. Aligned Supports/Missing documentation, core m_size/n_size/dst_D names, transfer call organization and explicit unimplemented NZ2DN dispatch. Preserve GM actual cols, empty guard, no subblock/dual handling and GM instruction controls; do not copy UB-only behavior for visual similarity. Generator worker independently reviewed native differences; diff whitespace only, no generation/build/tests. Implementation remains limited to the documented accepted controls, not all native modes.

## 2026-11-06 — Distinguish PTOAS source from Python environment

User reaffirmed use AscendNPU-IR/third-party/ptoas, not standalone PTOAS_Markham. build-ptoas cache confirms submodule CMAKE_HOME_DIRECTORY but records an interpreter inside PTOAS_Markham/.venv. Explain that path as Python environment only when providing commands; source/bindings/tools must come from the AscendNPU-IR submodule/build. See shared decisions. No configuration mutation performed.

## 2026-11-06 — Active selected build directories (user correction)

Use AscendNPU-IR/build-selected-template-commits for NPU-IR and AscendNPU-IR/build-ptoas-selected for PTOAS, with their install/ prefixes. PTOAS source remains third-party/ptoas. Selected PTOAS cache records ~/.venv/npuir-sim-3.6-bridge-support/bin/python; use its python/ bindings plus submodule ptodsl in PYTHONPATH for generation. Existing fixpipe() uses these builds through ~/tmp/npuir-selected-cann92 compiler/PTOAS wrappers; retain that runtime setup. This supersedes the preceding task-specific build/ and build-ptoas/ command recommendations and their interpreter choice. No build/environment modification performed.

## 2026-11-06 — Pinned public scalar surface

User selected-build generation failed importing scalar from ptodsl. Both selected bindings and submodule expose scalar operations through pto.*; use `from ptodsl import pto` and `pto.max` in Fixpipe. Changing PYTHONPATH order alone cannot fix absent exports. Source fix only, no generation/build/tests. Preserve shell redirection before output filename in handoff commands.

## 2026-11-06 — BF16 GM conversion specialization

FP32->BF16 GM uses HIVM F322BF16=16, not FP32 quant0/15 paths. Preserve common CCE-style GM hierarchy through static conversion specialization so BF16 resource never materializes unsupported FP32 modes. Pinned PTO syntax f32_bf16 takes bf16(1.0) payload; plain native conversion ignores scale. Tests must include non-BF16-representable exact FP32 accumulations and signed halfway values; tiny integer lattice alone can miss conversion behavior. Source reviewed only; all generation/build/tests remain user-owned. Task2026-11-06-fixpipe-bf16-gm.md.

## 2026-11-06 — BF16 UB / I32 minimal extension review

Reuse destination bodies with static conversion selectors: BF16quant16, I32quant0. INT32 target needs actual integer accumulation (INT8 inputs), not FP32 matmul cast afterward. BF16 UB needs a typed consumer that prevents FP32 transfer promotion; bitcast BF16->i16 XOR1->BF16 provides exact observable conversion in shape/sequence cases. Integer dot K minimum and integer output sentinel must be handled explicitly (NaN full_like invalid for int32). Preserve user staging: prior BF16GM work staged, batch additions unstaged. Source-only; no execution gates authorized to agent. Task2026-11-06-fixpipe-bf16ub-i32.md.

## 2026-11-06 — Minimal changes must preserve required coverage

User correction: minimal changes does not authorize omitting integer control cases. Earlier choice to omit numerical I32 ReLU fixtures to avoid adapting control IR was wrong. Implement supported integer plain and normal-ReLU controls for both GM/UB, using typed I8/I32 producers, integer references and legal K32. Keep execution user-owned; source completeness and passing validation remain separate. This supersedes preceding batch notes that treated the missing integer control fixture as an acceptable scope reduction.

## 2026-11-06 — INT8 dot tile size precedent

Do not assert a universal int8 Triton tl.dot reduction minimum32 from assumptions. Current MmadL1 INTEGER_SHAPE_CASES explicitly exercises blockK16 with logical K9 and K67, demonstrating this repo's INT8 dot path accepts that tile. Removed newly-added Fixpipe I32 blockK clamp and changed controls/sequences to K16 for consistency. This is source precedent, not a fresh Fixpipe runtime pass. See task2026-11-06-fixpipe-bf16ub-i32.md; user owns rerun.

## 2026-11-12 — I64 vector instances require explicit ABI scope

Native VecOpI64 wrappers return void through vector_2xvl_s64 sret pointers,
not UB memrefs. Existing bridge represents only eligible native graphs as
paired I32 SSA values and emits add carry logic in C++. Paired-return PTODSL
helpers are a private adapter design, not literal native signatures or a
pattern established by Cube templates. Explain the distinction before claiming
parity. User initially prohibited AVE changes, then explicitly authorized
necessary minimal integration on current branch; that permission is scoped
to this task, not a standing license to refactor the pass. User owns all
generation/build/runtime execution. Latest fetched master moved normalization
to Normalizations.cpp, but current feature branch remains monolithic; target
current branch. See tasks/2026-11-12-i64-arithmetic.md for unrun gates.

## 2026-11-23 — Demand-driven startup

Mandatory full role history and parent overview/planning reading consumed context
before implementation. Role, loaders and skills now use READING.md routes:
short critical contract first, current family hazards, stage references, matching
history sections only. Read wider contracts before shared/architectural changes.
No automatic delegation. User authorization and current-source evidence remain
mandatory; smaller context is not permission to omit semantic review.

## User terminal commands on ptlabb02

The user reports that ripgrep (`rg`) is unavailable in their interactive
terminal. Use `grep`, `find`, or `awk` in commands given to the user.
Codex tool-shell availability does not imply user-terminal availability.
