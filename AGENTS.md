# OpticalFX repository guidelines

OpticalFX is a standalone optical-effects prototype and C++/OpenFX engine for Foundry NukeX. Read `docs/ROADMAP_STATUS.md` for current progress and the active prototype README for APIs and benchmark results. Specifications live in `docs/`. Prototypes live in `rnd/RND-<id>-<slug>/`.

## Repository map

Read only what the task needs.

| Path | Contents | Read it when |
|---|---|---|
| `docs/ROADMAP_STATUS.md` | Phase status and the single active task | Always, first |
| `docs/OpticalFX_Technical_Design_Specification_v1.1.pdf` | Technical design | Porting to `core/`, OFX parameter mapping |
| `docs/OpticalFX_Optical_RnD_Specification_v1.1.pdf` | Optical model specification | Choosing or reviewing an optical model |
| `docs/OPEN_QUESTIONS.md` | Decisions already taken for the C++ phase | Before touching `core/`, `render/`, `plugins/` |
| `docs/DEVELOPMENT_PLAN.md` | Session order, risks, session rules and metrics; task status lives in `docs/ROADMAP_STATUS.md` | Planning the next session |
| `rnd/RND-001-highlight-extraction/README.md` | Prototype API and benchmark results; section index at the top | Working in the prototype — read the section you need, not the whole file |
| `rnd/RND-001-highlight-extraction/*.cl` | OpenCL kernels | Changing GPU behaviour |
| `plugins/ofx/probe.cpp` | Phase 2 OFX probe: OpenCL detection, CPU-GPU transfer cost, camera parameter channel | Phase 2 acceptance in NukeX |
| `core/` | Production C++ core, static library `opticalfx_core`; shared primitives in `core/common/` | Porting the optics from Python to C++ |
| `core/tests/` | GoogleTest suite of the core and the `core_host_independence` guard | Checking the core |
| `CMakePresets.json` | Reproducible build configurations | Building the plugin |
| `tools/build.ps1` | Portable configure, build and export check; finds MSVC through vswhere | Building the plugin from Codex or a terminal |
| `tools/Test-Prototype.ps1` | Runs the prototype unit tests with the pinned interpreter | Checking numerical behaviour |
| `third_party/openfx/include` | Vendored OpenFX 1.5.1 headers | Only when a host API is unclear |

## Development

- Use Python 3.14 and NumPy 2.3.5 through `.venv/Scripts/python.exe`.
- Match four-space indentation, `snake_case`, `PascalCase` and `UPPER_CASE`.
- Keep optical calculations in scene-linear ACEScg by default; keep display/tonemap transforms separate.
- Preserve signed HDR values (`> 1.0` and negative values); never apply `clamp(0, 1)` inside the optical core.
- Preserve the signed near/far CoC convention and energy normalization across PSF and compositing.
- Keep physical models separate from artistic heuristics (e.g., never treat `Luminance Only` depth as true depth, `Z-depth` as a visibility pass, or simple ellipse scaling as physical cat-eye bokeh).
- Keep intermediate image buffers on the GPU when extending an OpenCL pipeline, and keep `core/` independent of Nuke APIs.
- Use `unittest` beside the implementation, with `test_<feature>.py` and `test_<expected_behavior>`. Kernel changes require NumPy/OpenCL comparisons and relevant edge cases. Report GPU skips and verify backend changes on a supported machine.

## Workflow & Token Economy

- Before starting work, read `docs/ROADMAP_STATUS.md` and execute only one R&D stage or task per session.
- At the start of every task, follow the startup and verification checklist in `docs/DEVELOPMENT_PLAN.md`. Scope work to one reviewable slice of the active roadmap item; keep that item open until all its acceptance criteria pass.
- Inspect `git status --short` before edits and preserve existing work. Search paths and symbols with `rg` before opening files; limit output to relevant sections and errors. Keep progress notes in the roadmap so a new chat can resume without replaying prior logs.
- One task per Codex chat: start a new chat for the next roadmap item. State is carried by the documents in `docs/` and by git, not by the conversation — a long chat dilutes the context window and hides the files the task actually needs. If a task cannot be committed, do not start a different task in the next chat: commit the work in progress or record the state in `docs/ROADMAP_STATUS.md` first.
- After tests pass, mark the completed item `[x]` in `docs/ROADMAP_STATUS.md` and update the prototype README.
- Read the section index of `rnd/RND-001-highlight-extraction/README.md` and open only the sections the task touches. The file is long; reading it whole is the most common source of waste.
- Never read `third_party/` except `third_party/openfx/include`. The SDK is vendored as headers only.
- Run the focused test first, then the required C++/GPU checks for affected shared code or kernels. Reuse `benchmark.measure`, the existing transfer-count test patterns and `validate_parity.py` instead of writing new harnesses. Never skip real-GPU parity or transfer checks solely to save tokens.
- Do not re-run the benchmark set to confirm unchanged behaviour; quote the committed `benchmark-*-rtx3050.json` report instead.
- Build and test through the repository scripts so that the agent and the IDE share one entry point: `powershell -File tools\build.ps1` for the OFX probe and `powershell -File tools\Test-Prototype.ps1` for the prototype tests. Both locate Visual Studio and the pinned interpreter themselves and need no PATH changes. The agent build goes to `build/ninja-release`, CMake Tools uses `build/vs`, so the two never share a CMake cache.

## Project skills

Keep AGENTS.md concise. As reusable project workflows emerge, create or update skills in `.agents/skills/` and link them here. Keep general repository rules in this file and workflow details in the relevant skill.

- For resuming or implementing an optical R&D stage, use [opticalfx-rnd](.agents/skills/opticalfx-rnd/SKILL.md).
- For tests, OpenCL parity, performance measurements or reference renders, use [opticalfx-validation](.agents/skills/opticalfx-validation/SKILL.md). Its environment reference contains setup commands.
- For fitting lens profiles and assessing calibration quality, use [opticalfx-calibration](.agents/skills/opticalfx-calibration/SKILL.md).
- For tiled rendering, ROI, GPU cache ownership or cancellation, use [opticalfx-gpu-tiling](.agents/skills/opticalfx-gpu-tiling/SKILL.md).
- For porting R&D prototypes to C++ core, building OpenFX bundles, or NukeX 17.1v2 host integration, use [opticalfx-ofx-cpp](.agents/skills/opticalfx-ofx-cpp/SKILL.md).

## Commits and PRs

User shorthand: `ct` means commit the current changes; `ph` means push the current branch.

Use short imperative subjects, such as `Composite GPU bokeh with depth occlusion`. Summarize behavior and test results, link the relevant issue or R&D section, and include comparison renders or benchmarks for visual or performance changes. State the GPU and benchmark command when sharing timings.
