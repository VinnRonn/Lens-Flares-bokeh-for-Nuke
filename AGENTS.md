# OpticalFX repository guidelines

OpticalFX is a standalone optical-effects prototype for NukeX. Read the root README for the ACES workflow and the prototype README for APIs and current R&D results. Specifications live in `docs/`. Implementation, kernels, tests and benchmark reports live in `rnd/RND-001-highlight-extraction/`.

## Development

- Use Python 3.14 and NumPy 2.3.5 through `.venv/Scripts/python.exe`.
- Match four-space indentation, `snake_case`, `PascalCase` and `UPPER_CASE`.
- Keep optical calculations in scene-linear ACEScg by default. Preserve signed HDR and the signed near/far CoC convention.
- Keep intermediate image buffers on the GPU when extending an OpenCL pipeline.
- Use `unittest` beside the implementation, with `test_<feature>.py` and `test_<expected_behavior>`. Kernel changes require NumPy/OpenCL comparisons and relevant edge cases. Report GPU skips and verify backend changes on a supported machine.

## Project skills

Keep AGENTS.md concise. As reusable project workflows emerge, create or update skills in `.agents/skills/` and link them here. Keep general repository rules in this file and workflow details in the relevant skill.

- For resuming or implementing an optical R&D stage, use [opticalfx-rnd](.agents/skills/opticalfx-rnd/SKILL.md).
- For tests, OpenCL parity, performance measurements or reference renders, use [opticalfx-validation](.agents/skills/opticalfx-validation/SKILL.md). Its environment reference contains setup commands.
- For fitting lens profiles and assessing calibration quality, use [opticalfx-calibration](.agents/skills/opticalfx-calibration/SKILL.md).
- For tiled rendering, ROI, GPU cache ownership or cancellation, use [opticalfx-gpu-tiling](.agents/skills/opticalfx-gpu-tiling/SKILL.md).

## Commits and PRs

Use short imperative subjects, such as `Composite GPU bokeh with depth occlusion`. Summarize behavior and test results, link the relevant issue or R&D section, and include comparison renders or benchmarks for visual or performance changes. State the GPU and benchmark command when sharing timings.
