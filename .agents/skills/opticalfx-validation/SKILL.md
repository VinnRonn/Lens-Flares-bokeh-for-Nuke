---
name: opticalfx-validation
description: Verify OpticalFX numerical behavior, NumPy/OpenCL parity, GPU transfers, benchmarks and optical reference renders. Use when changing optical calculations or kernels, measuring performance, or checking an R&D result.
---

# Verify OpticalFX

Use paths relative to the repository root. For runtime setup or test-discovery issues, read [environment.md](references/environment.md). The prototype is `rnd/RND-001-highlight-extraction/`.

## Numerical and GPU checks

Run tests through the repository's `.venv/Scripts/python.exe`. Select tests for the changed behavior, then run the suite when shared code or kernels changed. Check exit status and the reported skip count.

For kernel changes, compare with the NumPy reference on a supported GPU. Use tolerances justified by the operation and measured error. Coordinate rounding can amplify RGB error at sharp edges during resampling.

Choose edge cases relevant to the operation, such as zero radius, fractional coordinates, thin or non-contiguous images, signed HDR, frame clipping, invalid maps, near/far depth or off-screen sources. Check properties beyond parity, such as energy, orientation, occlusion or map direction.

When modifying a GPU chain, inspect upload/download counts and dispatch order. Existing tests patch `renderer.check` to verify these without reading intermediate images.

For cross-module regression, run `validate_parity.py` from the prototype directory. It records per-case tolerances, repeated-output determinism, exact transfer sizes, temporal frame differences and source hashes. A missing OpenCL backend returns exit code 2. Use the timing benchmarks for performance measurements. Interpret temporal changes against the CPU reference and the stated input motion.

## Performance measurements

Select an existing benchmark from the prototype README. For a new operation, reuse `benchmark.measure`, which warms up before taking the median of timed calls. Match the benchmark's documented scope and scene.

Run measurements sequentially so concurrent rendering or tests do not compete for the GPU. Report device, driver, command, repetitions, input size, optical settings, scene and error against the reference. Distinguish frame-processing time from a round trip that includes allocation and transfers.

Save stdout as JSON only after a successful process exit and JSON parsing. Use UTF-8 without a BOM on Windows. The example in the environment reference avoids replacing a report after a failed run.

Base speed claims on the measured scene. Sparse CPU rendering can outperform a full GPU pass when reading the entire output to the host. Record that result when observed.

## Reference images and delivery

Generate comparison renders from the optical implementation. Keep the synthetic input and parameters reproducible in the benchmark or a documented test scene.

Use a shared exposure and display mapping where panels are compared. Describe tone compression, gamma, crops, magnification and any amplified difference in the README. Preserve linear HDR during the calculations.

Open the final image and inspect it. Check the numerical properties used to interpret the visual comparison. Confirm that report values and README claims agree, then run `git diff --check`.

Report verified test counts, GPU skips, relevant measurements, assumptions and unresolved scope. For instruction-only changes, validate the instructions and their referenced paths.
