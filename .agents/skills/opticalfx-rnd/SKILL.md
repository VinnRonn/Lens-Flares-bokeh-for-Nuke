---
name: opticalfx-rnd
description: Resume or implement an OpticalFX optical R&D stage by reconciling specifications, working-tree code and recorded experiments. Use for project continuation requests such as next and for optical model development.
---

# Continue OpticalFX R&D

Resolve paths from the OpticalFX repository root. Read its AGENTS.md and the relevant sections of `rnd/RND-001-highlight-extraction/README.md`.

## Establish the current stage

Inspect `git status --short`, recent commits and the actual implementation. Work from both committed and uncommitted changes. This project may contain several completed experiments in the working tree.

For a continuation request, identify the latest deliverable and its remaining scope from the conversation, APIs, tests and reports. Consult the corresponding section of `docs/OpticalFX_Optical_RnD_Specification_v1.1.pdf` when selecting the next experiment. Announce the bounded experiment before editing. A partial prototype can have further work within its R&D ID.

Compare implementation with documented results. Passing parity tests establishes agreement between backends. Evaluate the optical model separately with analytical properties or an independent approximation when appropriate.

## Implement the experiment

Reuse the NumPy reference, validation and kernel-dispatch helpers in the prototype. Define coordinate origins, radius versus diameter, units, sign, color space and energy behavior for the new API. For resampling, define map direction, interpolation, invalid coordinates and border behavior.

Implement a CPU reference and the relevant GPU path when the experiment changes image processing. Keep intermediate images in VRAM. Existing transfer-count tests show how to verify uploads, downloads and dispatch order.

Keep assumptions explicit. Describe artistic controls, synthetic response curves and measured lens data according to their actual inputs. For fitting, distinguish convergence, residual error and parameter identifiability. Preserve signed HDR through the supported input range.

For profile-fitting experiments, read the opticalfx-calibration skill linked from AGENTS.md.

For tiled rendering or cache-lifetime changes, read the opticalfx-gpu-tiling skill linked from AGENTS.md.

Use small analytical or synthetic cases for the new behavior. Select numerical and visual verification with the project validation skill linked from AGENTS.md.

## Record the result

Update the relevant prototype README section with the API, conventions, assumptions, command and observed results. Save requested or experiment-relevant reference images and JSON measurements beside the prototype. Existing `benchmark_*.py` scripts demonstrate reproducible scenes and optional `--reference` output.

Treat the specification's completion criteria as evidence to check. Report the scope actually implemented and any remaining part of that stage. Include tests and GPU skips. Keep the final status clear about whether changes are in the working tree or committed.
