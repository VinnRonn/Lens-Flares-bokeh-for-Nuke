---
name: opticalfx-calibration
description: Fit or validate OpticalFX lens profiles from paired control layers, known source positions or synthetic calibration scenes. Use for ghost or bokeh profile matching and fit-quality assessment.
---

# Calibrate OpticalFX profiles

Read AGENTS.md and the relevant RND-012 section of the prototype README. Ghost fitting is in `profile_matching.py`; fixed-radius bokeh fitting is in `bokeh_matching.py`.

## Define what the data can constrain

Match the reference to the renderer's output. Ghost calibration uses isolated additive reflection layers with known source position, linear RGB and optical center. Bokeh calibration pairs the sharp RGB input with its extracted and blurred highlight layer.

Keep calibration resolution and linear color space consistent. The profile stores pixel radii at that resolution. Establish which parameters are fitted and which remain fixed, including thresholds, aperture geometry, distortion and exposure.

Use field positions that constrain the model. A centered point alone gives no information about cat-eye. Coincident or invisible ghosts can make their separate parameters ambiguous. Check signal, design rank or measured parameter sensitivity as applicable.

## Fit and assess

Reuse the existing renderer for predictions. Fit within documented bounds. Report bounds, search budget, final step or grid spacing, and residual error. Search completion and low residual describe different aspects of the result.

For ghosts, tint and intensity enter as a product. Preserve the existing convention of mean tint equal to 1 when storing fitted coefficients. For bokeh, solve the shared gain independently of the shape search.

Retain an independent source position or input scene for validation. A synthetic recovery experiment can establish implementation behavior using known truth, noise and perturbed initial parameters. Identify synthetic profiles accordingly.

For a real reference, describe preprocessing and observed model mismatch. Report the parameters supported by that data.

## Preserve and verify the profile

Use the existing model-specific versioned JSON save/load functions. Test reloading and rendering through the normal API. Ghost profiles expose `ghosts`; bokeh profiles expose `render_settings()`.

Compare CPU and GPU rendering of the loaded profile when applicable. Record the calibration inputs, fixed settings, fit metrics and independent validation error in the experiment report. Use opticalfx-validation for numerical checks and visual inspection.

Keep calibration procedures here and public API details in the prototype README.
