# Core

Host-independent C++17 optical calculations. The core accepts scene-linear ACEScg
and preserves signed HDR, signed near/far CoC and PSF energy normalization. It must
not depend on OpenFX or Nuke headers; the adapter in `plugins/ofx/` owns that
translation.

## Layout

```
core/
  CMakeLists.txt        target opticalfx_core (static library)
  common/               primitives shared by every module
  color/                ACEScg, luminance, highlight extraction   (P3-2)
  bokeh/                aperture geometry, PSF, cat-eye, depth bokeh (P3-3 .. P3-6)
  camera/               camera model and thin-lens defocus        (P3-5)
  flare/                ghosts and diffraction                     (P3-7)
  lens/                 distortion, chromatic aberration, profiles (P3-8, P3-9)
  tests/                GoogleTest unit tests and the isolation guard
```

## Conventions

- Headers are included from the `core/` root, for example `#include "common/types.h"`.
- `RectI` uses exclusive upper bounds, matching the OFX convention.
- `ImageView` addresses a 32-bit float RGBA buffer and honours the row stride.
- Nothing in `core/` may include a host SDK header. The check runs as the CTest
  case `core_host_independence` and fails the build on a violation.

## P3-2: HDR highlights

`color/highlights.h` exposes `ExtractHighlight(Vec3, low, high, gain, space)`.
It computes AP1 luminance by default; `LinearRgbSpace::Rec709` selects the
legacy linear Rec.709 weights. The mask is `smoothstep(low, high, Y)` with
only its normalized argument clamped to `[0, 1]`. Output is RGB times mask
times gain. The function throws `std::invalid_argument` for non-finite RGB,
thresholds, gain, non-increasing thresholds, or negative gain; it throws
`std::overflow_error` if luminance or output exceeds float32. RGB is otherwise
unclamped, including negative channels and values above 1.

The checked-in `tests/highlight_reference.h` is regenerated with
`.venv/Scripts/python.exe core/tests/generate_highlight_reference.py`; the
script imports RND-001 `highlights.extract_cpu` rather than duplicating its
math. Parity uses an absolute tolerance of `4 * float32 epsilon *
max(1, abs(reference))`. This permits up to four float32 rounding steps in
the weighted sum and smoothstep across MSVC and NumPy, while bounding error
relative to HDR magnitude and to one unit for zero/near-zero results.

## P3-3: Aperture geometry and field PSF

`bokeh/psf.h` exposes `RasterizePsf`, `BuildFieldPsfBank`, and
`SampleFieldPsf`. The rasterizer accepts radius 0–16 px, a circle (0 blades)
or 3–16 polygon blades, rotation in degrees, and roundness 0–1. It samples
each pixel at 8×8 subpixel positions, then divides coverage by its total.
An empty footprint becomes a unit impulse at the centre, matching RND-002/003.
Invalid aperture, pupil, grid, or sample coordinates throw
`std::invalid_argument`.

The field bank places PSFs on a uniform grid in normalized coordinates
`[-1, 1]`; `SampleFieldPsf` bilinearly interpolates them for positions in
`[0, 1]`. Pupil displacement is supplied by the caller. The cat-eye mapping
and image convolution belong to later roadmap tasks.

`tests/psf_reference.h` is regenerated with
`.venv/Scripts/python.exe core/tests/generate_psf_reference.py`. The generator
imports the frozen `aperture.py` and records NumPy float32 PSFs, including
field samples. Per-weight absolute tolerance is `1e-7`: the 8×8 occupancy is
integer and exact, so only float32 normalization and interpolation rounding
remain. Energy must sum to 1 within `1e-6` over up to 1089 weights.

## Tests

```powershell
powershell -File tools\build.ps1
```

builds the core, the OFX probe and runs every registered CTest case, including
`core_types` (including highlight parity and input validation) and
`core_host_independence`.
