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

## Tests

```powershell
powershell -File tools\build.ps1
```

builds the core, the OFX probe and runs every registered CTest case, including
`core_types` and `core_host_independence`.
