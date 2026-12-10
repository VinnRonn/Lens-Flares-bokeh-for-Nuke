# OpenFX SDK

- Upstream: https://github.com/AcademySoftwareFoundation/openfx
- Release tag: `OFX_Release_1.5.1`
- Commit: `ab779510b2655b4d11a7e01e5c521f9aa8c88976`
- License: BSD 3-Clause; see `LICENSE.md`.

Only the headers in `include/` are vendored, because that is all the probe build
needs: `CMakeLists.txt` points `opticalfx_openfx_sdk` at this directory. The
upstream source release was reduced to the headers to keep the repository small
and to keep agent and IDE indexing free of unrelated files. The upstream `.git`
directory was removed so the files can be tracked by the OpticalFX repository.
NukeX host compatibility remains to be verified in the Probe.
