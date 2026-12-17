#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

cmake --preset linux-release
cmake --build --preset linux-release --parallel
ctest --preset linux-release --output-on-failure

binary="build/linux-release/OpticalFXProbe.ofx.bundle/Contents/Linux-x86-64/OpticalFXProbe.ofx"
test -f "$binary"
file "$binary" | grep -q 'ELF 64-bit'
exports="$(nm -D --defined-only "$binary")"
grep -q ' OfxGetNumberOfPlugins$' <<< "$exports"
grep -q ' OfxGetPlugin$' <<< "$exports"
dependencies="$(ldd "$binary")"
if grep -q 'not found' <<< "$dependencies"; then
    echo "Missing runtime library in the Linux OFX module" >&2
    echo "$dependencies" >&2
    exit 1
fi

package_dir="build/probe-manual-install-linux"
mkdir -p "$package_dir/OpticalFXProbe.ofx.bundle/Contents/Linux-x86-64"
cp "$binary" "$package_dir/OpticalFXProbe.ofx.bundle/Contents/Linux-x86-64/"
cp plugins/ofx/INSTALL-KUBUNTU.md "$package_dir/INSTALL.md"
cp plugins/ofx/host_smoke_test.py "$package_dir/"
(
    cd "$package_dir"
    sha256sum OpticalFXProbe.ofx.bundle/Contents/Linux-x86-64/OpticalFXProbe.ofx > SHA256.txt
    tar -czf ../OpticalFXProbe-manual-install-kubuntu.tar.gz \
        OpticalFXProbe.ofx.bundle INSTALL.md host_smoke_test.py SHA256.txt
)
sha256sum build/OpticalFXProbe-manual-install-kubuntu.tar.gz
