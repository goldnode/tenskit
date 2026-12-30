#!/usr/bin/env bash
# Makes the Linux packages, a .deb and an .rpm, from a finished tenskit binary, into a folder.
#
#   packaging/package.sh <amd64|arm64> <binary> <folder>
#
# Run from the repository root, with make and nfpm on PATH. The release workflow gives it the binary of the release archive,
# so that the packages and the archive hold the same build. The version is Cargo.toml's.
set -euo pipefail

arch=${1:?usage: packaging/package.sh <amd64|arm64> <binary> <folder>}
binary=${2:?usage: packaging/package.sh <amd64|arm64> <binary> <folder>}
out=${3:?usage: packaging/package.sh <amd64|arm64> <binary> <folder>}

case $arch in
    amd64) machine="X86-64" ;;
    arm64) machine="AArch64" ;;
    *) echo "package.sh: unknown architecture $arch" >&2; exit 1 ;;
esac
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
[ -n "$version" ] || { echo "package.sh: no version in Cargo.toml" >&2; exit 1; }

# The packages promise one binary for every distribution: it must be for this machine and need only the libraries
# that every glibc system has (the dependencies nfpm.yaml declares).
readelf -h "$binary" | grep -q "Machine: *.*$machine" || { echo "package.sh: $binary is not for $arch" >&2; exit 1; }
needed=$(readelf -d "$binary" | sed -n 's/.*Shared library: \[\(.*\)\]/\1/p')
for lib in $needed; do
    case $lib in
        libc.so.6 | libm.so.6 | libdl.so.2 | librt.so.1 | libpthread.so.0 | libgcc_s.so.1 | ld-linux-*.so.*) ;;
        *) echo "package.sh: $binary needs $lib, which the packages do not declare" >&2; exit 1 ;;
    esac
done

# What `make install` installs, with the manual pages compressed as distributions have them (-n: no time in the file).
mkdir -p "$out"
make -s install PREFIX=target/package BUILT="$binary"
gzip -9nf target/package/share/man/man*/*.[157]
export ARCH=$arch VERSION=$version
nfpm package --config packaging/nfpm.yaml --packager deb --target "$out/"
nfpm package --config packaging/nfpm.yaml --packager rpm --target "$out/"
