#!/bin/sh
# Installs this machine's tenskit package with the distribution's own tool, then checks it: its files, its version, its
# short names, and what it says of a very small model. Run as root in a distribution's container, from the repository root:
#
#   packaging/smoke-test.sh <folder with the packages>
#
# POSIX sh, as some distributions' images have no bash.
set -eu

dist=$1
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)

fail() {
    echo "FAILED: $*" >&2
    exit 1
}

case $(uname -m) in
    x86_64) deb_arch=amd64 rpm_arch=x86_64 ;;
    aarch64) deb_arch=arm64 rpm_arch=aarch64 ;;
    *) fail "unknown machine $(uname -m)" ;;
esac

# The paths start with ./ so that apt and dnf install the file instead of searching their repositories. Installing
# also installs the declared dependencies, which checks that each distribution has them under those names.
if command -v apt-get > /dev/null 2>&1; then
    pkg=./$dist/tenskit_${version}-1_${deb_arch}.deb
    [ -f "$pkg" ] || fail "$pkg is missing"
    [ "$(dpkg-deb -f "$pkg" Architecture)" = "$deb_arch" ] || fail "wrong architecture in $pkg"
    listing=$(dpkg -c "$pkg")
    own="usr/share/doc/tenskit/copyright usr/share/doc/tenskit/THIRD-PARTY-LICENSES.txt"
    own="$own usr/share/zsh/vendor-completions/_tenskit"
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y "$pkg"
else
    pkg=./$dist/tenskit-${version}-1.${rpm_arch}.rpm
    [ -f "$pkg" ] || fail "$pkg is missing"
    [ "$(rpm -qp --qf '%{ARCH}' "$pkg" 2> /dev/null)" = "$rpm_arch" ] || fail "wrong architecture in $pkg"
    listing=$(rpm -qlp "$pkg" 2> /dev/null)
    own="usr/share/licenses/tenskit/LICENSE-MIT usr/share/licenses/tenskit/LICENSE-APACHE"
    own="$own usr/share/licenses/tenskit/THIRD-PARTY-LICENSES.txt usr/share/zsh/site-functions/_tenskit"
    if command -v dnf > /dev/null 2>&1; then
        dnf install -y "$pkg"
    elif command -v zypper > /dev/null 2>&1; then
        # zypper exits 106 when it installed the package but skipped a repository it could not refresh (a mirror
        # caught mid-sync); the package's install is what is checked.
        status=0
        zypper --non-interactive install --allow-unsigned-rpm "$pkg" || status=$?
        case $status in
            0) ;;
            106) rpm -q tenskit > /dev/null || fail "zypper skipped a repository and tenskit is not installed" ;;
            *) fail "zypper exited $status" ;;
        esac
    else
        fail "no apt-get, dnf or zypper here"
    fi
fi

# The package's own list of files, not the disk: some images are set up to leave documentation out when installing.
for page in man/*.[157]; do
    own="$own usr/share/man/man${page##*.}/${page#man/}.gz"
done
for file in usr/bin/tenskit usr/share/doc/tenskit/README.md usr/share/doc/tenskit/NOTICE.md \
    usr/share/bash-completion/completions/tenskit usr/share/fish/vendor_completions.d/tenskit.fish $own; do
    case $listing in
        *"$file"*) ;;
        *) fail "$pkg does not hold $file" ;;
    esac
done

expected="tenskit $version"
actual=$(tenskit --version)
[ "$actual" = "$expected" ] || fail "tenskit --version said '$actual', expected '$expected'"

# Real work, not only a version: a safetensors file with one tensor, 1.0 and -2.0, whole and then cut short.
header='{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}  '
[ ${#header} = 56 ] || fail "the header is ${#header} bytes long, not 56"
{ printf '\070\0\0\0\0\0\0\0%s' "$header"; printf '\0\0\200\077\0\0\0\300'; } > /tmp/small.safetensors
[ "$(tensls /tmp/small.safetensors --columns name,type)" = "$(printf 'w\tF32')" ] || fail "tensls did not list the tensor"
[ "$(tenskit cat /tmp/small.safetensors w)" = "$(printf '1.0\t-2.0')" ] || fail "tenskit cat did not print the values"
tensinfo /tmp/small.safetensors > /dev/null || fail "tensinfo failed"
tensdiff /tmp/small.safetensors /tmp/small.safetensors > /dev/null || fail "tensdiff found a difference"
tenscheck /tmp/small.safetensors || fail "tenscheck found a fault in a sound file"
head -c 70 /tmp/small.safetensors > /tmp/cut.safetensors
status=0
tenscheck /tmp/cut.safetensors || status=$?
[ "$status" = 1 ] || fail "tenscheck exited $status for a file that was cut short, not 1"

echo "OK: $pkg"
