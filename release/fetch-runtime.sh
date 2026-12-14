#!/usr/bin/env bash
# Fetch two optional CUDA 12.8 archives from NVIDIA into an extracted binary kit.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -x bin/llama-server ]] || { echo "Run inside the extracted Linux binary package." >&2; exit 1; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fetch() {
    local package=$1 version=$2 sha=$3
    local name="$package-linux-x86_64-$version-archive.tar.xz"
    local src="https://developer.download.nvidia.com/compute/cuda/redist/$package/linux-x86_64/$name"
    local archive="$tmp/$name"
    if [[ -n ${CUDA_ARCHIVE_CACHE:-} ]]; then
        archive="$CUDA_ARCHIVE_CACHE/$package.tar.xz"
    else
        curl -fL --retry 3 "$src" -o "$archive"
    fi
    printf '%s  %s\n' "$sha" "$archive" | sha256sum -c -
    tar -xJf "$archive" -C "$tmp" --strip-components=1 --wildcards '*/lib/*.so.12.*' '*/LICENSE'
    cp "$tmp/LICENSE" "licenses/NVIDIA-$package"
}
fetch cuda_cudart 12.8.90 8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68
fetch libcublas 12.8.4.1 21718957c2cf000bacd69d36c95708a2319199e39e056f8b4f0f68e3b9f323bb
for lib in libcudart libcublas libcublasLt; do
    install -m 755 "$tmp/lib/$lib.so.12."* "bin/$lib.so.12"
done
echo 'Installed CUDA user libraries in bin/. The host must provide the NVIDIA driver.'
