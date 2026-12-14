#!/usr/bin/env bash
# Make a relocatable runtime from the CUDA build. Do not copy driver stubs.
set -euo pipefail
if [[ $# != 3 ]]; then echo "usage: $0 BUILD_BIN CUDA_REDIST OUTPUT_DIRECTORY" >&2; exit 2; fi
bin=$(cd "$1" && pwd)
cuda=$(cd "$2" && pwd)
mkdir "$3"
dest=$(cd "$3" && pwd)
cd "$(dirname "$0")/.."
mkdir "$dest"/{bin,licenses,release}
cp run.sh field_test.py trial.py paired.py compare.py VALIDATE.md k31-engine.patch TESTING.md planner.html "$dest/"
cp release/parts.txt release/fetch-runtime.sh "$dest/release/"
cp release/Dockerfile release/QUICKSTART.md "$dest/"
cp release/dockerignore "$dest/.dockerignore"
cp LICENSE "$dest/licenses/Fairforth-MIT"
cp llama.cpp/LICENSE "$dest/licenses/llama.cpp-MIT"
cp "$cuda/LICENSE" "$dest/licenses/NVIDIA-CUDA"
cp -a "$bin"/lib*.so* "$bin/llama-server" "$bin/llama-bench" "$bin/llama-gguf-split" "$dest/bin/"
for lib in libcudart.so.12 libcublas.so.12 libcublasLt.so.12; do
    cp -L "$cuda/lib/$lib" "$dest/bin/$lib"
done
chmod -R a+rX "$dest"
cd "$dest"
export LD_LIBRARY_PATH=$dest/bin
for tool in bin/llama-{server,bench,gguf-split}; do
    missing=$(ldd "$tool" | grep 'not found' | grep -v 'libcuda.so.1 ' || :)
    if [[ -n $missing ]]; then echo "$missing" >&2; exit 1; fi
done
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
