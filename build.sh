#!/usr/bin/env bash
# Fetches llama.cpp at the pinned commit, applies k31-engine.patch, builds llama-server and llama-gguf-split with CUDA.
# Usage: ./build.sh                       (cards with compute capability 12.0, e.g. RTX PRO 6000 Blackwell)
#        CUDA_ARCHS="86;120" ./build.sh   (add your card's architecture, e.g. 86 for an A40)
set -euo pipefail
COMMIT=7fce5439fe451cd48340b112ec37d2befe02c776
ARCHS="${CUDA_ARCHS:-120}"
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
if [ ! -d llama.cpp ]; then
  git init -q llama.cpp
  git -C llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$COMMIT"
  git -C llama.cpp checkout -q FETCH_HEAD
  git -C llama.cpp apply --whitespace=nowarn "$here/k31-engine.patch"
fi
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_F5T_CUDA=ON -DGGML_F5VB_STREAM=ON -DGGML_NATIVE=OFF \
  "-DCMAKE_CUDA_ARCHITECTURES=$ARCHS"
cmake --build llama.cpp/build --target llama-server llama-gguf-split -j
echo "built: $here/llama.cpp/build/bin/llama-server"
