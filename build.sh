#!/usr/bin/env bash
# Fetches llama.cpp at the pinned commit, applies k31-engine.patch, builds llama-server and llama-gguf-split with CUDA.
# Usage: ./build.sh                       (cards with compute capability 12.0, e.g. RTX PRO 6000 Blackwell)
#        CUDA_ARCHS="86;120" ./build.sh   (add your card's architecture, e.g. 86 for an A40)
#        CUDA_ARCHS="70" ./build.sh       (V100: needs a CUDA 12 toolkit, 12.8 or 12.9; CUDA 13 dropped sm_70)
set -euo pipefail
COMMIT=7fce5439fe451cd48340b112ec37d2befe02c776
ARCHS="${CUDA_ARCHS:-120}"
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
# Architectures below 7.5 (V100 = 70): CUDA 13 can no longer compile for them, so stop early with a clear message
# instead of failing deep in the build, and silence nvcc's per-file deprecation warning that CUDA 12 prints for them.
extra=()
old_arch=0
for a in ${ARCHS//;/ }; do
  a="${a%%-*}"
  if [[ "$a" =~ ^[0-9]+$ ]] && [ "$a" -lt 75 ]; then old_arch=1; fi
done
if [ "$old_arch" = 1 ]; then
  nvcc_bin="${CUDACXX:-$(command -v nvcc || true)}"
  if [ -z "$nvcc_bin" ] && [ -x /usr/local/cuda/bin/nvcc ]; then nvcc_bin=/usr/local/cuda/bin/nvcc; fi
  if [ -n "$nvcc_bin" ]; then
    cuda_major="$("$nvcc_bin" --version | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p')"
    if [ -n "$cuda_major" ] && [ "$cuda_major" -ge 13 ]; then
      echo "build.sh: CUDA_ARCHS=$ARCHS includes an architecture below 7.5 (70 = V100), which CUDA $cuda_major cannot build." >&2
      echo "build.sh: use a CUDA 12 toolkit (12.8 or 12.9), e.g. CUDACXX=/usr/local/cuda-12.9/bin/nvcc CUDA_ARCHS=70 ./build.sh" >&2
      exit 1
    fi
  fi
  extra+=(-DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets)
fi
if [ ! -d llama.cpp ]; then
  git init -q llama.cpp
  git -C llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$COMMIT"
  git -C llama.cpp checkout -q FETCH_HEAD
  git -C llama.cpp apply --whitespace=nowarn "$here/k31-engine.patch"
fi
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_F5T_CUDA=ON -DGGML_F5VB_STREAM=ON -DGGML_NATIVE=OFF \
  "-DCMAKE_CUDA_ARCHITECTURES=$ARCHS" ${extra[@]+"${extra[@]}"}
cmake --build llama.cpp/build --target llama-server llama-gguf-split -j
echo "built: $here/llama.cpp/build/bin/llama-server"
