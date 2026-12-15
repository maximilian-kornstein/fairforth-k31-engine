#!/usr/bin/env bash
# Fetches llama.cpp at the pinned commit, applies k31-engine.patch, builds llama-server, llama-bench, llama-perplexity and llama-gguf-split with CUDA.
# Usage: ./build.sh                       (cards with compute capability 12.0, e.g. RTX PRO 6000 Blackwell)
#        CUDA_ARCHS="86;120" ./build.sh   (add your card's architecture, e.g. 86 for an A40)
#        CUDA_ARCHS="70" ./build.sh       (V100: needs a CUDA 12 toolkit, 12.4 to 12.9; CUDA 13 dropped sm_70)
# CUDA 12.4 or newer; the default 120 (Blackwell) needs 12.8+, so with CUDA 12.4 - 12.7 set CUDA_ARCHS to your card.
set -euo pipefail
COMMIT=7fce5439fe451cd48340b112ec37d2befe02c776
ARCHS="${CUDA_ARCHS:-120}"
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
# Toolkit checks, before the long build instead of deep inside it:
#   - Blackwell (100 / 103 / 120 / 121, the default 120 included) needs CUDA 12.8 or newer;
#   - architectures below 7.5 (70 = V100) need CUDA 12 (CUDA 13 dropped them); nvcc's per-file deprecation warning for
#     them is silenced;
#   - CUDA 12.4 is the oldest toolkit this build is checked with: older ones get a warning.
nvcc_bin="${CUDACXX:-$(command -v nvcc || true)}"
if [ -z "$nvcc_bin" ] && [ -x /usr/local/cuda/bin/nvcc ]; then nvcc_bin=/usr/local/cuda/bin/nvcc; fi
cuda_ver=""
if [ -n "$nvcc_bin" ]; then cuda_ver="$("$nvcc_bin" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')"; fi
extra=()
old_arch=0
new_arch=0
for a in ${ARCHS//;/ }; do
  a="${a%%-*}"      # 120a-real -> 120a
  a="${a%[af]}"     # 120a -> 120
  if [[ "$a" =~ ^[0-9]+$ ]]; then
    if [ "$a" -lt 75 ]; then old_arch=1; fi
    if [ "$a" -ge 100 ]; then new_arch=1; fi
  fi
done
if [ -n "$cuda_ver" ]; then
  cuda_num=$(( ${cuda_ver%%.*} * 100 + ${cuda_ver#*.} ))   # 12.4 -> 1204
  if [ "$new_arch" = 1 ] && [ "$cuda_num" -lt 1208 ]; then
    echo "build.sh: CUDA_ARCHS=$ARCHS includes a Blackwell architecture (the default is 120), which needs CUDA 12.8 or newer;" >&2
    echo "build.sh: $nvcc_bin is CUDA $cuda_ver. Set CUDA_ARCHS to your card instead, e.g. CUDA_ARCHS=86 (A40) or CUDA_ARCHS=70 (V100)." >&2
    exit 1
  fi
  if [ "$old_arch" = 1 ] && [ "$cuda_num" -ge 1300 ]; then
    echo "build.sh: CUDA_ARCHS=$ARCHS includes an architecture below 7.5 (70 = V100), which CUDA $cuda_ver cannot build." >&2
    echo "build.sh: use a CUDA 12 toolkit (12.4 to 12.9), e.g. CUDACXX=/usr/local/cuda-12.9/bin/nvcc CUDA_ARCHS=70 ./build.sh" >&2
    exit 1
  fi
  if [ "$cuda_num" -lt 1204 ]; then
    echo "build.sh: warning: CUDA $cuda_ver is older than the oldest toolkit this build is checked with (12.4)" >&2
  fi
fi
if [ "$old_arch" = 1 ]; then extra+=(-DCMAKE_CUDA_FLAGS=-Wno-deprecated-gpu-targets); fi
if [ ! -d llama.cpp ]; then
  git init -q llama.cpp
  git -C llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$COMMIT"
  git -C llama.cpp checkout -q FETCH_HEAD
  git -C llama.cpp apply --whitespace=nowarn "$here/k31-engine.patch"
fi
if [[ $(git -C llama.cpp rev-parse HEAD) != "$COMMIT" ]] || ! git -C llama.cpp apply --reverse --check "$here/k31-engine.patch"; then
  echo "The llama.cpp tree does not match this preview. Build from a fresh copy of the engine." >&2
  exit 1
fi
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON -DGGML_F5T_CUDA=ON -DGGML_F5VB_STREAM=ON -DGGML_NATIVE=OFF \
  "-DCMAKE_CUDA_ARCHITECTURES=$ARCHS" ${extra[@]+"${extra[@]}"}
cmake --build llama.cpp/build --target llama-server llama-gguf-split llama-bench llama-perplexity -j "${JOBS:-4}"
echo "built: $here/llama.cpp/build/bin/llama-server"
