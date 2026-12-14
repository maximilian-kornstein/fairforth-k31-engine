#!/usr/bin/env bash
# Apple Silicon preview. Keep the build separate from the CUDA checkout.
set -euo pipefail
cd "$(dirname "$0")"
[[ $(uname -s) == Darwin && $(uname -m) == arm64 ]] || {
    echo 'Use a native arm64 shell on an Apple Silicon Mac.' >&2; exit 1;
}
rev=7fce5439fe451cd48340b112ec37d2befe02c776
patch="$PWD/k31-engine.patch"
key=$(shasum -a 256 "$patch" | cut -c1-12)
src="$PWD/.mac/$key"
if [[ ! -d $src ]]; then
    mkdir -p .mac
    temp=$(mktemp -d "$PWD/.mac/new.XXXXXXXX")
    trap 'rm -rf "$temp"' EXIT
    git init -q "$temp"
    git -C "$temp" fetch --depth=1 https://github.com/ggml-org/llama.cpp "$rev"
    git -C "$temp" checkout -q FETCH_HEAD
    git -C "$temp" apply --whitespace=nowarn "$patch"
    mv "$temp" "$src"
fi
git -C "$src" apply --reverse --check "$patch"
cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH=@loader_path -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_CUDA=OFF -DGGML_NATIVE=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DBUILD_SHARED_LIBS=ON
cmake --build "$src/build" --target llama-server llama-bench llama-gguf-split -j "${JOBS:-4}"
bin="$src/build/bin"
"$bin/llama-server" --version
LLAMA_SRC="$src" GGML_BIN="$bin" PROBE_RPATH=@loader_path PROBE_OUT="$bin/fairforth-probe" ./tests/mac/check.sh
if [[ ${COMPILE_ONLY:-0} != 1 ]]; then
    FAIRFORTH_BIN="$bin" ./test-mac.sh
fi
echo "Experimental build in $bin"
