#!/usr/bin/env bash
# Directly open the published split, or accept an existing merged GGUF.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
mode=run
case ${1:-} in
  --check|--verify) mode=$1; shift ;;
esac
if [[ $# == 0 || $1 == --help ]]; then
    echo 'Usage: ./run.sh [--check|--verify] WEIGHTS_DIR_OR_MERGED_FILE [server options]'
    exit 0
fi
target=$1; shift
fail() { echo "Fairforth: $*" >&2; exit 1; }
if [[ -d $target ]]; then
    count=0
    while read -r size hash part; do
        file=$target/$part
        [[ -f $file ]] || fail "missing $part"
        actual=$(wc -c < "$file")
        [[ $actual -eq $size ]] || fail "$part has $actual bytes, expected $size"
        ((count+=1))
        if [[ $count == 1 ]]; then model=$file; fi
    done < "$root/release/parts.txt"
    [[ $count == 11 ]] || fail "invalid parts list"
    if [[ $mode == --verify ]]; then
        (cd "$target"; awk '{print $2 "  " $3}' "$root/release/parts.txt" | sha256sum -c -)
    else
        echo 'All 11 shard sizes match. Use --verify to hash the file contents.' >&2
    fi
else
    model=$target
    [[ -f $model ]] || fail "missing $model"
    [[ $(wc -c < "$model") -eq 446102562112 ]] || fail "expected a joined GGUF, pass a directory for shards"
    if [[ $mode == --verify ]]; then
        [[ $(sha256sum < "$model" | cut -d' ' -f1) == 13df72e366006fbc44a64dd3d72448cd7174862bc08b1e13b267b466782fb4fb ]] || fail 'merged hash mismatch'
        echo 'Merged SHA-256 passed'
    fi
fi
[[ $mode == run ]] || exit 0
bin=$root/bin
[[ -x "$bin/llama-server" ]] || bin=$root/llama.cpp/build/bin
[[ -x "$bin/llama-server" ]] || fail 'install the CUDA binary kit or build first'
export LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_CUDA_F32_EXACT=1
# Omit defaults explicitly set on the command line. Recent llama.cpp warns
# on repeated flags, and a later build could reject them.
defaults=()
default_flag() {
    local value=$1 flag=$2 other=$3 opt
    shift 3
    for opt in "$@"; do
        case "$opt" in "$flag"|"$other"|"$other="*) return 0 ;; esac
    done
    defaults+=("$flag" "$value")
}
default_flag 99 -ngl --gpu-layers "$@"
default_flag 16384 -c --ctx-size "$@"
default_flag 2048 -b --batch-size "$@"
default_flag 2048 -ub --ubatch-size "$@"
default_flag 1 -np --parallel "$@"
default_flag off -fit --fit "$@"
exec "$bin/llama-server" -m "$model" "${defaults[@]}" --jinja "$@"
