# Fairforth prefill and 710 GB validation

See [the hardware guide](HARDWARE.md) for the optional second encoder pass, matched task scores and context tests beyond 64K.

Start with six real matrices on Linux. Only the last two stages need full weights. The [local results](results/prefill-710/README.md) cover CPU encoding and file integrity. We need GPU results for inference speed.

## 1. Check the encoder on CPU

Use a fresh checkout of this branch, Python 3.9+, NumPy, curl, Git and GCC 13+ with OpenMP. Run from the engine root. The first benchmark fetches about 50 MB of pinned byte ranges. The tests use temporary output directories.

```bash
export OMP_NUM_THREADS=4
./pro/prepare.sh
python3 -m unittest discover -s tests
python3 pro/bench710.py --download > bench-local.json
python3 tests/smoke710.py
```

Check that all six records match the local reference and the miniature GGUF passes recovery and corruption checks. The smoke test also compares record hashes against the committed GCC 14 results. Investigate any compiler-dependent differences before proceeding. The optimized path uses AVX-512F when available. Other CPUs use the reference loop.

## 2. Check CUDA on the same small samples

Use a matching driver and CUDA 12.8 toolkit. Select a single GPU. For an A40 replace 120 with 86. Build from this checkout so the server includes the new patch.

```bash
export CUDA_VISIBLE_DEVICES=0
CUDA_ARCHS=120 ./build.sh
python3 tests/cuda/check.py > cuda446.json
python3 tests/cuda/check.py --candidate > cuda710.json
```

Both files should contain 12 matching comparisons. Each test uses gate, up and down projections, 17 and 128 tokens, repeated routes and masked slots. Each process runs either the reference or grouped path. The check requires matching output bytes and a log marker confirming activation. This isolates the math using replicated slots. The full run below also exercises expert selection, mixed widths and the streaming pool.

**Stop on any mismatch.** Keep the failing projection, device, build flags, driver and logs. Leave the default tile at 1.

## 3. Measure the published 446 GB model

Start on a 96 GB GPU with ample host memory. The [previous run](results/2026-12-14-independent-validation/RESULTS.md) used about 785 GiB process RSS. Use the published eleven files in `weights/`. Hashing can warm the disk cache. Record the cache state separately.

```bash
./run.sh --verify weights
model=$(find weights -maxdepth 1 -name '*-00001-of-00011.gguf' -print -quit)
server=llama.cpp/build/bin/llama-server
python3 prefill.py reports/pp512 "$model" --server "$server"
python3 prefill.py reports/pp2048 "$model" --server "$server" --prompt-tokens 2048 --sweep
```

On a **48 GB A40** use the following in place of the two prefill commands. Batch 128 previously failed on that card. The 710 memory requirement remains unmeasured.

```bash
python3 prefill.py reports/a40 "$model" --server "$server" --batch 16 --shared-cpu
```

Each experiment launches separate servers for the baseline, grouped path and baseline repeat. Allow time for multiple loads. The sweep adds physical microbatches, prefetch off and prompt-only prefetch. Use a fresh reports directory for each experiment.

- Inspect `summary.json` and each session. Compare three uncached trials per setting, identical prompt hashes, 128 generated IDs per trial and the separate 48-token top-five logprob check. The maximum allowed absolute logprob difference is 0.00001.
- Report prompt tokens/s, generation tokens/s, both batch sizes, peak RSS, swap and GPU memory. Compare the grouped run against both controls and repeat in reverse order before changing defaults. Our initial target is a reproducible 20% prefill gain with no more than 2% generation loss. These thresholds are goals.
- The `single_*` and `multi_*` counters include warmup and all requests. They count planned traffic by tokens per call. Use device profiling for actual PCIe throughput and kernel duration.

## 4. Prepare the full 710 candidate

The proposed output spans eleven shards and 709,966,323,072 bytes. Use the [pinned inputs](pro/README.md#local-build-tools) and a separate work directory on one filesystem. Budget about 3.37 TB total plus headroom, including original shards 2–93, published GGUF, 659 GB of staged banks and 710 GB output. With inputs already present, allow at least 1.38 TB free.

```bash
python3 pro/candidate710.py plan weights .pro/work710
```

The plan reads indexes only. Check [quality guidance](pro/README.md) and time one bank before deciding on a full CPU job. The full build is a separate, potentially long operation. It verifies inputs, encodes 247,296 records, assembles and checks the result. Repeat the same build command to resume. Keep the encoder and inputs unchanged. Use 1–3 workers with enough cores for each worker's OpenMP threads.

```bash
export OMP_NUM_THREADS=4
python3 pro/candidate710.py build weights .pro/work710 --source original --workers 1
python3 pro/candidate710.py verify weights .pro/work710
```

Keep the work directory private. Distribute only validated model artifacts after license and metadata review. Run the same prefill protocol on the first candidate shard, then follow [VALIDATE.md](VALIDATE.md) for matched task quality, tool calls, retrieval and memory. Different checkpoints can produce different tokens. Compare tile parity within each checkpoint.

## Independent reviewer prompt

> Check out the perf/prefill-710 branch of maximilian-kornstein/fairforth-k31-engine. Follow PREFILL-710.md in order on available authorized hardware. Start with the CPU and small CUDA checks. Stop on a mismatch. Use existing verified weights for full inference. Report the commit, hardware, settings, per-trial speed, parity, memory and errors. State which files and checks are missing. Ask before starting a full encode, provisioning anything or publishing results.
