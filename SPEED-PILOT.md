# Fairforth 446 speed pilot

**Current decision — hold hardware work.** This page describes a future test. Start only after the owner explicitly approves the pilot and identifies a separate dedicated host. A passing report is a review point. It never starts a 710 build or a broader evaluation.

## Why measure speed first

The [published 446 results](results/2026-12-14-independent-validation/RESULTS.md) used one RTX PRO 6000 Blackwell Max-Q 96 GB, 4,096 context, batch 128 and a single slot. The uncached medians were 15.06 prompt tokens/s at 512 tokens and 4.95 generated tokens/s at 128 tokens. An earlier prefetch experiment reached 16.74 and 3.16 together. Switching off prefetch reached 14.45 and 5.84 together. Those peaks came from different configurations.

[KarLexAI's speed table](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF/blob/main/BENCHMARKS.md#speed) reports 39.8 and 12.7 tokens/s for KLX-IQ2_XXS using eight H100 80 GB GPUs, partial CPU placement, a 2,953-token prompt and 256 output tokens. A competitive comparison requires the same hardware, prompt IDs, generation length, placement budget and concurrency.

### 710 sensitivity estimate

The [710 layout](PREFILL-710.md#4-prepare-the-full-710-candidate) adds approximately 264 GB to the 446 model's 395.54 GB of expert banks. That gives a size ratio of 1.667. Assume the same machine, routing distribution, cache miss fraction and bandwidth. If a fraction `f` of the old time grows with expert bytes, then `new speed = old speed / (1 + 0.667 × f)`.

| Assumed share of time scaling with bytes | 710 prompt tokens/s | 710 generated tokens/s |
|---|---:|---:|
| 50% | 11.29 | 3.71 |
| 75% | 10.04 | 3.30 |
| 100% | 9.03 | 2.97 |

These are scenarios based on the older engine. The actual shares can differ for prompt processing and generation. Larger records may reduce cache hits and the wider experts change compute cost. Kernel improvements could offset part of the loss. Actual speed can fall outside the table. The 710 has no measured inference speed here.

## Instructions for Claude

> Stay on hold. Review this file in the public repository only. Do not connect to, inspect, use, interrupt, restart or shut down any existing validation machine, job or allocation. Leave its storage, caches, network, credentials and logs untouched. Do not rent, provision or spend anything. Report the plan and wait for explicit approval and a separately identified, dedicated test host.
>
> After authorization for that host alone, check its identity, exclusive allocation and available resources. Stop if anything is shared, busy, unclear or missing. Follow only the 446 pilot below. Use a fresh checkout and private working directory, verified local weights on dedicated storage and one explicitly assigned GPU. Do not obtain missing weights, change system settings, kill other processes or power off the host. Stop on any error. Return sanitized results and wait for review even if the pilot passes. No 710 assembly, full evaluations, publication or merges.

## After explicit approval only

Use Linux, CUDA 12.8+, GCC 13+, Git, curl, Python 3.12 with NumPy and CMake. Use a dedicated 96 GB RTX PRO 6000 Blackwell with ample host memory. Previous peak RSS was about 785 GiB. Check the container limit and headroom. Allow roughly one hour for the four warm launches and their tests based on the earlier timings, plus build, verification and setup. A slower machine may take longer.

Start from a fresh checkout of the agreed commit on `perf/prefill-710`. Set `WEIGHTS` to an absolute directory with the 11 published 446 shards and `CUDA_VISIBLE_DEVICES` to one assigned device. Confirm a free loopback port. The small CUDA check fetches published sample records and the engine build fetches pinned llama.cpp source. No model download is required if the shards are present.

```bash
set -euo pipefail
: "${WEIGHTS:?Set dedicated 446 shard directory}" "${CUDA_VISIBLE_DEVICES:?Select the assigned device}"
export CUDA_VISIBLE_DEVICES
./run.sh --check "$WEIGHTS"
python -m unittest discover -s tests
CUDA_ARCHS=120 ./build.sh
mkdir pilot446
python tests/cuda/check.py --download > pilot446/cuda446.json
first=$(awk 'NR==1 {print $3}' release/parts.txt)
python prefill.py pilot446/speed "$WEIGHTS/$first" --server llama.cpp/build/bin/llama-server --port 18080 --pilot
```

The pilot verifies all 11 SHA-256 digests. Each fresh server runs parity checks and three uncached pp512/tg128 trials. The order is default, candidate, candidate, default. The candidate combines tile 16 with prefetch restricted to multi-token calls. This tests the combination. A gain cannot be attributed to either change alone.

Read `pilot446/speed/summary.json`. A failed command or incomplete report means hold. The **proposed** criteria for review are all of the following.

- Each optimized median reaches at least **18.1 pp512** and **4.85 tg128** tokens/s.
- Against the faster control for each metric, the slower candidate gains at least **20%** in prefill and retains at least **98%** of generation speed.
- The faster repeat is at most 5% above the slower one within each pair for each metric.
- All checks pass, including generated token hashes, top-five logprob parity, grouped kernel activation, pool counters and zero observed process swap.

Return the hardware and software versions, commit, settings, 12 CUDA checks, summary and per-run JSON files. Review them for sensitive information first. Include any failure details. Keep raw logs and weights private. A `review` decision only supports discussing the next experiment. It cannot establish 710 speed or a win against KarLexAI.
