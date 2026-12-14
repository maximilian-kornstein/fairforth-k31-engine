# Fairforth 710 GB experiment

**Status** — Local CPU prototype. No complete 710 GB checkpoint exists here. The new encoder reads Moonshot's original packed MXFP4 experts. It does not expand the 446 GB records. The original calibration pipeline was unavailable. The prototype retains the existing non-routed tensors from Fairforth and all 3,072 intermediate units in every routed expert. Its allocation uses weight energy without activation calibration.

## What the pilot measured

Each score is a mean of relative Frobenius errors, ‖candidate − reference‖ / ‖reference‖, using the original MXFP4 tensors as the reference. Lower is better. The first two experts informed the allocation. After choosing it, we checked two other layers. Each layer contributes the first compact and first full-width expert by ID. This small, deliberately balanced sample does not represent routing frequency or the model-wide mix of widths.

| Check | Published 446 GB | Prototype | Lower error with prototype |
|---|---:|---:|---:|
| Development matrices, layer 1 | 0.4419 | 0.2999 | 6 of 6 |
| Held-out matrices, layers 21 and 67 | 0.4998 | 0.2991 | 10 of 12 |
| Development expert outputs | 0.5604 | 0.4475 | 2 of 2 |
| Held-out expert outputs | 0.7213 | 0.4987 | 4 of 4 |

**Regressions** — The down matrices of layer 21 expert 0 and layer 67 expert 11 increased from 0.2423 and 0.2444 to 0.2497 and 0.2498. Both published records already spend more bytes on down than this allocation. Check a larger, fresh sample and evaluate allocating more bits to these cases before a full build.

The [index audit](layout-audit.json) covers all 82,432 published expert slots. It counted 71,863 compact and 10,569 full-width experts. The published down record is larger than the proposed one in all 10,569 full-width slots. For each of gate and up, 2,480 records are also larger. Keeping all larger records would cost another 6.28 GB before any reallocation. Size alone cannot identify the best record. Check these cases on real activations before spending on a full encode.

For compact records the decoder restores omitted coordinates as zeros in mask order. Output comparisons use the same 64 synthetic standard Gaussian vectors, seed 710, and Kimi's SiTU activation with beta 4 and linear beta 25. These probes exercise one expert at a time, bypassing routing, attention and the rest of the model. They cannot establish text quality, KL divergence, task accuracy or an advantage over IQ2_XSS. See [matrix measurements](results.json) and [output measurements](output-results.json).

## Reproduce on Linux without a GPU

Run from the engine root with Python 3.9+, NumPy, Git, curl and GCC 13+ with OpenMP. The prepare step extracts two headers from the included engine patch and compiles offline. The measurement downloads **142,490,496 bytes of weight samples** in bounded ranges from two fixed revisions and verifies each SHA-256. No complete model is needed. Allow extra space for the build, cache and generated records. The models' licenses apply.

```bash
./pro/prepare.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 pro/measure.py .pro/encode .pro/cache .pro/tables.h --download > .pro/results.json
python3 pro/output_probe.py .pro/cache .pro/tables.h > .pro/output-results.json
```

Remove `--download` to rerun entirely from cache. The C++ encoder uses a seeded signed Walsh–Hadamard rotation with orthogonal mixing, per-column scale fitting and a Viterbi search through the engine's 1,024-state tables. The Python reader independently reconstructs weights. CPU instruction sets, compilers and floating-point arithmetic can affect paths and hashes. Use one encoder binary for an entire run.

## Projected layout

| Component | Allocation | Bytes per record |
|---|---|---:|
| Gate and up, each | 1,505 columns at 1.5 bits and 2,079 at 2 bits | 2,495,488 |
| Down | 2,058 columns at 2 bits and 1,014 at 2.5 bits | 3,007,296 |

82,432 experts × 7,998,272 bytes plus 276 bank headers × 372,800 bytes plus 50,559,039,808 unchanged bytes gives **709,975,490,112 bytes** across 11 parts. This is about 661.22 GiB, before runtime memory. A 512 GiB machine cannot hold all of it in RAM. At uniform routing the 16 selected experts across 92 layers represent about 11.77 GB per generated token. This increases potential PCIe traffic relative to the 446 GB build.

The pinned GGUF directories and the proposed ledger passed the local layout planner. A Linux CPU loader with synthetic sparse files read the new indexes up to a deliberately limited host allocation. No full payload was loaded. Shard sizes and GGUF metadata still need review before any distribution. There is no validated GPU inference or full assembly result.

## Engineering procedure for a future full build

Plan for 1.561 TB for the base checkpoint, 446.1 GB for the published parts, 659.4 GB for staged banks and 710.0 GB for output. That is about 3.38 TB before temporary files. A 4 TB or larger working volume is a reasonable starting point. These commands use only local files and never submit jobs.

- `original/` holds Moonshot AI `moonshotai/Kimi-K3.1-Pro` at `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. Only shards 2 through 93 are read for the routed layers. Source SHA-256 values are pinned in [sources.json](sources.json).
- `weights/` holds the eleven Fairforth parts at `d76b8a7015b32d186adf1753cc6931cf36ab4db1`.
- Measure one bank before scheduling the other 275. A full run requires 247,296 encodes. Multiply measured seconds per matrix on the actual machine by that count and divide by concurrent workers for a rough time budget. Each worker can use several OpenMP threads.

```bash
python3 pro/audit.py weights
python3 pro/build.py plan weights
OMP_NUM_THREADS=4 python3 pro/build.py bank original .pro/banks .pro/encode 1 gate
```

Repeat the bank command for layer numbers 1 through 92 and projections gate, up and down. Rerunning skips verified banks and resumes partial banks from a verified checkpoint every eight records. Only one writer per bank is supported. A checksum mismatch stops the job. Preserve any diagnostics and rebuild a damaged bank in a fresh directory. Assembly requires a fresh output directory, all 276 bank manifests, one encoder digest and the exact published parts. It rewrites bank sizes, offsets and the ledger, then generates checksums.

```bash
python3 pro/build.py assemble weights .pro/banks .pro/assembled
(cd .pro/assembled && sha256sum -c SHA256SUMS)
```

The 446 GB launcher checks the published file sizes. For this experimental variant use the explicit first file with `trial.py --server` and the patched server. Start with a short context on a large-memory machine. Keep results separate from the published build.
