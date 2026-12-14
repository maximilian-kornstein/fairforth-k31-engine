# Fairforth quality experiments

**Use the [published 446 GB checkpoint](https://huggingface.co/maxkornstein/Fairforth-K3.1) for inference.** This directory contains two experimental encoder profiles, sample results and tools for building from local files. Neither revised checkpoint has been assembled. The published files have not changed.

## Try one expert

From the repository root on Linux, use Python 3.9+, NumPy, Git, curl and GCC 13+ with OpenMP. The first command downloads **21,765,120 bytes**. The second checks all 12 experts and adds a projected-input test, about 887.5 MB total. No GPU is needed. The model licenses apply.

```bash
./quality.sh --download --limit 1 > smoke.json
./quality.sh --download --projected > quality.json
```

The script compiles locally, requests bounded byte ranges and verifies SHA-256 before reading them. See [weight ranges](confirm.json) and [projection ranges](confirm-directions.json). Remove `--download` to rerun from cache. The default uses four OpenMP threads and one OpenBLAS thread. Floating-point paths can differ by compiler or CPU.

## What changed

- **446 GB** restores the 512 omitted units in 50,766 experts across the three smallest published size groups. It leaves the remaining 31,666 experts intact, including their unit masks. Restored matrices mix 0.5 and 1 bit per weight in the coded paths. The total projection is **445,913,924,672 bytes**.
- **710 GB** uses the original 3,072 units for every expert. It moves precision toward gates and the down projections of originally full-width experts. It uses 1.5 and 2 bits for gate and up, and 2 or 2.5 for down. The total projection is **709,966,323,072 bytes**.
- Mixed sections now compare two actual trellis fits per column. The encoder assigns higher precision to columns where it reduces squared error most. [Allocation constants](profiles.py) fix how many columns are upgraded. The previous 710 encoder assigned upgrades by weight energy.

## Results on separate samples

**Decision** — Keep the current 446. The 710 revision merits further testing. Both recommendations use isolated experts, with no full-model speed or accuracy measurements.

This check used 12 new experts from 12 layers. Compare the revised 446 with the published model and the revised 710 with the [first 710 pilot](FIRST-PILOT.md). [All scores](quality-results.json) include the three individual matrices.

| Design | Relative error | Before | After | Change | Better / equal / worse |
|---|---|---:|---:|---:|---:|
| 446 | Mean of matrices | 0.60042 | 0.55578 | -7.43% | 7 / 5 / 0 |
| 446 | Gaussian output | 0.75306 | 0.74885 | -0.56% | 3 / 5 / 4 |
| 446 | Projected output | 0.71047 | 0.72998 | +2.75% | 2 / 5 / 5 |
| 710 | Mean of matrices | 0.29926 | 0.29771 | -0.52% | 12 / 0 / 0 |
| 710 | Gaussian output | 0.47926 | 0.47516 | -0.85% | 12 / 0 / 0 |
| 710 | Projected output | 0.46560 | 0.46242 | -0.68% | 12 / 0 / 0 |

For 446, five experts retained their original records. The largest projected regression was layer 3, expert 312. For 710, gate error fell 9.61% while up and down errors increased 1.05% and 9.24%. Those tradeoffs need testing with real routed activations before a release.

Each comparison uses identical source matrices and test inputs. Matrix error is ‖decoded − original‖ / ‖original‖ in the Frobenius norm. Average gate, up and down errors within each expert, then average experts equally. Output error applies the same norm to the down projection after Kimi SiTU. Lower is better. Percent changes use the ratio of the means. Per-expert reports include every regression.

The reference is Moonshot's original MXFP4 data. A Python reader decodes the stored records independently. Inputs are 128 standard Gaussian vectors with seed 710446 and 128 token embedding rows starting at ID 8192. For the second test, apply RMS normalization with epsilon 1e-5, the layer's post-attention norm scale and its routed projection. These are proxies. They skip previous layers, attention and expert selection. They cannot establish text quality, KL, tool use, speed or model accuracy.

The [first pilot](FIRST-PILOT.md) used layers 1, 21 and 67. For the next 12 layers we selected eight compact and four full-width experts. The first 446 allocation restored every compact expert. Mean matrix error fell 9.68% while projected output error **rose 5.13%**. That failure motivated the three-group revision. On the same sample, the 710 candidate lowered projected output error 2.62% versus the first 710 design. See [first comparison](uniform-results.json). Neither sample estimates the model's routing distribution.

**Known 710 failures** — On the two full-width down projections that regressed in the original pilot, relative matrix error moved from 0.2498 to 0.2137 in both cases. The published 446 scored 0.2423 and 0.2444. These two cases informed the new allocation and are excluded from the fresh comparisons. [Recheck data](recheck-results.json) covers layer 21 expert 0 and layer 67 expert 11. After building the encoder, run `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python3 pro/recheck.py --download` to reproduce.

For a third 446 experiment we kept the published codes and masks and fitted a single down gain per expert on 128 separate Gaussian vectors, seed 241203. The fit moves at most 15% toward the least-squares down-matrix optimum. Across another 12 experts, mean Gaussian error fell 0.10% and projected error rose 0.007%. [All gain results](refit-results.json). This remains a sample experiment only.

```bash
./quality.sh --download --projected --uniform > uniform.json
./quality.sh --download --projected --refit > refit.json
```

The layer IDs are fixed in each manifest. Within a layer select the expert minimizing SHA-256 of the UTF-8 text `prefix/layer/id`, using decimal numbers without padding. For the first comparison use `fairforth-quality-v2`, restricting every third layer to full-width and the remainder to compact slots. For the revised test use `fairforth-confirm-v3` over all 896 IDs. The gain experiment uses `fairforth-refit-v1` over all IDs. The revised sample happens to include only originally compact experts. Check full-width tradeoffs in the first comparison.

## Local build tools

The two profiles retain the published non-expert tensors. Re-encoded matrices come from the original weights. The original activation-calibration pipeline was unavailable. The builder reads the pinned GGUF indexes and computes the new byte offsets for all 2,693 tensors. Both layouts passed a CPU metadata check on sparse files up to a deliberately limited host allocation. This checks directories and bank indexes only.

- `weights/` contains the eleven published parts at `d76b8a7015b32d186adf1753cc6931cf36ab4db1`.
- `original/` contains Moonshot AI Kimi-K3.1-Pro at `80aff651e9b2d2f5b9f70f92a0a7a77054418e16`. The builder reads shards 2 through 93 and checks [source hashes](sources.json).
- Allow room for the source files, staged banks and a new set of output shards. The original full checkpoint, published split, 710 staging and output together need about 3.38 TB before temporary files. Avoid starting a full encode before testing record quality on real routed activations.

```bash
./pro/prepare.sh
python3 pro/build.py plan weights --profile 710
python3 pro/build.py plan weights --profile 446
```

For development, time one bank first. The following commands illustrate the 710 profile. The first command writes a bank of 896 records. The next processes all 276 banks and can take substantial time. No download or job submission occurs.

```bash
export OMP_NUM_THREADS=4
python3 pro/build.py bank original .pro/banks710 .pro/encode 1 gate --parts weights --profile 710
python3 pro/build.py all original .pro/banks710 .pro/encode --parts weights --profile 710
python3 pro/build.py assemble weights .pro/banks710 out710 --profile 710
(cd out710 && sha256sum -c SHA256SUMS)
```

Use one writer per bank and one encoder binary per build. Reruns check existing banks and resume from the last verified group of eight records. Keep profiles in separate directories and choose a fresh output directory. Assembly checks the original shards, encoder identity, layout and bank hashes. It also compares retained records against the original data. The unflagged commands reproduce the historical pilot. Before distribution, review all inherited model metadata and licenses, load full payloads and follow the [matched test procedure](../TESTING.md#compare-local-checkpoints).
