# Fairforth 710 quality experiments

The second path search reduced mean projected output error by **0.26%** at the same record sizes. It improved 11 of 12 experts. Layer 74, expert 699 regressed from 0.49436 to 0.49471. The baseline encoder remains the faster option.

| Version | Mean projected output error ↓ | Wins over same-size KLX |
|---|---:|---:|
| KarLexAI KLX-IQ2_XXS | 0.70653 | — |
| Fairforth 710, default | 0.46654 | 10/12 |
| Fairforth 710, second search | **0.46532** | 10/12 |

The refined result is **34.14% lower** than KLX on this sample. Most of that advantage was already present in the baseline. These are **isolated expert outputs**. No full 710 checkpoint, KL, task accuracy or inference speed result is implied.

### How we measured

- The [12 expert IDs](../../pro/refit.json) predate this experiment. Eleven were compact in the published 446 and one was full width. These experts previously served a separate 446 gain experiment. They differ from the earlier 24-expert comparison.
- Each expert receives the same 128 embedded tokens through the original layer normalization and projection. We compare the gated output against Moonshot MXFP4 using relative Frobenius error and weight experts equally. The test skips preceding layers, attention and routing. Real traffic can favor different experts.
- We read matching ranges from [KarLexAI](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF/tree/0f362b9a0f7072f21571972189142a9ad219811b/KLX-IQ2_XXS). File-level names describe a mix of tensor types. All 36 decoded matrices matched llama.cpp's C dequantizer element by element. [Ranges and hashes](../../pro/klx-refit.json) · [Individual scores](klx.json)
- The extra search tries the opposite input sign, fits the signed scale to the original column and keeps the lower squared error. All 36 matrices improved. Mean matrix error fell 0.246% and Gaussian output error fell 0.112% with four Gaussian regressions. [Detailed results](signed.json)
- The two-thread timing sample used six records from layers 7 and 92, three alternating trials per encoder on a Xeon Platinum 8573C. The sums of medians were 6.98 s and 11.92 s. Other CPU work overlapped some trials. Treat the 71% extra build time as approximate. Both paths use the same inference layout. [Timings](times.json)
- A separate miniature assembly matched a non-intrinsic reference on six records, recovered after an interrupted rename, then rejected corrupted output. [Recovery results](smoke.json)

### Reproduce

Follow [validation setup](../../HARDWARE.md). Set PYTHONPATH to the gguf-py directory from the pinned llama.cpp checkout. The two commands below download about 1 GB of verified samples. Remove `--download` for subsequent runs.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 python pro/check_refine.py --download > signed-local.json
OPENBLAS_NUM_THREADS=1 PYTHONPATH=llama.cpp/gguf-py python pro/compare_klx.py signed-local.json --download > klx-local.json
```
