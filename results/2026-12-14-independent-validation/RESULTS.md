# Fairforth K3.1 independent validation, 14–15 December 2026

This validation followed [VALIDATE.md](../../VALIDATE.md) on rented vast.ai machines. Each run used one GPU and the repository's own `trial.py`, `paired.py` and `compare.py`. Only the published 446 GB checkpoint exists, so it was the only model tested. All raw reports are in this folder. Server logs are not included.

## Summary

| Model | Result | Recommendation |
|---|---|---|
| Published 446 | Works at repository defaults on a single 96 GB GPU. On a single 48 GB A40 it does not load at defaults; it runs only with shared experts on the CPU and batch 16. Peak process memory was about 785 GiB in every run. | Keep it published. Correct the A40, 512 GB and merged-file instructions first. |
| Experimental 446 | Missing: no checkpoint has been assembled. | Do not release. There is no model evidence. |
| Experimental 710 | Missing: no checkpoint has been assembled. | Do not release. There is no model evidence. |

## Inventory

| | RTX PRO 6000 machine | A40 machine |
|---|---|---|
| GPU used | 1× RTX PRO 6000 Blackwell Max-Q, 97,887 MiB | 1× A40, 46,068 MiB (GPU 0 of 2) |
| Driver, CUDA | 595.91, 13.2 | 595.99, 13.2 |
| CPU | 2× 38-core Intel engineering sample, container limit 36.48 CPUs | 2× AMD EPYC 7662, container limit 122.4 CPUs |
| Host memory | 3,992 GiB, container limit 1,916 GiB, no swap | 2,003 GiB, container limit 1,360 GiB, no swap |
| Engine commit | `2b3ce57709316da245a4a5e7abe047e0d7dc0dec` | same |
| llama.cpp base | `7fce543` | same |
| Patch SHA-256 | `e3b025bd7f9d8f44c0573845b17cda735a815ff1662c862902b5d342b16e6a28` | same |
| Server binary | built from source for sm_120 | release kit for sm_86 |
| Server SHA-256 | `313590a85520cafadfc8ee4adfed369e1598d560904a231d9640a3d5a5b69c7a` | `d9a0c4bae643cb0c39e074cc9cd3db14baa28e3b0082609c3218d6a8259a3356` |
| Weights | 11 parts at Hugging Face revision `d76b8a7015b32d186adf1753cc6931cf36ab4db1`; `./run.sh --verify` passed for all 11 | same; passed on all three A40 runs |
| GSM8K file | `test.jsonl`, SHA-256 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` | same |

## Results at 4,096 context

These settings were shared by both machines: seed 42, one slot, default threads, all layers offloaded, the default chat template and reasoning settings, and the split (11-part) layout. The cache was warm, measured as 100% of the weights resident in the page cache before each load. Every speed trial was uncached (`cache_n` 0).

| Machine and settings | Startup to ready | pp512 t/s (3 trials, median) | tg128 t/s (3 trials, median) | Tool calls | Follow-ups | No-call control | GSM8K, first 20 of 1,319 | Peak RSS | Swap | Peak VRAM, GPU 0 |
|---|---|---|---|---|---|---|---|---|---|---|
| RTX PRO 6000, defaults (batch 128) | 701 s | 12.53, 15.06, 15.08 (**15.06**) | 4.88, 4.95, 4.95 (**4.95**) | 5/5 | 5/5 | pass | 19/20; 1 unscored (format or cutoff, item 5) | 784.8 GiB | 0 | 89,266 MiB |
| A40, defaults | load failed | – | – | – | – | – | – | – | – | – |
| A40, shared experts on CPU, batch 128 | load failed | – | – | – | – | – | – | – | – | – |
| A40, shared experts on CPU, batch 16 | 150 s | 3.34, 2.92, 3.10 (**3.10**) | 1.16, 0.94, 1.12 (**1.12**) | 5/5 | 5/5 | pass | 20/20; 0 unscored | 785.3 GiB | 0 | 43,877 MiB |

The two A40 load failures, as reported by the server:

- **Defaults:** `allocating 47291.31 MiB on device 0: cudaMalloc failed: out of memory` (CUDA0 buffer of 49,588,533,632 bytes). The 4,096-, 32,768- and 65,536-context runs and the prefetch check all failed the same way.
- **Shared experts on CPU, batch 128:** `f5vb: pool of 3.99 GiB is below the minimum (897 units of up to 11.9 MiB + headroom): raise LLAMA_F5VB_POOL_MB or lower n_ubatch`. The prefetch check failed the same way.

On the A40, the shared-expert override was `ffn_(gate|up|down)_shexp=CPU`.

The expert pool hit rate in the 4,096-context run was 57.4% on the RTX PRO 6000 (38.82 GiB pool) and 7.3% on the A40 (3.99 GiB pool). Neither recorded any pool violations.

## Long-context retrieval (RTX PRO 6000, defaults)

| Context | Startup to ready | Prompt tokens | Depths | Exact first line | Contained | Prompt t/s | Peak RSS | Swap | Peak VRAM |
|---|---|---|---|---|---|---|---|---|---|
| 32,768 | 603 s | 32,704 | 0.1, 0.5, 0.9 | 3/3 | 3/3 | 15.77, 15.83, 15.96 | 784.8 GiB | 0 | 89,384 MiB |
| 65,536 | 647 s | 65,472 | 0.1, 0.5, 0.9 | 3/3 | 3/3 | 16.79, 16.23, 16.81 | 784.8 GiB | 0 | 89,562 MiB |

Long context was not run on the A40.

## Optional prefetch check (`paired.py --prefetch-check`)

Each machine ran four settings in this order: default, off, early, then default again ("repeat"). Every setting passed parity against the default, and pool activity was observed in each.

| Setting | PRO pp512 | PRO tg128 | A40 pp512 | A40 tg128 |
|---|---|---|---|---|
| Default (`PF=1`, τ 0.5, K 16) | 15.10 | 4.95 | 2.90 | 1.28 |
| Off (`PF=0`) | 14.45 | **5.84** | 3.01 | 1.20 |
| Early (τ 0.1) | 16.74 | 3.16 | 2.91 | 1.15 |
| Repeat of default | 14.99 | 4.88 | 2.79 | 0.91 |

Values are medians of three uncached trials.

- **RTX PRO 6000:** the default and repeat runs agree within 1.4%. Turning prefetch off was 18% faster for generation. Early prefetch was 36% slower for generation but 11% faster for prompt processing. The prefetch-off result was measured once and needs repeating.
- **A40:** the default and repeat runs differ by 29% for generation, so these A40 timings cannot separate the settings.

## Merged versus split layout

| Check | Result |
|---|---|
| Size of the file from `llama-gguf-split --merge` on the 11 verified parts | 446,102,560,576 bytes, SHA-256 `9beb3ae0d8d3d805187f4f4b81e48042daa55f2a198b0f266f423dbe0b59d52a` |
| Published joined file, as checked by `run.sh` | 446,102,562,112 bytes, SHA-256 `13df72e366006fbc44a64dd3d72448cd7174862bc08b1e13b267b466782fb4fb` |
| `run.sh` on the merged file | rejected: `expected a joined GGUF, pass a directory for shards` |
| Parity, merged versus split (`compare.py`) | **pass** on both machines: 48 generated IDs matched, maximum top-logprob delta 0 |

Both machines produced the same merged file. Because `run.sh` refuses it, the merged runs were started with `trial.py --server` using the same flags as the split runs.

On the RTX PRO 6000 merged run, VRAM sampling stopped early (`nvidia_smi_incomplete`), so its 560 MiB VRAM figure is not a real peak.

## Measurement notes

- **Peak RSS** is the server process's `VmHWM`, which includes memory-mapped weight pages.
- **Swap** is the server process's `VmSwap`. Every container had swap disabled.
- **VRAM** is nvidia-smi's device-wide memory used, sampled about once a second.
- **Cache state:** during the prefetch check it is recorded as "unknown" because `paired.py` takes no cache label. The weights were still measured 100% resident before that phase.
- **Server comparison:** the two machines used different server binaries and different settings. Compare each machine's runs with each other, not across machines.

## Documentation problems found

1. **A40 quickstart:** the single-A40 quickstart and its "about 28 GB VRAM" figure cannot work with this file. At defaults, the non-expert weights alone need a 47,291 MiB allocation on the GPU, which an A40 cannot provide.
2. **512 GB machines:** the claim that a 512 GB machine is enough was not verified. Every run peaked at about 785 GiB RSS. That figure includes memory-mapped pages, so a smaller machine was not ruled out, but none was tested.
3. **Merged fallback:** the README's merge route produces a file that does not match the published joined file, and `run.sh` refuses it. Its output is nonetheless identical in parity tests.
4. **Multiple GPUs:** the engine requires all MoE layers on one device, so the model cannot be split across two smaller GPUs.

## Not measured

- **Models:** experimental 446 and experimental 710. Neither checkpoint exists.
- **GSM8K:** the full 1,319-question split; only the pinned first 20 were run.
- **Memory:** cold-cache loading, and any host with 512 GB or less.
- **Speed:** a repeat of the prefetch-off result on the RTX PRO 6000. A reverse model order was not possible because only one model exists.
- **Hardware:** long context on the A40, and Mac.

## Files

Paths are relative to this folder.

| Report | RTX PRO 6000, defaults | A40, shared experts on CPU, batch 16 |
|---|---|---|
| 4,096 context: session, parity, speed, tools, GSM8K | `pro6000-default/t1-446-ctx4096-pro6000-default-a1/` | `a40-shexpcpu-b16/t1-446-ctx4096-a40-shexpcpu-b16-a1/` |
| Prefetch check | `pro6000-default/t2-prefetch-pro6000-default-a1/` | `a40-shexpcpu-b16/t2-prefetch-a40-shexpcpu-b16-a1/` |
| Merged layout run | `pro6000-default/t5-merged-pro6000-default-a1/` | `a40-shexpcpu-b16/t5-merged-a40-shexpcpu-b16-a1/` |
| Merged versus split comparison | `pro6000-default/merged-vs-direct-pro6000-default.json` | `a40-shexpcpu-b16/merged-vs-direct-a40-shexpcpu-b16.json` |
| 32,768 retrieval | `pro6000-default/t3-ctx32768-pro6000-default-a1/` | not run |
| 65,536 retrieval | `pro6000-default/t4-ctx65536-pro6000-default-a1/` | not run |

The JSON reports from the two failed A40 runs were cut off by the hosting provider's log limit and are not included. The error lines quoted above are from those runs' logs.
