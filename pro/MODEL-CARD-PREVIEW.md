---
license: other
license_name: kimi-k3.1-pro
license_link: LICENSE
base_model: moonshotai/Kimi-K3.1-Pro
base_model_relation: quantized
quantized_by: maxkornstein
pipeline_tag: text-generation
library_name: gguf
tags:
  - kimi
  - moe
  - quantized
  - gguf
  - kimi-k3.1-pro
  - compressed
---

# Fairforth K3.1 · Kimi K3.1 Pro in 446 GB

Fairforth compresses Moonshot AI’s 2.8T-parameter Kimi K3.1 Pro to **446 GB**, about **147 GB smaller** than KarLexAI’s IQ1_S. Compared with IQ1_S, mean next-token KL divergence from the original model was **53% lower on math, 41% lower on tool-related text and 32% lower on code**. IQ1_S was closer on prose and long documents. These figures measure prediction similarity. Task accuracy and live tool use remain unmeasured.

[Offline planner](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/download/engine-preview-1/Fairforth-planner.html) · [Engine and downloads](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/tag/engine-preview-1) · [Benchmark guide](https://github.com/maximilian-kornstein/fairforth-k31-engine/blob/main/TESTING.md) · [Share a result](https://huggingface.co/maxkornstein/Fairforth-K3.1/discussions)

**The weights are unchanged.** The new engine preview adds an Apple Silicon sample, Linux binaries and a way to try the 11 shards without merging. Stock llama.cpp, Ollama and LM Studio cannot decode the custom expert records.

**Research update** — [Try a 21.8 MB CPU sample](https://github.com/maximilian-kornstein/fairforth-k31-engine/tree/main/pro) or [test prefetch on these weights](https://github.com/maximilian-kornstein/fairforth-k31-engine/blob/main/TESTING.md#check-cuda-prefetch-on-the-published-model). Neither proposed revision is a downloadable checkpoint.

## Apple Silicon · try six records with 14.7 MB of model data

[Download the arm64 preview](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/download/engine-preview-1/macos-arm64-compile-only.tar.gz) · [SHA-256](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/download/engine-preview-1/macos-arm64-compile-only.tar.gz.sha256) · [Source build](https://github.com/maximilian-kornstein/fairforth-k31-engine/blob/main/tests/mac/README.md)

On an Apple Silicon Mac with **macOS 15 or later**, download the archive and checksum into the same folder. Open Terminal in that folder and run the three commands below. No compiler or full model download is needed.

```bash
shasum -a 256 -c macos-arm64-compile-only.tar.gz.sha256 &&
tar -xzf macos-arm64-compile-only.tar.gz &&
cd mac-preview && ./test-mac.sh
```

The test downloads six verified expert records, compares the Metal decoder with a CPU reference and checks nine matrix products. [Report your result](https://github.com/maximilian-kornstein/fairforth-k31-engine/issues/new) with your chip, unified memory, macOS version and the nine `Metal tokens` lines or first error. Remove private paths.

**Experimental.** The [macOS build](https://github.com/maximilian-kornstein/fairforth-k31-engine/actions/runs/49354987606/job/151886329889) passed compilation and the server’s `--version` check. Metal execution, full-model inference and speed still need hardware tests. The build has no Apple notarization. If macOS blocks it, use the source instructions.

## Linux quickstart for an A40

[Linux x86-64 binaries](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/download/engine-preview-1/Fairforth-sm86.tar.gz) · [SHA-256](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/download/engine-preview-1/Fairforth-sm86.tar.gz.sha256) · [Prebuilt Docker image](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/download/engine-preview-1/Fairforth-Docker-sm86.tar.gz) · [Docker instructions](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/tag/engine-preview-1)

The original merged-file run used an A40, about 28 GB of VRAM and a 2 TB host. **512 GB remains unverified.** For native Linux, see the [sm_86 requirements](https://github.com/maximilian-kornstein/fairforth-k31-engine/blob/main/release/QUICKSTART.md). Install the Hugging Face CLI and use a CUDA 12.8 compatible driver.

Run from the directory containing the Linux binaries archive and checksum. The helper downloads CUDA libraries from NVIDIA. Omit `&& ./release/fetch-runtime.sh` if CUDA 12.8 and cuBLAS are installed.

```bash
sha256sum -c Fairforth-sm86.tar.gz.sha256 && tar -xzf Fairforth-sm86.tar.gz && cd Fairforth-sm86 && sha256sum -c SHA256SUMS && ./release/fetch-runtime.sh
hf download maxkornstein/Fairforth-K3.1 --revision d76b8a7015b32d186adf1753cc6931cf36ab4db1 --include 'Kimi-K3.1-Pro-B450-mmA-TVM10-*-of-00011.gguf' --local-dir weights
./run.sh --verify weights && ./run.sh weights -c 4096 -b 128 -ub 128
```

The server listens at `http://127.0.0.1:8080`. **Direct loading is experimental.** It opens shard 1 with the other ten alongside it, avoiding a second 446 GB copy. We checked all 11 headers and 276 bank indexes. Full generation from these parts still needs testing. If you already have the merged file, use `./run.sh k31.gguf`. [Merged fallback](https://github.com/maximilian-kornstein/fairforth-k31-engine/blob/engine-preview-1/README.md#merged-fallback)

## Format and size

All 82,432 routed expert slots remain. The custom coder uses **1.16 bits per original routed expert weight** across 395.5 GB. Of those slots, 71,863 retain 2,560 hidden units and 10,569 retain all 3,072. The remaining 50.6 GB uses standard GGUF types. The original checkpoint is 1.561 TB.

The Hub may report about 452B elements because the custom banks are stored as byte arrays. Moonshot’s original architecture has 2.8T parameters.

Merged file size is 446,102,562,112 bytes. Its SHA-256 is `13df72e366006fbc44a64dd3d72448cd7174862bc08b1e13b267b466782fb4fb`.

## How close are the predictions?

Each column measures mean KL divergence from the same full-model reference on held-out text, in nats per token. Lower is closer. Top-token agreement is the percentage of positions where the build and reference predict the same most likely token.

| Text family | Fairforth | IQ1_S | REAP80 mask | Top-token agreement, Fairforth / IQ1_S |
|---|---:|---:|---:|---:|
| Math | 0.178 | 0.379 | 1.205 | 87.6% / 81.5% |
| Tools | 0.419 | 0.713 | 1.489 | 80.8% / 75.1% |
| Code | 0.167 | 0.246 | 0.970 | 89.3% / 87.4% |
| Chat | 0.228 | 0.286 | 1.805 | 82.4% / 82.1% |
| Prose | 0.274 | 0.268 | 3.579 | 80.7% / 81.1% |
| Long documents | 0.310 | 0.296 | 2.553 | 79.9% / 80.6% |
| Agent sessions, 16k tokens | 2.682 | 2.849 | 3.896 | 55.1% / 51.4% |

**Tools** measures next-token predictions on held-out tool-related text. No tools were executed. **Agent sessions** measures predictions on transcripts. No agent tasks were scored.

- The prespecified goal was lower divergence than IQ1_S in every family at 95% confidence. Fairforth passed on math, tools, code and agent sessions. The chat estimate was inconclusive. Prose and long documents favored IQ1_S.
- IQ1_S is KarLexAI’s 592.7 GB build. The REAP80-code comparison applies its expert mask to the original experts. It does not measure the published 322–350 GB files directly. We have no matched IQ2_XSS comparison.
- Two runs of the original model differed by about 0.04 nats/token on short texts and 1.77 on 16k agent sessions, with 64.7% top-token agreement on the latter. Interpret the agent row cautiously.
- The evaluation used NVIDIA A40 GPUs. Some chat markup was unfamiliar to the model. The role token after a message opener cost 11–25 nats in every family containing one. Comparing other KL tables requires matching the text, formatting, tokenizer, reference precision and averaging.

## Memory, disk and speed

| Quantity | Evidence |
|---|---|
| Original run | Joined file, A40, 2 TB host RAM, about 28 GB VRAM, 16,384-token context |
| Weight size | 415.47 GiB. A 512 GiB host has 96.53 GiB left before the OS, KV cache and runtime buffers |
| Metal loader | About 419.5 GiB of available working set for the initial check. Peak use may be higher |
| Disk | 446.11 GB for the parts or 892.21 GB for parts plus merged file, before temporary space |
| Download | Ideally 59 minutes at 1 Gbps or 9 h 55 min at 100 Mbps |
| Startup | Verifying 395 GB of experts took 26 seconds with a warm disk cache. Full cold and warm startup times remain unmeasured |

Uniform routing of 16 out of 896 experts per layer implies about 7.06 GB of routed data per generated token. At 24 GB/s, transferring all of it over PCIe would take about 294 ms, or 147 ms if half the bytes are already in VRAM. This calculation excludes compute, attention and transfer overlap. It does not apply to unified memory. **End-to-end tokens per second remain unmeasured.**

## Experiments for the next revision

Across 12 new experts, the proposed 446 GB revision reduced mean matrix error 7.43% but increased output error 2.75% on projected embedding inputs. We’re keeping the published weights. The 710 GB design reduced that output error 0.68% versus the first 710 prototype. These isolated tests bypass attention and routing. They cannot establish better task accuracy or speed. [Methods, regressions and raw results](https://github.com/maximilian-kornstein/fairforth-k31-engine/blob/main/pro/README.md#results-on-separate-samples)

## Help test the preview

After verifying the weights, stop any running server and run `python3 trial.py reports/first weights --model fairforth-446` from the Linux kit. It starts a server, checks short generations, measures prompt and generation rates and shuts down. The [testing guide](https://github.com/maximilian-kornstein/fairforth-k31-engine/blob/main/TESTING.md) covers five live tool cases, GSM8K and 32k/64k retrieval probes. Those longer contexts remain unverified.

Please include the hardware, memory limit, engine and weight revisions, settings, peak RAM and VRAM, and whether you used the parts or merged file. A failure with the first error is useful. Remove private paths and credentials before posting.

## License and attribution

This is an independent compressed derivative of [Moonshot AI’s Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro). Moonshot AI has not reviewed or endorsed it. Copyright © 2026 Moonshot AI. The [Kimi K3.1-Pro License](https://huggingface.co/maxkornstein/Fairforth-K3.1/blob/main/LICENSE) applies, including the commercial licensing and display provisions in sections 2–4.
