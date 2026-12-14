# Fairforth K3.1 engine

Run [Fairforth K3.1](https://huggingface.co/maxkornstein/Fairforth-K3.1), a 446 GB compression of Moonshot AI’s Kimi K3.1 Pro. This patch adds a decoder for the custom TVM10 expert records that stock llama.cpp, Ollama and LM Studio cannot load.

[Preview downloads](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/tag/engine-preview-1) · [Hardware planner](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/download/engine-preview-1/Fairforth-planner.html) · [Benchmarks and feedback](TESTING.md) · [446 and 710 GB experiments](pro/README.md)

**The weights are unchanged.** This preview adds an Apple Silicon test, prebuilt Linux tools, a Docker build and direct loading of the published shards. Save the planner as an HTML file and open it locally to estimate disk, memory and transfer time.

**Testing the next builds** — [Run a 21.8 MB CPU sample](pro/README.md) or [measure the published model](TESTING.md#compare-local-checkpoints). Both new layouts are experimental. The [independent validation checklist](VALIDATE.md) separates quality probes from full-model results.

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

## Run

Use `./run.sh --check weights` for a quick size check. The full `--verify` pass hashes all 446 GB. The example above uses one slot, 4,096 context and small batches. Without overrides the launcher uses a 16,384-token context, batches and microbatches of 2,048, Jinja and `GGML_CUDA_F32_EXACT=1`.

To measure speed and check generation with one command, stop any running server and use `python3 trial.py reports/first weights --model fairforth-446`. The runner starts and stops its own server. See [TESTING.md](TESTING.md) for tools, GSM8K and retrieval tests.

### Merged fallback

If you already have the original merged file, use `./run.sh --verify k31.gguf && ./run.sh k31.gguf`. If direct loading fails and you have another 446.11 GB of space, keep the first error and try the original route. In the binary kit use `bin=./bin` instead of the source build directory.

```bash
bin=./llama.cpp/build/bin
LD_LIBRARY_PATH="$bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" "$bin/llama-gguf-split" --merge weights/Kimi-K3.1-Pro-B450-mmA-TVM10-00001-of-00011.gguf k31.gguf
./run.sh --verify k31.gguf && ./run.sh k31.gguf
```

See [TESTING.md](TESTING.md) for a comparison that checks 48 token IDs and their top-five log probabilities.

## Build

Use Git, CMake and a C++ toolchain. Linux builds also require CUDA 12.4 or newer and a compatible driver. The scripts fetch llama.cpp at `7fce5439fe451cd48340b112ec37d2befe02c776` and apply `k31-engine.patch`. Both build the server, bench and split tools. Set `JOBS` to change the default four workers.

```bash
CUDA_ARCHS=86 ./build.sh          # A40
CUDA_ARCHS=70 ./build.sh          # V100, CUDA 12.4–12.9
./build.sh                        # sm_120, CUDA 12.8+
./build-mac.sh                    # Apple Silicon, experimental
```

### V100

Use a 32 GB V100 and a driver with Volta support. CUDA 13 dropped this architecture. The engine selects compatible attention and matrix kernels and ignores `GGML_F5T_I8`. Fewer cached experts and PCIe 3.0 can increase transfer time. Try smaller `-ub` or `-c` values if startup runs out of memory. A 16 GB V100 is unlikely to fit. Only compilation has been checked for V100.

## Apple Silicon full-model experiment

For developers who already have the joined file or all 11 verified parts, start with a single slot, short context and small batches. Run this only after all nine Metal comparisons pass. From the extracted mac-preview directory, use `./bin/llama-server` in place of the source build path below. Metal must have roughly 419.5 GiB of free working set for the loader check alone. Installed RAM and available Metal memory differ. Leave system memory settings unchanged and stop on memory pressure or sustained swap growth.

```bash
key=$(shasum -a 256 k31-engine.patch | cut -c1-12)
".mac/$key/build/bin/llama-server" -m k31.gguf -ngl 99 -fit off -np 1 -c 4096 -b 128 -ub 128 --jinja
```

For the experimental direct path, replace `k31.gguf` with the path to `Kimi-K3.1-Pro-B450-mmA-TVM10-00001-of-00011.gguf` and keep every other part beside it. The original CUDA build streams selected experts to VRAM. This Metal preview keeps the expert banks resident and uses the generic rotation and product kernels for both prompt processing and generation. This first implementation prioritizes checking numerical output. There is no measured Mac speed yet.

## Evidence and limits

| Check | Result |
|---|---|
| Original merged model | A40 inference at 16,384 context on a 2 TB host |
| Published parts | CPU loader read the indexes and masks up to a deliberately limited host allocation |
| Split versus merged | A small control model matched all 48 generated IDs and ranked top-five log probabilities on CPU. Fairforth parity is still open |
| Apple Silicon preview | Built for macOS 15 arm64. The server version check passed. Metal products and generation need volunteer tests |
| Linux preview | CUDA 12.8 sm_86 binaries built. The CPU smoke test used a driver stub. The package excludes it. GPU generation remains unverified |
| 446 and 710 GB candidates | [Per-expert results and regressions](pro/README.md). Neither candidate has a complete checkpoint or a task score |

The CUDA path keeps routed experts in host RAM and streams selected records to VRAM. Please include host memory and PCIe details with results. We still need measurements for 512 GB fit, multi-GPU use, longer contexts, end-to-end speed and live tool calls.

## License

The engine patch uses the MIT license, as does llama.cpp. The [model license](https://huggingface.co/maxkornstein/Fairforth-K3.1/blob/main/LICENSE) applies to the weights and samples.
