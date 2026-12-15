# Fairforth K3.1 engine

**Validation branch** · [446 speed pilot](SPEED-PILOT.md) · [Run the small checks and full benchmarks](HARDWARE.md) · [Local 710 results](results/quality-710/README.md)

Run [Fairforth K3.1](https://huggingface.co/maxkornstein/Fairforth-K3.1), a 446 GB compression of Moonshot AI’s Kimi K3.1 Pro. This patch adds a decoder for the custom TVM10 expert records that stock llama.cpp, Ollama and LM Studio cannot load.

[Preview downloads](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/tag/engine-preview-1) · [Hardware planner](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/download/engine-preview-1/Fairforth-planner.html) · [Benchmarks and feedback](TESTING.md) · [446 and 710 GB experiments](pro/README.md)

**[Connect Ollama or LM Studio](compat/README.md)** to the running Fairforth server, or check the stock llama.cpp conversion of two experts on CPU with 14.64 MB of model data. Stock llama.cpp cannot load the published files.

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

The [single A40 test](results/2026-12-14-independent-validation/RESULTS.md) reached 1.12 tokens/s at 4,096 context and peaked at 785.3 GiB process RSS. Allow extra host RAM. A 512 GB machine remains unverified. For native Linux, see the [sm_86 requirements](https://github.com/maximilian-kornstein/fairforth-k31-engine/blob/main/release/QUICKSTART.md). Install the Hugging Face CLI and use a CUDA 12.8 compatible driver.

Run from the directory containing the Linux binaries archive and checksum. The helper downloads CUDA libraries from NVIDIA. Omit `&& ./release/fetch-runtime.sh` if CUDA 12.8 and cuBLAS are installed.

```bash
sha256sum -c Fairforth-sm86.tar.gz.sha256 && tar -xzf Fairforth-sm86.tar.gz && cd Fairforth-sm86 && sha256sum -c SHA256SUMS && ./release/fetch-runtime.sh
hf download maxkornstein/Fairforth-K3.1 --revision d76b8a7015b32d186adf1753cc6931cf36ab4db1 --include 'Kimi-K3.1-Pro-B450-mmA-TVM10-*-of-00011.gguf' --local-dir weights
./run.sh --verify weights && CUDA_VISIBLE_DEVICES=0 ./run.sh weights -c 4096 -b 16 -ub 16 -ot 'ffn_(gate|up|down)_shexp=CPU'
```

The server listens at `http://127.0.0.1:8080`. The engine reads all 11 parts directly. The A40 run needed shared experts on the CPU and batch 16. Batch 128 failed on that card.

## Run

Use `./run.sh --check weights` for a quick size check. The full `--verify` pass hashes all 446 GB. The example above uses one slot, 4,096 context and small batches. Without overrides the launcher uses a 16,384-token context, batches and microbatches of 2,048, Jinja and `GGML_CUDA_F32_EXACT=1`.

With the server running, measure speed from another terminal using `python3 field_test.py speed --rig "A40 48GB" > report-speed.json`. See [TESTING.md](TESTING.md) for tools, GSM8K and retrieval tests.

### Merged fallback

Prefer the original 11 parts. The split utility produces a different file size and hash from the published joined file, so `run.sh` rejects its output. If you already have the original joined file, use `./run.sh --verify k31.gguf` and substitute `k31.gguf` for the directory in the launch command.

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
| Published parts | Generated replies on an A40 and an RTX PRO 6000 |
| Split versus merged | All 48 generated token IDs and top log probabilities matched on both tested GPUs |
| Apple Silicon preview | Built for macOS 15 arm64. The server version check passed. Metal products and generation need volunteer tests |
| Linux preview | The sm_86 release kit generated on a single A40 using the settings above |
| 446 and 710 GB candidates | [Per-expert results and regressions](pro/README.md). Neither candidate has a complete checkpoint or a task score |

The CUDA path keeps routed experts in host RAM and streams selected records to VRAM. Please include host memory and PCIe details with results. See [measured speed, long-context retrieval and tool calls](results/2026-12-14-independent-validation/RESULTS.md). We welcome 512 GB and multi-GPU tests.

## License

The engine patch uses the MIT license, as does llama.cpp. The [model license](https://huggingface.co/maxkornstein/Fairforth-K3.1/blob/main/LICENSE) applies to the weights and samples.
