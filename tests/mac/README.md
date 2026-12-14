# Test Apple Silicon without the 446 GB download

For the [prebuilt macOS 15 arm64 package](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/tag/engine-preview-1), verify the checksum, extract it, enter `mac-preview` and run `./test-mac.sh`. It does not need a compiler.

## Build the tests from source

Use a native arm64 terminal with Xcode Command Line Tools. The standalone check only requires Git and the compiler. For all nine engine comparisons, install CMake as well.

```bash
git clone --depth 1 --branch engine-preview-1 https://github.com/maximilian-kornstein/fairforth-k31-engine.git
cd fairforth-k31-engine
./tests/mac/check.sh
```

Run `./build-mac.sh` from the same directory to compile the full engine and compare its matrix products. The test reuses any previously verified records.

| Command | What it exercises |
|---|---|
| `./test-mac.sh` | In an extracted arm64 build artifact, runs the included probe and fetches only the 14.7 MB sample. No compilation needed |
| `./tests/mac/check.sh` | Checksums, record parser, serial CPU and packet decoders, plus the standalone Metal decoder on macOS |
| `./build-mac.sh` | Builds the server, bench and merge tools. Runs the checks above and compares the engine's actual Metal matrix products with a CPU reference |
| `COMPILE_ONLY=1 ./build-mac.sh` | Build and version check only. This does not validate shader execution |

The full build fetches the pinned llama.cpp revision. The standalone check extracts three files directly from the included patch. Both the standalone check and precompiled probe need only six model ranges. The tests request 14,724,288 bytes of model data across six bounded HTTP ranges. They require HTTP 206 and verify SHA-256 before using cached data. The [model licence](https://huggingface.co/maxkornstein/Fairforth-K3.1/blob/main/LICENSE) applies. The default cache is `~/.cache/fairforth-k31/d76b8a7`. Override with `FAIRFORTH_CACHE`. To reuse an already patched checkout for the standalone test, set `LLAMA_SRC`.

## Read the output

1. The three prefixes of shard 1 include all 896 slot indexes and masks for layer 1. The test checks consistency across gate, up and down and validates both compact expert 0 and full-width expert 21. Their record digests match the published manifest at revision `d76b8a7015b32d186adf1753cc6931cf36ab4db1`.
2. The serial decoder walks each bit in order. The packet decoder extracts several bits per step. They must match exactly across 60,555,264 unscaled half values. On Mac, the standalone Metal code must match the host too. The host also compiles the Metal dot-product arithmetic as C++ and checks its lane sums against decoded values. The six samples cover table classes 2–6. Class 1 still needs independent coverage.
3. The full build test constructs a small in-memory bank with compact, full and absent routes. It runs 1, 2 and 45 tokens per projection. The last run crosses the 128-row scratch boundary. Look for nine lines starting with **Metal tokens**. Each checks finite results, exact zero padding and relative L2 error at most 0.0001 against a scalar reference with double-precision accumulation. A missing Metal device fails the test.

The matrix test uses the production GGML dispatch and kernels. It constructs bank storage directly, so it does not test the full model loader, attention, memory fit or text generation. The initial Metal implementation deliberately uses the same generic product path for prefill and decode. Expect performance work after correctness testing.

Please report the command, chip, unified memory, macOS and Xcode versions, recommended working set and the last output lines. A compile failure is useful too. Review paths and remove private details before posting. No reports are uploaded.
