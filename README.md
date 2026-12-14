# Fairforth K3.1 engine

The engine for [Fairforth K3.1](https://huggingface.co/maxkornstein/Fairforth-K3.1), my 446 GB build of Moonshot AI's Kimi K3.1 Pro.

The file stores its experts in a custom format, so stock llama.cpp, Ollama and LM Studio can't load it. This repo is a patch on top of llama.cpp that can.

## What's here

- `k31-engine.patch`: all changes, against llama.cpp commit `7fce5439fe451cd48340b112ec37d2befe02c776`
- `build.sh`: fetches that commit, applies the patch, builds `llama-server` and `llama-gguf-split` with CUDA
- `LICENSE`: MIT, same as llama.cpp

## What you need

- Linux with an NVIDIA GPU. Tested on A40 (48 GB); the run used about 28 GB of VRAM. V100 (32 GB) builds too: see [V100](#v100).
- CUDA 12.4 or newer with a driver for it (550 or newer for CUDA 12.4, 570 or newer for 12.8), CMake, git. Compute capability 12.0 cards (the build default, e.g. RTX PRO 6000 Blackwell) need CUDA 12.8 or newer. For a V100: CUDA 12.4 to 12.9 (CUDA 13 cannot build for it) and a driver branch that still supports Volta (550 to 580).
- A lot of system RAM. The file lives in RAM, not VRAM: the engine keeps the always-on part on the card and streams in only the experts each token needs. I tested on a 2 TB box. It should fit in 512 GB, but I have not run that.
- The model file from Hugging Face (11 parts, 446 GB).

## Build

```
./build.sh                       # compute capability 12.0 cards (CUDA 12.8 or newer)
CUDA_ARCHS="86;120" ./build.sh   # add your card's architecture (86 = A40)
CUDA_ARCHS="86" ./build.sh       # CUDA 12.4 - 12.7: list only your own card (no 120)
CUDA_ARCHS="70" ./build.sh       # V100, with CUDA 12.4 to 12.9
```

## Run

Join the 11 parts into one file, then start the server:

```
./llama.cpp/build/bin/llama-gguf-split --merge \
  Kimi-K3.1-Pro-B450-mmA-TVM10-00001-of-00011.gguf k31.gguf

GGML_CUDA_F32_EXACT=1 ./llama.cpp/build/bin/llama-server \
  -m k31.gguf -ngl 99 -fit off -np 1 -c 16384 -b 2048 -ub 2048
```

`GGML_F5T_PDL=0` is no longer needed on cards below compute capability 9.0 (A40, V100): the engine turns programmatic dependent launch off by itself wherever the build has no sm_90 code.

My test ran from one joined file, not from the parts. Joining needs another 446 GB of disk.

## V100

The V100 (compute capability 7.0) has no cp.async, no Ampere tensor-core shapes and no programmatic dependent launch. The engine now builds for it and picks the paths it can run on its own:

- Build with `CUDA_ARCHS="70" ./build.sh` (or add 70 to your list, e.g. `"70;86"`) using CUDA 12.4 to 12.9. CUDA 13 dropped this card; `build.sh` stops with a message if `nvcc` is CUDA 13. Point `CUDACXX` at a CUDA 12 `nvcc` if both are installed.
- Run with the command above, no extra variables. On a V100 the TVM10 expert kernels, the rotate kernel and the fp32 MLA attention (`GGML_CUDA_F32_EXACT=1`) run as on the A40. The Ampere-only kernels step aside: the f16 tensor-core MLA attention and the few-row int8 matmul fall back to the stock llama.cpp kernels, and `GGML_F5T_I8` is ignored with a warning.
- Use a 32 GB card. The expert pool sizes itself to the free VRAM (85% of the free memory minus 2 GiB), so less VRAM means a smaller pool and more expert copies from RAM, not a crash. If start-up runs out of memory, lower `-ub` (smaller compute buffers) or `-c`; `LLAMA_F5VB_POOL_MB` sets the pool size by hand. A 16 GB V100 is not expected to fit.
- Speed: experts that miss the pool cross PCIe 3.0 on a V100, about half the bandwidth of an A40's PCIe 4.0, so free VRAM for the pool matters more here than on newer cards.

## Limits

- Tested only on NVIDIA A40 cards, on Linux, up to 16,384 tokens of context. The build is compile-checked with CUDA 12.4 (sm_70, sm_90) and CUDA 12.8 (sm_70); the V100 and CUDA 12.4 builds have not been run on a GPU yet.
- Speed is not measured yet. Tool calls are not tested.
- Not run on a Mac. The patch carries Metal code, but this file has never been run through it.
- The patch reproduces the source tree my test ran on, apart from some comment lines. I have not yet rebuilt from this repo on a fresh machine. If the build breaks for you, open an issue and I'll fix it.

## Licence

The patch is MIT, like llama.cpp. The model itself is under the Kimi K3.1-Pro License; see the model page.
