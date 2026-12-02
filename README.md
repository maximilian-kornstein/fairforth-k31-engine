# Fairforth K3.1 engine

The engine for [Fairforth K3.1](https://huggingface.co/maxkornstein/Fairforth-K3.1), my 446 GB build of Moonshot AI's Kimi K3.1 Pro.

The file stores its experts in a custom format, so stock llama.cpp, Ollama and LM Studio can't load it. This repo is a patch on top of llama.cpp that can.

## What's here

- `k31-engine.patch`: all changes, against llama.cpp commit `7fce5439fe451cd48340b112ec37d2befe02c776`
- `build.sh`: fetches that commit, applies the patch, builds `llama-server` and `llama-gguf-split` with CUDA
- `LICENSE`: MIT, same as llama.cpp

## What you need

- Linux with an NVIDIA GPU. Tested on A40 (48 GB); the run used about 28 GB of VRAM.
- CUDA 12.8 or newer, driver 570 or newer, CMake, git.
- A lot of system RAM. The file lives in RAM, not VRAM: the engine keeps the always-on part on the card and streams in only the experts each token needs. I tested on a 2 TB box. It should fit in 512 GB, but I have not run that.
- The model file from Hugging Face (11 parts, 446 GB).

## Build

```
./build.sh                       # compute capability 12.0 cards
CUDA_ARCHS="86;120" ./build.sh   # add your card's architecture (86 = A40)
```

## Run

Join the 11 parts into one file, then start the server:

```
./llama.cpp/build/bin/llama-gguf-split --merge \
  Kimi-K3.1-Pro-B450-mmA-TVM10-00001-of-00011.gguf k31.gguf

GGML_CUDA_F32_EXACT=1 ./llama.cpp/build/bin/llama-server \
  -m k31.gguf -ngl 99 -fit off -np 1 -c 16384 -b 2048 -ub 2048
```

On cards below compute capability 9.0 (an A40 is 8.6) also set `GGML_F5T_PDL=0`.

My test ran from one joined file, not from the parts. Joining needs another 446 GB of disk.

## Limits

- Tested only on NVIDIA A40 cards, on Linux, up to 16,384 tokens of context.
- Speed is not measured yet. Tool calls are not tested.
- Not run on a Mac. The patch carries Metal code, but this file has never been run through it.
- The patch reproduces the source tree my test ran on, apart from some comment lines. I have not yet rebuilt from this repo on a fresh machine. If the build breaks for you, open an issue and I'll fix it.

## Licence

The patch is MIT, like llama.cpp. The model itself is under the Kimi K3.1-Pro License; see the model page.
