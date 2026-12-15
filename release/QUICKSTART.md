# Linux x86-64 · NVIDIA sm_86 preview

Compiled for the A40 and RTX 3090 class. Use an x86-64 CPU with AVX2, F16C, BMI2 and FMA, glibc 2.38 or newer, libstdc++ with GLIBCXX_3.4.32, libgomp1 and an NVIDIA driver compatible with CUDA 12.8 (570 or newer recommended). The Docker image supplies the Linux user libraries. The host supplies the NVIDIA driver. No V100, Mac or multi-GPU claim is implied by this package. This is an unsigned test build. The A40 configuration below generated replies with the published shards.

## Install

Download the Linux archive and its checksum from the [preview release](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/tag/engine-preview-1). Verify the download before extraction. This package includes prebuilt engine binaries. It uses your installed CUDA 12.8 libraries or can fetch them from NVIDIA. The optional helper requires curl, tar, xz and about 2 GB of temporary space. It checks both archive digests and installs the runtime and cuBLAS inside this directory. The NVIDIA license applies to those files.

```bash
sha256sum -c Fairforth-sm86.tar.gz.sha256
tar -xzf Fairforth-sm86.tar.gz && cd Fairforth-sm86
sha256sum -c SHA256SUMS
./release/fetch-runtime.sh  # skip for native use if CUDA 12.8 and cuBLAS are installed
```

## Start without a merge

Use a host with ample RAM. Peak process RSS on the A40 was 785.3 GiB. Leave additional host memory for the OS. For a new download, budget over 447 GB free just for the parts, plus space for temporary files and the runtime. If you already have the parts, point to their directory. No model data is included.

```bash
hf download maxkornstein/Fairforth-K3.1 --revision d76b8a7015b32d186adf1753cc6931cf36ab4db1 --include 'Kimi-K3.1-Pro-B450-mmA-TVM10-*-of-00011.gguf' --local-dir weights
./run.sh --verify weights && CUDA_VISIBLE_DEVICES=0 ./run.sh weights -c 4096 -b 16 -ub 16 -ot 'ffn_(gate|up|down)_shexp=CPU'
```

The optional full hash pass reads 446 GB. Use `./run.sh --check weights` for a size check only. The launcher defaults to a single slot at 16,384 tokens. Keep batch 16 and the CPU override on the A40. The server listens locally on port 8080.

## Docker

**Prebuilt image.** Download the [image](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/download/engine-preview-1/Fairforth-Docker-sm86.tar.gz) and [checksum](https://github.com/maximilian-kornstein/fairforth-k31-engine/releases/download/engine-preview-1/Fairforth-Docker-sm86.tar.gz.sha256). Run `sha256sum -c Fairforth-Docker-sm86.tar.gz.sha256 && docker load -i Fairforth-Docker-sm86.tar.gz`, then use just the `docker run` line below from the parent of your weights directory. The saved image includes CUDA user libraries.

### Optional local build

Requires NVIDIA Container Toolkit. Build from the extracted binary kit after running `./release/fetch-runtime.sh`, even if the host already has cuBLAS. This packages the binaries without compiling them. The image runs as UID 65534. Use a host UID with access to the weights and GPU if necessary. Mount all parts read-only. Keep the port bound to localhost.

```bash
docker build -t fairforth-k31:sm86-preview .
docker run --rm --gpus device=0 --user "$(id -u):$(id -g)" -p 127.0.0.1:8080:8080 -v "$PWD/weights:/weights:ro" fairforth-k31:sm86-preview /weights --host 0.0.0.0 -c 4096 -b 16 -ub 16 -ot 'ffn_(gate|up|down)_shexp=CPU'
```

For a size-only check replace everything after the image name with `--check /weights`. Use a directory of actual files. Symlinks to a cache outside the mount will not resolve.

## Build details

This preview targets sm_86 with CUDA 12.8, GCC 14.2, Debian 13 and llama.cpp commit `7fce5439fe451cd48340b112ec37d2befe02c776` plus the included patch. It enables GGML_CUDA, GGML_F5T_CUDA and GGML_F5VB_STREAM with GGML_NATIVE, LLAMA_OPENSSL and LLAMA_BUILD_UI disabled. The local CUDA 12.8 compiler headers needed matching noexcept declarations for the sinpi and cospi float and double functions with glibc 2.41. No NVIDIA driver or stub is distributed. The optional CUDA installer saves NVIDIA’s licenses in the licenses directory.

## Report a result

Run the commands in [TESTING.md](https://github.com/maximilian-kornstein/fairforth-k31-engine/blob/engine-preview-1/TESTING.md) from a second terminal. The Python tools use localhost. Send no private data. Include the actual engine and model revisions, GPU, memory, flags and whether the loader reached readiness. A failed launch with the first error line is useful.
