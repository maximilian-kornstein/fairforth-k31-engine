# Local validation results

| Check | Result |
|---|---|
| CPU encoding, six matrices | 13.33 s reference, 4.91 s AVX-512, **2.72×** |
| Record parity | All six byte-identical across three trials per encoder |
| Miniature GGUF | 16,409,024 bytes, three banks, recovered interrupted rename and rejected corrupted output |
| Loader checks | Six original and six candidate records passed the host record validator |
| CUDA compilation | TVM10 translation unit compiled for sm_86 and sm_120. Host pool and probe translation units compiled separately |
| Full inference and task quality | Pending hardware and full weights |

[Timing data and hashes](bench.json) · [Recovery result](smoke.json) · [Reproduce](../../PREFILL-710.md)

Intel Xeon Platinum 8573C, four CPU quota, four OpenMP threads, GCC 14.2 on Linux. The benchmark sums six per-matrix median wall times with alternating run order. It includes encoder process startup and local file I/O. Experts 4/297 and 18/887 cover both original widths. This sample measures CPU build performance only.

The CUDA compile used a local CUDA 12.8 toolkit with matching exception declarations for four glibc math functions. The repository does not modify toolkits. No GPU was available to link and run the complete server here. The 710 layout projection came from pinned GGUF indexes. The miniature file uses a synthetic directory with real matrix payloads.

## Findings and next tests

- The TVM10 prompt path dispatched each token separately. Setting `GGML_F5T_TVM_TILE=16` groups contiguous 16-route K3.1 inputs with pinned chunk splits. At 128 eligible tokens the rotate, chunk and reduction stages issue 24 core launches instead of 384 per projection and shape class. This count excludes other kernels. Measure actual speed on hardware.
- Prefetch can add router work on single-token calls. Try `LLAMA_F5VB_PF_MIN_TOKENS=2` to skip that work on decode. Use the new traffic counters to check whether demand misses rise. Default behavior is unchanged.
- The previous builder reread large source shards for each projection. The new command verifies each source once and checks file identity before reuse. Assembly records the expected digest before rename, allowing recovery of completed output after interruption.
- The previous speed comparison could pair different prompts. The runner now records both batch sizes and prompt and generation hashes. The A40 guide uses the previously successful shared-expert placement and batch size.
- Remaining work includes profiling memory transfers versus compute, testing real routed activations, and measuring end-to-end task quality. A full 710 checkpoint has yet to be assembled.
