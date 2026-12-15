# Fairforth community tests

**Apple Silicon owners** can test the [14.7 MB sample](tests/mac/README.md) before downloading any complete shard. The server tests below require the full model. The automated runner starts its own server.

## Compare local checkpoints

Use the latest repository scripts with the patched server. The original preview archive predates `paired.py`. Provide the first file of each complete, verified split or a merged file. Run `./run.sh --verify weights` for the published parts and check the generated SHA256SUMS for each candidate. Replace the example paths below with real files. Only the original 446 is available for download.

```bash
python3 paired.py reports/pair --server bin/llama-server \
  --model published=weights/Kimi-K3.1-Pro-B450-mmA-TVM10-00001-of-00011.gguf \
  --model candidate710=out710/Fairforth-K31-710-candidate-00001-of-00011.gguf \
  --ctx 4096 --tests speed tools gsm8k --dataset test.jsonl --count 20
```

Use the pinned GSM8K file below or omit `gsm8k` until it is available. Add a third `--model LABEL=FILE` to include another checkpoint. The first label is the reference. The runner starts one server at a time with matched flags and saves per-model results plus `comparison.json`. It leaves the comparison incomplete on failure. Change the output directory for each trial. Repeat with the order reversed to check for cache effects. Use `--ctx 32768 --tests context` and then 65536 for retrieval. Cross-quantization differences in generated IDs are expected.

### Check CUDA prefetch on the published model

```bash
python3 paired.py reports/prefetch --server bin/llama-server \
  --model published=weights/Kimi-K3.1-Pro-B450-mmA-TVM10-00001-of-00011.gguf \
  --prefetch-check --ctx 4096
```

This opt-in experiment loads the same model four times. It tries the default router threshold 0.5, prefetch disabled, threshold 0.1 and the default again. Lower thresholds may increase useless transfers. Check `complete`, `pool_observed`, `all_parity_pass` and the per-session pool counters. Missing counters make the tuning result inconclusive. Compare all speed trials with both default runs and repeat any improvement. Do not select a faster setting that changes outputs or fails a pool check. Standard launches keep their original defaults.

## Before downloading

Open [planner.html](planner.html) in your browser for the offline calculator and a feedback template. For the command line, use Python 3.9 or newer. Use installed GiB, effective host-to-GPU GB/s, the assumed fraction of routed bytes missing from VRAM and network megabits per second.

```bash
python3 field_test.py plan --ram-gib 512 --link-gbs 24 --miss 1 --mbps 1000
```

| Planning question | Calculation |
|---|---|
| Download time at 100 Mbps, 500 Mbps or 1 Gbps | 9 h 55 min, 1 h 59 min or 59 min, ideal sustained rates |
| Direct loading preview | 446.11 GB for all 11 parts, plus temporary space |
| Parts plus joined file | 892.21 GB before build files and temporary space |
| Weight bytes alone | 415.47 GiB, leaving 96.53 GiB on a 512 GiB system before other allocations |
| Mac loader check | Roughly 419.5 GiB of free Metal working set including a 4 GiB allowance. Actual peak can be higher. Check the reported limit before full loading |
| Proposed 710 GB variant | 709.98 GB projected including 659.42 GB for routed banks. See pro/README.md in the source kit for the 142.5 MB CPU pilot. No complete checkpoint or task results |

### Why the PCIe link matters

The file has 395.54 GB of routed banks. With 16 of 896 experts selected per layer, uniform routing implies approximately 7.06 GB of routed data per generated token. This approximates record sizes from whole banks. Actual experts vary in size and frequency. The following numbers divide assumed effective bandwidth by the bytes transferred per token.

| Effective PCIe throughput | All routed bytes miss VRAM | Half miss VRAM |
|---|---:|---:|
| 12 GB/s | 1.70 tokens/s | 3.40 tokens/s |
| 24 GB/s | 3.40 tokens/s | 6.80 tokens/s |
| 48 GB/s | 6.80 tokens/s | 13.59 tokens/s |

**These are transfer-only ceilings under stated assumptions.** They omit compute, attention, scheduling, other traffic and context effects. They cannot predict actual A40, V100 or multi-GPU generation rates. They do not apply to unified memory or prompt batching. Comparing the table to a measured result requires measuring the actual bytes transferred.

## First session on a large-memory Linux host

A single NVIDIA A40 48 GB with at least 900 GiB of available host memory is a **planning target** for the published build. The [independent test](results/2026-12-14-independent-validation/RESULTS.md) peaked at 785.3 GiB of process RSS. The 900 GiB figure includes estimated headroom. Check the actual container memory limit, available disk and GPU before transferring weights. Starting from scratch requires about an hour at 1 Gbps just to transfer the parts. Try a host with local weights first. Do not use GPU VRAM alone to size this job.

After downloading the parts, use the source or Linux binary kit. Run from its root. The example assumes an A40. Adjust the label for your hardware. The launcher defaults to port 18080 under the trial runner. It starts and stops its own server. Use a new output directory for each run.

```bash
./run.sh --check weights
CUDA_VISIBLE_DEVICES=0 python3 trial.py reports/direct weights --model fairforth-446 --rig "A40 48GB" --ctx 4096 --shared-cpu --batch 16
```

For an integrity check, use `./run.sh --verify weights`. Reading the files can warm the disk cache. Record that when measuring startup. To label a known cold or warm run, add `--cache-state cold` or `--cache-state warm`. Never drop system caches on a shared host. Time to first successful /health is measured separately from generation. The default load timeout is 3,600 seconds. Increase `--load-timeout` if storage is slow.

Each session leaves a local server log, a JSON file per test and `session.json`. Inspect `complete` and each test status before scoring. Completed tests may have zero correct answers. On Linux, VmHWM is process peak resident memory observed via /proc, VmSwap is the highest sampled process swap usage, and GPU memory is sampled device-wide via nvidia-smi about once a second. These can miss peaks or include other GPU users. Missing fields mean unavailable. Record system memory, swap and other workloads separately. Review server logs for private paths before sharing.

### Direct versus merged

If you already have both layouts, run on the same hardware and settings. There is no need to create a second copy just to give feedback.

```bash
CUDA_VISIBLE_DEVICES=0 python3 trial.py reports/merged k31.gguf --model fairforth-446 --rig "A40 48GB" --ctx 4096 --shared-cpu --batch 16 --tests parity
python3 compare.py reports/merged/parity.json reports/direct/parity.json
```

The parity probe uses three fixed raw prompts, greedy decoding, seed 42 and 16 tokens each. Passing requires all generated IDs, ranked top-five token IDs and log probabilities within 0.00001. Differences need investigation. This small check cannot prove whole-model equivalence.

### More tests on the same host

Download the pinned test.jsonl below before running math. Start with one session. Extend context only after reviewing memory and stability at the previous size. Each context test starts a fresh server and sends three nearly full prompts.

```bash
python3 trial.py reports/fairforth weights --model fairforth-446 --ctx 16384 --tests tools gsm8k context --count 20
python3 trial.py reports/fairforth32 weights --model fairforth-446 --ctx 32768 --tests context
python3 trial.py reports/fairforth64 weights --model fairforth-446 --ctx 65536 --tests context
```

Use `--batch` for both batch sizes (default 128), `--ubatch` for a smaller physical microbatch, `--threads` for a fixed CPU count and `--gpu-layers` to change the default 99. For another compatible llama.cpp model, replace the weights directory with its first file and supply `--server /path/to/llama-server`. Ensure the binary can resolve its shared libraries. For a running Docker server, use the individual client commands below from the host.

## Run against a local server

Start one server slot with the [engine settings](README.md#run). For chat tests add `--jinja`. Leave the server idle while testing. In a second terminal in this folder run one command at a time. The client uses localhost port 8080 by default. Pass `--port` for another port. Replace the sample rig label with your actual hardware.

```bash
python3 field_test.py speed --rig "A40 48GB" > report-speed.json
python3 field_test.py tools --rig "A40 48GB" > report-tools.json
python3 field_test.py context --ctx 16384 > report-context.json
```

- **Speed** records three uncached server requests of 512 prompt tokens and 128 generated tokens and reports median prompt and generation rates. It rejects truncated, short and cached samples. Report these as server timings separately from llama-bench. Measure cold and warm startup independently from launch to server readiness.
- **Tools** makes five parcel lookups with exact JSON arguments and a no-call control through `/v1/chat/completions`. A valid call receives a synthetic pickup code. The follow-up must return that code. No real parcels or external functions are accessed. Report calls /5, follow-ups /5 and control pass/fail separately. An error is an incomplete run. The tool schema, task and automatic tool choice are fixed.
- **Context** checks a specific code hidden at 10%, 50% and 90% in repeated filler using raw completions. Each prompt uses the target context minus 64 tokens, reserving 63 for output and one for the server boundary. Report exact first-line and substring matches separately. To test 32k or 64k, restart with `-c 32768` or `-c 65536` and match `--ctx`. These are experiments. Retrieval alone cannot establish long-context agent quality.

### Compare math with the original and IQ2_XSS

```bash
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl -o test.jsonl
python3 field_test.py gsm8k --count 20 > report-gsm-pilot.json
```

This is a **first-20 GSM8K pilot**. Use `--count 1319` for the complete split. The script verifies the dataset hash, sends only questions with a fixed formatting instruction and scores numeric answers on a final `####` line. Truncations and formatting failures count as incorrect. The protocol uses zero-shot prompts, temperature 0, seed 42 and a 2,048-token output cap. It is a local protocol, so compare only matched runs. Use the same questions and settings on each model, and record the chat template, reasoning mode and server version. A full run can take days.

### Matched comparisons

For each compatible local chat endpoint, run the same GSM8K and tool commands using the real model ID and port. This also works with another OpenAI-compatible local server if it accepts seed, tools and the same generation parameters. A server that requires authentication or a different request schema needs its own adapter. Speed, parity and context require llama.cpp native routes.

```bash
python3 field_test.py gsm8k --count 20 --port 8081 --model original > report-original.json
python3 field_test.py gsm8k --count 20 --port 8082 --model iq2_xss > report-iq2.json
python3 compare.py report-original.json reports/fairforth/gsm8k.json
python3 compare.py report-iq2.json reports/fairforth/gsm8k.json
```

Use the same order for tools, speed and context. The first file is the reference. The comparison checks protocol and task alignment. Confirm chat templates, hardware, context, backend and reasoning settings yourself. For math, report gained and lost items as well as counts. One item changes a 20-question pilot by five percentage points. Use the entire split for public accuracy claims. The original MXFP4 checkpoint alone is about 1.56 TB and needs a compatible runtime. No comparison scores have been generated here for these models.

## Share useful feedback

Use [GitHub Issues](https://github.com/maximilian-kornstein/fairforth-k31-engine/issues) or the [model discussion](https://huggingface.co/maxkornstein/Fairforth-K3.1/discussions). Include the model revision, engine commit, server flags, OS, CPU, memory capacity and channels, GPU count, PCIe link, driver, peak RAM/VRAM, swap change and whether you used the merged file. Include failed attempts. The patch digest identifies the client checkout only. Reports remain local until you choose to share them.
