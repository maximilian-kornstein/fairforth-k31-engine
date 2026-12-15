# Validate Fairforth 710

**Start with the small CUDA test.** You can check the new code before downloading full weights. The [local sample results](results/quality-710/README.md) support a full-model test. All five release targets are still open.

## 1. Small checks

Use Linux, Python 3.12, GCC 13+, CMake, Git, curl and a compatible CUDA toolkit. Run from a fresh checkout of `perf/prefill-710`. The examples use one Blackwell GPU. Change 120 to 86 for an A40. Build both encoders on the CPU that will run them. The sample commands fetch about 50 MB of model data plus the test datasets and dependencies.

```bash
python3 -m venv .validation/venv
source .validation/venv/bin/activate
python -m pip install -r validation/requirements.txt
python -m validation.prepare
python -m unittest discover -s tests
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0
./pro/prepare.sh --refine
python pro/bench710.py --download > bench-local.json
python tests/smoke710.py --refine
CUDA_ARCHS=120 ./build.sh
python tests/cuda/check.py > cuda446.json
python tests/cuda/check.py --candidate > cuda710.json
python tests/cuda/check.py --refine > cuda710-refined.json
```

Stop on any error. Each CUDA report should contain 12 output matches between the original and grouped paths. Record the GPU, CPU, driver, memory limit, storage, commit and library versions. Run the [published 446 prefill comparison](PREFILL-710.md#3-measure-the-published-446-gb-model) first. Keep tiling off for primary quality measurements.

## 2. Assemble one candidate

Use the [pinned source files and disk plan](PREFILL-710.md#4-prepare-the-full-710-candidate). Budget about 3.37 TB plus overhead, excluding the separate KL reference and competitor. The full build uses a CPU. Time one bank before scheduling the rest. Keep inputs and binaries fixed when resuming.

The commands below select the refined search for this quality experiment. For the faster baseline use `.pro/encode` and a separate empty work directory. Never mix encoder versions in one build.

```bash
work=.pro/signed710
python pro/candidate710.py plan weights "$work"
python pro/candidate710.py build weights "$work" --source original --encoder .pro/refine
python pro/candidate710.py verify weights "$work"
export FF="$work/output/Fairforth-K31-710-candidate-00001-of-00011.gguf"
export SERVER=llama.cpp/build/bin/llama-server
```

Repeat the build command to resume. The 710 RAM and VRAM requirements remain unmeasured. The 446 reached about 785 GiB RSS. File size alone cannot establish whether a particular machine will fit.

## 3. Speed, tools and long context

Use fresh report directories. Keep the same context, batch, hardware and settings across models. Run these commands one at a time. The first compares baseline, grouped and repeat baseline with uncached pp512 and tg128. The second adds a pp2048 sweep. The other commands use the engine default.

```bash
python prefill.py reports/speed710 "$FF" --server "$SERVER"
python prefill.py reports/long-prefill710 "$FF" --server "$SERVER" --prompt-tokens 2048 --sweep
python trial.py reports/tools710 "$FF" --server "$SERVER" --model ff710 --tests tools
python trial.py reports/128k "$FF" --server "$SERVER" --model ff710 --ctx 131072 --tests chain context
python trial.py reports/256k "$FF" --server "$SERVER" --model ff710 --ctx 262144 --tests chain context
```

Repeat with the first published 446 shard and distinct labels and directories. For the prior A40 configuration use `--batch 16 --shared-cpu` and skip the sweep. Check memory before increasing context. Do not assume the 710 fits the A40 configuration.

**What a long-context pass means.** Weight quantization changes stored parameters. It does not remove alternating input words. A client can summarize old messages or a server can truncate a prompt. The direct tests disable context shift, check the actual server slot and reject cached, truncated or short prompts. At 128K the expected prompt is 131,008 tokens, with 64 positions reserved. A processed token count alone does not establish comprehension.

- `chain` requires following a project to a folder, a box and a receipt among unrelated records. The three links are spread across the prompt.
- `context` looks for one code at 10%, 50% and 90% depth in separate runs. Report exact first-line success separately from substring matches. Check peak RSS, swap, device memory, time and tokens/s in the session and individual reports.
- Each context size costs four near-full prefills with both tests. At an assumed 15 tokens/s, 128K takes about 9.7 hours for the four prompts alone. Run `--tests chain` first if time is tight. The runner also accepts 524288 and 1048576. The [upstream configuration](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/main/config.json) lists 1,048,576 positions. No new long-context result is claimed here.

## 4. Matched quality comparison

Use the verified first shard of KarLexAI KLX-IQ2_XXS for `KLX`. For `MX` use a lossless GGUF of the original Moonshot MXFP4 model with matching token IDs. Original safetensors are inputs to the encoder and cannot be passed directly to llama-perplexity. A separate machine can generate the reference. Transfer the logits and their JSON sidecar together.

```bash
: "${MX:?Set MX to the original lossless GGUF}" "${KLX:?Set KLX to KLX-IQ2_XXS}"
python -m validation.kl reference "$MX" reports/reference.bin --label moonshot-mxfp4 --cpu-moe
python -m validation.kl score "$KLX" reports/reference.bin --label klx710 --cpu-moe --output reports/klx710/kl.json
python -m validation.kl score "$FF" reports/reference.bin --label ff710 --output reports/ff710/kl.json
```

The default is eight 4,096-token chunks of WikiText-2 test data. llama-perplexity scores 2,047 positions per chunk. Allow about 5.4 GB for the logits. The runner checks the vocabulary order, corpus, binary format and reference digest. Verify the reference model's provenance separately. Use a common binary for both scores and report placement differences.

### Use the same prompt on both models

The first GGUF shards of [Fairforth](https://huggingface.co/maxkornstein/Fairforth-K3.1/tree/d76b8a7015b32d186adf1753cc6931cf36ab4db1) and [KLX-IQ2_XXS](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF/tree/0f362b9a0f7072f21571972189142a9ad219811b/KLX-IQ2_XXS) have the same 163,840 token IDs in the same order. Both declare 1,048,576 context positions. The chat templates differ in support for medium thinking effort. The candidate inherits Fairforth's template. Use it for both task runs with the default maximum thinking effort.

Extract the verified template once from the first Fairforth shard. If using different machines, copy `.validation/kimi.jinja` to the same location in the other checkout. The suite checks the active template and a rendered test prompt before generation. Use fresh report directories for this protocol.

```bash
python -m validation.template "$FF"
export GGML_CUDA_F32_EXACT=1
common=(--host 127.0.0.1 --port 8080 --jinja --chat-template-file .validation/kimi.jinja
        --reasoning-format deepseek -c 98304 -np 1 -b 128 -ub 128 -ngl 99 --no-context-shift)
"$SERVER" -m "$FF" --alias ff710 "${common[@]}"
```

After the Fairforth task run, stop that server. In the same Bash session launch KarLex and run the client below again with `name=klx710`. Omit `--cpu-moe` if using GPU-resident standard experts. Record placement differences.

```bash
"$SERVER" -m "$KLX" --alias klx710 "${common[@]}" --cpu-moe
```

In another terminal at the engine root, use the matching alias. The smoke run checks transport with short completions. Matched evaluation may take days. Repeat the command to resume after the last completed question.

```bash
source .validation/venv/bin/activate
name=ff710
python -m validation.suite "reports/smoke-$name" --model "$name" --size smoke
python -m validation.suite "reports/$name" --model "$name" --size matched
python -m validation.scorecard reports/ff710 reports/klx710
```

| Metric | Target |
|---|---:|
| Mean KL at 4K | <0.065 |
| Top-token agreement | >91% |
| AIME 2025 | ≥25/30 |
| MATH-500 fixed subset | ≥94/100 |
| IFEval strict prompt-level subset | ≥95/100 |

The suite uses temperature 1, top-p 0.95, top-k and min-p disabled, seed 42. Math tasks allow 81,920 output tokens. IFEval allows 32,768. Cutoffs and missing final answers count as wrong. Math requires a boxed final answer. IFEval uses Google's strict grader. For complete splits use `--size full` in new directories on both models.

The [KarLexAI report](https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF/blob/main/BENCHMARKS.md) uses KLX-IQ1_S for task scores and reports KL for multiple sizes. Its exact held-out text and question selections are unavailable here. Our samples are selected by a fixed hash. Compare matched runs and disclose the dataset sizes. The scorecard separates crossing the targets from finishing ahead on all five measures. Small differences can be sampling noise.

## What to return

Share the JSON reports, build and hardware details, failures and exact flags after checking for sensitive paths. Keep raw logits, model files and private logs local. Do not merge or post performance claims until the results have been reviewed.
