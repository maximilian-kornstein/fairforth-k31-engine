# Fairforth compatibility kit

**Already have the 446 GB model?** Keep the original files. Use the Fairforth server for inference and connect your preferred client below. Neither client needs a second copy. The original TVM10 files still require the Fairforth engine.

**No 446 GB setup?** [Check the stock llama.cpp conversion of two experts](#stock-llamacpp) on a CPU with 14.64 MB of model data. No GPU required. This check does not run the model.

## Start the server

Use the [Linux quickstart](../README.md#linux-quickstart-for-an-a40) to install the engine and verify all 11 shards. The source kit contains no weights or prebuilt runtime. From the engine directory, use the settings that worked on one 48 GB A40.

```bash
CUDA_VISIBLE_DEVICES=0 ./run.sh weights -c 4096 -b 16 -ub 16 -ot 'ffn_(gate|up|down)_shexp=CPU'
```

The [previous A40 test](../results/2026-12-14-independent-validation/RESULTS.md) measured 785.3 GiB peak process RSS. Plan for extra host memory. Wait for `curl -fsS http://127.0.0.1:8080/health` to succeed. Keep the server running. Run the client commands from the extracted source kit root on the same computer.

## Ollama CLI

With Python 3.10+ and Ollama installed, start the bridge in a second terminal.

```bash
python3 compat/ollama_bridge.py
```

In another terminal, run a prompt.

```bash
OLLAMA_HOST=http://127.0.0.1:11435 ollama run fairforth:446 "Explain sparse MoE in two sentences."
```

This setting affects one command. Your usual Ollama service stays on its own port. Use the same prefix with `ollama list` or `ollama show fairforth:446`. Stop the bridge with Ctrl+C. Stop the Fairforth server separately to release memory.

- The bridge accepts local, non-browser clients. It translates text chat, generation, JSON formats, and common sampling options. Tool requests wait for complete arguments. Tools run in the client.
- Closing the client, for example with Ctrl+C, cancels the request on the server, even while it is still reading a long prompt.
- The model ID derives from the release manifest. Use `./run.sh --verify weights` to validate the actual files. Configure context and GPU settings on the server.
- `ollama ps` shows the server's context size. Its processor column cannot see GPU use, and `ollama stop` cannot unload the model.
- Model pull, import, deletion, images and embeddings are outside the bridge. Restart it if the server changes.

## LM Studio

With LM Studio open, its `lms` command available, and Node.js 22+ installed, start the local generator.

```bash
cd compat/lmstudio
npm ci --ignore-scripts
lms dev
```

Keep that terminal running. Enable **fairforth-local** as a generator in a new text chat. Disable other tools and attachments. The plugin streams from the server listening on 127.0.0.1 port 8080. Check which model is loaded before sending a message. The plugin uses server sampling defaults. You can run `npm test` to check the SDK integration separately.

**Client test coverage.** On Linux, with a CPU build of this engine serving a small control model, the following clients streamed replies through these adapters:

- Ollama CLI 0.40.22: `list`, `show`, `ps` and `run`.
- The ollama Python client 0.6.5: a tool call and its follow-up.
- The LM Studio SDK 2.1.0 generator.

The LM Studio desktop interface and both clients with the full 446 GB model still need a tester. Neither path provides native GGUF import. [Test details](../results/2026-12-15-client-compatibility/RESULTS.md)

## Stock llama.cpp

The exporter reconstructs each routed expert from TVM10, restores masked positions and uses standard GGML packing. It copies the remaining tensors unchanged. For the CPU check use Linux x86-64, Git, curl, CMake, a C++17 compiler, Python 3.10+ and NumPy. The build fetches [pinned upstream llama.cpp](https://github.com/ggml-org/llama.cpp/tree/ca09e073df9866eed711ddaa029a3d1dd7ca34d0) into `.pro/stock`, separate from the Fairforth fork.

```bash
bash compat/stock/prepare.sh
python3 compat/stock/sample.py --download
python3 compat/stock/check_layout.py --download
```

The sample checks six hashed records from [the published weights](https://huggingface.co/maxkornstein/Fairforth-K3.1/tree/d76b8a7015b32d186adf1753cc6931cf36ab4db1). The layout check downloads another 7.14 MB of headers. It uses temporary sparse files and the stock loader in metadata-only mode to verify all 276 expert banks across 11 parts. All five layouts passed on Linux. No complete converted checkpoint was generated or run.

### How much does conversion change the output?

| Expert format | Planned output on disk | Layer 4, expert 297 | Layer 18, expert 887 |
|---|---:|---:|---:|
| F16 | 5,496 GB | 0.033% | 0.035% |
| Q8_0 | 2,943 GB | 1.38% | 1.48% |
| Q4_0 | 1,582 GB | 13.56% | 14.58% |
| Q2_K | 944 GB | 46.63% | 50.58% |
| Q1_0 | 433 GB | 84.99% | 85.39% |

Lower is closer. Each percentage measures relative L2 error against the same published expert decoded in NumPy. We used 64 fixed synthetic inputs, stock GGML CPU routed matrix products and NumPy SiTU between projections. The values include CPU kernel rounding. They measure only two expert outputs. Model accuracy, memory and speed require full inference. [Raw results](stock/sample-results.jsonl)

**Recommendation.** Use the client adapters to preserve the existing weights. Q1_0 gave large errors on both samples. Q8_0 is a better candidate for a higher-fidelity compatibility test if you have the space.

### Full export for developers

Preview the output size first. This reads the directories and writes no model data.

```bash
python3 compat/stock/export.py weights --format Q8_0
```

Only run the following command if you have another 2.95 TB free for Q8_0. Keep the originals. Use a separate destination on a filesystem supporting hard links.

```bash
python3 compat/stock/export.py weights --format Q8_0 --jobs 4 --write stock-q8
```

The exporter verifies source hashes and bank indexes, writes one shard at a time, then checks the completed layout with the stock loader. After an interruption, move the unfinished `.partial` file aside and rerun. Completed shards with matching SHA-256 files are reused. Allow about 150 MiB of working memory per worker plus the indexes. Load the first output shard with the pinned upstream build and keep all eleven together.

## Feedback

Include your OS, hardware, client version, command, whether a reply streamed and any first error. For export tests include the format and sample output. Remove prompts, personal paths and secrets before sharing.
