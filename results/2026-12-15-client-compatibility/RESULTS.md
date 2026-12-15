# Client compatibility validation, 15 December 2026

This validation tested the Ollama bridge, the LM Studio generator plugin and the stock llama.cpp conversion checks from [compat/README.md](../../compat/README.md). Everything ran on one Linux machine without a GPU and without the 446 GB weights, so no result here describes the Fairforth model itself.

## Environment

| Item | Value |
|---|---|
| Machine | Linux x86-64 container, 4 vCPUs, 15 GiB RAM, no GPU |
| Toolchain | Python 3.13.18, NumPy 2.5.3, Node.js 22.23.5, npm 10.9.9, CMake 3.28.3, GCC 13.3.0 |
| Engine | llama.cpp `7fce543` with `k31-engine.patch`, built for CPU only (`GGML_CUDA=OFF`); `llama-server` SHA-256 `43da05199ceebde2859b8762a99a36e7e60dbd7466d01e5097d07687155e96f7` |
| Control model | Qwen2.5 0.5B Instruct Q4_0 GGUF from `Qwen/Qwen2.5-0.5B-Instruct-GGUF`, SHA-256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed` |
| Server settings | `-c 32768 -np 1 --jinja -t 4`, served on 127.0.0.1 |
| Ollama CLI | 0.40.22 from the official Linux release; `ollama` binary SHA-256 `7928c23f29a3e121de99d6d7eec1d1aad675284471cb2fa77e467fd89c593228` |
| Other clients | ollama Python client 0.6.5; LM Studio SDK 2.1.0 (from `package-lock.json`) |
| Stock llama.cpp | upstream `ca09e073df9866eed711ddaa029a3d1dd7ca34d0`, built by `compat/stock/prepare.sh` in 75 s |

## Results

| Check | Result | Evidence |
|---|---|---|
| `python3 -m unittest discover -s tests` | pass | 29 tests, 0 skipped. 27 were in the preview; 2 were added for the fixes below, and the `ollama ps` check extends an existing test |
| LM Studio `npm ci --ignore-scripts && npm test` | pass | 4 passed, 1 skipped: the live test, which needs `FAIRFORTH_TEST_PORT` |
| LM Studio live SDK test (`FAIRFORTH_TEST_PORT=8090 npm test`) | pass | 5 of 5 passed, including a streamed reply from the control model |
| LM Studio cancellation | pass | New test: aborting the generator closes the HTTP stream to the server |
| `ollama list`, `ollama show control` | pass | Listed `control:latest`, 422 MB; capabilities completion and tools |
| `ollama ps` | pass after fix | It showed `Stopping...` and no context before the fix, and `Forever` and 32768 after |
| `ollama run control "…"` | pass | Streamed token by token; `--verbose` reported prompt and eval counts; piped input worked |
| `ollama stop control` | refused as documented | `400 Bad Request: stop llama-server to unload this model` |
| ollama Python client | pass, 10 of 10 checks | See the list below this table |
| Loopback restrictions | pass | `Origin` header: 403. Foreign `Host`: 403. `localhost`: 200 |
| Model identification | pass | Without `--test-model`, the bridge refused the control server: `expected Fairforth 446, check the server port` |
| Cancellation through the bridge | pass after fix | See [Fixes](#fixes) |
| `compat/stock/sample.py --download` | pass | Downloaded 14,639,424 bytes in 6 hash-checked records. All 10 rows are identical to [sample-results.jsonl](../../compat/stock/sample-results.jsonl) |
| `compat/stock/check_layout.py --download` | pass | All 5 layouts passed. Each covered 11 shards and 276 banks, using 7.14 MB of real headers in sparse files |
| Integrity checks | pass | The stock loader rejected the unconverted original shard 1 (`tensor 'blk.1.ffn_gate_exps.weight' not found`) and an empty file. A header with one flipped bit and a sample record with one flipped byte were both refused before use |
| Export resume | pass after fix | See [Fixes](#fixes) |
| LM Studio desktop with `lms dev` | **not tested** | No desktop on this machine |
| Either client with the 446 GB model | **not tested** | No weights or suitable host available |
| RTX PRO 6000 batch, microbatch and prefetch tests | **pending** | No suitable hardware was available, and no paid resources were used |

The ollama Python client checks covered:

- streamed chat;
- streamed and non-streamed generation, which gave identical text at temperature 0;
- `num_predict` 5, which returned `done_reason` length and an eval count of 5;
- JSON format and JSON-schema format, both of which parsed;
- a tool call (`{'item': 'falcon'}`) and its follow-up, which quoted the tool result;
- a tool request with `stream=True`;
- a no-call control;
- clear 404 and 400 errors for an unknown model, images and `num_ctx`.

Planned output sizes reported by the layout check:

| Format | Bytes |
|---|---:|
| Q4_0 | 1,582,100,715,520 |
| Q8_0 | 2,943,471,130,624 |
| F16 | 5,496,040,658,944 |
| Q2_K | 943,958,333,440 |
| Q1_0 | 433,444,427,776 |

No full export was run.

## Fixes

1. **The bridge kept the server busy after the client left.** llama-server sends nothing while it reads a prompt, and nothing before a reply that isn't streamed. The bridge only noticed a closed client on its next write, so the server kept working on the abandoned request.
   - **Measurement:** each prompt was fresh (uncached) and about 16,000 tokens long, and the client was killed 4 s after it started. The table shows how long the server slot stayed busy afterwards.

     | Client path | Original bridge | Fixed bridge |
     |---|---:|---:|
     | `ollama run` (streamed) | 94.4 s, until the whole prompt was read | 5.4 s |
     | `/api/chat` with tools (not streamed to the server) | 103.5 s, until the whole prompt was read and a reply generated | 4.9 s |
     | Calling llama-server directly, for comparison | 6.6 s | |

   - **Fix:** the bridge now watches the client connection and closes the server request when the client leaves. The server still finishes its current 2,048-token batch, which accounts for the remaining few seconds.
   - **Second fix in the same change:** the bridge gave up after 30 minutes of server silence. At the 15.8–16.8 tokens/s measured for long prompts on the RTX PRO 6000, a 64k prompt takes over an hour to read, so the bridge would have cancelled it. It now waits for as long as the client does.
2. **`ollama ps` showed the model as `Stopping...`**, because the bridge sent no expiry time. It now reports `Forever` and the server's context size.
3. **An interrupted export could stop with a bare `FileNotFoundError`.** This happened when the export stopped after a shard was linked into place but before its `.sha256` file was written. A rerun now explains which files to move aside.

Each fix has a test that fails on the original code.

## Prefill: hypothesis, not measured

On the RTX PRO 6000, all earlier prompt measurements used 128-token microbatches (`trial.py --batch` 128). The rates were:

- 15.1 tokens/s for pp512;
- 15.8–16.8 tokens/s for the 32k and 64k retrieval prompts.

The expert-pool counters from those long-context runs show:

- about 190–200 expert requests per prompt token;
- about 130–140 misses per prompt token.

Each miss is a host-to-GPU copy.

Each microbatch plans every expert it uses once. A larger microbatch therefore shares each request and copy among more tokens. `run.sh` defaults to 2,048-token batches and microbatches, but that setting was never measured. The next experiment is to change `-b` and `-ub` one at a time (256, 512, 1,024, 2,048). Keep the prompt, seed, context, GPU and offload fixed, and use three uncached trials each. Then repeat the prefetch comparison at the best setting. This needs the RTX PRO 6000 with the weights, so it is still pending.
