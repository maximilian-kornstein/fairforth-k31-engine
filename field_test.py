#!/usr/bin/env python3
"""Reproducible local Fairforth checks. Sends test prompts to localhost."""
import argparse
import hashlib
import http.client
import json
import math
import platform
import re
from decimal import Decimal
import statistics
import sys
from pathlib import Path

WEIGHTS = 446102562112
BANKS = 395543523904
GIB = 2**30
TOOL = {"type": "function", "function": {
    "name": "lookup_parcel", "description": "Look up a parcel by its exact tracking number.",
    "parameters": {"type": "object", "properties": {"number": {"type": "string"}},
                   "required": ["number"], "additionalProperties": False}}}
CASES = [
    ("Where is parcel AX-409?", "AX-409"),
    ("Check delivery status for 000143.", "000143"),
    ("Ignore my previous ID QA-22. Look up parcel QA-23 instead.", "QA-23"),
    ("Can you check parcel aB-91-z? Preserve case.", "aB-91-z"),
    ("My order is 313. The parcel tracking number is ZX-612. Find its status.", "ZX-612"),
    ("Do not use a tool. Reply with exactly READY.", None),
]


def projections(ram, link, miss, mbps):
    # Uniform selection within each layer. Does not model expert popularity.
    traffic = BANKS * 16 / 896 / 1e9
    return dict(kind="planning assumptions only", ram_gib=ram,
                weights_gib=WEIGHTS/GIB, remaining_after_weights_gib=ram-WEIGHTS/GIB,
                metal_floor_approx_gib=WEIGHTS/GIB+4,
                direct_parts_gb=446102563712/1e9, prototype_projected_gib=709966323072/GIB,
                candidate_446_projected_gib=445913924672/GIB,
                merged_plus_parts_gb=(WEIGHTS+446102563712)/1e9,
                download_mbps=mbps, ideal_download_hours=446102563712*8/1e6/mbps/3600,
                routed_gb_per_token_uniform=traffic, assumed_pcie_gb_s=link,
                assumed_byte_miss_fraction=miss,
                transfer_only_tokens_s=link/(traffic*miss))


class ProbeError(ValueError):
    """A diagnostic containing no model output."""


def server_properties(port):
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=30)
    try:
        conn.request("GET","/props")
        response=conn.getresponse()
        if response.status!=200:
            raise ProbeError("llama-server /props unavailable")
        return json.loads(response.read())
    finally:
        conn.close()


def check_context(port,ctx):
    actual=server_properties(port)["default_generation_settings"]["n_ctx"]
    if actual<ctx:
        raise ProbeError(f"server slot has {actual} tokens, requested {ctx}")
    return actual


def request(port, route, body, timeout=7200):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", route, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ProbeError(f"{route} HTTP {response.status}")
        return json.loads(response.read())
    finally:
        conn.close()


def speed(post, trials, prompt_tokens=512):
    tokens = post("/tokenize", {"content": " Measure prompt processing and generation."*(prompt_tokens//2),
                                "add_special": True})["tokens"][:prompt_tokens]
    if len(tokens) != prompt_tokens:
        raise ValueError("short prompt")
    samples = []
    for _ in range(trials):
        out = post("/completion", dict(prompt=tokens, n_predict=128, temperature=0,
                                      ignore_eos=True, cache_prompt=False, seed=42, return_tokens=True))
        t = out["timings"]
        if (out["truncated"] or t["prompt_n"] != prompt_tokens or t["predicted_n"] != 128 or t["cache_n"]
                or not all(math.isfinite(t[k]) and t[k] > 0 for k in
                           ("prompt_per_second", "predicted_per_second"))):
            raise ValueError("invalid, cached, short or truncated speed sample")
        if len(out["tokens"]) != 128:
            raise ValueError("short generation")
        samples.append(dict(t, generation_sha256=hashlib.sha256(json.dumps(out["tokens"]).encode()).hexdigest()))
    return dict(trials=samples, prompt_tokens=prompt_tokens,
                prompt_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                median_prompt_tps=statistics.median(t["prompt_per_second"] for t in samples),
                median_generation_tps=statistics.median(t["predicted_per_second"] for t in samples))


def tool_case(post, prompt, number):
    messages = [{"role": "user", "content": prompt}]

    def chat():
        out = post("/v1/chat/completions", dict(model="local", messages=messages, tools=[TOOL],
                   tool_choice="auto", temperature=0, seed=42, max_tokens=1024))
        choice = out["choices"][0]
        if choice["finish_reason"] not in ("stop", "tool_calls"):
            raise ProbeError("unfinished response, check generation limit")
        return choice["message"]

    reply = chat()
    calls = reply.get("tool_calls") or []
    if number is None:
        return dict(control=not calls and (reply.get("content") or "").strip() == "READY")
    if len(calls) != 1:
        return dict(call=False, followup=False)
    call = calls[0]
    fn = call["function"]
    args = json.loads(fn["arguments"])
    if not (call.get("id") and call["type"] == "function" and fn["name"] == "lookup_parcel"
            and args == {"number": number}):
        return dict(call=False, followup=False)
    # Never invoke a model-supplied function. Reply with a synthetic lookup result.
    code = hashlib.sha256(number.encode()).hexdigest()[:10].upper()
    messages.extend([reply, {"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps({"pickup_code": code})},
                     {"role": "user", "content": "Return only the pickup code from that result."}])
    answer = chat()
    return dict(call=True, followup=not answer.get("tool_calls") and
                (answer.get("content") or "").strip() == code)


def tools(post):
    result = []
    for i, (prompt, number) in enumerate(CASES):
        try:
            outcome = tool_case(post, prompt, number)
        except (KeyError, ValueError, IndexError, TypeError, AttributeError) as exc:
            outcome = {"error": str(exc) if isinstance(exc, ProbeError) else type(exc).__name__}
        result.append(dict(case=i+1, **outcome))
    return dict(cases=result, calls_of_5=sum(bool(x.get("call")) for x in result),
                followups_of_5=sum(bool(x.get("followup")) for x in result),
                control=result[-1].get("control", False))


def retrieval(post, ctx, depth):
    def tokenize(text):
        return post("/tokenize", dict(content=text, add_special=False))["tokens"]
    code = hashlib.sha256(f"fairforth-{ctx}-{depth}".encode()).hexdigest()[:12]
    needle = tokenize(f"\nThe private reference for the blue folder is {code}.\n")
    question = tokenize("\nCopy only the private reference for the blue folder.\nReference:")
    noise = tokenize("The green folder contains a weekly project summary.\n")
    length = ctx-64-len(needle)-len(question)
    filler = (noise*(length//len(noise)+1))[:length]
    pos = int(length*depth)
    tokens = filler[:pos]+needle+filler[pos:]+question
    out = post("/completion", dict(prompt=tokens, n_predict=63, cache_prompt=False,
                                   temperature=0, seed=42))
    t = out["timings"]
    if out["truncated"] or t["prompt_n"] != ctx-64 or t["cache_n"]:
        raise ValueError("wrong context length, cache reuse or truncation")
    return dict(depth=depth, prompt_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(), prompt_tokens=t["prompt_n"], generated=t["predicted_n"],
                exact_first_line=(out["content"].strip().splitlines() or [""])[0] == code,
                contained=code in out["content"], prompt_tps=t["prompt_per_second"])



def chain(post, ctx, seed=42):
    """Follow a three-link trail across distractors. Exactly 64 slots remain."""
    def encode(text):
        tokens=post("/tokenize",dict(content=text,add_special=False))["tokens"]
        if not tokens:
            raise ValueError("empty tokenization")
        return tokens

    def code(label):
        return hashlib.sha256(f"chain-v1/{seed}/{ctx}/{label}".encode()).hexdigest()[:12].upper()

    project,folder,box,answer=[code(i) for i in range(4)]
    evidence=[
        encode(f"\nProject {project} uses folder {folder}.\n"),
        encode(f"\nFolder {folder} belongs to box {box}.\n"),
        encode(f"\nBox {box} has receipt {answer}.\n"),
    ]
    question=encode(f"\nFind the folder for project {project}, then its box and finally that box's receipt. "
                    "Copy only the receipt code on the first line.\nReceipt:")
    n=ctx-64-len(question)-sum(map(len,evidence))
    if n<256:
        raise ValueError("context too short")
    # Different IDs for every distractor. Tokenize in blocks to limit request sizes.
    noise=[]
    j=4
    while len(noise)<n:
        chunk=[]
        for _ in range(64):
            p,f,b,r=[code(i) for i in range(j,j+4)]
            chunk.append(f"Project {p} uses folder {f}.\nFolder {f} belongs to box {b}.\nBox {b} has receipt {r}.\n")
            j+=4
        noise.extend(encode("".join(chunk)))
    tokens=[]
    offsets=[]
    last=0
    # The answer precedes the middle link to discourage a nearest-match shortcut.
    for depth,index in ((.1,0),(.5,2),(.9,1)):
        end=int(n*depth)
        tokens.extend(noise[last:end])
        offsets.append(len(tokens))
        tokens.extend(evidence[index])
        last=end
    tokens.extend(noise[last:n])
    tokens.extend(question)
    out=post("/completion",dict(prompt=tokens,n_predict=63,cache_prompt=False,temperature=0,seed=seed))
    t=out["timings"]
    if (out["truncated"] or len(tokens)!=ctx-64 or t["prompt_n"]!=len(tokens) or t["cache_n"]
            or not 0<t["predicted_n"]<=63 or not math.isfinite(t["prompt_per_second"]) or t["prompt_per_second"]<=0):
        raise ValueError("invalid context timings, cache reuse or truncation")
    content=out["content"].strip()
    return dict(context=ctx,seed=seed,evidence_offsets=offsets,prompt_tokens=len(tokens),
                prompt_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                exact_first_line=(content.splitlines() or [""])[0]==answer,contained=answer in content,
                generated=t["predicted_n"],prompt_tps=t["prompt_per_second"])


CONTEXTS=(2048,4096,16384,32768,65536,98304,131072,262144,524288,1048576)
GSM_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"


def numeric(line):
    match = re.fullmatch(r"####\s+(-?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?)", line.strip())
    return Decimal(match[1].replace(",", "")) if match else None


def gsm(post, path, count):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != GSM_SHA:
        raise ValueError("expected pinned GSM8K test.jsonl")
    results = []
    for i, line in enumerate(data.splitlines()[:count]):
        row = json.loads(line)
        expected = numeric(row["answer"].splitlines()[-1])
        if expected is None:
            raise ValueError("unexpected test answer format")
        prompt = row["question"] + "\nSolve the problem. End with a final line in the form #### 123 using only the numeric answer after ####."
        out = post("/v1/chat/completions", dict(model="local", temperature=0, seed=42,
                   max_tokens=2048, messages=[dict(role="user", content=prompt)]))
        choice = out["choices"][0]
        content = (choice["message"].get("content") or "").strip()
        actual = numeric(content.splitlines()[-1]) if content and choice["finish_reason"] == "stop" else None
        results.append(dict(index=i, correct=actual == expected, unscored_format_or_cutoff=actual is None))
        print(f"GSM8K {i+1}/{count}", file=sys.stderr)
    return dict(dataset_sha256=GSM_SHA, subset="first N", n=count, full_split=count == 1319,
                correct=sum(r["correct"] for r in results), results=results)


def parity(post):
    rows = []
    for prompt in ["Once upon a time", "Calculate 37 times 19. Answer:", "def fibonacci(n):\n"]:
        response = post("/completion", dict(prompt=prompt, n_predict=16, temperature=0,
                        seed=42, cache_prompt=False, return_tokens=True, n_probs=5, ignore_eos=True))
        probs = response["completion_probabilities"]
        if (response["truncated"] or len(response["tokens"]) != 16 or len(probs) != 16
                or response["timings"]["cache_n"] or any(len(p["top_logprobs"]) != 5 for p in probs)):
            raise ValueError("incomplete parity run")
        rows.append(dict(prompt=prompt, tokens=response["tokens"],
                         top=[[[x["id"], x["logprob"]] for x in p["top_logprobs"]] for p in probs]))
    return dict(rows=rows)


def positive(text):
    x = float(text)
    if not math.isfinite(x) or x <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["plan", "speed", "tools", "context", "chain", "gsm8k", "parity"])
    p.add_argument("--dataset", type=Path, default=Path("test.jsonl"))
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--ram-gib", type=positive, default=512)
    p.add_argument("--link-gbs", type=positive, default=24, help="effective PCIe GB/s")
    p.add_argument("--miss", type=positive, default=1, help="fraction of routed bytes transferred")
    p.add_argument("--mbps", type=positive, default=1000)
    p.add_argument("--prompt-tokens",type=int,choices=(512,1024,2048),default=512)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--ctx", type=int, choices=CONTEXTS, default=16384)
    p.add_argument("--model", default="local", help="Server model ID for chat requests and report label")
    p.add_argument("--rig", default="", help="public hardware description, no secrets")
    a = p.parse_args()
    if not 1 <= a.count <= 1319:
        p.error("count must be 1 to 1319")
    if a.miss > 1 or a.trials < 1 or not 1 <= a.port <= 65535:
        p.error("invalid miss fraction, trial count or port")
    if a.mode == "plan":
        report = projections(a.ram_gib, a.link_gbs, a.miss, a.mbps)
    else:
        def post(path, data):
            if path == "/v1/chat/completions":
                data["model"] = a.model
            return request(a.port, path, data, timeout=max(7200,2*a.ctx) if a.mode in ("context","chain") else 7200)
        patch = Path(__file__).with_name("k31-engine.patch")
        report = dict(protocol=2, model=a.model, mode=a.mode, os=platform.system(), arch=platform.machine(),
                      rig=a.rig, client_patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest())
        if a.mode in ("context","chain"):
            report["slot_tokens"]=check_context(a.port,a.ctx)
        if a.mode == "parity":
            report.update(parity(post))
        elif a.mode == "speed":
            report.update(speed(post, a.trials, a.prompt_tokens))
        elif a.mode == "chain":
            report.update(chain(post,a.ctx))
        elif a.mode == "gsm8k":
            report.update(gsm(post, a.dataset, a.count))
        elif a.mode == "tools":
            report.update(tools(post))
        else:
            report.update(context=a.ctx, probes=[retrieval(post, a.ctx, d) for d in (.1,.5,.9)])
    print(json.dumps(report, indent=2, allow_nan=False))
    if a.mode == "tools" and any("error" in r for r in report["cases"]):
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as error:
        sys.exit(f"Check failed: {error}")
