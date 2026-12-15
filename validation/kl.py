"""Use one lossless Kimi GGUF reference file for all 4K comparisons."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess

from .prepare import CACHE, WIKI_SHA
from .tasks import save

CTX=4096


def file_hash(path):
    h=hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda:stream.read(8<<20),b""):
            h.update(data)
    return h.hexdigest()


def vocabulary(path):
    # Token IDs in the logits file go straight into llama_decode. Require
    # identical token ordering before using them with another GGUF.
    with path.open("rb") as f:
        if f.read(8)!=b"GGUF\x03\0\0\0":
            raise ValueError("expected a GGUF v3 first shard")
        data=f.read(32<<20)
    key=b"tokenizer.ggml.tokens"
    prefix=struct.pack("<Q",len(key))+key+struct.pack("<II",9,8)
    start=data.index(prefix)+len(prefix)
    count,=struct.unpack_from("<Q",data,start)
    if not 0<count<=1000000:
        raise ValueError("unexpected token count")
    end=start+8
    for _ in range(count):
        n,=struct.unpack_from("<Q",data,end)
        end+=8+n
        if end>len(data):
            raise ValueError("truncated or oversized token list")
    return count,hashlib.sha256(data[start:end]).hexdigest()


def validate_logits(path,vocab,chunks):
    with path.open("rb") as f:
        magic,ctx,n,k=struct.unpack("<8sIII",f.read(20))
    if (magic,ctx,n,k)!=(b"_logits_",CTX,vocab,chunks):
        raise ValueError("wrong logits format, vocabulary, context or chunk count")
    expected=20+4*ctx*k+2*k*(ctx//2-1)*(2*((n+1)//2)+4)
    if path.stat().st_size!=expected:
        raise ValueError("incorrect logits length")
    return file_hash(path)


def parse(log):
    kl=re.findall(r"Mean\s+KLD:\s+(-?[0-9.]+)\s+±\s+([0-9.]+)",log)
    top=re.findall(r"Same top p:\s+([0-9.]+)\s+±\s+([0-9.]+)\s*%",log)
    if len(kl)!=1 or len(top)!=1 or float(kl[0][0])<0 or not 0<=float(top[0][0])<=100:
        raise ValueError("missing or invalid final llama-perplexity statistics")
    return dict(mean_kl=float(kl[0][0]),kl_se=float(kl[0][1]),
                top_pct=float(top[0][0]),top_se=float(top[0][1]))


def run(a):
    base=a.mode=="reference"
    executable=a.binary.resolve(strict=True)
    model=a.model.resolve(strict=True)
    vocab,vocab_sha=vocabulary(model)
    corpus=CACHE/"wiki.test.raw"
    if file_hash(corpus)!=WIKI_SHA:
        raise ValueError("wrong WikiText-2 test data")
    ref=a.logits.with_suffix(a.logits.suffix+".json")
    report=ref if base else a.output
    if report.exists() or (base and a.logits.exists()):
        raise ValueError("choose fresh output paths")
    protocol=dict(ctx=CTX,vocab=vocab,vocab_sha256=vocab_sha,corpus_sha256=WIKI_SHA,chunks=a.chunks)
    if not base:
        meta=json.loads(ref.read_text())
        if meta["protocol"]!=protocol or meta["mode"]!="reference":
            raise ValueError("different reference protocol or token ordering")
        signature=validate_logits(a.logits,vocab,a.chunks)
        if signature!=meta["logits_sha256"]:
            raise ValueError("changed reference logits")
    report.parent.mkdir(parents=True,exist_ok=True)
    log=report.with_suffix(report.suffix+".log")
    cmd=[str(executable),"-m",str(model),"-c",str(CTX),"-b",str(a.batch),"-ub",str(a.batch),
         "-ngl",str(a.gpu_layers),"--log-colors","off","--chunks",str(a.chunks),
         "--kl-divergence-base",str(a.logits)]
    if base:
        cmd.extend(["-f",str(corpus)])
    else:
        cmd.append("--kl-divergence")
    if a.threads>0:
        cmd.extend(["-t",str(a.threads),"-tb",str(a.threads)])
    if a.shared_cpu:
        cmd.extend(["-ot","ffn_(gate|up|down)_shexp=CPU"])
    if a.cpu_moe:
        cmd.append("--cpu-moe")
    env=dict(os.environ,GGML_CUDA_F32_EXACT="1",LLAMA_F5VB_STATS="1")
    env["LD_LIBRARY_PATH"]=str(executable.parent)+os.pathsep+os.getenv("LD_LIBRARY_PATH","")
    with log.open("w") as stream:
        subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=True,env=env)
    text=log.read_text(errors="replace")
    if re.search(r"(?:violations|check_fail)=[1-9]",text):
        raise ValueError("pool validation failed")
    result=dict(mode=a.mode,protocol=protocol,label=a.label,model=model.name,
                binary_sha256=file_hash(executable),batch=a.batch,gpu_layers=a.gpu_layers,
                shared_cpu=a.shared_cpu,cpu_moe=a.cpu_moe,scored_tokens=a.chunks*(CTX//2-1))
    if base:
        result["logits_sha256"]=validate_logits(a.logits,vocab,a.chunks)
    else:
        result.update(parse(text),logits_sha256=signature,reference=meta["label"])
    save(report,result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("reference","score"))
    p.add_argument("model",type=Path)
    p.add_argument("logits",type=Path)
    p.add_argument("--binary",type=Path,default=Path("llama.cpp/build/bin/llama-perplexity"))
    p.add_argument("--output",type=Path)
    p.add_argument("--label",required=True)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--threads",type=int,default=0)
    p.add_argument("--gpu-layers",type=int,default=99)
    p.add_argument("--cpu-moe",action="store_true",help="offload standard GGUF experts to host RAM")
    p.add_argument("--shared-cpu",action="store_true")
    p.add_argument("--chunks",type=int,default=8)
    a=p.parse_args()
    if a.chunks<1 or not 1<=a.batch<=CTX or (a.mode=="score" and not a.output):
        p.error("use positive chunks, batch 1..4096 and --output for score")
    run(a)
