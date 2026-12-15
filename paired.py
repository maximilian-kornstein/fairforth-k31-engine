#!/usr/bin/env python3
"""Run matched tests on two or more local GGUF files, one server at a time."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from compare import compare
from field_test import GSM_SHA, CONTEXTS
from trial import save

ROOT = Path(__file__).resolve().parent


def run(args):
    models = {}
    for spec in args.model:
        label,sep,path = spec.partition("=")
        if not sep or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", label) or label in models:
            raise ValueError("use unique LABEL=FILE arguments")
        file = Path(path).resolve(strict=True)
        if not file.is_file() or any(file.samefile(p) for p in models.values()):
            raise ValueError("expected distinct model files")
        models[label] = file
    sweep = args.prefetch_check
    if sweep:
        if len(models)!=1 or args.tests!=["speed"]:
            raise ValueError("--prefetch-check takes one model and runs fixed parity and speed tests")
        args.tests = ["parity","speed"]
        models = dict.fromkeys(["default","off","early","repeat"],next(iter(models.values())))
    if len(models)<2 or len(set(args.tests))!=len(args.tests):
        raise ValueError("provide at least two models and no duplicate tests")
    if "gsm8k" in args.tests and hashlib.sha256(args.dataset.read_bytes()).hexdigest()!=GSM_SHA:
        raise ValueError("expected pinned GSM8K test.jsonl")
    server = args.server.resolve(strict=True)
    if not server.is_file() or not os.access(server,os.X_OK):
        raise ValueError("server is not executable")
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None,[str(server.parent),env.get("LD_LIBRARY_PATH")]))
    reference = next(iter(models))
    args.output.mkdir(parents=True,exist_ok=False)
    manifest = args.output/"comparison.json"
    report = dict(complete=False,order=list(models),reference=reference,comparisons={},
                  server_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),
                  first_file_bytes={k:p.stat().st_size for k,p in models.items()})
    save(manifest,report)
    for label,path in models.items():
        if sweep:
            env.update(LLAMA_F5VB_PF="0" if label=="off" else "1",
                       LLAMA_F5VB_PF_K="16",LLAMA_F5VB_PF_TAU="0.1" if label=="early" else "0.5",
                       LLAMA_F5VB_PF_NOISE="0")
        dest = args.output/label
        cmd = [sys.executable,ROOT/"trial.py",dest,path,"--server",server,"--model",label,
               "--rig",args.rig,"--dataset",args.dataset,"--tests",*args.tests]
        for k in ("ctx","port","threads","gpu_layers","batch","count","load_timeout","prompt_tokens"):
            cmd.extend(["--"+k.replace("_","-"),str(getattr(args,k))])
        if getattr(args,"shared_cpu",False):
            cmd.append("--shared-cpu")
        if getattr(args,"ubatch",None) is not None:
            cmd.extend(["--ubatch",str(args.ubatch)])
        subprocess.run(cmd,env=env,check=True)
        if not json.loads((dest/"session.json").read_text())["complete"]:
            raise ValueError(f"incomplete session for {label}")
        if label!=reference:
            results = {}
            for test in args.tests:
                left,right = (json.loads((args.output/key/(test+".json")).read_text())
                              for key in (reference,label))
                if left["model"]!=reference or right["model"]!=label:
                    raise ValueError("unexpected report labels")
                results[test] = compare(left,right)
            report["comparisons"][label] = results
            save(manifest,report)
    if sweep:
        runs = [json.loads((args.output/k/"session.json").read_text()) for k in models]
        parity = all(r["parity"]["pass"] for r in report["comparisons"].values())
        report["all_parity_pass"] = parity
        report["pool_observed"] = all(any(s.get("req",0)>0 for s in run["pool_stats"]) for run in runs)
    report["complete"] = True
    save(manifest,report)
    print(manifest)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--model",action="append",required=True,metavar="LABEL=FILE",
                   help="repeat for each first shard or merged file, reference first")
    p.add_argument("--prefetch-check",action="store_true",
                   help="test default, off, early and default again on one model with parity checks")
    p.add_argument("--server",type=Path,required=True)
    p.add_argument("--tests",nargs="+",choices=["speed","tools","context","chain","gsm8k"],default=["speed"])
    p.add_argument("--dataset",type=Path,default=Path("test.jsonl"))
    p.add_argument("--rig",default="")
    p.add_argument("--ctx",type=int,choices=CONTEXTS,default=4096)
    p.add_argument("--port",type=int,default=18080)
    p.add_argument("--threads",type=int,default=0)
    p.add_argument("--shared-cpu",action="store_true",help="place shared expert projections on CPU")
    p.add_argument("--gpu-layers",type=int,default=99)
    p.add_argument("--ubatch",type=int,help="physical microbatch, defaults to --batch")
    p.add_argument("--prompt-tokens",type=int,choices=(512,1024,2048),default=512)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--count",type=int,default=20)
    p.add_argument("--load-timeout",type=int,default=3600)
    try:
        run(p.parse_args())
    except (OSError,ValueError,subprocess.CalledProcessError) as exc:
        p.error(str(exc))
