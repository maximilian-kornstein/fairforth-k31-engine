"""Run paired, uncached prefill experiments on one CUDA checkpoint."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from compare import compare
from trial import ROOT, save


def schedule(prompt, sweep, batch=128):
    # name, logical batch, physical batch, tile, prefetch, minimum prefetch tokens
    baseline = (batch,batch,1,1,1)
    yield "baseline", *baseline
    yield "grouped",batch,batch,16,1,1
    if sweep:
        for ub in (16,32,64,128,256,512,1024,2048):
            if batch<=ub<=prompt:
                yield f"ub{ub}",prompt,ub,16,1,1
        yield "off",batch,batch,16,0,1
        yield "prompt_only",batch,batch,16,1,2
    yield "repeat", *baseline


def pilot_schedule():
    # ABBA. Only the two optimization flags change. No model assembly or sweep.
    for name, tile, minimum in (("baseline",1,1),("candidate",16,2),
                                ("candidate_repeat",16,2),("repeat",1,1)):
        yield name,128,128,tile,1,minimum


def pilot_decision(runs):
    if set(runs)!={r[0] for r in pilot_schedule()}:
        raise ValueError("need both controls and both candidate runs")
    for name,b,ub,tile,pf,minimum in pilot_schedule():
        row=runs[name]
        if (tuple(row[k] for k in ("batch","ubatch","tile","prefetch","min_tokens"))
                !=(b,ub,tile,pf,minimum) or not row["parity"]["pass"] or
                any(not math.isfinite(row[k]) or row[k]<=0 for k in ("pp","tg"))):
            raise ValueError("invalid speed pilot evidence")
    controls=[runs[k] for k in ("baseline","repeat")]
    candidates=[runs[k] for k in ("candidate","candidate_repeat")]
    floors={"pp":18.1,"tg":4.85}
    relative={"pp":1.20,"tg":0.98}
    metrics={}
    for key in floors:
        base=max(r[key] for r in controls)
        slower=min(r[key] for r in candidates)
        spread=max(max(r[key] for r in pair)/min(r[key] for r in pair)-1
                   for pair in (controls,candidates))
        required=max(floors[key],relative[key]*base)
        metrics[key]=dict(faster_control=base,slower_candidate=slower,required=required,
                          change_pct=100*(slower/base-1),max_pair_spread_pct=100*spread,
                          passed=slower>=required and spread<=0.05+1e-12)
    return dict(decision="review" if all(m["passed"] for m in metrics.values()) else "hold",
                metrics=metrics)


def pilot_inputs(a):
    device=os.environ.get("CUDA_VISIBLE_DEVICES","").strip()
    if not device or "," in device or device=="-1":
        raise ValueError("select one GPU on a dedicated, explicitly authorized host")
    if (a.sweep or a.batch!=128 or a.prompt_tokens!=512 or a.shared_cpu
            or a.gpu_layers!=99 or a.threads!=0):
        raise ValueError("pilot uses fixed pp512, batch 128, default threads and GPU placement")
    if any(k.startswith(("LLAMA_F5VB_","GGML_F5T_","LLAMA_ARG_")) for k in os.environ):
        raise ValueError("pilot needs a clean shell without engine or server overrides")
    first=(ROOT/"release"/"parts.txt").read_text().splitlines()[0].split()[2]
    if a.weights.name!=first:
        raise ValueError("pilot requires the first published 446 shard")
    subprocess.run(["bash",ROOT/"run.sh","--verify",a.weights.parent.resolve()],check=True)


def assess(ref, run):
    check=compare(ref["parity"],run["parity"])
    if not check["pass"]:
        raise ValueError("log probability tolerance exceeded")
    compare(ref["speed"],run["speed"])
    hashes=set()
    for result in (ref,run):
        speed=result["speed"]
        if not speed.get("prompt_sha256") or len(speed["trials"])!=3:
            raise ValueError("incomplete benchmark")
        for t in speed["trials"]:
            if t["cache_n"] or t["prompt_n"]!=speed["prompt_tokens"] or t["predicted_n"]!=128:
                raise ValueError("unmatched benchmark")
            hashes.add(t["generation_sha256"])
    if len(hashes)!=1:
        raise ValueError("generated tokens changed")
    return check


def run(a):
    if a.gpu_layers<=0:
        raise ValueError("CUDA layers required")
    server=a.server.resolve(strict=True)
    if a.pilot:
        if a.output.exists():
            raise ValueError("select a fresh pilot directory")
        pilot_inputs(a)
    a.output.mkdir(parents=True,exist_ok=False)
    report=dict(complete=False,server_sha256=hashlib.sha256(server.read_bytes()).hexdigest(),
                prompt_tokens=a.prompt_tokens, shared_cpu=a.shared_cpu, runs={})
    target=a.output/"summary.json"
    save(target,report)
    ref=None
    runs=pilot_schedule() if a.pilot else schedule(a.prompt_tokens,a.sweep,a.batch)
    for name,b,ub,tile,pf,minimum in runs:
        dest=a.output/name
        env=dict(os.environ,GGML_F5T_TVM_TILE=str(tile),LLAMA_F5VB_PF=str(pf),
                 LLAMA_F5VB_PF_MIN_TOKENS=str(minimum), LLAMA_F5VB_PF_NOISE="0",
                 LD_LIBRARY_PATH=os.pathsep.join(filter(None,[str(server.parent),os.getenv("LD_LIBRARY_PATH")])))
        cmd=[sys.executable,ROOT/"trial.py",dest,a.weights,"--server",server,"--model","fairforth",
             "--prompt-tokens",str(a.prompt_tokens),"--batch",str(b),"--ubatch",str(ub),
             "--threads",str(a.threads),"--gpu-layers",str(a.gpu_layers),"--port",str(a.port)]
        if a.shared_cpu:
            cmd.append("--shared-cpu")
        subprocess.run(cmd,env=env,check=True)
        data={k:json.loads((dest/(k+".json")).read_text()) for k in ("session","speed","parity")}
        stats=data["session"]["pool_stats"]
        if not data["session"]["complete"] or not all(any(r.get(k,0)>0 for r in stats)
                                                      for k in ("single_req","multi_req")):
            raise ValueError("missing F5VB runtime counters or incomplete session")
        if a.pilot:
            if (data["session"].get("VmSwap_KiB")!=0 or
                    not any(r.get("violations")==0 and r.get("check_fail")==0 for r in stats)):
                raise ValueError("swap or missing clean pool counters, stop pilot")
        if tile>1 and f"CUDA TVM10 tile={tile}" not in (dest/"server.log").read_text(errors="replace"):
            raise ValueError("grouped kernel was not exercised")
        if ref is None:
            ref=data
        row=dict(batch=b,ubatch=ub,tile=tile,prefetch=pf,min_tokens=minimum,
                 parity=assess(ref,data),pool=stats,pp=data["speed"]["median_prompt_tps"],
                 tg=data["speed"]["median_generation_tps"])
        report["runs"][name]=row
        print(name,row["pp"],row["tg"],flush=True)
        save(target,report)
    if a.pilot:
        report["pilot"]=pilot_decision(report["runs"])
        print(json.dumps(report["pilot"],indent=2))
    report["complete"]=True
    save(target,report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("weights",type=Path,help="first GGUF shard")
    p.add_argument("--server",type=Path,required=True)
    p.add_argument("--threads",type=int,default=0)
    p.add_argument("--port",type=int,default=18080)
    p.add_argument("--batch",type=int,choices=(16,32,64,128,256,512),default=128)
    p.add_argument("--shared-cpu",action="store_true",help="place shared expert projections on CPU")
    p.add_argument("--gpu-layers",type=int,default=99)
    p.add_argument("--prompt-tokens",type=int,choices=(512,1024,2048),default=512)
    p.add_argument("--sweep",action="store_true")
    p.add_argument("--pilot",action="store_true",
                   help="verified 446 only, two controls and two grouped/prompt-only runs")
    args=p.parse_args()
    run(args)
