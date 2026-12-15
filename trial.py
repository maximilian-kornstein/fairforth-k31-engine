#!/usr/bin/env python3
"""Launch a local server for one benchmark session. Save reports and stop it."""
import argparse
import http.client
import json
import os
import re
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time

from field_test import GSM_SHA, CONTEXTS
import hashlib

ROOT = Path(__file__).resolve().parent


def status_kib(path):
    try:
        return {key:int(rest.split()[0]) for key,_,rest in
                (line.partition(":") for line in Path(path).read_text().splitlines())
                if rest.endswith(" kB")}
    except OSError:
        return {}


def monitor(server, stop, stats):
    smi=shutil.which("nvidia-smi")
    while not stop.is_set() and server.poll() is None:
        info=status_kib(f"/proc/{server.pid}/status")
        for key in ["VmHWM","VmSwap"]:
            if key in info:
                stats[key+"_KiB"]=max(info[key],stats.get(key+"_KiB",0))
        if smi:
            try:
                proc=subprocess.run([smi,"--query-gpu=index,memory.used","--format=csv,noheader,nounits"],
                                    capture_output=True,timeout=4,check=True,text=True)
                for line in proc.stdout.splitlines():
                    gpu,used=line.split(",")
                    key=f"gpu_{int(gpu)}_device_peak_MiB"
                    stats[key]=max(int(used),stats.get(key,0))
            except (OSError,ValueError,subprocess.SubprocessError):
                stats["nvidia_smi_incomplete"]=True
                smi=None
        stop.wait(1)


def ready(port):
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=1)
    try:
        conn.request("GET","/health")
        reply=conn.getresponse()
        return reply.status==200 and json.loads(reply.read()).get("status")=="ok"
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def save(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def pool_stats(log):
    # Printed by the engine on normal shutdown, if a pool was initialized.
    counters = []
    with log.open(errors="replace") as stream:
        for line in stream:
            if "F5VB_STATS " in line:
                counters.append({k:int(v) for k,v in re.findall(r"(\w+)=(\d+)",line.split("F5VB_STATS ")[1])})
    return counters


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("weights",type=Path,help="published parts directory or merged file")
    p.add_argument("--server",type=Path,help="use this llama-server and an explicit model file, bypass Fairforth launcher")
    p.add_argument("--model",required=True,help="model alias and report label")
    p.add_argument("--rig",default="")
    p.add_argument("--port",type=int,default=18080)
    p.add_argument("--ctx",type=int,choices=CONTEXTS,default=4096)
    p.add_argument("--tests",nargs="+",choices=["speed","parity","tools","context","chain","gsm8k"],default=["parity","speed"])
    p.add_argument("--dataset",type=Path,default=Path("test.jsonl"))
    p.add_argument("--count",type=int,default=20)
    p.add_argument("--threads",type=int,default=0,help="0 uses the server default")
    p.add_argument("--shared-cpu",action="store_true",help="place shared expert projections on CPU")
    p.add_argument("--gpu-layers",type=int,default=99)
    p.add_argument("--ubatch",type=int,help="physical microbatch, defaults to --batch")
    p.add_argument("--prompt-tokens",type=int,choices=(512,1024,2048),default=512)
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--cache-state",choices=["cold","warm","unknown"],default="unknown")
    p.add_argument("--load-timeout",type=int,default=3600)
    a=p.parse_args()
    if a.ubatch is None:
        a.ubatch=a.batch
    if not 1 <= a.ubatch <= a.batch:
        p.error("ubatch must be in [1, batch]")
    if not 1<=a.port<=65535 or a.batch<=0 or not 1<=a.count<=1319 or len(set(a.tests))!=len(a.tests):
        p.error("invalid port, batch size, count or duplicate test")
    if "gsm8k" in a.tests and (not a.dataset.is_file() or hashlib.sha256(a.dataset.read_bytes()).hexdigest()!=GSM_SHA):
        p.error("expected pinned GSM8K test.jsonl")
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        check.bind(("127.0.0.1",a.port))
    if a.server:
        if not a.weights.is_file():
            p.error("pass a model file with --server")
        cmd=[str(a.server.resolve()),"-m",str(a.weights),"-fit","off","-np","1","--jinja"]
    else:
        cmd=["bash",str(ROOT/"run.sh"),str(a.weights)]
    cmd.extend(["--host","127.0.0.1","--port",str(a.port),"--alias",a.model,"-ngl",str(a.gpu_layers),
                "-c",str(a.ctx),"-b",str(a.batch),"-ub",str(a.ubatch)])
    if "context" in a.tests or "chain" in a.tests:
        cmd.append("--no-context-shift")
    if a.shared_cpu:
        cmd.extend(["-ot","ffn_(gate|up|down)_shexp=CPU"])
    if a.threads > 0:
        cmd.extend(["-t",str(a.threads),"-tb",str(a.threads)])
    a.output.mkdir(parents=True,exist_ok=False)
    stats=dict(shared_cpu=a.shared_cpu,model=a.model,rig=a.rig,context=a.ctx,threads=a.threads,batch=a.batch,ubatch=a.ubatch,prompt_tokens=a.prompt_tokens,gpu_layers=a.gpu_layers,
               cache_state_user_label=a.cache_state,health_ready_seconds=None,complete=False,tests={})
    stats["context_shift_disabled"]=bool({"context","chain"}.intersection(a.tests))
    with (a.output/"server.log").open("w") as logs:
        start=time.monotonic()
        server=subprocess.Popen(cmd,stdout=logs,stderr=subprocess.STDOUT,
                                env=dict(os.environ,GGML_CUDA_F32_EXACT="1",LLAMA_F5VB_STATS="1"))
        stop=threading.Event()
        watcher=threading.Thread(target=monitor,args=(server,stop,stats),daemon=True)
        watcher.start()
        try:
            while not ready(a.port):
                if server.poll() is not None:
                    raise RuntimeError("server stopped during load, see server.log")
                if time.monotonic()-start>a.load_timeout:
                    raise RuntimeError("server readiness timeout, see server.log")
                time.sleep(.5)
            stats["health_ready_seconds"]=round(time.monotonic()-start,3)
            print("Server ready in",stats["health_ready_seconds"],"seconds",flush=True)
            for test in a.tests:
                print("Running",test,flush=True)
                check=[sys.executable,str(ROOT/"field_test.py"),test,"--port",str(a.port),
                      "--model",a.model,"--rig",a.rig,"--ctx",str(a.ctx),
                      "--prompt-tokens",str(a.prompt_tokens),"--count",str(a.count),"--dataset",str(a.dataset)]
                with (a.output/(test+".json")).open("w") as report:
                    result=subprocess.run(check,stdout=report)
                stats["tests"][test]="complete" if not result.returncode else "incomplete"
                save(a.output/"session.json",stats.copy())
                if server.poll() is not None:
                    raise RuntimeError("server stopped during tests")
            stats["complete"]=all(x=="complete" for x in stats["tests"].values())
        finally:
            stop.set()
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
            watcher.join()
            stats["pool_stats"] = pool_stats(a.output/"server.log")
            stats["pool_settings"] = {key:os.environ.get("LLAMA_F5VB_"+key) for key in
                                      ["PF","PF_TAU","PF_K","POOL_MB","SLAB_SLOTS","VERIFY_THREADS"]}
            if any(s.get("violations") or s.get("check_fail") for s in stats["pool_stats"]):
                stats["complete"] = False
            save(a.output/"session.json",stats)
    return int(not stats["complete"])


if __name__=="__main__":
    try:
        sys.exit(main())
    except (RuntimeError, OSError) as e:
        sys.exit(str(e))
