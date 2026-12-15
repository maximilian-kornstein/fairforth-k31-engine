"""Plan, build or check the 710 candidate. No downloads. Linux only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import shutil

import build as b


def plan(parts):
    mapping=b.layouts(parts,"710")
    log=io.StringIO()
    with contextlib.redirect_stdout(log):
        ledger=b.plan(parts,mapping)
    sizes={}
    for i,(_,_,name) in enumerate(b.SHARDS,1):
        head,rows=b.replace_header(parts/name,i,ledger)
        sizes[f"Fairforth-K31-710-candidate-{i:05d}-of-00011.gguf"]=len(head)+sum(n for _,_,n in rows)
    result=dict(records=len(ledger)*b.COUNT,staged_bank_bytes=sum(v["bytes"] for v in ledger.values()),
                output_bytes=sum(sizes.values()),shard_sizes=sizes)
    b.require(result["records"]==247296 and result["output_bytes"]==709966323072,"unexpected layout")
    return mapping,result


def verify(output,sizes):
    sums=(output/"SHA256SUMS").read_text().splitlines()
    b.require(len(sums)==len(sizes),"missing checksums")
    b.require(set(p.name for p in output.glob("*.gguf"))==set(sizes),"unexpected output files")
    tensors=set()
    for i,((name,size),row) in enumerate(zip(sizes.items(),sums),1):
        path=output/name
        sha,filename=row.split()
        b.require(filename==name and path.stat().st_size==size and b.digest(path)==sha,"bad output "+name)
        _,entries=b.directory(path,i)
        for off,tensor,_,_ in entries:
            b.require(tensor not in tensors and off%64==0,"bad tensor directory")
            tensors.add(tensor)
    b.require(len(tensors)==2693,"missing tensors")


def build(a,mapping,plan):
    banks=a.work/"banks"
    output=a.work/"output"
    b.require(a.source and a.encoder.is_file() and os.access(a.encoder,os.X_OK),"need --source and executable encoder")
    sources={i:a.source/f"model-{i+1:05d}-of-000096.safetensors" for i in range(1,93)}
    for path in sources.values():
        b.require(path.is_file() and path.name in b.SOURCE_HASHES,"missing "+path.name)
    b.require(not banks.is_symlink() and not output.is_symlink(),"use local work directories")
    for path in (banks,output):
        b.require(not path.exists() or path.stat().st_dev==a.work.stat().st_dev,"use one work filesystem")
    existing=sum(p.stat().st_blocks*512 for folder in (banks,output) for p in folder.glob("*")
                 if p.is_file() and not p.is_symlink() and p.suffix in (".f5vb",".gguf"))
    needed=plan["staged_bank_bytes"]+plan["output_bytes"]+(8<<30)-existing
    b.require(shutil.disk_usage(a.work).free>=needed,"insufficient space for staging, output and 8 GiB reserve")
    # Check all inputs before the long encode. Only reuse a hash with the same file identity.
    for _,sha,name in b.SHARDS:
        b.require(b.digest(a.parts/name)==sha,"bad GGUF "+name)
    checked={i:b.verify_source(path) for i,path in sources.items()}
    with ThreadPoolExecutor(max_workers=a.workers) as workers:
        for layer,key in checked.items():
            tasks=[]
            for proj in b.PROJ:
                name=f"blk.{layer}.ffn_{proj}_exps.f5vb"
                tasks.append(workers.submit(b.bank,a.source,banks,layer,proj,a.encoder,"710",mapping[name],key))
            for t in tasks:
                t.result()
    b.assemble(a.parts,banks,output,"710",resume=True)
    verify(output,plan["shard_sizes"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("plan","build","verify"))
    p.add_argument("parts",type=Path)
    p.add_argument("work",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--encoder",type=Path,default=Path(".pro/encode"))
    p.add_argument("--workers",type=int,choices=(1,2,3),default=1)
    a=p.parse_args()
    mapping,layout=plan(a.parts)
    if a.mode=="build":
        a.work.mkdir(parents=True,exist_ok=True)
        with (a.work/".build.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            build(a,mapping,layout)
    elif a.mode=="verify":
        verify(a.work/"output",layout["shard_sizes"])
    print(json.dumps(dict(mode=a.mode,**layout),indent=2))


if __name__=="__main__":
    main()
