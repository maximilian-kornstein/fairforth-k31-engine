"""Compare CUDA TVM10 output bytes for tile 1 vs 16 on a small sample."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/"pro"))
from profiles import choose
from quality import fetch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate",action="store_true",help="encode the sample as 710")
    p.add_argument("--refine",action="store_true",help="exercise signed 710 records")
    p.add_argument("--download",action="store_true")
    p.add_argument("--src",type=Path,default=root/"llama.cpp")
    p.add_argument("--lib",type=Path)
    p.add_argument("--compile-only",action="store_true")
    a=p.parse_args()
    if a.refine:
        a.candidate=True
    lib=(a.lib or a.src/"build/bin").resolve()
    cache=root/".pro/bench710"
    cache.mkdir(parents=True,exist_ok=True)
    results=[]
    with tempfile.TemporaryDirectory() as folder:
        binary=Path(folder)/"tile"
        subprocess.run(["g++","-O2","-std=c++17","-I",a.src/"ggml/include","-I",a.src/"src",
                        Path(__file__).with_name("tile.cpp"),"-L",lib,"-lggml-cuda","-lggml",
                        "-lggml-base",f"-Wl,-rpath,{lib}","-o",binary],check=True)
        if a.compile_only:
            return
        for s in json.loads((root/"pro/fresh.json").read_text()):
            l,e,proj=(s[k] for k in ("layer","expert","projection"))
            if (l,e) not in [(4,297),(18,887)]:
                continue
            name=f"{l}-{e}-{proj}"
            record=fetch(cache/(name+".base"),s["published"],"published",a.download)
            if a.candidate:
                src=fetch(cache/(name+".bin"),s["original"],"original",a.download)
                width=min(struct.unpack_from("<II",record.read_bytes(),8))
                alloc=choose("710",proj,width,record.stat().st_size)
                record=Path(folder)/name
                subprocess.run([root/".pro"/("refine" if a.refine else "encode"),proj,src,record,*alloc.flags()],check=True,stdout=subprocess.DEVNULL)
            for n in [17,128]:
                digests=[]
                for tile in (1,16):
                    env=dict(os.environ, GGML_F5T_TVM_TILE=str(tile),GGML_CUDA_F32_EXACT="1",
                             LD_LIBRARY_PATH=str(lib)+os.pathsep+os.getenv("LD_LIBRARY_PATH",""))
                    r=subprocess.run([binary,record,proj,str(n)],env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                    rows=struct.unpack_from("<I",record.read_bytes(),8)[0]
                    if r.returncode or len(r.stdout)!=4*rows*16*n or (tile==16 and b"CUDA TVM10 tile=16" not in r.stderr):
                        sys.stderr.buffer.write(r.stderr)
                        raise RuntimeError(f"failed {name} tokens={n} tile={tile}")
                    digests.append(hashlib.sha256(r.stdout).hexdigest())
                if digests[0]!=digests[1]:
                    raise ValueError(f"CUDA parity failed on {name}, tokens={n}")
                results.append(dict(record=name,tokens=n,sha256=digests[0]))
    if len(results)!=12:
        raise ValueError("incomplete fixture")
    print(json.dumps(dict(candidate=a.candidate,refine=a.refine,results=results),indent=2))


if __name__=="__main__":
    main()
