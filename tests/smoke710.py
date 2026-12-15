"""Miniature assembly with six real expert matrices and a synthetic GGUF directory."""
import argparse
import subprocess
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pro import build as b
from pro.profiles import choose


def string(s):
    return struct.pack("<Q",len(s))+s


def run(root,refine=False):
    cache=Path(".pro/bench710")
    samples=json.loads(Path("pro/fresh.json").read_text())
    expected={r["name"]:r["sha256"] for r in json.loads(Path("results/prefill-710/bench.json").read_text())["records"]}
    meta={}
    payload=bytearray()
    mapping={}
    ledger={}
    for p,(w,m,d,_) in b.PROJ.items():
        name=f"blk.1.ffn_{p}_exps.f5vb"
        allocations=[]
        for i,(layer,expert,width) in enumerate([(4,297,2560),(18,887,3072)]):
            key=f"{layer}-{expert}-{p}"
            raw=(cache/(key+".bin")).read_bytes()
            sample=next(x for x in samples if (x["layer"],x["expert"],x["projection"])==(layer,expert,p))
            b.require(hashlib.sha256(raw).hexdigest()==sample["original"][3],"bad source")
            allocations.append(choose("710",p,width,64))
            if refine:
                check=root/"check.f5t"
                subprocess.run([".pro/refine-reference",p,cache/(key+".bin"),check,*allocations[-1].flags()],
                               stdout=subprocess.DEVNULL,check=True)
                expected[key]=b.digest(check)
            start=len(payload)
            payload.extend(raw)
            for suffix,n in (("packed",d//2),("scale",d//32)):
                k=f"language_model.model.layers.1.block_sparse_moe.experts.{i}.{w}.weight_{suffix}"
                meta[k]=dict(dtype="U8",shape=[m,n],data_offsets=[start,start+m*n])
                start+=m*n
        mapping[name]=b.Layout(None,[],allocations,b"")
        size=b.HEADER+sum(a.size for a in allocations)
        ledger[name]=dict(bytes=size,nominal=[m,d],sha256="0"*64,slots=2)
    source=root/"model-00002-of-000096.safetensors"
    info=json.dumps(meta).encode()
    source.write_bytes(struct.pack("<Q",len(info))+info+payload)
    banks=root/"banks"
    part=root/"sample.gguf"
    blob=json.dumps(ledger,sort_keys=True).encode()
    data=struct.pack("<4sIQQ",b"GGUF",3,4,2)
    data+=string(b"f5vb.ledger")+struct.pack("<I",8)+string(blob)
    data+=string(b"split.tensors.count")+struct.pack("<II",5,4)
    for j,name in enumerate([*ledger,"tail"]):
        data+=string(name.encode())+struct.pack("<IQIQ",1,64,24,j*64)
    part.write_bytes(data+b"\0"*((-len(data))%64)+b"X"*192+b"Y"*64)
    out=root/"output"
    with patch.dict(b.SOURCE_HASHES,{source.name:b.digest(source)}):
        key=b.verify_source(source)
        for name,layout in mapping.items():
            proj=b.PATTERN.fullmatch(name)[2]
            b.bank(root,banks,1,proj,Path(".pro/refine" if refine else ".pro/encode"),"710",layout,key)
            with (banks/name).open("rb") as f:
                f.seek(b.HEADER)
                for label,size in zip(["4-297","18-887"],layout.sizes):
                    record=f.read(size)
                    b.require(hashlib.sha256(record).hexdigest()==expected[label+"-"+proj],"record differs")
    replace=os.replace
    def interrupt(a,z):
        if str(z).endswith(".gguf"):
            raise InterruptedError
        replace(a,z)
    with patch.dict(b.SOURCE_HASHES,{source.name:b.digest(source)}),patch.multiple(b,SHARDS=[[str(part.stat().st_size),b.digest(part),part.name]]), \
         patch.object(b,"plan",return_value=ledger),patch.object(b,"layouts",return_value=mapping):
        try:
            with patch.object(os,"replace",interrupt):
                b.assemble(root,banks,out,"710",resume=True)
        except InterruptedError:
            pass
        else:
            raise ValueError("interruption not exercised")
        b.assemble(root,banks,out,"710",resume=True)
        target=next(out.glob("*.gguf"))
        header,rows=b.directory(target,1)
        b.require(len(rows)==4 and target.read_bytes()[len(header):]==
                  b"".join((banks/k).read_bytes() for k in ledger)+b"Y"*64,"bad recovered data")
        sha=b.digest(target)
        b.require(sha==(out/"SHA256SUMS").read_text().split()[0],"output checksum failed")
        with target.open("r+b") as f:
            f.write(b"bad")
        try:
            b.assemble(root,banks,out,"710",resume=True)
        except ValueError as e:
            if "corrupt completed shard" not in str(e):
                raise
        else:
            raise ValueError("corruption not caught")
        return dict(records=6,banks=3,recovered=True,corruption_rejected=True,bytes=target.stat().st_size,sha256=sha)


if __name__=="__main__":
    import contextlib
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine",action="store_true")
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, patch.multiple(b,COUNT=2,HEADER=64+2*32+2*384), contextlib.redirect_stdout(sys.stderr):
        result=run(Path(tmp),args.refine)
        result["refine"]=args.refine
    print(json.dumps(result,indent=2))
