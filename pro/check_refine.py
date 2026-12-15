"""Compare two signed scale searches on the 12 experts reserved for gain testing."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
from quality import HERE, apply, choose, codebook, decode, error, fetch, original, projected, summarize


def check(cache, download, limit):
    cache.mkdir(exist_ok=True,parents=True)
    samples=json.loads((HERE/"refit.json").read_text())
    table=codebook(".pro/tables.h")
    rows=[]
    gaussian=np.random.default_rng(710446).standard_normal((3584,128),dtype=np.float32)
    for l,e in sorted({(x["layer"],x["expert"]) for x in samples})[:limit]:
        inputs={"gaussian":gaussian,"projected":projected(cache,l,download,False,"refit-directions.json")}
        row=dict(layer=l,expert=e,records={})
        orig={}
        versions={"encode":{}, "refine":{}}
        for s in samples:
            if (s["layer"],s["expert"])!=(l,e):
                continue
            p=s["projection"]
            base=cache/f"{l}-{e}-{p}"
            src=fetch(base.with_suffix(".bin"),s["original"],"original",download)
            pub=fetch(base.with_suffix(".base"),s["published"],"published",download)
            width=min(struct.unpack_from("<II",pub.read_bytes(),8))
            if row.setdefault("original_width",width)!=width:
                raise ValueError("inconsistent shapes")
            dims=(3584,3072) if p=="down" else (3072,3584)
            orig[p]=original(src,*dims)
            alloc=choose("710",p,width,pub.stat().st_size)
            row["records"][p]=dict(bytes=alloc.size)
            for label,dest in versions.items():
                with tempfile.TemporaryDirectory() as tmp:
                    path=Path(tmp)/"record"
                    subprocess.run([Path(".pro")/label,p,src,path,*alloc.flags()],check=True,stdout=subprocess.DEVNULL)
                    data=path.read_bytes()
                    if len(data)!=alloc.size:
                        raise ValueError("changed byte budget")
                    row["records"][p][label]=hashlib.sha256(data).hexdigest()
                    dest[p]=decode(data,table)
        target={k:apply(orig,x) for k,x in inputs.items()}
        for label,w in versions.items():
            scores={p:error(w[p],orig[p]) for p in orig}
            scores["mean_matrix"]=float(np.mean(list(scores.values())))
            scores.update({k:error(apply(w,x),target[k]) for k,x in inputs.items()})
            row[label]=scores
        if any(row["refine"][p] > row["encode"][p]+1e-6 for p in orig):
            raise ValueError("matrix error regression")
        print(l,e,row["encode"]["projected"],row["refine"]["projected"],file=sys.stderr,flush=True)
        rows.append(row)
    return dict(summary=summarize(rows,"encode","refine"),experts=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,default=Path(".pro/refit"))
    p.add_argument("--download",action="store_true")
    p.add_argument("--limit",type=int,choices=range(1,13),default=12)
    a=p.parse_args()
    print(json.dumps(check(a.cache,a.download,a.limit),indent=2,allow_nan=False))
