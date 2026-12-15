"""Score corresponding KLX-IQ2_XXS expert slices on the same 128 projected inputs."""
import argparse
import json
from pathlib import Path

import gguf
import numpy as np

from quality import HERE, URL, apply, error, fetch, original, projected, summarize


def compare(cache, signed, download):
    cache.mkdir(parents=True,exist_ok=True)
    data=json.loads((HERE/"klx-refit.json").read_text())
    URL["klx"]="https://huggingface.co/KarLexAI/Kimi-K3.1-Pro-GGUF/resolve/"+data["revision"]+"/"
    rows=json.loads(signed.read_text())["experts"]
    samples=json.loads((HERE/"refit.json").read_text())
    keys=[(s["layer"],s["expert"],s["projection"]) for s in samples]
    if len(rows)!=12 or len(set(keys))!=36 or [(r["layer"],r["expert"]) for r in rows]!=sorted(set(k[:2] for k in keys)):
        raise ValueError("need all twelve matched expert results")
    klx={(s["layer"],s["expert"],s["projection"]):s for s in data["records"]}
    result=[]
    for row in rows:
        l,e=row["layer"],row["expert"]
        x=projected(cache,l,download,False,"refit-directions.json")
        ref,weights={},{}
        for s in samples:
            if (s["layer"],s["expert"])!=(l,e):
                continue
            p=s["projection"]
            spec=klx[l,e,p]
            name=cache/f"{l}-{e}-{p}"
            shape=(3584,3072) if p=="down" else (3072,3584)
            ref[p]=original(fetch(name.with_suffix(".bin"),s["original"],"original",download),*shape)
            path=fetch(name.with_suffix(".klx"),spec["source"],"klx",download)
            blocks=np.fromfile(path,np.uint8).reshape(shape[0],-1)
            weights[p]=gguf.dequantize(blocks,gguf.GGMLQuantizationType[spec["quant"]])
            if weights[p].shape!=shape or not np.isfinite(weights[p]).all():
                raise ValueError("bad GGUF matrix")
        score=error(apply(weights,x),apply(ref,x))
        result.append(dict(layer=l,expert=e,klx=dict(projected=score),
                           **{k:dict(projected=row[k]["projected"]) for k in ["encode","refine"]}))
    return dict(revision=data["revision"],summary={k:summarize(result,"klx",k)["projected"]
                for k in ("encode","refine")},experts=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("signed",type=Path)
    p.add_argument("--cache",type=Path,default=Path(".pro/refit"))
    p.add_argument("--download",action="store_true")
    a=p.parse_args()
    print(json.dumps(compare(a.cache,a.signed,a.download),indent=2,allow_nan=False))
