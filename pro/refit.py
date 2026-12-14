"""Fit one down-projection gain while preserving the published masks and codes."""
import sys
import json
from pathlib import Path
import re
import struct
import numpy as np

from measure import decode, original
from output_probe import apply


def codebook(path):
    values = re.findall(r"0x[0-9a-fA-F]{4}", Path(path).read_text())
    if len(values)!=18432:
        raise ValueError("wrong TVM10 codebook")
    return np.array([int(x,16) for x in values],np.uint16).view(np.float16)


def factor(estimate, target):
    energy = np.vdot(estimate,estimate)
    return float(np.vdot(estimate,target)/energy) if energy>0 else 1.


def fit(reference, published, record):
    # Independent of both sets of evaluation inputs. Minimize output error
    # between 1 and the down matrix optimum, with an additional 15% cap.
    x = np.random.default_rng(241203).standard_normal((3584,128),dtype=np.float32)
    matrix = factor(published["down"],reference["down"])
    output = factor(apply(published,x),apply(reference,x))
    if not np.isfinite([matrix,output]).all():
        raise ValueError("nonfinite fit")
    ratio = np.clip(output, max(.85,min(1.,matrix)), min(1.15,max(1.,matrix)))
    if not struct.unpack_from("<I",record,28)[0] & 4:
        raise ValueError("missing record gain")
    gain, = struct.unpack_from("<f",record,52)
    data = bytearray(record)
    struct.pack_into("<f",data,52,gain*ratio)
    return bytes(data)


def evaluate_refit(cache, limit, directions, download, fetch, error, projected):
    HERE = Path(__file__).resolve().parent
    samples = json.loads((HERE/"refit.json").read_text())
    table = codebook(".pro/tables.h")
    inputs = {"gaussian":np.random.default_rng(710446).standard_normal((3584,128),dtype=np.float32)}
    pairs = sorted({(s["layer"],s["expert"]) for s in samples})
    results = []
    cache.mkdir(parents=True,exist_ok=True)
    for layer,expert in pairs[:limit]:
        if directions:
            inputs["projected"] = projected(cache,layer,download,False,"refit-directions.json")
        ref,base,raw = {},{},{}
        for s in samples:
            if (s["layer"],s["expert"])!=(layer,expert):
                continue
            p=s["projection"]
            key=cache/f"{layer}-{expert}-{p}"
            src=fetch(key.with_suffix(".bin"),s["original"],"original",download)
            raw[p]=fetch(key.with_suffix(".base"),s["published"],"published",download).read_bytes()
            ref[p]=original(src,*((3584,3072) if p=="down" else (3072,3584)))
            base[p]=decode(raw[p],table)
        fitted=fit(ref,base,raw["down"])
        candidate=dict(base,down=decode(fitted,table))
        row=dict(layer=layer,expert=expert,gain_before=struct.unpack_from("<f",raw["down"],52)[0],
                 gain_after=struct.unpack_from("<f",fitted,52)[0])
        targets={k:apply(ref,v) for k,v in inputs.items()}
        for label,w in [("published",base),("refit",candidate)]:
            row[label]={k:error(apply(w,v),targets[k]) for k,v in inputs.items()}
            row[label]["down"]=error(w["down"],ref["down"])
        print(f"Layer {layer}, expert {expert}",file=sys.stderr,flush=True)
        results.append(row)
    return dict(summary=summarize(results,"published","refit"),experts=results)


def summarize(results,old,label):
    stats={}
    for metric in results[0][old]:
        a,b=(np.array([r[key][metric] for r in results]) for key in (old,label))
        stats[metric]=dict(before=float(a.mean()),after=float(b.mean()),
            reduction_pct=float(100*(1-b.mean()/a.mean())),better=int(sum(b<a)),
            tied=int(sum(b==a)),worse=int(sum(b>a)))
    return stats
