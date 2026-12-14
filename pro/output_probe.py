"""Exercise one entire expert at a time with synthetic inputs. Run after measure.py."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from measure import original, decode


def apply(weights, inputs):
    gate = weights["gate"] @ inputs
    up = weights["up"] @ inputs
    # Kimi K3.1 Pro SiTU, activation_situ_beta=4, activation_situ_linear_beta=25.
    active = 4 * np.tanh(gate/4) / (1+np.exp(-gate)) * (25*np.tanh(up/25))
    return weights["down"] @ active


def probe(cache, header):
    table = np.array([int(x,16) for x in re.findall(r"0x[0-9a-fA-F]{4}",header.read_text())],np.uint16).view(np.float16)
    if len(table)!=18432:
        raise ValueError("wrong table size")
    samples=json.loads(Path(__file__).with_name("samples.json").read_text())
    inputs=np.random.default_rng(710).standard_normal((3584,64),dtype=np.float32)
    rows=[]
    for layer, expert in sorted({(s['layer'],s['expert']) for s in samples}):
        matrices={"original":{}, "published":{}, "prototype":{}}
        for s in samples:
            if (s['layer'],s['expert']) != (layer,expert):
                continue
            proj=s["projection"]
            base=cache/f"{layer}-{expert}-{proj}"
            for k, ext in [("original",".bin"),("published",".base"),("prototype",".f5t")]:
                path=base.with_suffix(ext)
                data=path.read_bytes()
                if k!="prototype" and hashlib.sha256(data).hexdigest()!=s[k][-1]:
                    raise ValueError(f"invalid input {path}")
                dims=(3584,3072) if proj=="down" else (3072,3584)
                matrices[k][proj]=original(path,*dims) if k=="original" else decode(data,table)
        reference=apply(matrices["original"],inputs)
        row=dict(layer=layer,expert=expert,split="development" if layer==1 else "holdout")
        for k in ["published","prototype"]:
            out=apply(matrices[k],inputs)
            row[k]=float(np.linalg.norm(out-reference)/np.linalg.norm(reference))
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("header",type=Path)
    args=parser.parse_args()
    print(json.dumps(probe(args.cache,args.header),indent=2,allow_nan=False))
