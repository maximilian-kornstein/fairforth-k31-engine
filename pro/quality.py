"""Paired CPU experiment. Writes JSON to stdout. No full model required."""
import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from measure import decode, original
from output_probe import apply
from profiles import choose, PROFILES
from refit import codebook, summarize, evaluate_refit

HERE = Path(__file__).resolve().parent
URL = {
    "original": "https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/",
    "published": "https://huggingface.co/maxkornstein/Fairforth-K3.1/resolve/d76b8a7015b32d186adf1753cc6931cf36ab4db1/"
}


def fetch(path, spec, repo, download):
    name, start, size, expected = spec
    if not path.exists() and download:
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp)/"part"
            status = subprocess.check_output([
                "curl", "-fsSL", "--retry", "2", "--max-time", "180", "--max-filesize", str(size),
                "--range", f"{start}-{start+size-1}", "-o", str(part), "-w", "%{http_code}", URL[repo]+name
            ])
            if status != b"206" or hashlib.sha256(part.read_bytes()).hexdigest() != expected:
                raise ValueError(f"unexpected server response for {name}")
            part.replace(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Use --download to fetch samples.")
    if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"invalid sample {path}")
    return path


def projected(cache, layer, download, uniform, manifest=None):
    ranges = json.loads((HERE/(manifest or ("directions.json" if uniform else "confirm-directions.json"))).read_text())

    def bf16(name):
        path = fetch(cache/name, ranges[name], "original", download)
        return (np.fromfile(path, "<u2").astype(np.uint32) << 16).view(np.float32)

    emb = bf16("embedding.bin").reshape(128,7168).T
    normalized = emb / np.sqrt(np.mean(emb**2, axis=0, keepdims=True)+1e-5)
    return bf16(f"{layer}-proj.bin").reshape(3584,7168) @ (bf16(f"{layer}-norm.bin")[:,None]*normalized)


def error(out, ref):
    return float(np.linalg.norm(out-ref)/np.linalg.norm(ref))


def evaluate(cache, limit, directions, download, uniform=False):
    samples = json.loads((HERE/("fresh.json" if uniform else "confirm.json")).read_text())
    table = codebook(".pro/tables.h")
    gaussian = np.random.default_rng(710446).standard_normal((3584,128),dtype=np.float32)
    pairs = sorted({(s["layer"],s["expert"]) for s in samples})
    results = []
    cache.mkdir(parents=True, exist_ok=True)
    for layer,expert in pairs[:limit]:
        print(f"Layer {layer}, expert {expert}",file=sys.stderr,flush=True)
        inputs = {"gaussian": gaussian}
        if directions:
            inputs["projected"] = projected(cache, layer, download, uniform)
        weights = {k:{} for k in ["original","published","prior710",*PROFILES]}
        row = dict(layer=layer,expert=expert)
        for s in samples:
            if (s["layer"],s["expert"]) != (layer,expert):
                continue
            p = s["projection"]
            base = cache/f"{layer}-{expert}-{p}"
            src = fetch(base.with_suffix(".bin"),s["original"],"original",download)
            raw = fetch(base.with_suffix(".base"),s["published"],"published",download).read_bytes()
            width = min(struct.unpack_from("<II",raw,8))
            if row.setdefault("width",width) != width:
                raise ValueError("inconsistent source widths")
            dims = (3584,3072) if p=="down" else (3072,3584)
            weights["original"][p] = original(src,*dims)
            weights["published"][p] = decode(raw,table)
            for label in ["prior710",*PROFILES]:
                a = None if label=="prior710" else choose(label,p,width,len(raw),uniform)
                if a and not a.base:
                    weights[label][p] = weights["published"][p]
                    continue
                with tempfile.TemporaryDirectory() as tmp:
                    dest = Path(tmp)/"encoded"
                    subprocess.run([".pro/encode",p,src,dest,*(a.flags() if a else [])],
                                   check=True,stdout=subprocess.DEVNULL)
                    if a and dest.stat().st_size != a.size:
                        raise ValueError("allocation mismatch")
                    weights[label][p] = decode(dest.read_bytes(),table)
        ref = weights.pop("original")
        target = {k: apply(ref,v) for k,v in inputs.items()}
        for label, matrices in weights.items():
            row[label] = {p:error(matrices[p],ref[p]) for p in sorted(ref)}
            row[label]["mean_matrix"] = float(np.mean(list(row[label].values())))
            row[label].update({k:error(apply(matrices,v),target[k]) for k,v in inputs.items()})
        results.append(row)
    summary = {}
    for label,old in [("446","published"),("710","prior710")]:
        summary[label] = summarize(results,old,label)
    return dict(summary=summary,experts=results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,default=Path(".pro/quality"))
    ap.add_argument("--limit",type=int,choices=range(1,13),default=12)
    ap.add_argument("--projected",action="store_true",help="also test projected token embeddings")
    ap.add_argument("--download",action="store_true",help="fetch missing pinned samples only")
    ap.add_argument("--uniform",action="store_true",help="reproduce the rejected 446 allocation and first sample")
    ap.add_argument("--refit",action="store_true",help="test a same-size 446 gain correction on separate experts")
    args = ap.parse_args()
    if args.refit:
        if args.uniform:
            ap.error("choose one experiment")
        report = evaluate_refit(args.cache,args.limit,args.projected,args.download,fetch,error,projected)
    else:
        report = evaluate(args.cache,args.limit,args.projected,args.download,args.uniform)
    print(json.dumps(report,allow_nan=False,indent=2))
