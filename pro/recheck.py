"""Recheck the two down projections that regressed in the original 710 pilot."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from quality import HERE, codebook, decode, error, fetch, original
from profiles import choose


def run(cache, download):
    cache.mkdir(exist_ok=True,parents=True)
    table=codebook(".pro/tables.h")
    rows=[]
    for sample in json.loads((HERE/"samples.json").read_text()):
        layer,expert=sample["layer"],sample["expert"]
        if (layer,expert) not in [(21,0),(67,11)] or sample["projection"]!="down":
            continue
        prefix=cache/f"{layer}-{expert}-down"
        src=fetch(prefix.with_suffix(".bin"),sample["original"],"original",download)
        published=fetch(prefix.with_suffix(".base"),sample["published"],"published",download).read_bytes()
        ref=original(src,3584,3072)
        row=dict(layer=layer,expert=expert,published=error(decode(published,table),ref))
        a=choose("710","down",3072,len(published))
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"record"
            for label,flags in [("prior710",[]),("710",a.flags())]:
                subprocess.run([".pro/encode","down",src,out,*flags],check=True,stdout=subprocess.DEVNULL)
                row[label]=error(decode(out.read_bytes(),table),ref)
        rows.append(row)
    if len(rows)!=2:
        raise ValueError("missing pilot cases")
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path(".pro/quality"))
    parser.add_argument("--download",action="store_true")
    args=parser.parse_args()
    print(json.dumps(run(args.cache,args.download),allow_nan=False,indent=2))
