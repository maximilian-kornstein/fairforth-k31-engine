"""Count published record sizes using only GGUF directories and F5VB indexes."""
from collections import Counter
from pathlib import Path
import argparse
import json
import struct

from build import COUNT, HEADER, PATTERN, PROJ, SHARDS, directory, require


def audit(parts):
    counts=Counter()
    larger=Counter()
    extra=Counter()
    widths={}
    names=set()
    for i,(size,_,name) in enumerate(SHARDS,1):
        path=parts/name
        require(path.stat().st_size==int(size),"unexpected file size")
        header, entries=directory(path,i)
        with path.open("rb") as f:
            for off,tensor,dim,_ in entries:
                match=PATTERN.fullmatch(tensor)
                if not match:
                    continue
                require(tensor not in names, "duplicate bank")
                names.add(tensor)
                layer,proj=match.groups()
                f.seek(len(header)+off)
                data=f.read(HEADER)
                require(data[:4]==b"F5VB" and struct.unpack_from("<I",data,8)[0]==COUNT,"invalid F5VB index")
                end=struct.unpack_from("<Q",header,dim)[0]
                for expert in range(COUNT):
                    pos,n,m,d=struct.unpack_from("<QIII",data,64+32*expert)
                    shape=(d,m) if proj=="down" else (m,d)
                    require(shape in [(2560,3584),(3072,3584)] and HEADER<=pos<pos+n<=end,"invalid record")
                    require(widths.setdefault((layer,expert),shape[0])==shape[0],"inconsistent coordinates")
                    counts[proj]+=1
                    if n>PROJ[proj][-1]:
                        larger[proj]+=1
                        extra[proj]+=n-PROJ[proj][-1]
    require(len(names)==276 and len(widths)==82432,"incomplete model")
    return dict(experts_by_width=dict(Counter(widths.values())),records=dict(counts),
                published_larger_records=dict(larger),extra_bytes_to_keep_larger=dict(extra))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts",type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.parts),indent=2))
