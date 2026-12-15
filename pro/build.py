"""Experimental full-width TVM10 builder for the pinned K3.1 checkpoints.
No network requests. Build banks separately, then stream into an 11-part GGUF.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from typing import NamedTuple

if __package__:
    from .profiles import choose, PROFILES
else:
    from profiles import choose, PROFILES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
DEST = "Fairforth-K31-710-experimental"
SHARDS = [s.split() for s in (ROOT/"release/parts.txt").read_text().splitlines()]
SOURCE_HASHES = json.loads((ROOT/"pro/sources.json").read_text())
COUNT = 896
HEADER = 372800
PROJ = {"gate": ("w1",3072,3584,2495488), "up": ("w3",3072,3584,2495488),
        "down": ("w2",3584,3072,3007296)}
PATTERN = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.f5vb")


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Layout(NamedTuple):
    path: Path
    offsets: list
    records: list
    published_index: bytes

    def header(self, proj):
        result = index(proj,self.sizes)
        # Preserve shape, flags, rate and hidden-unit masks on copied records.
        for i,a in enumerate(self.records):
            if a.base:
                continue
            start = 64+32*i+12
            mask = 64+32*COUNT+384*i
            result[start:start+20] = self.published_index[start:start+20]
            result[mask:mask+384] = self.published_index[mask:mask+384]
        return result

    @property
    def sizes(self):
        return [r.size for r in self.records]


def layouts(parts, profile):
    """Read the original bank indexes. Bind decisions to the exact published layout."""
    require(parts is not None, "provide --parts with --profile")
    result = {}
    widths = {}
    hashes = hashlib.sha256()
    retained = {}
    for i,(size,_,name) in enumerate(SHARDS,1):
        path = parts/name
        require(path.stat().st_size==int(size), "unexpected shard length")
        head, rows = directory(path,i)
        with path.open("rb") as f:
            for off,tensor,dim,_ in rows:
                match = PATTERN.fullmatch(tensor)
                if not match:
                    continue
                require(tensor not in result,"duplicate bank")
                layer,proj = match.groups()
                base = len(head)+off
                f.seek(base)
                data = f.read(HEADER)
                hashes.update(tensor.encode())
                hashes.update(struct.pack("<IQ",i,base))
                hashes.update(data)
                end, = struct.unpack_from("<Q",head,dim)
                offsets,records = [],[]
                cursor = HEADER
                for expert in range(COUNT):
                    pos,n,m,d = struct.unpack_from("<QIII",data,64+32*expert)
                    w,k = (d,m) if proj=="down" else (m,d)
                    require(pos==cursor and k==3584 and widths.setdefault((layer,expert),w)==w,
                            "inconsistent bank records")
                    cursor += n
                    offsets.append(base+pos)
                    allocation = choose(profile,proj,w,n)
                    require(retained.setdefault((layer,expert),not allocation.base)==(not allocation.base),
                            "cannot mix copied and restored projections")
                    records.append(allocation)
                require(cursor==end,"bad bank extent")
                result[tensor] = Layout(path,offsets,records,data)
    require(hashes.hexdigest()=="431c0f18434e71ea791f8788172dca57c78d0a7a6a7e8c0804a0d3a7191cf3cc","expected pinned Fairforth bank indexes")
    return result


def index(proj, sizes=None):
    _, m, d, size = PROJ[proj]
    if sizes is None:
        sizes = [size]*COUNT
    require(len(sizes)==COUNT and all(n>0 and n%64==0 for n in sizes),"invalid record sizes")
    data = bytearray(HEADER)
    struct.pack_into("<4s5I2Q2IQ",data,0,b"F5VB",1,COUNT,m,d,64,HEADER,sum(sizes),0,96,64+32*COUNT)
    cursor = HEADER
    for i,n in enumerate(sizes):
        struct.pack_into("<QIII",data,64+32*i,cursor,n,m,d)
        cursor += n
    data[64+32*COUNT:] = b'\xff'*(HEADER-64-32*COUNT)
    return data


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8<<20), b""):
            h.update(block)
    return h.hexdigest()


def read_matrix(f, metadata, base, layer, expert, proj):
    w, m, d, _ = PROJ[proj]
    prefix = f"language_model.model.layers.{layer}.block_sparse_moe.experts.{expert}.{w}.weight_"
    parts = []
    for kind, width in (("packed",d//2),("scale",d//32)):
        info = metadata[prefix+kind]
        a,b = info["data_offsets"]
        require(info["dtype"]=="U8" and info["shape"]==[m,width] and 0<=a<b and b-a==m*width,
                "unexpected MXFP4 layout")
        f.seek(base+a)
        data = f.read(b-a)
        require(len(data)==b-a,"short safetensors read")
        parts.append(data)
    return b"".join(parts)


def save_json(path, info):
    stage = path.with_name(path.name+".tmp")
    stage.write_text(json.dumps(info, indent=2))
    os.replace(stage, path)


def identity(path):
    s=path.stat()
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns


def verify_source(path):
    key=identity(path)
    value=digest(path)
    require(value==SOURCE_HASHES[path.name] and identity(path)==key, "source shard does not match pinned revision")
    return key,value


def bank(folder, dest, layer, proj, encoder, profile=None, layout=None, verified=None):
    src = folder/f"model-{layer+1:05d}-of-000096.safetensors"
    name = f"blk.{layer}.ffn_{proj}_exps.f5vb"
    dest.mkdir(exist_ok=True, parents=True)
    path = dest/name
    require(bool(profile)==bool(layout), "missing layout or profile")
    sizes = layout.sizes if layout else [PROJ[proj][3]]*COUNT
    header = layout.header(proj) if layout else index(proj,sizes)
    key,sha = verify_source(src) if verified is None else verified
    require(identity(src)==key,"source changed after verification")
    info = {"bank":name, "source_revision":SOURCE, "source_sha256":sha, "encoder_sha256":digest(encoder)}
    if profile:
        info.update(profile=profile, index_sha256=hashlib.sha256(header).hexdigest())
    require(info["source_sha256"]==SOURCE_HASHES[src.name], "source shard does not match pinned revision")
    manifest = dest/(name+".json")
    if manifest.exists():
        old = json.loads(manifest.read_text())
        require(all(old[k]==v for k,v in info.items()) and digest(path)==old["sha256"], "stale or corrupt bank")
        print(name,"verified")
        return
    job = dest/(name+".partial")
    checkpoint = dest/(name+".progress")
    if checkpoint.exists():
        progress = json.loads(checkpoint.read_text())
        require(progress["inputs"]==info, "changed input during resume")
        if path.exists() and not job.exists() and progress["complete"]==COUNT:
            os.replace(path,job)
        require(job.exists() or progress["complete"]==0,"missing partial bank")
    else:
        require(not path.exists() and not job.exists(),"untracked bank data")
        progress = dict(inputs=info, complete=0, prefix=hashlib.sha256(header).hexdigest())
        save_json(checkpoint,progress)
    if progress["complete"]==0 and (not job.exists() or job.stat().st_size<HEADER):
        with job.open("wb") as f:
            f.write(header)
            f.flush()
            os.fsync(f.fileno())
    with src.open("rb") as f, job.open("r+b") as output, tempfile.TemporaryDirectory() as tmp:
        n = int.from_bytes(f.read(8),"little")
        require(0<n<64<<20, "invalid header size")
        meta = json.loads(f.read(n))
        require(output.read(HEADER)==header,"bad bank index")
        start = progress["complete"]
        require(0<=start<=COUNT and HEADER+sum(sizes[:start])<=job.stat().st_size, "unexpected partial file")
        prefix=hashlib.sha256(header)
        for size in sizes[:start]:
            prefix.update(output.read(size))
        require(prefix.hexdigest()==progress["prefix"], "corrupt checkpoint data")
        output.truncate()
        raw = Path(tmp)/"source"
        record = Path(tmp)/"record"
        for i in range(start,COUNT):
            size = sizes[i]
            allocation = layout.records[i] if layout else None
            if allocation and not allocation.base:
                with layout.path.open("rb") as published:
                    published.seek(layout.offsets[i])
                    result = published.read(size)
            else:
                raw.write_bytes(read_matrix(f,meta,n+8,layer,i,proj))
                args = allocation.flags() if allocation else []
                subprocess.run([str(encoder.resolve()),proj,str(raw),str(record),*args],
                               check=True,stdout=subprocess.DEVNULL)
                result = record.read_bytes()
            require(len(result)==size and result[:4]==b"F5T1","unexpected encoder output")
            output.write(result)
            prefix.update(result)
            if (i+1)%8==0 or i+1==COUNT:
                output.flush()
                os.fsync(output.fileno())
                progress.update(complete=i+1, prefix=prefix.hexdigest())
                save_json(checkpoint,progress)
                print(name,i+1,flush=True)
    require(identity(src)==key and digest(encoder)==info["encoder_sha256"],"input changed during encoding")
    info["sha256"] = digest(job)
    require(info["sha256"]==prefix.hexdigest(),"bank readback failed")
    os.replace(job,path)
    save_json(manifest,info)
    checkpoint.unlink()


def directory(path, part):
    # Restricted to the exact pinned Fairforth layout. split.tensors.count is the final KV.
    with path.open("rb") as f:
        data = f.read(8<<20 if part==1 else 65536)
    require(data[:8]==b"GGUF\x03\0\0\0","expected GGUF v3")
    count, = struct.unpack_from("<Q",data,8)
    key = b"split.tensors.count"
    cursor = data.rindex(key)+len(key)+8
    entries=[]
    for _ in range(count):
        length, = struct.unpack_from("<Q",data,cursor)
        cursor += 8
        name=data[cursor:cursor+length].decode()
        cursor+=length
        rank,=struct.unpack_from("<I",data,cursor)
        dims=cursor+4
        cursor=dims+8*rank
        typ,offset=struct.unpack_from("<IQ",data,cursor)
        if name.endswith(".f5vb"):
            require(rank==1 and typ==24 and PATTERN.fullmatch(name),"bad bank entry")
        entries.append((offset,name,dims,cursor+4))
        cursor+=12
    header=bytearray(data[:(cursor+63)//64*64])
    require(len(header)>=cursor,"truncated directory")
    return header,sorted(entries)


def replace_header(path, part, ledger):
    head, rows=directory(path,part)
    if part==1:
        start=head.index(b"f5vb.ledger")+23
        length,=struct.unpack_from("<Q",head,start-8)
        old=json.loads(head[start:start+length])
        require(set(old)==set(ledger),"incomplete bank set")
        for k,v in ledger.items():
            require(old[k]["nominal"]==v["nominal"] and old[k]["slots"]==COUNT,"bank shape changed")
        blob=json.dumps(ledger,sort_keys=True).encode()
        require(len(blob)==length,"ledger length changed")
        head[start:start+length]=blob
    writes=[]
    base=len(head)
    new_offset=0
    end=path.stat().st_size-base
    for i,(offset,name,dims,loc) in enumerate(rows):
        length=(rows[i+1][0] if i+1<len(rows) else end)-offset
        require(offset%64==0 and length>0,"invalid original offsets")
        if name.endswith(".f5vb"):
            require(struct.unpack_from("<Q",head,dims)[0]==length,"unexpected bank padding")
            length=ledger[name]["bytes"]
            struct.pack_into("<Q",head,dims,length)
        struct.pack_into("<Q",head,loc,new_offset)
        writes.append((base+offset,name,length))
        new_offset+=length
    return head,writes


def plan(parts, layouts_by_name=None):
    ledger={}
    for layer in range(1,93):
        for proj,(_,m,d,size) in PROJ.items():
            name = f"blk.{layer}.ffn_{proj}_exps.f5vb"
            payload = sum(layouts_by_name[name].sizes) if layouts_by_name else COUNT*size
            ledger[name]=dict(bytes=HEADER+payload,nominal=[m,d],sha256="0"*64,slots=COUNT)
    seen=set()
    total=0
    for i,(size,_,name) in enumerate(SHARDS,1):
        path=parts/name
        require(path.stat().st_size==int(size),"wrong shard length")
        head,writes=replace_header(path,i,ledger)
        total+=len(head)+sum(row[2] for row in writes)
        for _,tensor,_ in writes:
            require(tensor not in seen, "duplicate tensor")
            seen.add(tensor)
    require(set(ledger)<=seen and len(seen)==2693,"missing tensors")
    print(f"{len(ledger)} banks, {len(seen)} tensors, {total:,} projected bytes")
    return ledger


def assemble(parts, banks, dest, profile=None, resume=False):
    mapping = layouts(parts,profile) if profile else {}
    ledger=plan(parts,mapping)
    prefix = f"Fairforth-K31-{profile}-candidate" if profile else DEST
    require(resume or not dest.exists(),"choose a new output directory")
    encoders=set()
    for name,v in ledger.items():
        info=json.loads((banks/(name+".json")).read_text())
        require(info["source_revision"]==SOURCE and (banks/name).stat().st_size==v["bytes"],"unexpected bank")
        layer=int(PATTERN.fullmatch(name)[1])
        require(info["source_sha256"]==SOURCE_HASHES[f"model-{layer+1:05d}-of-000096.safetensors"],"wrong source checksum")
        require(info["bank"]==name, "bank identity mismatch")
        require(info.get("profile")==profile, "mixed profiles")
        if profile:
            proj = PATTERN.fullmatch(name)[2]
            header = mapping[name].header(proj)
            with (banks/name).open("rb") as f:
                require(f.read(HEADER)==header and info["index_sha256"]==hashlib.sha256(header).hexdigest(),
                        "bank layout mismatch")
        encoders.add(info["encoder_sha256"])
        v["sha256"]=info["sha256"]
    require(len(encoders)==1,"do not mix encoders")
    for _,checksum,part in SHARDS:
        require(digest(parts/part)==checksum,"original shard failed SHA-256")
    dest.mkdir(parents=True,exist_ok=resume)
    manifest=dest/".assembly.json"
    job=dict(profile=profile,encoder=next(iter(encoders)),parts=SHARDS,ledger=ledger)
    if manifest.exists():
        state=json.loads(manifest.read_text())
        require(resume and state["job"]==job,"changed assembly inputs")
    else:
        require(not any(dest.iterdir()),"output directory is not empty")
        state=dict(job=job,completed={})
        save_json(manifest,state)
    with (dest/"SHA256SUMS.partial").open("w") as sums:
        for i,(_,_,name) in enumerate(SHARDS,1):
            head,writes=replace_header(parts/name,i,ledger)
            out=dest/f"{prefix}-{i:05d}-of-00011.gguf"
            tmp=out.with_suffix(".partial")
            if out.name in state["completed"]:
                expected=state["completed"][out.name]
                saved=out if out.exists() else tmp
                require(saved.is_file() and digest(saved)==expected,"corrupt completed shard")
                if saved==tmp:
                    os.replace(tmp,out)
                sums.write(f"{expected}  {out.name}\n")
                continue
            require(not out.exists() and not tmp.is_symlink(),"unexpected output file")
            sha=hashlib.sha256(head)
            with tmp.open("wb") as f, (parts/name).open("rb") as source:
                f.write(head)
                for off,tensor,length in writes:
                    is_bank=tensor in ledger
                    reader=(banks/tensor).open("rb") if is_bank else source
                    try:
                        reader.seek(0 if is_bank else off)
                        if is_bank and profile=="446":
                            # Verify even resumed banks against the hash-checked original shards.
                            layout = mapping[tensor]
                            bank_header = reader.read(HEADER)
                            for j,a in enumerate(layout.records):
                                if not a.base:
                                    source.seek(layout.offsets[j])
                                    loc, = struct.unpack_from("<Q",bank_header,64+32*j)
                                    reader.seek(loc)
                                    require(reader.read(a.size)==source.read(a.size),"copied record mismatch")
                            reader.seek(0)
                        h=hashlib.sha256()
                        while length:
                            chunk=reader.read(min(length,8<<20))
                            require(chunk,"short tensor")
                            f.write(chunk)
                            sha.update(chunk)
                            if is_bank:
                                h.update(chunk)
                            length-=len(chunk)
                        if is_bank:
                            require(h.hexdigest()==ledger[tensor]["sha256"],"bank failed SHA-256")
                    finally:
                        if is_bank:
                            reader.close()
                f.flush()
                os.fsync(f.fileno())
            expected=sha.hexdigest()
            require(digest(tmp)==expected,"shard readback failed")
            state["completed"][out.name]=expected
            save_json(manifest,state)
            os.replace(tmp,out)
            sums.write(f"{expected}  {out.name}\n")
    os.replace(dest/"SHA256SUMS.partial",dest/"SHA256SUMS")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    for mode in ("plan","assemble"):
        cmd=sub.add_parser(mode)
        cmd.add_argument("parts",type=Path)
        cmd.add_argument("--profile",choices=PROFILES)
        if mode=="assemble":
            cmd.add_argument("banks",type=Path)
            cmd.add_argument("output",type=Path)
    for mode in ("bank","all"):
        cmd=sub.add_parser(mode)
        cmd.add_argument("source",type=Path)
        cmd.add_argument("banks",type=Path)
        cmd.add_argument("encoder",type=Path)
        cmd.add_argument("--profile",choices=PROFILES,required=mode=="all")
        cmd.add_argument("--parts",type=Path,required=mode=="all")
        if mode=="bank":
            cmd.add_argument("layer",type=int,choices=range(1,93))
            cmd.add_argument("projection",choices=PROJ)
    a=parser.parse_args()
    if a.mode=="assemble":
        assemble(a.parts,a.banks,a.output,a.profile)
    else:
        mapping=layouts(a.parts,a.profile) if a.profile else {}
        if a.mode=="plan":
            plan(a.parts,mapping)
        elif a.mode=="bank":
            name=f"blk.{a.layer}.ffn_{a.projection}_exps.f5vb"
            bank(a.source,a.banks,a.layer,a.projection,a.encoder,a.profile,mapping.get(name))
        else:
            plan(a.parts,mapping)
            for name,layout in mapping.items():
                layer,proj=PATTERN.fullmatch(name).groups()
                bank(a.source,a.banks,int(layer),proj,a.encoder,a.profile,layout)
