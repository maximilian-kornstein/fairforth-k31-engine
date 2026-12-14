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


def index(proj):
    _, m, d, size = PROJ[proj]
    data = bytearray(HEADER)
    struct.pack_into("<4s5I2Q2IQ",data,0,b"F5VB",1,COUNT,m,d,64,HEADER,COUNT*size,0,96,64+32*COUNT)
    for i in range(COUNT):
        struct.pack_into("<QIII",data,64+32*i,HEADER+size*i,size,m,d)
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


def bank(folder, dest, layer, proj, encoder):
    src = folder/f"model-{layer+1:05d}-of-000096.safetensors"
    name = f"blk.{layer}.ffn_{proj}_exps.f5vb"
    dest.mkdir(exist_ok=True, parents=True)
    path = dest/name
    size = PROJ[proj][3]
    info = {"bank":name, "source_revision":SOURCE, "source_sha256":digest(src), "encoder_sha256":digest(encoder)}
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
        require(job.exists(),"missing partial bank")
    else:
        with job.open("xb") as f:
            f.write(index(proj))
        progress = dict(inputs=info, complete=0, prefix=digest(job))
        save_json(checkpoint,progress)
    with src.open("rb") as f, job.open("r+b") as output, tempfile.TemporaryDirectory() as tmp:
        n = int.from_bytes(f.read(8),"little")
        require(0<n<64<<20, "invalid header size")
        meta = json.loads(f.read(n))
        require(output.read(HEADER)==index(proj),"bad bank index")
        start = progress["complete"]
        require(0<=start<=COUNT and HEADER+start*size<=job.stat().st_size, "unexpected partial file")
        prefix=hashlib.sha256(index(proj))
        for _ in range(start):
            prefix.update(output.read(size))
        require(prefix.hexdigest()==progress["prefix"], "corrupt checkpoint data")
        output.truncate()
        raw = Path(tmp)/"source"
        record = Path(tmp)/"record"
        for i in range(start,COUNT):
            raw.write_bytes(read_matrix(f,meta,n+8,layer,i,proj))
            subprocess.run([str(encoder.resolve()),proj,str(raw),str(record)],check=True,stdout=subprocess.DEVNULL)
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


def plan(parts):
    ledger={}
    for layer in range(1,93):
        for proj,(_,m,d,size) in PROJ.items():
            ledger[f"blk.{layer}.ffn_{proj}_exps.f5vb"]=dict(bytes=HEADER+COUNT*size,nominal=[m,d],sha256="0"*64,slots=COUNT)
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


def assemble(parts, banks, dest):
    ledger=plan(parts)
    require(not dest.exists(),"choose a new output directory")
    encoders=set()
    for name,v in ledger.items():
        info=json.loads((banks/(name+".json")).read_text())
        require(info["source_revision"]==SOURCE and (banks/name).stat().st_size==v["bytes"],"unexpected bank")
        layer=int(PATTERN.fullmatch(name)[1])
        require(info["source_sha256"]==SOURCE_HASHES[f"model-{layer+1:05d}-of-000096.safetensors"],"wrong source checksum")
        require(info["bank"]==name, "bank identity mismatch")
        encoders.add(info["encoder_sha256"])
        v["sha256"]=info["sha256"]
    require(len(encoders)==1,"do not mix encoders")
    for _,checksum,part in SHARDS:
        require(digest(parts/part)==checksum,"original shard failed SHA-256")
    dest.mkdir(parents=True)
    with (dest/"SHA256SUMS.partial").open("x") as sums:
        for i,(_,_,name) in enumerate(SHARDS,1):
            head,writes=replace_header(parts/name,i,ledger)
            out=dest/f"{DEST}-{i:05d}-of-00011.gguf"
            tmp=out.with_suffix(".partial")
            with tmp.open("xb") as f, (parts/name).open("rb") as source:
                f.write(head)
                for off,tensor,length in writes:
                    is_bank=tensor in ledger
                    reader=(banks/tensor).open("rb") if is_bank else source
                    try:
                        reader.seek(0 if is_bank else off)
                        h=hashlib.sha256()
                        while length:
                            chunk=reader.read(min(length,8<<20))
                            require(chunk,"short tensor")
                            f.write(chunk)
                            if is_bank:
                                h.update(chunk)
                            length-=len(chunk)
                        if is_bank:
                            require(h.hexdigest()==ledger[tensor]["sha256"],"bank failed SHA-256")
                    finally:
                        if is_bank:
                            reader.close()
            os.replace(tmp,out)
            sums.write(f"{digest(out)}  {out.name}\n")
    os.replace(dest/"SHA256SUMS.partial",dest/"SHA256SUMS")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    for mode in ("plan","assemble"):
        cmd=sub.add_parser(mode)
        cmd.add_argument("parts",type=Path)
        if mode=="assemble":
            cmd.add_argument("banks",type=Path)
            cmd.add_argument("output",type=Path)
    cmd=sub.add_parser("bank")
    cmd.add_argument("source",type=Path)
    cmd.add_argument("banks",type=Path)
    cmd.add_argument("encoder",type=Path)
    cmd.add_argument("layer",type=int,choices=range(1,93))
    cmd.add_argument("projection",choices=PROJ)
    a=parser.parse_args()
    if a.mode=="plan":
        plan(a.parts)
    elif a.mode=="bank":
        bank(a.source,a.banks,a.layer,a.projection,a.encoder)
    else:
        assemble(a.parts,a.banks,a.output)
