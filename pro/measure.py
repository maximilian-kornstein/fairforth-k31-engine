"""Independent readback of a TVM10 record into the original matrix basis."""
import argparse
import json
import re
import subprocess
import hashlib
import struct
from pathlib import Path

import numpy as np


def original(path, m, d):
    raw = np.fromfile(path, np.uint8)
    packed = raw[:m*d//2]
    levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], np.float32)
    codes = np.stack((packed & 15, packed >> 4), axis=1).reshape(-1, 32)
    values = np.concatenate((levels, -levels))[codes]
    return np.ldexp(values, raw[m*d//2:].astype(np.int16)[:, None]-127).reshape(m, d)


def decode(raw, table):
    magic, version, m, d, L, block, sections, flags, used, scale, signs, mix, sec, gain, units, _ = struct.unpack_from('<4s15I', raw)
    if magic != b'F5T1' or version != 3 or L != 10 or used != len(raw) or not flags & 128:
        raise ValueError("expected a TVM10 record with built-in tables")
    def read(off, dtype, n):
        return np.frombuffer(raw, dtype, n, off)
    y = np.zeros((m, d), np.float32)
    for i in range(sections):
        cls, v, b, k, cols, path, seed, _ = struct.unpack_from('<8I', raw, sec+i*32)
        start = [0, 0, 4096, 8192, 12288, 14336, 16384][cls]
        lut = table[start:start+1024*v].reshape(1024, v)
        columns = read(cols, '<u4', k)
        words = read(path, '<u4', m//(32*v)*k*b).reshape(-1,k,b)
        count = m//block*k*(10-b)
        init = np.unpackbits(read(seed,'u1',(count+7)//8))[:count].reshape(-1,k,10-b)
        seeds = init.astype(np.uint32) @ (1 << np.arange(9-b,-1,-1,dtype=np.uint32))
        for p, packet in enumerate(words):
            if p*32*v % block == 0:
                state = seeds[p*32*v//block]
            for j in range(32):
                for bit in range(j*b, (j+1)*b):
                    state = ((state << 1) | ((packet[:,bit//32] >> (31-bit%32)) & 1)) & 1023
                r = (p*32+j)*v
                y[r:r+v,columns] = lut[state].T
    y *= read(scale,'<f4',d)
    if flags & 4:
        y *= struct.unpack_from('<f', raw, 52)[0]
    width = d & -d
    q = d//width
    if q > 1:
        y = np.einsum("ij,mik->mjk",read(mix,'<f4',q*q).reshape(q,q),y.reshape(m,q,width)).reshape(m,d)
    step = 1
    while step < width:
        a = y.reshape(m,-1,2,step)
        l, r = a[:,:,0,:].copy(), a[:,:,1,:].copy()
        a[:,:,0,:], a[:,:,1,:] = l+r, l-r
        step *= 2
    y *= np.where(np.unpackbits(read(signs,'u1',d//8)), -1, 1) / np.sqrt(width)
    if flags & 8:
        total, kept, axis, _ = struct.unpack_from('<4I',raw,units)
        if kept < total:
            mask = np.unpackbits(read(units+16,'u1',(total+7)//8),bitorder="little")[:total].astype(bool)
            padded = np.zeros((m,total) if axis else (total,d),np.float32)
            if axis:
                padded[:,mask] = y
            else:
                padded[mask,:] = y
            y = padded
    return y


def run(encoder, cache, header, download=False):
    cache.mkdir(parents=True,exist_ok=True)
    table = np.array([int(x,16) for x in re.findall(r"0x[0-9a-fA-F]{4}",header.read_text())],np.uint16).view(np.float16)
    if len(table)!=18432:
        raise ValueError("wrong table size")
    scores=[]
    urls={"original":"https://huggingface.co/moonshotai/Kimi-K3.1-Pro/resolve/80aff651e9b2d2f5b9f70f92a0a7a77054418e16/",
          "published":"https://huggingface.co/maxkornstein/Fairforth-K3.1/resolve/d76b8a7015b32d186adf1753cc6931cf36ab4db1/"}
    for sample in json.loads(Path(__file__).with_name("samples.json").read_text()):
        layer, expert, proj = (sample[key] for key in ("layer","expert","projection"))
        prefix = cache / f"{layer}-{expert}-{proj}"
        for tag,suffix in [("original",".bin"),("published",".base")]:
            src,start,length,sha = sample[tag]
            path=prefix.with_suffix(suffix)
            if not path.exists() and download:
                data=subprocess.check_output(["curl","-fsSL","--retry","2","--max-time","120","--max-filesize",
                         str(length),"--range",f"{start}-{start+length-1}",urls[tag]+src])
                if hashlib.sha256(data).hexdigest()!=sha:
                    raise ValueError("unexpected range contents")
                path.write_bytes(data)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
                raise ValueError(f"invalid sample {path}")
        src=prefix.with_suffix(".bin")
        dest=prefix.with_suffix(".f5t")
        subprocess.run([str(encoder.resolve()),proj,str(src),str(dest)],check=True,stdout=subprocess.DEVNULL)
        ref = original(src, *((3584,3072) if proj=="down" else (3072,3584)))
        row=dict(layer=layer, expert=expert, projection=proj, split="development" if layer==1 else "holdout")
        for label,filename in [("published",prefix.with_suffix(".base")),("prototype",dest)]:
            raw=filename.read_bytes()
            matrix = decode(raw,table)
            err = float(np.linalg.norm(matrix-ref)/np.linalg.norm(ref))
            if not np.isfinite(err):
                raise ValueError("nonfinite error")
            row[label] = dict(bytes=len(raw), relative_frobenius_error=err)
        scores.append(row)
    return scores


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("encoder",type=Path)
    ap.add_argument("cache",type=Path)
    ap.add_argument("header",type=Path)
    ap.add_argument("--download",action="store_true",help="fetch the selected weight samples")
    args=ap.parse_args()
    print(json.dumps(run(args.encoder,args.cache,args.header,args.download),indent=2))
