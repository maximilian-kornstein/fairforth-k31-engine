"""Plan or produce a new split GGUF from the pinned 446 GB release."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pro import build
from pro.build import require

BIN = ROOT / ".pro/stock"
HEADERS = "4cf9d80862a992fde466b94dea6788c76842b5ce742b4cafd13c92da7dcf8aa7"
# ggml type, llama ftype, block size, bytes per block
FORMATS = {
    "Q4_0": (2, 2, 32, 18),
    "Q8_0": (8, 7, 32, 34),
    "F16": (1, 1, 1, 2),
    "Q2_K": (10, 10, 256, 84),
    "Q1_0": (41, 40, 128, 18),
}
ELEMENTS = 3072 * 3584


def matrix_size(fmt):
    _, _, n, size = FORMATS[fmt]
    return ELEMENTS // n * size


class Converter:
    def __init__(self):
        self.fn = C.CDLL(str(BIN / "convert.so")).transcode
        self.fn.argtypes = [
            C.c_char_p,
            C.c_size_t,
            C.c_int,
            C.c_int,
            C.c_void_p,
            C.c_size_t,
            C.c_void_p,
            C.c_void_p,
        ]
        self.fn.restype = C.c_char_p

    def pack(self, raw, down, fmt, reference=None, check=None):
        out = bytearray(matrix_size(fmt))
        error = self.fn(
            raw,
            len(raw),
            down,
            FORMATS[fmt][0],
            (C.c_byte * len(out)).from_buffer(out),
            len(out),
            reference,
            check,
        )
        if error:
            raise ValueError(error.decode())
        return out


class Tensor(NamedTuple):
    name: str
    source: int
    offset: int
    size: int
    proj: str


class Part(NamedTuple):
    path: Path
    sha: str
    dest: str
    header: bytes
    tensors: list
    size: int


def rewrite(header, rows, payload, fmt):
    key = b"split.tensors.count"
    result = header[: header.rindex(key) + len(key) + 8]
    if b"f5vb.version" in result:
        del result[result.index(b"f5vb.version") - 8 : result.index(b"general.alignment") - 8]
        (count,) = struct.unpack_from("<Q", result, 16)
        struct.pack_into("<Q", result, 16, count - 2)
        key = b"general.file_type"
        struct.pack_into("<I", result, result.index(key) + len(key) + 4, FORMATS[fmt][1])
    tensors = []
    offset = 0
    for i, (old, name, dims, loc) in enumerate(rows):
        match = build.PATTERN.fullmatch(name)
        proj = match[2] if match else ""
        if proj:
            _, m, d, _ = build.PROJ[proj]
            new = name.removesuffix(".f5vb") + ".weight"
            description = struct.pack("<IQQQI", 3, d, m, build.COUNT, FORMATS[fmt][0])
            size = matrix_size(fmt) * build.COUNT
        else:
            new = name
            description = header[dims - 4 : loc]
            size = (rows[i + 1][0] if i + 1 < len(rows) else payload) - old
        require(size > 0 and size % 64 == 0, "unexpected padding")
        result += (
            struct.pack("<Q", len(new)) + new.encode() + description + struct.pack("<Q", offset)
        )
        tensors.append(Tensor(name, len(header) + old, offset, size, proj))
        offset += size
    result.extend(bytes(-len(result) % 64))
    return result, tensors, len(result) + offset


def plan(parts, fmt):
    require(sys.byteorder == "little", "little-endian CPU required")
    digest = hashlib.sha256()
    output = []
    for i, (size, sha, name) in enumerate(build.SHARDS, 1):
        path = parts / name
        require(path.stat().st_size == int(size), f"wrong size for {name}")
        header, rows = build.directory(path, i)
        digest.update(header)
        rewritten, tensors, total = rewrite(header, rows, int(size) - len(header), fmt)
        dest = f"Fairforth-K31-stock-{fmt}-{i:05d}-of-{len(build.SHARDS):05d}.gguf"
        output.append(Part(path, sha, dest, rewritten, tensors, total))
    require(digest.hexdigest() == HEADERS, "expected original 446 GB GGUF directories")
    return output


def copy_bytes(src, dst, count):
    while count:
        data = src.read(min(count, 8 << 20))
        require(data, "short tensor read")
        dst.write(data)
        count -= len(data)


def write_part(part, dst, banks, converter, fmt, jobs=1):
    dst.write(part.header)
    # Keep at most one full output matrix per worker in flight, always in expert order.
    with part.path.open("rb") as src, ThreadPoolExecutor(max_workers=jobs) as workers:
        for t in part.tensors:
            require(dst.tell() == len(part.header) + t.offset, "wrong tensor position")
            src.seek(t.source)
            if not t.proj:
                copy_bytes(src, dst, t.size)
                continue
            bank = banks[t.name]
            print(part.dest, t.name, flush=True)
            pending = deque()
            for i, position in enumerate(bank.offsets):
                require(src.tell() <= position, "overlapping records")
                src.seek(position)
                (size,) = struct.unpack_from("<I", bank.published_index, 72 + 32 * i)
                raw = src.read(size)
                require(len(raw) == size, "short record")
                pending.append(workers.submit(converter.pack, raw, t.proj == "down", fmt))
                if len(pending) >= jobs:
                    dst.write(pending.popleft().result())
            for future in pending:
                dst.write(future.result())
    require(dst.tell() == part.size, "unexpected output size")
    dst.flush()
    os.fsync(dst.fileno())


def export(output, parts, directory, fmt, jobs=1):
    require(1 <= jobs <= 32, "choose 1 through 32 workers")
    converter = Converter()
    directory.mkdir(parents=True, exist_ok=True)
    todo = []
    for part in output:
        dest = directory / part.dest
        stamp = dest.with_suffix(".sha256")
        stage = dest.with_suffix(".partial")
        if dest.exists() or stamp.exists():
            # An interruption between linking and stamping leaves one of the pair missing.
            require(
                dest.is_file()
                and stamp.is_file()
                and dest.stat().st_size == part.size
                and stamp.read_text().strip() == build.digest(dest),
                f"cannot reuse {dest}: move it, {stamp.name} and any {stage.name} aside and rerun",
            )
        else:
            require(not stage.exists(), f"move aside unfinished shard before retrying: {stage}")
            todo.append(part)
    require(
        shutil.disk_usage(directory).free >= sum(p.size for p in todo), "insufficient free space"
    )
    banks = build.layouts(parts, "710")  # only the pinned source indexes and offsets are used
    for p in todo:
        print("Checking", p.path, flush=True)
        require(build.digest(p.path) == p.sha, f"source hash mismatch for {p.path}")
    for p in todo:
        dest = directory / p.dest
        stage = dest.with_suffix(".partial")
        with stage.open("xb") as dst:
            write_part(p, dst, banks, converter, fmt, jobs)
        sha = build.digest(stage)
        os.link(stage, dest)  # refuse to replace an existing file
        stage.unlink()
        with dest.with_suffix(".sha256").open("x") as f:
            f.write(sha + "\n")
    subprocess.run([BIN / "probe", directory / output[0].dest], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", type=Path, help="directory of original Fairforth shards")
    parser.add_argument("--format", choices=FORMATS, default="Q4_0")
    parser.add_argument("--write", type=Path, help="destination directory (default is plan only)")
    parser.add_argument("--jobs", type=int, default=1, help="1 to 32 concurrent expert conversions")
    args = parser.parse_args()
    output = plan(args.parts, args.format)
    print(
        json.dumps(
            dict(
                format=args.format,
                output_bytes=sum(p.size for p in output),
                shards=len(output),
                banks=sum(bool(t.proj) for p in output for t in p.tensors),
            )
        )
    )
    if args.write:
        export(output, args.parts, args.write, args.format, args.jobs)
