"""Compare two real Fairforth experts against stock GGML readback with fixed synthetic inputs."""

import argparse
import ctypes as C
import json
from pathlib import Path
import sys

import numpy as np
from export import BIN, Converter, FORMATS, ROOT

sys.path.insert(0, str(ROOT / "pro"))
from quality import fetch, apply, decode, codebook


def routed(fn, fmt, p, data, x):
    x = np.ascontiguousarray(x.T, dtype=np.float32)
    down = p == "down"
    assert x.shape == (64, 3072 if down else 3584)
    y = np.empty((64, 3584 if down else 3072), np.float32)
    if fn(
        FORMATS[fmt][0],
        down,
        (C.c_byte * len(data)).from_buffer(data),
        len(data),
        x.ctypes.data,
        y.ctypes.data,
    ):
        raise ValueError("stock CPU routing failed")
    return y.T


def run(cache, download):
    fn = C.CDLL(str(BIN / "routed.so")).routed
    fn.argtypes = [C.c_int, C.c_int, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p]

    table = codebook(BIN / "tables.h")
    converter = Converter()
    manifest = json.loads((ROOT / "pro/fresh.json").read_text())
    cache.mkdir(parents=True, exist_ok=True)
    inputs = np.random.default_rng(446).standard_normal((3584, 64), dtype=np.float32)
    for layer, expert in [(4, 297), (18, 887)]:
        records, reference = {}, {}
        for s in manifest:
            if (s["layer"], s["expert"]) != (layer, expert):
                continue
            p = s["projection"]
            path = cache / f"{layer}-{expert}-{p}.base"
            records[p] = fetch(path, s["published"], "published", download).read_bytes()
            reference[p] = decode(records[p], table)
        baseline = apply(reference, inputs)
        for fmt in FORMATS:
            packed, records_out = {}, {}
            for p, raw in records.items():
                restored = np.empty_like(reference[p], order="C")
                packed[p] = np.empty_like(restored)
                records_out[p] = converter.pack(
                    raw, p == "down", fmt, restored.ctypes.data, packed[p].ctypes.data
                )
                np.testing.assert_allclose(restored, reference[p], rtol=1e-5, atol=1e-6)
            gate, up = [routed(fn, fmt, p, records_out[p], inputs) for p in ("gate", "up")]
            hidden = 4 * np.tanh(gate / 4) / (1 + np.exp(-gate)) * (25 * np.tanh(up / 25))
            result = routed(fn, fmt, "down", records_out["down"], hidden)
            readback = apply(packed, inputs)
            cpu_diff = np.linalg.norm(result - readback) / np.linalg.norm(readback)
            if not cpu_diff < 0.05:
                raise ValueError(f"CPU output differs from unpacked reference by {cpu_diff}")
            err = np.linalg.norm(result - baseline) / np.linalg.norm(baseline)
            if not np.isfinite(err):
                raise ValueError("nonfinite output")
            print(
                json.dumps(
                    dict(
                        layer=layer,
                        expert=expert,
                        format=fmt,
                        relative_l2=float(err),
                        cpu_vs_readback=float(cpu_diff),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=BIN / "samples")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    run(args.cache, args.download)
