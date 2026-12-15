"""Check all 11 converted directories in the stock metadata loader. Linux sparse files only."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

from export import BIN, FORMATS, build, plan, require

URL = "https://huggingface.co/maxkornstein/Fairforth-K3.1/resolve/d76b8a7015b32d186adf1753cc6931cf36ab4db1/"
LENGTHS = [6989440, 16448, 16448] + [16384] * 7 + [2240]


def get_headers(folder):
    for (size, _, name), length in zip(build.SHARDS, LENGTHS, strict=True):
        path = folder / name
        status = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "120",
                "--range",
                f"0-{length - 1}",
                "--max-filesize",
                str(length),
                "-o",
                str(path),
                "-w",
                "%{http_code}",
                URL + name,
            ]
        )
        require(status == b"206" and path.stat().st_size == length, "expected partial header")
        with path.open("ab") as f:
            f.truncate(int(size))


def check(parts, temp):
    for fmt in FORMATS:
        output = plan(parts, fmt)  # checks combined SHA-256 before invoking the native loader
        banks = sum(bool(t.proj) for p in output for t in p.tensors)
        require(banks == 276, "unexpected expert count")
        with tempfile.TemporaryDirectory(dir=temp) as directory:
            for p in output:
                with (Path(directory) / p.dest).open("xb") as f:
                    f.write(p.header)
                    f.truncate(p.size)
            result = subprocess.run(
                [BIN / "probe", Path(directory) / output[0].dest], capture_output=True
            )
            require(result.returncode == 0, result.stderr[-1200:].decode(errors="replace"))
            print(fmt, sum(p.size for p in output), "bytes, metadata only, passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download", action="store_true", help="fetch 7.14 MB of headers")
    group.add_argument("--parts", type=Path, help="use the original local shards")
    args = parser.parse_args()
    require(sys.platform.startswith("linux"), "use a Linux filesystem supporting sparse files")
    with tempfile.TemporaryDirectory(dir=BIN) as d:
        temp = Path(d)
        probe = temp / "sparse-check"
        with probe.open("xb") as file:
            file.truncate(16 << 20)
        require(probe.stat().st_blocks == 0, "sparse file support required")
        if args.download:
            get_headers(temp)
        check(args.parts or temp, temp)
