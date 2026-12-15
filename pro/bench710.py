"""Check two experts against the scalar-order encoder before starting a full build."""
import argparse
import hashlib
import json
import os
import platform
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from profiles import choose
from quality import fetch, HERE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", action="store_true")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--cache", type=Path, default=Path(".pro/bench710"))
    args = p.parse_args()
    if args.trials < 1:
        p.error("need at least one trial")
    args.cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    binaries = [HERE.parent/".pro"/name for name in ("encode-reference", "encode")]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for sample in json.loads((HERE/"fresh.json").read_text()):
            l, e, proj = (sample[k] for k in ("layer", "expert", "projection"))
            if (l,e) not in ((4,297), (18,887)):
                continue
            name = f"{l}-{e}-{proj}"
            src = fetch(args.cache/(name+".bin"), sample["original"], "original", args.download)
            published = fetch(args.cache/(name+".base"), sample["published"], "published", args.download)
            width = min(struct.unpack_from("<II", published.read_bytes(), 8))
            allocation = choose("710", proj, width, published.stat().st_size)
            times = [[], []]
            expected = None
            for trial in range(args.trials):
                for i in (trial%2, 1-trial%2):
                    dest = Path(tmp)/f"{name}-{trial}-{i}"
                    start = time.perf_counter()
                    subprocess.run([binaries[i], proj, src, dest, *allocation.flags()],
                                   check=True, stdout=subprocess.DEVNULL)
                    times[i].append(time.perf_counter()-start)
                    record = dest.read_bytes()
                    if expected is None:
                        expected = record
                    if len(record) != allocation.size or record != expected or record[:4]!=b"F5T1":
                        raise ValueError("record mismatch "+name)
            rows.append(dict(name=name, width=width, bytes=len(record),
                             sha256=hashlib.sha256(record).hexdigest(),
                             reference_seconds=times[0], candidate_seconds=times[1]))
    if len(rows)!=6 or {r["width"] for r in rows}!={2560,3072}:
        raise ValueError("expected both original widths and all six records")
    a,b = [sum(statistics.median(row[key]) for row in rows)
           for key in ("reference_seconds", "candidate_seconds")]
    print(json.dumps(dict(threads=os.environ["OMP_NUM_THREADS"], platform=platform.platform(),
                          reference_sum_medians=a,candidate_sum_medians=b,ratio=a/b,records=rows),indent=2))


if __name__ == "__main__":
    main()
