import copy
import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path

import compare
import field_test
from pro.build import COUNT, HEADER, SHARDS, PROJ, index

ROOT = Path(__file__).resolve().parents[1]


class ReleaseChecks(unittest.TestCase):
    def test_published_size(self):
        self.assertEqual(sum(int(row[0]) for row in SHARDS), 446102563712)
        route = sum(COUNT * size + HEADER for _,_,_,size in PROJ.values()) * 92
        self.assertEqual(route + 446102563712 - field_test.BANKS, 709975490112)
        for proj in PROJ:
            self.assertEqual(len(index(proj)), HEADER)

    def test_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data = base/"dir with spaces"
            data.mkdir()
            (base/"release").mkdir()
            (base/"bin").mkdir()
            (base/"run.sh").write_bytes((ROOT/"run.sh").read_bytes())
            stub = base/"bin/llama-server"
            stub.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            stub.chmod(0o755)
            rows = []
            for i in range(11):
                part = data/f"part-{i}.gguf"
                part.write_bytes(bytes([i]))
                rows.append(f"1 {hashlib.sha256(part.read_bytes()).hexdigest()} {part.name}\n")
            (base/"release/parts.txt").write_text("".join(rows))
            def run(*opts):
                return subprocess.run(["bash",str(base/"run.sh"),*opts,str(data)],capture_output=True,text=True)
            self.assertEqual(run("--verify").returncode,0)
            self.assertEqual(run().stdout.splitlines()[:2],["-m",str(data/"part-0.gguf")])
            part.write_bytes(b"X")
            self.assertNotEqual(run("--verify").returncode,0)
            part.unlink()
            self.assertNotEqual(run().returncode,0)

    def test_like_for_like(self):
        r = dict(mode="gsm8k", protocol=2, dataset_sha256="x", n=2, subset="first N",
                 results=[dict(index=0, correct=True), dict(index=1, correct=False)])
        b=copy.deepcopy(r)
        b["results"][1]["correct"]=True
        self.assertEqual(compare.compare(r,b)["percentage_point_delta"],50)
        with self.assertRaises(ValueError):
            compare.compare(r,dict(b,n=3))

    def test_incomplete_runs(self):
        with self.assertRaises(ValueError):
            compare.compare(dict(protocol=2,mode="tools",cases=[]),dict(protocol=2,mode="tools"))
        with self.assertRaises(ValueError):
            compare.compare(dict(protocol=2,mode="parity",rows=[]),dict(protocol=2,mode="parity"))

    def test_parity(self):
        r=dict(protocol=2,mode="parity",rows=[dict(prompt="test",tokens=list(range(16)),
                                                   top=[[[i,-.1-i] for i in range(5)] for _ in range(16)]) for _ in range(3)])
        self.assertTrue(compare.compare(r,r)["pass"])
        b=copy.deepcopy(r)
        b["rows"][0]["top"][0][0][1]=-.15
        self.assertFalse(compare.compare(r,b)["pass"])
        b["rows"][0]["tokens"][0]=42
        with self.assertRaises(ValueError):
            compare.compare(r,b)
