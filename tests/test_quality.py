import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from pro import build, profiles
from trial import pool_stats


class Quality(unittest.TestCase):
    def test_projections(self):
        def triplet(width,gate,down):
            return sum(profiles.choose("446",p,width,down if p=="down" else gate).size
                       for p in build.PROJ)
        self.assertEqual(triplet(2560,942016,1302848),3561088)
        self.assertEqual(triplet(2560,1244416,1729024),3829440)
        self.assertEqual(triplet(2560,1849472,2582528),6281472)
        self.assertEqual(profiles.choose("710","down",3072,3439552),profiles.WIDE_DOWN)
        with self.assertRaises(ValueError):
            profiles.choose("446","up",2048,1024)
        size = 50559039808 + 276*build.HEADER
        for width,n in [(2560,71863),(3072,10569)]:
            size += n*sum(profiles.choose("710",p,width,64).size for p in build.PROJ)
        self.assertEqual(size,709966323072)

    def test_variable_header(self):
        with patch.multiple(build, COUNT=2,HEADER=64+2*(32+384)):
            old = build.index("gate",[128,128])
            old[76:80] = struct.pack("<I",2560)
            old[-768:] = bytes(768)
            layout = build.Layout(None,[],[profiles.Allocation(0,0,128),profiles.Allocation(1,1,192)],old)
            new = layout.header("gate")
            self.assertEqual(struct.unpack_from("<QIII",new,64),(build.HEADER,128,2560,3584))
            self.assertEqual(struct.unpack_from("<QIII",new,96),(build.HEADER+128,192,3072,3584))
            self.assertEqual(new[-768:],bytes(384)+b"\xff"*384)
            self.assertEqual(struct.unpack_from("<Q",new,32)[0],320)
            with self.assertRaises(ValueError):
                build.index("gate",[64,123])

    def test_published_ranges(self):
        for name in ("fresh","confirm","refit"):
            samples=json.loads((build.ROOT/f"pro/{name}.json").read_text())
            self.assertEqual(len({s["layer"] for s in samples}),12)
            self.assertEqual(len(samples),36)
            self.assertEqual(len({(s["layer"],s["expert"],s["projection"]) for s in samples}),36)
            for s in samples:
                self.assertEqual(s["original"][2],5849088)
                self.assertIn(s["published"][0],[part[2] for part in build.SHARDS])
                self.assertRegex(s["published"][3],r"^[a-f0-9]{64}$")

    def test_stats(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"server.log"
            path.write_text("startup\nF5VB_STATS req=13 hit=9 miss=4 check_fail=0\n")
            self.assertEqual(pool_stats(path),[dict(req=13,hit=9,miss=4,check_fail=0)])
