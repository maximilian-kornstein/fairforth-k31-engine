import copy
import unittest
from pathlib import Path
import tempfile

import field_test
import prefill
from pro import build


class PrefillChecks(unittest.TestCase):
    def test_schedule(self):
        runs=list(prefill.schedule(2048,True))
        self.assertEqual(runs[0][1:],runs[-1][1:])
        self.assertEqual({r[2] for r in runs},{128,256,512,1024,2048})
        self.assertTrue(all(r[2]<=r[1] for r in runs))
        self.assertIn(("prompt_only",128,128,16,1,2),runs)

    def test_a40_fixed(self):
        runs=list(prefill.schedule(512,False,16))
        self.assertEqual([r[1:4] for r in runs],[(16,16,1),(16,16,16),(16,16,1)])

    def test_long_prompt(self):
        def post(path,data):
            if path=="/tokenize":
                return dict(tokens=list(range(2500)))
            self.assertFalse(data["cache_prompt"])
            self.assertEqual(len(data["prompt"]),2048)
            return dict(truncated=False,tokens=list(range(128)),timings=dict(cache_n=0,
                        prompt_n=2048,predicted_n=128,prompt_per_second=100,predicted_per_second=5))
        result=field_test.speed(post,3,2048)
        self.assertEqual(len(result["prompt_sha256"]),64)
        self.assertEqual(len(result["trials"][0]["generation_sha256"]),64)

    def fixture(self):
        row=dict(prompt="abc",tokens=list(range(16)),top=[[[i,-float(i)] for i in range(5)]]*16)
        return dict(parity=dict(mode="parity",protocol=1,rows=[row]*3),
                    speed=dict(mode="speed",protocol=1,prompt_tokens=512,prompt_sha256="a"*64,
                               median_prompt_tps=20,median_generation_tps=4,
                               trials=[dict(cache_n=0,prompt_n=512,predicted_n=128,generation_sha256="b"*64)]*3))

    def test_parity(self):
        a=self.fixture()
        self.assertTrue(prefill.assess(a,a)["pass"])
        b=copy.deepcopy(a)
        b["parity"]["rows"][0]["top"][3][1][1]=-7
        with self.assertRaises(ValueError):
            prefill.assess(a,b)

    def test_unmatched_speed(self):
        a=self.fixture()
        for key,value in [("prompt_sha256","c"*64),("prompt_tokens",2048)]:
            b=copy.deepcopy(a)
            b["speed"][key]=value
            with self.assertRaises(ValueError):
                prefill.assess(a,b)
        for key,value in [("cache_n",3),("generation_sha256","d"*64),("predicted_n",64)]:
            b=copy.deepcopy(a)
            b["speed"]["trials"][0][key]=value
            with self.assertRaises(ValueError):
                prefill.assess(a,b)

    def test_tiles(self):
        for tokens in [1,2,15,16,17,31,128,129,2048]:
            for tile in [1,2,4,8,16]:
                for width in [1,16]:
                    rows=[t*width+(r if width==16 else r//16)
                          for t in range(0,tokens,tile)
                          for r in range(16*min(tile,tokens-t))]
                    self.assertEqual(rows,[i if width==16 else i//16 for i in range(tokens*16)])

    def test_source_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"source"
            path.write_bytes(b"first")
            identity=build.identity(path)
            path.write_bytes(b"second")
            self.assertNotEqual(identity,build.identity(path))
