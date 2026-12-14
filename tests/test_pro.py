import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from pro import build


class BankWriter(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.path=self.root/"model-00002-of-000096.safetensors"
        self.encoder=self.root/"encoder"
        self.encoder.write_bytes(b"mock")
        meta={}
        raw=bytearray()
        for i in range(9):
            for suffix,width in (("packed",16),("scale",1)):
                meta[f"language_model.model.layers.1.block_sparse_moe.experts.{i}.w1.weight_{suffix}"]={
                    "shape":[2,width],"dtype":"U8","data_offsets":[len(raw),len(raw)+2*width]}
                raw.extend(bytes([i])*2*width)
        head=json.dumps(meta).encode()
        self.path.write_bytes(struct.pack("<Q",len(head))+head+raw)
        patcher=patch.multiple(build, COUNT=9,HEADER=64+9*32+9*384,
                PROJ={"gate":("w1",2,32,64)},SOURCE_HASHES={self.path.name:build.digest(self.path)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.banks=self.root/"banks"
        self.calls=[]

    def write(self, interrupt=False):
        def mock_encode(args, **kwargs):
            matrix=Path(args[2]).read_bytes()
            self.assertEqual(len(matrix),34)
            self.calls.append(matrix[0])
            if interrupt and matrix[0]==8:
                raise RuntimeError("test interruption")
            Path(args[3]).write_bytes(b"F5T1"+bytes([matrix[0]])*60)
        with patch.object(build.subprocess,"run",mock_encode):
            build.bank(self.root,self.banks,1,"gate",self.encoder)

    def test_resume(self):
        with self.assertRaises(RuntimeError):
            self.write(True)
        partial=next(self.banks.glob("*.partial"))
        with partial.open("ab") as out:
            out.write(b"half a record")
        self.write()
        self.write()
        self.assertEqual(self.calls,list(range(9))+[8])
        data=next(self.banks.glob("*.f5vb")).read_bytes()
        self.assertEqual(len(data),build.HEADER+9*64)
        self.assertEqual(data[-60:],bytes([8])*60)

    def test_resume_corruption(self):
        with self.assertRaises(RuntimeError):
            self.write(True)
        partial=next(self.banks.glob("*.partial"))
        with partial.open("r+b") as f:
            f.seek(build.HEADER)
            f.write(b"bad")
        with self.assertRaisesRegex(ValueError,"corrupt checkpoint"):
            self.write()

    def test_source_mismatch(self):
        self.path.write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError,"source shard"):
            self.write()
        self.assertFalse(self.calls)

    def test_assembly(self):
        self.write()
        bank=next(self.banks.glob("*.f5vb"))
        ledger={bank.name:dict(bytes=bank.stat().st_size,nominal=[2,32],slots=9,sha256="0"*64)}
        blob=json.dumps(ledger,sort_keys=True).encode()
        # A tiny fixture with the expected final two KV entries and two I8 tensors.
        def string(s):
            return struct.pack("<Q",len(s))+s
        data=struct.pack("<4sIQQ",b"GGUF",3,2,2)
        data+=string(b"f5vb.ledger")+struct.pack("<I",8)+string(blob)
        data+=string(b"split.tensors.count")+struct.pack("<II",5,2)
        for name,length,offset in [(bank.name,1024,0),("tail",64,1024)]:
            data+=string(name.encode())+struct.pack("<IQIQ",1,length,24,offset)
        data+=b"\0"*((-len(data))%64)+b"X"*1024+b"Y"*64
        src=self.root/"original.gguf"
        src.write_bytes(data)
        parts=[(str(len(data)),hashlib.sha256(data).hexdigest(),src.name)]
        out=self.root/"output"
        with patch.object(build,"SHARDS",parts),patch.object(build,"plan",return_value=ledger):
            build.assemble(self.root,self.banks,out)
        target=next(out.glob("*.gguf"))
        header,entries=build.directory(target,1)
        self.assertIn(build.digest(bank).encode(),header)
        self.assertEqual(entries[1][0],bank.stat().st_size)
        self.assertEqual(target.read_bytes()[len(header):],bank.read_bytes()+b"Y"*64)
        self.assertIn(build.digest(target),(out/"SHA256SUMS").read_text())

    def test_variable_resume_and_copy(self):
        from pro.profiles import Allocation
        copied = self.root/"copy"
        copied.write_bytes(b"F5T1"+b"A"*124)
        allocations = [Allocation(0,0,128)] + [Allocation(2,0,64)]*8
        layout = build.Layout(copied,[0]*9,allocations,build.index("gate"))
        def encode(args,**kwargs):
            number=Path(args[2]).read_bytes()[0]
            self.assertEqual(args[4:],["2","0"])
            self.calls.append(number)
            if number==8 and self.calls.count(8)==1:
                raise RuntimeError("interrupt")
            Path(args[3]).write_bytes(b"F5T1"+bytes([number])*60)
        def write(profile="446"):
            build.bank(self.root,self.banks,1,"gate",self.encoder,profile,layout)
        with patch.object(build.subprocess,"run",encode):
            with self.assertRaises(RuntimeError):
                write()
            with self.assertRaisesRegex(ValueError,"changed input"):
                write("710")
            write()
            write()
        data=next(self.banks.glob("*.f5vb")).read_bytes()
        self.assertEqual(data[build.HEADER:build.HEADER+128],copied.read_bytes())
        self.assertEqual(self.calls,list(range(1,9))+[8])
        self.assertEqual(len(data),build.HEADER+640)
