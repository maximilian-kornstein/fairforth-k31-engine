import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import prefill


def rows():
    return {
        name: dict(batch=b, ubatch=ub, tile=tile, prefetch=pf, min_tokens=minimum,
                   parity={"pass": True}, pp=15 if tile==1 else 18.2, tg=5)
        for name,b,ub,tile,pf,minimum in prefill.pilot_schedule()
    }


class SpeedPilotTests(unittest.TestCase):
    def test_both_orders_and_limits(self):
        self.assertEqual([r[3:] for r in prefill.pilot_schedule()],
                         [(1,1,1),(16,1,2),(16,1,2),(1,1,1)])
        self.assertEqual(prefill.pilot_decision(rows())["decision"],"review")
        for name,key,value in [
            ("candidate","pp",18.05), ("candidate_repeat","tg",4.89),
            ("baseline","pp",15.3), ("repeat","tg",5.2),
            ("baseline","pp",13), ("candidate","pp",20),
        ]:
            with self.subTest(change=(name,key,value)):
                data=rows()
                data[name][key]=value
                self.assertEqual(prefill.pilot_decision(data)["decision"],"hold")
        data=rows()
        for row in data.values():
            row["tg"]=4.8
        self.assertEqual(prefill.pilot_decision(data)["decision"],"hold")

    def test_reject_missing_and_bad_evidence(self):
        data=rows()
        del data["repeat"]
        with self.assertRaises(ValueError):
            prefill.pilot_decision(data)
        for key,value in [("tile",1),("min_tokens",1),("pp",float("nan")),("parity",{"pass":False})]:
            data=rows()
            data["candidate"][key]=value
            with self.assertRaises(ValueError):
                prefill.pilot_decision(data)

    def test_no_implicit_device_or_sweep(self):
        with patch("prefill.subprocess.run") as execute:
            for selected in ("","-1","0,1"):
                with patch.dict("os.environ",{"CUDA_VISIBLE_DEVICES":selected},clear=True):
                    with self.assertRaises(ValueError):
                        prefill.pilot_inputs(SimpleNamespace())
            with patch.dict("os.environ",{"CUDA_VISIBLE_DEVICES":"0"},clear=True):
                with self.assertRaises(ValueError):
                    prefill.pilot_inputs(SimpleNamespace(sweep=True))
            execute.assert_not_called()

    def test_simulated_full_run(self):
        # Exercise command construction and file handling without a server or GPU.
        def simulated(cmd,check,env=None):
            if cmd[0]=="bash":
                self.assertEqual(cmd[2],"--verify")
                return
            dest=Path(cmd[2])
            dest.mkdir()
            template=rows()[dest.name]
            self.assertEqual(int(env["GGML_F5T_TVM_TILE"]),template["tile"])
            self.assertEqual(int(env["LLAMA_F5VB_PF_MIN_TOKENS"]),template["min_tokens"])
            (dest/"server.log").write_text("CUDA TVM10 tile=16" if template["tile"]>1 else "")
            (dest/"session.json").write_text(json.dumps(dict(complete=True,VmSwap_KiB=0,
                pool_stats=[dict(single_req=1,multi_req=2,violations=0,check_fail=0)])))
            case=dict(prompt="a",tokens=list(range(16)),top=[[[i,-i] for i in range(5)]]*16)
            (dest/"parity.json").write_text(json.dumps(dict(mode="parity",protocol=2,rows=[case]*3)))
            sample=dict(cache_n=0,prompt_n=512,predicted_n=128,generation_sha256="b"*64)
            (dest/"speed.json").write_text(json.dumps(dict(mode="speed",protocol=2,prompt_sha256="a"*64,
                prompt_tokens=512,trials=[sample]*3,median_prompt_tps=template["pp"],median_generation_tps=5)))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            first=(prefill.ROOT/"release"/"parts.txt").read_text().split()[2]
            args=SimpleNamespace(output=root/"run",server=Path(__file__),weights=root/first,
                prompt_tokens=512,batch=128,shared_cpu=False,threads=0,port=18080,
                sweep=False,pilot=True,gpu_layers=99)
            with patch.dict("os.environ",{"CUDA_VISIBLE_DEVICES":"GPU-fixture"},clear=True), \
                    patch("prefill.subprocess.run",side_effect=simulated) as execute, patch("builtins.print"):
                prefill.run(args)
                self.assertEqual(execute.call_count,5)
            report=json.loads((args.output/"summary.json").read_text())
            self.assertTrue(report["complete"])
            self.assertEqual(report["pilot"]["decision"],"review")
