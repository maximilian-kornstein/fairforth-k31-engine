import copy
import json
from pathlib import Path
import re
import struct
import tempfile
import unittest
from unittest.mock import patch

from compare import compare
from field_test import chain, check_context, ProbeError
from validation import kl, scorecard, tasks, template


class LengthChecks(unittest.TestCase):
    @staticmethod
    def post(route,body):
        if route=="/tokenize":
            return {"tokens":list(body["content"])}
        text="".join(body["prompt"])
        project=re.search("Find the folder for project ([A-F0-9]+)",text)[1]
        folder=re.search(f"Project {project} uses folder ([A-F0-9]+)",text)[1]
        box=re.search(f"Folder {folder} belongs to box ([A-F0-9]+)",text)[1]
        answer=re.search(f"Box {box} has receipt ([A-F0-9]+)",text)[1]
        return dict(content=answer,truncated=False,timings=dict(prompt_n=len(text),cache_n=0,
                    predicted_n=10,prompt_per_second=1))

    def test_long(self):
        for n in (131072,262144,1048576):
            r=chain(self.post,n)
            self.assertTrue(r["exact_first_line"])
            self.assertEqual(r["prompt_tokens"],n-64)
            self.assertEqual([round(i/n,1) for i in r["evidence_offsets"]],[.1,.5,.9])

    def test_context_cap(self):
        with patch("field_test.server_properties",return_value={"default_generation_settings":{"n_ctx":65536}}):
            with self.assertRaises(ProbeError):
                check_context(8080,131072)

    def test_cache_and_truncation(self):
        for key,value in (("cache_n",1),("prompt_n",20),("truncated",True)):
            def post(route,body):
                out=self.post(route,body)
                if route=="/completion":
                    obj=out if key=="truncated" else out["timings"]
                    obj[key]=value
                return out
            with self.assertRaises(ValueError):
                chain(post,4096)

    def test_mismatched_seed(self):
        a,b=(dict(chain(self.post,4096,s),mode="chain",protocol=2) for s in [42,43])
        with self.assertRaises(ValueError):
            compare(a,b)


class BenchChecks(unittest.TestCase):
    def test_only_verified_template(self):
        key=b"tokenizer.chat_template"
        data=(b"GGUF\x03\0\0\0"+struct.pack("<Q",len(key))+key+struct.pack("<IQ",8,3)+b"abc")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"test"
            path.write_bytes(data)
            with self.assertRaises(ValueError):
                template.extract(path)
            with patch.object(template,"SOURCE_SHA",tasks.digest("abc")):
                self.assertEqual(template.extract(path),b"abc")
                path.write_bytes(data[:-1])
                with self.assertRaises(ValueError):
                    template.extract(path)

    def test_template_check_before_generation(self):
        def post(route,body):
            self.assertEqual(route,"/apply-template")
            self.assertEqual(body["messages"][0]["content"],template.PROBE)
            return {"prompt":"rendered"}
        with self.assertRaises(ValueError):
            template.check_server("wrong",post)
        with patch.object(template,"SERVER_SHA",tasks.digest("template")):
            with self.assertRaises(ValueError):
                template.check_server("template",post)
            with patch.object(template,"PROMPT_SHA",tasks.digest("rendered")):
                self.assertEqual(template.check_server("template",post),tasks.digest("rendered"))

    def test_kl(self):
        values=kl.parse("Mean    KLD: -0.000000 ± 0.000000\nSame top p: 100.000 ± 0.000 %")
        self.assertEqual(values["mean_kl"],0)
        with self.assertRaises(ValueError):
            kl.parse("Mean    KLD: 0.0 ± 0.0")
        with self.assertRaises(ValueError):
            kl.parse("Mean    KLD: -1.0 ± 0.0\nSame top p: 101 ± 1 %")

    def test_truncated_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"base"
            p.write_bytes(struct.pack("<8sIII",b"_logits_",4096,512,1))
            with self.assertRaises(ValueError):
                kl.validate_logits(p,512,1)

    def test_matching_logits_and_thresholds(self):
        a=dict(mode="score",reference="mx",binary_sha256="e"*64,batch=128,logits_sha256="f"*64,scored_tokens=8*2047,
               protocol=dict(ctx=4096,vocab=163840,vocab_sha256="a"*64,corpus_sha256=kl.WIKI_SHA,chunks=8),
               mean_kl=.065,top_pct=91)
        b=dict(a,mean_kl=.0716,top_pct=90.04)
        self.assertFalse(scorecard.compare_kl(a,b)["targets_met"])
        a.update(mean_kl=.064,top_pct=91.1)
        self.assertTrue(scorecard.compare_kl(a,b)["targets_met"])
        with self.assertRaises(ValueError):
            scorecard.compare_kl(a,dict(b,logits_sha256="a"*64))
        with self.assertRaises(ValueError):
            scorecard.compare_kl(a,dict(b,batch=64))
        with self.assertRaises(ValueError):
            scorecard.compare_kl(a,dict(b,binary_sha256="0"*64))

    def test_no_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            score=scorecard.scorecard(Path(tmp),Path(tmp))
            self.assertFalse(score["all_targets_met"])
            self.assertFalse(score["ahead_on_all_measured_metrics"])

    def test_boxed(self):
        score=tasks.grader("aime")
        row={"answer":7}
        self.assertTrue(score(row,r"\boxed{2} then \boxed{007}"))
        self.assertFalse(score(row,"Maybe 7"))
        self.assertFalse(score(row,r"\boxed{7} then \boxed{"))
        self.assertEqual(tasks.last_box(r"\boxed{\frac{1}{2}}"),r"\frac{1}{2}")
        reply=dict(choices=[dict(finish_reason="length",message=dict(content=r"\boxed{7}"))],
                   usage=dict(completion_tokens=10,prompt_tokens=30))
        self.assertFalse(tasks.grade_response(score,row,reply)["correct"])

    def test_order_and_cutoffs(self):
        cases=[(str(i),"problem",{}) for i in range(30)]
        spec=dict(model="a",task="aime",n=30,protocol="fairforth-v2",ctx=98304,
                  template_sha256=template.SERVER_SHA,probe_sha256=template.PROMPT_SHA,
                  dataset_sha256=tasks.FILES["aime.jsonl"][1],
                  selection_sha256=tasks.digest(json.dumps([(k,p) for k,p,_ in cases])),
                  settings=dict(temperature=1,top_p=.95,top_k=0,min_p=0,seed=42,max_tokens=81920,
                                cache_prompt=False,stream=False))
        a=dict(spec=spec,complete=True,results=[dict(id=str(i),correct=i<25,finish="stop") for i in range(30)])
        b=copy.deepcopy(a)
        b["spec"]["model"]="b"
        b["results"][24]["correct"]=False
        with patch("validation.scorecard.selection",return_value=cases):
            result=scorecard.compare_tasks("aime",a,b)
            self.assertTrue(result["ahead"] and result["targets_met"])
            self.assertEqual(result["gained"],1)
            b["results"][0]["finish"]="length"
            with self.assertRaises(ValueError):
                scorecard.compare_tasks("aime",a,b)
            b["results"].reverse()
            with self.assertRaises(ValueError):
                scorecard.compare_tasks("aime",a,b)
