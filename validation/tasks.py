"""Run one reproducible, resumable evaluation against a local llama-server."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys

from field_test import request, server_properties
from .prepare import CACHE, FILES, verified
from .template import check_server

SIZES={"aime":30,"math":500,"ifeval":541}
LIMITS={'aime':81920,'math':81920,'ifeval':32768}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def selection(task,n):
    rows=[json.loads(x) for x in verified(task+".jsonl").read_text().splitlines()]
    if len(rows)!=SIZES[task] or not 1<=n<=len(rows):
        raise ValueError("unexpected dataset length or count")
    inputs=[]
    for row in rows:
        prompt=row["prompt"] if task=="ifeval" else row["problem"]
        key=digest("fairforth-v1/"+task+"/"+prompt)
        if task=="aime":
            prompt+=r" Answer with the final integer in \boxed{}."
        if task=="math":
            prompt+=r" Put your final answer in \boxed{}."
        inputs.append((key,prompt,row))
    if len({r[0] for r in inputs})!=len(rows):
        raise ValueError("duplicate questions")
    return sorted(inputs,key=lambda x:x[0])[:n]


def last_box(text):
    marker=r"\boxed{"
    start=text.rfind(marker)
    if start<0:
        return None
    start+=len(marker)
    level=1
    for i in range(start,len(text)):
        if text[i]=="{":
            level+=1
        elif text[i]=="}":
            level-=1
            if not level:
                return text[start:i].strip()
    return None


def grader(task):
    if task=="ifeval":
        for name in FILES:
            if name.startswith("instruction_following_eval/"):
                verified(name)
        sys.path.insert(0,str(CACHE))
        import langdetect
        import nltk
        nltk.data.path.insert(0,str(CACHE))
        langdetect.DetectorFactory.seed=0
        from instruction_following_eval import evaluation_lib as library
        def strict(row,text):
            random.seed(42)
            test=library.InputExample(**row)
            result=library.test_instruction_following_strict(test,{row["prompt"]:text})
            return bool(result.follow_all_instructions)
        return strict
    if task=="math":
        from math_verify import parse,verify
        def math_score(row,text):
            answer=last_box(text)
            if not answer:
                return False
            if answer==row["answer"].strip():
                return True
            gold=parse("$"+row["answer"]+"$")
            guess=parse("$"+answer+"$")
            return bool(gold and guess and verify(gold,guess))
        return math_score
    def aime(row,text):
        answer=last_box(text)
        return bool(answer and re.fullmatch(r"[0-9]{1,3}",answer) and int(answer)==int(row["answer"]))
    return aime


def grade_response(score,row,reply):
    choice=reply["choices"][0]
    finish=choice["finish_reason"]
    if finish not in ("length","stop"):
        raise ValueError("unexpected finish reason")
    text=choice["message"].get("content") or ""
    if "<think>" in text or "</think>" in text:
        raise ValueError("use --reasoning-format deepseek to separate the final answer")
    usage=reply["usage"]
    return dict(correct=finish=="stop" and bool(text.strip()) and score(row,text),
                finish=finish,generated=usage["completion_tokens"],prompt_tokens=usage["prompt_tokens"],
                answer_hash=digest(text))


def save(path,report):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def run(a):
    task=a.task
    if a.max_tokens is None:
        a.max_tokens=LIMITS[task]
    count=a.count if a.count is not None else SIZES[task]
    cases=selection(task,count)
    score=grader(task)
    server=server_properties(a.port)
    ctx=server["default_generation_settings"]["n_ctx"]
    if ctx < a.max_tokens+1024:
        raise ValueError("allow at least 1024 additional context tokens for prompts")
    if server["model_alias"]!=a.model:
        raise ValueError("expected the server --alias to match --model")
    probe=check_server(server["chat_template"],lambda path,body: request(a.port,path,body,timeout=30))
    settings=dict(temperature=1.0,top_p=0.95,top_k=0,min_p=0.0,seed=42,
                  max_tokens=a.max_tokens,cache_prompt=False,stream=False)
    spec=dict(protocol="fairforth-v2",probe_sha256=probe,task=task,model=a.model,ctx=ctx,
              dataset_sha256=FILES[task+".jsonl"][1],template_sha256=digest(server["chat_template"]),
              selection_sha256=digest(json.dumps([(k,p) for k,p,_ in cases])),n=count,settings=settings)
    report=dict(spec=spec,complete=False,results=[])
    a.output.parent.mkdir(exist_ok=True,parents=True)
    if a.output.exists():
        report=json.loads(a.output.read_text())
        if report["spec"]!=spec:
            raise ValueError("refusing to mix different settings or test sets")
    results=report["results"]
    if len(results)>len(cases) or [x["id"] for x in results]!=[x[0] for x in cases[:len(results)]]:
        raise ValueError("wrong saved question order")
    if len(results)==count:
        if not report["complete"]:
            raise ValueError("incomplete report marker")
        print(task,"already complete",report["correct"],"/",count)
    for key,prompt,row in cases[len(results):]:
        response=request(a.port,"/v1/chat/completions",dict(settings,model=a.model,
                         messages=[dict(role="user",content=prompt)]),timeout=max(7200,2*a.max_tokens))
        if response.get("model")!=a.model:
            raise ValueError("unexpected model identity")
        result=grade_response(score,row,response)
        if result["generated"]>a.max_tokens or result["prompt_tokens"]+a.max_tokens>ctx:
            raise ValueError("prompt and requested generation exceed the benchmark budget")
        results.append(dict(id=key,**result))
        report.update(correct=sum(t["correct"] for t in results),
                      cutoffs=sum(t["finish"]=="length" for t in results),complete=len(results)==count)
        save(a.output,report)
        print(task,len(results),"/",count,"correct",report["correct"],"cutoffs",report["cutoffs"],flush=True)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=SIZES)
    p.add_argument("output",type=Path)
    p.add_argument("--model",required=True,help="unique checkpoint alias passed to llama-server")
    p.add_argument("--count",type=int,help="fixed hash subset, defaults to full split")
    p.add_argument("--port",type=int,default=8080)
    p.add_argument("--max-tokens",type=int,help='override the task cap for smoke tests')
    a=p.parse_args()
    if a.max_tokens is not None and a.max_tokens<=0:
        p.error("--max-tokens must be positive")
    run(a)
