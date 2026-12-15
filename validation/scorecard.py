"""Compare two matched runs. Missing or mismatched evidence cannot pass."""
import argparse
import json
import math
from pathlib import Path

from .prepare import FILES, WIKI_SHA
from .template import SERVER_SHA, PROMPT_SHA
from .tasks import LIMITS, SIZES, selection, digest

MINIMUM={"aime":30,"math":100,"ifeval":100}
FLOOR={"math":94,"ifeval":95}


def require(condition,message):
    if not condition:
        raise ValueError(message)


def compare_kl(a,b):
    protocol=a["protocol"]
    require(protocol==b["protocol"] and protocol["ctx"]==4096 and protocol["vocab"]==163840
            and protocol["corpus_sha256"]==WIKI_SHA and protocol["chunks"]>=8,
            "need the same Kimi vocabulary and at least eight matched WikiText-2 chunks")
    require(a["binary_sha256"]==b["binary_sha256"] and len(a["binary_sha256"])==64
            and a["batch"]==b["batch"] and 1<=a["batch"]<=4096,
            "different scoring binaries or batch sizes")
    require(a["reference"] not in [a.get("label"),b.get("label")] and a["reference"]==b["reference"] and a["logits_sha256"]==b["logits_sha256"]
            and len(a["logits_sha256"])==64,"different reference logits")
    for r in (a,b):
        require(r["mode"]=="score" and r["scored_tokens"]==2047*protocol["chunks"]
                and math.isfinite(r["mean_kl"]) and r["mean_kl"]>=0 and 0<=r["top_pct"]<=100,
                "invalid KL report")
    return dict(candidate_kl=a["mean_kl"],competitor_kl=b["mean_kl"],
                candidate_top_pct=a["top_pct"],competitor_top_pct=b["top_pct"],
                targets_met=a["mean_kl"]<.065 and a["top_pct"]>91,
                ahead=a["mean_kl"]<b["mean_kl"] and a["top_pct"]>b["top_pct"])


def compare_tasks(task,a,b):
    x,y=[dict(r["spec"]) for r in (a,b)]
    require(x.pop("model")!=y.pop("model") and x==y,"different protocols or duplicate model")
    n=x["n"]
    require(x["task"]==task and x["protocol"]=="fairforth-v2" and MINIMUM[task]<=n<=SIZES[task]
            and x["ctx"]>=LIMITS[task]+1024 and x["template_sha256"]==SERVER_SHA
            and x["probe_sha256"]==PROMPT_SHA
            and x["settings"]==dict(temperature=1.0,top_p=.95,top_k=0,min_p=0.0,seed=42,
                                   max_tokens=LIMITS[task],cache_prompt=False,stream=False)
            and x["dataset_sha256"]==FILES[task+".jsonl"][1],"unexpected task protocol")
    cases=selection(task,n)
    require(x["selection_sha256"]==digest(json.dumps([(k,p) for k,p,_ in cases])),"different prompts")
    for r in (a,b):
        require(r["complete"] and [z["id"] for z in r["results"]]==[c[0] for c in cases],
                "missing or reordered questions")
        require(all(type(z["correct"]) is bool and (z["finish"]=="stop" or
                    (z["finish"]=="length" and not z["correct"])) for z in r["results"]),
                "invalid task result")
    left,right=([z["correct"] for z in r["results"]] for r in (a,b))
    return dict(n=n,candidate=sum(left),competitor=sum(right),
                gained=sum(i and not j for i,j in zip(left,right)),
                lost=sum(j and not i for i,j in zip(left,right)),
                targets_met=sum(left)>=25 if task=="aime" else 100*sum(left)>=n*FLOOR[task],
                ahead=sum(left)>sum(right))


def scorecard(candidate,competitor):
    result={}
    identities=None
    for task in ("kl",*MINIMUM):
        paths=[folder/(task+".json") for folder in (candidate,competitor)]
        if not all(f.is_file() for f in paths):
            result[task]={"pending":True}
            continue
        pair=[json.loads(f.read_text()) for f in paths]
        names=[x["label"] if task=="kl" else x["spec"]["model"] for x in pair]
        require(names[0]!=names[1] and (identities is None or identities==names),"inconsistent model labels")
        identities=names
        result[task]=compare_kl(*pair) if task=="kl" else compare_tasks(task,*pair)
    return dict(labels=identities,checks=result,
                all_targets_met=all(x.get("targets_met",False) for x in result.values()),
                ahead_on_all_measured_metrics=all(x.get("ahead",False) for x in result.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("competitor",type=Path)
    args=p.parse_args()
    print(json.dumps(scorecard(args.candidate,args.competitor),indent=2))
