"""Benchmark the running local model, resume by repeating the same command."""
import argparse
from pathlib import Path
from types import SimpleNamespace

from .tasks import run, SIZES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--model",required=True)
    p.add_argument("--port",type=int,default=8080)
    p.add_argument("--size",choices=("smoke","matched","full"),required=True)
    a=p.parse_args()
    for task in ("aime","math","ifeval"):
        n={"smoke":1,"matched":min(100,SIZES[task]),"full":SIZES[task]}[a.size]
        run(SimpleNamespace(task=task,output=a.output/(task+".json"),model=a.model,
                            count=n,max_tokens=128 if a.size=="smoke" else None,port=a.port))


if __name__=="__main__":
    main()
