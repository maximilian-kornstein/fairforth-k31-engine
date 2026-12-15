"""Compare like-for-like field_test reports. First file is the reference."""
import argparse
import json
import math
from pathlib import Path


def compare(a, b):
    if a["protocol"] != b["protocol"] or a["mode"] != b["mode"]:
        raise ValueError("different test modes or protocol versions")
    mode = a["mode"]
    if mode == "parity":
        if len(a["rows"]) != 3 or len(b["rows"]) != 3:
            raise ValueError("incomplete parity reports")
        delta = 0
        for x, y in zip(a["rows"], b["rows"]):
            if x["prompt"] != y["prompt"]:
                raise ValueError("prompts differ")
            if len(x["tokens"]) != 16 or x["tokens"] != y["tokens"]:
                raise ValueError("generated IDs differ or sequence is short")
            if len(x["top"]) != 16 or len(y["top"]) != 16:
                raise ValueError("incomplete top logprobs")
            for u, v in zip(x["top"], y["top"]):
                if len(u) != 5 or [p[0] for p in u] != [p[0] for p in v]:
                    raise ValueError("ranked top token IDs differ")
                for (_, left), (_, right) in zip(u, v):
                    if not math.isfinite(left-right):
                        raise ValueError("nonfinite log probability")
                    delta = max(delta, abs(left-right))
        return {"generated_ids_matched": 48, "max_abs_top_logprob_delta": delta, "pass": delta <= 1e-5}
    if mode == "gsm8k":
        for k in ("dataset_sha256", "subset", "n"):
            if a[k] != b[k]:
                raise ValueError("different test sets")
        n = a["n"]
        if n <= 0 or any([x["index"] for x in r["results"]] != list(range(n)) for r in (a,b)):
            raise ValueError("incomplete or unordered runs")
        left, right = ([x["correct"] for x in r["results"]] for r in (a,b))
        return dict(n=n, reference_correct=sum(left), candidate_correct=sum(right),
                    gained=sum(y and not x for x,y in zip(left,right)),
                    lost=sum(x and not y for x,y in zip(left,right)),
                    percentage_point_delta=100*(sum(right)-sum(left))/n)
    if mode == "tools":
        for r in (a,b):
            if [x["case"] for x in r["cases"]] != list(range(1,7)) or any("error" in x for x in r["cases"]):
                raise ValueError("incomplete tool tests")
        return {k:[a[k], b[k]] for k in ("calls_of_5","followups_of_5","control")}
    if mode == "chain":
        if (not a.get("prompt_sha256") or any(a[k]!=b[k] for k in ("context","seed","prompt_tokens","prompt_sha256"))
                or a["prompt_tokens"]!=a["context"]-64):
            raise ValueError("different or incomplete chain prompts")
        return {k:[a[k],b[k]] for k in ("exact_first_line","contained","prompt_tps")}
    if mode == "context":
        if a["context"] != b["context"] or any([p["depth"] for p in r["probes"]] != [.1,.5,.9] for r in (a,b)):
            raise ValueError("different contexts or missing probes")
        if any(x.get("prompt_sha256")!=y.get("prompt_sha256") for x,y in zip(a["probes"],b["probes"])):
            raise ValueError("different retrieval prompts")
        return {k:[sum(p[k] for p in r["probes"]) for r in (a,b)] for k in ("exact_first_line","contained")}
    if mode == "speed":
        if a.get("prompt_tokens",512)!=b.get("prompt_tokens",512) or a.get("prompt_sha256")!=b.get("prompt_sha256"):
            raise ValueError("different speed prompts")
        return {k:[a[k], b[k]] for k in ("median_prompt_tps","median_generation_tps")}
    raise ValueError("unknown mode")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    try:
        ref, cand = (json.loads(f.read_text()) for f in (args.reference, args.candidate))
        result = compare(ref,cand)
        print(json.dumps(dict(mode=ref["mode"], models=[ref["model"], cand["model"]], result=result),
                         indent=2, allow_nan=False))
        if result.get("pass") is False:
            raise SystemExit(1)
    except (KeyError, OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
