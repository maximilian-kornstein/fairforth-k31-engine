"""Fetch bounded public evaluation inputs and verify every file before use."""
import hashlib
from pathlib import Path
import subprocess
import tempfile
import zipfile

CACHE = Path(__file__).resolve().parents[1]/".validation"
HF = "https://huggingface.co/datasets/"
GOOGLE = "https://raw.githubusercontent.com/google-research/google-research/master/instruction_following_eval/"
FILES = {
    "aime.jsonl": (HF+"math-ai/aime25/resolve/563bb8404243c5f09de6ec262f2db674fe5bce9b/test.jsonl",
                   "b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331"),
    "math.jsonl": (HF+"HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
                   "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),
    "ifeval.jsonl": (HF+"google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl",
                     "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"),
    "wiki.zip": (HF+"ggml-org/ci/resolve/927b3642933080f1b0e811e2f916e14c292992f9/wikitext-2-raw-v1.zip",
                 "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11"),
    "punkt_tab.zip": ("https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip",
                      "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"),
}
for module,sha in {
    "instructions": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
    "evaluation_lib": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
}.items():
    FILES[f"instruction_following_eval/{module}.py"]=(GOOGLE+module+".py",sha)

WIKI_SHA="173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08"


def verified(name, download=False):
    path=CACHE/name
    url,sha=FILES[name]
    if download and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as d:
            part=Path(d)/"part"
            subprocess.run(["curl","-fsSL","--max-filesize","10000000","--retry","2","--max-time","120",
                            "-o",part,url],check=True)
            if hashlib.sha256(part.read_bytes()).hexdigest()!=sha:
                raise ValueError("upstream content changed for "+name)
            part.replace(path)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
        raise ValueError("missing or changed "+name+" (run python -m validation.prepare)")
    return path


if __name__=="__main__":
    for name in FILES:
        verified(name,True)
        print("verified",name,flush=True)
    with zipfile.ZipFile(verified("wiki.zip")) as z:
        (CACHE/"wiki.test.raw").write_bytes(z.read("wikitext-2-raw/wiki.test.raw"))
    with zipfile.ZipFile(verified("punkt_tab.zip")) as z:
        for item in z.namelist():
            if item.startswith("punkt_tab/english/") and not item.endswith("/"):
                z.extract(item,CACHE/"tokenizers")
