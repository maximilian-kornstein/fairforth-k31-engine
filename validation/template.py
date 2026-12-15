"""Export the pinned Fairforth template for both servers without loading weights."""
import argparse
import hashlib
from pathlib import Path
import struct

from .prepare import CACHE

# GGUF source and the pinned llama-server's /props representation. The Jinja
# parser removes one trailing newline. Check the rendered input independently.
SOURCE_SHA = "cec3af76fa20efc8c7c0a3aad7dd54c938df1235b08256672c0dbfe5798d7136"
SERVER_SHA = "6b9c0d9aff91cf15db6db37578bff619a81acb32ae4d076ad59bec985a53e999"
PROBE = "Fairforth validation"
PROMPT_SHA = "b6c03544e01dacd737dd4e956f79ed81f856394c038c9383b9cfe73a20376fa5"


def extract(first_shard):
    with first_shard.open("rb") as f:
        header = f.read(8 << 20)
    key = b"tokenizer.chat_template"
    marker = struct.pack("<Q", len(key)) + key + struct.pack("<I", 8)
    if not header.startswith(b"GGUF\x03\0\0\0") or header.count(marker) != 1:
        raise ValueError("expected the first Fairforth GGUF v3 shard")
    start = header.index(marker) + len(marker)
    if start + 8 > len(header):
        raise ValueError("truncated template length")
    size, = struct.unpack_from("<Q", header, start)
    content = header[start+8:start+8+size]
    if len(content) != size or hashlib.sha256(content).hexdigest() != SOURCE_SHA:
        raise ValueError("expected the pinned Fairforth chat template")
    return content


def check_server(source, post):
    if hashlib.sha256(source.encode()).hexdigest() != SERVER_SHA:
        raise ValueError("start both servers with --jinja --chat-template-file .validation/kimi.jinja")
    rendered = post("/apply-template", {"messages": [{"role": "user", "content": PROBE}]})
    if hashlib.sha256(rendered["prompt"].encode()).hexdigest() != PROMPT_SHA:
        raise ValueError("unexpected Kimi prompt, check thinking settings and server revision")
    return PROMPT_SHA


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first_shard", type=Path)
    args = p.parse_args()
    data = extract(args.first_shard)
    CACHE.mkdir(exist_ok=True, parents=True)
    dest = CACHE / "kimi.jinja"
    if dest.exists():
        if dest.read_bytes() != data:
            p.error("existing .validation/kimi.jinja differs, move it first")
    else:
        with dest.open("xb") as f:
            f.write(data)
    print(SOURCE_SHA, dest)
