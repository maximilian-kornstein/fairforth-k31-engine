#!/usr/bin/env python3
"""Loopback-only Ollama client adapter for a running Fairforth llama-server."""

import argparse
import datetime
import hashlib
import http.client
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import select
import socket
import sys
import threading
from pathlib import Path

MODEL = "fairforth:446"
MAX_BODY = 8 * 1024 * 1024
FOREVER = "2100-01-01T00:00:00Z"
OPTIONS = {
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "repeat_last_n",
    "seed",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "num_predict",
}
DETAILS = dict(
    format="gguf",
    family="kimi-k31",
    families=["kimi-k31"],
    parameter_size="2.8T",
    quantization_level="TVM10",
)


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def translate(body, chat, upstream):
    """Translate only supported requests. Never interpret a prompt as a model path."""
    for field in ("images", "suffix", "context", "template", "logprobs"):
        require(not body.get(field), f"{field} is unsupported")
    opts = body.get("options") or {}
    require(isinstance(opts, dict), "options must be an object")
    unsupported = set(opts) - OPTIONS
    require(
        not unsupported, "set server options at startup instead: " + ", ".join(sorted(unsupported))
    )
    payload = dict(opts, model=upstream, stream=body.get("stream", True))
    require(type(payload["stream"]) is bool, "stream must be a boolean")
    n = payload.pop("num_predict", -1)
    require(type(n) is int and n >= -1, "invalid num_predict")
    if n >= 0:
        payload["max_tokens"] = n
    if payload["stream"]:
        payload["stream_options"] = {"include_usage": True}
    if not chat and body.get("raw"):
        require(
            not any(body.get(k) for k in ("system", "format", "tools")), "raw expects plain text"
        )
        payload["prompt"] = body["prompt"]
        return "/v1/completions", payload
    if body.get("think") is not None:
        require(type(body["think"]) is bool, "think must be boolean")
        payload["chat_template_kwargs"] = {"enable_thinking": body["think"]}
    if chat:
        history = body["messages"]
    else:
        history = []
        if body.get("system"):
            history.append(dict(role="system", content=body["system"]))
        history.append(dict(role="user", content=body["prompt"]))
    messages = []
    pending = []
    for msg in history:
        require(isinstance(msg, dict) and not msg.get("images"), "text messages only")
        role = msg.get("role")
        require(role in ("system", "user", "assistant", "tool"), "invalid message role")
        content = msg.get("content", "")
        require(isinstance(content, str), "content must be text")
        m = dict(role=role, content=content)
        if msg.get("thinking"):
            m["reasoning_content"] = msg["thinking"]
        if msg.get("tool_calls"):
            require(role == "assistant", "expected assistant tool call")
            m["tool_calls"] = []
            for i, call in enumerate(msg["tool_calls"]):
                f = call["function"]
                cid = call.get("id") or f"call_{len(messages)}_{i}"
                pending.append((f["name"], cid))
                m["tool_calls"].append(
                    dict(
                        id=cid,
                        type="function",
                        function=dict(name=f["name"], arguments=json.dumps(f["arguments"])),
                    )
                )
        if role == "tool":
            match = next(
                (
                    pair
                    for pair in pending
                    if (not msg.get("tool_name") or msg["tool_name"] == pair[0])
                    and (not msg.get("tool_call_id") or msg["tool_call_id"] == pair[1])
                ),
                None,
            )
            require(match is not None, "unmatched tool response")
            pending.remove(match)
            m["tool_call_id"] = match[1]
        messages.append(m)
    payload["messages"] = messages
    if body.get("tools"):
        require(chat, "use /api/chat for tools")
        require(isinstance(body["tools"], list), "tools must be an array")
        payload["tools"] = body["tools"]
        # Receive complete JSON arguments before exposing a call to the client.
        payload["stream"] = False
        payload.pop("stream_options", None)
    fmt = body.get("format")
    if fmt == "json":
        payload["response_format"] = {"type": "json_object"}
    elif isinstance(fmt, dict):
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": fmt},
        }
    elif fmt:
        raise ValueError("format must be json or a JSON schema")
    return "/v1/chat/completions", payload


def events(response, stream):
    if not stream:
        yield json.load(response)
        return
    for raw in response:
        line = raw.strip()
        if not line or line.startswith(b":"):
            continue
        require(line.startswith(b"data:"), "expected server event")
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        yield json.loads(data)
    raise ValueError("incomplete upstream stream")


def results(response, stream, chat, model):
    counts, finish = {}, None
    for event in events(response, stream):
        require("error" not in event, "upstream generation failed")
        if event.get("usage"):
            counts.update(event["usage"])
        for choice in event.get("choices", []):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or choice.get("message") or {}
            content = delta.get("content") or choice.get("text") or ""
            thinking = delta.get("reasoning_content") or delta.get("reasoning")
            message = dict(role="assistant", content=content)
            if thinking:
                message["thinking"] = thinking
            for call in delta.get("tool_calls") or []:
                f = call["function"]
                args = (
                    json.loads(f["arguments"])
                    if isinstance(f["arguments"], str)
                    else f["arguments"]
                )
                require(isinstance(args, dict), "invalid tool arguments")
                message.setdefault("tool_calls", []).append(
                    dict(id=call.get("id", ""), function=dict(name=f["name"], arguments=args))
                )
            if stream and not (content or thinking or message.get("tool_calls")):
                continue
            if chat:
                fields = {"message": message}
            else:
                fields = {"response": content}
                if thinking:
                    fields["thinking"] = thinking
            chunk = dict(model=model, created_at=now(), done=False, **fields)
            if stream:
                yield chunk
            else:
                final = chunk
    require(finish is not None, "upstream returned no finish reason")
    if stream:
        final = (
            dict(model=model, created_at=now(), message=dict(role="assistant", content=""))
            if chat
            else dict(model=model, created_at=now(), response="")
        )
    final.update(
        done=True,
        done_reason="length" if finish == "length" else "stop",
        prompt_eval_count=counts.get("prompt_tokens", 0),
        eval_count=counts.get("completion_tokens", 0),
    )
    yield final


def watch(client, upstream, finished):
    """Close the llama-server request when the client disconnects, so the server cancels it.

    llama-server sends nothing while it reads a prompt and nothing before a non-streamed reply,
    so a failed write to the client would notice too late.
    """
    while not finished.wait(0.5):
        try:
            if select.select([client], [], [], 0)[0] and not client.recv(1, socket.MSG_PEEK):
                upstream.shutdown(socket.SHUT_RDWR)
                return
        except (OSError, ValueError):  # closed sockets, or select() limits on huge descriptors
            return


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # avoid recording prompts and headers

    def send(self, code, obj, mime="application/json"):
        raw = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(raw)

    def dispatch(self):
        port = self.server.server_port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host") not in allowed or self.headers.get("Origin"):
            return self.send(403, {"error": "local non-browser clients only"})
        path = self.path.split("?")[0]
        if self.command in ("HEAD", "GET"):
            if path == "/":
                return self.send(200, b"Ollama is running", "text/plain")
            if path == "/api/version":
                return self.send(200, {"version": "0.1.0-fairforth"})
            if path == "/api/tags":
                return self.send(200, {"models": [self.server.record]})
            if path == "/api/ps":
                # Loaded until llama-server stops. An expiry in the past reads as "Stopping...".
                running = dict(
                    self.server.record, expires_at=FOREVER, context_length=self.server.context
                )
                return self.send(200, {"models": [running]})
        elif path in ("/api/show", "/api/chat", "/api/generate"):
            require(not self.headers.get("Transfer-Encoding"), "chunked input unsupported")
            size = int(self.headers.get("Content-Length", 0))
            require(0 < size <= MAX_BODY, "invalid request length")
            req = json.loads(self.rfile.read(size))
            require(isinstance(req, dict), "expected JSON object")
            name = req.get("model") or req.get("name")
            if name not in self.server.aliases:
                return self.send(404, {"error": "unknown model, see /api/tags"})
            if path == "/api/show":
                return self.send(200, self.server.show)
            chat = path == "/api/chat"
            prompt = req.get("messages" if chat else "prompt")
            require(isinstance(prompt, list if chat else str), "missing prompt or messages")
            if not prompt and not req.get("system"):
                require(
                    req.get("keep_alive") not in [0, "0", "0s"],
                    "stop llama-server to unload this model",
                )
                return self.send(
                    200, dict(model=name, created_at=now(), done=True, done_reason="load")
                )
            route, data = translate(req, chat, self.server.upstream)
            conn = http.client.HTTPConnection("127.0.0.1", self.server.backend, timeout=10)
            finished = threading.Event()
            try:
                conn.connect()
                # Long prompts can take over an hour to read. Wait for as long as the client does.
                conn.sock.settimeout(None)
                threading.Thread(
                    target=watch, args=(self.connection, conn.sock, finished), daemon=True
                ).start()
                conn.request("POST", route, json.dumps(data), {"Content-Type": "application/json"})
                response = conn.getresponse()
                if response.status != 200:
                    return self.send(
                        502, {"error": f"llama-server returned HTTP {response.status}"}
                    )
                chunks = results(response, data["stream"], chat, name)
                if req.get("stream", True) is False:
                    return self.send(200, next(chunks))
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                self.streaming = True
                for chunk in chunks:
                    self.wfile.write(json.dumps(chunk).encode() + b"\n")
                return
            finally:
                finished.set()
                conn.close()
        self.send(404, {"error": "this adapter does not manage models"})

    def handle_request(self):
        self.streaming = False
        self.connection.settimeout(120)
        try:
            self.dispatch()
        except (BrokenPipeError, ConnectionResetError):
            return
        except (
            KeyError,
            TypeError,
            ValueError,
            AttributeError,
            OSError,
            http.client.HTTPException,
        ) as e:
            error = {
                "error": str(e)
                if type(e) is ValueError
                else "invalid request or llama-server response"
            }
            try:
                if self.streaming:
                    self.wfile.write(json.dumps(error).encode() + b"\n")
                else:
                    code = 400 if isinstance(e, (KeyError, ValueError, TypeError)) else 502
                    self.send(code, error)
            except OSError:
                pass  # the client already disconnected

    do_GET = do_POST = do_HEAD = handle_request


def identify(server, model, props, test_model):
    server.upstream = model["id"]
    ctx = server.context = props["default_generation_settings"]["n_ctx"]
    meta = model["meta"]
    if test_model:
        name = "control:latest"
        server.aliases = (name, "control")
        details = dict(
            format="gguf",
            family="control",
            families=["control"],
            parameter_size=str(meta["n_params"]),
            quantization_level=meta["ftype"],
        )
        size = meta["size"]
        count = meta["n_params"]
        digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()
    else:
        parts = (Path(__file__).resolve().parents[1] / "release/parts.txt").read_bytes()
        rows = [line.split() for line in parts.decode().splitlines()]
        split = Path(props["model_path"]).name == rows[0][2]
        require(
            meta["n_vocab"] == 163840
            and meta["n_embd"] == 7168
            and (split or 440_000_000_000 < meta["size"] < 447_000_000_000),
            "expected Fairforth 446, check the server port",
        )
        name = MODEL
        server.aliases = (name, "fairforth", "fairforth:latest")
        details = DETAILS
        count = 2800000000000
        size = sum(int(row[0]) for row in rows) if split else 446102562112
        digest = hashlib.sha256(parts).hexdigest()
    family = details["family"]
    server.record = dict(
        name=name, model=name, details=details, modified_at=now(), size=size, digest=digest
    )
    server.show = dict(
        details=details,
        capabilities=["completion", "tools"],
        model_info={
            "general.architecture": family,
            "general.parameter_count": count,
            family + ".context_length": ctx,
        },
    )


def serve(port, backend, test_model=False):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        conn = http.client.HTTPConnection("127.0.0.1", backend, timeout=10)
        try:

            def get(path):
                conn.request("GET", path)
                r = conn.getresponse()
                require(r.status == 200, f"{path} returned HTTP {r.status}")
                return json.load(r)

            identify(server, get("/v1/models")["data"][0], get("/props"), test_model)
        finally:
            conn.close()
        server.backend = backend
        print(f"OLLAMA_HOST=http://127.0.0.1:{port} ollama run {server.aliases[0]}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=11435)
    p.add_argument("--server-port", type=int, default=8080)
    p.add_argument(
        "--test-model", action="store_true", help="serve a small control model as control:latest"
    )
    a = p.parse_args()
    try:
        serve(a.port, a.server_port, a.test_model)
    except KeyboardInterrupt:
        pass
    except (ValueError, KeyError, IndexError, OSError, http.client.HTTPException) as e:
        sys.exit(f"Check the local Fairforth server and ports: {e}")
