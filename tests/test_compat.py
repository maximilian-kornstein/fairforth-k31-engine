import http.client
import io
import json
from pathlib import Path
import socket
import struct
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from compat import ollama_bridge as bridge
from compat.stock import export as stock


class ClientTests(unittest.TestCase):
    def test_generate(self):
        path, data = bridge.translate(
            {
                "prompt": "Hi",
                "system": "rules",
                "think": False,
                "options": {"num_predict": 4, "stop": ["END"]},
                "format": "json",
            },
            False,
            "a",
        )
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(data["messages"][0], {"role": "system", "content": "rules"})
        self.assertEqual(data["max_tokens"], 4)
        self.assertEqual(data["stop"], ["END"])
        self.assertFalse(data["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(data["response_format"]["type"], "json_object")
        path, data = bridge.translate({"prompt": "hi", "raw": True}, False, "a")
        self.assertEqual(path, "/v1/completions")
        self.assertEqual(data["prompt"], "hi")

    def test_unsupported(self):
        for option in [
            {"options": {"num_ctx": 4}},
            {"images": ["x"]},
            {"stream": "yes"},
            {"think": "yes"},
            {"messages": [{"role": "tool", "content": "x"}]},
        ]:
            with self.assertRaises(ValueError):
                bridge.translate({"messages": [], **option}, True, "a")

    def test_tool_round_trip(self):
        fn = dict(name="weather", arguments='{"city":"Paris"}')
        reply = {
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {"tool_calls": [{"id": "call-42", "function": fn}]},
                }
            ]
        }
        (chunk,) = bridge.results(io.BytesIO(json.dumps(reply).encode()), False, True, "a")
        self.assertTrue(chunk["done"])
        self.assertEqual(
            chunk["message"]["tool_calls"][0]["function"]["arguments"], {"city": "Paris"}
        )
        _, payload = bridge.translate(
            dict(
                messages=[
                    chunk["message"],
                    dict(role="tool", tool_name="weather", content="sunny"),
                ],
                tools=[{"type": "function", "function": {"name": "weather"}}],
            ),
            True,
            "a",
        )
        self.assertEqual(payload["messages"][-1]["tool_call_id"], "call-42")
        self.assertFalse(payload["stream"])
        self.assertNotIn("stream_options", payload)

    def test_stream(self):
        lines = [
            {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
            {"choices": [{"delta": {"content": "hello"}, "finish_reason": "length"}]},
            {"usage": {"prompt_tokens": 3, "completion_tokens": 4}, "choices": []},
        ]
        chunks = b"".join(b"data: " + json.dumps(line).encode() + b"\n\n" for line in lines)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            list(bridge.results(io.BytesIO(chunks), True, True, "a"))
        out = list(bridge.results(io.BytesIO(chunks + b"data: [DONE]\n"), True, True, "a"))
        self.assertEqual(out[0]["message"]["thinking"], "thinking")
        self.assertEqual(out[1]["message"]["content"], "hello")
        self.assertEqual(out[-1]["done_reason"], "length")
        self.assertEqual(out[-1]["eval_count"], 4)

    def test_loopback(self):
        props = {
            "default_generation_settings": {"n_ctx": 4096},
            "model_path": stock.build.SHARDS[0][2],
        }
        with bridge.ThreadingHTTPServer(("127.0.0.1", 0), bridge.Handler) as server:
            with self.assertRaises(ValueError):
                bridge.identify(server, {"id": "test", "meta": {"n_vocab": 2}}, props, False)
            bridge.identify(
                server, {"id": "local", "meta": {"n_vocab": 163840, "n_embd": 7168}}, props, False
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:

                def get(headers, path="/api/tags"):
                    conn = http.client.HTTPConnection(*server.server_address, timeout=2)
                    try:
                        conn.request("GET", path, headers=headers)
                        r = conn.getresponse()
                        return r.status, json.load(r)
                    finally:
                        conn.close()

                self.assertEqual(get({"Origin": "https://example.org"})[0], 403)
                self.assertEqual(get({"Host": "example.org"})[0], 403)
                self.assertEqual(get({})[1]["models"][0]["size"], 446102563712)
                (running,) = get({}, "/api/ps")[1]["models"]
                self.assertEqual(running["expires_at"], bridge.FOREVER)
                self.assertEqual(running["context_length"], 4096)
            finally:
                server.shutdown()
                thread.join()

    def test_client_disconnect_cancels_upstream(self):
        props = {"default_generation_settings": {"n_ctx": 4096}}
        meta = {"n_params": 1, "ftype": "Q4_0", "size": 1}
        for extra in [{}, {"tools": [{"type": "function", "function": {"name": "f"}}]}]:
            with (
                bridge.ThreadingHTTPServer(("127.0.0.1", 0), bridge.Handler) as server,
                socket.create_server(("127.0.0.1", 0)) as upstream,
            ):
                bridge.identify(server, {"id": "control", "meta": meta}, props, True)
                server.backend = upstream.getsockname()[1]
                received, closed = threading.Event(), threading.Event()

                def silent_upstream():
                    # Like llama-server reading a long prompt: accept, then send nothing.
                    conn, _ = upstream.accept()
                    with conn:
                        conn.settimeout(10)
                        received.set()
                        while conn.recv(4096):
                            pass
                        closed.set()

                threads = [
                    threading.Thread(target=silent_upstream, daemon=True),
                    threading.Thread(target=server.serve_forever, daemon=True),
                ]
                for t in threads:
                    t.start()
                try:
                    body = json.dumps(
                        dict(model="control", messages=[dict(role="user", content="hi")], **extra)
                    ).encode()
                    port = server.server_address[1]
                    with socket.create_connection(server.server_address) as client:
                        client.sendall(
                            b"POST /api/chat HTTP/1.1\r\nHost: 127.0.0.1:%d\r\n" % port
                            + b"Content-Length: %d\r\n\r\n" % len(body)
                            + body
                        )
                        self.assertTrue(received.wait(5))
                    self.assertTrue(closed.wait(5), "upstream request outlived its client")
                finally:
                    server.shutdown()
                    for t in threads:
                        t.join(10)


class ExportTests(unittest.TestCase):
    def test_directory(self):
        def key(name, value):
            return struct.pack("<Q", len(name)) + name + struct.pack("<II", 4, value)

        h = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 2, 5))
        h += key(b"general.file_type", 38) + key(b"f5vb.version", 1) + key(b"f5vb.ledger", 0)
        h += key(b"general.alignment", 64) + key(b"split.tensors.count", 2)
        rows = []
        for name, off, typ in [("blk.1.ffn_down_exps.f5vb", 0, 24), ("other", 64, 0)]:
            h += struct.pack("<Q", len(name)) + name.encode() + struct.pack("<I", 1)
            rows.append((off, name, len(h), len(h) + 12))
            h += struct.pack("<QIQ", 64, typ, off)
        new, tensors, total = stock.rewrite(h, rows, 128, "Q4_0")
        self.assertNotIn(b"f5vb", new)
        self.assertEqual(struct.unpack_from("<Q", new, 16)[0], 3)
        self.assertEqual(total, len(new) + stock.matrix_size("Q4_0") * 896 + 64)
        self.assertEqual(tensors[1].offset, stock.matrix_size("Q4_0") * 896)
        end = new.index(b".weight") + 7
        self.assertEqual(struct.unpack_from("<IQQQIQ", new, end), (3, 3072, 3584, 896, 2, 0))
        self.assertEqual(len(new) % 64, 0)

    def test_part_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input"
            path.write_bytes(b"keep123456keep")
            idx = bytearray(128)
            struct.pack_into("<I", idx, 72, 2)
            struct.pack_into("<I", idx, 104, 4)
            bank = SimpleNamespace(published_index=idx, offsets=[4, 6])
            tensors = [
                stock.Tensor("a", 0, 0, 4, ""),
                stock.Tensor("b", 4, 4, 6, "down"),
                stock.Tensor("c", 10, 10, 4, ""),
            ]
            part = stock.Part(path, "", "test.gguf", b"header", tensors, 20)
            with (Path(tmp) / "out").open("w+b") as f:
                conv = SimpleNamespace(pack=lambda raw, down, fmt: raw[::-1] if down else raw)
                stock.write_part(part, f, {"b": bank}, conv, "Q4_0", jobs=2)
                f.seek(0)
                self.assertEqual(f.read(), b"headerkeep216543keep")

    def test_source_integrity(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(stock, "Converter"),
            patch.object(stock.build, "layouts", return_value={}),
        ):
            path = Path(tmp) / "input"
            path.write_bytes(b"changed")
            part = stock.Part(path, "invalid", "test.gguf", b"header", [], 6)
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                stock.export([part], Path(tmp), Path(tmp), "Q4_0")
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_interrupted_finish(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(stock, "Converter"),
            patch.object(stock.build, "layouts", return_value={}),
            patch.object(stock.subprocess, "run") as probe,
        ):
            out = Path(tmp)
            part = stock.Part(out / "input", "", "test.gguf", b"header", [], 6)
            # Linked into place without a stamp, then a stamp without its shard.
            for present in ["test.gguf", "test.sha256"]:
                (out / present).write_bytes(b"output")
                with self.assertRaisesRegex(ValueError, "move it, test.sha256 and any"):
                    stock.export([part], out, out, "Q4_0")
                (out / present).unlink()
            (out / "test.gguf").write_bytes(b"output")
            (out / "test.sha256").write_text(stock.build.digest(out / "test.gguf") + "\n")
            stock.export([part], out, out, "Q4_0")  # a complete pair is reused
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["test.gguf", "test.sha256"])
            probe.assert_called_once()
